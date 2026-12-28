// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! Host ray-tracing structures, the only ones the title's structures are made as.
//!
//! The title builds its structures through `XboxBvhBuilder.dll` ([`crate::bvh`] hooks the
//! calls). The DLL's prebuild, build, rehydrate and copy are not called: the prebuild is
//! answered with the host device's, and each other call is recorded on the host list of the
//! title's list as host D3D12 work in its place:
//!
//! - **prebuild** ([`prebuild`]): the host's sizes of the same inputs, translated as the build
//!   translates them ([`header`], [`describe`]: levels, counts, formats, flags, which buffers
//!   are present; no buffer is read, as D3D12's prebuild reads none). Every size the title has
//!   for a structure and its scratch comes from this call, so its arena, budget and caps count
//!   the host's bytes. Inputs the layer does not build by their description (procedural, a
//!   format or layout it does not take) are answered 0, the title's own word for no
//!   structure: it allocates and builds nothing for them;
//! - **build**: a bottom level from the call's geometry descriptions (vertex and index
//!   buffers from their host copies, each geometry's 3x4 transform as the title's bytes at the
//!   call ([`Job::transforms`]); the console's packed index format 53, as 16-bit indices, and
//!   its quantised vertex format 16 decoded by passes of ours first), a top level from its
//!   instance descriptions with every prebuilt bottom level's title address replaced by its
//!   host structure's (a pass of ours; an instance naming no host structure gets mask 0 and no
//!   structure, and is counted). An update needs the structure it updates; without one it is
//!   a full build, counted. Its scratch is the range of the title's scratch buffer the call
//!   names ([`title_scratch`]);
//! - **rehydrate**: a full build from the call's geometry descriptions (the build does not
//!   read the dehydrated bytes; diagnostics builds count their leaves' opaque bits), with
//!   scratch of the layer's own (the title gives a rehydrate none);
//! - **copy**: a clone of the source's host structure, or a compaction of it (below).
//!
//! **The title's structure memory is the layer's buffers.** Every block of it the title asks
//! for (`xmem_alloc_wc_256_or_break`: its arena's block, each top level's, the cube's and the
//! quad's) is a host buffer in the structures' state (reserved, below), and the title is
//! given its card address ([`block`]); the title's own allocator hands out ranges of the
//! arena's block as offsets from that address. So a structure the title allocates is named
//! by its card address: a build's or a copy's destination is used as it is, inside the block
//! it lies in, and an update is in place. A build or copy is refused, and counted, when the host's size is
//! larger than the range the title gave it (the arena's size entry for a range it handed out,
//! the block's size for a block) or when the address is in no such range ([`range_at`]). The
//! title's free (`xmem_free_bvh`, [`freed`]) of an arena range ends the layer's record of the
//! structure there and lets the arena have it back; of a block, releases the buffer once the
//! submissions in flight have run, and every record in it ends. The title's order (the fills
//! it waits before a free, its barriers) keeps a range from being written while a list that
//! reads what was there may run, as on the console.
//!
//! **Prebuilt structures** (a rehydrate's: the console builder's output inside a drawable's
//! streamed resource) are the one kind named by a title address, an address of streamed
//! memory. Each lies in a range on 256 bytes of a buffer of the layer's that several share
//! ([`Slab`], [`Lease`]); a rehydrate at a mapped address builds into the same range when it
//! is large enough, else into a new one. One ends when the streamed memory its address lies
//! in is taken back ([`released`]), as on the console, where it is bytes of that memory; its
//! range is free again once no top level built while it was alive can name it ([`Lease`]).
//! No buffer of the layer's that holds structures has a card range that meets streamed
//! memory's address range ([`structure_buffer`]), so a name is one kind or the other.
//!
//! The layer's record of a structure ([`Structure`], [`MAP`], by its name) says what it built
//! there: its level and flags (an update and a compaction need them), where the card writes
//! its compacted size, its copy of positions, and the buffer it lies in (held by the lists that
//! use it). Lifetime: a buffer is released only when the title frees it (a block) or its last
//! range goes (a slab), and no top level built from it and no list that used it (until that
//! list is reset) holds it. A top level holds the buffers its bottom levels lie in ([`Holds`]):
//! the arena's block and the slabs.
//!
//! Translated programs that query a structure view (`larp_shader::emit::sites`) are bound
//! the host top level of the view's address ([`structure`]), or an empty top level of ours
//! when none was built there.
//!
//! The title's compacted-size asks are answered from the host structure's own post-build
//! information (emitted into a layer buffer at the build, copied into the title's destination
//! on the same list, which the layer puts back into title memory after the submission), and a
//! compaction copy compacts the host structure to the size in that layer buffer. Without host
//! ray tracing ([`ready`]: no hooks, or a device below tier 1.1) the calls make nothing, the
//! prebuild is the console library's own and the title's memory functions run as they were
//! ([`crate::bvh`]).
//!
//! Each host bottom level also has a copy of its triangles' positions in one pool buffer
//! ([`Range`]), written by a pass of ours ([`TRIANGLES`]) from the inputs its build reads, and
//! each host top level an array of one dword an instance: the pool offset of the copy of the
//! bottom level the instance names, or [`NONE`]. A replacement shader that declares them
//! (`shader_replace`, `positions` in its `.views`) reads both through root UAVs
//! ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
//!
//! **Memory where it is used.** The blocks of the title's structure memory and the positions'
//! pool are named by addresses that must not change, and are used in a small part of their
//! size: each is a reserved buffer whose memory is mapped chunk by chunk where it is used
//! (`crate::sparse`), made whole where that cannot be. What names bytes of one holds the span
//! of those bytes for as long as it does, so a chunk is not unmapped under it: a structure's
//! record ([`Structure`]), the top levels built over it ([`Holds`]), every list that builds into
//! it, copies from or into it, or binds a top level (the list's holds, until its reset), and a
//! view-heap slot that shows a top level ([`Shown`]); a range of the pool, which its holders
//! hold ([`Range`]). A list recorded before a fill's builds and run behind them traces
//! structures it holds no span of ([`structure`] binds the record of the build before): such a
//! list is of the frame of that fill, and the title gives a structure's memory back two fills
//! after its last request at the earliest,
//! so by then it has been submitted, and an unmapping goes behind everything
//! submitted. A chunk mapped again holds anything: every taker writes its bytes before anything
//! reads them (a build, a structure copy, the passes that write a copy of positions or an
//! instance array).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(feature = "diagnostics")]
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub(crate) mod build_b;
pub(crate) mod buildq;
mod cache;
pub(crate) mod indirect_rays;
mod megakernel;
pub(crate) mod omm;
mod opt;
pub(crate) mod ptlas;
pub(crate) mod scene_graph;
mod scratch;
mod slim;

/// Architectural guardrail (`NS3-4.2` / `V5-B2`): keep DXR 1.2 SER hint-only
/// (`dx::MaybeReorderThread`, never SM 6.9 `HitObject` -> Blackwell `0x887A0006` TDR).
const _: () = assert!(indirect_rays::SER_HINT_ONLY);

/// Pure policy helper (`NS3-4.2`) governing whether RT translation prefers native SM 6.10
/// position-fetch replacements (`6_10/` folder) over SM 6.6 + position-pool copies.
/// Requires host SM 6.10 active (`posfetch::on()`), DXR Tier 1.1+, and 6.10 replacements present.
#[inline]
pub(crate) const fn prefer_sm610_translation(
    host_sm610: bool,
    rt_tier: i32,
    has_6_10_replacements: bool,
) -> bool {
    host_sm610 && rt_tier >= D3D12_RAYTRACING_TIER_1_1.0 && has_6_10_replacements
}

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::askwhy::{Ask, Who};
use crate::host::{HostList, host};
use crate::sparse::{Class, Span, Sparse};

/// Fast relaxed flag mirrored from `READY.get().is_some_and(Option::is_some)`
/// so ~143M `rt::active()` calls compile to a single relaxed byte load.
static ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline(always)]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The pool's size, `LARP_RT_POSITIONS_MB` (MiB, 1 to 4095: a pool offset is a dword),
/// scaled in 3 tiers by VRAM budget: [`POOL_MB_LOW`] (`128 MiB`) on `< 10 GiB` GPUs,
/// [`POOL_MB_MID`] (`256 MiB`) on `10..13 GiB` GPUs (sparse-backed in 256 KiB chunks so
/// physical commit tracks live positions), and [`POOL_MB`] (`512 MiB`) on `>= 13 GiB` GPUs.
fn default_pool_mb(low_vram: bool, mid_or_low_vram: bool) -> u64 {
    if low_vram {
        POOL_MB_LOW
    } else if mid_or_low_vram {
        POOL_MB_MID
    } else {
        POOL_MB
    }
}

fn pool_bytes() -> u64 {
    let mb = std::env::var("LARP_RT_POSITIONS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or_else(|| default_pool_mb(crate::cardmem::low_vram(), crate::cardmem::mid_or_low_vram()));
    mb << 20
}

/// [`pool_bytes`] by default: 512 MiB on >= 13 GiB, 256 MiB on 10..13 GiB, 128 MiB on < 10 GiB GPUs.
const POOL_MB: u64 = 512;
const POOL_MB_MID: u64 = 256;
const POOL_MB_LOW: u64 = 128;

/// The pool's chunk where it is a reserved buffer ([`Sparse`]): 256 KiB
/// (4 × 64 KiB tiles) cuts slack vs 1 MiB chunks while dividing 32 MiB heaps
/// cleanly and coalescing contiguous runs in `sparse::update`.
const POOL_CHUNK: u64 = 256 << 10;

/// A chunk of a block of the title's structure memory where it is a reserved buffer: one tile
/// (where the title's allocators put a structure in a block was not read).
const BLOCK_CHUNK: u64 = 64 << 10;

/// The root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool
/// ([`Range`]), read only.
pub(crate) const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>` (in the pool, read only), beside the structure view `k`.
pub(crate) const SLOT_INSTANCES: u8 = larp_shader::emit::sites::SLOT_RTAS;

/// The structure view whose instance array root UAV `slot` is.
pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < larp_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

/// Whether root UAV `slot` is one of the positions' ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// An instance array's dword for an instance whose bottom level has no copy.
const NONE: u32 = u32::MAX;

/// What the host side needs, made once: the device's ray-tracing interface, our passes,
/// the empty top level and the counters' buffer.
struct Ready {
    device: ID3D12Device5,
    decode: Pass,
    positions: Pass,
    /// `V3-6.2`: batched megakernel compute passes (`DECODE`/`POSITIONS`/`TRIANGLES`).
    mega: Option<megakernel::Megakernels>,
    /// The empty top level (built and run before anything could bind it),
    /// its cached GPU virtual address, and its prebuild result size (for seeding blocks).
    empty: ID3D12Resource,
    empty_gpu: u64,
    empty_size: u64,
    /// The sites' counters (`larp_shader::emit::sites::RT_COUNTS` dwords), then the
    /// instance misses: written by shaders, read here, plus its cached GPU address.
    counts: ID3D12Resource,
    counts_gpu: u64,
    #[cfg(feature = "diagnostics")]
    counts_data: usize,
    copies: Copies,
}

/// The positions' pool and passes.
struct Copies {
    /// The pool, held for the process's life (the passes and binds use `gpu`): a reserved
    /// buffer mapped where its ranges lie ([`Range`]), or one made whole.
    _pool: ID3D12Resource,
    gpu: u64,
    pool_bytes: u64,
    /// Our pass that writes a bottom level's copy ([`TRIANGLES`]).
    triangles: Pass,
    /// Our pass that copies a range of the pool to another ([`COPY`]).
    copy: Pass,
    /// [`INSTANCES`], which also writes the instance array.
    instances: Pass,
}

// SAFETY: D3D12 objects are free-threaded; `counts_data` is a persistent mapping only read.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

/// Lightweight fallback resources when hardware ray tracing is off (`LARP_HW_RT=0`
/// or RDNA 2 default-off) and `LARP_EMPTY_TLAS_FALLBACK` allows it (`14-minixs ccf6498`):
/// a 0-instance empty top-level acceleration structure, a tiny zeroed default-heap
/// positions-pool UAV buffer, and the zeroed counters UAV buffer (`COUNTS_DWORDS * 4` bytes).
struct EmptyFallback {
    empty: ID3D12Resource,
    empty_gpu: u64,
    #[allow(dead_code)]
    pool: ID3D12Resource,
    pool_gpu: u64,
    #[allow(dead_code)]
    counts: ID3D12Resource,
    counts_gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded and live for the process lifetime.
unsafe impl Send for EmptyFallback {}
// SAFETY: as above.
unsafe impl Sync for EmptyFallback {}

/// Byte size of the fallback dummy positions-pool UAV buffer (4 KiB; never indexed
/// because the empty TLAS has 0 instances and commits no hits).
const FALLBACK_POOL_BYTES: u64 = 4096;

static EMPTY_FALLBACK: OnceLock<Option<EmptyFallback>> = OnceLock::new();
/// Set once `make_ready` knows hardware ray tracing is disabled (`LARP_HW_RT=0`,
/// RDNA 2 default-off, or GPU below DXR 1.1), distinct from pre-init `READY.get().is_none()`.
static DISABLED: AtomicBool = AtomicBool::new(false);

static READY: OnceLock<Option<Ready>> = OnceLock::new();

#[inline]
fn host_if_ready() -> Option<&'static crate::host::Host> {
    crate::host::initialized(crate::host::host_cell())
}

/// Returns `true` once host RT init determined hardware ray tracing is disabled
/// (`LARP_HW_RT=0`, RDNA 2 default-off, or below DXR 1.1), distinct from pre-init.
#[inline]
pub(crate) fn is_disabled() -> bool {
    DISABLED.load(Ordering::Acquire)
}

/// Whether hardware ray tracing is disabled or expected to be disabled based on
/// `DISABLED`, `legacy::compat().no_rt_miss` (Pascal/GTX 10, Polaris, etc.),
/// `LARP_HW_RT`, and (if the host device already exists) RDNA 2 default-off.
/// Never triggers lazy D3D12 device creation.
#[inline]
fn hw_rt_expected_off_for(disabled: bool, no_rt_miss: bool, asked: Option<bool>, rdna2: bool) -> bool {
    disabled || no_rt_miss || !hw_rt_enabled_for(asked, rdna2)
}

pub(crate) fn hw_rt_expected_off() -> bool {
    let rdna2 = host_if_ready().is_some_and(|h| h.is_amd_rdna2()) || larp_shader::emit::host_rdna2();
    hw_rt_expected_off_for(
        DISABLED.load(Ordering::Acquire),
        crate::legacy::compat().no_rt_miss,
        parse_hw_rt_env(),
        rdna2,
    )
}

/// Whether hardware ray tracing is supported (`!no_rt_miss`) and expected to be enabled
/// (`!hw_rt_expected_off`). Safe to call during startup pipeline prewarm before lazy
/// [`ready`] sets `ACTIVE = true` (fixes `1c7d81c` silently selecting `.compute.miss.dxil`
/// for all 5 local RT shadow-ray shaders on RTX 20/30/40/50 and RDNA 3/4 GPUs).
#[inline]
pub(crate) fn expected_on() -> bool {
    !hw_rt_expected_off()
}

#[inline]
fn empty_fallback() -> Option<&'static EmptyFallback> {
    EMPTY_FALLBACK.get().and_then(Option::as_ref)
}

fn empty_backing() -> Option<(&'static ID3D12Resource, u64)> {
    if let Some(r) = made() {
        return Some((&r.empty, r.empty_gpu));
    }
    empty_fallback().map(|fb| (&fb.empty, fb.empty_gpu))
}

/// [`Ready`], made at the first ask (from a builder hook, the prebuild's or the structure
/// memory's detour: no lock of the layer is held there, and making it runs a list of ours);
/// `None` without the builder's hooks or below ray-tracing tier 1.1.
fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_some() {
                ACTIVE.store(true, Ordering::Release);
            } else {
                tracing::warn!(
                    "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the \
                     dispatches of the programs translated with host queries are dropped"
                );
            }
            r
        })
        .as_ref()
}

/// [`Ready`] if it is made, without making it.
#[inline(always)]
fn made() -> Option<&'static Ready> {
    if !ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    READY.get().and_then(Option::as_ref)
}

/// Whether hardware ray tracing is enabled (`LARP_HW_RT` override, or default
/// OFF on AMD RX 6000 / RDNA 2 cards where RT reliably loses device in 12-55 s,
/// `09-darner 8e1206e1`).
fn hw_rt_enabled_for(asked: Option<bool>, rdna2: bool) -> bool {
    asked.unwrap_or(!rdna2)
}

fn parse_hw_rt_env() -> Option<bool> {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("LARP_HW_RT").ok().and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" | "yes" | "hardware" => Some(true),
                "0" | "off" | "false" | "no" => Some(false),
                _ => None,
            }
        })
    })
}

/// Whether empty-TLAS fallback is enabled when RT is off (`14-minixs ccf6498`,
/// `V7-A6` `#24` RX 6000 RT-off stability A/B):
/// - Default OFF on native Windows AMD to avoid `0x887A0006` hangs.
/// - Default ON on NVIDIA, Intel, and Wine/RADV.
/// - `LARP_EMPTY_TLAS_FALLBACK=1` forces ON for RX 6000 A/B testing; `=0` forces OFF.
pub(crate) fn empty_tlas_fallback_enabled_for(asked: Option<bool>, is_amd: bool, on_wine: bool) -> bool {
    asked.unwrap_or(!(is_amd && !on_wine))
}

pub(crate) fn parse_empty_tlas_fallback_env() -> Option<bool> {
    std::env::var("LARP_EMPTY_TLAS_FALLBACK").ok().and_then(|v| {
        match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(true),
            "0" | "off" | "false" | "no" => Some(false),
            _ => None,
        }
    })
}

/// Whether neutral initialization of verified dropped-RT buffer UAVs is enabled
/// (`V7-A6` `#24`, `LARP_RT_DROP_NEUTRAL_BUF`, default ON when RT is off; `=0` disables).
pub(crate) fn drop_neutral_buf_enabled_for(asked: Option<bool>, rt_off: bool) -> bool {
    rt_off && asked.unwrap_or(true)
}

pub(crate) fn parse_drop_neutral_buf_env() -> Option<bool> {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("LARP_RT_DROP_NEUTRAL_BUF").ok().and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" | "yes" => Some(true),
                "0" | "off" | "false" | "no" => Some(false),
                _ => None,
            }
        })
    })
}

/// Single-source-of-truth runtime gate for `draw.rs` dropped-RT neutral buffer clears.
/// Note: `draw.rs` is outside branch `v7/s3-w14d-hlsl-v7a6`'s ownership — wire
/// `draw.rs:13972` / `:27691` to call this helper and [`drop_neutral_buf_clear_bits`]
/// during integration merge.
#[allow(dead_code)]
pub(crate) fn drop_neutral_buf_enabled() -> bool {
    drop_neutral_buf_enabled_for(parse_drop_neutral_buf_env(), hw_rt_expected_off())
}

/// Verified ray-miss scalar clear values for the 4 buffer-only dropped RT dispatches
/// (`V7-A6` `#24`, `LARP_RT_DROP_NEUTRAL_BUF`):
/// - `f607780aa8e502d0` (`IrradianceCache_ShadowTrace_WithFar`, `k=6`): `0x3F00_0000` (`0.5f` miss).
/// - `32ed072b9f845048` (`LaserLightShadowRaytracing`, `k=2`): `0x7F7F_FFFF` (`FLT_MAX` miss).
/// - `0873f80dd84a3c5c` (`RaytraceShadows_Mixed`): read-modify-write bitfield (`_464`, L261/541/602) — excluded.
/// - `f22a76fcb967ee59` (`ScreenProbes_TraceRays_*`): stride-3 hit records + `InterlockedAdd` counter — excluded.
#[allow(dead_code)]
pub(crate) fn drop_neutral_buf_clear_bits(hash: &str, entry: u32) -> Option<u32> {
    match (hash, entry) {
        ("f607780aa8e502d0", 6) => Some(0x3F00_0000),
        ("32ed072b9f845048", 2) => Some(0x7F7F_FFFF),
        _ => None,
    }
}

fn query_dxr_tier(device: &ID3D12Device) -> i32 {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    if asked.is_ok() { options.RaytracingTier.0 } else { 0 }
}

fn is_software_host(host: &crate::host::Host) -> bool {
    use windows::Win32::Graphics::Dxgi::{DXGI_ADAPTER_FLAG_REMOTE, DXGI_ADAPTER_FLAG_SOFTWARE};
    let skip_flags = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
    host.adapter()
        // SAFETY: plain read-only DXGI adapter descriptor query.
        .and_then(|a| unsafe { a.GetDesc1() }.ok())
        .is_some_and(|d| (d.Flags & skip_flags) != 0)
}

fn make_empty_fallback(host: &'static crate::host::Host) -> Option<EmptyFallback> {
    if is_software_host(host) {
        tracing::info!("host ray tracing: empty-TLAS fallback skipped (software adapter)");
        return None;
    }
    let is_amd = host.is_amd();
    let on_wine = crate::host::on_wine();
    if !empty_tlas_fallback_enabled_for(parse_empty_tlas_fallback_env(), is_amd, on_wine) {
        tracing::info!(
            is_amd,
            on_wine,
            "host ray tracing: empty-TLAS fallback skipped (Windows AMD RT-off guard; LARP_EMPTY_TLAS_FALLBACK=1 overrides)"
        );
        return None;
    }
    let tier = query_dxr_tier(&host.device);
    TIER.store(tier as u64, Ordering::Relaxed);
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        tracing::info!(
            tier = format_args!("{}.{}", tier / 10, tier % 10),
            "host ray tracing: empty-TLAS fallback skipped (GPU below DXR 1.1)"
        );
        return None;
    }
    let device5 = host.device.cast::<ID3D12Device5>().ok()?;
    let empty = make_empty_with(host, &device5, false)?.0;
    let pool = committed_buffer(
        host,
        FALLBACK_POOL_BYTES,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing fallback positions pool",
    )?;
    crate::host::name(&pool, || "host ray tracing: fallback positions pool".into());
    let counts_bytes = u64::from(COUNTS_DWORDS) * 4;
    let counts = committed_buffer(
        host,
        counts_bytes,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        "ray tracing fallback counts",
    )?;
    crate::host::name(&counts, || "host ray tracing: fallback counts".into());
    // SAFETY: live buffers owned by `EmptyFallback` for the process lifetime.
    let (empty_gpu, pool_gpu, counts_gpu) = unsafe {
        (
            empty.GetGPUVirtualAddress(),
            pool.GetGPUVirtualAddress(),
            counts.GetGPUVirtualAddress(),
        )
    };
    tracing::info!(
        tier = format_args!("{}.{}", tier / 10, tier % 10),
        pool_bytes = FALLBACK_POOL_BYTES,
        counts_bytes,
        "host ray tracing: empty-TLAS fallback active (ray-query shaders bound to empty structure)"
    );
    Some(EmptyFallback {
        empty,
        empty_gpu,
        pool,
        pool_gpu,
        counts,
        counts_gpu,
    })
}

/// Pure policy helpers for RDNA 2 / Radeon RT workarounds (`W16A-1`, `01-vodka d3f3e83`
/// `#4979`, `62-linkoarts 8c73a0357` `#4910`; `W16A-10`, `01-vodka c7ea370` `#3699`).
fn parse_rt_bool_override(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => Some(false),
        Some("1" | "on" | "true" | "yes") => Some(true),
        _ => None,
    }
}

fn order_position_copies_for(raw: Option<&str>, rdna2: bool, nvidia_wine: bool) -> bool {
    // Workaround #4910 can hang RDNA 3 and RDNA 4 (#4979), so scope default ON to RDNA 2 + NVIDIA/Wine.
    parse_rt_bool_override(raw).unwrap_or(nvidia_wine || rdna2)
}

fn rt_max_concurrent_builds_for(raw: Option<&str>, rdna2: bool) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(if rdna2 { 4 } else { 0 })
}

fn stage_post_build_in_vram_for(raw: Option<&str>, rdna2: bool, nvidia_wine: bool) -> bool {
    // Strictly RDNA 2 by default (#4979); NVIDIA Wine may supply full sizes on CPU.
    parse_rt_bool_override(raw).unwrap_or(rdna2 && !nvidia_wine)
}

fn full_tlas_builds_for(raw: Option<&str>, is_amd: bool) -> bool {
    parse_rt_bool_override(raw).unwrap_or(is_amd)
}

/// A stale update-sized range cannot service a full TLAS build; only divert to private
/// scratch for aligned, non-zero short ranges when full TLAS rebuilds are active (`#3699`).
#[cfg_attr(not(test), allow(dead_code))]
fn private_tlas_scratch(full_tlas: bool, gpu: u64, range: u64, need: u64) -> bool {
    full_tlas && gpu != 0 && gpu.is_multiple_of(256) && range < need
}

fn update_scratch(full_tlas: bool, full: u64, update: u64) -> u64 {
    if full_tlas { update.max(full) } else { update }
}

/// Whether builds wait for position copies via an extra UAV barrier
/// (`02-larpcity #6204`, `62-linkoarts #4910`, scoped to RDNA 2 + NVIDIA/Wine by `01-vodka #4979`).
fn barrier_after_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let h = host();
        let rdna2 = h.is_some_and(|h| h.is_amd_rdna2());
        let nvidia_wine = crate::host::on_wine() && h.is_some_and(|h| h.is_discrete_nvidia());
        let raw = std::env::var("LARP_RT_ORDER_POSITION_COPIES").ok();
        let on = order_position_copies_for(raw.as_deref(), rdna2, nvidia_wine);
        if on {
            tracing::info!(
                rdna2,
                nvidia_wine,
                "host ray tracing: builds wait for position copies (LARP_RT_ORDER_POSITION_COPIES=0 disables, #4910/#4979/#6204)"
            );
        }
        on
    })
}

fn rt_max_concurrent_builds() -> u32 {
    static LIMIT: OnceLock<u32> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let rdna2 = host().is_some_and(|h| h.is_amd_rdna2());
        let raw = std::env::var("LARP_RT_MAX_BATCH").ok();
        let limit = rt_max_concurrent_builds_for(raw.as_deref(), rdna2);
        if limit > 0 {
            tracing::info!(
                limit,
                rdna2,
                "host ray tracing: capping independent concurrent builds between barriers (LARP_RT_MAX_BATCH=0 removes cap, #4910/#4979)"
            );
        }
        limit
    })
}

fn stage_post_build_in_vram() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let h = host();
        let rdna2 = h.is_some_and(|h| h.is_amd_rdna2());
        let nvidia_wine = crate::host::on_wine() && h.is_some_and(|h| h.is_discrete_nvidia());
        let raw = std::env::var("LARP_RT_STAGE_POST_BUILD").ok();
        let on = stage_post_build_in_vram_for(raw.as_deref(), rdna2, nvidia_wine);
        if on {
            tracing::info!(
                rdna2,
                nvidia_wine,
                "host ray tracing: staging post-build size queries in VRAM with 64 KiB zero prefix (LARP_RT_STAGE_POST_BUILD=0 disables, #4979)"
            );
        }
        on
    })
}

fn full_tlas_builds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let is_amd = host().is_some_and(|h| h.is_amd());
        let raw = std::env::var("LARP_RT_FULL_TLAS").ok();
        let on = full_tlas_builds_for(raw.as_deref(), is_amd);
        if on {
            tracing::info!(
                is_amd,
                "host ray tracing: forcing full TLAS rebuilds instead of PERFORM_UPDATE refits (LARP_RT_FULL_TLAS=0 disables, #3699)"
            );
        }
        on
    })
}

fn make_ready() -> Option<Ready> {
    let _zone = larp_tracy::zone!("ray tracing: set-up");
    let host = host()?;
    let asked_hw_rt = parse_hw_rt_env();
    let rdna2 = host.is_amd_rdna2();
    if !hw_rt_enabled_for(asked_hw_rt, rdna2) {
        if asked_hw_rt.is_none() && rdna2 {
            tracing::info!(
                "host ray tracing: off by default on AMD RX 6000 (RDNA 2) to prevent device loss; LARP_HW_RT=1 overrides"
            );
        } else {
            tracing::info!("host ray tracing: off (LARP_HW_RT=0)");
        }
        DISABLED.store(true, Ordering::Release);
        let _ = EMPTY_FALLBACK.get_or_init(|| make_empty_fallback(host));
        return None;
    }
    let tier = query_dxr_tier(&host.device);
    TIER.store(tier as u64, Ordering::Relaxed);
    tracing::info!(tier = format_args!("{}.{}", tier / 10, tier % 10), "host ray tracing: the device's ray-tracing tier");
    // `ptlas::note_device` stays gated off (`driver_supports_ptlas = false`) until
    // Agility SDK 1.722+ PTLAS headers (`GetRTASOperationPrebuildInfo` /
    // `ExecuteIndirectRTASOperations`) are vendored (`V7-A5`).
    ptlas::note_device(crate::hostcaps::of(&host.device).rt_tier, false);
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        tracing::warn!("host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)");
        DISABLED.store(true, Ordering::Release);
        return None;
    }
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let decode = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT)?;
    let positions = pass(&host.device, "quantised positions", POSITIONS, &DECODE_ROOT)?;
    let mega = megakernel::Megakernels::make(&host.device);
    let size = pool_bytes();
    let Some(copies) = make_copies(&host.device, size) else {
        tracing::warn!(
            mb = size >> 20,
            "host ray tracing: the positions' pool or passes could not be made (its size: LARP_RT_POSITIONS_MB)"
        );
        return None;
    };
    tracing::info!(mb = size >> 20, "host ray tracing: on, the triangles' positions are copied into a pool");
    let dwords = COUNTS_DWORDS;
    #[cfg(feature = "diagnostics")]
    let (counts, data) = {
        let (counts, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, u64::from(dwords) * 4)?;
        // SAFETY: the mapping of a buffer of that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, dwords as usize * 4) };
        (counts, data)
    };
    #[cfg(not(feature = "diagnostics"))]
    let counts = host.uav_buffer(crate::hostmem::Pool::RayTracing, u64::from(dwords) * 4)?;
    crate::host::name(&counts, || "host ray tracing counts".into());
    let (empty, empty_size) = make_empty(host, &device)?;
    // SAFETY: live buffers owned by `Ready` for the process lifetime.
    let empty_gpu = unsafe { empty.GetGPUVirtualAddress() };
    let counts_gpu = unsafe { counts.GetGPUVirtualAddress() };
    Some(Ready {
        device,
        decode,
        positions,
        mega,
        empty,
        empty_gpu,
        empty_size,
        counts,
        counts_gpu,
        #[cfg(feature = "diagnostics")]
        counts_data: data as usize,
        copies,
    })
}

/// The pool (in unordered access for good: it is written on some lists and read on others,
/// on both queues, and no list knows at its recording what state another left it in; a buffer
/// is promoted to it from the common state at its first use in a list) and its passes. The
/// pool is a reserved buffer ([`Sparse`], chunks of [`POOL_CHUNK`]): a run uses what its
/// triangles need of it, and its offsets stay where they are. Where one cannot be made it is
/// made whole.
/// `LARP_PIX=1` (`49-sousa-larp bf612ec`): PIX GPU Capturer rejects reserved/sparse
/// acceleration structure buffers; fall back to committed whole buffers when enabled.
fn pix_capture_mode_for(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn pix_capture_mode() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = pix_capture_mode_for(std::env::var("LARP_PIX").ok().as_deref());
        if on {
            tracing::info!("LARP_PIX=1: disabling reserved/sparse RTAS buffers for PIX GPU capture compatibility");
        }
        on
    })
}

fn make_copies(device: &ID3D12Device, size: u64) -> Option<Copies> {
    let triangles = pass(device, "triangle positions", TRIANGLES, &TRIANGLES_ROOT)?;
    let copy = pass(device, "copies of positions", COPY, &COPY_ROOT)?;
    let instances = pass(device, "instances with their copies", INSTANCES, &INSTANCES_ROOT)?;
    const WHAT: &str = "ray tracing positions' pool";
    let sparse = if pix_capture_mode() {
        None
    } else {
        Sparse::new(size, POOL_CHUNK, D3D12_RESOURCE_STATE_COMMON, Class::Positions)
    };
    let pool = match &sparse {
        Some(s) => {
            crate::host::note_buffer(WHAT, s.resource(), size);
            s.resource().clone()
        }
        None => {
            crate::sparse::whole(Class::Positions);
            buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WHAT)?
        }
    };
    crate::host::name(&pool, || "host ray tracing: the positions' pool".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.GetGPUVirtualAddress() };
    *ranges() = Some(Pool::new(size, sparse));
    Some(Copies { _pool: pool, gpu, pool_bytes: size, triangles, copy, instances })
}

/// The first dwords of the counts buffer: the sites' counters, the instance misses, then the
/// samples of the committed hits (`larp_shader::emit::sites::SAMPLES_AT`).
const COUNT_DWORDS: u32 = larp_shader::emit::sites::SAMPLES_AT + larp_shader::emit::sites::SAMPLES;

/// The counts buffer has [`POSITION_COUNTS`] dwords from here: what a
/// replacement that reads positions counts (`shaders/replace/README.md`, "Ray tracing"): per
/// block b (0 to 3) at 3b lanes at the block's position test, lanes with positions, normals of
/// length 0; at 12 lanes at the facing test, lanes passing it. The replacement writes them at
/// byte 4 x this (34000), which its sources state (`RT_COUNTS_AT`); the dwords between
/// [`COUNT_DWORDS`] and it are unused.
pub(crate) const POSITION_COUNTS_AT: u32 = 34000 / 4;
const POSITION_COUNTS: u32 = 16;
const _: () = assert!(COUNT_DWORDS <= POSITION_COUNTS_AT);

/// Dwords of the counts buffer.
const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;

// ---- the pool ----

/// A range of the pool: a bottom level's copy of its triangles' positions, or a top level's
/// instance array. Its bytes go back to the pool when the last holder lets it go: the host
/// structure it belongs to, the top levels built while it was alive, and each list that wrote
/// or bound it (until that list is reset), as for a structure's buffer. Those are every list
/// that names its bytes (a pass that writes it, a copy from or into it, a bind of the top level
/// whose array it is or whose instances' copies it holds), so the range holds the span of its
/// bytes in a reserved pool ([`Span`]): they are mapped while it lives. A pass writes a copy or
/// an array before anything reads it, so a chunk mapped anew holds nothing that is read.
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of each geometry, dword
/// G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, its three vertices' float3 in
/// the order of its indices, after the geometry's Transform3x4 (the bottom level's space). An
/// array: one dword an instance, in the top level's instance order: the pool offset of the
/// copy of the bottom level the instance names, or [`NONE`].
pub(crate) struct Range {
    at: u64,
    len: u64,
    /// A copy's triangles; 0 for an array.
    triangles: u64,
    array: bool,
    /// Its bytes' memory in a reserved pool ([`allocate`]); `None` in a whole one.
    span: Option<Span>,
    /// Number of live [`Structure`] owners referencing this range (separates COW
    /// multi-structure sharing from read-only keep-alive clones in `Live`/TLASes/lists).
    owners: std::sync::atomic::AtomicUsize,
    /// Monotonic `scene_graph` `copy_offsets_id` last written into this instance-array
    /// range (`0` = never written or invalidated by GPU `INSTANCES` fallback).
    array_content_id: AtomicU64,
}

/// Exclusive/shared ownership handle of a [`Range`] stored in [`Structure::range`].
pub(super) struct RangeOwner(Arc<Range>);

impl Clone for RangeOwner {
    fn clone(&self) -> Self {
        self.share()
    }
}

impl RangeOwner {
    fn new(range: Arc<Range>) -> Self {
        range.owners.fetch_add(1, Ordering::AcqRel);
        Self(range)
    }

    fn share(&self) -> Self {
        Self::new(self.0.clone())
    }

    pub(super) fn arc(&self) -> Arc<Range> {
        self.0.clone()
    }

    fn as_ptr(&self) -> *const Range {
        Arc::as_ptr(&self.0)
    }

    fn is_exclusive(&self) -> bool {
        self.0.owners.load(Ordering::Acquire) == 1
    }
}

impl std::ops::Deref for RangeOwner {
    type Target = Range;

    fn deref(&self) -> &Range {
        &self.0
    }
}

impl Drop for RangeOwner {
    fn drop(&mut self) {
        self.0.owners.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            p.give(self);
        }
    }
}

/// Free runs of a range of bytes, taken best-fit-by-size (tie-broken by lowest offset):
/// `by_offset` coalesces adjacent freed runs in O(log N) and `by_size` serves `take(len)`
/// in O(log N) instead of linear-scanning every free run (`43.1M` PGO steps -> `<1M`).
struct Runs {
    by_offset: BTreeMap<u64, u64>,
    by_size: std::collections::BTreeSet<(u64, u64)>,
}

impl Runs {
    /// `len` bytes, all free.
    fn new(len: u64) -> Runs {
        Runs {
            by_offset: BTreeMap::from([(0, len)]),
            by_size: std::collections::BTreeSet::from([(len, 0)]),
        }
    }

    /// Whether a free run of at least `len` bytes exists without mutating the tree.
    #[inline]
    fn can_fit(&self, len: u64) -> bool {
        self.by_size.range((len, 0)..).next().is_some()
    }

    /// A free run of at least `len` bytes (smallest sufficient run, lowest offset on ties).
    fn take(&mut self, len: u64) -> Option<u64> {
        let &(free, at) = self.by_size.range((len, 0)..).next()?;
        self.by_size.remove(&(free, at));
        self.by_offset.remove(&at);
        if free > len {
            let rem = free - len;
            self.by_offset.insert(at + len, rem);
            self.by_size.insert((rem, at + len));
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.by_offset.range(..at).next_back()
            && before + l == at
        {
            self.by_offset.remove(&before);
            self.by_size.remove(&(l, before));
            from = before;
            n += l;
        }
        if let Some(l) = self.by_offset.remove(&(at + len)) {
            self.by_size.remove(&(l, at + len));
            n += l;
        }
        self.by_offset.insert(from, n);
        self.by_size.insert((n, from));
    }
}

/// The pool's ranges: free ones by offset, and what is in use (for the report).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct Pool {
    size: u64,
    /// The pool's buffer where it is reserved.
    sparse: Option<Arc<Sparse>>,
    free: Runs,
    used: u64,
    most: u64,
    copies: u64,
    copy_bytes: u64,
    triangles: u64,
    arrays: u64,
    array_bytes: u64,
}

impl Pool {
    fn new(size: u64, sparse: Option<Arc<Sparse>>) -> Pool {
        Pool {
            size,
            sparse,
            free: Runs::new(size),
            used: 0,
            most: 0,
            copies: 0,
            copy_bytes: 0,
            triangles: 0,
            arrays: 0,
            array_bytes: 0,
        }
    }

    /// The first free range of `len` bytes (a multiple of 16).
    fn take(&mut self, len: u64, triangles: u64, array: bool) -> Option<Range> {
        let at = self.free.take(len)?;
        self.used += len;
        self.most = self.most.max(self.used);
        if array {
            self.arrays += 1;
            self.array_bytes += len;
        } else {
            self.copies += 1;
            self.copy_bytes += len;
            self.triangles += triangles;
        }
        Some(Range {
            at,
            len,
            triangles,
            array,
            span: None,
            owners: std::sync::atomic::AtomicUsize::new(0),
            array_content_id: AtomicU64::new(0),
        })
    }

    /// `r`'s bytes free again, joined with the free ranges beside them.
    fn give(&mut self, r: &Range) {
        self.free.give(r.at, r.len);
        self.used -= r.len;
        if r.array {
            self.arrays -= 1;
            self.array_bytes -= r.len;
        } else {
            self.copies -= 1;
            self.copy_bytes -= r.len;
            self.triangles -= r.triangles;
        }
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's ranges (taken inside [`map`]'s lock where both are held, never the reverse; the
/// reserved pool's lock, `crate::sparse`, is taken after this one, never before).
fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range of `len` bytes (on 16), or `None` when the pool has no room. In a reserved pool the
/// range takes the span of its bytes now (memory for its chunks that have none): where no heap
/// memory can be had it is refused as with no room.
fn allocate(len: u64, triangles: u64, array: bool) -> Option<Arc<Range>> {
    if let Some(r) = allocate_once(len, triangles, array) {
        return Some(r);
    }
    if !cache::relieve_for(len, cache::RelieveTarget::Pool) {
        return None;
    }
    allocate_once(len, triangles, array)
        .or_else(|| cache::relieve_for(0, cache::RelieveTarget::Pool).then(|| allocate_once(len, triangles, array)).flatten())
}

fn allocate_once(len: u64, triangles: u64, array: bool) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let (taken, sparse) = {
        let mut p = ranges();
        let p = p.as_mut()?;
        (p.take(len, triangles, array), p.sparse.clone())
    };
    // (a range refused here drops, outside the pool's lock, and gives its bytes back)
    let r = taken.and_then(|mut r| {
        if let Some(s) = &sparse {
            r.span = Some(s.span(r.at, r.len)?);
        }
        Some(Arc::new(r))
    });
    if r.is_none() {
        POS[if array { X_ARRAYS_REFUSED } else { X_REFUSED }].fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The triangles of a geometry as the host builds it (D3D12's primitive indices run below it).
fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, with their triangles.
fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (4 * (geometries.len() as u64 + 2) + 36 * triangles, triangles)
}

/// Positions' counts ([`POS`]): copies written (and of them in their own range again), their
/// triangles, copies refused (no room), copies of a copy, instance arrays written, arrays
/// refused (no room: the top level gets no host structure), and (diagnostics builds, counted
/// on the CPU from the instance descriptions the call read) instances whose bottom level has a
/// copy and instances whose bottom level has a host structure without one.
const X_WRITTEN: usize = 0;
const X_IN_PLACE: usize = 1;
const X_TRIANGLES: usize = 2;
const X_REFUSED: usize = 3;
const X_COPIED: usize = 4;
const X_ARRAYS: usize = 5;
const X_ARRAYS_REFUSED: usize = 6;
#[cfg(feature = "diagnostics")]
const X_WITH: usize = 7;
#[cfg(feature = "diagnostics")]
const X_WITHOUT: usize = 8;
/// Instance arrays made anew at another place for a top level that had one ([`instance_array`]).
const X_ARRAYS_MOVED: usize = 9;
static POS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Opt-in AMD BLAS->barrier->TLAS guard (`W14A-15`, `05-larp-dilih`, Bucket 3 audit `V7-A7e`).
/// Default OFF (`LARP_RT_TLAS_GUARD=1` forces an explicit barrier before TLAS builds
/// after BLAS builds or position writes). Note: RDNA 2 position-copy ordering is now
/// handled separately and default-ON via `LARP_RT_ORDER_POSITION_COPIES` (`#4910`/`#4979`).
static TLAS_GUARD_BARRIERS: AtomicU64 = AtomicU64::new(0);

fn parse_rt_tlas_guard(raw: Option<&str>) -> bool {
    matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes"))
}

fn rt_tlas_guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_rt_tlas_guard(std::env::var("LARP_RT_TLAS_GUARD").ok().as_deref());
        if on {
            tracing::info!("host ray tracing: BLAS->barrier->TLAS guard enabled (LARP_RT_TLAS_GUARD=1)");
        }
        on
    })
}

/// Default ON (`LARP_RT_STABLE_TOPS=0` disables): seeds newly allocated TLAS-eligible
/// structure blocks with a clone of the empty TLAS so early readers never trace unbuilt
/// memory (`W14A-13`, `67-moist-larp` `bc1e75d2`).
fn parse_rt_stable_tops(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn rt_stable_tops() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_rt_stable_tops(std::env::var("LARP_RT_STABLE_TOPS").ok().as_deref()))
}

/// The empty top level, built on a list of ours and run now.
fn make_empty(host: &'static crate::host::Host, device: &ID3D12Device5) -> Option<(ID3D12Resource, u64)> {
    make_empty_with(host, device, true)
}

/// Builds a 0-instance empty top-level acceleration structure. When `placed` is false
/// (lightweight RT-off fallback, `14-minixs ccf6498`), allocates committed buffers directly
/// and executes on a self-contained one-shot queue to avoid creating a 128 MiB `heaps` pool
/// or re-entering `Host::new_list()` / `Host::execute()`.
fn make_empty_with(
    host: &'static crate::host::Host,
    device: &ID3D12Device5,
    placed: bool,
) -> Option<(ID3D12Resource, u64)> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs, no descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let structure = if placed {
        buffer_in(
            crate::heaps::Kind::CardPinned,
            info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            "ray tracing structure",
        )?
    } else {
        committed_buffer(
            host,
            info.ResultDataMaxSizeInBytes,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            "ray tracing structure",
        )?
    };
    let scratch = if placed {
        buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing scratch")?
    } else {
        committed_buffer(
            host,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ray tracing scratch",
        )?
    };
    crate::host::name(&structure, || "host ray tracing: the empty top level".into());
    if placed {
        let list = host.new_list().ok()?;
        let l4 = list.list.cast::<ID3D12GraphicsCommandList4>().ok()?;
        list.mark_gpu_work();
        list.note_rt_write();
        // SAFETY: an open list of ours and live buffers.
        unsafe {
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
                Inputs: inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            };
            l4.BuildRaytracingAccelerationStructure(&desc, None);
        }
        list.keep(&scratch);
        list.close();
        host.execute(&[&list]);
    } else {
        build_empty_tlas_sync(&host.device, &structure, &scratch, &inputs)?;
    }
    Some((structure, info.ResultDataMaxSizeInBytes))
}

/// Builds an empty top-level acceleration structure on a self-contained one-shot direct queue
/// and waits for GPU completion before returning (`scratch` stays alive across the wait).
fn build_empty_tlas_sync(
    device: &ID3D12Device,
    structure: &ID3D12Resource,
    scratch: &ID3D12Resource,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) -> Option<()> {
    struct EventHandle(windows::Win32::Foundation::HANDLE);
    impl Drop for EventHandle {
        fn drop(&mut self) {
            // SAFETY: valid event handle returned by `CreateEventW`.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }

    // SAFETY: self-contained one-shot queue/allocator/list/fence on a live device; `scratch`
    // outlives `WaitForSingleObject`.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .ok()?;
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .ok()?;
        let list: ID3D12GraphicsCommandList4 = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .ok()?;
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
            Inputs: *inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        list.BuildRaytracingAccelerationStructure(&desc, None);
        list.Close().ok()?;
        let raw_list: ID3D12CommandList = list.cast().ok()?;
        queue.ExecuteCommandLists(&[Some(raw_list)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        let event = EventHandle(
            windows::Win32::System::Threading::CreateEventW(None, false, false, None).ok()?,
        );
        fence.SetEventOnCompletion(1, event.0).ok()?;
        queue.Signal(&fence, 1).ok()?;
        let wait = windows::Win32::System::Threading::WaitForSingleObject(
            event.0,
            windows::Win32::System::Threading::INFINITE,
        );
        (wait == windows::Win32::Foundation::WAIT_OBJECT_0).then_some(())
    }
}

/// Bounded free-list of recycled `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`
/// transient buffers (used for RT build scratch, which never leaves UAV state)
/// so repeated BVH builds reuse existing `ID3D12Resource`s instead of calling
/// `CreatePlacedResource` every frame.
struct RecycledUav {
    resource: Option<ID3D12Resource>,
    cap: u64,
    drain_gen: u64,
}
// SAFETY: `ID3D12Resource` is free-threaded.
unsafe impl Send for RecycledUav {}
// SAFETY: `ID3D12Resource` is free-threaded and `Drop` requires `&mut self`.
unsafe impl Sync for RecycledUav {}

struct TransientUavPool {
    items: Vec<(u64, ID3D12Resource)>,
    total_bytes: u64,
}

/// Generation counter incremented on every `trim_pools()`/`trim_pools_try()`
/// drain so late buffer returns sampled before a pressure drain are dropped
/// instead of refilling the emptied pool (`W23A-14`, ref `11-larp-rtx 06f656dc`).
static TRANSIENT_UAV_DRAINS: AtomicU64 = AtomicU64::new(0);
static TRANSIENT_RT_IO_DRAINS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn return_allowed(sampled_gen: u64, current_gen: u64) -> bool {
    sampled_gen == current_gen
}

const TRANSIENT_UAV_MAX_ITEMS: usize = 16;
const TRANSIENT_UAV_MAX_BYTES_LOW: u64 = 32 << 20;
const TRANSIENT_UAV_MAX_BYTES: u64 = 64 << 20;
const TRANSIENT_UAV_MAX_BYTES_HIGH: u64 = 128 << 20;
const TRANSIENT_UAV_MAX_BYTES_ULTRA: u64 = 256 << 20;

/// Whether RT transient scratch & IO buffer pooling is active (`LARP_RT_TRANSIENT_POOL`,
/// default ON; `0`/`off`/`false`/`no` disables for A/B testing or minimal idle footprint).
#[inline]
fn transient_pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_TRANSIENT_POOL")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn transient_uav_max_bytes_for(low_vram: bool, adapter_vram: u64) -> u64 {
    if low_vram {
        TRANSIENT_UAV_MAX_BYTES_LOW
    } else if adapter_vram > (20 << 30) {
        TRANSIENT_UAV_MAX_BYTES_ULTRA
    } else if adapter_vram > (13 << 30) {
        TRANSIENT_UAV_MAX_BYTES_HIGH
    } else {
        TRANSIENT_UAV_MAX_BYTES
    }
}

static TRANSIENT_UAV_POOL: Mutex<TransientUavPool> = Mutex::new(TransientUavPool {
    items: Vec::new(),
    total_bytes: 0,
});

impl Drop for RecycledUav {
    fn drop(&mut self) {
        let Some(res) = self.resource.take() else { return };
        if !transient_pool_enabled() {
            return;
        }
        let vram = host().map_or(0, |h| h.adapter_memory());
        let limit = transient_uav_max_bytes_for(crate::cardmem::low_vram(), vram);
        let mut pool = TRANSIENT_UAV_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if !return_allowed(self.drain_gen, TRANSIENT_UAV_DRAINS.load(Ordering::Acquire)) {
            return;
        }
        if pool.items.len() < TRANSIENT_UAV_MAX_ITEMS
            && pool.total_bytes.saturating_add(self.cap) <= limit
        {
            pool.total_bytes += self.cap;
            pool.items.push((self.cap, res));
        }
    }
}

fn take_transient_uav(size: u64, what: &'static str) -> Option<(ID3D12Resource, RecycledUav)> {
    let need = size.max(256).next_multiple_of(256);
    let pooled = transient_pool_enabled();
    let drain_gen = TRANSIENT_UAV_DRAINS.load(Ordering::Acquire);
    if pooled {
        let mut pool = TRANSIENT_UAV_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let best = pool
            .items
            .iter()
            .enumerate()
            .filter(|(_, (cap, _))| *cap >= need && *cap <= need.saturating_mul(4).max(512 << 10))
            .min_by_key(|(_, (cap, _))| *cap)
            .map(|(idx, _)| idx);
        if let Some(idx) = best {
            let (cap, res) = pool.items.swap_remove(idx);
            pool.total_bytes = pool.total_bytes.saturating_sub(cap);
            return Some((res.clone(), RecycledUav { resource: Some(res), cap, drain_gen }));
        }
    }
    let cap = if pooled {
        need.next_power_of_two().max(64 << 10)
    } else {
        need.next_multiple_of(64 << 10)
    };
    let res = buffer(cap, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, what)?;
    Some((res.clone(), RecycledUav { resource: Some(res), cap, drain_gen }))
}

/// Bounded free-list of recycled RT compute-output buffers (`decoded inputs` and
/// `TLAS instances`) that start in `UNORDERED_ACCESS` and transition to
/// `NON_PIXEL_SHADER_RESOURCE` for the acceleration structure build. Tracking
/// each buffer's resting state lets reuse emit a single `NPRS -> UAV` barrier
/// instead of calling `CreatePlacedResource` + COM `Release` ~26 times/frame.
struct RecycledRtIo {
    resource: Option<ID3D12Resource>,
    cap: u64,
    state: D3D12_RESOURCE_STATES,
    drain_gen: u64,
}
// SAFETY: `ID3D12Resource` is free-threaded.
unsafe impl Send for RecycledRtIo {}

struct TransientRtIoPool {
    items: Vec<(u64, ID3D12Resource, D3D12_RESOURCE_STATES)>,
    total_bytes: u64,
}

const TRANSIENT_RT_IO_MAX_ITEMS: usize = 20;
const TRANSIENT_RT_IO_MAX_BYTES: u64 = 24 << 20;

static TRANSIENT_RT_IO_POOL: Mutex<TransientRtIoPool> = Mutex::new(TransientRtIoPool {
    items: Vec::new(),
    total_bytes: 0,
});

impl Drop for RecycledRtIo {
    fn drop(&mut self) {
        let Some(res) = self.resource.take() else { return };
        if !transient_pool_enabled() {
            return;
        }
        let mut pool = TRANSIENT_RT_IO_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if !return_allowed(self.drain_gen, TRANSIENT_RT_IO_DRAINS.load(Ordering::Acquire)) {
            return;
        }
        if pool.items.len() < TRANSIENT_RT_IO_MAX_ITEMS
            && pool.total_bytes.saturating_add(self.cap) <= TRANSIENT_RT_IO_MAX_BYTES
        {
            pool.total_bytes += self.cap;
            pool.items.push((self.cap, res, self.state));
        }
    }
}

/// Takes a pooled RT compute-output buffer of at least `size` bytes, returning
/// `(resource, guard, initial_state)`. Callers that transition the buffer from
/// `UNORDERED_ACCESS` to `NON_PIXEL_SHADER_RESOURCE` update `guard.state` so
/// its next reuse transitions cleanly back to `UNORDERED_ACCESS`.
fn take_transient_rt_io(
    size: u64,
    what: &'static str,
) -> Option<(ID3D12Resource, RecycledRtIo, D3D12_RESOURCE_STATES)> {
    let need = size.max(256).next_multiple_of(256);
    let pooled = transient_pool_enabled();
    let drain_gen = TRANSIENT_RT_IO_DRAINS.load(Ordering::Acquire);
    if pooled {
        let mut pool = TRANSIENT_RT_IO_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let best = pool
            .items
            .iter()
            .enumerate()
            .filter(|(_, (cap, _, _))| *cap >= need && *cap <= need.saturating_mul(4).max(512 << 10))
            .min_by_key(|(_, (cap, _, _))| *cap)
            .map(|(idx, _)| idx);
        if let Some(idx) = best {
            let (cap, res, state) = pool.items.swap_remove(idx);
            pool.total_bytes = pool.total_bytes.saturating_sub(cap);
            return Some((res.clone(), RecycledRtIo { resource: Some(res), cap, state, drain_gen }, state));
        }
    }
    let cap = if pooled {
        need.next_power_of_two().max(64 << 10)
    } else {
        need.next_multiple_of(64 << 10)
    };
    let init_state = D3D12_RESOURCE_STATE_COMMON;
    let res = buffer(cap, init_state, what)?;
    Some((
        res.clone(),
        RecycledRtIo { resource: Some(res), cap, state: init_state, drain_gen },
        init_state,
    ))
}

/// Drains cached idle RT transient scratch & IO buffers, returning freed bytes.
pub(crate) fn trim_pools() -> u64 {
    wait_async_record_all();
    let (uav_items, uav_bytes) = {
        let mut pool = TRANSIENT_UAV_POOL.lock().unwrap_or_else(|e| e.into_inner());
        TRANSIENT_UAV_DRAINS.fetch_add(1, Ordering::Release);
        let bytes = pool.total_bytes;
        pool.total_bytes = 0;
        (std::mem::take(&mut pool.items), bytes)
    };
    let (io_items, io_bytes) = {
        let mut pool = TRANSIENT_RT_IO_POOL.lock().unwrap_or_else(|e| e.into_inner());
        TRANSIENT_RT_IO_DRAINS.fetch_add(1, Ordering::Release);
        let bytes = pool.total_bytes;
        pool.total_bytes = 0;
        (std::mem::take(&mut pool.items), bytes)
    };
    let (post_items, post_bytes) = {
        let mut pool = POST_BUILD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let bytes = pool.total_bytes;
        pool.total_bytes = 0;
        (std::mem::take(&mut pool.items), bytes)
    };
    let (live_items, live_bytes) = {
        let mut pool = LIVE_SLAB_FREE.lock().unwrap_or_else(|e| e.into_inner());
        let bytes: u64 = pool.iter().map(|s| s.cap).sum();
        (std::mem::take(&mut *pool), bytes)
    };
    let (staging_items, staging_bytes) = {
        let mut s = staging_slabs();
        let empty_ids: Vec<u64> = s.by_id.iter().filter(|(_, b)| b.used == 0).map(|(&id, _)| id).collect();
        let mut items = Vec::with_capacity(empty_ids.len());
        let mut bytes = 0u64;
        for id in empty_ids {
            if let Some(b) = s.by_id.remove(&id) {
                bytes += b.len;
                items.push(b.resource);
            }
        }
        (items, bytes)
    };
    drop(uav_items);
    drop(io_items);
    drop(post_items);
    for slab in live_items {
        crate::host::retire_as(crate::host::Retiring::RtPrebuilt, slab.cap, slab.resource);
    }
    if !staging_items.is_empty() {
        C[C_SLABS_RELEASED].fetch_add(staging_items.len() as u64, Ordering::Relaxed);
        for res in staging_items {
            crate::host::retire_as(crate::host::Retiring::RtPrebuilt, 0, res);
        }
    }
    uav_bytes + io_bytes + post_bytes + live_bytes + staging_bytes
}

/// Relieves RT transient pools (and inactive BLAS struct cache if still over
/// budget) under WDDM VRAM pressure (`P6C` + `P8E`). Returns freed pool bytes.
pub(crate) fn trim_for_vram_pressure(over_bytes: u64) -> u64 {
    let freed = trim_pools();
    if freed < over_bytes {
        cache::relieve(over_bytes - freed);
    }
    freed
}

/// Deadlock-safe non-blocking variant of [`trim_pools`] for `cardmem::trim::run_urgent_pass`
/// and OOM recovery: never calls `wait_async_record_all()` and uses `try_lock()` on every
/// pool mutex so callers holding `SPARSE` or other locks cannot AB-BA deadlock against
/// `larp-rt-record`. Only drains *unused idle* cached buffers.
pub(crate) fn trim_pools_try() -> u64 {
    let (uav_items, uav_bytes) = TRANSIENT_UAV_POOL
        .try_lock()
        .map(|mut pool| {
            TRANSIENT_UAV_DRAINS.fetch_add(1, Ordering::Release);
            let bytes = pool.total_bytes;
            pool.total_bytes = 0;
            (std::mem::take(&mut pool.items), bytes)
        })
        .unwrap_or_default();
    let (io_items, io_bytes) = TRANSIENT_RT_IO_POOL
        .try_lock()
        .map(|mut pool| {
            TRANSIENT_RT_IO_DRAINS.fetch_add(1, Ordering::Release);
            let bytes = pool.total_bytes;
            pool.total_bytes = 0;
            (std::mem::take(&mut pool.items), bytes)
        })
        .unwrap_or_default();
    let (post_items, post_bytes) = POST_BUILD_POOL
        .try_lock()
        .map(|mut pool| {
            let bytes = pool.total_bytes;
            pool.total_bytes = 0;
            (std::mem::take(&mut pool.items), bytes)
        })
        .unwrap_or_default();
    let (live_items, live_bytes) = LIVE_SLAB_FREE
        .try_lock()
        .map(|mut pool| {
            let bytes: u64 = pool.iter().map(|s| s.cap).sum();
            (std::mem::take(&mut *pool), bytes)
        })
        .unwrap_or_default();
    let (staging_items, staging_bytes) = STAGING_SLABS
        .try_lock()
        .map(|mut s| {
            let empty_ids: Vec<u64> =
                s.by_id.iter().filter(|(_, b)| b.used == 0).map(|(&id, _)| id).collect();
            let mut items = Vec::with_capacity(empty_ids.len());
            let mut bytes = 0u64;
            for id in empty_ids {
                if let Some(b) = s.by_id.remove(&id) {
                    bytes += b.len;
                    items.push(b.resource);
                }
            }
            (items, bytes)
        })
        .unwrap_or_default();
    drop(uav_items);
    drop(io_items);
    drop(post_items);
    for slab in live_items {
        crate::host::retire_as(crate::host::Retiring::RtPrebuilt, slab.cap, slab.resource);
    }
    if !staging_items.is_empty() {
        C[C_SLABS_RELEASED].fetch_add(staging_items.len() as u64, Ordering::Relaxed);
        for res in staging_items {
            crate::host::retire_as(crate::host::Retiring::RtPrebuilt, 0, res);
        }
    }
    uav_bytes + io_bytes + post_bytes + live_bytes + staging_bytes
}

/// Deadlock-safe non-blocking variant of [`trim_for_vram_pressure`] for
/// `cardmem::trim::run_urgent_pass`.
pub(crate) fn trim_for_vram_pressure_try(over_bytes: u64) -> u64 {
    let freed = trim_pools_try();
    if freed < over_bytes {
        cache::relieve(over_bytes - freed);
    }
    freed
}

/// A device-local transient buffer that shaders may write, starting in `state`; `what` it is for,
/// as `crate::host::note_buffer` logs it. Counted as ray tracing's (`crate::hostmem`): every
/// caller is.
#[track_caller]
fn buffer(size: u64, state: D3D12_RESOURCE_STATES, what: &'static str) -> Option<ID3D12Resource> {
    buffer_in(crate::heaps::Kind::CardTransient, size, state, what)
}

/// Returns `(use_enhanced_create, resource_flags)` for an RT device-local buffer (`V4-A14`).
/// Under enhanced barriers, acceleration-structure buffers created via `ID3D12Device10`
/// (`CreatePlacedResource2` / `CreateCommittedResource3` with `D3D12_BARRIER_LAYOUT_UNDEFINED`)
/// carry `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`
/// so enhanced `ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_*` barriers and RTAS build/copy ops
/// satisfy D3D12 debug layer validation (`id=1332`).
#[inline]
fn rtas_buffer_flags(state: D3D12_RESOURCE_STATES, enhanced: bool) -> (bool, D3D12_RESOURCE_FLAGS) {
    if enhanced && state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE {
        (
            true,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        )
    } else {
        (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    }
}

#[track_caller]
fn buffer_in(
    kind: crate::heaps::Kind,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    what: &'static str,
) -> Option<ID3D12Resource> {
    buffer_in_tracked(kind, size, state, what).map(|(r, _)| r)
}

/// Like [`buffer_in`], also returning `true` when the buffer is a standalone
/// committed default-heap resource (never a placed resource inside a shared heap
/// and never a shader-visible descriptor heap), so cold-BLAS residency demotion
/// (`NS3-7.5`) only calls `SetResidencyPriority` on committed BLAS slabs.
#[track_caller]
fn buffer_in_tracked(
    kind: crate::heaps::Kind,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    what: &'static str,
) -> Option<(ID3D12Resource, bool)> {
    let host = host()?;
    let state = crate::heaps::placed_buffer_initial_state(kind, state);
    let width = size.max(256).next_multiple_of(256);
    let (use_enhanced_rtas, rtas_flags) = rtas_buffer_flags(state, enhanced_barriers());
    if use_enhanced_rtas {
        if let Some(made) = crate::heaps::buffer_enhanced(
            &host.device,
            kind,
            crate::hostmem::Pool::RayTracing,
            width,
            rtas_flags,
        ) {
            crate::host::note_buffer(what, &made, size);
            return Some((made, false));
        }
        if let Ok(device10) = host.device.cast::<ID3D12Device10>() {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc1 = D3D12_RESOURCE_DESC1 {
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
            // SAFETY: plain enhanced-barrier RTAS buffer creation; fails closed to legacy below.
            let r = unsafe {
                device10.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut made,
                )
            };
            if r.is_ok()
                && let Some(b) = made
            {
                crate::residency::set_resource(&host.device, &b, crate::residency::Priority::Critical);
                crate::made::at(what, size);
                crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &b);
                crate::host::note_buffer(what, &b, size);
                return Some((b, true));
            }
        }
    }
    // A piece of a heap of ours (`crate::heaps`): a build writes its
    // structure and uses its scratch as it likes, and the decoded inputs and
    // instance arrays are written before the build reads them.
    if let Some(made) = crate::heaps::buffer(
        &host.device,
        kind,
        crate::hostmem::Pool::RayTracing,
        width,
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        crate::host::note_buffer(what, &made, size);
        return Some((made, false));
    }
    crate::made::at(what, size);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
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
    let r = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    };
    match r {
        Ok(()) => made.map(|b| {
            crate::residency::set_resource(&host.device, &b, crate::residency::Priority::Critical);
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &b);
            crate::host::note_buffer(what, &b, size);
            (b, true)
        }),
        Err(e) => {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

/// A committed zero-initialized default-heap UAV buffer in `state`, honoring
/// enhanced-barrier RTAS flags (`V4-A14`) when creating an acceleration structure.
#[track_caller]
fn committed_buffer(
    host: &crate::host::Host,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    what: &'static str,
) -> Option<ID3D12Resource> {
    let width = size.max(256).next_multiple_of(256);
    let (use_enhanced_rtas, rtas_flags) = rtas_buffer_flags(state, enhanced_barriers());
    if use_enhanced_rtas
        && let Ok(device10) = host.device.cast::<ID3D12Device10>()
    {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc1 = D3D12_RESOURCE_DESC1 {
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
        // SAFETY: plain enhanced-barrier RTAS buffer creation; falls back to legacy below.
        let r = unsafe {
            device10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                None,
                None,
                &mut made,
            )
        };
        if r.is_ok()
            && let Some(b) = made
        {
            crate::made::at(what, size);
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &b);
            crate::host::note_buffer(what, &b, size);
            return Some(b);
        }
    }
    crate::made::at(what, size);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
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
    // SAFETY: plain creation of a committed default-heap buffer (zeroed by D3D12).
    let r = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    };
    match r {
        Ok(()) => made.inspect(|b| {
            crate::residency::set_resource(&host.device, b, crate::residency::Priority::Critical);
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, b);
            crate::host::note_buffer(what, b, size);
        }),
        Err(e) => {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

// ---- counts ----

static TIER: AtomicU64 = AtomicU64::new(0);

const C_BUILDS: usize = 0;
const C_UPDATES: usize = 1;
const C_REHYDRATES: usize = 2;
const C_COPIES: usize = 3;
const C_UPDATE_WITHOUT: usize = 4;
const C_TOPS: usize = 5;
const C_FREED: usize = 6;
const C_FREED_OTHER: usize = 7;
const C_COPY_WITHOUT: usize = 8;
const C_NO_MEMORY: usize = 9;
const C_NO_LIST: usize = 10;
const C_IN_PLACE: usize = 11;
const C_DECODED: usize = 12;
/// Geometries of vertex format 16 decoded, and their vertices.
const C_POSITIONS: usize = 13;
const C_POSITION_VERTICES: usize = 14;
/// The title's build, rehydrate and copy calls.
const C_CALL_BUILDS: usize = 15;
const C_CALL_REHYDRATES: usize = 16;
const C_CALL_COPIES: usize = 17;
/// Copies in the compacting mode made as host compactions, and their bytes before
/// and after; such copies made as clones because the source was built without
/// ALLOW_COMPACTION, or because its compacted size was not read back yet; copies of a mode
/// other than clone and compact (made as clones).
const C_COMPACTED: usize = 18;
const C_COMPACTED_FROM: usize = 19;
const C_COMPACTED_TO: usize = 20;
const C_COMPACT_UNFLAGGED: usize = 21;
const C_COMPACT_UNREAD: usize = 22;
const C_COPY_OTHER_MODE: usize = 23;
/// The title's post-build asks for a compacted size, the ones given (copied into
/// its destination), the ones of a structure built without ALLOW_COMPACTION, the ones whose
/// destination has no copy the title reads back (none, the GPU's own memory, a buffer
/// object's upload); asks of another info type.
const C_POST_ASKED: usize = 24;
const C_POST_GIVEN: usize = 25;
const C_POST_UNFLAGGED: usize = 26;
const C_POST_NO_COPY: usize = 27;
const C_POST_OTHER_TYPE: usize = 28;
/// Compacted-size asks of a structure built with ALLOW_COMPACTION whose call's
/// post-build buffer could not be made.
const C_POST_NO_BUFFER: usize = 29;
/// Geometry transforms put in lists' upload memory at the title's call ([`place_transforms`]).
const C_TRANSFORMS: usize = 30;
/// The title's prebuilds answered with the host's sizes, of a bottom level and of a top level;
/// answered by the console library (no host ray tracing); given a stream description.
const C_PREBUILD_BOTTOM: usize = 31;
const C_PREBUILD_TOP: usize = 32;
const C_PREBUILD_CONSOLE: usize = 33;
const C_PREBUILD_STREAM: usize = 34;
/// Structures ended with the streamed memory their title address lies in ([`released`]), and
/// of them those that lay in no [`Slab`] (made by no rehydrate: none is expected there);
/// rehydrates at an address where a structure stands ([`rehydrated`]); instances of a top-level
/// build naming a structure ended with its memory (diagnostics builds, [`count_instances`]);
/// [`Slab`]s made and released.
const C_ENDED_WITH_MEMORY: usize = 35;
const C_ENDED_UNLEASED: usize = 36;
const C_REHYDRATE_OVER: usize = 37;
#[cfg(feature = "diagnostics")]
const C_NAMED_ENDED: usize = 38;
const C_SLABS_MADE: usize = 39;
const C_SLABS_RELEASED: usize = 40;
/// The title's structure memory ([`block`], [`freed`]): blocks made as host buffers,
/// released at the title's free, made by the title's own function (no buffer could be made);
/// builds and copies refused because the host's size is larger than the range the title gave
/// them, and because their address is in no range the title handed out of a block of ours;
/// frees of an address that is neither a range the arena handed out nor a block; buffers kept
/// aside for meeting streamed memory's range.
const C_BLOCKS_MADE: usize = 41;
const C_BLOCKS_RELEASED: usize = 42;
const C_BLOCKS_TITLE: usize = 43;
const C_LARGER: usize = 44;
const C_UNPLACED: usize = 45;
const C_FREED_NEITHER: usize = 46;
const C_ASIDE: usize = 47;
/// Builds refused for their scratch ([`title_scratch`]): the description names none, the
/// address is in no memory the card owns, the range is smaller than the host's need, the host
/// address is not on 256 bytes.
const C_SCRATCH_NONE: usize = 48;
const C_SCRATCH_NOT_OWNED: usize = 49;
const C_SCRATCH_SHORT: usize = 50;
const C_SCRATCH_UNALIGNED: usize = 51;
/// Updates of a structure whose update before left another compacted size than its full
/// build's ([`Structure::resized`]).
const C_UPDATE_RESIZED: usize = 52;
/// Packed index geometries served from [`CachedDecodes`] without re-running [`DECODE`].
const C_DECODED_CACHED: usize = 53;
/// Static rehydrated BLASes skipped in O(1) via [`RehydrateFingerprint`] (`P6A`).
const C_REHYDRATE_DEDUP_SKIP: usize = 54;
/// Updates given no compacted size: already compacted and title asked none (`02-larpcity #6364`).
const C_UPDATE_UNSIZED: usize = 55;
/// Refusals of a build by [`Refusal`], from here; then prebuilds answered 0, by [`Refusal`],
/// from [`C_PREBUILD_ZERO`].
const C_REFUSED: usize = 56;
/// Structure copies refused because source and destination overlap and could not
/// be staged (or had zero/overflowing bounds), or because compaction size grew
/// after the initial unlocked read (`47-clancy-larp e71ee54`/`fc2425f`,
/// `12-funk-larp 828a816`).
static C_COPY_OVERLAP: AtomicU64 = AtomicU64::new(0);
static C_COMPACT_CHANGED: AtomicU64 = AtomicU64::new(0);
static C_COPY_OVERLAPPED_STAGED: AtomicU64 = AtomicU64::new(0);
/// `W15A-7` (`20-tequila 4e9934f`): pending foreign BLAS rows resolved as submitted with exact
/// generation vs pruned/unresolved before TLAS execution.
static C_LATE_ROWS: AtomicU64 = AtomicU64::new(0);
static C_UNRESOLVED_ROWS: AtomicU64 = AtomicU64::new(0);
/// `W16A-1` (`62-linkoarts #4910` / `01-vodka #4979`): barriers inserted by `LARP_RT_MAX_BATCH`.
static C_BUILD_BATCH_BARRIERS: AtomicU64 = AtomicU64::new(0);
static NEXT_BUILD_GEN: AtomicU64 = AtomicU64::new(1);

/// Whether overlapping `CopyRaytracingAccelerationStructure` calls are staged
/// through a temporary `Lease` + barrier + `CLONE` (`LARP_RT_COPY_DISJOINT`,
/// default ON; `0`/`off`/`false`/`no` disables).
fn copy_disjoint() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_COPY_DISJOINT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Whether `[source, source + source_len)` and `[dest, dest + dest_len)` are
/// non-empty, non-overflowing, and share no byte (`47-clancy-larp e71ee54`).
#[inline]
fn disjoint_copy(source: u64, source_len: u64, dest: u64, dest_len: u64) -> bool {
    let (Some(source_end), Some(dest_end)) = (source.checked_add(source_len), dest.checked_add(dest_len)) else {
        return false;
    };
    source_len != 0 && dest_len != 0 && (source_end <= dest || dest_end <= source)
}

/// Returns whether a compaction copy planned for `compact` must be refused
/// given the source's rechecked `(compactable, current_size)` under `MAP`
/// (`47-clancy-larp fc2425f`): refuses `!compactable`, missing/pending size,
/// and growth (`Some(n) > compact`), while permitting benign shrinkage (`<=`).
#[inline]
fn compaction_recheck_refuse(compact: Option<u64>, compactable: bool, current: Option<u64>) -> bool {
    compact.is_some() && (!compactable || current.is_none_or(|n| Some(n) > compact))
}

/// Structure buffers made before streamed memory's range was reserved that meet it
/// ([`window_opened`]; a total, not a count since the last report).
static MET_AT_OPEN: AtomicU64 = AtomicU64::new(0);
const C_PREBUILD_ZERO: usize = C_REFUSED + Refusal::ALL.len();
static C: [AtomicU64; C_PREBUILD_ZERO + Refusal::ALL.len()] = [const { AtomicU64::new(0) }; C_PREBUILD_ZERO + Refusal::ALL.len()];

/// Per program of the site table (`larp_shader::emit::sites::program`): its structure
/// views bound to a host top level, to the empty one, its dispatches dropped before the host
/// side was ready, and its dispatches bound with its walks.
const P_BOUND_HOST: usize = 0;
const P_BOUND_EMPTY: usize = 1;
const P_DROPPED: usize = 2;
const P_WALKS_BOUND: usize = 3;
static P: [[AtomicU64; 4]; larp_shader::emit::sites::PROGRAMS] =
    [const { [const { AtomicU64::new(0) }; 4] }; larp_shader::emit::sites::PROGRAMS];

/// The same counts (the first three) for each program outside the table whose structure
/// views its replacement declares (`shader_replace`, `<hash>.<stage>.views`), by hash, since
/// the last report.
#[cfg(feature = "diagnostics")]
static DECLARED: Mutex<Vec<(String, [u64; 3])>> = Mutex::new(Vec::new());

/// Counts `what` for the program with this hash (as logs name it): in [`P`] if it is in the
/// table, else (diagnostics builds) in [`DECLARED`]: a structure slot outside the table is
/// one a replacement declares.
fn count(hash: &str, what: usize) {
    if let Some(k) = u64::from_str_radix(hash, 16).ok().and_then(larp_shader::emit::sites::program) {
        P[k][what].fetch_add(1, Ordering::Relaxed);
        return;
    }
    #[cfg(feature = "diagnostics")]
    if what < 3 {
        let mut d = DECLARED.lock().unwrap_or_else(|e| e.into_inner());
        match d.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1[what] += 1,
            None => {
                let mut n = [0; 3];
                n[what] = 1;
                d.push((hash.to_owned(), n));
            }
        }
    }
}
/// Bytes of the layer's own scratch (a rehydrate call's builds) of one call, the most.
static SCRATCH_MOST: AtomicU64 = AtomicU64::new(0);

/// Why a structure gets no host structure. Those [`header`] and [`describe`] find (a format, a
/// stride, procedural, the layout, a description that cannot be read) are of the description
/// alone, and the prebuild answers 0 for them; the others only a build's buffers show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride that is not a multiple of the vertex format's component (the description), or
    /// a buffer's host address that is not on its element's size (the build).
    Alignment,
    /// A vertex, index or instance buffer with no host copy.
    NoCopy,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    /// Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable
    /// title memory.
    Header,
}

impl Refusal {
    const ALL: [Refusal; 8] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NoCopy,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::Header,
    ];

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::NoCopy => "no host copy",
            Refusal::Procedural => "procedural",
            Refusal::Layout => "array of pointers",
            Refusal::Unreadable => "unreadable",
            Refusal::Header => "format 16 header",
        }
    }

    fn index(self) -> usize {
        Refusal::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }

    /// A build refused.
    fn count(self) {
        C[C_REFUSED + self.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// A prebuild answered 0.
    fn zero(self) {
        C[C_PREBUILD_ZERO + self.index()].fetch_add(1, Ordering::Relaxed);
    }
}

// ---- the map ----

/// The layer's record of a host structure, by its name in [`MAP`].
/// 32-byte aligned so YMM copies in `put` / `dropped_structures` never split 64B cache lines.
#[repr(align(32))]
struct Structure {
    /// The buffer it lies in: the [`Block`] of the title's structure memory its name lies in, or
    /// its [`Slab`]'s ([`lease`](Structure::lease)).
    resource: ID3D12Resource,
    /// Its card address: its name for one the title allocates, its range's for a prebuilt one.
    gpu: u64,
    /// The host's size of it.
    size: u64,
    /// Its range of a [`Slab`]: a prebuilt structure's (made by a rehydrate). `None`: one the
    /// title allocates.
    lease: Option<Arc<Lease>>,
    /// One the title allocates in a reserved [`Block`]: the span of its bytes ([`placed`]), held
    /// by the record, the top levels built over it ([`Holds`]) and every list and heap slot that
    /// names it. `None` in a slab or a block made whole.
    span: Option<Arc<Span>>,
    /// Title-allocated block range bytes (0 for slab leases) and sparse backing coordinates
    /// so in-place update fallbacks can reacquire a larger sparse span without calling the arena (`#6887`).
    block_range: u64,
    sparse_loc: Option<(Arc<Sparse>, u64)>,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// Host build flags (without `PERFORM_UPDATE`) used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE`.
    build_flags: u32,
    /// Stable signature of the geometry/instance layout used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE`.
    geom_sig: u64,
    /// A top level: the bottom levels alive when it was built (what its instances may name).
    holds: Option<Arc<Holds>>,
    /// A bottom level's copy of its positions, a top level's instance
    /// array (none for a bottom level whose copy was refused, or with no triangles).
    range: Option<RangeOwner>,
    /// A top level: the copies of the bottom levels alive when it was built.
    ranges: Option<Arc<Vec<Arc<Range>>>>,
    /// Built with `ALLOW_COMPACTION` (a clone keeps the flag; a compacted structure is not
    /// compacted again).
    compactable: bool,
    /// Where the card writes the compacted size of the full build it stands on (a [`PostBuild`]
    /// and its qword), kept through its updates: the size the title is given (only a full build
    /// asks) and sizes a compaction copy's destination from.
    compacted: Option<(Arc<PostBuild>, u32)>,
    /// An updated structure: where the card writes its newest update's compacted size.
    updated: Option<(Arc<PostBuild>, u32)>,
    /// Persistent decoded 16-bit index buffers for an updatable BLAS's packed (format 53)
    /// geometries, reused across `PERFORM_UPDATE` refits (and preserved across compaction copies).
    decoded: Option<Arc<CachedDecodes>>,
    /// Lock-free O(1) static rehydrate dedup fingerprint (`P6A`).
    rehydrate_fp: Option<RehydrateFingerprint>,
    /// Per-AS `rt::buildq` completion fence (`None` = inline/cached on graphics queue,
    /// `Some(READY_PENDING)` = async compute build recorded but not launched,
    /// `Some(1..READY_PENDING)` = signaled `buildq` fence value).
    ready_fence: Option<Arc<AtomicU64>>,
    /// Set `true` (`Release`) ONLY if the command list or async `buildq::Pending`
    /// carrying this structure's build/copy was reset/dropped without submission,
    /// preventing `PERFORM_UPDATE` refits against discarded builds while allowing
    /// valid same-list, cross-list, and async-compute refits.
    abandoned: Arc<AtomicBool>,
    /// `LARP_RT_REFIT_LEASE` (`55-larp-lite`): a structure the title refits,
    /// built in a persistent layer `Lease` mapped at the title's destination
    /// when the title's compacted range could not hold a full rebuild.
    refit_lease: bool,
    /// `W8C-1` (DXR 1.2 Hardware OMM): linked OMM array GPU VAs per geometry (0 = unlinked).
    omm_arrays: Vec<u64>,
    /// OMM array buffers this bottom level's build named (`W11A-9`, `56-mothercore c7473d5`):
    /// kept on the structure and propagated into [`LiveEntry`] / [`Holds`] so top levels built
    /// over it keep the arrays alive after the bottom level is replaced or ended.
    omms: Option<Arc<Omms>>,
    /// Recording host list and submission state for cross-list TLAS visibility
    /// (`W14A-13`, `60-vodka-rdna` `5544554`).
    recorded: Recorded,
    /// Monotonic generation ID for exact-gen pending BLAS row resolution at TLAS submit (`W15A-7`).
    build_gen: u64,
}

/// Host list that recorded a structure version and whether that list has been submitted
/// (`W14A-13`, `60-vodka-rdna` `5544554`). An unsubmitted version on another list may run
/// after a trace or never (reset without submit), so direct traces only see their own
/// list's version or a submitted/launched one.
#[derive(Clone)]
struct Recorded {
    list: u64,
    submitted: Arc<AtomicBool>,
    buildq_fence: Option<Arc<AtomicU64>>,
}

impl Recorded {
    fn on(l: &HostList, buildq_fence: Option<Arc<AtomicU64>>) -> Self {
        let submitted = Arc::new(AtomicBool::new(false));
        if buildq_fence.is_none() {
            let mark = Arc::clone(&submitted);
            l.defer_host(move || mark.store(true, Ordering::Release));
        }
        Self { list: l.id(), submitted, buildq_fence }
    }

    fn submitted_now() -> Self {
        Self {
            list: 0,
            submitted: Arc::new(AtomicBool::new(true)),
            buildq_fence: None,
        }
    }

    #[inline]
    fn submitted(&self) -> bool {
        if self.submitted.load(Ordering::Acquire) {
            return true;
        }
        self.buildq_fence.as_ref().is_some_and(|rf| {
            let v = rf.load(Ordering::Acquire);
            v != 0 && v != u64::MAX
        })
    }

    #[inline]
    fn visible_to(&self, list: u64) -> bool {
        self.list == list || self.submitted()
    }
}

/// Earlier top-level version kept alive for direct traces on other lists until superseded
/// by a newer submitted version (`W14A-13`, `60-vodka-rdna` `5544554`).
#[derive(Clone)]
struct Earlier {
    recorded: Recorded,
    resource: ID3D12Resource,
    gpu: u64,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
    range: Option<Arc<Range>>,
    ranges: Option<Arc<Vec<Arc<Range>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Earlier {}
// SAFETY: as above.
unsafe impl Sync for Earlier {}

fn from_newest_submitted<T>(versions: &mut Vec<T>, submitted: impl Fn(&T) -> bool) {
    if let Some(newest) = versions.iter().rposition(submitted) {
        versions.drain(..newest);
    }
}

fn earlier_from_cached(old: Option<&TopCached>) -> Vec<Earlier> {
    let Some(old) = old else { return Vec::new() };
    let mut earlier = old.earlier.clone();
    earlier.push(Earlier {
        recorded: old.recorded.clone(),
        resource: old.resource.clone(),
        gpu: old.gpu,
        span: old.span.clone(),
        holds: old.holds.clone(),
        range: old.range.clone(),
        ranges: old.ranges.clone(),
    });
    from_newest_submitted(&mut earlier, |e| e.recorded.submitted());
    earlier
}

fn visible_version<T>(
    list: u64,
    current: &Recorded,
    earlier: &[T],
    recorded: impl Fn(&T) -> &Recorded,
) -> Option<Option<usize>> {
    if current.visible_to(list) {
        return Some(None);
    }
    earlier.iter().rposition(|e| recorded(e).visible_to(list)).map(Some)
}

static EARLIER_BOUND: AtomicU64 = AtomicU64::new(0);
static UNSEEN: AtomicU64 = AtomicU64::new(0);
/// Clean-room RTAS visibility guard counter: mapped top-level structures refused
/// because neither the current build nor an earlier version is visible to the calling list.
static UNSUBMITTED_REFUSALS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn structure_refit_ready(abandoned: &AtomicBool) -> bool {
    !abandoned.load(Ordering::Acquire)
}

/// Lightweight descriptor + memory-epoch fingerprint of a static rehydrated BLAS (`P6A`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct RehydrateFingerprint {
    header_hash: u64,
    ranges: Box<[(u64, u64, u64)]>,
}

fn rehydrate_dedup_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_REHYDRATE_DEDUP").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "rt: O(1) static BLAS rehydrate dedup (LARP_RT_REHYDRATE_DEDUP)");
        on
    })
}

#[inline]
fn fnv_word(mut h: u64, w: u64) -> u64 {
    h ^= w;
    h.wrapping_mul(0x0000_0100_0000_01b3)
}

struct RehydCapture {
    fp: Option<(u64, std::ops::Range<usize>)>,
    geoms: Option<std::ops::Range<usize>>,
    xforms: std::ops::Range<usize>,
}

/// Bulk-reads all `count` 56-byte geometry descriptors into `out` (grown monotonically
/// so steady-state calls skip zero-initialization) using the cached committed-span cursor.
/// Returns `Some(count as usize)` only when every descriptor in `0..count` was read.
#[inline]
fn read_all_geom_words_into(
    at: u64,
    count: u32,
    last_committed: &mut (u64, u64),
    out: &mut Vec<[u32; 14]>,
) -> Option<usize> {
    let n = count as usize;
    if n == 0 {
        return Some(0);
    }
    if committed_array_cap_cached(at, count, 56, last_committed) < n {
        return None;
    }
    if out.len() < n {
        out.resize(n, [0u32; 14]);
    }
    let slice = &mut out[..n];
    // SAFETY: plain `[u32; 14]` slice of `n * 56` initialized bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n * 56) };
    if at == 0 || !crate::host::read_title_known(at as *const u8, bytes) {
        for (i, slot) in slice.iter_mut().enumerate() {
            *slot = read::<[u32; 14]>(at + (i as u64) * 56)?;
        }
    }
    Some(n)
}

impl RehydrateFingerprint {
    #[cfg(test)]
    fn from_parts(header_hash: u64, ranges: Vec<(u64, u64, u64)>) -> Self {
        Self { header_hash, ranges: ranges.into_boxed_slice() }
    }

    #[cfg(test)]
    fn matches_static(&self, other: &Self) -> bool {
        self.header_hash == other.header_hash && self.ranges == other.ranges
    }

    /// Captures a static rehydrate fingerprint into caller-provided reusable buffers
    /// without allocating a `Box` slice for entries that end up skipped, and appends
    /// the raw 56-byte geometry descriptors and read 3x4 transforms so both
    /// `cache::key_from_header_with` and [`job_from_header_into`] can reuse them
    /// without re-reading title memory.
    ///
    /// Even if fingerprinting rejects an entry partway through (e.g. `pieces::holds`,
    /// `regions::owned`, or unpublished epoch), the already-read `geoms` slice and
    /// valid prefix of `xforms` are retained for reuse.
    #[allow(clippy::type_complexity)]
    fn capture_from_header_into(
        hdr_words: [u32; 6],
        last_committed: &mut (u64, u64),
        raw_geoms_out: &mut Vec<[u32; 14]>,
        xforms_out: &mut Vec<(u32, [u32; 12])>,
        ranges_out: &mut Vec<(u64, u64, u64)>,
        packed_ib: &mut PackedIbCache,
    ) -> RehydCapture {
        let empty = RehydCapture { fp: None, geoms: None, xforms: 0..0 };
        let Ok(h) = header_words(hdr_words) else {
            return empty;
        };
        if h.top || (h.flags & 0x1 != 0) {
            return empty;
        }
        let mut hh = 0xcbf2_9ce4_8422_2325u64;
        hh = fnv_word(hh, u64::from(h.flags));
        hh = fnv_word(hh, u64::from(h.count));
        let n = committed_array_cap_cached(h.descs, h.count, 56, last_committed);
        if n < h.count as usize {
            return empty;
        }
        let geom_start = raw_geoms_out.len();
        let geom_end = geom_start + n;
        if n > 0 {
            raw_geoms_out.resize(geom_end, [0u32; 14]);
            let slice = &mut raw_geoms_out[geom_start..geom_end];
            // SAFETY: plain `[u32; 14]` slice of `n * 56` initialized bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n * 56) };
            if h.descs == 0 || !crate::host::read_title_known(h.descs as *const u8, bytes) {
                for (i, slot) in slice.iter_mut().enumerate() {
                    let g = h.descs + (i as u64) * 56;
                    let Some(w) = read::<[u32; 14]>(g) else {
                        raw_geoms_out.truncate(geom_start);
                        return empty;
                    };
                    *slot = w;
                }
            }
        }
        let geoms = Some(geom_start..geom_end);
        let xform_start = xforms_out.len();
        let range_start = ranges_out.len();
        ranges_out.reserve(n * 2);
        let partial = |ranges_out: &mut Vec<(u64, u64, u64)>, geoms, xform_len| {
            ranges_out.truncate(range_start);
            RehydCapture { fp: None, geoms, xforms: xform_start..xform_len }
        };
        for (i, &gw) in raw_geoms_out[geom_start..geom_end].iter().enumerate() {
            let Ok(desc) = describe_words(gw, 0) else {
                return partial(ranges_out, geoms, xforms_out.len());
            };
            for idx in 0..7usize {
                // Word 1 is `desc.transform` — a transient ring-buffer GPU VA whose
                // address changes between rehydrates even when the 3x4 matrix contents
                // are identical (hashed verbatim below). Hash presence only (`10-revictory` `88e5e597`).
                let w = if idx == 1 {
                    u64::from(desc.transform != 0)
                } else {
                    u64::from(gw[2 * idx]) | (u64::from(gw[2 * idx + 1]) << 32)
                };
                hh = fnv_word(hh, w);
            }
            if desc.transform != 0 {
                let Some(t) = read::<[u32; 12]>(desc.transform) else {
                    return partial(ranges_out, geoms, xforms_out.len());
                };
                xforms_out.push((i as u32, t));
                for j in 0..6usize {
                    hh = fnv_word(hh, u64::from(t[2 * j]) | (u64::from(t[2 * j + 1]) << 32));
                }
            }
            if desc.vertices > 0 {
                let len = u64::from(desc.vertices - 1) * desc.stride + vertex_bytes(desc.vertex_format);
                let Some((at, len)) = (if desc.vertex_format == 16 {
                    desc.vb.checked_sub(HEADER).map(|a| (a, len + HEADER))
                } else {
                    Some((desc.vb, len))
                }) else {
                    return partial(ranges_out, geoms, xforms_out.len());
                };
                if crate::pieces::holds(at, len) || crate::regions::owned(at as usize, len as usize) {
                    return partial(ranges_out, geoms, xforms_out.len());
                }
                let Some(end) = at.checked_add(len) else {
                    return partial(ranges_out, geoms, xforms_out.len());
                };
                let Some(epoch) = crate::watch::published_range_epoch(at as usize, end as usize) else {
                    return partial(ranges_out, geoms, xforms_out.len());
                };
                ranges_out.push((at, end, epoch));
            }
            if desc.index_format != 0 {
                let indices = match desc.index_format {
                    57 => u64::from(desc.indices) * 2,
                    42 => u64::from(desc.indices) * 4,
                    _ => match packed_ib.inspect(desc.ib) {
                        crate::bvh::PackedIndices::Bytes(len) => len,
                        _ => 0,
                    },
                };
                if indices == 0
                    || crate::pieces::holds(desc.ib, indices)
                    || crate::regions::owned(desc.ib as usize, indices as usize)
                {
                    return partial(ranges_out, geoms, xforms_out.len());
                }
                let Some(end) = desc.ib.checked_add(indices) else {
                    return partial(ranges_out, geoms, xforms_out.len());
                };
                let Some(epoch) = crate::watch::published_range_epoch(desc.ib as usize, end as usize) else {
                    return partial(ranges_out, geoms, xforms_out.len());
                };
                ranges_out.push((desc.ib, end, epoch));
            }
        }
        RehydCapture {
            fp: Some((hh, range_start..ranges_out.len())),
            geoms,
            xforms: xform_start..xforms_out.len(),
        }
    }

    #[inline]
    fn matches_unchanged_parts(&self, header_hash: u64, ranges: &[(u64, u64, u64)]) -> bool {
        if self.header_hash != header_hash || &*self.ranges != ranges {
            return false;
        }
        self.ranges
            .iter()
            .all(|&(lo, hi, ep)| crate::watch::range_unchanged(lo as usize, hi as usize, ep))
    }
}

impl Structure {
    /// The qword of `slot` as the card wrote it; 0 until then (volatile: written behind the
    /// CPU's back).
    fn qword(slot: &(Arc<PostBuild>, u32)) -> u64 {
        if !slot.0.done.load(Ordering::Acquire)
            && let Some(p) = &slot.0.pending
        {
            buildq::wait_pending(p);
            slot.0.done.store(true, Ordering::Release);
        }
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is;
        // the card writes it whole.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// Non-blocking variant of [`qword`] checked against a pre-polled `buildq` fence
    /// watermark `done` (from [`buildq::completed_value`]): returns `0` if `slot` belongs
    /// to an in-flight async-compute build that has not yet signaled `done`, avoiding both
    /// blocking waits and per-entry `GetCompletedValue()` COM calls while holding `MAP`.
    #[inline]
    pub(super) fn qword_nowait_at(slot: &(Arc<PostBuild>, u32), done: u64) -> u64 {
        if !slot.0.done.load(Ordering::Acquire)
            && let Some(p) = &slot.0.pending
        {
            if !buildq::is_pending_done_at(p, done) {
                return 0;
            }
            slot.0.done.store(true, Ordering::Release);
        }
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// The size a compaction copy recorded now compacts it to, if the card has written it: not
    /// 0 and no more than the structure. The copy reads the structure as its newest update left
    /// it: that update's compacted size once the card has run the update, else its full
    /// build's. The title compacts two fills after the build and updates the structure every
    /// fill in between, so the copy is recorded before the card has run the last update; the
    /// build's size is written whenever the title has read it (its readback is that qword, put
    /// into title memory after the list that wrote it has run, [`size_copied`]). D3D12 keeps an
    /// update's bytes ("the memory requirement for the output acceleration structure is the
    /// same as in the input") and does not say an update keeps the compacted size; the title
    /// takes it to, sizing the copy's destination from the build's. An update's size, written,
    /// that is larger than that range refuses the copy, counted ([`placed`]); one the card
    /// writes after the copy's recording is not seen here, and the card's copy takes that size:
    /// whether updates change it at all is counted ([`Structure::resized`]).
    /// Non-blocking compacted size query for [`copied`]: returns `Ok(size)` when
    /// no in-flight async-compute build is pending (or a size is already written),
    /// or `Err([updated, compacted])` so the caller can drop `MAP.read()` BEFORE
    /// waiting on `buildq::wait_pending`.
    fn compacted_size_nowait(
        &self,
    ) -> Result<Option<u64>, [Option<(Arc<PostBuild>, u32)>; 2]> {
        let mut has_pending = false;
        for slot in [&self.updated, &self.compacted].into_iter().flatten() {
            if !slot.0.done.load(Ordering::Acquire)
                && let Some(p) = &slot.0.pending
            {
                if !buildq::is_pending_done(p) {
                    has_pending = true;
                    continue;
                }
                slot.0.done.store(true, Ordering::Release);
            }
            // SAFETY: completed post-build buffer mapping of at least `slot.1 + 1` qwords.
            let n = unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) };
            if n != 0 {
                return Ok((n <= self.size).then_some(n));
            }
        }
        if has_pending {
            Err([self.updated.clone(), self.compacted.clone()])
        } else {
            Ok(None)
        }
    }

    /// Blocking fallback called strictly AFTER releasing `MAP.read()`.
    fn resolve_compacted_size(
        orig_size: u64,
        slots: &[Option<(Arc<PostBuild>, u32)>; 2],
    ) -> Option<u64> {
        let n = slots.iter().flatten().map(Self::qword).find(|&n| n != 0)?;
        (n <= orig_size).then_some(n)
    }

    /// Its newest update's compacted size, written, is not its full build's.
    /// Non-blocking ([`Self::qword_nowait_at`]): reuses a batch-polled `done` watermark
    /// so telemetry never stalls or calls `GetCompletedValue()` per entry under `MAP.write()`,
    /// and short-circuits before touching `self.compacted` when `self.updated` is unwritten.
    #[inline]
    fn resized_at(&self, done: u64) -> bool {
        let Some(update_slot) = self.updated.as_ref() else {
            return false;
        };
        let update = Self::qword_nowait_at(update_slot, done);
        if update == 0 {
            return false;
        }
        let Some(build_slot) = self.compacted.as_ref() else {
            return false;
        };
        let build = Self::qword_nowait_at(build_slot, done);
        build != 0 && update != build
    }
}

/// Bounded free-list of recycled mapped `PostBuild` shared-scratch buffers so compactable
/// RT batches reuse existing placed buffers instead of calling `CreatePlacedResource` +
/// `Map()` every batch (`C19-2` / `C20-4`). Every `HostList` touching a `PostBuild` holds
/// an `Arc<PostBuild>` via `give_sizes()`, guaranteeing `PostBuild::drop` runs strictly
/// after GPU execution finishes (when D3D12 buffers have decayed back to `COMMON`) and
/// after all `Structure`/`SLOTS`/`slim` readers have dropped it.
struct PostBuildPool {
    items: Vec<(u64, ID3D12Resource, *mut u8)>,
    total_bytes: u64,
}

// SAFETY: `ID3D12Resource` is free-threaded and `data` is its persistent CPU mapping.
unsafe impl Send for PostBuildPool {}

const POST_BUILD_MAX_ITEMS: usize = 32;
const POST_BUILD_MAX_BYTES: u64 = 4 << 20;

static POST_BUILD_POOL: Mutex<PostBuildPool> = Mutex::new(PostBuildPool {
    items: Vec::new(),
    total_bytes: 0,
});

#[inline]
fn post_build_alloc_cap(need: u64) -> u64 {
    need.max(256).next_multiple_of(256).next_power_of_two().max(4096)
}

#[inline]
fn post_build_cap_fits(cap: u64, need: u64) -> bool {
    cap >= need && cap <= need.saturating_mul(4).max(16 << 10)
}

const POST_ZERO_BYTES: u64 = 64 * 1024;

/// A layer buffer the host builds of one call write their compacted sizes into
/// (D3D12 post-build information), a qword a structure built with `ALLOW_COMPACTION`: mapped,
/// zero until the card has written it. Held by the structures whose sizes it has (read at a
/// compaction copy) and by the list that writes it.
///
/// When `staged` is true (`01-vodka d3f3e83` `#4979`, RDNA 2 default), `resource` is a
/// persistently mapped `READBACK`-heap buffer (`cap == 0`, never pooled into `POST_BUILD_POOL`)
/// and each command list stages GPU writes through a transient default-heap UAV cleared in
/// `POST_ZERO_BYTES` (64 KiB) chunks.
struct PostBuild {
    resource: ID3D12Resource,
    data: *mut u8,
    cap: u64,
    stage_bytes: u64,
    staged: bool,
    pending: Option<Arc<buildq::Pending>>,
    /// Latched `true` once `pending` has retired on the GPU so subsequent
    /// `resized_at` / `qword_nowait_at` checks avoid chasing `Arc<buildq::Pending>`.
    done: AtomicBool,
}

struct PostBuildStaging {
    buffer: ID3D12Resource,
    gpu: u64,
    zeros: ID3D12Resource,
    slots: u32,
}

/// Clears `[0, 8 * slots)` of `staging` in `POST_ZERO_BYTES` (64 KiB) chunks from the permanent
/// zero upload buffer and transitions `staging` from `COPY_DEST` to `UNORDERED_ACCESS` (`#4979`).
unsafe fn post_zero_staging_prefix(
    list: &ID3D12GraphicsCommandList,
    staging: &ID3D12Resource,
    zeros: &ID3D12Resource,
    slots: u32,
) -> RawBufferBarrier {
    let bytes = 8 * u64::from(slots);
    let mut offset = 0u64;
    while offset < bytes {
        let len = (bytes - offset).min(POST_ZERO_BYTES);
        // SAFETY: buffer promotes COMMON -> COPY_DEST on first use; `zeros` holds `POST_ZERO_BYTES`.
        unsafe { list.CopyBufferRegion(staging, offset, zeros, 0, len) };
        offset += len;
    }
    RawBufferBarrier::new(
        staging,
        [D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE],
        [D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS],
    )
}

fn post_zero_upload(host: &crate::host::Host) -> Option<ID3D12Resource> {
    static ZEROS: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    ZEROS
        .get_or_init(|| {
            let (upload, data) = host.upload_buffer(crate::hostmem::Pool::RayTracing, POST_ZERO_BYTES)?;
            // SAFETY: upload buffer is mapped for `POST_ZERO_BYTES` before publication.
            unsafe { std::ptr::write_bytes(data, 0, POST_ZERO_BYTES as usize) };
            crate::host::name(&upload, || "host ray tracing: post-build zero prefix (64 KiB)".into());
            Some(upload)
        })
        .clone()
}

impl Drop for PostBuild {
    fn drop(&mut self) {
        if self.cap == 0 || self.staged {
            return;
        }
        let mut pool = POST_BUILD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.items.len() < POST_BUILD_MAX_ITEMS
            && pool.total_bytes.saturating_add(self.cap) <= POST_BUILD_MAX_BYTES
        {
            pool.total_bytes += self.cap;
            pool.items.push((self.cap, self.resource.clone(), self.data));
        }
    }
}

// SAFETY: D3D12 objects are free-threaded; `data` is a persistent mapping only read.
unsafe impl Send for PostBuild {}
// SAFETY: as above.
unsafe impl Sync for PostBuild {}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Structure {}

/// O(1) hash map paired with a lazy sorted key set: `11.7M` `get`/`contains_key`
/// queries are O(1), `94.8%` of `2.36M` `put()` overwrites never touch `sorted_keys`,
/// while cold `released()`/`freed()` keep O(log N) range queries and `live()` keeps
/// ascending title-address order for GPU binary search.
#[derive(Default)]
struct StructureMap {
    by_addr: crate::host::FastMap<u64, Structure>,
    sorted_keys: std::collections::BTreeSet<u64>,
}

impl StructureMap {
    #[inline]
    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn get(&self, key: &u64) -> Option<&Structure> {
        self.by_addr.get(key)
    }

    #[inline]
    fn get_mut(&mut self, key: &u64) -> Option<&mut Structure> {
        self.by_addr.get_mut(key)
    }

    #[inline]
    fn len(&self) -> usize {
        self.by_addr.len()
    }

    #[inline]
    fn insert(&mut self, key: u64, value: Structure) -> Option<Structure> {
        let old = self.by_addr.insert(key, value);
        if old.is_none() {
            self.sorted_keys.insert(key);
        }
        old
    }

    #[inline]
    fn remove(&mut self, key: &u64) -> Option<Structure> {
        let old = self.by_addr.remove(key);
        if old.is_some() {
            self.sorted_keys.remove(key);
        }
        old
    }

    #[cfg(feature = "diagnostics")]
    #[inline]
    fn values(&self) -> std::collections::hash_map::Values<'_, u64, Structure> {
        self.by_addr.values()
    }

    #[cfg(feature = "diagnostics")]
    #[inline]
    fn iter(&self) -> std::collections::hash_map::Iter<'_, u64, Structure> {
        self.by_addr.iter()
    }

    fn range_keys(&self, range: std::ops::Range<u64>) -> Vec<u64> {
        self.sorted_keys.range(range).copied().collect()
    }

    fn iter_sorted(&self) -> impl Iterator<Item = (u64, &Structure)> + '_ {
        self.sorted_keys
            .iter()
            .filter_map(|&k| self.by_addr.get(&k).map(|v| (k, v)))
    }

    fn iter_range<R: std::ops::RangeBounds<u64>>(&self, range: R) -> impl Iterator<Item = (u64, &Structure)> + '_ {
        self.sorted_keys
            .range(range)
            .filter_map(|&k| self.by_addr.get(&k).map(|v| (k, v)))
    }
}

/// The host structures by name, in address order via `sorted_keys`: a card address
/// in a [`Block`] for one the title allocates, a title address of streamed memory
/// for a prebuilt one (the two never meet: [`structure_buffer`]).
static MAP: std::sync::RwLock<Option<StructureMap>> = std::sync::RwLock::new(None);

/// Fixed-capacity lock-free-read ring table for post-build compacted-size slots (`V3-6.2`,
/// replacing `Mutex<BTreeMap<u64, (Arc<PostBuild>, usize)>>` on every 8-byte `CopyBufferRegion`).
///
/// - **Readers (`get`)**: 100% mutex-free! Non-RT 8-byte copies do a single shared atomic load
///   (`count == 0` or `slot.dest == 0`) with zero atomic RMWs and zero cache-line bouncing. Hits
///   acquire a per-slot shared reader pin (`state` bits `0..62`) so concurrent readers never block
///   each other and cannot race an `Arc::drop` during a concurrent slot overwrite.
/// - **Writers (`insert` / `insert_batch`)**: serialized against each other via a cold writer-only
///   mutex (never touched by readers), setting per-slot `WRITER_LOCK` (bit 63) and draining only
///   in-flight ~10 ns readers on that single slot before swapping the `Arc` and dropping the old
///   value outside all locks. Bounded ring eviction replaces the oldest generation in the 16-slot
///   hash neighborhood, so slots never transition back to `0` and lookups never miss live entries.
const POST_RING_CAP: usize = 2048;
const POST_RING_MASK: usize = POST_RING_CAP - 1;
const POST_RING_PROBE: usize = 16;
const POST_WRITER_LOCK: u64 = 1u64 << 63;

struct PostSlot<T> {
    /// Bit 63: exclusive writer lock; bits 0..62: active shared reader count.
    state: AtomicU64,
    /// Title staging GPU VA (`0` = empty slot; never returns to `0` once populated).
    dest: AtomicU64,
    /// Host CPU mapped pointer (`post.data + 8 * slot`).
    at: std::sync::atomic::AtomicUsize,
    /// Monotonic write generation for oldest-entry ring eviction within a full neighborhood.
    epoch: AtomicU64,
    /// Owned handle, accessed shared only while `reader_count > 0 && !WRITER_LOCK` and
    /// exclusively only while `WRITER_LOCK && reader_count == 0`.
    post: std::cell::UnsafeCell<Option<Arc<T>>>,
}

// SAFETY: `post` is strictly synchronized by the `state` reader-writer protocol (`Acquire`/`Release`).
unsafe impl<T: Send + Sync> Send for PostSlot<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for PostSlot<T> {}

impl<T> PostSlot<T> {
    const fn empty() -> Self {
        Self {
            state: AtomicU64::new(0),
            dest: AtomicU64::new(0),
            at: std::sync::atomic::AtomicUsize::new(0),
            epoch: AtomicU64::new(0),
            post: std::cell::UnsafeCell::new(None),
        }
    }
}

struct PostSlotRing<T> {
    slots: [PostSlot<T>; POST_RING_CAP],
    /// Non-zero once at least one slot has been populated (1 ns fast-miss for non-RT copies).
    count: AtomicU64,
    /// Monotonic generation counter for ring eviction.
    epoch: AtomicU64,
    /// Writer-only lock so concurrent writers never create duplicate `dest` slots.
    writers: Mutex<()>,
}

impl<T: Send + Sync> PostSlotRing<T> {
    const fn new() -> Self {
        Self {
            slots: [const { PostSlot::empty() }; POST_RING_CAP],
            count: AtomicU64::new(0),
            epoch: AtomicU64::new(1),
            writers: Mutex::new(()),
        }
    }

    #[inline]
    fn hash(dest: u64) -> usize {
        let mut x = dest ^ (dest >> 3);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^= x >> 33;
        (x as usize) & POST_RING_MASK
    }

    #[inline]
    fn get(&self, dest: u64) -> Option<(Arc<T>, usize)> {
        if dest == 0 || self.count.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let start = Self::hash(dest);
        for step in 0..POST_RING_PROBE {
            let slot = &self.slots[(start + step) & POST_RING_MASK];
            let key = slot.dest.load(Ordering::Acquire);
            if key == 0 {
                return None;
            }
            if key != dest {
                continue;
            }
            // Pin slot against concurrent writer `Arc::drop`.
            loop {
                let s = slot.state.load(Ordering::Relaxed);
                if (s & POST_WRITER_LOCK) != 0 {
                    std::hint::spin_loop();
                    continue;
                }
                if slot
                    .state
                    .compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    break;
                }
            }
            let matched = if slot.dest.load(Ordering::Relaxed) == dest {
                // SAFETY: `reader_count >= 1 && !WRITER_LOCK` synchronized with writer's `Release`.
                let post = unsafe { (&*slot.post.get()).clone() };
                let at = slot.at.load(Ordering::Relaxed);
                post.map(|p| (p, at))
            } else {
                None
            };
            slot.state.fetch_sub(1, Ordering::Release);
            if matched.is_some() {
                return matched;
            }
        }
        None
    }

    fn insert_locked(&self, dest: u64, post: Arc<T>, at: usize) -> Option<Arc<T>> {
        if dest == 0 {
            return None;
        }
        let start = Self::hash(dest);
        let mut target = None;
        let mut oldest_idx = start;
        let mut oldest_gen = u64::MAX;
        for step in 0..POST_RING_PROBE {
            let idx = (start + step) & POST_RING_MASK;
            let slot = &self.slots[idx];
            let key = slot.dest.load(Ordering::Relaxed);
            if key == dest || key == 0 {
                target = Some((idx, key == 0));
                break;
            }
            let g = slot.epoch.load(Ordering::Relaxed);
            if g < oldest_gen {
                oldest_gen = g;
                oldest_idx = idx;
            }
        }
        let (idx, was_empty) = target.unwrap_or((oldest_idx, false));
        let slot = &self.slots[idx];
        let epoch = self.epoch.fetch_add(1, Ordering::Relaxed);
        // Exclusive lock on this single slot while draining any ~10 ns active reader.
        slot.state.fetch_or(POST_WRITER_LOCK, Ordering::Acquire);
        while (slot.state.load(Ordering::Acquire) & !POST_WRITER_LOCK) != 0 {
            std::hint::spin_loop();
        }
        // SAFETY: `WRITER_LOCK` is set and all active readers have drained with `Release`.
        let old = unsafe { (&mut *slot.post.get()).replace(post) };
        slot.at.store(at, Ordering::Relaxed);
        slot.epoch.store(epoch, Ordering::Relaxed);
        slot.dest.store(dest, Ordering::Release);
        slot.state.fetch_and(!POST_WRITER_LOCK, Ordering::Release);
        if was_empty {
            self.count.fetch_add(1, Ordering::Release);
        }
        old
    }

    fn insert(&self, dest: u64, post: Arc<T>, at: usize) {
        let old = {
            let _w = self.writers.lock().unwrap_or_else(|e| e.into_inner());
            self.insert_locked(dest, post, at)
        };
        drop(old);
    }

    fn insert_batch(&self, pb: &Arc<T>, entries: &[(u64, usize)]) {
        let mut replaced: Vec<Arc<T>> = Vec::new();
        {
            let _w = self.writers.lock().unwrap_or_else(|e| e.into_inner());
            for &(dest, from) in entries {
                if let Some(old) = self.insert_locked(dest, Arc::clone(pb), from) {
                    replaced.push(old);
                }
            }
        }
        drop(replaced);
    }
}

/// The last answer of each post-build slot of the title's staging buffer (its
/// address): the layer buffer holding the compacted size and where in its mapping. The title
/// numbers the slots from 0 in every build call, so at most its per-call limit of them exist.
static SLOTS: PostSlotRing<PostBuild> = PostSlotRing::new();

/// Immutable per-`dest` BLAS plan cached strictly by `(dest, sem_hash)` where
/// `sem_hash` hashes semantic `(flags, count, per-geom (type, geom_flags, vb, ib,
/// idx_count, vtx_count, stride_word, idx_fmt, vtx_fmt, has_xform))` — NEVER
/// transient `hdr[4..6]`!
const BLAS_TPL_RING_CAP_LARGE: usize = 16384;
const BLAS_TPL_RING_CAP_LEGACY: usize = POST_RING_CAP;
const BLAS_TPL_RING_PROBE_LARGE: usize = 32;
const BLAS_TPL_RING_PROBE_LEGACY: usize = POST_RING_PROBE;

#[inline]
fn parse_blas_tpl_large(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        )
    })
}

#[cfg(test)]
#[inline]
fn blas_tpl_cap_for(raw: Option<&str>) -> usize {
    if parse_blas_tpl_large(raw) {
        BLAS_TPL_RING_CAP_LARGE
    } else {
        BLAS_TPL_RING_CAP_LEGACY
    }
}

#[inline]
fn blas_tpl_large_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_blas_tpl_large(std::env::var("LARP_RT_BLAS_TPL_LARGE").ok().as_deref())
    })
}

#[inline]
fn parse_blas_tpl_admit(raw: Option<&str>) -> bool {
    parse_blas_tpl_large(raw)
}

#[inline]
fn blas_tpl_admit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_blas_tpl_admit(std::env::var("LARP_RT_BLAS_TPL_ADMIT").ok().as_deref())
    })
}

struct BlasTemplate {
    sem_hash: u64,
    copy_len: (u64, u64),
    decode_bytes: u64,
    decode_plan: Box<[(u64, bool)]>,
}

struct BlasTemplateSlot {
    state: AtomicU64,
    dest: AtomicU64,
    sem_hash: AtomicU64,
    epoch: AtomicU64,
    cand_dest: AtomicU64,
    cand_hash: AtomicU64,
    tpl: std::cell::UnsafeCell<Option<Arc<BlasTemplate>>>,
}

// SAFETY: `tpl` is strictly synchronized by the `state` reader-writer protocol (`Acquire`/`Release`).
unsafe impl Send for BlasTemplateSlot {}
// SAFETY: as above.
unsafe impl Sync for BlasTemplateSlot {}

impl BlasTemplateSlot {
    const fn empty() -> Self {
        Self {
            state: AtomicU64::new(0),
            dest: AtomicU64::new(0),
            sem_hash: AtomicU64::new(0),
            epoch: AtomicU64::new(0),
            cand_dest: AtomicU64::new(0),
            cand_hash: AtomicU64::new(0),
            tpl: std::cell::UnsafeCell::new(None),
        }
    }
}

struct BlasTemplateTable {
    slots: Box<[BlasTemplateSlot]>,
    mask: usize,
    probe: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlasTemplateStats {
    hits: u64,
    misses: u64,
    evicts_collision: u64,
    evicts_sem_change: u64,
    evicts_gone: u64,
    admit_rejected: u64,
    cap: usize,
}

impl BlasTemplateStats {
    #[inline]
    fn evicts_total(self) -> u64 {
        self.evicts_collision
            .saturating_add(self.evicts_sem_change)
            .saturating_add(self.evicts_gone)
    }

    #[inline]
    fn hit_pct(self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            ((self.hits as f64) * 1000.0 / (total as f64)).round() / 10.0
        }
    }
}

struct BlasTemplateRing {
    /// Lazily heap-allocated ring (`BLAS_TPL_RING_CAP_LARGE` by default, or
    /// `BLAS_TPL_RING_CAP_LEGACY` when `LARP_RT_BLAS_TPL_LARGE=0`) for zero `.bss` bloat.
    table: OnceLock<BlasTemplateTable>,
    /// Fixed capacity override for unit tests (`0` = follow `LARP_RT_BLAS_TPL_LARGE`).
    cap_override: usize,
    /// Optional 2-hit admission-filter override for unit tests (`None` = follow `LARP_RT_BLAS_TPL_ADMIT`).
    admit_override: Option<bool>,
    count: AtomicU64,
    epoch: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    evicts_collision: AtomicU64,
    evicts_sem_change: AtomicU64,
    evicts_gone: AtomicU64,
    admit_rejected: AtomicU64,
    writers: Mutex<()>,
}

impl BlasTemplateRing {
    const fn new() -> Self {
        Self {
            table: OnceLock::new(),
            cap_override: 0,
            admit_override: None,
            count: AtomicU64::new(0),
            epoch: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evicts_collision: AtomicU64::new(0),
            evicts_sem_change: AtomicU64::new(0),
            evicts_gone: AtomicU64::new(0),
            admit_rejected: AtomicU64::new(0),
            writers: Mutex::new(()),
        }
    }

    #[cfg(test)]
    fn with_capacity(cap: usize) -> Self {
        Self::with_capacity_impl(cap, None)
    }

    #[cfg(test)]
    fn with_capacity_and_admit(cap: usize, admit_enabled: bool) -> Self {
        Self::with_capacity_impl(cap, Some(admit_enabled))
    }

    #[cfg(test)]
    fn with_capacity_impl(cap: usize, admit_override: Option<bool>) -> Self {
        assert!(cap.is_power_of_two() && cap >= POST_RING_PROBE);
        Self {
            table: OnceLock::new(),
            cap_override: cap,
            admit_override,
            count: AtomicU64::new(0),
            epoch: AtomicU64::new(1),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evicts_collision: AtomicU64::new(0),
            evicts_sem_change: AtomicU64::new(0),
            evicts_gone: AtomicU64::new(0),
            admit_rejected: AtomicU64::new(0),
            writers: Mutex::new(()),
        }
    }

    #[inline]
    fn admit_enabled(&self) -> bool {
        self.admit_override.unwrap_or_else(blas_tpl_admit_enabled)
    }

    #[inline]
    fn configured_cap(&self) -> usize {
        if self.cap_override != 0 {
            self.cap_override
        } else if blas_tpl_large_enabled() {
            BLAS_TPL_RING_CAP_LARGE
        } else {
            BLAS_TPL_RING_CAP_LEGACY
        }
    }

    #[inline]
    fn cap(&self) -> usize {
        if let Some(t) = self.table.get() {
            t.slots.len()
        } else {
            self.configured_cap()
        }
    }

    fn table(&self) -> &BlasTemplateTable {
        self.table.get_or_init(|| {
            let cap = self.configured_cap();
            debug_assert!(cap.is_power_of_two() && cap >= POST_RING_PROBE);
            let mut slots = Vec::with_capacity(cap);
            slots.resize_with(cap, BlasTemplateSlot::empty);
            let probe = if cap >= BLAS_TPL_RING_CAP_LARGE {
                BLAS_TPL_RING_PROBE_LARGE
            } else {
                BLAS_TPL_RING_PROBE_LEGACY
            };
            BlasTemplateTable {
                slots: slots.into_boxed_slice(),
                mask: cap - 1,
                probe,
            }
        })
    }

    #[inline]
    fn hash(dest: u64, mask: usize) -> usize {
        let mut x = dest ^ (dest >> 3);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^= x >> 33;
        (x as usize) & mask
    }

    #[inline]
    fn get_matching(&self, dest: u64, sem_hash: u64) -> Option<Arc<BlasTemplate>> {
        if dest == 0 || sem_hash == 0 || self.count.load(Ordering::Relaxed) == 0 {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let Some(table) = self.table.get() else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let start = Self::hash(dest, table.mask);
        for step in 0..table.probe {
            let slot = &table.slots[(start + step) & table.mask];
            let key = slot.dest.load(Ordering::Acquire);
            if key == 0 {
                break;
            }
            if key != dest {
                continue;
            }
            loop {
                let s = slot.state.load(Ordering::Relaxed);
                if (s & POST_WRITER_LOCK) != 0 {
                    std::hint::spin_loop();
                    continue;
                }
                if slot
                    .state
                    .compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    break;
                }
            }
            let matched = if slot.dest.load(Ordering::Relaxed) == dest
                && slot.sem_hash.load(Ordering::Relaxed) == sem_hash
            {
                // SAFETY: `reader_count >= 1 && !WRITER_LOCK` synchronized with writer's `Release`.
                unsafe { (&*slot.tpl.get()).clone() }
            } else {
                None
            };
            slot.state.fetch_sub(1, Ordering::Release);
            if matched.is_some() {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return matched;
            }
            break;
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Lock-free 2-hit admission filter (gated by `LARP_RT_BLAS_TPL_ADMIT`, default ON).
    /// Returns `true` only on the 2nd sighting of the exact same `(dest, sem_hash)` so
    /// 1-hit dynamic BLAS `sem_hash` churn never allocates `Arc<BlasTemplate>`, locks
    /// `writers`, or evicts a live static template.
    #[inline]
    fn admit(&self, dest: u64, sem_hash: u64) -> bool {
        if !self.admit_enabled() {
            return true;
        }
        if dest == 0 || sem_hash == 0 {
            return false;
        }
        let table = self.table();
        let start = Self::hash(dest, table.mask);
        let mut target_idx = None;
        let mut dead_idx = None;
        let mut oldest_idx = start;
        let mut oldest_gen = u64::MAX;
        for step in 0..table.probe {
            let idx = (start + step) & table.mask;
            let slot = &table.slots[idx];
            let key = slot.dest.load(Ordering::Acquire);
            if key == dest || key == 0 {
                target_idx = Some(idx);
                break;
            }
            if dead_idx.is_none() && slot.sem_hash.load(Ordering::Relaxed) == 0 {
                dead_idx = Some(idx);
            }
            let g = slot.epoch.load(Ordering::Relaxed);
            if g < oldest_gen {
                oldest_gen = g;
                oldest_idx = idx;
            }
        }
        let idx = target_idx.or(dead_idx).unwrap_or(oldest_idx);
        let slot = &table.slots[idx];
        if slot.cand_dest.load(Ordering::Relaxed) == dest
            && slot.cand_hash.load(Ordering::Relaxed) == sem_hash
        {
            return true;
        }
        slot.cand_dest.store(dest, Ordering::Relaxed);
        slot.cand_hash.store(sem_hash, Ordering::Relaxed);
        self.admit_rejected.fetch_add(1, Ordering::Relaxed);
        false
    }

    fn insert(&self, dest: u64, mut tpl: Arc<BlasTemplate>) {
        if dest == 0 || tpl.sem_hash == 0 {
            return;
        }
        let table = self.table();
        let sem_hash = tpl.sem_hash;
        let (old, evict_kind) = {
            let _w = self.writers.lock().unwrap_or_else(|e| e.into_inner());
            let start = Self::hash(dest, table.mask);
            let mut target = None;
            let mut dead_idx = None;
            let mut oldest_idx = start;
            let mut oldest_gen = u64::MAX;
            for step in 0..table.probe {
                let idx = (start + step) & table.mask;
                let slot = &table.slots[idx];
                let key = slot.dest.load(Ordering::Relaxed);
                if key == dest || key == 0 {
                    target = Some((idx, key == 0));
                    break;
                }
                if dead_idx.is_none() && slot.sem_hash.load(Ordering::Relaxed) == 0 {
                    dead_idx = Some(idx);
                }
                let g = slot.epoch.load(Ordering::Relaxed);
                if g < oldest_gen {
                    oldest_gen = g;
                    oldest_idx = idx;
                }
            }
            let (idx, was_empty) = target
                .or_else(|| dead_idx.map(|i| (i, false)))
                .unwrap_or((oldest_idx, false));
            let slot = &table.slots[idx];
            let epoch = self.epoch.fetch_add(1, Ordering::Relaxed);
            slot.state.fetch_or(POST_WRITER_LOCK, Ordering::Acquire);
            while (slot.state.load(Ordering::Acquire) & !POST_WRITER_LOCK) != 0 {
                std::hint::spin_loop();
            }
            let prev_dest = slot.dest.load(Ordering::Relaxed);
            let prev_hash = slot.sem_hash.load(Ordering::Relaxed);
            // Never let a `copy_len`-only batch insert wipe an existing populated
            // `decode_plan` for the exact same `(dest, sem_hash)`.
            if prev_dest == dest && prev_hash == sem_hash && tpl.decode_plan.is_empty() {
                // SAFETY: `WRITER_LOCK` is set and all active readers have drained with `Release`.
                let existing = unsafe { (&*slot.tpl.get()).as_ref() };
                if let Some(existing) = existing
                    && !existing.decode_plan.is_empty()
                {
                    if existing.copy_len == tpl.copy_len {
                        slot.epoch.store(epoch, Ordering::Relaxed);
                        slot.state.fetch_and(!POST_WRITER_LOCK, Ordering::Release);
                        return;
                    }
                    tpl = Arc::new(BlasTemplate {
                        sem_hash,
                        copy_len: tpl.copy_len,
                        decode_bytes: existing.decode_bytes,
                        decode_plan: existing.decode_plan.clone(),
                    });
                }
            }
            // SAFETY: `WRITER_LOCK` is set and all active readers have drained with `Release`.
            let old = unsafe { (&mut *slot.tpl.get()).replace(tpl) };
            slot.sem_hash.store(sem_hash, Ordering::Relaxed);
            slot.epoch.store(epoch, Ordering::Relaxed);
            slot.dest.store(dest, Ordering::Release);
            slot.state.fetch_and(!POST_WRITER_LOCK, Ordering::Release);
            if was_empty {
                self.count.fetch_add(1, Ordering::Release);
            }
            let evict_kind = if old.is_some() {
                if prev_dest != dest {
                    1u8
                } else if prev_hash != sem_hash {
                    2u8
                } else {
                    0u8
                }
            } else {
                0u8
            };
            (old, evict_kind)
        };
        match evict_kind {
            1 => {
                self.evicts_collision.fetch_add(1, Ordering::Relaxed);
            }
            2 => {
                self.evicts_sem_change.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        drop(old);
    }

    fn invalidate(&self, dest: u64) {
        if dest == 0 {
            return;
        }
        let Some(table) = self.table.get() else {
            return;
        };
        let old = {
            let _w = self.writers.lock().unwrap_or_else(|e| e.into_inner());
            let start = Self::hash(dest, table.mask);
            let mut found = None;
            for step in 0..table.probe {
                let idx = (start + step) & table.mask;
                let slot = &table.slots[idx];
                if slot.cand_dest.load(Ordering::Relaxed) == dest {
                    slot.cand_dest.store(0, Ordering::Relaxed);
                    slot.cand_hash.store(0, Ordering::Relaxed);
                }
                let key = slot.dest.load(Ordering::Relaxed);
                if key == 0 {
                    break;
                }
                if key == dest {
                    found = Some(idx);
                    break;
                }
            }
            let Some(idx) = found else {
                return;
            };
            let slot = &table.slots[idx];
            slot.state.fetch_or(POST_WRITER_LOCK, Ordering::Acquire);
            while (slot.state.load(Ordering::Acquire) & !POST_WRITER_LOCK) != 0 {
                std::hint::spin_loop();
            }
            slot.sem_hash.store(0, Ordering::Relaxed);
            slot.cand_dest.store(0, Ordering::Relaxed);
            slot.cand_hash.store(0, Ordering::Relaxed);
            // SAFETY: `WRITER_LOCK` is set and all active readers have drained with `Release`.
            let old = unsafe { (&mut *slot.tpl.get()).take() };
            slot.state.fetch_and(!POST_WRITER_LOCK, Ordering::Release);
            old
        };
        if old.is_some() {
            self.evicts_gone.fetch_add(1, Ordering::Relaxed);
        }
        drop(old);
    }

    #[inline]
    fn stats(&self) -> BlasTemplateStats {
        BlasTemplateStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evicts_collision: self.evicts_collision.load(Ordering::Relaxed),
            evicts_sem_change: self.evicts_sem_change.load(Ordering::Relaxed),
            evicts_gone: self.evicts_gone.load(Ordering::Relaxed),
            admit_rejected: self.admit_rejected.load(Ordering::Relaxed),
            cap: self.cap(),
        }
    }
}

static BLAS_TEMPLATES: BlasTemplateRing = BlasTemplateRing::new();

/// Computes the strict semantic BLAS-template hash from header `(flags, count)`
/// and geometry descriptor words `(type, flags&3, has_xform, idx_fmt, vtx_fmt,
/// idx_count, vtx_count, ib, vb, stride_word)`. NEVER hashes transient `hdr[4..6]`!
#[inline]
fn blas_template_hash_from_words(flags: u32, count: u32, geom_words: &[[u32; 14]]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, u64::from(flags & 0x3F));
    mix(&mut h, u64::from(count));
    for w in geom_words {
        mix(&mut h, u64::from(w[0])); // type
        mix(&mut h, u64::from(w[1] & 3)); // geom flags
        mix(&mut h, u64::from((w[2] | w[3]) != 0)); // has transform
        mix(&mut h, u64::from(w[4])); // index_format
        mix(&mut h, u64::from(w[5])); // vertex_format
        mix(&mut h, u64::from(w[6])); // index_count
        mix(&mut h, u64::from(w[7])); // vertex_count
        mix(&mut h, u64::from(w[8]) | (u64::from(w[9]) << 32)); // ib
        mix(&mut h, u64::from(w[10]) | (u64::from(w[11]) << 32)); // vb
        mix(&mut h, u64::from(w[12] & 0xFFFF)); // stride + swap bit
    }
    if h == 0 { 1 } else { h }
}

/// The title copies `len` bytes from `from` to `to` on `l` (its `CopyBufferRegion`). True if
/// `from` is a post-build slot the host answered ([`give_sizes`]): the title's copy of a
/// compacted size into the entry's readback buffer, which its CPU reads through `Map`
/// (`tex_readback_first_qword_q`). The host's size is stored at `to` when this list has run, in
/// place of the copy (the slot's bytes in title memory are not the answer when the copy is
/// recorded).
pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64) -> bool {
    if len != 8 {
        return false;
    }
    wait_if_inflight_post_dest(from as u64);
    let Some((post, at)) = SLOTS.get(from as u64) else {
        return false;
    };
    let what = match &post.pending {
        Some(p) => crate::queue::Written::MappedAfterRt(at, Arc::as_ptr(p) as usize),
        None => crate::queue::Written::Mapped(at),
    };
    l.defer_write(to as *mut u8, what, 8);
    l.hold(Box::new(post));
    C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
    true
}

fn map() -> std::sync::RwLockWriteGuard<'static, Option<StructureMap>> {
    MAP.write().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn map_read() -> std::sync::RwLockReadGuard<'static, Option<StructureMap>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

/// Changes of what a top level's instance pass reads of the bottom levels in [`MAP`] (their
/// name, card address, buffer and copy), counted under the map's lock: [`live`] makes its
/// table again only after one.
static BOTTOMS: AtomicU64 = AtomicU64::new(1);

/// What the instance pass reads of a bottom level, with the chunks of its span (what a top
/// level built over it holds of its memory) and its OMM array set identity; `None` for a top level.
#[allow(clippy::type_complexity)]
fn bottom(s: &Structure) -> Option<(u64, usize, usize, Option<(u64, u32, u32)>, usize)> {
    use windows::core::Interface;
    (!s.top).then(|| {
        (
            s.gpu,
            s.resource.as_raw() as usize,
            s.range.as_ref().map_or(0, |r| r.as_ptr() as usize),
            s.span.as_ref().map(|p| p.chunks()),
            s.omms.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize),
        )
    })
}

/// Compact snapshot of a live top-level acceleration structure (TLAS) stored in
/// [`TOP_CACHE`] so `rt::structure()` on render threads never binary-searches
/// the 2,000+ entry `MAP` `BTreeMap` or contends with BLAS updates on `MAP.write()`.
struct TopCached {
    gpu: u64,
    size: u64,
    resource: ID3D12Resource,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
    ranges: Option<Arc<Vec<Arc<Range>>>>,
    range: Option<Arc<Range>>,
    /// Shared per-AS `rt::buildq` completion fence (same `Option<Arc>` as `Structure::ready_fence`).
    ready_fence: Option<Arc<AtomicU64>>,
    /// Recording host list and submission state (`W14A-13`, `60-vodka-rdna` `5544554`).
    recorded: Recorded,
    /// Earlier versions still visible to lists that cannot yet see `recorded`.
    earlier: Vec<Earlier>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for TopCached {}
// SAFETY: as above.
unsafe impl Sync for TopCached {}

/// Deferred keep-alive populated by `larp-rt-record` once an in-place async TLAS
/// rebuild publishes to `TOP_CACHE`, so read-only `rt::structure()` can bind the
/// unchanged `(gpu, array)` immediately while keeping the new `holds`/`ranges`/`span`
/// alive on its `HostList` until reset.
#[allow(dead_code)]
struct TopKeepAlive {
    resource: ID3D12Resource,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
    ranges: Option<Arc<Vec<Arc<Range>>>>,
    range: Option<Arc<Range>>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for TopKeepAlive {}
// SAFETY: as above.
unsafe impl Sync for TopKeepAlive {}

impl From<&TopCached> for TopKeepAlive {
    fn from(s: &TopCached) -> Self {
        Self {
            resource: s.resource.clone(),
            span: s.span.clone(),
            holds: s.holds.clone(),
            ranges: s.ranges.clone(),
            range: s.range.clone(),
        }
    }
}

/// Maximum pipelined chain depth for back-to-back in-place full TLAS rebuilds of the
/// same destination address before [`rt::structure`] falls back to waiting on `done_cv`.
const MAX_TOP_HOLD_CHAIN: u8 = 4;

/// Chainable deferred keep-alive populated by `larp-rt-record` when an in-place async
/// TLAS rebuild publishes to `TOP_CACHE`. Chaining `prev` keeps every earlier pipelined
/// rebuild's `holds`/`ranges`/`span` alive on any `HostList` that bound `dest` before
/// those builds finished recording.
struct TopHoldSlot {
    slot: OnceLock<TopKeepAlive>,
    #[allow(dead_code)]
    prev: Option<Arc<TopHoldSlot>>,
    depth: u8,
}

impl TopHoldSlot {
    #[inline]
    fn new(prev: Option<Arc<TopHoldSlot>>) -> Self {
        let depth = prev.as_ref().map_or(1, |p| p.depth.saturating_add(1));
        Self { slot: OnceLock::new(), prev, depth }
    }
}

/// Inline-0/1 container for pending TLAS keep-alive slots carried by an async build job
/// (avoids a heap `Vec` on every BLAS batch and every single-TLAS batch).
enum TopKeeps {
    Empty,
    One(u64, Arc<TopHoldSlot>),
    Many(Vec<(u64, Arc<TopHoldSlot>)>),
}

impl TopKeeps {
    #[inline]
    fn push(&mut self, dest: u64, slot: Arc<TopHoldSlot>) {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => *self = Self::One(dest, slot),
            Self::One(d0, s0) => *self = Self::Many(vec![(d0, s0), (dest, slot)]),
            Self::Many(mut v) => {
                v.push((dest, slot));
                *self = Self::Many(v);
            }
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    fn contains_dest(&self, dest: u64) -> bool {
        match self {
            Self::Empty => false,
            Self::One(d, _) => *d == dest,
            Self::Many(v) => v.iter().any(|&(d, _)| d == dest),
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(u64, &Arc<TopHoldSlot>)) {
        match self {
            Self::Empty => {}
            Self::One(d, s) => f(*d, s),
            Self::Many(v) => {
                for (d, s) in v {
                    f(*d, s);
                }
            }
        }
    }
}

#[inline]
fn range_arc_raw(r: &Option<Arc<Range>>) -> *const Range {
    r.as_ref().map_or(std::ptr::null(), Arc::as_ptr)
}

static TOP_CACHE: std::sync::RwLock<Vec<(u64, TopCached)>> = std::sync::RwLock::new(Vec::new());
/// Bumped on every `TOP_CACHE` mutation so lock-separated reads (never nested with
/// `RT_RECORD_WORKER.state`) can detect concurrent TLAS cache changes safely (including `size`).
static TOP_CACHE_GEN: AtomicU64 = AtomicU64::new(0);
/// Bumped only when `TOP_CACHE` adds/removes a key or changes an entry's `(gpu, resource, range)`,
/// so unrelated or identical-layout in-place TLAS rebuilds do not spuriously reject async holds.
static TOP_CACHE_LAYOUT_GEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn top_cache_contains(at: u64) -> bool {
    let tops = TOP_CACHE.read().unwrap_or_else(|e| e.into_inner());
    tops.iter().any(|(k, _)| *k == at)
}

#[inline]
fn top_cache_overlaps(from: u64, to: u64) -> bool {
    let tops = TOP_CACHE.read().unwrap_or_else(|e| e.into_inner());
    tops.iter().any(|&(k, _)| k >= from && k < to)
}

fn top_cache_put(at: u64, s: &Structure) {
    let mut tops = TOP_CACHE.write().unwrap_or_else(|e| e.into_inner());
    let prev = tops.iter().find(|(k, _)| *k == at).map(|(_, old)| old);
    let earlier = earlier_from_cached(prev);
    let entry = TopCached {
        gpu: s.gpu,
        size: s.size,
        resource: s.resource.clone(),
        span: s.span.clone(),
        holds: s.holds.clone(),
        ranges: s.ranges.clone(),
        range: s.range.as_ref().map(RangeOwner::arc),
        ready_fence: s.ready_fence.clone(),
        recorded: s.recorded.clone(),
        earlier,
    };
    let layout_changed = if let Some(slot) = tops.iter_mut().find(|(k, _)| *k == at) {
        let changed = slot.1.gpu != entry.gpu
            || slot.1.resource.as_raw() != entry.resource.as_raw()
            || range_arc_raw(&slot.1.range) != range_arc_raw(&entry.range);
        slot.1 = entry;
        changed
    } else {
        tops.push((at, entry));
        true
    };
    TOP_CACHE_GEN.fetch_add(1, Ordering::Release);
    if layout_changed {
        TOP_CACHE_LAYOUT_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Returns the per-AS `rt::buildq` `ready_fence` for a live top-level structure
/// at title address `title` (`None` if not currently cached in `TOP_CACHE`).
pub(super) fn tlas_ready_fence(title: u64) -> Option<u64> {
    let tops = TOP_CACHE.read().unwrap_or_else(|e| e.into_inner());
    tops.iter()
        .find(|(k, _)| *k == title)
        .map(|(_, s)| s.ready_fence.as_ref().map_or(0, |f| f.load(Ordering::Acquire)))
}

fn top_cache_remove(at: u64) {
    let mut tops = TOP_CACHE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = tops.iter().position(|(k, _)| *k == at) {
        tops.swap_remove(idx);
        TOP_CACHE_GEN.fetch_add(1, Ordering::Release);
        TOP_CACHE_LAYOUT_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Returns `old` cloned unless `new` points to the same `Arc` allocation.
fn unless_same<T>(old: &Option<Arc<T>>, new: &Option<Arc<T>>) -> Option<Arc<T>> {
    match (old, new) {
        (Some(o), Some(n)) if Arc::ptr_eq(o, n) => None,
        (Some(o), _) => Some(o.clone()),
        _ => None,
    }
}

/// Contents of a replaced structure kept on the recording `HostList` until the list's GPU work
/// completes (`W11A-9`, `56-mothercore c7473d5`): prevents record-time release from racing the
/// in-flight command list (and works for both inline graphics and `buildq` async-compute lists).
struct ReplacedKeep {
    #[allow(dead_code)]
    holds: Option<Arc<Holds>>,
    #[allow(dead_code)]
    span: Option<Arc<Span>>,
    #[allow(dead_code)]
    omms: Option<Arc<Omms>>,
}

fn replaced_keep(
    old: &Structure,
    new_top: bool,
    new_holds: &Option<Arc<Holds>>,
    new_span: &Option<Arc<Span>>,
    new_omms: &Option<Arc<Omms>>,
) -> Option<ReplacedKeep> {
    let (holds, span) = if old.top && new_top {
        (unless_same(&old.holds, new_holds), unless_same(&old.span, new_span))
    } else if old.top {
        // Keep the old TLAS's BLAS holds and backing span even if overwritten by a non-top build.
        (old.holds.clone(), old.span.clone())
    } else {
        (None, None)
    };
    let omms = if !old.top { unless_same(&old.omms, new_omms) } else { None };
    (holds.is_some() || span.is_some() || omms.is_some()).then_some(ReplacedKeep { holds, span, omms })
}

/// Maps `s` at `at` in a single hash lookup when overwriting an existing entry
/// (~94.8% of builds), computing `keep_fn(&old, &new)` in place before swapping
/// so callers avoid a separate `m.get(&at)` + `m.insert(at, s)` pair.
#[must_use]
fn put_with_keep<K>(
    m: &mut StructureMap,
    at: u64,
    s: Structure,
    keep_fn: impl FnOnce(&Structure, &Structure) -> Option<K>,
) -> (Option<Structure>, Option<K>) {
    let new = bottom(&s);
    let is_top = s.top;
    if is_top {
        top_cache_put(at, &s);
        // Consume any initial block seed strictly in `MAP -> BLOCKS` order (`W14A-13`, `67-moist-larp` `bc1e75d2`).
        if !m.by_addr.contains_key(&at) {
            let seed = blocks().by_gpu.get_mut(&at).and_then(|b| b.seed.take());
            if let Some(seed) = seed.filter(|_| s.gpu == at) {
                let _ = seed.producer.set(FirstTop {
                    _span: s.span.clone(),
                    _holds: s.holds.clone(),
                    _array: s.range.as_ref().map(RangeOwner::arc),
                    _ranges: s.ranges.clone(),
                });
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    with(&ENDED, |e| e.remove(&at));
    if let Some(slot) = m.get_mut(&at) {
        let keep = keep_fn(slot, &s);
        let old_is_top = slot.top;
        let old_bottom = bottom(slot);
        let old = std::mem::replace(slot, s);
        if !is_top && old_is_top {
            top_cache_remove(at);
        }
        if new != old_bottom {
            mark_bottom_dirty(at);
            BOTTOMS.fetch_add(1, Ordering::Release);
        }
        return (Some(old), keep);
    }
    let old = m.insert(at, s);
    if !is_top && old.as_ref().is_some_and(|o| o.top) {
        top_cache_remove(at);
    }
    if new != old.as_ref().and_then(bottom) {
        mark_bottom_dirty(at);
        BOTTOMS.fetch_add(1, Ordering::Release);
    }
    (old, None)
}

/// Maps `s` at `at`, returning any replaced structure so callers can drop it
/// OUTSIDE `MAP.write()` (avoiding nested `POOL`/`SPARSE`/`SLABS`/`DECODE_SLABS` locks).
#[must_use]
fn put(m: &mut StructureMap, at: u64, s: Structure) -> Option<Structure> {
    if !s.top && s.size > 0 && FADING_NONEMPTY.load(Ordering::Acquire) {
        fading_on_alloc_defer_drop(at, s.size);
    }
    put_with_keep(m, at, s, |_, _| None::<()>).0
}

/// Takes the structure mapped at `at` out.
fn gone(m: &mut StructureMap, at: u64) -> Option<Structure> {
    let old = m.remove(&at);
    if let Some(ref s) = old {
        if s.top {
            top_cache_remove(at);
        } else {
            mark_bottom_dirty(at);
            BOTTOMS.fetch_add(1, Ordering::Release);
            BLAS_TEMPLATES.invalidate(at);
            if !s.omm_arrays.is_empty() || omm::device_ok() || omm::tier0_enabled() {
                let mut retired = Vec::new();
                omm::take_blas_omms(at, &mut retired);
                if !retired.is_empty() {
                    crate::host::retire_as(crate::host::Retiring::RtStructure, 0, retired);
                }
                omm::clear_blas_sources(at);
            }
            if ENROLLED_REHYDRATE_NONEMPTY.load(Ordering::Relaxed)
                || PENDING_OMM_REHYDRATE_COUNT.load(Ordering::Relaxed) > 0
            {
                omm_rehydrate_evict(at);
            }
        }
    }
    old
}

/// 4 MiB address buckets for incremental [`Live`] BLAS table assembly
/// (`LARP_RT_LIVE_CHUNKED` + `LARP_RT_DIRTY_LIVE_TABLE=0` kill-switch).
const LIVE_CHUNK_SHIFT: u32 = 22;

#[inline]
fn parse_rt_dirty_live_table(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|w| v.trim().eq_ignore_ascii_case(w))
    })
}

/// Default ON (`LARP_RT_DIRTY_LIVE_TABLE=0`/`off`/`false`/`no` disables):
/// 4 MiB dirty-paged incremental [`Live`] table updates (`02-larpcity` `#799`, `FN2-GFX.5`).
#[inline]
fn rt_dirty_live_table_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_rt_dirty_live_table(std::env::var("LARP_RT_DIRTY_LIVE_TABLE").ok().as_deref()))
}

static LIVE_PAGES_UPDATED: AtomicU64 = AtomicU64::new(0);
static LIVE_PAGES_SKIPPED_CLEAN: AtomicU64 = AtomicU64::new(0);
static LIVE_TABLE_DIRTY_PAGES: AtomicU64 = AtomicU64::new(0);
static LIVE_TABLE_SLOT_PAGES: AtomicU64 = AtomicU64::new(0);
static LIVE_TABLE_FULL_REBUILDS: AtomicU64 = AtomicU64::new(0);

/// Page size for dirty-tracked RT live table pages (4 MiB, matching `LIVE_CHUNK_SHIFT`).
const LIVE_TABLE_PAGE_BYTES: u64 = 1u64 << LIVE_CHUNK_SHIFT;
/// Maximum dirty 4 MiB keyspace pages patched incrementally before falling back to full rebuild.
const LIVE_TABLE_INCREMENTAL_MAX_PAGES: usize = 64;

/// Pure decision helper checking whether a dirty-page batch stays within the
/// incremental page cap (`<= LIVE_TABLE_INCREMENTAL_MAX_PAGES`) and 50% hash-table
/// load-factor ceiling given the upper bound on net peak entry growth.
#[inline]
const fn live_table_incremental_allows(
    dirty_pages_len: usize,
    live_entries: usize,
    peak_growth_upper: usize,
    cur_cap: usize,
) -> bool {
    dirty_pages_len <= LIVE_TABLE_INCREMENTAL_MAX_PAGES
        && live_entries
            .saturating_add(peak_growth_upper)
            .saturating_mul(2)
            <= cur_cap
}

/// Stage 0 counters for 4 MiB dirty-paged RT live-table updates: `(updated, skipped_clean)`.
pub(crate) fn live_page_stats() -> (u64, u64) {
    (
        LIVE_PAGES_UPDATED.load(Ordering::Relaxed),
        LIVE_PAGES_SKIPPED_CLEAN.load(Ordering::Relaxed),
    )
}

/// Stage 0 counters for incremental 4 MiB dirty-paged hash-table updates:
/// `(rt_live_table_dirty_pages, rt_live_table_full_rebuilds)`.
pub(crate) fn live_table_page_stats() -> (u64, u64) {
    (
        LIVE_TABLE_DIRTY_PAGES.load(Ordering::Relaxed),
        LIVE_TABLE_FULL_REBUILDS.load(Ordering::Relaxed),
    )
}

/// Compact multi-word bitset tracking dirty 4 MiB table-relative byte pages (`02-larpcity #799`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DirtyPageBitset {
    words: Vec<u64>,
}

impl DirtyPageBitset {
    #[inline]
    fn mark(&mut self, page_idx: usize) {
        let word = page_idx >> 6;
        if word >= self.words.len() {
            self.words.resize(word + 1, 0);
        }
        self.words[word] |= 1u64 << (page_idx & 63);
    }

    #[inline]
    fn mark_byte_range(&mut self, start_byte: u64, len_bytes: u64) {
        if len_bytes == 0 {
            return;
        }
        let end_byte = start_byte.saturating_add(len_bytes - 1);
        let first = (start_byte / LIVE_TABLE_PAGE_BYTES) as usize;
        let last = (end_byte / LIVE_TABLE_PAGE_BYTES) as usize;
        for page in first..=last {
            self.mark(page);
        }
    }

    #[cfg(test)]
    #[inline]
    fn is_dirty(&self, page_idx: usize) -> bool {
        let word = page_idx >> 6;
        self.words
            .get(word)
            .is_some_and(|&bits| (bits & (1u64 << (page_idx & 63))) != 0)
    }

    #[inline]
    fn dirty_count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    fn take_dirty_pages(&mut self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.dirty_count());
        for (wi, word) in self.words.iter_mut().enumerate() {
            let mut bits = *word;
            *word = 0;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                out.push((wi << 6) + b);
            }
        }
        out
    }
}

/// Applies incremental 4 MiB dirty-page rebuilds to `chunks`, returning `(updated, skipped_clean)`.
fn update_dirty_live_pages<P>(
    chunks: &mut BTreeMap<u64, P>,
    dirty: impl IntoIterator<Item = u64>,
    mut make: impl FnMut(u64) -> Option<P>,
) -> (u64, u64) {
    let existing = chunks.len() as u64;
    let mut updated = 0u64;
    let mut dirty_existing = 0u64;
    for b in dirty {
        updated += 1;
        if chunks.contains_key(&b) {
            dirty_existing += 1;
        }
        match make(b) {
            Some(c) => {
                chunks.insert(b, c);
            }
            None => {
                chunks.remove(&b);
            }
        }
    }
    (updated, existing.saturating_sub(dirty_existing))
}

struct DirtyBuckets {
    full_rebuild: bool,
    buckets: Option<crate::host::FastSet<u64>>,
}

static DIRTY_BUCKETS: Mutex<DirtyBuckets> = Mutex::new(DirtyBuckets {
    full_rebuild: true,
    buckets: None,
});

#[inline]
pub(super) fn mark_bottom_dirty(at: u64) {
    if !crate::perf_flags::rt_live_chunked() || !rt_dirty_live_table_enabled() {
        return;
    }
    let mut d = DIRTY_BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
    if !d.full_rebuild {
        d.buckets.get_or_insert_with(Default::default).insert(at >> LIVE_CHUNK_SHIFT);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingRow {
    title: u64,
    build_gen: u64,
    list: u64,
}

struct LiveChunk {
    table: Vec<u64>,
    offsets: Vec<u32>,
    unique_buffers: Vec<ID3D12Resource>,
    entries: Vec<LiveEntry>,
    /// Unsubmitted BLAS rows paired with their live [`Recorded`] submission handle so
    /// [`live_chunked`] automatically filters out rows once their recording list submits
    /// (preventing permanent `pending_rows` poisoning of `upload_live_tables_paged`).
    pending_rows: Vec<(PendingRow, Recorded)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for LiveChunk {}
unsafe impl Sync for LiveChunk {}

static LIVE_CHUNKS: Mutex<BTreeMap<u64, Arc<LiveChunk>>> = Mutex::new(BTreeMap::new());

/// `W14C-9` (`72-kittygasm 87a87c9`): deduplicates hold vectors by pointer identity
/// so repeated BLAS references inside a 4 MiB chunk never retain duplicate clones.
#[cfg_attr(not(test), allow(dead_code))]
fn dedup_by_ptr<T>(items: &mut Vec<T>, mut key: impl FnMut(&T) -> usize) {
    items.sort_unstable_by_key(&mut key);
    items.dedup_by_key(|item| key(item));
}

/// `W14C-9` (`72-kittygasm 87a87c9`): splits cached 4 MiB `LIVE_CHUNKS` into clean
/// reusable chunks and evicted dirty chunks so scene transitions release unloaded BLAS holds.
fn prune_dirty_chunks<P>(
    chunks: &BTreeMap<u64, Arc<P>>,
    dirty: &std::collections::BTreeSet<u64>,
) -> (BTreeMap<u64, Arc<P>>, Vec<Arc<P>>) {
    let mut clean = BTreeMap::new();
    let mut evicted = Vec::new();
    for (&id, chunk) in chunks {
        if dirty.contains(&id) {
            evicted.push(chunk.clone());
        } else {
            clean.insert(id, chunk.clone());
        }
    }
    (clean, evicted)
}

/// Retires dirty 4 MiB `LIVE_CHUNKS` entries while keeping clean unchanged chunks warm
/// (`W14C-9`, `72-kittygasm 87a87c9`). Safe to call periodically after GPU submissions complete.
#[allow(dead_code)]
pub(crate) fn prune_live() {
    let dirty_snapshot: std::collections::BTreeSet<u64> = {
        let mut d = DIRTY_BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
        if d.full_rebuild {
            d.buckets.take();
            let evicted: Vec<Arc<LiveChunk>> = std::mem::take(&mut *LIVE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner()))
                .into_values()
                .collect();
            drop(d);
            if !evicted.is_empty() {
                crate::host::retire_as(crate::host::Retiring::RtStructure, 0, evicted);
            }
            return;
        }
        let Some(dirty) = d.buckets.take() else { return };
        dirty.into_iter().collect()
    };
    let evicted = {
        let mut chunks = LIVE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        let (clean, evicted) = prune_dirty_chunks(&chunks, &dirty_snapshot);
        *chunks = clean;
        evicted
    };
    if !evicted.is_empty() {
        crate::host::retire_as(crate::host::Retiring::RtStructure, 0, evicted);
    }
}

fn build_live_chunk<'a>(iter: impl Iterator<Item = (u64, &'a Structure)>) -> Option<Arc<LiveChunk>> {
    use windows::core::Interface;
    let mut table: Vec<u64> = Vec::new();
    let mut offsets: Vec<u32> = Vec::new();
    let mut unique_buffers: Vec<ID3D12Resource> = Vec::new();
    let mut seen_ptrs: Vec<usize> = Vec::new();
    let mut entries: Vec<LiveEntry> = Vec::new();
    let mut pending_rows: Vec<(PendingRow, Recorded)> = Vec::new();
    for (address, s) in iter {
        if s.top || s.abandoned.load(Ordering::Acquire) {
            continue;
        }
        if !s.recorded.submitted() {
            pending_rows.push((
                PendingRow {
                    title: address,
                    build_gen: s.build_gen,
                    list: s.recorded.list,
                },
                s.recorded.clone(),
            ));
        }
        table.push(address);
        table.push(s.gpu);
        offsets.push(s.range.as_ref().map_or(NONE, |r| r.at as u32));
        let raw = s.resource.as_raw() as usize;
        let buffer_idx = if let Some(pos) = seen_ptrs.iter().position(|&p| p == raw) {
            pos as u32
        } else {
            let idx = unique_buffers.len() as u32;
            seen_ptrs.push(raw);
            unique_buffers.push(s.resource.clone());
            idx
        };
        entries.push(LiveEntry {
            buffer_idx,
            lease: s.lease.clone(),
            span: s.span.clone(),
            range: s.range.as_ref().map(RangeOwner::arc),
            omms: s.omms.clone(),
        });
    }
    if offsets.is_empty() {
        return None;
    }
    Some(Arc::new(LiveChunk { table, offsets, unique_buffers, entries, pending_rows }))
}

/// Appends bottom-level entries and their optional holds. The table and offsets have one
/// item per bottom level; the hold lists and ranges contain only present values.
#[cfg(test)]
#[allow(clippy::type_complexity)]
fn live_parts<'a, I, B, L, S, R>(
    items: I,
    count: usize,
) -> (Vec<u64>, Vec<u32>, Vec<B>, Vec<L>, Vec<S>, Vec<R>)
where
    I: IntoIterator<
        Item = (
            bool,
            u64,
            u64,
            u32,
            &'a B,
            Option<&'a L>,
            Option<&'a S>,
            Option<&'a R>,
        ),
    >,
    B: Clone + 'a,
    L: Clone + 'a,
    S: Clone + 'a,
    R: Clone + 'a,
{
    let mut table = Vec::with_capacity(count * 2);
    let mut offsets = Vec::with_capacity(count);
    let mut buffers = Vec::with_capacity(count);
    let mut leases = Vec::with_capacity(count);
    let mut spans = Vec::with_capacity(count);
    let mut ranges = Vec::with_capacity(count);
    for (top, address, gpu, offset, buffer, lease, span, range) in items {
        if top {
            continue;
        }
        table.extend_from_slice(&[address, gpu]);
        offsets.push(offset);
        buffers.push(buffer.clone());
        if let Some(lease) = lease {
            leases.push(lease.clone());
        }
        if let Some(span) = span {
            spans.push(span.clone());
        }
        if let Some(range) = range {
            ranges.push(range.clone());
        }
    }
    (table, offsets, buffers, leases, spans, ranges)
}

/// Per-bottom-level hold metadata aligned 1:1 with [`Live::offsets`] and
/// [`Live::table`] pairs (`table[2 * i]` = title address), enabling exact
/// per-TLAS subsetting so an infrequently rebuilt TLAS never pins unloaded
/// bottom levels from other districts in VRAM.
struct LiveEntry {
    buffer_idx: u32,
    lease: Option<Arc<Lease>>,
    span: Option<Arc<Span>>,
    range: Option<Arc<Range>>,
    omms: Option<Arc<Omms>>,
}

/// Byte layout of the packed GPU buffer holding a [`Live`] snapshot's `(table, offsets)`
/// arrays: `(offsets_byte_offset, total_buffer_bytes)` (`#1444`).
fn live_table_layout(table_words: usize, offset_words: usize) -> (u64, u64) {
    let table_bytes = (table_words as u64 * 8).max(16);
    let offsets_at = table_bytes.next_multiple_of(256);
    let offsets_bytes = (offset_words as u64 * 4).max(16);
    let total = (offsets_at + offsets_bytes).next_multiple_of(256);
    (offsets_at, total)
}

/// Minimum size of a bump-suballocated GPU slab holding [`LiveGpu`] snapshots:
/// 4 MiB on <=13 GiB cards (fits multiple O(1) hash-table snapshots without rolling),
/// scaling to 8 MiB on >=16 GiB / RTX 5090 cards.
fn live_slab_min(adapter_vram: u64) -> u64 {
    if adapter_vram > (13 << 30) {
        8 << 20
    } else {
        4 << 20
    }
}

/// 32-bit bijective hash mixer for 64-bit title BLAS addresses (`lo`, `hi`).
/// Kept bit-identical to `rt_hash()` in the `INSTANCES` HLSL compute shader
/// (all arithmetic is exact 32-bit unsigned wrapping).
#[inline]
fn rt_hash_mix(lo: u32, hi: u32) -> u32 {
    let mut h = (lo >> 8).wrapping_add(hi.wrapping_shl(24)) ^ hi.wrapping_mul(0x9E37_79B1);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}

/// Populates `htable` and `hoffsets` in place with a power-of-2 open-addressed GPU
/// hash table (`<= 50%` load factor, `~1.3` probes avg) from sorted `(title_addr, gpu_addr)`
/// pairs and `offsets`, replacing the 15-step dependent binary search in `INSTANCES`.
/// Empty slots store `title_addr == 0` (title BLAS addresses are always non-zero).
fn fill_live_hash_table(table: &[u64], offsets: &[u32], htable: &mut Vec<u64>, hoffsets: &mut Vec<u32>) -> u32 {
    let n = offsets.len().min(table.len() / 2);
    if n == 0 {
        htable.clear();
        htable.extend_from_slice(&[0u64, 0u64]);
        hoffsets.clear();
        hoffsets.push(NONE);
        return 0;
    }
    let cap = n.saturating_mul(2).next_power_of_two().max(64);
    let mask = (cap - 1) as u32;
    let mask_usize = cap - 1;
    htable.clear();
    htable.resize(cap * 2, 0u64);
    hoffsets.clear();
    hoffsets.resize(cap, NONE);
    for i in 0..n {
        #[cfg(target_arch = "x86_64")]
        if i + 4 < n {
            let next_title = table[2 * (i + 4)];
            if next_title != 0 {
                let next_slot = (rt_hash_mix(next_title as u32, (next_title >> 32) as u32) & mask) as usize;
                // SAFETY: `next_slot < cap` (`htable.len() == cap * 2`, `hoffsets.len() == cap`).
                unsafe {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    _mm_prefetch::<_MM_HINT_T0>(htable.as_ptr().add(2 * next_slot).cast());
                    _mm_prefetch::<_MM_HINT_T0>(hoffsets.as_ptr().add(next_slot).cast());
                }
            }
        }
        let title = table[2 * i];
        if title == 0 {
            continue;
        }
        let host_gpu = table[2 * i + 1];
        let copy_off = offsets[i];
        let mut slot = (rt_hash_mix(title as u32, (title >> 32) as u32) & mask) as usize;
        loop {
            let cur = htable[2 * slot];
            if cur == 0 || cur == title {
                htable[2 * slot] = title;
                htable[2 * slot + 1] = host_gpu;
                hoffsets[slot] = copy_off;
                break;
            }
            slot = (slot + 1) & mask_usize;
        }
    }
    mask
}

/// Inserts or updates a single `(title, host_gpu, copy_off)` entry in an open-addressed
/// linear-probing `(htable, hoffsets)` pair. Returns `Ok((inserted, written_slot))`, or
/// `Err(())` if the table is unexpectedly full (caller falls back to full rebuild).
fn insert_into_hash_table(
    htable: &mut [u64],
    hoffsets: &mut [u32],
    mask: u32,
    title: u64,
    host_gpu: u64,
    copy_off: u32,
) -> Result<(bool, usize), ()> {
    if title == 0 {
        return Ok((false, 0));
    }
    let mask_usize = mask as usize;
    if hoffsets.len() <= mask_usize || htable.len() < (mask_usize + 1) * 2 {
        return Err(());
    }
    let mut slot = (rt_hash_mix(title as u32, (title >> 32) as u32) & mask) as usize;
    for _ in 0..=mask_usize {
        let cur = htable[2 * slot];
        if cur == 0 {
            htable[2 * slot] = title;
            htable[2 * slot + 1] = host_gpu;
            hoffsets[slot] = copy_off;
            return Ok((true, slot));
        }
        if cur == title {
            htable[2 * slot + 1] = host_gpu;
            hoffsets[slot] = copy_off;
            return Ok((false, slot));
        }
        slot = (slot + 1) & mask_usize;
    }
    Err(())
}

/// Applies incremental dirty-page entry updates for a single 4 MiB BLAS chunk (`old -> new`)
/// directly to `(htable, hoffsets)` using backward-shift deletion + linear-probing insert,
/// skipping untouched chunks entirely (`02-larpcity 98618ad8a #799`) and marking the exact
/// touched 4 MiB table-byte pages in `dirty_slot_pages`.
/// Returns `Ok((changed, entry_delta))` where `entry_delta = inserted - removed`.
#[allow(clippy::too_many_arguments)]
fn patch_live_hash_table_page_entries(
    htable: &mut [u64],
    hoffsets: &mut [u32],
    mask: u32,
    old_table: &[u64],
    old_offsets: &[u32],
    new_table: &[u64],
    new_offsets: &[u32],
    dirty_slot_pages: &mut DirtyPageBitset,
) -> Result<(bool, isize), ()> {
    if old_table == new_table && old_offsets == new_offsets {
        return Ok((false, 0));
    }
    let old_n = old_offsets.len().min(old_table.len() / 2);
    let new_n = new_offsets.len().min(new_table.len() / 2);
    let mut removed = 0isize;
    for i in 0..old_n {
        let title = old_table[2 * i];
        if title == 0 {
            continue;
        }
        if remove_from_hash_table_dirty(htable, hoffsets, mask, title, Some(dirty_slot_pages)) {
            removed += 1;
        }
    }
    let mut inserted = 0isize;
    for i in 0..new_n {
        let title = new_table[2 * i];
        if title == 0 {
            continue;
        }
        let (was_new, slot) =
            insert_into_hash_table(htable, hoffsets, mask, title, new_table[2 * i + 1], new_offsets[i])?;
        if was_new {
            inserted += 1;
        }
        dirty_slot_pages.mark_byte_range((slot as u64) * 16, 16);
    }
    Ok((true, inserted - removed))
}

/// Removes `title` from an open-addressed linear-probing `(htable, hoffsets)` pair via
/// backward-shift deletion so subsequent probe chains remain exact (`W15A-7`, zero HLSL changes),
/// optionally recording every modified 16-byte slot in `dirty_slot_pages`.
fn remove_from_hash_table_dirty(
    htable: &mut [u64],
    hoffsets: &mut [u32],
    mask: u32,
    title: u64,
    mut dirty_slot_pages: Option<&mut DirtyPageBitset>,
) -> bool {
    if title == 0 || (mask == 0 && hoffsets.len() <= 1) {
        return false;
    }
    let mask_usize = mask as usize;
    let mut slot = (rt_hash_mix(title as u32, (title >> 32) as u32) & mask) as usize;
    let mut found = None;
    for _ in 0..=mask_usize {
        let cur = htable[2 * slot];
        if cur == title {
            found = Some(slot);
            break;
        }
        if cur == 0 {
            return false;
        }
        slot = (slot + 1) & mask_usize;
    }
    let Some(mut empty) = found else { return false };
    let mut scan = (empty + 1) & mask_usize;
    loop {
        let key = htable[2 * scan];
        if key == 0 {
            break;
        }
        let home = (rt_hash_mix(key as u32, (key >> 32) as u32) & mask) as usize;
        let dist_empty = empty.wrapping_sub(home) & mask_usize;
        let dist_scan = scan.wrapping_sub(home) & mask_usize;
        if dist_empty < dist_scan {
            htable[2 * empty] = key;
            htable[2 * empty + 1] = htable[2 * scan + 1];
            hoffsets[empty] = hoffsets[scan];
            if let Some(ref mut d) = dirty_slot_pages {
                d.mark_byte_range((empty as u64) * 16, 16);
            }
            empty = scan;
        }
        scan = (scan + 1) & mask_usize;
    }
    htable[2 * empty] = 0;
    htable[2 * empty + 1] = 0;
    hoffsets[empty] = NONE;
    if let Some(d) = dirty_slot_pages {
        d.mark_byte_range((empty as u64) * 16, 16);
    }
    true
}

#[inline]
fn remove_from_hash_table(htable: &mut [u64], hoffsets: &mut [u32], mask: u32, title: u64) -> bool {
    remove_from_hash_table_dirty(htable, hoffsets, mask, title, None)
}

/// Validates pending foreign BLAS rows against exact `(build_gen, submitted, !abandoned)`
/// before native command-list execution, deleting unresolved entries from a private upload copy.
/// Returns `(late_resolved, unresolved_removed)`.
fn resolve_pending_rows(
    htable: &mut [u64],
    hoffsets: &mut [u32],
    mask: u32,
    pending: &[PendingRow],
    list_id: u64,
    mut check: impl FnMut(PendingRow) -> (bool, bool),
) -> (u64, u64) {
    let mut late = 0u64;
    let mut unresolved = 0u64;
    for &row in pending {
        let (keep, from_foreign_submit) = check(row);
        if keep {
            if from_foreign_submit && row.list != list_id {
                late += 1;
            }
            continue;
        }
        if remove_from_hash_table(htable, hoffsets, mask, row.title) {
            unresolved += 1;
        }
    }
    (late, unresolved)
}

fn build_live_hash_table(table: &[u64], offsets: &[u32]) -> (Vec<u64>, Vec<u32>, u32) {
    let mut htable = Vec::new();
    let mut hoffsets = Vec::new();
    let mask = fill_live_hash_table(table, offsets, &mut htable, &mut hoffsets);
    (htable, hoffsets, mask)
}

/// Append-only CPU-visible GPU slab for [`Live`] table/offset snapshots (`#1444`).
/// Placed in CPU-visible VRAM (`card_mapped_buffer`) when available so `INSTANCES`
/// binary-searches `table` in VRAM instead of across PCIe, with upload-buffer fallback.
struct LiveSlab {
    resource: Option<ID3D12Resource>,
    data: *mut u8,
    gpu: u64,
    cap: u64,
}
// SAFETY: D3D12 resources are free-threaded; each caller writes only its own disjoint slice.
unsafe impl Send for LiveSlab {}
// SAFETY: as above.
unsafe impl Sync for LiveSlab {}

struct RecycledLiveSlab {
    resource: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    cap: u64,
}
// SAFETY: only returned to `LIVE_SLAB_FREE` in `LiveSlab::drop` after all command lists
// holding `Arc<LiveSlab>` have finished on the GPU and been recycled.
unsafe impl Send for RecycledLiveSlab {}

const LIVE_SLAB_FREE_MAX: usize = 2;
static LIVE_SLAB_FREE: Mutex<Vec<RecycledLiveSlab>> = Mutex::new(Vec::new());

impl Drop for LiveSlab {
    fn drop(&mut self) {
        if let Some(resource) = self.resource.take() {
            let mut free = LIVE_SLAB_FREE.lock().unwrap_or_else(|e| e.into_inner());
            if free.len() < LIVE_SLAB_FREE_MAX {
                free.push(RecycledLiveSlab {
                    resource,
                    data: self.data,
                    gpu: self.gpu,
                    cap: self.cap,
                });
            } else {
                drop(free);
                crate::host::retire(resource);
            }
        }
    }
}

struct LiveSlabCursor {
    slab: Arc<LiveSlab>,
    used: u64,
}

static LIVE_SLAB: Mutex<Option<LiveSlabCursor>> = Mutex::new(None);

/// GPU-side slice of a [`Live`] snapshot's open-addressed hash table and offsets inside a [`LiveSlab`].
#[derive(Clone)]
struct LiveGpu {
    slab: Arc<LiveSlab>,
    table_gpu: u64,
    offsets_gpu: u64,
    mask: u32,
}

/// The bottom levels alive, as a top level's instance pass reads them: the table of (name,
/// card address) in the order of the names (the two equal for a structure the title
/// allocates; the pass puts a prebuilt one's card address in place of its title address),
/// beside each entry the pool offset of its copy, and per-entry hold metadata so each top
/// level retains only the bottom levels its instances actually reference (falling back to
/// the full snapshot in `full` if instance addresses cannot be verified on the CPU).
struct Live {
    /// Monotonic `BOTTOMS` generation at which this snapshot was captured.
    live_gen: u64,
    /// Previous `BOTTOMS` generation superseded by this snapshot (for `BlasIndex::sync_paged`).
    prev_live_gen: u64,
    table: Vec<u64>,
    offsets: Vec<u32>,
    /// Pre-uploaded immutable slice in a 2 MiB VRAM [`LiveSlab`], reused across
    /// all TLAS builds while `BOTTOMS` is unchanged without per-snapshot buffer
    /// creation or PCIe binary-search reads.
    gpu: Option<LiveGpu>,
    /// Deduplicated slab/block buffers referenced by `entries` (built once in `live()`
    /// via `FastMap` so `full_holds` clones ~50 buffers directly instead of O(N*M) scanning).
    unique_buffers: Vec<ID3D12Resource>,
    entries: Vec<LiveEntry>,
    /// Incremental 4 MiB chunks (`LARP_RT_LIVE_CHUNKED`), with prefix-sum start offsets
    /// so `live_subset_indices` resolves directly in O(log chunks) without cloning 20k Arcs.
    chunks: Vec<(usize, Arc<LiveChunk>)>,
    /// Exact 4 MiB dirty-page delta from `prev_live_gen -> live_gen` (if incremental)
    /// consumed by `scene_graph::BlasIndex::sync_paged` to avoid O(20k) CPU rebuilds.
    dirty_chunk_updates: Option<Vec<(u64, Option<Arc<LiveChunk>>)>>,
    /// Unsubmitted BLAS rows present when this snapshot was built (`W15A-7`); empty in steady state.
    pending_rows: Vec<PendingRow>,
    /// Live [`Recorded`] handles paired with `pending_rows` so `live()` refreshes automatically
    /// once those recording lists submit instead of staying stuck on `gpu: None`.
    pending_recorded: Vec<Recorded>,
    full: OnceLock<(Arc<Holds>, Arc<Vec<Arc<Range>>>)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Live {}
// SAFETY: as above.
unsafe impl Sync for Live {}

/// Two-pointer match of sorted unique title BLAS addresses (`addrs`) against
/// sorted `(title_addr, gpu_addr)` pairs in `table`. Returns `None` if any
/// address is absent (so the caller falls back to full holds conservatively).
fn live_subset_indices(table: &[u64], addrs: &[u64]) -> Option<Vec<usize>> {
    let n = table.len() / 2;
    let mut out = Vec::with_capacity(addrs.len());
    let mut i = 0usize;
    for &addr in addrs {
        // Binary search when skipping large gaps, linear step otherwise.
        if i < n && table[2 * i] < addr {
            let mut lo = i + 1;
            let mut hi = n;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if table[2 * mid] < addr {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            i = lo;
        }
        if i >= n || table[2 * i] != addr {
            return None;
        }
        out.push(i);
        i += 1;
    }
    Some(out)
}

#[cfg(feature = "diagnostics")]
static SUBSET_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4]; // [hit, fallback_none, fallback_missing, matched_entries]

impl Live {
    fn full_holds(&self) -> (Arc<Holds>, Arc<Vec<Arc<Range>>>) {
        let (h, r) = self.full.get_or_init(|| {
            if !self.chunks.is_empty() {
                // O(chunks) keep-alive: every `Arc<LiveChunk>` already owns its
                // `unique_buffers`, `entries[i].lease`, `entries[i].span`, and
                // `entries[i].range`. Cloning ~50–150 chunk Arcs avoids ~60,000
                // per-BLAS atomic Arc clones & drops on every TLAS rebuild.
                let chunks: Vec<Arc<LiveChunk>> = self.chunks.iter().map(|(_, c)| c.clone()).collect();
                #[cfg(feature = "diagnostics")]
                let counts = {
                    let (mut nl, mut ns, mut nr) = (0usize, 0usize, 0usize);
                    for c in &chunks {
                        for e in &c.entries {
                            nl += usize::from(e.lease.is_some());
                            ns += usize::from(e.span.is_some());
                            nr += usize::from(e.range.is_some());
                        }
                    }
                    (nl, ns, nr)
                };
                return (
                    Arc::new(Holds::Chunks {
                        chunks,
                        #[cfg(feature = "diagnostics")]
                        counts,
                    }),
                    Arc::new(Vec::new()),
                );
            }
            let buffers = self.unique_buffers.clone();
            let mut leases = Vec::new();
            let mut spans = Vec::new();
            let mut omms = Vec::new();
            let mut ranges = Vec::with_capacity(self.entries.len());
            for e in &self.entries {
                if let Some(l) = &e.lease {
                    leases.push(l.clone());
                }
                if let Some(s) = &e.span {
                    spans.push(s.clone());
                }
                if let Some(r) = &e.range {
                    ranges.push(r.clone());
                }
                if let Some(o) = &e.omms {
                    omms.push(o.clone());
                }
            }
            dedup_omms(&mut omms);
            (Arc::new(Holds::Explicit { buffers, leases, spans, omms }), Arc::new(ranges))
        });
        (h.clone(), r.clone())
    }

    fn holds_for(&self, addrs: Option<&[u64]>) -> (Arc<Holds>, Arc<Vec<Arc<Range>>>) {
        let Some(addrs) = addrs else {
            #[cfg(feature = "diagnostics")]
            SUBSET_STATS[1].fetch_add(1, Ordering::Relaxed);
            return self.full_holds();
        };
        let Some(indices) = live_subset_indices(&self.table, addrs) else {
            #[cfg(feature = "diagnostics")]
            SUBSET_STATS[2].fetch_add(1, Ordering::Relaxed);
            return self.full_holds();
        };
        #[cfg(feature = "diagnostics")]
        {
            SUBSET_STATS[0].fetch_add(1, Ordering::Relaxed);
            SUBSET_STATS[3].fetch_add(indices.len() as u64, Ordering::Relaxed);
        }
        if !self.chunks.is_empty() {
            use windows::core::Interface;
            let mut seen: crate::host::FastSet<usize> = crate::host::FastSet::default();
            let mut buffers: Vec<ID3D12Resource> = Vec::with_capacity(8);
            let mut leases = Vec::new();
            let mut spans = Vec::new();
            let mut omms = Vec::new();
            let mut ranges = Vec::with_capacity(indices.len());
            let mut ci = 0usize;
            for idx in indices {
                while ci + 1 < self.chunks.len() && self.chunks[ci + 1].0 <= idx {
                    ci += 1;
                }
                let (base, chunk) = &self.chunks[ci];
                let e = &chunk.entries[idx - *base];
                let buf = &chunk.unique_buffers[e.buffer_idx as usize];
                if seen.insert(buf.as_raw() as usize) {
                    buffers.push(buf.clone());
                }
                if let Some(l) = &e.lease {
                    leases.push(l.clone());
                }
                if let Some(s) = &e.span {
                    spans.push(s.clone());
                }
                if let Some(r) = &e.range {
                    ranges.push(r.clone());
                }
                if let Some(o) = &e.omms {
                    omms.push(o.clone());
                }
            }
            dedup_omms(&mut omms);
            return (Arc::new(Holds::Explicit { buffers, leases, spans, omms }), Arc::new(ranges));
        }
        let n_unique = self.unique_buffers.len();
        let mut seen_bits = vec![0u64; n_unique.div_ceil(64)];
        let mut buffers: Vec<ID3D12Resource> = Vec::with_capacity(8);
        let mut leases = Vec::new();
        let mut spans = Vec::new();
        let mut omms = Vec::new();
        let mut ranges = Vec::with_capacity(indices.len());
        for idx in indices {
            let e = &self.entries[idx];
            let bidx = e.buffer_idx as usize;
            let word = bidx >> 6;
            let bit = 1u64 << (bidx & 63);
            if seen_bits[word] & bit == 0 {
                seen_bits[word] |= bit;
                buffers.push(self.unique_buffers[bidx].clone());
            }
            if let Some(l) = &e.lease {
                leases.push(l.clone());
            }
            if let Some(s) = &e.span {
                spans.push(s.clone());
            }
            if let Some(r) = &e.range {
                ranges.push(r.clone());
            }
            if let Some(o) = &e.omms {
                omms.push(o.clone());
            }
        }
        dedup_omms(&mut omms);
        (Arc::new(Holds::Explicit { buffers, leases, spans, omms }), Arc::new(ranges))
    }
}

/// Persistent 4 MiB dirty-paged CPU shadow of the open-addressed BLAS live hash table
/// (`02-larpcity 98618ad8a #799`), avoiding full CPU table rebuilds on single-BLAS
/// streaming additions/evictions while uploading immutable slices to [`LiveSlab`].
struct LiveHashPageCache {
    valid: bool,
    htable: Vec<u64>,
    hoffsets: Vec<u32>,
    mask: u32,
    live_entries: usize,
    pages: BTreeMap<u64, Arc<LiveChunk>>,
    last_gpu: Option<LiveGpu>,
    dirty_slot_pages: DirtyPageBitset,
}

impl LiveHashPageCache {
    const fn new() -> Self {
        Self {
            valid: false,
            htable: Vec::new(),
            hoffsets: Vec::new(),
            mask: 0,
            live_entries: 0,
            pages: BTreeMap::new(),
            last_gpu: None,
            dirty_slot_pages: DirtyPageBitset { words: Vec::new() },
        }
    }
}

static LIVE_HASH_CACHE: Mutex<LiveHashPageCache> = Mutex::new(LiveHashPageCache::new());

/// Copies a finalized `(htable, hoffsets, mask)` open-addressed table into a fresh
/// immutable slice inside [`LIVE_SLAB`] so in-flight command lists never race.
fn copy_hash_arrays_to_live_slab(htable: &[u64], hoffsets: &[u32], mask: u32) -> Option<LiveGpu> {
    let (offsets_at, total) = live_table_layout(htable.len(), hoffsets.len());
    let existing = {
        let mut cur = LIVE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        cur.as_mut().and_then(|c| {
            let end = c.used.checked_add(total)?;
            if end <= c.slab.cap {
                let at = c.used;
                c.used = end;
                Some((c.slab.clone(), at))
            } else {
                None
            }
        })
    };
    let (slab, slice_at) = match existing {
        Some(pair) => pair,
        None => {
            let recycled = {
                let mut free = LIVE_SLAB_FREE.lock().unwrap_or_else(|e| e.into_inner());
                free.iter()
                    .position(|s| s.cap >= total)
                    .map(|idx| free.swap_remove(idx))
            };
            let slab = if let Some(r) = recycled {
                Arc::new(LiveSlab {
                    resource: Some(r.resource),
                    data: r.data,
                    gpu: r.gpu,
                    cap: r.cap,
                })
            } else {
                let host = host()?;
                let cap = total.max(live_slab_min(host.adapter_memory()));
                let (resource, data) = host
                    .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
                    .or_else(|| host.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
                crate::host::name(&resource, || "host ray tracing: live bottom-level table slab".into());
                // SAFETY: a live buffer.
                let gpu = unsafe { resource.GetGPUVirtualAddress() };
                Arc::new(LiveSlab { resource: Some(resource), data, gpu, cap })
            };
            let old = {
                let mut cur = LIVE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
                cur.replace(LiveSlabCursor { slab: slab.clone(), used: total })
            };
            if let Some(old) = old {
                crate::host::reap_now(0, old);
            }
            (slab, 0)
        }
    };
    // SAFETY: `[slice_at, slice_at + total)` is exclusively carved inside `slab.data`.
    unsafe {
        let base_ptr = slab.data.add(slice_at as usize);
        std::ptr::copy_nonoverlapping(htable.as_ptr().cast::<u8>(), base_ptr, htable.len() * 8);
        let offsets_ptr = base_ptr.add(offsets_at as usize);
        std::ptr::copy_nonoverlapping(hoffsets.as_ptr().cast::<u8>(), offsets_ptr, hoffsets.len() * 4);
    }
    let base_gpu = slab.gpu + slice_at;
    Some(LiveGpu { slab, table_gpu: base_gpu, offsets_gpu: base_gpu + offsets_at, mask })
}

/// Sub-allocates the O(1) open-addressed hash table for `table`/`offsets` inside a
/// persistent CPU-visible VRAM [`LiveSlab`] (`card_mapped_buffer` with `upload_buffer`
/// fallback) so every TLAS build sharing this [`Live`] snapshot binds it directly via `l.keep`.
fn upload_live_tables(table: &[u64], offsets: &[u32]) -> Option<LiveGpu> {
    thread_local! {
        static HASH_SCRATCH: std::cell::RefCell<(Vec<u64>, Vec<u32>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    LIVE_TABLE_FULL_REBUILDS.fetch_add(1, Ordering::Relaxed);
    HASH_SCRATCH.with_borrow_mut(|(htable, hoffsets)| {
        let mask = fill_live_hash_table(table, offsets, htable, hoffsets);
        copy_hash_arrays_to_live_slab(htable, hoffsets, mask)
    })
}

/// Incrementally patches only dirty 4 MiB BLAS pages in [`LIVE_HASH_CACHE`] when table
/// capacity remains within `[12.5%, 50%]` load factor and
/// `dirty_updates.len() <= LIVE_TABLE_INCREMENTAL_MAX_PAGES`.
/// Keeps the CPU page mirror warm even across transient `!pending_empty` frames (returning
/// `None` so per-list `resolve_pending_rows` runs safely without poisoning subsequent frames!).
/// Lock order: acquired strictly AFTER `MAP`/`DIRTY_BUCKETS`/`LIVE_CHUNKS`.
fn upload_live_tables_paged(
    table: &[u64],
    offsets: &[u32],
    chunk_list: &[(usize, Arc<LiveChunk>)],
    dirty_updates: Option<&[(u64, Option<Arc<LiveChunk>>)]>,
    full_rebuild: bool,
    pending_empty: bool,
) -> Option<LiveGpu> {
    let mut cache = LIVE_HASH_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let total_entries = offsets.len();
    let cur_cap = cache.hoffsets.len();
    let desired_cap = if total_entries == 0 {
        1
    } else {
        total_entries.saturating_mul(2).next_power_of_two().max(64)
    };
    let can_incremental = cache.valid
        && !full_rebuild
        && total_entries > 0
        && cache.mask != 0
        && cur_cap >= desired_cap
        && (cur_cap == 64 || total_entries.saturating_mul(8) >= cur_cap);

    if can_incremental {
        match dirty_updates {
            None => {
                if !pending_empty {
                    cache.last_gpu = None;
                    return None;
                }
                if let Some(prev) = cache.last_gpu.clone() {
                    return Some(prev);
                }
                let gpu = copy_hash_arrays_to_live_slab(&cache.htable, &cache.hoffsets, cache.mask)?;
                cache.last_gpu = Some(gpu.clone());
                return Some(gpu);
            }
            Some(updates) if updates.len() <= LIVE_TABLE_INCREMENTAL_MAX_PAGES => {
                // Each dirty page removes its `old_n` entries before inserting `new_n`, so
                // peak occupancy across the batch is bounded by `live_entries + sum(max(0, new_n - old_n))`.
                let peak_growth_upper: usize = updates
                    .iter()
                    .map(|(bucket, nc)| {
                        let old_n = cache.pages.get(bucket).map_or(0, |c| c.offsets.len());
                        let new_n = nc.as_ref().map_or(0, |c| c.offsets.len());
                        new_n.saturating_sub(old_n)
                    })
                    .sum();
                if live_table_incremental_allows(
                    updates.len(),
                    cache.live_entries,
                    peak_growth_upper,
                    cur_cap,
                ) {
                    cache.dirty_slot_pages.clear();
                    let mut patched_pages = 0u64;
                    let mut ok = true;
                    let LiveHashPageCache {
                        htable,
                        hoffsets,
                        mask,
                        live_entries,
                        pages,
                        dirty_slot_pages,
                        ..
                    } = &mut *cache;
                    for (bucket, new_chunk) in updates {
                        let old_chunk = pages.get(bucket).cloned();
                        let (old_t, old_o) = match old_chunk.as_deref() {
                            Some(c) => (c.table.as_slice(), c.offsets.as_slice()),
                            None => (&[][..], &[][..]),
                        };
                        let (new_t, new_o) = match new_chunk.as_deref() {
                            Some(c) => (c.table.as_slice(), c.offsets.as_slice()),
                            None => (&[][..], &[][..]),
                        };
                        match patch_live_hash_table_page_entries(
                            htable,
                            hoffsets,
                            *mask,
                            old_t,
                            old_o,
                            new_t,
                            new_o,
                            dirty_slot_pages,
                        ) {
                            Ok((changed, delta)) => {
                                if changed {
                                    patched_pages += 1;
                                    *live_entries = if delta >= 0 {
                                        live_entries.saturating_add(delta as usize)
                                    } else {
                                        live_entries.saturating_sub((-delta) as usize)
                                    };
                                }
                                match new_chunk {
                                    Some(c) => {
                                        pages.insert(*bucket, c.clone());
                                    }
                                    None => {
                                        pages.remove(bucket);
                                    }
                                }
                            }
                            Err(()) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        let touched_slot_pages = cache.dirty_slot_pages.take_dirty_pages();
                        if !touched_slot_pages.is_empty() {
                            LIVE_TABLE_SLOT_PAGES
                                .fetch_add(touched_slot_pages.len() as u64, Ordering::Relaxed);
                        }
                        if patched_pages > 0 {
                            LIVE_TABLE_DIRTY_PAGES.fetch_add(patched_pages, Ordering::Relaxed);
                        }
                        if !pending_empty {
                            cache.last_gpu = None;
                            return None;
                        }
                        if patched_pages == 0
                            && let Some(prev) = cache.last_gpu.clone()
                        {
                            return Some(prev);
                        }
                        let gpu =
                            copy_hash_arrays_to_live_slab(&cache.htable, &cache.hoffsets, cache.mask)?;
                        cache.last_gpu = Some(gpu.clone());
                        return Some(gpu);
                    }
                }
            }
            Some(_) => {}
        }
    }

    // Full rebuild path: initial build, resize/shrink, >LIVE_TABLE_INCREMENTAL_MAX_PAGES dirty pages, or overflow.
    cache.dirty_slot_pages.clear();
    let LiveHashPageCache {
        htable,
        hoffsets,
        mask,
        live_entries,
        pages,
        ..
    } = &mut *cache;
    *mask = fill_live_hash_table(table, offsets, htable, hoffsets);
    *live_entries = total_entries;
    pages.clear();
    for (_, c) in chunk_list {
        if let Some(&first_addr) = c.table.first() {
            pages.insert(first_addr >> LIVE_CHUNK_SHIFT, c.clone());
        }
    }
    cache.valid = true;
    LIVE_TABLE_FULL_REBUILDS.fetch_add(1, Ordering::Relaxed);
    if !pending_empty {
        cache.last_gpu = None;
        return None;
    }
    let gpu = copy_hash_arrays_to_live_slab(&cache.htable, &cache.hoffsets, cache.mask);
    cache.last_gpu = gpu.clone();
    gpu
}

/// Pure helper checking whether a cached [`Live`] snapshot's pending-row state is still
/// valid (either no pending rows, or at least one pending recording list is still unsubmitted).
#[inline]
fn live_pending_still_current(pending_recorded: &[Recorded]) -> bool {
    pending_recorded.is_empty() || pending_recorded.iter().any(|r| !r.submitted())
}

/// [`Live`]s made, for the report.
static TABLES: AtomicU64 = AtomicU64::new(0);

/// The last [`Live`] made and the count of [`BOTTOMS`] it was made at.
static LIVE: std::sync::RwLock<Option<(u64, Arc<Live>)>> = std::sync::RwLock::new(None);

/// Removes and returns a cached [`Live`] snapshot only if it was already obsolete at the previous
/// sweep (`W11C-7j`, `01-vodka 658fe2e`), skipping a busy lock via `try_write`.
fn take_stale_live<T>(
    cache: &std::sync::RwLock<Option<(u64, T)>>,
    current: u64,
    previous: &AtomicU64,
) -> Option<(u64, T)> {
    let cutoff = previous.swap(current, Ordering::Relaxed).min(current);
    let mut kept = cache.try_write().ok()?;
    if kept.as_ref().is_none_or(|(at, _)| *at >= cutoff) {
        return None;
    }
    kept.take()
}

/// Removed `W23C-4(b)` (`retire_stale_live_chunks`): `LIVE_CHUNK_IDLE.last_lookup_ms` was
/// never updated on lookup and `chunks.remove` dropped live `MAP` buckets without marking
/// `DIRTY_BUCKETS`, silently omitting active BLASes from `live_chunked()` (`2,965` chunks/tour
/// on `8 GB` `4K`). Dead buckets are removed strictly by `mark_bottom_dirty` +
/// `update_dirty_live_pages` (`make(b) == None`).

/// Retires a stale cached [`Live`] snapshot outside `LIVE`'s lock once per host sweep
/// (`W11C-7j`, `01-vodka 658fe2e`). Standing top levels and recordings retain their own `Arc`s.
#[allow(dead_code)]
pub(crate) fn trim_live_tables() {
    static PREVIOUS: AtomicU64 = AtomicU64::new(0);
    if let Some((_, old)) = take_stale_live(&LIVE, BOTTOMS.load(Ordering::Acquire), &PREVIOUS) {
        crate::host::retire(old);
    }
    if let Ok(mut cache) = LIVE_HASH_CACHE.try_lock() {
        cache.last_gpu = None;
    }
}

/// The bottom levels alive now ([`Live`]): the one made last while no bottom level changed
/// since, else made here (the map is locked for the reading of its entries only).
/// Outlined slow rebuilds keep `record_jobs`'s stack frame compact on cache hits.
#[inline]
fn live() -> Arc<Live> {
    let fast_at = BOTTOMS.load(Ordering::Acquire);
    if let Some((made_at, live)) = LIVE.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *made_at == fast_at
        && live_pending_still_current(&live.pending_recorded)
    {
        return live.clone();
    }
    if crate::perf_flags::rt_live_chunked() && rt_dirty_live_table_enabled() {
        live_chunked()
    } else {
        live_slow()
    }
}

#[cold]
#[inline(never)]
fn live_slow() -> Arc<Live> {
    let mut kept = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let prev_live_gen = kept.as_ref().map_or(0, |(made_at, _)| *made_at);
    let (at, table, offsets, unique_buffers, entries, pending_rows, pending_recorded) = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Acquire);
        if let Some((made_at, live)) = kept.as_ref()
            && *made_at == at
            && live_pending_still_current(&live.pending_recorded)
        {
            return live.clone();
        }
        let count = m.as_ref().map_or(0, StructureMap::len);
        let mut table = Vec::with_capacity(count * 2);
        let mut offsets = Vec::with_capacity(count);
        let mut unique_buffers: Vec<ID3D12Resource> = Vec::with_capacity(64);
        let mut buf_index: crate::host::FastMap<usize, u32> = crate::host::FastMap::default();
        let mut entries = Vec::with_capacity(count);
        let mut pending_rows: Vec<PendingRow> = Vec::new();
        let mut pending_recorded: Vec<Recorded> = Vec::new();
        if let Some(m) = m.as_ref() {
            for (address, s) in m.iter_sorted() {
                if s.top || s.abandoned.load(Ordering::Acquire) {
                    continue;
                }
                if !s.recorded.submitted() {
                    pending_rows.push(PendingRow {
                        title: address,
                        build_gen: s.build_gen,
                        list: s.recorded.list,
                    });
                    pending_recorded.push(s.recorded.clone());
                }
                table.extend_from_slice(&[address, s.gpu]);
                offsets.push(s.range.as_ref().map_or(NONE, |r| r.at as u32));
                let raw = s.resource.as_raw() as usize;
                let buffer_idx = *buf_index.entry(raw).or_insert_with(|| {
                    let idx = unique_buffers.len() as u32;
                    unique_buffers.push(s.resource.clone());
                    idx
                });
                entries.push(LiveEntry {
                    buffer_idx,
                    lease: s.lease.clone(),
                    span: s.span.clone(),
                    range: s.range.as_ref().map(RangeOwner::arc),
                    omms: s.omms.clone(),
                });
            }
        }
        (at, table, offsets, unique_buffers, entries, pending_rows, pending_recorded)
    };
    // (in the order of the title addresses: the map's)
    let gpu = pending_rows.is_empty().then(|| upload_live_tables(&table, &offsets)).flatten();
    let live = Arc::new(Live {
        live_gen: at,
        prev_live_gen,
        table,
        offsets,
        gpu,
        unique_buffers,
        entries,
        chunks: Vec::new(),
        dirty_chunk_updates: None,
        pending_rows,
        pending_recorded,
        full: OnceLock::new(),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.replace((at, live.clone()));
    drop(kept);
    if let Some((_, old_live)) = old {
        crate::host::reap_now(0, old_live);
    }
    live
}

#[cold]
#[inline(never)]
fn live_chunked() -> Arc<Live> {
    let mut kept = LIVE.write().unwrap_or_else(|e| e.into_inner());
    let prev_live_gen = kept.as_ref().map_or(0, |(made_at, _)| *made_at);
    let (at, table, offsets, chunk_list, pending_rows, pending_recorded, dirty_updates, force_full) = {
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Acquire);
        if let Some((made_at, live)) = kept.as_ref()
            && *made_at == at
            && live_pending_still_current(&live.pending_recorded)
        {
            return live.clone();
        }
        let (full, dirty) = {
            let mut d = DIRTY_BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
            let full = d.full_rebuild;
            d.full_rebuild = false;
            let dirty = d.buckets.take();
            (full, dirty)
        };
        let mut chunks = LIVE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        let mut force_full = full;
        let mut dirty_updates: Option<Vec<(u64, Option<Arc<LiveChunk>>)>> = None;
        let (pages_updated, pages_skipped) = if full {
            chunks.clear();
            let mut updated = 0u64;
            if let Some(m) = m.as_ref() {
                let mut cur_bucket: Option<u64> = None;
                let mut batch: Vec<(u64, &Structure)> = Vec::new();
                for (address, s) in m.iter_sorted() {
                    if s.top {
                        continue;
                    }
                    let b = address >> LIVE_CHUNK_SHIFT;
                    if cur_bucket != Some(b) {
                        if let Some(prev_b) = cur_bucket
                            && let Some(c) = build_live_chunk(batch.drain(..))
                        {
                            chunks.insert(prev_b, c);
                            updated += 1;
                        }
                        cur_bucket = Some(b);
                    }
                    batch.push((address, s));
                }
                if let Some(prev_b) = cur_bucket
                    && let Some(c) = build_live_chunk(batch.drain(..))
                {
                    chunks.insert(prev_b, c);
                    updated += 1;
                }
            }
            (updated, 0)
        } else if let Some(dirty) = dirty {
            if let Some(m) = m.as_ref() {
                let dirty_keys: Vec<u64> = dirty.into_iter().collect();
                let res = update_dirty_live_pages(&mut chunks, dirty_keys.iter().copied(), |b| {
                    let lo = b << LIVE_CHUNK_SHIFT;
                    match b.checked_add(1).and_then(|nb| nb.checked_shl(LIVE_CHUNK_SHIFT)) {
                        Some(hi) => build_live_chunk(m.iter_range(lo..hi)),
                        None => build_live_chunk(m.iter_range(lo..)),
                    }
                });
                dirty_updates = Some(
                    dirty_keys
                        .into_iter()
                        .map(|b| (b, chunks.get(&b).cloned()))
                        .collect(),
                );
                res
            } else {
                chunks.clear();
                force_full = true;
                (0, 0)
            }
        } else {
            (0, chunks.len() as u64)
        };
        if pages_updated > 0 {
            LIVE_PAGES_UPDATED.fetch_add(pages_updated, Ordering::Relaxed);
        }
        if pages_skipped > 0 {
            LIVE_PAGES_SKIPPED_CLEAN.fetch_add(pages_skipped, Ordering::Relaxed);
        }
        let total_entries: usize = chunks.values().map(|c| c.offsets.len()).sum();
        let mut table = Vec::with_capacity(total_entries * 2);
        let mut offsets = Vec::with_capacity(total_entries);
        let mut chunk_list = Vec::with_capacity(chunks.len());
        let mut pending_rows: Vec<PendingRow> = Vec::new();
        let mut pending_recorded: Vec<Recorded> = Vec::new();
        let mut prefix = 0usize;
        for c in chunks.values() {
            table.extend_from_slice(&c.table);
            offsets.extend_from_slice(&c.offsets);
            for (row, rec) in &c.pending_rows {
                if !rec.submitted() {
                    pending_rows.push(*row);
                    pending_recorded.push(rec.clone());
                }
            }
            chunk_list.push((prefix, c.clone()));
            prefix += c.offsets.len();
        }
        (at, table, offsets, chunk_list, pending_rows, pending_recorded, dirty_updates, force_full)
    };
    let gpu = upload_live_tables_paged(
        &table,
        &offsets,
        &chunk_list,
        dirty_updates.as_deref(),
        force_full,
        pending_rows.is_empty(),
    );
    let live = Arc::new(Live {
        live_gen: at,
        prev_live_gen,
        table,
        offsets,
        gpu,
        unique_buffers: Vec::new(),
        entries: Vec::new(),
        chunks: chunk_list,
        dirty_chunk_updates: (!force_full).then_some(dirty_updates).flatten(),
        pending_rows,
        pending_recorded,
        full: OnceLock::new(),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    let old = kept.replace((at, live.clone()));
    drop(kept);
    if let Some((_, old_live)) = old {
        crate::host::reap_now(0, old_live);
    }
    live
}

/// The OMM array buffers one bottom level's build named (`W11A-9`, `56-mothercore c7473d5`):
/// held together so a structure and any top level built over it keep those arrays alive.
struct Omms(#[allow(dead_code)] Vec<ID3D12Resource>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Omms {}
// SAFETY: as above.
unsafe impl Sync for Omms {}

impl Omms {
    fn of(links: &[Option<omm::OmmLink>]) -> Option<Arc<Omms>> {
        let arrays: Vec<ID3D12Resource> = links.iter().flatten().map(|l| l.array.clone()).collect();
        (!arrays.is_empty()).then(|| Arc::new(Omms(arrays)))
    }
}

#[inline]
fn dedup_omms(omms: &mut Vec<Arc<Omms>>) {
    if omms.len() > 1 {
        omms.sort_unstable_by_key(|o| Arc::as_ptr(o) as usize);
        omms.dedup_by_key(|o| Arc::as_ptr(o) as usize);
    }
}

/// What a top level holds of the bottom levels alive when it was built ([`Live`]): the buffers
/// they lie in, each once (the arena's [`Block`], the [`Slab`]s), the prebuilt ones'
/// ranges ([`Lease`]) and the spans of the others' bytes in a reserved block ([`Span`]), so
/// that no buffer a top level's instances may name is released, no slab range is another
/// structure's, and no chunk of a bottom level's memory is unmapped, while the top level stands
/// or a list that built or used it is not reset (a top-level build may read its bottom levels).
/// (A range of the arena is the title's to hand out again, by its own order.)
enum Holds {
    Explicit {
        #[allow(dead_code)]
        buffers: Vec<ID3D12Resource>,
        #[allow(dead_code)]
        leases: Vec<Arc<Lease>>,
        #[allow(dead_code)]
        spans: Vec<Arc<Span>>,
        #[allow(dead_code)]
        omms: Vec<Arc<Omms>>,
    },
    Chunks {
        #[allow(dead_code)]
        chunks: Vec<Arc<LiveChunk>>,
        #[cfg(feature = "diagnostics")]
        counts: (usize, usize, usize),
    },
}

#[cfg(feature = "diagnostics")]
impl Holds {
    fn lease_count(&self) -> usize {
        match self {
            Holds::Explicit { leases, .. } => leases.len(),
            Holds::Chunks { counts, .. } => counts.0,
        }
    }

    fn span_count(&self) -> usize {
        match self {
            Holds::Explicit { spans, .. } => spans.len(),
            Holds::Chunks { counts, .. } => counts.1,
        }
    }

    fn chunk_range_count(&self) -> usize {
        match self {
            Holds::Explicit { .. } => 0,
            Holds::Chunks { counts, .. } => counts.2,
        }
    }
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Holds {}
// SAFETY: as above.
unsafe impl Sync for Holds {}

/// What a top level holds, held by a list as one thing.
struct Held(#[allow(dead_code)] Arc<Holds>);
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Held {}

/// `list` keeps what a top level holds until it is reset: the set once, whatever its
/// length.
fn keep_holds(list: &HostList, holds: &Arc<Holds>) {
    if list.first(Arc::as_ptr(holds) as usize) {
        list.hold(Box::new(Held(holds.clone())));
    }
}

/// `list` keeps the span of a structure's bytes (if it has one) until it is reset: once.
fn keep_span(list: &HostList, span: &Option<Arc<Span>>) {
    if let Some(span) = span
        && list.first(Arc::as_ptr(span) as usize)
    {
        list.hold(Box::new(span.clone()));
    }
}

/// The record at `at` ends, as the title gives the memory there back (counted: a structure
/// was there, or none was).
fn end_at(at: u64) {
    let gone = map().as_mut().and_then(|m| gone(m, at));
    C[if gone.is_some() { C_FREED } else { C_FREED_OTHER }].fetch_add(1, Ordering::Relaxed);
    ended(at, gone);
}

thread_local! {
    /// Set while [`ended`] remakes still-active view-heap slots back to the empty TLAS so
    /// [`show`] skips `wait_if_inflight_top_dest` when `ended()` executes synchronously on
    /// `larp-rt-record` (where `at`'s own `FreeAt` seq has not retired yet).
    static IN_ENDED_REMAKE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct EndedRemakeGuard(bool);

impl Drop for EndedRemakeGuard {
    fn drop(&mut self) {
        IN_ENDED_REMAKE.with(|c| c.set(self.0));
    }
}

// `FN2-GFX.5` Part B: Darner fence-deferred BLAS `places`/`fading` retirement
// (`09-darner/native/crates/darner-pc/src/render/rays.rs:570-590, 625-645, 715-735`,
// GPL-3.0-or-later). Keeps retired BLAS metadata slots and position-pool `Range`
// handles alive for `FADING_FRAMES` (6 frames) unless an overlapping BLAS at a
// *different* start address is allocated (`from != at && from < at + bytes && at < from + len`).
// Default ON; `LARP_RT_DEFER_BLAS_PLACES=0` disables.
const FADING_FRAMES: u64 = 6;

static FADING_DEFERRED: AtomicU64 = AtomicU64::new(0);
static FADING_OVERLAP_CLEARED: AtomicU64 = AtomicU64::new(0);
static FADING_RETIRED: AtomicU64 = AtomicU64::new(0);
static FADING_ACTIVE_PRESERVED: AtomicU64 = AtomicU64::new(0);
static FADING_NONEMPTY: AtomicBool = AtomicBool::new(false);
static FADING_LAST_FRAME: AtomicU64 = AtomicU64::new(0);
static FADING_PLACES: Mutex<Option<FadingPlaces>> = Mutex::new(None);

fn defer_blas_places_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_RT_DEFER_BLAS_PLACES")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FadingSlotMeta {
    len: u64,
    build_gen: u64,
    geom_sig: u64,
}

struct FadingEntry<K> {
    retire_frame: u64,
    addr: u64,
    len: u64,
    keep: Option<K>,
}

struct FadingPlaces<K = Arc<Range>> {
    /// Quarantine list of retired BLAS address ranges `(retire_frame, addr, len, keep)`.
    fading: Vec<FadingEntry<K>>,
    /// Preserved BLAS `places` metadata lookup slots keyed by BLAS start address.
    slots: std::collections::HashMap<u64, FadingSlotMeta>,
    /// Removed `keep` handles waiting to be dropped outside `MAP` and `FADING_PLACES`.
    pending_drop: Vec<K>,
}

impl<K> Default for FadingPlaces<K> {
    fn default() -> Self {
        Self {
            fading: Vec::new(),
            slots: std::collections::HashMap::new(),
            pending_drop: Vec::new(),
        }
    }
}

impl<K> FadingPlaces<K> {
    fn on_retire(&mut self, now: u64, addr: u64, len: u64, meta: FadingSlotMeta, keep: Option<K>) {
        let mut evicted = Vec::new();
        self.fading.retain_mut(|f| {
            if f.addr == addr {
                if let Some(old) = f.keep.take() {
                    evicted.push(old);
                }
                false
            } else {
                true
            }
        });
        self.pending_drop.extend(evicted);
        self.slots.insert(addr, meta);
        self.fading.push(FadingEntry { retire_frame: now, addr, len, keep });
        FADING_DEFERRED.fetch_add(1, Ordering::Relaxed);
    }

    /// Immediately clears overlapping `fading` entries starting at a *different* address
    /// (`from != at && from < at + bytes && at < from + len`). Never clobbers exact
    /// same-address rebuilds (`from == at`).
    fn on_alloc(&mut self, at: u64, bytes: u64) -> Vec<K> {
        if bytes == 0 || self.fading.is_empty() {
            return Vec::new();
        }
        let end = at.saturating_add(bytes);
        let mut cleared = 0u64;
        let mut dropped = Vec::new();
        let slots = &mut self.slots;
        self.fading.retain_mut(|f| {
            let from = f.addr;
            let f_end = from.saturating_add(f.len);
            let over = from != at && from < end && at < f_end;
            if over {
                slots.remove(&from);
                if let Some(old) = f.keep.take() {
                    dropped.push(old);
                }
                cleared += 1;
            }
            !over
        });
        if cleared != 0 {
            FADING_OVERLAP_CLEARED.fetch_add(cleared, Ordering::Relaxed);
        }
        dropped
    }

    /// Returns addresses whose `retire_frame + FADING_FRAMES <= now`.
    fn expired_candidates(&self, now: u64) -> Vec<u64> {
        self.fading
            .iter()
            .filter(|f| f.retire_frame.saturating_add(FADING_FRAMES) <= now)
            .map(|f| f.addr)
            .collect()
    }

    /// Retires expired entries (`retire_frame + FADING_FRAMES <= now`): clears `slots[addr]`
    /// only when `!is_active(addr)`, otherwise preserves the active rebuilt BLAS's slot.
    fn retire_expired(&mut self, now: u64, is_active: impl Fn(u64) -> bool) -> (u64, u64, Vec<K>) {
        let mut retired = 0u64;
        let mut preserved = 0u64;
        let mut dropped = Vec::new();
        let slots = &mut self.slots;
        self.fading.retain_mut(|f| {
            let stays = f.retire_frame.saturating_add(FADING_FRAMES) > now;
            if !stays {
                if let Some(old) = f.keep.take() {
                    dropped.push(old);
                }
                if !is_active(f.addr) {
                    slots.remove(&f.addr);
                    retired += 1;
                } else {
                    preserved += 1;
                }
            }
            stays
        });
        if retired != 0 {
            FADING_RETIRED.fetch_add(retired, Ordering::Relaxed);
        }
        if preserved != 0 {
            FADING_ACTIVE_PRESERVED.fetch_add(preserved, Ordering::Relaxed);
        }
        (retired, preserved, dropped)
    }

    fn take_pending_drop(&mut self) -> Vec<K> {
        std::mem::take(&mut self.pending_drop)
    }
}

fn fading_defer_batch(items: &[(u64, u64, FadingSlotMeta, Option<Arc<Range>>)]) {
    if items.is_empty() || !defer_blas_places_enabled() {
        return;
    }
    let now = crate::frame::current();
    let pending = {
        let mut guard = FADING_PLACES.lock().unwrap_or_else(|e| e.into_inner());
        let fp = guard.get_or_insert_with(FadingPlaces::default);
        for (addr, len, meta, keep) in items {
            fp.on_retire(now, *addr, *len, *meta, keep.clone());
        }
        FADING_NONEMPTY.store(!fp.fading.is_empty(), Ordering::Release);
        fp.take_pending_drop()
    };
    drop(pending);
    fading_advance_if_new_frame(now);
}

fn fading_defer_structure(s: &Structure) {
    if s.top || s.size == 0 || !defer_blas_places_enabled() {
        return;
    }
    let meta = FadingSlotMeta { len: s.size, build_gen: s.build_gen, geom_sig: s.geom_sig };
    let keep = s.range.as_ref().map(RangeOwner::arc);
    fading_defer_batch(&[(s.gpu, s.size, meta, keep)]);
}

fn fading_on_alloc_defer_drop(at: u64, bytes: u64) {
    if bytes == 0 || !FADING_NONEMPTY.load(Ordering::Acquire) {
        return;
    }
    let mut guard = FADING_PLACES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(fp) = guard.as_mut() else { return };
    let dropped = fp.on_alloc(at, bytes);
    fp.pending_drop.extend(dropped);
    FADING_NONEMPTY.store(!fp.fading.is_empty(), Ordering::Release);
}

fn fading_on_alloc(at: u64, bytes: u64) {
    if bytes == 0 || !FADING_NONEMPTY.load(Ordering::Acquire) {
        return;
    }
    let dropped = {
        let mut guard = FADING_PLACES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fp) = guard.as_mut() else { return };
        let mut d = fp.on_alloc(at, bytes);
        d.extend(fp.take_pending_drop());
        FADING_NONEMPTY.store(!fp.fading.is_empty(), Ordering::Release);
        d
    };
    drop(dropped);
}

fn fading_advance_if_new_frame(now: u64) {
    if now == 0 || !FADING_NONEMPTY.load(Ordering::Acquire) {
        return;
    }
    let last = FADING_LAST_FRAME.load(Ordering::Relaxed);
    if now <= last
        || FADING_LAST_FRAME
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let (candidates, pending) = {
        let mut guard = FADING_PLACES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fp) = guard.as_mut() else { return };
        (fp.expired_candidates(now), fp.take_pending_drop())
    };
    drop(pending);
    if candidates.is_empty() {
        return;
    }
    let active_addrs: Vec<u64> = {
        let m = map_read();
        match m.as_ref() {
            Some(m) => {
                let mut v: Vec<u64> = candidates
                    .into_iter()
                    .filter(|a| m.get(a).is_some_and(|s| !s.top))
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            }
            None => Vec::new(),
        }
    };
    let dropped = {
        let mut guard = FADING_PLACES.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fp) = guard.as_mut() else { return };
        let (_, _, d) = fp.retire_expired(now, |addr| active_addrs.binary_search(&addr).is_ok());
        FADING_NONEMPTY.store(!fp.fading.is_empty(), Ordering::Release);
        d
    };
    drop(dropped);
}

fn fading_places_summary() -> (u64, u64, u64, u64, usize) {
    let live = FADING_PLACES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |fp| fp.fading.len());
    (
        FADING_DEFERRED.load(Ordering::Relaxed),
        FADING_OVERLAP_CLEARED.load(Ordering::Relaxed),
        FADING_RETIRED.load(Ordering::Relaxed),
        FADING_ACTIVE_PRESERVED.load(Ordering::Relaxed),
        live,
    )
}

fn retire_structure(old: Option<Structure>) {
    if let Some(old) = old {
        fading_defer_structure(&old);
        let bytes = old.size;
        crate::host::retire_as(crate::host::Retiring::RtStructure, bytes, old);
    }
}

/// Retires a batch of replaced/dropped structures via `Retiring::RtStructure` in a
/// single `host::retire_as` call so in-flight GPU lists (and AMD live lists) never
/// lose a `Lease`, `Range`, `Holds`, or `Span` before execution finishes.
fn retire_structures(dropped: &mut Vec<Structure>) {
    match dropped.len() {
        0 => {}
        1 => retire_structure(dropped.pop()),
        _ => {
            if defer_blas_places_enabled() {
                let items: Vec<(u64, u64, FadingSlotMeta, Option<Arc<Range>>)> = dropped
                    .iter()
                    .filter(|s| !s.top && s.size > 0)
                    .map(|s| {
                        (
                            s.gpu,
                            s.size,
                            FadingSlotMeta { len: s.size, build_gen: s.build_gen, geom_sig: s.geom_sig },
                            s.range.as_ref().map(RangeOwner::arc),
                        )
                    })
                    .collect();
                fading_defer_batch(&items);
            }
            let bytes = dropped.iter().fold(0u64, |acc, s| acc.saturating_add(s.size));
            let batch = std::mem::take(dropped);
            crate::host::retire_as(crate::host::Retiring::RtStructure, bytes, batch);
        }
    }
}

/// Bounded LRU registry of non-opaque static `Rehydrate` BLASes whose first build
/// missed draw-time `VERTEX_SOURCES` (`NS3-4.2` Blackwell 4-state OMM live fix).
/// Indexed by `title_vb` in a `BTreeMap` so late `register_vertex_span` /
/// `register_mesh_spans` calls match exact, quantized-header, and sub-slice VAs.
const MAX_ENROLLED_OMM_REHYDRATES: usize = 4096;
const MAX_PENDING_OMM_REHYDRATES: usize = 256;
const MAX_OMM_REHYDRATE_RETRIES: u8 = 2;

#[derive(Clone)]
struct EnrolledRehydrate {
    dest: u64,
    hdr: [u32; 6],
    source: u64,
    build_gen: u64,
    retries: u8,
    vbs: Vec<(u64, u64, u32)>,
}

#[derive(Default)]
struct OmmRehydrateRegistry {
    by_dest: BTreeMap<u64, EnrolledRehydrate>,
    order: VecDeque<u64>,
    by_vb: BTreeMap<u64, Vec<u64>>,
}

impl OmmRehydrateRegistry {
    fn enroll(&mut self, mut entry: EnrolledRehydrate) {
        if entry.dest == 0 || entry.vbs.is_empty() {
            return;
        }
        for (vb, _, _) in &mut entry.vbs {
            *vb = crate::pieces::system_va(*vb);
        }
        let dest = entry.dest;
        self.evict_dest(dest);
        while self.by_dest.len() >= MAX_ENROLLED_OMM_REHYDRATES {
            let Some(old_dest) = self.order.pop_front() else {
                break;
            };
            self.remove_index_for(old_dest);
        }
        for &(vb, _, _) in &entry.vbs {
            if vb != 0 {
                let list = self.by_vb.entry(vb).or_default();
                if !list.contains(&dest) {
                    list.push(dest);
                }
            }
        }
        self.order.push_back(dest);
        self.by_dest.insert(dest, entry);
    }

    fn remove_index_for(&mut self, dest: u64) -> Option<EnrolledRehydrate> {
        let old = self.by_dest.remove(&dest)?;
        for &(vb, _, _) in &old.vbs {
            if let Some(list) = self.by_vb.get_mut(&vb) {
                list.retain(|&d| d != dest);
                if list.is_empty() {
                    self.by_vb.remove(&vb);
                }
            }
        }
        Some(old)
    }

    fn evict_dest(&mut self, dest: u64) -> bool {
        if self.remove_index_for(dest).is_some() {
            self.order.retain(|&d| d != dest);
            true
        } else {
            false
        }
    }

    fn drain_for_vb_span(&mut self, start: u64, end: u64, budget: usize) -> Vec<EnrolledRehydrate> {
        if budget == 0 || start >= end || self.by_vb.is_empty() {
            return Vec::new();
        }
        let span_len = end - start;
        let start = crate::pieces::system_va(start);
        let end = start.saturating_add(span_len);
        let mut matched_dests: Vec<u64> = Vec::new();
        for (_, dests) in self.by_vb.range(start..end) {
            for &d in dests {
                if !matched_dests.contains(&d) {
                    matched_dests.push(d);
                    if matched_dests.len() >= budget {
                        break;
                    }
                }
            }
            if matched_dests.len() >= budget {
                break;
            }
        }
        let mut out = Vec::with_capacity(matched_dests.len());
        for d in matched_dests {
            if let Some(entry) = self.remove_index_for(d) {
                self.order.retain(|&x| x != d);
                out.push(entry);
            }
        }
        out
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.by_dest.len()
    }
}

static ENROLLED_REHYDRATES: Mutex<Option<OmmRehydrateRegistry>> = Mutex::new(None);
static ENROLLED_REHYDRATE_NONEMPTY: AtomicBool = AtomicBool::new(false);
static PENDING_OMM_REHYDRATES: Mutex<VecDeque<EnrolledRehydrate>> = Mutex::new(VecDeque::new());
static PENDING_OMM_REHYDRATE_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

fn omm_rehydrate_enroll(entry: EnrolledRehydrate) {
    let mut guard = ENROLLED_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(OmmRehydrateRegistry::default);
    reg.enroll(entry);
    ENROLLED_REHYDRATE_NONEMPTY.store(!reg.by_dest.is_empty(), Ordering::Relaxed);
    omm::note_rehydrate_enrolled();
}

fn omm_rehydrate_evict(dest: u64) {
    if ENROLLED_REHYDRATE_NONEMPTY.load(Ordering::Relaxed) {
        let mut guard = ENROLLED_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reg) = guard.as_mut() {
            reg.evict_dest(dest);
            ENROLLED_REHYDRATE_NONEMPTY.store(!reg.by_dest.is_empty(), Ordering::Relaxed);
        }
    }
    if PENDING_OMM_REHYDRATE_COUNT.load(Ordering::Relaxed) > 0 {
        let mut q = PENDING_OMM_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
        q.retain(|e| e.dest != dest);
        PENDING_OMM_REHYDRATE_COUNT.store(q.len(), Ordering::Relaxed);
    }
}

/// Drains up to `omm::rebuild_budget()` pending OMM vertex-buffer rebuild requests
/// when DXR 1.2 OMM is enabled on this device: invalidates cached `baked_generation`
/// entries in `SOURCES` AND moves enrolled static `Rehydrate` BLASes whose `title_vb`
/// falls inside the newly discovered source/span onto `PENDING_OMM_REHYDRATES`.
/// Zero-cost (one relaxed atomic load) when OMM is unavailable (e.g. Ampere) or idle.
fn drain_pending_omm_rebuilds(omm_enabled: bool) -> usize {
    if !omm_enabled || (omm::pending_vertex_rebuild_count() == 0 && omm::hitrec_wake_count() == 0) {
        return 0;
    }
    let budget = omm::rebuild_budget();
    let pending = omm::take_pending_vertex_rebuilds(budget);
    let mut handled = 0usize;
    let mut to_queue: Vec<EnrolledRehydrate> = Vec::new();
    let wake_dests = omm::drain_hitrec_wake_dests(budget);
    if !wake_dests.is_empty() && ENROLLED_REHYDRATE_NONEMPTY.load(Ordering::Relaxed) {
        let matched = {
            let mut guard = ENROLLED_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(reg) = guard.as_mut() {
                let mut out = Vec::with_capacity(wake_dests.len());
                for d in wake_dests {
                    if let Some(entry) = reg.remove_index_for(d) {
                        reg.order.retain(|&x| x != d);
                        out.push(entry);
                    }
                }
                ENROLLED_REHYDRATE_NONEMPTY.store(!reg.by_dest.is_empty(), Ordering::Relaxed);
                out
            } else {
                Vec::new()
            }
        };
        handled += matched.len();
        to_queue.extend(matched);
    }
    for va in pending {
        handled += omm::invalidate_baked_for_vertex(va);
        if to_queue.len() >= budget || !ENROLLED_REHYDRATE_NONEMPTY.load(Ordering::Relaxed) {
            continue;
        }
        let (start, end) = omm::vertex_span_for(va)
            .map(|(s, e)| (s, e.max(va.saturating_add(HEADER + 1))))
            .unwrap_or((va, va.saturating_add(HEADER + 1)));
        let remain = budget - to_queue.len();
        let matched = {
            let mut guard = ENROLLED_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(reg) = guard.as_mut() {
                let out = reg.drain_for_vb_span(start, end, remain);
                ENROLLED_REHYDRATE_NONEMPTY.store(!reg.by_dest.is_empty(), Ordering::Relaxed);
                out
            } else {
                Vec::new()
            }
        };
        if !matched.is_empty() {
            handled += matched.len();
            to_queue.extend(matched);
        }
    }
    if !to_queue.is_empty() {
        let mut q = PENDING_OMM_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
        for entry in to_queue {
            if q.iter().any(|e| e.dest == entry.dest) {
                continue;
            }
            if q.len() >= MAX_PENDING_OMM_REHYDRATES {
                break;
            }
            q.push_back(entry);
            omm::note_deferred_rebuild();
        }
        PENDING_OMM_REHYDRATE_COUNT.store(q.len(), Ordering::Relaxed);
    }
    handled
}

/// Pops up to `omm::rebuild_budget()` deferred OMM rehydrate candidates, validates
/// each is still mapped at `build_gen` without OMMs, rebuilds its `Job` from the
/// title header, and appends it to `jobs` only when at least one non-opaque
/// geometry now resolves an `AlphaSource`.
fn take_deferred_omm_rehydrates(
    ready: &Ready,
    copies: &mut CopyBatch,
    jobs: &mut Vec<Job>,
    omm_enabled: bool,
) {
    if !omm_enabled || PENDING_OMM_REHYDRATE_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let budget = omm::rebuild_budget();
    let batch: Vec<EnrolledRehydrate> = {
        let mut q = PENDING_OMM_REHYDRATES.lock().unwrap_or_else(|e| e.into_inner());
        let n = budget.min(q.len());
        let out: Vec<EnrolledRehydrate> = q.drain(..n).collect();
        PENDING_OMM_REHYDRATE_COUNT.store(q.len(), Ordering::Relaxed);
        out
    };
    if batch.is_empty() {
        return;
    }
    let mut last_committed = (0u64, 0u64);
    let mut dir_pin: Option<crate::shadow::DirPin> = None;
    let mut raw_geoms = take_geom_scratch();
    let mut shadow_cache = ShadowCache::default();
    let mut packed_ib = take_packed_ib_scratch();
    let compact_rehydrates = slim::compact_active() || rt_slim_opt_in();
    for entry in batch {
        let still_valid = map_read().as_ref().and_then(|m| m.get(&entry.dest)).is_some_and(|s| {
            !s.top && !s.updatable && s.omm_arrays.is_empty() && s.build_gen == entry.build_gen
        });
        if !still_valid {
            continue;
        }
        let any_ready = omm::has_hitrec_for_blas(entry.dest)
            || entry
                .vbs
                .iter()
                .any(|&(vb, hdr, stride)| omm::source_for_vertex_with_header(vb, hdr, stride).is_some());
        if !any_ready {
            if entry.retries < MAX_OMM_REHYDRATE_RETRIES {
                let mut retry = entry;
                retry.retries += 1;
                omm_rehydrate_enroll(retry);
            }
            continue;
        }
        let Some(mut job) = job_from_header_into(
            entry.dest,
            entry.hdr,
            Some(&mut shadow_cache),
            &mut dir_pin,
            false,
            false,
            true,
            false,
            &mut last_committed,
            GeomSource::Unread(&mut raw_geoms),
            &[],
            Some(&mut packed_ib),
            copies,
        ) else {
            continue;
        };
        if job.top || job.refused || job.omm_geoms.is_empty() {
            continue;
        }
        job.flags &= !0x20;
        job.rehydrate = true;
        job.omm_rehydrate_retry = entry.retries.saturating_add(1);
        let mut added_compact = false;
        if (job.flags & 0x1 == 0)
            && (job.flags & ALLOW_COMPACTION == 0)
            && slim::compact_at_build(compact_rehydrates, job.top, job.flags)
        {
            job.flags |= ALLOW_COMPACTION;
            added_compact = true;
        }
        size_job(ready, &mut job);
        if added_compact && job.info.ResultDataMaxSizeInBytes < slim::REHYDRATE_COMPACT_MIN_BYTES {
            job.flags &= !ALLOW_COMPACTION;
            size_job(ready, &mut job);
        }
        if job.omm_rehydrate_retry < MAX_OMM_REHYDRATE_RETRIES {
            job.rehydrate_hdr = Some(Box::new((entry.hdr, entry.source)));
        }
        jobs.push(job);
    }
    put_geom_scratch(raw_geoms);
    put_packed_ib_scratch(packed_ib);
}

/// The structure at `at`, taken out of the map, ends: the heap slots that show it stop, and the
/// diagnostics' records of it. Retired here, with no lock of this module held: its buffer, and
/// its range of a [`Slab`], wait for in-flight submissions (and live lists on AMD) before dropping.
fn ended(at: u64, gone: Option<Structure>) {
    // Remove `at` from `built` and collect referencing handles under `heap_slots()`, then
    // partition/remake outside the lock so descriptor locks never nest under `HEAP_SLOTS`.
    let (old_built, handles) = match heap_slots().as_mut() {
        Some(s) => {
            let old = s.built.remove(&at);
            let handles: Vec<u64> = s
                .by_handle
                .iter()
                .filter_map(|(&h, &(title, _))| (title == at).then_some(h))
                .collect();
            (old, handles)
        }
        None => (None, Vec::new()),
    };
    if let Some(old) = old_built {
        crate::host::retire_as(crate::host::Retiring::RtStructure, 0, old);
    }
    if !handles.is_empty() {
        let (now, stale): (Vec<u64>, Vec<u64>) = handles
            .into_iter()
            .partition(|&h| crate::descriptor::structure_view_at(h) == Some(at));
        if !stale.is_empty() {
            let mut stale_retired: Vec<Shown> = Vec::new();
            if let Some(s) = heap_slots().as_mut() {
                for h in stale {
                    if s.by_handle.get(&h).is_some_and(|&(t, _)| t == at)
                        && let Some((_, Some(old))) = s.by_handle.remove(&h)
                    {
                        stale_retired.push(old);
                    }
                }
            }
            for old in stale_retired {
                crate::host::retire_as(crate::host::Retiring::RtStructure, 0, old);
            }
        }
        if !now.is_empty() {
            // Rewrite still-active view-heap slots back to the empty TLAS so no
            // descriptor retains a dangling GPU VA after the TLAS ends (0x887A0006).
            let prev = IN_ENDED_REMAKE.with(|c| c.replace(true));
            let _guard = EndedRemakeGuard(prev);
            for handle in now {
                crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        with(&MADE, |m| m.remove(&at));
        with(&TOPS, |m| m.remove(&at));
    }
    retire_structure(gone);
}

/// The streaming allocator takes back `[at, at + len)` of its arena (`crate::pager`, a block or
/// a small page's slots, beside `crate::pieces::released`): the structures named in it end, as
/// [`freed`] ends one. On the console a prebuilt structure is bytes of its resource's memory
/// and goes with it; the title frees none. A structure the title
/// allocates is named by a card address, which never lies in streamed memory's range
/// ([`structure_buffer`]), so only prebuilt ones are found here (any other is counted).
///
/// Called under the title's pager lock and the allocator's, from a title thread: this module's
/// locks are taken one at a time here ([`MAP`], then [`HEAP_SLOTS`], the diagnostics' maps, and
/// [`SLABS`] and the positions' pool as the structures drop), and no lock of this module is held
/// where the pager's are taken.
fn released_now(from: u64, to: u64) {
    let ended_here: Vec<(u64, Structure)> = {
        let mut m = map();
        let Some(m) = m.as_mut() else { return };
        let names = m.range_keys(from..to);
        names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
    };
    for (name, s) in ended_here {
        C[C_ENDED_WITH_MEMORY].fetch_add(1, Ordering::Relaxed);
        if s.lease.is_none() {
            C[C_ENDED_UNLEASED].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.insert(name, ()));
        ended(name, Some(s));
    }
}

pub(crate) fn released(at: usize, len: usize) {
    if made().is_none() || len == 0 {
        return;
    }
    let from = at as u64;
    let to = from.saturating_add(len as u64);
    if !try_defer_released_range(from, to) {
        released_now(from, to);
    }
}

/// The host GPU address of the top level a structure view names, for a translated query
/// (`draw.rs`): the host structure mapped at `title`, else our empty one; kept alive with
/// what it holds until `list` is reset. `None` before [`Ready`] is made: the dispatch is
/// dropped. Counted for the program `hash` (as logs name it), whose structure view `view`
/// (its slot: `sites::view_slot` for a program of the table, the `k` a replacement's
/// declaration gives otherwise) this is.
///
/// Beside it, from the same look-up, the address of that top level's instance array
/// ([`SLOT_INSTANCES`]): for the empty top level, or one with no instances, the pool's start
/// (a top level with no instances has no hit, so it is not read).
/// Monotonic count of full BLAS builds + rehydrates across the run (never reset by
/// periodic stat logging), used by [`rt_held_back`] (`W11A++-10`) to distinguish a
/// real save reload (`>= 256` world builds across a `> 30`-frame gap) from a pause/map gap.
static WORLD_BUILDS: AtomicU64 = AtomicU64::new(0);

/// Frame-gap threshold (`> 30` frames without traces) before [`rt_hold_step`] checks
/// for a save reload (`W11A++-10`, `60-vodka-rdna a2a79f0`, `VGLALALA`, GPL-3.0-or-later).
const RT_HOLD_GAP_FRAMES: u64 = 30;
/// Minimum new BLAS builds + rehydrates across a gap to re-arm the AMD RT hold-back.
const RT_HOLD_REARM_BUILDS: u64 = 256;

/// Lock-free same-frame fast path + serialized frame-transition state for [`rt_hold_step`].
struct RtHoldState {
    /// Highest frame whose transition has already been published (stored AFTER `start`).
    fast_frame: AtomicU64,
    start: AtomicU64,
    /// `(last_frame, last_builds)` updated once per advancing trace frame.
    gate: Mutex<(u64, u64)>,
}

impl RtHoldState {
    const fn new() -> Self {
        Self {
            fast_frame: AtomicU64::new(0),
            start: AtomicU64::new(0),
            gate: Mutex::new((0, 0)),
        }
    }
}

/// Hold-back state step (`W11A-10` `47-clancy-larp 4498185` + `W11A++-10`
/// `60-vodka-rdna a2a79f0`, `VGLALALA`, GPL-3.0-or-later): latches `start` on the run's
/// first non-zero trace frame and re-arms strictly on a genuine save reload
/// (`now > last + 30 && builds - last_builds >= 256`), never on pause/map/phone gaps
/// (which previously left temporal RT buffers stale as coloured grain). Returns `(held, started)`.
fn rt_hold_step(state: &RtHoldState, now: u64, builds: u64, frames: u64) -> (bool, bool) {
    let seen = state.fast_frame.load(Ordering::Acquire);
    if seen != 0 && now <= seen {
        return (now.saturating_sub(state.start.load(Ordering::Acquire)) < frames, false);
    }
    let mut g = state.gate.lock().unwrap_or_else(|e| e.into_inner());
    let (last, prev_builds) = *g;
    if last != 0 && now <= last {
        return (now.saturating_sub(state.start.load(Ordering::Acquire)) < frames, false);
    }
    let started = if last == 0 {
        state.start.store(now, Ordering::Release);
        true
    } else if now > last.saturating_add(RT_HOLD_GAP_FRAMES)
        && builds.saturating_sub(prev_builds) >= RT_HOLD_REARM_BUILDS
    {
        state.start.store(now, Ordering::Release);
        true
    } else {
        false
    };
    *g = (now, builds);
    state.fast_frame.store(now, Ordering::Release);
    (now.saturating_sub(state.start.load(Ordering::Acquire)) < frames, started)
}

/// Hold back the first N RT-tracing frames at world entry and genuine save reloads
/// (`30-port-gellhorn 08c5d70`, `47-clancy-larp 4498185`, `60-vodka-rdna a2a79f0`,
/// GPL-3.0-or-later): defaults to 60 frames on AMD (prevents world-entry/reload
/// `0x887A0006` hangs) and 0 on NVIDIA/Intel.
fn rt_held_back() -> bool {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    let frames = *FRAMES.get_or_init(|| {
        let amd = crate::host::host().is_some_and(|h| h.is_amd());
        let asked = std::env::var("LARP_RT_HOLD_FRAMES").ok().and_then(|v| v.trim().parse().ok());
        let n = asked.unwrap_or(if amd { 60 } else { 0 });
        if n > 0 {
            tracing::info!(
                frames = n,
                amd,
                "host ray tracing: holding back first {n} frames at world entry/reload (LARP_RT_HOLD_FRAMES=0 traces them)"
            );
        }
        n
    });
    if frames == 0 {
        return false;
    }
    let now = crate::frame::current();
    if now == 0 {
        return false;
    }
    static STATE: RtHoldState = RtHoldState::new();
    let builds = WORLD_BUILDS.load(Ordering::Relaxed);
    let (held, started) = rt_hold_step(&STATE, now, builds, frames);
    if started {
        tracing::info!(frame = now, frames, builds, "host ray tracing: traces held for {frames} frames (world entered / reload)");
    }
    held
}

pub(crate) fn structure(list: &HostList, title: Option<u64>, hash: &str, view: u32) -> Option<(u64, u64)> {
    #[cfg(feature = "diagnostics")]
    if let (Some(t), Some(k)) = (title, u64::from_str_radix(hash, 16).ok().and_then(larp_shader::emit::sites::program)) {
        with(&BOUND_TOPS, |m| m.insert((k, view), t));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = view;
    let ready = made();
    if ready.is_some() && rt_held_back() {
        count(hash, P_DROPPED);
        return None;
    }
    let Some(ready) = ready else {
        if let Some(fb) = empty_fallback() {
            list.note_rt_read();
            list.keep(&fb.empty);
            count(hash, P_BOUND_EMPTY);
            return Some((fb.empty_gpu, fb.pool_gpu));
        }
        count(hash, P_DROPPED);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries is dispatched before the host side is ready \
                 (no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until it is"
            );
        });
        return None;
    };
    list.note_rt_read();
    let pool = ready.copies.gpu;
    if let Some(title) = title {
        // Read-only `structure(title)` never mutates `MAP`/`LIVE`: only wait on the exact
        // `max_seq` touching `title` (and for a single clean in-place TLAS rebuild, attach
        // its deferred `TopKeepAlive` slot to `list` with zero stall on `larp-rt-record`).
        let pending_hold = resolve_inflight_structure(title);
        let tops = TOP_CACHE.read().unwrap_or_else(|e| e.into_inner());
        let mapped = tops.iter().find(|(k, _)| *k == title).map(|(_, s)| s);
        let version = mapped.and_then(|s| visible_version(list.id(), &s.recorded, &s.earlier, |e| &e.recorded));
        let keep_current = |s: &TopCached| {
            list.keep(&s.resource);
            keep_span(list, &s.span);
            if let Some(holds) = &s.holds {
                keep_holds(list, holds);
            }
            if let Some(r) = &s.ranges
                && !r.is_empty()
            {
                list.hold_if_first(Arc::as_ptr(r) as usize, || Box::new(r.clone()));
            }
            if let Some(ref slot) = pending_hold {
                list.hold_if_first(Arc::as_ptr(slot) as usize, || Box::new(Arc::clone(slot)));
            }
        };
        if let (Some(s), Some(Some(i))) = (mapped, version) {
            keep_current(s);
            let e = &s.earlier[i];
            list.keep(&e.resource);
            keep_span(list, &e.span);
            if let Some(holds) = &e.holds {
                keep_holds(list, holds);
            }
            if let Some(r) = &e.ranges
                && !r.is_empty()
            {
                list.hold_if_first(Arc::as_ptr(r) as usize, || Box::new(r.clone()));
            }
            let array = match &e.range {
                Some(r) => {
                    list.hold_if_first(Arc::as_ptr(r) as usize, || Box::new(r.clone()));
                    pool + r.at
                }
                None => pool,
            };
            EARLIER_BOUND.fetch_add(1, Ordering::Relaxed);
            count(hash, P_BOUND_HOST);
            return Some((e.gpu, array));
        }
        if let (Some(s), Some(None)) = (mapped, version) {
            keep_current(s);
            let array = match &s.range {
                Some(r) => {
                    list.hold_if_first(Arc::as_ptr(r) as usize, || Box::new(r.clone()));
                    pool + r.at
                }
                None => pool,
            };
            count(hash, P_BOUND_HOST);
            return Some((s.gpu, array));
        }
        let unseen = mapped.is_some();
        let early = (!unseen).then(|| stable_top(title)).flatten();
        drop(tops);
        if unseen {
            UNSEEN.fetch_add(1, Ordering::Relaxed);
            UNSUBMITTED_REFUSALS.fetch_add(1, Ordering::Relaxed);
        } else if let Some(early) = early
            && let Some(array) = reserve_array(title, early.len, 0)
        {
            list.keep(&early.resource);
            keep_span(list, &early.seed.span);
            keep_producer(list, &early.seed);
            let address = pool + array.at;
            list.hold_if_first(Arc::as_ptr(&array) as usize, || Box::new(array));
            count(hash, P_BOUND_HOST);
            return Some((title, address));
        }
    }
    list.keep(&ready.empty);
    count(hash, P_BOUND_EMPTY);
    Some((ready.empty_gpu, pool))
}

// ---- AMD Windows unbuilt-TLAS hang guard (`W23A-3(a)`, `02-larpcity 88514e5ba #1450`) ----

/// Shader that hangs indefinitely on AMD Windows when tracing the empty TLAS
/// before the title finishes recording its initial top-level structure builds.
const ENDLESS_ON_EMPTY: &str = "3592426e3e9142d8";
static UNBUILT_LEFT_OUT: AtomicU64 = AtomicU64::new(0);
static UNBUILT_LEFT_OUT_IN: AtomicU64 = AtomicU64::new(0);
static UNBUILT_LEFT_OUT_TOLD: AtomicU64 = AtomicU64::new(0);

#[inline]
fn leaves_out_for(asked: Option<bool>, hash: &str, vendor: u32, wine: bool) -> bool {
    const AMD: u32 = 0x1002;
    asked.unwrap_or(hash.eq_ignore_ascii_case(ENDLESS_ON_EMPTY) && vendor == AMD && !wine)
}

pub(crate) fn leaves_unbuilt_out(hash: &str) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        match std::env::var("LARP_DROP_UNBUILT_RT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "on" | "true" | "yes") => Some(true),
            Some("0" | "off" | "false" | "no") => Some(false),
            _ => None,
        }
    });
    leaves_out_for(asked, hash, crate::vendor::vendor(), crate::host::on_wine())
}

#[inline]
fn in_blocks<T>(blocks: &BTreeMap<u64, T>, at: u64, len: impl Fn(&T) -> u64) -> bool {
    blocks.range(..=at).next_back().is_some_and(|(&from, b)| at - from < len(b))
}

#[inline]
fn tells_left_out(n: u64, told: u64, last: u64, frame: u64) -> bool {
    n != 0 && n >= told.saturating_mul(2) && n != told && last != frame
}

fn say_left_out() {
    let (n, told) = (
        UNBUILT_LEFT_OUT.load(Ordering::Relaxed),
        UNBUILT_LEFT_OUT_TOLD.load(Ordering::Relaxed),
    );
    if tells_left_out(n, told, UNBUILT_LEFT_OUT_IN.load(Ordering::Relaxed), crate::frame::current())
        && UNBUILT_LEFT_OUT_TOLD
            .compare_exchange(told, n, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            dispatches = n,
            "host ray tracing: dispatches left out so far while title TLAS was unbuilt"
        );
    }
}

/// Returns `true` when `title` lies inside registered RT structure memory with
/// no top-level structure built yet, so `ENDLESS_ON_EMPTY` skips cleanly on AMD Windows.
pub(crate) fn unbuilt(title: u64, hash: &str) -> bool {
    say_left_out();
    let built = map_read()
        .as_ref()
        .and_then(|m| m.get(&title))
        .is_some_and(|s| s.top);
    if built || !in_blocks(&blocks_read().by_gpu, title, |b| b.len) {
        return false;
    }
    count(hash, P_DROPPED);
    UNBUILT_LEFT_OUT_IN.store(crate::frame::current(), Ordering::Relaxed);
    if UNBUILT_LEFT_OUT.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            hash,
            structure = format_args!("{title:#x}"),
            "host ray tracing: skipping dispatch over unbuilt title TLAS on AMD Windows (LARP_DROP_UNBUILT_RT=0 restores)"
        );
    }
    true
}

// ---- the prebuilt structures' buffers ----

/// The size of a [`Slab`]. Structures are ranges of it on 256 bytes, so a structure costs its
/// own bytes and not the 64 KiB a buffer of its own is placed on; one slab is one piece of a heap of
/// `crate::heaps` (made and released without the kernel's allocation). Not measured: the sizes
/// of the prebuilt structures alive (the report gives their bytes against the slabs').
const SLAB: u64 = 4 << 20;

/// Smaller prebuilt-BLAS slab size on `< 10 GiB` GPUs (`35-shadder e138276`, `01-vodka 82200c5`)
/// to reduce fragmentation on 8–10 GiB cards without altering `small_vram_gpu()` (`< 9 GiB`).
const SLAB_SMALL: u64 = 2 << 20;
const SLAB_TIGHT_VRAM_UNDER: u64 = 10 << 30;

#[inline]
fn small_vram_gpu() -> bool {
    let mem = crate::host::host().map_or(0, |h| h.adapter_memory());
    mem > 0 && mem < (9 << 30)
}

#[inline]
fn slab_size_for(dedicated: u64) -> u64 {
    if dedicated > 0 && dedicated < SLAB_TIGHT_VRAM_UNDER {
        SLAB_SMALL
    } else {
        SLAB
    }
}

#[inline]
fn slab_size() -> u64 {
    let mem = crate::host::host().map_or(0, |h| h.adapter_memory());
    slab_size_for(mem)
}

/// Cold unreferenced BLAS slab residency demotion (`NS3-7.5` / `HA-PF8 #2`):
/// demotes standalone committed BLAS slabs untouched for `>= 120` frames to
/// `D3D12_RESIDENCY_PRIORITY_LOW` on `<= 12 GiB` discrete GPUs (never placed
/// resources, never shader-visible descriptor heaps), promoting back to `NORMAL`
/// before reuse.
const COLD_BLAS_DEMOTE_FRAMES: u64 = 120;
const COLD_BLAS_MAX_VRAM_BYTES: u64 = 12 << 30;
static RT_COLD_BLAS_DEMOTED: AtomicU64 = AtomicU64::new(0);
static RT_COLD_BLAS_PROMOTED: AtomicU64 = AtomicU64::new(0);

#[inline]
const fn cold_blas_demotion_enabled_for(dedicated_bytes: u64, is_uma: bool) -> bool {
    dedicated_bytes > 0 && dedicated_bytes <= COLD_BLAS_MAX_VRAM_BYTES && !is_uma
}

#[inline]
fn cold_blas_demotion_enabled() -> bool {
    let mem = crate::host::host().map_or(0, |h| h.adapter_memory());
    cold_blas_demotion_enabled_for(mem, crate::host::is_uma_if_ready())
}

#[inline]
const fn should_demote_cold_slab(
    now_frame: u64,
    last_used_frame: u64,
    demoted: bool,
    committed: bool,
    used: u64,
) -> bool {
    committed
        && !demoted
        && used > 0
        && now_frame.saturating_sub(last_used_frame) >= COLD_BLAS_DEMOTE_FRAMES
}

fn set_slab_residency_priority(device: &ID3D12Device, resource: &ID3D12Resource, low: bool) -> bool {
    let Ok(device1) = device.cast::<ID3D12Device1>() else {
        return false;
    };
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else {
        return false;
    };
    let prio = if low {
        D3D12_RESIDENCY_PRIORITY_LOW
    } else {
        D3D12_RESIDENCY_PRIORITY_NORMAL
    };
    let objects = [Some(pageable)];
    let priorities = [prio];
    // SAFETY: standalone committed BLAS slab resource (never placed, never descriptor heap).
    unsafe { device1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) }.is_ok()
}

fn promote_slab_before_reuse(resource: &ID3D12Resource) {
    if let Some(h) = crate::host::host()
        && set_slab_residency_priority(&h.device, resource, false)
    {
        RT_COLD_BLAS_PROMOTED.fetch_add(1, Ordering::Relaxed);
    }
}

fn demote_cold_blas_slabs() {
    if !cold_blas_demotion_enabled() {
        return;
    }
    let Some(h) = crate::host::host() else {
        return;
    };
    let now_frame = crate::frame::current();
    let mut live_ptrs: crate::host::FastSet<usize> = crate::host::FastSet::default();
    if let Some(m) = map_read().as_ref() {
        for s in m.by_addr.values() {
            if !s.top {
                continue;
            }
            match s.holds.as_deref() {
                Some(Holds::Explicit { buffers, leases, .. }) => {
                    for r in buffers {
                        live_ptrs.insert(r.as_raw() as usize);
                    }
                    for l in leases {
                        live_ptrs.insert(l.resource.as_raw() as usize);
                    }
                }
                Some(Holds::Chunks { chunks, .. }) => {
                    for c in chunks {
                        for r in &c.unique_buffers {
                            live_ptrs.insert(r.as_raw() as usize);
                        }
                    }
                }
                None => {}
            }
        }
    }
    let mut ops: Vec<(ID3D12Resource, bool)> = Vec::new();
    {
        let mut s = slabs();
        for b in s.by_id.values_mut() {
            if !b.committed {
                continue;
            }
            if live_ptrs.contains(&(b.resource.as_raw() as usize)) {
                b.last_used_frame = now_frame;
                if b.demoted {
                    b.demoted = false;
                    ops.push((b.resource.clone(), false));
                }
            } else if should_demote_cold_slab(now_frame, b.last_used_frame, b.demoted, b.committed, b.used) {
                b.demoted = true;
                ops.push((b.resource.clone(), true));
            }
        }
    }
    for (res, low) in ops {
        if set_slab_residency_priority(&h.device, &res, low) {
            if low {
                RT_COLD_BLAS_DEMOTED.fetch_add(1, Ordering::Relaxed);
            } else {
                RT_COLD_BLAS_PROMOTED.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// A buffer of the layer's in the structures' state that prebuilt structures lie in, several to
/// it, each in a range on 256 bytes (D3D12's alignment of a structure's address) ([`Lease`]).
struct Slab {
    resource: ID3D12Resource,
    gpu: u64,
    len: u64,
    free: Runs,
    /// Bytes leased.
    used: u64,
    /// `W14C-6` (`L10-univied` / `60-vodka-rdna`): `true` for compacted BLAS slabs
    /// segregated from short-lived / non-compacted slabs (`LARP_RT_COMPACT_SEGREGATE`).
    compacted: bool,
    /// `true` only for standalone committed default-heap buffers (`NS3-7.5` cold demotion).
    committed: bool,
    last_used_frame: u64,
    demoted: bool,
}

/// The slabs by the order they were made in, which is the order a range is looked for in: the
/// oldest fill first, and the newest are the first to empty and go.
struct Slabs {
    by_id: BTreeMap<u64, Slab>,
    next: u64,
    /// Leases alive and their bytes, for the report.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    leases: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    leased: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slabs {}

static SLABS: Mutex<Slabs> = Mutex::new(Slabs { by_id: BTreeMap::new(), next: 0, leases: 0, leased: 0 });
/// Transient staging slabs (`W9C-5` / `17-revive 8e77947`): compactable static
/// rehydrated BLASes (`>= 4 KiB`) build here and compact into persistent `SLABS`
/// so staging slabs drain completely to 0 and release back to D3D12.
static STAGING_SLABS: Mutex<Slabs> = Mutex::new(Slabs { by_id: BTreeMap::new(), next: 0, leases: 0, leased: 0 });

fn slabs() -> std::sync::MutexGuard<'static, Slabs> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

fn staging_slabs() -> std::sync::MutexGuard<'static, Slabs> {
    STAGING_SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A structure's range of a [`Slab`]: its bytes are free again when its last holder drops it.
/// The holders are the structure and every top level built while the structure was alive
/// ([`Holds`]), with the lists that built or bound such a top level until their reset. So a
/// range is another structure's only once no top level that could name the first stands or is
/// in a list not yet run: when the title takes a resource's memory back relative to the last
/// top level that named its structure was not read in the title, so the layer does not rest on
/// it (the positions' copies are held the same way, [`Range`]).
///
/// A slab whose last range is given back leaves [`SLABS`] (or [`STAGING_SLABS`]) and its buffer
/// is let go once the submissions in flight have run (`crate::host::retire`).
struct Lease {
    slab: u64,
    at: u64,
    len: u64,
    resource: ID3D12Resource,
    /// The range's card address.
    gpu: u64,
    /// `true` when allocated from transient [`STAGING_SLABS`] awaiting compaction into [`SLABS`].
    staging: bool,
    /// Kept by `LARP_RT_STRUCT_CACHE` ([`cache`]): shared across reloads, so
    /// never overwritten in place.
    cached: AtomicBool,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Lease {}

static RT_IDLE_SLAB_BORROWS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn parse_rt_idle_slab_borrow(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// `W20C-8`: Allows persistent `SLABS` to borrow an idle (`used == 0`) standard-sized
/// retained slab from `STAGING_SLABS` instead of allocating a fresh RT buffer (default ON;
/// `LARP_RT_IDLE_SLAB_BORROW=0` disables). Lock discipline: `STAGING_SLABS` is popped and
/// DROPPED before `SLABS` is acquired (zero nested locks!).
#[inline]
fn rt_idle_slab_borrow_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_rt_idle_slab_borrow(std::env::var("LARP_RT_IDLE_SLAB_BORROW").ok().as_deref())
    })
}

/// Pure pop helper for `W20C-8` idle-slab borrow between disjoint `BTreeMap` pools.
fn pop_idle_matching_slab<T>(
    by_id: &mut BTreeMap<u64, T>,
    mut is_idle_match: impl FnMut(&T) -> bool,
) -> Option<T> {
    let id = by_id
        .iter()
        .find_map(|(&id, b)| is_idle_match(b).then_some(id))?;
    by_id.remove(&id)
}

/// Whether a newly emptied slab should stay cached inside its pool instead of being retired.
/// Retains at most one idle standard-size (`slab_sz`) staging slab to avoid per-frame D3D12
/// create/retire churn on transient rehydrate batches; `trim_pools()` releases it under pressure.
#[inline]
fn retain_empty_staging_slab(staging: bool, slab_len: u64, slab_sz: u64, other_empty_standard: bool) -> bool {
    staging && slab_len == slab_sz && !other_empty_standard
}

#[inline]
fn needs_rehydrate_staging(rehydrate: bool, compact_rehydrates: bool, job: &Job) -> bool {
    rehydrate
        && compact_rehydrates
        && !job.refused
        && job.block.is_none()
        && !job.top
        && (job.flags & ALLOW_COMPACTION != 0)
        && (job.flags & 0x1 == 0)
        && job.info.ResultDataMaxSizeInBytes >= slim::REHYDRATE_COMPACT_MIN_BYTES
}

/// `W14C-6`: separate compacted and uncompacted persistent BLAS slabs and pack the
/// busiest compatible slab first (`LARP_RT_COMPACT_SEGREGATE`, default ON unless `0|off|false|no`).
fn compact_segregate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_RT_COMPACT_SEGREGATE")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Pure slab selection helper for `LARP_RT_COMPACT_SEGREGATE` (`W14C-6`).
#[cfg_attr(not(test), allow(dead_code))]
fn pick_slab_id(
    mut slabs: impl Iterator<Item = (u64, bool, u64, u64, bool)>,
    len: u64,
    compacted: bool,
    segregate: bool,
) -> Option<u64> {
    if segregate {
        slabs
            .filter(|&(_, b_compacted, b_len, b_used, can_fit)| {
                b_compacted == compacted && b_len.saturating_sub(b_used) >= len && can_fit
            })
            .max_by_key(|&(_, _, _, b_used, _)| b_used)
            .map(|(id, _, _, _, _)| id)
    } else {
        slabs.find(|&(_, _, _, _, can_fit)| can_fit).map(|(id, _, _, _, _)| id)
    }
}

fn try_take_existing_slab(s: &mut Slabs, len: u64, slab_own: u64, staging: bool) -> (Option<Lease>, Option<ID3D12Resource>) {
    try_take_existing_slab_mode(s, len, slab_own, staging, false, !staging && compact_segregate())
}

fn try_take_existing_slab_mode(
    s: &mut Slabs,
    len: u64,
    slab_own: u64,
    staging: bool,
    compacted: bool,
    segregate: bool,
) -> (Option<Lease>, Option<ID3D12Resource>) {
    if len > slab_own {
        return (None, None);
    }
    let Some(id) = pick_slab_id(
        s.by_id
            .iter()
            .map(|(&id, b)| (id, b.compacted, b.len, b.used, b.free.can_fit(len))),
        len,
        compacted,
        segregate,
    ) else {
        return (None, None);
    };
    let Some(b) = s.by_id.get_mut(&id) else {
        return (None, None);
    };
    let Some(at) = b.free.take(len) else {
        return (None, None);
    };
    b.used += len;
    b.last_used_frame = crate::frame::current();
    let promote = if b.demoted && b.committed {
        b.demoted = false;
        Some(b.resource.clone())
    } else {
        None
    };
    let (resource, gpu) = (b.resource.clone(), b.gpu + at);
    s.leases += 1;
    s.leased += len;
    (
        Some(Lease { slab: id, at, len, resource, gpu, staging, cached: AtomicBool::new(false) }),
        promote,
    )
}

impl Lease {
    /// A range for a structure of `size` bytes in persistent [`SLABS`], relieving the BLAS cache on OOM.
    #[allow(dead_code)]
    fn take(size: u64) -> Option<Lease> {
        Lease::take_in(size, false)
    }

    /// A range for a structure of `size` bytes in either transient [`STAGING_SLABS`] (`staging == true`)
    /// or persistent [`SLABS`] (`staging == false`), relieving the BLAS cache on OOM (`W9C-5` / `17-revive`).
    fn take_in(size: u64, staging: bool) -> Option<Lease> {
        if let Some(l) = Lease::take_once(size, staging) {
            return Some(l);
        }
        let target = cache::RelieveTarget::Slab { staging };
        if !cache::relieve_for(size, target) {
            return None;
        }
        Lease::take_once(size, staging)
            .or_else(|| cache::relieve_for(0, target).then(|| Lease::take_once(size, staging)).flatten())
    }

    /// Pre-allocates staging leases for every eligible rehydrate job in `jobs` under a single
    /// `STAGING_SLABS` lock in steady state (dropping the lock only when a new D3D12 slab must be
    /// created) so `record_jobs` can keep `MAP.write()` held across the entire batch.
    fn take_staging_batch_into(jobs: &[Job], out: &mut Vec<Option<Arc<Lease>>>) {
        out.clear();
        if !jobs.iter().any(|j| needs_rehydrate_staging(j.rehydrate, true, j)) {
            return;
        }
        out.resize(jobs.len(), None);
        let slab_sz = slab_size();
        let slab_own = slab_sz / 2;
        let mut remaining = 0usize;
        let mut promotes: Vec<ID3D12Resource> = Vec::new();
        {
            let mut s = staging_slabs();
            for (k, job) in jobs.iter().enumerate() {
                if !needs_rehydrate_staging(job.rehydrate, true, job) {
                    continue;
                }
                let len = job.info.ResultDataMaxSizeInBytes.max(1).next_multiple_of(256);
                let (got, promote) = try_take_existing_slab(&mut s, len, slab_own, true);
                if let Some(res) = promote {
                    promotes.push(res);
                }
                if let Some(lease) = got {
                    out[k] = Some(Arc::new(lease));
                } else {
                    remaining += 1;
                }
            }
        }
        for res in promotes {
            promote_slab_before_reuse(&res);
        }
        if remaining == 0 {
            return;
        }
        for k in 0..jobs.len() {
            if out[k].is_some() || !needs_rehydrate_staging(jobs[k].rehydrate, true, &jobs[k]) {
                continue;
            }
            let size = jobs[k].info.ResultDataMaxSizeInBytes;
            let len = size.max(1).next_multiple_of(256);
            let Some(lease) = Lease::take_in(size, true) else {
                continue;
            };
            out[k] = Some(Arc::new(lease));
            remaining -= 1;
            if remaining == 0 {
                break;
            }
            if len <= slab_own {
                let mut more_promotes: Vec<ID3D12Resource> = Vec::new();
                {
                    let mut s = staging_slabs();
                    for j in (k + 1)..jobs.len() {
                        if out[j].is_some() || !needs_rehydrate_staging(jobs[j].rehydrate, true, &jobs[j]) {
                            continue;
                        }
                        let jlen = jobs[j].info.ResultDataMaxSizeInBytes.max(1).next_multiple_of(256);
                        let (got, promote) = try_take_existing_slab(&mut s, jlen, slab_own, true);
                        if let Some(res) = promote {
                            more_promotes.push(res);
                        }
                        if let Some(next_lease) = got {
                            out[j] = Some(Arc::new(next_lease));
                            remaining -= 1;
                        }
                    }
                }
                for res in more_promotes {
                    promote_slab_before_reuse(&res);
                }
                if remaining == 0 {
                    break;
                }
            }
        }
    }

    /// A range for a structure of `size` bytes: in the first slab with room, else borrowed
    /// from an idle retained staging slab (`W20C-8`, zero nested locks!), else in a new one;
    /// over half a slab bytes, a slab of its own. `None` when no buffer could be made (counted).
    ///
    /// Note (`W20C-7` audit): all `Sparse::span` calls in `rt.rs` (`allocate_once`, `seed_top`,
    /// `BlockRange::sparse_span`) execute strictly off-lock after releasing `POOL`/`BLOCKS`/`MAP`.
    fn take_once(size: u64, staging: bool) -> Option<Lease> {
        let len = size.max(1).next_multiple_of(256);
        let slab_sz = slab_size();
        let slab_own = slab_sz / 2;
        let lock_pool = || if staging { staging_slabs() } else { slabs() };
        let (existing, promote) = try_take_existing_slab(&mut lock_pool(), len, slab_own, staging);
        if let Some(res) = promote {
            promote_slab_before_reuse(&res);
        }
        if let Some(lease) = existing {
            return Some(lease);
        }
        // `W20C-8`: Before creating a new persistent D3D12 RT buffer, borrow an idle (`used == 0`)
        // standard slab from `STAGING_SLABS` (lock popped & dropped BEFORE locking `SLABS`!).
        if !staging && len <= slab_own && rt_idle_slab_borrow_enabled() {
            let borrowed = {
                let mut st = staging_slabs();
                pop_idle_matching_slab(&mut st.by_id, |b| b.used == 0 && b.len == slab_sz)
            };
            if let Some(mut b) = borrowed {
                if let Some(at) = b.free.take(len) {
                    b.used = len;
                    b.compacted = false;
                    b.last_used_frame = crate::frame::current();
                    let promote = if b.demoted && b.committed {
                        b.demoted = false;
                        Some(b.resource.clone())
                    } else {
                        None
                    };
                    let lease_resource = b.resource.clone();
                    let gpu = b.gpu + at;
                    let mut s = slabs();
                    let id = s.next;
                    s.next += 1;
                    s.by_id.insert(id, b);
                    s.leases += 1;
                    s.leased += len;
                    drop(s);
                    if let Some(res) = promote {
                        promote_slab_before_reuse(&res);
                    }
                    RT_IDLE_SLAB_BORROWS.fetch_add(1, Ordering::Relaxed);
                    return Some(Lease {
                        slab: id,
                        at,
                        len,
                        resource: lease_resource,
                        gpu,
                        staging: false,
                        cached: AtomicBool::new(false),
                    });
                }
                // Unexpectedly fragmented empty slab: return cleanly without dropping under lock.
                let mut st = staging_slabs();
                let id = st.next;
                st.next += 1;
                st.by_id.insert(id, b);
            }
        }
        // Allocate the new D3D12 slab buffer outside the pool lock so other recording
        // threads never stall on driver heap/resource creation.
        let whole = if len > slab_own { len } else { slab_sz };
        let label = if staging {
            "ray tracing prebuilt staging structures"
        } else {
            "ray tracing prebuilt structures"
        };
        let (resource, _, committed) = structure_buffer_tracked(whole, label, false)?;
        crate::host::name(&resource, || {
            if staging {
                "host ray tracing: prebuilt staging structures".into()
            } else {
                "host ray tracing: prebuilt structures".into()
            }
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() };
        let mut free = Runs::new(whole);
        let at = free.take(len)?;
        let now_frame = crate::frame::current();
        let mut s = lock_pool();
        let id = s.next;
        s.next += 1;
        let lease_resource = resource.clone();
        s.by_id.insert(
            id,
            Slab {
                resource,
                gpu,
                len: whole,
                free,
                used: len,
                compacted: false,
                committed,
                last_used_frame: now_frame,
                demoted: false,
            },
        );
        C[C_SLABS_MADE].fetch_add(1, Ordering::Relaxed);
        s.leases += 1;
        s.leased += len;
        Some(Lease { slab: id, at, len, resource: lease_resource, gpu: gpu + at, staging, cached: AtomicBool::new(false) })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let emptied = {
            let mut s = if self.staging { staging_slabs() } else { slabs() };
            s.leases -= 1;
            s.leased -= self.len;
            let empty_len = s.by_id.get_mut(&self.slab).and_then(|b| {
                b.free.give(self.at, self.len);
                b.used -= self.len;
                (b.used == 0).then_some(b.len)
            });
            match empty_len {
                Some(slab_len) => {
                    let slab_sz = slab_size();
                    let other_empty = self.staging
                        && slab_len == slab_sz
                        && s.by_id.iter().any(|(&id, o)| id != self.slab && o.used == 0 && o.len == slab_sz);
                    if retain_empty_staging_slab(self.staging, slab_len, slab_sz, other_empty) {
                        None
                    } else {
                        s.by_id.remove(&self.slab)
                    }
                }
                None => None,
            }
        };
        if let Some(b) = emptied {
            C[C_SLABS_RELEASED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire_as(crate::host::Retiring::RtPrebuilt, b.len, b.resource);
        }
    }
}

#[cfg(feature = "diagnostics")]
fn slab_counts_in(s: &Slabs) -> (u64, u64, usize, u64, usize) {
    let slab_sz = slab_size();
    let own = s.by_id.values().filter(|b| b.len != slab_sz).count();
    (s.leases, s.leased, s.by_id.len(), s.by_id.values().map(|b| b.len).sum(), own)
}

/// The slabs now: (leases, their bytes, slabs, their bytes, slabs of one structure each).
#[cfg(feature = "diagnostics")]
fn slab_counts() -> (u64, u64, usize, u64, usize) {
    slab_counts_in(&slabs())
}

/// The staging slabs now: (leases, their bytes, slabs, their bytes, slabs of one structure each).
#[cfg(feature = "diagnostics")]
fn staging_slab_counts() -> (u64, u64, usize, u64, usize) {
    slab_counts_in(&staging_slabs())
}

// ---- cached decoded packed index buffers for updatable BLASes ----

/// Slab size for persistent decoded 16-bit index buffers of updatable (`ALLOW_UPDATE`) BLASes.
/// Active dynamic BLASes hold ~500k triangles total (~3–4 MiB decoded), so 2 MiB slabs avoid
/// fragmentation while eliminating ~685 redundant packed-index compute dispatches per frame.
const DECODE_SLAB: u64 = 2 << 20;
const DECODE_SLAB_OWN: u64 = DECODE_SLAB / 2;

struct DecodeSlab {
    resource: ID3D12Resource,
    gpu: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    len: u64,
    free: Runs,
    used: u64,
}

struct DecodeSlabs {
    by_id: BTreeMap<u64, DecodeSlab>,
    next: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    entries: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    used_bytes: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for DecodeSlabs {}

static DECODE_SLABS: Mutex<DecodeSlabs> =
    Mutex::new(DecodeSlabs { by_id: BTreeMap::new(), next: 0, entries: 0, used_bytes: 0 });

fn decode_slabs() -> std::sync::MutexGuard<'static, DecodeSlabs> {
    DECODE_SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// One geometry's cached decoded index buffer inside a [`CachedDecodes`] slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedDecodeEntry {
    geom: usize,
    source: u64,
    bias: u64,
    triangles: u32,
    swap: bool,
    src_bytes: u32,
    limit: u32,
    gpu: u64,
}

#[inline]
fn decode_mode(swap: bool, src_bytes: u32) -> u32 {
    (u32::from(swap) << 31) | (src_bytes & 0x7FFF_FFFC)
}

#[inline]
fn cached_decodes_match(
    entries: &[CachedDecodeEntry],
    decodes: &[(usize, (u64, u64), u32, bool, u32)],
    limit_for: impl Fn(usize) -> u32,
) -> bool {
    entries.len() == decodes.len()
        && entries.iter().zip(decodes).all(|(e, &(geom, (source, bias), triangles, swap, src_bytes))| {
            e.geom == geom
                && e.source == source
                && e.bias == bias
                && e.triangles == triangles
                && e.swap == swap
                && e.src_bytes == src_bytes
                && e.limit == limit_for(geom)
        })
}

/// Inline-1 storage for [`CachedDecodes::entries`], eliminating the second
/// heap allocation and second cold pointer chase (`cached_decodes_match`) for
/// single-geometry updatable BLASes.
enum CachedEntries {
    One(CachedDecodeEntry),
    Many(Box<[CachedDecodeEntry]>),
}

impl CachedEntries {
    #[inline(always)]
    fn as_slice(&self) -> &[CachedDecodeEntry] {
        match self {
            Self::One(e) => std::slice::from_ref(e),
            Self::Many(v) => v,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Many(v) => v.len(),
        }
    }
}

/// Persistent decoded 16-bit index buffers for one updatable BLAS's packed (format 53)
/// geometries, occupying `[at, at + len)` of a [`DecodeSlab`] resting in
/// `NON_PIXEL_SHADER_RESOURCE` between batches. Returned to the slab when the last holder
/// (`Structure`, compacted copies, and any in-flight `HostList`) drops it.
struct CachedDecodes {
    slab: u64,
    at: u64,
    len: u64,
    slab_gpu: u64,
    resource: ID3D12Resource,
    entries: CachedEntries,
}

// SAFETY: D3D12 objects are free-threaded; `entries` is immutable after construction.
unsafe impl Send for CachedDecodes {}
// SAFETY: as above.
unsafe impl Sync for CachedDecodes {}

impl CachedDecodes {
    fn take(decodes: &[(usize, (u64, u64), u32, bool, u32)], limit_for: impl Fn(usize) -> u32) -> Option<Arc<Self>> {
        if decodes.is_empty() {
            return None;
        }
        crate::hitch::add_rt_decoded(decodes.len() as u64);
        let total: u64 = decodes.iter().map(|d| decoded_indices(d.2)).sum();
        let len = total.max(256).next_multiple_of(256);
        let try_existing = |s: &mut DecodeSlabs| -> Option<(u64, u64, ID3D12Resource, u64)> {
            if len > DECODE_SLAB_OWN {
                return None;
            }
            let (id, at) = s.by_id.iter_mut().find_map(|(&id, b)| b.free.take(len).map(|at| (id, at)))?;
            let b = s.by_id.get_mut(&id)?;
            b.used += len;
            let (resource, base_gpu) = (b.resource.clone(), b.gpu + at);
            s.entries += 1;
            s.used_bytes += len;
            Some((id, at, resource, base_gpu))
        };
        let (slab, at, resource, base_gpu) = if let Some(got) = try_existing(&mut decode_slabs()) {
            got
        } else {
            let whole = if len > DECODE_SLAB_OWN { len } else { DECODE_SLAB };
            let resource = buffer_in(
                crate::heaps::Kind::CardPinned,
                whole,
                D3D12_RESOURCE_STATE_COMMON,
                "ray tracing cached decoded indices",
            )?;
            crate::host::name(&resource, || "host ray tracing: cached decoded indices".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            let mut free = Runs::new(whole);
            let at = free.take(len)?;
            let mut s = decode_slabs();
            let id = s.next;
            s.next += 1;
            let lease_res = resource.clone();
            s.by_id.insert(id, DecodeSlab { resource, gpu, len: whole, free, used: len });
            s.entries += 1;
            s.used_bytes += len;
            (id, at, lease_res, gpu + at)
        };
        let entries = if decodes.len() == 1 {
            let &(geom, (source, bias), triangles, swap, src_bytes) = &decodes[0];
            CachedEntries::One(CachedDecodeEntry {
                geom,
                source,
                bias,
                triangles,
                swap,
                src_bytes,
                limit: limit_for(geom),
                gpu: base_gpu,
            })
        } else {
            let mut off = 0u64;
            let mut entries = Vec::with_capacity(decodes.len());
            for &(geom, (source, bias), triangles, swap, src_bytes) in decodes {
                let gpu = if triangles == 0 {
                    base_gpu
                } else {
                    let g = base_gpu + off;
                    off += decoded_indices(triangles);
                    g
                };
                entries.push(CachedDecodeEntry {
                    geom,
                    source,
                    bias,
                    triangles,
                    swap,
                    src_bytes,
                    limit: limit_for(geom),
                    gpu,
                });
            }
            CachedEntries::Many(entries.into_boxed_slice())
        };
        Some(Arc::new(Self { slab, at, len, slab_gpu: base_gpu - at, resource, entries }))
    }
}

#[cfg(feature = "diagnostics")]
fn decode_slab_counts() -> (u64, u64, usize, u64) {
    let s = decode_slabs();
    (s.entries, s.used_bytes, s.by_id.len(), s.by_id.values().map(|b| b.len).sum())
}

impl Drop for CachedDecodes {
    fn drop(&mut self) {
        let emptied = {
            let mut s = decode_slabs();
            s.entries -= 1;
            s.used_bytes -= self.len;
            match s.by_id.get_mut(&self.slab) {
                Some(b) => {
                    b.free.give(self.at, self.len);
                    b.used -= self.len;
                    if b.used == 0 { s.by_id.remove(&self.slab) } else { None }
                }
                None => None,
            }
        };
        if let Some(b) = emptied {
            crate::host::retire_as(crate::host::Retiring::RtStructure, b.len, b.resource);
        }
    }
}

// ---- the title's structure memory ----
//
// Lock order: the title's arena lock (taken inside its size and owns entries, `crate::bvh`)
// is never taken while a lock of this module is held; [`BLOCKS`] is taken alone, or before
// [`MAP`]'s ([`range_at`] lets it go first; [`freed`] takes them one after the other); the
// slabs' lock ([`SLABS`]) is held while a structure buffer is made, which takes no other lock
// of this module. A structure dropped under [`MAP`]'s lock gives its range back ([`SLABS`], the
// positions' pool): those are taken after [`MAP`]'s there and never before it. The reserved
// buffers' lock (`crate::sparse`) comes after every lock of this module: a span is taken or
// dropped under any of them or none (a record, a range, what a top level holds or a heap slot
// shows dropped under its lock; [`placed`] takes one with [`BLOCKS`] let go), and that module
// takes none of this one's.

/// A block of structure memory the title asked for (`xmem_alloc_wc_256_or_break`): a host
/// buffer in the structures' state, named by its card address ([`BLOCKS`]). It is a reserved
/// buffer ([`Sparse`], chunks of [`BLOCK_CHUNK`]) mapped where structures lie ([`placed`]):
/// the title sizes the arena's block for all it may hold and a top level's for its capacity,
/// not its instance count, and a structure in it is named by its address there. Where a
/// reserved buffer cannot be made the block is made whole.
struct Block {
    resource: ID3D12Resource,
    /// The reserved buffer it is; `None` for a block made whole.
    sparse: Option<Arc<Sparse>>,
    /// The size the title asked for.
    len: u64,
    /// The buffer's bytes (the size on D3D12's or a heap piece's step, or on a reserved
    /// buffer's chunk).
    width: u64,
    /// The title's arena lies over it (seen when a build or copy was given a range of it).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    arena: std::sync::atomic::AtomicBool,
    /// Empty-TLAS clone installed before publication, consumed on first build (`67-moist-larp` `bc1e75d2`).
    seed: Option<Seed>,
}

/// First-build holds attached to early readers of a seeded TLAS block.
#[derive(Clone)]
struct Seed {
    span: Option<Arc<Span>>,
    producer: Arc<OnceLock<FirstTop>>,
}

struct FirstTop {
    _span: Option<Arc<Span>>,
    _holds: Option<Arc<Holds>>,
    _array: Option<Arc<Range>>,
    _ranges: Option<Arc<Vec<Arc<Range>>>>,
}

/// The blocks alive by card address, and the addresses of blocks the title's own function made
/// where no buffer could be made (title memory: no structure is built there, and their free is
/// the title's).
struct Blocks {
    by_gpu: BTreeMap<u64, Block>,
    title: BTreeSet<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Blocks {}
// SAFETY: D3D12 objects are free-threaded and `arena` is atomic.
unsafe impl Sync for Blocks {}

static BLOCKS: std::sync::RwLock<Blocks> =
    std::sync::RwLock::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeSet::new() });

fn blocks() -> std::sync::RwLockWriteGuard<'static, Blocks> {
    BLOCKS.write().unwrap_or_else(|e| e.into_inner())
}

fn blocks_read() -> std::sync::RwLockReadGuard<'static, Blocks> {
    BLOCKS.read().unwrap_or_else(|e| e.into_inner())
}

/// Buffers made one after another that met streamed memory's range, at most, before the
/// making is given up (a block or slab then has no buffer).
const ASIDE_MOST: usize = 16;

/// A device-local buffer of `size` bytes in the structures' state (`what` it is for, as
/// [`buffer`] logs it) whose card range does not meet the address range of streamed memory
/// (`crate::pager::meets_window`): one that does is kept aside until another is made, then
/// released (never named by anything, it goes at once), so that the next is not the same
/// range again. A structure in such a buffer is named by its card address, a prebuilt one by
/// its address in streamed memory: so no name is both, and the title's window test on a top
/// level's view address (`xmem_bvh_tlas_srv_init_q`, which rebases an address inside window
/// A) is never true. With `reserved`, a reserved buffer ([`Sparse`], chunks of
/// [`BLOCK_CHUNK`]; its card range is its whole size, and one set aside costs no memory) where
/// one can be made, else a whole one. `None` when no buffer could be made, or every one tried
/// met the range.
fn structure_buffer(size: u64, what: &'static str, reserved: bool) -> Option<(ID3D12Resource, Option<Arc<Sparse>>)> {
    structure_buffer_tracked(size, what, reserved).map(|(r, s, _)| (r, s))
}

fn structure_buffer_tracked(
    size: u64,
    what: &'static str,
    reserved: bool,
) -> Option<(ID3D12Resource, Option<Arc<Sparse>>, bool)> {
    const STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    // PIX GPU Capturer rejects reserved acceleration structure resources; fall back to whole buffers under `LARP_PIX=1`.
    let reserved = reserved && !pix_capture_mode();
    let mut aside = Vec::new();
    loop {
        let sparse = if reserved { Sparse::new(size, BLOCK_CHUNK, STATE, Class::Structures) } else { None };
        let made = match sparse {
            Some(s) => {
                crate::host::note_buffer(what, s.resource(), size);
                (s.resource().clone(), Some(s), false)
            }
            None => {
                if reserved {
                    crate::sparse::whole(Class::Structures);
                }
                // Long-lived BLAS slabs and structure blocks belong in `CardPinned`,
                // not `CardTransient`, so they never pin/fragment 1-frame RT scratch heaps.
                let (res, committed) = buffer_in_tracked(crate::heaps::Kind::CardPinned, size, STATE, what)?;
                (res, None, committed)
            }
        };
        // SAFETY: a live buffer.
        let (gpu, width) = unsafe { (made.0.GetGPUVirtualAddress(), made.0.GetDesc().Width) };
        if !crate::pager::meets_window(gpu, width) {
            return Some(made);
        }
        C[C_ASIDE].fetch_add(1, Ordering::Relaxed);
        if aside.len() >= ASIDE_MOST {
            tracing::warn!(
                tries = ASIDE_MOST + 1,
                size,
                "host ray tracing: every structure buffer made met streamed memory's address range; none is made"
            );
            return None;
        }
        aside.push(made);
    }
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer of `size` bytes in the
/// structures' state ([`structure_buffer`]), and its card address, the name the title uses for
/// the block from now on. The title's own function (`title`) makes it without host ray tracing
/// ([`ready`]), and where no buffer could be made: rather than a null the title breaks on,
/// title memory, in which every build is then refused as in no block of ours (counted, said
/// once), and whose free is the title's.
pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    let Some(ready) = ready() else {
        return title(size);
    };
    let Some((resource, sparse)) = structure_buffer(size, "ray tracing structure memory", true) else {
        C[C_BLOCKS_TITLE].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                size,
                "host ray tracing: no buffer for a block of the title's structure memory; the title's function makes it \
                 in title memory, and no structure is built in it"
            );
        });
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at);
        }
        return at;
    };
    crate::host::name(&resource, || format!("host ray tracing: structure memory, {size} bytes"));
    // SAFETY: a live buffer.
    let (gpu, width) = unsafe { (resource.GetGPUVirtualAddress(), resource.GetDesc().Width) };
    // No locks held while cloning the empty TLAS into eligible blocks.
    let seed = seed_top(ready, &resource, sparse.as_ref(), size, gpu);
    blocks().by_gpu.insert(
        gpu,
        Block {
            resource,
            sparse,
            len: size,
            width,
            arena: std::sync::atomic::AtomicBool::new(false),
            seed,
        },
    );
    C[C_BLOCKS_MADE].fetch_add(1, Ordering::Relaxed);
    tracing::trace!(at = format_args!("{gpu:#x}"), size, "host ray tracing: a block of the title's structure memory made");
    gpu
}

/// In place of `xmem_free_bvh(at)`: what the title gives back. True: the title's own function
/// runs after (it gives the address to the arena or the write-combined heap).
///
/// - A range the title's arena handed out (its owns entry, then its size entry not 0): the
///   record there ends, and the arena has the range back by the title's own free.
/// - A block of ours: the records in it end and its buffer is released once the submissions in
///   flight have run (`crate::host::retire`; a list or top level holding it keeps it until
///   then). The arena's block has the address of the first range the arena can hand out: the
///   arena's size entry tells them apart, 0 for its base when nothing is handed out there,
///   which is so whenever the title frees the block (at a re-creation after everything was
///   evicted, while the old arena is current; at the device's end, with the arena gone).
/// - A block the title's function made (no buffer): the title's.
/// - Anything else (no caller was found to pass one: a prebuilt entry's +0x20 is freed only
///   when the write-combined heap owns it, `xmem_bvh_deferred_free_list_flush_q`): counted,
///   its record (if any) ends, and the title's function does what it does with it.
///
/// Without host ray tracing nothing here was made, and the title's function runs.
fn free_block_now(at: u64) {
    let Some(block) = blocks().by_gpu.remove(&at) else { return };
    let ended_here: Vec<(u64, Structure)> = {
        let mut m = map();
        m.as_mut().map_or_else(Vec::new, |m| {
            let names = m.range_keys(at..at.saturating_add(block.len));
            names.into_iter().filter_map(|a| gone(m, a).map(|s| (a, s))).collect()
        })
    };
    for (name, s) in ended_here {
        ended(name, Some(s));
    }
    arrays_end(at, block.len);
    C[C_BLOCKS_RELEASED].fetch_add(1, Ordering::Relaxed);
    // (a reserved block's memory goes once no span of it is left either)
    crate::host::retire_as(
        crate::host::Retiring::RtStructure,
        block.len,
        (block.resource, block.sparse, block.seed),
    );
}

fn seed_top(
    ready: &Ready,
    resource: &ID3D12Resource,
    sparse: Option<&Arc<Sparse>>,
    size: u64,
    gpu: u64,
) -> Option<Seed> {
    if !rt_stable_tops()
        || ready.empty_size == 0
        || size < ready.empty_size
        || !top_asks().range(..=size).any(|(_, count)| *count > 0)
    {
        return None;
    }
    let span = match sparse {
        Some(s) => Some(Arc::new(s.span(0, ready.empty_size)?)),
        None => None,
    };
    let host = host()?;
    let list = host.new_list().ok()?;
    let l4 = list.list.cast::<ID3D12GraphicsCommandList4>().ok()?;
    // Order behind pending `CopyJob::RtTiles` (`stream_copy_queue`) sparse maps
    // and publish `last_rt_touch_fence[GRAPHICS]` so later `RtTiles` wait (`id=1047`).
    list.mark_gpu_work();
    list.note_rt_write();
    // SAFETY: `ready.empty` is immortal; destination has full prebuild size and is not published yet.
    unsafe {
        rt_buffer_barriers(
            &list,
            &[RawBufferBarrier::new(
                &ready.empty,
                [
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                ],
                [
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
                ],
            )],
        );
        l4.CopyRaytracingAccelerationStructure(
            gpu,
            ready.empty_gpu,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
        );
        rt_global_barrier(
            &list,
            [
                D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COMPUTE_SHADING
                    | D3D12_BARRIER_SYNC_RAYTRACING,
            ],
            [
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            ],
        );
    }
    list.keep(resource);
    keep_span(&list, &span);
    list.close();
    host.execute(&[&list]);
    crate::host::settle_for_fence();
    Some(Seed { span, producer: Arc::default() })
}

struct EarlyTop {
    resource: ID3D12Resource,
    len: u64,
    seed: Seed,
}

fn stable_top(title: u64) -> Option<EarlyTop> {
    let b = blocks_read();
    let block = b.by_gpu.get(&title)?;
    if block.arena.load(Ordering::Relaxed) {
        return None;
    }
    Some(EarlyTop { resource: block.resource.clone(), len: block.len, seed: block.seed.clone()? })
}

fn keep_producer(list: &HostList, seed: &Seed) {
    if list.first(Arc::as_ptr(&seed.producer) as usize) {
        let producer = Arc::clone(&seed.producer);
        list.hold(Box::new(producer));
    }
}

fn reserve_array(dest: u64, given: u64, count: u32) -> Option<Arc<Range>> {
    let most = top_asks().range(..=given).map(|(_, &n)| n).max().unwrap_or(0);
    let len = u64::from(most.max(count)) * 4;
    if len == 0 {
        return None;
    }
    if let Some(r) = arrays().get(&dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    let made = allocate(len, 0, true)?;
    let (winner, drop_outside, moved) = {
        let mut a = arrays();
        let mut slot = a.remove(&dest);
        let res = publish_instance_array(&mut slot, |r| r.len >= len, made);
        if let Some(kept) = slot {
            a.insert(dest, kept);
        }
        res
    };
    drop(drop_outside);
    if moved {
        POS[X_ARRAYS_MOVED].fetch_add(1, Ordering::Relaxed);
    }
    Some(winner)
}

pub(crate) fn freed(at: u64) -> bool {
    if at == 0 || made().is_none() {
        return true;
    }
    // The title's arena first: its entries take a lock of the title's.
    if crate::bvh::arena_place(at).is_some_and(|handed| handed != 0) {
        if !try_defer_free_at(at) {
            end_at(at);
            arrays_end(at, 1);
        }
        return true;
    }
    let (block_len, is_title) = {
        let b = blocks_read();
        match b.by_gpu.get(&at) {
            Some(block) => (Some(block.len), false),
            None => (None, b.title.contains(&at)),
        }
    };
    if let Some(len) = block_len {
        if !try_defer_free_block(at, len) {
            free_block_now(at);
        }
        return false;
    }
    if is_title {
        blocks().title.remove(&at);
        return true;
    }
    C[C_FREED_NEITHER].fetch_add(1, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            "host ray tracing: the title frees structure memory at an address that is neither a range its arena \
             handed out nor a block; the title's function frees it (the first 8 are said)"
        );
    }
    if !try_defer_free_at(at) {
        end_at(at);
        arrays_end(at, 1);
    }
    true
}

struct BlockRange {
    resource: ID3D12Resource,
    range: u64,
    sparse: Option<(Arc<Sparse>, u64)>,
}

impl BlockRange {
    /// Acquire backing at the original sparse block and offset without calling the title's arena (`#6887`).
    fn sparse_span(&self, bytes: u64) -> Option<Arc<Span>> {
        let (sparse, offset) = self.sparse.as_ref()?;
        sparse.span(*offset, bytes).map(Arc::new)
    }
}

/// The block a structure the title allocated at `dest` lies in, and the size of the range the
/// title gave it: the arena's size entry for an address in the arena's block (0 for one it did
/// not hand out), the block's size for a block's own address, else 0; with the block's
/// reserved buffer and `dest`'s offset in it. `None`: in no block of ours. Calls the arena's
/// entries, which take a lock of the title's: with no lock of the layer held.
fn range_at(dest: u64) -> Option<BlockRange> {
    let arena_handed = crate::bvh::arena_place(dest);
    let b = blocks_read();
    let (&base, block) = b.by_gpu.range(..=dest).next_back()?;
    if dest >= base + block.len {
        return None;
    }
    let range = if let Some(handed) = arena_handed {
        block.arena.store(true, Ordering::Relaxed);
        handed
    } else if dest == base {
        block.len
    } else {
        0
    };
    Some(BlockRange {
        resource: block.resource.clone(),
        range,
        sparse: block.sparse.clone().map(|s| (s, dest - base)),
    })
}

/// Where a build or copy of the title's at `dest` goes: its block's buffer, when the host's
/// size `need` fits the range the title gave it ([`range_at`]), with the span of its `need`
/// bytes in a reserved block: taken here, so that they are mapped before the list that writes
/// them runs (a chunk is mapped before the first build into it: mapping a tile into an
/// acceleration structure invalidates its contents). Else refused and counted; the caller ends
/// the record at `dest` in submission order (`#6887`).
fn placed(dest: u64, need: u64, what: &'static str) -> Option<(BlockRange, Option<Arc<Span>>)> {
    let out = placed_from_block(dest, range_at(dest), need, what);
    if out.is_some() {
        fading_on_alloc(dest, need);
        fading_advance_if_new_frame(crate::frame::current());
    }
    out
}

/// `W14C-6` (`37-legend b68b046`): private RTAS refit overflow diagnostics & pure classifier.
static TOTAL_OVERSIZE: AtomicU64 = AtomicU64::new(0);
static PRIVATE_COPIES: AtomicU64 = AtomicU64::new(0);
static PRIVATE_UPDATES: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn placement_totals() -> (u64, u64, u64) {
    (
        TOTAL_OVERSIZE.load(Ordering::Relaxed),
        PRIVATE_COPIES.load(Ordering::Relaxed),
        PRIVATE_UPDATES.load(Ordering::Relaxed),
    )
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
enum RefitTarget {
    Placed,
    Private,
    Refuse,
}

#[cfg_attr(not(test), allow(dead_code))]
fn refit_target(build: Option<u64>, need: u64, range: u64) -> RefitTarget {
    if need != 0 && need <= range {
        RefitTarget::Placed
    } else if need > range && build.is_some_and(|n| n != 0 && n <= range) {
        RefitTarget::Private
    } else {
        RefitTarget::Refuse
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn private_refit_matches(requested: u64, target: u64, current: Option<u64>, compatible: bool) -> bool {
    if target == requested && current.is_none_or(|gpu| gpu == requested) {
        return true;
    }
    compatible && current == Some(target)
}

fn placed_from_block(
    dest: u64,
    block: Option<BlockRange>,
    need: u64,
    what: &'static str,
) -> Option<(BlockRange, Option<Arc<Span>>)> {
    let refuse = |why: Option<usize>| {
        if let Some(why) = why {
            C[why].fetch_add(1, Ordering::Relaxed);
        }
        None
    };
    match block {
        None | Some(BlockRange { range: 0, .. }) => refuse(Some(C_UNPLACED)),
        Some(block) if need > block.range => {
            TOTAL_OVERSIZE.fetch_add(1, Ordering::Relaxed);
            let range = block.range;
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{dest:#x}"),
                    host = need,
                    range,
                    what,
                    "host ray tracing: a structure's host size is larger than the range the title gave it; refused \
                     (the first 8 are said)"
                );
            }
            refuse(Some(C_LARGER))
        }
        Some(block) if block.sparse.is_none() => Some((block, None)),
        Some(block) => match block.sparse_span(need) {
            Some(span) => Some((block, Some(span))),
            None => refuse(None),
        },
    }
}

/// Streamed memory's range `[base, base + len)` was reserved (`crate::pager::open`): a
/// structure buffer made before it, whose card range meets it, is counted and said (none is
/// expected: the title makes its structure memory after its pager's).
pub(crate) fn window_opened(base: u64, len: u64) {
    let meets = |gpu: u64, width: u64| gpu < base + len && base < gpu + width;
    let blocks = blocks_read().by_gpu.iter().filter(|(g, b)| meets(**g, b.width)).count();
    let slabs = slabs().by_id.values().filter(|b| meets(b.gpu, b.len)).count();
    let n = (blocks + slabs) as u64;
    if n > 0 {
        MET_AT_OPEN.fetch_add(n, Ordering::Relaxed);
        tracing::warn!(
            n,
            "host ray tracing: structure buffers made before streamed memory's range was reserved meet it"
        );
    }
}

/// The blocks alive: (the arena's: blocks, bytes; the others': blocks, bytes).
#[cfg(feature = "diagnostics")]
fn block_counts() -> (u64, u64, u64, u64) {
    let b = blocks_read();
    let (arena, other): (Vec<&Block>, Vec<&Block>) =
        b.by_gpu.values().partition(|b| b.arena.load(Ordering::Relaxed));
    let bytes = |v: &[&Block]| v.iter().map(|b| b.width).sum::<u64>();
    (arena.len() as u64, bytes(&arena), other.len() as u64, bytes(&other))
}

// ---- heap slots ----
//
// Title view-heap slots that hold a structure view show, at the same host index, the host top
// level at that view's address: for programs that pick their structure from the heap by an
// index they read from memory. A top level's name is its card address and never changes, so
// a slot shows our empty top level until the first build there has run ([`Remake`], once per
// top level), and that address from then on; a build afterwards is in place and changes only
// what the slot keeps ([`shown_built`]). (Before the first build the address holds no
// structure D3D12 may trace; the title's window test leaves the view's address as it is.)

/// A top level, as a heap slot shows it and keeps it: its buffer, the span of its bytes in a
/// reserved block, and the bottom levels it holds.
#[derive(Clone)]
struct Shown {
    resource: ID3D12Resource,
    gpu: u64,
    span: Option<Arc<Span>>,
    holds: Option<Arc<Holds>>,
    /// Monotonic sequence stamped in [`shown_built`] (`0` for the empty fallback) so out-of-order
    /// `Remake` drops (e.g. `host::bury`'s `swap_remove` or reaper-vs-inline scheduling) cannot
    /// clobber a newer `Shown` entry in `Slots::built`.
    build_seq: u64,
}

static SHOWN_BUILD_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_apply_shown_remake(existing_seq: Option<u64>, incoming_seq: u64) -> bool {
    existing_seq.is_none_or(|cur| incoming_seq > cur)
}

/// Holds `value` on a `buildq` compute `HostList` until `buildq::retire()` drops it after
/// `q.fence.GetCompletedValue() >= sig`, forwarding to `retire` only if `launched` was armed by
/// `Pending::post_launched_handle` (strictly after `queue_execute` + `queue_signal`). If the
/// `Pending` is abandoned without launching, invokes `disarm` instead.
struct LaunchGate<T, R: FnOnce(T), D: FnOnce(T)> {
    launched: Arc<AtomicBool>,
    inner: Option<(T, R, D)>,
}

impl<T, R: FnOnce(T), D: FnOnce(T)> Drop for LaunchGate<T, R, D> {
    fn drop(&mut self) {
        if let Some((val, retire, disarm)) = self.inner.take() {
            if self.launched.load(Ordering::Acquire) {
                retire(val);
            } else {
                disarm(val);
            }
        }
    }
}

/// The slots, by the title slot's handle: the title address of the top level its view names,
/// and what it shows (`None`: a null view, made before [`Ready`]).
#[derive(Default)]
struct Slots {
    by_handle: crate::host::FastMap<u64, (u64, Option<Shown>)>,
    /// By title address, the newest top level whose build has finished: what a slot shows.
    built: crate::host::FastMap<u64, Shown>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slots {}

static HEAP_SLOTS: Mutex<Option<Slots>> = Mutex::new(None);

fn heap_slots() -> std::sync::MutexGuard<'static, Option<Slots>> {
    HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Counts: remakes retired (at a build's submission), remakes run (when it finished), slots made
/// while the host side was not ready, dispatches of programs that read heap structures, those
/// dispatched while no slot showed a structure.
const H_RETIRED: usize = 0;
const H_RUN: usize = 1;
const H_UNREADY: usize = 2;
const H_DISPATCHES: usize = 3;
const H_NONE_SHOWN: usize = 4;
static H: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Makes the host slot at `at` for the title slot `handle`, which holds a structure view of the
/// top level at `title`: a structure view of the newest top level built there, else of our empty
/// one. What the slot keeps; `None` before [`Ready`] is made (the slot is made null, and made
/// again at the first bind of a program that reads it).
pub(crate) fn show(handle: u64, title: u64, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    if !IN_ENDED_REMAKE.with(|c| c.get()) {
        wait_if_inflight_top_dest(title, WAIT_SHOW);
    }
    let mut s = heap_slots();
    let s = s.get_or_insert_with(Slots::default);
    let shown = s.built.get(&title).cloned().or_else(|| {
        empty_backing().map(|(resource, gpu)| Shown {
            resource: resource.clone(),
            gpu,
            span: None,
            holds: None,
            build_seq: 0,
        })
    });
    let Some(shown) = shown else {
        H[H_UNREADY].fetch_add(1, Ordering::Relaxed);
        s.by_handle.insert(handle, (title, None));
        return None;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: shown.gpu },
        },
    };
    let host = host()?;
    // SAFETY: a slot of our heap; a structure view names no resource.
    unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) };
    crate::shows::wrote(at, None, "as a structure's view");
    let resource = shown.resource.clone();
    // What it showed before goes once the submissions running now have finished.
    if let Some((_, Some(old))) = s.by_handle.insert(handle, (title, Some(shown))) {
        crate::host::retire(old);
    }
    Some(resource)
}

/// Whether top-level structure `dest` has already been built and registered in
/// view-heap slots (`shown_built` takes its fast in-place path).
pub(super) fn is_top_shown_built(dest: u64) -> bool {
    heap_slots()
        .as_ref()
        .is_some_and(|s| s.built.contains_key(&dest))
}

/// The top level at `dest` was built on `build_list` into `gpu` (its name), its bytes' span
/// `span`:
/// - For `buildq::COMPUTE` builds (`compute_pending = Some(p)`), held behind [`LaunchGate`] on
///   `build_list` and armed via `p.post_launched_handle()` so [`Remake`] only enters
///   `crate::host::retire` *after* `buildq::retire()` observes `q.fence >= sig` (and then waits
///   for in-flight title submissions before touching live heap SRVs), and is silently disarmed if
///   `p` is abandoned without launching.
/// - For inline title-list builds (`compute_pending = None`), deferred through `defer_list`'s
///   submission as before (`14-minixs`).
#[allow(clippy::too_many_arguments)]
fn shown_built(
    build_list: &HostList,
    defer_list: Option<&HostList>,
    compute_pending: Option<&Arc<buildq::Pending>>,
    dest: u64,
    resource: &ID3D12Resource,
    gpu: u64,
    span: &Option<Arc<Span>>,
    holds: &Option<Arc<Holds>>,
) {
    let build_seq = SHOWN_BUILD_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    let shown = Shown { resource: resource.clone(), gpu, span: span.clone(), holds: holds.clone(), build_seq };
    if let Some(p) = compute_pending {
        let launched = p.post_launched_handle();
        build_list.hold(Box::new(LaunchGate {
            launched,
            inner: Some((
                Remake { dest, shown: Some(shown) },
                |remake: Remake| {
                    H[H_RETIRED].fetch_add(1, Ordering::Relaxed);
                    crate::host::retire(remake);
                },
                |mut remake: Remake| {
                    remake.shown = None;
                },
            )),
        }));
    } else if let Some(l) = defer_list {
        l.defer_host(move || {
            H[H_RETIRED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire(Remake { dest, shown: Some(shown.clone()) });
        });
    }
}

/// Dropped when the submission that builds a top level has finished: the slots of `dest` show it.
struct Remake {
    dest: u64,
    shown: Option<Shown>,
}

impl Drop for Remake {
    fn drop(&mut self) {
        let Some(shown) = self.shown.take() else { return };
        H[H_RUN].fetch_add(1, Ordering::Relaxed);
        // Never resurrect a destroyed or replaced TLAS after `ended()` removed it from `MAP`.
        let live = map_read()
            .as_ref()
            .and_then(|m| m.get(&self.dest))
            .is_some_and(|st| st.top && st.gpu == shown.gpu);
        if !live {
            crate::host::retire(shown);
            return;
        }
        let mut stale_shown: Option<Shown> = None;
        let handles: Vec<u64> = {
            let mut s = heap_slots();
            let s = s.get_or_insert_with(Slots::default);
            if !should_apply_shown_remake(s.built.get(&self.dest).map(|cur| cur.build_seq), shown.build_seq) {
                stale_shown = Some(shown);
                Vec::new()
            } else {
                let gpu = shown.gpu;
                let holds_new = shown.holds.clone();
                let span_new = shown.span.clone();
                if let Some(old) = s.built.insert(self.dest, shown) {
                    crate::host::retire(old);
                }
                // Refresh same-GPU `by_handle` entries in place (updating holds/span safely
                // after submission completion) and collect any entries needing a descriptor remake.
                let mut to_remake = Vec::new();
                for (&h, (title, now)) in &mut s.by_handle {
                    if *title != self.dest {
                        continue;
                    }
                    if let Some(n) = now.as_mut()
                        && n.gpu == gpu
                    {
                        if let Some(old) = std::mem::replace(&mut n.holds, holds_new.clone()) {
                            crate::host::retire(old);
                        }
                        if let Some(old) = std::mem::replace(&mut n.span, span_new.clone()) {
                            crate::host::retire(old);
                        }
                    } else {
                        to_remake.push(h);
                    }
                }
                to_remake
            }
        };
        if let Some(shown) = stale_shown {
            crate::host::retire(shown);
            return;
        }
        // Only a slot that still holds a view of this top level: one the title wrote with
        // another view since leaves the registry.
        let (now, stale): (Vec<u64>, Vec<u64>) =
            handles.into_iter().partition(|&h| crate::descriptor::structure_view_at(h) == Some(self.dest));
        if !stale.is_empty() {
            let mut s = heap_slots();
            if let Some(s) = s.as_mut() {
                for h in &stale {
                    if let Some((_, Some(old))) = s.by_handle.remove(h) {
                        crate::host::retire(old);
                    }
                }
            }
        }
        for handle in now {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
        }
    }
}

#[derive(Default)]
struct HeapStructScratch {
    entries: Vec<(u64, u64)>,
    stale: Vec<u64>,
    unmade: Vec<u64>,
    titles: Vec<u64>,
}

thread_local! {
    static HEAP_STRUCT_SCRATCH: std::cell::RefCell<HeapStructScratch> =
        std::cell::RefCell::new(HeapStructScratch::default());
}

/// At a bind of a program that picks structures from the view heap (`shader_replace`, a
/// `.views` file's `heap` line) on `list`: the slots made before the host side was ready are
/// made, and the list keeps what every slot shows and the structure at its title address now
/// (an in-place rebuild changes what a top level holds). False before [`Ready`] is made: the
/// dispatch is dropped (counted for `hash`).
///
/// `W8C-4` (`16-darlinglucia 17d4d8f`): single `heap_slots()` acquisition on the steady path
/// + TLS scratch vectors eliminating 4 per-dispatch heap allocations (without `ready_cached`).
pub(crate) fn heap_structures(list: &HostList, hash: &str) -> bool {
    let fallback = if made().is_some() {
        if rt_held_back() {
            count(hash, P_DROPPED);
            return false;
        }
        None
    } else {
        let Some(fb) = empty_fallback() else {
            count(hash, P_DROPPED);
            return false;
        };
        Some(fb)
    };
    if fallback.is_none() {
        wait_async_record_top_touch(WAIT_SHOW);
    }
    list.note_rt_read();
    H[H_DISPATCHES].fetch_add(1, Ordering::Relaxed);
    if let Some(fb) = fallback {
        list.keep(&fb.empty);
    }
    let shown = HEAP_STRUCT_SCRATCH.with_borrow_mut(|sc| {
        sc.entries.clear();
        sc.stale.clear();
        sc.unmade.clear();
        sc.titles.clear();
        let mut shown = 0usize;
        {
            let guard = heap_slots();
            if let Some(s) = guard.as_ref() {
                for (&h, &(t, ref now)) in &s.by_handle {
                    sc.entries.push((h, t));
                    if let Some(now) = now {
                        shown += 1;
                        list.keep(&now.resource);
                        keep_span(list, &now.span);
                        if let Some(holds) = &now.holds {
                            keep_holds(list, holds);
                        }
                    } else {
                        sc.unmade.push(h);
                    }
                    if !sc.titles.contains(&t) {
                        sc.titles.push(t);
                    }
                }
            }
        }
        // Validate descriptor-slot liveness outside `heap_slots()` to preserve lock order.
        for &(h, t) in &sc.entries {
            if crate::descriptor::structure_view_at(h) != Some(t) {
                sc.stale.push(h);
            }
        }
        if !sc.stale.is_empty() {
            let mut guard = heap_slots();
            if let Some(s) = guard.as_mut() {
                for &h in &sc.stale {
                    if let Some((_, Some(old))) = s.by_handle.remove(&h) {
                        crate::host::retire(old);
                    }
                }
            }
            // Drop any stale handle from `unmade` so we don't remake it.
            let stale_ref = &sc.stale;
            sc.unmade.retain(|h| !stale_ref.contains(h));
        }
        if !sc.unmade.is_empty() {
            for i in 0..sc.unmade.len() {
                let handle = sc.unmade[i];
                crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
            }
            // Re-keep newly created slots after `remake`.
            sc.titles.clear();
            shown = 0;
            if let Some(s) = heap_slots().as_ref() {
                for (title, now) in s.by_handle.values() {
                    if let Some(now) = now {
                        shown += 1;
                        list.keep(&now.resource);
                        keep_span(list, &now.span);
                        if let Some(holds) = &now.holds {
                            keep_holds(list, holds);
                        }
                    }
                    if !sc.titles.contains(title) {
                        sc.titles.push(*title);
                    }
                }
            }
        }
        if !sc.titles.is_empty()
            && let Some(m) = map_read().as_ref()
        {
            for &title in &sc.titles {
                if let Some(s) = m.get(&title).filter(|s| s.top) {
                    list.keep(&s.resource);
                    keep_span(list, &s.span);
                    if let Some(holds) = &s.holds {
                        keep_holds(list, holds);
                    }
                }
            }
        }
        shown
    });
    if shown == 0 {
        H[H_NONE_SHOWN].fetch_add(1, Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                hash,
                "host ray tracing: a program that picks structures from the view heap is dispatched while no heap slot \
                 shows a structure: a slot its records name holds no structure view of the layer's"
            );
        });
    }
    true
}

/// The slots showing a host top level and the empty one, and the [`H`] counts.
#[cfg(feature = "diagnostics")]
fn heap_counts() -> [u64; 7] {
    let (mut host, mut empty) = (0u64, 0u64);
    let empty_gpu = empty_backing().map(|(_, gpu)| gpu);
    if let Some(s) = heap_slots().as_ref() {
        for (_, now) in s.by_handle.values() {
            match now {
                Some(n) if Some(n.gpu) == empty_gpu => empty += 1,
                Some(_) => host += 1,
                None => {}
            }
        }
    }
    let h = |i: usize| H[i].load(Ordering::Relaxed);
    [host, empty, h(H_RETIRED), h(H_RUN), h(H_UNREADY), h(H_DISPATCHES), h(H_NONE_SHOWN)]
}

/// The pool's address ([`SLOT_POOL`]); `None` before [`Ready`] or [`EmptyFallback`] is made.
pub(crate) fn pool() -> Option<u64> {
    made()
        .map(|r| r.copies.gpu)
        .or_else(|| empty_fallback().map(|fb| fb.pool_gpu))
}

/// The host address of the sites' counters (`larp_shader::emit::sites::SLOT_RT_COUNTS`).
pub(crate) fn counters() -> Option<u64> {
    made()
        .map(|r| r.counts_gpu)
        .or_else(|| empty_fallback().map(|fb| fb.counts_gpu))
}

/// Runs `warn` at most once per `hash` across the process, using a
/// thread-local `FastSet` fast path so repeated binds take no lock and
/// allocate nothing (`125-more-vodka 8192046`).
fn warn_once_hash(
    global: &Mutex<Option<crate::host::FastSet<Box<str>>>>,
    local: &'static std::thread::LocalKey<std::cell::RefCell<crate::host::FastSet<Box<str>>>>,
    hash: &str,
    warn: impl FnOnce(),
) {
    if local.with(|seen| seen.borrow().contains(hash)) {
        return;
    }
    let first = {
        let mut guard = global.lock().unwrap_or_else(|e| e.into_inner());
        let said = guard.get_or_insert_with(Default::default);
        if said.contains(hash) {
            false
        } else {
            said.insert(hash.into());
            true
        }
    };
    if first {
        warn();
    }
    local.with(|seen| {
        seen.borrow_mut().insert(hash.into());
    });
}

/// A listed program bound with its walks (its translation without queries).
pub(crate) fn walks_bound(hash: &str) {
    count(hash, P_WALKS_BOUND);
    let h = opt::hash_name(hash);
    if opt::said_local_hit(opt::SAID_BOUND, h) {
        return;
    }
    static SAID: Mutex<Option<crate::host::FastSet<Box<str>>>> = Mutex::new(None);
    thread_local! {
        static SEEN: std::cell::RefCell<crate::host::FastSet<Box<str>>> = Default::default();
    }
    warn_once_hash(&SAID, &SEEN, hash, || {
        tracing::warn!(hash, "host ray tracing: a program with query sites runs with its walks (its translation says why)");
    });
    opt::record_said_local(opt::SAID_BOUND, h);
}

/// A program that reads title memory by address and traces no host structure is bound for a
/// dispatch: one of the title's programs with a node test that is neither in the site table
/// nor replaced, whose walks read title memory where nothing
/// builds a structure. The first of each program is said once; diagnostics builds count the
/// dispatches by program for the report.
/// On AMD GPUs, dispatches that walk unbuilt console BVH structures read
/// unmapped/zero title addresses and fault GPUVM (`09-darner` `6ec4dfb1`,
/// `12-funk-larp` `6f13867`). Default ON for native Windows AMD; overridden by
/// `LARP_SKIP_UNBUILT_RT=0|1` (or `off|on`, preserving legacy `LARP_KEEP_UNBUILT_WALKS=1`
/// when `LARP_SKIP_UNBUILT_RT` is unset).
fn skip_unbuilt_on(asked: Option<&str>, keep_legacy: bool, native_amd: bool) -> bool {
    match parse_rt_bool_override(asked) {
        Some(v) => v,
        None => native_amd && !keep_legacy,
    }
}

pub(crate) fn drop_unbuilt_walks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let native_amd = crate::vendor::vendor() == crate::vendor::AMD && !crate::host::on_wine();
        let asked = std::env::var("LARP_SKIP_UNBUILT_RT").ok();
        let keep_legacy = std::env::var_os("LARP_KEEP_UNBUILT_WALKS").is_some_and(|v| v == "1");
        let on = skip_unbuilt_on(asked.as_deref(), keep_legacy, native_amd);
        if on {
            tracing::info!(
                native_amd,
                "host ray tracing: dispatches over structures not built are dropped (LARP_SKIP_UNBUILT_RT=0 disables)"
            );
        }
        on
    })
}

pub(crate) fn walks_unbuilt(hash: &str) {
    let h = opt::hash_name(hash);
    if !opt::said_local_hit(opt::SAID_UNBUILT, h) {
        static SAID: Mutex<Option<crate::host::FastSet<Box<str>>>> = Mutex::new(None);
        thread_local! {
            static SEEN: std::cell::RefCell<crate::host::FastSet<Box<str>>> = Default::default();
        }
        warn_once_hash(&SAID, &SEEN, hash, || {
            tracing::warn!(
                hash,
                "host ray tracing: a program runs with its walks of the console's structures, which nothing builds"
            );
        });
        opt::record_said_local(opt::SAID_UNBUILT, h);
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut u = UNBUILT.lock().unwrap_or_else(|e| e.into_inner());
        match u.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1 += 1,
            None => u.push((hash.to_owned(), 1)),
        }
    }
}

/// [`walks_unbuilt`]'s dispatches since the last report: program, count.
#[cfg(feature = "diagnostics")]
static UNBUILT: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

// ---- the hooks ----

/// Reads a `T` of title memory via VEH-protected in-place copy (`read_title_known`),
/// avoiding `ReadProcessMemory` kernel syscalls on committed stack/heap/piece arguments.
#[inline]
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    if let Some(v) = opt::read_windowed::<T>(at) {
        return Some(v);
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title_known(at as *const u8, bytes).then_some(v)
}

/// Inline 0/1-element storage spilling to `Vec<T>` only for 2+ elements.
/// Eliminates per-job cross-thread heap alloc/free churn on the dominant 1-geometry
/// BLAS path while keeping [`Job`] compact (`<= 512` bytes in release).
#[derive(Default)]
enum OneOrMany<T> {
    #[default]
    Empty,
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    #[inline]
    fn with_capacity(n: usize) -> Self {
        if n <= 1 { Self::Empty } else { Self::Many(Vec::with_capacity(n)) }
    }

    #[inline]
    fn push(&mut self, value: T) {
        if let Self::Many(v) = self {
            v.push(value);
            return;
        }
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => *self = Self::One(value),
            Self::One(first) => *self = Self::Many(vec![first, value]),
            Self::Many(_) => unreachable!(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Empty => {}
            Self::One(_) => *self = Self::Empty,
            Self::Many(v) => v.clear(),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Empty => &[],
            Self::One(v) => std::slice::from_ref(v),
            Self::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Empty => &mut [],
            Self::One(v) => std::slice::from_mut(v),
            Self::Many(v) => v.as_mut_slice(),
        }
    }
}

impl<T: Clone> Clone for OneOrMany<T> {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Empty => Self::Empty,
            Self::One(v) => Self::One(v.clone()),
            Self::Many(v) => Self::Many(v.clone()),
        }
    }
}

impl<T> std::ops::Deref for OneOrMany<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> std::ops::DerefMut for OneOrMany<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<'a, T> IntoIterator for &'a OneOrMany<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T> IntoIterator for &'a mut OneOrMany<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

/// One structure of a call, as the host builds it.
#[derive(Default)]
struct Job {
    dest: u64,
    /// An ordered removal only. No inputs or resources are prepared for this entry (`#6887`).
    refused: bool,
    top: bool,
    /// True for static prebuilt rehydrates (`Rehydrate`, layer-owned scratch / slab lease).
    rehydrate: bool,
    flags: u32,
    count: u32,
    /// Bottom level: the geometry descriptions (host addresses).
    geometries: OneOrMany<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// Bottom level: underlying D3D12 resource base GPU VAs `(vb_base, ib_base)` per geometry
    /// so `V3-6.2` megakernel `TRIANGLES` groups geometries sharing a `Shadow` / decode buffer.
    buf_bases: OneOrMany<(u64, u64)>,
    /// Bottom level: `(geometry_index, title_vb, is_quantised, title_stride)` for DXR 1.2 OMM matching (`W8C-1`).
    omm_geoms: Vec<(usize, u64, bool, u32)>,
    /// True once `promote_opaque_from_leaves` or `sync_job_hit_records_and_tier0` evaluated Tier-0 for this BLAS (`FN2-GFX.5`).
    tier0_synced: bool,
    /// Bottom level: packed index buffers to decode (geometry, source, triangles, corner swap).
    decodes: OneOrMany<(usize, (u64, u64), u32, bool, u32)>,
    /// Snapshot of an update source's cached decoded indices; installed only after revalidating under `MAP` (`#6887`).
    cached: Option<Arc<CachedDecodes>>,
    /// Bottom level: quantised positions (vertex format 16) to decode (geometry, source of the
    /// header and vertices, vertices, stride).
    positions: OneOrMany<(usize, (u64, u64), u32, u32)>,
    /// Bottom level: each geometry's 3x4 transform (geometry, title address, its 48 bytes as
    /// read at the call), put in the list's upload memory where the build reads it
    /// ([`place_transforms`]). The title writes a transform only where it makes the record
    /// that holds it (`rt_MakeBvhRecord_Prebuild`, `rt_make_blob_bvh_record`,
    /// `rt_bvh_record_copy`), before it hands the record to the call, in memory of the
    /// coherent heap no object holds; nothing on the GPU but the builder reads it.
    transforms: Vec<(usize, u64, [u32; 12])>,
    /// Top level: the title's instance array (host address, its bias from 16 bytes).
    instances: Option<(u64, u32)>,
    /// Top level (`V5-D1`): pooled CPU snapshot of the raw 64-byte guest instance
    /// descriptors consumed directly by `rt::scene_graph` (zero GPU `INSTANCES`
    /// compute dispatch and zero raw guest shadow upload when populated).
    scene_snapshot: Option<scene_graph::GuestInstanceSnapshot>,
    /// Top level: sorted unique non-zero bottom-level title addresses referenced
    /// by this TLAS's CPU-written instance descriptions (`None` -> conservative
    /// fallback to all live BLASes).
    referenced_blas: Option<Vec<u64>>,
    /// Top level: its instance array's range ([`instance_array`]).
    array: Option<Arc<Range>>,
    /// The host's sizes of the structure, built in full ([`size_job`]).
    info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    /// Signature of the prebuild inputs, including transforms awaiting upload (`#6887`).
    geom_sig: u64,
    /// A build's: the [`BlockRange`] its destination lies in ([`placed`]). `None` for a rehydrate's
    /// (a prebuilt structure, in a [`Slab`]).
    block: Option<BlockRange>,
    /// A build's in a reserved block: the span of its destination's bytes ([`placed`]).
    span: Option<Arc<Span>>,
    /// Bytes reserved for this job, including when a later job in the batch updates it (`#6887`).
    placed_bytes: u64,
    /// A build's: its range of the title's scratch buffer, the host address and the bytes
    /// ([`title_scratch`]). `None` for a rehydrate's: the title gives a rehydrate no scratch,
    /// and the layer's own is used.
    scratch: Option<(u64, u64)>,
    /// Where the title asks for the structure's compacted size (its post-build
    /// descriptions' destinations).
    posts: OneOrMany<u64>,
    /// Pre-assigned slot index inside the batch's pre-allocated `PostBuild` buffer
    /// (set at async enqueue time so `size_copied()` hits `SLOTS` with zero stall).
    pre_post_slot: Option<u32>,
    /// Index into `record_jobs`'s `pre_posts` slice when `pre_post_slot.is_some()`
    /// (allows coalesced pure-BLAS `AsyncRecordPayload::Builds` batches to retain
    /// each enqueue call's pre-registered `PostBuild` buffer).
    pre_post_buf: u16,
    /// Optional O(1) static rehydrate dedup fingerprint (`P6A`, boxed to keep `size_of::<Job>() <= 512`).
    rehydrate_fp: Option<Box<RehydrateFingerprint>>,
    /// Optional `(hdr, source)` kept only when `omm_bake && !top` and eligible non-opaque
    /// geometries exist so late draw-time `VERTEX_SOURCES` discovery can re-rehydrate (`NS3-4.2`).
    rehydrate_hdr: Option<Box<([u32; 6], u64)>>,
    omm_rehydrate_retry: u8,
    /// `LARP_RT_REFIT_LEASE` (`55-larp-lite`): an update routed into a layer
    /// persistent `Lease` mapped at the title's destination.
    leased: bool,
    /// `W10A-4`: a multi-geometry `PERFORM_UPDATE` BLAS replaced one or more
    /// cleared/unmapped/unbound packed meshlet IBs with empty (0-triangle)
    /// sub-geometries. Forces a full rebuild (`flags & !0x20`) in `plan()`
    /// while preserving `flags & 0x20` so `LARP_RT_REFIT_LEASE` and
    /// layer-scratch fallback still cover the larger rebuild.
    force_rebuild: bool,
    /// Semantic BLAS-template hash `(flags, count, vb, ib, counts, stride, fmt)`
    /// computed strictly without transient `hdr[4..6]`.
    template_sem_hash: u64,
    /// Top level: the title's instance descriptions as read at the call, for the report.
    #[cfg(feature = "diagnostics")]
    described: Vec<[u32; 16]>,
    /// Bottom level: where each geometry's triangles are in title memory, for the report.
    #[cfg(feature = "diagnostics")]
    sources: Vec<Source>,
}

#[cfg(not(feature = "diagnostics"))]
const _: () = assert!(std::mem::size_of::<Job>() <= 512);

impl Job {
    fn refusal(dest: u64) -> Self {
        Self { dest, refused: true, ..Default::default() }
    }

    fn index_len(&self) -> u64 {
        if self.decodes.is_empty() {
            return 0;
        }
        // Even an all-empty indexed build needs a live, aligned index buffer (`#6887`).
        self.decodes.iter().map(|d| decoded_indices(d.2)).sum::<u64>().max(256)
    }

    /// Whether this build must run as a full build rather than `PERFORM_UPDATE`:
    /// either explicitly forced (e.g. an empty-meshlet refit fallback) or backed by
    /// quantized positions whose NaN sanitizer can flip active/degenerate triangles
    /// between frames (`W12A-2`, `18-larpcity-neo 46b4dc1+9400f26`, `#170`, GPL-3.0-or-later).
    #[inline]
    fn forbids_update(&self) -> bool {
        self.force_rebuild || !self.positions.is_empty()
    }

    /// An earlier build at this destination supersedes the map snapshot for this reservation.
    fn reservation_with_prior(
        &self,
        prior: Option<&Job>,
        mapped: impl FnOnce() -> Option<BuildSource>,
    ) -> BuildPlan {
        let current = if self.flags & 0x20 == 0 || self.forbids_update() {
            None
        } else if let Some(prior) = prior {
            (!prior.refused).then_some(BuildSource {
                layout: (
                    prior.top,
                    structure_updatable(prior.flags, !prior.positions.is_empty()),
                    prior.flags & !0x20,
                    prior.geom_sig,
                ),
                bytes: prior.placed_bytes,
                gpu: self.dest,
            })
        } else {
            mapped()
        };
        self.plan(current, self.dest)
    }

    #[cfg(test)]
    fn reservation(&self, earlier: &[Job], mapped: impl FnOnce() -> Option<BuildSource>) -> BuildPlan {
        let prior = earlier.iter().rev().find(|j| j.dest == self.dest);
        self.reservation_with_prior(prior, mapped)
    }

    fn plan(&self, current: Option<BuildSource>, gpu: u64) -> BuildPlan {
        let current = if self.forbids_update() || (self.top && full_tlas_builds()) {
            None
        } else {
            current
        };
        plan_build(current, self.top, self.flags, self.geom_sig, gpu, self.info.ResultDataMaxSizeInBytes)
    }
}

fn clear_destination(dest: u64) {
    let old = map().as_mut().and_then(|m| gone(m, dest));
    drop(old);
}

/// A later refusal must not evict an earlier update's source or a bottom level
/// an earlier instance table may still name (`#6887`).
fn refuse_build(jobs: &mut Vec<Job>, dest: u64, clear: impl FnOnce(u64)) {
    if jobs.iter().any(|j| j.dest == dest || j.instances.is_some()) {
        jobs.push(Job::refusal(dest));
    } else {
        clear(dest);
    }
}

/// Keep the original indices for tables, copies and post-build slots.
#[cfg(test)]
fn recording_jobs(jobs: &mut [Job], mut clear: impl FnMut(u64)) -> impl Iterator<Item = (usize, &mut Job)> {
    jobs.iter_mut().enumerate().filter_map(move |(k, job)| {
        if job.refused {
            clear(job.dest);
            None
        } else {
            Some((k, job))
        }
    })
}

/// Each run snapshots its instance tables before recording its builds. Finish
/// preceding bottom-level builds and refusals first so those snapshots see the
/// published addresses, offsets and holds. Refusal markers have `top == false`.
/// Clean-room mixed `[BLAS..., TLAS..., BLAS...]` batch splitter (`W23A-12(b)`):
/// when all destinations in `jobs` are distinct, stably orders non-top-level
/// builds ahead of top-level builds so every BLAS finishes before any TLAS run
/// snapshots instance tables. Falls back to original order if any `dest` repeats.
fn split_mixed_rt_batches(jobs: &mut [Job]) {
    if jobs.len() < 2 {
        return;
    }
    let has_top = jobs.iter().any(|j| j.top);
    let has_bottom = jobs.iter().any(|j| !j.top);
    if !(has_top && has_bottom) {
        return;
    }
    let mut dests: Vec<u64> = jobs.iter().map(|j| j.dest).filter(|&d| d != 0).collect();
    dests.sort_unstable();
    if dests.windows(2).any(|w| w[0] == w[1]) {
        return;
    }
    let mut bottom = Vec::with_capacity(jobs.len());
    let mut top = Vec::with_capacity(jobs.len());
    // Stable partition without extra trait bounds on `Job`.
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    for i in 0..jobs.len() {
        if jobs[i].top {
            top.push(i);
        } else {
            bottom.push(i);
        }
    }
    order.clear();
    order.extend_from_slice(&bottom);
    order.extend_from_slice(&top);
    let already_split = order.iter().enumerate().all(|(idx, &orig)| idx == orig);
    if already_split {
        return;
    }
    // Apply permutation in place using index-based swaps.
    let mut pos: Vec<usize> = (0..jobs.len()).collect();
    let mut inv: Vec<usize> = (0..jobs.len()).collect();
    for dst in 0..jobs.len() {
        let want = order[dst];
        let cur = inv[want];
        if cur != dst {
            jobs.swap(dst, cur);
            let moved_id = pos[dst];
            pos.swap(dst, cur);
            inv[want] = dst;
            inv[moved_id] = cur;
        }
    }
}

fn build_runs(jobs: &mut [Job]) -> impl Iterator<Item = &mut [Job]> {
    split_mixed_rt_batches(jobs);
    jobs.chunk_by_mut(|a, b| a.top == b.top)
}

/// No list to record the preceding builds on. The refused destinations still end.
fn clear_refusals(jobs: &[Job]) {
    for job in jobs.iter().filter(|j| j.refused) {
        clear_destination(job.dest);
    }
}

/// `LARP_RT_REFIT_LEASE` (default ON; `0`/`off`/`false`/`no` disables;
/// `W9A-12` / `55-larp-lite`, GPL-3.0-or-later): routes an un-updatable/oversized
/// or prebuilt/rehydrated BLAS `PERFORM_UPDATE` into a persistent layer `Lease`
/// mapped at the title's destination instead of calling `gone()`, keeps standing
/// structures on refused updates, falls back to layer scratch when title scratch
/// is short/missing, and orders bottom-level builds ahead of top-level builds.
#[inline(always)]
fn refit_lease() -> bool {
    static CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    let v = CACHE.load(Ordering::Relaxed);
    if v != u8::MAX {
        return v != 0;
    }
    refit_lease_init(&CACHE)
}

#[cold]
#[inline(never)]
fn refit_lease_init(cache: &std::sync::atomic::AtomicU8) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_REFIT_LEASE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "LARP_RT_REFIT_LEASE: un-updatable/oversized refits build in a layer lease; refused refits preserve \
             standing BLASes (LARP_RT_REFIT_LEASE=0 disables)"
        );
        on
    });
    cache.store(u8::from(on), Ordering::Release);
    on
}

static REFIT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
const R_LEASES: usize = 0;
const R_LEASE_UPDATES: usize = 1;
const R_LEASE_REBUILDS: usize = 2;
const R_KEPT: usize = 3;
const R_LAYER_SCRATCH: usize = 4;
const R_TOP_BARRIERS: usize = 5;
const R_REFUSED_LEFT: usize = 6;
const R_ENDED: usize = 7;
const R_NO_LEASE: usize = 8;
static REFIT_SAID: Mutex<[u64; 9]> = Mutex::new([0; 9]);

fn refit_line() {
    if !refit_lease() {
        return;
    }
    let now: [u64; 9] = std::array::from_fn(|i| REFIT[i].load(Ordering::Relaxed));
    {
        let mut said = REFIT_SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said == now {
            return;
        }
        *said = now;
    }
    let (alive, bytes) = map_read().as_ref().map_or((0u64, 0u64), |m| {
        m.by_addr.values().filter(|s| s.refit_lease).fold((0u64, 0u64), |(n, b), s| (n + 1, b + s.size))
    });
    tracing::info!(
        "LARP_RT_REFIT_LEASE engaged: leases_made={} lease_updates={} lease_rebuilds={} \
         refused_updates_kept={} layer_scratch={} bottom_top_barriers={} updates_refused_unstanding={} \
         range_ended={} no_lease={} alive={} ({:.1} MiB)",
        now[R_LEASES],
        now[R_LEASE_UPDATES],
        now[R_LEASE_REBUILDS],
        now[R_KEPT],
        now[R_LAYER_SCRATCH],
        now[R_TOP_BARRIERS],
        now[R_REFUSED_LEFT],
        now[R_ENDED],
        now[R_NO_LEASE],
        alive,
        bytes as f64 / f64::from(1 << 20),
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refit {
    Lease,
    Keep,
    Title,
}

fn lease_said(dest: u64, host_bytes: u64, range: u64) {
    let n = REFIT[R_LEASES].fetch_add(1, Ordering::Relaxed);
    if n < 8 {
        tracing::warn!(
            at = format_args!("{dest:#x}"),
            host = host_bytes,
            range,
            "host ray tracing (LARP_RT_REFIT_LEASE): update routed into a layer lease instead of refused \
             (first 8 logged)"
        );
    }
}

/// Pure route helper for `LARP_RT_REFIT_LEASE` (`55-larp-lite`).
fn refit_route_decide(
    already_refit_leased: Option<bool>,
    prebuilt_leased: bool,
    title_range: Option<u64>,
    standing: bool,
    need: u64,
) -> Refit {
    if let Some(in_place) = already_refit_leased {
        REFIT[if in_place { R_LEASE_UPDATES } else { R_LEASE_REBUILDS }].fetch_add(1, Ordering::Relaxed);
        return Refit::Lease;
    }
    let Some(range) = title_range.filter(|&r| r > 0) else {
        return if prebuilt_leased { Refit::Lease } else { Refit::Title };
    };
    if need <= range {
        return Refit::Title;
    }
    if standing {
        REFIT[R_KEPT].fetch_add(1, Ordering::Relaxed);
        return Refit::Keep;
    }
    Refit::Lease
}

/// Pre-fetched per-entry snapshot of `MAP[dest]` captured under `built()`'s single `map_read()`.
struct Standing {
    ready_source: Option<BuildSource>,
    refit_lease: bool,
    prebuilt_leased: bool,
    /// `(block_range, prior_placed_size, prior_sparse_span)` for standing non-leased entries
    /// whose `BlockRange` is still live at `dest` (valid for TLASes, full BLAS rebuilds, and updates).
    reusable: Option<(BlockRange, u64, Option<Arc<Span>>)>,
}

/// Pure classifier deciding whether a `built()` job can reuse its standing `MAP[dest]`
/// placement without re-probing `range_at(dest)` (which locks the title BVH arena and `BLOCKS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StandingReuse {
    /// Standing `(BlockRange, Option<Arc<Span>>)` already covers `need` bytes directly.
    Exact,
    /// Standing `BlockRange` covers `need`, but a larger sparse `Span` must be mapped.
    NeedsSparseSpan,
    /// Must probe `range_at(dest)` via `placed()` (or prior same-dest / cached static BLAS).
    Probe,
}

#[inline]
fn classify_standing_reuse(
    has_prior_same_dest: bool,
    has_built_key: bool,
    need: u64,
    block_range: Option<u64>,
    prior_size: u64,
    is_sparse: bool,
    has_span: bool,
) -> StandingReuse {
    if has_prior_same_dest || has_built_key || need == 0 {
        return StandingReuse::Probe;
    }
    let Some(range) = block_range.filter(|&r| r > 0 && need <= r) else {
        return StandingReuse::Probe;
    };
    let _ = range;
    if !is_sparse || (has_span && need <= prior_size) {
        StandingReuse::Exact
    } else {
        StandingReuse::NeedsSparseSpan
    }
}

/// Returns `true` when an already-validated standing title `BlockRange` proves `Refit::Title`
/// without re-querying `range_at(dest)` (which locks the title BVH arena and `BLOCKS`).
#[inline]
fn refit_can_skip_range_probe(
    refit_lease: bool,
    prebuilt_leased: bool,
    updating: bool,
    reusable_range: Option<u64>,
    need: u64,
) -> bool {
    !refit_lease && !prebuilt_leased && updating && reusable_range.is_some_and(|r| r > 0 && need <= r)
}

/// Decides where a BLAS `PERFORM_UPDATE` goes under `LARP_RT_REFIT_LEASE`
/// (`55-larp-lite`) using `built()`'s pre-fetched `standing` snapshot; called with NO `MAP`
/// lock held (`range_at` may lock title arena). Returns `(decision, probed)` where `probed` is
/// `Some(result)` when `range_at(dest)` was called so the caller can reuse it in `placed_from_block`.
fn refit_route(
    dest: u64,
    job: &Job,
    standing: Option<&Standing>,
    updating: bool,
    need: u64,
) -> (Refit, Option<Option<BlockRange>>) {
    if let Some(st) = standing {
        if st.refit_lease {
            let in_place = !job.forbids_update()
                && st
                    .ready_source
                    .is_some_and(|src| src.can_update(job.top, job.flags, job.geom_sig, src.gpu));
            REFIT[if in_place { R_LEASE_UPDATES } else { R_LEASE_REBUILDS }].fetch_add(1, Ordering::Relaxed);
            return (Refit::Lease, None);
        }
        if refit_can_skip_range_probe(
            false,
            st.prebuilt_leased,
            updating,
            st.reusable.as_ref().map(|(b, _, _)| b.range),
            need,
        ) {
            return (Refit::Title, None);
        }
    }
    let prebuilt_leased = standing.is_some_and(|st| st.prebuilt_leased);
    let probed = range_at(dest);
    let title_range = probed.as_ref().map(|b| b.range);
    let decision = refit_route_decide(None, prebuilt_leased, title_range, updating, need);
    if decision == Refit::Lease {
        lease_said(dest, job.info.ResultDataMaxSizeInBytes, title_range.unwrap_or(0));
    }
    (decision, Some(probed))
}

/// In place of the DLL's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`:
/// the title's asks for compacted sizes (the descriptions' post-build information) are
/// answered from the host structures.
///
/// Each structure is built at its destination, in the block of the title's structure memory
/// it lies in, when its host size fits the range the title gave it ([`placed`], decided here,
/// where no lock of the layer is held: the arena's entries take a lock of the title's), with
/// the scratch the title gave it ([`title_scratch`]).
pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    let Some(ready) = ready() else { return };
    let _zone = larp_tracy::zone!("rt::built");
    C[C_CALL_BUILDS].fetch_add(1, Ordering::Relaxed);
    let p78_t0 = p78_prof_enabled().then(std::time::Instant::now);
    let mut last_committed = (0u64, 0u64);
    let count = committed_array_cap_cached(descs as u64, count, 80, &mut last_committed) as u64;
    if count == 0 {
        return;
    }
    // Batch-read all `count * 80` bytes of `BuildDesc` in one VEH-protected copy
    // (stack-allocated for `<= 8`, monotonic TLS scratch above `8`).
    const STACK_DESCS: usize = 8;
    let n = count as usize;
    let mut stack_buf = [[0u32; 20]; STACK_DESCS];
    let mut heap_buf: Vec<[u32; 20]> = if n > STACK_DESCS { take_built_descs_scratch() } else { Vec::new() };
    let raw_descs: &[[u32; 20]] = {
        let slice = if n <= STACK_DESCS {
            &mut stack_buf[..n]
        } else {
            if heap_buf.len() < n {
                heap_buf.resize(n, [0u32; 20]);
            }
            &mut heap_buf[..n]
        };
        // SAFETY: plain `[u32; 20]` slice of `n * 80` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), n * 80) };
        if descs.is_null() || !crate::host::read_title_known(descs, bytes) {
            for (i, slot) in slice.iter_mut().enumerate() {
                let d = descs as u64 + (i as u64) * 80;
                *slot = read::<[u32; 20]>(d).unwrap_or([0u32; 20]);
            }
        }
        slice
    };
    let u64_w = |w: &[u32; 20], idx: usize| u64::from(w[idx]) | (u64::from(w[idx + 1]) << 32);
    // Every description's scratch address (+0x28 = words 10..12): each build's range
    // ends where the next of the call begins (stack for `n <= 8`, TLS scratch above `8`).
    let mut stack_scratches = [0u64; STACK_DESCS];
    let mut heap_scratches: Vec<u64> = if n > STACK_DESCS { take_built_scratches_scratch() } else { Vec::new() };
    let sorted_scratches: &[u64] = if count > 1 {
        if n <= STACK_DESCS {
            let mut len = 0usize;
            for w in raw_descs {
                let a = u64_w(w, 10);
                if a != 0 {
                    stack_scratches[len] = a;
                    len += 1;
                }
            }
            stack_scratches[..len].sort_unstable();
            let mut uniq = 0usize;
            for idx in 0..len {
                if uniq == 0 || stack_scratches[idx] != stack_scratches[uniq - 1] {
                    stack_scratches[uniq] = stack_scratches[idx];
                    uniq += 1;
                }
            }
            &stack_scratches[..uniq]
        } else {
            heap_scratches.clear();
            heap_scratches.extend(raw_descs.iter().map(|w| u64_w(w, 10)).filter(|&a| a != 0));
            heap_scratches.sort_unstable();
            heap_scratches.dedup();
            &heap_scratches
        }
    } else {
        &[]
    };
    let mut last_scratch: usize = SHADOW_CACHE_LEN;
    let mut shadow_cache = ShadowCache::default();
    let mut dir_pin: Option<crate::shadow::DirPin> = None;
    let pin_on_miss = n > 1;
    let mut jobs: Vec<Job> = Vec::with_capacity(count as usize);
    // Drain only colliding in-flight `larp-rt-record` destinations/ranges BEFORE reading
    // `standing_infos` (1-ns fast path when idle); immediate title-thread `MAP`/`LIVE`
    // mutations (`reuse`/`clear_destination`) wait for `RT_RECORD_TOP_SEQ` right before running.
    wait_if_any_inflight_dest_matching(
        raw_descs.iter().filter_map(|w| {
            let d = u64_w(w, 0);
            (d != 0).then_some(d)
        }),
        false,
        WAIT_BUILT,
    );
    // Advance fading retirement at most once per `built()` batch (1-ns fast path when empty).
    fading_advance_if_new_frame(crate::frame::current());
    // Pre-fetch standing-structure metadata for ALL non-zero `dest` entries (TLASes, full BLAS
    // rebuilds, and `flags & 0x20` updates) under ONE short `map_read()` scope so `MAP` is NEVER
    // held across `job_from_header`, `placed` (takes title arena locks), `title_scratch`, or
    // `record`, and live in-place rebuilds reuse their standing `BlockRange` without locking the
    // title BVH arena or `Sparse::span` on every frame.
    let any_dest = raw_descs.iter().any(|w| u64_w(w, 0) != 0);
    let mut standing_infos: Vec<Option<Standing>> = if any_dest {
        let mut infos = take_standing_scratch();
        infos.reserve(n);
        let guard = map_read();
        let m = guard.as_ref();
        for w in raw_descs {
            let dest = u64_w(w, 0);
            if dest == 0 {
                infos.push(None);
                continue;
            }
            let is_update = (w[3] & 0x20) != 0;
            infos.push(m.and_then(|m| m.get(&dest)).map(|s| {
                let ready_source =
                    (is_update && structure_refit_ready(&s.abandoned)).then(|| BuildSource::from(s));
                let reusable = (!s.refit_lease
                    && s.lease.is_none()
                    && s.block_range > 0
                    && s.block_range >= s.size)
                    .then(|| {
                        (
                            BlockRange {
                                resource: s.resource.clone(),
                                range: s.block_range,
                                sparse: s.sparse_loc.clone(),
                            },
                            s.size,
                            s.span.clone(),
                        )
                    });
                Standing {
                    ready_source,
                    refit_lease: s.refit_lease,
                    prebuilt_leased: s.lease.is_some(),
                    reusable,
                }
            }));
        }
        infos
    } else {
        Vec::new()
    };
    let drop_later_standing = |infos: &mut [Option<Standing>], target: u64, from: usize| {
        if infos.is_empty() {
            return;
        }
        for (j, slot) in infos.iter_mut().enumerate().skip(from) {
            if u64_w(&raw_descs[j], 0) == target {
                *slot = None;
            }
        }
    };
    let refit_lease_on = refit_lease();
    // O(1) prior-dest lookup for batches > 8 entries (reuses TLS map capacity).
    let mut seen_dests: Option<crate::host::FastMap<u64, usize>> = (n > 8).then(|| {
        let mut map = take_seen_dests_scratch();
        if map.capacity() < n {
            map.reserve(n - map.capacity());
        }
        map
    });
    let built_caching = cache::built_cache_enabled();
    // `V7-A5`: only collect `job.omm_geoms` when draw-time OMM capture is active;
    // DXR 1.1 Ampere (Tier-0-only) never populates `VERTEX_SOURCES`, so skip all probes.
    let omm_bake = omm::is_capture_active();
    let mut built_keyed: Vec<(u64, cache::Keyed, u64)> = Vec::new();
    let mut any_instances = false;
    let p78_prof = p78_t0.is_some();
    let mut copies_buf = take_copies_buf();
    let mut raw_geoms = take_geom_scratch();
    let mut key_xforms = if built_caching { take_key_xforms_scratch() } else { Vec::new() };
    // Share the per-batch packed-IB cache across multi-job batches (including dynamic/updatable
    // BLASes that bypass `built_caching`), avoiding redundant format-53 reads within the batch.
    let mut built_packed_ib: Option<PackedIbCache> = (n > 1).then(take_packed_ib_scratch);
    for (i, w) in raw_descs.iter().enumerate() {
        if let Some(next) = raw_descs.get(i + 4)
            && u64_w(next, 0) != 0
        {
            if next[4] > 0 {
                prefetch_t0(u64_w(next, 6));
            }
            if next[12] > 0 {
                prefetch_t0(u64_w(next, 14));
            }
        }
        let dest = u64_w(w, 0);
        if dest == 0 {
            continue;
        }
        let prior_idx = match seen_dests.as_ref() {
            Some(map) => map.get(&dest).copied(),
            None => jobs.iter().rposition(|j| j.dest == dest),
        };
        let posts = post_asks_from(w[12], u64_w(w, 14));
        let hdr_words = [w[2], w[3], w[4], w[5], w[6], w[7]];
        // Clean-room immutable BLAS cache (`W8C-4` #19): static bottom-level builds
        // (`kind != 0`, no `ALLOW_UPDATE`/`PERFORM_UPDATE`, no post-build queries, and
        // no prior same-dest or TLAS job in this batch) consult `rt::cache` so
        // identical static meshes re-bound at any `dest` alias straight into
        // `StructureMap` for immediate TLAS `INSTANCES` forwarding with 0 GPU work.
        let (built_key, pre_geom_len) = if built_caching
            && prior_idx.is_none()
            && !any_instances
            && posts.is_empty()
            && w[2] != 0
            && (w[3] & 0x21) == 0
        {
            match header_words(hdr_words) {
                Ok(h) => {
                    if let Some(gn) = read_all_geom_words_into(h.descs, h.count, &mut last_committed, &mut raw_geoms) {
                        key_xforms.clear();
                        let pib = built_packed_ib.get_or_insert_with(take_packed_ib_scratch);
                        let k = cache::key_from_header_with(
                            hdr_words,
                            &mut last_committed,
                            Some(&raw_geoms[..gn]),
                            &[],
                            Some(&mut key_xforms),
                            false,
                            |ib| match pib.inspect(ib) {
                                crate::bvh::PackedIndices::Bytes(len) => len,
                                _ => 0,
                            },
                        );
                        (k, Some(gn))
                    } else {
                        cache::note_unreadable();
                        (None, None)
                    }
                }
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        };
        if let Some(k) = &built_key
            && let Some(hit) = cache::look(k)
        {
            wait_async_record_top(WAIT_BUILT);
            reuse(dest, hit, None);
            drop_later_standing(&mut standing_infos, dest, i + 1);
            continue;
        }
        let mut standing = standing_infos.get_mut(i).and_then(Option::take);
        let (geom_src, pre_xf): (GeomSource<'_>, &[(u32, [u32; 12])]) = match pre_geom_len {
            Some(gn) => (GeomSource::PreRead(&raw_geoms[..gn]), &key_xforms[..]),
            None => (GeomSource::Unread(&mut raw_geoms), &[]),
        };
        if let Some(mut job) = job_from_header_into(
            dest,
            hdr_words,
            Some(&mut shadow_cache),
            &mut dir_pin,
            pin_on_miss,
            true,
            omm_bake,
            p78_prof,
            &mut last_committed,
            geom_src,
            pre_xf,
            built_packed_ib.as_mut(),
            &mut copies_buf,
        ) {
            job.posts = posts;
            size_job(ready, &mut job);
            let has_prior_same_dest = prior_idx.is_some();
            let prior_job = prior_idx.map(|idx| &jobs[idx]);
            let plan = job.reservation_with_prior(prior_job, || standing.as_ref().and_then(|st| st.ready_source));
            let need = plan.bytes;
            let update = !job.top && job.flags & 0x20 != 0;
            let keep_update = update && refit_lease_on;
            let mut probed_block: Option<Option<BlockRange>> = None;
            if keep_update && !has_prior_same_dest && built_key.is_none() {
                let (decision, probed) = refit_route(dest, &job, standing.as_ref(), plan.updating(), need);
                probed_block = probed;
                match decision {
                    Refit::Lease => {
                        job.leased = true;
                        let scratch = match title_scratch(
                            u64_w(w, 10),
                            sorted_scratches,
                            &mut last_scratch,
                            &mut shadow_cache,
                            &mut dir_pin,
                            pin_on_miss,
                            &mut copies_buf,
                        ) {
                            Some(s) => Some(s),
                            None => {
                                REFIT[R_LAYER_SCRATCH].fetch_add(1, Ordering::Relaxed);
                                None
                            }
                        };
                        job.scratch = scratch;
                        let idx = jobs.len();
                        jobs.push(job);
                        if let Some(map) = seen_dests.as_mut() {
                            map.insert(dest, idx);
                        }
                        continue;
                    }
                    Refit::Keep => continue,
                    Refit::Title => {}
                }
            }
            let reuse_kind = match standing.as_ref().and_then(|st| st.reusable.as_ref()) {
                Some((blk, old_size, sp)) => classify_standing_reuse(
                    has_prior_same_dest,
                    built_key.is_some(),
                    need,
                    Some(blk.range),
                    *old_size,
                    blk.sparse.is_some(),
                    sp.is_some(),
                ),
                None => StandingReuse::Probe,
            };
            let (block, span, placed_bytes) = if built_key.is_some() {
                // Static cacheable `built()` BLAS (`W8C-4` #19): build into a layer-owned
                // `SLABS` `Lease` (`job.block = None`) rather than the title's BVH arena so
                // `rt::cache` aliases remain 100% immune if the title frees/overwrites `dest`.
                (None, None, 0)
            } else if reuse_kind == StandingReuse::Exact
                && let Some((blk, old_size, sp)) = standing.as_mut().and_then(|st| st.reusable.take())
            {
                if plan.updating() {
                    opt::note_kept_hit();
                }
                if need > old_size {
                    fading_on_alloc(dest, need);
                }
                (Some(blk), sp, need)
            } else {
                let what = match (plan.updating(), job.flags & 0x20 != 0) {
                    (true, _) => "an update",
                    (_, true) => "an incompatible update, a full build",
                    _ => "a build",
                };
                let placed_res = if reuse_kind == StandingReuse::NeedsSparseSpan
                    && let Some((blk, _, _)) = standing.as_mut().and_then(|st| st.reusable.take())
                {
                    let res = placed_from_block(dest, Some(blk), need, what);
                    if res.is_some() {
                        fading_on_alloc(dest, need);
                    }
                    res
                } else {
                    match probed_block {
                        Some(block) => {
                            let res = placed_from_block(dest, block, need, what);
                            if res.is_some() {
                                fading_on_alloc(dest, need);
                            }
                            res
                        }
                        None => placed(dest, need, what),
                    }
                };
                let Some((blk, sp)) = placed_res else {
                    if keep_update {
                        REFIT[R_ENDED].fetch_add(1, Ordering::Relaxed);
                    }
                    if has_prior_same_dest || any_instances {
                        let idx = jobs.len();
                        jobs.push(Job::refusal(dest));
                        if let Some(map) = seen_dests.as_mut() {
                            map.insert(dest, idx);
                        }
                    } else {
                        wait_async_record_top(WAIT_BUILT);
                        clear_destination(dest);
                        drop_later_standing(&mut standing_infos, dest, i + 1);
                    }
                    continue;
                };
                (Some(blk), sp, need)
            };
            let scratch = match title_scratch(
                u64_w(w, 10),
                sorted_scratches,
                &mut last_scratch,
                &mut shadow_cache,
                &mut dir_pin,
                pin_on_miss,
                &mut copies_buf,
            ) {
                Some(s) => Some(s),
                None if keep_update => {
                    REFIT[R_LAYER_SCRATCH].fetch_add(1, Ordering::Relaxed);
                    None
                }
                None => {
                    if has_prior_same_dest || any_instances {
                        let idx = jobs.len();
                        jobs.push(Job::refusal(dest));
                        if let Some(map) = seen_dests.as_mut() {
                            map.insert(dest, idx);
                        }
                    } else {
                        wait_async_record_top(WAIT_BUILT);
                        clear_destination(dest);
                        drop_later_standing(&mut standing_infos, dest, i + 1);
                    }
                    continue;
                }
            };
            job.block = block;
            job.span = span;
            job.placed_bytes = placed_bytes;
            job.scratch = scratch;
            if job.instances.is_some() {
                any_instances = true;
            }
            if let Some(k) = built_key {
                built_keyed.push((dest, k, need));
            }
            let idx = jobs.len();
            jobs.push(job);
            if let Some(map) = seen_dests.as_mut() {
                map.insert(dest, idx);
            }
        } else if refit_lease_on && w[2] != 0 && (w[3] & 0x20) != 0 && prior_idx.is_none() {
            // `LARP_RT_REFIT_LEASE`: a BLAS update refused for its inputs leaves any
            // standing host structure untouched rather than deleting it for all future frames.
            let is_standing = standing.is_some();
            REFIT[if is_standing { R_KEPT } else { R_REFUSED_LEFT }].fetch_add(1, Ordering::Relaxed);
        } else if prior_idx.is_some() || any_instances {
            let idx = jobs.len();
            jobs.push(Job::refusal(dest));
            if let Some(map) = seen_dests.as_mut() {
                map.insert(dest, idx);
            }
        } else {
            wait_async_record_top(WAIT_BUILT);
            clear_destination(dest);
            drop_later_standing(&mut standing_infos, dest, i + 1);
        }
    }
    drop(dir_pin);
    if let Some(pib) = built_packed_ib {
        put_packed_ib_scratch(pib);
    }
    if built_caching {
        put_key_xforms_scratch(key_xforms);
    }
    put_geom_scratch(raw_geoms);
    if any_dest {
        put_standing_scratch(standing_infos);
    }
    if let Some(map) = seen_dests {
        put_seen_dests_scratch(map);
    }
    if n > STACK_DESCS {
        put_built_scratches_scratch(heap_scratches);
        put_built_descs_scratch(heap_buf);
    }
    if let Some(t0) = p78_t0 {
        P78_RT_PROF.built_prep_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.built_calls.fetch_add(1, Ordering::Relaxed);
    }
    record_inner(list, jobs, false, built_keyed, copies_buf);
}

/// The scratch the title gave the build: its address `at` in the
/// title's scratch buffer (`rt_BuildBvhBatch_dup` hands each build of a batch the next range
/// of it, on 256 bytes, of the size its prebuild returned, the host's), as the host address
/// of the buffer's copy, and the bytes to the next build's range in the same call
/// (`sorted_all`, the sorted deduplicated non-zero scratch addresses) or to the buffer's end.
#[allow(clippy::too_many_arguments)]
fn title_scratch(
    at: u64,
    sorted_all: &[u64],
    last_scratch: &mut usize,
    shadow_cache: &mut ShadowCache,
    dir_pin: &mut Option<crate::shadow::DirPin>,
    pin_on_miss: bool,
    copies_out: &mut CopyBatch,
) -> Option<(u64, u64)> {
    let refuse = |why: usize| {
        C[why].fetch_add(1, Ordering::Relaxed);
        None
    };
    if at == 0 {
        return refuse(C_SCRATCH_NONE);
    }
    let mark = copies_out.mark();
    let hit = if let Some(hit) = shadow_cache.find_hint(*last_scratch, at, 1) {
        hit
    } else {
        let Some((slot_idx, hit)) = shadow_cache.find_with_slot(at, 1, copies_out, dir_pin, pin_on_miss) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    "host ray tracing: a build's scratch is not in memory the card owns; refused"
                );
            });
            return refuse(C_SCRATCH_NOT_OWNED);
        };
        *last_scratch = slot_idx;
        hit
    };
    if !hit.owned {
        copies_out.truncate(mark, Some(shadow_cache));
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: a build's scratch is not in memory the card owns; refused"
            );
        });
        return refuse(C_SCRATCH_NOT_OWNED);
    }
    let left = hit.left;
    let range = if sorted_all.is_empty() {
        left
    } else {
        let next_idx = sorted_all.partition_point(|&s| s <= at);
        sorted_all.get(next_idx).map_or(left, |&next| (next - at).min(left))
    };
    let gpu = hit.gpu;
    // D3D12 wants a build's scratch on 256 bytes; the title's are (its cursor steps by 256 from
    // its buffer's start), so the host's are when the copy begins where the title's buffer does.
    if !gpu.is_multiple_of(256) {
        copies_out.truncate(mark, Some(shadow_cache));
        return refuse(C_SCRATCH_UNALIGNED);
    }
    copies_out.record(hit.held_idx, hit.only_held, at, range);
    Some((gpu, range))
}

/// The compacted-size asks from pre-read `(count, ptr)` of a build description
/// (`02-larpcity c68ecc2f` active-byte page-boundary guard).
fn post_asks_from(n: u32, at: u64) -> OneOrMany<u64> {
    const STRIDE: usize = 16;
    const ACTIVE: usize = 12;
    if n == 0 || at == 0 {
        return OneOrMany::Empty;
    }
    let count = n.min(16) as usize;
    let mut asks = OneOrMany::with_capacity(count);
    // Stop after the last entry's 12 active bytes so trailing 4-byte padding
    // never faults on an adjacent unmapped page.
    let mut buf = [0u8; 16 * STRIDE];
    let span = (count - 1) * STRIDE + ACTIVE;
    let ok = at.checked_add(span as u64).is_some() && crate::host::read_title_known(at as *const u8, &mut buf[..span]);
    for p in 0..count {
        let (dest, kind) = if ok {
            let off = p * STRIDE;
            let dest = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
            let kind = u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap());
            (dest, kind)
        } else {
            let Some(addr) = at.checked_add((p as u64) * STRIDE as u64) else { continue };
            let Some(w) = read::<[u32; 3]>(addr) else { continue };
            (u64::from(w[0]) | (u64::from(w[1]) << 32), w[2])
        };
        if dest == 0 {
            continue;
        }
        if kind == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE.0 as u32 {
            C[C_POST_ASKED].fetch_add(1, Ordering::Relaxed);
            asks.push(dest);
            continue;
        }
        C[C_POST_OTHER_TYPE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&kind) {
            said.push(kind);
            tracing::warn!(
                kind,
                dest = format_args!("{dest:#x}"),
                "host ray tracing: the title asks for post-build information of a type other \
                 than the compacted size; not answered"
            );
        }
    }
    asks
}

/// `W9C-5` (`41-allan 51dd661`): promote static rehydrated BLAS geometries whose
/// console dehydrated BVH leaves are 100% opaque to hardware `GEOMETRY_FLAG_OPAQUE`
/// (`LARP_RT_LEAF_OPAQUE`, default ON; `0`/`off`/`false`/`no` disables).
fn leaf_opaque_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_LEAF_OPAQUE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

static LEAF_OPAQUE_PROMOTED: AtomicU64 = AtomicU64::new(0);
static LEAF_OPAQUE_LOGGED: std::sync::Once = std::sync::Once::new();
const LEAF_OPAQUE_MAX_LEAVES: u32 = 1 << 22;

const LEAF_SEEN: u8 = 0x1;
const LEAF_NON_OPAQUE: u8 = 0x2;
const LEAF_SKIP: u8 = 0x4;

#[cfg(test)]
fn apply_leaf_opaque_flags(
    geometries: &mut [D3D12_RAYTRACING_GEOMETRY_DESC],
    seen: &[u32],
    non_opaque: &[bool],
) -> u64 {
    let mut promoted = 0u64;
    for (g, desc) in geometries.iter_mut().enumerate() {
        if (desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) == 0
            && seen.get(g).copied().unwrap_or(0) > 0
            && !non_opaque.get(g).copied().unwrap_or(true)
        {
            desc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(
                desc.Flags.0 | D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0,
            );
            promoted += 1;
        }
    }
    promoted
}

/// Scans `n` packed dehydrated leaf entries (`3 * n` 24-bit geometry indices followed by `n` flag
/// bytes). Returns `true` as soon as every promotable geometry (`states[g] & LEAF_SKIP == 0`) has
/// seen a non-opaque leaf (`*remaining == 0`), allowing the caller to skip remaining leaf chunks.
/// When `diag` is `Some`, accumulates batch-local bit `0..7` and out-of-range counters with zero atomics.
#[inline]
fn scan_leaf_chunk(
    bytes: &[u8],
    n: usize,
    states: &mut [u8],
    remaining: &mut usize,
    mut diag: Option<&mut omm::Tier0LeafDiag>,
) -> bool {
    let (idx_bytes, flag_bytes) = bytes[..4 * n].split_at(3 * n);
    for (gi_bytes, &flag) in idx_bytes.chunks_exact(3).zip(flag_bytes) {
        let gi = u32::from_le_bytes([gi_bytes[0], gi_bytes[1], gi_bytes[2], 0]) as usize;
        if let Some(d) = diag.as_deref_mut() {
            d.leaves_scanned += 1;
            let mut f = flag;
            while f != 0 {
                let bit = f.trailing_zeros() as usize;
                d.bit_hist[bit] += 1;
                f &= f - 1;
            }
        }
        match states.get_mut(gi) {
            Some(st) if *st & LEAF_SKIP == 0 => {
                if (flag & 1) == 0 {
                    if *st & LEAF_NON_OPAQUE == 0 {
                        *st |= LEAF_NON_OPAQUE;
                        *remaining -= 1;
                        if *remaining == 0 {
                            return true;
                        }
                    }
                } else {
                    *st |= LEAF_SEEN;
                }
            }
            Some(_) => {}
            None => {
                if let Some(d) = diag.as_deref_mut() {
                    d.oob_gi += 1;
                }
            }
        }
    }
    false
}

fn promote_opaque_from_leaves(job: &mut Job, source: u64, cpu: u64, i: u64, geom_vbs: &[u64]) {
    if !leaf_opaque_enabled() || !omm::tier0_enabled() || job.top || job.geometries.is_empty() || source == 0 {
        return;
    }
    const STACK_GEOMS: usize = 64;
    let num_geoms = job.geometries.len();
    let mut stack_states = [0u8; STACK_GEOMS];
    let mut heap_states: Vec<u8> = Vec::new();
    let states: &mut [u8] = if num_geoms <= STACK_GEOMS {
        &mut stack_states[..num_geoms]
    } else {
        heap_states.resize(num_geoms, 0);
        &mut heap_states[..num_geoms]
    };
    let mut remaining = 0usize;
    for (g, desc) in job.geometries.iter().enumerate() {
        if (desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) != 0 {
            states[g] = LEAF_SKIP;
        } else {
            remaining += 1;
        }
    }
    if remaining == 0 {
        return;
    }
    let is_dynamic = (job.flags & (0x1 | 0x20)) != 0;
    let taken = |at: u64, len: usize| crate::regions::touches_taken(at as usize, len);
    let header = if cpu != 0 { read::<u64>(cpu + 8 * i).unwrap_or(0) } else { source };
    if header == 0 || taken(header, 0x38) {
        return;
    }
    let Some(h) = read::<[u32; 14]>(header) else {
        return;
    };
    let (leaves, base) = (h[3], h[13]);
    if leaves == 0 || leaves > LEAF_OPAQUE_MAX_LEAVES {
        return;
    }
    thread_local! {
        static LEAF_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut leaf_diag = omm::Tier0LeafDiag::default();
    // `true` = leaf scan completed (or every promotable geometry already saw a non-opaque leaf);
    // `false` = unreadable/`taken` memory (fail closed: do NOT promote any geometry).
    let complete = LEAF_BUF.with_borrow_mut(|bytes| {
        for g in 0..leaves.div_ceil(2048) {
            let n = (leaves - g * 2048).min(2048) as usize;
            let at = source.wrapping_add(u64::from(base)).wrapping_add(u64::from(g) * 0x20000);
            if taken(at, 4 * n) {
                return false;
            }
            let need = 4 * n;
            if bytes.len() < need {
                bytes.resize(need, 0);
            }
            if !crate::host::read_title_known(at as *const u8, &mut bytes[..need]) {
                return false;
            }
            if scan_leaf_chunk(&bytes[..need], n, states, &mut remaining, Some(&mut leaf_diag)) {
                return true;
            }
        }
        true
    });
    if !complete {
        return;
    }
    let mut promoted = 0u64;
    for (g, desc) in job.geometries.iter_mut().enumerate() {
        if (states[g] & LEAF_SKIP) != 0 {
            continue;
        }
        let title_vb = geom_vbs.get(g).copied().unwrap_or(0);
        let leaves_all_opaque = if (states[g] & LEAF_NON_OPAQUE) != 0 {
            Some(false)
        } else if states[g] == LEAF_SEEN {
            Some(true)
        } else {
            None
        };
        let meta = omm::GeomOpacityMeta {
            guest_geom_flags: desc.Flags.0 as u32,
            is_opaque: false,
            no_duplicate_anyhit: (desc.Flags.0
                & windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0)
                != 0,
            is_dynamic_or_updatable: is_dynamic,
            leaves_all_opaque,
        };
        let existing = omm::hit_record_flags_for(job.dest, g as u32, title_vb);
        let derived = omm::derive_hit_record_flags_for_geom(existing, meta);
        let hit_flags = if derived != existing {
            omm::sync_hit_record_flags(job.dest, g as u32, title_vb, derived)
        } else {
            omm::note_hit_record_synced();
            existing
        };
        let tier0_flags = omm::derive_tier0_flags_for_geom(hit_flags, meta);
        // Leave non-opaque leaf & `NO_DUPLICATE_ANYHIT` geometries unguarded in `HitRecordFlags`
        // so Ada+ 4-state OMM can still bake real cutout foliage, while Tier-0 strictly keeps them non-opaque.
        let indices: &[i32] = if (states[g] & LEAF_NON_OPAQUE) != 0 {
            if (states[g] & LEAF_SEEN) != 0 {
                leaf_diag.mixed_geoms += 1;
                &[omm::special::FULLY_OPAQUE, omm::special::FULLY_UNKNOWN_TRANSPARENT]
            } else {
                leaf_diag.all_non_opaque_geoms += 1;
                &[omm::special::FULLY_UNKNOWN_TRANSPARENT]
            }
        } else if states[g] == LEAF_SEEN {
            leaf_diag.all_opaque_geoms += 1;
            &[omm::special::FULLY_OPAQUE]
        } else {
            leaf_diag.zero_geoms += 1;
            &[]
        };
        let stats = omm::tier0::stats_from_special_indices(indices, tier0_flags);
        if omm::tier0::apply_promotion(desc, stats, tier0_flags, true).0
            == omm::tier0::Tier0Outcome::PromoteFlagOpaque
        {
            promoted += 1;
        }
    }
    job.tier0_synced = true;
    omm::record_tier0_leaf_diag(leaf_diag);
    if promoted > 0 {
        let total = LEAF_OPAQUE_PROMOTED.fetch_add(promoted, Ordering::Relaxed) + promoted;
        let (tier0_promoted, tier0_hit_records_synced, tier0_non_opaque_kept) =
            omm::tier0_stage0_counts();
        let (tier0_checked, _, _, tier0_guard_blocked) = omm::tier0_counts();
        LEAF_OPAQUE_LOGGED.call_once(|| {
            tracing::info!(
                promoted = total,
                tier0_checked,
                tier0_promoted,
                tier0_geom_promoted = tier0_promoted,
                tier0_hit_records_synced,
                tier0_non_opaque_kept,
                tier0_guard_blocked,
                "host ray tracing: Tier-0 OMM FLAG_OPAQUE leaf promotion active (LARP_OMM_TIER0_OPAQUE=0 / LARP_RT_LEAF_OPAQUE=0 disables)"
            );
        });
    }
}

/// Syncs real build-time `grcRtHitRecord` / geometry opacity metadata into
/// `omm::sync_hit_record_flags`, feeds per-geometry opacity provenance into
/// `omm::tier0::stats_from_special_indices`, and writes promoted
/// `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` directly back onto `geometries[g].Flags`
/// for non-top BLAS builds (`NS3-0.11` / `FN2-GFX.5`). Runs whenever
/// `omm::tier0_enabled() || omm_enabled` so DXR 1.1+ hosts (Ampere RTX 3080 Ti,
/// Ada, Blackwell, RDNA 2-4) sync live flags with zero `draw.rs` overhead.
///
/// Safety: NEVER promotes a geometry when `geom_special_indices` is missing/empty,
/// contains any non-`FULLY_OPAQUE` entry, has `NO_DUPLICATE_ANYHIT_INVOCATION`,
/// belongs to a dynamic/updatable BLAS (`0x1 | 0x20`), or carries a Class-3 /
/// projected shadow-card parity guard.
///
/// Returns `(hit_records_synced, geoms_promoted)`.
fn sync_job_hit_records_and_tier0(
    dest: u64,
    job_flags: u32,
    geometries: &mut [D3D12_RAYTRACING_GEOMETRY_DESC],
    omm_geoms: &[(usize, u64, bool, u32)],
    geom_special_indices: Option<&[&[i32]]>,
    already_tier0_synced: bool,
    tier0_enabled: bool,
) -> (u64, u64) {
    let is_dynamic = (job_flags & (0x1 | 0x20)) != 0;
    let mut synced = 0u64;
    let mut promoted = 0u64;
    let mut omm_cursor = 0usize;
    for (g, desc) in geometries.iter_mut().enumerate() {
        while omm_cursor < omm_geoms.len() && omm_geoms[omm_cursor].0 < g {
            omm_cursor += 1;
        }
        let title_vb = omm_geoms
            .get(omm_cursor)
            .filter(|e| e.0 == g)
            .map_or(0u64, |e| e.1);
        let is_opaque = (desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) != 0;
        let no_dup = (desc.Flags.0
            & windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0)
            != 0;
        let indices: &[i32] = geom_special_indices
            .and_then(|s| s.get(g).copied())
            .unwrap_or(&[]);
        let leaves_all_opaque = if indices.is_empty() {
            None
        } else if indices.iter().all(|&idx| idx == omm::special::FULLY_OPAQUE) {
            Some(true)
        } else {
            Some(false)
        };
        let meta = omm::GeomOpacityMeta {
            guest_geom_flags: desc.Flags.0 as u32,
            is_opaque,
            no_duplicate_anyhit: no_dup,
            is_dynamic_or_updatable: is_dynamic,
            leaves_all_opaque,
        };
        let existing = omm::hit_record_flags_for(dest, g as u32, title_vb);
        let derived = omm::derive_hit_record_flags_for_geom(existing, meta);
        let hit_flags = if derived != existing {
            omm::sync_hit_record_flags(dest, g as u32, title_vb, derived)
        } else {
            omm::note_hit_record_synced();
            existing
        };
        synced += 1;
        if tier0_enabled && !already_tier0_synced && !is_opaque {
            let tier0_flags = omm::derive_tier0_flags_for_geom(hit_flags, meta);
            let stats = omm::tier0::stats_from_special_indices(indices, tier0_flags);
            if omm::tier0::apply_promotion(desc, stats, tier0_flags, true).0
                == omm::tier0::Tier0Outcome::PromoteFlagOpaque
            {
                promoted += 1;
            }
        }
    }
    (synced, promoted)
}

#[derive(Clone, Copy)]
struct RehydEntry {
    i: u64,
    dest: u64,
    hdr: [u32; 6],
    source: u64,
}

struct RehydMeta {
    fp: Option<(u64, std::ops::Range<usize>)>,
    geoms: Option<std::ops::Range<usize>>,
    xforms: std::ops::Range<usize>,
    skip: bool,
}

/// In place of the DLL's `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: full builds from the descriptions' inputs. Diagnostics builds also count the opaque
/// bits of the dehydrated leaves against the geometries' flags ([`leaf_flags`]).
pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8, cpu: *const u64) {
    let Some(ready) = ready() else { return };
    let _zone = larp_tracy::zone!("rt::rehydrated");
    let p78_t0 = p78_prof_enabled().then(std::time::Instant::now);
    C[C_CALL_REHYDRATES].fetch_add(1, Ordering::Relaxed);
    let mut last_committed = (0u64, 0u64);
    let safe_count = committed_array_cap_cached(descs as u64, count, 48, &mut last_committed);
    if safe_count == 0 {
        if let Some(t0) = p78_t0 {
            P78_RT_PROF.rehyd_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            P78_RT_PROF.rehyd_calls.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    // Batch-read all `safe_count * 48` bytes of `RehydrateDesc` once (stack for `<= 8`,
    // monotonic TLS scratch above `8`).
    const STACK_REHYD: usize = 8;
    let mut stack_buf = [[0u32; 12]; STACK_REHYD];
    let mut heap_buf: Vec<[u32; 12]> = if safe_count > STACK_REHYD { take_rehyd_descs_scratch() } else { Vec::new() };
    let mut dests = take_rehyd_entries_scratch();
    {
        let raw_descs: &[[u32; 12]] = {
            let slice = if safe_count <= STACK_REHYD {
                &mut stack_buf[..safe_count]
            } else {
                if heap_buf.len() < safe_count {
                    heap_buf.resize(safe_count, [0u32; 12]);
                }
                &mut heap_buf[..safe_count]
            };
            // SAFETY: plain `[u32; 12]` slice of `safe_count * 48` bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), safe_count * 48) };
            if descs.is_null() || !crate::host::read_title_known(descs, bytes) {
                for (i, slot) in slice.iter_mut().enumerate() {
                    let d = descs as u64 + (i as u64) * 48;
                    *slot = read::<[u32; 12]>(d).unwrap_or([0u32; 12]);
                }
            }
            slice
        };
        let u64_w = |w: &[u32; 12], idx: usize| u64::from(w[idx]) | (u64::from(w[idx + 1]) << 32);
        dests.reserve(raw_descs.len());
        for (i, w) in raw_descs.iter().enumerate() {
            let dest = u64_w(w, 0);
            if dest != 0 {
                dests.push(RehydEntry {
                    i: i as u64,
                    dest,
                    hdr: [w[2], w[3], w[4], w[5], w[6], w[7]],
                    source: u64_w(w, 8),
                });
            }
        }
    }
    if safe_count > STACK_REHYD {
        put_rehyd_descs_scratch(heap_buf);
    }
    if dests.is_empty() {
        put_rehyd_entries_scratch(dests);
        if let Some(t0) = p78_t0 {
            P78_RT_PROF.rehyd_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            P78_RT_PROF.rehyd_calls.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    wait_if_any_inflight_dest_matching(dests.iter().map(|e| e.dest), false, WAIT_REHYD);
    let caching = cache::mode() != cache::OFF;
    let dedup_on = rehydrate_dedup_enabled();
    // Pre-capture fingerprints into flat TLS buffers (zero per-item `Box` allocs for skipped
    // duplicates) and save raw 56-byte geometry words + packed-IB inspections so
    // `job_from_header_into` skips re-reading title memory and re-parsing packed IBs.
    let mut meta = take_rehyd_meta_scratch();
    let mut rehyd_ranges = take_rehyd_ranges_scratch();
    let mut rehyd_geoms = take_rehyd_geoms_scratch();
    let mut rehyd_xforms = take_rehyd_xforms_scratch();
    let mut packed_ib = take_packed_ib_scratch();
    meta.reserve(dests.len());
    if dedup_on {
        for e in &dests {
            let cap = RehydrateFingerprint::capture_from_header_into(
                e.hdr,
                &mut last_committed,
                &mut rehyd_geoms,
                &mut rehyd_xforms,
                &mut rehyd_ranges,
                &mut packed_ib,
            );
            meta.push(RehydMeta { fp: cap.fp, geoms: cap.geoms, xforms: cap.xforms, skip: false });
        }
    } else {
        for _ in 0..dests.len() {
            meta.push(RehydMeta { fp: None, geoms: None, xforms: 0..0, skip: false });
        }
    }
    let mut over = 0usize;
    let mut dedup_skips = 0u64;
    if let Some(m) = map_read().as_ref() {
        for (idx, e) in dests.iter().enumerate() {
            if let Some(s) = m.get(&e.dest) {
                over += 1;
                if let Some((hh, ref r_range)) = meta[idx].fp
                    && !s.top
                    && !s.updatable
                    && s.rehydrate_fp
                        .as_ref()
                        .is_some_and(|prev| prev.matches_unchanged_parts(hh, &rehyd_ranges[r_range.clone()]))
                {
                    meta[idx].skip = true;
                    dedup_skips += 1;
                }
            }
        }
    }
    C[C_REHYDRATE_OVER].fetch_add(over as u64, Ordering::Relaxed);
    if dedup_skips != 0 {
        C[C_REHYDRATE_DEDUP_SKIP].fetch_add(dedup_skips, Ordering::Relaxed);
    }
    let remaining_est = dests.len() - dedup_skips as usize;
    let mut jobs = Vec::with_capacity(remaining_est);
    let mut shadow_cache = ShadowCache::default();
    let mut dir_pin: Option<crate::shadow::DirPin> = None;
    let pin_on_miss = remaining_est > 1;
    let mut keyed: Vec<(u64, cache::Keyed, u64)> = Vec::new();
    let compact_rehydrates = slim::compact_active() || rt_slim_opt_in();
    let omm_bake = omm::is_capture_active();
    let p78_prof = p78_t0.is_some();
    let mut copies_buf = take_copies_buf();
    let mut raw_geoms = take_geom_scratch();
    let mut key_xforms = if caching { take_key_xforms_scratch() } else { Vec::new() };
    for (idx, m) in meta.drain(..).enumerate() {
        if let Some(next) = dests.get(idx + 4)
            && next.hdr[2] > 0
        {
            prefetch_t0(u64::from(next.hdr[4]) | (u64::from(next.hdr[5]) << 32));
        }
        let e = dests[idx];
        if m.skip {
            continue;
        }
        let fp_parts = m.fp;
        let known_unowned = fp_parts.is_some();
        let (key, scratch_geom_len, use_key_xforms) = if caching {
            let pre_xf = &rehyd_xforms[m.xforms.clone()];
            if let Some(ref gr) = m.geoms {
                let out_xf = if known_unowned {
                    None
                } else {
                    key_xforms.clear();
                    Some(&mut key_xforms)
                };
                let k = cache::key_from_header_with(
                    e.hdr,
                    &mut last_committed,
                    Some(&rehyd_geoms[gr.clone()]),
                    pre_xf,
                    out_xf,
                    known_unowned,
                    |ib| match packed_ib.inspect(ib) {
                        crate::bvh::PackedIndices::Bytes(len) => len,
                        _ => 0,
                    },
                );
                (k, None, !known_unowned)
            } else {
                match header_words(e.hdr) {
                    Ok(h) if !h.top && (h.flags & 0x1 == 0) => {
                        if let Some(gn) =
                            read_all_geom_words_into(h.descs, h.count, &mut last_committed, &mut raw_geoms)
                        {
                            key_xforms.clear();
                            let k = cache::key_from_header_with(
                                e.hdr,
                                &mut last_committed,
                                Some(&raw_geoms[..gn]),
                                &[],
                                Some(&mut key_xforms),
                                false,
                                |ib| match packed_ib.inspect(ib) {
                                    crate::bvh::PackedIndices::Bytes(len) => len,
                                    _ => 0,
                                },
                            );
                            (k, Some(gn), true)
                        } else {
                            cache::note_unreadable();
                            (None, None, false)
                        }
                    }
                    Ok(_) => (
                        cache::key_from_header_with(e.hdr, &mut last_committed, None, &[], None, false, |_| 0),
                        None,
                        false,
                    ),
                    Err(_) => (None, None, false),
                }
            }
        } else {
            (None, None, false)
        };
        let build_fp = |parts: Option<(u64, std::ops::Range<usize>)>| {
            parts.map(|(header_hash, r_range)| RehydrateFingerprint {
                header_hash,
                ranges: rehyd_ranges[r_range].into(),
            })
        };
        if let Some(k) = &key
            && let Some(hit) = cache::look(k)
        {
            wait_async_record_top(WAIT_REHYD);
            reuse(e.dest, hit, build_fp(fp_parts));
            continue;
        }
        let geom_src = if let Some(ref gr) = m.geoms {
            GeomSource::PreRead(&rehyd_geoms[gr.clone()])
        } else if let Some(gn) = scratch_geom_len {
            GeomSource::PreRead(&raw_geoms[..gn])
        } else {
            GeomSource::Unread(&mut raw_geoms)
        };
        let pre_xf: &[(u32, [u32; 12])] = if use_key_xforms {
            &key_xforms[..]
        } else {
            &rehyd_xforms[m.xforms]
        };
        if let Some(mut job) = job_from_header_into(
            e.dest,
            e.hdr,
            Some(&mut shadow_cache),
            &mut dir_pin,
            pin_on_miss,
            false,
            omm_bake,
            p78_prof,
            &mut last_committed,
            geom_src,
            pre_xf,
            Some(&mut packed_ib),
            &mut copies_buf,
        ) {
            job.flags &= !0x20;
            let mut added_compact = false;
            if !job.top && job.flags & 0x1 == 0 {
                let vb_slice: &[[u32; 14]] = if let Some(ref gr) = m.geoms {
                    &rehyd_geoms[gr.clone()]
                } else if let Some(gn) = scratch_geom_len {
                    &raw_geoms[..gn]
                } else {
                    &[]
                };
                let mut stack_vbs = [0u64; 64];
                let mut heap_vbs: Vec<u64> = Vec::new();
                let vbs: &[u64] = if vb_slice.len() <= stack_vbs.len() {
                    for (idx, gw) in vb_slice.iter().enumerate() {
                        stack_vbs[idx] = u64::from(gw[10]) | (u64::from(gw[11]) << 32);
                    }
                    &stack_vbs[..vb_slice.len()]
                } else {
                    heap_vbs.extend(vb_slice.iter().map(|gw| u64::from(gw[10]) | (u64::from(gw[11]) << 32)));
                    &heap_vbs
                };
                promote_opaque_from_leaves(&mut job, e.source, cpu as u64, e.i, vbs);
                if (job.flags & ALLOW_COMPACTION == 0)
                    && slim::compact_at_build(compact_rehydrates, job.top, job.flags)
                {
                    job.flags |= ALLOW_COMPACTION;
                    added_compact = true;
                }
            }
            if omm_bake
                && !job.top
                && job
                    .omm_geoms
                    .iter()
                    .any(|&(g, vb, ..)| vb != 0 && omm_eligible_geometry(job.geometries[g].Flags))
            {
                job.rehydrate_hdr = Some(Box::new((e.hdr, e.source)));
            }
            job.rehydrate_fp = build_fp(fp_parts).map(Box::new);
            size_job(ready, &mut job);
            // Tiny BLASes below `REHYDRATE_COMPACT_MIN_BYTES` skip `STAGING_SLABS` in
            // `needs_rehydrate_staging`; strip our synthetic `ALLOW_COMPACTION` flag so
            // `takes_size` does not emit an unread 8-byte `PostBuild` qword for them.
            if added_compact && job.info.ResultDataMaxSizeInBytes < slim::REHYDRATE_COMPACT_MIN_BYTES {
                job.flags &= !ALLOW_COMPACTION;
                size_job(ready, &mut job);
            }
            let result_bytes = job.info.ResultDataMaxSizeInBytes;
            #[cfg(feature = "diagnostics")]
            leaf_flags(&job, descs as u64 + e.i * 48, cpu as u64, e.i);
            if let Some(k) = key {
                keyed.push((e.dest, k, result_bytes));
            }
            jobs.push(job);
        } else {
            refuse_build(&mut jobs, e.dest, |d| {
                wait_async_record_top(WAIT_REHYD);
                clear_destination(d);
            });
        }
    }
    drop(dir_pin);
    if caching {
        put_key_xforms_scratch(key_xforms);
    }
    put_geom_scratch(raw_geoms);
    put_packed_ib_scratch(packed_ib);
    put_rehyd_xforms_scratch(rehyd_xforms);
    put_rehyd_geoms_scratch(rehyd_geoms);
    put_rehyd_ranges_scratch(rehyd_ranges);
    put_rehyd_meta_scratch(meta);
    put_rehyd_entries_scratch(dests);
    record_inner(list, jobs, true, keyed, copies_buf);
    if let Some(t0) = p78_t0 {
        P78_RT_PROF.rehyd_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.rehyd_calls.fetch_add(1, Ordering::Relaxed);
    }
}

/// Maps a cached immutable BLAS (rehydrated slab lease or placed built block)
/// at `dest` without recording any GPU build work, forwarding `dest -> hit.gpu`
/// straight into `StructureMap` for immediate TLAS `INSTANCES` resolution.
fn reuse(dest: u64, hit: cache::Hit, rehydrate_fp: Option<RehydrateFingerprint>) {
    let cache::Hit { lease, range, compacted, compactable, omm_bundle } = hit;
    let (omm_arrays, omms) = match omm_bundle {
        Some(b) => (b.omm_arrays, b.omms),
        None => (Vec::new(), None),
    };
    let (resource, gpu, size) = (lease.resource.clone(), lease.gpu, lease.len);
    let old = {
        let mut m = map();
        let m = m.get_or_insert_with(StructureMap::new);
        put(
            m,
            dest,
            Structure {
                resource,
                gpu,
                size,
                lease: Some(lease),
                span: None,
                block_range: 0,
                sparse_loc: None,
                top: false,
                updatable: false,
                build_flags: 0,
                geom_sig: 0,
                holds: None,
                range: range.map(RangeOwner::new),
                ranges: None,
                compactable,
                compacted,
                updated: None,
                decoded: None,
                rehydrate_fp,
                ready_fence: None,
                abandoned: Arc::new(AtomicBool::new(false)),
                refit_lease: false,
                omm_arrays,
                omms,
                recorded: Recorded::submitted_now(),
                build_gen: NEXT_BUILD_GEN.fetch_add(1, Ordering::Relaxed),
            },
        )
    };
    retire_structure(old);
    #[cfg(feature = "diagnostics")]
    with(&MADE, |m| m.insert(dest, Made { how: "cached BLAS".to_owned(), geometries: Vec::new() }));
}

/// In place of the DLL's `CopyRaytracingAccelerationStructure(list, dest, source, mode)`: a
/// copy in the compacting mode (D3D12's, 1) of a source built with `ALLOW_COMPACTION` whose
/// compacted size the card has written compacts the host structure to that size; any other
/// copy is a clone, counted by why. The copy is made at its destination, in its block, when
/// its size fits the range the title gave it ([`placed`]).
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    let Some(ready) = ready() else { return };
    let p78_t0 = p78_prof_enabled().then(std::time::Instant::now);
    wait_if_any_inflight_dest_matching([dest, source], false, WAIT_COPY);
    const COMPACT: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    C[C_CALL_COPIES].fetch_add(1, Ordering::Relaxed);
    if mode != COMPACT && mode != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE.0 as u32 {
        C[C_COPY_OTHER_MODE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&mode) {
            said.push(mode);
            tracing::warn!(
                mode,
                "host ray tracing: a structure copy of a mode other than clone and compact; made as a clone"
            );
        }
    }
    // The compacted size when this copy compacts, read once (the card writes it), and the
    // bytes the copy needs: never block on `buildq::wait_pending` while holding `MAP.read()`.
    enum CompactQuery {
        Ready(Option<u64>, u64, bool),
        Wait([Option<(Arc<PostBuild>, u32)>; 2], u64, bool),
    }
    let query = map_read().as_ref().and_then(|m| m.get(&source)).map(|from| {
        if mode != COMPACT {
            return CompactQuery::Ready(None, from.size, from.top);
        }
        if !from.compactable {
            C[C_COMPACT_UNFLAGGED].fetch_add(1, Ordering::Relaxed);
            return CompactQuery::Ready(None, from.size, from.top);
        }
        match from.compacted_size_nowait() {
            Ok(n) => CompactQuery::Ready(n, from.size, from.top),
            Err(slots) => CompactQuery::Wait(slots, from.size, from.top),
        }
    });
    let sized = query.map(|q| match q {
        CompactQuery::Ready(compact, orig_size, is_top) => {
            if mode == COMPACT && compact.is_none() {
                C[C_COMPACT_UNREAD].fetch_add(1, Ordering::Relaxed);
            }
            (compact, compact.unwrap_or(orig_size), is_top)
        }
        CompactQuery::Wait(slots, orig_size, is_top) => {
            let compact = Structure::resolve_compacted_size(orig_size, &slots);
            if compact.is_none() {
                C[C_COMPACT_UNREAD].fetch_add(1, Ordering::Relaxed);
            }
            (compact, compact.unwrap_or(orig_size), is_top)
        }
    });
    let Some((compact, size, is_top)) = sized else {
        C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
        wait_async_record_top(WAIT_COPY);
        let old = map().as_mut().and_then(|m| gone(m, dest));
        retire_structure(old);
        return;
    };
    // At the destination, in its block, when it fits the range the title gave it.
    let Some((placement, span)) = placed(dest, size, if compact.is_some() { "a compaction copy" } else { "a copy" }) else {
        wait_async_record_top(WAIT_COPY);
        clear_destination(dest);
        return;
    };
    let mut block_span = Some((placement, span));
    if buildq::mode() == buildq::COMPUTE && buildq::copy_compute_enabled() && !is_top {
        if rt_async_record_enabled() && rt_async_copy_enabled() {
            let moved = crate::list::rt_boundary(list as crate::object::This, |t, next_host| {
                let Some(p) = buildq::pending_at(next_host) else { return false };
                let Some((placement, span)) = block_span.take() else { return false };
                t.note_rt_write();
                enqueue_async_copy(ready, p, dest, source, compact, size, placement, span);
                true
            });
            if moved == Some(true) {
                if let Some(t0) = p78_t0 {
                    P78_RT_PROF.copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    P78_RT_PROF.copy_calls.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
        } else {
            wait_async_record_all_from(WAIT_COPY);
            let moved = crate::list::rt_boundary(list as crate::object::This, |t, next_host| {
                let Some(p) = buildq::pending_at(next_host) else { return false };
                buildq::with_list(&p, |c| {
                    let Some((placement, span)) = block_span.take() else { return false };
                    record_copy(ready, c, Some(t), dest, source, compact, size, placement, span, Some(&p));
                    true
                })
                .unwrap_or(false)
            });
            if moved == Some(true) {
                if let Some(t0) = p78_t0 {
                    P78_RT_PROF.copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    P78_RT_PROF.copy_calls.fetch_add(1, Ordering::Relaxed);
                }
                return;
            }
        }
    }
    let Some((placement, span)) = block_span.take() else { return };
    wait_async_record_all_from(WAIT_COPY);
    buildq::reader(list);
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        if record_copy(ready, l, Some(l), dest, source, compact, size, placement, span, None) {
            state.host_compute_lost();
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(t0) = p78_t0 {
        P78_RT_PROF.copy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.copy_calls.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records `CopyRaytracingAccelerationStructure` (plus optional positions copy) on `l`
/// (`compute_pending`: `Some` when recording onto `buildq`'s dedicated compute list).
/// Returns whether the host compute positions copy shader was bound/dispatched.
#[allow(clippy::too_many_arguments)]
fn record_copy(
    ready: &Ready,
    l: &HostList,
    defer_list: Option<&HostList>,
    dest: u64,
    source: u64,
    compact: Option<u64>,
    size: u64,
    placement: BlockRange,
    span: Option<Arc<Span>>,
    compute_pending: Option<&Arc<buildq::Pending>>,
) -> bool {
    let compute = compute_pending.is_some();
    // Declared before `map_guard` so any `Lease::drop` runs strictly outside `MAP.write()`.
    let mut staging: Option<Lease> = None;
    let mut use_staging;
    let mut staging_attempts = 0u8;
    let mut map_guard = map();
    loop {
        use_staging = false;
        let m = map_guard.get_or_insert_with(StructureMap::new);
        let Some(from) = m.get(&source) else {
            C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
            let old = gone(m, dest);
            drop(map_guard);
            retire_structure(old);
            return false;
        };
        // Recheck under `MAP` that the source is still compactable and its
        // compacted size did not grow since the unlocked read (`fc2425f`).
        let recheck_size = if compact.is_some() {
            from.compacted_size_nowait().ok().flatten()
        } else {
            None
        };
        if compaction_recheck_refuse(compact, from.compactable, recheck_size) {
            C_COMPACT_CHANGED.fetch_add(1, Ordering::Relaxed);
            let old = gone(m, dest);
            drop(map_guard);
            retire_structure(old);
            return false;
        }
        if !disjoint_copy(from.gpu, from.size, dest, size) {
            if from.size == 0
                || size == 0
                || from.gpu.checked_add(from.size).is_none()
                || dest.checked_add(size).is_none()
            {
                C_COPY_OVERLAP.fetch_add(1, Ordering::Relaxed);
                let old = gone(m, dest);
                drop(map_guard);
                retire_structure(old);
                return false;
            }
            if copy_disjoint() {
                let need = from.size.max(size);
                let (fg, fs) = (from.gpu, from.size);
                let fits = staging.as_ref().is_some_and(|s| {
                    s.len >= need && disjoint_copy(s.gpu, s.len, fg, fs) && disjoint_copy(s.gpu, s.len, dest, size)
                });
                if !fits {
                    drop(map_guard);
                    staging = if staging_attempts < 2 {
                        staging_attempts += 1;
                        Lease::take_in(need, true)
                    } else {
                        None
                    };
                    if staging.is_none() {
                        C_COPY_OVERLAP.fetch_add(1, Ordering::Relaxed);
                        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                source = format_args!("{source:#x}"),
                                dest = format_args!("{dest:#x}"),
                                "host ray tracing: overlapping structure copy could not allocate staging lease; refused (first 8)"
                            );
                        }
                        let mut mg = map();
                        let old = mg.as_mut().and_then(|m| gone(m, dest));
                        drop(mg);
                        retire_structure(old);
                        return false;
                    }
                    map_guard = map();
                    continue;
                }
                use_staging = true;
            }
        }
        break;
    }
    let m = map_guard.get_or_insert_with(StructureMap::new);
    let from = m.get(&source).expect("verified source under MAP above");
    let (from_gpu, from_size, top, holds) = (from.gpu, from.size, from.top, from.holds.clone());
    let (build_flags, geom_sig) = (from.build_flags, from.geom_sig);
    let omm_arrays = from.omm_arrays.clone();
    let omms = from.omms.clone();
    // A compacted structure takes updates as its source did (D3D12 keeps in it what an
    // update needs while ALLOW_UPDATE is set, and an update's output needs its input's
    // bytes: the title updates it in place, in the range of the compacted size) and is not
    // compacted again; a clone keeps the source's flags and compacted size.
    let (updatable, compactable, compacted, updated) = match compact {
        Some(_) => (from.updatable, false, None, None),
        None => (from.updatable, from.compactable, from.compacted.clone(), from.updated.clone()),
    };
    if let Some(n) = compact {
        C[C_COMPACTED].fetch_add(1, Ordering::Relaxed);
        C[C_COMPACTED_FROM].fetch_add(from.size, Ordering::Relaxed);
        C[C_COMPACTED_TO].fetch_add(n, Ordering::Relaxed);
    }
    let (from_resource, from_span, from_lease) = (from.resource.clone(), from.span.clone(), from.lease.clone());
    let (from_range, ranges) = (from.range.as_ref().map(RangeOwner::arc), from.ranges.clone());
    let decoded = from.decoded.clone();
    let l4 = &l.list7;
    l.mark_gpu_work();
    let BlockRange { resource, range: block_range, sparse: sparse_loc } = placement;
    let gpu = dest;
    // For BLAS copies (`!top`), share the immutable triangle positions range COW
    // via `RangeOwner::share()` (`15-larpception`), eliminating both the pool allocation
    // and the positions-copy compute dispatch & UAV barrier. In-place BLAS updates
    // check `RangeOwner::is_exclusive()` before reusing a range.
    let shared_blas_range = if !top && crate::perf_flags::rt_copy_share_pos() {
        from.range.as_ref().map(RangeOwner::share)
    } else {
        None
    };
    let (range, copy_pass_range): (Option<RangeOwner>, Option<Arc<Range>>) = if let Some(shared) = shared_blas_range {
        (Some(shared), None)
    } else {
        let fits = |s: &Structure| {
            s.range
                .as_ref()
                .zip(from_range.as_ref())
                .is_some_and(|(d, f)| d.is_exclusive() && d.len >= f.len)
        };
        let copied_range = from_range.as_ref().and_then(|f| {
            let own = m
                .get(&dest)
                .filter(|s| s.top == top && fits(s))
                .and_then(|s| s.range.as_ref().map(RangeOwner::arc));
            own.or_else(|| allocate(f.len, f.triangles, f.array))
        });
        (copied_range.clone().map(RangeOwner::new), copied_range)
    };
    if top && from_range.is_some() && range.is_none() {
        // No room for the instance array: no host structure.
        gone(m, dest);
        return false;
    }
    let how = if compact.is_some() {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
    } else {
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
    };
    let copy_positions = from_range.is_some() && copy_pass_range.is_some();
    let use_rtpar_copy =
        !use_staging && !copy_positions && from_size > 0 && size > 0 && crate::barriers::rt_parallel();
    let (settled, rt_prep) = if use_rtpar_copy {
        let src_rng = (from_gpu, from_gpu.saturating_add(from_size));
        let dst_rng = (gpu, gpu.saturating_add(size));
        let prep = crate::barriers::rt_prepare_copy(l, src_rng, dst_rng, top);
        let settled = matches!(prep, crate::barriers::RtPrep::Level | crate::barriers::RtPrep::Ranges);
        (settled, Some((prep, dst_rng)))
    } else {
        (crate::barriers::rt_settle(l), None)
    };
    let skip_pre_barrier = settled
        || matches!(rt_prep, Some((crate::barriers::RtPrep::Overlap, _)));
    l.note_rt_write();
    if compute
        && let Some(dl) = defer_list
    {
        dl.note_rt_write();
    }
    crate::cardzones::own(l, "layer: ray-tracing structure copies");
    // SAFETY: an open list; both structures (and the process-lifetime positions pool)
    // live while the list holds them.
    unsafe {
        if !skip_pre_barrier {
            let mut buf_barriers = [RawBufferBarrier::ZERO; 3];
            let mut n = 0usize;
            buf_barriers[n] = RawBufferBarrier::new(
                &from_resource,
                [
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                ],
                [
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                ],
            );
            n += 1;
            if resource.as_raw() != from_resource.as_raw() {
                buf_barriers[n] = RawBufferBarrier::new(
                    &resource,
                    [
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                        D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    ],
                );
                n += 1;
            }
            if copy_positions {
                buf_barriers[n] = RawBufferBarrier::new(
                    &ready.copies._pool,
                    [D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING],
                    [
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    ],
                );
                n += 1;
            }
            rt_buffer_barriers(l, &buf_barriers[..n]);
        }
        if let Some(lease) = staging.as_ref().filter(|_| use_staging) {
            l4.CopyRaytracingAccelerationStructure(lease.gpu, from_gpu, how);
            let stage_barrier = RawBufferBarrier::new(
                &lease.resource,
                [
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                ],
                [
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
                ],
            );
            rt_buffer_barriers(l, &[stage_barrier]);
            l4.CopyRaytracingAccelerationStructure(
                gpu,
                lease.gpu,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
            );
            C_COPY_OVERLAPPED_STAGED.fetch_add(1, Ordering::Relaxed);
        } else {
            l4.CopyRaytracingAccelerationStructure(gpu, from_gpu, how);
        }
    }
    let mut compute_bound = false;
    if let (Some(f), Some(r)) = (&from_range, &copy_pass_range) {
        let copies = &ready.copies;
        copies.copy.bind(l);
        let quads = (f.len / 16) as u32;
        let groups = quads.div_ceil(64).clamp(1, MOST_GROUPS);
        // SAFETY: an open list; the pool lives as long as the process, both ranges while
        // the list holds them.
        l.mark_gpu_work();
        unsafe {
            let constants = [f.at as u32, r.at as u32, quads, groups * 64];
            l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list.SetComputeRootUnorderedAccessView(1, copies.gpu);
            l.list.Dispatch(groups, 1, 1);
        }
        l.hold(Box::new([f.clone(), r.clone()]));
        compute_bound = true;
        POS[X_COPIED].fetch_add(1, Ordering::Relaxed);
    }
    // Defer the post-copy RTAS barrier through `rtpar` when consecutive copies are
    // disjoint (no staging, no positions compute copy), turning N per-copy
    // `SYNC_ALL_SHADING` / `PSB` drains into one trailing barrier (`C6 i=3779`).
    if let Some((_, dst_rng)) = rt_prep {
        crate::barriers::rt_defer_copy(l, dst_rng, top);
    } else {
        // SAFETY: an open list; order copied AS (and positions pool if copied) for subsequent RT/shader readers.
        unsafe {
            let is_compute = l.alloc_kind() == crate::allocators::COMPUTE;
            let shading = rt_shading_sync(is_compute, true);
            let mut buf_barriers = [RawBufferBarrier::ZERO; 2];
            let mut n = 0usize;
            buf_barriers[n] = RawBufferBarrier::new(
                &resource,
                [
                    D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                    shading
                        | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                        | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
                ],
                [
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                ],
            );
            n += 1;
            if copy_positions {
                buf_barriers[n] = RawBufferBarrier::new(
                    &ready.copies._pool,
                    [D3D12_BARRIER_SYNC_COMPUTE_SHADING, shading | D3D12_BARRIER_SYNC_COPY],
                    [
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                            | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ],
                );
                n += 1;
            }
            rt_buffer_barriers(l, &buf_barriers[..n]);
        }
    }
    l.keep(&from_resource);
    l.keep(&resource);
    keep_span(l, &from_span);
    keep_span(l, &span);
    if let Some(lease) = from_lease {
        l.hold(Box::new(lease));
    }
    if use_staging
        && let Some(lease) = staging.take()
    {
        l.keep(&lease.resource);
        l.hold(Box::new(lease));
    }
    let (ready_fence, abandoned) = if let Some(p) = compute_pending {
        let (rf, ab) = buildq::handles(p);
        (Some(rf), ab)
    } else {
        (None, Arc::new(AtomicBool::new(false)))
    };
    let kept_overwritten = m
        .get(&dest)
        .and_then(|o| replaced_keep(o, top, &holds, &span, &omms));
    let copy_shown = top.then(|| (resource.clone(), span.clone(), holds.clone()));
    let old = put(
        m,
        dest,
        Structure {
            resource,
            gpu,
            size,
            lease: None,
            span,
            block_range,
            sparse_loc,
            top,
            updatable,
            build_flags,
            geom_sig,
            holds,
            range,
            ranges,
            compactable,
            compacted,
            updated,
            decoded,
            rehydrate_fp: None,
            ready_fence: ready_fence.clone(),
            abandoned: Arc::clone(&abandoned),
            refit_lease: false,
            omm_arrays,
            omms,
            recorded: Recorded::on(l, ready_fence),
            build_gen: NEXT_BUILD_GEN.fetch_add(1, Ordering::Relaxed),
        },
    );
    drop(map_guard);
    if let Some(keep) = kept_overwritten {
        l.hold(Box::new(keep));
    }
    retire_structure(old);
    if let Some((show_res, show_span, show_holds)) = copy_shown {
        shown_built(l, defer_list, compute_pending, dest, &show_res, gpu, &show_span, &show_holds);
    }
    if !top && (omm::device_ok() || omm::tier0_enabled()) {
        omm::move_blas_omms(source, dest);
        omm::move_blas_sources(source, dest);
    }
    if let Some(p) = compute_pending {
        buildq::note_writes(p, !top, false, copy_positions);
    } else {
        l.note_rt_builds(vec![abandoned]);
    }
    C[C_COPIES].fetch_add(1, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    if top {
        with(&TOPS, |m| {
            if let Some(d) = m.get(&source).cloned() {
                m.insert(dest, d);
            }
        });
    } else {
        with(&MADE, |m| {
            let geometries = m.get(&source).map(|f| f.geometries.clone()).unwrap_or_default();
            m.insert(dest, Made { how: format!("copied from {source:#x}"), geometries });
        });
    }
    compute_bound
}

#[inline(always)]
fn prefetch_t0(addr: u64) {
    #[cfg(target_arch = "x86_64")]
    if addr >= 0x10000 {
        // SAFETY: x86 `prefetcht0` is a non-faulting hint even on unmapped addresses.
        unsafe { core::arch::x86_64::_mm_prefetch(addr as *const i8, core::arch::x86_64::_MM_HINT_T0) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = addr;
}

const SHADOW_CACHE_LEN: usize = 16;

#[derive(Clone, Copy)]
struct ShadowCacheMeta {
    gpu_start: u64,
    buffer_gpu: u64,
    held_idx: u32,
    owned: bool,
    only_held: bool,
}

#[derive(Clone, Copy)]
struct ShadowHit {
    gpu: u64,
    buffer_gpu: u64,
    left: u64,
    held_idx: u32,
    owned: bool,
    only_held: bool,
}

#[inline(always)]
fn shadow_span_contains(start: u64, end: u64, at: u64, len: u64) -> bool {
    at >= start && at < end && end - at >= len
}

/// 16-entry zero-`Arc` SoA stack-local `Shadow` cache scoped to a single [`built`] /
/// [`rehydrated`] batch. Owning `Arc<Shadow>` handles live once per unique copy inside
/// the paired [`CopyBatch`], eliminating per-lookup `Arc` clones/drops and the 16-slot
/// `Drop` loop on batch exit.
///
/// Invariant: slots `0..self.len` are initialized in both `bounds` and `meta`, and
/// whenever `self.len > 0`, `self.last_hit < self.len`.
struct ShadowCache {
    bounds: [std::mem::MaybeUninit<(u64, u64)>; SHADOW_CACHE_LEN],
    meta: [std::mem::MaybeUninit<ShadowCacheMeta>; SHADOW_CACHE_LEN],
    len: usize,
    next: usize,
    last_hit: usize,
}

impl Default for ShadowCache {
    #[inline]
    fn default() -> Self {
        Self {
            bounds: [const { std::mem::MaybeUninit::uninit() }; SHADOW_CACHE_LEN],
            meta: [const { std::mem::MaybeUninit::uninit() }; SHADOW_CACHE_LEN],
            len: 0,
            next: 0,
            last_hit: 0,
        }
    }
}

impl ShadowCache {
    #[inline(always)]
    fn hit_at(&self, idx: usize, start: u64, end: u64, at: u64) -> ShadowHit {
        debug_assert!(idx < self.len);
        // SAFETY: `idx < self.len`, so `self.meta[idx]` is initialized.
        let m = unsafe { self.meta[idx].assume_init() };
        ShadowHit {
            gpu: m.gpu_start + (at - start),
            buffer_gpu: m.buffer_gpu,
            left: end - at,
            held_idx: m.held_idx,
            owned: m.owned,
            only_held: m.only_held,
        }
    }

    #[inline(always)]
    fn find_hint(&self, hint: usize, at: u64, len: u64) -> Option<ShadowHit> {
        if hint < self.len {
            // SAFETY: `hint < self.len`, so `self.bounds[hint]` is initialized.
            let (start, end) = unsafe { self.bounds[hint].assume_init() };
            if shadow_span_contains(start, end, at, len) {
                return Some(self.hit_at(hint, start, end, at));
            }
        }
        None
    }

    #[inline]
    fn find(
        &mut self,
        at: u64,
        len: u64,
        batch: &mut CopyBatch,
        dir_pin: &mut Option<crate::shadow::DirPin>,
        pin_on_miss: bool,
    ) -> Option<ShadowHit> {
        self.find_with_slot(at, len, batch, dir_pin, pin_on_miss).map(|(_, hit)| hit)
    }

    #[inline]
    fn find_with_slot(
        &mut self,
        at: u64,
        len: u64,
        batch: &mut CopyBatch,
        dir_pin: &mut Option<crate::shadow::DirPin>,
        pin_on_miss: bool,
    ) -> Option<(usize, ShadowHit)> {
        if self.len > 0 {
            let lh = self.last_hit;
            // SAFETY: `self.len > 0` implies `lh < self.len`.
            let (start, end) = unsafe { self.bounds[lh].assume_init() };
            if shadow_span_contains(start, end, at, len) {
                return Some((lh, self.hit_at(lh, start, end, at)));
            }
            for i in 0..self.len {
                if i == lh {
                    continue;
                }
                // SAFETY: `i < self.len`.
                let (start, end) = unsafe { self.bounds[i].assume_init() };
                if shadow_span_contains(start, end, at, len) {
                    self.last_hit = i;
                    return Some((i, self.hit_at(i, start, end, at)));
                }
            }
        }
        self.find_miss(at, len, batch, dir_pin, pin_on_miss)
    }

    #[cold]
    #[inline(never)]
    fn find_miss(
        &mut self,
        at: u64,
        len: u64,
        batch: &mut CopyBatch,
        dir_pin: &mut Option<crate::shadow::DirPin>,
        pin_on_miss: bool,
    ) -> Option<(usize, ShadowHit)> {
        if pin_on_miss && dir_pin.is_none() {
            *dir_pin = crate::shadow::dir_pin();
        }
        let found = crate::shadow::find(at, len)?;
        let (start, span_len) = found.span();
        let end = start.saturating_add(span_len);
        if !shadow_span_contains(start, end, at, len) {
            return None;
        }
        let gpu_start = found.gpu(start);
        let buffer_gpu = found.buffer_gpu();
        let owned = found.owned();
        let only_held = found.only_held();
        let held_idx = batch.intern(found);
        let mut slot = self.next;
        if self.len == SHADOW_CACHE_LEN && slot == self.last_hit {
            slot = (slot + 1) & (SHADOW_CACHE_LEN - 1);
        }
        self.bounds[slot].write((start, end));
        self.meta[slot].write(ShadowCacheMeta { gpu_start, buffer_gpu, held_idx, owned, only_held });
        if self.len < SHADOW_CACHE_LEN {
            self.len += 1;
        }
        self.next = (slot + 1) & (SHADOW_CACHE_LEN - 1);
        self.last_hit = slot;
        Some((slot, self.hit_at(slot, start, end, at)))
    }

    /// Clears any cached slot whose `held_idx` was truncated from the paired [`CopyBatch`].
    #[inline]
    fn invalidate_from(&mut self, min_held_idx: u32) {
        for i in 0..self.len {
            // SAFETY: `i < self.len`.
            if unsafe { self.meta[i].assume_init_ref() }.held_idx >= min_held_idx {
                self.bounds[i].write((0, 0));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct CopyMark {
    held: usize,
    only_held: usize,
    ranges: usize,
}

/// TLS-reusable batch of host shadow copies read by a single [`built`] / [`rehydrated`] call.
/// Deduplicates `Arc<Shadow>` ownership by raw pointer once on insert, and collapses repeat
/// [`crate::shadow::Shadow::only_held`] refreshes to one call per unique shadow in release
/// builds (diagnostics still records every range for `fed_read`/`regions::kept`/`rings::used`).
#[derive(Default)]
struct CopyBatch {
    held: Vec<Arc<crate::shadow::Shadow>>,
    only_held: Vec<(u32, u64, u64)>,
    ranges: Vec<(u32, u64, u64)>,
    only_held_seen: Vec<bool>,
    ptr_map: crate::host::FastMap<usize, u32>,
}

impl CopyBatch {
    #[inline]
    fn mark(&self) -> CopyMark {
        CopyMark {
            held: self.held.len(),
            only_held: self.only_held.len(),
            ranges: self.ranges.len(),
        }
    }

    #[inline]
    fn intern(&mut self, shadow: Arc<crate::shadow::Shadow>) -> u32 {
        let ptr = Arc::as_ptr(&shadow) as usize;
        if !self.ptr_map.is_empty() {
            if let Some(&idx) = self.ptr_map.get(&ptr) {
                return idx;
            }
            let idx = self.held.len() as u32;
            self.held.push(shadow);
            self.only_held_seen.push(false);
            self.ptr_map.insert(ptr, idx);
            return idx;
        }
        for (i, existing) in self.held.iter().enumerate() {
            if Arc::as_ptr(existing) as usize == ptr {
                return i as u32;
            }
        }
        let idx = self.held.len() as u32;
        self.held.push(shadow);
        self.only_held_seen.push(false);
        if self.held.len() > 16 {
            self.ptr_map.reserve(32);
            for (i, existing) in self.held.iter().enumerate() {
                self.ptr_map.insert(Arc::as_ptr(existing) as usize, i as u32);
            }
        }
        idx
    }

    #[inline]
    fn record(&mut self, held_idx: u32, only_held: bool, at: u64, len: u64) {
        if only_held && !cfg!(feature = "diagnostics") {
            let seen = &mut self.only_held_seen[held_idx as usize];
            if !*seen {
                *seen = true;
                self.only_held.push((held_idx, at, len));
            }
        } else {
            self.ranges.push((held_idx, at, len));
        }
    }

    #[inline]
    fn truncate(&mut self, mark: CopyMark, cache: Option<&mut ShadowCache>) {
        self.ranges.truncate(mark.ranges);
        if self.only_held.len() > mark.only_held {
            for &(idx, ..) in &self.only_held[mark.only_held..] {
                self.only_held_seen[idx as usize] = false;
            }
            self.only_held.truncate(mark.only_held);
        }
        if self.held.len() > mark.held {
            if !self.ptr_map.is_empty() {
                if mark.held <= 16 {
                    self.ptr_map.clear();
                } else {
                    for s in &self.held[mark.held..] {
                        self.ptr_map.remove(&(Arc::as_ptr(s) as usize));
                    }
                }
            }
            self.held.truncate(mark.held);
            self.only_held_seen.truncate(mark.held);
            if let Some(cache) = cache {
                cache.invalidate_from(mark.held as u32);
            }
        }
    }

    #[inline]
    fn refresh_all(&self, list: &HostList) {
        for &(idx, at, len) in &self.only_held {
            self.held[idx as usize].refresh(list, at, len, Ask::sized(Who::RtRange, len));
        }
        for &(idx, at, len) in &self.ranges {
            self.held[idx as usize].refresh(list, at, len, Ask::sized(Who::RtRange, len));
        }
    }

    #[inline]
    fn take_held(&mut self) -> Vec<Arc<crate::shadow::Shadow>> {
        self.only_held.clear();
        self.ranges.clear();
        self.only_held_seen.clear();
        self.ptr_map.clear();
        std::mem::take(&mut self.held)
    }

    #[inline]
    fn clear(&mut self) {
        self.held.clear();
        self.only_held.clear();
        self.ranges.clear();
        self.only_held_seen.clear();
        self.ptr_map.clear();
    }
}

fn find_shadow_uncached(at: u64, len: u64, batch: &mut CopyBatch) -> Option<ShadowHit> {
    let found = crate::shadow::find(at, len)?;
    let left = found.left(at);
    if left < len {
        return None;
    }
    let gpu = found.gpu(at);
    let buffer_gpu = found.buffer_gpu();
    let owned = found.owned();
    let only_held = found.only_held();
    let held_idx = batch.intern(found);
    Some(ShadowHit { gpu, buffer_gpu, left, held_idx, owned, only_held })
}

/// Per-batch cache for [`crate::bvh::inspect_packed_indices`] shared between
/// `RehydrateFingerprint::capture_from_header_into` and `job_from_header_into`.
#[derive(Default)]
struct PackedIbCache {
    small: Vec<(u64, crate::bvh::PackedIndices)>,
    map: crate::host::FastMap<u64, crate::bvh::PackedIndices>,
}

impl PackedIbCache {
    #[inline]
    fn inspect(&mut self, ib: u64) -> crate::bvh::PackedIndices {
        if !self.map.is_empty() {
            if let Some(&v) = self.map.get(&ib) {
                return v;
            }
            let v = crate::bvh::inspect_packed_indices(ib);
            self.map.insert(ib, v);
            return v;
        }
        for &(k, v) in &self.small {
            if k == ib {
                return v;
            }
        }
        let v = crate::bvh::inspect_packed_indices(ib);
        if self.small.len() < 8 {
            self.small.push((ib, v));
        } else {
            self.map.reserve(16);
            for (k, val) in self.small.drain(..) {
                self.map.insert(k, val);
            }
            self.map.insert(ib, v);
        }
        v
    }

    #[inline]
    fn clear(&mut self) {
        self.small.clear();
        self.map.clear();
    }
}

thread_local! {
    static GEOM_SCRATCH: std::cell::RefCell<Vec<[u32; 14]>> = const { std::cell::RefCell::new(Vec::new()) };
    static BUILT_DESCS_SCRATCH: std::cell::RefCell<Vec<[u32; 20]>> = const { std::cell::RefCell::new(Vec::new()) };
    static BUILT_SCRATCHES_SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    static STANDING_SCRATCH: std::cell::RefCell<Vec<Option<Standing>>> = const { std::cell::RefCell::new(Vec::new()) };
    static SEEN_DESTS_SCRATCH: std::cell::RefCell<crate::host::FastMap<u64, usize>> =
        std::cell::RefCell::new(crate::host::FastMap::default());
    static REHYD_DESCS_SCRATCH: std::cell::RefCell<Vec<[u32; 12]>> = const { std::cell::RefCell::new(Vec::new()) };
    static REHYD_ENTRIES_SCRATCH: std::cell::RefCell<Vec<RehydEntry>> = const { std::cell::RefCell::new(Vec::new()) };
    static REHYD_META_SCRATCH: std::cell::RefCell<Vec<RehydMeta>> = const { std::cell::RefCell::new(Vec::new()) };
    static REHYD_RANGES_SCRATCH: std::cell::RefCell<Vec<(u64, u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    static REHYD_GEOMS_SCRATCH: std::cell::RefCell<Vec<[u32; 14]>> = const { std::cell::RefCell::new(Vec::new()) };
    static REHYD_XFORMS_SCRATCH: std::cell::RefCell<Vec<(u32, [u32; 12])>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static KEY_XFORMS_SCRATCH: std::cell::RefCell<Vec<(u32, [u32; 12])>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static PACKED_IB_SCRATCH: std::cell::RefCell<PackedIbCache> = std::cell::RefCell::new(PackedIbCache::default());
}

#[inline]
fn take_copies_buf() -> CopyBatch {
    COPIES.with(|c| {
        let mut g = c.borrow_mut();
        g.clear();
        std::mem::take(&mut *g)
    })
}

#[inline]
fn put_copies_buf(mut buf: CopyBatch) {
    buf.clear();
    if buf.held.capacity() > 1024 {
        buf.held = Vec::new();
    }
    if buf.only_held.capacity() > 1024 {
        buf.only_held = Vec::new();
    }
    if buf.ranges.capacity() > 4096 {
        buf.ranges = Vec::new();
    }
    if buf.only_held_seen.capacity() > 1024 {
        buf.only_held_seen = Vec::new();
    }
    if buf.ptr_map.capacity() > 1024 {
        buf.ptr_map = crate::host::FastMap::default();
    }
    COPIES.with(|c| {
        let mut g = c.borrow_mut();
        if g.held.is_empty() && g.only_held.is_empty() && g.ranges.is_empty() {
            *g = buf;
        }
    });
}

#[inline]
fn take_geom_scratch() -> Vec<[u32; 14]> {
    GEOM_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

#[inline]
fn put_geom_scratch(buf: Vec<[u32; 14]>) {
    if buf.capacity() == 0 || buf.capacity() > 1024 {
        return;
    }
    GEOM_SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        if g.capacity() < buf.capacity() {
            *g = buf;
        }
    });
}

#[inline]
fn take_vec_scratch<T>(key: &'static std::thread::LocalKey<std::cell::RefCell<Vec<T>>>, clear: bool) -> Vec<T> {
    key.with(|c| {
        let mut v = std::mem::take(&mut *c.borrow_mut());
        if clear {
            v.clear();
        }
        v
    })
}

#[inline]
fn put_vec_scratch<T>(
    key: &'static std::thread::LocalKey<std::cell::RefCell<Vec<T>>>,
    mut buf: Vec<T>,
    clear: bool,
    max_cap: usize,
) {
    if clear {
        buf.clear();
    }
    if buf.capacity() == 0 || buf.capacity() > max_cap {
        return;
    }
    key.with(|c| {
        let mut g = c.borrow_mut();
        if g.capacity() < buf.capacity() {
            *g = buf;
        }
    });
}

#[inline]
fn take_built_descs_scratch() -> Vec<[u32; 20]> {
    take_vec_scratch(&BUILT_DESCS_SCRATCH, false)
}
#[inline]
fn put_built_descs_scratch(buf: Vec<[u32; 20]>) {
    put_vec_scratch(&BUILT_DESCS_SCRATCH, buf, false, 4096);
}
#[inline]
fn take_built_scratches_scratch() -> Vec<u64> {
    take_vec_scratch(&BUILT_SCRATCHES_SCRATCH, true)
}
#[inline]
fn put_built_scratches_scratch(buf: Vec<u64>) {
    put_vec_scratch(&BUILT_SCRATCHES_SCRATCH, buf, true, 4096);
}
#[inline]
fn take_standing_scratch() -> Vec<Option<Standing>> {
    take_vec_scratch(&STANDING_SCRATCH, true)
}
#[inline]
fn put_standing_scratch(buf: Vec<Option<Standing>>) {
    put_vec_scratch(&STANDING_SCRATCH, buf, true, 4096);
}
#[inline]
fn take_seen_dests_scratch() -> crate::host::FastMap<u64, usize> {
    SEEN_DESTS_SCRATCH.with(|c| {
        let mut m = std::mem::take(&mut *c.borrow_mut());
        m.clear();
        m
    })
}
#[inline]
fn put_seen_dests_scratch(mut map: crate::host::FastMap<u64, usize>) {
    map.clear();
    if map.capacity() == 0 || map.capacity() > 4096 {
        return;
    }
    SEEN_DESTS_SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        if g.capacity() < map.capacity() {
            *g = map;
        }
    });
}
#[inline]
fn take_rehyd_descs_scratch() -> Vec<[u32; 12]> {
    take_vec_scratch(&REHYD_DESCS_SCRATCH, false)
}
#[inline]
fn put_rehyd_descs_scratch(buf: Vec<[u32; 12]>) {
    put_vec_scratch(&REHYD_DESCS_SCRATCH, buf, false, 4096);
}
#[inline]
fn take_rehyd_entries_scratch() -> Vec<RehydEntry> {
    take_vec_scratch(&REHYD_ENTRIES_SCRATCH, true)
}
#[inline]
fn put_rehyd_entries_scratch(buf: Vec<RehydEntry>) {
    put_vec_scratch(&REHYD_ENTRIES_SCRATCH, buf, true, 4096);
}
#[inline]
fn take_rehyd_meta_scratch() -> Vec<RehydMeta> {
    take_vec_scratch(&REHYD_META_SCRATCH, true)
}
#[inline]
fn put_rehyd_meta_scratch(buf: Vec<RehydMeta>) {
    put_vec_scratch(&REHYD_META_SCRATCH, buf, true, 4096);
}
#[inline]
fn take_rehyd_ranges_scratch() -> Vec<(u64, u64, u64)> {
    take_vec_scratch(&REHYD_RANGES_SCRATCH, true)
}
#[inline]
fn put_rehyd_ranges_scratch(buf: Vec<(u64, u64, u64)>) {
    put_vec_scratch(&REHYD_RANGES_SCRATCH, buf, true, 16384);
}
#[inline]
fn take_rehyd_geoms_scratch() -> Vec<[u32; 14]> {
    take_vec_scratch(&REHYD_GEOMS_SCRATCH, true)
}
#[inline]
fn put_rehyd_geoms_scratch(buf: Vec<[u32; 14]>) {
    put_vec_scratch(&REHYD_GEOMS_SCRATCH, buf, true, 16384);
}
#[inline]
fn take_rehyd_xforms_scratch() -> Vec<(u32, [u32; 12])> {
    take_vec_scratch(&REHYD_XFORMS_SCRATCH, true)
}
#[inline]
fn put_rehyd_xforms_scratch(buf: Vec<(u32, [u32; 12])>) {
    put_vec_scratch(&REHYD_XFORMS_SCRATCH, buf, true, 16384);
}
#[inline]
fn take_key_xforms_scratch() -> Vec<(u32, [u32; 12])> {
    take_vec_scratch(&KEY_XFORMS_SCRATCH, true)
}
#[inline]
fn put_key_xforms_scratch(buf: Vec<(u32, [u32; 12])>) {
    put_vec_scratch(&KEY_XFORMS_SCRATCH, buf, true, 4096);
}
#[inline]
fn take_packed_ib_scratch() -> PackedIbCache {
    PACKED_IB_SCRATCH.with(|c| {
        let mut cache = std::mem::take(&mut *c.borrow_mut());
        cache.clear();
        cache
    })
}
#[inline]
fn put_packed_ib_scratch(mut cache: PackedIbCache) {
    cache.clear();
    if cache.small.capacity() > 16 || cache.map.capacity() > 4096 {
        return;
    }
    PACKED_IB_SCRATCH.with(|c| {
        let mut g = c.borrow_mut();
        if g.map.capacity() < cache.map.capacity() || g.small.capacity() < cache.small.capacity() {
            *g = cache;
        }
    });
}

enum GeomSource<'a> {
    Unread(&'a mut Vec<[u32; 14]>),
    PreRead(&'a [[u32; 14]]),
}

/// The host form of the 24-byte D3D12 inputs header `w` (type, flags, count, layout, pointer) for
/// a structure at `dest`; on refusal the caller clears the destination in batch order (`#6887`).
#[cfg(test)]
fn job_from_header(
    dest: u64,
    w: [u32; 6],
    shadow_cache: Option<&mut ShadowCache>,
    allow_empty_refit: bool,
) -> Option<Job> {
    let mut copies_out = CopyBatch::default();
    let mut raw_geoms = Vec::new();
    let mut dir_pin = None;
    let mut last_committed = (0u64, 0u64);
    job_from_header_into(
        dest,
        w,
        shadow_cache,
        &mut dir_pin,
        false,
        allow_empty_refit,
        omm::is_capture_active(),
        false,
        &mut last_committed,
        GeomSource::Unread(&mut raw_geoms),
        &[],
        None,
        &mut copies_out,
    )
}

#[allow(clippy::too_many_arguments)]
fn job_from_header_into(
    dest: u64,
    w: [u32; 6],
    mut shadow_cache: Option<&mut ShadowCache>,
    dir_pin: &mut Option<crate::shadow::DirPin>,
    pin_on_miss: bool,
    allow_empty_refit: bool,
    omm_bake: bool,
    p78_prof: bool,
    last_committed: &mut (u64, u64),
    geoms: GeomSource<'_>,
    pre_transforms: &[(u32, [u32; 12])],
    mut packed_ib: Option<&mut PackedIbCache>,
    copies_out: &mut CopyBatch,
) -> Option<Job> {
    let _zone = larp_tracy::zone!("rt::job_from_header");
    let prof_t0 = p78_prof.then(std::time::Instant::now);
    let out = (|| -> Option<Job> {
        let refuse = |r: Refusal| -> Option<Job> {
            r.count();
            None
        };
        let Header { top, flags, count, descs: at } = match header_words(w) {
            Ok(h) => h,
            Err(r) => return refuse(r),
        };
        let mut job = Job { dest, top, flags, count, ..Default::default() };
        if count == 0 {
            return Some(job);
        }
        if top {
            // 64-byte instance descriptions in title memory.
            let len = u64::from(count) * 64;
            // Title memory holds the descriptions as the CPU wrote them, which is
            // what the build reads, also when the ring member is a buffer the GPU
            // owns (its shader writes come after the build): not a stale read.
            // Extract sorted unique non-zero BLAS addresses so each TLAS holds only
            // the bottom levels it actually references (falling back to full holds
            // if unreadable, oversized, or all-zero).
            const MAX_SCAN: u32 = 1 << 16;
            // For large world TLASes (>256 instances) in release builds, skip the
            // up-to-4 MiB CPU copy + sort/dedup + ~2,000 Arc clones in `holds_for`:
            // `live.full_holds()` shares one cached `Arc<Holds>` in 2 atomic ops.
            const SUBSET_MAX: u32 = if cfg!(feature = "diagnostics") { MAX_SCAN } else { 256 };
            let use_scene_graph = (scene_graph::enabled()
                || scene_graph::retained_soa_enabled())
                && count <= scene_graph::MAX_INSTANCES
                && (!writes_position_arrays() || enhanced_barriers());
            let scene_snap = if use_scene_graph {
                let _zone = larp_tracy::zone!("rt::scene_capture");
                scene_graph::GuestInstanceSnapshot::capture(at, count as usize)
            } else {
                None
            };
            if let Some(snap) = scene_snap {
                if at % 4 != 0 {
                    return refuse(Refusal::Alignment);
                }
                // `record_jobs` consumes `job.scene_snapshot` directly without reading
                // `job.instances`, avoiding `shadow_cache.find(...)` on the hot path.
                job.instances = Some((0, 0));
                if count <= SUBSET_MAX {
                    let mut addrs = Vec::with_capacity((count as usize).min(2048));
                    for inst in snap.as_slice() {
                        let bottom = u64::from(inst.0[14]) | (u64::from(inst.0[15]) << 32);
                        if bottom != 0 {
                            addrs.push(bottom);
                        }
                    }
                    if !addrs.is_empty() {
                        addrs.sort_unstable();
                        addrs.dedup();
                        job.referenced_blas = Some(addrs);
                    }
                }
                if omm::is_capture_active() {
                    let contribs: Vec<(u64, u32)> = snap
                        .as_slice()
                        .iter()
                        .filter_map(|inst| {
                            let bottom = u64::from(inst.0[14]) | (u64::from(inst.0[15]) << 32);
                            (bottom != 0).then_some((bottom, inst.0[13] & omm::HIT_RECORD_CONTRIB_MASK))
                        })
                        .collect();
                    omm::record_blas_contrib_batch(&contribs);
                }
                #[cfg(feature = "diagnostics")]
                {
                    let keep_n = snap.len().min(MAX_SCAN as usize);
                    job.described = snap.as_slice()[..keep_n].iter().map(|d| d.0).collect();
                }
                job.scene_snapshot = Some(snap);
                return Some(job);
            }
            let copies_mark = copies_out.mark();
            let hit = if let Some(cache) = shadow_cache.as_deref_mut() {
                cache.find(at, len, copies_out, dir_pin, pin_on_miss)
            } else {
                find_shadow_uncached(at, len, copies_out)
            };
            let Some(hit) = hit else {
                return refuse(Refusal::NoCopy);
            };
            let gpu = hit.gpu;
            if gpu % 4 != 0 {
                copies_out.truncate(copies_mark, shadow_cache.as_deref_mut());
                return refuse(Refusal::Alignment);
            }
            job.instances = Some((gpu, (gpu & 15) as u32));
            if count <= SUBSET_MAX {
                let n = count as usize;
                let extracted = TLAS_DESC_SCRATCH.with(|cell| {
                    let mut d = cell.borrow_mut();
                    if d.len() < n {
                        d.resize(n, [0u32; 16]);
                    }
                    // SAFETY: plain `[u32; 16]` data of `n * 64` bytes.
                    let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), n * 64) };
                    if !crate::host::read_title_known(at as *const u8, bytes) {
                        return None;
                    }
                    let mut addrs = Vec::with_capacity(n.min(2048));
                    let mut contribs = if omm::is_capture_active() {
                        Vec::with_capacity(n.min(2048))
                    } else {
                        Vec::new()
                    };
                    for inst in &d[..n] {
                        let bottom = u64::from(inst[14]) | (u64::from(inst[15]) << 32);
                        if bottom != 0 {
                            addrs.push(bottom);
                            if omm::is_capture_active() {
                                contribs.push((bottom, inst[13] & omm::HIT_RECORD_CONTRIB_MASK));
                            }
                        }
                    }
                    if !contribs.is_empty() {
                        omm::record_blas_contrib_batch(&contribs);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        job.described = d[..n].to_vec();
                    }
                    if addrs.is_empty() {
                        return None;
                    }
                    addrs.sort_unstable();
                    addrs.dedup();
                    Some(addrs)
                });
                job.referenced_blas = extracted;
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    let mut d = vec![[0u32; 16]; MAX_SCAN as usize];
                    // SAFETY: plain data of that many bytes.
                    let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
                    if crate::host::read_title(at as *const u8, bytes) {
                        job.described = d;
                    }
                }
            }
            copies_out.record(hit.held_idx, hit.only_held, at, len);
            return Some(job);
        }
        let (n, bulk_slice): (usize, Option<&[[u32; 14]]>) = match geoms {
            GeomSource::PreRead(pre) => (pre.len(), Some(pre)),
            GeomSource::Unread(raw_geoms) => {
                let n = committed_array_cap_cached(at, count, 56, last_committed);
                // Batch-read all `n * 56` geometry descriptor bytes in one VEH-protected copy.
                // Grow `raw_geoms` monotonically (never shrinking `len`) so steady-state calls
                // perform zero pre-zeroing `memset` without forming `&mut [u8]` to uninit memory.
                if raw_geoms.len() < n {
                    raw_geoms.resize(n, [0u32; 14]);
                }
                // SAFETY: plain initialized `[u32; 14]` slice of `n * 56` bytes.
                let bytes = unsafe { std::slice::from_raw_parts_mut(raw_geoms.as_mut_ptr().cast::<u8>(), n * 56) };
                let slice = (at != 0
                    && n > 0
                    && crate::host::read_title_known(at as *const u8, bytes))
                .then_some(&raw_geoms[..n]);
                (n, slice)
            }
        };
        job.geometries = OneOrMany::with_capacity(n);
        job.buf_bases = OneOrMany::with_capacity(n);
        #[cfg(feature = "diagnostics")]
        {
            job.sources = Vec::with_capacity(n);
        }
        let copies_mark = copies_out.mark();
        let allow_empty_meshlet = allow_empty_refit && !top && (flags & 0x20 != 0) && n > 1;
        let mut empty_count = 0usize;
        let mut first_empty_refusal: Option<Refusal> = None;
        let mut xf_pos = 0usize;
        for i in 0..n {
            if let Some(slice) = bulk_slice
                && let Some(next) = slice.get(i + 4)
            {
                if pre_transforms.is_empty() {
                    let xform = u64::from(next[2]) | (u64::from(next[3]) << 32);
                    if xform != 0 {
                        prefetch_t0(xform);
                    }
                }
                if next[4] == 53 {
                    prefetch_t0(u64::from(next[8]) | (u64::from(next[9]) << 32));
                }
            }
            let pre_transform = if !pre_transforms.is_empty() {
                let gi = i as u32;
                while xf_pos < pre_transforms.len() && pre_transforms[xf_pos].0 < gi {
                    xf_pos += 1;
                }
                if xf_pos < pre_transforms.len() && pre_transforms[xf_pos].0 == gi {
                    let w = pre_transforms[xf_pos].1;
                    xf_pos += 1;
                    Some(w)
                } else {
                    None
                }
            } else {
                None
            };
            let res = if let Some(slice) = bulk_slice {
                geometry_from_words(
                    slice[i],
                    pre_transform,
                    copies_out,
                    shadow_cache.as_deref_mut(),
                    dir_pin,
                    pin_on_miss,
                    packed_ib.as_deref_mut(),
                    allow_empty_meshlet,
                )
            } else {
                geometry(
                    at + i as u64 * 56,
                    copies_out,
                    shadow_cache.as_deref_mut(),
                    dir_pin,
                    pin_on_miss,
                    packed_ib.as_deref_mut(),
                    allow_empty_meshlet,
                )
            };
            match res {
                Ok((g, decode, positions, transform, omm_geom, buf_base, seen, empty_why)) => {
                    if let Some(why) = empty_why {
                        empty_count += 1;
                        first_empty_refusal.get_or_insert(why);
                        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                dest = format_args!("{dest:#x}"),
                                geom = i,
                                geometries = n,
                                reason = ?why,
                                "host ray tracing: cleared/unbound meshlet IB during PERFORM_UPDATE; substituting empty sub-geometry and forcing full BLAS rebuild"
                            );
                        }
                    }
                    if let Some((source, triangles, swap, src_bytes)) = decode {
                        job.decodes.push((job.geometries.len(), source, triangles, swap, src_bytes));
                    }
                    if let Some((source, stride)) = positions {
                        // SAFETY: triangle descriptions (`geometry` makes only those).
                        let vertices = unsafe { g.Anonymous.Triangles.VertexCount };
                        job.positions.push((job.geometries.len(), source, vertices, stride));
                    }
                    if let Some((at, bytes)) = transform {
                        job.transforms.push((job.geometries.len(), at, bytes));
                    }
                    if omm_bake && omm_geom.0 != 0 && omm_eligible_geometry(g.Flags) {
                        job.omm_geoms.push((job.geometries.len(), omm_geom.0, omm_geom.1, omm_geom.2));
                    }
                    job.buf_bases.push(buf_base);
                    job.geometries.push(g);
                    #[cfg(feature = "diagnostics")]
                    job.sources.push(seen);
                    #[cfg(not(feature = "diagnostics"))]
                    let () = seen;
                }
                Err(r) => {
                    copies_out.truncate(copies_mark, shadow_cache.as_deref_mut());
                    return refuse(r);
                }
            }
        }
        if empty_count > 0 {
            if empty_count >= n {
                copies_out.truncate(copies_mark, shadow_cache.as_deref_mut());
                return refuse(first_empty_refusal.unwrap_or(Refusal::Unreadable));
            }
            job.force_rebuild = true;
        }
        if !job.top && let Some(slice) = bulk_slice {
            job.template_sem_hash = blas_template_hash_from_words(job.flags, job.count, slice);
        }
        Some(job)
    })();
    if let Some(t0) = prof_t0 {
        P78_RT_PROF.job_hdr_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.job_hdr_calls.fetch_add(1, Ordering::Relaxed);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PrebuildCacheKey {
    Tlas {
        flags: u32,
        count: u32,
    },
    SingleBlas {
        flags: u32,
        geom_flags: i32,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        stride: u32,
        present_bits: u8,
    },
    MultiBlas {
        flags: u32,
        count: u32,
        shape_hash: u64,
    },
}

#[inline]
fn hash_geom_shape(
    acc: u64,
    geom_flags: i32,
    index_format: i32,
    vertex_format: i32,
    index_count: u32,
    vertex_count: u32,
    stride: u32,
    present_bits: u8,
) -> u64 {
    let mut h = acc;
    let w0 = (geom_flags as u32 as u64) | ((index_format as u32 as u64) << 32);
    let w1 = (vertex_format as u32 as u64) | ((index_count as u64) << 32);
    let w2 = (vertex_count as u64) | ((stride as u64) << 32);
    let w3 = u64::from(present_bits);
    for w in [w0, w1, w2, w3] {
        h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 31;
    }
    h
}

fn prebuild_cache_key_for_geoms(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    has_extra: impl Fn(usize) -> u8,
) -> PrebuildCacheKey {
    let base_flags = flags & !0x20;
    if top {
        return PrebuildCacheKey::Tlas { flags: base_flags, count };
    }
    if geometries.len() == 1 {
        let g = &geometries[0];
        // SAFETY: triangle descriptions (`geometry`/`describe` make only those).
        let t = unsafe { g.Anonymous.Triangles };
        let present_bits = u8::from(t.Transform3x4 != 0)
            | (u8::from(t.IndexBuffer != 0) << 1)
            | (u8::from(t.VertexBuffer.StartAddress != 0) << 2)
            | has_extra(0);
        return PrebuildCacheKey::SingleBlas {
            flags: base_flags,
            geom_flags: g.Flags.0,
            index_format: t.IndexFormat.0,
            vertex_format: t.VertexFormat.0,
            index_count: t.IndexCount,
            vertex_count: t.VertexCount,
            stride: t.VertexBuffer.StrideInBytes as u32,
            present_bits,
        };
    }
    let mut shape_hash = 0x517C_C1B7_2722_0A95u64 ^ u64::from(base_flags);
    for (idx, g) in geometries.iter().enumerate() {
        // SAFETY: triangle descriptions.
        let t = unsafe { g.Anonymous.Triangles };
        let present_bits = u8::from(t.Transform3x4 != 0)
            | (u8::from(t.IndexBuffer != 0) << 1)
            | (u8::from(t.VertexBuffer.StartAddress != 0) << 2)
            | has_extra(idx);
        shape_hash = hash_geom_shape(
            shape_hash,
            g.Flags.0,
            t.IndexFormat.0,
            t.VertexFormat.0,
            t.IndexCount,
            t.VertexCount,
            t.VertexBuffer.StrideInBytes as u32,
            present_bits,
        );
    }
    PrebuildCacheKey::MultiBlas {
        flags: base_flags,
        count: geometries.len() as u32,
        shape_hash,
    }
}

static PREBUILD_CACHE: OnceLock<std::sync::RwLock<crate::host::FastMap<PrebuildCacheKey, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO>>> = OnceLock::new();

fn prebuild_cache() -> &'static std::sync::RwLock<crate::host::FastMap<PrebuildCacheKey, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO>> {
    PREBUILD_CACHE.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()))
}

const PREBUILD_TLS_LEN: usize = 512;

#[inline]
fn prebuild_key_slot(key: &PrebuildCacheKey) -> usize {
    let h = match *key {
        PrebuildCacheKey::Tlas { flags, count } => {
            (u64::from(flags) << 32) ^ u64::from(count) ^ 0xA1A5_0001
        }
        PrebuildCacheKey::SingleBlas {
            flags,
            geom_flags,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            stride,
            present_bits,
        } => {
            let a = (u64::from(flags) << 32) | (geom_flags as u32 as u64);
            let b = ((index_format as u32 as u64) << 32) | (vertex_format as u32 as u64);
            let c = (u64::from(index_count) << 32) | u64::from(vertex_count);
            let d = (u64::from(stride) << 8) | u64::from(present_bits);
            a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ c.wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ d.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        }
        PrebuildCacheKey::MultiBlas { flags, count, shape_hash } => {
            shape_hash ^ ((u64::from(flags) << 32) | u64::from(count))
        }
    };
    ((h ^ (h >> 33)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize & (PREBUILD_TLS_LEN - 1)
}

thread_local! {
    static PREBUILD_TLS: std::cell::UnsafeCell<[Option<(PrebuildCacheKey, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO)>; PREBUILD_TLS_LEN]> =
        const { std::cell::UnsafeCell::new([None; PREBUILD_TLS_LEN]) };
}

#[inline]
fn prebuild_cache_get(key: &PrebuildCacheKey) -> Option<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO> {
    let slot = prebuild_key_slot(key);
    let tls_hit = PREBUILD_TLS.with(|cell| {
        // SAFETY: leaf TLS access, no re-entrancy.
        let entry = unsafe { &(&*cell.get())[slot] };
        entry.and_then(|(k, info)| (k == *key).then_some(info))
    });
    if tls_hit.is_some() {
        return tls_hit;
    }
    let found = prebuild_cache().read().unwrap_or_else(|e| e.into_inner()).get(key).copied()?;
    PREBUILD_TLS.with(|cell| {
        // SAFETY: leaf TLS access, no re-entrancy.
        unsafe { (&mut *cell.get())[slot] = Some((*key, found)) };
    });
    Some(found)
}

const PREBUILD_CACHE_CAP: usize = 4096;

#[cold]
#[inline(never)]
fn prebuild_cache_put(key: PrebuildCacheKey, info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO) {
    let slot = prebuild_key_slot(&key);
    PREBUILD_TLS.with(|cell| {
        // SAFETY: leaf TLS access, no re-entrancy.
        unsafe { (&mut *cell.get())[slot] = Some((key, info)) };
    });
    let mut cache = prebuild_cache().write().unwrap_or_else(|e| e.into_inner());
    if cache.len() >= PREBUILD_CACHE_CAP {
        cache.clear();
    }
    cache.insert(key, info);
}

/// Fused single-pass computation of `Job::geom_sig` and [`PrebuildCacheKey`] using
/// ascending-index cursors over `transforms`, `decodes`, and `positions` (which are
/// appended in ascending geometry order by [`job_from_header_into`]). Matches
/// [`geom_signature_with_transforms`] and [`prebuild_cache_key_for_geoms`] bit-for-bit.
#[inline]
fn job_sig_and_prebuild_key(
    top: bool,
    base_flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    transforms: &[(usize, u64, [u32; 12])],
    decodes: &[(usize, (u64, u64), u32, bool, u32)],
    positions: &[(usize, (u64, u64), u32, u32)],
) -> (u64, PrebuildCacheKey) {
    let mut sig = geom_sig_init(top, count, geometries.len());
    if top {
        return (geom_sig_finish(sig), PrebuildCacheKey::Tlas { flags: base_flags, count });
    }
    if geometries.len() == 1 {
        let g = &geometries[0];
        let x = u8::from(!transforms.is_empty() && transforms[0].0 == 0);
        let d = u8::from(!decodes.is_empty() && decodes[0].0 == 0);
        let p = u8::from(!positions.is_empty() && positions[0].0 == 0);
        // SAFETY: triangle descriptions (`geometry`/`describe` make only those).
        let t = unsafe { g.Anonymous.Triangles };
        let has_tf = t.Transform3x4 != 0 || x != 0;
        sig = geom_sig_desc(sig, g, has_tf);
        let present_bits = u8::from(t.Transform3x4 != 0)
            | (u8::from(t.IndexBuffer != 0) << 1)
            | (u8::from(t.VertexBuffer.StartAddress != 0) << 2)
            | x
            | (d << 1)
            | (p << 2);
        return (
            geom_sig_finish(sig),
            PrebuildCacheKey::SingleBlas {
                flags: base_flags,
                geom_flags: g.Flags.0,
                index_format: t.IndexFormat.0,
                vertex_format: t.VertexFormat.0,
                index_count: t.IndexCount,
                vertex_count: t.VertexCount,
                stride: t.VertexBuffer.StrideInBytes as u32,
                present_bits,
            },
        );
    }
    let mut shape_hash = 0x517C_C1B7_2722_0A95u64 ^ u64::from(base_flags);
    let (mut xi, mut di, mut pi) = (0usize, 0usize, 0usize);
    for (idx, g) in geometries.iter().enumerate() {
        while xi < transforms.len() && transforms[xi].0 < idx {
            xi += 1;
        }
        let x = if xi < transforms.len() && transforms[xi].0 == idx {
            xi += 1;
            1u8
        } else {
            0u8
        };
        while di < decodes.len() && decodes[di].0 < idx {
            di += 1;
        }
        let d = if di < decodes.len() && decodes[di].0 == idx {
            di += 1;
            1u8
        } else {
            0u8
        };
        while pi < positions.len() && positions[pi].0 < idx {
            pi += 1;
        }
        let p = if pi < positions.len() && positions[pi].0 == idx {
            pi += 1;
            1u8
        } else {
            0u8
        };
        // SAFETY: triangle descriptions.
        let t = unsafe { g.Anonymous.Triangles };
        let has_tf = t.Transform3x4 != 0 || x != 0;
        sig = geom_sig_desc(sig, g, has_tf);
        let present_bits = u8::from(t.Transform3x4 != 0)
            | (u8::from(t.IndexBuffer != 0) << 1)
            | (u8::from(t.VertexBuffer.StartAddress != 0) << 2)
            | x
            | (d << 1)
            | (p << 2);
        shape_hash = hash_geom_shape(
            shape_hash,
            g.Flags.0,
            t.IndexFormat.0,
            t.VertexFormat.0,
            t.IndexCount,
            t.VertexCount,
            t.VertexBuffer.StrideInBytes as u32,
            present_bits,
        );
    }
    (
        geom_sig_finish(sig),
        PrebuildCacheKey::MultiBlas { flags: base_flags, count: geometries.len() as u32, shape_hash },
    )
}

/// The host's sizes of `job` built in full (an update's scratch beside them), into
/// [`Job::info`]: the prebuild of the inputs the build will take, with the addresses the
/// build sets later (transforms, decoded indices and positions, the instances) present.
fn size_job(ready: &Ready, job: &mut Job) {
    let base_flags = job.flags & !0x20;
    let (sig, key) = job_sig_and_prebuild_key(
        job.top,
        base_flags,
        job.count,
        &job.geometries,
        &job.transforms,
        &job.decodes,
        &job.positions,
    );
    job.geom_sig = sig;
    if let Some(info) = prebuild_cache_get(&key) {
        job.info = info;
        return;
    }
    let stand_in = ready.empty_gpu;
    let instances = if job.top && job.count > 0 { stand_in } else { 0 };
    if job.transforms.is_empty() && job.decodes.is_empty() && job.positions.is_empty() {
        let inputs = host_inputs(job.top, base_flags, job.count, &job.geometries, instances);
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut job.info) };
    } else {
        let mut geometries = job.geometries.clone();
        for g in job.transforms.iter().map(|t| t.0) {
            geometries[g].Anonymous.Triangles.Transform3x4 = stand_in;
        }
        for g in job.decodes.iter().map(|d| d.0) {
            geometries[g].Anonymous.Triangles.IndexBuffer = stand_in;
        }
        for g in job.positions.iter().map(|p| p.0) {
            geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = stand_in;
        }
        let inputs = host_inputs(job.top, base_flags, job.count, &geometries, instances);
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut job.info) };
    }
    prebuild_cache_put(key, job.info);
}

thread_local! {
    /// Host copies the jobs being made read, with the title range: brought up to date on the
    /// list the jobs are recorded on.
    static COPIES: std::cell::RefCell<CopyBatch> = std::cell::RefCell::new(CopyBatch::default());
    /// Reusable per-thread buffer for reading TLAS instance descriptions on the CPU
    /// without per-call heap allocations.
    static TLAS_DESC_SCRATCH: std::cell::RefCell<Vec<[u32; 16]>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The component bytes of a vertex format the host builds from (tier 1.1), `None` for
/// others.
fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// What [`geometry`] says of the title's side of a geometry: its [`Source`] in diagnostics
/// builds, nothing in others.
#[cfg(feature = "diagnostics")]
type Seen = Source;
#[cfg(not(feature = "diagnostics"))]
type Seen = ();

/// Validates how many elements of `elem_bytes` starting at `base` lie inside
/// readable virtual memory (`W8A-19` clean-room: replaces silent `4096` /
/// `65536` truncation while still failing closed on bogus or uncommitted
/// pointers).
///
/// Fast path checks `regions::committed_heap_end`, `regions::pool_range_of`,
/// and `regions::reserved_end` in O(1) (~5 ns) so we NEVER call `VirtualQuery`
/// on a multi-GiB title AWE/placeholder VAD (`ntoskrnl!MiGetPageProtection` /
/// `MiPureAweVad` burned 54.1% CPU and 1,800 ms/frame when called per-RT-build!).
/// All callers read via VEH-protected `read_title_known` / `read`. Non-title
/// stack/heap buffers fall back to a small TLS-cached `VirtualQuery`.
/// Batch-scoped wrapper around [`committed_array_cap_with_span`] caching the most recent
/// validated `[start, end)` readable span in a 16-byte stack slot.
#[inline]
fn committed_array_cap_cached(base: u64, count: u32, elem_bytes: usize, last: &mut (u64, u64)) -> usize {
    if count == 0 || base < 0x10000 || elem_bytes == 0 {
        return 0;
    }
    let want = u64::from(count).saturating_mul(elem_bytes as u64);
    if base >= last.0 && base < last.1 && last.1 - base >= want {
        return count as usize;
    }
    let (cap, span) = committed_array_cap_with_span(base, count, elem_bytes);
    if let Some(s) = span {
        *last = s;
    }
    cap
}

#[inline]
fn committed_array_cap(base: u64, count: u32, elem_bytes: usize) -> usize {
    committed_array_cap_with_span(base, count, elem_bytes).0
}

fn committed_array_cap_with_span(base: u64, count: u32, elem_bytes: usize) -> (usize, Option<(u64, u64)>) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        PAGE_WRITECOPY, VirtualQuery,
    };
    const READABLE: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;
    if count == 0 || base < 0x10000 || elem_bytes == 0 {
        return (0, None);
    }
    let want = u64::from(count).saturating_mul(elem_bytes as u64);
    let addr = base as usize;
    // O(1) lock-free check against tracked title heaps & reservations (0 syscalls!).
    let tracked = crate::regions::committed_heap_end(addr)
        .map(|e| (base, e as u64))
        .or_else(|| crate::regions::pool_range_of(addr).map(|(s, e)| (s as u64, e as u64)))
        .or_else(|| crate::regions::reserved_end(addr).map(|e| (base, e as u64)));
    if let Some((span_start, end)) = tracked {
        let avail = end.saturating_sub(base);
        let cap = if avail >= want {
            count as usize
        } else {
            (avail / elem_bytes as u64).min(u64::from(count)) as usize
        };
        return (cap, Some((span_start, end)));
    }
    // Small per-thread cache for non-title stack / heap buffers (normal MEM_PRIVATE VADs).
    thread_local! {
        static VQ_CACHE: std::cell::Cell<[(u64, u64); 4]> = const { std::cell::Cell::new([(0, 0); 4]) };
    }
    let cached_span = VQ_CACHE.with(|c| {
        let arr = c.get();
        for &(s, e) in &arr {
            if s != 0 && base >= s && base < e {
                return Some((s, e));
            }
        }
        None
    });
    if let Some((s, end)) = cached_span
        && end.saturating_sub(base) >= want
    {
        return (count as usize, Some((s, end)));
    }
    let mut cursor = base;
    let mut avail = 0u64;
    let mut first_span: Option<(u64, u64)> = None;
    for _ in 0..16 {
        let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::zeroed();
        // SAFETY: querying process virtual memory metadata never dereferences `cursor`.
        let got = unsafe {
            VirtualQuery(
                cursor as *const core::ffi::c_void,
                mbi.as_mut_ptr(),
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 {
            break;
        }
        // SAFETY: initialized by `VirtualQuery` above.
        let mbi = unsafe { mbi.assume_init() };
        if mbi.State != MEM_COMMIT
            || (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0
            || (mbi.Protect & READABLE) == 0
        {
            break;
        }
        let region_start = mbi.BaseAddress as u64;
        let region_end = region_start.saturating_add(mbi.RegionSize as u64);
        if region_end <= cursor {
            break;
        }
        if first_span.is_none() {
            first_span = Some((region_start, region_end));
        }
        avail = avail.saturating_add(region_end - cursor);
        if avail >= want {
            if let Some(span) = first_span {
                VQ_CACHE.with(|c| {
                    let mut arr = c.get();
                    arr.rotate_right(1);
                    arr[0] = span;
                    c.set(arr);
                });
            }
            return (count as usize, first_span);
        }
        cursor = region_end;
    }
    ((avail / elem_bytes as u64).min(u64::from(count)) as usize, first_span)
}

/// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer) as the host takes
/// them: the level, the D3D12 build flags (the title's bits above them dropped), the count, the
/// title address of the instance or geometry descriptions. A layout other than an array is
/// refused (with descriptions to read).
struct Header {
    top: bool,
    flags: u32,
    count: u32,
    descs: u64,
}

#[inline]
fn header_words(w: [u32; 6]) -> Result<Header, Refusal> {
    let (kind, flags, count, layout) = (w[0], w[1], w[2], w[3]);
    let descs = u64::from(w[4]) | (u64::from(w[5]) << 32);
    if count > 0 && layout != 0 {
        return Err(Refusal::Layout);
    }
    Ok(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

fn header(at: u64) -> Result<Header, Refusal> {
    let _window = opt::open_window(at, 24);
    header_words(read::<[u32; 6]>(at).ok_or(Refusal::Unreadable)?)
}

/// A geometry description as the host builds it, from its 56 bytes alone ([`describe`]), and
/// the title's side of it that the build reads buffers by.
struct Described {
    desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    /// The title's index and vertex formats, the description's transform field (an address, or
    /// at a prebuild a marker: 0 none, else one), index and vertex counts, index and vertex
    /// buffers (title addresses), stride (the low 15 bits), corner swap (stride bit 15).
    index_format: u32,
    vertex_format: u32,
    transform: u64,
    indices: u32,
    vertices: u32,
    ib: u64,
    vb: u64,
    stride: u64,
    comp: u64,
    swap: bool,
}

/// The geometry description (56 bytes: type, flags, transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride) at `g` in host form, reading
/// no buffer: what the build takes ([`geometry`] sets its addresses) and the prebuild sizes
/// ([`prebuild`]), so that the title is told the sizes of what the host builds. The host's
/// formats: format 16 (quantised positions) decoded to R32G32B32_FLOAT with a stride of 12,
/// the packed index format 53 decoded to R16_UINT, three indices a triangle (what the title
/// tells its prebuilds: 57 and that count). D3D12's prebuild may look at whether an address is
/// null and at nothing behind it: each address the build will have (a transform where the
/// field is not 0, an index buffer where there is an index format, a vertex buffer where there
/// are vertices) is `stand_in` here, the others 0.
fn describe(g: u64, stand_in: u64) -> Result<Described, Refusal> {
    let _window = opt::open_window(g, 56);
    describe_with(read::<[u32; 14]>(g), || read::<u32>(g), stand_in)
}

#[inline]
fn describe_with(
    full: Option<[u32; 14]>,
    read_type: impl FnOnce() -> Option<u32>,
    stand_in: u64,
) -> Result<Described, Refusal> {
    match full {
        Some(w) => describe_words(w, stand_in),
        None => {
            // Shorter procedural AABB records at page boundaries can fail the 56-byte
            // triangle-descriptor read while still having a readable non-zero type dword
            // (`W12A-18b`, `04-jaxe 519df9f`, `MrEikka`, GPL-3.0-or-later).
            if read_type().is_some_and(|ty| ty != 0) {
                Err(Refusal::Procedural)
            } else {
                Err(Refusal::Unreadable)
            }
        }
    }
}

#[inline]
fn describe_words(w: [u32; 14], stand_in: u64) -> Result<Described, Refusal> {
    if w[0] != 0 {
        return Err(Refusal::Procedural);
    }
    let u64_at = |i: usize| u64::from(w[i]) | (u64::from(w[i + 1]) << 32);
    let flags = w[1];
    let transform = u64_at(2);
    let (index_format, vertex_format) = (w[4], w[5]);
    let (indices, vertices) = (w[6], w[7]);
    let (ib, vb) = (u64_at(8), u64_at(10));
    let stride_word = u64_at(12);
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed
    // index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertices > 0 && stride % comp != 0 {
        return Err(Refusal::Alignment);
    }
    // What the build reads: the decoded positions of format 16, else the title's vertices.
    let (vertex_host, stride_host) =
        if vertex_format == 16 { (DXGI_FORMAT_R32G32B32_FLOAT, 12) } else { (DXGI_FORMAT(vertex_format as i32), stride) };
    let (index_host, count_host) = match index_format {
        0 => (DXGI_FORMAT_UNKNOWN, indices),
        57 | 42 => (DXGI_FORMAT(index_format as i32), indices),
        53 => (DXGI_FORMAT_R16_UINT, indices / 3 * 3),
        _ => return Err(Refusal::IndexFormat),
    };
    let present = |yes: bool| if yes { stand_in } else { 0 };
    let desc = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: present(transform != 0),
                IndexFormat: index_host,
                VertexFormat: vertex_host,
                IndexCount: count_host,
                VertexCount: vertices,
                IndexBuffer: present(index_format != 0),
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: present(vertices > 0),
                    StrideInBytes: stride_host,
                },
            },
        },
    };
    Ok(Described { desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, comp, swap })
}

/// `LARP_RT_FAST_TRACE` (default `static+tlas` on `> 12 GiB` VRAM GPUs, `static-blas` on
/// `<= 12 GiB` GPUs per V3-1.1.7 Bucket 3 triage): rewrite `PREFER_FAST_BUILD` (`0x8`) ->
/// `PREFER_FAST_TRACE` (`0x4`) for ray-tracing acceleration structures:
/// - `0` / `off`: leave the title's flags unchanged;
/// - `blas` / `static` / `static-blas`: static (non-`ALLOW_UPDATE`) BLASes only,
///   keeping per-frame TLAS rebuilds on `PREFER_FAST_BUILD`;
/// - `1` / `tlas` / `static+tlas`: static BLASes + TLAS (hides high-SAH TLAS rebuild on
///   async compute queue while cutting Downtown/water RT traversal on 16-32 GB GPUs);
/// - `2` / `all`: every acceleration structure build.
/// Applied in [`host_inputs`] so prebuild and build sizes always match.
#[inline(always)]
fn rt_fast_trace_mode() -> u8 {
    static CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    let v = CACHE.load(Ordering::Relaxed);
    if v != u8::MAX {
        return v;
    }
    rt_fast_trace_mode_init(&CACHE)
}

#[cold]
#[inline(never)]
fn rt_fast_trace_mode_init(cache: &std::sync::atomic::AtomicU8) -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_RT_FAST_TRACE").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false" | "no") => 0,
            Some("blas" | "static" | "static-blas") => 1,
            Some("1" | "tlas" | "static+tlas") => 2,
            Some("2" | "all") => 3,
            _ => {
                if crate::cardmem::mid_or_low_vram() {
                    1
                } else {
                    2
                }
            }
        };
        if mode != 0 {
            let label = match mode {
                1 => "static-blas",
                2 => "static+tlas",
                _ => "all",
            };
            tracing::info!(
                mode = label,
                mid_or_low_vram = crate::cardmem::mid_or_low_vram(),
                "host ray tracing: PREFER_FAST_TRACE enabled (LARP_RT_FAST_TRACE)"
            );
        }
        mode
    });
    cache.store(mode, Ordering::Release);
    mode
}

#[inline(always)]
fn rt_minimize_memory() -> bool {
    static CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    let v = CACHE.load(Ordering::Relaxed);
    if v != u8::MAX {
        return v != 0;
    }
    rt_minimize_memory_init(&CACHE)
}

#[cold]
#[inline(never)]
fn rt_minimize_memory_init(cache: &std::sync::atomic::AtomicU8) -> bool {
    static MIN: OnceLock<bool> = OnceLock::new();
    let on = *MIN.get_or_init(|| {
        let on = match std::env::var("LARP_RT_MINIMIZE_MEMORY")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("0" | "off" | "false" | "no") => false,
            Some("1" | "on" | "true" | "yes") => true,
            _ => small_vram_gpu(),
        };
        if on {
            tracing::info!("host ray tracing: MINIMIZE_MEMORY enabled on non-TLAS BLASes (LARP_RT_MINIMIZE_MEMORY)");
        }
        on
    });
    cache.store(u8::from(on), Ordering::Release);
    on
}

#[inline(always)]
fn fast_trace_flags_with(mode: u8, minimize: bool, top: bool, flags: u32) -> u32 {
    const ALLOW_UPDATE: u32 = 0x1;
    const PREFER_FAST_TRACE: u32 = 0x4;
    const PREFER_FAST_BUILD: u32 = 0x8;
    const MINIMIZE_MEMORY: u32 = 0x10;
    let on = match mode {
        1 => !top && flags & ALLOW_UPDATE == 0,
        2 => top || flags & ALLOW_UPDATE == 0,
        3 => true,
        _ => false,
    };
    let mut out = if on { (flags & !PREFER_FAST_BUILD) | PREFER_FAST_TRACE } else { flags };
    if minimize && !top && mode != 3 {
        out |= MINIMIZE_MEMORY;
    }
    out
}

#[cfg(test)]
#[inline]
fn fast_trace_flags(mode: u8, top: bool, flags: u32) -> u32 {
    fast_trace_flags_with(mode, rt_minimize_memory(), top, flags)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn host_inputs_with(
    ft_mode: u8,
    minimize: bool,
    pos_blas_flag: u32,
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    let flags = fast_trace_flags_with(ft_mode, minimize, top, flags) | if top { 0 } else { pos_blas_flag };
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: if top {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
        },
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
        NumDescs: if top { count } else { geometries.len() as u32 },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: if top {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
        } else {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() }
        },
    }
}

/// D3D12 inputs of a structure: `count` instances at `instances` for a top level, `geometries`
/// for a bottom level. The prebuild and the build make theirs here.
#[inline(always)]
fn host_inputs(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    host_inputs_with(
        rt_fast_trace_mode(),
        rt_minimize_memory(),
        crate::posfetch::blas_flag(),
        top,
        flags,
        count,
        geometries,
        instances,
    )
}

#[cfg(test)]
#[test]
fn fast_trace_flags_rewrites_fast_build_consistently() {
    const ALLOW_UPDATE: u32 = 0x1;
    const PREFER_FAST_TRACE: u32 = 0x4;
    const PREFER_FAST_BUILD: u32 = 0x8;
    // Mode 0: untouched.
    assert_eq!(fast_trace_flags(0, true, PREFER_FAST_BUILD), PREFER_FAST_BUILD);
    // Mode 1 (default static-blas): only static BLAS gets FAST_TRACE; TLAS & refittable BLAS stay FAST_BUILD.
    assert_eq!(fast_trace_flags(1, true, PREFER_FAST_BUILD), PREFER_FAST_BUILD);
    assert_eq!(fast_trace_flags(1, false, PREFER_FAST_BUILD), PREFER_FAST_TRACE);
    assert_eq!(fast_trace_flags(1, false, PREFER_FAST_BUILD | ALLOW_UPDATE), PREFER_FAST_BUILD | ALLOW_UPDATE);
    // Mode 2 (static+tlas): TLAS and static BLAS get FAST_TRACE; refittable BLAS stays FAST_BUILD.
    assert_eq!(fast_trace_flags(2, true, PREFER_FAST_BUILD | ALLOW_UPDATE), PREFER_FAST_TRACE | ALLOW_UPDATE);
    assert_eq!(fast_trace_flags(2, false, PREFER_FAST_BUILD), PREFER_FAST_TRACE);
    assert_eq!(fast_trace_flags(2, false, PREFER_FAST_BUILD | ALLOW_UPDATE), PREFER_FAST_BUILD | ALLOW_UPDATE);
    // Mode 3 (all): every build gets FAST_TRACE.
    assert_eq!(fast_trace_flags(3, false, PREFER_FAST_BUILD | ALLOW_UPDATE), PREFER_FAST_TRACE | ALLOW_UPDATE);
}

/// In place of the DLL's `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream,
/// info)`: the sizes (result, scratch, update scratch) the title is told for a structure of the
/// 24-byte D3D12 inputs at `inputs` (descriptions as the build's, [`header`] and [`describe`]),
/// the host device's prebuild of them; 0 for inputs the layer does not build by their
/// description (counted by why), which the title takes as no structure. `None` without host
/// ray tracing ([`ready`]): the console library answers ([`crate::bvh`]). The stream
/// description (the console's, of a dehydrated structure) is null at every call the title
/// makes; one that is not is said once, counted and not read.
/// `W14C-6` (`L3-vibox`): opt-in `LARP_RT_SLIM=1` (default OFF for A/B vs `PEG-9`/`PEG-10`).
fn rt_slim_opt_in() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("LARP_RT_SLIM")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("1" | "on" | "true" | "yes")
        );
        if on {
            tracing::info!("host ray tracing: opt-in LARP_RT_SLIM=1 enabled");
        }
        on
    })
}

/// `W14C-11` (`87-lnx-xsp`, hygiene audit `V7-A7c`): opt-in `LARP_RT_OFF_FREE=1`
/// paired with `LARP_RAY_TRACING=off` answers bottom-level prebuilds with `0` (~50 MiB BLAS
/// saved). Kept default OFF pending `#24` compatibility verification; Stage 0 activation is
/// tracked by [`SKIPPED_BOTTOMS`] and emitted in `report()`.
fn rt_off_free_wanted(switch: &str, ray_tracing: &str) -> bool {
    matches!(switch, "1" | "on" | "true" | "yes") && ray_tracing == "off"
}

fn skips_bottoms() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let get = |k: &str| std::env::var(k).unwrap_or_default().trim().to_ascii_lowercase();
        let on = rt_off_free_wanted(&get("LARP_RT_OFF_FREE"), &get("LARP_RAY_TRACING"));
        if on {
            tracing::info!(
                "host ray tracing (LARP_RT_OFF_FREE=1): ray tracing is off; skipping bottom-level prebuilds"
            );
        }
        on
    })
}

/// RT-off zero-size guard (`W23A-4(b)`, ref `20-tequila bbc5af52`, `GPL-3.0-or-later`):
/// prevents breakpoint `0x80000003` when `skips_bottoms()` yields `0` bytes for an
/// `of_heap` request by returning `least` bytes instead of zero.
#[inline]
pub(crate) fn room_for(rt_on: bool, bytes: u64, of_heap: bool, least: u64) -> Option<u64> {
    match bytes {
        0 if !rt_on => of_heap.then_some(least),
        _ => Some(bytes),
    }
}

pub(crate) static SKIPPED_BOTTOMS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
#[test]
fn ns3_15_rt_guards_unbuilt_room_for_and_drain_gen() {
    const AMD: u32 = 0x1002;
    assert!(leaves_out_for(None, ENDLESS_ON_EMPTY, AMD, false));
    assert!(!leaves_out_for(None, ENDLESS_ON_EMPTY, AMD, true));
    assert!(!leaves_out_for(None, ENDLESS_ON_EMPTY, 0x10DE, false));
    assert!(!leaves_out_for(None, "1111111111111111", AMD, false));
    assert!(leaves_out_for(Some(true), "1111111111111111", 0x10DE, false));
    assert!(!leaves_out_for(Some(false), ENDLESS_ON_EMPTY, AMD, false));
    assert!(!tells_left_out(0, 0, 0, 9));
    assert!(!tells_left_out(21, 0, 7, 7));
    assert!(tells_left_out(21, 0, 7, 8));
    let blocks = BTreeMap::from([(0x1000, 0x100u64)]);
    assert!(in_blocks(&blocks, 0x1000, |l| *l));
    assert!(in_blocks(&blocks, 0x10FF, |l| *l));
    assert!(!in_blocks(&blocks, 0x1100, |l| *l));
    assert_eq!(room_for(false, 0, true, 256), Some(256));
    assert_eq!(room_for(false, 0, false, 256), None);
    assert_eq!(room_for(true, 0, true, 256), Some(0));
    assert_eq!(room_for(false, 1024, true, 256), Some(1024));
    assert!(return_allowed(3, 3));
    assert!(!return_allowed(2, 3));
}

pub(crate) fn prebuild(inputs: u64, stream: u64) -> Option<[u64; 3]> {
    let Some(ready) = ready() else {
        C[C_PREBUILD_CONSOLE].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if stream != 0 {
        C[C_PREBUILD_STREAM].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                stream = format_args!("{stream:#x}"),
                "host ray tracing: a prebuild with a stream description; answered with the host's sizes of its \
                 inputs, the description not read"
            );
        });
    }
    let stand_in = ready.empty_gpu;
    let sized = header(inputs).and_then(|h| {
        if !h.top && skips_bottoms() {
            SKIPPED_BOTTOMS.fetch_add(1, Ordering::Relaxed);
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            if let Some(min_bytes) = room_for(false, info.ResultDataMaxSizeInBytes, true, 256) {
                info.ResultDataMaxSizeInBytes = min_bytes;
            }
            return Ok((false, None, info));
        }
        let mut geometries = Vec::new();
        if !h.top {
            let n = committed_array_cap(h.descs, h.count, 56) as u64;
            for i in 0..n {
                geometries.push(describe(h.descs + i * 56, stand_in)?.desc);
            }
        }
        let key = prebuild_cache_key_for_geoms(h.top, h.flags & !0x20, h.count, &geometries, |_| 0);
        if let Some(info) = prebuild_cache_get(&key) {
            return Ok((h.top, h.top.then_some(h.count), info));
        }
        let instances = if h.top && h.count > 0 { stand_in } else { 0 };
        let full_tlas = h.top && full_tlas_builds();
        let flags = if full_tlas { h.flags & !0x20 } else { h.flags };
        let inputs = host_inputs(h.top, flags, h.count, &geometries, instances);
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        unsafe { ready.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        if !h.top {
            crate::posfetch::note_prebuild(&ready.device, &inputs, &info);
        }
        prebuild_cache_put(key, info);
        Ok((h.top, h.top.then_some(h.count), info))
    });
    match sized {
        Ok((top, top_count, info)) => {
            C[if top { C_PREBUILD_TOP } else { C_PREBUILD_BOTTOM }].fetch_add(1, Ordering::Relaxed);
            if let Some(count) = top_count.filter(|_| info.ResultDataMaxSizeInBytes > 0) {
                let mut asked = top_asks();
                let most = asked.entry(info.ResultDataMaxSizeInBytes).or_insert(0);
                *most = (*most).max(count);
            }
            // A scratch of 0 is the title's word for no structure as much as a result of 0;
            // D3D12 may need none for a structure it builds: the title is told 256 bytes (the
            // scratch's alignment) for it.
            let result = info.ResultDataMaxSizeInBytes;
            let scratch = if result > 0 { info.ScratchDataSizeInBytes.max(256) } else { info.ScratchDataSizeInBytes };
            let update = update_scratch(top && full_tlas_builds(), scratch, info.UpdateScratchDataSizeInBytes);
            Some([result, scratch, update])
        }
        Err(r) => {
            r.zero();
            Some([0; 3])
        }
    }
}

/// A geometry description (56 bytes) at `g` in host form ([`describe`], with the build's
/// addresses), the packed index buffer to decode for it: (host address and bias, triangles,
/// corner swap), the quantised positions to decode for it: (host address and bias of the
/// header, stride), its transform (title address, the 48 bytes there now; the description's
/// `Transform3x4` is set by [`place_transforms`]), and its title side.
/// Returns a valid empty (0-triangle) D3D12 triangle geometry descriptor matching
/// `desc`'s host vertex format, stride, and geometry flags, with null GPU addresses
/// and `DXGI_FORMAT_UNKNOWN` index format (`W10A-4`).
fn empty_triangle_desc(desc: D3D12_RAYTRACING_GEOMETRY_DESC) -> D3D12_RAYTRACING_GEOMETRY_DESC {
    // SAFETY: triangle descriptions (`describe_words` makes only those).
    let t = unsafe { desc.Anonymous.Triangles };
    D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: desc.Flags,
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT_UNKNOWN,
                VertexFormat: t.VertexFormat,
                IndexCount: 0,
                VertexCount: 0,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: 0,
                    StrideInBytes: t.VertexBuffer.StrideInBytes,
                },
            },
        },
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn geometry(
    g: u64,
    copies: &mut CopyBatch,
    shadow_cache: Option<&mut ShadowCache>,
    dir_pin: &mut Option<crate::shadow::DirPin>,
    pin_on_miss: bool,
    packed_ib: Option<&mut PackedIbCache>,
    allow_empty_meshlet: bool,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64), u32, bool, u32)>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        (u64, bool, u32),
        (u64, u64),
        Seen,
        Option<Refusal>,
    ),
    Refusal,
> {
    let words = match read::<[u32; 14]>(g) {
        Some(w) => w,
        None => {
            return if read::<u32>(g).is_some_and(|ty| ty != 0) {
                Err(Refusal::Procedural)
            } else {
                Err(Refusal::Unreadable)
            };
        }
    };
    geometry_from_words(
        words,
        None,
        copies,
        shadow_cache,
        dir_pin,
        pin_on_miss,
        packed_ib,
        allow_empty_meshlet,
    )
}

#[inline]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn geometry_from_words(
    w: [u32; 14],
    pre_transform: Option<[u32; 12]>,
    copies: &mut CopyBatch,
    shadow_cache: Option<&mut ShadowCache>,
    dir_pin: &mut Option<crate::shadow::DirPin>,
    pin_on_miss: bool,
    mut packed_ib: Option<&mut PackedIbCache>,
    allow_empty_meshlet: bool,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64), u32, bool, u32)>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        (u64, bool, u32),
        (u64, u64),
        Seen,
        Option<Refusal>,
    ),
    Refusal,
> {
    geometry_from_words_core(
        w,
        pre_transform,
        copies,
        shadow_cache,
        allow_empty_meshlet,
        |batch, cache, at, len| {
            if let Some(cache) = cache {
                cache.find(at, len, batch, dir_pin, pin_on_miss).ok_or(Refusal::NoCopy)
            } else {
                find_shadow_uncached(at, len, batch).ok_or(Refusal::NoCopy)
            }
        },
        |ib| match packed_ib.as_deref_mut() {
            Some(c) => c.inspect(ib),
            None => crate::bvh::inspect_packed_indices(ib),
        },
    )
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
fn geometry_from_words_with(
    w: [u32; 14],
    copies: &mut Vec<(Arc<crate::shadow::Shadow>, u64, u64)>,
    allow_empty_meshlet: bool,
    mut find_shadow: impl FnMut(u64, u64) -> Result<Arc<crate::shadow::Shadow>, Refusal>,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64), u32, bool, u32)>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        (u64, bool, u32),
        (u64, u64),
        Seen,
        Option<Refusal>,
    ),
    Refusal,
> {
    let mut batch = CopyBatch::default();
    let res = geometry_from_words_core(
        w,
        None,
        &mut batch,
        None,
        allow_empty_meshlet,
        |batch, _, at, len| {
            let c = find_shadow(at, len)?;
            let gpu = c.gpu(at);
            let buffer_gpu = c.buffer_gpu();
            let left = c.left(at);
            let owned = c.owned();
            let held_idx = batch.intern(c);
            Ok(ShadowHit { gpu, buffer_gpu, left, held_idx, owned, only_held: false })
        },
        crate::bvh::inspect_packed_indices,
    )?;
    for &(idx, at, len) in &batch.ranges {
        copies.push((Arc::clone(&batch.held[idx as usize]), at, len));
    }
    Ok(res)
}

#[inline]
#[allow(clippy::type_complexity)]
fn make_empty_geometry_result(
    desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    stride: u64,
    vertex_format: u32,
    why: Refusal,
) -> (
    D3D12_RAYTRACING_GEOMETRY_DESC,
    Option<((u64, u64), u32, bool, u32)>,
    Option<((u64, u64), u32)>,
    Option<(u64, [u32; 12])>,
    (u64, bool, u32),
    (u64, u64),
    Seen,
    Option<Refusal>,
) {
    #[cfg(feature = "diagnostics")]
    let seen = Source {
        vertices_at: 0,
        indices_at: 0,
        transform_at: 0,
        stride,
        vertex_format,
        index_format: 0,
        swap: false,
        vertices: 0,
        indices: 0,
    };
    #[cfg(not(feature = "diagnostics"))]
    let seen = {
        let _ = (stride, vertex_format);
    };
    (empty_triangle_desc(desc), None, None, None, (0, false, 0), (0, 0), seen, Some(why))
}

#[allow(clippy::type_complexity)]
fn geometry_from_words_core(
    w: [u32; 14],
    pre_transform: Option<[u32; 12]>,
    copies: &mut CopyBatch,
    mut shadow_cache: Option<&mut ShadowCache>,
    allow_empty_meshlet: bool,
    mut find_shadow: impl FnMut(&mut CopyBatch, Option<&mut ShadowCache>, u64, u64) -> Result<ShadowHit, Refusal>,
    mut inspect_ib: impl FnMut(u64) -> crate::bvh::PackedIndices,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64), u32, bool, u32)>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        (u64, bool, u32),
        (u64, u64),
        Seen,
        Option<Refusal>,
    ),
    Refusal,
> {
    let Described { mut desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, comp, swap } =
        describe_words(w, 0)?;
    let copies_mark = copies.mark();
    // The title's bytes now: it wrote them before the call and does not again while the
    // record is in use ([`Job::transforms`]).
    let transform_bytes = if transform != 0 {
        let words = match pre_transform {
            Some(w) => w,
            None => read::<[u32; 12]>(transform).ok_or(Refusal::Unreadable)?,
        };
        Some((transform, words))
    } else {
        None
    };
    // Vertex format 16, the console's quantised position ([`POSITIONS`]): its header, before
    // the vertex buffer, is read with the vertices from the same host copy.
    let quantised = vertex_format == 16;
    let mut positions = None;
    let mut vb_base = 0u64;
    let vertex_gpu = if vertices > 0 {
        let len = u64::from(vertices - 1) * stride + vertex_bytes(vertex_format);
        let gpu_res: Result<u64, Refusal> = (|| {
            if quantised {
                let header = vb.checked_sub(HEADER).ok_or(Refusal::Header)?;
                // Readable title memory: a page that is not reads as zeros in a
                // copy. A piece's address is not memory: its system copy is
                // read (`crate::pieces`), and a header outside the vertex
                // buffer's piece is counted.
                #[cfg(feature = "diagnostics")]
                crate::pieces::header(header, vb);
                match crate::pieces::resolve_header(header, HEADER) {
                    crate::pieces::HeaderProbe::ValidDecommitted => {}
                    crate::pieces::HeaderProbe::OutOfBounds => return Err(Refusal::Header),
                    crate::pieces::HeaderProbe::ReadAt(addr) => {
                        read::<[u32; 8]>(addr).ok_or(Refusal::Header)?;
                    }
                }
                let hit = find_shadow(copies, shadow_cache.as_deref_mut(), header, HEADER + len)?;
                vb_base = hit.buffer_gpu;
                copies.record(hit.held_idx, hit.only_held, header, HEADER + len);
                Ok(hit.gpu + HEADER)
            } else {
                let hit = find_shadow(copies, shadow_cache.as_deref_mut(), vb, len)?;
                vb_base = hit.buffer_gpu;
                copies.record(hit.held_idx, hit.only_held, vb, len);
                Ok(hit.gpu)
            }
        })();
        let gpu = match gpu_res {
            Ok(g) => g,
            Err(r @ (Refusal::NoCopy | Refusal::Header)) if allow_empty_meshlet && index_format == 53 => {
                match inspect_ib(ib) {
                    crate::bvh::PackedIndices::Cleared
                    | crate::bvh::PackedIndices::Unreadable
                    | crate::bvh::PackedIndices::Invalid => {
                        copies.truncate(copies_mark, shadow_cache.as_deref_mut());
                        return Ok(make_empty_geometry_result(desc, stride, vertex_format, Refusal::Unreadable));
                    }
                    crate::bvh::PackedIndices::Bytes(ilen)
                        if find_shadow(copies, shadow_cache.as_deref_mut(), ib, ilen).is_err() =>
                    {
                        copies.truncate(copies_mark, shadow_cache.as_deref_mut());
                        return Ok(make_empty_geometry_result(desc, stride, vertex_format, Refusal::NoCopy));
                    }
                    _ => return Err(r),
                }
            }
            Err(r) => return Err(r),
        };
        if gpu % comp != 0 {
            return Err(Refusal::Alignment);
        }
        if quantised {
            let header = gpu - HEADER;
            let (base, bias) = megakernel::window_for(vb_base, header, HEADER + len);
            // (the decoded buffer's address is set when it is made)
            positions = Some(((base, u64::from(bias)), stride as u32));
            0
        } else {
            gpu
        }
    } else {
        0
    };
    let mut ib_base = 0u64;
    let (index_gpu, decode) = match index_format {
        0 => (0, None),
        57 | 42 => {
            let size = if index_format == 57 { 2 } else { 4 };
            let ilen = u64::from(indices) * size;
            let hit = find_shadow(copies, shadow_cache.as_deref_mut(), ib, ilen)?;
            ib_base = hit.buffer_gpu;
            let gpu = hit.gpu;
            copies.record(hit.held_idx, hit.only_held, ib, ilen);
            if gpu % size != 0 {
                return Err(Refusal::Alignment);
            }
            (gpu, None)
        }
        // 53 ([`describe`] takes no other)
        _ => {
            let len = match inspect_ib(ib) {
                crate::bvh::PackedIndices::Bytes(len) => len,
                crate::bvh::PackedIndices::Cleared
                | crate::bvh::PackedIndices::Unreadable
                | crate::bvh::PackedIndices::Invalid => {
                    if allow_empty_meshlet {
                        copies.truncate(copies_mark, shadow_cache.as_deref_mut());
                        return Ok(make_empty_geometry_result(desc, stride, vertex_format, Refusal::Unreadable));
                    }
                    return Err(Refusal::Unreadable);
                }
            };
            let hit = match find_shadow(copies, shadow_cache.as_deref_mut(), ib, len) {
                Ok(hit) => hit,
                Err(Refusal::NoCopy) if allow_empty_meshlet => {
                    copies.truncate(copies_mark, shadow_cache.as_deref_mut());
                    return Ok(make_empty_geometry_result(desc, stride, vertex_format, Refusal::NoCopy));
                }
                Err(r) => return Err(r),
            };
            ib_base = hit.buffer_gpu;
            let gpu = hit.gpu;
            if gpu % 4 != 0 {
                return Err(Refusal::Alignment);
            }
            let src_bytes = (hit.left.min(0x7FFF_FFFC) as u32) & !3u32;
            copies.record(hit.held_idx, hit.only_held, ib, len);
            let (base, bias) = megakernel::window_for(ib_base, gpu, u64::from(src_bytes));
            // (the decoded buffer's address is set when it is made)
            (0, Some(((base, u64::from(bias)), indices / 3, swap, src_bytes)))
        }
    };
    // SAFETY: triangle descriptions (`describe` makes only those).
    unsafe {
        let t = &mut desc.Anonymous.Triangles;
        t.Transform3x4 = 0;
        t.IndexBuffer = index_gpu;
        t.VertexBuffer.StartAddress = vertex_gpu;
    }
    #[cfg(feature = "diagnostics")]
    let seen = Source {
        vertices_at: vb,
        indices_at: ib,
        transform_at: transform,
        stride,
        vertex_format,
        index_format,
        swap,
        vertices,
        indices,
    };
    #[cfg(not(feature = "diagnostics"))]
    let seen = ();
    Ok((desc, decode, positions, transform_bytes, (vb, quantised, stride as u32), (vb_base, ib_base), seen, None))
}

/// Puts the jobs' transforms ([`Job::transforms`]) in `l`'s upload memory, 48 bytes each (on
/// 16 bytes, as D3D12 asks), and points their geometries' `Transform3x4` there. Also returns
/// the backing upload chunk resource `(chunk_gpu, chunk_width)` so bindless SM 6.6
/// `TRIANGLES_MEGA_BINDLESS` can create a raw SRV descriptor without extra allocations.
/// Without upload memory the jobs that have transforms are taken out (counted: no buffer) and
/// their structures lose any host structure. In diagnostics builds the title's bytes are read
/// again when the list is submitted, where the mirror read them before, and compared
/// ([`transforms_checked`]).
fn place_transforms_count(
    l: &HostList,
    jobs: &mut [Job],
    n: usize,
) -> Option<(u64, ID3D12Resource, u64, u64)> {
    if n == 0 {
        return None;
    }
    let Some((buf, off, chunk_gpu, chunk_width, data)) = l.scratch_view_meta(48 * n as u64) else {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        for job in jobs {
            if !job.transforms.is_empty() {
                *job = Job::refusal(job.dest);
            }
        }
        return None;
    };
    let gpu = chunk_gpu + off;
    let res = buf.to_owned();
    let mut at = 0u64;
    for job in jobs.iter_mut() {
        for &(g, _, bytes) in &job.transforms {
            // SAFETY: `data` maps `48 * n` bytes of upload memory the list holds until it is
            // reset; `at` stays below that.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), data.add(at as usize), 48) };
            job.geometries[g].Anonymous.Triangles.Transform3x4 = gpu + at;
            at += 48;
        }
    }
    C[C_TRANSFORMS].fetch_add(n as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let kept: Vec<(u64, [u32; 12])> =
            jobs.iter().flat_map(|j| j.transforms.iter().map(|&(_, at, bytes)| (at, bytes))).collect();
        l.defer_host(move || transforms_checked(&kept));
    }
    Some((gpu, res, chunk_gpu, chunk_width))
}

/// The transforms' check (diagnostics builds), at the
/// submission of the list a call's builds were recorded on: the title's 48 bytes at each
/// transform's address against those read at the call ([`TRANSFORM_CHECK`]).
#[cfg(feature = "diagnostics")]
fn transforms_checked(kept: &[(u64, [u32; 12])]) {
    for &(at, bytes) in kept {
        let mut now = [0u32; 12];
        // SAFETY: plain data of 48 bytes.
        let to = unsafe { std::slice::from_raw_parts_mut(now.as_mut_ptr().cast::<u8>(), 48) };
        let i = if !crate::host::read_title(at as *const u8, to) {
            T_UNREADABLE
        } else if now != bytes {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    "host ray tracing: a geometry transform changed in title memory between the title's build call and \
                     the submission of its list, the build used the bytes at the call (the first 8 are said)"
                );
            }
            T_CHANGED
        } else {
            T_SAME
        };
        TRANSFORM_CHECK[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The transforms' check since the last report: the same at the submission, changed, not
/// readable.
#[cfg(feature = "diagnostics")]
static TRANSFORM_CHECK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
const T_SAME: usize = 0;
#[cfg(feature = "diagnostics")]
const T_CHANGED: usize = 1;
#[cfg(feature = "diagnostics")]
const T_UNREADABLE: usize = 2;

// ---- `V3-2.2`: Asynchronous FIFO RT compute command-list recording worker ----

#[inline(always)]
fn p78_prof_enabled() -> bool {
    static CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    let v = CACHE.load(Ordering::Relaxed);
    if v != u8::MAX {
        return v != 0;
    }
    p78_prof_enabled_init(&CACHE)
}

#[cold]
#[inline(never)]
fn p78_prof_enabled_init(cache: &std::sync::atomic::AtomicU8) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("LARP_P78_PROFILE").is_some_and(|v| v == "1"));
    cache.store(u8::from(on), Ordering::Release);
    on
}

const WAIT_LAUNCH: usize = 0;
const WAIT_SIZE_COPIED: usize = 1;
const WAIT_FREED: usize = 2;
const WAIT_RELEASED: usize = 3;
const WAIT_STRUCTURE: usize = 4;
const WAIT_SHOW: usize = 5;
const WAIT_BUILT: usize = 6;
const WAIT_REHYD: usize = 7;
const WAIT_COPY: usize = 8;
const WAIT_OTHER: usize = 9;
const WAIT_KINDS: usize = 10;

struct P78RtProf {
    built_calls: AtomicU64,
    built_prep_ns: AtomicU64,
    job_hdr_calls: AtomicU64,
    job_hdr_ns: AtomicU64,
    inst_arr_calls: AtomicU64,
    inst_arr_ns: AtomicU64,
    enq_rec_calls: AtomicU64,
    enq_rec_ns: AtomicU64,
    wait_rec_fast: AtomicU64,
    async_enq_calls: AtomicU64,
    async_enq_ns: AtomicU64,
    sync_rec_calls: AtomicU64,
    sync_rec_ns: AtomicU64,
    rehyd_calls: AtomicU64,
    rehyd_ns: AtomicU64,
    copy_calls: AtomicU64,
    copy_ns: AtomicU64,
    wait_slow_calls: [AtomicU64; WAIT_KINDS],
    wait_slow_ns: [AtomicU64; WAIT_KINDS],
}

static P78_RT_PROF: P78RtProf = P78RtProf {
    built_calls: AtomicU64::new(0),
    built_prep_ns: AtomicU64::new(0),
    job_hdr_calls: AtomicU64::new(0),
    job_hdr_ns: AtomicU64::new(0),
    inst_arr_calls: AtomicU64::new(0),
    inst_arr_ns: AtomicU64::new(0),
    enq_rec_calls: AtomicU64::new(0),
    enq_rec_ns: AtomicU64::new(0),
    wait_rec_fast: AtomicU64::new(0),
    async_enq_calls: AtomicU64::new(0),
    async_enq_ns: AtomicU64::new(0),
    sync_rec_calls: AtomicU64::new(0),
    sync_rec_ns: AtomicU64::new(0),
    rehyd_calls: AtomicU64::new(0),
    rehyd_ns: AtomicU64::new(0),
    copy_calls: AtomicU64::new(0),
    copy_ns: AtomicU64::new(0),
    wait_slow_calls: [const { AtomicU64::new(0) }; WAIT_KINDS],
    wait_slow_ns: [const { AtomicU64::new(0) }; WAIT_KINDS],
};

fn maybe_log_p78_rt_prof() {
    if !p78_prof_enabled() {
        return;
    }
    let bc = P78_RT_PROF.built_calls.load(Ordering::Relaxed);
    if bc == 0 || !bc.is_multiple_of(2400) {
        return;
    }
    let prep = P78_RT_PROF.built_prep_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let jfh = P78_RT_PROF.job_hdr_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let jfhc = P78_RT_PROF.job_hdr_calls.load(Ordering::Relaxed);
    let iarr = P78_RT_PROF.inst_arr_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let iarrc = P78_RT_PROF.inst_arr_calls.load(Ordering::Relaxed);
    let erec = P78_RT_PROF.enq_rec_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let erecc = P78_RT_PROF.enq_rec_calls.load(Ordering::Relaxed);
    let wfast = P78_RT_PROF.wait_rec_fast.load(Ordering::Relaxed);
    let aenq = P78_RT_PROF.async_enq_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let ac = P78_RT_PROF.async_enq_calls.load(Ordering::Relaxed);
    let srec = P78_RT_PROF.sync_rec_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let sc = P78_RT_PROF.sync_rec_calls.load(Ordering::Relaxed);
    let rehyd = P78_RT_PROF.rehyd_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let rc = P78_RT_PROF.rehyd_calls.load(Ordering::Relaxed);
    let copy = P78_RT_PROF.copy_ns.load(Ordering::Relaxed) as f64 / 1e6;
    let cc = P78_RT_PROF.copy_calls.load(Ordering::Relaxed);
    let w_ms = |k: usize| P78_RT_PROF.wait_slow_ns[k].load(Ordering::Relaxed) as f64 / 1e6;
    let w_c = |k: usize| P78_RT_PROF.wait_slow_calls[k].load(Ordering::Relaxed);
    tracing::info!(
        built_calls = bc,
        built_prep_ms = format_args!("{prep:.1}"),
        job_hdr = format_args!("{jfhc}/{jfh:.1}ms"),
        inst_arr = format_args!("{iarrc}/{iarr:.1}ms"),
        enq_rec = format_args!("{erecc}/{erec:.1}ms"),
        w_rec_fast = wfast,
        async_enq_calls = ac,
        async_enq_ms = format_args!("{aenq:.1}"),
        sync_rec_calls = sc,
        sync_rec_ms = format_args!("{srec:.1}"),
        rehyd_calls = rc,
        rehyd_ms = format_args!("{rehyd:.1}"),
        copy_calls = cc,
        copy_ms = format_args!("{copy:.1}"),
        w_launch = format_args!("{}/{:.1}ms", w_c(WAIT_LAUNCH), w_ms(WAIT_LAUNCH)),
        w_szcpy = format_args!("{}/{:.1}ms", w_c(WAIT_SIZE_COPIED), w_ms(WAIT_SIZE_COPIED)),
        w_freed = format_args!("{}/{:.1}ms", w_c(WAIT_FREED), w_ms(WAIT_FREED)),
        w_rel = format_args!("{}/{:.1}ms", w_c(WAIT_RELEASED), w_ms(WAIT_RELEASED)),
        w_struct = format_args!("{}/{:.1}ms", w_c(WAIT_STRUCTURE), w_ms(WAIT_STRUCTURE)),
        w_show = format_args!("{}/{:.1}ms", w_c(WAIT_SHOW), w_ms(WAIT_SHOW)),
        w_built = format_args!("{}/{:.1}ms", w_c(WAIT_BUILT), w_ms(WAIT_BUILT)),
        w_rehyd = format_args!("{}/{:.1}ms", w_c(WAIT_REHYD), w_ms(WAIT_REHYD)),
        w_copy = format_args!("{}/{:.1}ms", w_c(WAIT_COPY), w_ms(WAIT_COPY)),
        w_other = format_args!("{}/{:.1}ms", w_c(WAIT_OTHER), w_ms(WAIT_OTHER)),
        "p78 rt breakdown (LARP_P78_PROFILE=1)"
    );
}

/// `LARP_RT_ASYNC_RECORD` (default ON; `0`/`off`/`false`/`no` disables):
/// offloads `record_jobs` & `record_copy` for movable `buildq::COMPUTE` batches onto a
/// dedicated FIFO `larp-rt-record` worker thread so `phase 78` (`build_b`) returns
/// immediately after `copy.refresh` + `note_rt_write`.
/// `LARP_RT_ASYNC_TLAS` (default ON; `0`/`off`/`false`/`no` disables):
/// Top-level acceleration structure builds (`has_top == true`, only 1–3 calls/frame)
/// are offloaded onto `larp-rt-record` now that all four identified async-TLAS hazards
/// are closed and live-verified on RTX 3080 Ti (`Tour-Explosion` `infgpu` +1.2 FPS /
/// 1% +1.7 / 0 hitches, `1440p` +0.7 FPS / 1% +2.3 / hitches 348->132 / Prep -0.20 ms /
/// VRAM -267 MiB, `city` 3/3 PNGs clean, `0` errors):
/// 1. `shown_built` holds `Remake` behind `LaunchGate` on the `buildq` compute `HostList`, armed
///    via `Pending::post_launched_handle` (after `queue_execute` + `queue_signal`), so `Remake` only
///    enters `host::retire` once `buildq::retire()` sees `q.fence >= sig` (closing the prior
///    `p.defer_on_launch` premature-drop `0x887A0006` hazard) and is disarmed if abandoned.
/// 2. `Shown::build_seq` rejects stale `Remake` drops if `host::bury()` `swap_remove` reorders
///    two completions in the same submission bucket.
/// 3. `wait_if_any_inflight_dest*` gates on `RT_RECORD_TOP_SEQ` (plus exact per-dest `max_seq`
///    instead of over-draining `RT_RECORD_ENQUEUED`) so title-thread `MAP`/`LIVE` mutations
///    (`freed`, `released`, `reuse`, `clear_destination`) never overtake an unrecorded TLAS.
/// 4. `record_inner` pre-populates `job.array = instance_array(job)` on the title thread before
///    enqueuing, so `larp-rt-record` never calls `range_at` (title BVH arena lock) under `p.list`.
#[inline]
fn rt_async_tlas_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_ASYNC_TLAS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        tracing::info!(
            on,
            "rt async TLAS recording (LARP_RT_ASYNC_TLAS=0 disables)"
        );
        on
    })
}

#[inline]
fn omm_eligible_geometry(flags: D3D12_RAYTRACING_GEOMETRY_FLAGS) -> bool {
    (flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) == 0
}

#[inline]
fn writes_position_arrays() -> bool {
    crate::shader_replace::positions_read() && !crate::posfetch::skip_copies() && !slim::skip_positions()
}

#[inline]
fn rt_async_prepost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_ASYNC_PREPOST")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

#[inline]
fn rt_async_copy_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_ASYNC_COPY")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

#[inline]
fn rt_async_record_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_ASYNC_RECORD")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if on {
            tracing::info!("LARP_RT_ASYNC_RECORD=1: movable RT buildq recording offloaded to larp-rt-record worker");
        } else {
            tracing::info!("LARP_RT_ASYNC_RECORD=0: recording movable RT buildq batches synchronously");
        }
        on
    })
}

enum AsyncRecordPayload {
    Builds {
        pending: Arc<buildq::Pending>,
        copies: Vec<Arc<crate::shadow::Shadow>>,
        jobs: Vec<Job>,
        pre_post: Option<(Arc<PostBuild>, u32)>,
        cache_after: Option<(Vec<(u64, cache::Keyed, u64)>, Arc<AtomicBool>)>,
        pending_keeps: TopKeeps,
    },
    Copy {
        pending: Arc<buildq::Pending>,
        dest: u64,
        source: u64,
        compact: Option<u64>,
        size: u64,
        placement: BlockRange,
        span: Option<Arc<Span>>,
    },
    /// Deferred `rt::freed` arena/single-address removal executed in strict FIFO order
    /// behind any earlier TLAS/BLAS/copy so `freed()` never blocks on `RT_RECORD_TOP_SEQ`.
    FreeAt {
        at: u64,
    },
    /// Deferred `rt::freed` block removal executed in strict FIFO order behind earlier jobs.
    FreeBlock {
        at: u64,
        to: u64,
    },
    /// Deferred `rt::released` streaming-range removal executed in strict FIFO order so
    /// `released()` never stalls under the title's pager lock.
    ReleasedRange {
        from: u64,
        to: u64,
    },
}

struct AsyncRecordJob {
    seq: u64,
    ready: Option<&'static Ready>,
    payload: AsyncRecordPayload,
    post_dests: Vec<u64>,
}

// SAFETY: `Ready` is `'static` and thread-safe (`ID3D12Device` / immutable pipelines);
// `Pending` is `Send + Sync`; `Shadow` is `Send + Sync`; `Job`/`BlockRange`/`Span` own
// plain D3D12 POD descriptions and free-threaded `ID3D12Resource` / `Arc` handles.
unsafe impl Send for AsyncRecordJob {}

/// Tracks `(refcount, max_seq)` for keys currently queued on the single FIFO `larp-rt-record`
/// worker so waiters sleep only up to the latest colliding sequence number.
#[derive(Default)]
struct InflightSeqs {
    entries: crate::host::FastMap<u64, (u32, u64)>,
}

impl InflightSeqs {
    #[inline]
    fn insert(&mut self, key: u64, seq: u64) {
        self.entries
            .entry(key)
            .and_modify(|(cnt, max_seq)| {
                *cnt += 1;
                *max_seq = (*max_seq).max(seq);
            })
            .or_insert((1, seq));
    }

    #[inline]
    fn remove(&mut self, key: u64) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.entries.entry(key) {
            if e.get().0 <= 1 {
                e.remove();
            } else {
                e.get_mut().0 -= 1;
            }
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn seq_of(&self, key: u64) -> Option<u64> {
        self.entries.get(&key).map(|&(_, seq)| seq)
    }

    fn max_seq_in_range(&self, from: u64, to: u64) -> u64 {
        let mut best = 0u64;
        for (&k, &(_, seq)) in &self.entries {
            if k >= from && k < to {
                best = best.max(seq);
            }
        }
        best
    }
}

/// Computes the exact `larp-rt-record` sequence a title-thread `MAP`/`LIVE` mutator must wait
/// for: at least any unrecorded TLAS (`top > done`) so the TLAS snapshots `LIVE` in title-API
/// order, and at least the latest colliding destination `colliding_seq` (`0` = no wait).
#[inline]
fn inflight_wait_target(done: u64, top: u64, colliding_seq: u64) -> u64 {
    let mut target = if top > done { top } else { 0 };
    if colliding_seq > done {
        target = target.max(colliding_seq);
    }
    target
}

/// Returns `true` when an async TLAS build targeting an existing `TOP_CACHE` entry with
/// matching `(gpu, resource, range)` is guaranteed to fit in-place without growing its
/// sparse span or failing destination/scratch capacity checks. Full rebuilds (`!may_update`)
/// never consult `old_size` or `UpdateScratchDataSizeInBytes`, so shrinking a sparse TLAS
/// relative to the previous frame remains eligible.
#[inline]
#[allow(clippy::too_many_arguments)]
fn top_job_in_place_eligible(
    may_update: bool,
    has_span: bool,
    placed_bytes: u64,
    block_range: u64,
    old_size: u64,
    full_bytes: u64,
    scratch_bytes: u64,
    update_scratch_bytes: u64,
    scratch_avail: Option<u64>,
) -> bool {
    if full_bytes > block_range || (may_update && old_size > block_range) {
        return false;
    }
    if has_span && (placed_bytes < full_bytes || (may_update && placed_bytes < old_size)) {
        return false;
    }
    if let Some(avail) = scratch_avail
        && (scratch_bytes > avail || (may_update && update_scratch_bytes > avail))
    {
        return false;
    }
    true
}

enum StructureWait {
    None,
    Hold(Arc<TopHoldSlot>),
    Wait(u64),
}

struct AsyncRecordState {
    queue: VecDeque<AsyncRecordJob>,
    inflight_dests: InflightSeqs,
    inflight_post_dests: InflightSeqs,
    /// Half-open `[from, to)` ranges of deferred `FreeBlock` / `ReleasedRange` jobs.
    inflight_ranges: Vec<(u64, u64, u64)>,
    /// Clean in-place TLAS rebuilds (`(dest, seq, slot)`), chaining up to
    /// [`MAX_TOP_HOLD_CHAIN`] pipelined full rebuilds; invalidated whenever any
    /// incompatible build/copy/free/range touches `dest`.
    inflight_top_holds: Vec<(u64, u64, Arc<TopHoldSlot>)>,
    /// Target sequence numbers of threads currently sleeping in `wait_async_record_slow`.
    waiter_targets: Vec<u64>,
}

impl AsyncRecordState {
    #[inline]
    fn min_waiter_target(&self) -> Option<u64> {
        self.waiter_targets.iter().copied().min()
    }

    #[inline]
    fn colliding_seq_of(&self, addr: u64) -> u64 {
        let mut best = self.inflight_dests.seq_of(addr).unwrap_or(0);
        for &(from, to, seq) in &self.inflight_ranges {
            if addr >= from && addr < to {
                best = best.max(seq);
            }
        }
        best
    }

    #[inline]
    fn colliding_seq_in_range(&self, from: u64, to: u64) -> u64 {
        let mut best = if self.inflight_dests.is_empty() {
            0
        } else {
            self.inflight_dests.max_seq_in_range(from, to)
        };
        for &(rf, rt, seq) in &self.inflight_ranges {
            if rf < to && from < rt {
                best = best.max(seq);
            }
        }
        best
    }

    #[inline]
    fn has_any_inflight(&self) -> bool {
        !self.inflight_dests.is_empty() || !self.inflight_ranges.is_empty()
    }

    #[inline]
    fn invalidate_top_hold(&mut self, addr: u64) {
        if !self.inflight_top_holds.is_empty() {
            self.inflight_top_holds.retain(|(d, _, _)| *d != addr);
        }
    }

    #[inline]
    fn invalidate_top_holds_in_range(&mut self, from: u64, to: u64) {
        if !self.inflight_top_holds.is_empty() {
            self.inflight_top_holds.retain(|&(d, _, _)| !(d >= from && d < to));
        }
    }

    #[inline]
    fn remove_range(&mut self, from: u64, to: u64, seq: u64) {
        if let Some(pos) = self.inflight_ranges.iter().position(|&(f, t, s)| f == from && t == to && s == seq) {
            self.inflight_ranges.swap_remove(pos);
        }
    }

    #[inline]
    fn try_register_top_hold(
        &mut self,
        dest: u64,
        seq: u64,
        done: u64,
        may_update: bool,
    ) -> Option<Arc<TopHoldSlot>> {
        let colliding = self.colliding_seq_of(dest);
        if colliding <= done {
            let slot = Arc::new(TopHoldSlot::new(None));
            if let Some(entry) = self.inflight_top_holds.iter_mut().find(|(d, _, _)| *d == dest) {
                entry.1 = seq;
                entry.2 = Arc::clone(&slot);
            } else {
                self.inflight_top_holds.push((dest, seq, Arc::clone(&slot)));
            }
            return Some(slot);
        }
        if !may_update
            && let Some(entry) = self.inflight_top_holds.iter_mut().find(|(d, s, _)| *d == dest && *s == colliding)
            && entry.2.depth < MAX_TOP_HOLD_CHAIN
        {
            let slot = Arc::new(TopHoldSlot::new(Some(Arc::clone(&entry.2))));
            entry.1 = seq;
            entry.2 = Arc::clone(&slot);
            return Some(slot);
        }
        None
    }

    #[inline]
    fn resolve_structure_wait(&self, addr: u64, done: u64) -> StructureWait {
        let colliding = self.colliding_seq_of(addr);
        if colliding <= done {
            return StructureWait::None;
        }
        if let Some((_, _, slot)) = self.inflight_top_holds.iter().find(|&&(d, s, _)| d == addr && s == colliding) {
            return StructureWait::Hold(Arc::clone(slot));
        }
        StructureWait::Wait(colliding)
    }

    #[inline]
    fn should_defer_free_at(&self, addr: u64, done: u64, top: u64) -> bool {
        top > done || self.colliding_seq_of(addr) > done
    }

    #[inline]
    fn should_defer_free_range(&self, from: u64, to: u64, done: u64, top: u64) -> bool {
        top > done || self.colliding_seq_in_range(from, to) > done
    }
}

struct AsyncRecordWorker {
    state: Mutex<AsyncRecordState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

static RT_RECORD_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static RT_RECORD_TOP_SEQ: AtomicU64 = AtomicU64::new(0);
/// Highest queued seq that may create, update, or remove a `TOP_CACHE` / `HEAP_SLOTS.built`
/// TLAS entry (`has_top` builds plus deferred frees/releases overlapping a live/queued TLAS).
static RT_RECORD_TOP_TOUCH_SEQ: AtomicU64 = AtomicU64::new(0);
static RT_RECORD_DONE: AtomicU64 = AtomicU64::new(0);
static RT_RECORD_POST_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static RT_RECORD_WORKER: OnceLock<AsyncRecordWorker> = OnceLock::new();

#[inline]
fn next_record_seq_locked() -> u64 {
    // Every writer to `RT_RECORD_ENQUEUED` holds `AsyncRecordWorker::state`.
    let seq = RT_RECORD_ENQUEUED.load(Ordering::Relaxed) + 1;
    RT_RECORD_ENQUEUED.store(seq, Ordering::Release);
    seq
}

thread_local! {
    static ON_ASYNC_RECORD_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
pub(super) fn on_async_record_thread() -> bool {
    ON_ASYNC_RECORD_THREAD.with(std::cell::Cell::get)
}

#[inline]
pub(super) fn is_async_record_done(target_seq: u64) -> bool {
    target_seq == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= target_seq
}

#[inline]
pub(super) fn is_async_record_done_seqcst(target_seq: u64) -> bool {
    target_seq == 0 || RT_RECORD_DONE.load(Ordering::SeqCst) >= target_seq
}

#[inline]
pub(super) fn note_wait_rec_fast() {
    if p78_prof_enabled() {
        P78_RT_PROF.wait_rec_fast.fetch_add(1, Ordering::Relaxed);
    }
}

/// Maximum BLAS jobs coalesced into a single `record_jobs` wave on `larp-rt-record`
/// when consecutive pure-BLAS `AsyncRecordPayload::Builds` jobs target the same
/// `buildq::Pending` compute list.
const MAX_COALESCED_BLAS_JOBS: usize = 256;

type CacheAfterBatch = (Vec<(u64, cache::Keyed, u64)>, Arc<AtomicBool>);

struct PoppedRecordJob {
    job: AsyncRecordJob,
    pre_posts: Vec<Arc<PostBuild>>,
    extra_cache_after: Vec<CacheAfterBatch>,
    pre_frees: Vec<AsyncRecordJob>,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn can_coalesce_blas_builds(
    same_pending: bool,
    first_has_top: bool,
    next_has_top: bool,
    cur_jobs: usize,
    next_jobs: usize,
    pre_posts_len: usize,
    _next_seq: u64,
    min_waiter_target: Option<u64>,
) -> bool {
    same_pending
        && !first_has_top
        && !next_has_top
        && cur_jobs + next_jobs <= MAX_COALESCED_BLAS_JOBS
        && pre_posts_len < u16::MAX as usize
        && min_waiter_target.is_none()
}

#[inline]
fn free_payload_range(payload: &AsyncRecordPayload) -> Option<(u64, u64)> {
    match *payload {
        AsyncRecordPayload::FreeAt { at } => Some((at, at.saturating_add(1))),
        AsyncRecordPayload::FreeBlock { at, to } => Some((at, to.max(at.saturating_add(1)))),
        AsyncRecordPayload::ReleasedRange { from, to } => Some((from, to.max(from.saturating_add(1)))),
        AsyncRecordPayload::Builds { .. } | AsyncRecordPayload::Copy { .. } => None,
    }
}

#[inline]
fn free_range_overlaps_jobs(from: u64, to: u64, jobs: &[Job]) -> bool {
    jobs.iter().any(|j| {
        let j_end = j.dest.saturating_add(j.placed_bytes.max(1));
        j.dest < to && from < j_end
    })
}

/// Pops the front `AsyncRecordJob` from `st.queue` and opportunistically merges
/// consecutive queued pure-BLAS `AsyncRecordPayload::Builds` targeting the exact
/// same `buildq::Pending` list (including across mixed `rehydrate` flags and
/// strictly disjoint interleaved `Free*` entries, which hoist into `pre_frees`
/// to execute strictly before `record_jobs`) into one `record_jobs` call.
/// Stops immediately whenever any waiter is sleeping (`!st.waiter_targets.is_empty()`),
/// or before any TLAS / `Copy` / overlapping `Free*` / different `Pending` list so
/// `wait_async_record` never stalls behind a 256-job mega-batch.
fn pop_coalesced_record_job(st: &mut AsyncRecordState) -> Option<PoppedRecordJob> {
    let mut first = st.queue.pop_front()?;
    let mut pre_posts: Vec<Arc<PostBuild>> = Vec::new();
    let mut extra_cache_after: Vec<CacheAfterBatch> = Vec::new();
    let mut pre_frees: Vec<AsyncRecordJob> = Vec::new();
    if let AsyncRecordPayload::Builds {
        ref pending,
        ref mut copies,
        ref mut jobs,
        ref mut pre_post,
        ..
    } = first.payload
    {
        if let Some((pb, _)) = pre_post.take() {
            pre_posts.push(pb);
        }
        let first_has_top = jobs.iter().any(|j| j.top);
        let min_waiter = st.min_waiter_target();
        if !first_has_top && min_waiter.is_none() {
            while jobs.len() < MAX_COALESCED_BLAS_JOBS {
                let mut skip_frees = 0usize;
                while let Some(item) = st.queue.get(skip_frees) {
                    let Some((f_from, f_to)) = free_payload_range(&item.payload) else {
                        break;
                    };
                    if free_range_overlaps_jobs(f_from, f_to, jobs) {
                        skip_frees = usize::MAX;
                        break;
                    }
                    skip_frees += 1;
                }
                if skip_frees == usize::MAX {
                    break;
                }
                let can_merge = match st.queue.get(skip_frees) {
                    Some(AsyncRecordJob {
                        seq: next_seq,
                        payload:
                            AsyncRecordPayload::Builds {
                                pending: next_pending,
                                jobs: next_jobs,
                                ..
                            },
                        ..
                    }) => can_coalesce_blas_builds(
                        Arc::ptr_eq(pending, next_pending),
                        first_has_top,
                        next_jobs.iter().any(|j| j.top),
                        jobs.len(),
                        next_jobs.len(),
                        pre_posts.len(),
                        *next_seq,
                        min_waiter,
                    ),
                    _ => false,
                };
                if !can_merge {
                    break;
                }
                for _ in 0..skip_frees {
                    pre_frees.push(st.queue.pop_front().expect("checked free entry"));
                }
                let next = st.queue.pop_front().expect("checked non-empty");
                first.seq = next.seq;
                first.post_dests.extend(next.post_dests);
                if let AsyncRecordPayload::Builds {
                    copies: next_copies,
                    jobs: mut next_jobs,
                    pre_post: next_pre_post,
                    cache_after: next_cache_after,
                    ..
                } = next.payload
                {
                    copies.extend(next_copies);
                    if let Some((pb, _)) = next_pre_post {
                        let buf_idx = pre_posts.len() as u16;
                        pre_posts.push(pb);
                        for j in &mut next_jobs {
                            if j.pre_post_slot.is_some() {
                                j.pre_post_buf = buf_idx;
                            }
                        }
                    }
                    jobs.extend(next_jobs);
                    if let Some(ca) = next_cache_after {
                        extra_cache_after.push(ca);
                    }
                }
            }
        }
    }
    Some(PoppedRecordJob { job: first, pre_posts, extra_cache_after, pre_frees })
}

fn async_record_worker() -> &'static AsyncRecordWorker {
    RT_RECORD_WORKER.get_or_init(|| {
        let worker = AsyncRecordWorker {
            state: Mutex::new(AsyncRecordState {
                queue: VecDeque::with_capacity(64),
                inflight_dests: InflightSeqs::default(),
                inflight_post_dests: InflightSeqs::default(),
                inflight_ranges: Vec::new(),
                inflight_top_holds: Vec::new(),
                waiter_targets: Vec::new(),
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        };
        let _ = std::thread::Builder::new()
            .name("larp-rt-record".into())
            .spawn(|| {
                ON_ASYNC_RECORD_THREAD.with(|c| c.set(true));
                crate::host::frame_thread();
                // Match `subrender_lpt` (`p78: build_b`), `larp-encode`, and `larp-submit` so
                // saturated frames cannot preempt `larp-rt-record` while sync TLAS waits on `done_cv`.
                // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for this thread.
                unsafe {
                    let _ = windows::Win32::System::Threading::SetThreadPriority(
                        windows::Win32::System::Threading::GetCurrentThread(),
                        windows::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL,
                    );
                }
                let w = RT_RECORD_WORKER.wait();
                let mut next_job: Option<PoppedRecordJob> = None;
                loop {
                    let popped = match next_job.take() {
                        Some(j) => j,
                        None => {
                            let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.queue.is_empty() {
                                st = w.work_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            pop_coalesced_record_job(&mut st).expect("non-empty")
                        }
                    };
                    {
                        let _zone = larp_tracy::zone!("rt::async_record_batch");
                        struct RtCpuTimer(std::time::Instant);
                        impl Drop for RtCpuTimer {
                            fn drop(&mut self) {
                                crate::hitch::add_rt_cpu_us(self.0.elapsed().as_micros() as u64);
                            }
                        }
                        let _rt_cpu_timer = RtCpuTimer(std::time::Instant::now());
                        let PoppedRecordJob { job, pre_posts, extra_cache_after, pre_frees } = popped;
                        for free in &pre_frees {
                            match free.payload {
                                AsyncRecordPayload::FreeAt { at } => {
                                    end_at(at);
                                    arrays_end(at, 1);
                                }
                                AsyncRecordPayload::FreeBlock { at, .. } => {
                                    free_block_now(at);
                                }
                                AsyncRecordPayload::ReleasedRange { from, to } => {
                                    released_now(from, to);
                                }
                                AsyncRecordPayload::Builds { .. } | AsyncRecordPayload::Copy { .. } => {}
                            }
                        }
                        let AsyncRecordJob { seq, ready, payload, post_dests } = job;
                        // Defer dropping `jobs` / `pre_posts` / `post_dests` / `pending` / `keeps`
                        // until after `RT_RECORD_DONE` is published and waiters are woken.
                        let mut drop_pending: Option<Arc<buildq::Pending>> = None;
                        let mut drop_keeps: TopKeeps = TopKeeps::Empty;
                        let mut done_range: Option<(u64, u64)> = None;
                        let mut done_pair: ([u64; 2], usize) = ([0; 2], 0);
                        let drop_jobs = match payload {
                            AsyncRecordPayload::Builds {
                                pending,
                                copies,
                                mut jobs,
                                pre_post: _,
                                cache_after,
                                pending_keeps,
                            } => {
                                let ready = ready.expect("Builds carries Ready");
                                let recorded = buildq::with_list(&pending, |c| {
                                    for run in build_runs(&mut jobs) {
                                        record_jobs(
                                            ready,
                                            c,
                                            None,
                                            run,
                                            Some(&pending),
                                            &pre_posts,
                                            &copies,
                                        );
                                    }
                                    if !copies.is_empty() {
                                        c.hold(Box::new(copies));
                                    }
                                });
                                if recorded.is_some() {
                                    if !pending_keeps.is_empty() {
                                        let tops = TOP_CACHE.read().unwrap_or_else(|e| e.into_inner());
                                        pending_keeps.for_each(|dest, hold| {
                                            if let Some((_, s)) = tops.iter().find(|&&(k, _)| k == dest) {
                                                let _ = hold.slot.set(TopKeepAlive::from(s));
                                            }
                                        });
                                    }
                                    for (keyed, sent) in cache_after.into_iter().chain(extra_cache_after) {
                                        for (dest, k, bytes) in keyed {
                                            let _ = cache::built_with_sent(Arc::clone(&sent), dest, k, bytes);
                                        }
                                    }
                                } else {
                                    clear_refusals(&jobs);
                                }
                                drop_keeps = pending_keeps;
                                drop_pending = Some(pending);
                                Some(jobs)
                            }
                            AsyncRecordPayload::Copy { pending, dest, source, compact, size, placement, span } => {
                                let ready = ready.expect("Copy carries Ready");
                                let _ = buildq::with_list(&pending, |c| {
                                    record_copy(
                                        ready,
                                        c,
                                        None,
                                        dest,
                                        source,
                                        compact,
                                        size,
                                        placement,
                                        span,
                                        Some(&pending),
                                    );
                                });
                                if source != dest {
                                    done_pair = ([dest, source], 2);
                                } else {
                                    done_pair = ([dest, 0], 1);
                                }
                                drop_pending = Some(pending);
                                None
                            }
                            AsyncRecordPayload::FreeAt { at } => {
                                end_at(at);
                                arrays_end(at, 1);
                                done_pair = ([at, 0], 1);
                                None
                            }
                            AsyncRecordPayload::FreeBlock { at, to } => {
                                free_block_now(at);
                                done_range = Some((at, to));
                                None
                            }
                            AsyncRecordPayload::ReleasedRange { from, to } => {
                                released_now(from, to);
                                done_range = Some((from, to));
                                None
                            }
                        };
                        let wake = {
                            let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
                            for free in &pre_frees {
                                match free.payload {
                                    AsyncRecordPayload::FreeAt { at } => {
                                        st.inflight_dests.remove(at);
                                    }
                                    AsyncRecordPayload::FreeBlock { at, to } => {
                                        st.remove_range(at, to, free.seq);
                                    }
                                    AsyncRecordPayload::ReleasedRange { from, to } => {
                                        st.remove_range(from, to, free.seq);
                                    }
                                    AsyncRecordPayload::Builds { .. } | AsyncRecordPayload::Copy { .. } => {}
                                }
                            }
                            if let Some(ref jobs) = drop_jobs {
                                for j in jobs {
                                    st.inflight_dests.remove(j.dest);
                                }
                            } else {
                                for &d in &done_pair.0[..done_pair.1] {
                                    st.inflight_dests.remove(d);
                                }
                            }
                            if let Some((from, to)) = done_range {
                                st.remove_range(from, to, seq);
                            }
                            if !st.inflight_top_holds.is_empty() {
                                st.inflight_top_holds.retain(|&(_, s, _)| s > seq);
                            }
                            if !post_dests.is_empty() {
                                RT_RECORD_POST_INFLIGHT.fetch_sub(post_dests.len() as u64, Ordering::AcqRel);
                                for &pd in &post_dests {
                                    st.inflight_post_dests.remove(pd);
                                }
                            }
                            // `SeqCst` pairs with `buildq::DEFERRED`'s `SeqCst` push count increment
                            // so `drain_deferred_ready()` and `launch_or_defer()` cannot miss each other.
                            RT_RECORD_DONE.store(seq, Ordering::SeqCst);
                            let wake = st.waiter_targets.iter().any(|&t| t <= seq);
                            // Pop & coalesce the next queued job under the same lock to halve mutex acquisitions.
                            next_job = pop_coalesced_record_job(&mut st);
                            wake
                        };
                        if wake {
                            w.done_cv.notify_all();
                        }
                        buildq::drain_deferred_ready();
                        drop(drop_jobs);
                        drop(pre_frees);
                        drop(pre_posts);
                        drop(drop_keeps);
                        drop(post_dests);
                        drop(drop_pending);
                    }
                }
            });
        worker
    })
}

fn enqueue_async_record(
    ready: &'static Ready,
    pending: Arc<buildq::Pending>,
    mut jobs: Vec<Job>,
    held_copies: Vec<Arc<crate::shadow::Shadow>>,
    cache_after: Option<(Vec<(u64, cache::Keyed, u64)>, Arc<AtomicBool>)>,
) {
    let _zone = larp_tracy::zone!("rt::enqueue_async_record");
    let prof_t0 = p78_prof_enabled().then(std::time::Instant::now);
    let w = async_record_worker();
    let mut has_top = false;
    let mut total_compactable = 0u64;
    let mut has_asked_posts = false;
    for j in &jobs {
        has_top |= j.top;
        if !j.refused && (j.flags & ALLOW_COMPACTION) != 0 {
            total_compactable += 1;
            has_asked_posts |= !j.posts.is_empty();
        }
    }
    // Pre-check which TLAS jobs qualify as clean in-place rebuilds (matching live
    // `TOP_CACHE` resource, GPU VA, and instance-array range) BEFORE locking `w.state`.
    let mut top_gen = 0u64;
    let mut layout_gen = 0u64;
    let mut eligible_stack = [(0u64, false); 4];
    let mut eligible_len = 0usize;
    let mut eligible_overflow: Vec<(u64, bool)> = Vec::new();
    if has_top {
        let write_array = writes_position_arrays();
        top_gen = TOP_CACHE_GEN.load(Ordering::Acquire);
        layout_gen = TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire);
        let tops = TOP_CACHE.read().unwrap_or_else(|e| e.into_inner());
        for (idx, j) in jobs.iter().enumerate() {
            if !j.top || j.refused || (j.count > 0 && j.instances.is_none()) || (write_array && j.array.is_none()) {
                continue;
            }
            let Some(ref blk) = j.block else { continue };
            let Some((_, old)) = tops.iter().find(|&&(k, _)| k == j.dest) else { continue };
            if old.gpu != j.dest || old.resource.as_raw() != blk.resource.as_raw() {
                continue;
            }
            let may_update = (j.flags & 0x20) != 0 && !j.force_rebuild;
            if !top_job_in_place_eligible(
                may_update,
                j.span.is_some(),
                j.placed_bytes,
                blk.range,
                old.size,
                j.info.ResultDataMaxSizeInBytes,
                j.info.ScratchDataSizeInBytes,
                j.info.UpdateScratchDataSizeInBytes,
                j.scratch.map(|(_, avail)| avail),
            ) {
                continue;
            }
            let same_range = if write_array {
                matches!((&old.range, &j.array), (Some(a), Some(b)) if Arc::ptr_eq(a, b))
            } else {
                old.range.is_none() && j.array.is_none()
            };
            if !same_range {
                continue;
            }
            let unique_in_batch = jobs.iter().enumerate().all(|(o, oj)| o == idx || oj.dest != j.dest);
            if unique_in_batch {
                if eligible_len < eligible_stack.len() {
                    eligible_stack[eligible_len] = (j.dest, may_update);
                    eligible_len += 1;
                } else {
                    eligible_overflow.push((j.dest, may_update));
                }
            }
        }
    }
    // Pre-allocate `PostBuild` & populate `SLOTS` eagerly at enqueue time for any batch
    // asking for compacted sizes so `CopyBufferRegion` -> `size_copied()` 10us later hits
    // `SLOTS` immediately with ZERO wait on `larp-rt-record`!
    let mut post_dests: Vec<u64> = Vec::new();
    let mut pre_post: Option<(Arc<PostBuild>, u32)> = None;
    if rt_async_prepost_enabled() && !has_top && has_asked_posts && total_compactable > 0 {
        if let Some(pb) = post_build(total_compactable, Some(Arc::clone(&pending))) {
            let mut next_slot = 0u32;
            let mut slot_inserts: Vec<(u64, usize)> = Vec::new();
            for j in &mut jobs {
                if !j.refused && (j.flags & ALLOW_COMPACTION) != 0 {
                    let s = next_slot;
                    next_slot += 1;
                    j.pre_post_slot = Some(s);
                    j.pre_post_buf = 0;
                    if !j.posts.is_empty() {
                        let from = pb.data as usize + 8 * s as usize;
                        for &dest in &j.posts {
                            if !crate::pieces::holds(dest, 8) && crate::regions::owned(dest as usize, 8) {
                                slot_inserts.push((dest, from));
                            }
                        }
                    }
                }
            }
            if !slot_inserts.is_empty() {
                SLOTS.insert_batch(&pb, &slot_inserts);
            }
            pre_post = Some((pb, next_slot));
        }
    }
    if pre_post.is_none() {
        for j in &jobs {
            if !j.posts.is_empty() {
                post_dests.extend_from_slice(&j.posts);
            }
        }
    }
    let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
    let seq = next_record_seq_locked();
    pending.note_async_record(seq);
    let mut pending_keeps = TopKeeps::Empty;
    if eligible_len > 0 {
        let layout_ok = TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire) == layout_gen;
        let top_ok = layout_ok && TOP_CACHE_GEN.load(Ordering::Acquire) == top_gen;
        if layout_ok {
            let done = RT_RECORD_DONE.load(Ordering::Acquire);
            for &(dest, may_update) in eligible_stack[..eligible_len].iter().chain(&eligible_overflow) {
                if may_update && !top_ok {
                    continue;
                }
                if let Some(slot) = st.try_register_top_hold(dest, seq, done, may_update) {
                    pending_keeps.push(dest, slot);
                }
            }
        }
    }
    let check_invalidate = !st.inflight_top_holds.is_empty();
    for j in &jobs {
        if check_invalidate && !pending_keeps.contains_dest(j.dest) {
            st.invalidate_top_hold(j.dest);
        }
        st.inflight_dests.insert(j.dest, seq);
    }
    if has_top {
        RT_RECORD_TOP_SEQ.fetch_max(seq, Ordering::AcqRel);
        RT_RECORD_TOP_TOUCH_SEQ.fetch_max(seq, Ordering::AcqRel);
    }
    if !post_dests.is_empty() {
        RT_RECORD_POST_INFLIGHT.fetch_add(post_dests.len() as u64, Ordering::AcqRel);
        for &pd in &post_dests {
            st.inflight_post_dests.insert(pd, seq);
        }
    }
    let was_empty = st.queue.is_empty();
    st.queue.push_back(AsyncRecordJob {
        seq,
        ready: Some(ready),
        payload: AsyncRecordPayload::Builds {
            pending,
            copies: held_copies,
            jobs,
            pre_post,
            cache_after,
            pending_keeps,
        },
        post_dests,
    });
    drop(st);
    if was_empty {
        w.work_cv.notify_one();
    }
    if let Some(t0) = prof_t0 {
        P78_RT_PROF.enq_rec_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.enq_rec_calls.fetch_add(1, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_async_copy(
    ready: &'static Ready,
    pending: Arc<buildq::Pending>,
    dest: u64,
    source: u64,
    compact: Option<u64>,
    size: u64,
    placement: BlockRange,
    span: Option<Arc<Span>>,
) {
    let w = async_record_worker();
    // Track both `dest` AND `source` so `rt::freed(source)` / `rt::released` cannot
    // destroy the copy source before `larp-rt-record` executes `record_copy`.
    let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
    let seq = next_record_seq_locked();
    pending.note_async_record(seq);
    st.invalidate_top_hold(dest);
    st.inflight_dests.insert(dest, seq);
    if source != dest {
        st.invalidate_top_hold(source);
        st.inflight_dests.insert(source, seq);
    }
    let was_empty = st.queue.is_empty();
    st.queue.push_back(AsyncRecordJob {
        seq,
        ready: Some(ready),
        payload: AsyncRecordPayload::Copy { pending, dest, source, compact, size, placement, span },
        post_dests: Vec::new(),
    });
    drop(st);
    if was_empty {
        w.work_cv.notify_one();
    }
}

/// Defers `end_at(at); arrays_end(at, 1)` onto `larp-rt-record`'s FIFO queue whenever an
/// unrecorded TLAS or a colliding destination/range is in flight, avoiding any stall.
fn try_defer_free_at(at: u64) -> bool {
    let enq = RT_RECORD_ENQUEUED.load(Ordering::Acquire);
    if enq == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= enq {
        return false;
    }
    let Some(w) = RT_RECORD_WORKER.get() else { return false };
    let layout_gen = TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire);
    let may_be_top = top_cache_contains(at);
    let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
    let done = RT_RECORD_DONE.load(Ordering::Acquire);
    let top = RT_RECORD_TOP_SEQ.load(Ordering::Acquire);
    if !st.should_defer_free_at(at, done, top) {
        return false;
    }
    let seq = next_record_seq_locked();
    let collided = st.colliding_seq_of(at) > done;
    let touches_top = may_be_top
        || TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire) != layout_gen
        || st.inflight_top_holds.iter().any(|&(d, _, _)| d == at)
        || (collided && top > done);
    st.invalidate_top_hold(at);
    st.inflight_dests.insert(at, seq);
    if touches_top {
        RT_RECORD_TOP_TOUCH_SEQ.fetch_max(seq, Ordering::AcqRel);
    }
    let was_empty = st.queue.is_empty();
    st.queue.push_back(AsyncRecordJob {
        seq,
        ready: None,
        payload: AsyncRecordPayload::FreeAt { at },
        post_dests: Vec::new(),
    });
    drop(st);
    if was_empty {
        w.work_cv.notify_one();
    }
    true
}

/// Defers `free_block_now(at)` onto `larp-rt-record`'s FIFO queue whenever an unrecorded
/// TLAS or an overlapping queued destination/range is in flight.
fn try_defer_free_block(at: u64, len: u64) -> bool {
    let enq = RT_RECORD_ENQUEUED.load(Ordering::Acquire);
    if enq == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= enq {
        return false;
    }
    let Some(w) = RT_RECORD_WORKER.get() else { return false };
    let to = at.saturating_add(len.max(1));
    let layout_gen = TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire);
    let may_be_top = top_cache_overlaps(at, to);
    let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
    let done = RT_RECORD_DONE.load(Ordering::Acquire);
    let top = RT_RECORD_TOP_SEQ.load(Ordering::Acquire);
    if !st.should_defer_free_range(at, to, done, top) {
        return false;
    }
    let seq = next_record_seq_locked();
    let collided = st.colliding_seq_in_range(at, to) > done;
    let touches_top = may_be_top
        || TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire) != layout_gen
        || st.inflight_top_holds.iter().any(|&(d, _, _)| d >= at && d < to)
        || (collided && top > done);
    st.invalidate_top_holds_in_range(at, to);
    st.inflight_ranges.push((at, to, seq));
    if touches_top {
        RT_RECORD_TOP_TOUCH_SEQ.fetch_max(seq, Ordering::AcqRel);
    }
    let was_empty = st.queue.is_empty();
    st.queue.push_back(AsyncRecordJob {
        seq,
        ready: None,
        payload: AsyncRecordPayload::FreeBlock { at, to },
        post_dests: Vec::new(),
    });
    drop(st);
    if was_empty {
        w.work_cv.notify_one();
    }
    true
}

/// Defers `released_now(from, to)` onto `larp-rt-record`'s FIFO queue whenever an unrecorded
/// TLAS or an overlapping queued destination/range is in flight.
fn try_defer_released_range(from: u64, to: u64) -> bool {
    let enq = RT_RECORD_ENQUEUED.load(Ordering::Acquire);
    if enq == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= enq {
        return false;
    }
    let Some(w) = RT_RECORD_WORKER.get() else { return false };
    let layout_gen = TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire);
    let may_be_top = top_cache_overlaps(from, to);
    let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
    let done = RT_RECORD_DONE.load(Ordering::Acquire);
    let top = RT_RECORD_TOP_SEQ.load(Ordering::Acquire);
    if !st.should_defer_free_range(from, to, done, top) {
        return false;
    }
    let seq = next_record_seq_locked();
    let collided = st.colliding_seq_in_range(from, to) > done;
    let touches_top = may_be_top
        || TOP_CACHE_LAYOUT_GEN.load(Ordering::Acquire) != layout_gen
        || st.inflight_top_holds.iter().any(|&(d, _, _)| d >= from && d < to)
        || (collided && top > done);
    st.invalidate_top_holds_in_range(from, to);
    st.inflight_ranges.push((from, to, seq));
    if touches_top {
        RT_RECORD_TOP_TOUCH_SEQ.fetch_max(seq, Ordering::AcqRel);
    }
    let was_empty = st.queue.is_empty();
    st.queue.push_back(AsyncRecordJob {
        seq,
        ready: None,
        payload: AsyncRecordPayload::ReleasedRange { from, to },
        post_dests: Vec::new(),
    });
    drop(st);
    if was_empty {
        w.work_cv.notify_one();
    }
    true
}

/// Resolves in-flight async work affecting `rt::structure(addr)` without waiting on unrelated
/// TLAS builds: returns a deferred `TopKeepAlive` slot for a single clean in-place rebuild,
/// `None` when nothing touches `addr`, or blocks only until `addr`'s exact colliding `seq`.
#[inline]
fn resolve_inflight_structure(addr: u64) -> Option<Arc<TopHoldSlot>> {
    let touch = RT_RECORD_TOP_TOUCH_SEQ.load(Ordering::Acquire);
    if touch == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= touch {
        return None;
    }
    let w = RT_RECORD_WORKER.get()?;
    let decision = {
        let st = w.state.lock().unwrap_or_else(|e| e.into_inner());
        let done = RT_RECORD_DONE.load(Ordering::Acquire);
        st.resolve_structure_wait(addr, done)
    };
    match decision {
        StructureWait::None => None,
        StructureWait::Hold(slot) => Some(slot),
        StructureWait::Wait(seq) => {
            wait_async_record_slow(seq, WAIT_STRUCTURE);
            None
        }
    }
}

/// Waits only for the exact queued `seq` touching TLAS `addr` (1-ns fast path when no
/// TLAS build or TLAS-overlapping free/release is in flight).
#[inline]
fn wait_if_inflight_top_dest(addr: u64, kind: usize) {
    let touch = RT_RECORD_TOP_TOUCH_SEQ.load(Ordering::Acquire);
    if touch == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= touch {
        return;
    }
    let Some(w) = RT_RECORD_WORKER.get() else { return };
    let target = {
        let st = w.state.lock().unwrap_or_else(|e| e.into_inner());
        st.colliding_seq_of(addr)
    };
    if target > 0 && RT_RECORD_DONE.load(Ordering::Acquire) < target {
        wait_async_record_slow(target, kind);
    }
}

/// Waits until `larp-rt-record` has completed all async RT recording jobs up to `target_seq`.
/// 1-ns lock-free fast path when `RT_RECORD_DONE >= target_seq`.
#[inline]
pub(super) fn wait_async_record(target_seq: u64) {
    if target_seq == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= target_seq {
        if p78_prof_enabled() {
            P78_RT_PROF.wait_rec_fast.fetch_add(1, Ordering::Relaxed);
        }
        return;
    }
    wait_async_record_slow(target_seq, WAIT_LAUNCH);
}

#[cold]
#[inline(never)]
fn wait_async_record_slow(target_seq: u64, kind: usize) {
    let Some(w) = RT_RECORD_WORKER.get() else { return };
    let _zone = larp_tracy::zone!("rt::wait_async_record");
    let t0 = p78_prof_enabled().then(std::time::Instant::now);
    let mut st = w.state.lock().unwrap_or_else(|e| e.into_inner());
    if RT_RECORD_DONE.load(Ordering::Acquire) >= target_seq {
        return;
    }
    st.waiter_targets.push(target_seq);
    while RT_RECORD_DONE.load(Ordering::Acquire) < target_seq {
        st = w.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    if let Some(pos) = st.waiter_targets.iter().position(|&t| t == target_seq) {
        st.waiter_targets.swap_remove(pos);
    }
    if let Some(t0) = t0 {
        P78_RT_PROF.wait_slow_ns[kind].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.wait_slow_calls[kind].fetch_add(1, Ordering::Relaxed);
    }
}

/// Waits for all currently enqueued async RT recording jobs (1-ns fast path when idle).
#[inline]
fn wait_async_record_all() {
    wait_async_record_all_from(WAIT_OTHER);
}

#[inline]
fn wait_async_record_all_from(kind: usize) {
    let target = RT_RECORD_ENQUEUED.load(Ordering::Acquire);
    if target == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= target {
        return;
    }
    wait_async_record_slow(target, kind);
}

/// Waits only for in-flight TLAS (`top == true`) async RT recording jobs.
#[inline]
fn wait_async_record_top(kind: usize) {
    let target = RT_RECORD_TOP_SEQ.load(Ordering::Acquire);
    if target == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= target {
        return;
    }
    wait_async_record_slow(target, kind);
}

/// Waits for any in-flight TLAS build or deferred TLAS-overlapping free/release.
#[inline]
fn wait_async_record_top_touch(kind: usize) {
    let target = RT_RECORD_TOP_TOUCH_SEQ.load(Ordering::Acquire);
    if target == 0 || RT_RECORD_DONE.load(Ordering::Acquire) >= target {
        return;
    }
    wait_async_record_slow(target, kind);
}

/// Waits only if an 8-byte `CopyBufferRegion` source matches an in-flight RT post-build slot,
/// draining only up to that slot's latest sequence number.
#[inline]
fn wait_if_inflight_post_dest(from: u64) {
    if RT_RECORD_POST_INFLIGHT.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(w) = RT_RECORD_WORKER.get() else { return };
    let target = {
        let st = w.state.lock().unwrap_or_else(|e| e.into_inner());
        st.inflight_post_dests.seq_of(from).unwrap_or(0)
    };
    if target > 0 && RT_RECORD_DONE.load(Ordering::Acquire) < target {
        wait_async_record_slow(target, WAIT_SIZE_COPIED);
    }
}

/// Waits if any destination in `dests` (and, when `wait_top`, any unrecorded TLAS) is
/// currently queued on `larp-rt-record`, including deferred `[from, to)` removal ranges.
fn wait_if_any_inflight_dest_matching(dests: impl IntoIterator<Item = u64>, wait_top: bool, kind: usize) {
    let enq = RT_RECORD_ENQUEUED.load(Ordering::Acquire);
    let done = RT_RECORD_DONE.load(Ordering::Acquire);
    if enq == 0 || done >= enq {
        return;
    }
    let Some(w) = RT_RECORD_WORKER.get() else { return };
    let top = if wait_top { RT_RECORD_TOP_SEQ.load(Ordering::Acquire) } else { 0 };
    let colliding = if top < enq {
        let st = w.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.has_any_inflight() {
            0
        } else {
            let mut best = 0u64;
            for d in dests {
                best = best.max(st.colliding_seq_of(d));
            }
            best
        }
    } else {
        0
    };
    let target = inflight_wait_target(done, top, colliding);
    if target > 0 && RT_RECORD_DONE.load(Ordering::Acquire) < target {
        wait_async_record_slow(target, kind);
    }
}

fn record_inner(
    list: usize,
    mut jobs: Vec<Job>,
    rehydrate: bool,
    keyed: Vec<(u64, cache::Keyed, u64)>,
    mut copies: CopyBatch,
) {
    if jobs.is_empty() {
        put_copies_buf(copies);
        return;
    }
    let Some(ready) = made() else {
        put_copies_buf(copies);
        clear_refusals(&jobs);
        return;
    };
    if rehydrate {
        for j in &mut jobs {
            j.rehydrate = true;
        }
    }
    let omm_enabled = omm::linkable() && omm::is_capture_active() && omm::tier_1_2_supported(&ready.device);
    if omm_enabled {
        let _ = drain_pending_omm_rebuilds(true);
        take_deferred_omm_rehydrates(ready, &mut copies, &mut jobs, true);
    }
    let mode = buildq::mode();
    let movable = mode == buildq::COMPUTE && buildq::movable(&jobs);
    if mode == buildq::COMPUTE && !movable {
        buildq::reader(list);
    }
    let mut jobs = Some(jobs);
    let mut keyed = Some(keyed);
    let has_top = jobs.as_ref().is_some_and(|v| v.iter().any(|j| j.top));
    if movable {
        if !slim::slim().compact && rt_async_record_enabled() && (!has_top || rt_async_tlas_enabled()) {
            let t0 = p78_prof_enabled().then(std::time::Instant::now);
            if has_top
                && writes_position_arrays()
                && let Some(pending_jobs) = jobs.as_mut()
            {
                // Resolve TLAS instance-array ranges on the title thread so `larp-rt-record`
                // never calls `range_at` (title BVH arena lock) while holding `p.list`.
                // Acquire `ARRAYS` once for the read-only fast path across the whole batch.
                populate_instance_arrays(pending_jobs);
            }
            let moved = crate::list::rt_boundary(list as crate::object::This, |t, next_host| {
                let Some(p) = buildq::pending_at(next_host) else { return false };
                let Some(jobs) = jobs.take() else { return false };
                copies.refresh_all(t);
                let held_copies = copies.take_held();
                t.note_rt_write();
                let cache_after = keyed.take().filter(|v| !v.is_empty()).map(|v| {
                    // Mark cached BLASes visible ONLY AFTER `buildq::launch(p)` executes and
                    // advances `q.signaled` (never on `t.defer_host` before `p` launches!).
                    (v, p.post_launched_handle())
                });
                enqueue_async_record(ready, p, jobs, held_copies, cache_after);
                true
            });
            if moved == Some(true) {
                put_copies_buf(copies);
                if let Some(t0) = t0 {
                    P78_RT_PROF.async_enq_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    P78_RT_PROF.async_enq_calls.fetch_add(1, Ordering::Relaxed);
                    maybe_log_p78_rt_prof();
                }
                return;
            }
        } else {
            let t0 = p78_prof_enabled().then(std::time::Instant::now);
            wait_async_record_all();
            let moved = crate::list::rt_boundary(list as crate::object::This, |t, next_host| {
                let Some(p) = buildq::pending_at(next_host) else { return false };
                buildq::with_list(&p, |c| {
                    let Some(mut jobs) = jobs.take() else { return false };
                    copies.refresh_all(t);
                    let held = copies.take_held();
                    for run in build_runs(&mut jobs) {
                        record_jobs(ready, c, Some(t), run, Some(&p), &[], &held);
                    }
                    if !held.is_empty() {
                        c.hold(Box::new(held));
                    }
                    if let Some(items) = keyed.take()
                        && !items.is_empty()
                    {
                        let sent = p.post_launched_handle();
                        for (dest, k, bytes) in items {
                            let _ = cache::built_with_sent(Arc::clone(&sent), dest, k, bytes);
                        }
                    }
                    true
                })
                .unwrap_or(false)
            });
            if moved == Some(true) {
                put_copies_buf(copies);
                if let Some(t0) = t0 {
                    P78_RT_PROF.sync_rec_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    P78_RT_PROF.sync_rec_calls.fetch_add(1, Ordering::Relaxed);
                    maybe_log_p78_rt_prof();
                }
                return;
            }
        }
        buildq::reader(list);
    }
    let t0 = p78_prof_enabled().then(std::time::Instant::now);
    wait_async_record_all();
    let Some(mut jobs) = jobs.take() else {
        put_copies_buf(copies);
        return;
    };
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        copies.refresh_all(l);
        let mut passes = false;
        for run in build_runs(&mut jobs) {
            passes |= record_jobs(ready, l, Some(l), run, None, &[], &copies.held);
        }
        if passes {
            // Our passes set the compute root signature and pipeline.
            state.host_compute_lost();
        }
        if let Some(items) = keyed.take() {
            for (dest, k, bytes) in items {
                cache::built(l, dest, k, bytes);
            }
        }
    });
    put_copies_buf(copies);
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
        clear_refusals(&jobs);
    }
    if let Some(t0) = t0 {
        P78_RT_PROF.sync_rec_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.sync_rec_calls.fetch_add(1, Ordering::Relaxed);
        maybe_log_p78_rt_prof();
    }
}

/// Re-decodes a single job's packed indices into a fresh transient buffer outside
/// `MAP` when its cached update source changed between snapshot and recording (`#6887`).
fn redecode_job_indices(ready: &Ready, l: &HostList, job: &mut Job, _enhanced_io: bool) -> bool {
    let bytes = job.index_len();
    if bytes == 0 {
        return true;
    }
    let Some((out, mut recycle, init_state)) = take_transient_rt_io(bytes, "ray tracing redecoded indices") else {
        return false;
    };
    if init_state != D3D12_RESOURCE_STATE_COMMON && init_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
        // SAFETY: open list; recycled buffer was left in `init_state`.
        unsafe {
            rt_buffer_barriers(
                l,
                &[RawBufferBarrier::new(
                    &out,
                    [
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                            | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    ],
                )],
            );
        }
        recycle.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    }
    // SAFETY: live UAV buffer sized for every decode in `job`.
    let base = unsafe { out.GetGPUVirtualAddress() };
    let mut off = 0u64;
    let mut dispatched = false;
    for &(g, (source, bias), triangles, swap, src_bytes) in &job.decodes {
        let to = if triangles == 0 {
            base
        } else {
            if !dispatched {
                ready.decode.bind(l);
                dispatched = true;
            }
            let to = base + off;
            l.mark_gpu_work();
            // SAFETY: open list; source copy is held by list and `out` is in UAV state.
            unsafe {
                let constants = [
                    triangles,
                    decode_mode(swap, src_bytes),
                    bias as u32,
                    decode_limit(job, g),
                ];
                l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                l.list.SetComputeRootShaderResourceView(1, source);
                l.list.SetComputeRootUnorderedAccessView(2, to);
                l.list.Dispatch(triangles.div_ceil(2).div_ceil(64), 1, 1);
            }
            off += decoded_indices(triangles);
            C[C_DECODED].fetch_add(1, Ordering::Relaxed);
            to
        };
        job.geometries[g].Anonymous.Triangles.IndexBuffer = to;
        if let Some(bases) = job.buf_bases.get_mut(g) {
            bases.1 = base;
        }
    }
    if dispatched {
        // SAFETY: open list; `out` transitions from UAV to SRV before AS build reads it.
        unsafe {
            rt_buffer_barriers(
                l,
                &[RawBufferBarrier::new(
                    &out,
                    [
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    ],
                )],
            );
        }
    }
    l.keep(&out);
    l.hold(Box::new(recycle));
    true
}

fn post_slot<T: Clone>(post: Option<&T>, sizes: bool, slots: &mut u32) -> Option<(T, u32)> {
    post.filter(|_| sizes).map(|p| {
        *slots += 1;
        (p.clone(), *slots - 1)
    })
}

#[inline]
fn register_post_buf(post_bufs: &mut Vec<(Arc<PostBuild>, u64)>, pb: &Arc<PostBuild>) -> u32 {
    if let Some(idx) = post_bufs.iter().position(|(existing, _)| Arc::ptr_eq(existing, pb)) {
        return idx as u32;
    }
    // SAFETY: `pb.resource` is a live committed buffer.
    let gpu = unsafe { pb.resource.GetGPUVirtualAddress() };
    let idx = post_bufs.len() as u32;
    post_bufs.push((Arc::clone(pb), gpu));
    idx
}

/// [`record`] on the host list `l` (`compute`: true when recording onto the dedicated
/// `LARP_RT_BUILD_QUEUE=compute` list, so layer-owned scratch is used instead of transient
/// title scratch); whether a pass of ours ran.
#[allow(clippy::too_many_arguments)]
fn record_jobs(
    ready: &Ready,
    l: &HostList,
    defer_list: Option<&HostList>,
    jobs: &mut [Job],
    compute_pending: Option<&Arc<buildq::Pending>>,
    pre_posts: &[Arc<PostBuild>],
    held_copies: &[Arc<crate::shadow::Shadow>],
) -> bool {
    if jobs.is_empty() {
        return false;
    }
    let compute = compute_pending.is_some();
    let _zone = larp_tracy::zone!("ray tracing: host structure builds recorded");
    // `ID3D12GraphicsCommandList7` inherits `BuildRaytracingAccelerationStructure`
    // from `ID3D12GraphicsCommandList4` — zero COM QueryInterface per batch.
    let l4 = &l.list7;
    let classify = |jobs: &[Job]| {
        let mut has_blas_decodes = false;
        let mut has_blas_update_decodes = false;
        let mut any_decodes = false;
        let mut any_positions = false;
        let mut compactable_count = 0u64;
        let mut any_bottom = false;
        let mut any_rehydrate = false;
        let mut all_rehydrate = true;
        let mut tf_count = 0usize;
        for j in jobs.iter() {
            if j.refused {
                continue;
            }
            any_rehydrate |= j.rehydrate;
            all_rehydrate &= j.rehydrate;
            tf_count += j.transforms.len();
            if j.flags & ALLOW_COMPACTION != 0 && j.pre_post_slot.is_none() {
                compactable_count += 1;
            }
            if !j.positions.is_empty() {
                any_positions = true;
            }
            let has_dec = !j.decodes.is_empty();
            any_decodes |= has_dec;
            if !j.top {
                any_bottom = true;
                if !j.rehydrate && has_dec {
                    has_blas_decodes = true;
                    if j.flags & 0x20 != 0 {
                        has_blas_update_decodes = true;
                    }
                }
            }
        }
        (
            has_blas_decodes,
            has_blas_update_decodes,
            any_decodes,
            any_positions,
            compactable_count,
            any_bottom,
            any_rehydrate,
            all_rehydrate,
            tf_count,
        )
    };
    let (
        mut has_blas_decodes,
        mut has_blas_update_decodes,
        mut any_decodes,
        mut any_positions,
        mut compactable_count,
        mut any_bottom,
        mut any_rehydrate,
        mut all_rehydrate,
        tf_count,
    ) = classify(jobs);
    let (tf_base, tf_res) = if tf_count > 0 {
        if let Some((gpu, res, chunk_gpu, chunk_width)) = place_transforms_count(l, jobs, tf_count) {
            (gpu, Some((res, chunk_gpu, chunk_width)))
        } else {
            // Upload-scratch OOM converted transform-bearing jobs into refusals; recount.
            (
                has_blas_decodes,
                has_blas_update_decodes,
                any_decodes,
                any_positions,
                compactable_count,
                any_bottom,
                any_rehydrate,
                all_rehydrate,
                _,
            ) = classify(jobs);
            (0, None)
        }
    } else {
        (0, None)
    };
    let compact_rehydrates = slim::compact_active() || rt_slim_opt_in();
    let compact_title_spills = slim::title_spill_compact_enabled();
    // Prefer draining queued compactions on async streaming rehydrate batches (`larp-rt-record`,
    // off `p78: build_b`; `record_inner` already noted `rt_write` on the title list), falling
    // back to the sync `defer_list` call on frames without rehydrates.
    if (compact_rehydrates || compact_title_spills)
        && ((any_rehydrate && compute_pending.is_some()) || defer_list.is_some())
    {
        slim::compact_waiting(l, defer_list, compute_pending);
    }
    l.mark_gpu_work();
    // `W9C+-3` (`LARP_RT_RECORD_SCRATCH`): reuse per-thread scratch vector heap
    // capacities across `record_jobs` calls (RAII `Guard` clears in reverse order).
    let mut sc_guard = scratch::take();
    let sc = &mut *sc_guard;
    let mut passes = false;
    if has_blas_decodes {
        sc.job_decoded.resize(jobs.len(), None);
        let slab_key = |res: &ID3D12Resource| (res.as_raw() as usize) ^ 0x5DEC_0DE0;
        if has_blas_update_decodes {
            let m = map_read();
            if let Some(m) = m.as_ref() {
                for k in 0..jobs.len() {
                    let job = &jobs[k];
                    if job.refused
                        || job.top
                        || job.rehydrate
                        || job.decodes.is_empty()
                        || job.flags & 0x20 == 0
                        || job.forbids_update()
                    {
                        continue;
                    }
                    let cached = m.get(&job.dest).and_then(|s| {
                        let decoded = s.decoded.as_ref()?;
                        (structure_refit_ready(&s.abandoned)
                            && standing(job, &jobs[..k], BuildSource::from(s))
                            && cached_decodes_match(decoded.entries.as_slice(), &job.decodes, |g| decode_limit(job, g)))
                        .then(|| Arc::clone(decoded))
                    });
                    if let Some(cached) = cached {
                        l.keep(&cached.resource);
                        if l.first(Arc::as_ptr(&cached) as usize) {
                            l.hold(Box::new(cached.clone()));
                        }
                        l.first(slab_key(&cached.resource));
                        jobs[k].cached = Some(cached);
                    }
                }
            }
        }
        sc.populate_indices.clear();
        for (k, job) in jobs.iter_mut().enumerate() {
            if !job.refused
                && !job.rehydrate
                && job.cached.is_none()
                && !job.top
                && !job.decodes.is_empty()
                && structure_updatable(job.flags, !job.positions.is_empty())
                && let Some(cached) = CachedDecodes::take(&job.decodes, |g| decode_limit(job, g))
            {
                for entry in cached.entries.as_slice() {
                    job.geometries[entry.geom].Anonymous.Triangles.IndexBuffer = entry.gpu;
                    if let Some(bases) = job.buf_bases.get_mut(entry.geom) {
                        bases.1 = cached.slab_gpu;
                    }
                }
                l.keep(&cached.resource);
                if l.first(Arc::as_ptr(&cached) as usize) {
                    l.hold(Box::new(cached.clone()));
                }
                sc.job_decoded[k] = Some(cached);
                sc.populate_indices.push(k);
                job.decodes.clear();
            }
        }
        if !sc.populate_indices.is_empty() {
            sc.slab_ptrs.clear();
            sc.slab_res.clear();
            for &k in &sc.populate_indices {
                if let Some(cached) = &sc.job_decoded[k] {
                    if !cached.entries.as_slice().iter().any(|e| e.triangles > 0) {
                        continue;
                    }
                    let raw = cached.resource.as_raw();
                    if !sc.slab_ptrs.contains(&raw) {
                        sc.slab_ptrs.push(raw);
                        sc.slab_res.push(cached.resource.clone());
                    }
                }
            }
            if !sc.slab_res.is_empty() {
                // SAFETY: open list; decode slabs start every list in COMMON and transition to
                // NON_PIXEL_SHADER_RESOURCE after first read or populate on this list.
                emit_buffer_barriers(l, sc.slab_res.len(), |idx| {
                    let r = &sc.slab_res[idx];
                    if l.first(slab_key(r)) {
                        RawBufferBarrier::new(
                            r,
                            [
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING
                                    | D3D12_BARRIER_SYNC_COPY
                                    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                                    | D3D12_BARRIER_SYNC_RAYTRACING,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            ],
                            [D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS],
                        )
                    } else {
                        RawBufferBarrier::new(
                            r,
                            [
                                D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                                    | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            ],
                            [
                                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            ],
                        )
                    }
                });
                l.note_rt_write();
                if compute
                    && let Some(dl) = defer_list
                {
                    dl.note_rt_write();
                }
                if let Some(mega) = &ready.mega {
                    sc.decode_specs.clear();
                    for &k in &sc.populate_indices {
                        if let Some(cached) = &sc.job_decoded[k] {
                            for entry in cached.entries.as_slice() {
                                if entry.triangles == 0 {
                                    continue;
                                }
                                let (dst_base, dst_offset) = megakernel::window_for(
                                    cached.slab_gpu,
                                    entry.gpu,
                                    decoded_indices(entry.triangles),
                                );
                                sc.decode_specs.push(megakernel::DecodeSpec {
                                    src_base: entry.source,
                                    dst_base,
                                    triangles: entry.triangles,
                                    mode: decode_mode(entry.swap, entry.src_bytes),
                                    src_bias: entry.bias as u32,
                                    limit: entry.limit,
                                    dst_offset,
                                });
                            }
                        }
                    }
                    let n = sc.decode_specs.len() as u64;
                    mega.dispatch_decode(l, &ready.decode, &sc.decode_specs, |va| {
                        resolve_rt_buffer(va, held_copies, None, &sc.job_decoded, None, None)
                    });
                    if n > 0 {
                        C[C_DECODED].fetch_add(n, Ordering::Relaxed);
                    }
                } else {
                    ready.decode.bind(l);
                    for &k in &sc.populate_indices {
                        if let Some(cached) = &sc.job_decoded[k] {
                            for entry in cached.entries.as_slice() {
                                if entry.triangles == 0 {
                                    continue;
                                }
                                l.mark_gpu_work();
                                // SAFETY: open list; source copy is held by list and decode slab is in UAV state.
                                unsafe {
                                    let constants = [
                                        entry.triangles,
                                        decode_mode(entry.swap, entry.src_bytes),
                                        entry.bias as u32,
                                        entry.limit,
                                    ];
                                    l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                                    l.list.SetComputeRootShaderResourceView(1, entry.source);
                                    l.list.SetComputeRootUnorderedAccessView(2, entry.gpu);
                                    l.list.Dispatch(entry.triangles.div_ceil(2).div_ceil(64), 1, 1);
                                }
                                C[C_DECODED].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                // SAFETY: open list; decode slabs are in UNORDERED_ACCESS.
                emit_buffer_barriers(l, sc.slab_res.len(), |idx| {
                    RawBufferBarrier::new(
                        &sc.slab_res[idx],
                        [
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                                | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        ],
                        [
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        ],
                    )
                });
                sc.slab_ptrs.clear();
                sc.slab_res.clear();
                passes = true;
            }
        }
        // Mark any read-only cached decode slabs as promoted to NON_PIXEL_SHADER_RESOURCE
        // on this list so a later `record_jobs` populate on the same list transitions properly.
        for cached in sc.job_decoded.iter().flatten() {
            l.first(slab_key(&cached.resource));
        }
    }
    // Decoded indices ([`decoded_indices`]) and positions (12 bytes a vertex): one buffer for
    // the call, deduplicating identical inputs within the batch (`09-darner 698373f4`).
    let any_uncached_idx = any_decodes
        && (!has_blas_decodes || jobs.iter().any(|j| !j.refused && j.cached.is_none() && !j.decodes.is_empty()));
    let any_decode_work = any_uncached_idx || any_positions;
    let mut single_decode_tpl: Option<(usize, Arc<BlasTemplate>)> = None;
    let mut single_decode_admit_idx: Option<usize> = None;
    let decoded = if any_decode_work {
        let mut active_decode_job = None;
        let mut active_decode_jobs = 0usize;
        for (idx, j) in jobs.iter().enumerate() {
            if j.refused {
                continue;
            }
            let has_idx = j.cached.is_none() && !j.decodes.is_empty();
            let has_pos = !j.positions.is_empty();
            if has_idx || has_pos {
                active_decode_jobs += 1;
                active_decode_job = Some((idx, has_idx, has_pos));
                if active_decode_jobs > 1 {
                    break;
                }
            }
        }
        let mut hit_bytes = None;
        if active_decode_jobs == 1
            && let Some((idx, has_idx, has_pos)) = active_decode_job
        {
            let j = &jobs[idx];
            if !j.top && j.template_sem_hash != 0 {
                let expect_len = (if has_idx { j.decodes.len() } else { 0 })
                    + (if has_pos { j.positions.len() } else { 0 });
                if let Some(tpl) = BLAS_TEMPLATES.get_matching(j.dest, j.template_sem_hash)
                    && tpl.decode_plan.len() == expect_len
                {
                    sc.decode_offsets.clear();
                    sc.decode_offsets.extend_from_slice(&tpl.decode_plan);
                    let b = tpl.decode_bytes;
                    single_decode_tpl = Some((idx, tpl));
                    hit_bytes = Some(if any_uncached_idx { b.max(256) } else { b });
                } else {
                    let idx_keys = if has_idx {
                        j.decodes.as_slice()
                    } else {
                        &[]
                    }
                    .iter()
                    .map(|&(g, src, n, swap, src_bytes)| {
                        DecodeKey::Indices(src, n, decode_mode(swap, src_bytes), decode_limit(j, g))
                    });
                    let pos_keys = j
                        .positions
                        .iter()
                        .map(|&(_, src, n, stride)| DecodeKey::Positions(src, n, stride));
                    let bytes =
                        decode_plan_into(idx_keys.chain(pos_keys), &mut sc.decode_seen, &mut sc.decode_offsets);
                    // Prevent `:14125` from probing `admit` a second time for the same job in one call.
                    single_decode_admit_idx = Some(idx);
                    if BLAS_TEMPLATES.admit(j.dest, j.template_sem_hash) {
                        let tpl = Arc::new(BlasTemplate {
                            sem_hash: j.template_sem_hash,
                            copy_len: copy_len(&j.geometries),
                            decode_bytes: bytes,
                            decode_plan: sc.decode_offsets.as_slice().into(),
                        });
                        BLAS_TEMPLATES.insert(j.dest, tpl.clone());
                        single_decode_tpl = Some((idx, tpl));
                    }
                    hit_bytes = Some(if any_uncached_idx { bytes.max(256) } else { bytes });
                }
            }
        }
        if let Some(bytes) = hit_bytes {
            bytes
        } else {
            let idx_keys = jobs
                .iter()
                .filter(|j| !j.refused && j.cached.is_none())
                .flat_map(|j| {
                    j.decodes.iter().map(|&(g, src, n, swap, src_bytes)| {
                        DecodeKey::Indices(src, n, decode_mode(swap, src_bytes), decode_limit(j, g))
                    })
                });
            let pos_keys = jobs
                .iter()
                .filter(|j| !j.refused)
                .flat_map(|j| j.positions.iter().map(|&(_, src, n, stride)| DecodeKey::Positions(src, n, stride)));
            let bytes = decode_plan_into(idx_keys.chain(pos_keys), &mut sc.decode_seen, &mut sc.decode_offsets);
            if any_uncached_idx { bytes.max(256) } else { bytes }
        }
    } else {
        0
    };
    let mut offsets = sc.decode_offsets.iter().copied();
    let enhanced_io = enhanced_barriers();
    let mut decoded_res: Option<(u64, ID3D12Resource)> = None;
    if decoded > 0
        && let Some((out, mut recycle, init_state)) = take_transient_rt_io(decoded, "ray tracing decoded inputs")
    {
        if init_state != D3D12_RESOURCE_STATE_COMMON && init_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            // SAFETY: open list; recycled buffer was left in `init_state` on previous use.
            unsafe {
                rt_buffer_barriers(
                    l,
                    &[RawBufferBarrier::new(
                        &out,
                        [
                            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                                | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        ],
                        [
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        ],
                    )],
                );
            }
            recycle.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        // SAFETY: a live buffer.
        let base = unsafe { out.GetGPUVirtualAddress() };
        let mut decode_bound = false;
        let mut pos_dispatched = false;
        if let Some(mega) = &ready.mega {
            sc.decode_specs.clear();
            for job in jobs.iter_mut() {
                if job.refused || job.cached.is_some() {
                    continue;
                }
                for &(g, (source, bias), triangles, swap, src_bytes) in &job.decodes {
                    let (at, first) = offsets.next().expect("one decode offset per index input");
                    if triangles == 0 {
                        job.geometries[g].Anonymous.Triangles.IndexBuffer = base;
                        if let Some(bases) = job.buf_bases.get_mut(g) {
                            bases.1 = base;
                        }
                        continue;
                    }
                    let dst = base + at;
                    job.geometries[g].Anonymous.Triangles.IndexBuffer = dst;
                    if let Some(bases) = job.buf_bases.get_mut(g) {
                        bases.1 = base;
                    }
                    if !first {
                        continue;
                    }
                    let (dst_base, dst_offset) = megakernel::window_for(base, dst, decoded_indices(triangles));
                    sc.decode_specs.push(megakernel::DecodeSpec {
                        src_base: source,
                        dst_base,
                        triangles,
                        mode: decode_mode(swap, src_bytes),
                        src_bias: bias as u32,
                        limit: decode_limit(job, g),
                        dst_offset,
                    });
                }
            }
            let amd_zero_fill = if host().is_some_and(crate::host::Host::is_amd) { 2u32 } else { 0u32 };
            let sanitize = u32::from(rt_sanitize()) | amd_zero_fill;
            sc.pos_specs.clear();
            let mut pos_vertices = 0u64;
            for job in jobs.iter_mut() {
                if job.refused {
                    continue;
                }
                for &(g, (source, bias), vertices, stride) in &job.positions {
                    let (at, first) = offsets.next().expect("one decode offset per position input");
                    let dst = base + at;
                    job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = dst;
                    if let Some(bases) = job.buf_bases.get_mut(g) {
                        bases.0 = base;
                    }
                    if !first {
                        continue;
                    }
                    let (dst_base, dst_offset) =
                        megakernel::window_for(base, dst, u64::from(vertices) * 12);
                    sc.pos_specs.push(megakernel::PositionSpec {
                        src_base: source,
                        dst_base,
                        vertices,
                        stride,
                        src_bias: bias as u32,
                        sanitize,
                        dst_offset,
                    });
                    pos_vertices += u64::from(vertices);
                }
            }
            if !sc.decode_specs.is_empty() {
                mega.dispatch_decode(l, &ready.decode, &sc.decode_specs, |va| {
                    resolve_rt_buffer(va, held_copies, Some((base, &out)), &sc.job_decoded, None, None)
                });
                C[C_DECODED].fetch_add(sc.decode_specs.len() as u64, Ordering::Relaxed);
                decode_bound = true;
            }
            if !sc.pos_specs.is_empty() {
                mega.dispatch_positions(l, &ready.positions, &sc.pos_specs, |va| {
                    resolve_rt_buffer(va, held_copies, Some((base, &out)), &sc.job_decoded, None, None)
                });
                C[C_POSITIONS].fetch_add(sc.pos_specs.len() as u64, Ordering::Relaxed);
                C[C_POSITION_VERTICES].fetch_add(pos_vertices, Ordering::Relaxed);
                pos_dispatched = true;
            }
        } else {
            for job in jobs.iter_mut() {
                if job.refused || job.cached.is_some() {
                    continue;
                }
                for &(g, (source, bias), triangles, swap, src_bytes) in &job.decodes {
                    let (at, first) = offsets.next().expect("one decode offset per index input");
                    if triangles == 0 {
                        job.geometries[g].Anonymous.Triangles.IndexBuffer = base;
                        if let Some(bases) = job.buf_bases.get_mut(g) {
                            bases.1 = base;
                        }
                        continue;
                    }
                    if !first {
                        job.geometries[g].Anonymous.Triangles.IndexBuffer = base + at;
                        if let Some(bases) = job.buf_bases.get_mut(g) {
                            bases.1 = base;
                        }
                        continue;
                    }
                    if !decode_bound {
                        ready.decode.bind(l);
                        decode_bound = true;
                    }
                    // SAFETY: an open list, live buffers (the copy is held by the list).
                    l.mark_gpu_work();
                    unsafe {
                        let constants = [
                            triangles,
                            decode_mode(swap, src_bytes),
                            bias as u32,
                            decode_limit(job, g),
                        ];
                        l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, source);
                        l.list.SetComputeRootUnorderedAccessView(2, base + at);
                        l.list.Dispatch(triangles.div_ceil(2).div_ceil(64), 1, 1);
                        job.geometries[g].Anonymous.Triangles.IndexBuffer = base + at;
                    }
                    if let Some(bases) = job.buf_bases.get_mut(g) {
                        bases.1 = base;
                    }
                    C[C_DECODED].fetch_add(1, Ordering::Relaxed);
                }
            }
            if jobs.iter().any(|j| !j.refused && !j.positions.is_empty()) {
                ready.positions.bind(l);
                pos_dispatched = true;
            }
            for job in jobs.iter_mut() {
                if job.refused {
                    continue;
                }
                for &(g, (source, bias), vertices, stride) in &job.positions {
                    let (at, first) = offsets.next().expect("one decode offset per position input");
                    if !first {
                        job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = base + at;
                        if let Some(bases) = job.buf_bases.get_mut(g) {
                            bases.0 = base;
                        }
                        continue;
                    }
                    // SAFETY: an open list, live buffers (the copy is held by the list).
                    unsafe {
                        let amd_zero_fill = if host().is_some_and(crate::host::Host::is_amd) { 2u32 } else { 0u32 };
                        let constants = [vertices, stride, bias as u32, u32::from(rt_sanitize()) | amd_zero_fill];
                        l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, source);
                        l.list.SetComputeRootUnorderedAccessView(2, base + at);
                        l.list.Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                        job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = base + at;
                    }
                    if let Some(bases) = job.buf_bases.get_mut(g) {
                        bases.0 = base;
                    }
                    C[C_POSITIONS].fetch_add(1, Ordering::Relaxed);
                    C[C_POSITION_VERTICES].fetch_add(u64::from(vertices), Ordering::Relaxed);
                }
            }
        }
        if decode_bound || pos_dispatched {
            passes = true;
        }
        decoded_res = Some((base, out.clone()));
        sc.written.push((out, recycle));
    } else if decoded > 0 {
        // No buffer: the structures with uncached packed indices or quantised positions get none.
        for job in jobs.iter_mut() {
            if !job.refused && ((job.cached.is_none() && !job.decodes.is_empty()) || !job.positions.is_empty()) {
                *job = Job::refusal(job.dest);
            }
        }
    }
    // Top levels: the instances with host addresses, and each instance's copy in the top
    // level's instance array (skipped when SM 6.10 Position Fetch or slim mode doesn't read copies: V2-Bug #006).
    let skip_pos_slim = slim::skip_positions();
    let write_array = writes_position_arrays();
    let refit_lease_on = refit_lease();
    // `W8C-1` (DXR 1.2 Hardware Opacity Micromaps): first-BLAS linkage fix
    // (`omm::linkable()` is a single relaxed atomic load when disabled).
    let omm_enabled = omm::linkable() && omm::is_capture_active() && omm::tier_1_2_supported(&ready.device);
    let tier0_enabled = omm::tier0_enabled();
    let mut held_arrays: Vec<Arc<Range>> = Vec::new();
    let mut pool_barriered = false;
    let mut scene_pool_copied = false;
    let mut gpu_instance_tables = 0usize;
    let mut seen_arrays: Vec<u64> = Vec::new();
    let mut cached_live: Option<Arc<Live>> = None;
    for (k, job) in jobs.iter_mut().enumerate() {
        if job.refused {
            continue;
        }
        // (an empty top level has its array too: a list recorded while it was empty binds it, and
        // may run after a build with instances)
        // On `larp-rt-record` (`defer_list.is_none()`), `record_inner` already resolved
        // `job.array` on the title thread so we never call `range_at` under `p.list`.
        if job.top && write_array && job.array.is_none() && defer_list.is_some() {
            job.array = instance_array(job);
        }
        let Some((source, bias)) = job.instances else { continue };
        let array = if write_array {
            let Some(array) = job.array.clone() else {
                // No room for its instance array: the top level gets no host structure.
                continue;
            };
            Some(array)
        } else {
            None
        };
        if let Some(snap) = job.scene_snapshot.take()
            && (!write_array || enhanced_io)
        {
            // When `LARP_P78_RETAINED_SOA=1`, `emit_tlas_instances_p78_retained_soa`
            // drives the partitioned SoA registry directly below with zero shadow walk.
            if !scene_graph::p78_retained_soa_enabled() && scene_graph::soa_verify_enabled() {
                let _zone = larp_tracy::zone!("rt::p78_retained_soa");
                scene_graph::p78_retained_soa_sync_and_verify(job.dest, snap.as_slice());
            }
            let live = cached_live.get_or_insert_with(live);
            let (holds, ranges) = live.holds_for(job.referenced_blas.as_deref());
            let Some(emitted) = ({
                let _zone = larp_tracy::zone!("rt::scene_emit");
                let emit_retained_or_legacy = || {
                    if scene_graph::retained_soa_enabled() {
                        scene_graph::emit_tlas_instances_retained_soa(
                            job.dest,
                            snap.as_slice(),
                            live.live_gen,
                            &live.table,
                            &live.offsets,
                            write_array,
                            array.as_ref().map(|a| a.at),
                        )
                    } else {
                        scene_graph::emit_tlas_instances(
                            job.dest,
                            snap.as_slice(),
                            live.live_gen,
                            &live.table,
                            &live.offsets,
                            write_array,
                            array.as_ref().map(|a| a.at),
                        )
                    }
                };
                if scene_graph::p78_retained_soa_enabled() {
                    let dirty_borrowed: Option<Vec<(u64, Option<(&[u64], &[u32])>)>> = live
                        .dirty_chunk_updates
                        .as_deref()
                        .filter(|du| du.len() <= LIVE_TABLE_INCREMENTAL_MAX_PAGES)
                        .map(|du| {
                            du.iter()
                                .map(|(b, c)| {
                                    (*b, c.as_deref().map(|lc| (lc.table.as_slice(), lc.offsets.as_slice())))
                                })
                                .collect()
                        });
                    match scene_graph::emit_tlas_instances_p78_retained_soa(
                        job.dest,
                        snap.as_slice(),
                        live.live_gen,
                        live.prev_live_gen,
                        &live.table,
                        &live.offsets,
                        dirty_borrowed.as_deref(),
                        write_array,
                        array.as_ref().map(|a| a.at),
                    ) {
                        Some(emitted) => Some(emitted),
                        None if !snap.as_slice().is_empty() => {
                            scene_graph::note_p78_fallback();
                            emit_retained_or_legacy()
                        }
                        None => None,
                    }
                } else {
                    emit_retained_or_legacy()
                }
            }) else {
                continue;
            };
            let slab_res = emitted.slab_resource();
            l.keep(slab_res);
            l.hold_if_first(emitted.slab_key(), || emitted.slab_hold());
            #[cfg(feature = "diagnostics")]
            {
                count_instances(&job.described, &live.table, &live.offsets);
                scene_graph::add_diag_misses(emitted.misses);
            }
            if let Some(ref arr) = array
                && let Some(copy_off) = emitted.copy_offsets_slice_offset
            {
                let copy_needed = !emitted.copy_already_in_pool
                    || seen_arrays.contains(&arr.at)
                    || emitted.copy_offsets_id == 0
                    || arr.array_content_id.load(Ordering::Acquire) != emitted.copy_offsets_id;
                if copy_needed {
                    l.note_rt_write();
                    if compute
                        && let Some(dl) = defer_list
                    {
                        dl.note_rt_write();
                    }
                    l.mark_gpu_work();
                    if !pool_barriered || seen_arrays.contains(&arr.at) {
                        // SAFETY: open list; `_pool` lives for `'static`.
                        unsafe {
                            rt_buffer_barriers(
                                l,
                                &[RawBufferBarrier::new(
                                    &ready.copies._pool,
                                    [
                                        D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                                        D3D12_BARRIER_SYNC_COPY,
                                    ],
                                    [
                                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                            | D3D12_BARRIER_ACCESS_COPY_DEST,
                                        D3D12_BARRIER_ACCESS_COPY_DEST,
                                    ],
                                )],
                            );
                        }
                        pool_barriered = true;
                    }
                    // SAFETY: open list; `_pool` and `slab_res` stay alive via `l.keep`/`l.hold`.
                    unsafe {
                        l.list.CopyBufferRegion(
                            &ready.copies._pool,
                            arr.at,
                            slab_res,
                            copy_off,
                            u64::from(job.count) * 4,
                        );
                    }
                    arr.array_content_id
                        .store(emitted.copy_offsets_id, Ordering::Release);
                    seen_arrays.push(arr.at);
                    scene_pool_copied = true;
                    POS[X_ARRAYS].fetch_add(1, Ordering::Relaxed);
                }
                held_arrays.push(arr.clone());
            }
            sc.tables.push((k, emitted.desc_gpu_va, holds, ranges));
            continue;
        }
        let Some((out, mut recycle, init_state)) = take_transient_rt_io(u64::from(job.count) * 64, "ray tracing instances")
        else {
            continue;
        };
        let live = cached_live.get_or_insert_with(live);
        let (table, offsets) = (&live.table, &live.offsets);
        let (holds, ranges) = live.holds_for(job.referenced_blas.as_deref());
        let (table_gpu, offsets_gpu, table_mask) = if live.pending_rows.is_empty()
            && let Some(gpu) = &live.gpu
            && let Some(buf) = &gpu.slab.resource
        {
            l.keep(buf);
            // Hold `Arc<LiveSlab>` on the command list so `LiveSlab::drop` only
            // recycles its buffer into `LIVE_SLAB_FREE` once every GPU reader finishes.
            l.hold_if_first(Arc::as_ptr(&gpu.slab) as usize, || Box::new(gpu.slab.clone()));
            (gpu.table_gpu, gpu.offsets_gpu, gpu.mask)
        } else {
            let (htable, hoffsets, mask) = build_live_hash_table(table, offsets);
            let tbytes = (htable.len() as u64 * 8).max(16);
            let Some((tg, tdata)) = l.scratch(tbytes) else { continue };
            // SAFETY: `tbytes` of upload memory the list holds; the hash table fits.
            unsafe { std::ptr::copy_nonoverlapping(htable.as_ptr().cast::<u8>(), tdata, htable.len() * 8) };
            let obytes = (hoffsets.len() as u64 * 4).max(16);
            let Some((og, odata)) = l.scratch(obytes) else { continue };
            // SAFETY: `obytes` of upload memory the list holds; the offsets fit.
            unsafe { std::ptr::copy_nonoverlapping(hoffsets.as_ptr().cast::<u8>(), odata, hoffsets.len() * 4) };
            if !live.pending_rows.is_empty() {
                let pending = live.pending_rows.clone();
                let list_id = l.id();
                let htable_len = htable.len();
                let hoffsets_len = hoffsets.len();
                let tptr = tdata as usize;
                let optr = odata as usize;
                let once = std::sync::Once::new();
                l.defer_host(move || {
                    once.call_once(|| {
                        let guard = map_read();
                        // SAFETY: disjoint upload scratch slices remain pinned on this list through submission;
                        // `once` guarantees replay never mutates bytes an earlier execution may read.
                        let (late, unresolved) = unsafe {
                            let ht = std::slice::from_raw_parts_mut(tptr as *mut u64, htable_len);
                            let ho = std::slice::from_raw_parts_mut(optr as *mut u32, hoffsets_len);
                            resolve_pending_rows(ht, ho, mask, &pending, list_id, |row| {
                                let Some(s) = guard.as_ref().and_then(|m| m.get(&row.title)) else {
                                    return (false, false);
                                };
                                if s.build_gen != row.build_gen || s.abandoned.load(Ordering::Acquire) {
                                    return (false, false);
                                }
                                if row.list == list_id {
                                    (true, false)
                                } else {
                                    (s.recorded.submitted(), true)
                                }
                            })
                        };
                        drop(guard);
                        #[cfg(target_arch = "x86_64")]
                        unsafe {
                            std::arch::x86_64::_mm_sfence();
                        }
                        if late != 0 {
                            C_LATE_ROWS.fetch_add(late, Ordering::Relaxed);
                        }
                        if unresolved != 0 {
                            C_UNRESOLVED_ROWS.fetch_add(unresolved, Ordering::Relaxed);
                        }
                    });
                });
            }
            (tg, og, mask)
        };
        if init_state != D3D12_RESOURCE_STATE_COMMON && init_state != D3D12_RESOURCE_STATE_UNORDERED_ACCESS {
            // SAFETY: open list; recycled buffer was left in `init_state` on previous use.
            unsafe {
                rt_buffer_barriers(
                    l,
                    &[RawBufferBarrier::new(
                        &out,
                        [
                            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                                | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        ],
                        [
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        ],
                    )],
                );
            }
            recycle.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        }
        ready.copies.instances.bind(l);
        l.note_rt_write();
        if compute
            && let Some(dl) = defer_list
        {
            dl.note_rt_write();
        }
        if let Some(ref arr) = array {
            if write_array {
                arr.array_content_id.store(0, Ordering::Release);
            }
            held_arrays.push(arr.clone());
        }
        #[cfg(feature = "diagnostics")]
        count_instances(&job.described, table, offsets);
        let array_gpu = match &array {
            Some(arr) => ready.copies.gpu + arr.at,
            None => ready.copies.gpu,
        };
        // SAFETY: an open list, live buffers.
        unsafe {
            let constants = [job.count, table_mask, bias, u32::from(write_array)];
            l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list.SetComputeRootShaderResourceView(1, source - u64::from(bias));
            l.list.SetComputeRootShaderResourceView(2, table_gpu);
            l.list.SetComputeRootShaderResourceView(3, offsets_gpu);
            l.list.SetComputeRootUnorderedAccessView(4, out.GetGPUVirtualAddress());
            l.list.SetComputeRootUnorderedAccessView(
                5,
                ready.counts_gpu + u64::from(larp_shader::emit::sites::RT_COUNTS) * 4,
            );
            l.list.SetComputeRootUnorderedAccessView(6, array_gpu);
            // The array may be written again in place: barrier once before the
            // batch (or if the same array range is rewritten in this call)
            // so distinct TLAS instance passes can overlap on the GPU.
            if let Some(ref arr) = array {
                if !pool_barriered || seen_arrays.contains(&arr.at) {
                    rt_buffer_barriers(
                        l,
                        &[RawBufferBarrier::new(
                            &ready.copies._pool,
                            [D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING],
                            [
                                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                                D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            ],
                        )],
                    );
                    pool_barriered = true;
                }
                seen_arrays.push(arr.at);
            }
            l.list.Dispatch(job.count.div_ceil(64), 1, 1);
        }
        l.keep(&ready.counts);
        if write_array {
            POS[X_ARRAYS].fetch_add(1, Ordering::Relaxed);
        }
        passes = true;
        // SAFETY: `out` is a live D3D12 buffer kept on `l` below.
        let out_gpu = unsafe { out.GetGPUVirtualAddress() };
        gpu_instance_tables += 1;
        sc.tables.push((k, out_gpu, holds, ranges));
        sc.written.push((out, recycle));
    }
    hold_vec(l, &mut held_arrays);
    if !sc.written.is_empty() || scene_pool_copied {
        let had_gpu_instances = gpu_instance_tables > 0;
        let has_decoded_out = sc.written.len() > gpu_instance_tables;
        let need_pool_barrier = (had_gpu_instances && write_array) || scene_pool_copied;
        // `write_copies` (`TRIANGLES` CS) and optional OMM bake read the decoded IO buffer in
        // `COMPUTE_SHADING`; include it on the decoded buffer when emitting without `ready.counts`.
        let decoded_after_sync = if write_array || omm_enabled {
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING
        } else {
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
        };
        if true {
            let pool_after_sync = rt_shading_sync(l.alloc_kind() == crate::allocators::COMPUTE, true);
            let total = sc.written.len() + usize::from(had_gpu_instances) + usize::from(need_pool_barrier);
            let push_all = |push: &mut dyn FnMut(RawBufferBarrier)| {
                if had_gpu_instances {
                    push(RawBufferBarrier::new(
                        &ready.counts,
                        [D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_SYNC_COMPUTE_SHADING],
                        [D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS],
                    ));
                }
                if need_pool_barrier {
                    let pool_before_sync = match (had_gpu_instances && write_array, scene_pool_copied) {
                        (true, true) => D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                        (true, false) => D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        (false, true) => D3D12_BARRIER_SYNC_COPY,
                        (false, false) => D3D12_BARRIER_SYNC_ALL,
                    };
                    let pool_before_access = match (had_gpu_instances && write_array, scene_pool_copied) {
                        (true, true) => D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                        (true, false) => D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        (false, true) => D3D12_BARRIER_ACCESS_COPY_DEST,
                        (false, false) => D3D12_BARRIER_ACCESS_NO_ACCESS,
                    };
                    push(RawBufferBarrier::new(
                        &ready.copies._pool,
                        [pool_before_sync, pool_after_sync],
                        [
                            pool_before_access,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        ],
                    ));
                }
                for (idx, (w, _)) in sc.written.iter().enumerate() {
                    let after_sync = if idx == 0 && has_decoded_out {
                        decoded_after_sync
                    } else {
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    };
                    push(RawBufferBarrier::new(
                        w,
                        [D3D12_BARRIER_SYNC_COMPUTE_SHADING, after_sync],
                        [
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        ],
                    ));
                }
            };
            if total <= 8 {
                let mut stack = [std::mem::MaybeUninit::<RawBufferBarrier>::uninit(); 8];
                let mut n = 0usize;
                push_all(&mut |b| {
                    stack[n].write(b);
                    n += 1;
                });
                // SAFETY: `stack[..n]` is initialized; open list; transient IO buffers kept alive.
                unsafe {
                    let slice = std::slice::from_raw_parts(stack.as_ptr().cast::<RawBufferBarrier>(), n);
                    rt_buffer_barriers(l, slice);
                }
            } else {
                let mut buf_barriers = Vec::with_capacity(total);
                push_all(&mut |b| buf_barriers.push(b));
                // SAFETY: an open list; all transient IO buffers stay alive via `l.keep`/`l.hold`.
                unsafe { rt_buffer_barriers(l, &buf_barriers) };
            }
        }
        if sc.written.len() == 1 {
            let (w, mut r) = sc.written.pop().expect("len == 1");
            if !enhanced_io {
                r.state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            }
            l.keep(&w);
            l.hold(Box::new(r));
        } else if !sc.written.is_empty() {
            let mut recycles = Vec::with_capacity(sc.written.len());
            for (w, mut r) in sc.written.drain(..) {
                if !enhanced_io {
                    r.state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                }
                l.keep(&w);
                recycles.push(r);
            }
            l.hold(Box::new(recycles));
        }
    }
    // The builds (`sc.descs`, `sc.scratch_at`, `sc.writes`, `sc.tops`, `sc.built_resources`,
    // `sc.built_ptrs`, `sc.dropped_structures`, `sc.held_leases`, `sc.held_tlas_ranges` live
    // in TLS `scratch::Guard` so heap capacities are reused across calls).
    sc.descs.reserve(jobs.len());
    sc.scratch_at.reserve(jobs.len());
    let mut scratch_len = 0u64;
    let mut scratch_wave_cur = 0u64;
    let mut scratch_wave_idx = 0u32;
    // Reserve room for every possible full-build fallback not already covered by
    // a pre-allocated `pre_posts` buffer, allocating lazily only if a build needs a slot (`#6887`).
    let mut post_capacity = (compactable_count > 0).then_some(compactable_count);
    let mut post: Option<Arc<PostBuild>> = None;
    let mut slots = 0u32;
    // Shared per-batch handles for `compute_pending` (0 per-job `Arc` allocations
    // or `PendingMeta` lock acquisitions) or inline (`!compute`) lists.
    let compute_handles = compute_pending.map(|p| buildq::handles(p));
    let mut pending_writes_frame_blas = false;
    let mut pending_writes_stream_blas = false;
    let mut pending_writes_pos = false;
    let batch_abandoned: Option<Arc<AtomicBool>> = (!compute).then(|| Arc::new(AtomicBool::new(false)));
    // Pre-compute `copy_len` once per non-top job and pre-allocate position-copy ranges
    // OUTSIDE `MAP.write()` using TLS scratch vectors (zero heap allocs in steady state).
    let has_bottom_jobs = write_array && any_bottom;
    sc.copy_lens.clear();
    sc.prealloc_ranges.clear();
    if has_bottom_jobs {
        sc.copy_lens.reserve(jobs.len());
        let mut any_triangles = false;
        for (k, job) in jobs.iter().enumerate() {
            let cl = if !job.refused && !job.top {
                if let Some((tk, ref tpl)) = single_decode_tpl
                    && tk == k
                {
                    tpl.copy_len
                } else if single_decode_admit_idx == Some(k) {
                    copy_len(&job.geometries)
                } else if job.template_sem_hash != 0 {
                    if let Some(tpl) = BLAS_TEMPLATES.get_matching(job.dest, job.template_sem_hash) {
                        tpl.copy_len
                    } else {
                        let cl = copy_len(&job.geometries);
                        if BLAS_TEMPLATES.admit(job.dest, job.template_sem_hash) {
                            BLAS_TEMPLATES.insert(
                                job.dest,
                                Arc::new(BlasTemplate {
                                    sem_hash: job.template_sem_hash,
                                    copy_len: cl,
                                    decode_bytes: 0,
                                    decode_plan: Box::new([]),
                                }),
                            );
                        }
                        cl
                    }
                } else {
                    copy_len(&job.geometries)
                }
            } else {
                (0, 0)
            };
            any_triangles |= cl.1 > 0;
            sc.copy_lens.push(cl);
        }
        if any_triangles {
            sc.prealloc_ranges.resize(jobs.len(), None);
            {
                let mr = map_read();
                if let Some(m) = mr.as_ref() {
                    for (k, job) in jobs.iter().enumerate() {
                        let (len, triangles) = sc.copy_lens[k];
                        if triangles == 0 {
                            continue;
                        }
                        sc.prealloc_ranges[k] = m
                            .get(&job.dest)
                            .filter(|s| !s.top)
                            .and_then(|s| s.range.as_ref())
                            .filter(|r| r.is_exclusive() && r.len >= len)
                            .map(RangeOwner::arc);
                    }
                }
            }
            for (k, slot) in sc.prealloc_ranges.iter_mut().enumerate() {
                let (len, triangles) = sc.copy_lens[k];
                if triangles > 0 && slot.is_none() {
                    *slot = allocate(len, triangles, false);
                }
            }
        }
    }
    // Pre-allocate `STAGING_SLABS` leases once before `'jobs` so `MAP.write()` stays held
    // across contiguous compactable rehydrate jobs instead of bouncing `MAP` + `STAGING_SLABS` per item.
    sc.prealloc_leases.clear();
    if any_rehydrate && compact_rehydrates {
        Lease::take_staging_batch_into(jobs, &mut sc.prealloc_leases);
    }
    // Keep `omm_pins` alive until after `BuildRaytracingAccelerationStructure` finishes!
    let mut omm_pins: Vec<OmmBuildPin> = Vec::new();
    let is_compute_list = l.alloc_kind() == crate::allocators::COMPUTE;
    let ft_mode = rt_fast_trace_mode();
    let min_mem = rt_minimize_memory();
    let pos_blas_flag = crate::posfetch::blas_flag();
    let wave_scratch = max_wave_scratch();
    let mut kind_counts = [0u64; 4]; // [rehydrates, tops, updates, builds]
    let mut in_place_pos = 0u64;
    let jobs_ptr = jobs.as_ptr();
    let jobs_len = jobs.len();
    let mut kept_overwritten: Vec<ReplacedKeep> = Vec::new();
    let mut desc_res_idx: Vec<u32> = if jobs.len() > 1 {
        Vec::with_capacity(jobs.len())
    } else {
        Vec::new()
    };
    {
        // Keep `MAP` locked across contiguous title-allocated jobs in steady state,
        // releasing cleanly whenever sparse-span growth, lazy `post_build`, rehydrate
        // `Lease::take`, or cached-decode retry requires out-of-lock work (`#6887`).
        let mut batch_map: Option<std::sync::RwLockWriteGuard<'static, Option<StructureMap>>> = None;
        let mut polled_done: Option<u64> = None;
        let mut last_built_ptr: *mut core::ffi::c_void = std::ptr::null_mut();
        let mut last_built_idx: u32 = 0;
        let mut last_span_ptr: usize = 0;
        'jobs: for (k, job) in jobs.iter_mut().enumerate() {
            if k + 4 < jobs_len {
                // SAFETY: `k + 4 < jobs_len`; prefetching upcoming `Job` cache lines reduces L1D misses.
                let next_addr = unsafe { jobs_ptr.add(k + 4) } as u64;
                prefetch_t0(next_addr);
                prefetch_t0(next_addr + 64);
                prefetch_t0(next_addr + 128);
            }
            if job.refused {
                let bm = batch_map.get_or_insert_with(map);
                if let Some(old) = bm.as_mut().and_then(|m| gone(m, job.dest)) {
                    sc.dropped_structures.push(old);
                }
                continue;
            }
            let instances = sc.tables.iter().find(|t| t.0 == k);
            if job.top && write_array && job.array.is_none() {
                // No room for its instance array (counted). An empty top can still build.
                let bm = batch_map.get_or_insert_with(map);
                if let Some(old) = bm.as_mut().and_then(|m| gone(m, job.dest)) {
                    sc.dropped_structures.push(old);
                }
                if job.count > 0 {
                    continue;
                }
            }
            if job.top && job.count > 0 && instances.is_none() {
                Refusal::NoCopy.count();
                let bm = batch_map.get_or_insert_with(map);
                if let Some(old) = bm.as_mut().and_then(|m| gone(m, job.dest)) {
                    sc.dropped_structures.push(old);
                }
                continue;
            }
            let instance_descs = instances.map_or(0, |t| t.1);
            // `W8C-1` (DXR 1.2 OMM): prepare/link 4-state opacity micromap arrays outside `MAP`.
            let mut job_prepared_omm: Option<omm::PreparedBake> = None;
            let mut omm_links: Vec<Option<omm::OmmLink>> = Vec::new();
            let mut chosen_omm: Option<(
                OmmBuildPin,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
                u64,
                Vec<u64>,
            )> = None;
            let mut ran_ada_omm_sync = false;
            let mut missed_omm_vbs: Vec<(u64, u64, u32)> = Vec::new();
            let has_hitrec = !job.top && omm_enabled && omm::has_hitrec_for_blas(job.dest);
            if !job.top
                && omm_enabled
                && (has_hitrec
                    || job
                        .omm_geoms
                        .iter()
                        .any(|&(g, vb, ..)| vb != 0 && omm_eligible_geometry(job.geometries[g].Flags)))
            {
                ran_ada_omm_sync = true;
                batch_map = None;
                let mut bake_inputs: Vec<omm::BakeGeometryInput> = Vec::new();
                let mut omm_cursor = 0usize;
                for g in 0..job.geometries.len() {
                    while omm_cursor < job.omm_geoms.len() && job.omm_geoms[omm_cursor].0 < g {
                        omm_cursor += 1;
                    }
                    let (title_vb, quantised, title_stride) = job
                        .omm_geoms
                        .get(omm_cursor)
                        .filter(|e| e.0 == g)
                        .map_or((0u64, false, 0u32), |&(_, vb, q, st)| (vb, q, st));
                    let d = &job.geometries[g];
                    if d.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES
                        || !omm_eligible_geometry(d.Flags)
                    {
                        continue;
                    }
                    // SAFETY: `d.Type == TRIANGLES` checked above.
                    let t = unsafe { d.Anonymous.Triangles };
                    let hdr = if quantised { HEADER } else { 0 };
                    let meta = omm::GeomOpacityMeta {
                        guest_geom_flags: d.Flags.0 as u32,
                        is_opaque: false,
                        no_duplicate_anyhit: (d.Flags.0
                            & windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0)
                            != 0,
                        is_dynamic_or_updatable: (job.flags & (0x1 | 0x20)) != 0,
                        leaves_all_opaque: None,
                    };
                    let (src, hitrec_flags) = if has_hitrec {
                        match omm::resolve_hit_record_alpha_source(job.dest, g as u32, t.VertexCount) {
                            omm::HitRecResolve::Hit(s, rec) => (s, Some(rec.flags())),
                            omm::HitRecResolve::RejectedFlags(rf) => {
                                let derived = omm::derive_hit_record_flags_for_geom(rf, meta);
                                let _ = omm::sync_hit_record_flags(job.dest, g as u32, title_vb, derived);
                                omm::note_match_guard();
                                continue;
                            }
                            omm::HitRecResolve::NeedsUvXform(rf) => {
                                let derived = omm::derive_hit_record_flags_for_geom(rf, meta);
                                let _ = omm::sync_hit_record_flags(job.dest, g as u32, title_vb, derived);
                                continue;
                            }
                            omm::HitRecResolve::MissingView => {
                                if job.rehydrate && job.rehydrate_hdr.is_some() && title_vb != 0 {
                                    missed_omm_vbs.push((
                                        crate::pieces::system_va(title_vb),
                                        hdr,
                                        title_stride,
                                    ));
                                }
                                continue;
                            }
                            omm::HitRecResolve::Unavailable => {
                                if title_vb == 0 {
                                    continue;
                                }
                                match omm::source_for_vertex_checked(title_vb, hdr, title_stride) {
                                    omm::MatchResult::Hit(s) => (s, None),
                                    omm::MatchResult::MissNoSource | omm::MatchResult::MissSpanUv => {
                                        if job.rehydrate && job.rehydrate_hdr.is_some() {
                                            missed_omm_vbs.push((
                                                crate::pieces::system_va(title_vb),
                                                hdr,
                                                title_stride,
                                            ));
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    } else {
                        if title_vb == 0 {
                            continue;
                        }
                        match omm::source_for_vertex_checked(title_vb, hdr, title_stride) {
                            omm::MatchResult::Hit(s) => (s, None),
                            omm::MatchResult::MissNoSource | omm::MatchResult::MissSpanUv => {
                                if job.rehydrate && job.rehydrate_hdr.is_some() {
                                    missed_omm_vbs.push((
                                        crate::pieces::system_va(title_vb),
                                        hdr,
                                        title_stride,
                                    ));
                                }
                                continue;
                            }
                        }
                    };
                    let existing_hit = match hitrec_flags {
                        Some(rf) => {
                            let prev = omm::hit_record_flags_for(job.dest, g as u32, title_vb);
                            omm::HitRecordFlags::new(prev.flags0 | rf.flags0, prev.flags1 | rf.flags1)
                        }
                        None => omm::hit_record_flags_for(job.dest, g as u32, title_vb),
                    };
                    let derived_hit = omm::derive_hit_record_flags_for_geom(existing_hit, meta);
                    let hit_flags = omm::sync_hit_record_flags(job.dest, g as u32, title_vb, derived_hit);
                    if omm::classify_hit_record(hit_flags) != omm::OmmHitRecordPolicy::Allow {
                        omm::note_match_guard();
                        continue;
                    }
                    // `V7-A5`: only register alpha sources when `omm_enabled` (`is_capture_active()`),
                    // since Tier-0-only DXR 1.1 hosts (Ampere) never populate `VERTEX_SOURCES`.
                    omm::register_alpha_source(job.dest, g as u32, src);
                    let tri_count = triangles_of(d);
                    let index_width = match t.IndexFormat {
                        DXGI_FORMAT_R16_UINT => 2,
                        DXGI_FORMAT_R32_UINT => 4,
                        _ => 0,
                    };
                    bake_inputs.push(omm::BakeGeometryInput {
                        geometry_index: g as u32,
                        tri_count,
                        vertex_count: t.VertexCount,
                        index_gpu_va: t.IndexBuffer,
                        index_width,
                        decoded_first: None,
                    });
                }
                if omm_enabled && !bake_inputs.is_empty() {
                    job_prepared_omm = omm::prepare_pending(&ready.device, job.dest, &bake_inputs);
                }
                if omm_enabled {
                    omm_links = (0..job.geometries.len() as u32)
                        .map(|g| {
                            if !omm_eligible_geometry(job.geometries[g as usize].Flags) {
                                return None;
                            }
                            job_prepared_omm
                                .as_ref()
                                .and_then(|p| p.link_for(g).map(|(link, _)| link))
                                .or_else(|| omm::omm_of(job.dest, g))
                        })
                        .collect();
                }
                if omm_enabled && omm_links.iter().any(Option::is_some) {
                    let pin = build_omm_pin(&job.geometries, &omm_links);
                    let omm_arrays: Vec<u64> = omm_links
                        .iter()
                        .map(|l| l.as_ref().map_or(0, |o| o.linkage.array))
                        .collect();
                    let omm_sig = geom_signature_with_omms(
                        job.top,
                        job.count,
                        &job.geometries,
                        &job.transforms,
                        &omm_arrays,
                    );
                    let mut omm_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    let prebuild_inputs = host_inputs(false, job.flags & !0x20, job.count, &pin.descs, 0);
                    // SAFETY: `pin.descs` and its boxed triangle/linkage slices live through this call.
                    unsafe {
                        ready
                            .device
                            .GetRaytracingAccelerationStructurePrebuildInfo(&prebuild_inputs, &mut omm_info);
                    }
                    let full = omm_info.ResultDataMaxSizeInBytes;
                    let fits_block = job.block.as_ref().is_none_or(|b| full <= b.range);
                    let fits_scratch = job
                        .scratch
                        .is_none_or(|(_, range)| omm_info.ScratchDataSizeInBytes <= range || refit_lease_on);
                    if full > 0 && fits_block && fits_scratch {
                        chosen_omm = Some((pin, omm_info, omm_sig, omm_arrays));
                    } else {
                        omm::note_match_fit();
                        if let Some(ref p) = job_prepared_omm {
                            p.note_aborted();
                            job_prepared_omm = None;
                        }
                    }
                }
            }
            if !job.top && (omm_enabled || tier0_enabled) && !ran_ada_omm_sync && !job.tier0_synced {
                let (_, t0_promoted) = sync_job_hit_records_and_tier0(
                    job.dest,
                    job.flags,
                    &mut job.geometries,
                    &job.omm_geoms,
                    None,
                    job.tier0_synced,
                    tier0_enabled,
                );
                if t0_promoted > 0 && chosen_omm.is_none() {
                    size_job(ready, job);
                }
                job.tier0_synced = true;
            }
            if let Some((_, omm_info, omm_sig, _)) = &chosen_omm {
                job.info = *omm_info;
                job.geom_sig = *omm_sig;
                if let Some(ref prepared) = job_prepared_omm {
                    if omm::record_prepared_on_host(l, prepared) {
                        passes = true;
                        omm::commit_prepared(prepared);
                    } else {
                        omm::note_match_fit();
                        prepared.note_aborted();
                        chosen_omm = None;
                    }
                }
            }
            let info = job.info;
            let do_rehydrate_staging = needs_rehydrate_staging(job.rehydrate, compact_rehydrates, job);
            let mut in_place_rehydrate = false;
            let destination = match &job.block {
                Some(block) => Some((block.resource.clone(), job.dest, None)),
                None if do_rehydrate_staging => {
                    // Two-pool `STAGING_SLABS` -> persistent `SLABS` (`W9C-5` / `17-revive`):
                    // consume the batch-preallocated staging lease without dropping `MAP.write()`,
                    // falling back to an out-of-lock allocation only if OMM grew the required size.
                    match sc.prealloc_leases.get_mut(k).and_then(Option::take) {
                        Some(pre) if pre.len >= info.ResultDataMaxSizeInBytes => {
                            Some((pre.resource.clone(), pre.gpu, Some(pre)))
                        }
                        too_small => {
                            batch_map = None;
                            drop(too_small);
                            Lease::take_in(info.ResultDataMaxSizeInBytes, true)
                                .map(|l| (l.resource.clone(), l.gpu, Some(Arc::new(l))))
                        }
                    }
                }
                None => {
                    // Non-compactable rehydrate, cached static BLAS, or `LARP_RT_REFIT_LEASE`
                    // update: check existing persistent lease using the held `MAP` guard (only
                    // dropping `MAP` when `Lease::take_in` actually needs to allocate a slab).
                    let check_existing = |m: &Option<StructureMap>| {
                        m.as_ref().and_then(|m| m.get(&job.dest)).and_then(|s| {
                            let lease = s.lease.as_ref()?;
                            (!lease.staging
                                && s.top == job.top
                                && s.size >= info.ResultDataMaxSizeInBytes
                                && !lease.cached.load(Ordering::Relaxed))
                            .then(|| (s.resource.clone(), s.gpu, Some(lease.clone())))
                        })
                    };
                    let mapped = match batch_map.as_deref() {
                        Some(m) => check_existing(m),
                        None => check_existing(&map_read()),
                    };
                    if mapped.is_some() {
                        in_place_rehydrate = true;
                        C[C_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                        mapped
                    } else {
                        batch_map = None;
                        Lease::take_in(info.ResultDataMaxSizeInBytes, false)
                            .map(|l| (l.resource.clone(), l.gpu, Some(Arc::new(l))))
                    }
                }
            };
            let Some((resource, gpu, lease)) = destination else {
                if job.leased {
                    REFIT[R_NO_LEASE].fetch_add(1, Ordering::Relaxed);
                }
                let bm = batch_map.get_or_insert_with(map);
                if let Some(old) = bm.as_mut().and_then(|m| gone(m, job.dest)) {
                    sc.dropped_structures.push(old);
                }
                continue;
            };
            // Earlier jobs in this batch have already published their entries. Keep the
            // decision and its replacement under the same lock, including after allocation (`#6887`).
            let mut span = job.span.take();
            let mut span_bytes = job.placed_bytes;
            let range = job.block.as_ref().map(|b| b.range);
            let mut may_grow = true;
            let (plan, compactable, sizes, existing_own_range, existing_resized, existing_compacted, existing_decoded) =
                loop {
                    let m_guard = batch_map.get_or_insert_with(map);
                    let current = m_guard.as_ref().and_then(|m| m.get(&job.dest));
                    let source = current
                        .filter(|s| {
                            structure_refit_ready(&s.abandoned)
                                && (!job.leased || s.size >= info.ResultDataMaxSizeInBytes)
                        })
                        .map(BuildSource::from);
                    let plan = job.plan(source, gpu);
                    if may_grow
                        && span.as_ref().is_some_and(|_| plan.bytes > span_bytes)
                        && range.is_some_and(|bytes| plan.bytes <= bytes)
                    {
                        batch_map = None;
                        may_grow = false;
                        let Some(grown) = job.block.as_ref().and_then(|b| b.sparse_span(plan.bytes)) else {
                            if let Some(old) = map().as_mut().and_then(|m| gone(m, job.dest)) {
                                sc.dropped_structures.push(old);
                            }
                            continue 'jobs;
                        };
                        span = Some(grown);
                        span_bytes = plan.bytes;
                        continue;
                    }
                    let standing_compactable = current.filter(|_| plan.updating()).map(|s| s.compactable);
                    let compactable = plan.flags & ALLOW_COMPACTION != 0 && standing_compactable.unwrap_or(true);
                    let sizes = takes_size(plan.flags, standing_compactable, !job.posts.is_empty());
                    let has_pre_post = job.pre_post_slot.is_some()
                        && (job.pre_post_buf as usize) < pre_posts.len();
                    if sizes && !has_pre_post && let Some(capacity) = post_capacity.take() {
                        batch_map = None;
                        post = post_build(capacity, compute_pending.cloned());
                        continue;
                    }
                    if let Some(snapshot) = job.cached.take() {
                        let standing_decoded = current.and_then(|s| s.decoded.as_ref());
                        if plan.updating() && standing_decoded.is_some_and(|s| Arc::ptr_eq(s, &snapshot)) {
                            for entry in snapshot.entries.as_slice() {
                                job.geometries[entry.geom].Anonymous.Triangles.IndexBuffer = entry.gpu;
                                if let Some(bases) = job.buf_bases.get_mut(entry.geom) {
                                    bases.1 = snapshot.slab_gpu;
                                }
                            }
                            C[C_DECODED_CACHED].fetch_add(snapshot.entries.len() as u64, Ordering::Relaxed);
                            if k < sc.job_decoded.len() {
                                sc.job_decoded[k] = Some(snapshot);
                            }
                        } else {
                            // Source changed between snapshot and MAP lock: decode inputs outside MAP (`#6887`).
                            batch_map = None;
                            if !redecode_job_indices(ready, l, job, enhanced_io) {
                                if let Some(old) = map().as_mut().and_then(|m| gone(m, job.dest)) {
                                    sc.dropped_structures.push(old);
                                }
                                continue 'jobs;
                            }
                            passes = true;
                            continue;
                        }
                    }
                    // Extract the fields needed after `loop` from `current` in place to avoid a
                    // second `m.get(&job.dest)` hash lookup, polling `buildq::completed_value()`
                    // at most once per `record_jobs` call for `resized_at`.
                    let (own_range, resized, compacted, decoded) = if let Some(s) = current {
                        let own = if !job.top && !s.top && write_array && s.gpu == gpu {
                            let (len, triangles) = sc
                                .copy_lens
                                .get(k)
                                .copied()
                                .unwrap_or_else(|| copy_len(&job.geometries));
                            (triangles > 0)
                                .then(|| {
                                    s.range
                                        .as_ref()
                                        .filter(|r| r.is_exclusive() && r.len >= len)
                                        .map(RangeOwner::arc)
                                })
                                .flatten()
                        } else {
                            None
                        };
                        if plan.updating() {
                            let resized = s.updated.is_some()
                                && s.compacted.is_some()
                                && s.resized_at(*polled_done.get_or_insert_with(buildq::completed_value));
                            let compacted = s.compacted.clone();
                            let decoded = if sc.job_decoded.get(k).and_then(Option::as_ref).is_none() {
                                s.decoded.clone()
                            } else {
                                None
                            };
                            (own, resized, compacted, decoded)
                        } else {
                            (own, false, None, None)
                        }
                    } else {
                        (None, false, None, None)
                    };
                    break (plan, compactable, sizes, own_range, resized, compacted, decoded);
                };
            let m = batch_map.as_mut().expect("MAP lock held").get_or_insert_with(StructureMap::new);
            let flags = plan.flags;
            let updating = plan.updating();
            if flags != job.flags {
                C[C_UPDATE_WITHOUT].fetch_add(1, Ordering::Relaxed);
            }
            if updating && !sizes && flags & ALLOW_COMPACTION != 0 {
                C[C_UPDATE_UNSIZED].fetch_add(1, Ordering::Relaxed);
            }
            let mut inputs =
                host_inputs_with(ft_mode, min_mem, pos_blas_flag, job.top, flags, job.count, &job.geometries, instance_descs);
            let has_chosen_omm = chosen_omm.is_some();
            let omms = chosen_omm.as_ref().and_then(|_| Omms::of(&omm_links));
            let omm_arrays = if let Some((pin, _, _, arrays)) = chosen_omm {
                for link in omm_links.iter().flatten() {
                    l.keep(&link.array);
                    omm::note_linked();
                }
                l.hold(Box::new(omm_links));
                if !job.top {
                    inputs.Anonymous.pGeometryDescs = pin.descs.as_ptr();
                }
                omm_pins.push(pin);
                arrays
            } else {
                Vec::new()
            };
            // Check destination range capacity for BOTH sparse spans and non-sparse blocks (`#6887`).
            let room = match &lease {
                Some(l) => l.len,
                None => build_room(span.as_ref().map(|_| span_bytes), range),
            };
            if plan.bytes > room {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        at = format_args!("{:#x}", job.dest),
                        writes = plan.bytes,
                        room,
                        updating,
                        "host ray tracing: build exceeds destination range, refused"
                    );
                }
                C[C_LARGER].fetch_add(1, Ordering::Relaxed);
                if let Some(old) = gone(m, job.dest) {
                    sc.dropped_structures.push(old);
                }
                continue;
            }
            let need = if updating {
                info.UpdateScratchDataSizeInBytes
            } else {
                info.ScratchDataSizeInBytes
            };
            let title_scratch_short = job.scratch.is_some_and(|(_, r)| need > r);
            // W15A-6 #1 (`37-legend 0fe08e19`): unconditionally fall back to layer-owned
            // scratch on ANY `title_scratch_short` (including TLAS & non-leased BLAS) so
            // existing RT structures stay alive instead of being dropped via `gone()`.
            let use_layer_scratch = if title_scratch_short {
                C[C_SCRATCH_SHORT].fetch_add(1, Ordering::Relaxed);
                if refit_lease_on && (!job.top && (job.flags & 0x20 != 0 || job.leased)) {
                    REFIT[R_LAYER_SCRATCH].fetch_add(1, Ordering::Relaxed);
                }
                true
            } else {
                false
            };
            let scratch_pos = match job.scratch {
                // On the dedicated RT build compute queue (or `LARP_RT_REFIT_LEASE` short-scratch
                // fallback), use layer-owned scratch because the title's transient scratch may be
                // reused by graphics work or sized only for an in-place refit.
                Some((at, _)) if !compute && !use_layer_scratch => Ok(at),
                _ => {
                    let (_, offset) = plan_scratch_wave(
                        &mut scratch_wave_cur,
                        &mut scratch_wave_idx,
                        &mut scratch_len,
                        need,
                        wave_scratch,
                    );
                    Err(offset)
                }
            };
            // (a range of a slab keeps its size; an update keeps the structure's)
            let size = lease.as_ref().map_or(plan.bytes, |l| l.len);
            sc.scratch_at.push((scratch_pos, need.max(1), size.max(1)));
            if let Some(sp) = &span {
                let sp_ptr = Arc::as_ptr(sp) as usize;
                if sp_ptr != last_span_ptr {
                    last_span_ptr = sp_ptr;
                    keep_span(l, &span);
                }
            }
            // (a prebuilt structure's range: not handed out again before this list has run,
            // should its memory be taken back first)
            if let Some(lease) = &lease {
                sc.held_leases.push(lease.clone());
            }
            let holds = instances.map(|t| t.2.clone());
            if let Some(h) = &holds {
                keep_holds(l, h);
            }
            let ranges = instances.map(|t| t.3.clone());
            if let Some(r) = &ranges
                && !r.is_empty()
                && l.first(Arc::as_ptr(r) as usize)
            {
                sc.held_tlas_ranges.push(r.clone());
            }
            // A bottom level's copy: in its own range again where its structure is built in
            // place (an update always is) and the range is large enough, else in a new one. A
            // top level built before keeps the range it was built with, so a structure built
            // in place whose copy moved is read through its old copy until the next top-level
            // build: positions of before, bounded by that copy's own counts.
            let range = if job.top {
                job.array.take().map(RangeOwner::new)
            } else {
                let (len, triangles) = sc
                    .copy_lens
                    .get(k)
                    .copied()
                    .unwrap_or_else(|| copy_len(&job.geometries));
                let range = if triangles == 0 {
                    None
                } else if !write_array {
                    if skip_pos_slim {
                        slim::positions_skipped(len);
                    } else {
                        crate::posfetch::skipped(len, triangles);
                    }
                    None
                } else if let Some(own) = existing_own_range {
                    in_place_pos += 1;
                    Some(own)
                } else {
                    sc.prealloc_ranges.get_mut(k).and_then(Option::take)
                };
                if let Some(r) = &range {
                    sc.writes.push((k, r.clone()));
                }
                range.map(RangeOwner::new)
            };
            // Its compacted size's qword (`#6364`: omitted for updates of already-compacted structures).
            let slot = if !sizes {
                None
            } else if let Some(pre_idx) = job.pre_post_slot
                && let Some(pb) = pre_posts.get(job.pre_post_buf as usize)
            {
                Some((Arc::clone(pb), pre_idx))
            } else {
                post_slot(post.as_ref(), true, &mut slots)
            };
            let at = slot.as_ref().map(|(pb, s)| (register_post_buf(&mut sc.post_bufs, pb), *s));
            if job.top {
                sc.tops.push((job.dest, resource.clone(), gpu, span.clone(), holds.clone()));
            }
            let raw_ptr = resource.as_raw();
            if raw_ptr != last_built_ptr {
                last_built_ptr = raw_ptr;
                if let Some(pos) = sc.built_ptrs.iter().position(|&p| p == raw_ptr) {
                    last_built_idx = pos as u32;
                } else {
                    last_built_idx = sc.built_resources.len() as u32;
                    l.keep(&resource);
                    sc.built_ptrs.push(raw_ptr);
                    sc.built_resources.push(resource.clone());
                }
            }
            // (an update keeps the full build's qword of the structure it updates, and its own
            // is its newest update's, [`Structure::compacted_size`])
            if existing_resized {
                C[C_UPDATE_RESIZED].fetch_add(1, Ordering::Relaxed);
            }
            let (compacted, updated) = if updating { (existing_compacted, slot) } else { (slot, None) };
            let decoded = sc.job_decoded.get(k).and_then(Clone::clone).or(existing_decoded);
            let admit_slim = do_rehydrate_staging
                || (compact_title_spills
                    && slim::compact_title_spill_eligible(
                        job.rehydrate,
                        job.top,
                        updating,
                        compactable,
                        flags,
                        lease.as_ref().is_some_and(|l| !l.cached.load(Ordering::Relaxed)),
                        size,
                    ));
            let slim_wait = if admit_slim {
                lease
                    .as_ref()
                    .zip(compacted.as_ref())
                    .map(|(l, s)| (Arc::clone(l), (Arc::clone(&s.0), s.1)))
            } else {
                None
            };
            let (ready_fence, abandoned) = if let Some((ref rf, ref ab)) = compute_handles {
                if !job.top {
                    // Dual-lane BLAS fences (`V3-6.2`): fresh streaming rehydrates build into
                    // brand-new leases that earlier TLASes cannot reference -> streaming lane;
                    // dynamic BLASes and in-place rehydrates -> frame lane (`id=1047` immune).
                    if job.rehydrate && !in_place_rehydrate {
                        pending_writes_stream_blas = true;
                    } else {
                        pending_writes_frame_blas = true;
                    }
                }
                pending_writes_pos |= if job.top { instances.is_some() } else { range.is_some() };
                (Some(Arc::clone(rf)), Arc::clone(ab))
            } else {
                (None, Arc::clone(batch_abandoned.as_ref().expect("inline batch flag")))
            };
            let block_range = job.block.as_ref().map_or(0, |b| b.range);
            let sparse_loc = job.block.as_mut().and_then(|b| b.sparse.take());
            let my_build_gen = NEXT_BUILD_GEN.fetch_add(1, Ordering::Relaxed);
            let (old_struct, keep_old) = put_with_keep(
                m,
                job.dest,
                Structure {
                    resource,
                    gpu,
                    size,
                    lease,
                    span,
                    block_range,
                    sparse_loc,
                    top: job.top,
                    updatable: structure_updatable(flags, !job.positions.is_empty()),
                    build_flags: flags & !0x20,
                    geom_sig: job.geom_sig,
                    holds,
                    range,
                    ranges,
                    compactable,
                    compacted,
                    updated,
                    decoded,
                    rehydrate_fp: job.rehydrate_fp.take().map(|b| *b),
                    ready_fence: ready_fence.clone(),
                    abandoned,
                    refit_lease: job.leased,
                    omm_arrays,
                    omms,
                    recorded: Recorded::on(l, ready_fence),
                    build_gen: my_build_gen,
                },
                |o, n| replaced_keep(o, n.top, &n.holds, &n.span, &n.omms),
            );
            if omm_enabled
                && job.rehydrate
                && !job.top
                && !has_chosen_omm
                && !missed_omm_vbs.is_empty()
                && job.omm_rehydrate_retry < MAX_OMM_REHYDRATE_RETRIES
                && let Some(hdr_box) = job.rehydrate_hdr.take()
            {
                omm_rehydrate_enroll(EnrolledRehydrate {
                    dest: job.dest,
                    hdr: hdr_box.0,
                    source: hdr_box.1,
                    build_gen: my_build_gen,
                    retries: job.omm_rehydrate_retry,
                    vbs: missed_omm_vbs,
                });
            }
            if let Some(keep) = keep_old {
                kept_overwritten.push(keep);
            }
            if let Some(old) = old_struct {
                sc.dropped_structures.push(old);
            }
            if let Some((lease_w, slot_w)) = slim_wait {
                sc.slim_waits.push((job.dest, lease_w, slot_w));
            }
            sc.descs.push((
                D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: plan.source,
                    ScratchAccelerationStructureData: 0,
                },
                k,
                at,
            ));
            if jobs_len > 1 {
                desc_res_idx.push(last_built_idx);
            }
            let kind_idx = match (job.rehydrate, job.top, updating) {
                (true, ..) => 0,
                (_, true, _) => 1,
                (_, _, true) => 2,
                _ => 3,
            };
            kind_counts[kind_idx] += 1;
            #[cfg(feature = "diagnostics")]
            if job.top {
                let described = Arc::new(std::mem::take(&mut job.described));
                with(&TOPS, |m| {
                    let builds = m.entry(job.dest).or_default();
                    builds.push_front(described);
                    builds.truncate(KEPT_BUILDS);
                });
            } else {
                let how = match (job.rehydrate, updating, job.flags & 0x20 != 0) {
                    (true, ..) => "rehydrated",
                    (_, true, _) => "updated",
                    (_, false, true) => "built (an update without a structure)",
                    _ => "built",
                };
                let geometries = job
                    .geometries
                    .iter()
                    .enumerate()
                    .map(|(g, d)| {
                        // SAFETY: triangle descriptions (`geometry` makes only those).
                        let t = unsafe { d.Anonymous.Triangles };
                        Geometry {
                            vertex_format: t.VertexFormat.0 as u32,
                            stride: t.VertexBuffer.StrideInBytes,
                            vertices: t.VertexCount,
                            index_format: t.IndexFormat.0 as u32,
                            indices: t.IndexCount,
                            transform: t.Transform3x4 != 0,
                            packed: job.decodes.iter().any(|x| x.0 == g)
                                || sc
                                    .job_decoded
                                    .get(k)
                                    .and_then(Option::as_ref)
                                    .is_some_and(|c| c.entries.as_slice().iter().any(|e| e.geom == g)),
                            quantised: job.positions.iter().any(|x| x.0 == g),
                            opaque: d.Flags.0 & 1 != 0,
                            source: job.sources[g],
                        }
                    })
                    .collect();
                with(&MADE, |m| m.insert(job.dest, Made { how: how.to_owned(), geometries }));
            }
        }
    }
    hold_vec(l, &mut sc.held_leases);
    hold_vec(l, &mut sc.held_tlas_ranges);
    if !kept_overwritten.is_empty() {
        l.hold(Box::new(kept_overwritten));
    }
    for (idx, &n) in [C_REHYDRATES, C_TOPS, C_UPDATES, C_BUILDS].into_iter().zip(&kind_counts) {
        if n != 0 {
            C[idx].fetch_add(n, Ordering::Relaxed);
        }
    }
    let world_builds_delta = kind_counts[0].saturating_add(kind_counts[3]);
    if world_builds_delta != 0 {
        WORLD_BUILDS.fetch_add(world_builds_delta, Ordering::Relaxed);
    }
    if in_place_pos != 0 {
        POS[X_IN_PLACE].fetch_add(in_place_pos, Ordering::Relaxed);
    }
    retire_structures(&mut sc.dropped_structures);
    if sc.descs.is_empty() {
        return passes;
    }
    // `LARP_RT_PARALLEL_BUILDS` (Atlas Loom C50A/C65A/C66/C67A + LarpCeption a521335) +
    // `LARP_RT_SUPER_BATCH` (`PEG-9`): evaluate eligibility before taking scratch so
    // consecutive independent BLAS calls on a `buildq::Pending` compute list share one
    // disjoint transient-pool scratch slab with ONE trailing UAV barrier per wave.
    let enhanced = enhanced_io;
    let bottoms = sc.descs.iter().any(|(_, k, _)| !jobs[*k].top);
    let tops_only = !sc.tops.is_empty() && !bottoms;
    let parallel = parallel_builds(jobs, &sc.descs, !sc.post_bufs.is_empty(), tops_only, bottoms);
    enum ScratchLease {
        Solo(RecycledUav),
        Shared(Arc<RecycledUav>),
    }
    // The layer's scratch, for a rehydrate call's builds (recycled across frames).
    SCRATCH_MOST.fetch_max(scratch_len, Ordering::Relaxed);
    let mut super_batch_ctx: Option<(&Arc<buildq::Pending>, u64, bool)> = None;
    let (scratch, base) = if scratch_len == 0 {
        (None, 0)
    } else if let Some(p) = compute_pending
        && parallel == Some(false)
        && scratch_wave_idx == 0
        && buildq::super_batch_enabled()
        && let Some((res, shared, slice)) = buildq::alloc_super_batch_scratch(p, scratch_len, |sz| {
            take_transient_uav(sz, "ray tracing scratch (super-batch)")
        })
    {
        super_batch_ctx = Some((p, slice.epoch, slice.wrapped));
        (Some((res, ScratchLease::Shared(shared))), slice.gpu_va())
    } else {
        let Some((res, solo)) = take_transient_uav(scratch_len, "ray tracing scratch") else {
            // The structures stay mapped but unbuilt this time: they are taken out.
            let mut m = map();
            for (_, k, _) in &sc.descs {
                m.as_mut().and_then(|m| gone(m, jobs[*k].dest));
            }
            return passes;
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { res.GetGPUVirtualAddress() };
        (Some((res, ScratchLease::Solo(solo))), gpu)
    };
    if !sc.slim_waits.is_empty() {
        slim::wait_batch(sc.slim_waits.drain(..));
    }
    if let Some(p) = compute_pending {
        buildq::note_writes(p, pending_writes_frame_blas, pending_writes_stream_blas, pending_writes_pos);
    } else if let Some(ab) = batch_abandoned {
        l.note_rt_builds(vec![ab]);
    }
    let mut sb_flushed = false;
    if let Some((p, sb_epoch, sb_wrapped)) = super_batch_ctx {
        let mut need_flush = sb_wrapped;
        for (i, ((desc, _, _), &(at, need, dest_size))) in sc.descs.iter().zip(&sc.scratch_at).enumerate() {
            let s_addr = match at {
                Ok(title) => title,
                Err(offset) => base.saturating_add(offset),
            };
            let d_addr = desc.DestAccelerationStructureData;
            let step = buildq::note_super_batch_build(
                p,
                (d_addr, d_addr.saturating_add(dest_size)),
                (s_addr, s_addr.saturating_add(need)),
                sb_epoch,
                sb_wrapped && i == 0,
            );
            if matches!(
                step,
                buildq::BatchStep::FlushDestAlias
                    | buildq::BatchStep::FlushScratchOverflow
                    | buildq::BatchStep::FlushBatchCap
            ) {
                need_flush = true;
            }
        }
        if need_flush {
            sb_flushed = crate::barriers::rt_settle(l);
        }
    }
    if parallel.is_some() {
        build_ranges_into(&sc.descs, &sc.scratch_at, base, ready.copies.gpu, &sc.writes, &mut sc.ranges);
    }
    let prep = parallel.map(|top| crate::barriers::rt_prepare(l, &sc.ranges, top));
    let overlap = matches!(prep, Some(crate::barriers::RtPrep::Overlap));
    let settled = if parallel.is_none() {
        crate::barriers::rt_settle(l)
    } else {
        sb_flushed || matches!(prep, Some(crate::barriers::RtPrep::Level | crate::barriers::RtPrep::Ranges))
    };
    // Before builds and position copies: on non-rehydrate graphics lists, earlier
    // compute shaders on this list may have written skinned vertices; on dedicated
    // compute RT lists (`compute`), every prior `_pool` writer either emitted its
    // post-write barrier or deferred it to `rtpar` (settled/range-checked above);
    // on rehydrate graphics lists, skip the `_pool` UAV barrier if `rt_prepare` or
    // `rt_settle` just emitted the global `COMPUTE_SHADING / UAV` barrier.
    let mut enh_before: Vec<RawBufferBarrier> = Vec::new();
    let mut need_uav_before = false;
    let mut need_pool_uav_before = false;
    if !overlap {
        if !all_rehydrate && !compute {
            const SYNC: D3D12_BARRIER_SYNC = D3D12_BARRIER_SYNC(
                D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                    | D3D12_BARRIER_SYNC_RAYTRACING.0
                    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0,
            );
            // SAFETY: an open list; orders compute + SER DispatchRays + earlier RT builds without stalling graphics.
            unsafe {
                rt_global_barrier(
                    l,
                    [SYNC, SYNC],
                    [
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                    ],
                );
            }
        } else if !sc.writes.is_empty() && !compute && !settled {
            need_pool_uav_before = true;
        }
    }
    let mut post_staging: Vec<Option<PostBuildStaging>> = Vec::new();
    let mut post_slot_counts: Vec<u32> = Vec::new();
    if !sc.post_bufs.is_empty() && sc.post_bufs.iter().any(|(p, _)| p.staged) {
        post_staging.resize_with(sc.post_bufs.len(), || None);
        post_slot_counts.resize(sc.post_bufs.len(), 0);
        for (_, _, slot) in &sc.descs {
            if let Some((pb_idx, s)) = *slot
                && let Some(cnt) = post_slot_counts.get_mut(pb_idx as usize)
            {
                *cnt = (*cnt).max(s.saturating_add(1));
            }
        }
        if let Some(h) = host()
            && let Some(zeros) = post_zero_upload(h)
        {
            for (idx, (p, _)) in sc.post_bufs.iter().enumerate() {
                let slots = post_slot_counts[idx];
                if !p.staged || slots == 0 {
                    continue;
                }
                let size = p.stage_bytes.max(8 * u64::from(slots));
                if let Some(buf) = buffer(size, D3D12_RESOURCE_STATE_COMMON, "host ray tracing: size queries (VRAM staging)") {
                    // SAFETY: live default-heap buffer.
                    let gpu = unsafe { buf.GetGPUVirtualAddress() };
                    l.keep(&buf);
                    l.keep(&zeros);
                    post_staging[idx] = Some(PostBuildStaging {
                        buffer: buf,
                        gpu,
                        zeros: zeros.clone(),
                        slots,
                    });
                }
            }
        }
    }
    if parallel.is_none() && !sc.post_bufs.is_empty() {
        let card_copied = mark_card_copied_post_bufs(sc.post_bufs.len(), jobs, &sc.descs, |d| {
            !crate::pieces::holds(d, 8) && !crate::regions::owned(d as usize, 8)
        });
        for (idx, (p, _)) in sc.post_bufs.iter().enumerate() {
            if !p.staged && card_copied[idx] && l.first((p.resource.as_raw() as usize) ^ 0x5057_0000) {
                enh_before.push(RawBufferBarrier::new(
                    &p.resource,
                    [
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING
                            | D3D12_BARRIER_SYNC_COPY
                            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                            | D3D12_BARRIER_SYNC_RAYTRACING,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_NO_ACCESS,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    ],
                ));
            }
        }
    }
    for st in post_staging.iter().flatten() {
        // SAFETY: open list; clears `[0, 8 * slots)` in 64 KiB chunks and prepares UAV state (`#4979`).
        enh_before.push(unsafe { post_zero_staging_prefix(&l.list, &st.buffer, &st.zeros, st.slots) });
    }
    if need_pool_uav_before {
        enh_before.push(RawBufferBarrier::new(
            &ready.copies._pool,
            [
                D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_RAYTRACING,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            ],
            [D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS],
        ));
    }
    if !enh_before.is_empty() {
        // SAFETY: `enh_before` holds initialized Enhanced buffer barriers on an open list.
        unsafe { rt_buffer_barriers(l, &enh_before) };
    }
    let _ = &mut need_uav_before;
    l.note_rt_write();
    if compute
        && let Some(dl) = defer_list
    {
        dl.note_rt_write();
    }
    static RT_BUILDS_PIPE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    l.used_pipeline(*RT_BUILDS_PIPE.get_or_init(|| crate::host::intern_pipe_name("[layer: host ray-tracing builds]")));
    let has_writes = !sc.writes.is_empty();
    // The copies of the positions, from what the builds read.
    if has_writes {
        let decoded_buf = decoded_res.as_ref().map(|(b, res)| (*b, res));
        write_copies(
            ready,
            l,
            &jobs,
            &mut sc.writes,
            &mut sc.tri_specs,
            tf_base,
            held_copies,
            decoded_buf,
            sc.job_decoded.as_slice(),
            tf_res.as_ref(),
        );
        passes = true;
        if barrier_after_copies() {
            // SAFETY: open list; discrete NVIDIA under Wine requires position copies
            // to finish before BuildRaytracingAccelerationStructure (`#6204`).
            unsafe {
                rt_global_barrier(
                    l,
                    [
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                            | D3D12_BARRIER_SYNC_COMPUTE_SHADING
                            | D3D12_BARRIER_SYNC_RAYTRACING,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    ],
                );
            }
        }
    }
    // Gate per-build zone splitting behind `cardzones::on()` (single relaxed byte load when off)
    // so Release runs without `LARP_CARD_TIMES` / Tracy / PIX markers pay zero extra cost.
    let card_zones_on = crate::cardzones::on();
    let mut last_zone: Option<&'static str> = None;
    // SAFETY: an open list; the structures, scratch and inputs live while the list holds
    // them; the geometry descriptions live through the calls.
    unsafe {
        let multi_desc = sc.descs.len() > 1;
        let has_title_scratch = sc.scratch_at.iter().any(|(a, _, _)| a.is_ok());
        let mut active_has_top = false;
        let mut active_has_bottom = false;
        static FORCE_ALL_BARRIERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let force_all = *FORCE_ALL_BARRIERS.get_or_init(|| {
            std::env::var_os("LARP_RT_BUILD_BARRIERS").is_some_and(|v| v == "1")
        });
        static SCOPED_UAV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let scoped = *SCOPED_UAV.get_or_init(|| {
            !std::env::var("LARP_RT_SCOPED_UAV").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            })
        });
        let mut built_any = false;
        let mut since_barrier: u32 = 0;
        let max_batch = rt_max_concurrent_builds();
        let tlas_guard = rt_tlas_guard();
        let built_resources = &sc.built_resources;
        let mut pending_dest_entries: Vec<(u64, u64, bool, u32)> = if multi_desc {
            Vec::with_capacity(sc.descs.len())
        } else {
            Vec::new()
        };
        let mut target_res: Vec<u32> = Vec::new();
        for (desc_i, ((desc, _, slot), &(at, need, dest_size))) in
            sc.descs.iter_mut().zip(&sc.scratch_at).enumerate()
        {
            let s_addr = match at {
                Ok(title) => title,
                Err(offset) => base + offset,
            };
            if multi_desc {
                let d_addr = desc.DestAccelerationStructureData;
                let d_end = d_addr.saturating_add(dest_size);
                let cur_res_idx = desc_res_idx[desc_i];
                let is_top = desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
                let force_all_now = force_all && built_any;
                let hazard = batch_overlap_kind_bt(
                    &mut sc.active_scratch,
                    &mut sc.active_dest,
                    &mut active_has_top,
                    &mut active_has_bottom,
                    (s_addr, need),
                    (d_addr, dest_size),
                    is_top,
                    force_all_now,
                );
                if hazard.top && refit_lease_on {
                    REFIT[R_TOP_BARRIERS].fetch_add(1, Ordering::Relaxed);
                }
                let need_dest = hazard.dest || hazard.top || hazard.bottom || force_all_now;
                let need_scratch = hazard.scratch || force_all_now;
                let batch_limit_hit =
                    max_batch > 0 && built_any && since_barrier >= max_batch && !need_dest && !need_scratch;
                let mut did_scoped_dest_barrier = false;
                let mut did_global_dest_barrier = false;
                if batch_limit_hit {
                    const RT_BUILD: D3D12_BARRIER_SYNC =
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
                    const RT_W: D3D12_BARRIER_ACCESS =
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
                    const RT_RW: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
                    );
                    const UAV: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
                    rt_global_barrier(l, [RT_BUILD, RT_BUILD], [RT_W | UAV, RT_RW | UAV]);
                    C_BUILD_BATCH_BARRIERS.fetch_add(1, Ordering::Relaxed);
                    did_global_dest_barrier = true;
                    since_barrier = 0;
                } else if need_dest || need_scratch {
                    since_barrier = 0;
                    if need_dest && scoped && !built_resources.is_empty() {
                        target_res.clear();
                        for &(pe_s, pe_e, pe_top, pe_res) in &pending_dest_entries {
                            let hit = force_all_now
                                || (hazard.top && !pe_top)
                                || (hazard.bottom && pe_top)
                                || (hazard.dest && pe_s < d_end && d_addr < pe_e);
                            if hit && !target_res.contains(&pe_res) {
                                target_res.push(pe_res);
                            }
                        }
                    }
                    const RT_BUILD: D3D12_BARRIER_SYNC =
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
                    const RT_W: D3D12_BARRIER_ACCESS =
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
                    const RT_RW: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
                        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
                    );
                    const UAV: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
                    if need_dest {
                        if scoped
                            && !target_res.is_empty()
                            && (!need_scratch || (scratch.is_some() && !has_title_scratch))
                        {
                            let total = target_res.len() + usize::from(need_scratch);
                            if total <= 8 {
                                let mut stack = [std::mem::MaybeUninit::<RawBufferBarrier>::uninit(); 8];
                                let mut n = 0usize;
                                for &res_idx in &target_res {
                                    stack[n].write(RawBufferBarrier::new(
                                        &built_resources[res_idx as usize],
                                        [RT_BUILD, RT_BUILD],
                                        [RT_W, RT_RW],
                                    ));
                                    n += 1;
                                }
                                if need_scratch
                                    && let Some((scratch_res, _)) = &scratch
                                {
                                    stack[n].write(RawBufferBarrier::new(
                                        scratch_res,
                                        [RT_BUILD, RT_BUILD],
                                        [UAV, UAV],
                                    ));
                                    n += 1;
                                }
                                let slice =
                                    std::slice::from_raw_parts(stack.as_ptr().cast::<RawBufferBarrier>(), n);
                                rt_buffer_barriers(l, slice);
                            } else {
                                let mut buf_barriers: Vec<RawBufferBarrier> = Vec::with_capacity(total);
                                for &res_idx in &target_res {
                                    buf_barriers.push(RawBufferBarrier::new(
                                        &built_resources[res_idx as usize],
                                        [RT_BUILD, RT_BUILD],
                                        [RT_W, RT_RW],
                                    ));
                                }
                                if need_scratch
                                    && let Some((scratch_res, _)) = &scratch
                                {
                                    buf_barriers
                                        .push(RawBufferBarrier::new(scratch_res, [RT_BUILD, RT_BUILD], [UAV, UAV]));
                                }
                                rt_buffer_barriers(l, &buf_barriers);
                            }
                            did_scoped_dest_barrier = true;
                        } else {
                            let acc_before = if need_scratch { RT_W | UAV } else { RT_W };
                            let acc_after = if need_scratch { RT_RW | UAV } else { RT_RW };
                            rt_global_barrier(l, [RT_BUILD, RT_BUILD], [acc_before, acc_after]);
                            did_global_dest_barrier = true;
                        }
                    } else if let Some((scratch_res, _)) = &scratch
                        && !has_title_scratch
                    {
                        rt_buffer_barriers(
                            l,
                            &[RawBufferBarrier::new(scratch_res, [RT_BUILD, RT_BUILD], [UAV, UAV])],
                        );
                    } else {
                        rt_global_barrier(l, [RT_BUILD, RT_BUILD], [UAV, UAV]);
                    }
                    let _ = enhanced;
                }
                if did_global_dest_barrier {
                    pending_dest_entries.clear();
                } else if did_scoped_dest_barrier {
                    pending_dest_entries.retain(|e| !target_res.contains(&e.3));
                    if !pending_dest_entries.is_empty() {
                        // Re-seed `sc.active_dest` and top/bottom flags for surviving un-barriered
                        // resources so subsequent builds overlapping them still emit a barrier.
                        for &(pe_s, pe_e, pe_top, _) in &pending_dest_entries {
                            sc.active_dest.insert(pe_s, pe_e.saturating_sub(pe_s));
                            if pe_top {
                                active_has_top = true;
                            } else {
                                active_has_bottom = true;
                            }
                        }
                    }
                }
                pending_dest_entries.push((d_addr, d_end, is_top, cur_res_idx));
                built_any = true;
            }
            if tlas_guard
                && desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
                && (active_has_bottom || has_writes)
            {
                const RT_BUILD: D3D12_BARRIER_SYNC =
                    D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
                const RT_W: D3D12_BARRIER_ACCESS =
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE;
                const RT_RW: D3D12_BARRIER_ACCESS = D3D12_BARRIER_ACCESS(
                    D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0
                        | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0,
                );
                rt_global_barrier(
                    l,
                    [RT_BUILD | D3D12_BARRIER_SYNC_COMPUTE_SHADING, RT_BUILD],
                    [RT_W | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, RT_RW],
                );
                TLAS_GUARD_BARRIERS.fetch_add(1, Ordering::Relaxed);
                since_barrier = 0;
            }
            if card_zones_on {
                let is_top = desc.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
                let is_update = (desc.Inputs.Flags.0
                    & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0)
                    != 0;
                let zone = rt_build_zone_name(is_top, is_update);
                if last_zone != Some(zone) {
                    crate::cardzones::own(l, zone);
                    last_zone = Some(zone);
                }
            }
            desc.ScratchAccelerationStructureData = s_addr;
            let info = slot.and_then(|(pb_idx, s)| {
                let (p, p_gpu) = &sc.post_bufs[pb_idx as usize];
                let dest_buf = if p.staged {
                    post_staging.get(pb_idx as usize).and_then(Option::as_ref)?.gpu
                } else {
                    *p_gpu
                };
                Some(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                    DestBuffer: dest_buf + 8 * u64::from(s),
                    InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                })
            });
            l4.BuildRaytracingAccelerationStructure(desc, info.as_ref().map(std::slice::from_ref));
            since_barrier = since_barrier.saturating_add(1);
            crate::hitch::add_rt_built(1);
        }
        // Post-build ordering:
        // - `LARP_RT_PARALLEL_BUILDS`: defer post-build barrier on `l` so back-to-back
        //   same-level calls overlap on the GPU (settled before any other command).
        // - `LARP_RT_ENHANCED_BARRIERS`: scoped enhanced global barrier (`post_build_syncs`,
        //   including `SYNC_ALL_SHADING` on direct lists per LarpCeption `a521335`).
        // - Legacy fallback: targeted per-resource UAV barriers.
        if let Some(top) = parallel {
            let mut syncs = post_build_syncs(post_build_sync(), is_compute_list).map(|s| s.0 as u32);
            if !has_writes {
                syncs[0] &= !D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32;
                syncs[1] &= !D3D12_BARRIER_SYNC_COPY.0 as u32;
            }
            // `parallel_builds` guarantees zero card-copied post-build destinations;
            // VRAM `post_staging` copies below emit their own scoped buffer barrier.
            crate::barriers::rt_defer(l, &sc.ranges, top, syncs, has_writes, false);
        } else {
            let shading = rt_shading_sync(is_compute_list, post_build_sync());
            let as_after = shading
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE;
            let total_barriers = built_resources.len() + usize::from(has_writes) + sc.post_bufs.len();
            let emit_barriers = |push: &mut dyn FnMut(RawBufferBarrier)| {
                for res in built_resources {
                    push(RawBufferBarrier::new(
                        res,
                        [D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, as_after],
                        [
                            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                                | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                        ],
                    ));
                }
                if has_writes {
                    push(RawBufferBarrier::new(
                        &ready.copies._pool,
                        [D3D12_BARRIER_SYNC_COMPUTE_SHADING, shading | D3D12_BARRIER_SYNC_COPY],
                        [
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        ],
                    ));
                }
                for (idx, (p, _)) in sc.post_bufs.iter().enumerate() {
                    if p.staged {
                        continue;
                    }
                    push(RawBufferBarrier::new(
                        &p.resource,
                        [
                            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                            D3D12_BARRIER_SYNC_COPY | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        ],
                        [
                            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                            D3D12_BARRIER_ACCESS_COPY_SOURCE
                                | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        ],
                    ));
                    let _ = idx;
                }
            };
            if total_barriers <= 8 {
                let mut stack_barriers = [std::mem::MaybeUninit::<RawBufferBarrier>::uninit(); 8];
                let mut len = 0usize;
                emit_barriers(&mut |b| {
                    stack_barriers[len].write(b);
                    len += 1;
                });
                let slice = std::slice::from_raw_parts(stack_barriers.as_ptr().cast::<RawBufferBarrier>(), len);
                rt_buffer_barriers(l, slice);
            } else {
                let mut buf_barriers: Vec<RawBufferBarrier> = Vec::with_capacity(total_barriers);
                emit_barriers(&mut |b| buf_barriers.push(b));
                rt_buffer_barriers(l, &buf_barriers);
            }
        }
        // Finish VRAM-staged post-build queries (`#4979`): transition each staging UAV to
        // COPY_SOURCE and copy the published prefix to the mapped READBACK buffer.
        // No `rt_settle` is needed here: `to_src` orders each staging buffer's own
        // `BUILD_RTAS -> COPY` transition without prematurely flushing held AS builds.
        if post_staging.iter().any(Option::is_some) {
            let mut to_src: Vec<RawBufferBarrier> = Vec::new();
            for st in post_staging.iter().flatten() {
                to_src.push(RawBufferBarrier::new(
                    &st.buffer,
                    [D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE, D3D12_BARRIER_SYNC_COPY],
                    [D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_COPY_SOURCE],
                ));
            }
            rt_buffer_barriers(l, &to_src);
            for (idx, st) in post_staging.iter().enumerate() {
                if let Some(st) = st {
                    l.list.CopyBufferRegion(
                        &sc.post_bufs[idx].0.resource,
                        0,
                        &st.buffer,
                        0,
                        8 * u64::from(st.slots),
                    );
                }
            }
        }
    }
    for (dest, resource, gpu, span, holds) in &sc.tops {
        shown_built(l, defer_list, compute_pending, *dest, resource, *gpu, span, holds);
    }
    give_sizes(l, &sc.post_bufs, &post_staging, jobs, &sc.descs, parallel.is_some());
    if let Some((scratch_res, recycle)) = scratch {
        match recycle {
            ScratchLease::Solo(r) => {
                l.keep(&scratch_res);
                l.hold(Box::new(r));
            }
            ScratchLease::Shared(r) => {
                if l.first((Arc::as_ptr(&r) as usize) ^ 0x5342_0000) {
                    l.keep(&scratch_res);
                    l.hold(Box::new(r));
                }
            }
        }
    }
    drop(omm_pins);
    passes
}

#[inline]
fn rt_build_zone_name(is_top: bool, is_update: bool) -> &'static str {
    if is_update {
        "layer: ray-tracing structure updates"
    } else if is_top {
        "layer: ray-tracing top-level builds"
    } else {
        "layer: ray-tracing bottom-level builds"
    }
}

/// D3D12's (and the title's build descriptions') `ALLOW_COMPACTION` build flag.
const ALLOW_COMPACTION: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;

/// A [`PostBuild`] of `qwords` qwords, zeroed (recycled from [`POST_BUILD_POOL`]
/// when available); `None` (counted: no buffer) when it cannot be made, and then
/// the call's structures have no compacted size.
fn post_build(qwords: u64, pending: Option<Arc<buildq::Pending>>) -> Option<Arc<PostBuild>> {
    let bytes = qwords.saturating_mul(8);
    let need = bytes.max(256).next_multiple_of(256);
    if stage_post_build_in_vram() {
        let host = host()?;
        let resource = host
            .read_back_buffer(crate::hostmem::Pool::RayTracing, need)
            .or_else(|| {
                C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
                None
            })?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: persistently map the READBACK buffer for its lifetime (`cap == 0` keeps it out of `POST_BUILD_POOL`).
        if unsafe { resource.Map(0, None, Some(&mut ptr)) }.is_err() {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let data = ptr.cast::<u8>();
        crate::host::name(&resource, || "host ray tracing: compacted sizes (readback)".into());
        // SAFETY: mapped buffer holds at least `need >= bytes` bytes.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
        let done = AtomicBool::new(pending.is_none());
        return Some(Arc::new(PostBuild {
            resource,
            data,
            cap: 0,
            stage_bytes: need,
            staged: true,
            pending,
            done,
        }));
    }
    let recycled = {
        let mut pool = POST_BUILD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let best = pool
            .items
            .iter()
            .enumerate()
            .filter(|(_, (cap, _, _))| post_build_cap_fits(*cap, need))
            .min_by_key(|(_, (cap, _, _))| *cap)
            .map(|(idx, _)| idx);
        best.map(|idx| {
            let (cap, res, data) = pool.items.swap_remove(idx);
            pool.total_bytes = pool.total_bytes.saturating_sub(cap);
            (cap, res, data)
        })
    };
    let (cap, resource, data) = if let Some(hit) = recycled {
        hit
    } else {
        let cap = post_build_alloc_cap(need);
        let (resource, data) = host()?
            .shared_scratch(crate::hostmem::Pool::RayTracing, cap)
            .or_else(|| {
                C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
                None
            })?;
        crate::host::name(&resource, || "host ray tracing: compacted sizes".into());
        (cap, resource, data)
    };
    // SAFETY: the mapping of a buffer of at least `cap >= qwords * 8` bytes.
    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    let done = AtomicBool::new(pending.is_none());
    Some(Arc::new(PostBuild { resource, data, cap, stage_bytes: cap, staged: false, pending, done }))
}

/// After the builds of [`record_jobs`] on `l` (their post-build information
/// written into `post`, in unordered access), each title ask for a compacted size of a
/// structure built here is answered: the qword copied from `post` into the host copy of the
/// title's destination, declared written, so that the layer puts it back into title memory
/// after the submission, where the title reads it (`gbuf_readback_size_qword_then_alloc_q`,
/// two BVH frames later). As a title copy into that memory is (`list.rs` `copy_owned`): a
/// buffer object there leaves its class first; a destination whose copy is the GPU's own
/// memory, or that has no copy, is not answered (counted).
fn give_sizes(
    l: &HostList,
    post_bufs: &[(Arc<PostBuild>, u64)],
    post_staging: &[Option<PostBuildStaging>],
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<(u32, u32)>)],
    held: bool,
) {
    for (post, _) in post_bufs {
        l.keep(&post.resource);
        // Hold `Arc<PostBuild>` on `l` unconditionally so `PostBuild::drop` only
        // recycles its buffer into `POST_BUILD_POOL` after GPU execution completes.
        l.hold_if_first(Arc::as_ptr(post) as usize, || Box::new(post.clone()));
    }
    let mut pending_copies: Vec<(u32, u32, u64, Arc<crate::shadow::Shadow>)> = Vec::new();
    for (_, k, slot) in descs {
        let job = &jobs[*k];
        if job.posts.is_empty() {
            continue;
        }
        let Some((pb_idx, slot)) = *slot else {
            // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be
            // made.
            let why = if job.flags & ALLOW_COMPACTION == 0 { C_POST_UNFLAGGED } else { C_POST_NO_BUFFER };
            C[why].fetch_add(job.posts.len() as u64, Ordering::Relaxed);
            continue;
        };
        let post = &post_bufs[pb_idx as usize].0;
        for &dest in &job.posts {
            // At a piece's address (`crate::pieces`): not memory; refused.
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            // The destination is a slot of the title's staging buffer, memory the GPU owns
            // (the write-combined heap): the size is stored there when the list has run, and
            // the slot remembers its answer for the title's own copy of it into the entry's
            // readback buffer ([`size_copied`]), which is what its CPU reads.
            if crate::regions::owned(dest as usize, 8) {
                let from = post.data as usize + 8 * slot as usize;
                l.defer_write(dest as *mut u8, crate::queue::Written::Mapped(from), 8);
                if job.pre_post_slot != Some(slot) {
                    SLOTS.insert(dest, post.clone(), from);
                }
                continue;
            }
            let Some(copy) = crate::shadow::find(dest, 8).filter(|c| c.left(dest) >= 8 && !c.owned() && !c.uploaded())
            else {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            pending_copies.push((pb_idx, slot, dest, copy));
        }
    }
    let mut seen_copies: Vec<*mut core::ffi::c_void> = Vec::new();
    if !pending_copies.is_empty() {
        if held {
            crate::barriers::rt_settle(l);
        }
        let mut transitioned = vec![false; post_bufs.len()];
        let mut to_copy_src: Vec<RawBufferBarrier> = Vec::new();
        for &(pb_idx, ..) in &pending_copies {
            let idx = pb_idx as usize;
            let is_staged = post_bufs[idx].0.staged;
            if !is_staged && !transitioned[idx] {
                transitioned[idx] = true;
                to_copy_src.push(RawBufferBarrier::new(
                    &post_bufs[idx].0.resource,
                    [
                        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                        D3D12_BARRIER_SYNC_COPY,
                    ],
                    [
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ],
                ));
            }
        }
        if !to_copy_src.is_empty() {
            // SAFETY: an open list; post-build writes are ordered before COPY_SOURCE.
            unsafe { rt_buffer_barriers(l, &to_copy_src) };
        }
        for (pb_idx, slot, dest, copy) in pending_copies {
            let idx = pb_idx as usize;
            let post = &post_bufs[idx].0;
            let src = if post.staged {
                let Some(st) = post_staging.get(idx).and_then(Option::as_ref) else {
                    C[C_POST_NO_BUFFER].fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                &st.buffer
            } else {
                &post.resource
            };
            copy.refresh(l, dest, 8, Ask::sized(Who::RtRange, 8));
            copy.gpu_writes(l, dest, 8);
            // SAFETY: an open list; both buffers live while the list holds them (`refresh` + `keep`).
            unsafe { l.list.CopyBufferRegion(&copy.buffer, copy.offset(dest), src, 8 * u64::from(slot), 8) };
            let raw = copy.buffer.as_raw();
            if !seen_copies.contains(&raw) {
                seen_copies.push(raw);
            }
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
        }
    }
    if !seen_copies.is_empty() {
        // SAFETY: an open list and live shadow buffers kept by `refresh`.
        unsafe {
            let buf_barriers: Vec<RawBufferBarrier> = seen_copies
                .iter()
                .map(|&raw| {
                    RawBufferBarrier::from_raw(
                        raw,
                        [
                            D3D12_BARRIER_SYNC_COPY,
                            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_COPY,
                        ],
                        [
                            D3D12_BARRIER_ACCESS_COPY_DEST,
                            D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                                | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                        ],
                    )
                })
                .collect();
            rt_buffer_barriers(l, &buf_barriers);
        }
    }
}

/// Records `count` Enhanced `RawBufferBarrier`s using a stack buffer for `count <= 8`.
#[inline]
fn emit_buffer_barriers(l: &HostList, count: usize, mut make: impl FnMut(usize) -> RawBufferBarrier) {
    const STACK: usize = 8;
    if count <= STACK {
        let mut buf: [std::mem::MaybeUninit<RawBufferBarrier>; STACK] =
            [const { std::mem::MaybeUninit::uninit() }; STACK];
        for (i, slot) in buf[..count].iter_mut().enumerate() {
            slot.write(make(i));
        }
        // SAFETY: `buf[..count]` was just initialized and lives through `Barrier`.
        unsafe {
            let slice = std::slice::from_raw_parts(buf.as_ptr().cast::<RawBufferBarrier>(), count);
            rt_buffer_barriers(l, slice);
        }
    } else {
        let barriers: Vec<RawBufferBarrier> = (0..count).map(make).collect();
        // SAFETY: open list and initialized barriers.
        unsafe { rt_buffer_barriers(l, &barriers) };
    }
}

/// `LARP_RT_ENHANCED_BARRIERS` (on by default, `=0` disables; Atlas Loom C44):
/// uses scoped enhanced global barriers around host RT builds and copies so
/// graphics/render-target/depth-stencil work is not drained.
#[inline(always)]
fn enhanced_barriers() -> bool {
    static CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
    let v = CACHE.load(Ordering::Relaxed);
    if v != u8::MAX {
        return v != 0;
    }
    enhanced_barriers_init(&CACHE)
}

#[cold]
#[inline(never)]
fn enhanced_barriers_init(cache: &std::sync::atomic::AtomicU8) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_ENHANCED_BARRIERS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "ray tracing: scoped enhanced build/copy barriers (LARP_RT_ENHANCED_BARRIERS, Atlas Loom C44)"
        );
        on
    });
    cache.store(u8::from(on), Ordering::Release);
    on
}

/// `LARP_RT_POST_BUILD_SYNC` (on by default, `=0` disables; LarpCeption `a521335`):
/// orders position-copy compute writes before the post-build barrier and includes
/// `SYNC_ALL_SHADING` after it on Direct lists (never on Compute lists).
fn post_build_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_RT_POST_BUILD_SYNC").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Shading sync mask covering RTAS / positions-pool readers on the current list type.
///
/// On direct lists with full shading enabled, `D3D12_BARRIER_SYNC_ALL_SHADING` already
/// covers vertex, pixel, compute, and raytracing (`DispatchRays`). On compute command
/// lists (where `ALL_SHADING` is invalid) or when `LARP_RT_POST_BUILD_SYNC=0`, include
/// `D3D12_BARRIER_SYNC_RAYTRACING` alongside `D3D12_BARRIER_SYNC_COMPUTE_SHADING` so
/// DXR 1.2 SER `DispatchRays` never races with same-list RTAS builds/copies or pool writes.
#[inline]
const fn rt_shading_sync(compute_list: bool, full_shading: bool) -> D3D12_BARRIER_SYNC {
    if compute_list || !full_shading {
        D3D12_BARRIER_SYNC(D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 | D3D12_BARRIER_SYNC_RAYTRACING.0)
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
    }
}

/// Returns `[SyncBefore, SyncAfter]` for the post-build enhanced global barrier.
fn post_build_syncs(fixed: bool, compute_list: bool) -> [D3D12_BARRIER_SYNC; 2] {
    let build = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
    let after = D3D12_BARRIER_SYNC_COMPUTE_SHADING
        | D3D12_BARRIER_SYNC_RAYTRACING
        | build
        | D3D12_BARRIER_SYNC_COPY;
    if !fixed {
        return [build, after];
    }
    let shading = rt_shading_sync(compute_list, true);
    [build | D3D12_BARRIER_SYNC_COMPUTE_SHADING, after | shading]
}

/// Layout-identical to `D3D12_BUFFER_BARRIER`, borrowing raw COM pointers without AddRef/Release.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RawBufferBarrier {
    sync: [D3D12_BARRIER_SYNC; 2],
    access: [D3D12_BARRIER_ACCESS; 2],
    resource: *mut std::ffi::c_void,
    offset: u64,
    size: u64,
}

const _: () = assert!(size_of::<RawBufferBarrier>() == size_of::<D3D12_BUFFER_BARRIER>());

impl RawBufferBarrier {
    pub(super) const ZERO: Self = Self {
        sync: [D3D12_BARRIER_SYNC(0), D3D12_BARRIER_SYNC(0)],
        access: [D3D12_BARRIER_ACCESS(0), D3D12_BARRIER_ACCESS(0)],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    };

    #[inline]
    pub(super) fn new(
        resource: &ID3D12Resource,
        sync: [D3D12_BARRIER_SYNC; 2],
        access: [D3D12_BARRIER_ACCESS; 2],
    ) -> Self {
        Self::from_raw(resource.as_raw(), sync, access)
    }

    #[inline]
    pub(super) fn from_raw(
        resource: *mut std::ffi::c_void,
        sync: [D3D12_BARRIER_SYNC; 2],
        access: [D3D12_BARRIER_ACCESS; 2],
    ) -> Self {
        Self { sync, access, resource, offset: 0, size: u64::MAX }
    }
}

/// Emits one resource-scoped `D3D12_BARRIER_TYPE_BUFFER` group on `l`.
///
/// # Safety
/// `l` must be open and every referenced buffer must live until list retire.
pub(super) unsafe fn rt_buffer_barriers(l: &HostList, barriers: &[RawBufferBarrier]) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: barriers.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
        },
    };
    // SAFETY: an open list; `RawBufferBarrier` is layout-identical to `D3D12_BUFFER_BARRIER`.
    unsafe { l.list7.Barrier(&[group]) };
    if barriers.iter().any(|b| crate::barriers::is_writable_barrier_access(b.access[1].0 as u32)) {
        crate::barriers::note_cbv_write_barrier();
    }
}

/// Emits one global enhanced barrier on `l`.
///
/// # Safety
/// `l` must be open.
unsafe fn rt_global_barrier(
    l: &HostList,
    sync: [D3D12_BARRIER_SYNC; 2],
    access: [D3D12_BARRIER_ACCESS; 2],
) {
    let global = D3D12_GLOBAL_BARRIER {
        SyncBefore: sync[0],
        SyncAfter: sync[1],
        AccessBefore: access[0],
        AccessAfter: access[1],
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
    };
    // SAFETY: an open list; `global` outlives the call.
    unsafe { l.list7.Barrier(&[group]) };
    if crate::barriers::is_writable_barrier_access(access[1].0 as u32) {
        crate::barriers::note_cbv_write_barrier();
    }
}

/// Returns `Some(is_top)` if `record_jobs` can hold its post-build barrier via `barriers::rtpar`.
fn parallel_builds(
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<(u32, u32)>)],
    post: bool,
    tops_only: bool,
    bottoms: bool,
) -> Option<bool> {
    if !crate::barriers::rt_parallel() || !enhanced_barriers() || tops_only == bottoms {
        return None;
    }
    let copied_on_card = post
        && descs.iter().any(|(_, k, slot)| {
            slot.is_some()
                && jobs[*k]
                    .posts
                    .iter()
                    .any(|&d| !crate::pieces::holds(d, 8) && !crate::regions::owned(d as usize, 8))
        });
    (!copied_on_card).then_some(tops_only)
}

/// Holds a vector's items on `l`, avoiding a `Box<Vec<T>>` + heap allocation (and preserving
/// TLS `Vec` capacity) for the common 1-element batch.
#[inline]
fn hold_vec<T: Send + 'static>(l: &HostList, v: &mut Vec<T>) {
    match v.len() {
        0 => {}
        1 => l.hold(Box::new(v.pop().expect("len == 1"))),
        _ => l.hold(Box::new(std::mem::take(v))),
    }
}

/// Marks which `post_bufs` indices have at least one card-copied compacted-size
/// destination (not a piece and not `regions::owned`), so `record_jobs` only
/// transitions `COMMON -> UNORDERED_ACCESS` on post-build buffers `give_sizes`
/// will actually transition to `COPY_SOURCE`.
fn mark_card_copied_post_bufs(
    post_buf_count: usize,
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<(u32, u32)>)],
    is_card_copied: impl Fn(u64) -> bool,
) -> Vec<bool> {
    let mut needed = vec![false; post_buf_count];
    for (_, k, slot) in descs {
        let Some((pb_idx, _)) = *slot else { continue };
        let idx = pb_idx as usize;
        if idx >= needed.len() || needed[idx] {
            continue;
        }
        if jobs[*k].posts.iter().any(|&d| is_card_copied(d)) {
            needed[idx] = true;
        }
    }
    needed
}

/// GPU VA intervals `[start, end)` written by a batch's builds (scratch + destination)
/// and position-pool copies (`_pool`), so `barriers::rt_prepare` detects overlaps on all
/// written GPU memory.
fn build_ranges_into(
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<(u32, u32)>)],
    scratch_at: &[(Result<u64, u64>, u64, u64)],
    base: u64,
    pool_gpu: u64,
    writes: &[(usize, Arc<Range>)],
    ranges: &mut Vec<(u64, u64)>,
) {
    ranges.clear();
    ranges.reserve(descs.len() * 2 + writes.len());
    for ((desc, ..), &(at, scratch, size)) in descs.iter().zip(scratch_at) {
        let s = match at {
            Ok(title) => title,
            Err(offset) => base + offset,
        };
        ranges.push((s, s.saturating_add(scratch)));
        let d = desc.DestAccelerationStructureData;
        ranges.push((d, d.saturating_add(size)));
    }
    for (_, r) in writes {
        let s = pool_gpu.saturating_add(r.at);
        ranges.push((s, s.saturating_add(r.len)));
    }
}

/// Whether a built structure is eligible to act as a future `PERFORM_UPDATE` source:
/// requires `ALLOW_UPDATE` (`0x1`) and no sanitized quantized positions (`W12A-2`,
/// `18-larpcity-neo 46b4dc1+9400f26`, `#170`, GPL-3.0-or-later).
#[inline]
const fn structure_updatable(flags: u32, has_quantized_positions: bool) -> bool {
    flags & 0x1 != 0 && !has_quantized_positions
}

/// Can the job take a cached update source before the batch records? A preceding build at
/// this destination supersedes the snapshot. The GPU address must equal the title destination:
/// a slab lease can map that same title address to different host storage (`#6887`).
fn standing(job: &Job, earlier: &[Job], source: BuildSource) -> bool {
    !job.forbids_update()
        && source.can_update(job.top, job.flags, job.geom_sig, job.dest)
        && !earlier.iter().any(|j| j.dest == job.dest)
}

/// Whether a build writes its compacted size into the call's `PostBuild` buffer (`02-larpcity #6364`):
/// skip updates of already-compacted structures (`standing == Some(false)`) unless the title asked.
#[inline]
fn takes_size(flags: u32, standing_compactable: Option<bool>, asked: bool) -> bool {
    flags & ALLOW_COMPACTION != 0 && (standing_compactable.unwrap_or(true) || asked)
}

/// Key for in-batch decode deduplication (`09-darner 698373f4`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum DecodeKey {
    Indices((u64, u64), u32, u32, u32),
    Positions((u64, u64), u32, u32),
}

/// Plans offsets for a batch of decode inputs into caller-provided TLS scratch containers,
/// deduplicating identical immutable inputs within the same `record_jobs` call (`09-darner 698373f4`)
/// and skipping 0-triangle decodes (`#6887`).
fn decode_plan_into(
    keys: impl Iterator<Item = DecodeKey>,
    seen: &mut crate::host::FastMap<DecodeKey, u64>,
    plan: &mut Vec<(u64, bool)>,
) -> u64 {
    seen.clear();
    plan.clear();
    let mut bytes = 0u64;
    for key in keys {
        if matches!(key, DecodeKey::Indices(_, 0, _, _)) {
            plan.push((0, false));
            continue;
        }
        let size = match key {
            DecodeKey::Indices(_, n, _, _) => decoded_indices(n),
            DecodeKey::Positions(_, n, _) => (u64::from(n) * 12).next_multiple_of(256),
        };
        let mut first = false;
        let offset = *seen.entry(key).or_insert_with(|| {
            first = true;
            let at = bytes;
            bytes += size;
            at
        });
        plan.push((offset, first));
    }
    bytes
}

#[cfg(test)]
fn decode_plan(keys: impl Iterator<Item = DecodeKey>) -> (u64, Vec<(u64, bool)>) {
    let mut seen: crate::host::FastMap<DecodeKey, u64> = crate::host::FastMap::default();
    let mut plan = Vec::new();
    let bytes = decode_plan_into(keys, &mut seen, &mut plan);
    (bytes, plan)
}

/// Thread groups a pass of ours dispatches at most in x; its threads step by the threads
/// dispatched (D3D12's limit is 65535).
const MOST_GROUPS: u32 = 65535;

/// The instance counts the title asked top-level sizes for ([`prebuild`]): the host's size to
/// the largest count answered with it. The title sizes a top level's memory once, by a
/// prebuild of its capacity (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

fn top_asks() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The top levels' instance arrays by the structure's name, from its first build until the
/// title gives the memory at that name back ([`arrays_end`]). Taken with no other lock of this
/// module held but the pool's inside it.
static ARRAYS: Mutex<BTreeMap<u64, Arc<Range>>> = Mutex::new(BTreeMap::new());

fn arrays() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Range>>> {
    ARRAYS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the
/// top levels named there go (a list or record that holds one keeps it until it is reset or
/// replaced).
fn arrays_end(at: u64, len: u64) {
    let ended: Vec<Arc<Range>> = {
        let mut a = arrays();
        let names: Vec<u64> = a.range(at..at + len.max(1)).map(|(&n, _)| n).collect();
        names.into_iter().filter_map(|n| a.remove(&n)).collect()
    };
    drop(ended);
}

/// The range of top-level `job`'s instance array: one for the structure's name, at one place
/// from its first build on. The structure is built in place at its name, so a list recorded
/// before a build and run after it traces the new structure: the array it bound when it was
/// recorded ([`structure`]) must be the one that build writes, in the same list order. So the
/// array is made for every count the title can build there: the largest count it asked a
/// top-level size for that fits the range it gave the structure ([`TOP_ASKS`]: its capacity),
/// and no less than this build's. A build of more instances than the array holds gets a new
/// one at another place (counted: must be 0; a list recorded before then reads the old one,
/// which is short of the new structure's instances). `None` when the pool has no room
/// (counted): the top level gets no host structure.
fn populate_instance_arrays(jobs: &mut [Job]) {
    let _zone = larp_tracy::zone!("rt::instance_array");
    let prof_t0 = p78_prof_enabled().then(std::time::Instant::now);
    let mut hits = 0u64;
    let mut any_miss = false;
    {
        let map = arrays();
        for job in jobs.iter_mut() {
            if !job.refused && job.top && job.array.is_none() {
                let len = u64::from(job.count) * 4;
                if let Some(r) = map.get(&job.dest).filter(|r| r.len >= len) {
                    job.array = Some(r.clone());
                    hits += 1;
                } else {
                    any_miss = true;
                }
            }
        }
    }
    if let Some(t0) = prof_t0
        && hits > 0
    {
        P78_RT_PROF.inst_arr_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.inst_arr_calls.fetch_add(hits, Ordering::Relaxed);
    }
    if any_miss {
        for job in jobs.iter_mut() {
            if !job.refused && job.top && job.array.is_none() {
                job.array = instance_array(job);
            }
        }
    }
}

/// Inserts `made` into `entry` unless an existing value already satisfies `fits`
/// (`W11A-9`, `04-jaxe 6a57cb3`). Returns `(winner, to_drop_outside_lock, replaced_smaller)`.
fn publish_instance_array<T: Clone>(
    entry: &mut Option<T>,
    fits: impl FnOnce(&T) -> bool,
    made: T,
) -> (T, Option<T>, bool) {
    if let Some(existing) = entry.as_ref().filter(|e| fits(e)) {
        return (existing.clone(), Some(made), false);
    }
    let displaced = entry.replace(made.clone());
    let moved = displaced.is_some();
    (made, displaced, moved)
}

fn instance_array(job: &Job) -> Option<Arc<Range>> {
    let _zone = larp_tracy::zone!("rt::instance_array");
    let prof_t0 = p78_prof_enabled().then(std::time::Instant::now);
    let out = (|| {
        let len = u64::from(job.count) * 4;
        if let Some(r) = arrays().get(&job.dest).filter(|r| r.len >= len) {
            return Some(r.clone());
        }
        // (the title's arena entries and `allocate` take locks of their own: keep outside `arrays()`)
        let given = range_at(job.dest).map_or(0, |r| r.range);
        let most = top_asks().range(..=given).map(|(_, &count)| count).max().unwrap_or(0);
        let made = allocate(u64::from(most.max(job.count)) * 4, 0, true)?;
        let (winner, drop_outside, moved) = {
            let mut a = arrays();
            let mut slot = a.remove(&job.dest);
            let res = publish_instance_array(&mut slot, |r| r.len >= len, made);
            if let Some(kept) = slot {
                a.insert(job.dest, kept);
            }
            res
        };
        drop(drop_outside);
        if moved {
            POS[X_ARRAYS_MOVED].fetch_add(1, Ordering::Relaxed);
        }
        Some(winner)
    })();
    if let Some(t0) = prof_t0 {
        P78_RT_PROF.inst_arr_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        P78_RT_PROF.inst_arr_calls.fetch_add(1, Ordering::Relaxed);
    }
    out
}

fn copy_view(address: u64) -> (u64, u32) {
    (address & !15, (address & 15) as u32)
}

/// Dispatches one thread per triangle corner while keeping thread 0 alive to
/// write the header of an empty geometry (`67-moist-larp ad520c41`).
#[inline]
fn triangle_copy_groups(triangles: u32) -> u32 {
    triangles.saturating_mul(3).div_ceil(64).clamp(1, MOST_GROUPS)
}

/// Resolves a GPU virtual address `va` back to its backing `(&ID3D12Resource, res_gpu)` for
/// SM 6.6 bindless `ResourceDescriptorHeap[]` descriptors (`GPU-2d`). Exact `res_gpu == va`
/// checks run first (zero COM `GetDesc()` calls on the common `window_for` fast path); range
/// containment runs only as fallback for >3.75 GiB or unbased slices.
fn resolve_rt_buffer<'a>(
    va: u64,
    held_copies: &'a [Arc<crate::shadow::Shadow>],
    decoded_buf: Option<(u64, &'a ID3D12Resource)>,
    job_decoded: &'a [Option<Arc<CachedDecodes>>],
    tf_res: Option<&'a (ID3D12Resource, u64, u64)>,
    pool: Option<(&'a ID3D12Resource, u64, u64)>,
) -> Option<(&'a ID3D12Resource, u64)> {
    if let Some((base, res)) = decoded_buf
        && va == base
    {
        return Some((res, base));
    }
    if let Some((res, base, bytes)) = pool
        && va >= base
        && va < base.saturating_add(bytes)
    {
        return Some((res, base));
    }
    if let Some((res, base, bytes)) = tf_res
        && va >= *base
        && va < base.saturating_add(*bytes)
    {
        return Some((res, *base));
    }
    for s in held_copies {
        if s.buffer_gpu() == va {
            return Some((&s.buffer, s.buffer_gpu()));
        }
    }
    for cached in job_decoded.iter().flatten() {
        if cached.slab_gpu == va {
            return Some((&cached.resource, cached.slab_gpu));
        }
    }
    // Slow fallback: range containment for sub-buffer fallback windows `(addr & !15)`.
    if let Some((base, res)) = decoded_buf {
        // SAFETY: live D3D12 buffer.
        let width = unsafe { res.GetDesc() }.Width;
        if va >= base && va < base.saturating_add(width) {
            return Some((res, base));
        }
    }
    for s in held_copies {
        let base = s.buffer_gpu();
        // SAFETY: live D3D12 buffer.
        let width = unsafe { s.buffer.GetDesc() }.Width;
        if va >= base && va < base.saturating_add(width) {
            return Some((&s.buffer, base));
        }
    }
    for cached in job_decoded.iter().flatten() {
        let base = cached.slab_gpu;
        // SAFETY: live D3D12 buffer.
        let width = unsafe { cached.resource.GetDesc() }.Width;
        if va >= base && va < base.saturating_add(width) {
            return Some((&cached.resource, base));
        }
    }
    None
}

/// Records [`TRIANGLES`] (or `V3-6.3` Work Graph / `V3-6.2` batched `TRIANGLES_MEGA` / `GPU-2d`
/// bindless SM 6.6 `TRIANGLES_MEGA_BINDLESS` when active) for each bottom level of `writes`
/// (its job in `jobs`, its range), from the geometry descriptions as the build takes them (the
/// decoded indices and positions in place of the console's formats).
#[allow(clippy::too_many_arguments)]
fn write_copies(
    ready: &Ready,
    l: &HostList,
    jobs: &[Job],
    writes: &mut Vec<(usize, Arc<Range>)>,
    specs: &mut Vec<megakernel::TriangleSpec>,
    tf_base: u64,
    held_copies: &[Arc<crate::shadow::Shadow>],
    decoded_buf: Option<(u64, &ID3D12Resource)>,
    job_decoded: &[Option<Arc<CachedDecodes>>],
    tf_res: Option<&(ID3D12Resource, u64, u64)>,
) {
    let copies = &ready.copies;
    static POS_COPIES_PIPE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    l.used_pipeline(*POS_COPIES_PIPE.get_or_init(|| crate::host::intern_pipe_name("[layer: position copies]")));
    crate::cardzones::own(l, "layer: position copies for the builds");
    let mut total_triangles = 0u64;
    let count = writes.len() as u64;
    let multi = writes.len() > 1;
    let mut single_range: Option<Arc<Range>> = None;
    let mut held_ranges: Vec<Arc<Range>> = if multi { Vec::with_capacity(writes.len()) } else { Vec::new() };
    if let Some(mega) = &ready.mega {
        specs.clear();
        specs.reserve(writes.len() * 2);
        for (k, range) in writes.drain(..) {
            let job = &jobs[k];
            let geometries = job.geometries.len() as u32;
            let (uav_base, uav_offset) = megakernel::window_for(copies.gpu, copies.gpu + range.at, range.len);
            let mut first = 0u32;
            for (g, d) in job.geometries.iter().enumerate() {
                let triangles = triangles_of(d);
                // SAFETY: triangle descriptions (`geometry` makes only those).
                let t = unsafe { d.Anonymous.Triangles };
                let index_size = match t.IndexFormat {
                    DXGI_FORMAT_R16_UINT => 2,
                    DXGI_FORMAT_R32_UINT => 4,
                    _ => 0,
                };
                let (vb_res_base, ib_res_base) = job.buf_bases.get(g).copied().unwrap_or((0, 0));
                let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { copies.gpu };
                let vb_span = u64::from(t.VertexCount.saturating_sub(1))
                    .saturating_mul(t.VertexBuffer.StrideInBytes)
                    .saturating_add(16);
                let (vb, vbias) = if t.VertexBuffer.StartAddress != 0 {
                    megakernel::window_for(vb_res_base, any, vb_span)
                } else {
                    (copies.gpu, 0)
                };
                let (ib, ibias) = if index_size != 0 && t.IndexBuffer != 0 {
                    let ib_span = u64::from(triangles).saturating_mul(3 * u64::from(index_size)).saturating_add(16);
                    megakernel::window_for(ib_res_base, t.IndexBuffer, ib_span)
                } else {
                    (vb, vbias)
                };
                let (tf, tbias) = if t.Transform3x4 != 0 {
                    megakernel::window_for(tf_base, t.Transform3x4, 48)
                } else {
                    (copies.gpu, 0)
                };
                specs.push(megakernel::TriangleSpec {
                    vb_base: vb,
                    ib_base: ib,
                    tf_base: tf,
                    uav_base,
                    item: megakernel::TriangleItem {
                        triangles,
                        first,
                        geometry: g as u32,
                        geometries,
                        format: t.VertexFormat.0 as u32,
                        stride: t.VertexBuffer.StrideInBytes as u32,
                        vertices: t.VertexCount,
                        vbias,
                        index_size,
                        ibias,
                        transform: u32::from(t.Transform3x4 != 0),
                        tbias,
                        uav_offset,
                        group_start: 0,
                        group_end: 0,
                        threads: 0,
                    },
                });
                first += triangles;
            }
            if multi {
                held_ranges.push(range);
            } else {
                single_range = Some(range);
            }
            total_triangles += u64::from(first);
        }
        mega.dispatch_triangles(l, &copies.triangles, specs, |va| {
            resolve_rt_buffer(
                va,
                held_copies,
                decoded_buf,
                job_decoded,
                tf_res,
                Some((&copies._pool, copies.gpu, copies.pool_bytes)),
            )
        });
    } else {
        copies.triangles.bind(l);
        let mut last_vb = u64::MAX;
        let mut last_ib = u64::MAX;
        let mut last_tf = u64::MAX;
        let mut last_uav = u64::MAX;
        for (k, range) in writes.drain(..) {
            let job = &jobs[k];
            let geometries = job.geometries.len() as u32;
            let uav = copies.gpu + range.at;
            let mut first = 0u32;
            for (g, d) in job.geometries.iter().enumerate() {
                let triangles = triangles_of(d);
                // SAFETY: triangle descriptions (`geometry` makes only those).
                let t = unsafe { d.Anonymous.Triangles };
                let index_size = match t.IndexFormat {
                    DXGI_FORMAT_R16_UINT => 2,
                    DXGI_FORMAT_R32_UINT => 4,
                    _ => 0,
                };
                // (a view nothing reads, where a geometry has no such buffer: the vertices', or the
                // pool's; use constant `copies.gpu` for absent transforms so root SRV 3 stays bound)
                let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { copies.gpu };
                let (vb, vbias) = copy_view(any);
                let (ib, ibias) = copy_view(if index_size != 0 && t.IndexBuffer != 0 { t.IndexBuffer } else { any });
                let (tf, tbias) = if t.Transform3x4 != 0 { copy_view(t.Transform3x4) } else { (copies.gpu, 0) };
                let groups = triangle_copy_groups(triangles);
                let constants = [
                    triangles,
                    first,
                    g as u32,
                    geometries,
                    t.VertexFormat.0 as u32,
                    t.VertexBuffer.StrideInBytes as u32,
                    t.VertexCount,
                    vbias,
                    index_size,
                    ibias,
                    u32::from(t.Transform3x4 != 0),
                    tbias,
                    groups * 64,
                    0,
                    0,
                    0,
                ];
                // SAFETY: an open list; the inputs live while the list holds them (their copies, the
                // call's decode buffer), the pool as long as the process.
                unsafe {
                    l.list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                    if vb != last_vb {
                        l.list.SetComputeRootShaderResourceView(1, vb);
                        last_vb = vb;
                    }
                    if ib != last_ib {
                        l.list.SetComputeRootShaderResourceView(2, ib);
                        last_ib = ib;
                    }
                    if tf != last_tf {
                        l.list.SetComputeRootShaderResourceView(3, tf);
                        last_tf = tf;
                    }
                    if uav != last_uav {
                        l.list.SetComputeRootUnorderedAccessView(4, uav);
                        last_uav = uav;
                    }
                    l.list.Dispatch(groups, 1, 1);
                }
                first += triangles;
            }
            if multi {
                held_ranges.push(range);
            } else {
                single_range = Some(range);
            }
            total_triangles += u64::from(first);
        }
    }
    if let Some(range) = single_range {
        l.hold(Box::new(range));
        POS[X_WRITTEN].fetch_add(count, Ordering::Relaxed);
        POS[X_TRIANGLES].fetch_add(total_triangles, Ordering::Relaxed);
    } else if !held_ranges.is_empty() {
        l.hold(Box::new(held_ranges));
        POS[X_WRITTEN].fetch_add(count, Ordering::Relaxed);
        POS[X_TRIANGLES].fetch_add(total_triangles, Ordering::Relaxed);
    }
}

/// Counts (diagnostics) the instances of a top-level build (`described`, as the call read them)
/// whose bottom level has a copy, and those whose bottom level has a host structure without
/// one, by the instance pass's table of (title, host) pairs and the copies' offsets beside it;
/// and those that name no host structure at an address whose structure ended with its memory
/// ([`ENDED`]).
#[cfg(feature = "diagnostics")]
fn count_instances(described: &[[u32; 16]], table: &[u64], offsets: &[u32]) {
    let (mut with, mut without) = (0u64, 0u64);
    let mut unnamed: Vec<u64> = Vec::new();
    for d in described {
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        if bottom == 0 {
            continue;
        }
        // (the table's title addresses are sorted, as the pass searches them)
        let (mut lo, mut hi) = (0, offsets.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            if table[2 * mid] < bottom {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo < offsets.len() && table[2 * lo] == bottom {
            if offsets[lo] != NONE {
                with += 1;
            } else {
                without += 1;
            }
        } else {
            unnamed.push(bottom);
        }
    }
    POS[X_WITH].fetch_add(with, Ordering::Relaxed);
    POS[X_WITHOUT].fetch_add(without, Ordering::Relaxed);
    if !unnamed.is_empty() {
        let n = self::with(&ENDED, |e| unnamed.iter().filter(|a| e.contains_key(a)).count());
        C[C_NAMED_ENDED].fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// Cap on layer-owned RT build scratch per wave (`P6B`, Wave E.3 VRAM-scaled):
/// 32 MiB on <=13 GiB cards, 64 MiB on <=20 GiB, 128 MiB on >20 GiB (RTX 4090/5090),
/// avoiding wave splits during heavy city rehydrates while staying inside pooled UAV limits.
const MAX_WAVE_SCRATCH: u64 = 32 << 20;

fn max_wave_scratch_for(adapter_vram: u64) -> u64 {
    if adapter_vram > (20 << 30) {
        128 << 20
    } else if adapter_vram > (13 << 30) {
        64 << 20
    } else {
        MAX_WAVE_SCRATCH
    }
}

fn max_wave_scratch() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    if let Some(&cap) = CAP.get() {
        return cap;
    }
    // Do not latch (or create the device via `host()`) before the Host
    // exists: the VRAM tier would pin to the smallest fallback.
    let Some(host) = crate::host::host_if_initialized() else {
        return max_wave_scratch_for(0);
    };
    let cap = max_wave_scratch_for(host.adapter_memory());
    let _ = CAP.set(cap);
    cap
}

/// Packs layer-owned scratch allocations (`need` bytes, 256-byte aligned) into
/// sequential waves capped at `cap` bytes. A single build larger than `cap`
/// gets its own solo wave so large builds still succeed.
fn plan_scratch_wave(
    cur_offset: &mut u64,
    wave_idx: &mut u32,
    max_wave: &mut u64,
    need: u64,
    cap: u64,
) -> (u32, u64) {
    let aligned = need.max(1).next_multiple_of(256);
    if *cur_offset > 0 && cur_offset.saturating_add(aligned) > cap {
        *cur_offset = 0;
        *wave_idx = wave_idx.saturating_add(1);
    }
    let offset = *cur_offset;
    *cur_offset = cur_offset.saturating_add(aligned);
    if *cur_offset > *max_wave {
        *max_wave = *cur_offset;
    }
    (*wave_idx, offset)
}

#[cfg(test)]
fn ranges_overlap((a0, a1): (u64, u64), (b0, b1): (u64, u64)) -> bool {
    a0 < b1 && b0 < a1
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BuildHazard {
    scratch: bool,
    dest: bool,
    top: bool,
    bottom: bool,
}

impl BuildHazard {
    #[cfg(test)]
    fn any(self) -> bool {
        self.scratch || self.dest || self.top || self.bottom
    }
}

const BATCH_WRITES_INLINE_CAP: usize = 64;

/// Disjoint, coalesced GPU write intervals since the last barrier (`W9A-12` / `50-larp-nerr efcb268`),
/// stored as sorted inclusive `[start, last]` pairs. Keeps a flat TLS-reusable `Vec` up to
/// `BATCH_WRITES_INLINE_CAP` entries (with an O(1) monotonic-tail fast path that collapses contiguous
/// scratch waves to 1 entry) and spills to a `BTreeMap` above that so adversarial random-order
/// 4,096-build batches stay O(log N).
#[derive(Default)]
struct BatchWrites {
    vec: Vec<(u64, u64)>,
    map: Option<BTreeMap<u64, u64>>,
}

impl BatchWrites {
    #[inline]
    fn overlaps(&self, start: u64, len: u64) -> bool {
        let Some(last) = len.checked_sub(1).map(|d| start.saturating_add(d)) else {
            return false;
        };
        if let Some(map) = &self.map {
            return map.range(..=last).next_back().is_some_and(|(_, &end)| end >= start);
        }
        let Some(&(_, tail_end)) = self.vec.last() else {
            return false;
        };
        if start > tail_end {
            return false;
        }
        let idx = self.vec.partition_point(|&(s, _)| s <= last);
        idx > 0 && self.vec[idx - 1].1 >= start
    }

    /// Fused overlap check + clear-on-hit + coalescing insert in a single `partition_point`.
    #[inline]
    fn check_and_insert(&mut self, start: u64, len: u64) -> bool {
        let Some(last) = len.checked_sub(1).map(|d| start.saturating_add(d)) else {
            return false;
        };
        if let Some(map) = &mut self.map {
            let hit = map.range(..=last).next_back().is_some_and(|(_, &end)| end >= start);
            if hit {
                self.map = None;
                self.vec.clear();
                self.vec.push((start, last));
            } else {
                Self::insert_map(map, start, last);
            }
            return hit;
        }
        let Some(tail) = self.vec.last_mut() else {
            self.vec.push((start, last));
            return false;
        };
        if tail.1.checked_add(1) == Some(start) {
            tail.1 = last;
            return false;
        }
        if start > tail.1 {
            if self.vec.len() >= BATCH_WRITES_INLINE_CAP {
                self.spill_and_insert(start, last);
            } else {
                self.vec.push((start, last));
            }
            return false;
        }
        let idx = self.vec.partition_point(|&(s, _)| s <= last);
        if idx > 0 && self.vec[idx - 1].1 >= start {
            self.vec.clear();
            self.vec.push((start, last));
            return true;
        }
        let prev_adj = idx > 0 && self.vec[idx - 1].1.checked_add(1) == Some(start);
        let next_adj = idx < self.vec.len() && last.checked_add(1) == Some(self.vec[idx].0);
        match (prev_adj, next_adj) {
            (true, true) => {
                self.vec[idx - 1].1 = self.vec[idx].1;
                self.vec.remove(idx);
            }
            (true, false) => self.vec[idx - 1].1 = last,
            (false, true) => self.vec[idx].0 = start,
            (false, false) => {
                if self.vec.len() >= BATCH_WRITES_INLINE_CAP {
                    self.spill_and_insert(start, last);
                } else {
                    self.vec.insert(idx, (start, last));
                }
            }
        }
        false
    }

    #[inline]
    fn insert(&mut self, start: u64, len: u64) {
        let Some(last) = len.checked_sub(1).map(|d| start.saturating_add(d)) else {
            return;
        };
        if let Some(map) = &mut self.map {
            Self::insert_map(map, start, last);
            return;
        }
        if let Some(tail) = self.vec.last_mut() {
            if tail.1.checked_add(1) == Some(start) {
                tail.1 = last;
                return;
            }
            if start > tail.1 {
                if self.vec.len() >= BATCH_WRITES_INLINE_CAP {
                    self.spill_and_insert(start, last);
                } else {
                    self.vec.push((start, last));
                }
                return;
            }
        } else {
            self.vec.push((start, last));
            return;
        }
        self.insert_vec_slow(start, last);
    }

    fn insert_vec_slow(&mut self, start: u64, last: u64) {
        let adj_lo = start.saturating_sub(1);
        let adj_hi = last.saturating_add(1);
        let lo = self.vec.partition_point(|&(_, e)| e < adj_lo);
        let hi = lo + self.vec[lo..].partition_point(|&(s, _)| s <= adj_hi);
        if lo < hi {
            let merged_s = start.min(self.vec[lo].0);
            let merged_e = last.max(self.vec[hi - 1].1);
            self.vec[lo] = (merged_s, merged_e);
            if hi > lo + 1 {
                self.vec.drain(lo + 1..hi);
            }
        } else if self.vec.len() >= BATCH_WRITES_INLINE_CAP {
            self.spill_and_insert(start, last);
        } else {
            self.vec.insert(lo, (start, last));
        }
    }

    #[cold]
    fn spill_and_insert(&mut self, start: u64, last: u64) {
        let mut map = BTreeMap::new();
        for (s, e) in self.vec.drain(..) {
            map.insert(s, e);
        }
        Self::insert_map(&mut map, start, last);
        self.map = Some(map);
    }

    fn insert_map(map: &mut BTreeMap<u64, u64>, mut start: u64, mut last: u64) {
        let lo = start.saturating_sub(1);
        let hi = last.saturating_add(1);
        if let Some((&ps, &pe)) = map.range(..=lo).next_back()
            && pe >= lo
        {
            start = start.min(ps);
            last = last.max(pe);
        }
        while let Some((&ks, &ke)) = map.range(start..=hi).next() {
            last = last.max(ke);
            map.remove(&ks);
        }
        map.insert(start, last);
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.vec.clear();
        if self.map.is_some() {
            self.map = None;
        }
    }

    #[cfg(test)]
    fn order(&mut self, writes: &[(u64, u64)]) -> bool {
        let conflict = writes.iter().any(|&(s, l)| self.overlaps(s, l));
        if conflict {
            self.clear();
        }
        for &(s, l) in writes {
            self.insert(s, l);
        }
        conflict
    }
}

#[allow(clippy::too_many_arguments)]
fn batch_overlap_kind_bt(
    active_scratch: &mut BatchWrites,
    active_dest: &mut BatchWrites,
    active_has_top: &mut bool,
    active_has_bottom: &mut bool,
    scratch: (u64, u64),
    dest: (u64, u64),
    is_top: bool,
    force_all_now: bool,
) -> BuildHazard {
    let top = is_top && *active_has_bottom;
    let bottom = !is_top && *active_has_top;
    // Clear each tracker ONLY when the caller is about to barrier that domain.
    let scratch_hit = if force_all_now {
        let hit = active_scratch.overlaps(scratch.0, scratch.1);
        active_scratch.clear();
        active_scratch.insert(scratch.0, scratch.1);
        hit
    } else {
        active_scratch.check_and_insert(scratch.0, scratch.1)
    };
    let dest_hit = if force_all_now || top || bottom {
        let hit = active_dest.overlaps(dest.0, dest.1);
        active_dest.clear();
        *active_has_top = false;
        *active_has_bottom = false;
        active_dest.insert(dest.0, dest.1);
        hit
    } else {
        let hit = active_dest.check_and_insert(dest.0, dest.1);
        if hit {
            *active_has_top = false;
            *active_has_bottom = false;
        }
        hit
    };
    if is_top {
        *active_has_top = true;
    } else {
        *active_has_bottom = true;
    }
    BuildHazard { scratch: scratch_hit, dest: dest_hit, top, bottom }
}

#[cfg(test)]
fn batch_overlap_kind(
    active_scratch: &mut Vec<(u64, u64)>,
    active_dest: &mut Vec<(u64, u64)>,
    active_has_top: &mut bool,
    active_has_bottom: &mut bool,
    scratch: (u64, u64),
    dest: (u64, u64),
    is_top: bool,
) -> BuildHazard {
    let hazard = BuildHazard {
        scratch: active_scratch.iter().any(|&r| ranges_overlap(scratch, r)),
        dest: active_dest.iter().any(|&r| ranges_overlap(dest, r)),
        // TLAS reads BLASes built earlier in the same call; BLAS after TLAS
        // may overwrite a BLAS that the TLAS reads.
        top: is_top && *active_has_bottom,
        bottom: !is_top && *active_has_top,
    };
    if hazard.any() {
        active_scratch.clear();
        active_dest.clear();
        *active_has_top = false;
        *active_has_bottom = false;
    }
    active_scratch.push(scratch);
    active_dest.push(dest);
    if is_top {
        *active_has_top = true;
    } else {
        *active_has_bottom = true;
    }
    hazard
}

#[cfg(test)]
fn batch_needs_barrier(
    active_scratch: &mut Vec<(u64, u64)>,
    active_dest: &mut Vec<(u64, u64)>,
    scratch: (u64, u64),
    dest: (u64, u64),
) -> bool {
    let (mut top, mut bottom) = (false, false);
    batch_overlap_kind(active_scratch, active_dest, &mut top, &mut bottom, scratch, dest, false).any()
}

#[inline]
fn update_compatible(existing: (bool, bool, u32, u64), top: bool, flags: u32, geom_sig: u64) -> bool {
    existing.0 == top && existing.1 && existing.2 == (flags & !0x20) && existing.3 == geom_sig
}

#[derive(Clone, Copy)]
struct BuildSource {
    layout: (bool, bool, u32, u64),
    bytes: u64,
    gpu: u64,
}

impl From<&Structure> for BuildSource {
    fn from(s: &Structure) -> Self {
        Self { layout: (s.top, s.updatable, s.build_flags, s.geom_sig), bytes: s.size, gpu: s.gpu }
    }
}

impl BuildSource {
    fn can_update(self, top: bool, flags: u32, sig: u64, gpu: u64) -> bool {
        flags & 0x20 != 0 && self.gpu == gpu && update_compatible(self.layout, top, flags, sig)
    }
}

struct BuildPlan {
    flags: u32,
    source: u64,
    bytes: u64,
}

impl BuildPlan {
    fn updating(&self) -> bool {
        self.flags & 0x20 != 0
    }
}

/// The command mode and destination extent for the source currently at this address (`#6887`).
fn plan_build(current: Option<BuildSource>, top: bool, flags: u32, sig: u64, gpu: u64, full: u64) -> BuildPlan {
    match current {
        Some(s) if s.can_update(top, flags, sig, gpu) => BuildPlan { flags, source: gpu, bytes: s.bytes },
        _ => BuildPlan { flags: flags & !0x20, source: 0, bytes: full },
    }
}

#[inline]
fn build_room(span: Option<u64>, range: Option<u64>) -> u64 {
    span.unwrap_or(u64::MAX).min(range.unwrap_or(u64::MAX))
}

#[cfg(test)]
fn lock_for_span<G>(
    mut select: impl FnMut() -> (G, BuildPlan),
    span: Option<u64>,
    range: Option<u64>,
    may_grow: &mut bool,
    grow: impl FnOnce(u64) -> bool,
) -> Option<(G, BuildPlan)> {
    let (guard, plan) = select();
    if *may_grow && span.is_some_and(|bytes| plan.bytes > bytes) && range.is_some_and(|bytes| plan.bytes <= bytes) {
        drop(guard);
        *may_grow = false;
        return grow(plan.bytes).then(select);
    }
    Some((guard, plan))
}

fn geom_signature_with_omms(
    top: bool,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    transforms: &[(usize, u64, [u32; 12])],
    omm_arrays: &[u64],
) -> u64 {
    let base = geom_signature_with_transforms(top, count, geometries, transforms);
    if omm_arrays.is_empty() || !omm_arrays.iter().any(|&a| a != 0) {
        return base;
    }
    let mut h = geom_sig_mix(base, omm_arrays.len() as u64);
    for &a in omm_arrays {
        h = geom_sig_mix(h, a);
    }
    geom_sig_finish(h)
}

/// Keeps `D3D12_RAYTRACING_GEOMETRY_DESC` + boxed triangle/linkage sub-structs pinned
/// in memory through `BuildRaytracingAccelerationStructure` (`W8C-1` DXR 1.2 OMM).
struct OmmBuildPin {
    descs: Box<[D3D12_RAYTRACING_GEOMETRY_DESC]>,
    _tris: Box<[D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC]>,
    _links: Box<[omm::d3d12::Linkage]>,
}

fn link_desc(
    desc: &mut D3D12_RAYTRACING_GEOMETRY_DESC,
    triangles: *const D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    linkage: *const omm::d3d12::Linkage,
) {
    use omm::d3d12 as ommd;
    desc.Type = D3D12_RAYTRACING_GEOMETRY_TYPE(ommd::GEOMETRY_TYPE_OMM_TRIANGLES);
    // SAFETY: `desc.Anonymous` is at least two pointers wide (`ommd::OmmTriangles`);
    // `triangles` and `linkage` live in `OmmBuildPin` through every use of `desc`.
    unsafe {
        std::ptr::write(
            (&raw mut desc.Anonymous).cast::<ommd::OmmTriangles>(),
            ommd::OmmTriangles { triangles: triangles.cast(), linkage },
        );
    }
}

fn build_omm_pin(
    base: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    links: &[Option<omm::OmmLink>],
) -> OmmBuildPin {
    let linked_count = links.iter().filter(|l| l.is_some()).count();
    let mut tris_vec = Vec::with_capacity(linked_count);
    let mut links_vec = Vec::with_capacity(linked_count);
    let mut indices = Vec::with_capacity(base.len());
    for (g, link) in base.iter().zip(links) {
        if let Some(link) = link {
            // SAFETY: base geometries are `TRIANGLES`.
            tris_vec.push(unsafe { g.Anonymous.Triangles });
            links_vec.push(link.linkage);
            indices.push(Some(tris_vec.len() - 1));
        } else {
            indices.push(None);
        }
    }
    let tris_box = tris_vec.into_boxed_slice();
    let links_box = links_vec.into_boxed_slice();
    let mut descs = base.to_vec();
    for (g, slot) in descs.iter_mut().zip(indices) {
        if let Some(i) = slot {
            let t = std::ptr::from_ref(&tris_box[i]);
            let l = std::ptr::from_ref(&links_box[i]);
            link_desc(g, t, l);
        }
    }
    OmmBuildPin {
        descs: descs.into_boxed_slice(),
        _tris: tris_box,
        _links: links_box,
    }
}

#[cfg(test)]
fn geom_signature(top: bool, count: u32, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> u64 {
    geom_signature_with_transforms(top, count, geometries, &[])
}

#[inline(always)]
fn geom_sig_mix(h: u64, w: u64) -> u64 {
    let x = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 31)
}

#[inline(always)]
fn geom_sig_finish(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline(always)]
fn geom_sig_init(top: bool, count: u32, geom_len: usize) -> u64 {
    let h = geom_sig_mix(0x243F_6A88_85A3_08D3, (u64::from(top) << 32) | u64::from(count));
    if top { h } else { geom_sig_mix(h, geom_len as u64) }
}

#[inline(always)]
fn geom_sig_desc(mut h: u64, d: &D3D12_RAYTRACING_GEOMETRY_DESC, has_tf: bool) -> u64 {
    h = geom_sig_mix(h, (d.Type.0 as u32 as u64) | ((d.Flags.0 as u32 as u64) << 32));
    if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES`.
        let t = unsafe { d.Anonymous.Triangles };
        h = geom_sig_mix(h, (t.VertexFormat.0 as u32 as u64) | (u64::from(t.VertexCount) << 32));
        h = geom_sig_mix(h, (t.IndexFormat.0 as u32 as u64) | (u64::from(t.IndexCount) << 32));
        h = geom_sig_mix(h, u64::from(has_tf));
    } else if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
        // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS`.
        let a = unsafe { d.Anonymous.AABBs };
        h = geom_sig_mix(h, a.AABBCount);
    }
    h
}

fn geom_signature_with_transforms(
    top: bool,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    transforms: &[(usize, u64, [u32; 12])],
) -> u64 {
    let mut h = geom_sig_init(top, count, geometries.len());
    if !top {
        for (g, d) in geometries.iter().enumerate() {
            let has_tf = d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES
                && (unsafe { d.Anonymous.Triangles.Transform3x4 != 0 }
                    || (!transforms.is_empty() && transforms.iter().any(|tf| tf.0 == g)));
            h = geom_sig_desc(h, d, has_tf);
        }
    }
    geom_sig_finish(h)
}

#[cfg(test)]
fn pre_copy_uav_targets<T: Copy + Eq>(from: T, dest: T, pool: Option<T>) -> ([T; 3], usize) {
    let mut out = [from; 3];
    let mut len = 1;
    if dest != from {
        out[len] = dest;
        len += 1;
    }
    if let Some(p) = pool
        && !out[..len].contains(&p)
    {
        out[len] = p;
        len += 1;
    }
    (out, len)
}

// ---- our passes ----

/// A compute pass of ours.
struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pass {
    fn bind(&self, l: &HostList) {
        // SAFETY: an open list; the objects live as long as the process.
        unsafe {
            l.list.SetComputeRootSignature(&self.root);
            l.list.SetPipelineState(&self.pso);
        }
    }
}

/// Root parameters: `constants` constants at b0, then root SRVs and UAVs from register 0 each.
struct RootShape {
    constants: u32,
    srvs: u32,
    uavs: u32,
}

const DECODE_ROOT: RootShape = RootShape { constants: 4, srvs: 1, uavs: 1 };
/// [`INSTANCES`]: the copies' offsets beside the table (t2), the instance array (u2).
const INSTANCES_ROOT: RootShape = RootShape { constants: 4, srvs: 3, uavs: 3 };
const TRIANGLES_ROOT: RootShape = RootShape { constants: 16, srvs: 3, uavs: 1 };
const COPY_ROOT: RootShape = RootShape { constants: 4, srvs: 0, uavs: 1 };

/// One of our passes, `source` compiled for a root signature of `shape`.
fn pass(device: &ID3D12Device, what: &str, source: &str, shape: &RootShape) -> Option<Pass> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if compiled.is_err() {
        let text = errors.map(|e| {
            // SAFETY: the blob's own bytes.
            let b = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
            String::from_utf8_lossy(b).into_owned()
        });
        tracing::warn!(what, errors = text.unwrap_or_default(), "host ray tracing: a pass of ours does not compile");
        return None;
    }
    let code = code?;
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = crate::host::root_signature_from_params(device, &params).ok()?;
    // SAFETY: the blob's own bytes; the root signature outlives the call.
    let pso = unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })
    };
    match pso {
        Ok(pso) => Some(Pass { root, pso }),
        Err(e) => {
            tracing::warn!(what, error = %e, "host ray tracing: a pass of ours has no pipeline");
            None
        }
    }
}

/// The bytes [`DECODE`] writes for `triangles` triangles, on 256 bytes: 12 a pair.
fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// The console's packed index buffer (DXGI format 53) as 16-bit
/// indices (R16_UINT, what the title's prebuilds are told; an index is one of the buffer's
/// 16-bit values), in triangle order, one pair of triangles a thread: the pair's six indices are
/// three whole dwords at 12 bytes a pair, so no two threads write one dword (a store to a
/// `RWByteAddressBuffer` is of dwords). The last pair of an odd count has a second triangle of
/// 0 0 0, past the build's index count. At `bias` bytes into t0: a 12-byte header (dword 0 bits
/// 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records, a dword per
/// triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a
/// block's base in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. A triangle
/// past the triangle dwords is 0 0 0. `swap`: corners 0 and 2 change places (the geometry's
/// stride bit 15).
const DECODE: &str = r"
cbuffer C : register(b0) { uint triangles; uint mode; uint bias; uint limit; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
uint u16at(uint o, uint src_bytes) {
    if (o + 2u > src_bytes) return 0u;
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words, uint blocks, uint swap, uint src_bytes) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    if (first + 4u * t + 4u > src_bytes) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint mid = tri >> 21;
    if (mid >= blocks || 12u + 16u * mid + 8u > src_bytes) return uint3(0u, 0u, 0u);
    uint2 rec = ib.Load2(bias + 12u + 16u * mid);
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    if (at > src_bytes) return uint3(0u, 0u, 0u);
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint3 v = uint3(
        u16at(at + 2u * (base + c0), src_bytes),
        u16at(at + 2u * (base + c1), src_bytes),
        u16at(at + 2u * (base + c2), src_bytes)
    );
    if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) return uint3(0u, 0u, 0u);
    return v;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint swap = mode >> 31;
    uint src_bytes = mode & 0x7FFFFFFCu;
    if (src_bytes < 12u) {
        outb.Store3(12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    if (blocks == 0u || words > 0x1FFFFFFFu) {
        outb.Store3(12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint first = 12u + 16u * blocks;
    if (first > src_bytes) {
        outb.Store3(12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint3 a = corners(2u * p, first, words, blocks, swap, src_bytes);
    uint3 b = corners(2u * p + 1u, first, words, blocks, swap, src_bytes);
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
";

/// `LARP_RT_SANITIZE=1` (off by default): [`DECODE`] emits a degenerate triangle for a block
/// or vertex index past its geometry's, and [`POSITIONS`] emits a quiet NaN (an inactive
/// triangle) for a NaN, infinite, or past-1e10 coordinate, so a streamed mesh caught mid-write
/// cannot hand the RT builder geometry that hangs the GPU.
fn rt_sanitize() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_RT_SANITIZE").ok().as_deref().map(str::trim),
            Some("1" | "on" | "true")
        )
    })
}

/// [`DECODE`]'s `limit` for geometry `g` of `job`: 0 (no checks) unless [`rt_sanitize`], else
/// its vertex count (`u32::MAX` where it names none: only the block check).
fn decode_limit(job: &Job, g: usize) -> u32 {
    if !rt_sanitize() {
        return 0;
    }
    // SAFETY: a triangles geometry (a decode is made for those alone).
    let count = unsafe { job.geometries[g].Anonymous.Triangles.VertexCount };
    if count == 0 { u32::MAX } else { count }
}

/// Bytes of vertex format 16's header before the vertex buffer ([`POSITIONS`]).
const HEADER: u64 = 32;

/// [`POSITIONS`] on the CPU, for the report: one vertex (dwords `d0`, `d1`) with its geometry's
/// header (8 dwords).
#[cfg(feature = "diagnostics")]
fn quantised(header: &[u32; 8], d0: u32, d1: u32) -> [f64; 3] {
    let q = [d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16];
    let p: [f32; 3] = std::array::from_fn(|i| q[i] as f32 * f32::from_bits(header[4 + i]) + f32::from_bits(header[i]));
    let p = p.map(f64::from);
    match header[3] {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    }
}

/// The console's vertex format 16, a quantised position of 8 bytes, as the console's builder
/// decodes it (`LeafRehydration` block 404), written as R32G32B32_FLOAT
/// for every vertex of a geometry, one vertex a thread. [`HEADER`] bytes before the vertex
/// buffer (at `bias` bytes into t0): the offset (3 floats) and a mode dword, then the scale (3
/// floats) at -16. A vertex is two dwords d0, d1 at the stride's step: a = d0 bits 31:8, b = d1
/// bits 15:0 << 8 | d0 bits 7:0, c = d1 bits 31:16, as unsigned integers;
/// p = (a, b, c) * scale + offset per component. The mode orders p's components as x, y, z:
/// 0 (p2, p1, p0), 1 (p1, p2, p0), any other (p0, p1, p2).
const POSITIONS: &str = r"
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint sanitize; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 u = asuint(o);
    // Always make non-finite positions (NaN/Inf exponent bits all-ones) inactive per D3D12
    // spec (`42-yotikz` `08eba51` RDNA 4 BVH hang fix). On AMD updatable BLAS (`sanitize & 2u`,
    // `W22A-13(b)` / `02-larpcity #1417`), emit zero-fill (`0, 0, 0`) instead of quiet NaN so
    // refits/updates never poison BVH bounds. When `sanitize & 1u != 0u`, clamp coords past 1e10.
    bool zero_fill = (sanitize & 2u) != 0u;
    if (any((u & 0x7F800000u) == 0x7F800000u)) {
        u = zero_fill ? uint3(0u, 0u, 0u) : uint3(0x7FC00000u, 0u, 0u);
    } else if ((sanitize & 1u) != 0u) {
        uint3 m = u & 0x7FFFFFFFu;
        if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
            u = zero_fill ? uint3(0u, 0u, 0u) : uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
        }
    }
    outb.Store3(12u * v, u);
}
";

/// The title's instance descriptions (64 bytes, the bottom level's title address at +56) with
/// that address replaced by its host structure's, found in the table of (title, host) pairs
/// sorted by title address, and with the flags byte (+55) cut to the four D3D12 instance flags
/// (the title's `rt_instance_flags_to_d3d12` can set 0xC0 there, which is no D3D12 flag). An instance whose structure is not there gets mask 0 and no
/// structure (it stays in its place, so instance indices do not move), and is counted.
///
/// Beside the table, a dword an entry (t2), the pool
/// offset of the entry's copy or [`NONE`]; instance i's goes to dword i of the instance array
/// (u2), [`NONE`] for an instance that names no bottom level or one with no host structure.
const INSTANCES: &str = r"
cbuffer C : register(b0) { uint count; uint table_mask; uint bias; uint write_array; };
ByteAddressBuffer src : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);
RWStructuredBuffer<uint> misses : register(u1);
ByteAddressBuffer copies : register(t2);
RWByteAddressBuffer arrayb : register(u2);
uint rt_hash(uint2 k) {
    uint h = ((k.x >> 8u) + (k.y << 24u)) ^ (k.y * 0x9E3779B1u);
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return h;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    // Bitwise IEEE-754 check (never SM6 isfinite()): reject NaN/Inf and |x| > 1e10
    // (0x501502F9u == asuint(1e10f)), zeroing d0..d2 and clearing instance mask (`WL-A6`, NR3).
    uint4 mag_mask = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu);
    uint4 max_mag = uint4(0x501502F9u, 0x501502F9u, 0x501502F9u, 0x501502F9u);
    bool xform_ok = !any((d0 & mag_mask) > max_mag)
        && !any((d1 & mag_mask) > max_mag)
        && !any((d2 & mag_mask) > max_mag);
    if (!xform_ok) {
        d0 = uint4(0u, 0u, 0u, 0u);
        d1 = uint4(0u, 0u, 0u, 0u);
        d2 = uint4(0u, 0u, 0u, 0u);
        d3.x &= 0x00FFFFFFu;
    }
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint slot = rt_hash(blas) & table_mask;
        bool found = false;
        uint2 found_gpu = uint2(0u, 0u);
        for (uint probe = 0u; probe <= table_mask; ++probe) {
            uint4 entry = table.Load4(16u * slot);
            if (entry.x == blas.x && entry.y == blas.y) {
                found = true;
                found_gpu = entry.zw;
                break;
            }
            if (entry.x == 0u && entry.y == 0u) {
                break;
            }
            slot = (slot + 1u) & table_mask;
        }
        if (found) {
            d3.zw = found_gpu;
            if (write_array != 0u) copy = copies.Load(4u * slot);
        } else {
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
            uint was;
            InterlockedAdd(misses[0], 1u, was);
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    if (write_array != 0u) arrayb.Store(4u * i, copy);
}
";

/// A bottom level's copy of its triangles' positions ([`Range`]), one geometry a dispatch,
/// from the inputs its build reads: vertices at `vbias` bytes into t0 (stride, count, the DXGI
/// format the build takes: the decoded format 16 is R32G32B32_FLOAT), indices at `ibias` into
/// t1 (2 or 4 bytes; 0: none, the vertices in threes), the Transform3x4 at `tbias` into t2
/// (when `transform`), into u0 from the range's start. Vectorized `Load2`/`Load3`, constant
/// reciprocals, loop-hoisted 3x4 transform (`W9C-5` / `41-allan 51dd661`), and one corner per
/// thread (`67-moist-larp ad520c41`).
const TRIANGLES: &str = r"
cbuffer C : register(b0) {
    uint triangles; uint first; uint geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint unused0; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
uint byte_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }
uint3 halves3(uint a) {
    uint2 w = vb.Load2(a & ~3u);
    if ((a & 2u) == 0u) return uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu);
    return uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
}
uint2 halves2(uint a) {
    if ((a & 2u) == 0u) { uint w = vb.Load(a); return uint2(w & 0xFFFFu, w >> 16u); }
    uint2 w = vb.Load2(a & ~3u);
    return uint2(w.x >> 16u, w.y & 0xFFFFu);
}
uint3 bytes3(uint a) {
    uint r = a & 3u;
    if (r <= 1u) {
        uint w = vb.Load(a & ~3u) >> (r * 8u);
        return uint3(w & 0xFFu, (w >> 8u) & 0xFFu, (w >> 16u) & 0xFFu);
    }
    return uint3(byte_at(a), byte_at(a + 1u), byte_at(a + 2u));
}
float unorm16(uint h) { return float(h) * (1.0 / 65535.0); }
float snorm16(uint h) { return max(float(asint(h << 16u) >> 16) * (1.0 / 32767.0), -1.0); }
float unorm8(uint b) { return float(b) * (1.0 / 255.0); }
float snorm8(uint b) { return max(float(asint(b << 24u) >> 24) * (1.0 / 127.0), -1.0); }
float3 vertex(uint v) {
    uint a = vbias + stride * min(v, vertices - 1u);
    if (format == 6u) return asfloat(vb.Load3(a));
    if (format == 10u) return f16tof32(halves3(a));
    if (format == 34u) return float3(f16tof32(halves2(a)), 0.0);
    if (format == 13u) { uint3 h = halves3(a); return float3(snorm16(h.x), snorm16(h.y), snorm16(h.z)); }
    if (format == 37u) { uint2 h = halves2(a); return float3(snorm16(h.x), snorm16(h.y), 0.0); }
    if (format == 11u) { uint3 h = halves3(a); return float3(unorm16(h.x), unorm16(h.y), unorm16(h.z)); }
    if (format == 35u) { uint2 h = halves2(a); return float3(unorm16(h.x), unorm16(h.y), 0.0); }
    if (format == 24u) {
        uint w = vb.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) * (1.0 / 1023.0);
    }
    if (format == 28u) { uint3 b = bytes3(a); return float3(unorm8(b.x), unorm8(b.y), unorm8(b.z)); }
    if (format == 31u) { uint3 b = bytes3(a); return float3(snorm8(b.x), snorm8(b.y), snorm8(b.z)); }
    if (format == 49u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), 0.0);
    if (format == 51u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), 0.0);
    return float3(0.0, 0.0, 0.0);
}
uint index_of(uint k) {
    if (index_size == 0u) return k;
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        uint w = ib.Load(a & ~3u);
        return ((a & 2u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
    }
    return ib.Load(ibias + 4u * k);
}
float3 placed(float3 p, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    uint corners = 3u * triangles;
    if (transform != 0u && id.x < corners) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    uint area = 4u * (geometries + 2u) + 36u * first;
    for (uint k = id.x; k < corners; k += threads) {
        float3 p = placed(vertex(index_of(k)), r0, r1, r2);
        outb.Store3(area + 12u * k, asuint(p));
    }
}
";

/// A range of the pool copied to another: `quads` 16-byte units from byte `source` to byte
/// `dest` of u0, the threads stepping by `threads`. Uses `RWStructuredBuffer<uint>` so
/// Wine's D3DCompile accepts the root UAV cleanly (`W9A-12` / `50-larp-nerr 61399cf`).
const COPY: &str = r"
cbuffer C : register(b0) { uint source; uint dest; uint quads; uint threads; };
RWStructuredBuffer<uint> pool : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint q = id.x; q < quads; q += threads) {
        uint s = (source >> 2) + 4u * q;
        uint d = (dest >> 2) + 4u * q;
        pool[d] = pool[s];
        pool[d + 1u] = pool[s + 1u];
        pool[d + 2u] = pool[s + 2u];
        pool[d + 3u] = pool[s + 3u];
    }
}
";

// ---- what the report says of the structures the committed hits' samples name ----

/// A bottom level's geometry as the host built it.
#[cfg(feature = "diagnostics")]
#[derive(Clone)]
struct Geometry {
    vertex_format: u32,
    stride: u64,
    vertices: u32,
    /// The host's (a packed buffer: R16 after the decode).
    index_format: u32,
    indices: u32,
    transform: bool,
    /// From the title's packed format 53, decoded.
    packed: bool,
    /// From the title's quantised vertex format 16, decoded.
    quantised: bool,
    opaque: bool,
    source: Source,
}

/// Where a geometry's triangles are in title memory, as its build named them: what the report
/// needs to read one triangle again.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Source {
    vertices_at: u64,
    indices_at: u64,
    /// 0: none.
    transform_at: u64,
    /// The low 15 bits, as the build masks it (bit 15 is `swap`).
    stride: u64,
    vertex_format: u32,
    /// The title's: 0 none, 57 R16, 42 R32, 53 packed.
    index_format: u32,
    /// Packed indices: corners 0 and 2 change places.
    swap: bool,
    vertices: u32,
    indices: u32,
}

/// How a bottom level's host structure was last made, and its geometries.
#[cfg(feature = "diagnostics")]
struct Made {
    how: String,
    geometries: Vec<Geometry>,
}

#[cfg(feature = "diagnostics")]
static MADE: Mutex<Option<HashMap<u64, Made>>> = Mutex::new(None);
/// Title addresses whose structure ended with its memory ([`released`]) and where none was
/// made since ([`put`]): an instance that names one ([`count_instances`]) is the title naming a
/// prebuilt structure after its resource's memory was taken back.
#[cfg(feature = "diagnostics")]
static ENDED: Mutex<Option<HashMap<u64, ()>>> = Mutex::new(None);
/// Top levels by title address: the instance descriptions as each of their last
/// [`KEPT_BUILDS`] builds read them, the last first. A top level is built every frame from
/// another instance list, so a sample's instance is looked for by its ID among these. The
/// samples are the first lanes after the report before cleared them, so their build is a
/// whole report interval back: about 65 frames in one run (a report every 5 s at 13 frames a
/// second), one build of a top level a frame.
#[cfg(feature = "diagnostics")]
static TOPS: Mutex<Option<HashMap<u64, std::collections::VecDeque<Arc<Vec<[u32; 16]>>>>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
const KEPT_BUILDS: usize = 192;
/// The top level last bound to each (program, structure view).
#[cfg(feature = "diagnostics")]
static BOUND_TOPS: Mutex<Option<HashMap<(usize, u32), u64>>> = Mutex::new(None);

/// Opaque bits of rehydrated leaves, by [`leaf_flags`]:
/// structures read, their leaves, leaves whose opaque bit is set, leaves opaque whose geometry
/// is not, leaves not opaque whose geometry is, leaves naming a geometry past the call's,
/// structures not readable, structures whose leaf arrays lie in a buffer the card owns.
#[cfg(feature = "diagnostics")]
const L_STRUCTURES: usize = 0;
#[cfg(feature = "diagnostics")]
const L_LEAVES: usize = 1;
#[cfg(feature = "diagnostics")]
const L_OPAQUE: usize = 2;
#[cfg(feature = "diagnostics")]
const L_LEAF_ONLY: usize = 3;
#[cfg(feature = "diagnostics")]
const L_GEOMETRY_ONLY: usize = 4;
#[cfg(feature = "diagnostics")]
const L_NO_GEOMETRY: usize = 5;
#[cfg(feature = "diagnostics")]
const L_UNREADABLE: usize = 6;
#[cfg(feature = "diagnostics")]
const L_TAKEN: usize = 7;
/// [`L_STRUCTURES`].. since the last report (the report takes them) and since the start.
#[cfg(feature = "diagnostics")]
static LEAVES: [[AtomicU64; 8]; 2] = [const { [const { AtomicU64::new(0) }; 8] }; 2];
/// One line for each of the first [`MISMATCHED_KEPT`] structures with a leaf whose opaque bit
/// differs from its geometry's flag, and how many of them the report has said.
#[cfg(feature = "diagnostics")]
static MISMATCHED: Mutex<(Vec<String>, usize)> = Mutex::new((Vec::new(), 0));
#[cfg(feature = "diagnostics")]
const MISMATCHED_KEPT: usize = 8;
/// A leaf count above this is taken as a header misread.
#[cfg(feature = "diagnostics")]
const MOST_LEAVES: u32 = 1 << 22;

/// Counts the opaque bits of the leaves of the dehydrated source of the rehydrate description
/// at `desc` (the `i`th of its call; `cpu` the call's array of header CPU addresses, or 0)
/// against `job`'s geometries' flags as the host build takes them (`D3D12_RAYTRACING_GEOMETRY_
/// FLAG_OPAQUE`, [`geometry`]). The console's `LeafRehydration` stores each leaf's flags byte
/// as its node's flags, and its bit 0 is the node's opaque bit.
/// Where the DLL's Rehydrate takes them: the header at
/// `cpu[i]`, else at the source (desc +0x20); its +0xC the leaf count, its +0x34 the offset of
/// the leaf arrays from the source. Leaves in groups of 2048: group g's arrays at source +
/// [+0x34] + g * 0x20000, for n leaves: the geometry index (24 bits) of leaf l at 3l, its
/// flags byte at 3n + l. Read with [`peek`]'s reader: the report's reads, not the layer's.
#[cfg(feature = "diagnostics")]
fn leaf_flags(job: &Job, desc: u64, cpu: u64, i: u64) {
    let add = |k: usize, v: u64| {
        for c in &LEAVES {
            c[k].fetch_add(v, Ordering::Relaxed);
        }
    };
    let taken = |at: u64, len: usize| crate::regions::touches_taken(at as usize, len);
    let geometry_opaque: Vec<bool> = job.geometries.iter().map(|g| g.Flags.0 & 1 != 0).collect();
    let source = peek::<u64>(desc + 0x20).unwrap_or(0);
    let header = if cpu != 0 { peek::<u64>(cpu + 8 * i).unwrap_or(0) } else { source };
    if header != 0 && taken(header, 0x38) {
        add(L_TAKEN, 1);
        return;
    }
    let Some(h) = peek::<[u32; 14]>(header) else {
        add(L_UNREADABLE, 1);
        return;
    };
    let (leaves, base) = (h[3], h[13]);
    if source == 0 || leaves > MOST_LEAVES {
        add(L_UNREADABLE, 1);
        return;
    }
    let mut bytes = Vec::new();
    let (mut opaque, mut leaf_only, mut geometry_only, mut none) = (0u64, 0u64, 0u64, 0u64);
    for g in 0..leaves.div_ceil(2048) {
        let n = (leaves - g * 2048).min(2048) as usize;
        let at = source + u64::from(base) + u64::from(g) * 0x20000;
        if taken(at, 4 * n) {
            add(L_TAKEN, 1);
            return;
        }
        bytes.resize(4 * n, 0);
        if !crate::host::read_title(at as *const u8, &mut bytes) {
            add(L_UNREADABLE, 1);
            return;
        }
        for l in 0..n {
            let geometry = u32::from_le_bytes([bytes[3 * l], bytes[3 * l + 1], bytes[3 * l + 2], 0]);
            let leaf = bytes[3 * n + l] & 1 != 0;
            opaque += u64::from(leaf);
            match geometry_opaque.get(geometry as usize) {
                None => none += 1,
                Some(&g) if g != leaf => {
                    if leaf {
                        leaf_only += 1;
                    } else {
                        geometry_only += 1;
                    }
                }
                Some(_) => {}
            }
        }
    }
    add(L_STRUCTURES, 1);
    add(L_LEAVES, u64::from(leaves));
    add(L_OPAQUE, opaque);
    add(L_LEAF_ONLY, leaf_only);
    add(L_GEOMETRY_ONLY, geometry_only);
    add(L_NO_GEOMETRY, none);
    if leaf_only + geometry_only > 0 {
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        if m.0.len() < MISMATCHED_KEPT {
            m.0.push(format!(
                "    structure {:#x}: {} geometries ({} opaque), {leaves} leaves ({opaque} opaque), {} differ from their \
                 geometry's flag: {leaf_only} leaf opaque and geometry not, {geometry_only} geometry opaque and leaf \
                 not; {none} name no geometry",
                job.dest,
                geometry_opaque.len(),
                geometry_opaque.iter().filter(|&&o| o).count(),
                leaf_only + geometry_only,
            ));
        }
    }
}

/// `f` on one of the maps above (taken after [`map`]'s lock where both are held).
#[cfg(feature = "diagnostics")]
fn with<K, V, R>(m: &Mutex<Option<HashMap<K, V>>>, f: impl FnOnce(&mut HashMap<K, V>) -> R) -> R {
    f(m.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

/// The samples of the committed hits of site `n` (ordinal, a site with a candidate body; `k`
/// its view's place in program `program`, `label` its name in the report) as report lines,
/// from the counts buffer's mapping `counts` (whose sample count it clears). Under each hit:
/// the instance it names, found by its ID among the kept top-level builds ([`find`]), and its
/// triangle checked against title memory ([`check`]); then what the layer knows of each
/// instance found.
#[cfg(feature = "diagnostics")]
fn samples(counts: *mut u32, program: usize, hash: u64, n: usize, k: usize, label: &str) -> Vec<String> {
    use larp_shader::emit::sites::{SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES};
    if n as u32 >= SAMPLE_SITES {
        return Vec::new();
    }
    let area = (SAMPLES_AT + n as u32 * SITE_SAMPLES) as usize;
    // SAFETY: the mapping holds COUNT_DWORDS dwords, the site's area among them.
    let dword = |i: usize| unsafe { counts.add(i).read_volatile() };
    let f = |w: u32| f32::from_bits(w);
    let bound = with(&BOUND_TOPS, |m| m.get(&(program, k as u32)).copied());
    let mut lines = Vec::new();
    // The instances found, with the geometry the sample names.
    let mut named: Vec<(Found, u32)> = Vec::new();
    let first = area + 1;
    let seen = dword(area);
    let records = seen.min(SAMPLES_KEPT) as usize;
    if seen > 0 {
        lines.push(format!("    {hash:016x} {label}, committed hit: {seen} lanes, the first {records}:"));
    }
    for r in 0..records {
        let w: Vec<u32> = (0..SAMPLE_DWORDS as usize).map(|i| dword(first + r * SAMPLE_DWORDS as usize + i)).collect();
        lines.push(format!(
            "      origin ({}, {}, {}) direction ({}, {}, {}) t min {} t max {}; query: t {} instance index {} ID {} \
             geometry {} primitive {} {} face",
            f(w[0]),
            f(w[1]),
            f(w[2]),
            f(w[3]),
            f(w[4]),
            f(w[5]),
            f(w[6]),
            f(w[7]),
            f(w[8]),
            w[9],
            w[10],
            w[11],
            w[12],
            if w[13] != 0 { "front" } else { "back" }
        ));
        let (index, id, geometry) = (w[9], w[10], w[11]);
        let Some(found) = find(bound, index, id) else {
            lines.push(format!("        instance index {index} ID {id}: no kept build of a top level has that ID at that index"));
            continue;
        };
        lines.push(format!("        instance index {index} ID {id}: {}; {}", found.at(), check(&found, &w)));
        if !named.iter().any(|(n, g)| n.top == found.top && n.back == found.back && n.index == index && *g == geometry) {
            named.push((found, geometry));
        }
    }
    // (a count of 0 again: the next lanes are kept)
    // SAFETY: as above.
    unsafe { counts.add(area).write_volatile(0) };
    if named.is_empty() {
        return lines;
    }
    lines.push(match bound {
        Some(top) => format!("      top level last bound to this view: {top:#x}"),
        None => "      (no top level bound to this site's view is known)".to_owned(),
    });
    for (found, geometry) in named {
        let d = found.d;
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        let rows: Vec<String> = (0..3)
            .map(|r| format!("({}, {}, {}, {})", f(d[4 * r]), f(d[4 * r + 1]), f(d[4 * r + 2]), f(d[4 * r + 3])))
            .collect();
        lines.push(format!(
            "      instance {} ({}): transform {}; ID {} mask {:#x} contribution {} flags {:#x}; bottom level {bottom:#x}",
            found.index,
            found.at(),
            rows.join(" "),
            d[12] & 0xFF_FFFF,
            d[12] >> 24,
            d[13] & 0xFF_FFFF,
            d[13] >> 24,
        ));
        let Some(m) = with(&MADE, |m| m.get(&bottom).map(|m| (m.how.clone(), m.geometries.clone()))) else {
            lines.push("        bottom level: no host structure is known at that address".to_owned());
            continue;
        };
        let m = Made { how: m.0, geometries: m.1 };
        let g = match m.geometries.get(geometry as usize) {
            Some(g) => format!(
                "geometry {geometry}: vertex format {}{} stride {} vertices {}, index format {}{} indices {}, {}, {}; in \
                 title memory: vertices at {:#x}, indices at {:#x} (format {}{}), transform {}",
                g.vertex_format,
                if g.quantised { " (decoded from the quantised format 16)" } else { "" },
                g.stride,
                g.vertices,
                g.index_format,
                if g.packed { " (decoded from the packed format)" } else { "" },
                g.indices,
                if g.transform { "a Transform3x4" } else { "no transform" },
                if g.opaque { "opaque" } else { "not opaque" },
                g.source.vertices_at,
                g.source.indices_at,
                g.source.index_format,
                if g.source.swap { ", corners 0 and 2 swapped" } else { "" },
                if g.source.transform_at != 0 { format!("at {:#x}", g.source.transform_at) } else { "none".to_owned() },
            ),
            None => format!("geometry {geometry}: not among them"),
        };
        lines.push(format!("        bottom level: {}, {} geometries; {g}", m.how, m.geometries.len()));
    }
    lines
}

/// A sample's instance as a kept top-level build describes it.
#[cfg(feature = "diagnostics")]
struct Found {
    top: u64,
    /// Builds before the top level's last (0: the last).
    back: usize,
    /// Of the top level's kept builds, those with the sample's ID at that index.
    with_id: usize,
    /// Those all describe the instance alike, so which of them the sample saw does not matter.
    alike: bool,
    kept: usize,
    index: u32,
    /// The top level is the one last bound to the sample's view.
    bound: bool,
    /// The instance's description as that build read it.
    d: [u32; 16],
}

#[cfg(feature = "diagnostics")]
impl Found {
    /// Which build it is, for the report.
    fn at(&self) -> String {
        format!(
            "{} of top level {:#x}{} ({} of its {} kept builds have that ID there{})",
            if self.back == 0 { "the last build".to_owned() } else { format!("{} builds before the last", self.back) },
            self.top,
            if self.bound { "" } else { ", not the one last bound to this view" },
            self.with_id,
            self.kept,
            if self.with_id < 2 {
                ""
            } else if self.alike {
                ", all with the same description"
            } else {
                ", not all with the same description"
            },
        )
    }
}

/// The latest kept build with instance ID `id` at instance index `index`: among the builds of
/// the top level last bound to the view (`bound`) first, then among the other top levels'.
#[cfg(feature = "diagnostics")]
fn find(bound: Option<u64>, index: u32, id: u32) -> Option<Found> {
    with(&TOPS, |m| {
        let mut others: Vec<u64> = m.keys().copied().filter(|&t| Some(t) != bound).collect();
        others.sort_unstable();
        bound.into_iter().chain(others).find_map(|top| {
            let builds = m.get(&top)?;
            let at = |b: &Arc<Vec<[u32; 16]>>| b.get(index as usize).filter(|d| d[12] & 0xFF_FFFF == id).copied();
            let (back, d) = builds.iter().enumerate().find_map(|(i, b)| at(b).map(|d| (i, d)))?;
            Some(Found {
                top,
                back,
                with_id: builds.iter().filter(|b| at(*b).is_some()).count(),
                alike: builds.iter().filter_map(at).all(|other| other == d),
                kept: builds.len(),
                index,
                bound: Some(top) == bound,
                d,
            })
        })
    })
}

/// A query hit's triangle (sample record `w`) read from title memory, placed by its geometry's
/// Transform3x4 and by the found instance's transform, and the sample's ray intersected with
/// it on the CPU in double precision, beside the query's t and face. Title memory now is not
/// necessarily what the build read (a structure may have been rebuilt since, or its buffers
/// reused); the bottom level's geometries are those of its last build.
#[cfg(feature = "diagnostics")]
fn check(found: &Found, w: &[u32]) -> String {
    let f = |i: usize| f64::from(f32::from_bits(w[i]));
    let (geometry, primitive) = (w[11], w[12]);
    let bottom = u64::from(found.d[14]) | u64::from(found.d[15]) << 32;
    let source = with(&MADE, |m| m.get(&bottom).map(|m| m.geometries.get(geometry as usize).map(|g| g.source)));
    let source = match source {
        None => return format!("triangle: no host structure is known at the bottom level's address {bottom:#x}"),
        Some(None) => return format!("triangle: geometry {geometry} is not among the bottom level's"),
        Some(Some(s)) => s,
    };
    let (indices, v) = match triangle(&source, primitive) {
        Ok(t) => t,
        Err(e) => return format!("triangle (geometry {geometry} primitive {primitive}): {e}"),
    };
    let instance: [f64; 12] = std::array::from_fn(|i| f64::from(f32::from_bits(found.d[i])));
    let world = v.map(|p| apply(&instance, p));
    let (o, d, t_min, t_max) = ([f(0), f(1), f(2)], [f(3), f(4), f(5)], f(6), f(7));
    let cpu = match intersect(o, d, world) {
        None => "no intersection".to_owned(),
        Some((t, b1, b2, clockwise)) => {
            // D3D12 decides the face in object space: an instance transform that mirrors does
            // not turn it round; the instance flag TRIANGLE_FRONT_COUNTERCLOCKWISE (0x2) does.
            let front = clockwise ^ (det3(&instance) < 0.0) ^ (found.d[13] >> 24 & 2 != 0);
            format!(
                "t {t:.6}{} (barycentrics {b1:.4}, {b2:.4}) {} face",
                if t < t_min || t > t_max { ", outside t min..t max" } else { "" },
                if front { "front" } else { "back" }
            )
        }
    };
    let p = |p: [f64; 3]| format!("({:.4}, {:.4}, {:.4})", p[0], p[1], p[2]);
    format!(
        "triangle (geometry {geometry} primitive {primitive}, indices {} {} {}; world-space vertices from title memory \
         as it holds them now) {} {} {}; CPU: {cpu}; query: t {} {} face",
        indices[0],
        indices[1],
        indices[2],
        p(world[0]),
        p(world[1]),
        p(world[2]),
        f32::from_bits(w[8]),
        if w[13] != 0 { "front" } else { "back" },
    )
}

/// Reads a `T` of title memory for the report, with no count of a read inside a buffer the
/// card owns: the count is of the layer's reads, and this one is the report's.
#[cfg(feature = "diagnostics")]
fn peek<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title(at as *const u8, bytes).then_some(v)
}

/// Triangle `p` of a geometry from title memory: its three indices and its vertices in the
/// bottom level's space (the geometry's Transform3x4 applied), or what failed.
#[cfg(feature = "diagnostics")]
fn triangle(s: &Source, p: u32) -> Result<([u32; 3], [[f64; 3]; 3]), String> {
    let triangles = if s.index_format == 0 { s.vertices / 3 } else { s.indices / 3 };
    if p >= triangles {
        return Err(format!("primitive {p} is past the geometry's {triangles} triangles"));
    }
    let unreadable = |at: u64| format!("indices at {at:#x} not readable");
    let i: [u32; 3] = match s.index_format {
        0 => [3 * p, 3 * p + 1, 3 * p + 2],
        57 => {
            let at = s.indices_at + 6 * u64::from(p);
            peek::<[u16; 3]>(at).ok_or_else(|| unreadable(at))?.map(u32::from)
        }
        42 => {
            let at = s.indices_at + 12 * u64::from(p);
            peek::<[u32; 3]>(at).ok_or_else(|| unreadable(at))?
        }
        53 => packed(s, p)?,
        other => return Err(format!("index format {other} not decoded")),
    };
    if component(s.vertex_format).is_none() {
        return Err(format!("vertex format {} not decoded", s.vertex_format));
    }
    // Format 16: its header, before the vertices ([`POSITIONS`]).
    let header = if s.vertex_format == 16 {
        let at = s.vertices_at.saturating_sub(HEADER);
        Some(peek::<[u32; 8]>(at).ok_or_else(|| format!("the format 16 header at {at:#x} not readable"))?)
    } else {
        None
    };
    let mut v = [[0.0; 3]; 3];
    for (c, &x) in i.iter().enumerate() {
        if x >= s.vertices {
            return Err(format!("indices {i:?}: {x} is past the geometry's {} vertices", s.vertices));
        }
        let at = s.vertices_at + s.stride * u64::from(x);
        let mut b = [0u8; 12];
        if at == 0 || !crate::host::read_title(at as *const u8, &mut b[..vertex_bytes(s.vertex_format) as usize]) {
            return Err(format!("indices {i:?}: vertex {x} at {at:#x} not readable"));
        }
        v[c] = match &header {
            Some(h) => {
                let d = |k: usize| u32::from_le_bytes([b[4 * k], b[4 * k + 1], b[4 * k + 2], b[4 * k + 3]]);
                quantised(h, d(0), d(1))
            }
            None => position(s.vertex_format, &b)
                .ok_or_else(|| format!("vertex format {} not decoded", s.vertex_format))?,
        };
    }
    if s.transform_at != 0 {
        let t = peek::<[f32; 12]>(s.transform_at)
            .ok_or_else(|| format!("the Transform3x4 at {:#x} not readable", s.transform_at))?;
        let m = t.map(f64::from);
        v = v.map(|x| apply(&m, x));
    }
    Ok((i, v))
}

/// Triangle `p` of a packed index buffer (format 53) from title memory, decoded as [`DECODE`]
/// decodes it, with the corner swap.
#[cfg(feature = "diagnostics")]
fn packed(s: &Source, p: u32) -> Result<[u32; 3], String> {
    let ib = s.indices_at;
    let unreadable = |at: u64| format!("packed indices: {at:#x} not readable");
    let [head, words] = peek::<[u32; 2]>(ib).ok_or_else(|| unreadable(ib))?;
    if p >= words {
        return Err(format!(
            "primitive {p} is past the packed buffer's {words} triangle dwords (decoded as 0 0 0, an inactive triangle)"
        ));
    }
    let first = ib + 12 + 16 * u64::from(head & 0x1_FFFF);
    let tri_at = first + 4 * u64::from(p);
    let tri = peek::<u32>(tri_at).ok_or_else(|| unreadable(tri_at))?;
    let record_at = ib + 12 + 16 * u64::from(tri >> 21);
    let record = peek::<[u32; 2]>(record_at).ok_or_else(|| unreadable(record_at))?;
    let base = u64::from((((record[0] >> 14) & 1) << 16) | (record[1] & 0xFFFF));
    let at = first + 4 * u64::from(words);
    let mut c = [tri & 0x7F, (tri >> 7) & 0x7F, (tri >> 14) & 0x7F];
    if s.swap {
        c.swap(0, 2);
    }
    let mut i = [0u32; 3];
    for (k, corner) in c.into_iter().enumerate() {
        let a = at + 2 * (base + u64::from(corner));
        i[k] = u32::from(peek::<u16>(a).ok_or_else(|| unreadable(a))?);
    }
    Ok(i)
}

/// A vertex position of a format [`component`] takes but 16 ([`quantised`]), from its bytes: x,
/// y, z, with D3D12's third component 0 for a two-component format (a fourth is not read).
#[cfg(feature = "diagnostics")]
fn position(format: u32, b: &[u8; 12]) -> Option<[f64; 3]> {
    let u16at = |i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let float = |i: usize| f64::from(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]));
    let float16 = |i: usize| half(u16at(i));
    let unorm16 = |i: usize| f64::from(u16at(i)) / 65535.0;
    let snorm16 = |i: usize| (f64::from(u16at(i) as i16) / 32767.0).max(-1.0);
    let unorm8 = |i: usize| f64::from(b[i]) / 255.0;
    let snorm8 = |i: usize| (f64::from(b[i] as i8) / 127.0).max(-1.0);
    let (n, c): (usize, &dyn Fn(usize) -> f64) = match format {
        6 => (3, &float),
        10 => (3, &float16),
        34 => (2, &float16),
        13 => (3, &snorm16),
        37 => (2, &snorm16),
        11 => (3, &unorm16),
        35 => (2, &unorm16),
        28 => (3, &unorm8),
        49 => (2, &unorm8),
        31 => (3, &snorm8),
        51 => (2, &snorm8),
        24 => {
            let w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            return Some([0, 10, 20].map(|s| f64::from((w >> s) & 0x3FF) / 1023.0));
        }
        _ => return None,
    };
    Some(std::array::from_fn(|i| if i < n { c(i) } else { 0.0 }))
}

/// An IEEE half.
#[cfg(feature = "diagnostics")]
fn half(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((h >> 10) & 0x1F);
    let mantissa = f64::from(h & 0x3FF);
    sign * match exponent {
        0 => mantissa * 2f64.powi(-24),
        31 if mantissa == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + mantissa / 1024.0) * 2f64.powi(e - 15),
    }
}

/// A 3x4 row-major affine transform applied to `p`.
#[cfg(feature = "diagnostics")]
fn apply(m: &[f64; 12], p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3])
}

/// The determinant of a 3x4 transform's 3x3 part.
#[cfg(feature = "diagnostics")]
fn det3(m: &[f64; 12]) -> f64 {
    dot([m[0], m[1], m[2]], cross([m[4], m[5], m[6]], [m[8], m[9], m[10]]))
}

#[cfg(feature = "diagnostics")]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(feature = "diagnostics")]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(feature = "diagnostics")]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The ray `o + t d` against triangle `v` (Moller-Trumbore): t, the barycentrics of vertices
/// 1 and 2, and whether the corners run clockwise seen along the ray (D3D12's front face, in
/// its left-handed space, before the instance's flags); `None` where the ray's line passes
/// outside the triangle or along its plane.
#[cfg(feature = "diagnostics")]
fn intersect(o: [f64; 3], d: [f64; 3], v: [[f64; 3]; 3]) -> Option<(f64, f64, f64, bool)> {
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det == 0.0 {
        return None;
    }
    let s = sub(o, v[0]);
    let b1 = dot(s, p) / det;
    let q = cross(s, e1);
    let b2 = dot(d, q) / det;
    if !(0.0..=1.0).contains(&b1) || b2 < 0.0 || b1 + b2 > 1.0 {
        return None;
    }
    // det = -d . (e1 x e2): positive when the corners run clockwise seen along d.
    Some((dot(e2, q) / det, b1, b2, det > 0.0))
}

// ---- the report ----

/// The positions' line of the report: the pool, the copies and arrays in
/// it, what was written, and what a replacement that reads positions counted
/// ([`POSITION_COUNTS_AT`], `delta` the counts buffer's dwords since the last report).
#[cfg(feature = "diagnostics")]
fn positions_report(frames: f64, delta: &[u32]) {
    let x: Vec<u64> = POS.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let per = |i: usize| x[i] as f64 / frames;
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let Some((size, used, most, copies, copy_bytes, triangles, arrays, array_bytes)) = ranges()
        .as_ref()
        .map(|p| (p.size, p.used, p.most, p.copies, p.copy_bytes, p.triangles, p.arrays, p.array_bytes))
    else {
        return;
    };
    let d = |i: u32| delta.get((POSITION_COUNTS_AT + i) as usize).copied().unwrap_or(0);
    let blocks: Vec<String> = ["site 1", "sites 2 and 5", "site 3", "sites 4 and 6"]
        .iter()
        .enumerate()
        .map(|(b, name)| {
            let b = 3 * b as u32;
            format!(
                "{name}: lanes {:.0}, with positions {:.0}, normals of length 0 {:.0}",
                f64::from(d(b)) / frames,
                f64::from(d(b + 1)) / frames,
                f64::from(d(b + 2)) / frames
            )
        })
        .collect();
    tracing::debug!(
        "  host ray tracing, vertex positions: pool {:.0} MB, {:.1} MB in use, at most {:.1} \
         MB; copies alive {copies} ({:.1} MB, {triangles} triangles), instance arrays alive {arrays} ({:.2} MB); per \
         frame: copies written {:.2} (in their own range again {:.2}) with {:.0} triangles, copies of a copy {:.2}, \
         copies refused (no room) {:.2}, instance arrays written {:.2}, arrays refused (no room: no host top level) \
         {:.2}, arrays made anew at another place for a top level that had one {:.2} (must be 0); instances whose bottom level has a copy {:.1}, whose bottom level has a host structure without one \
         {:.1}; read by replacements, lanes per frame: {}; at the facing test {:.0}, passing it {:.0}",
        mb(size),
        mb(used),
        mb(most),
        mb(copy_bytes),
        mb(array_bytes),
        per(X_WRITTEN),
        per(X_IN_PLACE),
        per(X_TRIANGLES),
        per(X_COPIED),
        per(X_REFUSED),
        per(X_ARRAYS),
        per(X_ARRAYS_REFUSED),
        per(X_ARRAYS_MOVED),
        per(X_WITH),
        per(X_WITHOUT),
        blocks.join("; "),
        f64::from(d(12)) / frames,
        f64::from(d(13)) / frames,
    );
}

/// Counter values at the last report: the sites' cells, instance misses.
#[cfg(feature = "diagnostics")]
static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// The title's failed allocations of structure memory at the last report.
#[cfg(feature = "diagnostics")]
static FAILURES_SEEN: AtomicU64 = AtomicU64::new(0);

/// Periodic 1-second hook called from `host.rs` (zero overhead when optional RT features are off).
pub(crate) fn second() {
    slim::second();
    refit_line();
    fading_advance_if_new_frame(crate::frame::current());
    demote_cold_blas_slabs();
    {
        static LAST_COLD_SIG: AtomicU64 = AtomicU64::new(0);
        let demoted = RT_COLD_BLAS_DEMOTED.load(Ordering::Relaxed);
        let promoted = RT_COLD_BLAS_PROMOTED.load(Ordering::Relaxed);
        let sig = demoted.wrapping_add(promoted.rotate_left(31));
        if sig != 0 && LAST_COLD_SIG.swap(sig, Ordering::Relaxed) != sig {
            tracing::info!(
                rt_cold_blas_demoted = demoted,
                rt_cold_blas_promoted = promoted,
                "rt::cold_blas (Stage 0)"
            );
        }
    }
    {
        static LAST_FADING_SIG: AtomicU64 = AtomicU64::new(0);
        static FADING_LOG_TICKS: AtomicU64 = AtomicU64::new(0);
        let tick = FADING_LOG_TICKS.fetch_add(1, Ordering::Relaxed);
        let (def, ov, ret, pres, live) = fading_places_summary();
        let sig = def
            .wrapping_add(ov.rotate_left(17))
            .wrapping_add(ret.rotate_left(33))
            .wrapping_add(pres.rotate_left(49));
        if tick % 10 == 0 && sig != 0 && LAST_FADING_SIG.swap(sig, Ordering::Relaxed) != sig {
            tracing::info!(
                rt_fading_deferred = def,
                rt_fading_overlap_cleared = ov,
                rt_fading_retired = ret,
                rt_fading_active_preserved = pres,
                rt_fading_live = live,
                "rt::fading_places (Stage 0)"
            );
        }
    }
    {
        static LAST_P78_SIG: AtomicU64 = AtomicU64::new(0);
        static P78_LOG_TICKS: AtomicU64 = AtomicU64::new(0);
        let tick = P78_LOG_TICKS.fetch_add(1, Ordering::Relaxed);
        let c = scene_graph::p78_stage0_counters();
        let sig = c
            .p78_retained_hits
            .wrapping_add(c.p78_retained_tlas_targets.rotate_left(13))
            .wrapping_add(c.p78_dirty_deltas.rotate_left(27))
            .wrapping_add(c.p78_static_reused.rotate_left(41))
            .wrapping_add(c.p78_soa_verify_mismatches.rotate_left(53));
        if (tick % 10 == 0 && sig != 0 && LAST_P78_SIG.swap(sig, Ordering::Relaxed) != sig)
            && let Some(msg) = scene_graph::p78_soa_telemetry()
        {
            tracing::info!("rt::p78_retained_soa (Stage 0): {msg}");
        }
    }
    {
        static LAST_TPL_LOGGED: AtomicU64 = AtomicU64::new(0);
        let st = BLAS_TEMPLATES.stats();
        let total = st.hits.saturating_add(st.misses);
        let last = LAST_TPL_LOGGED.load(Ordering::Relaxed);
        if total > 0
            && (last == 0 || total.saturating_sub(last) >= 65_536)
            && LAST_TPL_LOGGED
                .compare_exchange(last, total, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            tracing::info!(
                blas_template_hits = st.hits,
                blas_template_misses = st.misses,
                blas_template_hit_pct = st.hit_pct(),
                blas_template_evicts = st.evicts_total(),
                blas_template_evicts_collision = st.evicts_collision,
                blas_template_evicts_sem_change = st.evicts_sem_change,
                blas_template_evicts_gone = st.evicts_gone,
                blas_template_admit_rejected = st.admit_rejected,
                blas_template_admit_enabled = blas_tpl_admit_enabled(),
                blas_template_cap = st.cap,
                "rt::blas_templates (Stage 0)"
            );
        }
    }
    {
        static LAST_LIVE_SIG: AtomicU64 = AtomicU64::new(0);
        static LIVE_LOG_TICKS: AtomicU64 = AtomicU64::new(0);
        let tick = LIVE_LOG_TICKS.fetch_add(1, Ordering::Relaxed);
        let (dirty_pages, full_rebuilds) = live_table_page_stats();
        let slot_pages = LIVE_TABLE_SLOT_PAGES.load(Ordering::Relaxed);
        let (pages_upd, pages_skip) = live_page_stats();
        let borrows = RT_IDLE_SLAB_BORROWS.load(Ordering::Relaxed);
        let sig = dirty_pages
            .wrapping_add(slot_pages.rotate_left(13))
            .wrapping_add(full_rebuilds.rotate_left(25))
            .wrapping_add(pages_upd.rotate_left(37))
            .wrapping_add(borrows.rotate_left(49));
        if tick % 10 == 0 && sig != 0 && LAST_LIVE_SIG.swap(sig, Ordering::Relaxed) != sig {
            tracing::info!(
                rt_live_table_dirty_pages = dirty_pages,
                rt_live_table_slot_pages = slot_pages,
                rt_live_table_full_rebuilds = full_rebuilds,
                rt_live_pages_updated = pages_upd,
                rt_live_pages_skipped_clean = pages_skip,
                rt_idle_slab_borrows = borrows,
                "rt::live_tables (Stage 0)"
            );
        }
    }
    {
        static LAST_BB_SIG: AtomicU64 = AtomicU64::new(0);
        static BB_LOG_TICKS: AtomicU64 = AtomicU64::new(0);
        let tick = BB_LOG_TICKS.fetch_add(1, Ordering::Relaxed);
        let (batches, items, fallbacks, default_calls, multislice, zero_stall) = build_b::stage0_stats();
        let sig = batches
            .wrapping_add(items.rotate_left(11))
            .wrapping_add(fallbacks.rotate_left(23))
            .wrapping_add(default_calls.rotate_left(35))
            .wrapping_add(multislice.rotate_left(47));
        if tick % 10 == 0 && sig != 0 && LAST_BB_SIG.swap(sig, Ordering::Relaxed) != sig {
            tracing::info!(
                rt_build_b_batches = batches,
                rt_build_b_items = items,
                rt_build_b_fallbacks = fallbacks,
                rt_build_b_default_indirect_calls = default_calls,
                rt_build_b_multislice_batches = multislice,
                rt_build_b_zero_stall_copies = zero_stall,
                "rt::build_b (Stage 0)"
            );
        }
    }
    if omm::device_ok() || omm::tier0_enabled() {
        static LAST_OMM_SIG: AtomicU64 = AtomicU64::new(0);
        static OMM_LOG_TICKS: AtomicU64 = AtomicU64::new(0);
        static LOGGED_T0_CHECKED: std::sync::Once = std::sync::Once::new();
        static LOGGED_HW_OMM_ACTIVE: std::sync::Once = std::sync::Once::new();
        let tick = OMM_LOG_TICKS.fetch_add(1, Ordering::Relaxed);
        let (t0_chk, t0_prom, t0_kept, t0_blk) = omm::tier0_counts();
        let t0_synced = omm::tier0_hit_records_synced();
        let linked = omm::linked();
        let per_tri = omm::per_tri_omm_built();
        let (sources, _, _, _) = omm::vertex_source_counts();
        let sources = sources as u64;
        let (m_chk, m_hit, m_no_src, m_span_uv, m_guard, m_fit, m_enrolled) = omm::match_stage0_counts();
        let (hr_cap, hr_res, hr_rej, hr_miss, hr_xform) = omm::hitrec_stage0_counts();
        let cur = linked
            .wrapping_add(per_tri.rotate_left(9))
            .wrapping_add(sources.rotate_left(13))
            .wrapping_add(t0_chk.rotate_left(17))
            .wrapping_add(t0_prom.rotate_left(29))
            .wrapping_add(t0_synced.rotate_left(37))
            .wrapping_add(t0_kept.rotate_left(45))
            .wrapping_add(t0_blk.rotate_left(53))
            .wrapping_add(m_chk.rotate_left(5))
            .wrapping_add(m_hit.rotate_left(11))
            .wrapping_add(m_no_src.rotate_left(19))
            .wrapping_add(m_span_uv.rotate_left(23))
            .wrapping_add(m_guard.rotate_left(31))
            .wrapping_add(m_fit.rotate_left(41))
            .wrapping_add(m_enrolled.rotate_left(47))
            .wrapping_add(hr_cap.rotate_left(3))
            .wrapping_add(hr_res.rotate_left(7))
            .wrapping_add(hr_rej.rotate_left(15))
            .wrapping_add(hr_miss.rotate_left(21))
            .wrapping_add(hr_xform.rotate_left(27));
        if cur != 0 && LAST_OMM_SIG.swap(cur, Ordering::Relaxed) != cur {
            let line = omm::summary();
            let prefer_sm610 = prefer_sm610_translation(
                crate::posfetch::on(),
                TIER.load(Ordering::Relaxed) as i32,
                crate::posfetch::skip_copies(),
            );
            let mut logged_info = false;
            if t0_chk > 0 || t0_synced > 0 || t0_prom > 0 || t0_kept > 0 {
                LOGGED_T0_CHECKED.call_once(|| {
                    tracing::info!(
                        omm_format = omm::omm_format_name(),
                        ser_hint_only = indirect_rays::SER_HINT_ONLY,
                        ptlas_active = ptlas::active(),
                        prefer_sm610,
                        tier0_promoted = t0_prom,
                        tier0_geom_promoted = t0_prom,
                        tier0_hit_records_synced = t0_synced,
                        tier0_non_opaque_kept = t0_kept,
                        "rt::omm (Stage 0): {line}"
                    );
                    logged_info = true;
                });
            }
            if linked > 0 || per_tri > 0 || sources > 0 || hr_cap > 0 || hr_res > 0 {
                LOGGED_HW_OMM_ACTIVE.call_once(|| {
                    tracing::info!(
                        omm_format = omm::omm_format_name(),
                        ser_hint_only = indirect_rays::SER_HINT_ONLY,
                        ptlas_active = ptlas::active(),
                        prefer_sm610,
                        omm_sources = sources,
                        omm_linked = linked,
                        per_tri_omm_built = per_tri,
                        omm_hitrec_table_captured = hr_cap,
                        omm_hitrec_resolved = hr_res,
                        omm_hitrec_rejected_flags = hr_rej,
                        omm_hitrec_missing_view = hr_miss,
                        omm_hitrec_needs_uv_xform = hr_xform,
                        "rt::omm (Stage 0 hw-active): {line}"
                    );
                    logged_info = true;
                });
            }
            if !logged_info && tick % 10 == 0 {
                tracing::info!(
                    omm_format = omm::omm_format_name(),
                    ser_hint_only = indirect_rays::SER_HINT_ONLY,
                    ptlas_active = ptlas::active(),
                    prefer_sm610,
                    "rt::omm (Stage 0): {line}"
                );
            }
            tracing::debug!("rt::omm: {line}");
        }
    }
    {
        static LAST_MEGA_SIG: AtomicU64 = AtomicU64::new(0);
        static LOGGED_MEGA: std::sync::Once = std::sync::Once::new();
        let (bd, bi, rf) = megakernel::telemetry();
        let cur = bd.wrapping_add(bi.rotate_left(19)).wrapping_add(rf.rotate_left(37));
        if cur != 0 && LAST_MEGA_SIG.swap(cur, Ordering::Relaxed) != cur {
            let line = megakernel::summary();
            LOGGED_MEGA.call_once(|| {
                tracing::info!("rt::megakernel (Stage 0): {line}");
            });
            tracing::debug!("rt::megakernel: {line}");
        }
    }
}

/// The report's lines (diagnostics): what the hooks built, refused and bound, and the counts
/// of the sites with a candidate body.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    wait_async_record_all();
    cache::log(frames);
    if let Some(msg) = scene_graph::p78_soa_telemetry() {
        tracing::info!("rt::p78_retained_soa (shutdown): {msg}");
    }
    {
        let (def, ov, ret, pres, live) = fading_places_summary();
        if def > 0 || ov > 0 || ret > 0 || pres > 0 {
            tracing::info!(
                rt_fading_deferred = def,
                rt_fading_overlap_cleared = ov,
                rt_fading_retired = ret,
                rt_fading_active_preserved = pres,
                rt_fading_live = live,
                "rt::fading_places (shutdown)"
            );
        }
    }
    let (tier0_promoted, tier0_hit_records_synced, tier0_non_opaque_kept) =
        omm::tier0_stage0_counts();
    if tier0_promoted > 0 || tier0_hit_records_synced > 0 || tier0_non_opaque_kept > 0 {
        tracing::info!(
            tier0_promoted,
            tier0_geom_promoted = tier0_promoted,
            tier0_hit_records_synced,
            tier0_non_opaque_kept,
            "rt::omm (shutdown): {}",
            omm::summary()
        );
    }
    let c: Vec<u64> = C.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let pc: Vec<Vec<u64>> = P.iter().map(|p| p.iter().map(|v| v.swap(0, Ordering::Relaxed)).collect()).collect();
    let declared = std::mem::take(&mut *DECLARED.lock().unwrap_or_else(|e| e.into_inner()));
    let per = |i: usize| c[i] as f64 / frames;
    let tier = TIER.load(Ordering::Relaxed);
    let Some(ready) = made() else {
        tracing::debug!(
            "  host ray tracing: not running (builder hooked {}, tier {}.{}); prebuilds answered by the console \
             library per frame {:.2}",
            crate::bvh::hooked(),
            tier / 10,
            tier % 10,
            per(C_PREBUILD_CONSOLE),
        );
        return;
    };
    let (alive, bytes, tops) = map_read().as_ref().map_or((0, 0, 0), |m| {
        (m.len(), m.values().map(|s| s.size).sum::<u64>(), m.values().filter(|s| s.top).count())
    });
    let refused: Vec<String> = Refusal::ALL
        .iter()
        .enumerate()
        .filter(|(i, _)| c[C_REFUSED + i] > 0)
        .map(|(i, r)| format!("{} {:.2}", r.name(), per(C_REFUSED + i)))
        .collect();
    // SAFETY: the counts buffer's mapping, COUNTS_DWORDS dwords; shaders add to it while it
    // is read (a count may be one behind).
    let now: Vec<u32> = unsafe {
        std::slice::from_raw_parts(ready.counts_data as *const u32, COUNTS_DWORDS as usize).to_vec()
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.len() != now.len() {
        *last = vec![0; now.len()];
    }
    let delta: Vec<u32> = now.iter().zip(last.iter()).map(|(n, l)| n.wrapping_sub(*l)).collect();
    *last = now;
    let misses = delta[larp_shader::emit::sites::RT_COUNTS as usize]
        .wrapping_add(scene_graph::take_diag_misses());
    let leaves: Vec<u64> = LEAVES[0].iter().map(|v| v.swap(0, Ordering::Relaxed)).collect();
    let all: Vec<u64> = LEAVES[1].iter().map(|v| v.load(Ordering::Relaxed)).collect();
    let lp = |k: usize| format!("{:.1} ({})", leaves[k] as f64 / frames, all[k]);
    tracing::debug!(
        "  host ray tracing (tier {}.{}), per frame: builds {:.2}, updates {:.2}, top-level builds \
         {:.2} (the table of the bottom levels made again {:.2} times), rehydrates {:.2}, copies {:.2}, rehydrates in the range of the structure they replace {:.2}, packed index buffers decoded {:.2} (cached {:.2}), quantised \
         (format 16) geometries decoded {:.2} with {:.0} vertices; updates without a structure (full builds) {:.2}, \
         updates unsized {:.2}, copies without a source {:.2}; refused: {}; instances naming no host structure {:.1}; structures alive \
         {alive} ({tops} top levels), {:.1} MB; the layer's scratch (rehydrates) at most {:.1} MB a call; frees {:.2} of a structure, {:.2} \
         of other memory; no buffer {:.2}, not one of our lists {:.2}; rehydrated leaves' opaque bit against \
         their geometry's flag, per frame (since the start): structures read {}, leaves {}, opaque {}, differing \
         {} of which leaf opaque and geometry not {} and geometry opaque and leaf not {}, naming no geometry {}; \
         structures not read: unreadable {}, in a buffer the card owns {}",
        tier / 10,
        tier % 10,
        per(C_BUILDS),
        per(C_UPDATES),
        per(C_TOPS),
        TABLES.swap(0, Ordering::Relaxed) as f64 / frames,
        per(C_REHYDRATES),
        per(C_COPIES),
        per(C_IN_PLACE),
        per(C_DECODED),
        per(C_DECODED_CACHED),
        per(C_POSITIONS),
        per(C_POSITION_VERTICES),
        per(C_UPDATE_WITHOUT),
        per(C_UPDATE_UNSIZED),
        per(C_COPY_WITHOUT),
        if refused.is_empty() { "none".to_owned() } else { refused.join(", ") },
        f64::from(misses) / frames,
        bytes as f64 / (1 << 20) as f64,
        SCRATCH_MOST.load(Ordering::Relaxed) as f64 / (1 << 20) as f64,
        per(C_FREED),
        per(C_FREED_OTHER),
        per(C_NO_MEMORY),
        per(C_NO_LIST),
        lp(L_STRUCTURES),
        lp(L_LEAVES),
        lp(L_OPAQUE),
        format!(
            "{:.1} ({})",
            (leaves[L_LEAF_ONLY] + leaves[L_GEOMETRY_ONLY]) as f64 / frames,
            all[L_LEAF_ONLY] + all[L_GEOMETRY_ONLY]
        ),
        lp(L_LEAF_ONLY),
        lp(L_GEOMETRY_ONLY),
        lp(L_NO_GEOMETRY),
        lp(L_UNREADABLE),
        lp(L_TAKEN),
    );
    {
        let (leases, leased, slabs, slab_bytes, own) = slab_counts();
        let (st_leases, st_leased, st_slabs, st_slab_bytes, st_own) = staging_slab_counts();
        let (dec_entries, dec_used, dec_slabs, dec_cap) = decode_slab_counts();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let sub_hit = SUBSET_STATS[0].swap(0, Ordering::Relaxed);
        let sub_none = SUBSET_STATS[1].swap(0, Ordering::Relaxed);
        let sub_miss = SUBSET_STATS[2].swap(0, Ordering::Relaxed);
        let sub_ent = SUBSET_STATS[3].swap(0, Ordering::Relaxed);
        let top_detail: Vec<String> = map_read().as_ref().map_or_else(Vec::new, |m| {
            m.iter()
                .filter(|(_, s)| s.top)
                .map(|(&addr, s)| {
                    let nl = s.holds.as_deref().map_or(0, Holds::lease_count);
                    let ns = s.holds.as_deref().map_or(0, Holds::span_count);
                    let nr = s.ranges.as_ref().map_or(0, |r| r.len())
                        + s.holds.as_deref().map_or(0, Holds::chunk_range_count);
                    format!("{addr:#x}(leases={nl},spans={ns},ranges={nr})")
                })
                .collect()
        });
        tracing::debug!(
            "  host ray tracing, prebuilt structures (rehydrated, ended with their memory): ranges held {leases} ({:.1} MB) \
             in {slabs} buffers of the layer's ({:.1} MB; of them {own} of one structure); per frame: buffers made \
             {:.2}, released {:.2}; structures ended with their memory {:.2} (of them in no such buffer {:.2}); \
             rehydrates at an address where a structure stands {:.2} (dedup_skip {:.2}); instances of top-level builds naming a \
             structure ended with its memory {:.2} (must be 0); cached decode slices {dec_entries} ({:.2}/{:.2} MB in {dec_slabs} slabs); tlas_subset hit={sub_hit} fb_none={sub_none} fb_miss={sub_miss} avg_blas={:.1}; tops=[{}]; staging ranges {st_leases} ({:.1} MB) in {st_slabs} slabs ({:.1} MB; own {st_own})",
            mb(leased),
            mb(slab_bytes),
            per(C_SLABS_MADE),
            per(C_SLABS_RELEASED),
            per(C_ENDED_WITH_MEMORY),
            per(C_ENDED_UNLEASED),
            per(C_REHYDRATE_OVER),
            per(C_REHYDRATE_DEDUP_SKIP),
            per(C_NAMED_ENDED),
            mb(dec_used),
            mb(dec_cap),
            if sub_hit > 0 { sub_ent as f64 / sub_hit as f64 } else { 0.0 },
            top_detail.join(", "),
            mb(st_leased),
            mb(st_slab_bytes),
        );
    }
    {
        let t: [u64; 3] = std::array::from_fn(|i| TRANSFORM_CHECK[i].swap(0, Ordering::Relaxed));
        let check = format!(
            "checked at the list's submission: the same as at the call {:.1}, changed since the call {:.1} (must be \
             0), not readable {:.1}",
            t[T_SAME] as f64 / frames,
            t[T_CHANGED] as f64 / frames,
            t[T_UNREADABLE] as f64 / frames
        );
        tracing::debug!(
            "  host ray tracing, geometry transforms per frame: {:.1} put in the lists' upload memory as the title's \
             bytes at its build and rehydrate calls ({:.1} KB); {check}",
            per(C_TRANSFORMS),
            per(C_TRANSFORMS) * 48.0 / 1024.0,
        );
    }
    let (rt_live_pages_updated, rt_live_pages_skipped_clean) = live_page_stats();
    let (rt_live_table_dirty_pages, rt_live_table_full_rebuilds) = live_table_page_stats();
    tracing::debug!(
        "  host ray tracing, OMM/Tier-0 & hygiene (since start): {}; {}; skipped_bottoms={} tlas_guard_barriers={} late_rows={} unresolved_rows={} build_batch_barriers={} rt_live_pages_updated={} rt_live_pages_skipped_clean={} rt_live_table_dirty_pages={} rt_live_table_full_rebuilds={}",
        omm::summary(),
        megakernel::summary(),
        SKIPPED_BOTTOMS.load(Ordering::Relaxed),
        TLAS_GUARD_BARRIERS.load(Ordering::Relaxed),
        C_LATE_ROWS.load(Ordering::Relaxed),
        C_UNRESOLVED_ROWS.load(Ordering::Relaxed),
        C_BUILD_BATCH_BARRIERS.load(Ordering::Relaxed),
        rt_live_pages_updated,
        rt_live_pages_skipped_clean,
        rt_live_table_dirty_pages,
        rt_live_table_full_rebuilds,
    );
    let [host_slots, empty_slots, retired, run, unready, dispatches, none_shown] = heap_counts();
    tracing::debug!(
        "  host ray tracing: structures in view-heap slots (since the start): slots showing a host top level \
         {host_slots}, the empty one {empty_slots}; made while the host side was not ready {unready}; remakes after \
         a build retired {retired}, run {run}; dispatches of programs that pick structures from the heap \
         {dispatches}, with no slot showing one {none_shown}"
    );
    {
        let mut unbuilt = std::mem::take(&mut *UNBUILT.lock().unwrap_or_else(|e| e.into_inner()));
        unbuilt.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let walks = {
            let text: Vec<String> = unbuilt.iter().map(|u| format!("{} {:.2}", u.0, u.1 as f64 / frames)).collect();
            if text.is_empty() { "none".to_owned() } else { text.join(", ") }
        };
        let mb = |i: usize| c[i] as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, the title's calls per frame: builds {:.2}, rehydrates {:.2}, copies {:.2}; \
             compaction copies {:.2} \
             ({:.2} MB compacted to {:.2} MB over these frames), compaction copies made as clones: source without \
             ALLOW_COMPACTION {:.2}, its compacted size not read back yet {:.2}; updates of a structure whose update \
             before left another compacted size than its build's {:.2} (taken to be 0); copies of another mode {:.2}; the \
             title's asks for a compacted size {:.2}, given (copied into its readback) {:.2}, not given: structure \
             without ALLOW_COMPACTION {:.2}, no post-build buffer {:.2}, destination with no copy the title reads \
             {:.2}, the rest (no host structure built) {:.2}; asks of another type {:.2}; dispatches of programs \
             that walk the console's structures, which nothing builds: {}",
            per(C_CALL_BUILDS),
            per(C_CALL_REHYDRATES),
            per(C_CALL_COPIES),
            per(C_COMPACTED),
            mb(C_COMPACTED_FROM),
            mb(C_COMPACTED_TO),
            per(C_COMPACT_UNFLAGGED),
            per(C_COMPACT_UNREAD),
            per(C_UPDATE_RESIZED),
            per(C_COPY_OTHER_MODE),
            per(C_POST_ASKED),
            per(C_POST_GIVEN),
            per(C_POST_UNFLAGGED),
            per(C_POST_NO_BUFFER),
            per(C_POST_NO_COPY),
            c[C_POST_ASKED]
                .saturating_sub(c[C_POST_GIVEN] + c[C_POST_UNFLAGGED] + c[C_POST_NO_BUFFER] + c[C_POST_NO_COPY])
                as f64
                / frames,
            per(C_POST_OTHER_TYPE),
            walks,
        );
    }
    {
        let zero: Vec<String> = Refusal::ALL
            .iter()
            .enumerate()
            .filter(|(i, _)| c[C_PREBUILD_ZERO + i] > 0)
            .map(|(i, r)| format!("{} {:.2}", r.name(), per(C_PREBUILD_ZERO + i)))
            .collect();
        tracing::debug!(
            "  host ray tracing, the title's prebuilds per frame: answered with the host's sizes, bottom levels \
             {:.2}, top levels {:.2}; answered 0 (the title allocates and builds nothing): {}; by the console \
             library {:.2}; with a stream description {:.2}",
            per(C_PREBUILD_BOTTOM),
            per(C_PREBUILD_TOP),
            if zero.is_empty() { "none".to_owned() } else { zero.join(", ") },
            per(C_PREBUILD_CONSOLE),
            per(C_PREBUILD_STREAM),
        );
    }
    {
        let (arena, arena_bytes, other, other_bytes) = block_counts();
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let failed = crate::bvh::alloc_failures();
        let failed_delta = failed.map(|n| n.saturating_sub(FAILURES_SEEN.swap(n, Ordering::Relaxed)));
        tracing::debug!(
            "  host ray tracing, the title's structure memory (host buffers named by their card address): blocks \
             alive, the arena's {arena} ({:.1} MB), the others' (top levels, cube, quad) {other} ({:.1} MB); per \
             frame: blocks made {:.2}, released {:.2}, made by the title's function for want of a buffer {:.2}; \
             builds and copies refused: the host's size larger than the range the title gave {:.2} (must be 0), at an \
             address in no range the title handed out {:.2}; frees of an address neither a range of the arena nor \
             a block {:.2}; structure buffers kept aside for meeting streamed memory's range {:.2}, met it when it \
             was reserved {} (must be 0); the title's failed allocations {}; builds refused for their scratch in \
             the title's buffer: none named {:.2}, not memory the card owns {:.2}, smaller than the host's need \
             {:.2}, a host address not on 256 bytes {:.2} (all must be 0)",
            mb(arena_bytes),
            mb(other_bytes),
            per(C_BLOCKS_MADE),
            per(C_BLOCKS_RELEASED),
            per(C_BLOCKS_TITLE),
            per(C_LARGER),
            per(C_UNPLACED),
            per(C_FREED_NEITHER),
            per(C_ASIDE),
            MET_AT_OPEN.load(Ordering::Relaxed),
            match (failed, failed_delta) {
                (Some(n), Some(d)) => format!("{:.2} per frame ({n} since the start)", d as f64 / frames),
                _ => "not known for this build".to_owned(),
            },
            per(C_SCRATCH_NONE),
            per(C_SCRATCH_NOT_OWNED),
            per(C_SCRATCH_SHORT),
            per(C_SCRATCH_UNALIGNED),
        );
    }
    for (class, what) in [(Class::Positions, "the positions' pool"), (Class::Structures, "blocks of the title's structure memory")] {
        let n = crate::sparse::counts(class);
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        tracing::debug!(
            "  host ray tracing, {what} as reserved buffers mapped where they are used (tiled resources tier {}): \
             reserved buffers alive {} ({:.1} MB reserved, {:.1} MB with memory, {} chunks mapped); per frame: \
             chunks mapped {:.2}, unmapped {:.2}; since the start: spans refused for want of heap memory {} (must \
             be 0), buffers made whole in place of reserved ones {}",
            n.tier,
            n.buffers,
            mb(n.reserved),
            mb(n.held),
            n.mapped,
            n.maps as f64 / frames,
            n.unmaps as f64 / frames,
            n.refused,
            n.whole,
        );
    }
    positions_report(frames, &delta);
    {
        let mut m = MISMATCHED.lock().unwrap_or_else(|e| e.into_inner());
        let said = m.1;
        if m.0.len() > said {
            tracing::debug!(
                "  host ray tracing, rehydrated structures whose leaves' opaque bit differs from their geometry's \
                 flag (the first {MISMATCHED_KEPT}):\n{}",
                m.0[said..].join("\n")
            );
            m.1 = m.0.len();
        }
    }
    // Per program: its bindings, then each site's agreement.
    let mut programs = Vec::new();
    let mut examples: Vec<String> = Vec::new();
    for (k, n) in pc.iter().enumerate() {
        let Some(hash) = larp_shader::emit::sites::program_hash(k) else { break };
        let mut sites = Vec::new();
        for s in 0..larp_shader::emit::sites::sites_listed() {
            let Some((h, site, of, entry)) = larp_shader::emit::sites::counter_site(s) else { break };
            if h != hash {
                continue;
            }
            // Numbered from 1, as the design numbers them, with the entry offset.
            let label = format!("site {} of {of} (E {entry:#x})", site + 1);
            let cell = |i: usize| delta.get(4 * s + i).copied().unwrap_or(0);
            // (a site without a candidate body counts nothing)
            if !larp_shader::emit::sites::has_body(s) {
                continue;
            }
            // The structure slot the site's view is bound at (`structure` keys by it).
            let view = larp_shader::emit::sites::view_slot(s as u32).unwrap_or(0) as usize;
            // (lanes traced, candidates, commits, committed hits)
            let lanes = cell(0);
            if lanes == 0 {
                continue;
            }
            let per = |i: usize| f64::from(cell(i)) / f64::from(lanes);
            sites.push(format!(
                "{label} (candidate body): {lanes} lanes traced, {} candidates ({:.2} per lane), {} commits ({:.2} per lane), committed hits {:.2}%",
                cell(1),
                per(1),
                cell(2),
                per(2),
                100.0 * per(3)
            ));
            examples.extend(samples(ready.counts_data as *mut u32, k, hash, s, view, &label));
        }
        if n.iter().all(|&v| v == 0) && sites.is_empty() {
            continue;
        }
        let per = |i: usize| n[i] as f64 / frames;
        programs.push(format!(
            "{hash:016x}: structure views bound to a host top level {:.2}, to the empty one {:.2}, dispatches \
             dropped before the host side was ready {:.2}, bound with its walks {:.2}; sites with a candidate \
             body (lanes over these frames): {}",
            per(P_BOUND_HOST),
            per(P_BOUND_EMPTY),
            per(P_DROPPED),
            per(P_WALKS_BOUND),
            if sites.is_empty() { "none".to_owned() } else { sites.join("; ") }
        ));
    }
    for (hash, n) in &declared {
        let per = |i: usize| n[i] as f64 / frames;
        programs.push(format!(
            "{hash}: (a replacement with declared structure views) structure views bound to a host top level \
             {:.2}, to the empty one {:.2}, dispatches dropped before the host side was ready {:.2}",
            per(P_BOUND_HOST),
            per(P_BOUND_EMPTY),
            per(P_DROPPED),
        ));
    }
    tracing::debug!(
        "  host ray tracing, query programs per frame: {}",
        if programs.is_empty() { "none".to_owned() } else { programs.join(" | ") }
    );
    if !examples.is_empty() {
        tracing::debug!("  host ray tracing, committed hits' samples (lanes since the last report):\n{}", examples.join("\n"));
    }
}

#[cfg(test)]
mod live_parts_tests {
    use super::{CachedDecodeEntry, Runs, cached_decodes_match, live_parts, live_subset_indices};

    #[test]
    fn cached_decodes_match_checks_geometry_source_count_and_swap() {
        let entries = [
            CachedDecodeEntry { geom: 0, source: 0x1000, bias: 4, triangles: 120, swap: false, src_bytes: 0x1000, limit: 0, gpu: 0x9000 },
            CachedDecodeEntry { geom: 2, source: 0x2000, bias: 8, triangles: 64, swap: true, src_bytes: 0x800, limit: 0, gpu: 0x9400 },
        ];
        let exact = [(0, (0x1000, 4), 120, false, 0x1000), (2, (0x2000, 8), 64, true, 0x800)];
        assert!(cached_decodes_match(&entries, &exact, |_| 0));
        assert!(!cached_decodes_match(&entries, &exact, |_| 1));
        assert!(!cached_decodes_match(&entries, &exact[..1], |_| 0));
        assert!(!cached_decodes_match(&entries, &[(0, (0x1000, 4), 120, false, 0x1000), (2, (0x2000, 8), 64, false, 0x800)], |_| 0));
        assert!(!cached_decodes_match(&entries, &[(0, (0x1000, 4), 121, false, 0x1000), (2, (0x2000, 8), 64, true, 0x800)], |_| 0));
        assert!(!cached_decodes_match(&entries, &[(0, (0x1010, 4), 120, false, 0x1000), (2, (0x2000, 8), 64, true, 0x800)], |_| 0));
        assert!(!cached_decodes_match(&entries, &[(0, (0x1000, 4), 120, false, 0x0FF0), (2, (0x2000, 8), 64, true, 0x800)], |_| 0));
    }

    #[test]
    fn runs_coalesces_adjacent_decode_slab_frees() {
        let mut r = Runs::new(2048);
        let a = r.take(512).unwrap();
        let b = r.take(512).unwrap();
        let c = r.take(1024).unwrap();
        assert_eq!((a, b, c), (0, 512, 1024));
        assert_eq!(r.take(256), None);
        r.give(a, 512);
        r.give(c, 1024);
        r.give(b, 512);
        assert_eq!(r.take(2048), Some(0));
    }

    #[test]
    fn live_subset_indices_matches_sorted_subset_and_rejects_missing() {
        let table = [0x10, 0x110, 0x20, 0x220, 0x30, 0x330, 0x50, 0x550];
        assert_eq!(live_subset_indices(&table, &[0x10, 0x30, 0x50]), Some(vec![0, 2, 3]));
        assert_eq!(live_subset_indices(&table, &[0x20]), Some(vec![1]));
        assert_eq!(live_subset_indices(&table, &[]), Some(vec![]));
        assert_eq!(live_subset_indices(&table, &[0x10, 0x40]), None);
        assert_eq!(live_subset_indices(&table, &[0x60]), None);
    }

    #[test]
    fn batch_needs_barrier_only_on_scratch_or_dest_overlap() {
        use super::batch_needs_barrier;

        let mut scratch = Vec::new();
        let mut dest = Vec::new();
        assert!(!batch_needs_barrier(&mut scratch, &mut dest, (0x1000, 0x2000), (0x10000, 0x11000)));
        assert!(!batch_needs_barrier(&mut scratch, &mut dest, (0x2000, 0x3000), (0x11000, 0x12000)));
        assert!(batch_needs_barrier(&mut scratch, &mut dest, (0x1800, 0x2800), (0x12000, 0x13000)));
        assert_eq!(scratch, vec![(0x1800, 0x2800)]);
        assert_eq!(dest, vec![(0x12000, 0x13000)]);
        assert!(!batch_needs_barrier(&mut scratch, &mut dest, (0x1000, 0x1800), (0x10000, 0x11000)));
        assert!(batch_needs_barrier(&mut scratch, &mut dest, (0x4000, 0x5000), (0x12800, 0x13800)));
    }

    #[test]
    fn plan_scratch_wave_caps_at_32mb_and_aligns_256() {
        use super::{MAX_WAVE_SCRATCH, plan_scratch_wave};
        let mut cur = 0u64;
        let mut wave = 0u32;
        let mut peak = 0u64;

        // 0-byte and unaligned requests round up to 256 B inside wave 0.
        assert_eq!(plan_scratch_wave(&mut cur, &mut wave, &mut peak, 0, MAX_WAVE_SCRATCH), (0, 0));
        assert_eq!(plan_scratch_wave(&mut cur, &mut wave, &mut peak, 17, MAX_WAVE_SCRATCH), (0, 256));

        // 20 MiB fits in wave 0; next 20 MiB wraps to wave 1 at offset 0.
        assert_eq!(
            plan_scratch_wave(&mut cur, &mut wave, &mut peak, 20 << 20, MAX_WAVE_SCRATCH),
            (0, 512)
        );
        assert_eq!(
            plan_scratch_wave(&mut cur, &mut wave, &mut peak, 20 << 20, MAX_WAVE_SCRATCH),
            (1, 0)
        );
        assert_eq!(peak, (20 << 20) + 512);

        // Solo build larger than 32 MiB gets its own wave and raises peak cleanly.
        assert_eq!(
            plan_scratch_wave(&mut cur, &mut wave, &mut peak, 40 << 20, MAX_WAVE_SCRATCH),
            (2, 0)
        );
        assert_eq!(peak, 40 << 20);
        // Next small build starts wave 3 at offset 0.
        assert_eq!(plan_scratch_wave(&mut cur, &mut wave, &mut peak, 1024, MAX_WAVE_SCRATCH), (3, 0));
    }

    #[test]
    fn rehydrate_fingerprint_detects_header_and_range_epoch_changes() {
        use super::RehydrateFingerprint;
        let a = RehydrateFingerprint::from_parts(0x1111, vec![(0x10000, 0x20000, 5)]);
        let b = RehydrateFingerprint::from_parts(0x1111, vec![(0x10000, 0x20000, 5)]);
        let diff_header = RehydrateFingerprint::from_parts(0x2222, vec![(0x10000, 0x20000, 5)]);
        let diff_epoch = RehydrateFingerprint::from_parts(0x1111, vec![(0x10000, 0x20000, 6)]);
        let diff_addr = RehydrateFingerprint::from_parts(0x1111, vec![(0x30000, 0x40000, 5)]);
        assert!(a.matches_static(&b));
        assert!(!a.matches_static(&diff_header));
        assert!(!a.matches_static(&diff_epoch));
        assert!(!a.matches_static(&diff_addr));
    }

    #[test]
    fn update_compatible_rejects_flag_and_geometry_mismatches() {
        use super::{
            D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT,
            geom_signature, update_compatible,
        };
        let make_tri = |vcount, icount, ifmt, transform, flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: ifmt,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: icount,
                    VertexCount: vcount,
                    IndexBuffer: 0,
                    VertexBuffer: Default::default(),
                },
            },
        };
        let base_geom = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let sig_base = geom_signature(false, 1, &base_geom);
        let existing = (false, true, 0x05, sig_base);
        assert!(update_compatible(existing, false, 0x25, sig_base));
        assert!(!update_compatible(existing, false, 0x29, sig_base));
        assert!(!update_compatible(existing, true, 0x25, sig_base));
        assert!(!update_compatible((false, false, 0x05, sig_base), false, 0x25, sig_base));
        for alt in [
            [make_tri(101, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)],
            [make_tri(100, 303, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)],
            [make_tri(100, 300, DXGI_FORMAT_R32_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)],
            [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0x1000, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)],
            [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE)],
        ] {
            assert!(!update_compatible(existing, false, 0x25, geom_signature(false, 1, &alt)));
        }
        assert!(update_compatible((true, true, 0x01, geom_signature(true, 10, &[])), true, 0x21, geom_signature(true, 10, &[])));
        assert!(!update_compatible((true, true, 0x01, geom_signature(true, 10, &[])), true, 0x21, geom_signature(true, 11, &[])));
    }

    #[test]
    fn rt_build_zone_name_splits_top_bottom_update() {
        use super::rt_build_zone_name;
        assert_eq!(rt_build_zone_name(true, false), "layer: ray-tracing top-level builds");
        assert_eq!(rt_build_zone_name(false, false), "layer: ray-tracing bottom-level builds");
        assert_eq!(rt_build_zone_name(false, true), "layer: ray-tracing structure updates");
        assert_eq!(rt_build_zone_name(true, true), "layer: ray-tracing structure updates");
    }

    #[test]
    fn pre_copy_uav_targets_includes_dest_and_positions_pool_without_duplicates() {
        use super::pre_copy_uav_targets;
        let (targets, len) = pre_copy_uav_targets(1u32, 2, Some(3));
        assert_eq!(&targets[..len], &[1, 2, 3]);
        let (targets, len) = pre_copy_uav_targets(1u32, 2, None);
        assert_eq!(&targets[..len], &[1, 2]);
        let (targets, len) = pre_copy_uav_targets(1u32, 1, Some(3));
        assert_eq!(&targets[..len], &[1, 3]);
        let (targets, len) = pre_copy_uav_targets(1u32, 1, None);
        assert_eq!(&targets[..len], &[1]);
    }

    #[test]
    fn live_parts_keeps_entry_arrays_aligned_and_filters_optional_holds() {
        let buffers = [1u8, 2, 3, 4];
        let leases = [10u8];
        let spans = [20u8];
        let ranges = [30u8, 40];
        let items = [
            (
                true,
                0x01,
                0x101,
                99,
                &buffers[0],
                Some(&leases[0]),
                Some(&spans[0]),
                Some(&ranges[0]),
            ),
            (false, 0x10, 0x110, 1, &buffers[1], None, None, None),
            (
                false,
                0x20,
                0x220,
                2,
                &buffers[2],
                Some(&leases[0]),
                None,
                Some(&ranges[0]),
            ),
            (
                false,
                0x30,
                0x330,
                3,
                &buffers[3],
                None,
                Some(&spans[0]),
                Some(&ranges[1]),
            ),
        ];
        let (table, offsets, buffers, leases, spans, ranges) = live_parts(items, 3);
        assert_eq!(table, [0x10, 0x110, 0x20, 0x220, 0x30, 0x330]);
        assert_eq!(offsets, [1, 2, 3]);
        assert_eq!(buffers, [2, 3, 4]);
        assert_eq!(leases, [10]);
        assert_eq!(spans, [20]);
        assert_eq!(ranges, [30, 40]);
    }

    #[test]
    fn updates_of_compacted_structures_write_no_compacted_size() {
        use super::{ALLOW_COMPACTION, takes_size};
        assert!(takes_size(ALLOW_COMPACTION, None, false));
        assert!(takes_size(ALLOW_COMPACTION | 0x20, Some(true), false));
        assert!(!takes_size(ALLOW_COMPACTION | 0x20, Some(false), false));
        assert!(takes_size(ALLOW_COMPACTION | 0x20, Some(false), true));
        assert!(!takes_size(0x20, Some(true), true));
    }

    fn compacted_job() -> super::Job {
        let mut job = super::Job { dest: 0x10000, flags: 0x21, geom_sig: 17, ..Default::default() };
        job.info.ResultDataMaxSizeInBytes = 8192;
        job
    }

    #[test]
    fn batch_refusal_preserves_update_and_orders_mixed_runs() {
        use super::{BuildSource, build_room, build_runs, geom_signature, lock_for_span, post_slot, recording_jobs, refuse_build, takes_size};
        use std::{cell::RefCell, collections::BTreeMap};

        let make = |triangles: u32| {
            let mut job = compacted_job();
            job.flags = 0x23;
            job.count = 1;
            let mut geometry = super::D3D12_RAYTRACING_GEOMETRY_DESC::default();
            geometry.Anonymous.Triangles.IndexFormat = super::DXGI_FORMAT_R16_UINT;
            geometry.Anonymous.Triangles.IndexCount = triangles * 3;
            job.geometries.push(geometry);
            job.geom_sig = geom_signature(false, 1, &job.geometries);
            if triangles == 2 {
                job.info.ResultDataMaxSizeInBytes = 12288;
            }
            job
        };
        let a = make(1);
        let compacted = BuildSource { layout: (false, true, 3, a.geom_sig), bytes: 4096, gpu: a.dest };
        let entries = RefCell::new(BTreeMap::from([(a.dest, compacted)]));
        let clear = |dest| { entries.borrow_mut().remove(&dest); };
        let current = || entries.borrow().get(&a.dest).copied();
        let mut jobs = Vec::new();
        for triangles in [1, 2, 1] {
            let mut job = make(triangles);
            let need = job.reservation(&jobs, current).bytes;
            if need > 8192 {
                refuse_build(&mut jobs, job.dest, clear);
            } else {
                job.placed_bytes = need;
                jobs.push(job);
            }
        }
        let mut recorded = Vec::new();
        let mut slots = 0;
        for (k, job) in recording_jobs(&mut jobs, clear) {
            let mut span = Some(job.placed_bytes);
            let mut may_grow = true;
            let (_, plan) = lock_for_span(
                || ((), job.plan(current(), job.dest)),
                span,
                Some(8192),
                &mut may_grow,
                |bytes| { span = Some(bytes); true },
            ).unwrap();
            if plan.bytes > build_room(span, Some(8192)) {
                clear(job.dest);
                continue;
            }
            let sizes = takes_size(plan.flags, plan.updating().then_some(false), !job.posts.is_empty());
            let slot = post_slot(Some(&()), sizes, &mut slots).map(|s| s.1);
            recorded.push((k, plan.source, slot));
            entries.borrow_mut().insert(job.dest, BuildSource { layout: (false, true, 3, job.geom_sig), bytes: plan.bytes, gpu: job.dest });
        }
        assert_eq!(recorded, vec![(0, 0x10000, None), (2, 0, Some(0))]);
        assert_eq!(current().map(|s| s.bytes), Some(8192));

        // Mixed BLAS/refusal/TLAS batch splits cleanly on level transitions.
        let mut mixed = vec![
            compacted_job(),
            super::Job::refusal(0x10000),
            super::Job { dest: 0x30000, top: true, count: 2, instances: Some((0x40000, 0)), ..Default::default() },
            compacted_job(),
        ];
        let run_lens: Vec<(bool, usize)> = build_runs(&mut mixed).map(|r| (r[0].top, r.len())).collect();
        assert_eq!(run_lens, vec![(false, 2), (true, 1), (false, 1)]);

        // Zero-triangle decodes keep a live 256-byte base and do not advance offsets.
        let mut empty_job = compacted_job();
        empty_job.decodes.push((0, (0x9000, 0), 0, false, 64));
        assert_eq!(empty_job.index_len(), 256);
        let (bytes, plan) = super::decode_plan([super::DecodeKey::Indices((0x9000, 0), 0, 0, 0)].into_iter());
        assert_eq!(bytes, 0);
        assert_eq!(plan, vec![(0, false)]);
    }

    #[test]
    fn decode_reuse_is_limited_to_identical_inputs_in_one_batch() {
        use super::{DecodeKey::*, decode_plan};
        let a = Indices((256, 0), 3, 0, 100);
        let b = Positions((256, 0), 3, 16);
        let keys = [
            a,
            b,
            a,
            Indices((256, 0), 3, 1, 100),
            Indices((256, 1), 3, 0, 100),
            Positions((256, 0), 3, 12),
            Positions((256, 0), 4, 16),
            b,
        ];
        let (bytes, plan) = decode_plan(keys.into_iter());
        assert_eq!(bytes, 6 * 256);
        assert_eq!(
            plan,
            [
                (0, true),
                (256, true),
                (0, false),
                (512, true),
                (768, true),
                (1024, true),
                (1280, true),
                (256, false),
            ]
        );
        assert_eq!(decode_plan([a].into_iter()).1, [(0, true)]);
    }

    #[test]
    fn post_build_syncs_guards_compute_lists_against_all_shading() {
        use super::{post_build_syncs, rt_shading_sync};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_SYNC_ALL_SHADING,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_RAYTRACING,
        };
        let build = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
        let compute = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        let rt = D3D12_BARRIER_SYNC_RAYTRACING;
        let direct = post_build_syncs(true, false);
        assert_eq!(direct[0], build | compute);
        assert_ne!(direct[1].0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        let comp = post_build_syncs(true, true);
        assert_eq!(comp[0], build | compute);
        assert_eq!(comp[1].0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_ne!(comp[1].0 & compute.0, 0);
        assert_ne!(comp[1].0 & rt.0, 0);
        // Even with `LARP_RT_POST_BUILD_SYNC=0`, DispatchRays must still synchronize on RTAS builds.
        let unfixed = post_build_syncs(false, true);
        assert_eq!(unfixed[1].0 & D3D12_BARRIER_SYNC_ALL_SHADING.0, 0);
        assert_ne!(unfixed[1].0 & rt.0, 0);
        assert_eq!(rt_shading_sync(true, true), compute | rt);
        assert_eq!(rt_shading_sync(false, false), compute | rt);
        assert_eq!(rt_shading_sync(false, true), D3D12_BARRIER_SYNC_ALL_SHADING);
    }

    #[test]
    fn structure_refit_ready_allows_inflight_and_blocks_abandoned() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let abandoned = AtomicBool::new(false);
        assert!(super::structure_refit_ready(&abandoned));
        abandoned.store(true, Ordering::Release);
        assert!(!super::structure_refit_ready(&abandoned));
    }

    #[test]
    fn live_hash_table_matches_hlsl_probe_across_4096_entries_and_misses() {
        use super::{NONE, build_live_hash_table, rt_hash_mix};
        let probe = |htable: &[u64], hoffsets: &[u32], mask: u32, key: u64| -> Option<(u64, u32)> {
            let mut slot = (rt_hash_mix(key as u32, (key >> 32) as u32) & mask) as usize;
            for _ in 0..=mask {
                let k = htable[2 * slot];
                if k == key {
                    return Some((htable[2 * slot + 1], hoffsets[slot]));
                }
                if k == 0 {
                    return None;
                }
                slot = (slot + 1) & (mask as usize);
            }
            None
        };

        // Empty table: single zero sentinel slot, mask 0, all queries miss.
        let (ht0, ho0, m0) = build_live_hash_table(&[], &[]);
        assert_eq!(m0, 0);
        assert_eq!(ht0, [0, 0]);
        assert_eq!(ho0, [NONE]);
        assert_eq!(probe(&ht0, &ho0, m0, 0x1000), None);

        // 4,096 realistic 256-byte-aligned 64-bit BLAS addresses across high & low VA bands.
        let n = 4096usize;
        let mut table = Vec::with_capacity(n * 2);
        let mut offsets = Vec::with_capacity(n);
        for i in 0..n {
            let title = 0x0000_0040_0000_0100u64 + (i as u64) * 0x100 + ((i as u64 & 7) << 34);
            let gpu = 0x0000_0180_0000_0000u64 + (i as u64) * 0x400;
            table.push(title);
            table.push(gpu);
            offsets.push(if i % 5 == 0 { NONE } else { (i as u32) * 16 });
        }
        let (ht, ho, mask) = build_live_hash_table(&table, &offsets);
        assert_eq!(mask, 8191, "4096 entries -> cap 8192 (<= 50% load factor)");
        for i in 0..n {
            let title = table[2 * i];
            let gpu = table[2 * i + 1];
            assert_eq!(probe(&ht, &ho, mask, title), Some((gpu, offsets[i])), "entry {i}");
        }
        // Adjacent non-present addresses must miss cleanly.
        for i in 0..256u64 {
            let miss = 0x0000_0050_0000_0080u64 + i * 0x100;
            assert_eq!(probe(&ht, &ho, mask, miss), None);
        }
    }

    #[test]
    fn wave_scratch_and_transient_uav_scale_by_vram_tier() {
        use super::{SLAB, SLAB_SMALL, max_wave_scratch_for, slab_size_for, transient_uav_max_bytes_for};
        assert_eq!(max_wave_scratch_for(0), 32 << 20);
        assert_eq!(max_wave_scratch_for(12 << 30), 32 << 20);
        assert_eq!(max_wave_scratch_for(16 << 30), 64 << 20);
        assert_eq!(max_wave_scratch_for(24 << 30), 128 << 20);
        assert_eq!(max_wave_scratch_for(32 << 30), 128 << 20);
        assert_eq!(transient_uav_max_bytes_for(true, 8 << 30), 32 << 20);
        assert_eq!(transient_uav_max_bytes_for(false, 12 << 30), 64 << 20);
        assert_eq!(transient_uav_max_bytes_for(false, 16 << 30), 128 << 20);
        assert_eq!(transient_uav_max_bytes_for(false, 32 << 30), 256 << 20);
        assert_eq!(slab_size_for(0), SLAB);
        assert_eq!(slab_size_for(8 << 30), SLAB_SMALL);
        assert_eq!(slab_size_for(9 << 30), SLAB_SMALL);
        assert_eq!(slab_size_for(10 << 30), SLAB);
        assert_eq!(slab_size_for(16 << 30), SLAB);
    }

    #[test]
    fn committed_array_cap_accepts_past_4096_and_rejects_unmapped() {
        use super::{INSTANCES, POSITIONS, committed_array_cap};
        let buf = vec![0u8; 5000 * 80];
        assert_eq!(committed_array_cap(buf.as_ptr() as u64, 5000, 80), 5000);
        assert_eq!(committed_array_cap(0, 16, 80), 0);
        assert_eq!(committed_array_cap(0x1000, 16, 80), 0);
        // Verify updated POSITIONS, INSTANCES, TRIANGLES, and COPY HLSL compile cleanly under cs_5_1.
        assert!(crate::host::compile(POSITIONS, windows::core::s!("main"), windows::core::s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(INSTANCES, windows::core::s!("main"), windows::core::s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(super::TRIANGLES, windows::core::s!("main"), windows::core::s!("cs_5_1")).is_ok());
        assert!(crate::host::compile(super::COPY, windows::core::s!("main"), windows::core::s!("cs_5_1")).is_ok());
    }

    #[test]
    fn dxr_batch_writes_orders_only_conflicting_intervals() {
        let mut active = super::BatchWrites::default();
        assert!(!active.order(&[(100, 32), (1000, 64)]));
        assert!(!active.order(&[(132, 32), (1064, 64)])); // adjacent, disjoint
        assert!(active.order(&[(99, 2), (2000, 64)])); // overlaps scratch of first
        assert!(!active.order(&[(132, 32), (1064, 64)])); // prior interval retired by barrier
        assert!(active.order(&[(300, 32), (1999, 66)])); // overlaps dest of third
    }

    #[test]
    fn batch_writes_coalesces_handles_u64_max_spills_and_reuses_capacity() {
        use super::{BATCH_WRITES_INLINE_CAP, BatchWrites};
        let mut bw = BatchWrites::default();
        // Zero-length intervals never overlap or insert.
        assert!(!bw.overlaps(100, 0));
        bw.insert(100, 0);
        assert!(bw.vec.is_empty());

        // Monotonic contiguous tail coalesces to a single entry.
        for i in 0..1024u64 {
            assert!(!bw.overlaps(0x1000 + i * 256, 256));
            bw.insert(0x1000 + i * 256, 256);
        }
        assert_eq!(bw.vec, vec![(0x1000, 0x1000 + 1024 * 256 - 1)]);
        assert!(bw.map.is_none());

        // Out-of-order bridging + u64::MAX boundary without overflow.
        bw.clear();
        bw.insert(u64::MAX - 10, 5); // [MAX-10, MAX-6]
        bw.insert(u64::MAX - 2, 10); // saturates to [MAX-2, MAX]
        assert!(bw.overlaps(u64::MAX, 1));
        assert!(!bw.overlaps(u64::MAX - 5, 3));
        bw.insert(u64::MAX - 5, 3); // bridges both
        assert_eq!(bw.vec, vec![(u64::MAX - 10, u64::MAX)]);
        bw.insert(0, 1);
        assert_eq!(bw.vec[0], (0, 0));
        bw.insert(1, 2);
        assert_eq!(bw.vec[0], (0, 2));

        // Spill past inline cap on non-adjacent intervals, then verify overlap + coalescing + reset.
        bw.clear();
        let n = (BATCH_WRITES_INLINE_CAP + 40) as u64;
        for i in (0..n).rev() {
            let s = i * 16;
            assert!(!bw.overlaps(s, 8));
            bw.insert(s, 8);
        }
        assert!(bw.map.is_some());
        for i in 0..n {
            assert!(bw.overlaps(i * 16 + 7, 1));
            assert!(!bw.overlaps(i * 16 + 8, 8));
        }
        // Bridge two intervals in spilled map (including at u64::MAX).
        bw.insert(8, 8);
        assert!(bw.overlaps(12, 1));
        assert_eq!(bw.map.as_ref().unwrap().get(&0), Some(&23));
        bw.insert(u64::MAX, 1);
        bw.insert(u64::MAX - 2, 2);
        assert_eq!(bw.map.as_ref().unwrap().get(&(u64::MAX - 2)), Some(&u64::MAX));
        bw.clear();
        assert!(bw.map.is_none());
        assert!(bw.vec.capacity() >= BATCH_WRITES_INLINE_CAP);
        assert!(!bw.overlaps(0, 8));
    }

    #[test]
    fn batch_overlap_kind_bt_clears_each_domain_selectively() {
        use super::{BatchWrites, batch_overlap_kind_bt};
        let (mut scratch, mut dest) = (BatchWrites::default(), BatchWrites::default());
        let (mut has_top, mut has_bottom) = (false, false);

        // Build 1: BLAS at s=[0, 256), d=[0x1000, 0x1100).
        let h1 = batch_overlap_kind_bt(&mut scratch, &mut dest, &mut has_top, &mut has_bottom, (0, 256), (0x1000, 256), false, false);
        assert!(!h1.any());

        // Build 2: scratch-only hazard -> must clear scratch, NOT dest or `has_bottom`.
        let h2 = batch_overlap_kind_bt(&mut scratch, &mut dest, &mut has_top, &mut has_bottom, (0, 256), (0x2000, 256), false, false);
        assert!(h2.scratch && !h2.dest && !h2.top && !h2.bottom);
        assert!(dest.overlaps(0x1000, 1));
        assert!(has_bottom);

        // Build 3: overlaps Build 1's dest -> MUST still be flagged as a dest hazard!
        let h3 = batch_overlap_kind_bt(&mut scratch, &mut dest, &mut has_top, &mut has_bottom, (256, 256), (0x1000, 256), false, false);
        assert!(!h3.scratch && h3.dest);
        // Dest hazard must NOT clear Build 2's scratch [0, 256).
        assert!(scratch.overlaps(0, 1));
        assert!(!dest.overlaps(0x2000, 1));

        // Build 4: `force_all_now` clears both domains before inserting Build 4.
        let h4 = batch_overlap_kind_bt(&mut scratch, &mut dest, &mut has_top, &mut has_bottom, (512, 256), (0x3000, 256), false, true);
        assert!(!h4.any());
        assert!(!scratch.overlaps(0, 1));
        assert!(!dest.overlaps(0x1000, 1));
    }

    #[test]
    fn leaf_opaque_promotion_and_vectorized_triangles_hoist_transforms() {
        use super::{
            D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
            TRIANGLES, apply_leaf_opaque_flags,
        };
        let tri = |flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC::default(),
            },
        };
        let mut geoms = [
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE),
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),
        ];
        assert_eq!(apply_leaf_opaque_flags(&mut geoms, &[12, 8, 5, 0], &[false, true, false, false]), 1);
        assert_ne!(geoms[0].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);
        assert_eq!(geoms[1].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);
        assert_ne!(geoms[2].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);
        assert_eq!(geoms[3].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        let loop_pos = TRIANGLES.find("for (uint k = id.x;").expect("corner loop present");
        let (before_loop, in_loop) = TRIANGLES.split_at(loop_pos);
        assert!(before_loop.contains("if (transform != 0u && id.x < corners)"));
        assert_eq!(before_loop.matches("tf.Load4(").count(), 3);
        assert_eq!(in_loop.matches("tf.Load4(").count(), 0);
    }

    #[test]
    fn triangle_dispatch_covers_each_corner_and_keeps_the_empty_header() {
        use super::{MOST_GROUPS, triangle_copy_groups};
        for (triangles, groups) in [(0, 1), (21, 1), (22, 2), (42, 2), (43, 3), (64, 3), (65, 4)] {
            assert_eq!(triangle_copy_groups(triangles), groups, "{triangles} triangles");
        }
        assert_eq!(triangle_copy_groups(64 * MOST_GROUPS / 3 + 1), MOST_GROUPS);
    }

    #[test]
    fn scan_leaf_chunk_early_exits_and_tracks_bitflags() {
        use super::{LEAF_NON_OPAQUE, LEAF_SEEN, LEAF_SKIP, scan_leaf_chunk};
        let pack = |entries: &[(u32, u8)]| -> Vec<u8> {
            let mut out = Vec::with_capacity(entries.len() * 4);
            for &(gi, _) in entries {
                out.extend_from_slice(&gi.to_le_bytes()[..3]);
            }
            for &(_, fl) in entries {
                out.push(fl);
            }
            out
        };
        // geom 0: candidate (all opaque); geom 1: candidate (mixed); geom 2: already opaque (skip); geom 3: unseen.
        let mut states = [0u8, 0, LEAF_SKIP, 0];
        let mut rem = 3usize;
        let mut diag = super::omm::Tier0LeafDiag::default();
        let chunk = pack(&[(0, 1), (1, 1), (1, 0), (1, 0), (2, 0), (99, 0x24)]);
        assert!(!scan_leaf_chunk(&chunk, 6, &mut states, &mut rem, Some(&mut diag)));
        assert_eq!(rem, 2, "duplicate non-opaque leaves must not double-decrement");
        assert_eq!(states[0], LEAF_SEEN);
        assert_ne!(states[1] & LEAF_NON_OPAQUE, 0);
        assert_eq!(states[2], LEAF_SKIP);
        assert_eq!(states[3], 0);
        assert_eq!(diag.leaves_scanned, 6);
        assert_eq!(diag.bit_hist[0], 2);
        assert_eq!(diag.bit_hist[2], 1);
        assert_eq!(diag.bit_hist[5], 1);
        assert_eq!(diag.oob_gi, 1);

        // Once remaining candidates see a non-opaque leaf, scan returns `true` for immediate early exit.
        let chunk2 = pack(&[(0, 0), (3, 0), (0, 1)]);
        assert!(scan_leaf_chunk(&chunk2, 3, &mut states, &mut rem, None));
        assert_eq!(rem, 0);
    }

    #[test]
    fn fn2_gfx5_tier0_sync_runs_when_omm_disabled_and_tier0_enabled() {
        use super::{
            D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
            omm, sync_job_hit_records_and_tier0,
        };
        let tri = |flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC::default(),
            },
        };
        // Hardware OMM stays off (simulating DXR 1.1 Ampere RTX 3080 Ti) while Tier-0 is enabled.
        let omm_enabled = false;
        let tier0_enabled = true;
        let mut geoms = [
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE),
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION),
        ];
        let (p0, s0, k0) = omm::tier0_stage0_counts();
        let (_, _, _, g0) = omm::tier0_counts();
        assert!(!omm_enabled && tier0_enabled);
        let (synced, promoted) =
            sync_job_hit_records_and_tier0(0xCAFE_0000, 0x0, &mut geoms, &[], None, false, tier0_enabled);
        assert_eq!(synced, 3);
        assert_eq!(promoted, 0);
        let (p1, s1, k1) = omm::tier0_stage0_counts();
        let (_, _, _, g1) = omm::tier0_counts();
        assert_eq!(p1, p0, "unproven fresh BLAS geometries must not fabricate FLAG_OPAQUE");
        assert!(s1 >= s0 + 3, "all 3 geometry hit records synced");
        assert!(k1 >= k0 + 1, "non-opaque geometry counted as tier0_non_opaque_kept");
        assert!(g1 >= g0 + 1, "NO_DUPLICATE_ANYHIT_INVOCATION kept non-opaque via guard");
        assert_eq!(geoms[1].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);
        assert_eq!(geoms[2].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Verify dynamic BLAS (`ALLOW_UPDATE` 0x1) marks hit-record guard without clobbering already-opaque.
        let (synced_dyn, promoted_dyn) =
            sync_job_hit_records_and_tier0(0xCAFE_1000, 0x1, &mut geoms[1..2], &[], None, false, tier0_enabled);
        assert_eq!(synced_dyn, 1);
        assert_eq!(promoted_dyn, 0);
        let (_, _, _, g2) = omm::tier0_counts();
        assert!(g2 >= g1 + 1, "dynamic BLAS blocked from Tier-0 promotion");
        let dyn_flags = omm::hit_record_flags_for(0xCAFE_1000, 0, 0);
        assert_eq!(omm::classify_hit_record(dyn_flags), omm::OmmHitRecordPolicy::ForceUnknownTransparent);

        // NS3-0.11 writeback: proven 100%-opaque sub-geometry mutates `desc.Flags` directly in place,
        // while mixed cutout, transparent, unknown, `NO_DUPLICATE_ANYHIT`, dynamic, and vertex-guarded
        // (shadow-card / foliage) sub-geometries stay strictly non-opaque.
        let guarded_vb = 0xCAFE_2000_0001u64;
        omm::register_hit_record_flags_for_vertex(guarded_vb, omm::HitRecordFlags::new(0x00200, 0x20));
        let mut sub_geoms = [
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),                           // 0: 100% opaque -> PROMOTE
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),                           // 1: mixed cutout -> KEEP
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),                           // 2: unknown/empty -> KEEP
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION), // 3: no-dup anyhit -> KEEP
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),                           // 4: vertex shadow card -> KEEP
            tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE),                           // 5: fully transparent -> KEEP
        ];
        let omm_geoms = [(4usize, guarded_vb, false, 32u32)];
        let opaque_only: &[i32] = &[omm::special::FULLY_OPAQUE, omm::special::FULLY_OPAQUE];
        let mixed_cutout: &[i32] = &[omm::special::FULLY_OPAQUE, omm::special::FULLY_UNKNOWN_TRANSPARENT];
        let transparent_only: &[i32] = &[omm::special::FULLY_TRANSPARENT];
        let per_geom: [&[i32]; 6] = [
            opaque_only,
            mixed_cutout,
            &[],
            opaque_only,
            opaque_only,
            transparent_only,
        ];
        let (p2, _, _) = omm::tier0_stage0_counts();
        let (s_sub, prom_sub) = sync_job_hit_records_and_tier0(
            0xCAFE_2000,
            0x0,
            &mut sub_geoms,
            &omm_geoms,
            Some(&per_geom),
            false,
            tier0_enabled,
        );
        assert_eq!(s_sub, 6);
        assert_eq!(prom_sub, 1);
        assert_ne!(
            sub_geoms[0].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0,
            0,
            "100%-opaque sub-geometry must receive FLAG_OPAQUE writeback"
        );
        for (idx, desc) in sub_geoms.iter().enumerate().skip(1) {
            assert_eq!(
                desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0,
                0,
                "non-opaque/mixed/unknown/guarded sub-geometry {idx} must stay strictly non-opaque"
            );
        }
        let (p3, _, _) = omm::tier0_stage0_counts();
        assert!(p3 >= p2 + 1, "tier0_geom_promoted counter must increment");
        assert!(omm::summary().contains(&format!("tier0_geom_promoted={p3}")));

        // Dynamic BLAS (`ALLOW_UPDATE` 0x1) must NOT promote even with 100%-opaque indices.
        let mut dyn_opaque = [tri(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE)];
        let (_, prom_dyn_op) = sync_job_hit_records_and_tier0(
            0xCAFE_3000,
            0x1,
            &mut dyn_opaque,
            &[],
            Some(&[opaque_only]),
            false,
            tier0_enabled,
        );
        assert_eq!(prom_dyn_op, 0);
        assert_eq!(dyn_opaque[0].Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);
    }

    #[test]
    fn retain_empty_staging_slab_keeps_at_most_one_standard_slab() {
        use super::retain_empty_staging_slab;
        let sz = 4 << 20;
        assert!(!retain_empty_staging_slab(false, sz, sz, false)); // persistent SLABS always release
        assert!(!retain_empty_staging_slab(true, 3 << 20, sz, false)); // own-slab always releases
        assert!(retain_empty_staging_slab(true, sz, sz, false)); // keep first idle standard staging slab
        assert!(!retain_empty_staging_slab(true, sz, sz, true)); // release second idle standard staging slab
    }

    #[test]
    fn refit_lease_routing_and_build_signature_guards() {
        use super::{Refit, refit_route_decide};
        assert_eq!(refit_route_decide(Some(true), true, None, true, 4096), Refit::Lease);
        assert_eq!(refit_route_decide(Some(false), true, None, false, 4096), Refit::Lease);
        assert_eq!(refit_route_decide(None, true, None, false, 4096), Refit::Lease);
        assert_eq!(refit_route_decide(None, false, None, false, 4096), Refit::Title);
        assert_eq!(refit_route_decide(None, false, Some(8192), false, 4096), Refit::Title);
        assert_eq!(refit_route_decide(None, false, Some(2048), true, 4096), Refit::Keep);
        assert_eq!(refit_route_decide(None, false, Some(2048), false, 4096), Refit::Lease);
        // Fast path skipping `range_at` only triggers for non-leased, updating, fitting ranges.
        use super::refit_can_skip_range_probe;
        assert!(refit_can_skip_range_probe(false, false, true, Some(4096), 4096));
        assert!(refit_can_skip_range_probe(false, false, true, Some(8192), 4096));
        assert!(!refit_can_skip_range_probe(true, false, true, Some(8192), 4096));
        assert!(!refit_can_skip_range_probe(false, true, true, Some(8192), 4096));
        assert!(!refit_can_skip_range_probe(false, false, false, Some(8192), 4096));
        assert!(!refit_can_skip_range_probe(false, false, true, Some(2048), 4096));
        assert!(!refit_can_skip_range_probe(false, false, true, Some(0), 0));
        assert!(!refit_can_skip_range_probe(false, false, true, None, 4096));

        // Standing placement reuse for TLASes & full BLAS rebuilds (`NS3-4.2`).
        use super::{StandingReuse, classify_standing_reuse};
        // Non-sparse standing block covering `need` reuses directly with zero arena/span lock.
        assert_eq!(classify_standing_reuse(false, false, 4096, Some(8192), 2048, false, false), StandingReuse::Exact);
        // Sparse standing block with existing span >= need reuses directly.
        assert_eq!(classify_standing_reuse(false, false, 4096, Some(8192), 4096, true, true), StandingReuse::Exact);
        // Sparse standing block growing within block_range skips `range_at` but maps larger span.
        assert_eq!(classify_standing_reuse(false, false, 6144, Some(8192), 4096, true, true), StandingReuse::NeedsSparseSpan);
        assert_eq!(classify_standing_reuse(false, false, 4096, Some(8192), 4096, true, false), StandingReuse::NeedsSparseSpan);
        // Oversize, prior same-dest, static built-key, or zero need fall back to `Probe`.
        assert_eq!(classify_standing_reuse(false, false, 16384, Some(8192), 4096, false, false), StandingReuse::Probe);
        assert_eq!(classify_standing_reuse(true, false, 4096, Some(8192), 4096, false, false), StandingReuse::Probe);
        assert_eq!(classify_standing_reuse(false, true, 4096, Some(8192), 4096, false, false), StandingReuse::Probe);
        assert_eq!(classify_standing_reuse(false, false, 0, Some(8192), 4096, false, false), StandingReuse::Probe);
        assert_eq!(classify_standing_reuse(false, false, 4096, None, 4096, false, false), StandingReuse::Probe);
    }

    #[test]
    fn post_build_ring_concurrent_insert_lookup_and_overwrite() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let ring = Arc::new(super::PostSlotRing::<u64>::new());
        // Empty fast-miss path.
        assert!(ring.get(0x1000).is_none());
        assert!(ring.get(0).is_none());

        // Basic insert, lookup, and overwrite.
        ring.insert(0x2000, Arc::new(42), 0xAAA0);
        let (v, at) = ring.get(0x2000).expect("inserted slot found");
        assert_eq!((*v, at), (42, 0xAAA0));
        ring.insert(0x2000, Arc::new(99), 0xBBB0);
        let (v, at) = ring.get(0x2000).expect("overwritten slot found");
        assert_eq!((*v, at), (99, 0xBBB0));

        // 8-thread concurrent writer/reader stress verifying invariant `(val == at)` with zero races.
        let stop = Arc::new(AtomicBool::new(false));
        let mut threads = Vec::new();
        for w in 0..2u64 {
            let r = Arc::clone(&ring);
            let s = Arc::clone(&stop);
            threads.push(std::thread::spawn(move || {
                for iter in 0..4000u64 {
                    let dest = 0x10_0000 + ((iter % 64) * 8);
                    let payload = ((w + 1) << 32) | iter;
                    r.insert(dest, Arc::new(payload), payload as usize);
                }
                s.store(true, Ordering::Release);
            }));
        }
        for _ in 0..6 {
            let r = Arc::clone(&ring);
            let s = Arc::clone(&stop);
            threads.push(std::thread::spawn(move || {
                let mut i = 0u64;
                while !s.load(Ordering::Acquire) || i < 500 {
                    let dest = 0x10_0000 + ((i % 64) * 8);
                    if let Some((val, at)) = r.get(dest) {
                        assert_eq!((*val) as usize, at, "PostSlotRing torn read detected!");
                    }
                    // Also hit guaranteed misses.
                    assert!(r.get(0x9999_0000 + (i % 32) * 8).is_none());
                    i += 1;
                }
            }));
        }
        for t in threads {
            t.join().expect("stress thread panicked");
        }
    }

    #[test]
    fn pix_capture_mode_parses_reserved_rtas_fallback() {
        assert!(!super::pix_capture_mode_for(None));
        assert!(!super::pix_capture_mode_for(Some("0")));
        assert!(!super::pix_capture_mode_for(Some("off")));
        assert!(super::pix_capture_mode_for(Some("1")));
        assert!(super::pix_capture_mode_for(Some("true")));
    }

    #[test]
    fn decoded_indices_aligns_odd_triangle_counts() {
        // `decoded_indices` always allocates full 12-byte triangle pairs (256 B aligned) for odd counts.
        for tris in [1u32, 3, 5, 101] {
            let alloc = super::decoded_indices(tris);
            assert!(alloc >= u64::from(tris.div_ceil(2)) * 12);
            assert_eq!(alloc % 256, 0);
        }
    }

    #[test]
    fn empty_meshlet_ib_fallback_forces_full_rebuild_in_multi_geom_update() {
        use super::{
            BuildSource, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, Refusal, geom_signature, geometry_from_words_with,
            job_from_header, standing,
        };
        let split = |v: u64| (v as u32, (v >> 32) as u32);
        let mk_geom = |flags: u32, ifmt: u32, vfmt: u32, indices: u32, vertices: u32, ib: u64, vb: u64, stride: u64| {
            let (ib_lo, ib_hi) = split(ib);
            let (vb_lo, vb_hi) = split(vb);
            let (st_lo, st_hi) = split(stride);
            [0, flags, 0, 0, ifmt, vfmt, indices, vertices, ib_lo, ib_hi, vb_lo, vb_hi, st_lo, st_hi]
        };
        let mk_hdr = |flags: u32, descs: &[[u32; 14]]| {
            let (lo, hi) = split(descs.as_ptr() as u64);
            [1, flags, descs.len() as u32, 0, lo, hi]
        };
        let cleared_ib = [0x0002_0000u32, 0, 0, 0]; // blocks == 0 (low 17 bits)
        let valid_ib = [1u32, 1, 0, 0, 0, 0, 0, 0]; // valid header for deterministic NoCopy check
        let invalid_ib = [1u32, 0x2000_0000, 0, 0]; // d1 > 0x1FFF_FFFF

        let sibling = mk_geom(1, 0, 6, 0, 0, 0, 0, 12);
        let cleared = mk_geom(1, 53, 16, 36, 0, cleared_ib.as_ptr() as u64, 0, 8);
        let cleared_with_unmapped_vb = mk_geom(1, 53, 16, 36, 12, cleared_ib.as_ptr() as u64, 0x2000, 8);
        let null_ib = mk_geom(1, 53, 6, 18, 0, 0, 0, 12);
        let unmapped_ib = mk_geom(1, 53, 16, 12, 0, 0x2000, 0, 8);
        let invalid = mk_geom(1, 53, 16, 36, 0, invalid_ib.as_ptr() as u64, 0, 8);
        let invalid_with_unmapped_vb = mk_geom(1, 53, 16, 36, 12, invalid_ib.as_ptr() as u64, 0x2000, 8);

        let dest = 0x4000_0000u64;
        for (label, bad) in [
            ("cleared", cleared),
            ("cleared_with_unmapped_vb", cleared_with_unmapped_vb),
            ("null_ib", null_ib),
            ("unmapped_ib", unmapped_ib),
            ("invalid_ib", invalid),
            ("invalid_with_unmapped_vb", invalid_with_unmapped_vb),
        ] {
            let descs = [sibling, bad];
            let mut job = job_from_header(dest, mk_hdr(0x21, &descs), None, true)
                .unwrap_or_else(|| panic!("{label}: multi-geom PERFORM_UPDATE must keep surviving sibling"));
            assert_eq!(job.geometries.len(), 2, "{label}");
            assert!(job.force_rebuild, "{label}");
            assert_eq!(job.flags, 0x21, "{label}: keep 0x20 so refit-lease & layer scratch still apply");
            assert!(job.decodes.is_empty(), "{label}");
            assert!(job.positions.is_empty(), "{label}");
            let g1 = job.geometries[1];
            assert_eq!(g1.Type, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, "{label}");
            assert_eq!(g1.Flags, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE, "{label}");
            // SAFETY: triangle descriptor verified above.
            let t1 = unsafe { g1.Anonymous.Triangles };
            assert_eq!(t1.Transform3x4, 0, "{label}");
            assert_eq!(t1.IndexFormat, DXGI_FORMAT_UNKNOWN, "{label}");
            assert_eq!(t1.VertexFormat, DXGI_FORMAT_R32G32B32_FLOAT, "{label}");
            assert_eq!(t1.IndexCount, 0, "{label}");
            assert_eq!(t1.VertexCount, 0, "{label}");
            assert_eq!(t1.IndexBuffer, 0, "{label}");
            assert_eq!(t1.VertexBuffer.StartAddress, 0, "{label}");
            assert_eq!(t1.VertexBuffer.StrideInBytes, 12, "{label}");
            assert_eq!(job.buf_bases[1], (0, 0), "{label}");

            job.geom_sig = geom_signature(false, 2, &job.geometries);
            job.info.ResultDataMaxSizeInBytes = 8192;
            let same_sig_standing = BuildSource { layout: (false, true, 0x01, job.geom_sig), bytes: 4096, gpu: dest };
            let plan = job.plan(Some(same_sig_standing), dest);
            assert!(!plan.updating(), "{label}: force_rebuild must strip PERFORM_UPDATE even on matching geom_sig");
            assert_eq!(plan.flags, 0x01, "{label}");
            assert_eq!(plan.source, 0, "{label}");
            assert_eq!(plan.bytes, 8192, "{label}");
            assert!(!standing(&job, &[], same_sig_standing), "{label}");
        }

        // Valid meshlet IB header whose payload has no shadow copy (`Refusal::NoCopy`) yields
        // an empty geometry when `allow_empty_meshlet` is true, and refuses when false.
        let mut copies = Vec::new();
        for unbound in [
            mk_geom(1, 53, 16, 3, 0, valid_ib.as_ptr() as u64, 0, 8),
            mk_geom(1, 53, 6, 3, 12, valid_ib.as_ptr() as u64, 0x2000, 12),
        ] {
            let (desc, decode, pos, _, _, _, _, why) =
                geometry_from_words_with(unbound, &mut copies, true, |_, _| Err(Refusal::NoCopy))
                    .expect("unbound meshlet IB must fall back to empty during PERFORM_UPDATE");
            assert_eq!(why, Some(Refusal::NoCopy));
            assert!(decode.is_none() && pos.is_none() && copies.is_empty());
            // SAFETY: triangle descriptor.
            let t = unsafe { desc.Anonymous.Triangles };
            assert_eq!((t.IndexFormat, t.IndexCount, t.VertexCount), (DXGI_FORMAT_UNKNOWN, 0, 0));
            assert_eq!(
                geometry_from_words_with(unbound, &mut copies, false, |_, _| Err(Refusal::NoCopy)).err(),
                Some(Refusal::NoCopy),
            );
        }

        // Non-PERFORM_UPDATE build, rehydrate (`allow_empty_refit = false`), single-geometry BLAS,
        // and all-empty BLASes must still refuse for both cleared and invalid packed-index headers.
        let pair = [sibling, cleared];
        assert!(job_from_header(dest, mk_hdr(0x01, &pair), None, true).is_none());
        assert!(job_from_header(dest, mk_hdr(0x21, &pair), None, false).is_none());
        assert!(job_from_header(dest, mk_hdr(0x21, &[cleared]), None, true).is_none());
        assert!(job_from_header(dest, mk_hdr(0x21, &[cleared, cleared]), None, true).is_none());
        let invalid_pair = [sibling, invalid];
        assert!(job_from_header(dest, mk_hdr(0x01, &invalid_pair), None, true).is_none());
        assert!(job_from_header(dest, mk_hdr(0x21, &invalid_pair), None, false).is_none());
        assert!(job_from_header(dest, mk_hdr(0x21, &[invalid]), None, true).is_none());
        assert!(job_from_header(dest, mk_hdr(0x21, &[invalid, invalid]), None, true).is_none());
    }

    #[test]
    fn sanitized_quantized_positions_forbid_perform_update() {
        use super::{BuildSource, Job, standing, structure_updatable};
        let dest = 0x5000_0000u64;
        let sig = 0xCAFE_BABE_1234_5678u64;

        // `structure_updatable` gates `ALLOW_UPDATE` on the absence of quantized positions.
        assert!(structure_updatable(0x01, false));
        assert!(structure_updatable(0x21, false));
        // W22A-13(b): POSITIONS FXC shader supports zero-fill without SM6 isfinite().
        assert!(super::POSITIONS.contains("zero_fill ? uint3(0u, 0u, 0u)"));
        assert!(!super::POSITIONS.contains("isfinite("));
        // Dead `LIVE_CHUNKS` buckets are removed strictly when `MAP` marks them dirty
        // and `make(b)` returns `None`, never by timer eviction (`W23C-4b` fix).
        let mut live_buckets = std::collections::BTreeMap::from([(1u64, 10u32), (2u64, 20u32)]);
        let (updated, skipped) = super::update_dirty_live_pages(&mut live_buckets, [2u64], |_| None);
        assert_eq!((updated, skipped), (1, 1));
        assert_eq!(live_buckets.get(&1), Some(&10));
        assert!(!live_buckets.contains_key(&2));
        assert!(!structure_updatable(0x01, true));
        assert!(!structure_updatable(0x21, true));
        assert!(!structure_updatable(0x00, false));

        let mut quantized_update = Job::refusal(dest);
        quantized_update.refused = false;
        quantized_update.flags = 0x21; // ALLOW_UPDATE | PERFORM_UPDATE
        quantized_update.geom_sig = sig;
        quantized_update.info.ResultDataMaxSizeInBytes = 8192;
        quantized_update.positions.push((0, (0x1000, 0), 36, 8));

        let valid_source = BuildSource { layout: (false, true, 0x01, sig), bytes: 4096, gpu: dest };
        assert!(quantized_update.forbids_update());
        // Even with an updatable standing source of identical signature, `plan()` and `standing()`
        // must force a full rebuild (`flags` stripped of `0x20`, `source = 0`, full bytes).
        let plan = quantized_update.plan(Some(valid_source), dest);
        assert!(!plan.updating());
        assert_eq!(plan.flags, 0x01);
        assert_eq!(plan.source, 0);
        assert_eq!(plan.bytes, 8192);
        assert!(!standing(&quantized_update, &[], valid_source));

        // Same-batch reservation: a subsequent plain update job cannot `PERFORM_UPDATE`
        // an earlier BLAS in the same batch that was built from quantized positions.
        let mut prior_quantized = Job::refusal(dest);
        prior_quantized.refused = false;
        prior_quantized.flags = 0x01;
        prior_quantized.geom_sig = sig;
        prior_quantized.placed_bytes = 4096;
        prior_quantized.positions.push((0, (0x1000, 0), 36, 8));

        let mut follow_up = Job::refusal(dest);
        follow_up.refused = false;
        follow_up.flags = 0x21;
        follow_up.geom_sig = sig;
        follow_up.info.ResultDataMaxSizeInBytes = 8192;
        assert!(!follow_up.forbids_update());
        let follow_plan = follow_up.reservation(&[prior_quantized], || Some(valid_source));
        assert!(!follow_plan.updating());
        assert_eq!(follow_plan.flags, 0x01);
        assert_eq!(follow_plan.source, 0);
        assert_eq!(follow_plan.bytes, 8192);
    }

    #[test]
    fn rtas_buffer_flags_and_rehydrate_compact_min_bytes() {
        use super::{ALLOW_COMPACTION, Job, needs_rehydrate_staging, rtas_buffer_flags, slim};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        };
        assert_eq!(
            rtas_buffer_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true),
            (
                true,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            )
        );
        assert_eq!(
            rtas_buffer_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, false),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
        assert_eq!(
            rtas_buffer_flags(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
        assert_eq!(
            rtas_buffer_flags(D3D12_RESOURCE_STATE_COMMON, true),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );

        let mut job = Job { flags: ALLOW_COMPACTION, ..Default::default() };
        job.info.ResultDataMaxSizeInBytes = slim::REHYDRATE_COMPACT_MIN_BYTES - 1;
        assert!(!needs_rehydrate_staging(true, true, &job));
        job.info.ResultDataMaxSizeInBytes = slim::REHYDRATE_COMPACT_MIN_BYTES;
        assert!(needs_rehydrate_staging(true, true, &job));
        assert!(!needs_rehydrate_staging(false, true, &job));
        assert!(!needs_rehydrate_staging(true, false, &job));
        assert_eq!(slim::REHYDRATE_COMPACT_MIN_BYTES, 16 << 10);
    }

    #[test]
    fn async_tlas_launch_gate_and_shown_seq_ordering() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };
        use super::{InflightSeqs, LaunchGate, inflight_wait_target, should_apply_shown_remake};

        // 1. Abandoned compute list disarms without invoking `retire`.
        let retired = Arc::new(AtomicUsize::new(0));
        let disarmed = Arc::new(AtomicUsize::new(0));
        {
            let launched = Arc::new(AtomicBool::new(false));
            let r = Arc::clone(&retired);
            let d = Arc::clone(&disarmed);
            let _gate = LaunchGate {
                launched,
                inner: Some((1u32, move |_| { r.fetch_add(1, Ordering::Relaxed); }, move |_| { d.fetch_add(1, Ordering::Relaxed); })),
            };
        }
        assert_eq!((retired.load(Ordering::Relaxed), disarmed.load(Ordering::Relaxed)), (0, 1));

        // 2. Launched compute list retires only when dropped (after `buildq::retire()`).
        let launched = Arc::new(AtomicBool::new(false));
        let r = Arc::clone(&retired);
        let d = Arc::clone(&disarmed);
        let gate = LaunchGate {
            launched: Arc::clone(&launched),
            inner: Some((2u32, move |_| { r.fetch_add(1, Ordering::Relaxed); }, move |_| { d.fetch_add(1, Ordering::Relaxed); })),
        };
        launched.store(true, Ordering::Release);
        assert_eq!(retired.load(Ordering::Relaxed), 0);
        drop(gate);
        assert_eq!((retired.load(Ordering::Relaxed), disarmed.load(Ordering::Relaxed)), (1, 1));

        // 3. Monotonic `Shown::build_seq` rejects stale out-of-order `Remake` drops.
        assert!(should_apply_shown_remake(None, 1));
        assert!(should_apply_shown_remake(Some(0), 1));
        assert!(should_apply_shown_remake(Some(4), 5));
        assert!(!should_apply_shown_remake(Some(5), 5));
        assert!(!should_apply_shown_remake(Some(5), 4));

        // 4. `InflightSeqs` tracks exact max seq per key/range without over-draining later jobs,
        //    and `inflight_wait_target` still waits for any unrecorded TLAS ahead of `done`.
        let mut inflight = InflightSeqs::default();
        inflight.insert(0x1000, 3);
        inflight.insert(0x1000, 7);
        inflight.insert(0x2000, 9);
        assert_eq!(inflight.seq_of(0x1000), Some(7));
        assert_eq!(inflight.max_seq_in_range(0x1000, 0x1500), 7);
        assert_eq!(inflight.max_seq_in_range(0x1000, 0x2001), 9);
        assert_eq!(inflight.max_seq_in_range(0x3000, 0x4000), 0);
        assert_eq!(inflight_wait_target(2, 0, 7), 7);
        assert_eq!(inflight_wait_target(2, 5, 0), 5);
        assert_eq!(inflight_wait_target(2, 5, 7), 7);
        assert_eq!(inflight_wait_target(2, 8, 7), 8);
        assert_eq!(inflight_wait_target(8, 8, 7), 0);
        inflight.remove(0x1000);
        assert_eq!(inflight.seq_of(0x1000), Some(7));
        inflight.remove(0x1000);
        assert_eq!(inflight.seq_of(0x1000), None);
        assert!(!inflight.is_empty());
        inflight.remove(0x2000);
        assert!(inflight.is_empty());

        // 5. `AsyncRecordState`: unrelated `structure()`/`freed()`/`released()` never wait on
        //    an unrecorded TLAS, colliding dests/ranges wait on exact max seq, deferred frees
        //    queue whenever a TLAS or collision is ahead, and single in-place TLAS rebuilds
        //    yield `StructureWait::Hold(slot)` until invalidated by a second touch or completion.
        let mut st = super::AsyncRecordState {
            queue: std::collections::VecDeque::new(),
            inflight_dests: InflightSeqs::default(),
            inflight_post_dests: InflightSeqs::default(),
            inflight_ranges: Vec::new(),
            inflight_top_holds: Vec::new(),
            waiter_targets: Vec::new(),
        };
        let tlas_a = 0x10_0000u64;
        let tlas_b = 0x20_0000u64;
        let tlas_c = 0x30_0000u64;
        let blas_x = 0x40_0000u64;
        let blas_y = 0x50_0000u64;
        st.inflight_dests.insert(blas_x, 4);
        st.inflight_dests.insert(tlas_a, 5);
        st.inflight_dests.insert(tlas_b, 8);
        let slot_a = Arc::new(super::TopHoldSlot::new(None));
        st.inflight_top_holds.push((tlas_a, 5, Arc::clone(&slot_a)));

        // Unrelated `structure(tlas_c)` does NOT wait on `top = 8`.
        assert!(matches!(st.resolve_structure_wait(tlas_c, 2), super::StructureWait::None));
        // Already-completed `tlas_a` (seq 5 <= done 5) does NOT wait on `tlas_b` (seq 8).
        assert!(matches!(st.resolve_structure_wait(tlas_a, 5), super::StructureWait::None));
        // Clean single in-place rebuild `tlas_a` at seq 5 > done 2 yields `Hold(slot_a)`.
        match st.resolve_structure_wait(tlas_a, 2) {
            super::StructureWait::Hold(got) => assert!(Arc::ptr_eq(&got, &slot_a)),
            _ => panic!("expected StructureWait::Hold for clean in-place TLAS rebuild"),
        }
        // `tlas_b` without a `TopKeepAlive` slot waits on exact seq 8.
        assert!(matches!(st.resolve_structure_wait(tlas_b, 2), super::StructureWait::Wait(8)));

        // Any second write/free on `tlas_a` invalidates its hold slot so `structure` waits on new seq.
        st.invalidate_top_hold(tlas_a);
        st.inflight_dests.insert(tlas_a, 9);
        assert!(matches!(st.resolve_structure_wait(tlas_a, 2), super::StructureWait::Wait(9)));

        // Unrelated `freed`/`released` runs inline (no defer, no wait) when `top <= done` and no collision.
        assert!(!st.should_defer_free_at(blas_y, 2, 0));
        assert!(!st.should_defer_free_range(0x60_0000, 0x61_0000, 2, 0));
        // When `top > done` (unrecorded TLAS ahead) OR colliding dest/range is ahead, defer in FIFO order.
        assert!(st.should_defer_free_at(blas_y, 2, 8));
        assert!(st.should_defer_free_range(0x60_0000, 0x61_0000, 2, 8));
        assert!(st.should_defer_free_at(blas_x, 2, 0));
        assert!(st.should_defer_free_range(0x3f_f000, 0x40_0100, 2, 0));

        // Immediate reuse after deferred `FreeBlock`/`ReleasedRange` collides with `inflight_ranges`.
        st.inflight_ranges.push((0x70_0000, 0x71_0000, 11));
        assert_eq!(st.colliding_seq_of(0x70_0000), 11);
        assert_eq!(st.colliding_seq_of(0x70_ffff), 11);
        assert_eq!(st.colliding_seq_of(0x71_0000), 0);
        assert_eq!(st.colliding_seq_in_range(0x6f_f000, 0x70_0001), 11);
        assert_eq!(st.colliding_seq_in_range(0x71_0000, 0x72_0000), 0);
        // Overlapping range invalidates any `inflight_top_holds` inside `[from, to)`.
        st.inflight_top_holds.push((0x70_2000, 10, Arc::new(super::TopHoldSlot::new(None))));
        st.invalidate_top_holds_in_range(0x70_0000, 0x71_0000);
        assert!(st.inflight_top_holds.is_empty());
        st.remove_range(0x70_0000, 0x71_0000, 11);
        assert_eq!(st.colliding_seq_of(0x70_0000), 0);

        // 6. Pipelined full TLAS rebuilds chain up to `MAX_TOP_HOLD_CHAIN`, while `may_update`
        //    and depths past the cap refuse chaining (falling back to wait).
        let pipe = 0x80_0000u64;
        let s1 = st.try_register_top_hold(pipe, 20, 15, false).expect("first hold");
        assert_eq!(s1.depth, 1);
        st.inflight_dests.insert(pipe, 20);
        assert!(st.try_register_top_hold(pipe, 21, 15, true).is_none(), "may_update must not chain");
        let s2 = st.try_register_top_hold(pipe, 21, 15, false).expect("second hold");
        assert_eq!(s2.depth, 2);
        assert!(Arc::ptr_eq(s2.prev.as_ref().unwrap(), &s1));
        st.inflight_dests.insert(pipe, 21);
        let s3 = st.try_register_top_hold(pipe, 22, 15, false).expect("third hold");
        assert_eq!(s3.depth, 3);
        st.inflight_dests.insert(pipe, 22);
        let s4 = st.try_register_top_hold(pipe, 23, 15, false).expect("fourth hold");
        assert_eq!(s4.depth, super::MAX_TOP_HOLD_CHAIN);
        st.inflight_dests.insert(pipe, 23);
        assert!(st.try_register_top_hold(pipe, 24, 15, false).is_none(), "5th exceeds chain cap");
        match st.resolve_structure_wait(pipe, 15) {
            super::StructureWait::Hold(got) => assert!(Arc::ptr_eq(&got, &s4)),
            _ => panic!("expected chained Hold(s4)"),
        }
        assert!(matches!(st.resolve_structure_wait(pipe, 23), super::StructureWait::None));
    }

    #[test]
    fn top_job_in_place_eligible_allows_shrinking_full_rebuild_only() {
        use super::top_job_in_place_eligible;
        // Full rebuild shrinking sparse TLAS below prior `old_size` and ignoring `update_scratch`.
        assert!(top_job_in_place_eligible(false, true, 4096, 8192, 16384, 4096, 2048, 65536, Some(2048)));
        assert!(!top_job_in_place_eligible(false, true, 4096, 8192, 4096, 4097, 2048, 0, Some(2048)));
        assert!(!top_job_in_place_eligible(false, false, 0, 4096, 8192, 4097, 0, 0, None));
        assert!(!top_job_in_place_eligible(false, false, 0, 8192, 8192, 4096, 4096, 0, Some(2048)));
        // Update rebuild still enforces `old_size <= block_range`, `placed_bytes >= old_size`, and `update_scratch`.
        assert!(top_job_in_place_eligible(true, true, 8192, 8192, 8192, 4096, 2048, 4096, Some(4096)));
        assert!(!top_job_in_place_eligible(true, true, 4096, 8192, 8192, 4096, 2048, 2048, Some(4096)));
        assert!(!top_job_in_place_eligible(true, false, 0, 4096, 8192, 4096, 0, 0, None));
        assert!(!top_job_in_place_eligible(true, false, 0, 8192, 4096, 4096, 2048, 4096, Some(2048)));
    }

    #[test]
    fn batch_writes_check_and_insert_merges_resets_and_spills() {
        use super::{BATCH_WRITES_INLINE_CAP, BatchWrites};
        assert_eq!(BATCH_WRITES_INLINE_CAP, 64);
        let mut bw = BatchWrites::default();
        assert!(!bw.check_and_insert(0x1000, 0));
        assert!(!bw.check_and_insert(0x2000, 0x100));
        assert!(!bw.check_and_insert(0x2100, 0x100)); // tail merge -> [0x2000, 0x21ff]
        assert!(!bw.check_and_insert(0x1000, 0x100)); // out-of-order insert before tail
        assert!(!bw.check_and_insert(0x1100, 0x100)); // left merge -> [0x1000, 0x11ff]
        assert!(!bw.check_and_insert(0x1f00, 0x100)); // right merge -> [0x1f00, 0x21ff]
        assert!(!bw.check_and_insert(0x1200, 0xd00)); // bridge merge -> [0x1000, 0x21ff]
        assert!(!bw.check_and_insert(u64::MAX - 7, 8)); // no overflow at u64::MAX
        assert_eq!(bw.vec.len(), 2);
        assert!(bw.check_and_insert(0x1500, 0x10)); // overlap resets
        assert_eq!(bw.vec, vec![(0x1500, 0x150f)]);
        // Spill past inline cap, then reset cleanly back to `vec`.
        bw.clear();
        for i in 0..=(BATCH_WRITES_INLINE_CAP as u64 + 4) {
            assert!(!bw.check_and_insert(i * 0x100, 0x10));
        }
        assert!(bw.map.is_some());
        assert!(bw.check_and_insert(0x308, 0x10));
        assert!(bw.map.is_none());
        assert_eq!(bw.vec, vec![(0x308, 0x317)]);
    }

    #[test]
    fn scan_leaf_chunk_and_shadow_cache_invalidation() {
        use super::{LEAF_NON_OPAQUE, LEAF_SEEN, LEAF_SKIP, ShadowCache, ShadowCacheMeta, scan_leaf_chunk};
        // 3 leaves: geom 0 opaque, geom 2 non-opaque (skipped), geom 1 non-opaque.
        let bytes = [
            0, 0, 0, // gi = 0
            2, 0, 0, // gi = 2
            1, 0, 0, // gi = 1
            1, 0, 0, // flags
        ];
        let mut states = [0u8, 0, LEAF_SKIP];
        let mut remaining = 2usize;
        assert!(!scan_leaf_chunk(&bytes, 3, &mut states, &mut remaining, None));
        assert_eq!(states, [LEAF_SEEN, LEAF_NON_OPAQUE, LEAF_SKIP]);
        assert_eq!(remaining, 1);
        // Non-opaque hit on geom 0 triggers early exit; out-of-range gi=99 ignored first.
        let bytes2 = [99, 0, 0, 0, 0, 0, 0, 0];
        assert!(scan_leaf_chunk(&bytes2, 2, &mut states, &mut remaining, None));
        assert_eq!(remaining, 0);

        let mut sc = ShadowCache::default();
        sc.bounds[0].write((0x1000, 0x2000));
        sc.meta[0].write(ShadowCacheMeta { gpu_start: 0x10_0000, buffer_gpu: 0x10_0000, held_idx: 0, owned: true, only_held: true });
        sc.bounds[1].write((0x4000, 0x5000));
        sc.meta[1].write(ShadowCacheMeta { gpu_start: 0x40_0000, buffer_gpu: 0x40_0000, held_idx: 1, owned: true, only_held: false });
        sc.len = 2;
        assert_eq!(sc.find_hint(1, 0x4100, 0x80).map(|h| (h.gpu, h.left)), Some((0x40_0100, 0x0f00)));
        sc.invalidate_from(1);
        assert!(sc.find_hint(0, 0x1100, 0x10).is_some());
        assert!(sc.find_hint(1, 0x4100, 0x10).is_none());
    }

    #[test]
    fn one_or_many_and_fused_job_sig_behave_identically() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use super::{
            OneOrMany, geom_signature_with_transforms, job_sig_and_prebuild_key, prebuild_cache_key_for_geoms,
        };
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT};

        static DROPS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Tracked(u32);
        impl Drop for Tracked {
            fn drop(&mut self) {
                DROPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        {
            let mut v = OneOrMany::<Tracked>::with_capacity(1);
            assert!(v.is_empty());
            assert!(matches!(v, OneOrMany::Empty));
            v.push(Tracked(10));
            assert!(matches!(v, OneOrMany::One(_)));
            assert_eq!(v.len(), 1);
            v[0].0 = 11;
            let c = v.clone();
            assert!(matches!(c, OneOrMany::One(_)));
            assert_eq!(c[0].0, 11);
            v.push(Tracked(22));
            assert!(matches!(v, OneOrMany::Many(_)));
            assert_eq!(v.iter().map(|t| t.0).collect::<Vec<_>>(), vec![11, 22]);
            let mut sum = 0;
            for t in &v {
                sum += t.0;
            }
            assert_eq!(sum, 33);
            v.clear();
            assert!(v.is_empty());
        }
        assert_eq!(DROPS.load(Ordering::Relaxed), 3);

        let make_tri = |vc: u32, ic: u32, vb: u64, ib: u64, tf: u64| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: tf,
                    IndexFormat: DXGI_FORMAT_R16_UINT,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: ic,
                    VertexCount: vc,
                    IndexBuffer: ib,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: 12 },
                },
            },
        };
        let tlas = job_sig_and_prebuild_key(true, 0x4, 17, &[], &[], &[], &[]);
        assert_eq!(tlas.0, geom_signature_with_transforms(true, 17, &[], &[]));
        assert!(tlas.1 == prebuild_cache_key_for_geoms(true, 0x4, 17, &[], |_| 0));

        let g0 = make_tri(30, 45, 0x1000, 0, 0);
        let g1 = make_tri(12, 18, 0, 0x2000, 0x3000);
        let g2 = make_tri(6, 9, 0x4000, 0x5000, 0);
        let xfs = [(0usize, 0x8000u64, [0u32; 12]), (2, 0x9000, [1u32; 12])];
        let decs = [(0usize, (0x100, 0), 15, false, 64)];
        let poss = [(1usize, (0x200, 0), 12, 8)];
        for (geoms, xf_s, dec_s, pos_s) in [
            (&[g0][..], &xfs[..1], &decs[..], &poss[..0]),
            (&[g0, g1, g2][..], &xfs[..], &decs[..], &poss[..]),
        ] {
            let (sig, key) = job_sig_and_prebuild_key(false, 0x5, geoms.len() as u32, geoms, xf_s, dec_s, pos_s);
            assert_eq!(sig, geom_signature_with_transforms(false, geoms.len() as u32, geoms, xf_s));
            let expected = prebuild_cache_key_for_geoms(false, 0x5, geoms.len() as u32, geoms, |idx| {
                u8::from(xf_s.iter().any(|t| t.0 == idx))
                    | (u8::from(dec_s.iter().any(|d| d.0 == idx)) << 1)
                    | (u8::from(pos_s.iter().any(|p| p.0 == idx)) << 2)
            });
            assert!(key == expected);
        }
    }

    #[test]
    fn omm_skips_opaque_geometries() {
        use super::omm_eligible_geometry;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION,
            D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            D3D12_RAYTRACING_GEOMETRY_FLAGS,
        };
        assert!(omm_eligible_geometry(D3D12_RAYTRACING_GEOMETRY_FLAG_NONE));
        assert!(omm_eligible_geometry(D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION));
        assert!(!omm_eligible_geometry(D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE));
        assert!(!omm_eligible_geometry(D3D12_RAYTRACING_GEOMETRY_FLAGS(
            D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0
                | D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0,
        )));
    }

    #[test]
    fn shadow_span_contains_checks_half_open_bounds_without_overflow() {
        use super::{SHADOW_CACHE_LEN, shadow_span_contains};
        assert_eq!(SHADOW_CACHE_LEN, 16);
        assert!(!shadow_span_contains(0, 0, 0, 0));
        assert!(shadow_span_contains(0x1000, 0x2000, 0x1000, 0x1000));
        assert!(shadow_span_contains(0x1000, 0x2000, 0x1fff, 1));
        assert!(shadow_span_contains(0x1000, 0x2000, 0x1fff, 0));
        assert!(!shadow_span_contains(0x1000, 0x2000, 0x2000, 0));
        assert!(!shadow_span_contains(0x1000, 0x2000, 0x1fff, 2));
        assert!(!shadow_span_contains(0x1000, 0x2000, 0x0fff, 1));
        assert!(!shadow_span_contains(u64::MAX - 16, u64::MAX, u64::MAX - 8, u64::MAX));
        assert!(shadow_span_contains(u64::MAX - 16, u64::MAX, u64::MAX - 8, 8));
    }

    #[test]
    fn rt_copy_disjoint_and_compaction_growth_recheck() {
        use super::{compaction_recheck_refuse, disjoint_copy};
        assert!(disjoint_copy(0x1000, 0x400, 0x1400, 0x200));
        assert!(disjoint_copy(0x1400, 0x200, 0x1000, 0x400));
        assert!(!disjoint_copy(0x1000, 0x400, 0x1000, 0x100));
        assert!(!disjoint_copy(0x1000, 0x400, 0x1100, 0x100));
        assert!(!disjoint_copy(0x1000, 0x400, 0x0f00, 0x200));
        assert!(!disjoint_copy(0x1000, 0, 0x2000, 0x100));
        assert!(!disjoint_copy(0x1000, 0x100, 0x2000, 0));
        assert!(!disjoint_copy(u64::MAX - 1, 2, 0x10, 0x10));

        // Clones are never refused; compaction refuses only !compactable, missing, or growth.
        assert!(!compaction_recheck_refuse(None, false, None));
        assert!(!compaction_recheck_refuse(Some(512), true, Some(512)));
        assert!(!compaction_recheck_refuse(Some(512), true, Some(256))); // benign shrinkage allowed
        assert!(compaction_recheck_refuse(Some(512), true, Some(513))); // growth refused
        assert!(compaction_recheck_refuse(Some(512), true, None));
        assert!(compaction_recheck_refuse(Some(512), false, Some(512)));
    }

    #[test]
    fn describe_page_boundary_procedural_fallback() {
        use super::{Refusal, describe_with};
        // Full 56-byte read fails at a page boundary, but the leading type dword is non-zero -> Procedural.
        assert_eq!(describe_with(None, || Some(1), 0).err(), Some(Refusal::Procedural));
        // Full read fails and type dword is 0 (triangle record) or itself unreadable -> Unreadable.
        assert_eq!(describe_with(None, || Some(0), 0).err(), Some(Refusal::Unreadable));
        assert_eq!(describe_with(None, || None, 0).err(), Some(Refusal::Unreadable));
        // Full read succeeds with procedural type -> Procedural without invoking fallback.
        let mut proc_words = [0u32; 14];
        proc_words[0] = 1;
        assert_eq!(
            describe_with(Some(proc_words), || panic!("fallback should not run"), 0).err(),
            Some(Refusal::Procedural),
        );
    }

    #[test]
    fn rt_hold_once_stale_live_trim_and_instance_array_toctou() {
        use std::sync::{Arc, RwLock, atomic::{AtomicU64, Ordering}};
        use super::{RtHoldState, publish_instance_array, rt_hold_step, take_stale_live, unless_same};

        // W11A-10 + W11A++-10: initial world-entry hold; pause/map/phone gaps (<256 builds)
        // never re-arm; steady streaming (<=30-frame gap, even >=256 builds) never re-arms;
        // genuine save reload (>30-frame gap AND >=256 BLAS builds+rehydrates) re-arms cleanly.
        let hold = RtHoldState::new();
        assert_eq!(rt_hold_step(&hold, 100, 10, 60), (true, true));
        assert_eq!(rt_hold_step(&hold, 100, 10, 60), (true, false)); // same-frame fast path
        assert_eq!(rt_hold_step(&hold, 159, 50, 60), (true, false));
        assert_eq!(rt_hold_step(&hold, 160, 50, 60), (false, false));

        // Pause/map/phone gap: huge frame gap (10_000 > 160 + 30) but only 255 builds (< 256) -> no re-arm.
        assert_eq!(rt_hold_step(&hold, 10_000, 305, 60), (false, false));
        assert_eq!(hold.start.load(Ordering::Relaxed), 100);

        // Dense streaming across exactly 30-frame gap with 500 builds -> boundary `now > last + 30` is false -> no re-arm.
        assert_eq!(rt_hold_step(&hold, 10_030, 805, 60), (false, false));
        assert_eq!(hold.start.load(Ordering::Relaxed), 100);

        // Genuine second save reload: gap = 31 (> 30) AND delta_builds = 256 (>= 256) -> re-arms!
        assert_eq!(rt_hold_step(&hold, 10_061, 1061, 60), (true, true));
        assert_eq!(hold.start.load(Ordering::Relaxed), 10_061);
        assert_eq!(rt_hold_step(&hold, 10_061, 1061, 60), (true, false)); // same-frame fast path sees re-arm
        assert_eq!(rt_hold_step(&hold, 10_120, 1200, 60), (true, false));
        assert_eq!(rt_hold_step(&hold, 10_121, 1200, 60), (false, false));

        // W11C-7j: retires only when already obsolete at the previous sweep, and skips busy locks.
        let cache: RwLock<Option<(u64, &'static str)>> = RwLock::new(Some((1, "v1")));
        let prev = AtomicU64::new(0);
        assert_eq!(take_stale_live(&cache, 1, &prev), None);
        assert_eq!(take_stale_live(&cache, 2, &prev), None); // became obsolete after previous sweep
        {
            let _read = cache.read().unwrap();
            assert_eq!(take_stale_live(&cache, 2, &prev), None); // busy lock skipped
        }
        assert_eq!(take_stale_live(&cache, 2, &prev), Some((1, "v1")));
        assert_eq!(take_stale_live(&cache, 3, &prev), None);

        // W11A-9: `unless_same` & `publish_instance_array` TOCTOU recheck.
        let a = Some(Arc::new(10u32));
        let b = Some(Arc::new(20u32));
        assert!(unless_same(&a, &a.clone()).is_none());
        assert_eq!(unless_same(&a, &b).as_deref(), Some(&10));
        assert!(unless_same(&None::<Arc<u32>>, &b).is_none());

        let mut slot: Option<u32> = None;
        assert_eq!(publish_instance_array(&mut slot, |&v| v >= 16, 32), (32, None, false));
        assert_eq!(publish_instance_array(&mut slot, |&v| v >= 16, 64), (32, Some(64), false));
        assert_eq!(publish_instance_array(&mut slot, |&v| v >= 48, 64), (64, Some(32), true));
        assert_eq!(slot, Some(64));
    }

    #[test]
    fn rt_structure_alignment_cached_entries_and_post_build_pool_caps() {
        use super::{CachedDecodeEntry, CachedEntries, Structure, post_build_alloc_cap, post_build_cap_fits};

        assert_eq!(std::mem::align_of::<Structure>(), 32);

        let e0 = CachedDecodeEntry {
            geom: 0,
            source: 0x1000,
            bias: 4,
            triangles: 12,
            swap: false,
            src_bytes: 96,
            limit: 36,
            gpu: 0x2000,
        };
        let e1 = CachedDecodeEntry { geom: 1, gpu: 0x2100, ..e0 };
        let one = CachedEntries::One(e0);
        assert_eq!(one.len(), 1);
        assert_eq!(one.as_slice(), &[e0]);
        let many = CachedEntries::Many(vec![e0, e1].into_boxed_slice());
        assert_eq!(many.len(), 2);
        assert_eq!(many.as_slice(), &[e0, e1]);

        assert_eq!(post_build_alloc_cap(8), 4096);
        assert_eq!(post_build_alloc_cap(4096), 4096);
        assert_eq!(post_build_alloc_cap(4097), 8192);
        assert!(post_build_cap_fits(4096, 256));
        assert!(post_build_cap_fits(16 << 10, 256));
        assert!(!post_build_cap_fits(32 << 10, 256));
        assert!(!post_build_cap_fits(4096, 8192));
    }

    #[test]
    fn blas_async_record_coalescing_rules() {
        use windows::Win32::Graphics::Direct3D12::D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC;
        use super::{
            Job, MAX_COALESCED_BLAS_JOBS, can_coalesce_blas_builds, free_range_overlaps_jobs,
            mark_card_copied_post_bufs,
        };

        // Pure-BLAS builds on the same pending list coalesce across mixed rehydrate flags up to cap.
        assert!(can_coalesce_blas_builds(true, false, false, 1, 1, 1, 10, None));
        assert!(can_coalesce_blas_builds(true, false, false, 64, 192, 16, 12, None));
        // Exceeding cap stops coalescing.
        assert!(!can_coalesce_blas_builds(
            true,
            false,
            false,
            MAX_COALESCED_BLAS_JOBS,
            1,
            0,
            10,
            None,
        ));
        // Different pending list stops coalescing.
        assert!(!can_coalesce_blas_builds(false, false, false, 1, 1, 0, 10, None));
        // TLAS in either batch stops coalescing so TOP_CACHE / TopKeepAlive publishes immediately.
        assert!(!can_coalesce_blas_builds(true, true, false, 1, 1, 0, 10, None));
        assert!(!can_coalesce_blas_builds(true, false, true, 1, 1, 0, 10, None));
        // Any active waiter stops coalescing immediately so `wait_async_record` never
        // waits behind a 256-job mega-batch.
        assert!(!can_coalesce_blas_builds(true, false, false, 1, 1, 0, 10, Some(15)));
        assert!(!can_coalesce_blas_builds(true, false, false, 1, 1, 0, 15, Some(15)));
        assert!(!can_coalesce_blas_builds(true, false, false, 1, 1, 0, 16, Some(15)));

        // Disjoint Free* detection against accumulated BLAS jobs.
        let jobs = [
            Job { dest: 0x10_0000, placed_bytes: 0x2000, ..Default::default() },
            Job { dest: 0x20_0000, placed_bytes: 0, ..Default::default() },
        ];
        assert!(!free_range_overlaps_jobs(0x10_2000, 0x10_3000, &jobs));
        assert!(!free_range_overlaps_jobs(0x30_0000, 0x30_0001, &jobs));
        assert!(free_range_overlaps_jobs(0x10_1000, 0x10_1001, &jobs));
        assert!(free_range_overlaps_jobs(0x20_0000, 0x20_0001, &jobs));
        assert!(free_range_overlaps_jobs(0x0F_F000, 0x10_0100, &jobs));

        // Card-copied post-build buffer filter skips buffers whose posts are all regions::owned.
        let mut j0 = Job { dest: 0x1000, ..Default::default() };
        j0.posts.push(0xA000);
        let mut j1 = Job { dest: 0x2000, ..Default::default() };
        j1.posts.push(0xB000);
        let post_jobs = [j0, j1];
        let descs = [
            (D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC::default(), 0usize, Some((0u32, 0u32))),
            (D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC::default(), 1usize, Some((1u32, 0u32))),
        ];
        let mask = mark_card_copied_post_bufs(2, &post_jobs, &descs, |d| d == 0xB000);
        assert_eq!(mask, vec![false, true]);
    }

    #[test]
    fn pop_coalesced_record_job_bridges_disjoint_frees_and_respects_waiter_targets() {
        use std::collections::VecDeque;
        use std::sync::Arc;
        use super::{
            AsyncRecordJob, AsyncRecordPayload, AsyncRecordState, InflightSeqs, Job, TopKeeps,
            buildq, pop_coalesced_record_job,
        };

        let p1 = buildq::Pending::test_pending();
        let p2 = buildq::Pending::test_pending();
        let mk_build = |seq: u64, pending: &Arc<buildq::Pending>, dest: u64, rehydrate: bool| AsyncRecordJob {
            seq,
            ready: None,
            payload: AsyncRecordPayload::Builds {
                pending: Arc::clone(pending),
                copies: Vec::new(),
                jobs: vec![Job { dest, rehydrate, placed_bytes: 0x1000, ..Default::default() }],
                pre_post: None,
                cache_after: None,
                pending_keeps: TopKeeps::Empty,
            },
            post_dests: Vec::new(),
        };

        let mut st = AsyncRecordState {
            queue: VecDeque::new(),
            inflight_dests: InflightSeqs::default(),
            inflight_post_dests: InflightSeqs::default(),
            inflight_ranges: Vec::new(),
            inflight_top_holds: Vec::new(),
            waiter_targets: vec![4],
        };
        // seq 1: dynamic BLAS at 0x10000
        st.queue.push_back(mk_build(1, &p1, 0x10000, false));
        // seq 2: disjoint FreeAt at 0x90000 -> hoisted into pre_frees
        st.queue.push_back(AsyncRecordJob {
            seq: 2,
            ready: None,
            payload: AsyncRecordPayload::FreeAt { at: 0x90000 },
            post_dests: Vec::new(),
        });
        // seq 3: rehydrate BLAS at 0x20000 (mixed rehydrate!) -> coalesces into wave 1
        st.queue.push_back(mk_build(3, &p1, 0x20000, true));
        // seq 4: dynamic BLAS at 0x30000 (== waiter target 4) -> coalesces into wave 1!
        st.queue.push_back(mk_build(4, &p1, 0x30000, false));
        // seq 5: dynamic BLAS at 0x40000 (> waiter target 4) -> MUST stay queued!
        st.queue.push_back(mk_build(5, &p1, 0x40000, false));

        // Active waiter stops coalescing immediately so seq 1 flushes on its own without
        // hoisting or absorbing seq 2..=5.
        let popped_wait = pop_coalesced_record_job(&mut st).expect("waiter wave");
        assert_eq!(popped_wait.job.seq, 1);
        assert!(popped_wait.pre_frees.is_empty());
        assert_eq!(st.queue.len(), 4);
        assert_eq!(st.queue.front().unwrap().seq, 2);

        // Once waiters clear, disjoint FreeAt entries hoist into pre_frees and mixed-rehydrate
        // pure-BLAS jobs coalesce on the same pending list.
        st.waiter_targets.clear();
        let popped_free = pop_coalesced_record_job(&mut st).expect("standalone free");
        assert_eq!(popped_free.job.seq, 2);
        st.queue.insert(
            1,
            AsyncRecordJob {
                seq: 100,
                ready: None,
                payload: AsyncRecordPayload::FreeAt { at: 0x90000 },
                post_dests: Vec::new(),
            },
        );
        let popped = pop_coalesced_record_job(&mut st).expect("wave 1");
        assert_eq!(popped.job.seq, 5);
        assert_eq!(popped.pre_frees.len(), 1);
        assert_eq!(popped.pre_frees[0].seq, 100);
        match popped.job.payload {
            AsyncRecordPayload::Builds { jobs, .. } => {
                assert_eq!(jobs.len(), 3);
                assert_eq!(jobs[0].dest, 0x20000);
                assert!(jobs[0].rehydrate);
                assert_eq!(jobs[1].dest, 0x30000);
                assert!(!jobs[1].rehydrate);
                assert_eq!(jobs[2].dest, 0x40000);
                assert!(!jobs[2].rehydrate);
            }
            _ => panic!("expected Builds"),
        }
        assert!(st.queue.is_empty());

        // Next: overlapping FreeAt MUST stop coalescing and remain behind seq 5.
        st.queue.push_back(mk_build(5, &p1, 0x40000, false));
        st.queue.push_back(AsyncRecordJob {
            seq: 6,
            ready: None,
            payload: AsyncRecordPayload::FreeAt { at: 0x40000 },
            post_dests: Vec::new(),
        });
        st.queue.push_back(mk_build(7, &p1, 0x50000, false));
        let popped2 = pop_coalesced_record_job(&mut st).expect("wave 2");
        assert_eq!(popped2.job.seq, 5);
        assert!(popped2.pre_frees.is_empty());
        assert_eq!(st.queue.len(), 2);
        assert_eq!(st.queue.front().unwrap().seq, 6);

        // Trailing FreeAt followed by different Pending list MUST NOT be popped into pre_frees.
        st.queue.clear();
        st.queue.push_back(mk_build(8, &p1, 0x60000, false));
        st.queue.push_back(AsyncRecordJob {
            seq: 9,
            ready: None,
            payload: AsyncRecordPayload::FreeAt { at: 0x99000 },
            post_dests: Vec::new(),
        });
        st.queue.push_back(mk_build(10, &p2, 0x70000, false));
        let popped3 = pop_coalesced_record_job(&mut st).expect("wave 3");
        assert_eq!(popped3.job.seq, 8);
        assert!(popped3.pre_frees.is_empty());
        assert_eq!(st.queue.len(), 2);
        assert_eq!(st.queue.front().unwrap().seq, 9);
    }

    #[test]
    fn empty_tlas_fallback_policy_matrix() {
        use crate::rt::empty_tlas_fallback_enabled_for;
        // Default OFF on native Windows AMD; default ON on NVIDIA/Intel/Wine-RADV.
        assert!(!empty_tlas_fallback_enabled_for(None, true, false));
        assert!(empty_tlas_fallback_enabled_for(None, true, true));
        assert!(empty_tlas_fallback_enabled_for(None, false, false));
        assert!(empty_tlas_fallback_enabled_for(None, false, true));
        // Explicit env overrides always win (RX 6000 RT-off stability A/B).
        assert!(empty_tlas_fallback_enabled_for(Some(true), true, false));
        assert!(!empty_tlas_fallback_enabled_for(Some(false), false, false));
        assert!(!empty_tlas_fallback_enabled_for(Some(false), true, true));
    }

    #[test]
    fn drop_neutral_buf_policy_and_four_dispatch_audit() {
        use crate::rt::{drop_neutral_buf_clear_bits, drop_neutral_buf_enabled_for};
        // Default ON only when RT is off; `=0` disables; never runs when RT is on.
        assert!(drop_neutral_buf_enabled_for(None, true));
        assert!(!drop_neutral_buf_enabled_for(None, false));
        assert!(!drop_neutral_buf_enabled_for(Some(false), true));
        assert!(drop_neutral_buf_enabled_for(Some(true), true));
        assert!(!drop_neutral_buf_enabled_for(Some(true), false));
        // Verified miss scalars (`f607780d` k=6, `32ed072b` k=2); RMW/atomic/packed excluded.
        assert_eq!(drop_neutral_buf_clear_bits("f607780aa8e502d0", 6), Some(0x3F00_0000));
        assert_eq!(drop_neutral_buf_clear_bits("f607780aa8e502d0", 5), None);
        assert_eq!(drop_neutral_buf_clear_bits("32ed072b9f845048", 2), Some(0x7F7F_FFFF));
        assert_eq!(drop_neutral_buf_clear_bits("32ed072b9f845048", 0), None);
        assert_eq!(drop_neutral_buf_clear_bits("0873f80dd84a3c5c", 0), None);
        assert_eq!(drop_neutral_buf_clear_bits("0873f80dd84a3c5c", 8), None);
        assert_eq!(drop_neutral_buf_clear_bits("f22a76fcb967ee59", 0), None);
        assert_eq!(drop_neutral_buf_clear_bits("f22a76fcb967ee59", 8), None);
    }

    #[test]
    fn hw_rt_enabled_policy_matrix() {
        use crate::rt::{hw_rt_enabled_for, hw_rt_expected_off_for};
        // Default ON except AMD RDNA 2; explicit env overrides always win.
        assert!(hw_rt_enabled_for(None, false));
        assert!(!hw_rt_enabled_for(None, true));
        assert!(hw_rt_enabled_for(Some(true), true));
        assert!(!hw_rt_enabled_for(Some(false), false));

        // `hw_rt_expected_off_for` must include `no_rt_miss` (Pascal/Polaris) and
        // stay strictly equivalent to `!expected_on()` across all inputs.
        for disabled in [false, true] {
            for no_rt_miss in [false, true] {
                for asked in [None, Some(false), Some(true)] {
                    for rdna2 in [false, true] {
                        let expected_off = disabled || no_rt_miss || !hw_rt_enabled_for(asked, rdna2);
                        let got_off = hw_rt_expected_off_for(disabled, no_rt_miss, asked, rdna2);
                        assert_eq!(
                            got_off, expected_off,
                            "mismatch for disabled={disabled} no_rt_miss={no_rt_miss} asked={asked:?} rdna2={rdna2}"
                        );
                        if no_rt_miss {
                            assert!(got_off, "no_rt_miss must report hw_rt_expected_off=true");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn w14a13_tlas_visibility_and_env_guards() {
        use super::{Recorded, from_newest_submitted, parse_rt_stable_tops, parse_rt_tlas_guard, visible_version};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let mk = |list: u64, submitted: bool| Recorded {
            list,
            submitted: Arc::new(AtomicBool::new(submitted)),
            buildq_fence: None,
        };
        let first = mk(10, false);
        assert_eq!(visible_version(20, &first, &[], |r: &Recorded| r), None);
        assert_eq!(visible_version(10, &first, &[], |r: &Recorded| r), Some(None));
        first.submitted.store(true, Ordering::Release);
        assert_eq!(visible_version(20, &first, &[], |r: &Recorded| r), Some(None));

        let mut earlier = vec![mk(10, true)];
        let own = mk(20, false);
        assert_eq!(visible_version(20, &own, &earlier, |r| r), Some(None));
        assert_eq!(visible_version(40, &own, &earlier, |r| r), Some(Some(0)));
        earlier.push(own.clone());
        from_newest_submitted(&mut earlier, Recorded::submitted);
        assert_eq!(earlier.len(), 2);
        let foreign = mk(30, false);
        assert_eq!(visible_version(20, &foreign, &earlier, |r| r), Some(Some(1)));
        assert_eq!(visible_version(40, &foreign, &earlier, |r| r), Some(Some(0)));
        own.submitted.store(true, Ordering::Release);
        assert_eq!(visible_version(40, &foreign, &earlier, |r| r), Some(Some(1)));
        from_newest_submitted(&mut earlier, Recorded::submitted);
        assert_eq!(earlier.len(), 1);
        assert_eq!(earlier[0].list, 20);

        assert!(!parse_rt_tlas_guard(None));
        assert!(parse_rt_tlas_guard(Some("1")));
        assert!(parse_rt_stable_tops(None));
        assert!(!parse_rt_stable_tops(Some("0")));

        // WL-A6 invariant: never emit SM6 isfinite() in CS 5.1 RT shader code (comments excluded).
        let has_code_isfinite = |src: &str| {
            src.lines()
                .map(str::trim_start)
                .filter(|l| !l.starts_with("//"))
                .any(|l| l.contains("isfinite"))
        };
        assert!(!has_code_isfinite(super::INSTANCES));
        assert!(super::INSTANCES.contains("0x501502F9u"));
    }

    #[test]
    fn w14c_rt_segregate_refit_off_free_and_dirty_chunk_prune() {
        use super::{
            RefitTarget, dedup_by_ptr, pick_slab_id, private_refit_matches, prune_dirty_chunks,
            refit_target, rt_off_free_wanted,
        };
        // LARP_RT_COMPACT_SEGREGATE: keeps compacted slabs separate & fills busiest first.
        let candidates = [
            (1u64, false, 1024u64, 800u64, true),
            (2u64, true, 1024u64, 200u64, true),
            (3u64, true, 1024u64, 700u64, true),
        ];
        assert_eq!(pick_slab_id(candidates.into_iter(), 128, true, true), Some(3));
        assert_eq!(pick_slab_id(candidates.into_iter(), 128, false, true), Some(1));
        assert_eq!(pick_slab_id(candidates.into_iter(), 128, true, false), Some(1));

        // 37-legend b68b046: private RTAS refit overflow classifier.
        assert_eq!(refit_target(Some(512), 512, 1024), RefitTarget::Placed);
        assert_eq!(refit_target(Some(512), 1536, 1024), RefitTarget::Private);
        assert_eq!(refit_target(Some(2048), 1536, 1024), RefitTarget::Refuse);
        assert_eq!(refit_target(None, 1536, 1024), RefitTarget::Refuse);
        assert!(private_refit_matches(100, 100, None, false));
        assert!(private_refit_matches(100, 200, Some(200), true));
        assert!(!private_refit_matches(100, 200, Some(200), false));

        // 87-lnx-xsp: RT_OFF_FREE requires both switch and ray_tracing=off.
        assert!(rt_off_free_wanted("1", "off"));
        assert!(!rt_off_free_wanted("1", "low"));
        assert!(!rt_off_free_wanted("0", "off"));

        // 72-kittygasm 87a87c9: hold dedup & dirty 4 MiB chunk eviction.
        let mut vals = vec![3usize, 1, 3, 2, 1];
        dedup_by_ptr(&mut vals, |v| *v);
        assert_eq!(vals, vec![1, 2, 3]);
        let mut chunks: std::collections::BTreeMap<u64, std::sync::Arc<u32>> = std::collections::BTreeMap::new();
        chunks.insert(1, std::sync::Arc::new(10));
        chunks.insert(2, std::sync::Arc::new(20));
        let mut dirty = std::collections::BTreeSet::new();
        dirty.insert(2);
        let (clean, evicted) = prune_dirty_chunks(&chunks, &dirty);
        assert!(clean.contains_key(&1) && !clean.contains_key(&2));
        assert_eq!(evicted.len(), 1);
    }

    #[test]
    fn dirty_live_pages_skip_clean_pages_and_match_full_table() {
        use std::collections::{BTreeMap, BTreeSet};
        use super::{LIVE_CHUNK_SHIFT, parse_rt_dirty_live_table, update_dirty_live_pages};

        assert!(parse_rt_dirty_live_table(None));
        assert!(parse_rt_dirty_live_table(Some("1")));
        for off in ["0", " OFF ", "false", "no"] {
            assert!(!parse_rt_dirty_live_table(Some(off)));
        }

        let page_size = 1u64 << LIVE_CHUNK_SHIFT;
        let mut m: BTreeMap<u64, bool> = BTreeMap::new();
        let mut chunks: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut dirty: BTreeSet<u64> = BTreeSet::new();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut total_updated = 0u64;
        let mut total_skipped = 0u64;

        for step in 0..2000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let page = seed % 16;
            let at = page * page_size + [0, page_size - 256, (seed >> 8) % page_size & !0xFF][(seed >> 40) as usize % 3];
            let changed = if (seed >> 32) & 1 == 0 {
                m.remove(&at) == Some(false)
            } else {
                let top = (seed >> 33) & 3 == 0;
                m.insert(at, top) == Some(false) || !top
            };
            if changed {
                dirty.insert(at >> LIVE_CHUNK_SHIFT);
            }
            if step % 7 == 0 && !dirty.is_empty() {
                let (u, s) = update_dirty_live_pages(&mut chunks, std::mem::take(&mut dirty), |b| {
                    let lo = b << LIVE_CHUNK_SHIFT;
                    let hi = (b + 1) << LIVE_CHUNK_SHIFT;
                    let vals: Vec<u64> = m
                        .range(lo..hi)
                        .filter(|(_, top)| !**top)
                        .map(|(&addr, _)| addr)
                        .collect();
                    (!vals.is_empty()).then_some(vals)
                });
                total_updated += u;
                total_skipped += s;
                let expected: Vec<u64> = m.iter().filter(|(_, top)| !**top).map(|(&addr, _)| addr).collect();
                let actual: Vec<u64> = chunks.values().flatten().copied().collect();
                assert_eq!(actual, expected, "step {step}");
                assert!(chunks.values().all(|v| !v.is_empty()));
            }
        }
        assert!(total_updated > 0);
        assert!(total_skipped > 0);

        // Clean pages are never re-read when another page updates.
        let mut fixed_chunks: BTreeMap<u64, Vec<u64>> = BTreeMap::from([
            (0, vec![10]),
            (1, vec![page_size + 20]),
            (3, vec![3 * page_size + 30]),
        ]);
        let mut touched = Vec::new();
        let (updated, skipped) = update_dirty_live_pages(&mut fixed_chunks, [1u64, 2u64], |b| {
            touched.push(b);
            (b == 1).then_some(vec![page_size + 99])
        });
        assert_eq!(touched, vec![1, 2]);
        assert_eq!((updated, skipped), (2, 2));
        assert_eq!(fixed_chunks.get(&0), Some(&vec![10]));
        assert_eq!(fixed_chunks.get(&1), Some(&vec![page_size + 99]));
        assert!(!fixed_chunks.contains_key(&2));
        assert_eq!(fixed_chunks.get(&3), Some(&vec![3 * page_size + 30]));
    }

    #[test]
    fn ns3_4_2_dirty_page_bitset_math_and_incremental_hash_table_parity() {
        use std::collections::BTreeMap;
        use super::{
            DirtyPageBitset, LIVE_TABLE_PAGE_BYTES, fill_live_hash_table,
            patch_live_hash_table_page_entries, rt_hash_mix,
        };

        // 1. Multi-word bitset math across 64-bit word boundaries.
        let mut bs = DirtyPageBitset::default();
        assert_eq!(bs.dirty_count(), 0);
        bs.mark(0);
        bs.mark(63);
        bs.mark(64);
        bs.mark(127);
        bs.mark(128);
        bs.mark(64); // idempotent
        assert_eq!(bs.dirty_count(), 5);
        assert!(bs.is_dirty(0) && bs.is_dirty(63) && bs.is_dirty(64) && bs.is_dirty(127) && bs.is_dirty(128));
        assert!(!bs.is_dirty(1) && !bs.is_dirty(65) && !bs.is_dirty(200));
        assert_eq!(bs.take_dirty_pages(), vec![0, 63, 64, 127, 128]);
        assert_eq!(bs.dirty_count(), 0);

        // Byte-range spanning across 4 MiB page boundaries.
        bs.mark_byte_range(LIVE_TABLE_PAGE_BYTES - 8, 16);
        assert_eq!(bs.take_dirty_pages(), vec![0, 1]);
        bs.mark_byte_range(LIVE_TABLE_PAGE_BYTES * 3, 0);
        assert_eq!(bs.dirty_count(), 0);
        bs.mark_byte_range(LIVE_TABLE_PAGE_BYTES * 65, LIVE_TABLE_PAGE_BYTES * 2);
        assert_eq!(bs.take_dirty_pages(), vec![65, 66]);
        bs.mark(4);
        bs.clear();
        assert_eq!(bs.dirty_count(), 0);

        // 2. Incremental 4 MiB page patch vs fresh full rebuild across 500 add/update/evict steps.
        let make_chunk = |map: &BTreeMap<u64, (u64, u32)>, page: u64| -> (Vec<u64>, Vec<u32>) {
            let lo = page << super::LIVE_CHUNK_SHIFT;
            let hi = (page + 1) << super::LIVE_CHUNK_SHIFT;
            let mut t = Vec::new();
            let mut o = Vec::new();
            for (&k, &(gpu, off)) in map.range(lo..hi) {
                t.push(k);
                t.push(gpu);
                o.push(off);
            }
            (t, o)
        };
        let lookup = |ht: &[u64], ho: &[u32], mask: u32, key: u64| -> Option<(u64, u32)> {
            let mut slot = (rt_hash_mix(key as u32, (key >> 32) as u32) & mask) as usize;
            for _ in 0..=(mask as usize) {
                let k = ht[2 * slot];
                if k == key {
                    return Some((ht[2 * slot + 1], ho[slot]));
                }
                if k == 0 {
                    return None;
                }
                slot = (slot + 1) & (mask as usize);
            }
            None
        };

        let mut model: BTreeMap<u64, (u64, u32)> = BTreeMap::new();
        for p in 0..8u64 {
            for i in 0..9u64 {
                let k = (p << super::LIVE_CHUNK_SHIFT) + (i + 1) * 0x1000;
                model.insert(k, (0x9000_0000 + k, (p * 100 + i) as u32));
            }
        }
        let full_table_from = |m: &BTreeMap<u64, (u64, u32)>| -> (Vec<u64>, Vec<u32>) {
            let mut t = Vec::with_capacity(m.len() * 2);
            let mut o = Vec::with_capacity(m.len());
            for (&k, &(g, off)) in m {
                t.push(k);
                t.push(g);
                o.push(off);
            }
            (t, o)
        };
        let (init_t, init_o) = full_table_from(&model);
        let mut inc_ht = Vec::new();
        let mut inc_ho = Vec::new();
        let mask = fill_live_hash_table(&init_t, &init_o, &mut inc_ht, &mut inc_ho);
        assert_eq!(inc_ho.len(), 256); // 72 * 2 = 144 -> next_power_of_two = 256 (<= 50% load for <= 128 keys)
        let mut live_count = init_o.len() as isize;
        let mut page_cache: BTreeMap<u64, (Vec<u64>, Vec<u32>)> =
            (0..8u64).map(|p| (p, make_chunk(&model, p))).collect();
        let mut slot_dirty = DirtyPageBitset::default();

        // Unchanged page must report changed == false and delta == 0.
        let (same_t, same_o) = make_chunk(&model, 3);
        let (changed, delta) = patch_live_hash_table_page_entries(
            &mut inc_ht,
            &mut inc_ho,
            mask,
            &page_cache[&3].0,
            &page_cache[&3].1,
            &same_t,
            &same_o,
            &mut slot_dirty,
        )
        .unwrap();
        assert!(!changed && delta == 0 && slot_dirty.dirty_count() == 0);

        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        for step in 0..500u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let page = seed % 8;
            let slot_id = ((seed >> 8) % 16) + 1;
            let key = (page << super::LIVE_CHUNK_SHIFT) + slot_id * 0x1000;
            // Keep total live entries well below 50% of fixed capacity (`cap = 128` -> max 64,
            // wait init is 64 so cap = 256 -> max 128!).
            if (seed >> 16) & 1 == 0 {
                model.remove(&key);
            } else {
                model.insert(key, (0xA000_0000 + step * 0x100, (step & 0xFFFF) as u32));
            }
            let (new_t, new_o) = make_chunk(&model, page);
            let (old_t, old_o) = page_cache.get(&page).cloned().unwrap_or_default();
            let (_ch, d) = patch_live_hash_table_page_entries(
                &mut inc_ht,
                &mut inc_ho,
                mask,
                &old_t,
                &old_o,
                &new_t,
                &new_o,
                &mut slot_dirty,
            )
            .unwrap();
            live_count += d;
            page_cache.insert(page, (new_t, new_o));
            assert_eq!(live_count as usize, model.len(), "step {step}");

            if step % 25 == 0 {
                let (ft, fo) = full_table_from(&model);
                let mut ref_ht = Vec::new();
                let mut ref_ho = Vec::new();
                let ref_mask = fill_live_hash_table(&ft, &fo, &mut ref_ht, &mut ref_ho);
                for p in 0..8u64 {
                    for s in 1..=16u64 {
                        let k = (p << super::LIVE_CHUNK_SHIFT) + s * 0x1000;
                        assert_eq!(
                            lookup(&inc_ht, &inc_ho, mask, k),
                            lookup(&ref_ht, &ref_ho, ref_mask, k),
                            "step {step} key {k:#x}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ns3_4_2_ser_hint_only_and_ptlas_fail_closed() {
        assert!(super::indirect_rays::SER_HINT_ONLY);
        assert!(!super::ptlas::can_activate(true, 12, false));
        assert!(!super::ptlas::can_activate(false, 12, true));
        assert!(super::ptlas::can_activate(true, 12, true));
        // `prefer_sm610_translation` matrix: requires SM 6.10 + DXR 1.1+ + 6_10 replacements.
        assert!(super::prefer_sm610_translation(true, 12, true));
        assert!(super::prefer_sm610_translation(true, 11, true));
        assert!(!super::prefer_sm610_translation(false, 12, true));
        assert!(!super::prefer_sm610_translation(true, 10, true));
        assert!(!super::prefer_sm610_translation(true, 12, false));
    }

    #[test]
    fn ns3_4_2_pending_submission_unblocks_live_table_cache_and_idle_slab_borrow() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        // 1. Live pending-row freshness flips from unsubmitted -> stale once list submits.
        let flag = Arc::new(AtomicBool::new(false));
        let rec = super::Recorded {
            list: 7,
            submitted: Arc::clone(&flag),
            buildq_fence: None,
        };
        assert!(super::live_pending_still_current(&[]));
        assert!(super::live_pending_still_current(std::slice::from_ref(&rec)));
        flag.store(true, Ordering::Release);
        assert!(
            !super::live_pending_still_current(std::slice::from_ref(&rec)),
            "once all pending BLAS recording lists submit, live() must refresh and promote LiveGpu"
        );

        // 2. DirtyPageBitset tracks exact modified slot pages across backward-shift removal + insert.
        let mut htable = vec![0u64; 128];
        let mut hoffsets = vec![super::NONE; 64];
        let mut dirty = super::DirtyPageBitset::default();
        let (changed, delta) = super::patch_live_hash_table_page_entries(
            &mut htable,
            &mut hoffsets,
            63,
            &[],
            &[],
            &[0x1_0000_0000, 0xA_0000_0000, 0x1_0000_1000, 0xA_0000_1000],
            &[10, 20],
            &mut dirty,
        )
        .unwrap();
        assert!(changed);
        assert_eq!(delta, 2);
        assert_eq!(dirty.dirty_count(), 1);
        assert_eq!(dirty.take_dirty_pages(), vec![0]);
        assert_eq!(dirty.dirty_count(), 0);
    }

    #[test]
    fn ns3_4_2_live_table_incremental_up_to_64_dirty_pages_and_full_fallback_above_64() {
        use std::collections::BTreeMap;
        use super::{
            DirtyPageBitset, LIVE_CHUNK_SHIFT, LIVE_TABLE_INCREMENTAL_MAX_PAGES,
            fill_live_hash_table, live_table_incremental_allows,
            patch_live_hash_table_page_entries, rt_hash_mix,
        };

        assert_eq!(LIVE_TABLE_INCREMENTAL_MAX_PAGES, 64);

        // 1. Streaming bursts touching 17..=64 dirty pages stay incremental; >64 falls back cleanly.
        assert!(live_table_incremental_allows(16, 1024, 16, 4096));
        assert!(live_table_incremental_allows(17, 1024, 17, 4096));
        assert!(live_table_incremental_allows(48, 1024, 48, 4096));
        assert!(live_table_incremental_allows(64, 1024, 64, 4096));
        assert!(
            !live_table_incremental_allows(65, 1024, 65, 4096),
            "dirty_pages > 64 must fall back to full rebuild"
        );
        // Load-factor ceiling (>50%) still falls back cleanly even when dirty_pages <= 64.
        assert!(!live_table_incremental_allows(32, 2000, 100, 4096));

        // 2. End-to-end 64-dirty-page burst incremental patch parity vs fresh full rebuild
        //    (with 80 total 4 MiB pages x 8 entries = 640 entries, cap = 2048).
        let make_chunk = |map: &BTreeMap<u64, (u64, u32)>, page: u64| -> (Vec<u64>, Vec<u32>) {
            let lo = page << LIVE_CHUNK_SHIFT;
            let hi = (page + 1) << LIVE_CHUNK_SHIFT;
            let mut t = Vec::new();
            let mut o = Vec::new();
            for (&k, &(gpu, off)) in map.range(lo..hi) {
                t.push(k);
                t.push(gpu);
                o.push(off);
            }
            (t, o)
        };
        let lookup = |ht: &[u64], ho: &[u32], mask: u32, key: u64| -> Option<(u64, u32)> {
            let mut slot = (rt_hash_mix(key as u32, (key >> 32) as u32) & mask) as usize;
            for _ in 0..=(mask as usize) {
                let k = ht[2 * slot];
                if k == key {
                    return Some((ht[2 * slot + 1], ho[slot]));
                }
                if k == 0 {
                    return None;
                }
                slot = (slot + 1) & (mask as usize);
            }
            None
        };

        let mut model: BTreeMap<u64, (u64, u32)> = BTreeMap::new();
        for p in 0..80u64 {
            for i in 0..8u64 {
                let k = (p << LIVE_CHUNK_SHIFT) + (i + 1) * 0x1000;
                model.insert(k, (0x8000_0000 + k, (p * 16 + i) as u32));
            }
        }
        let mut init_t = Vec::with_capacity(model.len() * 2);
        let mut init_o = Vec::with_capacity(model.len());
        for (&k, &(g, off)) in &model {
            init_t.push(k);
            init_t.push(g);
            init_o.push(off);
        }
        let mut inc_ht = Vec::new();
        let mut inc_ho = Vec::new();
        let mask = fill_live_hash_table(&init_t, &init_o, &mut inc_ht, &mut inc_ho);
        let cur_cap = inc_ho.len();
        assert_eq!(cur_cap, 2048); // 640 * 2 = 1280 -> 2048

        let mut page_cache: BTreeMap<u64, (Vec<u64>, Vec<u32>)> =
            (0..80u64).map(|p| (p, make_chunk(&model, p))).collect();
        let mut live_entries = model.len();

        // Mutate exactly 64 pages in one burst: remove 1, update 1, add 2 per page (net +1/page = +64).
        let dirty_pages: Vec<u64> = (0..64u64).collect();
        for &p in &dirty_pages {
            let k_del = (p << LIVE_CHUNK_SHIFT) + 0x1000;
            let k_upd = (p << LIVE_CHUNK_SHIFT) + 0x2000;
            let k_add1 = (p << LIVE_CHUNK_SHIFT) + 0x9000;
            let k_add2 = (p << LIVE_CHUNK_SHIFT) + 0xA000;
            model.remove(&k_del);
            model.insert(k_upd, (0xC000_0000 + k_upd, 999));
            model.insert(k_add1, (0xD000_0000 + k_add1, 1001));
            model.insert(k_add2, (0xD000_0000 + k_add2, 1002));
        }

        let new_chunks: Vec<(u64, Vec<u64>, Vec<u32>)> = dirty_pages
            .iter()
            .map(|&p| {
                let (nt, no) = make_chunk(&model, p);
                (p, nt, no)
            })
            .collect();
        let peak_growth_upper: usize = new_chunks
            .iter()
            .map(|(p, _, no)| no.len().saturating_sub(page_cache[p].1.len()))
            .sum();
        assert_eq!(peak_growth_upper, 64);
        assert!(
            live_table_incremental_allows(new_chunks.len(), live_entries, peak_growth_upper, cur_cap),
            "64 dirty pages with +64 net growth must stay incremental"
        );

        let mut slot_dirty = DirtyPageBitset::default();
        let mut patched = 0usize;
        for (p, nt, no) in new_chunks {
            let (ot, oo) = &page_cache[&p];
            let (changed, delta) = patch_live_hash_table_page_entries(
                &mut inc_ht,
                &mut inc_ho,
                mask,
                ot,
                oo,
                &nt,
                &no,
                &mut slot_dirty,
            )
            .expect("64-page incremental patch must succeed");
            assert!(changed);
            assert_eq!(delta, 1);
            live_entries = live_entries.checked_add_signed(delta).unwrap();
            patched += 1;
            page_cache.insert(p, (nt, no));
        }
        assert_eq!(patched, 64);
        assert_eq!(live_entries, model.len());
        assert!(slot_dirty.dirty_count() >= 1);

        // Full reference table parity check across all 80 pages (64 dirty + 16 untouched).
        let mut ref_t = Vec::with_capacity(model.len() * 2);
        let mut ref_o = Vec::with_capacity(model.len());
        for (&k, &(g, off)) in &model {
            ref_t.push(k);
            ref_t.push(g);
            ref_o.push(off);
        }
        let mut ref_ht = Vec::new();
        let mut ref_ho = Vec::new();
        let ref_mask = fill_live_hash_table(&ref_t, &ref_o, &mut ref_ht, &mut ref_ho);
        for p in 0..80u64 {
            for s in 1..=10u64 {
                let k = (p << LIVE_CHUNK_SHIFT) + s * 0x1000;
                assert_eq!(
                    lookup(&inc_ht, &inc_ho, mask, k),
                    lookup(&ref_ht, &ref_ho, ref_mask, k),
                    "64-page burst parity mismatch at page={p} key={k:#x}"
                );
            }
        }
    }

    #[test]
    fn ns3_4_2_w20c8_idle_slab_borrow_helper() {
        // 3. W20C-8 idle slab borrow helper + kill-switch parser.
        assert!(super::parse_rt_idle_slab_borrow(None));
        assert!(super::parse_rt_idle_slab_borrow(Some("1")));
        assert!(!super::parse_rt_idle_slab_borrow(Some("0")));
        assert!(!super::parse_rt_idle_slab_borrow(Some("off")));
        let mut staging: std::collections::BTreeMap<u64, (u64, u64)> = std::collections::BTreeMap::from([
            (1, (4 << 20, 4096)), // busy
            (2, (2 << 20, 0)),    // non-standard len
            (3, (4 << 20, 0)),    // idle standard slab -> borrow!
        ]);
        let borrowed = super::pop_idle_matching_slab(&mut staging, |&(len, used)| {
            used == 0 && len == (4 << 20)
        });
        assert_eq!(borrowed, Some((4 << 20, 0)));
        assert!(!staging.contains_key(&3));
        assert!(staging.contains_key(&1));
        assert!(staging.contains_key(&2));
    }

    #[test]
    fn default_pool_mb_uses_three_vram_tiers() {
        assert_eq!(super::default_pool_mb(true, true), 128);
        assert_eq!(super::default_pool_mb(true, false), 128);
        assert_eq!(super::default_pool_mb(false, true), 256);
        assert_eq!(super::default_pool_mb(false, false), 512);
    }

    #[test]
    fn w15a7_pending_row_backward_shift_delete_and_exact_gen_resolution() {
        use super::{NONE, PendingRow, fill_live_hash_table, remove_from_hash_table, resolve_pending_rows, rt_hash_mix};

        let mut table = Vec::new();
        let mut offsets = Vec::new();
        let count = 64u64;
        for i in 1..=count {
            table.push(0x1_0000_0000 + i * 0x100);
            table.push(0x8_0000_0000 + i * 0x100);
            offsets.push(i as u32);
        }
        let mut htable = Vec::new();
        let mut hoffsets = Vec::new();
        let mask = fill_live_hash_table(&table, &offsets, &mut htable, &mut hoffsets);

        let lookup = |ht: &[u64], ho: &[u32], key: u64| -> Option<(u64, u32)> {
            let mut slot = (rt_hash_mix(key as u32, (key >> 32) as u32) & mask) as usize;
            for _ in 0..=(mask as usize) {
                let k = ht[2 * slot];
                if k == key {
                    return Some((ht[2 * slot + 1], ho[slot]));
                }
                if k == 0 {
                    return None;
                }
                slot = (slot + 1) & (mask as usize);
            }
            None
        };

        // Remove every odd key via resolve_pending_rows; confirm exact-gen late row stays,
        // same-list row stays, wrong-gen & unsubmitted rows are removed without breaking probes.
        let pending = vec![
            PendingRow { title: table[0], build_gen: 10, list: 1 }, // same list -> keep
            PendingRow { title: table[2], build_gen: 20, list: 2 }, // foreign submitted exact gen -> keep (late)
            PendingRow { title: table[4], build_gen: 30, list: 2 }, // wrong gen -> remove
            PendingRow { title: table[6], build_gen: 40, list: 2 }, // unsubmitted -> remove
        ];
        let (late, unresolved) = resolve_pending_rows(&mut htable, &mut hoffsets, mask, &pending, 1, |row| {
            match row.build_gen {
                10 => (true, false),
                20 => (true, true),
                _ => (false, false),
            }
        });
        assert_eq!((late, unresolved), (1, 2));
        assert!(lookup(&htable, &hoffsets, table[0]).is_some());
        assert!(lookup(&htable, &hoffsets, table[2]).is_some());
        assert!(lookup(&htable, &hoffsets, table[4]).is_none());
        assert!(lookup(&htable, &hoffsets, table[6]).is_none());

        // Stress-delete half the remaining keys and verify every survivor stays reachable.
        for i in (4..count as usize).step_by(2) {
            assert!(remove_from_hash_table(&mut htable, &mut hoffsets, mask, table[2 * i]));
        }
        for i in (4..count as usize).step_by(2) {
            assert!(lookup(&htable, &hoffsets, table[2 * i]).is_none());
        }
        for i in (5..count as usize).step_by(2) {
            let key = table[2 * i];
            assert_eq!(lookup(&htable, &hoffsets, key), Some((table[2 * i + 1], offsets[i])));
        }
        assert_eq!(hoffsets.iter().filter(|&&o| o == NONE).count(), htable.chunks_exact(2).filter(|p| p[0] == 0).count());
    }

    #[test]
    fn w16a_rdna2_amd_blackwell_policy_helpers() {
        use super::{
            full_tlas_builds_for, order_position_copies_for, private_tlas_scratch,
            rt_max_concurrent_builds_for, skip_unbuilt_on, stage_post_build_in_vram_for, update_scratch,
        };
        // 12-funk-larp 6f13867: skip unbuilt RT default ON on native AMD only.
        assert!(skip_unbuilt_on(None, false, true));
        assert!(!skip_unbuilt_on(None, true, true));
        assert!(!skip_unbuilt_on(None, false, false));
        assert!(!skip_unbuilt_on(Some("0"), false, true));
        assert!(skip_unbuilt_on(Some("1"), true, false));

        // 01-vodka #4979 & 62-linkoarts #4910: RDNA 2 scoped defaults (RDNA 3/4 stay off).
        assert!(order_position_copies_for(None, true, false));
        assert!(order_position_copies_for(None, false, true));
        assert!(!order_position_copies_for(None, false, false));
        assert!(!order_position_copies_for(Some("0"), true, false));
        assert!(order_position_copies_for(Some("1"), false, false));

        assert_eq!(rt_max_concurrent_builds_for(None, true), 4);
        assert_eq!(rt_max_concurrent_builds_for(None, false), 0);
        assert_eq!(rt_max_concurrent_builds_for(Some("0"), true), 0);
        assert_eq!(rt_max_concurrent_builds_for(Some("8"), false), 8);
        assert_eq!(rt_max_concurrent_builds_for(Some("bad"), true), 4);

        assert!(stage_post_build_in_vram_for(None, true, false));
        assert!(!stage_post_build_in_vram_for(None, true, true));
        assert!(!stage_post_build_in_vram_for(None, false, false));
        assert!(!stage_post_build_in_vram_for(Some("0"), true, false));
        assert!(stage_post_build_in_vram_for(Some("1"), false, false));

        // 01-vodka #3699: full TLAS rebuilds on AMD + short private scratch check.
        assert!(full_tlas_builds_for(None, true));
        assert!(!full_tlas_builds_for(None, false));
        assert!(!full_tlas_builds_for(Some("0"), true));
        assert!(full_tlas_builds_for(Some("1"), false));
        assert_eq!(update_scratch(true, 1024, 512), 1024);
        assert_eq!(update_scratch(true, 1024, 2048), 2048);
        assert_eq!(update_scratch(false, 1024, 512), 512);
        assert!(private_tlas_scratch(true, 0x1000, 512, 1024));
        assert!(!private_tlas_scratch(false, 0x1000, 512, 1024));
        assert!(!private_tlas_scratch(true, 0x1000, 1024, 1024));
        assert!(!private_tlas_scratch(true, 0, 512, 1024));
        assert!(!private_tlas_scratch(true, 0x1001, 512, 1024));
    }

    #[test]
    fn b2_e4_blas_template_keys_semantically_ignores_hdr46_and_invalidates() {
        let g0 = [
            0u32, 1, 0, 0, 53, 16, 300, 100, 0x2000, 0, 0x1000, 0, 12, 0,
        ];
        let h_a = super::blas_template_hash_from_words(0x10, 1, &[g0]);
        // Changing semantic vertex buffer VA changes the hash.
        let mut g_diff_vb = g0;
        g_diff_vb[10] = 0x5000;
        let h_b = super::blas_template_hash_from_words(0x10, 1, &[g_diff_vb]);
        assert_ne!(h_a, h_b);
        // Changing semantic stride/format/count changes the hash.
        let mut g_diff_stride = g0;
        g_diff_stride[12] = 16;
        assert_ne!(h_a, super::blas_template_hash_from_words(0x10, 1, &[g_diff_stride]));
        // `blas_template_hash_from_words` does not take transient `hdr[4..6]` at all.
        assert_eq!(h_a, super::blas_template_hash_from_words(0x10, 1, &[g0]));

        let ring = super::BlasTemplateRing::new();
        let dest = 0xDEAD_BEEF_0000u64;
        assert!(ring.get_matching(dest, h_a).is_none());
        let tpl = std::sync::Arc::new(super::BlasTemplate {
            sem_hash: h_a,
            copy_len: (4096, 100),
            decode_bytes: 768,
            decode_plan: vec![(0, true)].into_boxed_slice(),
        });
        ring.insert(dest, tpl);
        let hit = ring.get_matching(dest, h_a).expect("template hit");
        assert_eq!(hit.copy_len, (4096, 100));
        assert_eq!(hit.decode_bytes, 768);
        assert!(ring.get_matching(dest, h_b).is_none(), "semantic mismatch must miss");
        ring.invalidate(dest);
        assert!(ring.get_matching(dest, h_a).is_none(), "invalidated dest must miss");
        let st = ring.stats();
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 3);
        assert_eq!(st.evicts_collision, 0);
        assert_eq!(st.evicts_sem_change, 0);
        assert_eq!(st.evicts_gone, 1);
        assert_eq!(st.evicts_total(), 1);
        assert_eq!(st.hit_pct(), 25.0);
        assert_eq!(st.cap, super::blas_tpl_cap_for(std::env::var("LARP_RT_BLAS_TPL_LARGE").ok().as_deref()));
    }

    #[test]
    fn blas_template_large_cap_and_kill_switch() {
        assert_eq!(super::BLAS_TPL_RING_CAP_LARGE, 16384);
        assert_eq!(super::BLAS_TPL_RING_CAP_LEGACY, 2048);
        assert_eq!(super::blas_tpl_cap_for(None), 16384);
        assert_eq!(super::blas_tpl_cap_for(Some("1")), 16384);
        assert_eq!(super::blas_tpl_cap_for(Some("0")), 2048);
        assert_eq!(super::blas_tpl_cap_for(Some(" 0 ")), 2048);
        assert_eq!(super::blas_tpl_cap_for(Some("false")), 2048);
        assert_eq!(super::blas_tpl_cap_for(Some("off")), 2048);
        assert_eq!(super::blas_tpl_cap_for(Some("no")), 2048);

        let working_set = 4096usize;
        let large = super::BlasTemplateRing::with_capacity(super::BLAS_TPL_RING_CAP_LARGE);
        let legacy = super::BlasTemplateRing::with_capacity(super::BLAS_TPL_RING_CAP_LEGACY);
        for i in 0..working_set {
            let dest = 0x1_0000_0000u64 + (i as u64) * 0x1000;
            let sem = (i as u64) + 1;
            let tpl = std::sync::Arc::new(super::BlasTemplate {
                sem_hash: sem,
                copy_len: (256, 10),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            });
            large.insert(dest, tpl.clone());
            legacy.insert(dest, tpl);
        }
        for i in 0..working_set {
            let dest = 0x1_0000_0000u64 + (i as u64) * 0x1000;
            let sem = (i as u64) + 1;
            assert!(large.get_matching(dest, sem).is_some(), "large ring must retain entry {i}");
            let _ = legacy.get_matching(dest, sem);
        }
        let st_large = large.stats();
        let st_legacy = legacy.stats();
        assert_eq!(st_large.cap, 16384);
        assert_eq!(st_large.hits, working_set as u64);
        assert_eq!(st_large.misses, 0);
        assert_eq!(st_large.evicts_collision, 0);
        assert_eq!(st_large.evicts_sem_change, 0);
        assert_eq!(st_large.evicts_gone, 0);
        assert_eq!(st_legacy.cap, 2048);
        assert!(st_legacy.evicts_collision >= (working_set - 2048) as u64);
        assert!(st_legacy.misses >= (working_set - 2048) as u64);
    }

    #[test]
    fn blas_template_copy_len_insert_preserves_decode_plan() {
        let ring = super::BlasTemplateRing::with_capacity(super::BLAS_TPL_RING_CAP_LARGE);
        let dest = 0x2000_0000u64;
        let sem = 0xABC123u64;
        ring.insert(
            dest,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: sem,
                copy_len: (1024, 32),
                decode_bytes: 512,
                decode_plan: vec![(0, true), (256, false)].into_boxed_slice(),
            }),
        );
        // Same `(dest, sem_hash)` and `copy_len` with empty `decode_plan` must preserve full plan.
        ring.insert(
            dest,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: sem,
                copy_len: (1024, 32),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            }),
        );
        let hit = ring.get_matching(dest, sem).expect("template retained");
        assert_eq!(hit.copy_len, (1024, 32));
        assert_eq!(hit.decode_bytes, 512);
        assert_eq!(hit.decode_plan.as_ref(), &[(0, true), (256, false)]);

        // Same `(dest, sem_hash)` with updated `copy_len` and empty `decode_plan` merges copy_len
        // without wiping `decode_plan` or `decode_bytes`.
        ring.insert(
            dest,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: sem,
                copy_len: (2048, 64),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            }),
        );
        let hit2 = ring.get_matching(dest, sem).expect("template merged");
        assert_eq!(hit2.copy_len, (2048, 64));
        assert_eq!(hit2.decode_bytes, 512);
        assert_eq!(hit2.decode_plan.as_ref(), &[(0, true), (256, false)]);
        let st = ring.stats();
        assert_eq!(st.evicts_total(), 0);
    }

    #[test]
    fn blas_template_evicts_split_counters() {
        let ring = super::BlasTemplateRing::with_capacity(super::BLAS_TPL_RING_CAP_LEGACY);
        // 1. `evicts_gone`: invalidating a live slot counts once; repeating does not double-count.
        let dest_gone = 0x3000_0000u64;
        ring.insert(
            dest_gone,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: 1,
                copy_len: (64, 1),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            }),
        );
        ring.invalidate(dest_gone);
        ring.invalidate(dest_gone);
        let st = ring.stats();
        assert_eq!(st.evicts_gone, 1);
        assert_eq!(st.evicts_sem_change, 0);
        assert_eq!(st.evicts_collision, 0);

        // 2. `evicts_sem_change`: overwriting same `dest` with a different `sem_hash`.
        let dest_sem = 0x4000_0000u64;
        ring.insert(
            dest_sem,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: 10,
                copy_len: (64, 1),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            }),
        );
        ring.insert(
            dest_sem,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: 20,
                copy_len: (64, 1),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            }),
        );
        // Re-inserting same `dest` + `sem_hash` is NOT an eviction.
        ring.insert(
            dest_sem,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: 20,
                copy_len: (128, 2),
                decode_bytes: 256,
                decode_plan: vec![(0, true)].into_boxed_slice(),
            }),
        );
        let st = ring.stats();
        assert_eq!(st.evicts_gone, 1);
        assert_eq!(st.evicts_sem_change, 1);
        assert_eq!(st.evicts_collision, 0);

        // 3. `evicts_collision`: forcing a 17-way collision in the same bucket.
        let mask = super::BLAS_TPL_RING_CAP_LEGACY - 1;
        let base_bucket = super::BlasTemplateRing::hash(0x5000_0000, mask);
        let mut same_bucket = Vec::new();
        let mut cand = 0x5000_0000u64;
        while same_bucket.len() < super::BLAS_TPL_RING_PROBE_LEGACY + 1 {
            if super::BlasTemplateRing::hash(cand, mask) == base_bucket {
                same_bucket.push(cand);
            }
            cand += 0x100;
        }
        for (i, d) in same_bucket.into_iter().enumerate() {
            ring.insert(
                d,
                std::sync::Arc::new(super::BlasTemplate {
                    sem_hash: (i as u64) + 100,
                    copy_len: (64, 1),
                    decode_bytes: 0,
                    decode_plan: Box::new([]),
                }),
            );
        }
        let st = ring.stats();
        assert_eq!(st.evicts_gone, 1);
        assert_eq!(st.evicts_sem_change, 1);
        assert_eq!(st.evicts_collision, 1);
        assert_eq!(st.admit_rejected, 0);
        assert_eq!(st.evicts_total(), 3);
    }

    #[test]
    fn blas_tpl_admit_filters_1hit_thrash_and_preserves_static() {
        let mk_tpl = |sem: u64| {
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: sem,
                copy_len: (256, 8),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            })
        };

        // (a) 1-hit dynamic thrash on the same `dest` is rejected with 0 inserts.
        let ring = super::BlasTemplateRing::with_capacity_and_admit(
            super::BLAS_TPL_RING_CAP_LEGACY,
            true,
        );
        let dyn_dest = 0x6000_0000u64;
        let mut inserts = 0u64;
        for h in 1..=64u64 {
            assert!(ring.get_matching(dyn_dest, h).is_none());
            if ring.admit(dyn_dest, h) {
                ring.insert(dyn_dest, mk_tpl(h));
                inserts += 1;
            }
        }
        assert_eq!(inserts, 0);
        assert_eq!(ring.stats().admit_rejected, 64);
        assert_eq!(ring.stats().evicts_total(), 0);
        assert_eq!(ring.count.load(std::sync::atomic::Ordering::Relaxed), 0);

        // (b) 2nd repeat of identical `(dest, sem_hash)` admits; 3rd hits.
        let static_dest = 0x6001_0000u64;
        let h_static = 0xCAFE_BABEu64;
        assert!(ring.get_matching(static_dest, h_static).is_none());
        assert!(!ring.admit(static_dest, h_static));
        assert_eq!(ring.stats().admit_rejected, 65);
        assert!(ring.get_matching(static_dest, h_static).is_none());
        assert!(ring.admit(static_dest, h_static));
        ring.insert(static_dest, mk_tpl(h_static));
        assert_eq!(ring.stats().admit_rejected, 65);
        assert!(ring.get_matching(static_dest, h_static).is_some());

        // (c) Live static template is NOT evicted by 1-hit `sem_hash` mismatches or collisions.
        for h in 0x100..0x110u64 {
            assert!(ring.get_matching(static_dest, h).is_none());
            assert!(!ring.admit(static_dest, h));
        }
        assert!(
            ring.get_matching(static_dest, h_static).is_some(),
            "live static template must survive 1-hit sem_hash churn"
        );
        assert_eq!(ring.stats().evicts_sem_change, 0);
        assert_eq!(ring.stats().admit_rejected, 65 + 16);

        // Full probe bucket collision must also survive a 1-hit collider.
        let mask = super::BLAS_TPL_RING_CAP_LEGACY - 1;
        let bucket_base = 0x7000_0000u64;
        let bucket = super::BlasTemplateRing::hash(bucket_base, mask);
        let mut same_bucket = Vec::new();
        let mut cand = bucket_base;
        while same_bucket.len() < super::BLAS_TPL_RING_PROBE_LEGACY + 1 {
            if super::BlasTemplateRing::hash(cand, mask) == bucket {
                same_bucket.push(cand);
            }
            cand += 0x100;
        }
        let collider = same_bucket.pop().unwrap();
        for (i, &d) in same_bucket.iter().enumerate() {
            let h = 0x200 + i as u64;
            assert!(!ring.admit(d, h));
            assert!(ring.admit(d, h));
            ring.insert(d, mk_tpl(h));
        }
        assert!(!ring.admit(collider, 0x9999));
        assert_eq!(ring.stats().evicts_collision, 0);
        for (i, &d) in same_bucket.iter().enumerate() {
            assert!(ring.get_matching(d, 0x200 + i as u64).is_some());
        }

        // Legitimate permanent 2-hit change still replaces the old static template.
        let h_new = 0xBEEF_0001u64;
        assert!(!ring.admit(static_dest, h_new));
        assert!(ring.admit(static_dest, h_new));
        ring.insert(static_dest, mk_tpl(h_new));
        assert!(ring.get_matching(static_dest, h_new).is_some());
        assert_eq!(ring.stats().evicts_sem_change, 1);

        // (d) `invalidate` clears candidate state for both uninserted and live entries.
        let cand_only = 0x6002_0000u64;
        let h_cand = 0xDEAD_1234u64;
        assert!(!ring.admit(cand_only, h_cand));
        ring.invalidate(cand_only);
        assert!(
            !ring.admit(cand_only, h_cand),
            "invalidate must clear candidate state on empty slot"
        );
        assert!(ring.admit(cand_only, h_cand));

        ring.invalidate(static_dest);
        assert!(ring.get_matching(static_dest, h_new).is_none());
        assert!(
            !ring.admit(static_dest, h_new),
            "invalidate must clear candidate state on live slot"
        );
        assert!(ring.admit(static_dest, h_new));
        assert_eq!(ring.stats().evicts_gone, 1);
    }

    #[test]
    fn blas_tpl_admit_kill_switch_restores_1hit_insert() {
        assert!(super::parse_blas_tpl_admit(None));
        assert!(super::parse_blas_tpl_admit(Some("1")));
        assert!(!super::parse_blas_tpl_admit(Some("0")));
        assert!(!super::parse_blas_tpl_admit(Some(" 0 ")));
        assert!(!super::parse_blas_tpl_admit(Some("false")));
        assert!(!super::parse_blas_tpl_admit(Some("off")));
        assert!(!super::parse_blas_tpl_admit(Some("no")));

        let ring = super::BlasTemplateRing::with_capacity_and_admit(
            super::BLAS_TPL_RING_CAP_LEGACY,
            false,
        );
        let dest = 0x8000_0000u64;
        let h = 0x4242u64;
        assert!(ring.admit(dest, h), "kill-switch=0 must admit on first sighting");
        ring.insert(
            dest,
            std::sync::Arc::new(super::BlasTemplate {
                sem_hash: h,
                copy_len: (128, 4),
                decode_bytes: 0,
                decode_plan: Box::new([]),
            }),
        );
        assert!(ring.get_matching(dest, h).is_some());
        assert_eq!(ring.stats().admit_rejected, 0);
        assert_eq!(ring.stats().hits, 1);
    }

    #[test]
    fn fading_places_defers_six_frames_clears_overlap_and_preserves_same_addr() {
        let mut fp: super::FadingPlaces<u32> = super::FadingPlaces::default();
        let meta = |len, build_gen| super::FadingSlotMeta { len, build_gen, geom_sig: 0xAA };

        // Retire BLAS A at [0x1000, 0x2000) on frame 10 and BLAS B at [0x4000, 0x5000).
        fp.on_retire(10, 0x1000, 0x1000, meta(0x1000, 1), Some(101));
        fp.on_retire(10, 0x4000, 0x1000, meta(0x1000, 2), Some(202));
        assert!(fp.slots.contains_key(&0x1000));
        assert!(fp.slots.contains_key(&0x4000));

        // Same-address rebuild at 0x1000 must NOT clobber its fading entry.
        let dropped_same = fp.on_alloc(0x1000, 0x1000);
        assert!(dropped_same.is_empty());
        assert!(fp.slots.contains_key(&0x1000));
        assert_eq!(fp.fading.len(), 2);

        // Overlapping allocation at [0x4800, 0x5800) (`from != at`) MUST immediately clear B.
        let dropped_over = fp.on_alloc(0x4800, 0x1000);
        assert_eq!(dropped_over, vec![202]);
        assert!(!fp.slots.contains_key(&0x4000));
        assert!(fp.slots.contains_key(&0x1000));

        // Frame 15 (10 + 6 > 15): A stays quarantined.
        let (r15, p15, d15) = fp.retire_expired(15, |_| false);
        assert_eq!((r15, p15), (0, 0));
        assert!(d15.is_empty());
        assert!(fp.slots.contains_key(&0x1000));

        // Frame 16 with active rebuilt BLAS at 0x1000: slot is PRESERVED, expired entry dropped.
        let (r16, p16, d16) = fp.retire_expired(16, |a| a == 0x1000);
        assert_eq!((r16, p16), (0, 1));
        assert_eq!(d16, vec![101]);
        assert!(fp.slots.contains_key(&0x1000));

        // Retire BLAS C at 0x8000 on frame 20, then advance to frame 26 with NO active BLAS:
        // slot is cleared and retired counter advances.
        fp.on_retire(20, 0x8000, 0x1000, meta(0x1000, 3), Some(303));
        let (r26, p26, d26) = fp.retire_expired(26, |_| false);
        assert_eq!((r26, p26), (1, 0));
        assert_eq!(d26, vec![303]);
        assert!(!fp.slots.contains_key(&0x8000));
    }

    #[test]
    fn warn_once_hash_fires_once_across_threads() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static GLOBAL: Mutex<Option<crate::host::FastSet<Box<str>>>> = Mutex::new(None);
        thread_local! {
            static LOCAL: std::cell::RefCell<crate::host::FastSet<Box<str>>> = Default::default();
        }
        static HITS: AtomicUsize = AtomicUsize::new(0);
        for _ in 0..4 {
            super::warn_once_hash(&GLOBAL, &LOCAL, "deadbeef00000001", || {
                HITS.fetch_add(1, Ordering::Relaxed);
            });
        }
        let t = std::thread::spawn(|| {
            for _ in 0..4 {
                super::warn_once_hash(&GLOBAL, &LOCAL, "deadbeef00000001", || {
                    HITS.fetch_add(1, Ordering::Relaxed);
                });
                super::warn_once_hash(&GLOBAL, &LOCAL, "deadbeef00000002", || {
                    HITS.fetch_add(1, Ordering::Relaxed);
                });
            }
        });
        t.join().unwrap();
        assert_eq!(HITS.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn ns3_4_2_omm_rehydrate_registry_enrolls_matches_span_and_evicts() {
        use super::{EnrolledRehydrate, MAX_ENROLLED_OMM_REHYDRATES, OmmRehydrateRegistry};
        let mut reg = OmmRehydrateRegistry::default();
        let vb = 0x5000_0020u64;
        reg.enroll(EnrolledRehydrate {
            dest: 0x1000,
            hdr: [1, 2, 3, 4, 5, 6],
            source: 0x2000,
            build_gen: 7,
            retries: 0,
            vbs: vec![(vb, 32, 8)],
        });
        assert_eq!(reg.len(), 1);
        // Span covering `[0x5000_0000, 0x5000_1000)` matches quantized `vb = 0x5000_0020`.
        let out = reg.drain_for_vb_span(0x5000_0000, 0x5000_1000, 4);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].dest, 0x1000);
        assert_eq!(out[0].build_gen, 7);
        assert_eq!(reg.len(), 0);
        // Re-enroll and verify `evict_dest` removes both primary and reverse VB index.
        reg.enroll(EnrolledRehydrate {
            dest: 0x3000,
            hdr: [0; 6],
            source: 0,
            build_gen: 8,
            retries: 0,
            vbs: vec![(vb, 0, 12)],
        });
        assert!(reg.evict_dest(0x3000));
        assert!(reg.drain_for_vb_span(vb, vb + 64, 4).is_empty());
        // Verify bounded LRU eviction caps memory strictly.
        for i in 0..(MAX_ENROLLED_OMM_REHYDRATES as u64 + 10) {
            reg.enroll(EnrolledRehydrate {
                dest: 0x10_0000 + i * 16,
                hdr: [0; 6],
                source: 0,
                build_gen: i,
                retries: 0,
                vbs: vec![(0x20_0000 + i * 16, 0, 12)],
            });
        }
        assert_eq!(reg.len(), MAX_ENROLLED_OMM_REHYDRATES);
        // Oldest entries (0..10) were evicted cleanly.
        assert!(reg.drain_for_vb_span(0x20_0000, 0x20_0000 + 10 * 16, 16).is_empty());
    }

    #[test]
    fn ns3_4_2_scan_leaf_chunk_records_mixed_when_non_opaque_precedes_opaque() {
        use super::{LEAF_NON_OPAQUE, LEAF_SEEN, scan_leaf_chunk};
        let mut chunk = Vec::new();
        // geom 0: non-opaque first, opaque second; geom 1: still waiting for non-opaque.
        for (gi, _) in [(0u32, 0u8), (0u32, 1u8), (1u32, 1u8)] {
            chunk.extend_from_slice(&gi.to_le_bytes()[..3]);
        }
        chunk.extend_from_slice(&[0u8, 1u8, 1u8]);
        let mut states = [0u8, 0u8];
        let mut rem = 2usize;
        assert!(!scan_leaf_chunk(&chunk, 3, &mut states, &mut rem, None));
        assert_eq!(rem, 1);
        assert_eq!(states[0], LEAF_NON_OPAQUE | LEAF_SEEN);
        assert_eq!(states[1], LEAF_SEEN);
    }

    #[test]
    fn ns3_7_5_cold_blas_demotion_gates_vram_uma_committed_and_frame_age() {
        use super::{
            COLD_BLAS_DEMOTE_FRAMES, cold_blas_demotion_enabled_for, should_demote_cold_slab,
        };
        assert!(cold_blas_demotion_enabled_for(8 << 30, false));
        assert!(cold_blas_demotion_enabled_for(12 << 30, false));
        assert!(!cold_blas_demotion_enabled_for((12 << 30) + 1, false));
        assert!(!cold_blas_demotion_enabled_for(16 << 30, false));
        assert!(!cold_blas_demotion_enabled_for(8 << 30, true));
        assert!(!cold_blas_demotion_enabled_for(0, false));

        assert!(!should_demote_cold_slab(119, 0, false, true, 4096));
        assert!(should_demote_cold_slab(COLD_BLAS_DEMOTE_FRAMES, 0, false, true, 4096));
        assert!(!should_demote_cold_slab(500, 0, true, true, 4096)); // already demoted
        assert!(!should_demote_cold_slab(500, 0, false, false, 4096)); // placed resource
        assert!(!should_demote_cold_slab(500, 0, false, true, 0)); // empty slab
    }
}
