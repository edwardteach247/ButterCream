//! `NS3-4.2` — `D3D12_HEAP_TYPE_DEFAULT` VRAM `build_b` Loop 1 / Loop 5 `ExecuteIndirect`.
//!
//! Eliminates both:
//! 1. The `+0.39 ms` `1440p` PCIe read stall from executing `ExecuteIndirect` directly out
//!    of `UPLOAD` RAM (all argument records copy into `D3D12_HEAP_TYPE_DEFAULT` VRAM and
//!    transition to `D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT`), and
//! 2. Intra-command-list `EXECUTE_INDIRECT -> COPY` pipeline drains (by ping-ponging across
//!    4 disjoint `1 MiB` `DEFAULT`-VRAM ring buffers = `4 MiB` total VRAM so consecutive
//!    batches on the same command list copy into an untouched `DEFAULT` resource with
//!    `SYNC_NONE / ACCESS_NO_ACCESS -> SYNC_COPY / ACCESS_COPY_DEST`), plus
//! 3. `const_plan` fallback misses on translated shaders whose `title_ridx` constants split
//!    across 2–3 non-contiguous slices inside `user_data`.
//!
//! Default OFF (Bucket 4, `regressions-and-decisions.md` §6.27 — 3-regime `100% IndFlip`
//! verdict on RTX 3080 Ti found `DefaultBank` strictly slower and `GpuUpload` +0.87..+1.17 ms
//! downtown). Opt in explicitly with `LARP_RT_BUILD_INDIRECT=1` (legacy alias
//! `LARP_RT_BUILD_B_DEFAULT_INDIRECT=1` also accepted) for re-evaluation.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
    D3D12_BARRIER_ACCESS_NO_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0,
    D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
    D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_TYPE_BUFFER, D3D12_BUFFER_BARRIER,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_NONE,
    D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandSignature,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::indirect::{
    MDEI_MAX_CONSTS, MDEI_MAX_DESCS, MDEI_MAX_VBVS, MdeiSigKey, PART, RtBuildDispatchItem,
    expanded_mesh_dispatch_signature, mdei_alloc_upload_offset, mdei_command_signature_raw,
};

/// Number of disjoint `DEFAULT`-VRAM ring buffers rotated across consecutive batches on
/// non-ReBAR GPUs (`16 × 256 KiB = 4 MiB` total VRAM — eliminates `EXECUTE_INDIRECT -> COPY`
/// drains up to 16 back-to-back batches per command list with the same 4 MiB budget).
pub(crate) const DEFAULT_RING_SLOTS: usize = 16;
/// Capacity of each ping-pong `DEFAULT`-VRAM ring buffer (`256 KiB`, 4 quadrants × 64 KiB,
/// max single batch `32 KiB` = `1,170+` items at 28 B/item).
pub(crate) const DEFAULT_RING_SLOT_BYTES: u64 = 256 << 10;
/// Capacity of the direct ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` ring buffer (`4 MiB`,
/// 4 quadrants × 1 MiB, max single batch `512 KiB`) used when `card_mapped_buffer` is available
/// (zero `CopyBufferRegion`, zero `SyncCE`, zero Enhanced Barriers, 100% VRAM-resident).
pub(crate) const GPU_UPLOAD_RING_BYTES: u64 = 4 << 20;
const RING_QUADRANTS: usize = 4;
const RING_ALIGN: u64 = 256;

static BATCHES: AtomicU64 = AtomicU64::new(0);
static ITEMS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DEFAULT_CALLS: AtomicU64 = AtomicU64::new(0);
static MULTISLICE_BATCHES: AtomicU64 = AtomicU64::new(0);
static ZERO_STALL_COPIES: AtomicU64 = AtomicU64::new(0);
static DIRECT_GPU_UPLOAD_CALLS: AtomicU64 = AtomicU64::new(0);
static DIRECT_HOST_BATCHES: AtomicU64 = AtomicU64::new(0);
static DIRECT_HOST_ITEMS: AtomicU64 = AtomicU64::new(0);
static DIRECT_HOST_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Pure env parser for `LARP_RT_BUILD_DIRECT_BATCH` (default ON; `0|off|false|no` disables).
#[inline]
pub(crate) fn parse_direct_batch_enabled(raw: Option<&str>) -> bool {
    raw.is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

/// Whether the zero-barrier direct host batch path is active for `build_b` Loop 1 & Loop 5
/// when `ExecuteIndirect` is OFF (default ON; kill-switch `LARP_RT_BUILD_DIRECT_BATCH=0`).
#[inline]
pub(crate) fn direct_batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_direct_batch_enabled(std::env::var("LARP_RT_BUILD_DIRECT_BATCH").ok().as_deref());
        tracing::info!(
            on,
            "rt::build_b: zero-barrier direct host batching (default ON; LARP_RT_BUILD_DIRECT_BATCH=0 kill-switch)"
        );
        on
    })
}

/// Pure env parser for `LARP_RT_BUILD_B_DEFAULT_INDIRECT` / `LARP_RT_BUILD_INDIRECT`
/// (default OFF per Bucket 4 §6.27; explicit `=1|on|true|yes` opts in, and
/// `LARP_RT_BUILD_B_DEFAULT_INDIRECT` takes precedence over `LARP_RT_BUILD_INDIRECT`).
#[inline]
pub(crate) fn parse_enabled(specific_raw: Option<&str>, legacy_raw: Option<&str>) -> bool {
    let parse_one = |raw: &str| -> Option<bool> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(true),
            "0" | "off" | "false" | "no" => Some(false),
            _ => None,
        }
    };
    specific_raw
        .and_then(parse_one)
        .or_else(|| legacy_raw.and_then(parse_one))
        .unwrap_or(false)
}

/// Whether `DEFAULT`-VRAM `build_b` `ExecuteIndirect` is active (default OFF; Bucket 4 §6.27).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(
            std::env::var("LARP_RT_BUILD_B_DEFAULT_INDIRECT").ok().as_deref(),
            std::env::var("LARP_RT_BUILD_INDIRECT").ok().as_deref(),
        );
        tracing::info!(
            on,
            slots = DEFAULT_RING_SLOTS,
            slot_kb = DEFAULT_RING_SLOT_BYTES >> 10,
            "rt::build_b: DEFAULT-VRAM ping-pong ExecuteIndirect (default OFF per Bucket 4; LARP_RT_BUILD_INDIRECT=1 opts in)"
        );
        on
    })
}

/// Stage 0 counters snapshot: `(batches, items, fallbacks, default_calls, multislice_batches, zero_stall_copies)`.
#[inline]
pub(crate) fn stage0_stats() -> (u64, u64, u64, u64, u64, u64) {
    (
        BATCHES.load(Ordering::Relaxed),
        ITEMS.load(Ordering::Relaxed),
        FALLBACKS.load(Ordering::Relaxed),
        DEFAULT_CALLS.load(Ordering::Relaxed),
        MULTISLICE_BATCHES.load(Ordering::Relaxed),
        ZERO_STALL_COPIES.load(Ordering::Relaxed),
    )
}

/// Fence-guarded 4-quadrant ring allocator for one `D3D12_HEAP_TYPE_DEFAULT` VRAM slot.
struct DefaultQuadRing {
    cursor: AtomicU64,
    quad_retire_frame: [AtomicU64; RING_QUADRANTS],
}

impl DefaultQuadRing {
    const fn new() -> Self {
        Self {
            cursor: AtomicU64::new(0),
            quad_retire_frame: [const { AtomicU64::new(0) }; RING_QUADRANTS],
        }
    }

    fn alloc_with(&self, cap: u64, size: u64, align: u64, cur_frame: u64, landed_frame: u64) -> Option<u64> {
        let quad_size = cap / RING_QUADRANTS as u64;
        let max_alloc = quad_size / 2;
        if size == 0 || size > max_alloc || !align.is_power_of_two() {
            return None;
        }
        let mask = align - 1;
        let mut pos = self.cursor.load(Ordering::Relaxed);
        loop {
            let cur_quad_abs = pos / quad_size;
            let cur_quad = (cur_quad_abs as usize) & (RING_QUADRANTS - 1);
            let cur_off = pos % cap;
            let quad_end = (cur_quad as u64 + 1) * quad_size;
            let aligned = (cur_off + mask) & !mask;
            let (start, target_quad, next_pos) = if aligned + size <= quad_end {
                (aligned, cur_quad, pos + (aligned - cur_off) + size)
            } else {
                let next_quad = (cur_quad + 1) & (RING_QUADRANTS - 1);
                let next_start = next_quad as u64 * quad_size;
                let next_abs = (cur_quad_abs + 1) * quad_size + size;
                (next_start, next_quad, next_abs)
            };
            if start == target_quad as u64 * quad_size {
                let retire = self.quad_retire_frame[target_quad].load(Ordering::Acquire);
                if retire != 0 && landed_frame < retire {
                    return None;
                }
            }
            let exited_cur_quad = (next_pos / quad_size) > cur_quad_abs;
            match self
                .cursor
                .compare_exchange_weak(pos, next_pos, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    if exited_cur_quad {
                        self.quad_retire_frame[cur_quad]
                            .fetch_max(cur_frame.saturating_add(1), Ordering::AcqRel);
                    }
                    return Some(start);
                }
                Err(actual) => pos = actual,
            }
        }
    }

    #[inline]
    fn alloc(&self, cap: u64, size: u64, align: u64) -> Option<u64> {
        self.alloc_with(
            cap,
            size,
            align,
            crate::frame::current(),
            crate::host::last_landed_frame(),
        )
    }
}

struct DefaultRingSlot {
    buf: ID3D12Resource,
    cap: u64,
    ring: DefaultQuadRing,
}
// SAFETY: D3D12 resources are free-threaded; `DefaultQuadRing` hands out disjoint
// 256-byte-aligned sub-ranges guarded by per-quadrant landed-frame fences.
unsafe impl Send for DefaultRingSlot {}
unsafe impl Sync for DefaultRingSlot {}

impl DefaultRingSlot {
    /// Returns a unique odd per-slot marker key for `HostList::first(...)` so
    /// per-list Enhanced Barrier reuse tracking never collides with 8-byte-aligned
    /// COM pointers in `HostList::kept_ids` and never races across concurrent lists.
    #[inline]
    fn list_marker_id(&self) -> usize {
        slot_marker_id_from_ptr(&self.ring as *const DefaultQuadRing as usize)
    }
}

#[inline]
pub(crate) const fn slot_marker_id_from_ptr(addr: usize) -> usize {
    addr | 1
}

struct DefaultRingBank {
    slots: [DefaultRingSlot; DEFAULT_RING_SLOTS],
    next_slot: AtomicU64,
}

/// Direct persistently-mapped ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` (or CVV) VRAM ring
/// (`COMMON` state with implicit promote/decay to `INDIRECT_ARGUMENT`, matching `indirect.rs`
/// Direct MDEI). Writes indirect args straight into local VRAM + `_mm_sfence()` with zero
/// `CopyBufferRegion` (`0 SyncCE`), zero subchannel switches, and zero barrier drains.
struct GpuUploadRing {
    buf: ID3D12Resource,
    ptr: *mut u32,
    cap: u64,
    ring: DefaultQuadRing,
}
// SAFETY: D3D12 resources are free-threaded; `DefaultQuadRing` hands out disjoint
// 256-byte-aligned sub-ranges guarded by per-quadrant landed-frame fences.
unsafe impl Send for GpuUploadRing {}
unsafe impl Sync for GpuUploadRing {}

enum BuildBIndirectBank {
    GpuUpload(GpuUploadRing),
    DefaultBank(DefaultRingBank),
}

#[inline(always)]
fn flush_wc_writes() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `sfence` guarantees write-combining BAR1 stores reach VRAM before submit.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

fn create_default_ring_buffer(cap: u64, slot_idx: usize) -> Option<ID3D12Resource> {
    let h = crate::host::host()?;
    let buf = crate::heaps::buffer(
        &h.device,
        crate::heaps::Kind::Card,
        crate::hostmem::Pool::RayTracing,
        cap,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_FLAG_NONE,
    )
    .or_else(|| {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: cap,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain committed `D3D12_HEAP_TYPE_DEFAULT` VRAM buffer creation.
        let res = unsafe {
            h.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        };
        match res {
            Ok(()) => made.inspect(|b| {
                crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, b);
            }),
            Err(e) => {
                tracing::warn!(error = %e, slot_idx, cap, "rt::build_b: DEFAULT VRAM slot alloc failed");
                None
            }
        }
    })?;
    crate::host::name(&buf, || format!("rt::build_b default indirect slot[{slot_idx}] {cap:#x}"));
    Some(buf)
}

fn indirect_bank() -> Option<&'static BuildBIndirectBank> {
    static BANK: OnceLock<Option<BuildBIndirectBank>> = OnceLock::new();
    BANK.get_or_init(|| {
        if let Some(h) = crate::host::host()
            && let Some((buf, ptr)) =
                h.card_mapped_buffer(crate::hostmem::Pool::RayTracing, GPU_UPLOAD_RING_BYTES)
            && !ptr.is_null()
        {
            crate::host::name(&buf, || {
                format!("rt::build_b gpu-upload indirect ring {GPU_UPLOAD_RING_BYTES:#x}")
            });
            tracing::info!(
                ring_mb = GPU_UPLOAD_RING_BYTES >> 20,
                "rt::build_b: allocated direct ReBAR GPU_UPLOAD VRAM indirect ring (zero CopyBufferRegion / zero SyncCE)"
            );
            return Some(BuildBIndirectBank::GpuUpload(GpuUploadRing {
                buf,
                ptr: ptr.cast::<u32>(),
                cap: GPU_UPLOAD_RING_BYTES,
                ring: DefaultQuadRing::new(),
            }));
        }
        let mut built = Vec::with_capacity(DEFAULT_RING_SLOTS);
        for i in 0..DEFAULT_RING_SLOTS {
            let buf = create_default_ring_buffer(DEFAULT_RING_SLOT_BYTES, i)?;
            built.push(DefaultRingSlot {
                buf,
                cap: DEFAULT_RING_SLOT_BYTES,
                ring: DefaultQuadRing::new(),
            });
        }
        let slots: [DefaultRingSlot; DEFAULT_RING_SLOTS] = built.try_into().ok()?;
        tracing::info!(
            slots = DEFAULT_RING_SLOTS,
            slot_kb = DEFAULT_RING_SLOT_BYTES >> 10,
            total_mb = (DEFAULT_RING_SLOTS as u64 * DEFAULT_RING_SLOT_BYTES) >> 20,
            "rt::build_b: allocated 16-slot ping-pong DEFAULT VRAM indirect bank"
        );
        Some(BuildBIndirectBank::DefaultBank(DefaultRingBank {
            slots,
            next_slot: AtomicU64::new(0),
        }))
    })
    .as_ref()
}

/// Allocates a 256-byte-aligned sub-range from the next ping-pong `DEFAULT`-VRAM slot,
/// returning `(resource, byte_offset, per_list_marker_id)`.
fn alloc_default_slot(bank: &'static DefaultRingBank, size: u64) -> Option<(&'static ID3D12Resource, u64, usize)> {
    let start_slot = (bank.next_slot.fetch_add(1, Ordering::Relaxed) as usize) % DEFAULT_RING_SLOTS;
    for probe in 0..DEFAULT_RING_SLOTS {
        let slot = &bank.slots[(start_slot + probe) % DEFAULT_RING_SLOTS];
        if let Some(off) = slot.ring.alloc(slot.cap, size, RING_ALIGN) {
            return Some((&slot.buf, off, slot.list_marker_id()));
        }
    }
    None
}

/// Writes `words` directly into the persistently-mapped `GPU_UPLOAD` VRAM ring and flushes WC.
fn alloc_gpu_upload_direct(ring: &'static GpuUploadRing, words: &[u32], bytes: u64) -> Option<(&'static ID3D12Resource, u64)> {
    let off = ring.ring.alloc(ring.cap, bytes, RING_ALIGN)?;
    // SAFETY: disjoint 256-byte-aligned slice inside persistently-mapped `GPU_UPLOAD` ring.
    unsafe {
        std::ptr::copy_nonoverlapping(words.as_ptr(), ring.ptr.add((off / 4) as usize), words.len());
    }
    flush_wc_writes();
    Some((&ring.buf, off))
}

/// ABA-safe key for caching immutable per-pipeline `build_b` indirect dispatch plans in TLS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PlanCacheKey {
    pso_raw: usize,
    root_raw: usize,
    name_id: u32,
    title_ridx: u8,
    num_consts: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CachedPlanValue {
    Ready {
        plan: ConstPlan,
        sig_raw: *mut std::ffi::c_void,
        used_multislice: bool,
    },
    Rejected(usize),
}

const PLAN_CACHE_SLOTS: usize = 16;

struct BuildBPlanCache {
    len: usize,
    victim: usize,
    keys: [PlanCacheKey; PLAN_CACHE_SLOTS],
    vals: [CachedPlanValue; PLAN_CACHE_SLOTS],
}

impl BuildBPlanCache {
    const fn new() -> Self {
        Self {
            len: 0,
            victim: 0,
            keys: [PlanCacheKey {
                pso_raw: 0,
                root_raw: 0,
                name_id: 0,
                title_ridx: 0,
                num_consts: 0,
            }; PLAN_CACHE_SLOTS],
            vals: [CachedPlanValue::Rejected(0); PLAN_CACHE_SLOTS],
        }
    }

    #[inline]
    fn get(&self, key: PlanCacheKey) -> Option<CachedPlanValue> {
        for i in 0..self.len {
            if self.keys[i] == key {
                return Some(self.vals[i]);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: PlanCacheKey, val: CachedPlanValue) {
        for i in 0..self.len {
            if self.keys[i] == key {
                self.vals[i] = val;
                return;
            }
        }
        let slot = if self.len < PLAN_CACHE_SLOTS {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = self.victim;
            self.victim = (s + 1) & (PLAN_CACHE_SLOTS - 1);
            s
        };
        self.keys[slot] = key;
        self.vals[slot] = val;
    }
}

thread_local! {
    static PLAN_CACHE: std::cell::RefCell<BuildBPlanCache> =
        const { std::cell::RefCell::new(BuildBPlanCache::new()) };
    static DIRECT_PLAN_CACHE: std::cell::RefCell<DirectPlanCache> =
        const { std::cell::RefCell::new(DirectPlanCache::new()) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CachedDirectPlan {
    Ready { plan: ConstPlan, host_param_u8: u8 },
    Rejected(usize),
}

struct DirectPlanCache {
    len: usize,
    victim: usize,
    keys: [PlanCacheKey; PLAN_CACHE_SLOTS],
    vals: [CachedDirectPlan; PLAN_CACHE_SLOTS],
}

impl DirectPlanCache {
    const fn new() -> Self {
        Self {
            len: 0,
            victim: 0,
            keys: [PlanCacheKey {
                pso_raw: 0,
                root_raw: 0,
                name_id: 0,
                title_ridx: 0,
                num_consts: 0,
            }; PLAN_CACHE_SLOTS],
            vals: [CachedDirectPlan::Rejected(0); PLAN_CACHE_SLOTS],
        }
    }

    #[inline]
    fn get(&self, key: PlanCacheKey) -> Option<CachedDirectPlan> {
        for i in 0..self.len {
            if self.keys[i] == key {
                return Some(self.vals[i]);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, key: PlanCacheKey, val: CachedDirectPlan) {
        for i in 0..self.len {
            if self.keys[i] == key {
                self.vals[i] = val;
                return;
            }
        }
        let slot = if self.len < PLAN_CACHE_SLOTS {
            let s = self.len;
            self.len += 1;
            s
        } else {
            let s = self.victim;
            self.victim = (s + 1) & (PLAN_CACHE_SLOTS - 1);
            s
        };
        self.keys[slot] = key;
        self.vals[slot] = val;
    }
}

/// Enhanced Barrier tuple for `DEFAULT`-VRAM indirect argument staging.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DefaultBarrierSpec {
    pub(crate) sync_before: D3D12_BARRIER_SYNC,
    pub(crate) sync_after: D3D12_BARRIER_SYNC,
    pub(crate) access_before: D3D12_BARRIER_ACCESS,
    pub(crate) access_after: D3D12_BARRIER_ACCESS,
    pub(crate) offset: u64,
    pub(crate) size: u64,
}

/// Pre-copy Enhanced Barrier into a `DEFAULT`-VRAM indirect ring slot.
/// Fresh slots strictly exclusive to one command list and one `ExecuteCommandLists` scope
/// may pass `false` (`SYNC_NONE / ACCESS_NO_ACCESS -> SYNC_COPY / COPY_DEST`).
/// Cross-list shared ring banks MUST pass `true` (`shared_ring_pre_copy_barrier()`) because
/// another command list in the same `ExecuteCommandLists` call may already have accessed the
/// same slot buffer (`D3D12 id=1417`).
#[inline]
pub(crate) const fn pre_copy_barrier(same_list_reused: bool) -> DefaultBarrierSpec {
    if same_list_reused {
        DefaultBarrierSpec {
            sync_before: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
            sync_after: D3D12_BARRIER_SYNC_COPY,
            access_before: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
            access_after: D3D12_BARRIER_ACCESS_COPY_DEST,
            offset: 0,
            size: u64::MAX,
        }
    } else {
        DefaultBarrierSpec {
            sync_before: D3D12_BARRIER_SYNC_NONE,
            sync_after: D3D12_BARRIER_SYNC_COPY,
            access_before: D3D12_BARRIER_ACCESS_NO_ACCESS,
            access_after: D3D12_BARRIER_ACCESS_COPY_DEST,
            offset: 0,
            size: u64::MAX,
        }
    }
}

/// Pre-copy Enhanced Barrier for a `DEFAULT`-VRAM ring slot shared across command lists.
/// Never emits `D3D12_BARRIER_SYNC_NONE`, preventing `id=1417` when two command lists in the
/// same `ExecuteCommandLists` batch allocate from the same `DefaultRingSlot` (non-ReBAR GPUs).
#[inline]
pub(crate) const fn shared_ring_pre_copy_barrier() -> DefaultBarrierSpec {
    pre_copy_barrier(true)
}

/// Post-copy Enhanced Barrier publishing `DEFAULT`-VRAM indirect arguments to `ExecuteIndirect`.
#[inline]
pub(crate) const fn post_copy_barrier() -> DefaultBarrierSpec {
    DefaultBarrierSpec {
        sync_before: D3D12_BARRIER_SYNC_COPY,
        sync_after: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        access_before: D3D12_BARRIER_ACCESS_COPY_DEST,
        access_after: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        offset: 0,
        size: u64::MAX,
    }
}

/// One contiguous slice of root constants inside the host `user_data` root parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConstSlice {
    pub(crate) dest_off: u8,
    pub(crate) len: u8,
    pub(crate) src_dwords: [u8; 4],
}

/// Planned root-constant layout mapping `title_ridx` dwords (`0..num_consts`) into
/// `0..=MDEI_MAX_CONSTS` contiguous non-overlapping host `user_data` slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConstPlan {
    /// Shader ignores `title_ridx`; pure 1-arg `DISPATCH` (`ByteStride = 16`).
    PureDispatch,
    /// `1..=3` contiguous non-overlapping slices inside `user_data` (`MDEI_MAX_CONSTS == 3`).
    ConstSlices {
        count: u8,
        slices: [ConstSlice; MDEI_MAX_CONSTS],
    },
}

/// Pure multi-slice planner mapping `title_ridx` dwords (`0..num_consts`) into up to
/// `MDEI_MAX_CONSTS` (`3`) contiguous slices inside the host `user_data` root parameter.
/// Handles split constant layouts (such as `title_ridx=2, num_consts=4` split across
/// two non-adjacent host offsets) while rejecting duplicates, overlaps, or out-of-range indices.
pub(crate) fn plan_const_layout(
    user_data: &[larp_shader::emit::UserData],
    title_ridx: u8,
    num_consts: u32,
    host_param_dwords: u32,
) -> Option<ConstPlan> {
    if host_param_dwords == 0 || host_param_dwords > 64 || num_consts == 0 || num_consts > 4 {
        return None;
    }
    let mut entries = [(0u32, 0u8); 8];
    let mut n = 0usize;
    for u in user_data {
        if u.root == larp_shader::RootType::Constants && u.slot == title_ridx {
            if n >= entries.len() || u.dword >= num_consts || u.index >= host_param_dwords {
                return None;
            }
            entries[n] = (u.index, u.dword as u8);
            n += 1;
        }
    }
    if n == 0 {
        return Some(ConstPlan::PureDispatch);
    }
    entries[..n].sort_unstable_by_key(|&(dst, _)| dst);
    let mut slices = [ConstSlice::default(); MDEI_MAX_CONSTS];
    let mut slice_count = 0usize;
    let mut i = 0usize;
    while i < n {
        if slice_count >= MDEI_MAX_CONSTS {
            return None;
        }
        let base = entries[i].0;
        let mut src_dwords = [0u8; 4];
        src_dwords[0] = entries[i].1;
        let mut len = 1usize;
        i += 1;
        while i < n {
            let prev = entries[i - 1].0;
            let cur = entries[i].0;
            if cur == prev {
                // Duplicate destination offset would violate D3D12 command signature rules.
                return None;
            }
            if cur == prev + 1 {
                if len >= src_dwords.len() {
                    return None;
                }
                src_dwords[len] = entries[i].1;
                len += 1;
                i += 1;
            } else {
                break;
            }
        }
        slices[slice_count] = ConstSlice {
            dest_off: u8::try_from(base).ok()?,
            len: u8::try_from(len).ok()?,
            src_dwords,
        };
        slice_count += 1;
    }
    Some(ConstPlan::ConstSlices {
        count: slice_count as u8,
        slices,
    })
}

/// Resolves `(ConstPlan, host_param_u8)` for a compute stage, permitting shaders with
/// `stage.user_data == None` to emit `ConstPlan::PureDispatch` whenever `title_ridx`
/// has zero referenced `RootType::Constants` entries.
pub(crate) fn plan_stage_const_layout(
    stage_user_data: Option<(u32, u32)>,
    translated_user_data: &[larp_shader::emit::UserData],
    title_ridx: u8,
    num_consts: u32,
) -> Result<(ConstPlan, u8), usize> {
    if num_consts == 0 || num_consts > 4 {
        return Err(7);
    }
    match stage_user_data {
        Some((host_param, host_dwords)) => {
            let Ok(host_param_u8) = u8::try_from(host_param) else {
                return Err(6);
            };
            let Some(plan) = plan_const_layout(
                translated_user_data,
                title_ridx,
                num_consts,
                host_dwords,
            ) else {
                return Err(7);
            };
            Ok((plan, host_param_u8))
        }
        None => {
            let uses_slot = translated_user_data
                .iter()
                .any(|u| u.root == larp_shader::RootType::Constants && u.slot == title_ridx);
            if uses_slot {
                Err(6)
            } else {
                Ok((ConstPlan::PureDispatch, 0))
            }
        }
    }
}

/// Packs `items` into contiguous D3D12 indirect command records matching `plan`,
/// returning the command stride in dwords.
pub(crate) fn pack_indirect_words(
    plan: &ConstPlan,
    items: &[RtBuildDispatchItem],
    tiny_sim: bool,
    out: &mut Vec<u32>,
) -> Result<u32, &'static str> {
    if items.len() < 2 {
        return Err("count_lt_2");
    }
    out.clear();
    let stride_dw = match *plan {
        ConstPlan::PureDispatch => {
            out.reserve(items.len().checked_mul(4).ok_or("overflow")?);
            for it in items {
                if it.groups_x == 0 || it.groups_x > PART {
                    return Err("bad_groups_x");
                }
                let gx = if tiny_sim { 1 } else { it.groups_x };
                out.extend_from_slice(&[gx, 1, 1, 0]);
            }
            4
        }
        ConstPlan::ConstSlices { count, slices } => {
            let sc = usize::from(count);
            if sc == 0 || sc > MDEI_MAX_CONSTS {
                return Err("bad_slice_count");
            }
            let total_const_dw: u32 = slices[..sc].iter().map(|s| u32::from(s.len)).sum();
            let sd = total_const_dw + 3;
            out.reserve(items.len().checked_mul(sd as usize).ok_or("overflow")?);
            for it in items {
                if it.groups_x == 0 || it.groups_x > PART {
                    return Err("bad_groups_x");
                }
                for sl in &slices[..sc] {
                    for &dw in &sl.src_dwords[..usize::from(sl.len)] {
                        out.push(it.consts[usize::from(dw)]);
                    }
                }
                let gx = if tiny_sim { 1 } else { it.groups_x };
                out.extend_from_slice(&[gx, 1, 1]);
            }
            sd
        }
    };
    Ok(stride_dw)
}

#[inline]
pub(crate) fn arg_bytes(stride_dw: u32, count: usize) -> Option<u64> {
    u64::from(stride_dw).checked_mul(4)?.checked_mul(count as u64)
}

#[inline]
pub(crate) fn mdei_sig_key(
    root_raw: usize,
    host_param: u8,
    count: u8,
    slices: &[ConstSlice; MDEI_MAX_CONSTS],
) -> MdeiSigKey {
    let mut const_params = [0u8; MDEI_MAX_CONSTS];
    let mut const_offsets = [0u8; MDEI_MAX_CONSTS];
    let mut const_lens = [0u8; MDEI_MAX_CONSTS];
    let sc = usize::from(count).min(MDEI_MAX_CONSTS);
    for i in 0..sc {
        const_params[i] = host_param;
        const_offsets[i] = slices[i].dest_off;
        const_lens[i] = slices[i].len;
    }
    MdeiSigKey {
        root_raw,
        kind: 2, // DISPATCH
        has_ibv: false,
        vbv_count: 0,
        vbv_slots: [0; MDEI_MAX_VBVS],
        desc_count: 0,
        desc_params: [0; MDEI_MAX_DESCS],
        desc_kinds: [0; MDEI_MAX_DESCS],
        const_count: sc as u8,
        const_params,
        const_offsets,
        const_lens,
    }
}

/// C-ABI bridge returning cumulative Stage 0 counters for `build_b_prof_summary` and `rt::second`.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_build_b_indirect_stats(
    out_batches: *mut u64,
    out_items: *mut u64,
    out_fallbacks: *mut u64,
    out_default_calls: *mut u64,
    out_multislice_batches: *mut u64,
    out_zero_stall_copies: *mut u64,
) {
    let (batches, items, fallbacks, default_calls, multi, zero_stall) = stage0_stats();
    // SAFETY: nullable output pointers checked before write.
    unsafe {
        if !out_batches.is_null() {
            *out_batches = batches;
        }
        if !out_items.is_null() {
            *out_items = items;
        }
        if !out_fallbacks.is_null() {
            *out_fallbacks = fallbacks;
        }
        if !out_default_calls.is_null() {
            *out_default_calls = default_calls;
        }
        if !out_multislice_batches.is_null() {
            *out_multislice_batches = multi;
        }
        if !out_zero_stall_copies.is_null() {
            *out_zero_stall_copies = zero_stall;
        }
    }
}

/// C-ABI bridge invoked by `apps/larp/src/p78_parallel.rs` (`larp-recomp::rt_build` Loop 1 & 5)
/// to stage indirect args into our 4-slot ping-pong `D3D12_HEAP_TYPE_DEFAULT` VRAM bank and
/// execute a single `ExecuteIndirect` with zero `UPLOAD` PCIe read stalls.
/// Returns `1` on success, `0` when the caller must fall back per-item.
#[unsafe(no_mangle)]
pub extern "C" fn larp_rt_build_b_dispatch_batch(
    cmd_list: *mut std::ffi::c_void,
    title_pso: usize,
    title_ridx: u32,
    num_consts: u32,
    items: *const RtBuildDispatchItem,
    count: usize,
) -> u32 {
    static FB_REASONS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
    let fail = |reason: usize| -> u32 {
        FB_REASONS[reason.min(10)].fetch_add(1, Ordering::Relaxed);
        let total = FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
        if total == 100 {
            tracing::info!(
                args = FB_REASONS[0].load(Ordering::Relaxed),
                vtbl = FB_REASONS[1].load(Ordering::Relaxed),
                split = FB_REASONS[2].load(Ordering::Relaxed),
                no_pso = FB_REASONS[3].load(Ordering::Relaxed),
                pso_flags = FB_REASONS[4].load(Ordering::Relaxed),
                struct_idx = FB_REASONS[5].load(Ordering::Relaxed),
                no_user_data = FB_REASONS[6].load(Ordering::Relaxed),
                const_plan = FB_REASONS[7].load(Ordering::Relaxed),
                alloc = FB_REASONS[8].load(Ordering::Relaxed),
                sig = FB_REASONS[9].load(Ordering::Relaxed),
                bind = FB_REASONS[10].load(Ordering::Relaxed),
                title_ridx,
                num_consts,
                count,
                "rt::build_b: first-100 fallback reason breakdown"
            );
        }
        0
    };
    if !enabled() {
        if direct_batch_enabled() {
            return dispatch_direct_batch(cmd_list, title_pso, title_ridx, num_consts, items, count);
        }
        return 0;
    }
    if cmd_list.is_null()
        || title_pso == 0
        || title_ridx > u8::MAX as u32
        || !(1..=4).contains(&num_consts)
        || items.is_null()
        || count < 2
        || count > u32::MAX as usize
    {
        return fail(0);
    }
    let hooks = crate::list::direct_list_hooks();
    // SAFETY: title command lists are COM objects whose first word is their vtable pointer.
    let vtbl = unsafe { cmd_list.cast::<usize>().read() };
    if vtbl != hooks.vtable_std && vtbl != hooks.vtable_newer {
        return fail(1);
    }
    // `offset_of!(List, split_active) == 0x980`; never bypass an active split encoder.
    let split_active = unsafe { cmd_list.cast::<u8>().add(0x980).read() != 0 };
    if split_active {
        return fail(2);
    }
    let _ = title_pso;
    let ridx_u8 = title_ridx as u8;
    // SAFETY: caller supplies `count` initialized `RtBuildDispatchItem` records.
    let slice = unsafe { std::slice::from_raw_parts(items, count) };
    let tiny_sim = crate::draw::infinite_gpu_sim() == crate::draw::InfiniteGpuSim::Tiny;

    let mut emitted = false;
    let mut used_multislice = false;
    let mut used_zero_stall = false;
    let mut used_direct_gpu_upload = false;
    let mut reason = 3usize;
    crate::list::with_state(cmd_list.cast::<crate::object::Object>(), |list, state| {
        let Some(p) = state.resolve_pipeline() else {
            reason = 3;
            return;
        };
        let group_base_overflow = p.group_base.is_some() && slice.iter().any(|it| it.groups_x > PART);
        if !p.compute
            || p.stages.len() != 1
            || p.ser.is_some()
            || group_base_overflow
            || p.window_visibility_barrier
            || p.post_temporal_barrier
            || p.rt_gather_primary_far
            || p.rt_gather_irradiance_far
            || crate::gametaa::follows(p)
            || (crate::barriers::exposure_wait_active()
                && p.stages
                    .iter()
                    .any(|s| crate::barriers::is_exposure_sums(&s.shader.hash)))
        {
            reason = 4;
            return;
        }
        let cache_key = PlanCacheKey {
            pso_raw: p.pso.as_raw() as usize,
            root_raw: p.root.as_raw() as usize,
            name_id: p.name_id,
            title_ridx: ridx_u8,
            num_consts: num_consts as u8,
        };
        let cached = PLAN_CACHE.with_borrow_mut(|cache| {
            if let Some(hit) = cache.get(cache_key) {
                return hit;
            }
            let stage = &p.stages[0];
            let computed = if stage
                .plan
                .structure_user
                .iter()
                .any(|opt| opt.is_some_and(|(s, _)| s == ridx_u8))
                || stage
                    .plan
                    .tables
                    .iter()
                    .any(|tb| tb.indexed.iter().any(|ix| ix.constant_slot == ridx_u8))
            {
                CachedPlanValue::Rejected(5)
            } else {
                match plan_stage_const_layout(
                    stage.user_data,
                    &stage.translated().host.user_data,
                    ridx_u8,
                    num_consts,
                ) {
                    Err(why) => CachedPlanValue::Rejected(why),
                    Ok((plan, host_param_u8)) => match plan {
                        ConstPlan::PureDispatch => match expanded_mesh_dispatch_signature() {
                            Some(sig) => CachedPlanValue::Ready {
                                plan,
                                sig_raw: sig.as_raw(),
                                used_multislice: false,
                            },
                            None => CachedPlanValue::Rejected(9),
                        },
                        ConstPlan::ConstSlices { count: sc, slices } => {
                            let key = mdei_sig_key(p.root.as_raw() as usize, host_param_u8, sc, &slices);
                            match mdei_command_signature_raw(key, &p.root) {
                                Some(sig_raw) => CachedPlanValue::Ready {
                                    plan,
                                    sig_raw,
                                    used_multislice: sc > 1,
                                },
                                None => CachedPlanValue::Rejected(9),
                            }
                        }
                    },
                }
            };
            cache.insert(cache_key, computed);
            computed
        });
        let (plan, sig_raw) = match cached {
            CachedPlanValue::Ready {
                plan,
                sig_raw,
                used_multislice: ms,
            } => {
                used_multislice = ms;
                (plan, sig_raw)
            }
            CachedPlanValue::Rejected(why) => {
                reason = why;
                return;
            }
        };
        // SAFETY: immortal cached command signature.
        let Some(sig) = (unsafe { ID3D12CommandSignature::from_raw_borrowed(&sig_raw) }) else {
            reason = 9;
            return;
        };
        // Flush any deferred Loom barriers BEFORE binding so if Loom emits a writable
        // barrier we force `state.bind` to rebind `DATA_STATIC_WHILE_SET_AT_EXECUTE`
        // root CBVs (`id=1003` safety) with zero extra binds on the common no-op path.
        let cbv_ep_before = crate::barriers::cbv_write_barrier_epoch();
        crate::barriers::loom_dispatch(list);
        if crate::barriers::cbv_write_barrier_epoch() != cbv_ep_before {
            state.host_compute_lost();
        }
        if !state.bind(list, p, true) {
            reason = 10;
            return;
        }
        let Some(bank) = indirect_bank() else {
            reason = 8;
            return;
        };
        enum StagedArgs {
            DirectGpuUpload {
                buf: &'static ID3D12Resource,
                off: u64,
            },
            DefaultCopy {
                upload_buf: &'static ID3D12Resource,
                upload_off: u64,
                default_buf: &'static ID3D12Resource,
                default_off: u64,
                bytes: u64,
                slot_marker: usize,
            },
        }
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let staged = SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            let stride_dw = pack_indirect_words(&plan, slice, tiny_sim, &mut buf).ok()?;
            let bytes = arg_bytes(stride_dw, count)?;
            match bank {
                BuildBIndirectBank::GpuUpload(ring) => {
                    let (gpu_buf, off) = alloc_gpu_upload_direct(ring, &buf, bytes)?;
                    Some(StagedArgs::DirectGpuUpload { buf: gpu_buf, off })
                }
                BuildBIndirectBank::DefaultBank(default_bank) => {
                    let (upload_buf, upload_off) = mdei_alloc_upload_offset(&buf, 4)?;
                    let (default_buf, default_off, slot_marker) = alloc_default_slot(default_bank, bytes)?;
                    Some(StagedArgs::DefaultCopy {
                        upload_buf,
                        upload_off,
                        default_buf,
                        default_off,
                        bytes,
                        slot_marker,
                    })
                }
            }
        });
        let Some(staged) = staged else {
            reason = 8;
            return;
        };
        let (exec_buf, exec_off) = match staged {
            StagedArgs::DirectGpuUpload { buf, off } => {
                // Direct ReBAR `GPU_UPLOAD` buffer starts in `COMMON`, implicitly promotes to
                // `INDIRECT_ARGUMENT`, and decays back to `COMMON` on submit — ZERO barriers,
                // ZERO `CopyBufferRegion` (`SyncCE`), ZERO `subchsw`, 100% local VRAM.
                list.keep(buf);
                used_zero_stall = true;
                used_direct_gpu_upload = true;
                (buf, off)
            }
            StagedArgs::DefaultCopy {
                upload_buf,
                upload_off,
                default_buf,
                default_off,
                bytes,
                slot_marker,
            } => {
                // Cross-list shared `DEFAULT` ring slots can be accessed by an earlier command
                // list inside the same `ExecuteCommandLists` batch, where `HostList::first` is
                // still `true` on this list and `SYNC_NONE` violates D3D12 Enhanced Barriers
                // (`id=1417` caught on RX 6950 XT non-ReBAR, `BNT-092`).
                let _ = slot_marker;
                list.keep(upload_buf);
                list.keep(default_buf);
                let pre = shared_ring_pre_copy_barrier();
                let post = post_copy_barrier();
                used_zero_stall = false;
                // SAFETY: open command list; `default_buf` is immortal in `DEFAULT` VRAM and
                // `ManuallyDrop` borrows without COM AddRef/Release.
                unsafe {
                    let pre_borrowed = ID3D12Resource::from_raw(default_buf.as_raw());
                    let pre_b = D3D12_BUFFER_BARRIER {
                        SyncBefore: pre.sync_before,
                        SyncAfter: pre.sync_after,
                        AccessBefore: pre.access_before,
                        AccessAfter: pre.access_after,
                        pResource: std::mem::ManuallyDrop::new(Some(pre_borrowed)),
                        Offset: pre.offset,
                        Size: pre.size,
                    };
                    let pre_g = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: &pre_b,
                        },
                    };
                    list.list7.Barrier(&[pre_g]);
                    list.list.CopyBufferRegion(
                        default_buf,
                        default_off,
                        upload_buf,
                        upload_off,
                        bytes,
                    );
                    let post_borrowed = ID3D12Resource::from_raw(default_buf.as_raw());
                    let post_b = D3D12_BUFFER_BARRIER {
                        SyncBefore: post.sync_before,
                        SyncAfter: post.sync_after,
                        AccessBefore: post.access_before,
                        AccessAfter: post.access_after,
                        pResource: std::mem::ManuallyDrop::new(Some(post_borrowed)),
                        Offset: post.offset,
                        Size: post.size,
                    };
                    let post_g = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: &post_b,
                        },
                    };
                    list.list7.Barrier(&[post_g]);
                }
                (default_buf, default_off)
            }
        };
        // Rebind any active `DATA_STATIC_WHILE_SET_AT_EXECUTE` root descriptors after
        // prior writable barriers on this command list (`id=1003` safety).
        state.sync_cbvs(list, true);
        // SAFETY: open command list; `sig`, `exec_buf` (VRAM-resident in `INDIRECT_ARGUMENT`
        // or `COMMON` implicit-promote), and `exec_off` are fence-guarded and sized.
        unsafe {
            list.list
                .ExecuteIndirect(sig, count as u32, exec_buf, exec_off, None, 0);
        }
        list.note_compute_work();
        list.note_prior_indirect_hazard();
        let last = slice[slice.len() - 1];
        state.set_constants(true, title_ridx, &last.consts[..num_consts as usize], 0);
        state.host_compute_lost();
        emitted = true;
    });
    if emitted {
        let batches = BATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        let total_items = ITEMS.fetch_add(count as u64, Ordering::Relaxed) + count as u64;
        let default_calls = DEFAULT_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if used_multislice {
            MULTISLICE_BATCHES.fetch_add(1, Ordering::Relaxed);
        }
        if used_zero_stall {
            ZERO_STALL_COPIES.fetch_add(1, Ordering::Relaxed);
        }
        let direct_calls = if used_direct_gpu_upload {
            DIRECT_GPU_UPLOAD_CALLS.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            DIRECT_GPU_UPLOAD_CALLS.load(Ordering::Relaxed)
        };
        if batches == 1 {
            tracing::info!(
                batches,
                total_items,
                rt_build_b_default_indirect_calls = default_calls,
                direct_gpu_upload = used_direct_gpu_upload,
                direct_gpu_upload_calls = direct_calls,
                multislice = used_multislice,
                zero_stall_copy = used_zero_stall,
                "rt::build_b: VRAM ExecuteIndirect active (first batch emitted)"
            );
        }
        1
    } else {
        fail(reason)
    }
}

/// Zero-barrier direct host batch path for `build_b` Loop 1 & Loop 5 (`NS3-4.2`).
/// Binds PSO/root signature/descriptor tables/CBVs ONCE per PSO bucket and loops
/// `SetComputeRoot32BitConstants` (only on changed slices) + `Dispatch` directly on
/// `ID3D12GraphicsCommandList`, eliminating title `vtbl+0x60/+0x70/+0x160` round-trips
/// with ZERO GPU arg buffers, ZERO `CopyBufferRegion`, and ZERO Enhanced Barriers.
fn dispatch_direct_batch(
    cmd_list: *mut std::ffi::c_void,
    title_pso: usize,
    title_ridx: u32,
    num_consts: u32,
    items: *const RtBuildDispatchItem,
    count: usize,
) -> u32 {
    static DIRECT_FB: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
    let fail = |reason: usize| -> u32 {
        DIRECT_FB[reason.min(10)].fetch_add(1, Ordering::Relaxed);
        let total = DIRECT_HOST_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
        if total == 100 {
            tracing::info!(
                args = DIRECT_FB[0].load(Ordering::Relaxed),
                vtbl = DIRECT_FB[1].load(Ordering::Relaxed),
                split = DIRECT_FB[2].load(Ordering::Relaxed),
                no_pso = DIRECT_FB[3].load(Ordering::Relaxed),
                pso_flags = DIRECT_FB[4].load(Ordering::Relaxed),
                struct_idx = DIRECT_FB[5].load(Ordering::Relaxed),
                no_user_data = DIRECT_FB[6].load(Ordering::Relaxed),
                const_plan = DIRECT_FB[7].load(Ordering::Relaxed),
                group_base = DIRECT_FB[8].load(Ordering::Relaxed),
                bind = DIRECT_FB[10].load(Ordering::Relaxed),
                title_pso,
                title_ridx,
                num_consts,
                count,
                "rt::build_b: direct host batch first-100 fallback reason breakdown"
            );
        }
        0
    };
    if cmd_list.is_null()
        || title_ridx > u8::MAX as u32
        || !(1..=4).contains(&num_consts)
        || items.is_null()
        || count < 2
    {
        return fail(0);
    }
    let hooks = crate::list::direct_list_hooks();
    // SAFETY: title command lists are COM objects whose first word is their vtable pointer.
    let vtbl = unsafe { cmd_list.cast::<usize>().read() };
    if vtbl != hooks.vtable_std && vtbl != hooks.vtable_newer {
        return fail(1);
    }
    // `offset_of!(List, split_active) == 0x980`; never bypass an active split encoder.
    let split_active = unsafe { cmd_list.cast::<u8>().add(0x980).read() != 0 };
    if split_active {
        return fail(2);
    }
    let ridx_u8 = title_ridx as u8;
    // SAFETY: caller supplies `count` initialized `RtBuildDispatchItem` records.
    let slice = unsafe { std::slice::from_raw_parts(items, count) };
    let tiny_sim = crate::draw::infinite_gpu_sim() == crate::draw::InfiniteGpuSim::Tiny;

    let mut emitted = false;
    let mut reason = 3usize;
    crate::list::with_state(cmd_list.cast::<crate::object::Object>(), |list, state| {
        let Some(p) = state.resolve_pipeline() else {
            reason = 3;
            return;
        };
        let base_slot = p.group_base;
        if !p.compute
            || p.stages.len() != 1
            || p.ser.is_some()
            || p.packed_groups.is_some()
            || p.window_visibility_barrier
            || p.post_temporal_barrier
            || p.rt_gather_primary_far
            || p.rt_gather_irradiance_far
            || crate::gametaa::follows(p)
            || (crate::barriers::exposure_wait_active()
                && p.stages
                    .iter()
                    .any(|s| crate::barriers::is_exposure_sums(&s.shader.hash)))
        {
            reason = 4;
            return;
        }
        let cache_key = PlanCacheKey {
            pso_raw: p.pso.as_raw() as usize,
            root_raw: p.root.as_raw() as usize,
            name_id: p.name_id,
            title_ridx: ridx_u8,
            num_consts: num_consts as u8,
        };
        let cached = DIRECT_PLAN_CACHE.with_borrow_mut(|cache| {
            if let Some(hit) = cache.get(cache_key) {
                return hit;
            }
            let stage = &p.stages[0];
            let computed = if stage
                .plan
                .structure_user
                .iter()
                .any(|opt| opt.is_some_and(|(s, _)| s == ridx_u8))
                || stage
                    .plan
                    .tables
                    .iter()
                    .any(|tb| tb.indexed.iter().any(|ix| ix.constant_slot == ridx_u8))
            {
                CachedDirectPlan::Rejected(5)
            } else {
                match plan_stage_const_layout(
                    stage.user_data,
                    &stage.translated().host.user_data,
                    ridx_u8,
                    num_consts,
                ) {
                    Ok((plan, host_param_u8)) => CachedDirectPlan::Ready {
                        plan,
                        host_param_u8,
                    },
                    Err(why) => CachedDirectPlan::Rejected(why),
                }
            };
            cache.insert(cache_key, computed);
            computed
        });
        let CachedDirectPlan::Ready {
            plan,
            host_param_u8,
        } = cached
        else {
            if let CachedDirectPlan::Rejected(why) = cached {
                reason = why;
            }
            return;
        };
        // Flush any deferred Loom barriers BEFORE binding (`id=1003` safety).
        let cbv_ep_before = crate::barriers::cbv_write_barrier_epoch();
        crate::barriers::loom_dispatch(list);
        if crate::barriers::cbv_write_barrier_epoch() != cbv_ep_before {
            state.host_compute_lost();
        }
        let max_1d_x = crate::hostcaps::max_1d_dispatch_size().max(PART);
        let gb_overlaps_slice = |param: u32, dword: u32, plan: &ConstPlan| -> bool {
            let ConstPlan::ConstSlices { count: sc, slices } = *plan else {
                return false;
            };
            if param != u32::from(host_param_u8) {
                return false;
            }
            let sc = usize::from(sc).min(MDEI_MAX_CONSTS);
            slices[..sc].iter().any(|s| {
                let start = u32::from(s.dest_off);
                let end = start.saturating_add(u32::from(s.len));
                dword >= start && dword < end
            })
        };
        if let Some((gb_param, gb_dword)) = base_slot
            && gb_overlaps_slice(gb_param, gb_dword, &plan)
        {
            reason = 8;
            return;
        }
        if !state.bind(list, p, true) {
            reason = 10;
            return;
        }
        state.sync_cbvs(list, true);
        let emit_dispatch = |list: &crate::host::HostList, gx: u32| {
            // SAFETY: open command list with bound compute PSO/descriptors.
            unsafe {
                if let Some((gb_param, gb_dword)) = base_slot
                    && gx > max_1d_x
                {
                    let mut base = 0u32;
                    let mut rem = gx;
                    while rem > 0 {
                        let nx = rem.min(PART);
                        list.list.SetComputeRoot32BitConstant(gb_param, base, gb_dword);
                        list.list.Dispatch(nx, 1, 1);
                        base += nx;
                        rem -= nx;
                    }
                    list.list.SetComputeRoot32BitConstant(gb_param, 0, gb_dword);
                } else {
                    list.list.Dispatch(gx, 1, 1);
                }
            }
        };
        if let Some((gb_param, gb_dword)) = base_slot {
            // SAFETY: open command list with bound compute root signature; initialize
            // USER_GROUP_BASE to 0 once for the whole batch (split items restore 0).
            unsafe {
                list.list.SetComputeRoot32BitConstant(gb_param, 0, gb_dword);
            }
        }
        match plan {
            ConstPlan::PureDispatch => {
                for it in slice {
                    let gx = if tiny_sim { 1 } else { it.groups_x };
                    emit_dispatch(list, gx);
                }
            }
            ConstPlan::ConstSlices { count: sc, slices } => {
                let sc = usize::from(sc).min(MDEI_MAX_CONSTS);
                let host_param = u32::from(host_param_u8);
                let mut prev_vals = [[0u32; 4]; MDEI_MAX_CONSTS];
                let mut have_prev = [false; MDEI_MAX_CONSTS];
                for it in slice {
                    for (si, s) in slices[..sc].iter().enumerate() {
                        let len = usize::from(s.len).min(4);
                        let mut vals = [0u32; 4];
                        for k in 0..len {
                            vals[k] = it.consts[usize::from(s.src_dwords[k])];
                        }
                        if !have_prev[si] || prev_vals[si][..len] != vals[..len] {
                            // SAFETY: open command list with bound compute root signature.
                            unsafe {
                                list.list.SetComputeRoot32BitConstants(
                                    host_param,
                                    len as u32,
                                    vals.as_ptr().cast(),
                                    u32::from(s.dest_off),
                                );
                            }
                            prev_vals[si][..len].copy_from_slice(&vals[..len]);
                            have_prev[si] = true;
                        }
                    }
                    let gx = if tiny_sim { 1 } else { it.groups_x };
                    emit_dispatch(list, gx);
                }
            }
        }
        list.note_compute_work();
        let last = slice[slice.len() - 1];
        state.set_constants(true, title_ridx, &last.consts[..num_consts as usize], 0);
        state.host_compute_lost();
        emitted = true;
    });
    if emitted {
        let batches = DIRECT_HOST_BATCHES.fetch_add(1, Ordering::Relaxed) + 1;
        let items_total = DIRECT_HOST_ITEMS.fetch_add(count as u64, Ordering::Relaxed) + count as u64;
        if batches == 1 || batches.is_multiple_of(10_000) {
            tracing::info!(
                batches,
                items_total,
                fallbacks = DIRECT_HOST_FALLBACKS.load(Ordering::Relaxed),
                "rt::build_b: zero-barrier direct host batching active"
            );
        }
        1
    } else {
        fail(reason)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ud(index: u32, slot: u8, dword: u32) -> larp_shader::emit::UserData {
        larp_shader::emit::UserData {
            index,
            root: larp_shader::RootType::Constants,
            slot,
            dword,
        }
    }

    #[test]
    fn ns3_4_2_build_b_kill_switch_and_barrier_contract() {
        // Default OFF per Bucket 4 verdict (`regressions-and-decisions.md` §6.27).
        assert!(!parse_enabled(None, None));
        assert!(parse_enabled(Some("1"), None));
        assert!(parse_enabled(Some("on"), None));
        assert!(parse_enabled(None, Some("true")));
        assert!(parse_enabled(None, Some("YES")));
        assert!(!parse_enabled(Some("0"), None));
        assert!(!parse_enabled(Some("off"), Some("1")));
        assert!(parse_enabled(Some("1"), Some("0")));
        assert!(!parse_enabled(None, Some("0")));
        assert!(!parse_enabled(None, Some("false")));
        assert!(parse_enabled(Some("invalid"), Some("1")));
        assert!(!parse_enabled(Some("invalid"), None));

        assert!(parse_direct_batch_enabled(None));
        assert!(parse_direct_batch_enabled(Some("1")));
        assert!(parse_direct_batch_enabled(Some("on")));
        assert!(!parse_direct_batch_enabled(Some("0")));
        assert!(!parse_direct_batch_enabled(Some("off")));
        assert!(!parse_direct_batch_enabled(Some("FALSE")));

        let fresh = pre_copy_barrier(false);
        assert_eq!(fresh.sync_before, D3D12_BARRIER_SYNC_NONE);
        assert_eq!(fresh.sync_after, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(fresh.access_before, D3D12_BARRIER_ACCESS_NO_ACCESS);
        assert_eq!(fresh.access_after, D3D12_BARRIER_ACCESS_COPY_DEST);

        let reused = pre_copy_barrier(true);
        assert_eq!(reused.sync_before, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(reused.sync_after, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(reused.access_before, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        assert_eq!(reused.access_after, D3D12_BARRIER_ACCESS_COPY_DEST);

        let shared = shared_ring_pre_copy_barrier();
        assert_eq!(shared, reused);
        assert_ne!(shared.sync_before, D3D12_BARRIER_SYNC_NONE);

        let post = post_copy_barrier();
        assert_eq!(post.sync_before, D3D12_BARRIER_SYNC_COPY);
        assert_eq!(post.sync_after, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        assert_eq!(post.access_before, D3D12_BARRIER_ACCESS_COPY_DEST);
        assert_eq!(post.access_after, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
    }

    #[test]
    fn ns3_4_2_build_b_multislice_const_plan_packs_split_ridx2_layout() {
        // Reproduces the exact `title_ridx=2, num_consts=4` split-slice pattern seen on
        // Laptop-5060 where constants landed at host offsets [2, 3] and [8, 9].
        let user_data = [
            ud(8, 2, 2),
            ud(2, 2, 0),
            ud(9, 2, 3),
            ud(3, 2, 1),
            ud(0, 1, 0), // unrelated slot
        ];
        let plan = plan_const_layout(&user_data, 2, 4, 16).expect("split 2-slice plan succeeds");
        match plan {
            ConstPlan::ConstSlices { count, slices } => {
                assert_eq!(count, 2);
                assert_eq!(slices[0].dest_off, 2);
                assert_eq!(slices[0].len, 2);
                assert_eq!(&slices[0].src_dwords[..2], &[0, 1]);
                assert_eq!(slices[1].dest_off, 8);
                assert_eq!(slices[1].len, 2);
                assert_eq!(&slices[1].src_dwords[..2], &[2, 3]);
                let key = mdei_sig_key(0x1234, 0, count, &slices);
                assert_eq!(key.const_count, 2);
                assert_eq!(key.stride_dwords(), 7);
                assert_eq!(key.byte_stride(), 28);
            }
            _ => panic!("expected ConstSlices"),
        }

        let items = [
            RtBuildDispatchItem { groups_x: 12, consts: [10, 20, 30, 40] },
            RtBuildDispatchItem { groups_x: 24, consts: [11, 21, 31, 41] },
        ];
        let mut words = Vec::new();
        let stride = pack_indirect_words(&plan, &items, false, &mut words).unwrap();
        assert_eq!(stride, 7);
        assert_eq!(arg_bytes(stride, items.len()), Some(56));
        assert_eq!(words, vec![10, 20, 30, 40, 12, 1, 1, 11, 21, 31, 41, 24, 1, 1]);

        // Reject duplicate destination offsets and >3 split slices.
        let dup = [ud(2, 2, 0), ud(2, 2, 1)];
        assert_eq!(plan_const_layout(&dup, 2, 4, 16), None);
        let four_splits = [ud(0, 2, 0), ud(2, 2, 1), ud(4, 2, 2), ud(6, 2, 3)];
        assert_eq!(plan_const_layout(&four_splits, 2, 4, 16), None);
    }

    #[test]
    fn ns3_4_2_build_b_quad_ring_respects_quadrant_retire_fences() {
        assert_eq!(DEFAULT_RING_SLOTS, 16);
        assert_eq!(DEFAULT_RING_SLOTS as u64 * DEFAULT_RING_SLOT_BYTES, 4 << 20);
        assert_eq!(GPU_UPLOAD_RING_BYTES, 4 << 20);

        let ring = DefaultQuadRing::new();
        let cap = DEFAULT_RING_SLOT_BYTES; // 256 KiB -> 64 KiB quadrants, max_alloc 32 KiB
        let half_quad = 32 << 10;
        // Fill all 4 quadrants on frame 10 (retire frame stamped as 11 on quadrant exit).
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(0));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(half_quad));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(64 << 10));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(96 << 10));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(128 << 10));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(160 << 10));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(192 << 10));
        assert_eq!(ring.alloc_with(cap, half_quad, RING_ALIGN, 10, 0), Some(224 << 10));
        // Wrapping back to quadrant 0 while landed_frame=10 < retire_frame=11 MUST fail closed.
        assert_eq!(ring.alloc_with(cap, 256, RING_ALIGN, 11, 10), None);
        // Once frame 11 has landed on the GPU, quadrant 0 reopens cleanly at offset 0.
        assert_eq!(ring.alloc_with(cap, 256, RING_ALIGN, 12, 11), Some(0));

        // Direct GPU_UPLOAD ring (4 MiB -> 1 MiB quadrants, max_alloc 512 KiB).
        let direct = DefaultQuadRing::new();
        assert_eq!(direct.alloc_with(GPU_UPLOAD_RING_BYTES, 512 << 10, RING_ALIGN, 1, 0), Some(0));
        assert_eq!(direct.alloc_with(GPU_UPLOAD_RING_BYTES, (512 << 10) + 256, RING_ALIGN, 1, 0), None);
    }

    #[test]
    fn ns3_4_2_build_b_plan_cache_hits_isolates_keys_and_evicts_round_robin() {
        let mut cache = BuildBPlanCache::new();
        let mk_key = |id: u32, ridx: u8| PlanCacheKey {
            pso_raw: 0x1000 + (id as usize) * 8,
            root_raw: 0x2000,
            name_id: id,
            title_ridx: ridx,
            num_consts: 4,
        };
        let v_ok = CachedPlanValue::Ready {
            plan: ConstPlan::PureDispatch,
            sig_raw: 0xDEADusize as *mut std::ffi::c_void,
            used_multislice: false,
        };
        let v_rej = CachedPlanValue::Rejected(5);

        let k0 = mk_key(1, 2);
        let k1 = mk_key(1, 3);
        assert_eq!(cache.get(k0), None);
        cache.insert(k0, v_ok);
        cache.insert(k1, v_rej);
        assert_eq!(cache.get(k0), Some(v_ok));
        assert_eq!(cache.get(k1), Some(v_rej));

        // Fill past PLAN_CACHE_SLOTS (16): evicts oldest slot 0 (`k0`) cleanly while keeping latest.
        for id in 2..(PLAN_CACHE_SLOTS as u32 + 2) {
            cache.insert(mk_key(id, 2), v_ok);
        }
        assert_eq!(cache.get(k0), None);
        assert_eq!(cache.get(mk_key(PLAN_CACHE_SLOTS as u32 + 1, 2)), Some(v_ok));
    }

    #[test]
    fn ns3_4_2_build_b_stage_layout_handles_no_user_data_and_odd_slot_markers() {
        // Shader with `stage.user_data == None` and no `title_ridx` constants uses PureDispatch.
        let other = [ud(0, 1, 0)];
        assert_eq!(
            plan_stage_const_layout(None, &other, 2, 4),
            Ok((ConstPlan::PureDispatch, 0))
        );
        // Shader with `stage.user_data == None` that DOES reference `title_ridx` fails closed (`6`).
        let refs_ridx = [ud(0, 2, 0)];
        assert_eq!(plan_stage_const_layout(None, &refs_ridx, 2, 4), Err(6));
        // Out-of-u8 host param fails closed (`6`), bad num_consts fails closed (`7`).
        assert_eq!(plan_stage_const_layout(Some((256, 16)), &other, 2, 4), Err(6));
        assert_eq!(plan_stage_const_layout(Some((0, 16)), &other, 2, 0), Err(7));

        // Slot marker IDs always set bit 0 so they cannot collide with 8-byte aligned COM pointers.
        let m0 = slot_marker_id_from_ptr(0x1000_0000);
        let m1 = slot_marker_id_from_ptr(0x1000_0040);
        assert_eq!(m0 & 1, 1);
        assert_eq!(m1 & 1, 1);
        assert_ne!(m0, m1);

        // Exposure-wait guard must ONLY reject the actual exposure histogram sum shader,
        // never arbitrary RT build_b compute shaders (regression lock for W22A-10 default-ON).
        assert!(crate::barriers::is_exposure_sums("214cae4f6e1ef745"));
        assert!(crate::barriers::is_exposure_sums("214CAE4F6E1EF745"));
        assert!(!crate::barriers::is_exposure_sums("922e1d0ee1e19a85"));
    }
}
