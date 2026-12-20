//! `V3-6.2`: Batched megakernel compute passes for RT input preparation (`DECODE`,
//! `POSITIONS`, `TRIANGLES`).
//!
//! Replaces 1-dispatch-per-geometry nested loops in `rt.rs` with work-item-table
//! megakernels that group all geometries sharing source/destination GPU buffer bases
//! into a single `Dispatch(total_groups, 1, 1)` per `(src_base, dst_base)` batch.
//!
//! Each threadgroup maps `SV_GroupID.x` to its work item in `O(log K)` wave-uniform
//! steps (zero branch divergence across the 64-lane group). Precompiled at build time
//! as SM 6.6 DXIL (`cs_6_6`) with zero runtime shader compiler or temp-file dependency.
//!
//! Controlled by `LARP_RT_MEGAKERNEL` (default ON; `0`/`off`/`false`/`no` disables).

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use super::{Pass, RootShape};
use crate::host::HostList;

/// Max D3D12 X dispatch groups per single `Dispatch` call.
const MAX_DISPATCH_GROUPS: u32 = 65_535;
/// Max threadgroups per single geometry inside `TRIANGLES_MEGA` (matches `MOST_GROUPS` / keeps
/// many small geometries packed into one 65k-group dispatch).
const MAX_TRI_GROUPS_PER_ITEM: u32 = 256;
/// Max 32-bit byte offset allowed inside a shared root SRV/UAV window (< 4 GiB with headroom).
pub(super) const MAX_WINDOW_BYTES: u64 = 0xF000_0000;

/// Telemetry: batches dispatched & individual geometries absorbed by megakernels.
static MEGA_BATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static MEGA_ITEMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const KIND_DECODE: usize = 0;
const KIND_POSITIONS: usize = 1;
const KIND_TRIANGLES: usize = 2;

#[inline]
pub(super) fn parse_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// `LARP_RT_MEGAKERNEL` (default ON; `0`/`off`/`false`/`no` falls back to per-geometry dispatches).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_MEGAKERNEL").ok();
        let on = parse_enabled(raw.as_deref());
        if !on {
            tracing::info!("LARP_RT_MEGAKERNEL=0: using legacy per-geometry RT decode/positions/triangles dispatches");
        }
        on
    })
}

/// Computes `(root_base, byte_bias)` for a GPU virtual address `addr` inside an underlying
/// resource whose 0-offset base is `res_base` (if known and `!= 0`). Falls back to
/// `(addr & !15, (addr & 15) as u32)` whenever `res_base` is unknown or `addr + span`
/// would exceed the 32-bit `ByteAddressBuffer` byte-offset window.
#[inline]
pub(super) fn window_for(res_base: u64, addr: u64, span: u64) -> (u64, u32) {
    if res_base != 0
        && res_base.is_multiple_of(16)
        && let Some(off) = addr.checked_sub(res_base)
        && off.checked_add(span).is_some_and(|end| end <= MAX_WINDOW_BYTES)
    {
        return (res_base, off as u32);
    }
    (addr & !15, (addr & 15) as u32)
}

/// GPU work item for `DECODE_MEGA` (32 bytes = 2 × `Load4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DecodeItem {
    pub(super) triangles: u32,
    pub(super) mode: u32,
    pub(super) src_bias: u32,
    pub(super) limit: u32,
    pub(super) dst_offset: u32,
    pub(super) group_start: u32,
    pub(super) group_end: u32,
    pub(super) _pad: u32,
}

const _: () = assert!(std::mem::size_of::<DecodeItem>() == 32);

/// Unbatched decode work specification collected before grouping by `(src_base, dst_base)`.
#[derive(Clone, Copy, Debug)]
pub(super) struct DecodeSpec {
    pub(super) src_base: u64,
    pub(super) dst_base: u64,
    pub(super) triangles: u32,
    pub(super) mode: u32,
    pub(super) src_bias: u32,
    pub(super) limit: u32,
    pub(super) dst_offset: u32,
}

/// GPU work item for `POSITIONS_MEGA` (32 bytes = 2 × `Load4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PositionItem {
    pub(super) vertices: u32,
    pub(super) stride: u32,
    pub(super) src_bias: u32,
    pub(super) sanitize: u32,
    pub(super) dst_offset: u32,
    pub(super) group_start: u32,
    pub(super) group_end: u32,
    pub(super) _pad: u32,
}

const _: () = assert!(std::mem::size_of::<PositionItem>() == 32);

/// Unbatched quantised-position decode specification.
#[derive(Clone, Copy, Debug)]
pub(super) struct PositionSpec {
    pub(super) src_base: u64,
    pub(super) dst_base: u64,
    pub(super) vertices: u32,
    pub(super) stride: u32,
    pub(super) src_bias: u32,
    pub(super) sanitize: u32,
    pub(super) dst_offset: u32,
}

/// GPU work item for `TRIANGLES_MEGA` (64 bytes = 4 × `Load4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TriangleItem {
    pub(super) triangles: u32,
    pub(super) first: u32,
    pub(super) geometry: u32,
    pub(super) geometries: u32,
    pub(super) format: u32,
    pub(super) stride: u32,
    pub(super) vertices: u32,
    pub(super) vbias: u32,
    pub(super) index_size: u32,
    pub(super) ibias: u32,
    pub(super) transform: u32,
    pub(super) tbias: u32,
    pub(super) uav_offset: u32,
    pub(super) group_start: u32,
    pub(super) group_end: u32,
    pub(super) threads: u32,
}

const _: () = assert!(std::mem::size_of::<TriangleItem>() == 64);

/// Unbatched triangle position copy specification.
#[derive(Clone, Copy, Debug)]
pub(super) struct TriangleSpec {
    pub(super) vb_base: u64,
    pub(super) ib_base: u64,
    pub(super) tf_base: u64,
    pub(super) uav_base: u64,
    pub(super) item: TriangleItem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchRange<K> {
    pub(super) key: K,
    pub(super) item_start: usize,
    pub(super) item_count: u32,
    pub(super) total_groups: u32,
}

#[derive(Default)]
struct MegaScratch {
    order: Vec<usize>,
    decode_items: Vec<DecodeItem>,
    pos_items: Vec<PositionItem>,
    tri_items: Vec<TriangleItem>,
    batches2: Vec<BatchRange<(u64, u64)>>,
    batches4: Vec<BatchRange<(u64, u64, u64, u64)>>,
}

thread_local! {
    static MEGA_SCRATCH: RefCell<MegaScratch> = RefCell::new(MegaScratch::default());
}

#[inline]
fn is_mega_batch<K>(batch: &BatchRange<K>, has_scratch: bool) -> bool {
    batch.item_count >= 2 && has_scratch
}

fn plan_into<S, K: Copy + Ord, I>(
    specs: &[S],
    order: &mut Vec<usize>,
    items: &mut Vec<I>,
    batches: &mut Vec<BatchRange<K>>,
    key_of: impl Fn(&S) -> K,
    groups_of: impl Fn(&S) -> u32,
    mut make_item: impl FnMut(&S, u32, u32) -> I,
) {
    items.clear();
    batches.clear();
    if specs.is_empty() {
        return;
    }
    items.reserve(specs.len());
    let sorted = specs.windows(2).all(|w| key_of(&w[0]) <= key_of(&w[1]));
    let idx_at: &[usize] = if sorted {
        &[]
    } else {
        order.clear();
        order.extend(0..specs.len());
        order.sort_unstable_by_key(|&i| key_of(&specs[i]));
        order.as_slice()
    };
    let mut i = 0usize;
    while i < specs.len() {
        let first_idx = if sorted { i } else { idx_at[i] };
        let key = key_of(&specs[first_idx]);
        let mut batch_start = items.len();
        let mut cur_groups = 0u32;
        while i < specs.len() {
            let si = if sorted { i } else { idx_at[i] };
            let s = &specs[si];
            if key_of(s) != key {
                break;
            }
            let groups = groups_of(s);
            if cur_groups > 0 && cur_groups.saturating_add(groups) > MAX_DISPATCH_GROUPS {
                batches.push(BatchRange {
                    key,
                    item_start: batch_start,
                    item_count: (items.len() - batch_start) as u32,
                    total_groups: cur_groups,
                });
                batch_start = items.len();
                cur_groups = 0;
            }
            let group_start = cur_groups;
            let group_end = cur_groups.saturating_add(groups);
            cur_groups = group_end;
            items.push(make_item(s, group_start, group_end));
            i += 1;
        }
        if items.len() > batch_start {
            batches.push(BatchRange {
                key,
                item_start: batch_start,
                item_count: (items.len() - batch_start) as u32,
                total_groups: cur_groups,
            });
        }
    }
}

pub(super) fn plan_decode_into(
    specs: &[DecodeSpec],
    order: &mut Vec<usize>,
    items: &mut Vec<DecodeItem>,
    batches: &mut Vec<BatchRange<(u64, u64)>>,
) {
    plan_into(
        specs,
        order,
        items,
        batches,
        |s| (s.src_base, s.dst_base),
        |s| s.triangles.div_ceil(2).div_ceil(64).max(1),
        |s, group_start, group_end| DecodeItem {
            triangles: s.triangles,
            mode: s.mode,
            src_bias: s.src_bias,
            limit: s.limit,
            dst_offset: s.dst_offset,
            group_start,
            group_end,
            _pad: 0,
        },
    );
}

pub(super) fn plan_position_into(
    specs: &[PositionSpec],
    order: &mut Vec<usize>,
    items: &mut Vec<PositionItem>,
    batches: &mut Vec<BatchRange<(u64, u64)>>,
) {
    plan_into(
        specs,
        order,
        items,
        batches,
        |s| (s.src_base, s.dst_base),
        |s| s.vertices.div_ceil(64).max(1),
        |s, group_start, group_end| PositionItem {
            vertices: s.vertices,
            stride: s.stride,
            src_bias: s.src_bias,
            sanitize: s.sanitize,
            dst_offset: s.dst_offset,
            group_start,
            group_end,
            _pad: 0,
        },
    );
}

/// Dispatches one thread per triangle corner while keeping thread 0 alive to
/// write the header of an empty geometry (`67-moist-larp ad520c41`).
#[inline]
fn triangle_copy_groups(triangles: u32) -> u32 {
    triangles.saturating_mul(3).div_ceil(64).clamp(1, MAX_TRI_GROUPS_PER_ITEM)
}

pub(super) fn plan_triangle_into(
    specs: &[TriangleSpec],
    order: &mut Vec<usize>,
    items: &mut Vec<TriangleItem>,
    batches: &mut Vec<BatchRange<(u64, u64, u64, u64)>>,
) {
    plan_into(
        specs,
        order,
        items,
        batches,
        |s| (s.vb_base, s.ib_base, s.tf_base, s.uav_base),
        |s| triangle_copy_groups(s.item.triangles),
        |s, group_start, group_end| {
            let mut item = s.item;
            item.group_start = group_start;
            item.group_end = group_end;
            item.threads = (group_end - group_start) * 64;
            item
        },
    );
}

/// Groups `specs` by `(src_base, dst_base)` into contiguous `DecodeItem` slices with
/// prefix-sum threadgroup ranges capped at `MAX_DISPATCH_GROUPS` per dispatch.
pub(super) fn plan_decode_batches(specs: &[DecodeSpec]) -> (Vec<DecodeItem>, Vec<BatchRange<(u64, u64)>>) {
    let (mut order, mut items, mut batches) = (Vec::new(), Vec::new(), Vec::new());
    plan_decode_into(specs, &mut order, &mut items, &mut batches);
    (items, batches)
}

/// Groups `specs` by `(src_base, dst_base)` into contiguous `PositionItem` slices with
/// prefix-sum threadgroup ranges capped at `MAX_DISPATCH_GROUPS` per dispatch.
pub(super) fn plan_position_batches(specs: &[PositionSpec]) -> (Vec<PositionItem>, Vec<BatchRange<(u64, u64)>>) {
    let (mut order, mut items, mut batches) = (Vec::new(), Vec::new(), Vec::new());
    plan_position_into(specs, &mut order, &mut items, &mut batches);
    (items, batches)
}

/// Groups `specs` by `(vb_base, ib_base, tf_base, uav_base)` into contiguous `TriangleItem`
/// slices with prefix-sum threadgroup ranges capped at `MAX_DISPATCH_GROUPS` per dispatch.
pub(super) fn plan_triangle_batches(
    specs: &[TriangleSpec],
) -> (Vec<TriangleItem>, Vec<BatchRange<(u64, u64, u64, u64)>>) {
    let (mut order, mut items, mut batches) = (Vec::new(), Vec::new(), Vec::new());
    plan_triangle_into(specs, &mut order, &mut items, &mut batches);
    (items, batches)
}

/// Compiled megakernel passes stored inside `rt::Ready`.
pub(super) struct Megakernels {
    decode: Pass,
    positions: Pass,
    triangles: Pass,
}

const MEGA_DECODE_ROOT: RootShape = RootShape { constants: 4, srvs: 2, uavs: 1 };
const MEGA_TRIANGLES_ROOT: RootShape = RootShape { constants: 4, srvs: 4, uavs: 1 };

impl Megakernels {
    pub(super) fn make(device: &ID3D12Device) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let decode = make_pass(device, "megakernel packed indices", DECODE_MEGA_DXIL, &MEGA_DECODE_ROOT)?;
        let positions = make_pass(device, "megakernel quantised positions", POSITIONS_MEGA_DXIL, &MEGA_DECODE_ROOT)?;
        let triangles = make_pass(device, "megakernel triangle positions", TRIANGLES_MEGA_DXIL, &MEGA_TRIANGLES_ROOT)?;
        tracing::info!(
            profile = "cs_6_6 (precompiled DXIL)",
            "rt megakernel: batched DECODE/POSITIONS/TRIANGLES passes active (LARP_RT_MEGAKERNEL=0 disables)"
        );
        Some(Self { decode, positions, triangles })
    }

    #[allow(dead_code)]
    pub(super) fn is_sm66(&self) -> bool {
        true
    }

    /// Dispatches all `specs` using `DECODE_MEGA` for multi-item `(src_base, dst_base)` groups
    /// and `single` for singleton groups (zero scratch overhead on 1-item batches).
    pub(super) fn dispatch_decode(&self, l: &HostList, single: &Pass, specs: &[DecodeSpec]) {
        if specs.is_empty() {
            return;
        }
        if specs.len() == 1 {
            let s = specs[0];
            single.bind(l);
            l.mark_gpu_work();
            // SAFETY: open list; caller keeps source and destination buffers alive.
            unsafe {
                let c = [s.triangles, s.mode, s.src_bias, s.limit];
                l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                l.list.SetComputeRootShaderResourceView(1, s.src_base);
                l.list.SetComputeRootUnorderedAccessView(2, s.dst_base + u64::from(s.dst_offset));
                l.list.Dispatch(s.triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
            }
            return;
        }
        MEGA_SCRATCH.with_borrow_mut(|sc| {
            let MegaScratch { order, decode_items: items, batches2: batches, .. } = sc;
            plan_decode_into(specs, order, items, batches);
            let any_multi = batches.iter().any(|b| b.item_count >= 2);
            let scratch = if any_multi {
                let bytes = (items.len() * std::mem::size_of::<DecodeItem>()) as u64;
                l.scratch(bytes).map(|(gpu, data)| {
                    // SAFETY: `data` points to `bytes` of mapped upload memory owned by `l`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(items.as_ptr().cast::<u8>(), data, bytes as usize);
                    }
                    gpu
                })
            } else {
                None
            };
            let has_scratch = scratch.is_some();
            // Dispatch all multi-item batches first, then all singletons (disjoint destinations):
            // at most 1 `mega.bind` and 1 `single.bind` per call (no PSO/root-sig ping-pong).
            if let Some(items_gpu) = scratch {
                self.decode.bind(l);
                l.mark_gpu_work();
                let mut mega_batches = 0u64;
                let mut mega_items = 0u64;
                for b in batches.iter() {
                    if !is_mega_batch(b, true) {
                        continue;
                    }
                    let table_va = items_gpu + (b.item_start * std::mem::size_of::<DecodeItem>()) as u64;
                    // SAFETY: open list; `items_gpu`, `src_base`, and `dst_base` live through execution.
                    unsafe {
                        let c = [b.item_count, 0u32, 0u32, 0u32];
                        l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, table_va);
                        l.list.SetComputeRootShaderResourceView(2, b.key.0);
                        l.list.SetComputeRootUnorderedAccessView(3, b.key.1);
                        l.list.Dispatch(b.total_groups, 1, 1);
                    }
                    mega_batches += 1;
                    mega_items += u64::from(b.item_count);
                }
                if mega_batches > 0 {
                    MEGA_BATCHES[KIND_DECODE].fetch_add(mega_batches, Ordering::Relaxed);
                    MEGA_ITEMS[KIND_DECODE].fetch_add(mega_items, Ordering::Relaxed);
                }
            }
            let mut single_bound = false;
            for b in batches.iter() {
                if is_mega_batch(b, has_scratch) {
                    continue;
                }
                if !single_bound {
                    single.bind(l);
                    l.mark_gpu_work();
                    single_bound = true;
                }
                for item in &items[b.item_start..b.item_start + b.item_count as usize] {
                    // SAFETY: open list; caller keeps source and destination buffers alive.
                    unsafe {
                        let c = [item.triangles, item.mode, item.src_bias, item.limit];
                        l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, b.key.0);
                        l.list.SetComputeRootUnorderedAccessView(2, b.key.1 + u64::from(item.dst_offset));
                        l.list.Dispatch(item.triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    }
                }
            }
        });
    }

    /// Dispatches all `specs` using `POSITIONS_MEGA` for multi-item `(src_base, dst_base)` groups
    /// and `single` for singleton groups.
    pub(super) fn dispatch_positions(&self, l: &HostList, single: &Pass, specs: &[PositionSpec]) {
        if specs.is_empty() {
            return;
        }
        if specs.len() == 1 {
            let s = specs[0];
            single.bind(l);
            l.mark_gpu_work();
            // SAFETY: open list; caller keeps source and destination buffers alive.
            unsafe {
                let c = [s.vertices, s.stride, s.src_bias, s.sanitize];
                l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                l.list.SetComputeRootShaderResourceView(1, s.src_base);
                l.list.SetComputeRootUnorderedAccessView(2, s.dst_base + u64::from(s.dst_offset));
                l.list.Dispatch(s.vertices.div_ceil(64).max(1), 1, 1);
            }
            return;
        }
        MEGA_SCRATCH.with_borrow_mut(|sc| {
            let MegaScratch { order, pos_items: items, batches2: batches, .. } = sc;
            plan_position_into(specs, order, items, batches);
            let any_multi = batches.iter().any(|b| b.item_count >= 2);
            let scratch = if any_multi {
                let bytes = (items.len() * std::mem::size_of::<PositionItem>()) as u64;
                l.scratch(bytes).map(|(gpu, data)| {
                    // SAFETY: `data` points to `bytes` of mapped upload memory owned by `l`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(items.as_ptr().cast::<u8>(), data, bytes as usize);
                    }
                    gpu
                })
            } else {
                None
            };
            let has_scratch = scratch.is_some();
            if let Some(items_gpu) = scratch {
                self.positions.bind(l);
                l.mark_gpu_work();
                let mut mega_batches = 0u64;
                let mut mega_items = 0u64;
                for b in batches.iter() {
                    if !is_mega_batch(b, true) {
                        continue;
                    }
                    let table_va = items_gpu + (b.item_start * std::mem::size_of::<PositionItem>()) as u64;
                    // SAFETY: open list; `items_gpu`, `src_base`, and `dst_base` live through execution.
                    unsafe {
                        let c = [b.item_count, 0u32, 0u32, 0u32];
                        l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, table_va);
                        l.list.SetComputeRootShaderResourceView(2, b.key.0);
                        l.list.SetComputeRootUnorderedAccessView(3, b.key.1);
                        l.list.Dispatch(b.total_groups, 1, 1);
                    }
                    mega_batches += 1;
                    mega_items += u64::from(b.item_count);
                }
                if mega_batches > 0 {
                    MEGA_BATCHES[KIND_POSITIONS].fetch_add(mega_batches, Ordering::Relaxed);
                    MEGA_ITEMS[KIND_POSITIONS].fetch_add(mega_items, Ordering::Relaxed);
                }
            }
            let mut single_bound = false;
            for b in batches.iter() {
                if is_mega_batch(b, has_scratch) {
                    continue;
                }
                if !single_bound {
                    single.bind(l);
                    l.mark_gpu_work();
                    single_bound = true;
                }
                for item in &items[b.item_start..b.item_start + b.item_count as usize] {
                    // SAFETY: open list; caller keeps source and destination buffers alive.
                    unsafe {
                        let c = [item.vertices, item.stride, item.src_bias, item.sanitize];
                        l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, b.key.0);
                        l.list.SetComputeRootUnorderedAccessView(2, b.key.1 + u64::from(item.dst_offset));
                        l.list.Dispatch(item.vertices.div_ceil(64).max(1), 1, 1);
                    }
                }
            }
        });
    }

    /// Dispatches all `specs` using `TRIANGLES_MEGA` for multi-item `(vb, ib, tf, uav)` groups
    /// and `single` for singleton groups.
    pub(super) fn dispatch_triangles(&self, l: &HostList, single: &Pass, specs: &[TriangleSpec]) {
        if specs.is_empty() {
            return;
        }
        if specs.len() == 1 {
            let s = specs[0];
            let item = s.item;
            let groups = triangle_copy_groups(item.triangles);
            let constants = [
                item.triangles,
                item.first,
                item.geometry,
                item.geometries,
                item.format,
                item.stride,
                item.vertices,
                item.vbias,
                item.index_size,
                item.ibias,
                item.transform,
                item.tbias,
                groups * 64,
                0,
                0,
                0,
            ];
            let uav = s.uav_base + u64::from(item.uav_offset);
            single.bind(l);
            l.mark_gpu_work();
            // SAFETY: open list; all input buffers and positions pool live through execution.
            unsafe {
                l.list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                l.list.SetComputeRootShaderResourceView(1, s.vb_base);
                l.list.SetComputeRootShaderResourceView(2, s.ib_base);
                l.list.SetComputeRootShaderResourceView(3, s.tf_base);
                l.list.SetComputeRootUnorderedAccessView(4, uav);
                l.list.Dispatch(groups, 1, 1);
            }
            return;
        }
        MEGA_SCRATCH.with_borrow_mut(|sc| {
            let MegaScratch { order, tri_items: items, batches4: batches, .. } = sc;
            plan_triangle_into(specs, order, items, batches);
            let any_multi = batches.iter().any(|b| b.item_count >= 2);
            let scratch = if any_multi {
                let bytes = (items.len() * std::mem::size_of::<TriangleItem>()) as u64;
                l.scratch(bytes).map(|(gpu, data)| {
                    // SAFETY: `data` points to `bytes` of mapped upload memory owned by `l`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(items.as_ptr().cast::<u8>(), data, bytes as usize);
                    }
                    gpu
                })
            } else {
                None
            };
            let has_scratch = scratch.is_some();
            if let Some(items_gpu) = scratch {
                self.triangles.bind(l);
                l.mark_gpu_work();
                let (mut last_vb, mut last_ib, mut last_tf, mut last_uav) = (u64::MAX, u64::MAX, u64::MAX, u64::MAX);
                let mut mega_batches = 0u64;
                let mut mega_items = 0u64;
                for b in batches.iter() {
                    if !is_mega_batch(b, true) {
                        continue;
                    }
                    let table_va = items_gpu + (b.item_start * std::mem::size_of::<TriangleItem>()) as u64;
                    // SAFETY: open list; all input buffers and positions pool live through execution.
                    unsafe {
                        let c = [b.item_count, 0u32, 0u32, 0u32];
                        l.list.SetComputeRoot32BitConstants(0, 4, c.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, table_va);
                        if b.key.0 != last_vb {
                            l.list.SetComputeRootShaderResourceView(2, b.key.0);
                            last_vb = b.key.0;
                        }
                        if b.key.1 != last_ib {
                            l.list.SetComputeRootShaderResourceView(3, b.key.1);
                            last_ib = b.key.1;
                        }
                        if b.key.2 != last_tf {
                            l.list.SetComputeRootShaderResourceView(4, b.key.2);
                            last_tf = b.key.2;
                        }
                        if b.key.3 != last_uav {
                            l.list.SetComputeRootUnorderedAccessView(5, b.key.3);
                            last_uav = b.key.3;
                        }
                        l.list.Dispatch(b.total_groups, 1, 1);
                    }
                    mega_batches += 1;
                    mega_items += u64::from(b.item_count);
                }
                if mega_batches > 0 {
                    MEGA_BATCHES[KIND_TRIANGLES].fetch_add(mega_batches, Ordering::Relaxed);
                    MEGA_ITEMS[KIND_TRIANGLES].fetch_add(mega_items, Ordering::Relaxed);
                }
            }
            let mut single_bound = false;
            let (mut last_vb, mut last_ib, mut last_tf, mut last_uav) = (u64::MAX, u64::MAX, u64::MAX, u64::MAX);
            for b in batches.iter() {
                if is_mega_batch(b, has_scratch) {
                    continue;
                }
                if !single_bound {
                    single.bind(l);
                    l.mark_gpu_work();
                    single_bound = true;
                }
                for item in &items[b.item_start..b.item_start + b.item_count as usize] {
                    let groups = item.group_end - item.group_start;
                    let constants = [
                        item.triangles,
                        item.first,
                        item.geometry,
                        item.geometries,
                        item.format,
                        item.stride,
                        item.vertices,
                        item.vbias,
                        item.index_size,
                        item.ibias,
                        item.transform,
                        item.tbias,
                        groups * 64,
                        0,
                        0,
                        0,
                    ];
                    let uav = b.key.3 + u64::from(item.uav_offset);
                    // SAFETY: open list; all input buffers and positions pool live through execution.
                    unsafe {
                        l.list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                        if b.key.0 != last_vb {
                            l.list.SetComputeRootShaderResourceView(1, b.key.0);
                            last_vb = b.key.0;
                        }
                        if b.key.1 != last_ib {
                            l.list.SetComputeRootShaderResourceView(2, b.key.1);
                            last_ib = b.key.1;
                        }
                        if b.key.2 != last_tf {
                            l.list.SetComputeRootShaderResourceView(3, b.key.2);
                            last_tf = b.key.2;
                        }
                        if uav != last_uav {
                            l.list.SetComputeRootUnorderedAccessView(4, uav);
                            last_uav = uav;
                        }
                        l.list.Dispatch(groups, 1, 1);
                    }
                }
            }
        });
    }
}

include!(concat!(env!("OUT_DIR"), "/rt_megakernels.rs"));

fn make_pass(device: &ID3D12Device, what: &str, bytes: &[u8], shape: &RootShape) -> Option<Pass> {
    if bytes.is_empty() {
        tracing::warn!(what, "rt megakernel: missing precompiled cs_6_6 DXIL");
        return None;
    }
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = match crate::host::root_signature_from_params(device, &params) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(what, ?err, "rt megakernel: root signature creation failed");
            return None;
        }
    };
    // SAFETY: valid root signature and precompiled DXIL slice live through the call.
    let pso = match unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })
    } {
        Ok(p) => p,
        Err(err) => {
            tracing::warn!(what, ?err, "rt megakernel: CreateComputePipelineState failed for precompiled cs_6_6 DXIL");
            return None;
        }
    };
    Some(Pass { root, pso })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_item(ends: &[u32], g: u32) -> usize {
        let mut lo = 0usize;
        let mut hi = ends.len() - 1;
        while lo < hi {
            let mid = (lo + hi) >> 1;
            if g < ends[mid] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    #[test]
    fn env_parsing_defaults_on() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some("no")));
    }

    #[test]
    fn window_for_shares_resource_base_within_32bit_limit() {
        assert_eq!(window_for(0x1000_0000, 0x1000_0124, 256), (0x1000_0000, 0x124));
        // Unknown base falls back to 16-byte aligned slice.
        assert_eq!(window_for(0, 0x1000_0124, 256), (0x1000_0120, 4));
        // Offset past 32-bit window falls back safely.
        assert_eq!(window_for(0x1000_0000, 0x1_1000_0008, 256), (0x1_1000_0000, 8));
    }

    #[test]
    fn decode_batches_group_and_binary_search_exactly() {
        let specs = [
            DecodeSpec { src_base: 0x1000, dst_base: 0x9000, triangles: 256, mode: 1, src_bias: 0, limit: 0, dst_offset: 0 },
            DecodeSpec { src_base: 0x2000, dst_base: 0x9000, triangles: 64, mode: 2, src_bias: 16, limit: 0, dst_offset: 2048 },
            DecodeSpec { src_base: 0x1000, dst_base: 0x9000, triangles: 512, mode: 3, src_bias: 64, limit: 100, dst_offset: 4096 },
        ];
        let (items, batches) = plan_decode_batches(&specs);
        assert_eq!(batches.len(), 2);
        // First batch groups the two 0x1000 items: 256 tris -> 128 pairs -> 2 groups; 512 tris -> 256 pairs -> 4 groups.
        assert_eq!(batches[0].key, (0x1000, 0x9000));
        assert_eq!(batches[0].item_count, 2);
        assert_eq!(batches[0].total_groups, 6);
        let b0 = &items[batches[0].item_start..batches[0].item_start + 2];
        assert_eq!((b0[0].group_start, b0[0].group_end), (0, 2));
        assert_eq!((b0[1].group_start, b0[1].group_end), (2, 6));
        let ends: Vec<u32> = b0.iter().map(|it| it.group_end).collect();
        for g in 0..2 {
            assert_eq!(find_item(&ends, g), 0);
        }
        for g in 2..6 {
            assert_eq!(find_item(&ends, g), 1);
        }
        // Second batch is the singleton 0x2000 item.
        assert_eq!(batches[1].key, (0x2000, 0x9000));
        assert_eq!(batches[1].item_count, 1);
        assert_eq!(batches[1].total_groups, 1);
    }

    #[test]
    fn positions_and_triangles_batches_split_at_dispatch_limit() {
        let pos_specs: Vec<PositionSpec> = (0..3)
            .map(|i| PositionSpec {
                src_base: 0x5000,
                dst_base: 0x8000,
                vertices: 64 * 30_000,
                stride: 8,
                src_bias: i * 16,
                sanitize: 0,
                dst_offset: i * 256,
            })
            .collect();
        let (_items, batches) = plan_position_batches(&pos_specs);
        // 30_000 + 30_000 = 60_000 <= 65_535 (batch 0), third pushes over -> batch 1.
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].item_count, 2);
        assert_eq!(batches[0].total_groups, 60_000);
        assert_eq!(batches[1].item_count, 1);
        assert_eq!(batches[1].total_groups, 30_000);

        let tri_specs = [
            TriangleSpec {
                vb_base: 0xA000,
                ib_base: 0xB000,
                tf_base: 0xC000,
                uav_base: 0xD000,
                item: TriangleItem { triangles: 0, first: 0, geometry: 0, geometries: 2, ..Default::default() },
            },
            TriangleSpec {
                vb_base: 0xA000,
                ib_base: 0xB000,
                tf_base: 0xC000,
                uav_base: 0xD000,
                item: TriangleItem { triangles: 129, first: 0, geometry: 1, geometries: 2, ..Default::default() },
            },
        ];
        let (t_items, t_batches) = plan_triangle_batches(&tri_specs);
        assert_eq!(t_batches.len(), 1);
        // Zero-triangle geom still gets 1 group to write its header offset; 129 tris = 387 corners -> 7 groups.
        assert_eq!(t_batches[0].total_groups, 8);
        assert_eq!((t_items[0].group_start, t_items[0].group_end, t_items[0].threads), (0, 1, 64));
        assert_eq!((t_items[1].group_start, t_items[1].group_end, t_items[1].threads), (1, 8, 448));
    }

    #[test]
    fn plan_into_skips_sort_when_sorted_matches_unsorted_and_separates_passes() {
        // Interleaved multi-item (0x1000, 0x3000) and singleton (0x2000, 0x4000) keys.
        let sorted = [
            DecodeSpec { src_base: 0x1000, dst_base: 0x9000, triangles: 64, mode: 1, src_bias: 0, limit: 0, dst_offset: 0 },
            DecodeSpec { src_base: 0x1000, dst_base: 0x9000, triangles: 128, mode: 1, src_bias: 16, limit: 0, dst_offset: 256 },
            DecodeSpec { src_base: 0x2000, dst_base: 0x9000, triangles: 64, mode: 1, src_bias: 0, limit: 0, dst_offset: 512 },
            DecodeSpec { src_base: 0x3000, dst_base: 0x9000, triangles: 64, mode: 1, src_bias: 0, limit: 0, dst_offset: 768 },
            DecodeSpec { src_base: 0x3000, dst_base: 0x9000, triangles: 64, mode: 1, src_bias: 32, limit: 0, dst_offset: 1024 },
            DecodeSpec { src_base: 0x4000, dst_base: 0x9000, triangles: 64, mode: 1, src_bias: 0, limit: 0, dst_offset: 1280 },
        ];
        let unsorted = [sorted[3], sorted[2], sorted[5], sorted[1], sorted[4], sorted[0]];
        let (mut order, mut items_s, mut batches_s) = (Vec::new(), Vec::new(), Vec::new());
        plan_decode_into(&sorted, &mut order, &mut items_s, &mut batches_s);
        assert!(order.is_empty(), "sorted input must not allocate or populate order scratch");
        let (mut items_u, mut batches_u) = (Vec::new(), Vec::new());
        plan_decode_into(&unsorted, &mut order, &mut items_u, &mut batches_u);
        assert_eq!(order.len(), unsorted.len());
        assert_eq!(batches_s, batches_u);
        assert_eq!(items_s.len(), items_u.len());

        // Reusing scratch clears prior contents and retains capacity.
        let cap_before = items_u.capacity();
        plan_decode_into(&sorted[..2], &mut order, &mut items_u, &mut batches_u);
        assert_eq!(batches_u.len(), 1);
        assert_eq!(items_u.len(), 2);
        assert_eq!(items_u.capacity(), cap_before);

        // 2-pass dispatch emits all multi-item batches first, then all singletons (2 total kinds,
        // or 1 kind when scratch is unavailable), covering every batch exactly once.
        let mega: Vec<u64> = batches_s.iter().filter(|b| is_mega_batch(b, true)).map(|b| b.key.0).collect();
        let single: Vec<u64> = batches_s.iter().filter(|b| !is_mega_batch(b, true)).map(|b| b.key.0).collect();
        assert_eq!(mega, vec![0x1000, 0x3000]);
        assert_eq!(single, vec![0x2000, 0x4000]);
        assert_eq!(batches_s.iter().filter(|b| is_mega_batch(b, false)).count(), 0);
        assert_eq!(batches_s.iter().filter(|b| !is_mega_batch(b, false)).count(), batches_s.len());
    }

    #[test]
    fn embedded_megakernel_dxil_is_valid_dxbc() {
        for (name, bytes) in [
            ("decode", DECODE_MEGA_DXIL),
            ("positions", POSITIONS_MEGA_DXIL),
            ("triangles", TRIANGLES_MEGA_DXIL),
        ] {
            #[cfg(windows)]
            {
                assert!(!bytes.is_empty(), "{name}: embedded megakernel DXIL is empty");
                assert!(bytes.starts_with(b"DXBC"), "{name}: embedded megakernel DXIL missing DXBC header");
                assert!(bytes.len() >= 28, "{name}: embedded megakernel DXIL truncated ({} bytes)", bytes.len());
                assert!(
                    !bytes[4..20].iter().all(|&b| b == 0),
                    "{name}: embedded megakernel DXIL is unsigned (zero checksum)"
                );
            }
            #[cfg(not(windows))]
            assert!(bytes.is_empty(), "{name}: expected empty slice on non-Windows");
        }
    }
}
