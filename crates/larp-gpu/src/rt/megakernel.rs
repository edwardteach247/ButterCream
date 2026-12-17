//! `V3-6.2`: Batched megakernel compute passes for RT input preparation (`DECODE`,
//! `POSITIONS`, `TRIANGLES`).
//!
//! Replaces 1-dispatch-per-geometry nested loops in `rt.rs` with work-item-table
//! megakernels that group all geometries sharing source/destination GPU buffer bases
//! into a single `Dispatch(total_groups, 1, 1)` per `(src_base, dst_base)` batch.
//!
//! Each threadgroup maps `SV_GroupID.x` to its work item in `O(log K)` wave-uniform
//! steps (zero branch divergence across the 64-lane group). Compiles as SM 6.6 DXIL
//! (`cs_6_6`) when `dxc.exe` is available, with automatic in-process `D3DCompile`
//! `cs_5_1` fallback so every Windows and Wine system gets batched execution with
//! zero external tool dependency.
//!
//! Controlled by `LARP_RT_MEGAKERNEL` (default ON; `0`/`off`/`false`/`no` disables).

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{PCSTR, s};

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

/// `LARP_RT_MEGAKERNEL_SM66` (default ON when `dxc.exe` is present; `0`/`off` forces in-process FXC `cs_5_1`).
#[inline]
fn try_sm66_dxc() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_MEGAKERNEL_SM66").ok();
        parse_enabled(raw.as_deref())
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
        |s| s.item.triangles.div_ceil(64).clamp(1, MAX_TRI_GROUPS_PER_ITEM),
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
    sm66: bool,
}

const MEGA_DECODE_ROOT: RootShape = RootShape { constants: 4, srvs: 2, uavs: 1 };
const MEGA_TRIANGLES_ROOT: RootShape = RootShape { constants: 4, srvs: 4, uavs: 1 };

impl Megakernels {
    pub(super) fn make(device: &ID3D12Device) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let dxc_path = if try_sm66_dxc() { find_dxc() } else { None };
        let (decode, d_sm66) = compile_pass(device, "megakernel packed indices", DECODE_MEGA, &MEGA_DECODE_ROOT, dxc_path.as_deref())?;
        let (positions, p_sm66) = compile_pass(device, "megakernel quantised positions", POSITIONS_MEGA, &MEGA_DECODE_ROOT, dxc_path.as_deref())?;
        let (triangles, t_sm66) = compile_pass(device, "megakernel triangle positions", TRIANGLES_MEGA, &MEGA_TRIANGLES_ROOT, dxc_path.as_deref())?;
        let sm66 = d_sm66 && p_sm66 && t_sm66;
        tracing::info!(
            profile = if sm66 { "cs_6_6 (DXC)" } else { "cs_5_1 (FXC fallback)" },
            "rt megakernel: batched DECODE/POSITIONS/TRIANGLES passes active (LARP_RT_MEGAKERNEL=0 disables)"
        );
        Some(Self { decode, positions, triangles, sm66 })
    }

    #[allow(dead_code)]
    pub(super) fn is_sm66(&self) -> bool {
        self.sm66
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
            let groups = item.triangles.div_ceil(64).clamp(1, MAX_TRI_GROUPS_PER_ITEM);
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

/// Locates `dxc.exe` from env (`LARP_PC_DXC` / `CLANCY_PC_DXC` / `DXC`) or Windows SDK bin dir.
fn find_dxc() -> Option<PathBuf> {
    for var in ["LARP_PC_DXC", "CLANCY_PC_DXC", "DXC"] {
        if let Some(p) = std::env::var_os(var).map(PathBuf::from).filter(|p| p.is_file()) {
            return Some(p);
        }
    }
    let root = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    let mut vers: Vec<PathBuf> = std::fs::read_dir(&root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    vers.sort();
    for p in vers.into_iter().rev() {
        let cand = p.join("x64").join("dxc.exe");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn compile_dxc_cs66(dxc: &std::path::Path, what: &str, source: &str) -> Option<Vec<u8>> {
    let dir = std::env::temp_dir().join("larp-rt-mega");
    std::fs::create_dir_all(&dir).ok()?;
    let pid = std::process::id();
    let tag: String = what.bytes().map(|b| if b.is_ascii_alphanumeric() { b as char } else { '_' }).collect();
    let hlsl = dir.join(format!("{tag}_{pid}.hlsl"));
    let dxil = dir.join(format!("{tag}_{pid}.dxil"));
    std::fs::write(&hlsl, source).ok()?;
    let status = std::process::Command::new(dxc)
        .args(["-nologo", "-T", "cs_6_6", "-E", "main", "-O3", "-Fo"])
        .arg(&dxil)
        .arg(&hlsl)
        .output()
        .ok()?;
    let _ = std::fs::remove_file(&hlsl);
    if !status.status.success() {
        let _ = std::fs::remove_file(&dxil);
        tracing::debug!(
            what,
            stderr = %String::from_utf8_lossy(&status.stderr),
            "rt megakernel: cs_6_6 DXC compile failed; falling back to cs_5_1"
        );
        return None;
    }
    let bytes = std::fs::read(&dxil).ok();
    let _ = std::fs::remove_file(&dxil);
    bytes.filter(|b| !b.is_empty())
}

fn compile_fxc_cs51(what: &str, source: &str) -> Option<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: `source` lives through the call; out pointers belong to us.
    let res = unsafe {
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
    if res.is_err() {
        let text = errors.map(|e| {
            // SAFETY: valid error blob returned by D3DCompile.
            let b = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
            String::from_utf8_lossy(b).into_owned()
        });
        tracing::warn!(what, errors = text.unwrap_or_default(), "rt megakernel: cs_5_1 compile failed");
        return None;
    }
    code
}

fn make_pso(device: &ID3D12Device, root: &ID3D12RootSignature, bytes: &[u8]) -> Option<ID3D12PipelineState> {
    // SAFETY: valid root signature and shader bytecode slice live through the call.
    unsafe {
        device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })
            .ok()
    }
}

fn compile_pass(
    device: &ID3D12Device,
    what: &str,
    source: &str,
    shape: &RootShape,
    dxc: Option<&std::path::Path>,
) -> Option<(Pass, bool)> {
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = crate::host::root_signature_from_params(device, &params).ok()?;
    if let Some(dxc_path) = dxc
        && let Some(dxil) = compile_dxc_cs66(dxc_path, what, source)
        && let Some(pso) = make_pso(device, &root, &dxil)
    {
        return Some((Pass { root, pso }, true));
    }
    let blob = compile_fxc_cs51(what, source)?;
    // SAFETY: valid DXBC blob returned by `D3DCompile`.
    let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
    let pso = make_pso(device, &root, bytes)?;
    Some((Pass { root, pso }, false))
}

/// Batched megakernel for packed console index format 53 -> R16_UINT (`V3-6.2`).
/// Compatible with both DXC `cs_6_6` and FXC `cs_5_1`.
const DECODE_MEGA: &str = r"
cbuffer C : register(b0) { uint item_count; uint pad0; uint pad1; uint pad2; };
ByteAddressBuffer items : register(t0);
ByteAddressBuffer ib : register(t1);
RWByteAddressBuffer outb : register(u0);

uint u16at(uint o, uint bias, uint src_bytes) {
    if (o + 2u > src_bytes) return 0u;
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

uint3 corners(uint t, uint triangles, uint bias, uint limit, uint first, uint words, uint blocks, uint swap, uint src_bytes) {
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
        u16at(at + 2u * (base + c0), bias, src_bytes),
        u16at(at + 2u * (base + c1), bias, src_bytes),
        u16at(at + 2u * (base + c2), bias, src_bytes)
    );
    if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) return uint3(0u, 0u, 0u);
    return v;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    if (item_count == 0u) return;
    uint g = gid.x;
    uint lo = 0u;
    uint hi = item_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint end_g = items.Load(32u * mid + 24u);
        if (g < end_g) hi = mid; else lo = mid + 1u;
    }
    uint4 w0 = items.Load4(32u * lo);
    uint4 w1 = items.Load4(32u * lo + 16u);
    if (g >= w1.z) return;
    uint triangles = w0.x;
    uint mode = w0.y;
    uint bias = w0.z;
    uint limit = w0.w;
    uint dst_offset = w1.x;
    uint p = (g - w1.y) * 64u + tid.x;
    if (2u * p >= triangles) return;
    uint swap = mode >> 31;
    uint src_bytes = mode & 0x7FFFFFFCu;
    if (src_bytes < 12u) {
        outb.Store3(dst_offset + 12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    if (blocks == 0u || words > 0x1FFFFFFFu) {
        outb.Store3(dst_offset + 12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint first = 12u + 16u * blocks;
    if (first > src_bytes) {
        outb.Store3(dst_offset + 12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint3 a = corners(2u * p, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    uint3 b = corners(2u * p + 1u, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    outb.Store3(dst_offset + 12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
";

/// Batched megakernel for console quantised vertex format 16 -> R32G32B32_FLOAT (`V3-6.2`).
const POSITIONS_MEGA: &str = r"
cbuffer C : register(b0) { uint item_count; uint pad0; uint pad1; uint pad2; };
ByteAddressBuffer items : register(t0);
ByteAddressBuffer vb : register(t1);
RWByteAddressBuffer outb : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    if (item_count == 0u) return;
    uint g = gid.x;
    uint lo = 0u;
    uint hi = item_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint end_g = items.Load(32u * mid + 24u);
        if (g < end_g) hi = mid; else lo = mid + 1u;
    }
    uint4 w0 = items.Load4(32u * lo);
    uint4 w1 = items.Load4(32u * lo + 16u);
    if (g >= w1.z) return;
    uint vertices = w0.x;
    uint stride = w0.y;
    uint bias = w0.z;
    uint sanitize = w0.w;
    uint dst_offset = w1.x;
    uint v = (g - w1.y) * 64u + tid.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 u = asuint(o);
    if (any((u & 0x7F800000u) == 0x7F800000u)) {
        u = uint3(0x7FC00000u, 0u, 0u);
    } else if (sanitize != 0u) {
        uint3 m = u & 0x7FFFFFFFu;
        if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
            u = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
        }
    }
    outb.Store3(dst_offset + 12u * v, u);
}
";

/// Batched megakernel for BLAS triangle position pool copies (`V3-6.2`, vectorized
/// `Load2`/`Load3`, constant reciprocals, loop-hoisted 3x4 transform).
const TRIANGLES_MEGA: &str = r"
cbuffer C : register(b0) { uint item_count; uint pad0; uint pad1; uint pad2; };
ByteAddressBuffer items : register(t0);
ByteAddressBuffer vb : register(t1);
ByteAddressBuffer ib : register(t2);
ByteAddressBuffer tf : register(t3);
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

float3 vertex_at(uint v, uint format, uint stride, uint vertices, uint vbias) {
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

uint3 tri_indices(uint t, uint index_size, uint ibias) {
    uint k = 3u * t;
    if (index_size == 0u) return uint3(k, k + 1u, k + 2u);
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        uint2 w = ib.Load2(a & ~3u);
        if ((a & 2u) == 0u) return uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu);
        return uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
    }
    return ib.Load3(ibias + 4u * k);
}

float3 placed(float3 p, uint transform, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    if (item_count == 0u) return;
    uint g = gid.x;
    uint lo = 0u;
    uint hi = item_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint end_g = items.Load(64u * mid + 56u);
        if (g < end_g) hi = mid; else lo = mid + 1u;
    }
    uint4 w0 = items.Load4(64u * lo);
    uint4 w1 = items.Load4(64u * lo + 16u);
    uint4 w2 = items.Load4(64u * lo + 32u);
    uint4 w3 = items.Load4(64u * lo + 48u);
    if (g >= w3.z) return;
    uint triangles = w0.x;
    uint first = w0.y;
    uint geometry = w0.z;
    uint geometries = w0.w;
    uint format = w1.x;
    uint stride = w1.y;
    uint vertices = w1.z;
    uint vbias = w1.w;
    uint index_size = w2.x;
    uint ibias = w2.y;
    uint transform = w2.z;
    uint tbias = w2.w;
    uint uav_offset = w3.x;
    uint local_tid = (g - w3.y) * 64u + tid.x;
    uint threads = w3.w;

    if (local_tid == 0u) {
        if (geometry == 0u) outb.Store(uav_offset, geometries);
        outb.Store(uav_offset + 4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(uav_offset + 8u + 4u * geometry, first + triangles);
    }
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    uint area = uav_offset + 4u * (geometries + 2u);
    for (uint t = local_tid; t < triangles; t += threads) {
        uint3 idx = tri_indices(t, index_size, ibias);
        float3 p0 = placed(vertex_at(idx.x, format, stride, vertices, vbias), transform, r0, r1, r2);
        float3 p1 = placed(vertex_at(idx.y, format, stride, vertices, vbias), transform, r0, r1, r2);
        float3 p2 = placed(vertex_at(idx.z, format, stride, vertices, vbias), transform, r0, r1, r2);
        uint at = area + 36u * (first + t);
        outb.Store3(at, asuint(p0));
        outb.Store3(at + 12u, asuint(p1));
        outb.Store3(at + 24u, asuint(p2));
    }
}
";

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
        // Zero-triangle geom still gets 1 group to write its header offset; 129 tris -> 3 groups.
        assert_eq!(t_batches[0].total_groups, 4);
        assert_eq!((t_items[0].group_start, t_items[0].group_end, t_items[0].threads), (0, 1, 64));
        assert_eq!((t_items[1].group_start, t_items[1].group_end, t_items[1].threads), (1, 4, 192));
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
    fn all_three_megakernel_shaders_compile_fxc_and_optional_dxc() {
        assert!(compile_fxc_cs51("test decode", DECODE_MEGA).is_some());
        assert!(compile_fxc_cs51("test positions", POSITIONS_MEGA).is_some());
        assert!(compile_fxc_cs51("test triangles", TRIANGLES_MEGA).is_some());
        if let Some(dxc) = find_dxc() {
            assert!(compile_dxc_cs66(&dxc, "test_decode_66", DECODE_MEGA).is_some());
            assert!(compile_dxc_cs66(&dxc, "test_positions_66", POSITIONS_MEGA).is_some());
            assert!(compile_dxc_cs66(&dxc, "test_triangles_66", TRIANGLES_MEGA).is_some());
        }
    }
}
