//! Unified table-binding candidate collector, register allocator, and `MidIrOp` /
//! [`TargetEmitter`] lowering seam bridging [`abi::plan_for_stage`] directly into
//! [`target_ir::DxilDirectEmitter`] (or a future `SpirvEmitter`).
//!
//! Adapted from `09-darner` `crates/darner-shader/src/emit/lower/tables.rs`
//! (GPL-3.0-or-later, TrustNo1/Darner & CoinTosser's `larp-shader`), decoupled from
//! `lower.rs` internals so `emit/mod.rs` and `FN2-GFX.3` Step B share one pure seam.

use std::collections::{BTreeMap, HashSet};

use crate::emit::abi::{self, Candidate, Kind, Place, Plan};
#[cfg(test)]
use crate::emit::bitcode::V;
use crate::emit::shader::{MAX_DIRECT_SLOTS, SLOT_DIRECT_BASE};
#[cfg(test)]
use crate::emit::shader::Shader;
#[cfg(test)]
use crate::emit::target_ir::{
    DescriptorClass, DirectHeapAccess, MidIrBlock, MidIrOp, MidIrProgram, MidIrVal,
    PromotedRootCbv, dxil_adapter::DxilDirectEmitter, emit_mid_ir,
};
use std::sync::atomic::{AtomicU64, Ordering};
use crate::gfx10::Fields;
use crate::ir::Program;
use crate::native::{HwStage, NativeProgram, ResourceType, RootType};
use crate::resource::{Address, Resources, Role, Site, Source};

/// Sentinel `Place.0` for a sampler addressed directly in the title's sampler heap.
pub(crate) const SAMPLER_HEAP: u8 = u8::MAX;
/// Default byte bound assumed when a raw buffer view is promoted by address.
pub(crate) const DEFAULT_RAW_SRV_BYTES: u32 = 0x1_0000;

/// How a static table entry is used across a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TableUse {
    Constants,
    Read { shape: u8, props1: u32 },
    Unordered { shape: u8, props1: u32 },
}

#[derive(Debug, Clone, Copy)]
struct PlaceUses {
    kind: Option<TableUse>,
    weight: u64,
    end: Option<u32>,
}

/// Register assignments derived deterministically from an [`abi::Plan`].
/// Populated in production when `LARP_DIRECT_SM66_BINDLESS=1` or
/// `LARP_USER_DATA_DENSE=1` to emit a [`DirectBindingManifest`] for `FN2-GFX.3`;
/// otherwise constructed with [`Self::from_plan_dwords_only`] (zero heap allocations).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct TableRegisters {
    /// Promoted root CBVs (`b<slot>` in `ROOT_CBV_SPACE`, starting at `SLOT_DIRECT_BASE`).
    pub cbvs: BTreeMap<Place, u8>,
    /// Raw buffer views bound by root address (`t<slot>`, byte range end).
    pub root_srvs: BTreeMap<Place, (u8, u32)>,
    /// Raw table SRVs (first), individual table views (next), and bundled views (last).
    pub views: BTreeMap<Place, (u8, (u32, u32))>,
    /// First register of views sharing one 1-DWORD SRV bundle (`Some(0)` when `bundle_raw`).
    pub shared_from: Option<u8>,
    /// True when `raw_tables` and `bundled` share one contiguous 1-DWORD SRV table.
    pub bundle_raw: bool,
    /// Table UAVs (`u<reg>`, `shape | 0x1000`).
    pub unordered: BTreeMap<Place, (u8, (u32, u32))>,
    /// Number of raw table SRVs occupying the lower raw shift slots before raw UAVs.
    pub unordered_shift_base: u8,
    /// Contiguous sampler heap runs: `(base_register, first_heap_sampler, count)`.
    pub sampler_runs: Vec<(u8, u32, u8)>,
    /// Root-signature DWORDs consumed by the source plan.
    pub dwords: u32,
}

impl TableRegisters {
    /// Zero-allocation summary used when both `LARP_DIRECT_SM66_BINDLESS=0`
    /// and `LARP_USER_DATA_DENSE=0`.
    pub(crate) fn from_plan_dwords_only(plan: &Plan) -> Self {
        Self {
            dwords: plan.dwords(),
            ..Default::default()
        }
    }

    /// Assigns deterministic direct-root and descriptor-table registers from `plan`.
    pub(crate) fn from_plan(plan: &Plan) -> Self {
        let mut r = Self {
            bundle_raw: plan.bundle_raw,
            unordered_shift_base: plan.raw_tables.len() as u8,
            dwords: plan.dwords(),
            ..Default::default()
        };
        let mut next_direct = 0u8;
        for &place in &plan.cbvs {
            if usize::from(next_direct) >= usize::from(MAX_DIRECT_SLOTS) {
                break;
            }
            r.cbvs.insert(place, SLOT_DIRECT_BASE + next_direct);
            next_direct += 1;
        }
        for &(place, max_bytes) in &plan.root_srvs {
            if usize::from(next_direct) >= usize::from(MAX_DIRECT_SLOTS) {
                break;
            }
            r.root_srvs
                .insert(place, (SLOT_DIRECT_BASE + next_direct, max_bytes));
            next_direct += 1;
        }
        let raw_views = plan.raw_tables.iter().map(|&place| (place, 11u8, 0u32));
        r.shared_from = if plan.bundle_raw {
            Some(0)
        } else {
            (!plan.bundled.is_empty()).then_some((plan.raw_tables.len() + plan.views.len()) as u8)
        };
        let ordered_views = raw_views
            .chain(plan.views.iter().copied())
            .chain(plan.bundled.iter().copied());
        for (reg, (place, shape, props1)) in (0u8..).zip(ordered_views) {
            r.views
                .insert(place, (reg, (u32::from(shape), props1)));
        }
        for (reg, &(place, shape, props1)) in (0u8..).zip(plan.uavs.iter()) {
            r.unordered
                .insert(place, (reg, (u32::from(shape) | 0x1000, props1)));
        }
        let mut s_reg = 0u8;
        for &((_, first), count) in &plan.samplers {
            r.sampler_runs.push((s_reg, first, count));
            s_reg = s_reg.saturating_add(count);
        }
        r
    }

    /// Two-bit index inside `USER_RAW_SHIFTS` for raw view `place`, if any.
    pub(crate) fn raw_shift_index(&self, place: Place) -> Option<u8> {
        if let Some(&(reg, _)) = self.root_srvs.get(&place) {
            let offset = reg.checked_sub(SLOT_DIRECT_BASE)?;
            return (offset < abi::RAW_VIEWS as u8).then_some(offset);
        }
        if let Some(&(reg, (11, _))) = self.views.get(&place) {
            return (abi::RAW_VIEWS as u8 - 1).checked_sub(reg);
        }
        if let Some(&(reg, (0x100b, _))) = self.unordered.get(&place) {
            return (abi::RAW_VIEWS as u8 - 1)
                .checked_sub(self.unordered_shift_base)?
                .checked_sub(reg);
        }
        None
    }

    /// Lowers all planned bindings into a backend-agnostic [`MidIrProgram`] plus
    /// the parallel array of constant descriptor/register index values referenced
    /// by each [`MidIrVal`] in `DirectHeapHandle`.
    #[cfg(test)]
    pub(crate) fn to_mid_ir(&self, stage: HwStage) -> (MidIrProgram, Vec<u32>) {
        let mut ops = Vec::new();
        let mut indices = Vec::new();
        let mut cbv_slots: Vec<u8> = self.cbvs.values().copied().collect();
        cbv_slots.sort_unstable();
        for slot in cbv_slots {
            ops.push(MidIrOp::PromotedCbvLoad(PromotedRootCbv {
                slot,
                row: 0,
                dynamic_offset: false,
            }));
        }
        let mut push_heap = |class: DescriptorClass, index: u32, props: (u32, u32)| {
            let val = MidIrVal(indices.len() as u32);
            indices.push(index);
            ops.push(MidIrOp::DirectHeapHandle(DirectHeapAccess {
                class,
                index: val,
                non_uniform: false,
                props,
            }));
        };
        let mut root_srvs: Vec<(u8, u32)> = self.root_srvs.values().copied().collect();
        root_srvs.sort_unstable();
        for (slot, _) in root_srvs {
            push_heap(DescriptorClass::Srv, u32::from(slot), (11, 0));
        }
        let mut views: Vec<(u8, (u32, u32))> = self.views.values().copied().collect();
        views.sort_unstable();
        for (reg, props) in views {
            push_heap(DescriptorClass::Srv, u32::from(reg), props);
        }
        let mut uavs: Vec<(u8, (u32, u32))> = self.unordered.values().copied().collect();
        uavs.sort_unstable();
        for (reg, props) in uavs {
            push_heap(DescriptorClass::Uav, u32::from(reg), props);
        }
        for &(_, first, count) in &self.sampler_runs {
            if count > 0 {
                push_heap(DescriptorClass::Sampler, first, (14, 0));
            }
        }
        (
            MidIrProgram {
                stage,
                blocks: vec![MidIrBlock { id: 0, ops }],
            },
            indices,
        )
    }
}

/// Lowers `regs` through any [`TargetEmitter`] (`DxilDirectEmitter`, `MockSpirvEmitter`, etc.).
#[cfg(test)]
pub(crate) fn emit_planned_bindings<E: crate::emit::target_ir::TargetEmitter>(
    stage: HwStage,
    regs: &TableRegisters,
    emitter: &mut E,
) -> Result<(Vec<E::Handle>, Vec<u32>), E::Error> {
    let (program, indices) = regs.to_mid_ir(stage);
    let handles = emit_mid_ir(&program, emitter)?;
    Ok((handles, indices))
}

/// Lowers `regs` directly into DXIL handles in `shader`'s `block` via [`DxilDirectEmitter`].
#[cfg(test)]
pub(crate) fn emit_planned_bindings_to_dxil(
    stage: HwStage,
    regs: &TableRegisters,
    shader: &mut Shader,
    block: usize,
) -> Result<Vec<V>, &'static str> {
    let (program, indices) = regs.to_mid_ir(stage);
    let vals: Vec<V> = indices.into_iter().map(|i| shader.m.i32(i)).collect();
    let mut emitter = DxilDirectEmitter::new(shader, block, &vals);
    emit_mid_ir(&program, &mut emitter)
}

fn classify_use(
    native: &NativeProgram,
    p: &Program,
    site: Site,
    rp_user_data: u8,
    dword: u32,
) -> Option<(TableUse, Option<u32>)> {
    let used = native
        .used
        .iter()
        .filter(|u| {
            u.root == RootType::Table
                && u.user_data == rp_user_data
                && u.table_offset_dwords <= dword
        })
        .max_by_key(|u| u.table_offset_dwords)?;
    let inst = p.blocks.get(site.0)?.insts.get(site.1)?;
    let name = inst.name();
    match &inst.fields {
        Fields::Smem { offset, soffset, .. } => {
            let count = match name.strip_prefix("s_buffer_load_dword")? {
                "" => 1u32,
                x => x.strip_prefix('x')?.parse().ok()?,
            };
            match used.kind {
                ResourceType::Cbv => Some((TableUse::Constants, None)),
                ResourceType::Srv => {
                    let no_soff = matches!(
                        soffset,
                        crate::gfx10::Operand::Scalar {
                            code: crate::gfx10::NULL,
                            ..
                        }
                    );
                    let at = u32::try_from(*offset).ok().filter(|o| no_soff && o % 4 == 0);
                    Some((
                        TableUse::Read {
                            shape: 11,
                            props1: 0,
                        },
                        at.and_then(|o| o.checked_add(4 * count)),
                    ))
                }
                _ => None,
            }
        }
        Fields::Buffer {
            offset,
            soffset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } if !*lds && !*tfe => {
            let typed = name.contains("_format_");
            if used.kind == ResourceType::Cbv {
                return (!typed && name.contains("_load_")).then_some((TableUse::Constants, None));
            }
            let store = name.starts_with("buffer_store_");
            let atomic = name.starts_with("buffer_atomic_");
            let load = name.starts_with("buffer_load_")
                || (format.is_some() && name.starts_with("tbuffer_load_format_"));
            if !(store || atomic || load) {
                return None;
            }
            let uav = store || atomic || used.kind == ResourceType::Uav;
            let (shape, props1) = if typed && format.is_none() {
                (10u8, 0x409u32)
            } else {
                (11u8, 0u32)
            };
            let kind = if uav {
                TableUse::Unordered { shape, props1 }
            } else {
                TableUse::Read { shape, props1 }
            };
            let count = match name.strip_prefix("buffer_load_dword") {
                Some("") => Some(1u32),
                Some(x) => x.strip_prefix('x').and_then(|n| n.parse().ok()),
                None => None,
            };
            let fixed = shape == 11
                && !*offen
                && !*idxen
                && matches!(
                    soffset,
                    crate::gfx10::Operand::Scalar {
                        code: crate::gfx10::NULL,
                        ..
                    } | crate::gfx10::Operand::Const(128)
                )
                && *offset % 4 == 0;
            Some((
                kind,
                count.filter(|_| fixed).map(|n| u32::from(*offset) + 4 * n),
            ))
        }
        Fields::Image {
            dim,
            tfe,
            lwe,
            dmask,
            ..
        } if !*tfe && !*lwe && !name.starts_with("image_atomic_") => {
            let store = name == "image_store";
            let load = matches!(name, "image_load" | "image_load_mip");
            let sized = name == "image_get_resinfo";
            let sample = name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_lod";
            let uav = store || used.kind == ResourceType::Uav;
            if !(sized || load || (sample && !uav) || (store && *dmask == 0xF)) {
                return None;
            }
            let shape = match dim {
                0 => 1u8,
                1 => 2u8,
                2 => 4u8,
                3 if !uav && !load => 5u8,
                4 => 6u8,
                5 => 7u8,
                _ => return None,
            };
            let kind = if uav {
                TableUse::Unordered {
                    shape,
                    props1: 0x409,
                }
            } else {
                TableUse::Read {
                    shape,
                    props1: 0x409,
                }
            };
            Some((kind, None))
        }
        _ => None,
    }
}

/// Pure candidate collector over `native`, `p`, and `res` (zero `lower.rs` dependency).
pub(crate) fn collect_table_candidates(
    native: &NativeProgram,
    p: &Program,
    res: &Resources,
) -> Vec<Candidate> {
    let depths = abi::loop_depths(&p.blocks);
    let scalar: BTreeMap<Site, Address> = res.scalar.iter().copied().collect();
    let waterfall: HashSet<Site> = res.waterfall.loads.iter().copied().collect();
    let allow_uavs = abi::promote_table_uavs();
    let allow_samplers = abi::promote_samplers();

    let mut banned: HashSet<Place> = HashSet::new();
    let mut uses: BTreeMap<Place, PlaceUses> = BTreeMap::new();
    let mut samplers: BTreeMap<u32, u64> = BTreeMap::new();

    for d in &res.descriptors {
        let block_weight = abi::use_weight(depths.get(d.site.0).copied().unwrap_or(0));
        if d.role == Role::Sampler {
            if !allow_samplers {
                continue;
            }
            if let Source::Loaded { load, first } = d.source
                && !waterfall.contains(&load)
                && let Some(a) = scalar.get(&load)
                && a.dynamic.is_none()
                && let Some(rp) = native.layout.get(a.param)
                && rp.root == RootType::SamplerHeap
                && let Some(byte) = a.offset.checked_add(4 * u32::from(first))
                && byte.is_multiple_of(16)
                && byte < 2048 * 16
            {
                let entry = samplers.entry(byte / 16).or_insert(0);
                *entry = entry.saturating_add(block_weight);
            }
            continue;
        }
        let Source::Loaded { load, first } = d.source else {
            for leaf in d.source.leaves() {
                if let Source::Loaded { load, first } | Source::Fetched { load, first } = leaf
                    && let Some(a) = scalar.get(load)
                    && let Some(rp) = native.layout.get(a.param)
                    && rp.root == RootType::Table
                    && let Some(total) = a.offset.checked_add(4 * u32::from(*first))
                    && total.is_multiple_of(32)
                {
                    banned.insert((rp.slot, total / 32));
                }
            }
            continue;
        };
        if waterfall.contains(&load) {
            if let Some(a) = scalar.get(&load)
                && let Some(rp) = native.layout.get(a.param)
                && rp.root == RootType::Table
                && let Some(total) = a.offset.checked_add(4 * u32::from(first))
                && total.is_multiple_of(32)
            {
                banned.insert((rp.slot, total / 32));
            }
            continue;
        }
        let Some(a) = scalar.get(&load) else {
            continue;
        };
        let Some(rp) = native.layout.get(a.param) else {
            continue;
        };
        if rp.root != RootType::Table || a.dynamic.is_some() {
            continue;
        }
        let Some(total) = a.offset.checked_add(4 * u32::from(first)) else {
            continue;
        };
        if !total.is_multiple_of(32) {
            continue;
        }
        let dword = total / 4;
        let place = (rp.slot, total / 32);
        let Some((kind, end)) = classify_use(native, p, d.site, rp.user_data, dword) else {
            banned.insert(place);
            continue;
        };
        let end = end.filter(|&e| e <= DEFAULT_RAW_SRV_BYTES);
        let entry = uses.entry(place).or_insert(PlaceUses {
            kind: Some(kind),
            weight: 0,
            end: Some(0),
        });
        entry.kind = entry.kind.filter(|&k| k == kind);
        entry.weight = entry.weight.saturating_add(block_weight);
        entry.end = entry.end.zip(end).map(|(x, y)| x.max(y));
    }

    let stage = native.stage;
    let mut out = Vec::new();
    for (place, u) in uses.into_iter().filter(|(place, _)| !banned.contains(place)) {
        let Some(kind) = u.kind else {
            continue;
        };
        let (abi_kind, worth) = match (kind, u.end) {
            (TableUse::Constants, _) => (Kind::Cbv, 4u64),
            (
                TableUse::Read {
                    shape: 11,
                    props1: 0,
                },
                Some(end),
            ) => (
                Kind::ConstRaw {
                    max_bytes: end.max(16),
                },
                3,
            ),
            (
                TableUse::Read {
                    shape: 11,
                    props1: 0,
                },
                None,
            ) => (Kind::Raw, 2),
            (TableUse::Read { shape, props1 }, _) => (Kind::View { shape, props1 }, 1),
            (TableUse::Unordered { shape, props1 }, _) => {
                if !allow_uavs {
                    continue;
                }
                (Kind::Uav { shape, props1 }, if shape == 11 { 2 } else { 1 })
            }
        };
        let weight = u
            .weight
            .saturating_mul(worth.saturating_mul(abi::stage_weight(stage, abi_kind)));
        out.push(Candidate {
            place,
            kind: abi_kind,
            weight,
        });
    }

    if let (Some((&first, _)), Some((&last, _))) =
        (samplers.first_key_value(), samplers.last_key_value())
        && last - first < 64
    {
        let kind = Kind::Samplers {
            count: (last - first + 1) as u8,
        };
        let weight = samplers
            .values()
            .fold(0u64, |acc, &w| acc.saturating_add(w))
            .saturating_mul(abi::stage_weight(stage, kind));
        out.push(Candidate {
            place: (SAMPLER_HEAP, first),
            kind,
            weight,
        });
    }
    out
}

/// Exported production binding contract bridging `larp-shader`'s [`TableRegisters`]
/// into `larp-gpu`'s `FN2-GFX.3` Step B direct root-signature & descriptor binder.
///
/// Built in `emit::emit` only when `LARP_DIRECT_SM66_BINDLESS=1` or
/// `LARP_USER_DATA_DENSE=1` (zero allocation on default runs).
/// Note: promoted root CBVs/SRVs use `SLOT_DIRECT_BASE` (`128`, i.e. `b128..` / `t128..`
/// in `ROOT_CBV_SPACE`), which `pipeline/host.rs` maps to root parameter slots `8..14`
/// (PS dense) or `15..` (CS).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectBindingManifest {
    pub stage: HwStage,
    /// Promoted root CBVs: `((table_param, entry), root_cbv_slot)`.
    pub cbvs: Vec<((u8, u32), u8)>,
    /// Promoted root SRVs: `((table_param, entry), root_srv_slot, max_bytes)`.
    pub root_srvs: Vec<((u8, u32), u8, u32)>,
    /// Raw table SRVs, individual table views, and bundled views:
    /// `((table_param, entry), reg, shape, props1)`.
    pub views: Vec<((u8, u32), u8, u32, u32)>,
    /// First register of views sharing the 1-DWORD SRV bundle (`Some(0)` when `bundle_raw`).
    pub shared_from: Option<u8>,
    /// True when `raw_tables` and `bundled` share one contiguous 1-DWORD SRV table.
    pub bundle_raw: bool,
    /// Table UAV views: `((table_param, entry), reg, shape_with_uav_bit, props1)`.
    pub unordered: Vec<((u8, u32), u8, u32, u32)>,
    /// Number of raw table SRVs occupying lower raw shift slots before raw UAVs.
    pub unordered_shift_base: u8,
    /// Contiguous sampler heap runs: `(base_register, first_heap_sampler, count)`.
    pub sampler_runs: Vec<(u8, u32, u8)>,
    /// Precomputed two-bit `USER_RAW_SHIFTS` index per raw view `((table_param, entry), index)`.
    pub raw_shifts: Vec<((u8, u32), u8)>,
    /// Total root-signature DWORDs consumed by the source [`abi::Plan`].
    pub dwords: u32,
}

impl DirectBindingManifest {
    /// Materializes a sorted, self-contained manifest from [`TableRegisters`].
    pub(crate) fn from_registers(stage: HwStage, regs: &TableRegisters) -> Self {
        let mut cbvs: Vec<((u8, u32), u8)> = regs.cbvs.iter().map(|(&p, &s)| (p, s)).collect();
        cbvs.sort_unstable_by_key(|&(p, s)| (s, p));

        let mut root_srvs: Vec<((u8, u32), u8, u32)> = regs
            .root_srvs
            .iter()
            .map(|(&p, &(s, max_bytes))| (p, s, max_bytes))
            .collect();
        root_srvs.sort_unstable_by_key(|&(p, s, _)| (s, p));

        let mut views: Vec<((u8, u32), u8, u32, u32)> = regs
            .views
            .iter()
            .map(|(&p, &(reg, (shape, props1)))| (p, reg, shape, props1))
            .collect();
        views.sort_unstable_by_key(|&(p, reg, _, _)| (reg, p));

        let mut unordered: Vec<((u8, u32), u8, u32, u32)> = regs
            .unordered
            .iter()
            .map(|(&p, &(reg, (shape, props1)))| (p, reg, shape, props1))
            .collect();
        unordered.sort_unstable_by_key(|&(p, reg, _, _)| (reg, p));

        let mut raw_shifts = Vec::new();
        for &(p, _, _) in &root_srvs {
            if let Some(idx) = regs.raw_shift_index(p) {
                raw_shifts.push((p, idx));
            }
        }
        for &(p, _, shape, _) in &views {
            if shape == 11
                && let Some(idx) = regs.raw_shift_index(p)
            {
                raw_shifts.push((p, idx));
            }
        }
        for &(p, _, shape, _) in &unordered {
            if shape == 0x100b
                && let Some(idx) = regs.raw_shift_index(p)
            {
                raw_shifts.push((p, idx));
            }
        }
        raw_shifts.sort_unstable_by_key(|&(p, _)| p);

        Self {
            stage,
            cbvs,
            root_srvs,
            views,
            shared_from: regs.shared_from,
            bundle_raw: regs.bundle_raw,
            unordered,
            unordered_shift_base: regs.unordered_shift_base,
            sampler_runs: regs.sampler_runs.clone(),
            raw_shifts,
            dwords: regs.dwords,
        }
    }

    /// Two-bit index inside `USER_RAW_SHIFTS` for raw view `(table_param, entry)`, if any.
    pub fn raw_shift_index(&self, table_param: u8, entry: u32) -> Option<u8> {
        let key = (table_param, entry);
        self.raw_shifts
            .binary_search_by_key(&key, |&(p, _)| p)
            .ok()
            .map(|i| self.raw_shifts[i].1)
    }

    /// True when no bindings were promoted or tabulated for this stage.
    pub fn is_empty(&self) -> bool {
        self.cbvs.is_empty()
            && self.root_srvs.is_empty()
            && self.views.is_empty()
            && self.unordered.is_empty()
            && self.sampler_runs.is_empty()
    }

    /// True when this manifest carries at least one promoted or tabulated binding.
    pub fn has_direct_bindings(&self) -> bool {
        !self.is_empty()
    }

    /// Number of promoted root descriptor slots (`cbvs` + `root_srvs`, starting at `SLOT_DIRECT_BASE`).
    pub fn direct_slot_count(&self) -> usize {
        self.cbvs.len() + self.root_srvs.len()
    }

    /// Counts of every binding class and the source plan's root-signature DWORD footprint.
    pub fn summary_counts(&self) -> DirectBindingSummary {
        DirectBindingSummary {
            cbvs: self.cbvs.len(),
            root_srvs: self.root_srvs.len(),
            views: self.views.len(),
            unordered: self.unordered.len(),
            sampler_runs: self.sampler_runs.len(),
            raw_shifts: self.raw_shifts.len(),
            dwords: self.dwords,
        }
    }

    /// True when all slots, counts, shift indices, and the DWORD footprint fit the stage's
    /// 64-DWORD root-signature contract (including `LARP_USER_DATA_DENSE=1` + SM 6.6).
    pub fn is_complete_for_stage(&self) -> bool {
        if !abi::stage_within_root_sig_budget(self.stage, true, self.dwords) {
            return false;
        }
        if self.cbvs.len() > abi::MOST_CBVS || self.unordered.len() > abi::MOST_UAVS {
            return false;
        }
        let max_slot = SLOT_DIRECT_BASE.saturating_add(MAX_DIRECT_SLOTS);
        if self
            .cbvs
            .iter()
            .any(|&(_, slot)| slot < SLOT_DIRECT_BASE || slot >= max_slot)
            || self
                .root_srvs
                .iter()
                .any(|&(_, slot, _)| slot < SLOT_DIRECT_BASE || slot >= max_slot)
        {
            return false;
        }
        if self.bundle_raw && self.shared_from != Some(0) {
            return false;
        }
        if self.raw_shifts.len() > abi::RAW_VIEWS
            || self.raw_shifts.iter().any(|&(_, idx)| usize::from(idx) >= abi::RAW_VIEWS)
        {
            return false;
        }
        let mut raw_expected = self.root_srvs.len();
        raw_expected += self.views.iter().filter(|&&(_, _, shape, _)| shape == 11).count();
        raw_expected += self
            .unordered
            .iter()
            .filter(|&&(_, _, shape, _)| shape == 0x100b)
            .count();
        raw_expected <= abi::RAW_VIEWS && self.raw_shifts.len() == raw_expected
    }
}

/// Read-only per-class counts returned by [`DirectBindingManifest::summary_counts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectBindingSummary {
    pub cbvs: usize,
    pub root_srvs: usize,
    pub views: usize,
    pub unordered: usize,
    pub sampler_runs: usize,
    pub raw_shifts: usize,
    pub dwords: u32,
}

/// Stage 0 counters for materialized [`DirectBindingManifest`] records (`FN2-SHD.4`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DirectBindingStats {
    pub direct_manifests: u64,
    pub direct_cbv_slots: u64,
    pub direct_root_srv_slots: u64,
    pub direct_bundled_views: u64,
    pub direct_sampler_runs: u64,
}

static DIRECT_MANIFESTS: AtomicU64 = AtomicU64::new(0);
static DIRECT_CBV_SLOTS: AtomicU64 = AtomicU64::new(0);
static DIRECT_ROOT_SRV_SLOTS: AtomicU64 = AtomicU64::new(0);
static DIRECT_BUNDLED_VIEWS: AtomicU64 = AtomicU64::new(0);
static DIRECT_SAMPLER_RUNS: AtomicU64 = AtomicU64::new(0);

/// Records Stage 0 telemetry counters for a materialized [`DirectBindingManifest`].
pub(crate) fn record_direct_manifest(manifest: &DirectBindingManifest, bundled_views: usize) {
    DIRECT_MANIFESTS.fetch_add(1, Ordering::Relaxed);
    DIRECT_CBV_SLOTS.fetch_add(manifest.cbvs.len() as u64, Ordering::Relaxed);
    DIRECT_ROOT_SRV_SLOTS.fetch_add(manifest.root_srvs.len() as u64, Ordering::Relaxed);
    DIRECT_BUNDLED_VIEWS.fetch_add(bundled_views as u64, Ordering::Relaxed);
    DIRECT_SAMPLER_RUNS.fetch_add(manifest.sampler_runs.len() as u64, Ordering::Relaxed);
}

/// Snapshot of Stage 0 direct-binding manifest counters (`FN2-SHD.4`).
pub fn direct_binding_stats() -> DirectBindingStats {
    DirectBindingStats {
        direct_manifests: DIRECT_MANIFESTS.load(Ordering::Relaxed),
        direct_cbv_slots: DIRECT_CBV_SLOTS.load(Ordering::Relaxed),
        direct_root_srv_slots: DIRECT_ROOT_SRV_SLOTS.load(Ordering::Relaxed),
        direct_bundled_views: DIRECT_BUNDLED_VIEWS.load(Ordering::Relaxed),
        direct_sampler_runs: DIRECT_SAMPLER_RUNS.load(Ordering::Relaxed),
    }
}

/// Runs candidate collection, [`abi::plan_for_stage`], and [`TableRegisters`]
/// materialization for a translated shader stage.
/// Populates full register maps only when `dense` or `LARP_DIRECT_SM66_BINDLESS` is on.
pub(crate) fn plan_stage_tables(
    native: &NativeProgram,
    p: &Program,
    res: &Resources,
    dense: bool,
    populate_regs: bool,
) -> (Plan, TableRegisters) {
    let candidates = collect_table_candidates(native, p, res);
    let title_descs = native
        .layout
        .iter()
        .filter(|e| e.root == RootType::Descriptor)
        .count();
    let uavs = if abi::promote_table_uavs() && matches!(native.stage, HwStage::Cs | HwStage::Ps) {
        abi::MOST_UAVS.saturating_sub(title_descs)
    } else {
        0
    };
    let plan = abi::plan_for_stage(
        native.stage,
        &candidates,
        dense,
        abi::bundle_mode(),
        abi::RAW_VIEWS,
        true,
        uavs,
    );
    let regs = if populate_regs {
        TableRegisters::from_plan(&plan)
    } else {
        TableRegisters::from_plan_dwords_only(&plan)
    };
    (plan, regs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::abi::{
        Bundle, GLOBAL_GFX_FREE_DWORDS, GLOBAL_GFX_FREE_WITH_DENSE_DWORDS,
    };
    use crate::emit::target_ir::TargetEmitter;
    use crate::gfx10::{Cache, Encoding, Instruction, Operand, Words};
    use crate::ir::{Block, Exit, Inst};
    use crate::native::{ComputeIo, RootParam, StageIo, UsedResource};
    use crate::resource::Descriptor;

    #[derive(Default)]
    struct MockSpirvEmitter {
        next: u32,
        ops: Vec<String>,
    }

    impl TargetEmitter for MockSpirvEmitter {
        type Handle = u32;
        type Error = &'static str;

        fn emit_direct_heap_handle(
            &mut self,
            access: &DirectHeapAccess,
        ) -> Result<Self::Handle, Self::Error> {
            let h = self.next;
            self.next += 1;
            self.ops.push(format!(
                "heap:{:?}:idx={}:props=({:#x},{:#x})",
                access.class, access.index.0, access.props.0, access.props.1
            ));
            Ok(h)
        }

        fn emit_promoted_cbv_load(
            &mut self,
            cbv: &PromotedRootCbv,
        ) -> Result<Self::Handle, Self::Error> {
            let h = self.next;
            self.next += 1;
            self.ops.push(format!("cbv:b{}", cbv.slot));
            Ok(h)
        }

        fn emit_wave_scan(
            &mut self,
            _op: crate::emit::target_ir::WaveScanOp,
            _src: MidIrVal,
            _inclusive: bool,
        ) -> Result<Self::Handle, Self::Error> {
            Err("unused")
        }

        fn emit_wave_reduce(
            &mut self,
            _op: crate::emit::target_ir::WaveScanOp,
            _src: MidIrVal,
        ) -> Result<Self::Handle, Self::Error> {
            Err("unused")
        }

        fn emit_step_bias(
            &mut self,
            _value: MidIrVal,
            _bias_bits: u32,
        ) -> Result<Self::Handle, Self::Error> {
            Err("unused")
        }
    }

    fn smem_inst(offset: i32) -> Inst {
        Inst {
            machine: Instruction {
                offset: 0,
                encoding: Encoding::Smem,
                opcode: 0x00a, // s_buffer_load_dwordx4
                words: Words::empty(),
            },
            fields: Fields::Smem {
                base: Operand::Scalar { code: 0, dwords: 4 },
                offset,
                soffset: Operand::Scalar {
                    code: crate::gfx10::NULL,
                    dwords: 1,
                },
                data: None,
                cache: Cache::default(),
            },
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }

    fn img_sample_inst() -> Inst {
        Inst {
            machine: Instruction {
                offset: 0,
                encoding: Encoding::Mimg,
                opcode: 0x020, // image_sample
                words: Words::empty(),
            },
            fields: Fields::Image {
                data: Operand::Vector { reg: 0, dwords: 4 },
                addr: Vec::new(),
                rsrc: Operand::Scalar { code: 0, dwords: 8 },
                sampler: None,
                dim: 1,
                d16: false,
                tfe: false,
                lwe: false,
                dmask: 0xF,
                a16: false,
                unorm: false,
                r128: false,
                cache: Cache::default(),
            },
            reads: Vec::new(),
            writes: Vec::new(),
        }
    }

    fn make_native(stage: HwStage) -> NativeProgram {
        NativeProgram {
            stage,
            wave64: false,
            vgprs: 16,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::SamplerHeap,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Cbv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 24,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [32, 1, 1],
            }),
            code: Vec::new(),
        }
    }

    #[test]
    fn collect_table_candidates_scores_loop_boost_and_excludes_waterfall() {
        let native = make_native(HwStage::Ps);
        // Block 0: entry -> Block 1 (loop header) -> Block 1 back-edge / Block 2 exit.
        let p = Program {
            wave64: false,
            vgprs: 16,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: vec![],
                    phis: vec![],
                    insts: vec![smem_inst(0), smem_inst(16), img_sample_inst()],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 4,
                    preds: vec![0, 1],
                    phis: vec![],
                    insts: vec![smem_inst(0)],
                    exit: Exit::Branch {
                        taken: 1,
                        not_taken: 2,
                    },
                },
                Block {
                    offset: 8,
                    preds: vec![1],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::End,
                },
            ],
            inputs: vec![],
        };
        let mut res = Resources::default();
        // CBV entry 0 used in entry (1x) and loop (8x) -> 9 * 4 * 4 = 144.
        res.scalar.push(((0, 0), Address { param: 0, offset: 0, dynamic: None }));
        res.descriptors.push(Descriptor {
            site: (0, 0),
            role: Role::Resource,
            source: Source::Loaded { load: (0, 0), first: 0 },
        });
        res.scalar.push(((1, 0), Address { param: 0, offset: 0, dynamic: None }));
        res.descriptors.push(Descriptor {
            site: (1, 0),
            role: Role::Resource,
            source: Source::Loaded { load: (1, 0), first: 0 },
        });
        // ConstRaw entry 1 used once in entry -> 1 * 3 * 4 = 12.
        res.scalar.push(((0, 1), Address { param: 0, offset: 32, dynamic: None }));
        res.descriptors.push(Descriptor {
            site: (0, 1),
            role: Role::Resource,
            source: Source::Loaded { load: (0, 1), first: 0 },
        });
        // Texture View entry 2 used once in entry -> 1 * 1 * 6 = 6 (Ps shape 2 boost).
        res.scalar.push(((0, 2), Address { param: 0, offset: 64, dynamic: None }));
        res.descriptors.push(Descriptor {
            site: (0, 2),
            role: Role::Resource,
            source: Source::Loaded { load: (0, 2), first: 0 },
        });
        // Waterfall entry 3 must be excluded.
        res.scalar.push(((0, 3), Address { param: 0, offset: 96, dynamic: None }));
        res.descriptors.push(Descriptor {
            site: (0, 3),
            role: Role::Resource,
            source: Source::Loaded { load: (0, 3), first: 0 },
        });
        res.waterfall.loads.push((0, 3));
        // Static heap sampler #5.
        res.scalar.push(((0, 4), Address { param: 1, offset: 5 * 16, dynamic: None }));
        res.descriptors.push(Descriptor {
            site: (0, 4),
            role: Role::Sampler,
            source: Source::Loaded { load: (0, 4), first: 0 },
        });

        let cands = collect_table_candidates(&native, &p, &res);
        let cbv = cands.iter().find(|c| c.place == (0, 0)).expect("cbv");
        assert_eq!(cbv.kind, Kind::Cbv);
        assert_eq!(cbv.weight, (1 + abi::LOOP_BOOST) * 4 * 4);
        let raw = cands.iter().find(|c| c.place == (0, 1)).expect("raw");
        assert_eq!(raw.kind, Kind::ConstRaw { max_bytes: 32 });
        assert_eq!(raw.weight, 12);
        let view = cands.iter().find(|c| c.place == (0, 2)).expect("view");
        assert_eq!(view.kind, Kind::View { shape: 2, props1: 0x409 });
        assert_eq!(view.weight, 6);
        assert!(cands.iter().all(|c| c.place != (0, 3)), "waterfall entry banned");
        let samp = cands
            .iter()
            .find(|c| c.place == (SAMPLER_HEAP, 5))
            .expect("sampler");
        assert_eq!(samp.kind, Kind::Samplers { count: 1 });
    }

    #[test]
    fn allow_bundle_raw_and_dword_budgets_match_stage_rules() {
        let mut cands = Vec::new();
        for n in 0..6u32 {
            cands.push(Candidate {
                place: (0, n),
                kind: Kind::Raw,
                weight: 20,
            });
        }
        for n in 0..4u32 {
            cands.push(Candidate {
                place: (1, n),
                kind: Kind::View {
                    shape: 2,
                    props1: 0x409,
                },
                weight: 15,
            });
        }
        for n in 0..4u32 {
            cands.push(Candidate {
                place: (2, n),
                kind: Kind::Cbv,
                weight: 18,
            });
        }

        let ps_base = abi::plan_for_stage(
            HwStage::Ps,
            &cands,
            false,
            Bundle::Overflow,
            abi::RAW_VIEWS,
            true,
            0,
        );
        assert!(ps_base.dwords() <= GLOBAL_GFX_FREE_DWORDS);

        let ps_dense = abi::plan_for_stage(
            HwStage::Ps,
            &cands,
            true,
            Bundle::Overflow,
            abi::RAW_VIEWS,
            true,
            0,
        );
        assert!(ps_dense.dwords() <= GLOBAL_GFX_FREE_WITH_DENSE_DWORDS);
        assert!(ps_dense.bundle_raw, "Ps must allow raw bundling");

        let cs = abi::plan_for_stage(
            HwStage::Cs,
            &cands,
            true,
            Bundle::Overflow,
            abi::RAW_VIEWS,
            true,
            0,
        );
        assert!(cs.dwords() <= 12);
        assert!(cs.bundle_raw, "Cs must allow raw bundling");

        for gfx_geom in [HwStage::Ms, HwStage::Vs] {
            let p = abi::plan_for_stage(
                gfx_geom,
                &cands,
                true,
                Bundle::Overflow,
                abi::RAW_VIEWS,
                true,
                0,
            );
            assert!(p.dwords() <= GLOBAL_GFX_FREE_WITH_DENSE_DWORDS);
            assert!(!p.bundle_raw, "{gfx_geom:?} must not enable bundle_raw");
        }
    }

    #[test]
    fn table_registers_and_emitters_bridge_plan_to_mock_and_dxil() {
        let plan = Plan {
            cbvs: vec![(0, 0), (0, 1)],
            root_srvs: vec![((1, 0), 128)],
            raw_tables: vec![(1, 1)],
            views: vec![((2, 0), 2, 0x409)],
            bundled: vec![((2, 1), 2, 0x409), ((2, 2), 4, 0x409)],
            bundle_raw: false,
            uavs: vec![((3, 0), 11, 0)],
            samplers: vec![((SAMPLER_HEAP, 4), 3)],
        };
        assert_eq!(plan.dwords(), 2 * 3 + 1 + 1 + 1 + 1 + 1);
        let regs = TableRegisters::from_plan(&plan);
        assert_eq!(regs.cbvs[&(0, 0)], SLOT_DIRECT_BASE);
        assert_eq!(regs.cbvs[&(0, 1)], SLOT_DIRECT_BASE + 1);
        assert_eq!(regs.root_srvs[&(1, 0)], (SLOT_DIRECT_BASE + 2, 128));
        assert_eq!(regs.shared_from, Some(2));
        assert_eq!(regs.raw_shift_index((1, 0)), Some(2));
        assert_eq!(regs.raw_shift_index((1, 1)), Some(15));
        assert_eq!(regs.raw_shift_index((3, 0)), Some(14));

        // 1. MockSpirvEmitter path (zero DXIL dependencies):
        //    2 CBVs + 1 root SRV + 1 raw table + 1 view + 2 bundled + 1 UAV + 1 sampler run = 9 ops.
        let mut mock = MockSpirvEmitter::default();
        let (mock_handles, indices) =
            emit_planned_bindings(HwStage::Ps, &regs, &mut mock).expect("mock emit");
        assert_eq!(mock_handles.len(), 9);
        assert_eq!(indices, vec![SLOT_DIRECT_BASE as u32 + 2, 0, 1, 2, 3, 0, 4]);
        assert_eq!(mock.ops[0], "cbv:b128");
        assert_eq!(mock.ops[1], "cbv:b129");
        assert_eq!(mock.ops[2], "heap:Srv:idx=0:props=(0xb,0x0)");
        assert!(mock.ops[7].starts_with("heap:Uav:idx=5:"));
        assert!(mock.ops[8].starts_with("heap:Sampler:idx=6:"));

        // 2. DxilDirectEmitter path against a real `Shader`.
        let mut shader = Shader::new(true);
        let entry = shader.entry;
        let before = crate::emit::lower::sm66_direct_heap_ops();
        let handles =
            emit_planned_bindings_to_dxil(HwStage::Ps, &regs, &mut shader, entry)
                .expect("dxil emit");
        assert_eq!(handles.len(), 9);
        assert!(crate::emit::lower::sm66_direct_heap_ops() >= before + 9);
        let ir = shader.m.print_ir();
        assert!(ir.contains("Int(217)"), "expected root CBV binding (217):\n{ir}");
        assert!(ir.contains("Int(218)"), "expected SM 6.6 heap handle (218):\n{ir}");
    }

    #[test]
    fn direct_binding_manifest_exports_slots_shifts_and_stats() {
        let plan = Plan {
            cbvs: vec![(0, 0), (0, 1)],
            root_srvs: vec![((1, 0), 128)],
            raw_tables: vec![(1, 1)],
            views: vec![((2, 0), 2, 0x409)],
            bundled: vec![((2, 1), 2, 0x409), ((2, 2), 4, 0x409)],
            bundle_raw: false,
            uavs: vec![((3, 0), 11, 0)],
            samplers: vec![((SAMPLER_HEAP, 4), 3)],
        };
        let dwords_only = TableRegisters::from_plan_dwords_only(&plan);
        assert_eq!(dwords_only.dwords, plan.dwords());
        assert!(dwords_only.cbvs.is_empty());
        assert!(dwords_only.root_srvs.is_empty());
        assert!(dwords_only.views.is_empty());
        assert!(dwords_only.unordered.is_empty());
        assert!(dwords_only.sampler_runs.is_empty());

        let regs = TableRegisters::from_plan(&plan);
        let manifest = DirectBindingManifest::from_registers(HwStage::Ps, &regs);
        assert!(!manifest.is_empty());
        assert_eq!(manifest.stage, HwStage::Ps);
        assert_eq!(manifest.cbvs, vec![((0, 0), SLOT_DIRECT_BASE), ((0, 1), SLOT_DIRECT_BASE + 1)]);
        assert_eq!(manifest.root_srvs, vec![((1, 0), SLOT_DIRECT_BASE + 2, 128)]);
        assert_eq!(manifest.shared_from, Some(2));
        assert!(!manifest.bundle_raw);
        assert_eq!(manifest.views.len(), 4);
        assert_eq!(manifest.unordered, vec![((3, 0), 0, 0x100b, 0)]);
        assert_eq!(manifest.unordered_shift_base, 1);
        assert_eq!(manifest.sampler_runs, vec![(0, 4, 3)]);
        assert_eq!(manifest.raw_shift_index(1, 0), Some(2));
        assert_eq!(manifest.raw_shift_index(1, 1), Some(15));
        assert_eq!(manifest.raw_shift_index(3, 0), Some(14));
        assert_eq!(manifest.raw_shift_index(2, 0), None);
        assert_eq!(manifest.dwords, plan.dwords());

        let before = direct_binding_stats();
        record_direct_manifest(&manifest, plan.bundled.len());
        let after = direct_binding_stats();
        assert_eq!(after.direct_manifests, before.direct_manifests + 1);
        assert_eq!(after.direct_cbv_slots, before.direct_cbv_slots + 2);
        assert_eq!(after.direct_root_srv_slots, before.direct_root_srv_slots + 1);
        assert_eq!(after.direct_bundled_views, before.direct_bundled_views + 2);
        assert_eq!(after.direct_sampler_runs, before.direct_sampler_runs + 1);

        assert!(manifest.has_direct_bindings());
        assert_eq!(manifest.direct_slot_count(), 3);
        assert!(manifest.is_complete_for_stage());
        assert_eq!(
            manifest.summary_counts(),
            DirectBindingSummary {
                cbvs: 2,
                root_srvs: 1,
                views: 4,
                unordered: 1,
                sampler_runs: 1,
                raw_shifts: 3,
                dwords: plan.dwords(),
            }
        );

        let empty = DirectBindingManifest::from_registers(
            HwStage::Vs,
            &TableRegisters::from_plan_dwords_only(&Plan::default()),
        );
        assert!(!empty.has_direct_bindings());
        assert_eq!(empty.direct_slot_count(), 0);
        assert!(empty.is_complete_for_stage());

        // Exceeding DENSE+SM66 DWORD budget fails completeness.
        let mut over_budget = manifest.clone();
        over_budget.dwords = abi::GLOBAL_GFX_FREE_WITH_DENSE_DWORDS + 1;
        assert!(!over_budget.is_complete_for_stage());

        // Out-of-range direct slot fails completeness.
        let mut bad_slot = manifest.clone();
        bad_slot.cbvs[0].1 = SLOT_DIRECT_BASE + MAX_DIRECT_SLOTS;
        assert!(!bad_slot.is_complete_for_stage());

        // Missing raw shift entry fails completeness.
        let mut missing_shift = manifest.clone();
        missing_shift.raw_shifts.pop();
        assert!(!missing_shift.is_complete_for_stage());

        // `bundle_raw=true` requires `shared_from == Some(0)`.
        let mut bad_bundle = manifest.clone();
        bad_bundle.bundle_raw = true;
        bad_bundle.shared_from = Some(1);
        assert!(!bad_bundle.is_complete_for_stage());

        // DENSE + SM66 contract across all stage families (`<= 64` DWORDs).
        for stage in [HwStage::Vs, HwStage::Ms, HwStage::Ps] {
            let max_plan = abi::stage_free_dwords(stage, true);
            assert!(abi::stage_within_root_sig_budget(stage, true, max_plan));
            assert!(!abi::stage_within_root_sig_budget(stage, true, max_plan + 1));
            assert_eq!(abi::total_root_sig_dwords(stage, true, max_plan), 64);
        }
        assert!(abi::stage_within_root_sig_budget(HwStage::Cs, true, 12));
        assert_eq!(abi::total_root_sig_dwords(HwStage::Cs, true, 12), 63);
        assert!(!abi::stage_within_root_sig_budget(HwStage::Cs, true, 13));
    }
}
