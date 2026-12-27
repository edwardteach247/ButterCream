//! Universal transient resource alias interval colorer (`FN2-MEM.5`) and
//! fail-closed full-overwrite clear elision, backed by flat `Vec` + [`FlatIdMap`]
//! arenas (`0` `BTreeMap` allocations).

use crate::arena::{FlatIdMap, ResourceArena};
use crate::types::{
    AliasPlacement, AliasingBarrierOp, AsyncComputeWindow, BarrierOp, ExclusionReason, PassNode,
    ResourceId, ResourceKind, ScheduledPass, SubresourceRange,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AliasPlanStats {
    pub placements: Vec<AliasPlacement>,
    pub heap_sizes: Vec<u64>,
    pub unaliased_bytes: u64,
    pub packed_bytes: u64,
    pub vram_saved_bytes: u64,
    pub aliasing_barriers_emitted: usize,
    pub clears_total: usize,
    pub clears_elided: usize,
}

#[inline]
fn align_up(value: u64, align: u64) -> u64 {
    let a = align.max(1);
    value.next_multiple_of(a)
}

#[inline]
fn heap_bucket(kind: ResourceKind, unified_tier2: bool) -> u32 {
    if unified_tier2 {
        0
    } else {
        match kind {
            ResourceKind::TextureRtDs => 0,
            ResourceKind::TextureNonRtDs => 1,
            ResourceKind::Buffer => 2,
        }
    }
}

type BucketItem = (ResourceId, u64, u64, usize, usize, usize, usize, bool, ExclusionReason);

/// Computes `[first_slot, last_slot]` lifetimes for every transient resource, widens
/// lifetimes across concurrent async-compute windows so concurrently executing passes
/// NEVER alias memory, packs intervals largest-first via greedy interval coloring,
/// emits exact aliasing barriers, and computes fail-closed full-overwrite clear elision.
pub(crate) fn pack_transient_aliases(
    resources: &ResourceArena,
    passes: &[PassNode],
    order: &[usize],
    async_windows: &[AsyncComputeWindow],
    scheduled: &mut [ScheduledPass],
    dlss_rr_active: bool,
    unified_tier2_heap: bool,
) -> AliasPlanStats {
    let mut stats = AliasPlanStats::default();
    let mut lifetimes: FlatIdMap<(usize, usize)> = FlatIdMap::with_capacity(resources.len());
    let mut first_write_slot: FlatIdMap<usize> = FlatIdMap::with_capacity(resources.len());

    for (slot, &pass_idx) in order.iter().enumerate() {
        let p = &passes[pass_idx];
        for r in &p.reads {
            if let Some(desc) = resources.get(&r.resource)
                && desc.is_transient
            {
                if let Some((f, l)) = lifetimes.get_mut(r.resource.0) {
                    *f = (*f).min(slot);
                    *l = (*l).max(slot);
                } else {
                    lifetimes.insert(r.resource.0, (slot, slot));
                }
            }
        }
        for w in &p.writes {
            if let Some(desc) = resources.get(&w.resource)
                && desc.is_transient
            {
                if let Some((f, l)) = lifetimes.get_mut(w.resource.0) {
                    *f = (*f).min(slot);
                    *l = (*l).max(slot);
                } else {
                    lifetimes.insert(w.resource.0, (slot, slot));
                }
                if !first_write_slot.contains(w.resource.0) {
                    first_write_slot.insert(w.resource.0, slot);
                }
            }
        }
    }

    // Widen lifetimes across any active async-compute concurrent window so a resource
    // live on `COMPUTE` and a resource live on overlapped `GRAPHICS` never share offsets.
    let mut by_bucket: [Vec<BucketItem>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for (raw_id, &(first_slot, last_slot)) in lifetimes.iter() {
        let res_id = ResourceId(raw_id);
        let Some(desc) = resources.get(&res_id) else {
            continue;
        };
        let (mut eff_first, mut eff_last) = (first_slot, last_slot);
        for w in async_windows {
            let span_start = w.overlap_start.min(w.first_slot);
            let span_end = w.overlap_end.max(w.last_slot);
            if first_slot <= span_end && span_start <= last_slot {
                eff_first = eff_first.min(span_start);
                eff_last = eff_last.max(span_end);
            }
        }
        let eligible = desc.alias_eligible(dlss_rr_active);
        let excluded_reason = if eligible {
            ExclusionReason::None
        } else if desc.exclusion != ExclusionReason::None {
            desc.exclusion
        } else if dlss_rr_active
            && desc.kind != ResourceKind::Buffer
            && crate::types::dxgi_fmt::is_dlss_rr_gbuffer_rgba8(desc.dxgi_format)
        {
            ExclusionReason::DlssRrGbuffer
        } else {
            ExclusionReason::UserPinned
        };
        let aligned_size = align_up(desc.byte_size, larp_vram::TRANSIENT_PAGE_BYTES);
        stats.unaliased_bytes = stats.unaliased_bytes.saturating_add(aligned_size);
        let bucket = heap_bucket(desc.kind, unified_tier2_heap) as usize;
        by_bucket[bucket].push((
            res_id,
            aligned_size,
            desc.alignment.max(larp_vram::TRANSIENT_PAGE_BYTES),
            first_slot,
            last_slot,
            eff_first,
            eff_last,
            eligible,
            excluded_reason,
        ));
    }

    let packer = larp_vram::TransientAliasPacker::new(larp_vram::TRANSIENT_PAGE_BYTES);
    let mut heap_tops = [0u64; 3];
    let mut bucket_used = [false; 3];

    for bucket in 0..3usize {
        if by_bucket[bucket].is_empty() {
            continue;
        }
        bucket_used[bucket] = true;
        let bucket_items = std::mem::take(&mut by_bucket[bucket]);
        let intervals: Vec<larp_vram::TransientInterval> = bucket_items
            .iter()
            .filter_map(|&(res_id, size, align, _first, _last, eff_first, eff_last, eligible, _)| {
                let desc = resources.get(&res_id)?;
                Some(larp_vram::TransientInterval {
                    id: u64::from(res_id.0),
                    size,
                    alignment: align,
                    first_pass: eff_first,
                    last_pass: eff_last,
                    can_alias: eligible,
                    is_buffer: desc.kind == ResourceKind::Buffer,
                    dxgi_format: desc.dxgi_format,
                })
            })
            .collect();
        let plan = packer.pack(&intervals, dlss_rr_active);
        heap_tops[bucket] = plan.packed_bytes;
        for (idx, (res_id, size, align, first, last, eff_first, eff_last, _eligible, excluded_reason)) in
            bucket_items.into_iter().enumerate()
        {
            stats.placements.push(AliasPlacement {
                resource: res_id,
                heap_index: bucket as u32,
                offset: plan.offsets[idx],
                size,
                alignment: align,
                first_slot: first,
                last_slot: last,
                effective_first_slot: eff_first,
                effective_last_slot: eff_last,
                excluded_reason,
            });
        }
    }

    // Compute packed heap totals.
    if let Some(max_bucket) = (0..3usize).rev().find(|&b| bucket_used[b]) {
        stats.heap_sizes = vec![0; max_bucket + 1];
        for b in 0..=max_bucket {
            if bucket_used[b] {
                stats.heap_sizes[b] = heap_tops[b];
                stats.packed_bytes = stats.packed_bytes.saturating_add(heap_tops[b]);
            }
        }
    }
    stats.vram_saved_bytes = stats.unaliased_bytes.saturating_sub(stats.packed_bytes);

    // Emit aliasing barriers whenever an earlier transient resource occupied an overlapping
    // `[offset, offset+size)` range on the same heap before this resource's `first_slot`.
    let mut by_activation: Vec<&AliasPlacement> = stats.placements.iter().collect();
    by_activation.sort_by_key(|p| (p.first_slot, p.resource.0));

    let mut prior_owners: Vec<AliasPlacement> = Vec::with_capacity(by_activation.len());
    for pl in by_activation {
        let mut aliased_prev: Option<ResourceId> = None;
        for prev in prior_owners.iter().rev() {
            if prev.heap_index == pl.heap_index
                && prev.effective_last_slot < pl.effective_first_slot
                && prev.offset < pl.offset + pl.size
                && pl.offset < prev.offset + prev.size
            {
                aliased_prev = Some(prev.resource);
                break;
            }
        }
        prior_owners.push(*pl);

        if let Some(evicted) = aliased_prev {
            scheduled[pl.first_slot]
                .pre_barriers
                .push(BarrierOp::Aliasing(AliasingBarrierOp {
                    heap_index: pl.heap_index,
                    offset: pl.offset,
                    size: pl.size,
                    evicted_resource: evicted,
                    acquired_resource: pl.resource,
                }));
            stats.aliasing_barriers_emitted += 1;

            // Check fail-closed full-overwrite clear elision at first write slot!
            if let Some(&write_slot) = first_write_slot.get(pl.resource.0) {
                stats.clears_total += 1;
                if let Some(desc) = resources.get(&pl.resource) {
                    let pass = &passes[order[write_slot]];
                    let full_overwrite = desc.samples == 1
                        && pass.is_full_overwrite(pl.resource, SubresourceRange::ALL);
                    if full_overwrite {
                        scheduled[write_slot].clears_elided.push(pl.resource);
                        stats.clears_elided += 1;
                    } else {
                        scheduled[write_slot].clears_required.push(pl.resource);
                    }
                }
            }
        }
    }

    stats
}
