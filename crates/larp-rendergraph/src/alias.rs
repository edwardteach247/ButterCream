//! Universal transient resource alias interval colorer (`FN2-MEM.5`) and
//! fail-closed full-overwrite clear elision.

use std::collections::BTreeMap;

use crate::types::{
    AliasPlacement, AliasingBarrierOp, AsyncComputeWindow, BarrierOp, ExclusionReason, PassNode,
    ResourceDesc, ResourceId, ResourceKind, ScheduledPass, SubresourceRange,
};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AliasPlanStats {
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

/// Computes `[first_slot, last_slot]` lifetimes for every transient resource, widens
/// lifetimes across concurrent async-compute windows so concurrently executing passes
/// NEVER alias memory, packs intervals largest-first via greedy interval coloring,
/// emits exact aliasing barriers, and computes fail-closed full-overwrite clear elision.
pub fn pack_transient_aliases(
    resources: &BTreeMap<ResourceId, ResourceDesc>,
    passes: &[PassNode],
    order: &[usize],
    async_windows: &[AsyncComputeWindow],
    scheduled: &mut [ScheduledPass],
    dlss_rr_active: bool,
    unified_tier2_heap: bool,
) -> AliasPlanStats {
    let mut stats = AliasPlanStats::default();
    let mut lifetimes: BTreeMap<ResourceId, (usize, usize)> = BTreeMap::new();
    let mut first_write_slot: BTreeMap<ResourceId, usize> = BTreeMap::new();

    for (slot, &pass_idx) in order.iter().enumerate() {
        let p = &passes[pass_idx];
        for r in &p.reads {
            if let Some(desc) = resources.get(&r.resource)
                && desc.is_transient
            {
                lifetimes
                    .entry(r.resource)
                    .and_modify(|(f, l)| {
                        *f = (*f).min(slot);
                        *l = (*l).max(slot);
                    })
                    .or_insert((slot, slot));
            }
        }
        for w in &p.writes {
            if let Some(desc) = resources.get(&w.resource)
                && desc.is_transient
            {
                lifetimes
                    .entry(w.resource)
                    .and_modify(|(f, l)| {
                        *f = (*f).min(slot);
                        *l = (*l).max(slot);
                    })
                    .or_insert((slot, slot));
                first_write_slot.entry(w.resource).or_insert(slot);
            }
        }
    }

    // Widen lifetimes across any active async-compute concurrent window so a resource
    // live on `COMPUTE` and a resource live on overlapped `GRAPHICS` never share offsets.
    let mut items: Vec<(ResourceId, u32, u64, u64, usize, usize, usize, usize, bool, ExclusionReason)> =
        Vec::new();
    for (&res_id, &(first_slot, last_slot)) in &lifetimes {
        let desc = &resources[&res_id];
        let (mut eff_first, mut eff_last) = (first_slot, last_slot);
        for w in async_windows {
            let span_start = w.first_slot;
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
        let aligned_size = align_up(desc.byte_size, 64 << 10);
        stats.unaliased_bytes = stats.unaliased_bytes.saturating_add(aligned_size);
        let bucket = heap_bucket(desc.kind, unified_tier2_heap);
        items.push((
            res_id,
            bucket,
            aligned_size,
            desc.alignment.max(64 << 10),
            first_slot,
            last_slot,
            eff_first,
            eff_last,
            eligible,
            excluded_reason,
        ));
    }

    // Largest-first greedy interval coloring per heap bucket.
    items.sort_by_key(|it| (it.1, std::cmp::Reverse(it.2), it.0.0));
    let mut heap_placed: BTreeMap<u32, Vec<(u64, u64, usize, usize, ResourceId, bool)>> =
        BTreeMap::new();
    let mut heap_ends: BTreeMap<u32, Vec<u64>> = BTreeMap::new();

    for (res_id, bucket, size, align, first, last, eff_first, eff_last, eligible, excluded_reason) in
        items
    {
        let placed = heap_placed.entry(bucket).or_default();
        let ends = heap_ends.entry(bucket).or_insert_with(|| vec![0]);

        let offset = ends
            .iter()
            .map(|&e| align_up(e, align))
            .find(|&cand| {
                let cand_end = cand.saturating_add(size);
                placed.iter().all(|&(p0, p1, f0, l0, _, p_eligible)| {
                    if p1 <= cand || p0 >= cand_end {
                        return true;
                    }
                    // Excluded resources (`!eligible` or `!p_eligible`) may NEVER overlap anything.
                    if !eligible || !p_eligible {
                        return false;
                    }
                    // Aliasable resources overlap ONLY when widened lifetimes are strictly disjoint.
                    eff_last < f0 || l0 < eff_first
                })
            })
            .unwrap_or_else(|| {
                let top = placed.iter().map(|p| p.1).max().unwrap_or(0);
                align_up(top, align)
            });

        let end = offset.saturating_add(size);
        placed.push((offset, end, eff_first, eff_last, res_id, eligible));
        if let Err(pos) = ends.binary_search(&end) {
            ends.insert(pos, end);
        }

        stats.placements.push(AliasPlacement {
            resource: res_id,
            heap_index: bucket,
            offset,
            size,
            alignment: align,
            first_slot: first,
            last_slot: last,
            effective_first_slot: eff_first,
            effective_last_slot: eff_last,
            excluded_reason,
        });
    }

    // Compute packed heap totals.
    let max_bucket = heap_placed.keys().copied().max();
    if let Some(mb) = max_bucket {
        stats.heap_sizes = vec![0; (mb + 1) as usize];
        for (&bucket, placed) in &heap_placed {
            let top = placed.iter().map(|p| p.1).max().unwrap_or(0);
            stats.heap_sizes[bucket as usize] = top;
            stats.packed_bytes = stats.packed_bytes.saturating_add(top);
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
            if let Some(&write_slot) = first_write_slot.get(&pl.resource) {
                stats.clears_total += 1;
                let desc = &resources[&pl.resource];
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

    stats
}
