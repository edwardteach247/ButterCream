//! Dependency-preserving topological pass clustering to minimize `subchsw` & `go_idle`,
//! backed by flat `Vec` + [`FlatIdMap`] storage (`0` `BTreeMap` allocations).

use crate::arena::FlatIdMap;
use crate::types::{PassKind, PassNode, ResourceUsage};

/// Result of clustering consecutive compatible passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterResult {
    /// Indices into the input `passes` slice representing the new execution order.
    pub order: Vec<usize>,
    pub subchsw_before: usize,
    pub subchsw_after: usize,
    pub subchsw_saved: usize,
    pub go_idle_before: usize,
    pub go_idle_after: usize,
}

#[inline]
fn usages_conflict(a: ResourceUsage, b: ResourceUsage) -> bool {
    if a.resource != b.resource {
        if a.alias_space != 0 && a.alias_space == b.alias_space {
            return true;
        }
        return false;
    }
    if !a.range.overlaps(b.range) {
        return false;
    }
    // Pure Read-Read does not create a dependency edge unless layouts diverge.
    if !a.is_write() && !b.is_write() {
        return a.layout != b.layout;
    }
    true
}

/// True iff pass `a` and pass `b` share any RAW/WAR/WAW, layout, discard, or global barrier edge.
pub(crate) fn passes_have_dependency(a: &PassNode, b: &PassNode) -> bool {
    if a.has_global_barrier || b.has_global_barrier {
        return true;
    }
    for &ua in a.reads.iter().chain(a.writes.iter()) {
        for &ub in b.reads.iter().chain(b.writes.iter()) {
            if usages_conflict(ua, ub) {
                return true;
            }
        }
    }
    false
}

/// Counts engine transitions (`subchsw`) along a pass sequence.
pub fn count_subchsw(kinds: impl Iterator<Item = PassKind>) -> usize {
    let mut prev: Option<PassKind> = None;
    let mut switches = 0usize;
    for k in kinds {
        if let Some(p) = prev
            && p != k
        {
            switches += 1;
        }
        prev = Some(k);
    }
    switches
}

/// Estimates pipeline `go_idle` drains (each Graphics<->Compute transition drains
/// both front-end and shading stages; Copy transitions are cheaper but still serialize).
pub(crate) fn count_go_idle(passes: &[PassNode], order: &[usize]) -> usize {
    let mut prev: Option<PassKind> = None;
    let mut drains = 0usize;
    for &idx in order {
        let p = &passes[idx];
        if p.has_global_barrier {
            drains += 1;
        }
        if let Some(pk) = prev
            && pk != p.kind
        {
            drains += match (pk, p.kind) {
                (PassKind::Graphics, PassKind::Compute)
                | (PassKind::Compute, PassKind::Graphics) => 2,
                _ => 1,
            };
        }
        prev = Some(p.kind);
    }
    drains
}

/// Reusable heap-allocation scratch for [`cluster_passes_with_scratch`].
#[derive(Default)]
pub(crate) struct ClusterScratch {
    adj: Vec<Vec<usize>>,
    indeg: Vec<usize>,
    last_write_map: FlatIdMap<usize>,
    write_lists: Vec<Vec<usize>>,
    write_lists_len: usize,
    last_readers_map: FlatIdMap<usize>,
    read_lists: Vec<Vec<usize>>,
    read_lists_len: usize,
    last_alias_touch: Vec<(u64, Vec<usize>)>,
    last_alias_touch_len: usize,
    deps: Vec<usize>,
    ready: Vec<usize>,
}

impl ClusterScratch {
    fn reset(&mut self, n: usize) {
        if self.adj.len() < n {
            self.adj.resize_with(n, Vec::new);
        }
        for v in &mut self.adj[..n] {
            v.clear();
        }
        self.indeg.clear();
        self.indeg.resize(n, 0);
        self.last_write_map.clear();
        self.write_lists_len = 0;
        self.last_readers_map.clear();
        self.read_lists_len = 0;
        self.last_alias_touch_len = 0;
        self.deps.clear();
        self.ready.clear();
    }

    fn trim_oversized(&mut self) {
        if self.adj.len() > 256 {
            self.adj.truncate(256);
        }
        for v in &mut self.adj {
            v.clear();
            if v.capacity() > 64 {
                v.shrink_to(32);
            }
        }
        self.indeg.clear();
        if self.indeg.capacity() > 512 {
            self.indeg.shrink_to(256);
        }
        self.last_write_map.clear();
        self.last_write_map.trim_if_oversized(1024, 64);
        if self.write_lists.len() > 256 {
            self.write_lists.truncate(256);
        }
        for v in &mut self.write_lists {
            v.clear();
            if v.capacity() > 64 {
                v.shrink_to(16);
            }
        }
        self.write_lists_len = 0;
        self.last_readers_map.clear();
        self.last_readers_map.trim_if_oversized(1024, 64);
        if self.read_lists.len() > 256 {
            self.read_lists.truncate(256);
        }
        for v in &mut self.read_lists {
            v.clear();
            if v.capacity() > 64 {
                v.shrink_to(16);
            }
        }
        self.read_lists_len = 0;
        if self.last_alias_touch.len() > 64 {
            self.last_alias_touch.truncate(64);
        }
        for (_, v) in &mut self.last_alias_touch {
            v.clear();
            if v.capacity() > 64 {
                v.shrink_to(16);
            }
        }
        self.last_alias_touch_len = 0;
        self.deps.clear();
        if self.deps.capacity() > 512 {
            self.deps.shrink_to(128);
        }
        self.ready.clear();
        if self.ready.capacity() > 512 {
            self.ready.shrink_to(128);
        }
    }
}

/// Reorders dependency-free passes using Kahn's topological sort with an engine-affinity
/// tie-breaker (preferring ready passes matching the previously scheduled `PassKind`)
/// to cluster consecutive `Graphics`, `Compute`, and `Copy` runs while preserving every
/// exact RAW/WAR/WAW, layout, and global-barrier dependency edge.
pub fn cluster_passes(passes: &[PassNode]) -> ClusterResult {
    let mut scratch = ClusterScratch::default();
    cluster_passes_with_scratch(passes, &mut scratch)
}

/// Scratch-reusing variant of [`cluster_passes`] avoiding per-compile DAG allocations.
pub(crate) fn cluster_passes_with_scratch(
    passes: &[PassNode],
    scratch: &mut ClusterScratch,
) -> ClusterResult {
    let n = passes.len();
    let orig_order: Vec<usize> = (0..n).collect();
    let subchsw_before = count_subchsw(passes.iter().map(|p| p.kind));
    let go_idle_before = count_go_idle(passes, &orig_order);
    if n <= 2 {
        return ClusterResult {
            order: orig_order,
            subchsw_before,
            subchsw_after: subchsw_before,
            subchsw_saved: 0,
            go_idle_before,
            go_idle_after: go_idle_before,
        };
    }

    // Build minimal dependency DAG preserving original program order for every
    // conflicting pair `(i < j)`.
    scratch.reset(n);
    let mut last_global: Option<usize> = None;

    for j in 0..n {
        scratch.deps.clear();
        if let Some(g) = last_global {
            scratch.deps.push(g);
        }
        if passes[j].has_global_barrier {
            // Drain all prior passes into the global barrier pass.
            scratch.deps.extend(0..j);
            last_global = Some(j);
        } else {
            for &r in &passes[j].reads {
                if let Some(&li) = scratch.last_write_map.get(r.resource.0) {
                    for &w in &scratch.write_lists[li] {
                        if passes[w].writes.iter().any(|wu| usages_conflict(*wu, r)) {
                            scratch.deps.push(w);
                        }
                    }
                }
                if let Some(&li) = scratch.last_readers_map.get(r.resource.0) {
                    for &ri in &scratch.read_lists[li] {
                        if passes[ri]
                            .reads
                            .iter()
                            .any(|ru| ru.resource == r.resource && ru.layout != r.layout)
                        {
                            scratch.deps.push(ri);
                        }
                    }
                }
                if r.alias_space != 0
                    && let Some((_, ts)) = scratch.last_alias_touch[..scratch.last_alias_touch_len]
                        .iter()
                        .find(|(k, _)| *k == r.alias_space)
                {
                    scratch.deps.extend(ts.iter().copied());
                }
            }
            for &w in &passes[j].writes {
                if let Some(&li) = scratch.last_write_map.get(w.resource.0) {
                    for &wi in &scratch.write_lists[li] {
                        if passes[wi].writes.iter().any(|wu| usages_conflict(*wu, w)) {
                            scratch.deps.push(wi);
                        }
                    }
                }
                if let Some(&li) = scratch.last_readers_map.get(w.resource.0) {
                    for &ri in &scratch.read_lists[li] {
                        if passes[ri].reads.iter().any(|ru| usages_conflict(*ru, w)) {
                            scratch.deps.push(ri);
                        }
                    }
                }
                if w.alias_space != 0
                    && let Some((_, ts)) = scratch.last_alias_touch[..scratch.last_alias_touch_len]
                        .iter()
                        .find(|(k, _)| *k == w.alias_space)
                {
                    scratch.deps.extend(ts.iter().copied());
                }
            }
        }
        scratch.deps.sort_unstable();
        scratch.deps.dedup();
        for &i in &scratch.deps {
            scratch.adj[i].push(j);
            scratch.indeg[j] += 1;
        }
        for &r in &passes[j].reads {
            if let Some(&li) = scratch.last_readers_map.get(r.resource.0) {
                scratch.read_lists[li].push(j);
            } else {
                let li = scratch.read_lists_len;
                scratch.read_lists_len += 1;
                if li == scratch.read_lists.len() {
                    scratch.read_lists.push(Vec::new());
                } else {
                    scratch.read_lists[li].clear();
                }
                scratch.read_lists[li].push(j);
                scratch.last_readers_map.insert(r.resource.0, li);
            }
            if r.alias_space != 0 {
                if let Some((_, v)) = scratch.last_alias_touch[..scratch.last_alias_touch_len]
                    .iter_mut()
                    .find(|(k, _)| *k == r.alias_space)
                {
                    v.push(j);
                } else {
                    let ai = scratch.last_alias_touch_len;
                    scratch.last_alias_touch_len += 1;
                    if ai == scratch.last_alias_touch.len() {
                        scratch.last_alias_touch.push((r.alias_space, Vec::new()));
                    } else {
                        scratch.last_alias_touch[ai].0 = r.alias_space;
                        scratch.last_alias_touch[ai].1.clear();
                    }
                    scratch.last_alias_touch[ai].1.push(j);
                }
            }
        }
        for &w in &passes[j].writes {
            if let Some(&li) = scratch.last_write_map.get(w.resource.0) {
                scratch.write_lists[li].push(j);
            } else {
                let li = scratch.write_lists_len;
                scratch.write_lists_len += 1;
                if li == scratch.write_lists.len() {
                    scratch.write_lists.push(Vec::new());
                } else {
                    scratch.write_lists[li].clear();
                }
                scratch.write_lists[li].push(j);
                scratch.last_write_map.insert(w.resource.0, li);
            }
            if w.alias_space != 0 {
                if let Some((_, v)) = scratch.last_alias_touch[..scratch.last_alias_touch_len]
                    .iter_mut()
                    .find(|(k, _)| *k == w.alias_space)
                {
                    v.push(j);
                } else {
                    let ai = scratch.last_alias_touch_len;
                    scratch.last_alias_touch_len += 1;
                    if ai == scratch.last_alias_touch.len() {
                        scratch.last_alias_touch.push((w.alias_space, Vec::new()));
                    } else {
                        scratch.last_alias_touch[ai].0 = w.alias_space;
                        scratch.last_alias_touch[ai].1.clear();
                    }
                    scratch.last_alias_touch[ai].1.push(j);
                }
            }
        }
    }

    // Kahn's algorithm with engine-affinity greedy pick (deterministic tie-break: smallest index).
    scratch.ready.clear();
    scratch.ready.extend((0..n).filter(|&i| scratch.indeg[i] == 0));
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut current_kind: Option<PassKind> = None;

    while !scratch.ready.is_empty() {
        let pick_pos = if let Some(kind) = current_kind {
            scratch
                .ready
                .iter()
                .position(|&idx| passes[idx].kind == kind)
                .unwrap_or(0)
        } else {
            // Prefer starting on Graphics when available at slot 0.
            scratch
                .ready
                .iter()
                .position(|&idx| passes[idx].kind == PassKind::Graphics)
                .unwrap_or(0)
        };
        let node = scratch.ready.remove(pick_pos);
        current_kind = Some(passes[node].kind);
        order.push(node);
        for &next in &scratch.adj[node] {
            scratch.indeg[next] -= 1;
            if scratch.indeg[next] == 0 {
                // Keep `ready` sorted by original index for deterministic output.
                if let Err(pos) = scratch.ready.binary_search(&next) {
                    scratch.ready.insert(pos, next);
                }
            }
        }
    }

    scratch.trim_oversized();
    debug_assert_eq!(order.len(), n, "dependency DAG must remain acyclic");
    let subchsw_after = count_subchsw(order.iter().map(|&i| passes[i].kind));
    let subchsw_saved = subchsw_before.saturating_sub(subchsw_after);
    let go_idle_after = count_go_idle(passes, &order);

    ClusterResult {
        order,
        subchsw_before,
        subchsw_after,
        subchsw_saved,
        go_idle_before,
        go_idle_after,
    }
}

#[cfg(test)]
mod scratch_tests {
    use super::*;
    use crate::types::{PassId, ResourceId, ResourceLayout, ResourceUsage, access, sync};

    #[test]
    fn cluster_passes_with_scratch_matches_fresh_across_varied_dags() {
        let r0 = ResourceId(0);
        let r1 = ResourceId(1);
        let mut p0 = PassNode::new(PassId(0), "g0", PassKind::Graphics);
        p0.writes.push(ResourceUsage::texture(r0, sync::RENDER_TARGET, access::RENDER_TARGET, ResourceLayout::RenderTarget));
        let mut p1 = PassNode::new(PassId(1), "c0", PassKind::Compute);
        p1.reads.push(ResourceUsage::texture(r1, sync::COMPUTE_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        let mut p2 = PassNode::new(PassId(2), "g1", PassKind::Graphics);
        p2.reads.push(ResourceUsage::texture(r0, sync::PIXEL_SHADING, access::SHADER_RESOURCE, ResourceLayout::ShaderResource));
        let mut p3 = PassNode::new(PassId(3), "c1", PassKind::Compute);
        let mut aliased = ResourceUsage::texture(r1, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS, ResourceLayout::UnorderedAccess);
        aliased.alias_space = 9;
        p3.writes.push(aliased);

        let dag_a = vec![p0.clone(), p1.clone(), p2.clone(), p3.clone()];
        let dag_b = vec![p3, p2, p0];
        let mut scratch = ClusterScratch::default();
        assert_eq!(cluster_passes_with_scratch(&dag_a, &mut scratch), cluster_passes(&dag_a));
        assert_eq!(cluster_passes_with_scratch(&dag_b, &mut scratch), cluster_passes(&dag_b));
        assert_eq!(cluster_passes_with_scratch(&dag_a, &mut scratch), cluster_passes(&dag_a));
    }
}
