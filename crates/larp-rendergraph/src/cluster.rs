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

/// Reorders dependency-free passes using Kahn's topological sort with an engine-affinity
/// tie-breaker (preferring ready passes matching the previously scheduled `PassKind`)
/// to cluster consecutive `Graphics`, `Compute`, and `Copy` runs while preserving every
/// exact RAW/WAR/WAW, layout, and global-barrier dependency edge.
pub fn cluster_passes(passes: &[PassNode]) -> ClusterResult {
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
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    // Track per-resource and per-non-zero-`alias_space` touches so Kahn sorting
    // never reorders passes across aliased physical memory ranges.
    let mut last_write: FlatIdMap<Vec<usize>> = FlatIdMap::new();
    let mut last_readers: FlatIdMap<Vec<usize>> = FlatIdMap::new();
    let mut last_alias_touch: Vec<(u64, Vec<usize>)> = Vec::new();
    let mut last_global: Option<usize> = None;
    let mut deps: Vec<usize> = Vec::new();

    for j in 0..n {
        deps.clear();
        if let Some(g) = last_global {
            deps.push(g);
        }
        if passes[j].has_global_barrier {
            // Drain all prior passes into the global barrier pass.
            deps.extend(0..j);
            last_global = Some(j);
        } else {
            for &r in &passes[j].reads {
                if let Some(ws) = last_write.get(r.resource.0) {
                    for &w in ws {
                        if passes[w].writes.iter().any(|wu| usages_conflict(*wu, r)) {
                            deps.push(w);
                        }
                    }
                }
                if let Some(rs) = last_readers.get(r.resource.0) {
                    for &ri in rs {
                        if passes[ri]
                            .reads
                            .iter()
                            .any(|ru| ru.resource == r.resource && ru.layout != r.layout)
                        {
                            deps.push(ri);
                        }
                    }
                }
                if r.alias_space != 0
                    && let Some((_, ts)) = last_alias_touch.iter().find(|(k, _)| *k == r.alias_space)
                {
                    deps.extend(ts.iter().copied());
                }
            }
            for &w in &passes[j].writes {
                if let Some(ws) = last_write.get(w.resource.0) {
                    for &wi in ws {
                        if passes[wi].writes.iter().any(|wu| usages_conflict(*wu, w)) {
                            deps.push(wi);
                        }
                    }
                }
                if let Some(rs) = last_readers.get(w.resource.0) {
                    for &ri in rs {
                        if passes[ri].reads.iter().any(|ru| usages_conflict(*ru, w)) {
                            deps.push(ri);
                        }
                    }
                }
                if w.alias_space != 0
                    && let Some((_, ts)) = last_alias_touch.iter().find(|(k, _)| *k == w.alias_space)
                {
                    deps.extend(ts.iter().copied());
                }
            }
        }
        deps.sort_unstable();
        deps.dedup();
        for &i in &deps {
            adj[i].push(j);
            indeg[j] += 1;
        }
        for &r in &passes[j].reads {
            if let Some(v) = last_readers.get_mut(r.resource.0) {
                v.push(j);
            } else {
                last_readers.insert(r.resource.0, vec![j]);
            }
            if r.alias_space != 0 {
                if let Some((_, v)) = last_alias_touch.iter_mut().find(|(k, _)| *k == r.alias_space) {
                    v.push(j);
                } else {
                    last_alias_touch.push((r.alias_space, vec![j]));
                }
            }
        }
        for &w in &passes[j].writes {
            if let Some(v) = last_write.get_mut(w.resource.0) {
                v.push(j);
            } else {
                last_write.insert(w.resource.0, vec![j]);
            }
            if w.alias_space != 0 {
                if let Some((_, v)) = last_alias_touch.iter_mut().find(|(k, _)| *k == w.alias_space) {
                    v.push(j);
                } else {
                    last_alias_touch.push((w.alias_space, vec![j]));
                }
            }
        }
    }

    // Kahn's algorithm with engine-affinity greedy pick (deterministic tie-break: smallest index).
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut current_kind: Option<PassKind> = None;

    while !ready.is_empty() {
        let pick_pos = if let Some(kind) = current_kind {
            ready
                .iter()
                .position(|&idx| passes[idx].kind == kind)
                .unwrap_or(0)
        } else {
            // Prefer starting on Graphics when available at slot 0.
            ready
                .iter()
                .position(|&idx| passes[idx].kind == PassKind::Graphics)
                .unwrap_or(0)
        };
        let node = ready.remove(pick_pos);
        current_kind = Some(passes[node].kind);
        order.push(node);
        for &next in &adj[node] {
            indeg[next] -= 1;
            if indeg[next] == 0 {
                // Keep `ready` sorted by original index for deterministic output.
                if let Err(pos) = ready.binary_search(&next) {
                    ready.insert(pos, next);
                }
            }
        }
    }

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
