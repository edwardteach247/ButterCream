//! Offline profile-guided PE32+ BOLT binary layout optimizer (`V3-2.5` / `V4-E2`).
//!
//! Consumes `Tour-Explosion` AMD uProf / ETW / PerfView hot-address and optional
//! LBR/call-edge profiles (supporting canonical VAs, raw RVAs, and ASLR-rebased
//! runtime VAs), maps samples to `.pdata` `RUNTIME_FUNCTION`s, orders candidates
//! with HFSort / C3 call-chain clustering, packs up to `3 MiB` (default; clamped
//! `1..=16 MiB` via `--hot-budget-mb`) into a 2 MiB-aligned pure-RX `.texthot`
//! section, retargets direct `.text` callers and `.rdata` `DIR64` vtable/pointer
//! slots (strictly skipping jump-table entries and pinned targets), emits a
//! strictly sorted `.pdata2` unwind table, and appends a `BCBOLT01` provenance
//! footer verified by `apps/larp/src/run.rs`.

pub mod large_pages;
pub mod pdata;
pub mod pe_emit;
pub mod pinned;
pub mod profile;
pub mod rewrite;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Result, bail};
use larp_pe::{ImageInfo, layout};

pub use pe_emit::{BoltProvenance, FOOTER_MAGIC, FOOTER_SIZE};

/// Minimum, default, and maximum `.texthot` packing budgets (in MiB and bytes).
pub const MIN_HOT_BUDGET_MB: usize = 1;
pub const DEFAULT_HOT_BUDGET_MB: usize = 3;
pub const MAX_HOT_BUDGET_MB: usize = 16;
pub const MIN_HOT_BUDGET_BYTES: usize = MIN_HOT_BUDGET_MB << 20;
pub const DEFAULT_HOT_BUDGET_BYTES: usize = DEFAULT_HOT_BUDGET_MB << 20;
pub const MAX_HOT_BUDGET_BYTES: usize = MAX_HOT_BUDGET_MB << 20;

/// Maximum single HFSort/C3 cluster size (256 KiB — fits inside Zen 4 L2 cache).
const C3_MAX_CLUSTER_BYTES: usize = 256 << 10;
/// Maximum allowed execution-density degradation ratio when merging C3 clusters.
const C3_MAX_DENSITY_RATIO: f64 = 8.0;
/// Minimum share of a callee's incoming edge weight required to merge into its top caller.
const C3_MIN_PRED_SHARE: f64 = 0.10;
/// ExtTSP forward jump distance threshold (bytes) benefiting from L1i prefetch/fallthrough.
const EXT_TSP_FORWARD_DIST: f64 = 1024.0;
/// ExtTSP backward short-edge distance threshold (bytes).
const EXT_TSP_BACKWARD_DIST: f64 = 640.0;

/// Clamps a requested `--hot-budget-mb` value to `1..=16 MiB` and then bounds it
/// by `available_bytes` (available code / padding / `rel32` headroom).
pub fn clamp_hot_budget_bytes(requested_mb: usize, available_bytes: usize) -> usize {
    let mb_bytes = requested_mb.clamp(MIN_HOT_BUDGET_MB, MAX_HOT_BUDGET_MB) << 20;
    mb_bytes.min(available_bytes)
}

/// Options controlling offline BOLT hot-code layout.
#[derive(Debug, Clone)]
pub struct BoltOptions<'a> {
    /// Maximum packed `.texthot` size in bytes (default: 3 MiB = `3 << 20`;
    /// clamped internally to `MAX_HOT_BUDGET_BYTES` and available `rel32`/PE bounds).
    pub budget_bytes: usize,
    /// Optional ButterCream repository root scanned to auto-pin every RVA touched by hooks.
    pub scan_src: Option<&'a Path>,
    /// Optional explicit extra RVAs to keep pinned in place.
    pub extra_pinned: Vec<u32>,
    /// Maximum call-graph propagation hops from profiled seed functions (default: 1).
    pub callgraph_hops: usize,
    /// Skip moving functions targeted by `.rdata`/`.data` `DIR64` relocations (default:
    /// `false` so vtable functions can be packed and retargeted via `retarget_rdata_vtable`).
    pub skip_indirect_targets: bool,
    /// Retarget `.rdata` `DIR64` vtable/function-pointer relocations pointing to
    /// relocated hot functions (strictly skipping jump-table runs and pinned targets;
    /// default: `true`).
    pub retarget_rdata_vtable: bool,
}

impl Default for BoltOptions<'_> {
    fn default() -> Self {
        Self {
            budget_bytes: DEFAULT_HOT_BUDGET_BYTES,
            scan_src: None,
            extra_pinned: Vec::new(),
            callgraph_hops: 1,
            skip_indirect_targets: false,
            retarget_rdata_vtable: true,
        }
    }
}

/// Summary statistics produced by [`optimize_pe`].
#[derive(Debug, Clone)]
pub struct BoltReport {
    pub source_hash: blake3::Hash,
    pub total_pdata_funcs: usize,
    pub pinned_funcs: usize,
    pub indirect_skipped: usize,
    pub seeded_funcs: usize,
    pub expanded_candidates: usize,
    pub moved_funcs: usize,
    pub skipped_unsafe: usize,
    pub hot_bytes: usize,
    pub effective_budget_bytes: usize,
    pub pdata2_va: u32,
    pub hot_section_va: u32,
    pub direct_hot_edges: usize,
    pub profile_edges_used: usize,
    pub ext_tsp_gain: f64,
    pub retargeted_text_callsites: usize,
    pub retargeted_rdata_slots: usize,
    pub skipped_jump_table_slots: usize,
    pub verified_pdata_entries: usize,
}

/// Reads and validates the `BCBOLT01` provenance footer from a BOLT-optimized PE.
pub fn read_provenance(pe: &[u8]) -> Option<BoltProvenance> {
    BoltProvenance::from_pe_bytes(pe)
}

/// Verifies structural and `.pdata2` invariants of an emitted BOLT PE32+ image.
pub fn verify_pe(pe: &[u8], expected_source_hash: Option<&[u8; 32]>) -> Result<usize> {
    pe_emit::verify_bolt_pe(pe, expected_source_hash)
}

/// Evaluates the ExtTSP (Extended Traveling Salesman Problem) locality objective
/// for an ordered sequence of `(func_idx, aligned_size)` placements and directed
/// call/branch edge weights `(caller, callee) -> weight`.
///
/// Higher scores indicate tighter hot-edge packing inside L1i/L2 cache lines and
/// `2 MiB` iTLB pages. Exact caller->callee adjacency (`dist == 0`) earns a `2.0x`
/// fallthrough/prefetch bonus; forward edges within `1024 B` decay linearly; short
/// backward edges within `640 B` earn a smaller loop-locality weight.
pub fn ext_tsp_score(
    layout: &[(usize, usize)],
    edges: &HashMap<(usize, usize), f64>,
) -> f64 {
    if layout.len() < 2 || edges.is_empty() {
        return 0.0;
    }
    let mut offsets: HashMap<usize, (usize, usize)> = HashMap::with_capacity(layout.len());
    let mut cur = 0usize;
    for &(fidx, sz) in layout {
        let start = cur;
        cur = cur.saturating_add(sz);
        offsets.insert(fidx, (start, cur));
    }
    let mut score = 0.0f64;
    for (&(src, dst), &w) in edges {
        if src == dst || !(w.is_finite() && w > 0.0) {
            continue;
        }
        let (Some(&(_, src_end)), Some(&(dst_start, _))) =
            (offsets.get(&src), offsets.get(&dst))
        else {
            continue;
        };
        if dst_start >= src_end {
            let dist = (dst_start - src_end) as f64;
            if dist == 0.0 {
                score += w * 2.0;
            } else if dist <= EXT_TSP_FORWARD_DIST {
                score += w * (1.0 - dist / EXT_TSP_FORWARD_DIST);
            }
        } else {
            let back_dist = (src_end - dst_start) as f64;
            if back_dist <= EXT_TSP_BACKWARD_DIST {
                score += w * 0.1 * (1.0 - back_dist / EXT_TSP_BACKWARD_DIST);
            }
        }
    }
    score
}

/// Orders candidate functions `(func_idx, score, aligned_size)` within `budget_bytes`
/// using HFSort / C3 call-chain clustering followed by ExtTSP inter-cluster and
/// intra-cluster ordering when `edges` (`(caller, callee) -> weight`) are present,
/// falling back cleanly to heat-density (`score / size^0.75`) sort when no usable
/// edge weights exist.
pub fn hfsort_c3_order(
    candidates: &[(usize, f64, usize)],
    edges: &HashMap<(usize, usize), f64>,
    budget_bytes: usize,
) -> Vec<usize> {
    if candidates.is_empty() || budget_bytes == 0 {
        return Vec::new();
    }

    // Deduplicate candidates while keeping deterministic index ordering.
    let mut nodes: Vec<(usize, f64, usize)> = Vec::with_capacity(candidates.len());
    let mut idx_pos: HashMap<usize, usize> = HashMap::with_capacity(candidates.len());
    for &(fidx, score, size) in candidates {
        if let Some(&pos) = idx_pos.get(&fidx) {
            nodes[pos].1 += score;
        } else {
            idx_pos.insert(fidx, nodes.len());
            nodes.push((fidx, score, size));
        }
    }

    // Collect incoming edges restricted to distinct candidate nodes.
    let mut incoming: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nodes.len()];
    let mut pos_edges: HashMap<(usize, usize), f64> = HashMap::new();
    let mut has_any_edge = false;
    for (&(caller, callee), &w) in edges {
        if caller == callee || !(w.is_finite() && w > 0.0) {
            continue;
        }
        if let (Some(&cp), Some(&dp)) = (idx_pos.get(&caller), idx_pos.get(&callee)) {
            incoming[dp].push((cp, w));
            *pos_edges.entry((cp, dp)).or_insert(0.0) += w;
            has_any_edge = true;
        }
    }

    if !has_any_edge {
        let mut order: Vec<usize> = (0..nodes.len()).collect();
        order.sort_by(|&a, &b| {
            let da = nodes[a].1 / (nodes[a].2.max(64) as f64).powf(0.75);
            let db = nodes[b].1 / (nodes[b].2.max(64) as f64).powf(0.75);
            db.total_cmp(&da).then_with(|| nodes[a].0.cmp(&nodes[b].0))
        });
        let mut out = Vec::with_capacity(order.len());
        let mut used = 0usize;
        for pos in order {
            let (fidx, _, sz) = nodes[pos];
            if used.saturating_add(sz) <= budget_bytes {
                used += sz;
                out.push(fidx);
            }
        }
        return out;
    }

    #[derive(Debug)]
    struct Cluster {
        members: Vec<usize>,
        size: usize,
        samples: f64,
    }

    let mut clusters: Vec<Option<Cluster>> = (0..nodes.len())
        .map(|pos| {
            Some(Cluster {
                members: vec![pos],
                size: nodes[pos].2,
                samples: nodes[pos].1,
            })
        })
        .collect();
    let mut node_cluster: Vec<usize> = (0..nodes.len()).collect();

    // Process hottest callees first, merging each into its dominant caller's cluster.
    let mut visit_order: Vec<usize> = (0..nodes.len()).collect();
    visit_order.sort_by(|&a, &b| {
        nodes[b]
            .1
            .total_cmp(&nodes[a].1)
            .then_with(|| nodes[a].0.cmp(&nodes[b].0))
    });

    for pos in visit_order {
        let preds = &incoming[pos];
        if preds.is_empty() {
            continue;
        }
        let total_in: f64 = preds.iter().map(|&(_, w)| w).sum();
        if total_in <= 0.0 {
            continue;
        }
        let best_pred = preds
            .iter()
            .copied()
            .max_by(|&(p1, w1), &(p2, w2)| {
                w1.total_cmp(&w2)
                    .then_with(|| nodes[p1].1.total_cmp(&nodes[p2].1))
                    .then_with(|| nodes[p2].0.cmp(&nodes[p1].0))
            });
        let Some((pred_pos, best_w)) = best_pred else {
            continue;
        };
        if best_w < total_in * C3_MIN_PRED_SHARE {
            continue;
        }
        let pred_cid = node_cluster[pred_pos];
        let cur_cid = node_cluster[pos];
        if pred_cid == cur_cid {
            continue;
        }
        let (Some(pred_c), Some(cur_c)) = (&clusters[pred_cid], &clusters[cur_cid]) else {
            continue;
        };
        let merged_size = pred_c.size.saturating_add(cur_c.size);
        if merged_size > C3_MAX_CLUSTER_BYTES {
            continue;
        }
        let pred_density = pred_c.samples / pred_c.size.max(1) as f64;
        let cur_density = cur_c.samples / cur_c.size.max(1) as f64;
        let merged_samples = pred_c.samples + cur_c.samples;
        let merged_density = merged_samples / merged_size.max(1) as f64;
        if merged_density * C3_MAX_DENSITY_RATIO < pred_density
            || merged_density * C3_MAX_DENSITY_RATIO < cur_density
        {
            continue;
        }
        let cur_owned = clusters[cur_cid].take().unwrap();
        let pred_mut = clusters[pred_cid].as_mut().unwrap();
        for &m in &cur_owned.members {
            node_cluster[m] = pred_cid;
        }
        pred_mut.members.extend(cur_owned.members);
        pred_mut.size = merged_size;
        pred_mut.samples = merged_samples;
    }

    // Refine larger clusters (`>= 3` members) via bounded local ExtTSP adjacent
    // swaps, strictly keeping improvement-only moves until convergence.
    let mut live: Vec<Cluster> = clusters.into_iter().flatten().collect();
    for cluster in &mut live {
        if cluster.members.len() >= 3 && cluster.members.len() <= 64 {
            let mut layout: Vec<(usize, usize)> = cluster
                .members
                .iter()
                .map(|&p| (p, nodes[p].2))
                .collect();
            let mut cur_score = ext_tsp_score(&layout, &pos_edges);
            for _pass in 0..4 {
                let mut improved = false;
                for i in 0..layout.len() - 1 {
                    layout.swap(i, i + 1);
                    let cand_score = ext_tsp_score(&layout, &pos_edges);
                    if cand_score > cur_score + 1e-9 {
                        cur_score = cand_score;
                        improved = true;
                    } else {
                        layout.swap(i, i + 1);
                    }
                }
                if !improved {
                    break;
                }
            }
            cluster.members = layout.into_iter().map(|(p, _)| p).collect();
        }
    }

    // Rank clusters initially by execution density (`samples / size`) descending.
    live.sort_by(|a, b| {
        let da = a.samples / a.size.max(1) as f64;
        let db = b.samples / b.size.max(1) as f64;
        db.total_cmp(&da)
            .then_with(|| nodes[a.members[0]].0.cmp(&nodes[b.members[0]].0))
    });

    // ExtTSP inter-cluster greedy chaining gated by `C3_MAX_DENSITY_RATIO` so hot
    // call-linked clusters land adjacent without pulling cold bloat ahead of hot code.
    let mut placed_mask = vec![false; live.len()];
    let mut member_to_live: HashMap<usize, usize> = HashMap::with_capacity(nodes.len());
    for (ci, c) in live.iter().enumerate() {
        for &m in &c.members {
            member_to_live.insert(m, ci);
        }
    }
    let mut outgoing_cluster: Vec<HashMap<usize, f64>> = vec![HashMap::new(); live.len()];
    for (&(sp, dp), &w) in &pos_edges {
        if let (Some(&sc), Some(&dc)) = (member_to_live.get(&sp), member_to_live.get(&dp))
            && sc != dc
        {
            *outgoing_cluster[sc].entry(dc).or_insert(0.0) += w;
        }
    }

    let mut cluster_order: Vec<usize> = Vec::with_capacity(live.len());
    let mut last_cluster: Option<usize> = None;
    for _ in 0..live.len() {
        let Some(top_idx) = (0..live.len()).find(|&i| !placed_mask[i]) else {
            break;
        };
        let top_density = live[top_idx].samples / live[top_idx].size.max(1) as f64;
        let chosen = if let Some(prev) = last_cluster {
            let mut best_idx = top_idx;
            let mut best_edge = 0.0f64;
            for (&cand_idx, &w) in &outgoing_cluster[prev] {
                if placed_mask[cand_idx] || w <= 0.0 {
                    continue;
                }
                let cand_density = live[cand_idx].samples / live[cand_idx].size.max(1) as f64;
                if cand_density * C3_MAX_DENSITY_RATIO < top_density {
                    continue;
                }
                if w > best_edge
                    || (w == best_edge
                        && nodes[live[cand_idx].members[0]].0
                            < nodes[live[best_idx].members[0]].0)
                {
                    best_edge = w;
                    best_idx = cand_idx;
                }
            }
            best_idx
        } else {
            top_idx
        };
        placed_mask[chosen] = true;
        cluster_order.push(chosen);
        last_cluster = Some(chosen);
    }

    let mut ordered = Vec::with_capacity(nodes.len());
    let mut used = 0usize;
    for ci in cluster_order {
        for &pos in &live[ci].members {
            let (fidx, _, sz) = nodes[pos];
            if used.saturating_add(sz) <= budget_bytes {
                used += sz;
                ordered.push(fidx);
            }
        }
        if used >= budget_bytes {
            break;
        }
    }
    ordered
}

/// Optimizes a PE32+ executable in memory using the aggregated `profile_data`,
/// returning `(optimized_pe_bytes, BoltReport)`.
pub fn optimize_pe(
    original: &[u8],
    profile_data: &profile::ProfileData,
    opts: &BoltOptions<'_>,
) -> Result<(Vec<u8>, BoltReport)> {
    let source_hash = blake3::hash(original);
    let info = ImageInfo::parse(original)?;
    let text = info
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".text"))
        .ok_or_else(|| anyhow::anyhow!("PE has no .text section"))?;
    let text_rva = text.rva;
    let text_len = text.virtual_size.min(text.file_size);
    let text_end = text_rva.saturating_add(text_len);
    let text_file_off = text.file_offset as usize;
    let text_code = original
        .get(text_file_off..text_file_off.checked_add(text_len as usize).ok_or_else(|| {
            anyhow::anyhow!(".text section range overflows for RVA {text_rva:#x}")
        })?)
        .ok_or_else(|| {
            anyhow::anyhow!(
                ".text section at file offset {text_file_off:#x} + {text_len:#x} bytes extends past EOF ({:#x})",
                original.len()
            )
        })?;
    let rdata_range = info
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".rdata"))
        .map(|s| (s.rva, s.rva.saturating_add(s.virtual_size.min(s.file_size))));

    let funcs = pdata::parse_pdata(original, &info)?;
    let total_pdata_funcs = funcs.len();

    // Plan `.pdata2` and 2 MiB-aligned `.texthot` VAs up front so we can clamp
    // the hot packing budget strictly within signed `rel32` and `u32` image limits.
    let pdata2_byte_len = u32::try_from(funcs.len().saturating_mul(12))
        .map_err(|_| anyhow::anyhow!(".pdata2 table exceeds 4 GiB"))?;
    let opt_off = layout::optional_header_offset(original)
        .ok_or_else(|| anyhow::anyhow!("missing PE optional header"))?;
    let section_align = layout::read_u32(original, opt_off + 32).unwrap_or(0x1000).max(0x1000);
    let (pdata2_va, hot_section_va) =
        pe_emit::try_plan_new_section_vas(&info, section_align, pdata2_byte_len)?;

    let rel32_dist = hot_section_va.saturating_sub(text_rva) as usize;
    let rel32_headroom = (i32::MAX as usize).saturating_sub(rel32_dist);
    let u32_headroom = (u32::MAX - hot_section_va).saturating_sub(section_align) as usize;
    let effective_budget = opts
        .budget_bytes
        .min(MAX_HOT_BUDGET_BYTES)
        .min(rel32_headroom)
        .min(u32_headroom);
    if effective_budget < rewrite::MIN_FUNC_BYTES as usize {
        bail!("effective hot budget ({effective_budget} B) leaves no room inside rel32/PE bounds");
    }

    let mut pinned_funcs = pinned::collect_pinned_functions(
        original,
        &info,
        &funcs,
        text_rva,
        text_len,
        opts.scan_src,
        &opts.extra_pinned,
    )?;
    let pinned_rdata_slots = pinned::collect_pinned_rdata_slots(&info, opts.scan_src)?;
    let dir64_slots = pinned::collect_dir64_text_slots(original, &info, text_rva, text_end);
    let indirect_targets: HashSet<u32> = if opts.skip_indirect_targets {
        dir64_slots.iter().map(|s| s.target_rva).collect()
    } else {
        HashSet::new()
    };

    // Scan `.pdata` functions for mid-function targets and `.rdata` jump-table hints.
    let mut mid_targets: HashSet<u32> = HashSet::new();
    let mut jump_table_hints: HashSet<u32> = HashSet::new();
    for f in &funcs {
        if f.begin_rva < text_rva || f.end_rva > text_end {
            continue;
        }
        let rel = (f.begin_rva - text_rva) as usize;
        let sz = f.size() as usize;
        if let Some(bytes) = text_code.get(rel..rel + sz) {
            rewrite::collect_jump_table_hints(
                bytes,
                f.begin_rva,
                info.image_base,
                text_rva,
                text_end,
                rdata_range,
                &mut mid_targets,
                &mut jump_table_hints,
            );
        }
    }
    let jump_table_slots =
        pinned::collect_jump_table_slots(&dir64_slots, &funcs, &jump_table_hints);
    // Keep any function targeted by a classified jump-table slot pinned in place.
    for slot in &dir64_slots {
        if jump_table_slots.contains(&slot.slot_rva)
            && let Some(idx) = pdata::find_function(&funcs, slot.target_rva)
        {
            pinned_funcs.insert(idx);
        }
    }

    // Step 1: Aggregate sample weights (and optional LBR/call-edge weights) per function.
    let mut scores: HashMap<usize, f64> = HashMap::new();
    for (&rva, &weight) in &profile_data.samples {
        if let Some(fidx) = pdata::find_function(&funcs, rva) {
            *scores.entry(fidx).or_insert(0.0) += weight;
        }
    }
    let mut lbr_edges: HashMap<(usize, usize), f64> = HashMap::new();
    let mut lbr_out_total: HashMap<usize, f64> = HashMap::new();
    let mut lbr_out_list: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    let mut lbr_in_total: HashMap<usize, f64> = HashMap::new();
    let mut lbr_in_list: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    let mut profile_edges_used = 0usize;
    for (&(src_rva, dst_rva), &weight) in &profile_data.edges {
        if !(weight.is_finite() && weight > 0.0) {
            continue;
        }
        if let (Some(sf), Some(df)) = (
            pdata::find_function(&funcs, src_rva),
            pdata::find_function(&funcs, dst_rva),
        ) && sf != df
        {
            *lbr_edges.entry((sf, df)).or_insert(0.0) += weight;
            *lbr_out_total.entry(sf).or_insert(0.0) += weight;
            *lbr_in_total.entry(df).or_insert(0.0) += weight;
            profile_edges_used += 1;
        }
    }
    for (&(sf, df), &w) in &lbr_edges {
        lbr_out_list.entry(sf).or_default().push((df, w));
        lbr_in_list.entry(df).or_default().push((sf, w));
    }
    let samples_empty = scores.is_empty();
    if samples_empty {
        for (&(sf, df), &w) in &lbr_edges {
            *scores.entry(sf).or_insert(0.0) += w * 0.5;
            *scores.entry(df).or_insert(0.0) += w * 0.5;
        }
    } else if !lbr_in_list.is_empty() && opts.callgraph_hops > 0 {
        // Reverse-propagate dynamic call-graph heat from sampled leaf callees to
        // unseeded thin-wrapper callers so stackwalk/CSS edges (`caller -> leaf`)
        // are never dropped when only leaf functions captured flat timer ticks.
        let mut rev_frontier: Vec<usize> = scores.keys().copied().collect();
        for _ in 0..opts.callgraph_hops {
            let mut next_rev: Vec<usize> = Vec::new();
            for &df in &rev_frontier {
                let callee_score = scores.get(&df).copied().unwrap_or(0.0);
                if callee_score <= 0.0 {
                    continue;
                }
                let Some(callers) = lbr_in_list.get(&df) else {
                    continue;
                };
                let total_in = lbr_in_total.get(&df).copied().unwrap_or(1.0).max(1e-12);
                for &(sf, raw_w) in callers {
                    if scores.contains_key(&sf) {
                        continue;
                    }
                    let size_bonus = (256.0 / (f64::from(funcs[sf].size()).max(64.0))).min(2.0);
                    let prop = callee_score * (raw_w / total_in) * 0.25 * size_bonus;
                    if prop > 0.0 {
                        scores.insert(sf, prop);
                        next_rev.push(sf);
                    }
                }
            }
            rev_frontier = next_rev;
            if rev_frontier.is_empty() {
                break;
            }
        }
    }
    let seeded_funcs = scores.len();
    if seeded_funcs == 0 {
        bail!("profile matched 0 functions inside .text ({text_rva:#x}..{text_end:#x})");
    }

    // Step 2: Expand candidate set along static direct call-graph edges (and LBR edges)
    // and analyze every candidate function with `iced-x86`.
    let mut analyzed: HashMap<usize, rewrite::AnalyzedFunction> = HashMap::new();
    let mut c3_edges: HashMap<(usize, usize), f64> = HashMap::new();

    let mut frontier: Vec<usize> = scores.keys().copied().collect();
    for hop in 0..=opts.callgraph_hops {
        let mut next_frontier: Vec<usize> = Vec::new();
        for &fidx in &frontier {
            if analyzed.contains_key(&fidx) {
                continue;
            }
            let a = rewrite::analyze_function(
                fidx,
                funcs[fidx],
                text_code,
                info.image_base,
                text_rva,
                text_end,
                &mut mid_targets,
            );
            let caller_score = scores.get(&fidx).copied().unwrap_or(0.0);
            if let Some(lbr_list) = lbr_out_list.get(&fidx) {
                let total_w = lbr_out_total.get(&fidx).copied().unwrap_or(1.0).max(1e-12);
                for &(cidx, raw_w) in lbr_list {
                    // Preserve raw dynamic call-edge weights for HFSort/C3 so thin wrapper
                    // callers (few self-samples, heavy dynamic edge counts) still win clustering.
                    *c3_edges.entry((fidx, cidx)).or_insert(0.0) += raw_w;
                    // Scale score propagation onto the sample-score unit so mixed sources
                    // (e.g. uProf `%` flat samples + ETW count edges) remain balanced.
                    let prop_w = if samples_empty {
                        raw_w
                    } else {
                        caller_score.max(1e-6) * (raw_w / total_w)
                    };
                    if hop < opts.callgraph_hops && prop_w > 0.0 {
                        let size_bonus = (256.0 / (f64::from(funcs[cidx].size()).max(64.0))).min(2.0);
                        let prop = prop_w * 0.30 * size_bonus;
                        let entry = scores.entry(cidx).or_insert(0.0);
                        if *entry == 0.0 {
                            next_frontier.push(cidx);
                        }
                        *entry += prop;
                    }
                }
            } else {
                let out_deg = a.external_targets.len().max(1) as f64;
                let mut callee_edges: HashMap<usize, usize> = HashMap::new();
                for &trva in &a.external_targets {
                    if let Some(cidx) = pdata::find_function(&funcs, trva)
                        && cidx != fidx
                        && funcs[cidx].begin_rva == trva
                    {
                        *callee_edges.entry(cidx).or_insert(0) += 1;
                    }
                }
                for (cidx, count) in callee_edges {
                    let edge_w = caller_score * (count as f64) / out_deg;
                    *c3_edges.entry((fidx, cidx)).or_insert(0.0) += edge_w;
                    if hop < opts.callgraph_hops && edge_w > 0.0 {
                        let size_bonus = (256.0 / (f64::from(funcs[cidx].size()).max(64.0))).min(2.0);
                        let prop = edge_w * 0.30 * size_bonus;
                        let entry = scores.entry(cidx).or_insert(0.0);
                        if *entry == 0.0 {
                            next_frontier.push(cidx);
                        }
                        *entry += prop;
                    }
                }
            }
            analyzed.insert(fidx, a);
        }
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }

    // Any function referenced mid-body by another function is disqualified for safety.
    let mut mid_disqualified: HashSet<usize> = HashSet::new();
    for trva in mid_targets {
        if let Some(idx) = pdata::find_function(&funcs, trva)
            && funcs[idx].begin_rva != trva
        {
            mid_disqualified.insert(idx);
        }
    }

    // Step 3: Filter eligible movable functions and cluster with HFSort / C3.
    let mut indirect_skipped = 0usize;
    let candidates: Vec<(usize, f64, usize)> = scores
        .iter()
        .filter_map(|(&fidx, &score)| {
            if score <= 0.0 || pinned_funcs.contains(&fidx) || mid_disqualified.contains(&fidx) {
                return None;
            }
            if opts.skip_indirect_targets && indirect_targets.contains(&funcs[fidx].begin_rva) {
                indirect_skipped += 1;
                return None;
            }
            let a = analyzed.get(&fidx)?;
            if !a.movable {
                return None;
            }
            let aligned_sz = align_up(funcs[fidx].size() as usize, 16);
            Some((fidx, score, aligned_sz))
        })
        .collect();
    let skipped_unsafe = scores
        .keys()
        .filter(|fidx| {
            !pinned_funcs.contains(fidx)
                && (mid_disqualified.contains(fidx)
                    || !analyzed.get(fidx).is_some_and(|a| a.movable))
        })
        .count();

    let ordered = hfsort_c3_order(&candidates, &c3_edges, effective_budget);
    if ordered.is_empty() {
        bail!("no safe unpinned functions could be selected for BOLT layout");
    }
    let ext_tsp_layout: Vec<(usize, usize)> = ordered
        .iter()
        .map(|&fidx| (fidx, align_up(funcs[fidx].size() as usize, 16)))
        .collect();
    let ext_tsp_gain = ext_tsp_score(&ext_tsp_layout, &c3_edges);

    // Assign exact `.texthot` RVAs (16-byte aligned).
    let mut moved_map: HashMap<u32, u32> = HashMap::with_capacity(ordered.len());
    let mut placements: Vec<(usize, u32)> = Vec::with_capacity(ordered.len());
    let mut cursor = hot_section_va;
    for &fidx in &ordered {
        let f = funcs[fidx];
        let new_rva = cursor;
        moved_map.insert(f.begin_rva, new_rva);
        placements.push((fidx, new_rva));
        cursor = align_up_u32(cursor.saturating_add(f.size()), 16);
    }

    // Step 5: Relocate every selected function into `.texthot`, retargeting hot-to-hot
    // calls directly, and write 5-byte `E9 rel32` stubs + `0xCC` poison tails in `.text`.
    let mut out_pe = original.to_vec();
    let mut hot_buf: Vec<u8> = Vec::with_capacity((cursor - hot_section_va) as usize);
    let mut direct_hot_edges = 0usize;

    for &(fidx, new_rva) in &placements {
        let f = funcs[fidx];
        let sz = f.size() as usize;
        let rel_in_text = (f.begin_rva - text_rva) as usize;
        let orig_bytes = &original[text_file_off + rel_in_text..text_file_off + rel_in_text + sz];

        if let Some(a) = analyzed.get(&fidx) {
            direct_hot_edges += a
                .external_targets
                .iter()
                .filter(|t| moved_map.contains_key(t))
                .count();
        }

        let relocated = rewrite::relocate_function(
            orig_bytes,
            f.begin_rva,
            new_rva,
            info.image_base,
            &moved_map,
        )?;
        let expected_off = (new_rva - hot_section_va) as usize;
        debug_assert_eq!(hot_buf.len(), expected_off);
        hot_buf.extend_from_slice(&relocated);
        let padded_len = align_up(hot_buf.len(), 16);
        hot_buf.resize(padded_len, 0xCC);

        let slot_start = text_file_off + rel_in_text;
        rewrite::write_stub_and_poison_tail(
            &mut out_pe[slot_start..slot_start + sz],
            f.begin_rva,
            new_rva,
        )?;
    }

    // Step 5b: Retarget direct `call rel32` / `jmp rel32` / `jcc rel32` sites inside
    // unmoved, non-pinned `.text` functions directly into `.texthot`.
    let mut retargeted_text_callsites = 0usize;
    for (fidx, f) in funcs.iter().enumerate() {
        if pinned_funcs.contains(&fidx) || moved_map.contains_key(&f.begin_rva) {
            continue;
        }
        let sz = f.size() as usize;
        if sz < 5 || f.begin_rva < text_rva || f.end_rva > text_end {
            continue;
        }
        let rel_in_text = (f.begin_rva - text_rva) as usize;
        let slot_start = text_file_off + rel_in_text;
        if slot_start + sz > out_pe.len() {
            continue;
        }
        retargeted_text_callsites += rewrite::retarget_unmoved_function(
            &mut out_pe[slot_start..slot_start + sz],
            f.begin_rva,
            info.image_base,
            &moved_map,
        );
    }

    // Step 5c: Retarget `.rdata` `DIR64` vtables/function pointers to relocated hot
    // functions, strictly skipping jump-table runs, pinned targets, and source-cited slots.
    let pinned_target_rvas: HashSet<u32> = pinned_funcs.iter().map(|&i| funcs[i].begin_rva).collect();
    let (retargeted_rdata_slots, skipped_jump_table_slots) = if opts.retarget_rdata_vtable {
        rewrite::retarget_rdata_dir64(
            &mut out_pe,
            &info,
            &dir64_slots,
            &jump_table_slots,
            &pinned_target_rvas,
            &pinned_rdata_slots,
            &moved_map,
        )
    } else {
        (0, 0)
    };

    // Step 6: Build strictly sorted `.pdata2` table.
    let mut new_pdata: Vec<(u32, u32, u32)> = Vec::with_capacity(funcs.len());
    for f in &funcs {
        if let Some(&new_begin) = moved_map.get(&f.begin_rva) {
            let new_end = new_begin.saturating_add(f.size());
            new_pdata.push((new_begin, new_end, f.unwind_rva));
        } else {
            new_pdata.push((f.begin_rva, f.end_rva, f.unwind_rva));
        }
    }
    new_pdata.sort_unstable_by_key(|&(b, _, _)| b);

    let mut pdata2_bytes = Vec::with_capacity(new_pdata.len() * 12);
    for (b, e, u) in new_pdata {
        pdata2_bytes.extend_from_slice(&b.to_le_bytes());
        pdata2_bytes.extend_from_slice(&e.to_le_bytes());
        pdata2_bytes.extend_from_slice(&u.to_le_bytes());
    }

    let provenance = BoltProvenance {
        source_hash: *source_hash.as_bytes(),
        moved_count: placements.len() as u32,
        hot_bytes: hot_buf.len() as u32,
        hot_section_rva: hot_section_va,
    };

    let final_pe = pe_emit::emit_bolt_pe(
        out_pe,
        pdata2_va,
        &pdata2_bytes,
        hot_section_va,
        &hot_buf,
        provenance,
    )?;

    // Self-verify emitted PE headers, `.pdata2` sort/bounds, `.texthot` alignment, and footer.
    let verified_pdata_entries = pe_emit::verify_bolt_pe(&final_pe, Some(source_hash.as_bytes()))?;

    Ok((
        final_pe,
        BoltReport {
            source_hash,
            total_pdata_funcs,
            pinned_funcs: pinned_funcs.len(),
            indirect_skipped,
            seeded_funcs,
            expanded_candidates: analyzed.len(),
            moved_funcs: placements.len(),
            skipped_unsafe,
            hot_bytes: hot_buf.len(),
            effective_budget_bytes: effective_budget,
            pdata2_va,
            hot_section_va,
            direct_hot_edges,
            profile_edges_used,
            ext_tsp_gain,
            retargeted_text_callsites,
            retargeted_rdata_slots,
            skipped_jump_table_slots,
            verified_pdata_entries,
        },
    ))
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn align_up_u32(v: u32, align: u32) -> u32 {
    (v + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal valid PE32+ image with `.text`, `.rdata`, `.pdata`, and `.reloc`
    /// plus plenty of header slack (`SizeOfHeaders = 0x400`) for `.pdata2` and `.texthot`.
    fn build_synthetic_pe(
        text: &[u8],
        rdata: &[u8],
        pdata_entries: &[(u32, u32, u32)],
        dir64_reloc_rvas: &[u32],
    ) -> Vec<u8> {
        const IMAGE_BASE: u64 = 0x1_4000_0000;
        const FILE_ALIGN: usize = 0x200;
        const SEC_ALIGN: u32 = 0x1000;
        const TEXT_RVA: u32 = 0x1000;
        const RDATA_RVA: u32 = 0x2000;
        const PDATA_RVA: u32 = 0x3000;
        const RELOC_RVA: u32 = 0x4000;
        const SIZE_OF_IMAGE: u32 = 0x5000;

        let mut pdata_raw = Vec::with_capacity(pdata_entries.len() * 12);
        for &(b, e, u) in pdata_entries {
            pdata_raw.extend_from_slice(&b.to_le_bytes());
            pdata_raw.extend_from_slice(&e.to_le_bytes());
            pdata_raw.extend_from_slice(&u.to_le_bytes());
        }

        // Group DIR64 relocations by 4 KiB page.
        let mut by_page: std::collections::BTreeMap<u32, Vec<u16>> = std::collections::BTreeMap::new();
        for &rva in dir64_reloc_rvas {
            let page = rva & !0xFFF;
            let entry = (10u16 << 12) | ((rva & 0xFFF) as u16);
            by_page.entry(page).or_default().push(entry);
        }
        let mut reloc_raw = Vec::new();
        for (page, mut entries) in by_page {
            if (entries.len() & 1) == 1 {
                entries.push(0); // padding IMAGE_REL_BASED_ABSOLUTE
            }
            let blk = (8 + entries.len() * 2) as u32;
            reloc_raw.extend_from_slice(&page.to_le_bytes());
            reloc_raw.extend_from_slice(&blk.to_le_bytes());
            for e in entries {
                reloc_raw.extend_from_slice(&e.to_le_bytes());
            }
        }

        let mut pe = vec![0u8; 0x400 + FILE_ALIGN * 4];
        // DOS header
        pe[0..2].copy_from_slice(b"MZ");
        let lfanew: u32 = 0x80;
        pe[0x3C..0x40].copy_from_slice(&lfanew.to_le_bytes());
        let fh = lfanew as usize + 4;
        pe[lfanew as usize..fh].copy_from_slice(b"PE\0\0");
        pe[fh..fh + 2].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        pe[fh + 2..fh + 4].copy_from_slice(&4u16.to_le_bytes()); // NumberOfSections
        pe[fh + 16..fh + 18].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
        pe[fh + 18..fh + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE | LARGE_ADDRESS_AWARE

        // Optional header (PE32+)
        let opt = fh + 20;
        pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&TEXT_RVA.to_le_bytes()); // AddressOfEntryPoint
        pe[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
        pe[opt + 32..opt + 36].copy_from_slice(&SEC_ALIGN.to_le_bytes());
        pe[opt + 36..opt + 40].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
        pe[opt + 56..opt + 60].copy_from_slice(&SIZE_OF_IMAGE.to_le_bytes());
        pe[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes()); // SizeOfHeaders
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // CUI
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // DataDirectory[EXCEPTION] = 3
        let exc = opt + 112 + 3 * 8;
        pe[exc..exc + 4].copy_from_slice(&PDATA_RVA.to_le_bytes());
        pe[exc + 4..exc + 8].copy_from_slice(&(pdata_raw.len() as u32).to_le_bytes());
        // DataDirectory[BASERELOC] = 5
        let rel = opt + 112 + 5 * 8;
        pe[rel..rel + 4].copy_from_slice(&RELOC_RVA.to_le_bytes());
        pe[rel + 4..rel + 8].copy_from_slice(&(reloc_raw.len() as u32).to_le_bytes());

        let secs: [(&[u8], u32, &[u8], usize, u32); 4] = [
            (b".text", TEXT_RVA, text, 0x400, 0x6000_0020),
            (b".rdata", RDATA_RVA, rdata, 0x600, 0x4000_0040),
            (b".pdata", PDATA_RVA, &pdata_raw, 0x800, 0x4000_0040),
            (b".reloc", RELOC_RVA, &reloc_raw, 0xA00, 0x4200_0040),
        ];
        for (i, (name, rva, body, raw_off, chars)) in secs.iter().enumerate() {
            let h = opt + 0xF0 + i * 40;
            pe[h..h + name.len()].copy_from_slice(name);
            let vsz = body.len().max(1) as u32;
            pe[h + 8..h + 12].copy_from_slice(&vsz.to_le_bytes());
            pe[h + 12..h + 16].copy_from_slice(&rva.to_le_bytes());
            pe[h + 16..h + 20].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
            pe[h + 20..h + 24].copy_from_slice(&(*raw_off as u32).to_le_bytes());
            pe[h + 36..h + 40].copy_from_slice(&chars.to_le_bytes());
            assert!(body.len() <= FILE_ALIGN);
            pe[*raw_off..*raw_off + body.len()].copy_from_slice(body);
        }
        pe
    }

    #[test]
    fn default_budget_is_3_mib_and_clamps_1_to_16_mib_and_available() {
        assert_eq!(DEFAULT_HOT_BUDGET_MB, 3);
        assert_eq!(DEFAULT_HOT_BUDGET_BYTES, 3 << 20);
        assert_eq!(BoltOptions::default().budget_bytes, 3 << 20);
        assert_eq!(clamp_hot_budget_bytes(0, 64 << 20), 1 << 20);
        assert_eq!(clamp_hot_budget_bytes(1, 64 << 20), 1 << 20);
        assert_eq!(clamp_hot_budget_bytes(3, 64 << 20), 3 << 20);
        assert_eq!(clamp_hot_budget_bytes(6, 64 << 20), 6 << 20);
        assert_eq!(clamp_hot_budget_bytes(16, 64 << 20), 16 << 20);
        assert_eq!(clamp_hot_budget_bytes(99, 64 << 20), 16 << 20);
        assert_eq!(clamp_hot_budget_bytes(6, 3 << 20), 3 << 20);
        assert_eq!(clamp_hot_budget_bytes(16, 512 << 10), 512 << 10);
    }

    #[test]
    fn hfsort_c3_clusters_hot_call_chain_and_falls_back_without_edges() {
        let candidates = vec![(0, 100.0, 64), (1, 90.0, 64), (2, 85.0, 64)];
        // Without edges: pure hotness density order `[0, 1, 2]`.
        let empty = HashMap::new();
        assert_eq!(hfsort_c3_order(&candidates, &empty, 4096), vec![0, 1, 2]);

        // With strong LBR edge `0 -> 2`: cluster `[0, 2]` (density 185/128 = 1.445) beats `[1]` (90/64 = 1.406).
        let mut edges = HashMap::new();
        edges.insert((0, 2), 5000.0);
        assert_eq!(hfsort_c3_order(&candidates, &edges, 4096), vec![0, 2, 1]);

        // Budget caps packed output cleanly.
        assert_eq!(hfsort_c3_order(&candidates, &edges, 128), vec![0, 2]);
        assert_eq!(hfsort_c3_order(&candidates, &edges, 64), vec![0]);

        // Heavy cold bloat is rejected by the density-ratio guard so it doesn't swallow hot `0`.
        let bloat = vec![(0, 10_000.0, 64), (1, 500.0, 64), (2, 1.0, 16_384)];
        let mut e2 = HashMap::new();
        e2.insert((0, 2), 100.0);
        assert_eq!(hfsort_c3_order(&bloat, &e2, 32_768), vec![0, 1, 2]);
    }

    #[test]
    fn optimize_pe_rejects_text_section_extending_past_eof() {
        // Headers claim .text raw data at 0x400..0x600; truncate the file so
        // the slice is out of bounds. Must error, not panic.
        let text = vec![0x90u8; 0x80];
        let mut rdata = vec![0u8; 0x80];
        rdata[0..4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        let orig = build_synthetic_pe(&text, &rdata, &[(0x1000, 0x1010, 0x2000)], &[]);
        let truncated = &orig[..0x500];
        let mut prof = profile::ProfileData::default();
        let _ = prof.parse_str("0x1000,100\n", 0x1_4000_0000, 0x1000, 0x1080);
        assert!(optimize_pe(truncated, &prof, &BoltOptions::default()).is_err());
    }

    #[test]
    fn optimize_pe_retargets_rdata_vtable_and_skips_jump_tables_and_pinned() {
        const BASE: u64 = 0x1_4000_0000;
        let mut text = vec![0x90u8; 0x80];
        // Func 0 at 0x1000..0x1010: entry point (auto-pinned).
        text[0x0F] = 0xC3;
        // Func 1 at 0x1010..0x1020: hot vtable method (movable).
        text[0x1F] = 0xC3;
        // Func 2 at 0x1020..0x1030: hot function explicitly pinned.
        text[0x2F] = 0xC3;
        // Func 3 at 0x1030..0x1040: switch function with `lea rax, [rip + ...]` pointing to jump table at 0x2030.
        // 0x1030 + 7 + 0x0FF9 = 0x2030.
        text[0x30..0x37].copy_from_slice(&[0x48, 0x8D, 0x05, 0xF9, 0x0F, 0x00, 0x00]);
        text[0x37..0x39].copy_from_slice(&[0xFF, 0xE0]); // jmp rax
        // Func 4 at 0x1040..0x1050: targeted by jump-table slot 0x2030 -> must stay pinned!
        text[0x4F] = 0xC3;

        let mut rdata = vec![0u8; 0x80];
        // Simple UNWIND_INFO v1, flags=0, prolog=0, codes=0 at 0x2000.
        rdata[0..4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        // Vtable run at 0x2010..0x2020: slot0 -> Func 1 (0x1010), slot1 -> Func 2 (0x1020, pinned).
        rdata[0x10..0x18].copy_from_slice(&(BASE + 0x1010).to_le_bytes());
        rdata[0x18..0x20].copy_from_slice(&(BASE + 0x1020).to_le_bytes());
        // Jump-table run at 0x2030..0x2040 (separated by gap from vtable):
        // slot0 -> Func 4 (0x1040), slot1 -> Func 3 mid-body (0x1039).
        rdata[0x30..0x38].copy_from_slice(&(BASE + 0x1040).to_le_bytes());
        rdata[0x38..0x40].copy_from_slice(&(BASE + 0x1039).to_le_bytes());

        let pdata = [
            (0x1000, 0x1010, 0x2000),
            (0x1010, 0x1020, 0x2000),
            (0x1020, 0x1030, 0x2000),
            (0x1030, 0x1040, 0x2000),
            (0x1040, 0x1050, 0x2000),
        ];
        let relocs = [0x2010, 0x2018, 0x2030, 0x2038];
        let orig = build_synthetic_pe(&text, &rdata, &pdata, &relocs);

        let mut prof = profile::ProfileData::default();
        let n = prof.parse_str(
            "0x1000,100\n0x1010,100\n0x1020,100\n0x1030,100\n0x1040,100\n",
            BASE,
            0x1000,
            0x1080,
        );
        assert_eq!(n, 5);

        let opts = BoltOptions {
            extra_pinned: vec![0x1020],
            ..BoltOptions::default()
        };
        let (out, report) = optimize_pe(&orig, &prof, &opts).expect("optimize_pe");
        // Only Func 1 (0x1010) is safe & unpinned to move!
        assert_eq!(report.moved_funcs, 1);
        assert_eq!(report.retargeted_rdata_slots, 1);
        assert_eq!(report.verified_pdata_entries, 5);
        assert_eq!(report.hot_section_va & ((2 << 20) - 1), 0);

        let out_info = ImageInfo::parse(&out).unwrap();
        let read_qword = |rva: u32| -> u64 {
            let fo = out_info.rva_to_file_offset(rva).unwrap() as usize;
            u64::from_le_bytes(out[fo..fo + 8].try_into().unwrap())
        };
        // Vtable slot 0x2010 now points straight into `.texthot`.
        assert_eq!(read_qword(0x2010), BASE + u64::from(report.hot_section_va));
        // Pinned vtable slot 0x2018 stayed at 0x1020.
        assert_eq!(read_qword(0x2018), BASE + 0x1020);
        // Jump-table slots 0x2030 and 0x2038 stayed untouched.
        assert_eq!(read_qword(0x2030), BASE + 0x1040);
        assert_eq!(read_qword(0x2038), BASE + 0x1039);

        // Provenance and `.pdata2` verification succeed; tampering with `.pdata2` sort fails.
        assert_eq!(verify_pe(&out, Some(report.source_hash.as_bytes())).unwrap(), 5);
        let mut bad = out.clone();
        let p2_off = out_info.rva_to_file_offset(report.pdata2_va).unwrap() as usize;
        let first = bad[p2_off..p2_off + 12].to_vec();
        let second = bad[p2_off + 12..p2_off + 24].to_vec();
        bad[p2_off..p2_off + 12].copy_from_slice(&second);
        bad[p2_off + 12..p2_off + 24].copy_from_slice(&first);
        assert!(verify_pe(&bad, None).is_err(), "unsorted .pdata2 must fail verification");
    }

    #[test]
    fn optimize_pe_dynamic_edges_pack_2mib_texthot_with_thin_wrapper_caller() {
        const BASE: u64 = 0x1_4000_0000;
        let mut text = vec![0x90u8; 0x80];
        // Func 0 (0x1000..0x1010): entry point (auto-pinned).
        text[0x0F] = 0xC3;
        // Func 1 (0x1010..0x1020): incidental hot caller with high self samples (100) but weak dynamic edge to Func 3.
        text[0x1F] = 0xC3;
        // Func 2 (0x1020..0x1030): thin wrapper caller with low self samples (1) but dominant dynamic edge to Func 3.
        text[0x2F] = 0xC3;
        // Func 3 (0x1030..0x1040): hot callee.
        text[0x3F] = 0xC3;
        let mut rdata = vec![0u8; 0x40];
        rdata[0..4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        let pdata = [
            (0x1000, 0x1010, 0x2000),
            (0x1010, 0x1020, 0x2000),
            (0x1020, 0x1030, 0x2000),
            (0x1030, 0x1040, 0x2000),
        ];
        let orig = build_synthetic_pe(&text, &rdata, &pdata, &[]);

        // Combine flat samples + ETW dumper/uProf dynamic edges.
        let profile_txt = format!(
            "0x1010,100\n0x1020,1\n0x1030,50\n\
             CALLER,CALLEE,INCLUSIVE SAMPLES\n\
             0x{:x},0x{:x},5\n\
             0x{:x},0x{:x},5000\n",
            BASE + 0x1010,
            BASE + 0x1030,
            BASE + 0x1020,
            BASE + 0x1030,
        );
        let mut prof = profile::ProfileData::default();
        let _ = prof.parse_str(&profile_txt, BASE, 0x1000, 0x1080);
        assert_eq!(prof.edges_matched, 2);

        let (out, report) = optimize_pe(&orig, &prof, &BoltOptions::default()).expect("optimize_pe");
        assert_eq!(report.moved_funcs, 3);
        assert_eq!(report.profile_edges_used, 2);
        assert_eq!(report.hot_section_va & ((2 << 20) - 1), 0);

        // Thin wrapper (0x1020) and callee (0x1030) must be placed contiguously in `.texthot`.
        let out_info = ImageInfo::parse(&out).unwrap();
        let p2_off = out_info.rva_to_file_offset(report.pdata2_va).unwrap() as usize;
        let mut placed: Vec<(u32, u32)> = (0..4)
            .map(|i| {
                let b = u32::from_le_bytes(out[p2_off + i * 12..p2_off + i * 12 + 4].try_into().unwrap());
                let e = u32::from_le_bytes(out[p2_off + i * 12 + 4..p2_off + i * 12 + 8].try_into().unwrap());
                (b, e)
            })
            .filter(|&(b, _)| b >= report.hot_section_va)
            .collect();
        placed.sort_unstable_by_key(|&(b, _)| b);
        assert_eq!(placed.len(), 3);
        // Expected cluster order: [0x1010] (density 100/16), then [0x1020, 0x1030] (density 51/32).
        // Verify 0x1020 -> 0x1030 is directly adjacent (gap == 0).
        assert_eq!(placed[1].1, placed[2].0);

        // `large_pages::detect_texthot_in_pe_bytes` must detect the 2 MiB-aligned RX `.texthot`.
        let detected = large_pages::detect_texthot_in_pe_bytes(&out).expect("detect .texthot");
        assert_eq!(detected.rva, report.hot_section_va);
        assert_eq!(detected.virtual_size, report.hot_bytes);
        assert!(detected.two_mib_aligned);
        assert!(detected.is_rx());
        assert!(report.ext_tsp_gain > 0.0, "ExtTSP gain must be positive for clustered call edges");
    }

    #[test]
    fn ext_tsp_chaining_orders_linked_clusters_and_guards_cold_bloat() {
        // Three equal-density-tier clusters where cluster 0 strongly calls cluster 2.
        // Without inter-cluster ExtTSP chaining, order would be [0, 1, 2]; with chaining,
        // cluster 2 lands directly after cluster 0 (`[0, 2, 1]`).
        let candidates = vec![
            (0, 100.0, 64),
            (1, 90.0, 64),
            (2, 50.0, 64),
            (3, 45.0, 64),
        ];
        let mut edges = HashMap::new();
        // Force two separate C3 clusters? Keep 2's top caller split so 2 stays separate from 0
        // by giving 3 a slightly stronger edge to 2, OR test inter-cluster gain directly.
        edges.insert((0, 2), 200.0);
        edges.insert((3, 2), 250.0);
        let ordered = hfsort_c3_order(&candidates, &edges, 4096);
        assert_eq!(ordered.len(), 4);
        assert_eq!(ordered[0], 0);
        let pos_map: HashMap<usize, usize> =
            ordered.iter().enumerate().map(|(i, &f)| (f, i)).collect();
        // C3 puts 3+2 together and ExtTSP chains cluster [3, 2] immediately after [0] ahead of [1].
        let layout_ext: Vec<(usize, usize)> = ordered.iter().map(|&f| (f, 64)).collect();
        let layout_plain = vec![(0, 64), (1, 64), (3, 64), (2, 64)];
        assert!(
            ext_tsp_score(&layout_ext, &edges) >= ext_tsp_score(&layout_plain, &edges),
            "ExtTSP score must never worsen vs plain density order"
        );
        assert!(pos_map[&3] < pos_map[&1], "linked cluster [3, 2] should precede unlinked [1]");

        // Exact fallthrough adjacency earns 2.0x over non-adjacent placement.
        let mut pair_edge = HashMap::new();
        pair_edge.insert((10, 11), 50.0);
        let adj = ext_tsp_score(&[(10, 64), (11, 64)], &pair_edge);
        let far = ext_tsp_score(&[(10, 64), (99, 256), (11, 64)], &pair_edge);
        assert!((adj - 100.0).abs() < 1e-9);
        assert!((far - 37.5).abs() < 1e-9);

        // Cold bloat cluster remains behind hot clusters even with a linking edge.
        let bloat = vec![(0, 10_000.0, 64), (1, 500.0, 64), (2, 1.0, 16_384)];
        let mut bloat_edges = HashMap::new();
        bloat_edges.insert((0, 2), 100.0);
        assert_eq!(hfsort_c3_order(&bloat, &bloat_edges, 32_768), vec![0, 1, 2]);
    }

    #[test]
    fn uprof_and_etw_callgraph_profile_feeds_ext_tsp_bolt_emission() {
        const BASE: u64 = 0x1_4000_0000;
        let aslr = 0x7ff6_e000_0000u64;
        let mut text = vec![0x90u8; 0x80];
        text[0x0F] = 0xC3;
        text[0x1F] = 0xC3;
        text[0x2F] = 0xC3;
        text[0x3F] = 0xC3;
        let mut rdata = vec![0u8; 0x40];
        rdata[0..4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        let pdata = [
            (0x1000, 0x1010, 0x2000),
            (0x1010, 0x1020, 0x2000),
            (0x1020, 0x1030, 0x2000),
            (0x1030, 0x1040, 0x2000),
        ];
        let orig = build_synthetic_pe(&text, &rdata, &pdata, &[]);
        let combined = format!(
            "I-DCStart, larp.exe (99), 0x{aslr:x}, 0x00005000, larp-image-b99f876b74d4a77f.dll\n\
             \"CALL GRAPH (CYCLES_NOT_IN_HALT)\",\n\
             FUNCTION,SELF SAMPLES,INCLUSIVE SAMPLES\n\
             \"larp-image-b99f876b74d4a77f.dll!0x{:x}\",40,400\n\
             \"  -> larp-image-b99f876b74d4a77f.dll!0x{:x}\",0,320\n\
             \n\
             Function: larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
             --- Callees (Children) ---\n\
               900 (9.0%) larp-image-b99f876b74d4a77f.dll!0x{:x}\n\
                          -> larp-image-b99f876b74d4a77f.dll!0x{:x}\n",
            aslr + 0x1010,
            aslr + 0x1020,
            aslr + 0x1020,
            aslr + 0x1020,
            aslr + 0x1030,
        );
        let mut prof = profile::ProfileData::default();
        let samples = prof.parse_str(&combined, BASE, 0x1000, 0x1080);
        assert_eq!(samples, 1);
        assert_eq!(prof.edges_matched, 2);
        let opts = BoltOptions {
            callgraph_hops: 2,
            ..BoltOptions::default()
        };
        let (_out, report) = optimize_pe(&orig, &prof, &opts).expect("optimize_pe");
        assert_eq!(report.moved_funcs, 3);
        assert_eq!(report.profile_edges_used, 2);
        assert!(report.ext_tsp_gain > 0.0);
    }

    #[test]
    fn optimize_pe_seeds_zero_sample_callers_from_dynamic_callgraph_and_supports_host_exe() {
        const BASE: u64 = 0x1_4000_0000;
        let host_aslr = 0x7ff7_1000_0000u64;
        let mut text = vec![0x90u8; 0x80];
        text[0x0F] = 0xC3;
        text[0x1F] = 0xC3;
        text[0x2F] = 0xC3;
        text[0x3F] = 0xC3;
        let mut rdata = vec![0u8; 0x40];
        rdata[0..4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        let pdata = [
            (0x1000, 0x1010, 0x2000),
            (0x1010, 0x1020, 0x2000),
            (0x1020, 0x1030, 0x2000),
            (0x1030, 0x1040, 0x2000),
        ];
        let orig = build_synthetic_pe(&text, &rdata, &pdata, &[]);

        // Only the leaf `0x1030` has a flat sample; callers `0x1010 -> 0x1020 -> 0x1030`
        // appear strictly in the ETW/uProf call graph for host `larp.exe`.
        let host_profile = format!(
            "ImageLoad, larp.exe (99), 0x{host_aslr:x}, 0x00005000, C:\\ButterCream\\target\\release\\larp.exe\n\
             \"larp.exe!0x{:x}\",50.0%,10.0%\n\
             Stack, 1000, 42, larp.exe!0x{:x}, larp.exe!0x{:x}, larp.exe!0x{:x}\n",
            host_aslr + 0x1030,
            host_aslr + 0x1030,
            host_aslr + 0x1020,
            host_aslr + 0x1010,
        );
        let mut prof = profile::ProfileData::default();
        prof.set_target_module(Some("larp.exe"));
        let samples = prof.parse_str(&host_profile, BASE, 0x1000, 0x1080);
        assert_eq!(samples, 1);
        assert_eq!(prof.edges_matched, 2);

        let opts = BoltOptions {
            callgraph_hops: 2,
            ..BoltOptions::default()
        };
        let (out, report) = optimize_pe(&orig, &prof, &opts).expect("host optimize_pe");
        assert_eq!(report.moved_funcs, 3, "zero-sample callers 0x1010 and 0x1020 must be pulled in");
        assert_eq!(report.profile_edges_used, 2);
        assert!(report.ext_tsp_gain > 0.0);
        assert_eq!(verify_pe(&out, Some(report.source_hash.as_bytes())).unwrap(), 4);
    }
}
