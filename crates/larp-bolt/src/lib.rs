//! Offline profile-guided PE32+ BOLT binary layout optimizer (`V3-2.5`).
//!
//! Consumes `Tour-Explosion` AMD uProf / ETW hot-address profiles, maps samples to
//! `.pdata` `RUNTIME_FUNCTION`s, expands the hot working set along static direct
//! call-graph edges (HFSort / C3 chain clustering), packs the ~2–6 MiB hot working
//! set into a 2 MiB-aligned `.texthot` section with direct hot-to-hot call
//! retargeting and 5-byte `E9 rel32` stubs at original RVAs (preserving 100% of
//! vtables & indirect callers), emits a strictly sorted `.pdata2` unwind table, and
//! appends a `BCBOLT01` provenance footer verified by `apps/larp/src/run.rs`.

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

/// Options controlling offline BOLT hot-code layout.
#[derive(Debug, Clone)]
pub struct BoltOptions<'a> {
    /// Maximum packed `.texthot` size in bytes (default: 1536 KiB = fits inside 1 × 2 MiB huge page
    /// AND within Zen 4's 512-entry 4 KiB L2 iTLB).
    pub budget_bytes: usize,
    /// Optional ButterCreme repository root scanned to auto-pin every RVA touched by hooks.
    pub scan_src: Option<&'a Path>,
    /// Optional explicit extra RVAs to keep pinned in place.
    pub extra_pinned: Vec<u32>,
    /// Maximum call-graph propagation hops from profiled seed functions (default: 1).
    pub callgraph_hops: usize,
    /// Skip moving functions targeted by `.rdata`/`.data` `DIR64` relocations (vtables /
    /// function pointers) so 0 indirect calls ever bounce through `E9` stubs in old `.text`.
    pub skip_indirect_targets: bool,
}

impl Default for BoltOptions<'_> {
    fn default() -> Self {
        Self {
            budget_bytes: 1536 << 10,
            scan_src: None,
            extra_pinned: Vec::new(),
            callgraph_hops: 1,
            skip_indirect_targets: true,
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
    pub pdata2_va: u32,
    pub hot_section_va: u32,
    pub direct_hot_edges: usize,
    pub retargeted_text_callsites: usize,
}

/// Reads and validates the `BCBOLT01` provenance footer from a BOLT-optimized PE.
pub fn read_provenance(pe: &[u8]) -> Option<BoltProvenance> {
    BoltProvenance::from_pe_bytes(pe)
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
    let text_code = &original[text_file_off..text_file_off + text_len as usize];

    let funcs = pdata::parse_pdata(original, &info)?;
    let total_pdata_funcs = funcs.len();

    let pinned_funcs = pinned::collect_pinned_functions(
        original,
        &info,
        &funcs,
        text_rva,
        text_len,
        opts.scan_src,
        &opts.extra_pinned,
    )?;
    let indirect_targets = if opts.skip_indirect_targets {
        pinned::collect_indirect_text_targets(original, &info, text_rva, text_end)
    } else {
        HashSet::new()
    };

    // Step 1: Aggregate sample weights per containing `.pdata` function.
    let mut scores: HashMap<usize, f64> = HashMap::new();
    for (&rva, &weight) in &profile_data.samples {
        if let Some(fidx) = pdata::find_function(&funcs, rva) {
            *scores.entry(fidx).or_insert(0.0) += weight;
        }
    }
    let seeded_funcs = scores.len();
    if seeded_funcs == 0 {
        bail!("profile matched 0 functions inside .text ({text_rva:#x}..{text_end:#x})");
    }

    // Step 2: Expand candidate set along static direct call-graph edges (HFSort/C3)
    // and analyze every candidate function with `iced-x86`.
    let mut analyzed: HashMap<usize, rewrite::AnalyzedFunction> = HashMap::new();
    let mut edges: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    let mut mid_targets: HashSet<u32> = HashSet::new();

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
            let mut weighted: Vec<(usize, f64)> = Vec::with_capacity(callee_edges.len());
            for (cidx, count) in callee_edges {
                let edge_w = caller_score * (count as f64) / out_deg;
                weighted.push((cidx, edge_w));
                if hop < opts.callgraph_hops && edge_w > 0.0 {
                    // Decay propagation by 0.30x per hop, favoring compact hot helpers.
                    let size_bonus = (256.0 / (f64::from(funcs[cidx].size()).max(64.0))).min(2.0);
                    let prop = edge_w * 0.30 * size_bonus;
                    let entry = scores.entry(cidx).or_insert(0.0);
                    if *entry == 0.0 {
                        next_frontier.push(cidx);
                    }
                    *entry += prop;
                }
            }
            weighted.sort_by(|x, y| y.1.total_cmp(&x.1));
            edges.insert(fidx, weighted);
            analyzed.insert(fidx, a);
        }
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }

    // Any function jumped into mid-body by another function is disqualified for 100% safety.
    let mut mid_disqualified: HashSet<usize> = HashSet::new();
    for trva in mid_targets {
        if let Some(idx) = pdata::find_function(&funcs, trva)
            && funcs[idx].begin_rva != trva
        {
            mid_disqualified.insert(idx);
        }
    }

    // Step 3: Rank all movable, unpinned candidates by heat density (`score / size^0.75`)
    // and cluster them in HFSort / C3 call-chain order! Skipping `.rdata`/`.data` vtable
    // indirect targets (when `skip_indirect_targets` is enabled) ensures 0 virtual calls
    // ever bounce through `E9` stubs in old `.text`.
    let mut indirect_skipped = 0usize;
    let mut ranked: Vec<(usize, f64)> = scores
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
            let sz_norm = (f64::from(funcs[fidx].size()).max(64.0)).powf(0.75);
            Some((fidx, score / sz_norm))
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
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let eligible_set: HashSet<usize> = ranked.iter().map(|&(idx, _)| idx).collect();
    let mut placed: HashSet<usize> = HashSet::with_capacity(ranked.len());
    let mut ordered: Vec<usize> = Vec::with_capacity(ranked.len());
    let mut used_bytes = 0usize;

    // Greedy C3 / HFSort chain packing: place hottest unplaced root, then follow its
    // hottest unplaced direct callee chain so caller+callee share L1i cache lines / pages!
    for &(seed_idx, _) in &ranked {
        if placed.contains(&seed_idx) {
            continue;
        }
        let mut cur = seed_idx;
        let mut chain_len = 0usize;
        loop {
            let aligned_sz = align_up(funcs[cur].size() as usize, 16);
            if used_bytes + aligned_sz > opts.budget_bytes {
                break;
            }
            placed.insert(cur);
            ordered.push(cur);
            used_bytes += aligned_sz;
            chain_len += 1;
            if chain_len >= 12 {
                break;
            }
            let next = edges.get(&cur).and_then(|list| {
                list.iter()
                    .find(|&&(callee, _)| eligible_set.contains(&callee) && !placed.contains(&callee))
                    .map(|&(callee, _)| callee)
            });
            match next {
                Some(n) => cur = n,
                None => break,
            }
        }
        if used_bytes >= opts.budget_bytes {
            break;
        }
    }

    if ordered.is_empty() {
        bail!("no safe unpinned functions could be selected for BOLT layout");
    }

    // Step 4: Plan `.pdata2` and 2 MiB-aligned `.texthot` VAs.
    // Note: total `.pdata2` entry count equals original count (each moved function replaces
    // its old entry with its new `.texthot` entry; 5-byte stub at old_begin is a leaf jmp).
    let pdata2_byte_len = (funcs.len() * 12) as u32;
    let opt_off = layout::optional_header_offset(original)
        .ok_or_else(|| anyhow::anyhow!("missing PE optional header"))?;
    let section_align = layout::read_u32(original, opt_off + 32).unwrap_or(0x1000);
    let (pdata2_va, hot_section_va) =
        pe_emit::plan_new_section_vas(&info, section_align, pdata2_byte_len);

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

        // Emit 5-byte `E9 rel32` stub at original `.text` RVA and poison dead tail.
        let slot_start = text_file_off + rel_in_text;
        rewrite::write_stub_and_poison_tail(
            &mut out_pe[slot_start..slot_start + sz],
            f.begin_rva,
            new_rva,
        )?;
    }

    // Step 5b: Retarget ALL direct `call rel32` / `jmp rel32` / `jcc rel32` callsites
    // inside unmoved, non-pinned `.text` functions so callers in `.text` jump directly
    // into `.texthot` with ZERO `E9` trampoline bounces or double iTLB/L1i misses!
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

    // Step 6: Build strictly sorted `.pdata2` table.
    let mut new_pdata: Vec<(u32, u32, u32)> = Vec::with_capacity(funcs.len());
    for (i, f) in funcs.iter().enumerate() {
        if let Some(&new_begin) = moved_map.get(&f.begin_rva) {
            let new_end = new_begin.saturating_add(f.size());
            new_pdata.push((new_begin, new_end, f.unwind_rva));
        } else {
            let _ = i;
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

    // Self-verify the emitted PE parses cleanly with `larp-pe`!
    let _verified = ImageInfo::parse(&final_pe)?;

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
            pdata2_va,
            hot_section_va,
            direct_hot_edges,
            retargeted_text_callsites,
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
