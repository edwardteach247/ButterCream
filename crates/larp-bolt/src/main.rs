//! CLI frontend for `larp-bolt` (offline profile-guided PE32+ BOLT optimizer).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use larp_pe::ImageInfo;

#[derive(Parser, Debug)]
#[command(
    name = "larp-bolt",
    about = "Offline profile-guided PE32+ BOLT layout optimizer for ButterCream"
)]
struct Cli {
    /// Input retail PE32+ executable (`game_scarlett_master.exe`).
    #[arg(short, long)]
    input: PathBuf,

    /// Output BOLT-optimized PE32+ path (must differ from `--input`).
    #[arg(short, long)]
    output: PathBuf,

    /// One or more hot-address / LBR-edge profile CSV/text files (uProf, ETW/xperf, PerfView, or RVA,weight).
    #[arg(short, long, required = true)]
    profile: Vec<PathBuf>,

    /// Optional ButterCream repository root scanned to auto-pin every hook/recomp RVA.
    #[arg(long)]
    scan_src: Option<PathBuf>,

    /// Target `.texthot` packing budget in MiB (1..=16, default: 3; clamped to available code/padding).
    #[arg(long, default_value_t = larp_bolt::DEFAULT_HOT_BUDGET_MB)]
    hot_budget_mb: usize,

    /// Optional legacy budget override in KiB (overrides `--hot-budget-mb` when supplied).
    #[arg(long)]
    budget_kb: Option<usize>,

    /// Explicit hex runtime ASLR module base for subtracting from profiled VAs (e.g. `0x7ff6a1200000`).
    #[arg(long)]
    aslr_base: Option<String>,

    /// Explicit hex PE/runtime image base alias used when `--aslr-base` is not set.
    #[arg(long)]
    image_base: Option<String>,

    /// Static call-graph propagation hops from profiled seeds (default: 1).
    #[arg(long, default_value_t = 1)]
    hops: usize,

    /// Skip moving functions targeted by `.rdata`/`.data` `DIR64` pointers.
    #[arg(long, default_value_t = false)]
    skip_indirect: bool,

    /// Kept for backwards compatibility (indirect targets are enabled by default when retargeting `.rdata`).
    #[arg(long, default_value_t = false, hide = true)]
    include_indirect: bool,

    /// Disable rewriting `.rdata` `DIR64` vtable/function-pointer slots to point into `.texthot`.
    #[arg(long, default_value_t = false)]
    no_retarget_rdata: bool,

    /// Explicit target module name for profile matching (e.g. `larp.exe` when optimizing
    /// host `larp.exe`; omitted defaults to guest `larp-image-<hash>` / `game_scarlett_master.exe`).
    #[arg(long)]
    target_module: Option<String>,

    /// Re-read and verify `.pdata2` ordering, section bounds, and `BCBOLT01` provenance after writing `--output`.
    #[arg(long, default_value_t = false)]
    verify: bool,
}

fn parse_optional_base(flag: &str, raw: Option<&str>) -> Result<Option<u64>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let val = larp_bolt::profile::parse_hex_u64(s)
        .ok_or_else(|| anyhow::anyhow!("invalid hex address for {flag}: '{s}'"))?;
    Ok(Some(val))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let in_abs = std::fs::canonicalize(&cli.input)
        .with_context(|| format!("resolving {}", cli.input.display()))?;
    if cli.output.exists() {
        let out_abs = std::fs::canonicalize(&cli.output)
            .with_context(|| format!("resolving {}", cli.output.display()))?;
        if in_abs == out_abs {
            bail!(
                "refusing to overwrite input PE '{}' in place; specify a distinct --output path",
                cli.input.display()
            );
        }
    }

    let original = std::fs::read(&cli.input)
        .with_context(|| format!("reading {}", cli.input.display()))?;
    let source_hash = blake3::hash(&original);
    let source_hash_hex = source_hash.to_hex();
    let info = ImageInfo::parse(&original)?;
    let text = info
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".text"))
        .ok_or_else(|| anyhow::anyhow!("input PE has no .text section"))?;
    let text_start = text.rva;
    let text_len = text.virtual_size.min(text.file_size);
    let text_end = text.rva.saturating_add(text_len);

    let aslr_override = match parse_optional_base("--aslr-base", cli.aslr_base.as_deref())? {
        Some(v) => Some(v),
        None => parse_optional_base("--image-base", cli.image_base.as_deref())?,
    };

    let mut prof = larp_bolt::profile::ProfileData::default();
    if let Some(target_mod) = cli.target_module.as_deref() {
        prof.set_target_module(Some(target_mod));
        println!("target module  {target_mod}");
    } else {
        prof.set_expected_module_hash(Some(&source_hash_hex[..16]));
    }
    for path in &cli.profile {
        let prev_edges = prof.edges_matched;
        let matched = prof.load_file_with_base(
            path,
            info.image_base,
            aslr_override,
            text_start,
            text_end,
        )?;
        let added_edges = prof.edges_matched - prev_edges;
        println!(
            "profile        {} ({matched} .text samples, {added_edges} call edges matched)",
            path.display()
        );
    }
    if let Some(base) = prof.detected_base {
        if prof.base_inferred {
            eprintln!(
                "warning: inferred ASLR base {base:#x} from minimum VA; pass --aslr-base <hex> for exact rebasing"
            );
        } else {
            println!("profile base   {base:#x} (PE ImageBase {:#x})", info.image_base);
        }
    }

    let avail_code = (text_len as usize).next_multiple_of(16);
    let budget_bytes = if let Some(kb) = cli.budget_kb {
        (kb.max(64) << 10)
            .min(larp_bolt::MAX_HOT_BUDGET_BYTES)
            .min(avail_code)
    } else {
        let clamped_mb = cli
            .hot_budget_mb
            .clamp(larp_bolt::MIN_HOT_BUDGET_MB, larp_bolt::MAX_HOT_BUDGET_MB);
        if clamped_mb != cli.hot_budget_mb {
            eprintln!(
                "warning: --hot-budget-mb {} clamped to {clamped_mb} (allowed {}..={})",
                cli.hot_budget_mb,
                larp_bolt::MIN_HOT_BUDGET_MB,
                larp_bolt::MAX_HOT_BUDGET_MB
            );
        }
        larp_bolt::clamp_hot_budget_bytes(cli.hot_budget_mb, avail_code)
    };
    let skip_indirect_targets = cli.skip_indirect && !cli.include_indirect;

    let opts = larp_bolt::BoltOptions {
        budget_bytes,
        scan_src: cli.scan_src.as_deref(),
        extra_pinned: Vec::new(),
        callgraph_hops: cli.hops,
        skip_indirect_targets,
        retarget_rdata_vtable: !cli.no_retarget_rdata,
    };

    let (optimized, report) = larp_bolt::optimize_pe(&original, &prof, &opts)?;
    if let Some(parent) = cli.output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&cli.output, &optimized)
        .with_context(|| format!("writing {}", cli.output.display()))?;

    if cli.verify {
        let disk_bytes = std::fs::read(&cli.output)
            .with_context(|| format!("re-reading {} for --verify", cli.output.display()))?;
        let entries = larp_bolt::verify_pe(&disk_bytes, Some(report.source_hash.as_bytes()))?;
        println!("verify         OK ({entries} .pdata2 entries, BCBOLT01 hash verified)");
    }

    println!("source hash    {}", report.source_hash.to_hex());
    println!("pdata funcs    {}", report.total_pdata_funcs);
    println!(
        "pinned funcs   {} (indirect skipped: {})",
        report.pinned_funcs, report.indirect_skipped
    );
    println!(
        "profile seeds  {} -> {} call-graph candidates ({} LBR edges used, ExtTSP {:.1})",
        report.seeded_funcs,
        report.expanded_candidates,
        report.profile_edges_used,
        report.ext_tsp_gain
    );
    println!(
        "moved funcs    {} (skipped {} unsafe, {} direct hot-to-hot edges, {} .text callers retargeted)",
        report.moved_funcs,
        report.skipped_unsafe,
        report.direct_hot_edges,
        report.retargeted_text_callsites
    );
    println!(
        "rdata dir64    {} retargeted ({} jump-table slots skipped)",
        report.retargeted_rdata_slots, report.skipped_jump_table_slots
    );
    println!(".pdata2 VA     {:#x} ({} entries verified)", report.pdata2_va, report.verified_pdata_entries);
    println!(
        ".texthot VA    {:#x} ({:.2} KiB / {:.2} MiB used of {:.2} MiB budget, 2 MiB-aligned)",
        report.hot_section_va,
        report.hot_bytes as f64 / 1024.0,
        report.hot_bytes as f64 / (1024.0 * 1024.0),
        report.effective_budget_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "output         {} ({:.2} MiB)",
        cli.output.display(),
        optimized.len() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
