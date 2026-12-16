//! CLI frontend for `larp-bolt` (offline profile-guided PE32+ BOLT optimizer).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use larp_pe::ImageInfo;

#[derive(Parser, Debug)]
#[command(
    name = "larp-bolt",
    about = "Offline profile-guided PE32+ BOLT layout optimizer for ButterCreme-FullNative"
)]
struct Cli {
    /// Input retail PE32+ executable (`game_scarlett_master.exe`).
    #[arg(short, long)]
    input: PathBuf,

    /// Output BOLT-optimized PE32+ path (e.g. `<cache>/images/larp-bolt-<hash16>.exe`).
    #[arg(short, long)]
    output: PathBuf,

    /// One or more hot-address profile CSV/text files (AMD uProf report.csv or RVA,weight).
    #[arg(short, long, required = true)]
    profile: Vec<PathBuf>,

    /// Optional ButterCreme repository root scanned to auto-pin every hook/recomp RVA.
    #[arg(long)]
    scan_src: Option<PathBuf>,

    /// Target `.texthot` code packing budget in KiB (default: 1536 KiB = fits inside 1x 2 MiB huge page & Zen 4 L2 iTLB).
    #[arg(long, default_value_t = 1536)]
    budget_kb: usize,

    /// Static call-graph propagation hops from profiled seeds (default: 1).
    #[arg(long, default_value_t = 1)]
    hops: usize,

    /// Allow moving functions targeted by `.rdata`/`.data` vtable/callback `DIR64` pointers
    /// (default skips indirect targets so zero virtual calls ever bounce through `E9` stubs).
    #[arg(long, default_value_t = false)]
    include_indirect: bool,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let original = std::fs::read(&cli.input)
        .with_context(|| format!("reading {}", cli.input.display()))?;
    let info = ImageInfo::parse(&original)?;
    let text = info
        .sections
        .iter()
        .find(|s| s.name.eq_ignore_ascii_case(".text"))
        .ok_or_else(|| anyhow::anyhow!("input PE has no .text section"))?;
    let text_start = text.rva;
    let text_end = text.rva.saturating_add(text.virtual_size.min(text.file_size));

    let mut prof = larp_bolt::profile::ProfileData::default();
    for path in &cli.profile {
        let matched = prof.load_file(path, info.image_base, text_start, text_end)?;
        println!(
            "profile        {} ({matched} .text samples matched)",
            path.display()
        );
    }

    let opts = larp_bolt::BoltOptions {
        budget_bytes: cli.budget_kb.max(64) << 10,
        scan_src: cli.scan_src.as_deref(),
        extra_pinned: Vec::new(),
        callgraph_hops: cli.hops,
        skip_indirect_targets: !cli.include_indirect,
    };

    let (optimized, report) = larp_bolt::optimize_pe(&original, &prof, &opts)?;
    if let Some(parent) = cli.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&cli.output, &optimized)
        .with_context(|| format!("writing {}", cli.output.display()))?;

    println!("source hash    {}", report.source_hash.to_hex());
    println!("pdata funcs    {}", report.total_pdata_funcs);
    println!(
        "pinned funcs   {} (indirect vtable skipped: {})",
        report.pinned_funcs, report.indirect_skipped
    );
    println!(
        "profile seeds  {} -> {} call-graph candidates",
        report.seeded_funcs, report.expanded_candidates
    );
    println!(
        "moved funcs    {} (skipped {} unsafe, {} direct hot-to-hot edges, {} .text callers retargeted)",
        report.moved_funcs,
        report.skipped_unsafe,
        report.direct_hot_edges,
        report.retargeted_text_callsites
    );
    println!(
        ".pdata2 VA     {:#x}",
        report.pdata2_va
    );
    println!(
        ".texthot VA    {:#x} ({:.2} KiB / {:.2} MiB, 2 MiB-aligned)",
        report.hot_section_va,
        report.hot_bytes as f64 / 1024.0,
        report.hot_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "output         {} ({:.2} MiB)",
        cli.output.display(),
        optimized.len() as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}
