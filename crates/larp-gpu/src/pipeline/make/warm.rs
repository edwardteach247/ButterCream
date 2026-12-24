//! Opt-in `LARP_WARM` startup warmup selector (default `all`, preserving
//! ButterCream's full warmup):
//! - unset / `all`: warm every listed and created pipeline (zero extra threads).
//! - `0` / `off`: skip listed startup warmup.
//! - `used`: warm every compute pipeline and previously drawn graphics pipelines
//!   (`used-pipelines.txt`) first, then trickle the deferred graphics pipelines
//!   ordered by likelihood (state sibling -> pixel -> geometry -> other) only
//!   during `LARP_WARM_START_S` extra hold seconds and outside the world (menus,
//!   pauses, loading screens), never in gameplay unless `LARP_WARM_LATER_IN_PLAY`
//!   is set.
//! - `used_only`: warm compute + previously drawn graphics pipelines only; leave
//!   unseen pipelines to first draw.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Pending;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum WarmMode {
    All,
    Used,
    UsedOnly,
    Off,
}

/// Host GPU driver package version (from `vendor::at_device`), included in `stamp()`.
pub(crate) static DRIVER: AtomicU64 = AtomicU64::new(0);

/// Content-hash stamp of everything that affects shader/PSO translation:
/// translator sources, `by_hash` rules, env switches, `shader-replace/` files,
/// and GPU driver version. Used by `LARP_WARM=auto` (`shaders-ready.txt`).
fn stamp() -> Option<String> {
    let mut hash = blake3::Hasher::new();
    let rules = [
        include_str!("../../shader_cache.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/alike.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/batched_lane_reads.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/chosen_samplers.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/code.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/counted_views.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/defrag_scan.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/exchanged_adds.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/half_wave_lds.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/idle_lds_reads.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/no_vignette.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/ordered_views.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/own_barriers.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/rules.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/stripped_gone.rs"),
        include_str!("../../../../larp-shader/src/emit/by_hash/whole.rs"),
    ];
    for source in larp_shader::sources().iter().copied().chain(rules) {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    for name in larp_shader::SWITCHES.iter().copied().chain([
        "LARP_SAMPLER_ORDER",
        "LARP_SHADER_REPLACE",
        "LARP_SHADER_REPLACE_SKIP",
        "LARP_BVH_LIFT_PILOT",
        "LARP_MESH_FOLIAGE_REPLACE",
        "LARP_NO_VIGNETTE",
        "LARP_HDR_TONEMAP",
        "LARP_RT_POSITION_FETCH",
        "LARP_SM_6_10",
    ]) {
        hash.update(name.as_bytes());
        if let Some(value) = std::env::var_os(name) {
            hash.update(value.as_encoded_bytes());
        }
        hash.update(&[0]);
    }
    hash.update(&[u8::from(larp_shader::emit::f16_native_live())]);
    hash.update(&[u8::from(larp_shader::emit::host_native_float())]);
    hash.update(&[u8::from(larp_shader::emit::hpairs::level() == larp_shader::emit::hpairs::Level::On)]);
    if let Some(exits) = larp_shader::emit::structured_exits_key() {
        hash.update(exits.as_bytes());
    }
    if larp_shader::emit::dxc_opt_active()
        && let Some(fp) = larp_shader::emit::dxc_opt_fingerprint()
    {
        hash.update(&fp);
    }
    if !crate::shader_replace::switched_off()
        && let Ok(replacements) = crate::shader_replace::folder()
    {
        let mut files: Vec<(String, std::path::PathBuf)> = Vec::new();
        fn collect_dir(base: &std::path::Path, prefix: &str, out: &mut Vec<(String, std::path::PathBuf)>) {
            for entry in std::fs::read_dir(base).into_iter().flatten().flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
                if path.is_dir() {
                    collect_dir(&path, &rel, out);
                } else if path.is_file() {
                    out.push((rel, path));
                }
            }
        }
        collect_dir(&replacements, "", &mut files);
        files.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path) in files {
            hash.update(name.as_bytes());
            hash.update(&[0]);
            if let Ok(bytes) = std::fs::read(&path) {
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(blake3::hash(&bytes).as_bytes());
            }
        }
    }
    Some(format!("{} {}", hash.finalize().to_hex(), DRIVER.load(Relaxed)))
}

/// Permanently unbuildable creations (logged only; do not poison `LARP_WARM=auto`).
static FAILED: AtomicU64 = AtomicU64::new(0);
/// Transient/panicked/unwritten failures that MUST hold back `shaders-ready.txt`.
static UNSAVED: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(super) fn failed(n: u64) {
    FAILED.fetch_add(n, Relaxed);
}

pub(super) fn unsaved(n: u64) {
    UNSAVED.fetch_add(n, Relaxed);
}

fn marker() -> Option<std::path::PathBuf> {
    Some(std::path::PathBuf::from(std::env::var_os("LARP_CACHE_DIR")?).join("shaders-ready.txt"))
}

fn ready() -> bool {
    if !super::super::blobs::cache_present() {
        return false;
    }
    let made = marker().and_then(|path| std::fs::read_to_string(path).ok());
    made.is_some() && made == stamp()
}

/// Records `shaders-ready.txt` after a full startup warm completes cleanly and
/// the async blob writer flushes all queued entries (`03-gimzzy` `bc024de`).
pub(super) fn complete() {
    if mode() != WarmMode::All {
        return;
    }
    let unsaved = UNSAVED.load(Relaxed);
    let failed = FAILED.load(Relaxed);
    if unsaved > 0 {
        tracing::warn!(
            unsaved,
            failed,
            "warm: holding back shaders-ready.txt because some pipelines could not be saved"
        );
        return;
    }
    if failed > 0 {
        tracing::info!(
            failed,
            "warm: permanently unbuildable pipelines skipped; proceeding to flush shaders-ready.txt"
        );
    }
    if let (Some(path), Some(stamp)) = (marker(), stamp()) {
        super::super::blobs::finish_warm(path, stamp);
    }
}

fn parse_mode(raw: Option<&str>) -> WarmMode {
    match raw.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
        "" | "all" => WarmMode::All,
        "0" | "off" => WarmMode::Off,
        "used" => WarmMode::Used,
        "used_only" | "used-only" => WarmMode::UsedOnly,
        "auto" => {
            if ready() {
                WarmMode::UsedOnly
            } else {
                if let Some(path) = marker() {
                    let _ = std::fs::remove_file(path);
                }
                WarmMode::All
            }
        }
        other => {
            tracing::warn!(value = other, "LARP_WARM: expected all, auto, used, used_only, or 0/off; using all");
            WarmMode::All
        }
    }
}

pub(super) fn mode() -> WarmMode {
    static MODE: OnceLock<WarmMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = parse_mode(std::env::var("LARP_WARM").ok().as_deref());
        if matches!(asked, WarmMode::Used | WarmMode::UsedOnly) && super::used_at_start().is_empty() {
            tracing::warn!(
                asked = ?asked,
                "LARP_WARM: used-pipelines.txt is empty or missing; falling back to full startup warmup"
            );
            return WarmMode::All;
        }
        if asked != WarmMode::All {
            tracing::info!(
                mode = ?asked,
                used_listed = super::used_at_start().len(),
                start_extra_s = start_s(),
                later_in_play_per_s = in_play_rate(),
                "pipelines: LARP_WARM configured"
            );
        }
        asked
    })
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

fn start_s() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("LARP_WARM_START_S").map_or(30, |n| n.min(1800)))
}

fn later_batch() -> u64 {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    N.get_or_init(|| env_u64("LARP_WARM_LATER").map(|n| n.min(32)))
        .unwrap_or_else(|| (super::WORKERS.load(Relaxed) / 2).max(2))
}

fn in_play_rate() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| env_u64("LARP_WARM_LATER_IN_PLAY").map_or(0, |n| n.min(100)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Start,
    Menu,
    Play,
}

const WORLD_DRAWS: u64 = 500;
const OUT_OF_WORLD_S: u32 = 3;

/// Auto warm-startup worker boost (`V6-C2`): allows up to 24 active compile
/// workers while blobs are warm during startup hold, retiring permanently if
/// more than 8 uncached blobs compile, hold ends, or RAM/VRAM headroom drops.
/// `LARP_WARM_BOOST=0` disables it.
pub(super) const BOOST_MAX_WORKERS: usize = 24;
pub(super) const BOOST_MAX_UNCACHED: u64 = 8;
const BOOST_MIN_AVAIL_COMMIT: u64 = 6 << 30;
const BOOST_MIN_AVAIL_PHYS: u64 = 4 << 30;
const BOOST_COMPACT_MIN_AVAIL_COMMIT: u64 = 4 << 30;
const BOOST_COMPACT_MIN_AVAIL_PHYS: u64 = 2 << 30;
/// `14` matches `dstorage.rs` for nominal 16 GB RAM hosts after BIOS/iGPU
/// reservation because `make.rs` passes truncated `ullTotalPhys >> 30`
/// (`15` on standard 16 GB laptops, `14` with larger carve-out; `12` stays excluded).
const BOOST_COMPACT_MIN_TOTAL_RAM_GIB: u64 = 14;
const BOOST_MIN_AVAIL_VRAM: u64 = 1536 << 20;
const BOOST_MIN_AVAIL_VRAM_FLOOR: u64 = 384 << 20;
const BOOST_ULTRA_LOW_VRAM_BUDGET: u64 = 4608 << 20;
const BOOST_ULTRA_LOW_AVAIL_VRAM_FLOOR: u64 = 256 << 20;
const BOOST_ULTRA_LOW_AVAIL_VRAM_CAP: u64 = 512 << 20;

static BOOST_STARTED: AtomicBool = AtomicBool::new(false);
static BOOST_RETIRED: AtomicBool = AtomicBool::new(false);

fn min_avail_ram_for_boost(
    vram_budget: Option<u64>,
    total_ram_gib: Option<u64>,
    warm_replay_opt: bool,
) -> (u64, u64) {
    if warm_replay_opt
        && vram_budget.is_some_and(|b| b > 0 && b <= BOOST_ULTRA_LOW_VRAM_BUDGET)
        && total_ram_gib.is_some_and(|g| g >= BOOST_COMPACT_MIN_TOTAL_RAM_GIB)
    {
        (BOOST_COMPACT_MIN_AVAIL_COMMIT, BOOST_COMPACT_MIN_AVAIL_PHYS)
    } else {
        (BOOST_MIN_AVAIL_COMMIT, BOOST_MIN_AVAIL_PHYS)
    }
}

fn min_avail_vram_for_budget(budget: Option<u64>) -> u64 {
    match budget {
        Some(b) if b > 0 && b <= BOOST_ULTRA_LOW_VRAM_BUDGET => {
            (b / 8).clamp(BOOST_ULTRA_LOW_AVAIL_VRAM_FLOOR, BOOST_ULTRA_LOW_AVAIL_VRAM_CAP)
        }
        Some(b) if b > 0 => (b / 4).clamp(BOOST_MIN_AVAIL_VRAM_FLOOR, BOOST_MIN_AVAIL_VRAM),
        _ => BOOST_MIN_AVAIL_VRAM,
    }
}

fn boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_WARM_BOOST").is_none_or(|v| v != "0"))
}

#[cfg(test)]
fn boost_should_retire(
    started: bool,
    holding: bool,
    uncached_made: u64,
    headroom: Option<(u64, u64)>,
    avail_vram: Option<u64>,
    vram_budget: Option<u64>,
) -> (bool, Option<&'static str>) {
    boost_should_retire_for(
        started,
        holding,
        uncached_made,
        headroom,
        avail_vram,
        vram_budget,
        None,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn boost_should_retire_for(
    started: bool,
    holding: bool,
    uncached_made: u64,
    headroom: Option<(u64, u64)>,
    avail_vram: Option<u64>,
    vram_budget: Option<u64>,
    total_ram_gib: Option<u64>,
    cold_compile_gated: bool,
    warm_replay_opt: bool,
) -> (bool, Option<&'static str>) {
    if !cold_compile_gated && uncached_made > BOOST_MAX_UNCACHED {
        return (true, Some("more than 8 uncached blobs created"));
    }
    if !holding {
        return (
            started && !warm_replay_opt,
            started.then_some("startup hold ended"),
        );
    }
    let Some((avail_commit, avail_phys)) = headroom else {
        return (
            started && !cold_compile_gated,
            Some("memory headroom unavailable"),
        );
    };
    let (min_commit, min_phys) =
        min_avail_ram_for_boost(vram_budget, total_ram_gib, warm_replay_opt);
    if avail_commit < min_commit || avail_phys < min_phys {
        return (
            started && !cold_compile_gated,
            Some("RAM or commit headroom below safe floor"),
        );
    }
    let min_vram = min_avail_vram_for_budget(vram_budget);
    if let Some(vram) = avail_vram
        && vram < min_vram
    {
        return (
            started && !cold_compile_gated,
            Some("VRAM headroom below safe floor"),
        );
    }
    (false, None)
}

fn boost_target_for(base: usize, max_workers: usize, active: bool) -> usize {
    if !active {
        return base;
    }
    base.max(BOOST_MAX_WORKERS.min(max_workers)).min(max_workers)
}

pub(super) struct BoostDecision {
    pub(super) target: usize,
    pub(super) start: bool,
    pub(super) retire: bool,
    pub(super) reason: Option<&'static str>,
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_boost(
    base: usize,
    max_workers: usize,
    enabled: bool,
    started: bool,
    retired: bool,
    holding: bool,
    explicit_workers: bool,
    vendor_safe: bool,
    uncached_made: u64,
    headroom: Option<(u64, u64)>,
    avail_vram: Option<u64>,
    vram_budget: Option<u64>,
) -> BoostDecision {
    eval_boost_with_policy(
        base,
        max_workers,
        enabled,
        started,
        retired,
        holding,
        explicit_workers,
        vendor_safe,
        uncached_made,
        headroom,
        avail_vram,
        vram_budget,
        None,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_boost_with_policy(
    base: usize,
    max_workers: usize,
    enabled: bool,
    started: bool,
    retired: bool,
    holding: bool,
    explicit_workers: bool,
    vendor_safe: bool,
    uncached_made: u64,
    headroom: Option<(u64, u64)>,
    avail_vram: Option<u64>,
    vram_budget: Option<u64>,
    total_ram_gib: Option<u64>,
    cold_compile_gated: bool,
    warm_replay_opt: bool,
) -> BoostDecision {
    if !enabled || explicit_workers || !vendor_safe || retired {
        return BoostDecision { target: base, start: false, retire: false, reason: None };
    }
    let (retire, reason) = boost_should_retire_for(
        started,
        holding,
        uncached_made,
        headroom,
        avail_vram,
        vram_budget,
        total_ram_gib,
        cold_compile_gated,
        warm_replay_opt,
    );
    if let Some(reason) = reason {
        return BoostDecision { target: base, start: false, retire, reason: Some(reason) };
    }
    if !holding {
        return BoostDecision { target: base, start: false, retire: false, reason: None };
    }
    BoostDecision {
        target: boost_target_for(base, max_workers, true),
        start: !started,
        retire: false,
        reason: None,
    }
}

/// Returns the boosted active worker target during warm startup/phase hold when
/// enabled, on a non-AMD/non-Intel GPU, unretired, and within safe RAM/commit/VRAM
/// headroom; otherwise returns `base`. When `cold_compile_gated` is true, uncached
/// `create(None)` compiles are bounded separately to `<= 3` in `blobs.rs`, so
/// `uncached_made > 8` and transient window/headroom pauses do not permanently
/// retire warm replay boost.
#[allow(clippy::too_many_arguments)]
pub(super) fn boost_target(
    base: usize,
    max_workers: usize,
    holding: bool,
    explicit_workers: bool,
    vendor_safe: bool,
    uncached_made: u64,
    headroom: Option<(u64, u64)>,
    avail_vram: Option<u64>,
    vram_budget: Option<u64>,
    total_ram_gib: Option<u64>,
    cold_compile_gated: bool,
    warm_replay_opt: bool,
) -> usize {
    let decision = eval_boost_with_policy(
        base,
        max_workers,
        boost_enabled(),
        BOOST_STARTED.load(Relaxed),
        BOOST_RETIRED.load(Relaxed),
        holding,
        explicit_workers,
        vendor_safe,
        uncached_made,
        headroom,
        avail_vram,
        vram_budget,
        total_ram_gib,
        cold_compile_gated,
        warm_replay_opt,
    );
    if let Some(reason) = decision.reason {
        if decision.retire && !BOOST_RETIRED.swap(true, Relaxed) {
            tracing::info!(
                reason,
                uncached_made,
                base,
                avail_vram_mb = avail_vram.map(|v| v >> 20),
                min_avail_vram_mb = min_avail_vram_for_budget(vram_budget) >> 20,
                "warm boost: retired startup worker boost"
            );
        }
        return decision.target;
    }
    if decision.start && !BOOST_STARTED.swap(true, Relaxed) {
        let (min_commit, min_phys) =
            min_avail_ram_for_boost(vram_budget, total_ram_gib, warm_replay_opt);
        tracing::info!(
            target = decision.target,
            base,
            max_workers,
            cold_compile_gated,
            min_avail_commit_mb = min_commit >> 20,
            min_avail_phys_mb = min_phys >> 20,
            min_avail_vram_mb = min_avail_vram_for_budget(vram_budget) >> 20,
            "warm boost: enabled startup/phase worker boost"
        );
    }
    decision.target
}

static IN_WORLD: AtomicBool = AtomicBool::new(false);

fn phase() -> Phase {
    if super::HOLD.load(Relaxed) {
        Phase::Start
    } else if super::AT_PHASES.load(Relaxed) || !IN_WORLD.load(Relaxed) {
        Phase::Menu
    } else {
        Phase::Play
    }
}

struct WorldSampler {
    at: Instant,
    frame: u64,
    drawn: u64,
    under: u32,
}

impl WorldSampler {
    fn new() -> Self {
        Self { at: Instant::now(), frame: crate::frame::current(), drawn: crate::draw::drawn(), under: 0 }
    }

    fn tick(&mut self) {
        if self.at.elapsed() < Duration::from_secs(1) {
            return;
        }
        let (frame, drawn) = (crate::frame::current(), crate::draw::drawn());
        let frames = frame.saturating_sub(self.frame);
        let draws = drawn.saturating_sub(self.drawn);
        (self.at, self.frame, self.drawn) = (Instant::now(), frame, drawn);
        if frames > 0 && draws / frames >= WORLD_DRAWS {
            self.under = 0;
            IN_WORLD.store(true, Relaxed);
        } else {
            self.under += 1;
            if self.under >= OUT_OF_WORLD_S {
                IN_WORLD.store(false, Relaxed);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Sig {
    full: u64,
    geometry: u64,
    pixel: u64,
}

fn sig_of(p: &Pending) -> Sig {
    let fnv = |h: u64, s: &str| s.bytes().fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    const BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    let shaders = match &p.base {
        Some(base) => &base.shaders,
        None => &p.shaders,
    };
    let (mut full, mut geometry, mut pixel) = (BASIS, BASIS, 0);
    for s in shaders {
        full = fnv(fnv(full, s.stage), &s.hash);
        match s.stage {
            "pixel" => pixel = fnv(fnv(BASIS, s.stage), &s.hash),
            "compute" => {}
            _ => geometry = fnv(fnv(geometry, s.stage), &s.hash),
        }
    }
    Sig { full, geometry, pixel }
}

#[derive(Default)]
struct Drawn {
    full: HashSet<u64>,
    geometry: HashSet<u64>,
    pixel: HashSet<u64>,
}

static DRAWN: Mutex<Option<Drawn>> = Mutex::new(None);

fn note_drawn(p: &Pending) {
    let s = sig_of(p);
    let mut d = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Drawn::default);
    d.full.insert(s.full);
    d.geometry.insert(s.geometry);
    if s.pixel != 0 {
        d.pixel.insert(s.pixel);
    }
}

fn class_of(p: &Pending, d: &Drawn) -> usize {
    let s = sig_of(p);
    if d.full.contains(&s.full) {
        0
    } else if s.pixel != 0 && d.pixel.contains(&s.pixel) {
        1
    } else if d.geometry.contains(&s.geometry) {
        2
    } else {
        3
    }
}

struct Later {
    new: Vec<Arc<Pending>>,
    classed: [VecDeque<Arc<Pending>>; 4],
}

static LATER: Mutex<Later> =
    Mutex::new(Later { new: Vec::new(), classed: [const { VecDeque::new() }; 4] });

impl Later {
    fn class_new(&mut self) {
        if self.new.is_empty() {
            return;
        }
        let d = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
        let empty = Drawn::default();
        let d = d.as_ref().unwrap_or(&empty);
        for p in self.new.drain(..) {
            let c = class_of(&p, d);
            self.classed[c].push_back(p);
        }
    }

    fn pop(&mut self) -> Option<Arc<Pending>> {
        self.classed.iter_mut().find_map(VecDeque::pop_front)
    }

    fn left(&self) -> usize {
        self.new.len() + self.classed.iter().map(VecDeque::len).sum::<usize>()
    }
}

/// Free-RAM warmup gate (`W14C-7` / `W14C-12`, clean-room from `90-blackwall-core 6867a4b`):
/// pauses speculative/background warmup submissions when free commit or physical RAM
/// drops below safe floors (`3 GiB` commit / `2 GiB` RAM, hysteresis resume at `4.5 GiB` / `3 GiB`)
/// so 16 GB RAM PCs don't thrash the pagefile. Default ON; `LARP_WARM_RAM_GATE=0` disables.
const RAM_GATE_PAUSE_COMMIT: u64 = 3 << 30;
const RAM_GATE_PAUSE_PHYS: u64 = 2 << 30;
const RAM_GATE_RESUME_COMMIT: u64 = 9 << 29;
const RAM_GATE_RESUME_PHYS: u64 = 3 << 30;

static RAM_GATE_PAUSED: AtomicBool = AtomicBool::new(false);
static RAM_GATE_REFUSED: AtomicU64 = AtomicU64::new(0);
static RAM_GATE_SAMPLED: Mutex<Option<(Instant, bool)>> = Mutex::new(None);

fn ram_gate_enabled_for(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn ram_gate_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| ram_gate_enabled_for(std::env::var("LARP_WARM_RAM_GATE").ok().as_deref()))
}

fn ram_gate_next_paused(paused: bool, headroom: Option<(u64, u64)>) -> bool {
    let Some((avail_commit, avail_phys)) = headroom else {
        return paused;
    };
    if paused {
        !(avail_commit >= RAM_GATE_RESUME_COMMIT && avail_phys >= RAM_GATE_RESUME_PHYS)
    } else {
        avail_commit < RAM_GATE_PAUSE_COMMIT || avail_phys < RAM_GATE_PAUSE_PHYS
    }
}

pub(super) fn ram_gate_allows() -> bool {
    if !ram_gate_enabled() {
        return true;
    }
    if let Ok(mut guard) = RAM_GATE_SAMPLED.try_lock() {
        let stale = guard.is_none_or(|(at, _)| at.elapsed() >= Duration::from_millis(250));
        if stale {
            let headroom = super::memory_headroom();
            let prev = RAM_GATE_PAUSED.load(Relaxed);
            let next = ram_gate_next_paused(prev, headroom);
            if next != prev {
                RAM_GATE_PAUSED.store(next, Relaxed);
                let (commit_mb, phys_mb) = headroom.map_or((0, 0), |(c, p)| (c >> 20, p >> 20));
                if next {
                    tracing::warn!(
                        avail_commit_mb = commit_mb,
                        avail_phys_mb = phys_mb,
                        "warm ram gate: pausing speculative warmup below safe headroom (LARP_WARM_RAM_GATE=0 disables)"
                    );
                } else {
                    tracing::info!(
                        avail_commit_mb = commit_mb,
                        avail_phys_mb = phys_mb,
                        "warm ram gate: headroom recovered, resuming speculative warmup"
                    );
                }
            }
            *guard = Some((Instant::now(), !next));
            return !next;
        }
        return guard.is_some_and(|(_, ok)| ok);
    }
    !RAM_GATE_PAUSED.load(Relaxed)
}

#[inline]
pub(super) fn ram_gate_note_refused(n: u64) {
    RAM_GATE_REFUSED.fetch_add(n, Relaxed);
}

#[allow(dead_code)]
pub(super) fn ram_gate_refused() -> u64 {
    RAM_GATE_REFUSED.load(Relaxed)
}

/// Scales offline `precompile` worker cap cleanly on high-thread CPUs (`V7-A6` `#30`)
/// while honoring live free RAM/commit headroom (avoiding fixed `2x4` stalls on 24T laptops).
pub(super) fn precompile_worker_cap(
    logical: usize,
    ram_mib: Option<u64>,
    avail_headroom: Option<(u64, u64)>,
    offline: bool,
) -> usize {
    let base_ram = match ram_mib {
        Some(mib) => {
            let (reserve, per_w) = if offline { (3072u64, 400u64) } else { (5632u64, 512u64) };
            ((mib.saturating_sub(reserve) / per_w) as usize).clamp(2, 64)
        }
        None => 16,
    };
    let core_cap = logical.min(base_ram).clamp(2, 64);
    let Some((avail_commit, avail_phys)) = avail_headroom else {
        return core_cap;
    };
    const MIB: u64 = 1 << 20;
    let (res_phys, res_commit, per_w) = if offline {
        (1536u64, 2560u64, 320u64)
    } else {
        (2304u64, 3584u64, 384u64)
    };
    let by_phys = ((avail_phys / MIB).saturating_sub(res_phys) / per_w) as usize;
    let by_commit = ((avail_commit / MIB).saturating_sub(res_commit) / per_w) as usize;
    by_phys.min(by_commit).clamp(2, core_cap)
}

/// Bounded per-key store of deferred PSO build holders (`W14C-12`, clean-room from
/// `90-blackwall-core 6867a4b`). Only holders whose queue submission was accepted are
/// stored; a refused submission stores nothing so retries fall through to inline compile
/// instead of waiting forever on a holder no worker will fill.
pub(super) const DEFERRED_BUILDS_CAP: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DeferredBuildAction {
    TakeReady,
    Pending,
    CompileInline,
    Failed,
}

pub(super) fn decide_deferred_build(
    result_ready: bool,
    failed: bool,
    deferred_retry: bool,
    accepted: bool,
) -> DeferredBuildAction {
    if result_ready {
        return DeferredBuildAction::TakeReady;
    }
    if failed {
        return DeferredBuildAction::Failed;
    }
    if deferred_retry || accepted {
        DeferredBuildAction::Pending
    } else {
        DeferredBuildAction::CompileInline
    }
}

pub(super) struct DeferredBuilds {
    cap: usize,
    order: VecDeque<String>,
    entries: HashMap<String, Arc<Pending>>,
    evicted: u64,
}

impl DeferredBuilds {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            order: VecDeque::new(),
            entries: HashMap::new(),
            evicted: 0,
        }
    }

    pub(super) fn find(&self, key: &str) -> Option<Arc<Pending>> {
        self.entries.get(key).cloned()
    }

    /// Keeps `holder` under `key` only when `accepted` is true (i.e. this call's
    /// queue submission was accepted by the worker pool).
    pub(super) fn keep_if_accepted(&mut self, key: &str, holder: Arc<Pending>, accepted: bool) -> bool {
        if !accepted {
            return false;
        }
        if self.entries.contains_key(key) {
            self.entries.insert(key.to_owned(), holder);
            return true;
        }
        while self.entries.len() >= self.cap {
            if let Some(oldest) = self.order.pop_front()
                && self.entries.remove(&oldest).is_some()
            {
                self.evicted = self.evicted.saturating_add(1);
            }
        }
        let owned = key.to_owned();
        self.order.push_back(owned.clone());
        self.entries.insert(owned, holder);
        true
    }

    pub(super) fn take(&mut self, key: &str) -> Option<Arc<Pending>> {
        let removed = self.entries.remove(key)?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        Some(removed)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn evicted(&self) -> u64 {
        self.evicted
    }
}

pub(super) fn deferred_builds() -> &'static Mutex<DeferredBuilds> {
    static STORE: OnceLock<Mutex<DeferredBuilds>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(DeferredBuilds::new(DEFERRED_BUILDS_CAP)))
}

static OVER: AtomicBool = AtomicBool::new(false);
static HANDED_START: AtomicU64 = AtomicU64::new(0);

pub(super) fn defers_for(
    mode: WarmMode,
    is_compute: bool,
    keep_resident: bool,
    in_used_exact: bool,
) -> bool {
    match mode {
        WarmMode::All => false,
        WarmMode::Off => true,
        WarmMode::Used | WarmMode::UsedOnly => !(is_compute || keep_resident || in_used_exact),
    }
}

/// Returns `true` when `p` should be deferred from startup warmup under
/// `LARP_WARM=used|used_only`. Always `false` under the default `WarmMode::All`.
pub(super) fn defers(p: &Arc<Pending>) -> bool {
    let mode = mode();
    let is_compute = p.computes();
    let keep_resident = p.keep_resident.load(Relaxed);
    let in_used_exact = (mode == WarmMode::Used || mode == WarmMode::UsedOnly)
        && !is_compute
        && !keep_resident
        && super::used_at_start().contains(p.key());
    if !defers_for(mode, is_compute, keep_resident, in_used_exact) {
        if mode != WarmMode::All && !is_compute && !p.deferred.load(Relaxed) {
            note_drawn(p);
        }
        return false;
    }
    if mode != WarmMode::Off && !p.deferred.swap(true, Relaxed) && mode == WarmMode::Used {
        LATER.lock().unwrap_or_else(|e| e.into_inner()).new.push(p.clone());
    }
    true
}

pub(super) fn note_ask(p: &Pending) {
    if p.deferred.load(Relaxed) && mode() == WarmMode::Used {
        note_drawn(p);
    }
}

fn hand(n: u64) -> u64 {
    let mut handed = 0;
    let mut later = LATER.lock().unwrap_or_else(|e| e.into_inner());
    later.class_new();
    while handed < n {
        let Some(p) = later.pop() else { break };
        if p.made.get().is_some()
            || p.warmed.load(Relaxed)
            || p.queue_state.load(Relaxed) != super::NOT_QUEUED
            || super::super::skipped_shader(&p.shaders).is_some()
            || p.shaders.is_empty()
        {
            continue;
        }
        super::start(&p, super::QUEUED);
        handed += 1;
    }
    handed
}

pub(super) fn start_extra(ready: bool, waiting: u64) -> bool {
    static FROM: OnceLock<Instant> = OnceLock::new();
    static DONE: AtomicBool = AtomicBool::new(false);
    if mode() != WarmMode::Used || start_s() == 0 || DONE.load(Relaxed) {
        return false;
    }
    let from = match FROM.get() {
        Some(from) => *from,
        None if ready => *FROM.get_or_init(Instant::now),
        None => return false,
    };
    if from.elapsed() >= Duration::from_secs(start_s()) || LATER.lock().unwrap_or_else(|e| e.into_inner()).left() == 0 {
        DONE.store(true, Relaxed);
        tracing::info!(
            s = format_args!("{:.1}", from.elapsed().as_secs_f64()),
            handed = HANDED_START.load(Relaxed),
            "LARP_WARM=used: startup extra warm window complete"
        );
        return false;
    }
    if !ram_gate_allows() {
        ram_gate_note_refused(1);
        return true;
    }
    let room = (super::WORKERS.load(Relaxed) * 2).saturating_sub(waiting);
    if room > 0 {
        HANDED_START.fetch_add(hand(room), Relaxed);
    }
    true
}

struct LaterState {
    world: WorldSampler,
    tokens: u64,
    rate: u64,
}

impl LaterState {
    fn new() -> Self {
        Self {
            world: WorldSampler::new(),
            tokens: 0,
            rate: in_play_rate(),
        }
    }

    fn tick(&mut self) -> bool {
        if crate::commit_pressure::play_warm_stopped() {
            tracing::info!("LARP_WARM=used: stopped deferred background warm under commit pressure");
            return false;
        }
        if !ram_gate_allows() {
            ram_gate_note_refused(1);
            return true;
        }
        self.world.tick();
        let ph = phase();
        if ph == Phase::Play {
            self.tokens = (self.tokens + self.rate).min(4 * self.rate.max(1));
        }
        let quiet = super::WAITING.load(Relaxed) == 0
            && super::IN_WAIT.load(Relaxed) == 0
            && !super::AT_PHASES.load(Relaxed)
            && ph != Phase::Start;
        if quiet {
            let n = match ph {
                Phase::Play => self.tokens / 4,
                _ => later_batch(),
            };
            let handed = if n > 0 { hand(n) } else { 0 };
            if ph == Phase::Play {
                self.tokens -= handed * 4;
            }
            if LATER.lock().unwrap_or_else(|e| e.into_inner()).left() == 0 {
                tracing::info!("LARP_WARM=used: all deferred pipelines handed to makers");
                return false;
            }
        }
        true
    }
}

pub(super) fn warm_over() {
    if mode() != WarmMode::Used || OVER.swap(true, Relaxed) {
        return;
    }
    let mut state = LaterState::new();
    if crate::encode::global_pool::schedule_periodic(
        "larp-pipelines-later",
        Duration::from_millis(250),
        move || state.tick(),
    ) {
        crate::encode::global_pool::note_threads_avoided(1);
        tracing::info!("LARP_WARM=used: scheduled menu background warmer on shared TimerWheel");
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-pipelines-later".into()).spawn(later_makes);
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "LARP_WARM=used: could not start menu background warmer");
    }
}

fn later_makes() {
    let mut state = LaterState::new();
    loop {
        std::thread::sleep(Duration::from_millis(250));
        if !state.tick() {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_warm_modes() {
        assert_eq!(parse_mode(None), WarmMode::All);
        assert_eq!(parse_mode(Some("")), WarmMode::All);
        assert_eq!(parse_mode(Some("all")), WarmMode::All);
        assert_eq!(parse_mode(Some("0")), WarmMode::Off);
        assert_eq!(parse_mode(Some("off")), WarmMode::Off);
        assert_eq!(parse_mode(Some("used")), WarmMode::Used);
        assert_eq!(parse_mode(Some("used_only")), WarmMode::UsedOnly);
    }

    #[test]
    fn warm_boost_scales_to_24_and_retires_on_uncached_or_low_headroom() {
        let ok_ram = Some((10 << 30, 8 << 30));
        let ok_vram = Some(4 << 30);
        assert_eq!(boost_should_retire(false, false, 0, ok_ram, ok_vram, None), (false, None));
        assert!(boost_should_retire(true, false, 0, ok_ram, ok_vram, None).0);
        assert_eq!(boost_should_retire(false, true, 8, ok_ram, ok_vram, None), (false, None));
        assert!(boost_should_retire(false, true, 9, ok_ram, ok_vram, None).0);
        assert!(boost_should_retire(false, true, 0, Some((5 << 30, 8 << 30)), ok_vram, None).1.is_some());
        assert!(boost_should_retire(false, true, 0, Some((10 << 30, 3 << 30)), ok_vram, None).1.is_some());
        assert!(boost_should_retire(false, true, 0, ok_ram, Some(1024 << 20), None).1.is_some());
        assert_eq!(boost_target_for(8, 32, true), 24);
        assert_eq!(boost_target_for(8, 16, true), 16);
        assert_eq!(boost_target_for(8, 32, false), 8);
    }

    #[test]
    fn warm_boost_vram_floor_scales_proportionally_for_small_cards() {
        assert_eq!(min_avail_vram_for_budget(Some(1024 << 20)), 256 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(2564 << 20)), (2564 << 20) / 8);
        assert_eq!(min_avail_vram_for_budget(Some(2564 << 20)) >> 20, 320);
        assert_eq!(min_avail_vram_for_budget(Some(4096 << 20)), 512 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(4608 << 20)), 512 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(5120 << 20)), 1280 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(6144 << 20)), 1536 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(7162 << 20)), 1536 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(11264 << 20)), 1536 << 20);
        assert_eq!(min_avail_vram_for_budget(None), 1536 << 20);
        assert_eq!(min_avail_vram_for_budget(Some(0)), 1536 << 20);

        let ok_ram = Some((10 << 30, 8 << 30));
        // 3 GB GTX 970M (budget = 2,564 MiB -> floor = 320 MiB): stays active at 542 MiB, retires at 300 MiB.
        assert_eq!(
            boost_should_retire(true, true, 0, ok_ram, Some(542 << 20), Some(2564 << 20)),
            (false, None)
        );
        assert_eq!(
            boost_should_retire(true, true, 0, ok_ram, Some(300 << 20), Some(2564 << 20)),
            (true, Some("VRAM headroom below safe floor"))
        );
        // 4 GB card (budget = 4,096 MiB -> floor = 512 MiB).
        assert_eq!(
            boost_should_retire(true, true, 0, ok_ram, Some(512 << 20), Some(4096 << 20)),
            (false, None)
        );
        assert_eq!(
            boost_should_retire(true, true, 0, ok_ram, Some(500 << 20), Some(4096 << 20)),
            (true, Some("VRAM headroom below safe floor"))
        );
        // 8 GB / 12 GB cards keep the exact 1,536 MiB floor.
        assert_eq!(
            boost_should_retire(true, true, 0, ok_ram, Some(1500 << 20), Some(11264 << 20)),
            (true, Some("VRAM headroom below safe floor"))
        );
    }

    #[test]
    fn ram_gate_hysteresis_and_env_toggle() {
        assert!(ram_gate_enabled_for(None));
        assert!(ram_gate_enabled_for(Some("1")));
        assert!(!ram_gate_enabled_for(Some("0")));
        assert!(!ram_gate_enabled_for(Some("off")));

        // Healthy stays unpaused.
        assert!(!ram_gate_next_paused(false, Some((8 << 30, 6 << 30))));
        // Below pause floor trips pause.
        assert!(ram_gate_next_paused(false, Some((2 << 30, 6 << 30))));
        assert!(ram_gate_next_paused(false, Some((8 << 30, 1 << 30))));
        // Hysteresis deadband keeps paused until BOTH resume floors are cleared.
        assert!(ram_gate_next_paused(true, Some((4 << 30, 4 << 30))));
        assert!(ram_gate_next_paused(true, Some((6 << 30, 2 << 30))));
        assert!(!ram_gate_next_paused(true, Some((5 << 30, 4 << 30))));
        // Missing sample keeps current state.
        assert!(ram_gate_next_paused(true, None));
        assert!(!ram_gate_next_paused(false, None));
    }

    #[test]
    fn deferred_builds_verdict_and_accepted_only_eviction() {
        assert_eq!(decide_deferred_build(true, false, false, false), DeferredBuildAction::TakeReady);
        assert_eq!(decide_deferred_build(false, true, true, false), DeferredBuildAction::Failed);
        assert_eq!(decide_deferred_build(false, false, false, true), DeferredBuildAction::Pending);
        assert_eq!(decide_deferred_build(false, false, true, false), DeferredBuildAction::Pending);
        assert_eq!(decide_deferred_build(false, false, false, false), DeferredBuildAction::CompileInline);

        let a = Arc::new(Pending::new(Vec::new(), None));
        let b = Arc::new(Pending::new(Vec::new(), None));
        let mut store = DeferredBuilds::new(1);
        // Refused submission must NEVER keep a holder.
        assert!(!store.keep_if_accepted("k1", a.clone(), false));
        assert_eq!(store.len(), 0);
        // Accepted submission is stored and can be found/evicted.
        assert!(store.keep_if_accepted("k1", a.clone(), true));
        assert!(store.find("k1").is_some());
        assert!(store.keep_if_accepted("k2", b.clone(), true));
        assert_eq!(store.len(), 1);
        assert_eq!(store.evicted(), 1);
        assert!(store.find("k1").is_none());
        // Retry of evicted key whose fresh submission was refused stores nothing.
        assert!(!store.keep_if_accepted("k1", a, false));
        assert!(store.find("k1").is_none());
        assert!(store.take("k2").is_some());
        assert_eq!(store.len(), 0);
    }

    #[test]
    fn precompile_worker_cap_scales_on_24t_and_respects_free_ram() {
        // 24T, 32 GiB RAM, healthy headroom -> scales far above 2x4 (=8)!
        assert_eq!(
            precompile_worker_cap(24, Some(32 * 1024), Some((24 << 30, 20 << 30)), true),
            24
        );
        // 24T, 16 GiB RAM, healthy headroom -> scales cleanly without 2x4 bottleneck.
        assert!(precompile_worker_cap(24, Some(16 * 1024), Some((12 << 30, 10 << 30)), true) >= 16);
        // Tight free RAM clamps workers down safely instead of thrashing pagefile.
        assert_eq!(
            precompile_worker_cap(24, Some(16 * 1024), Some((4 << 30, 2200 << 20)), true),
            2
        );
    }

    #[test]
    fn warm_boost_compact_laptop_and_gated_replay_policy() {
        // <= 4.5 GiB VRAM laptop with >= 16 GiB RAM stays boosted at 2 GiB free phys / 4 GiB commit.
        let tight_laptop_ram = Some((4 << 30, 2 << 30));
        let ok_970m_vram = Some(900 << 20);
        let budget_970m = Some(2564 << 20);
        let d_970m = eval_boost_with_policy(
            3, 8, true, false, false, true, false, true, 0, tight_laptop_ram, ok_970m_vram, budget_970m, Some(24), true, true,
        );
        assert_eq!(d_970m.target, 8);
        assert!(d_970m.start && !d_970m.retire);

        // Nominal 16 GB host reporting truncated 15/14 GiB qualifies for compact floor.
        for ram_gib in [14, 15] {
            let d_16g = eval_boost_with_policy(
                3, 8, true, false, false, true, false, true, 0, tight_laptop_ram, ok_970m_vram, budget_970m, Some(ram_gib), true, true,
            );
            assert_eq!(d_16g.target, 8, "ram_gib={ram_gib} should unlock compact laptop boost");
            assert!(d_16g.start && !d_16g.retire);
        }
        // Same headroom without >= 14 GiB usable system RAM or on > 4.5 GiB card keeps strict 6 GiB / 4 GiB floor.
        let d_low_sys = eval_boost_with_policy(
            3, 8, true, true, false, true, false, true, 0, tight_laptop_ram, ok_970m_vram, budget_970m, Some(12), true, true,
        );
        assert_eq!(d_low_sys.target, 3);
        assert!(!d_low_sys.retire);
        let d_big_vram = eval_boost_with_policy(
            3, 16, true, true, false, true, false, true, 0, tight_laptop_ram, Some(4 << 30), Some(7162 << 20), Some(32), true, true,
        );
        assert_eq!(d_big_vram.target, 3);
        assert!(!d_big_vram.retire);

        // Gated cold compiles (<= 3 in blobs.rs) do NOT retire boost on uncached_made > 8.
        let d_uncached = eval_boost_with_policy(
            3, 16, true, true, false, true, false, true, 64, Some((10 << 30, 8 << 30)), Some(4 << 30), Some(7162 << 20), Some(32), true, true,
        );
        assert_eq!(d_uncached.target, 16);
        assert!(!d_uncached.retire);

        // Leaving HOLD with warm_replay_opt=true pauses (does NOT permanently retire), so AT_PHASES re-boosts.
        let d_gap = eval_boost_with_policy(
            3, 16, true, true, false, false, false, true, 0, Some((10 << 30, 8 << 30)), Some(4 << 30), Some(7162 << 20), Some(32), true, true,
        );
        assert_eq!(d_gap.target, 3);
        assert!(!d_gap.retire);

        // Legacy kill-switch (warm_replay_opt=false, cold_compile_gated=false) retains permanent retirement.
        let d_legacy_gap = eval_boost_with_policy(
            3, 16, true, true, false, false, false, true, 0, Some((10 << 30, 8 << 30)), Some(4 << 30), Some(7162 << 20), Some(32), false, false,
        );
        assert_eq!(d_legacy_gap.target, 3);
        assert!(d_legacy_gap.retire);
        let d_legacy_uncached = eval_boost_with_policy(
            3, 16, true, true, false, true, false, true, 9, Some((10 << 30, 8 << 30)), Some(4 << 30), Some(7162 << 20), Some(32), false, false,
        );
        assert!(d_legacy_uncached.retire);
    }

    #[test]
    fn defers_for_used_only_defers_non_drawn_siblings_and_keeps_used_exact() {
        // Non-drawn sibling (not compute, not keep_resident, not in used_exact).
        assert!(defers_for(WarmMode::UsedOnly, false, false, false));
        assert!(defers_for(WarmMode::Used, false, false, false));
        // `used_exact` entries stay blocking HOLD whether matched via keep_resident or key set.
        assert!(!defers_for(WarmMode::UsedOnly, false, true, false));
        assert!(!defers_for(WarmMode::UsedOnly, false, false, true));
        // Compute is routed separately by `opening::should_defer_compute_to_bg`.
        assert!(!defers_for(WarmMode::UsedOnly, true, false, false));
        // WarmMode::All never defers; WarmMode::Off always defers.
        assert!(!defers_for(WarmMode::All, false, false, false));
        assert!(defers_for(WarmMode::Off, false, true, true));
    }
}
