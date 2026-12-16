//! Opt-in `LARP_WARM` startup warmup selector (default `all`, preserving
//! ButterCreme's full warmup):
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

use std::collections::{HashSet, VecDeque};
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

static OVER: AtomicBool = AtomicBool::new(false);
static HANDED_START: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when `p` should be deferred from startup warmup under
/// `LARP_WARM=used|used_only`. Always `false` under the default `WarmMode::All`.
pub(super) fn defers(p: &Arc<Pending>) -> bool {
    let mode = mode();
    if mode == WarmMode::All {
        return false;
    }
    if mode == WarmMode::Off {
        return true;
    }
    if p.computes() || p.keep_resident.load(Relaxed) || super::used_at_start().contains(p.key()) {
        if !p.computes() && !p.deferred.load(Relaxed) {
            note_drawn(p);
        }
        return false;
    }
    if !p.deferred.swap(true, Relaxed) && mode == WarmMode::Used {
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
    let room = (super::WORKERS.load(Relaxed) * 2).saturating_sub(waiting);
    if room > 0 {
        HANDED_START.fetch_add(hand(room), Relaxed);
    }
    true
}

pub(super) fn warm_over() {
    if mode() != WarmMode::Used || OVER.swap(true, Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-pipelines-later".into()).spawn(later_makes);
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "LARP_WARM=used: could not start menu background warmer");
    }
}

fn later_makes() {
    let mut world = WorldSampler::new();
    let mut tokens = 0u64;
    let rate = in_play_rate();
    loop {
        std::thread::sleep(Duration::from_millis(250));
        if crate::commit_pressure::play_warm_stopped() {
            tracing::info!("LARP_WARM=used: stopped deferred background warm under commit pressure");
            return;
        }
        world.tick();
        let ph = phase();
        if ph == Phase::Play {
            tokens = (tokens + rate).min(4 * rate.max(1));
        }
        let quiet = super::WAITING.load(Relaxed) == 0
            && super::IN_WAIT.load(Relaxed) == 0
            && !super::AT_PHASES.load(Relaxed)
            && ph != Phase::Start;
        if quiet {
            let n = match ph {
                Phase::Play => tokens / 4,
                _ => later_batch(),
            };
            let handed = if n > 0 { hand(n) } else { 0 };
            if ph == Phase::Play {
                tokens -= handed * 4;
            }
            if LATER.lock().unwrap_or_else(|e| e.into_inner()).left() == 0 {
                tracing::info!("LARP_WARM=used: all deferred pipelines handed to makers");
                return;
            }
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
}
