//! Modern painted F9 performance panels (Compact card + Full dashboard): the frame thread only
//! records frame times ([`frame`]); a low-priority worker thread (`larp-perf-panel`) paints the
//! active layout with Windows' own fonts (GDI), anti-aliased rounded progress bars, live G/Y/R
//! frame-time graph, and our procedural ButterCream Cupcake logo into a premultiplied RGBA strip
//! blended over the swapchain back buffer.

mod canvas;
mod full;
mod paint;
mod small;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use paint::{FullDetails, PanelKind, Snapshot};

/// How often the painted HUD refreshes (4 Hz gives silky frame-time graph & bar updates).
const EVERY: Duration = Duration::from_millis(250);
/// What the 1 % / 0.1 % lows are computed over.
const MINUTE_MS: f64 = 60_000.0;
/// Frames in the live frame-time graph history.
const GRAPH_FRAMES: usize = 120;
/// After the panel opens, frames are not counted toward lows for this long.
const WARM_MS: f64 = 2000.0;
/// Shortest interval a frame rate is computed over.
const MIN_RATE_MS: f64 = 100.0;
/// Bounded snapshot queue so bursts drop smoothly without growing unboundedly.
const WORKER_QUEUE_CAP: usize = 2;

/// Last output size seen by the overlay, packed as `width << 32 | height` (0 = unset).
static OUTPUT: AtomicU64 = AtomicU64::new(0);

/// Lightweight `GetProcessTimes` sampler for process CPU% (0..=100) without Toolhelp32 overhead.
#[derive(Default)]
struct CpuMeter {
    last_wall: Option<Instant>,
    last_cpu_100ns: u64,
    cached_pct: Option<f32>,
}

impl CpuMeter {
    fn sample(&mut self, now: Instant) -> Option<f32> {
        let cpu_100ns = current_process_cpu_100ns()?;
        let Some(prev_wall) = self.last_wall.replace(now) else {
            self.last_cpu_100ns = cpu_100ns;
            return None;
        };
        let wall_100ns = now.duration_since(prev_wall).as_nanos() as f64 / 100.0;
        let delta = cpu_100ns.saturating_sub(self.last_cpu_100ns) as f64;
        self.last_cpu_100ns = cpu_100ns;
        if wall_100ns < 50_000.0 {
            return self.cached_pct;
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        let pct = ((delta / wall_100ns) / cores * 100.0).clamp(0.0, 100.0) as f32;
        self.cached_pct = Some(pct);
        Some(pct)
    }
}

#[cfg(windows)]
fn current_process_cpu_100ns() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: current process pseudo-handle and initialized output structs.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    (ok != 0).then(|| {
        let k = (u64::from(kernel.dwHighDateTime) << 32) | u64::from(kernel.dwLowDateTime);
        let u = (u64::from(user.dwHighDateTime) << 32) | u64::from(user.dwLowDateTime);
        k.saturating_add(u)
    })
}

#[cfg(not(windows))]
fn current_process_cpu_100ns() -> Option<u64> {
    None
}

/// Frames recorded while either the compact or full painted F9 panel is shown.
struct Recorder {
    start: Instant,
    reset_epoch: u32,
    /// Recent frame times (ms, oldest first) for the live frame-time graph.
    graph: VecDeque<f32>,
    /// The last minute's counted frames: `(ended_ms_since_start, frame_ms)`.
    minute: VecDeque<(f64, f32)>,
    /// `(presents_at_last_paint, time_ms_at_last_paint, title_frames_since)`.
    counts: (u64, f64, u32),
    last_paint: f64,
    last_frame: Option<Instant>,
    /// Loading-state epoch and post-load 2 s warmup deadline.
    loading_epoch: u32,
    warmup_until: Option<Instant>,
    /// Excludes `>= 417 ms` OS/Alt-Tab/modal pauses + 3 settle frames from `minute`.
    pause_filter: super::perf::PauseFilter,
    /// Smoothed CPU frame time (ms, excluding present wait) from `larp_core::flight`.
    cpu_ms: Option<f32>,
    /// Lightweight `GetProcessTimes` CPU utilization meter.
    cpu_meter: CpuMeter,
    to_paint: Option<SyncSender<Snapshot>>,
}

fn try_submit_to(sender: &SyncSender<Snapshot>, frame: Snapshot) -> bool {
    match sender.try_send(frame) {
        Ok(()) | Err(TrySendError::Full(_)) => true,
        Err(TrySendError::Disconnected(_)) => false,
    }
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

fn kind_of(size: super::perf::Size) -> Option<PanelKind> {
    match size {
        super::perf::Size::Small => Some(PanelKind::Small),
        super::perf::Size::Full => Some(PanelKind::Full),
        super::perf::Size::Off | super::perf::Size::Medium => None,
    }
}

/// One of the title's frames reached the host's present while a painted F9 panel shows.
pub(super) fn frame(presents: u64) {
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kind) = kind_of(super::perf::size()) else {
        return;
    };
    super::threads::note_frame_heartbeat();
    let reset_epoch = super::perf::reset_epoch();
    let r = held.get_or_insert_with(|| Recorder {
        start: Instant::now(),
        reset_epoch,
        graph: VecDeque::with_capacity(GRAPH_FRAMES + 1),
        minute: VecDeque::new(),
        counts: (presents, 0.0, 0),
        last_paint: -1e9,
        last_frame: None,
        loading_epoch: super::perf::loading_epoch(),
        warmup_until: None,
        pause_filter: super::perf::PauseFilter::default(),
        cpu_ms: None,
        cpu_meter: CpuMeter::default(),
        to_paint: painter(),
    });
    if r.reset_epoch != reset_epoch {
        r.reset_epoch = reset_epoch;
        r.minute.clear();
        r.graph.clear();
        r.pause_filter.reset();
        r.last_frame = None;
        r.last_paint = -1e9;
    }
    let at = Instant::now();
    let loading = super::perf::is_loading()
        || (crate::frame::current() < 120 && crate::draw::is_quiet_frame());
    let epoch = super::perf::loading_epoch();
    if loading || epoch != r.loading_epoch {
        r.minute.clear();
        r.pause_filter.reset();
        r.last_frame = None;
        r.loading_epoch = epoch;
        r.warmup_until = if loading {
            None
        } else {
            Some(at + Duration::from_secs(2))
        };
        if loading {
            r.graph.clear();
            r.cpu_ms = None;
        }
    }
    let now = at.duration_since(r.start).as_secs_f64() * 1000.0;
    let ms = if loading {
        0.0
    } else {
        r.last_frame
            .replace(at)
            .map_or(0.0, |last| at.duration_since(last).as_secs_f32() * 1000.0)
    };
    r.counts.2 += 1;
    let warmup_active = r.warmup_until.is_some_and(|until| at < until);
    let warmed = !loading && now >= WARM_MS && !warmup_active;
    if ms > 0.0 && !loading {
        r.graph.push_back(ms);
        if r.graph.len() > GRAPH_FRAMES {
            r.graph.pop_front();
        }
        if let Some(cpu) = super::perf::cpu_frame_ms() {
            r.cpu_ms = Some(r.cpu_ms.map_or(cpu, |prev| prev * 0.8 + cpu * 0.2));
        }
        if warmed && r.pause_filter.accept(ms) {
            r.minute.push_back((now, ms));
            while r.minute.front().is_some_and(|f| now - f.0 > MINUTE_MS) {
                r.minute.pop_front();
            }
        }
    }
    if now - r.last_paint < EVERY.as_secs_f64() * 1000.0 || now - r.counts.1 < MIN_RATE_MS {
        return;
    }
    r.last_paint = now;
    let low_label = if loading {
        Some("loading")
    } else if warmup_active {
        Some("warmup")
    } else {
        None
    };
    let snapshot = r.snapshot(kind, at, now, presents, low_label);
    if r.to_paint.is_none() {
        r.to_paint = painter();
    }
    if let Some(sender) = r.to_paint.as_ref()
        && !try_submit_to(sender, snapshot)
    {
        r.to_paint = None;
    }
}

/// F9 or the menu changed the panel's size: keep recorded history when switching between
/// painted Compact and Full cards so the graph and lows transition seamlessly.
pub(super) fn sized(size: super::perf::Size) {
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    if kind_of(size).is_none() {
        *held = None;
    } else if let Some(r) = held.as_mut() {
        // Force immediate repaint for the new layout kind.
        r.last_paint = -1e9;
    }
    if size == super::perf::Size::Off {
        super::hide_corner();
    }
}

fn gpu_util_pct() -> Option<f32> {
    if let Some(share) = super::perf::busy_share() {
        return Some((share * 100.0).clamp(0.0, 100.0));
    }
    crate::gpustats::cached_busy_pct().map(|v| (v as f32).clamp(0.0, 100.0))
}

fn build_full_details(
    avg_fps: f32,
    avg_ms: f32,
    gpu_util_pct: Option<f32>,
    cpu_frame_ms: Option<f32>,
    cpu_proc_pct: &mut Option<f32>,
) -> FullDetails {
    let pal = super::palette();
    let vram = super::perf::cached_vram();
    let [made, loaded, making, waiting] = crate::pipeline::host_counts();
    let (copied_mb, prep_ms) = super::perf::meter_extras();
    let gpu_stats = crate::gpustats::snapshot();
    let fg = super::perf::fg_status();
    let upscaler_on = crate::dlss::on();
    let fg_label = super::perf::fg_detail_for(fg, upscaler_on, &pal);
    let latency = super::perf::latency_text(&pal);
    let shown = super::perf::shown_text(&pal);
    let mut top_threads = Vec::new();
    if let Some(cpu) = super::threads::figures(super::perf::full_painted_visible) {
        let total_cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let _ = super::corebusy::publish_thread_samples(
            cpu.top.iter().map(|t| (t.name.as_str(), t.percent)),
            total_cores,
        );
        if cpu_proc_pct.is_none() {
            *cpu_proc_pct = Some(cpu.process.clamp(0.0, 100.0));
        }
        for t in cpu.top.iter().take(2) {
            top_threads.push((t.name.clone(), t.percent));
        }
        if let Some(sub) = &cpu.submitter
            && !cpu.top.iter().take(2).any(|t| t.id == sub.id)
        {
            top_threads.push(("larp submit".to_owned(), sub.percent));
        }
    }
    let output_res = super::perf::effective_output_size();
    let (kind, sizes, scale) = crate::dlss::perf_scaling();
    let scaling = if kind == "Native" {
        ("Native".to_owned(), false)
    } else if sizes[0] > 0 && sizes[1] > 0 {
        let pct = if sizes[2] > 0 {
            (f64::from(sizes[0]) / f64::from(sizes[2]) * 100.0).round() as u32
        } else {
            (scale * 100.0).round() as u32
        };
        (format!("{kind} {pct}%"), true)
    } else {
        (format!("{kind} {:.0}%", scale * 100.0), true)
    };
    let ray_regen = crate::rr::active_backend().map(|rr_backend| {
        let (used, fell) = crate::rr::counts();
        let label = match rr_backend {
            crate::rr::Backend::FsrRr => "FSR-RR",
            crate::rr::Backend::WrongGpu => "WG-RR",
            _ => "RR",
        };
        if used > 0 {
            (format!("{label} ({used}f)"), true)
        } else if fell > 0 {
            (format!("{label} fb ({fell}f)"), false)
        } else {
            (format!("{label} armed"), false)
        }
    });
    let antilag = if crate::antilag::amd_card() || crate::antilag::panel_status().is_some() {
        use crate::antilag::State;
        Some(match crate::antilag::panel_status() {
            Some((State::On, paced)) => (format!("On ({paced})"), true),
            Some((State::Paused, _)) => ("Paused".to_owned(), false),
            Some((State::Unavailable, _)) => ("N/A".to_owned(), false),
            Some((State::Waiting, _)) => ("Waiting".to_owned(), false),
            None => ("Off".to_owned(), false),
        })
    } else {
        None
    };
    let show_advanced_vram = super::panels::shows(super::panels::Part::AdvancedInfo);
    let vram_target = vram.map_or(0, |g| crate::cardmem::figures().map_or(g[0][0], |f| f.target()));
    let (vram_pools, vram_free, vram_unnamed) = if show_advanced_vram && let Some(g) = vram {
        let a = crate::hostmem::now();
        let pools: Vec<(&'static str, u64, [u8; 3])> = a
            .largest(crate::hostmem::Place::Card)
            .into_iter()
            .map(|(p, b)| (p.name(), b, paint::pool_color(p)))
            .collect();
        let named = a.total(crate::hostmem::Place::Card);
        (
            pools,
            a.free[crate::hostmem::Place::Card as usize],
            g[0][1].saturating_sub(named),
        )
    } else {
        (Vec::new(), 0, 0)
    };
    let pad = super::perf::pad_text(&pal);
    let wt = super::perf::world_telemetry();
    let world_pos = wt.map(|w| format!("{:.1}, {:.1}, {:.1}", w.x, w.y, w.z));
    let heading_time = wt.map(|w| format!("hdg {:.0}°  {:02}:{:02}", w.heading_deg, w.hour, w.minute));
    let cp = super::perf::camera_pose();
    let cam_pos = cp.map(|c| format!("{:.1}, {:.1}, {:.1}", c.x, c.y, c.z));
    let cam_angles = cp.map(|c| {
        if c.roll_deg.abs() >= 0.5 {
            format!("h {:.0}° p {:.0}° r {:.0}° f {:.0}°", c.yaw_deg, c.pitch_deg, c.roll_deg, c.fov_deg)
        } else {
            format!("h {:.0}° p {:.0}° f {:.0}°", c.yaw_deg, c.pitch_deg, c.fov_deg)
        }
    });
    let advisor = if super::perf::advisor_enabled() {
        super::perf::advisor_summary(avg_fps, avg_ms, gpu_util_pct.unwrap_or(f32::NAN), making, vram, &pal)
    } else {
        Vec::new()
    };
    let heartbeats = super::threads::heartbeats(copied_mb, prep_ms, [made, loaded, making, waiting]);
    FullDetails {
        copied_mb,
        prep_ms,
        cpu_frame_ms,
        gpu_stats,
        fg_label,
        latency,
        shown,
        top_threads,
        output_res,
        scale_label: scaling,
        ray_regen,
        antilag,
        ram_gb: crate::host::private_resident() as f64 / f64::from(1u32 << 30),
        sys_ram: super::perf::system_ram(),
        vram,
        vram_target,
        show_advanced_vram,
        vram_pools,
        vram_free,
        vram_unnamed,
        pipelines: made + loaded,
        drops: crate::draw::dropped_total() + crate::list::indirect_dropped_total(),
        misses: crate::shader_cache::counts().1,
        compiling: (waiting > 0).then(|| (making, waiting.saturating_sub(making))),
        heartbeats,
        pad,
        world_pos,
        heading_time,
        cam_pos,
        cam_angles,
        playtime: super::playtime::line(),
        advisor,
    }
}

/// Whole-PC CPU utilization sampler via `GetSystemTimes` (zero overhead when F9 is hidden; `Q-1.3`).
#[cfg(windows)]
fn sample_system_cpu_pct() -> Option<f32> {
    use std::sync::Mutex;
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    fn ft_u64(t: FILETIME) -> u64 {
        (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)
    }
    static PREV: Mutex<Option<(u64, u64, u64)>> = Mutex::new(None);
    let (mut idle, mut kernel, mut user) = (FILETIME::default(), FILETIME::default(), FILETIME::default());
    // SAFETY: valid writable stack FILETIME structs.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let cur = (ft_u64(idle), ft_u64(kernel), ft_u64(user));
    let mut prev = PREV.lock().unwrap_or_else(|e| e.into_inner());
    let out = prev.and_then(|(pi, pk, pu)| {
        let di = cur.0.saturating_sub(pi);
        let dk = cur.1.saturating_sub(pk);
        let du = cur.2.saturating_sub(pu);
        let total = dk.saturating_add(du);
        if total == 0 {
            return None;
        }
        let busy = total.saturating_sub(di);
        Some(((busy as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32)
    });
    *prev = Some(cur);
    out
}

#[cfg(not(windows))]
fn sample_system_cpu_pct() -> Option<f32> {
    None
}

impl Recorder {
    fn snapshot(
        &mut self,
        kind: PanelKind,
        at: Instant,
        now: f64,
        presents: u64,
        low_label: Option<&'static str>,
    ) -> Snapshot {
        let (presents0, at0, frames) = self.counts;
        let secs = ((now - at0) / 1000.0).max(0.001);
        let title = f64::from(frames) / secs;
        let screen = (presents - presents0) as f64 / secs;
        self.counts = (presents, now, 0);
        let lows = super::perf::frame_lows(self.minute.iter().map(|f| f.1));
        let (times, _, amd, streamline) = super::perf::generation();
        let fg_pill = (times <= 1)
            .then(|| {
                super::perf::fg_pill_for(
                    super::perf::fg_status(),
                    crate::dlss::on(),
                    &super::palette(),
                )
            })
            .flatten();
        let (gpu_edge_c, gpu_hotspot_c) = super::perf::gpu_temps();
        let mut cpu_util_pct = self.cpu_meter.sample(at);
        let gpu_util_pct = gpu_util_pct();
        let frame_times: Vec<f32> = self.graph.iter().copied().collect();
        let tail = frame_times.len().saturating_sub(60);
        let jitter_ms = if frame_times.len() >= 4 {
            super::perf::jitter_ms(frame_times.iter().skip(tail).copied())
        } else {
            0.0
        };
        let frame_ms = if title > 0.0 { 1000.0 / title } else { 0.0 };
        let _ = super::panels::maybe_show_vram_notice(super::perf::cached_vram());
        let full = (kind == PanelKind::Full).then(|| {
            build_full_details(
                title as f32,
                frame_ms as f32,
                gpu_util_pct,
                self.cpu_ms.or_else(super::perf::cpu_frame_ms),
                &mut cpu_util_pct,
            )
        });
        let (width, height) = output();
        Snapshot {
            kind,
            fps: title,
            frame_ms,
            low1_fps: lows.map_or(0.0, |[ms, _, _]| 1000.0 / f64::from(ms)),
            low01_fps: lows.map_or(0.0, |[_, ms, _]| 1000.0 / f64::from(ms)),
            worst_ms: lows.map_or(0.0, |[_, _, ms]| f64::from(ms)),
            jitter_ms,
            low_label,
            generation: (times, amd),
            fg_pill,
            screen_fps: if times > 1 && streamline {
                title * f64::from(times)
            } else if times > 1 {
                screen
            } else {
                title
            },
            counted: lows.is_some(),
            frame_times,
            gpu_util_pct,
            cpu_util_pct,
            sys_cpu_pct: sample_system_cpu_pct(),
            gpu_edge_c,
            gpu_hotspot_c,
            full,
            width,
            height,
        }
    }
}

fn output() -> (u32, u32) {
    match OUTPUT.load(Ordering::Relaxed) {
        0 => (1920, 1080),
        v => ((v >> 32) as u32, v as u32),
    }
}

/// A painted picture: its size and straight-alpha pixels.
type Strip = Arc<(u32, u32, Vec<[u8; 4]>)>;

/// Starts the painting thread; it ends when the recorder (the sender) goes.
fn painter() -> Option<SyncSender<Snapshot>> {
    let (to, from) = std::sync::mpsc::sync_channel::<Snapshot>(WORKER_QUEUE_CAP);
    std::thread::Builder::new()
        .name("larp-perf-panel".into())
        .spawn(move || paint_loop(from))
        .ok()
        .map(|_| to)
}

fn pixels_unchanged(
    last: Option<&(u32, u32, Vec<[u8; 4]>)>,
    w: u32,
    h: u32,
    pixels: &[[u8; 4]],
) -> bool {
    last.is_some_and(|(lw, lh, lpx)| *lw == w && *lh == h && lpx.as_slice() == pixels)
}

fn paint_loop(from: Receiver<Snapshot>) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        // SAFETY: lower our own HUD worker thread priority so GDI rasterization
        // does not preempt render or recording threads.
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let mut last_published: Option<(u32, u32, Vec<[u8; 4]>)> = None;
    while let Ok(mut s) = from.recv() {
        // Only paint the newest snapshot.
        while let Ok(newer) = from.try_recv() {
            s = newer;
        }
        if RECORDER.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            last_published = None;
            continue;
        }
        let mut canvas = match s.kind {
            PanelKind::Small => small::paint(&s, s.height),
            PanelKind::Full => full::paint(&s, s.width, s.height),
        };
        shade(&mut canvas.px, canvas.w, |_| 0.9 * super::panels::opacity());
        let pixels = straight(&canvas.px);
        if pixels_unchanged(last_published.as_ref(), canvas.w, canvas.h, &pixels) {
            continue;
        }
        let strip = Arc::new((canvas.w, canvas.h, pixels.clone()));
        let held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_some() && kind_of(super::perf::size()).is_some() {
            super::show_painted_in_corner(shows(strip));
            last_published = Some((canvas.w, canvas.h, pixels));
        } else {
            last_published = None;
        }
    }
}

/// The background's colour gradient under a premultiplied picture `w` wide.
fn shade(px: &mut [u8], w: u32, strength: impl Fn(usize) -> f32) {
    let colour = super::panels::background();
    let rows = px.len() / (w as usize * 4).max(1);
    for (y, row) in px.chunks_exact_mut((w * 4) as usize).enumerate() {
        let s = strength(y).clamp(0.0, 1.0);
        if s <= 0.0 {
            continue;
        }
        let fy = y as f32 / rows.max(2).saturating_sub(1) as f32;
        for (x, p) in row.chunks_exact_mut(4).enumerate() {
            let fx = x as f32 / w.max(2).saturating_sub(1) as f32;
            let a = f32::from(p[3]) / 255.0;
            let under = s * (1.0 - a);
            for i in 0..3 {
                let top = colour[0][i] + (colour[1][i] - colour[0][i]) * fx;
                let bottom = colour[2][i] + (colour[3][i] - colour[2][i]) * fx;
                let at = top + (bottom - top) * fy;
                p[i] = (f32::from(p[i]) + under * at).round().min(255.0) as u8;
            }
            p[3] = ((a + under) * 255.0).round() as u8;
        }
    }
}

/// Premultiplied RGBA bytes as straight-alpha pixels.
fn straight(px: &[u8]) -> Vec<[u8; 4]> {
    px.chunks_exact(4)
        .map(|p| {
            let a = p[3];
            if a == 0 {
                [0, 0, 0, 0]
            } else {
                let un =
                    |c: u8| ((u32::from(c) * 255 + u32::from(a) / 2) / u32::from(a)).min(255) as u8;
                [un(p[0]), un(p[1]), un(p[2]), a]
            }
        })
        .collect()
}

/// A painter for the overlay giving `strip`, if it was painted for that output.
fn shows(strip: Strip) -> super::Painter {
    let painted_for = output();
    Arc::new(move |w, h| {
        OUTPUT.store((u64::from(w) << 32) | u64::from(h), Ordering::Relaxed);
        ((w, h) == painted_for && strip.1 > 0).then(|| (strip.0, strip.1, strip.2.clone()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recorder_with(frames: usize) -> Recorder {
        let (to_paint, _) = std::sync::mpsc::sync_channel(WORKER_QUEUE_CAP);
        Recorder {
            start: Instant::now(),
            reset_epoch: 0,
            graph: VecDeque::new(),
            minute: (0..frames).map(|i| (i as f64, 10.0)).collect(),
            counts: (0, 0.0, 0),
            last_paint: -1e9,
            last_frame: None,
            loading_epoch: 0,
            warmup_until: None,
            pause_filter: super::super::perf::PauseFilter::default(),
            cpu_ms: None,
            cpu_meter: CpuMeter::default(),
            to_paint: Some(to_paint),
        }
    }

    fn sample_frame_times() -> Vec<f32> {
        let mut v = Vec::with_capacity(96);
        for i in 0..96 {
            let ms = match i {
                0..=30 => 14.5 + ((i * 7) % 5) as f32 * 0.9, // >60 fps (green)
                31..=37 => 36.0 + (i - 31) as f32 * 2.5,     // 15..30 fps (yellow)
                38..=41 => 74.0 + (i - 38) as f32 * 8.0,     // <15 fps (red)
                42..=58 => 17.0 + ((i * 11) % 6) as f32,     // ~50 fps (green)
                59..=64 => 41.0 + (i - 59) as f32 * 3.0,     // ~20 fps (yellow)
                75 => 105.0,                                 // single red spike
                _ => 15.8 + ((i * 3) % 4) as f32 * 0.6,      // ~62 fps (green)
            };
            v.push(ms);
        }
        v
    }

    fn sample_snapshot(kind: PanelKind, width: u32, height: u32, gpu: f32, cpu: f32) -> Snapshot {
        let pal = super::super::palette();
        let full = (kind == PanelKind::Full).then(|| FullDetails {
            copied_mb: Some(118.0),
            prep_ms: Some(4.2),
            cpu_frame_ms: Some(8.6),
            gpu_stats: Some(crate::gpustats::GpuSnapshot {
                busy_pct: Some(gpu.round() as u32),
                temp_c: Some(67),
                fan_pct: Some(42),
                power_w: Some(285),
                power_limit_pct: Some(89),
                graphics_mhz: Some(2715),
                memory_mhz: Some(11501),
            }),
            fg_label: Some(("DLSS 2x".into(), pal.ok)),
            latency: Some(("14.2ms (Q 1.8)".into(), pal.ok)),
            shown: Some(("iFlip (SL)".into(), pal.ok)),
            top_threads: vec![("larp submit".into(), 68.0), ("worker-0".into(), 41.0)],
            output_res: Some((width, height)),
            scale_label: ("DLSS 67%".into(), true),
            ray_regen: Some(("RR (128f)".into(), true)),
            antilag: None,
            ram_gb: 14.2,
            sys_ram: Some((21.8, 32.0, 68.1)),
            vram: Some([[12 << 30, (8.4 * (1u64 << 30) as f64) as u64, 0, 0], [16 << 30, 700 << 20, 0, 0]]),
            vram_target: (10.6 * (1u64 << 30) as f64) as u64,
            show_advanced_vram: super::super::panels::shows(super::super::panels::Part::AdvancedInfo),
            vram_pools: vec![
                ("Streamed", (3.2 * (1u64 << 30) as f64) as u64, [86, 156, 255]),
                ("Textures", (2.8 * (1u64 << 30) as f64) as u64, [255, 146, 72]),
                ("Copies", (1.1 * (1u64 << 30) as f64) as u64, [96, 206, 124]),
                ("Geometry", 700 << 20, [184, 124, 255]),
                ("RayTracing", 420 << 20, [255, 98, 124]),
            ],
            vram_free: 900 << 20,
            vram_unnamed: 220 << 20,
            pipelines: 7340,
            drops: 0,
            misses: 0,
            compiling: None,
            heartbeats: [
                super::super::threads::Heartbeat { label: "Frame", state: super::super::threads::HeartbeatState::Ok, age_ms: 16 },
                super::super::threads::Heartbeat { label: "Submit", state: super::super::threads::HeartbeatState::Ok, age_ms: 0 },
                super::super::threads::Heartbeat { label: "Copy", state: super::super::threads::HeartbeatState::Ok, age_ms: 4 },
                super::super::threads::Heartbeat { label: "PSO", state: super::super::threads::HeartbeatState::Ok, age_ms: 0 },
                super::super::threads::Heartbeat { label: "Poll", state: super::super::threads::HeartbeatState::Ok, age_ms: 250 },
            ],
            pad: Some(("XBOX 82%".into(), pal.accent)),
            world_pos: Some("124.2, -88.5, 14.1".into()),
            heading_time: Some("hdg 92°  14:30".into()),
            cam_pos: Some("127.8, -91.2, 16.0".into()),
            cam_angles: Some("h 94° p -6° f 50°".into()),
            playtime: Some("12h 34m".into()),
            advisor: vec![(
                "LIMIT",
                format!("GPU bound ({gpu:.0}%)"),
                if gpu > 90.0 { pal.danger } else if gpu > 50.0 { pal.warn } else { pal.ok },
            )],
        });
        Snapshot {
            kind,
            fps: 64.0,
            frame_ms: 15.6,
            low1_fps: 52.0,
            low01_fps: 26.0,
            worst_ms: 105.0,
            jitter_ms: 1.4,
            low_label: None,
            generation: (2, false),
            fg_pill: None,
            screen_fps: 128.0,
            counted: true,
            frame_times: sample_frame_times(),
            gpu_util_pct: Some(gpu),
            cpu_util_pct: Some(cpu),
            sys_cpu_pct: Some((cpu + 12.0).min(100.0)),
            gpu_edge_c: Some(67),
            gpu_hotspot_c: Some(81),
            full,
            width,
            height,
        }
    }

    #[test]
    fn bounded_worker_queue_collapses_burst_without_blocking_or_respawn() {
        let (to, from) = std::sync::mpsc::sync_channel::<Snapshot>(WORKER_QUEUE_CAP);
        let mk = |fps| {
            let mut s = sample_snapshot(PanelKind::Small, 1920, 1080, 65.0, 42.0);
            s.fps = fps;
            s
        };
        for i in 0..16 {
            assert!(try_submit_to(&to, mk(60.0 + i as f64)), "full queue must not request respawn");
        }
        let mut received = 0usize;
        while from.try_recv().is_ok() {
            received += 1;
        }
        assert!(received <= WORKER_QUEUE_CAP);
        drop(from);
        assert!(!try_submit_to(&to, mk(60.0)), "disconnected receiver must request respawn");
    }

    #[test]
    fn painted_pixels_unchanged_skips_identical_strip_and_detects_diffs() {
        let px = vec![[18, 14, 12, 220], [244, 201, 122, 255]];
        let prev = (2u32, 1u32, px.clone());
        assert!(!pixels_unchanged(None, 2, 1, &px));
        assert!(pixels_unchanged(Some(&prev), 2, 1, &px));
        assert!(!pixels_unchanged(Some(&prev), 1, 2, &px));
        let mut changed = px.clone();
        changed[1][3] = 254;
        assert!(!pixels_unchanged(Some(&prev), 2, 1, &changed));
    }

    #[test]
    fn low_needs_enough_frames() {
        let now = Instant::now();
        assert!(!recorder_with(0).snapshot(PanelKind::Small, now, 1000.0, 0, None).counted);
        assert!(!recorder_with(1).snapshot(PanelKind::Small, now, 1000.0, 0, None).counted);
        assert!(!recorder_with(99).snapshot(PanelKind::Small, now, 1000.0, 0, None).counted);
        assert!(recorder_with(100).snapshot(PanelKind::Small, now, 1000.0, 0, None).counted);
        let mut r = recorder_with(200);
        r.minute[0].1 = 90.0;
        assert_eq!(r.snapshot(PanelKind::Small, now, 2000.0, 0, None).low1_fps, 20.0);
    }

    #[test]
    fn pictures() {
        let Some(dir) = std::env::var_os("LARP_PANEL_PICTURES") else {
            return;
        };
        for (w, h) in [(1280u32, 720u32), (1920, 1080), (2560, 1440), (3840, 2160)] {
            let s = sample_snapshot(PanelKind::Small, w, h, 78.0, 42.0);
            let mut canvas = small::paint(&s, h);
            shade(&mut canvas.px, canvas.w, |_| 0.9 * super::super::panels::opacity());
            let shown = straight(&canvas.px);
            let mut px = vec![[70u8, 80, 90]; (w * h) as usize];
            let (x0, y0) = super::super::panels::place((canvas.w, canvas.h), (w, h), (14 * h).div_ceil(941));
            for y in 0..canvas.h.min(h.saturating_sub(y0)) {
                for x in 0..canvas.w.min(w.saturating_sub(x0)) {
                    let [r, g, b, a] = shown[(y * canvas.w + x) as usize];
                    let d = &mut px[((y0 + y) * w + x0 + x) as usize];
                    let mix = |o: u8, c: u8| {
                        ((u32::from(c) * u32::from(a) + u32::from(o) * (255 - u32::from(a))) / 255) as u8
                    };
                    *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
                }
            }
            let mut out = format!("P6 {w} {h} 255\n").into_bytes();
            out.extend(px.iter().flatten());
            std::fs::write(std::path::Path::new(&dir).join(format!("small-{w}x{h}.ppm")), out).expect("written");
        }
    }

    #[test]
    #[ignore = "writes preview PPMs; run with LARP_BRAND_SHOT_DIR"]
    fn brand_f9_modern_shot() {
        let Some(dir) = std::env::var_os("LARP_BRAND_SHOT_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        super::super::set_theme("buttercream");
        let _ = super::super::panels::set("panel_color", "buttercream");
        let _ = super::super::panels::set("panel_opacity", "84");
        let _ = super::super::panels::set("panel_scale", "100");
        let _ = super::super::panels::set("panel_small_detail", "1");

        let save_day_night = |name: &str, mut c: canvas::Canvas| {
            shade(&mut c.px, c.w, |_| 0.9 * super::super::panels::opacity());
            let shown = straight(&c.px);
            let pad = 16u32;
            let (out_w, out_h) = (c.w * 2 + pad * 3, c.h + pad * 2);
            let mut px = vec![[0u8; 3]; (out_w * out_h) as usize];
            for y in 0..out_h {
                for x in 0..out_w {
                    let bg = if x < c.w + pad + pad / 2 {
                        [165u8, 202, 236] // bright sky
                    } else {
                        [16u8, 14, 24] // dark night
                    };
                    px[(y * out_w + x) as usize] = bg;
                }
            }
            for &x_off in &[pad, c.w + pad * 2] {
                for y in 0..c.h {
                    for x in 0..c.w {
                        let [r, g, b, a] = shown[(y * c.w + x) as usize];
                        let d = &mut px[((pad + y) * out_w + x_off + x) as usize];
                        let mix = |o: u8, v: u8| {
                            ((u32::from(v) * u32::from(a) + u32::from(o) * (255 - u32::from(a))) / 255) as u8
                        };
                        *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
                    }
                }
            }
            let mut out = format!("P6\n{out_w} {out_h}\n255\n").into_bytes();
            out.extend(px.iter().flatten());
            std::fs::write(dir.join(name), out).unwrap();
        };

        // Compact modern card: 720p, 1080p (yellow GPU / green CPU), 1440p (red GPU / yellow CPU), 4K.
        for (w, h, gpu, cpu) in [
            (1280u32, 720u32, 44.0, 28.0),
            (1920, 1080, 74.0, 38.0),
            (2560, 1440, 96.0, 68.0),
            (3840, 2160, 92.0, 94.0),
        ] {
            let s = sample_snapshot(PanelKind::Small, w, h, gpu, cpu);
            save_day_night(&format!("modern-compact-{h}p.ppm"), small::paint(&s, h));
        }

        // Compact minimal mode (SmallDetail=0).
        let _ = super::super::panels::set("panel_small_detail", "0");
        let s_min = sample_snapshot(PanelKind::Small, 1920, 1080, 94.0, 62.0);
        save_day_night("modern-compact-minimal-1080p.ppm", small::paint(&s_min, 1080));
        let _ = super::super::panels::set("panel_small_detail", "1");

        // Full modern dashboard (default: advanced info OFF — clean GPU/CPU/VRAM/RAM bars + CamPos).
        let _ = super::super::panels::set("panel_advanced_info", "0");
        for (w, h, gpu, cpu) in [(1280u32, 720u32, 95.0, 42.0), (1920, 1080, 95.0, 42.0), (2560, 1440, 72.0, 93.0)] {
            let s = sample_snapshot(PanelKind::Full, w, h, gpu, cpu);
            save_day_night(&format!("modern-full-{h}p.ppm"), full::paint(&s, w, h));
        }

        // Full modern dashboard with F10 "F9 advanced info" ON (shows VRAM pool breakdown under VRAM bar).
        let _ = super::super::panels::set("panel_advanced_info", "1");
        let s_adv = sample_snapshot(PanelKind::Full, 1920, 1080, 95.0, 42.0);
        save_day_night("modern-full-advanced-1080p.ppm", full::paint(&s_adv, 1920, 1080));
        let _ = super::super::panels::set("panel_advanced_info", "0");
    }

    #[test]
    fn bnt113_fg_pill_renders_when_fg_requested_without_generated_frames() {
        let pal = super::super::palette();
        let mut off = sample_snapshot(PanelKind::Small, 1920, 1080, 65.0, 42.0);
        off.generation = (1, false);
        off.fg_pill = None;
        let mut no_upsc = off.clone();
        no_upsc.fg_pill = Some(("FG off (upscaler off)".to_owned(), pal.warn));
        let c_off = small::paint(&off, 1080);
        let c_pill = small::paint(&no_upsc, 1080);
        assert!(c_pill.w > c_off.w, "small F9 card must widen to show honest FG status pill");

        let mut full_off = sample_snapshot(PanelKind::Full, 1920, 1080, 65.0, 42.0);
        full_off.generation = (1, false);
        full_off.fg_pill = None;
        if let Some(fd) = &mut full_off.full {
            fd.fg_label = None;
        }
        let mut full_pill = full_off.clone();
        full_pill.fg_pill = Some(("FG off (upscaler off)".to_owned(), pal.warn));
        if let Some(fd) = &mut full_pill.full {
            fd.fg_label = Some(("DLSS 2x (no upscaler)".to_owned(), pal.warn));
        }
        let f_off = full::paint(&full_off, 1920, 1080);
        let f_pill = full::paint(&full_pill, 1920, 1080);
        assert_ne!(f_off.px, f_pill.px, "full F9 card must display honest FG status instead of hiding it");
    }
}
