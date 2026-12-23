//! The small performance panel, painted: the frame thread only records frame times ([`frame`]); a
//! thread of its own paints the panel twice a second (GDI, Windows' own fonts) into a picture the
//! overlay blends over the output. The drawing is the author's own, ported from his panels for
//! VIctory and Darner (`painted/*`).

mod canvas;
mod paint;
mod small;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use paint::Snapshot;

/// How often the panel is painted anew.
const EVERY: Duration = Duration::from_millis(500);
/// What the 1 % low is of.
const MINUTE_MS: f64 = 60_000.0;
/// After the panel opens, frames are not counted for this long (the first frames after a load or
/// a switch are not the game's usual ones).
const WARM_MS: f64 = 2000.0;
/// The shortest while a rate is figured over.
const MIN_RATE_MS: f64 = 100.0;

/// Bounded snapshot queue so bursts drop smoothly without growing unboundedly (`51-larp-battlemage b1db1aa`).
const WORKER_QUEUE_CAP: usize = 2;

/// The output's size the panel was last asked for, as `width << 32 | height` (0: not yet).
static OUTPUT: AtomicU64 = AtomicU64::new(0);

/// The frames recorded while the panel shows.
struct Recorder {
    start: Instant,
    /// The last minute's counted frames: when each ended (ms since `start`) and its time.
    minute: VecDeque<(f64, f32)>,
    /// The presents' count and the time at the last paint, and the title's frames since.
    counts: (u64, f64, u32),
    last_paint: f64,
    /// When the last frame was noted.
    last_frame: Option<Instant>,
    /// Loading-state epoch and post-load 2 s warmup deadline (`W11E+-1`).
    loading_epoch: u32,
    warmup_until: Option<Instant>,
    to_paint: Option<SyncSender<Snapshot>>,
}

fn try_submit_to(sender: &SyncSender<Snapshot>, frame: Snapshot) -> bool {
    match sender.try_send(frame) {
        Ok(()) | Err(TrySendError::Full(_)) => true,
        Err(TrySendError::Disconnected(_)) => false,
    }
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);

/// One of the title's frames reached the host's present, while the small panel shows.
pub(super) fn frame(presents: u64) {
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    // The size is read again under the lock that hiding the panel takes: a present that read it
    // before F9 turned the panel off must not make a record (and a thread) anew.
    if super::perf::size() != super::perf::Size::Small {
        return;
    }
    let r = held.get_or_insert_with(|| Recorder {
        start: Instant::now(),
        minute: VecDeque::new(),
        counts: (presents, 0.0, 0),
        last_paint: -1e9,
        last_frame: None,
        loading_epoch: super::perf::loading_epoch(),
        warmup_until: None,
        to_paint: painter(),
    });
    let at = Instant::now();
    let loading = super::perf::is_loading();
    let epoch = super::perf::loading_epoch();
    if loading || epoch != r.loading_epoch {
        r.minute.clear();
        r.last_frame = None;
        r.loading_epoch = epoch;
        r.warmup_until = if loading { None } else { Some(at + Duration::from_secs(2)) };
    }
    let now = at.duration_since(r.start).as_secs_f64() * 1000.0;
    // (The time since the last frame: none at the first.)
    let ms = if loading {
        0.0
    } else {
        r.last_frame
            .replace(at)
            .map_or(0.0, |last| at.duration_since(last).as_secs_f32() * 1000.0)
    };
    r.counts.2 += 1;
    let warmed = !loading && now >= WARM_MS && r.warmup_until.is_none_or(|until| at >= until);
    if ms > 0.0 && warmed {
        r.minute.push_back((now, ms));
        while r.minute.front().is_some_and(|f| now - f.0 > MINUTE_MS) {
            r.minute.pop_front();
        }
    }
    // (Not at the first frames: a rate over a few milliseconds is not one.)
    if now - r.last_paint < EVERY.as_secs_f64() * 1000.0 || now - r.counts.1 < MIN_RATE_MS {
        return;
    }
    r.last_paint = now;
    let snapshot = r.snapshot(now, presents);
    if r.to_paint.is_none() {
        r.to_paint = painter();
    }
    if let Some(sender) = r.to_paint.as_ref()
        && !try_submit_to(sender, snapshot)
    {
        // Worker exited unexpectedly; respawn cleanly on the next paint tick.
        r.to_paint = None;
    }
}

/// F9 or the menu changed the panel's size to `size`: the record goes with the panel.
pub(super) fn sized(size: super::perf::Size) {
    // Under the record's lock, with the painting thread's showing the picture: what it paints for
    // the size left is not shown after this.
    let mut held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    if size != super::perf::Size::Small {
        *held = None;
    }
    if size == super::perf::Size::Off {
        super::hide_corner();
    }
}

impl Recorder {
    fn snapshot(&mut self, now: f64, presents: u64) -> Snapshot {
        // Rates over the last paint's while.
        let (presents0, at0, frames) = self.counts;
        let secs = ((now - at0) / 1000.0).max(0.001);
        let title = f64::from(frames) / secs;
        let screen = (presents - presents0) as f64 / secs;
        self.counts = (presents, now, 0);
        let lows = super::perf::frame_lows(self.minute.iter().map(|f| f.1));
        let (times, _, amd, streamline) = super::perf::generation();
        let (gpu_edge_c, gpu_hotspot_c) = super::perf::gpu_temps();
        let (_, height) = output();
        Snapshot {
            fps: title,
            frame_ms: if title > 0.0 { 1000.0 / title } else { 0.0 },
            low1_fps: lows.map_or(0.0, |[ms, _, _]| 1000.0 / f64::from(ms)),
            generation: (times, amd),
            // (Through Streamline our presents are the title's: the generated ones are its own.)
            screen_fps: if times > 1 && streamline {
                title * f64::from(times)
            } else if times > 1 {
                screen
            } else {
                title
            },
            counted: lows.is_some(),
            gpu_edge_c,
            gpu_hotspot_c,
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
        // Only the newest.
        while let Ok(newer) = from.try_recv() {
            s = newer;
        }
        if RECORDER.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            last_published = None;
            continue;
        }
        let mut canvas = small::paint(&s, s.height);
        shade(&mut canvas.px, canvas.w, |_| 0.9 * super::panels::opacity());
        let pixels = straight(&canvas.px);
        // Skip publishing and GPU upload when the painted F9 pill pixels are byte-for-byte
        // identical to the currently shown strip (e.g. steady FPS / static screen).
        if pixels_unchanged(last_published.as_ref(), canvas.w, canvas.h, &pixels) {
            continue;
        }
        let strip = Arc::new((canvas.w, canvas.h, pixels.clone()));
        // Under the record's lock, which a change of size takes: a picture made as the panel is
        // hidden is not shown after.
        let held = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_some() && super::perf::size() == super::perf::Size::Small {
            super::show_painted_in_corner(shows(strip));
            last_published = Some((canvas.w, canvas.h, pixels));
        } else {
            last_published = None;
        }
    }
}

/// The background's colour gradient under a premultiplied picture `w` wide, `strength(row)` (0 to
/// 1) at each row.
fn shade(px: &mut [u8], w: u32, strength: impl Fn(usize) -> f32) {
    // The colour chosen in the menu, at the picture's corners (top left, top right, bottom left,
    // bottom right).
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
        // (Whether it fits is the overlay's to say, once squeezed as the picture is.)
        ((w, h) == painted_for && strip.1 > 0).then(|| (strip.0, strip.1, strip.2.clone()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recorder with `frames` counted frames in its last minute, as 10 ms ones.
    fn recorder_with(frames: usize) -> Recorder {
        let (to_paint, _) = std::sync::mpsc::sync_channel(WORKER_QUEUE_CAP);
        Recorder {
            start: Instant::now(),
            minute: (0..frames).map(|i| (i as f64, 10.0)).collect(),
            counts: (0, 0.0, 0),
            last_paint: -1e9,
            last_frame: None,
            loading_epoch: 0,
            warmup_until: None,
            to_paint: Some(to_paint),
        }
    }

    #[test]
    fn bounded_worker_queue_collapses_burst_without_blocking_or_respawn() {
        let (to, from) = std::sync::mpsc::sync_channel::<Snapshot>(WORKER_QUEUE_CAP);
        let mk = |fps| Snapshot {
            fps,
            frame_ms: 16.0,
            low1_fps: 50.0,
            generation: (1, false),
            screen_fps: fps,
            counted: true,
            gpu_edge_c: None,
            gpu_hotspot_c: None,
            height: 1080,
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

    /// The 1 % low is shown from 100 frames and includes the whole slow tail.
    #[test]
    fn low_needs_enough_frames() {
        assert!(!recorder_with(0).snapshot(1000.0, 0).counted);
        assert!(!recorder_with(1).snapshot(1000.0, 0).counted);
        assert!(!recorder_with(99).snapshot(1000.0, 0).counted);
        assert!(recorder_with(100).snapshot(1000.0, 0).counted);
        let mut r = recorder_with(200);
        r.minute[0].1 = 90.0;
        assert_eq!(r.snapshot(2000.0, 0).low1_fps, 20.0);
    }

    /// The panel over a grey picture, at several screens' sizes, written where
    /// `LARP_PANEL_PICTURES` says (nothing is written without it).
    #[test]
    fn pictures() {
        let Some(dir) = std::env::var_os("LARP_PANEL_PICTURES") else {
            return;
        };
        for (w, h) in [
            (1280u32, 720u32),
            (1920, 1080),
            (2560, 1440),
            (3840, 2160),
            (2560, 1600),
        ] {
            let s = Snapshot {
                fps: 60.0,
                frame_ms: 16.7,
                low1_fps: 56.0,
                generation: (2, false),
                screen_fps: 120.0,
                counted: true,
                gpu_edge_c: Some(54),
                gpu_hotspot_c: Some(72),
                height: h,
            };
            let mut canvas = small::paint(&s, h);
            shade(&mut canvas.px, canvas.w, |_| {
                0.9 * super::super::panels::opacity()
            });
            let shown = straight(&canvas.px);
            let mut px = vec![[70u8, 80, 90]; (w * h) as usize];
            let (x0, y0) =
                super::super::panels::place((canvas.w, canvas.h), (w, h), (14 * h).div_ceil(941));
            for y in 0..canvas.h.min(h.saturating_sub(y0)) {
                for x in 0..canvas.w.min(w.saturating_sub(x0)) {
                    let [r, g, b, a] = shown[(y * canvas.w + x) as usize];
                    let d = &mut px[((y0 + y) * w + x0 + x) as usize];
                    let mix = |o: u8, c: u8| {
                        ((u32::from(c) * u32::from(a) + u32::from(o) * (255 - u32::from(a))) / 255)
                            as u8
                    };
                    *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
                }
            }
            let mut out = format!("P6 {w} {h} 255\n").into_bytes();
            out.extend(px.iter().flatten());
            std::fs::write(
                std::path::Path::new(&dir).join(format!("small-{w}x{h}.ppm")),
                out,
            )
            .expect("written");
        }
    }

    /// Writes bright-sky + dark-night F9 Sleek Pill preview PPM into `LARP_BRAND_SHOT_DIR`.
    #[test]
    #[ignore = "writes preview PPM; run with LARP_BRAND_SHOT_DIR"]
    fn brand_f9_pill_shot() {
        let Some(dir) = std::env::var_os("LARP_BRAND_SHOT_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        super::super::set_theme("buttercream");
        let _ = super::super::panels::set("panel_color", "buttercream");
        let _ = super::super::panels::set("panel_opacity", "75");
        let _ = super::super::panels::set("panel_scale", "150");
        let s_day = Snapshot {
            fps: 64.0,
            frame_ms: 15.6,
            low1_fps: 52.0,
            generation: (2, false),
            screen_fps: 128.0,
            counted: true,
            gpu_edge_c: Some(62),
            gpu_hotspot_c: Some(78),
            height: 1440,
        };
        let s_hot = Snapshot {
            fps: 48.0,
            frame_ms: 20.8,
            low1_fps: 34.0,
            generation: (0, false),
            screen_fps: 48.0,
            counted: true,
            gpu_edge_c: Some(79),
            gpu_hotspot_c: Some(99),
            height: 1440,
        };
        let mut c_day = small::paint(&s_day, 1440);
        shade(&mut c_day.px, c_day.w, |_| 0.9 * super::super::panels::opacity());
        let mut c_hot = small::paint(&s_hot, 1440);
        shade(&mut c_hot.px, c_hot.w, |_| 0.9 * super::super::panels::opacity());

        let out_w = c_day.w.max(c_hot.w) + 64;
        let band_h = c_day.h.max(c_hot.h) + 48;
        let out_h = band_h * 2;
        let mut px = vec![[0u8; 3]; (out_w * out_h) as usize];
        // Top half: bright daytime Vice City sky backdrop.
        for y in 0..band_h {
            let t = y as f32 / band_h.max(1) as f32;
            let bg = [
                (145.0 + 75.0 * t) as u8,
                (192.0 + 48.0 * t) as u8,
                (235.0 + 15.0 * t) as u8,
            ];
            for x in 0..out_w {
                px[(y * out_w + x) as usize] = bg;
            }
        }
        // Bottom half: dark night Vice Beach neon backdrop.
        for y in band_h..out_h {
            let t = (y - band_h) as f32 / band_h.max(1) as f32;
            let bg = [
                (14.0 + 18.0 * t) as u8,
                (12.0 + 12.0 * t) as u8,
                (24.0 + 20.0 * t) as u8,
            ];
            for x in 0..out_w {
                px[(y * out_w + x) as usize] = bg;
            }
        }
        let mut blit = |canvas: &canvas::Canvas, y_off: u32| {
            let shown = straight(&canvas.px);
            let x_off = 32;
            for y in 0..canvas.h {
                for x in 0..canvas.w {
                    let [r, g, b, a] = shown[(y * canvas.w + x) as usize];
                    let d = &mut px[((y_off + y) * out_w + x_off + x) as usize];
                    let mix = |o: u8, c: u8| {
                        ((u32::from(c) * u32::from(a) + u32::from(o) * (255 - u32::from(a))) / 255)
                            as u8
                    };
                    *d = [mix(d[0], r), mix(d[1], g), mix(d[2], b)];
                }
            }
        };
        blit(&c_day, 24);
        blit(&c_hot, band_h + 24);
        let mut out = format!("P6\n{out_w} {out_h}\n255\n").into_bytes();
        out.extend(px.iter().flatten());
        std::fs::write(dir.join("06-f9-sleek-pill-day-night.ppm"), out).unwrap();
    }

    /// Writes compact Sleek F9 pill previews across 720p/1080p/1440p/4K + minimal mode.
    #[test]
    #[ignore = "writes preview PPMs; run with LARP_BRAND_SHOT_DIR"]
    fn brand_f9_sleek_sizes_shot() {
        let Some(dir) = std::env::var_os("LARP_BRAND_SHOT_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        super::super::set_theme("buttercream");
        let _ = super::super::panels::set("panel_color", "buttercream");
        let _ = super::super::panels::set("panel_opacity", "82");
        let _ = super::super::panels::set("panel_scale", "100");
        let _ = super::super::panels::set("panel_small_detail", "1");
        let render = |name: &str, s: &Snapshot| {
            let mut c = small::paint(s, s.height);
            shade(&mut c.px, c.w, |_| 0.9 * super::super::panels::opacity());
            let shown = straight(&c.px);
            let pad = 16u32;
            let (out_w, out_h) = (c.w + pad * 2, c.h * 2 + pad * 3);
            let mut px = vec![[0u8; 3]; (out_w * out_h) as usize];
            for y in 0..out_h {
                let is_night = y >= c.h + pad * 2 - pad / 2;
                let bg = if is_night { [20u8, 18, 28] } else { [180u8, 212, 240] };
                for x in 0..out_w {
                    px[(y * out_w + x) as usize] = bg;
                }
            }
            for &y_off in &[pad, c.h + pad * 2] {
                for y in 0..c.h {
                    for x in 0..c.w {
                        let [r, g, b, a] = shown[(y * c.w + x) as usize];
                        let d = &mut px[((y_off + y) * out_w + pad + x) as usize];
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
        for h in [720u32, 1080, 1440, 2160] {
            let s = Snapshot {
                fps: 64.0,
                frame_ms: 15.6,
                low1_fps: 52.0,
                generation: (2, false),
                screen_fps: 128.0,
                counted: true,
                gpu_edge_c: Some(62),
                gpu_hotspot_c: Some(78),
                height: h,
            };
            render(&format!("f9-sleek-{h}p.ppm"), &s);
        }
        let _ = super::super::panels::set("panel_small_detail", "0");
        let s_min = Snapshot {
            fps: 64.0,
            frame_ms: 15.6,
            low1_fps: 52.0,
            generation: (0, false),
            screen_fps: 64.0,
            counted: false,
            gpu_edge_c: None,
            gpu_hotspot_c: None,
            height: 1080,
        };
        render("f9-sleek-minimal-1080p.ppm", &s_min);
        let _ = super::super::panels::set("panel_small_detail", "1");
    }
}
