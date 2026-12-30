// Ported from the author's own panels for VIctory and Darner (their `hud.rs`): the palette.
//! Shared telemetry snapshots, threshold colour rules, and modern rounded-bar / frame-time
//! graph renderers used by both the compact and full painted F9 HUD panels.

use super::super::OverlayPalette;
use super::canvas::Canvas;
use crate::gpustats::GpuSnapshot;
use crate::hostmem::Pool;

/// Which painted layout to draw from the shared `larp-perf-panel` worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PanelKind {
    Small,
    Full,
}

/// Snapshot passed to the painted HUD worker thread every refresh tick.
#[derive(Clone)]
pub(super) struct Snapshot {
    pub(super) kind: PanelKind,
    /// The title's frame rate, its frame time and the 1 % / 0.1 % / worst frame times.
    pub(super) fps: f64,
    pub(super) frame_ms: f64,
    pub(super) low1_fps: f64,
    pub(super) low01_fps: f64,
    pub(super) worst_ms: f64,
    pub(super) jitter_ms: f32,
    pub(super) low_label: Option<&'static str>,
    /// Frame generation: frames shown for each of the title's (0: off), and whether it is AMD's.
    pub(super) generation: (u32, bool),
    /// Honest FG status pill when FG is requested but not actively generating (`generation.0 <= 1`).
    pub(super) fg_pill: Option<(String, [u8; 3])>,
    /// The frames a second the screen shows (generated ones included).
    pub(super) screen_fps: f64,
    /// Whether any frame counts yet for 1% / 0.1% lows.
    pub(super) counted: bool,
    /// Recent frame times in milliseconds (oldest first) for the live frame-time graph.
    pub(super) frame_times: Vec<f32>,
    /// GPU utilization % (`0..=100`, host meter or NVML fallback), process CPU %, and whole-PC CPU %.
    pub(super) gpu_util_pct: Option<f32>,
    pub(super) cpu_util_pct: Option<f32>,
    pub(super) sys_cpu_pct: Option<f32>,
    /// Latest GPU edge and hotspot temperatures in °C (when telemetry is available).
    pub(super) gpu_edge_c: Option<i32>,
    pub(super) gpu_hotspot_c: Option<i32>,
    /// Extended telemetry used by the Full F9 dashboard.
    pub(super) full: Option<FullDetails>,
    pub(super) width: u32,
    pub(super) height: u32,
}

/// Extended telemetry snapshot populated only when rendering the Full F9 dashboard.
#[derive(Clone)]
pub(super) struct FullDetails {
    pub(super) copied_mb: Option<f32>,
    pub(super) prep_ms: Option<f32>,
    pub(super) cpu_frame_ms: Option<f32>,
    pub(super) gpu_stats: Option<GpuSnapshot>,
    pub(super) fg_label: Option<(String, [u8; 3])>,
    pub(super) latency: Option<(String, [u8; 3])>,
    pub(super) shown: Option<(String, [u8; 3])>,
    pub(super) top_threads: Vec<(String, f32)>,
    pub(super) output_res: Option<(u32, u32)>,
    pub(super) scale_label: (String, bool),
    pub(super) ray_regen: Option<(String, bool)>,
    pub(super) antilag: Option<(String, bool)>,
    pub(super) ram_gb: f64,
    /// System-wide physical RAM `(used_gb, total_gb, pct)` via `GlobalMemoryStatusEx`.
    pub(super) sys_ram: Option<(f64, f64, f32)>,
    pub(super) vram: Option<[[u64; 4]; 2]>,
    pub(super) vram_target: u64,
    /// Whether detailed VRAM pool type breakdown is toggled ON (`panel_advanced_info`).
    pub(super) show_advanced_vram: bool,
    /// `(pool_name, bytes, colour)` sorted largest first, plus unnamed and free slices.
    pub(super) vram_pools: Vec<(&'static str, u64, [u8; 3])>,
    pub(super) vram_free: u64,
    pub(super) vram_unnamed: u64,
    pub(super) pipelines: u64,
    pub(super) drops: u64,
    pub(super) misses: u64,
    pub(super) compiling: Option<(u64, u64)>,
    /// Zero-alloc live subsystem heartbeat pills (`Frame`, `Submit`, `Copy`, `PSO`, `Poll`).
    pub(super) heartbeats: [super::super::threads::Heartbeat; 5],
    pub(super) pad: Option<(String, [u8; 3])>,
    pub(super) world_pos: Option<String>,
    pub(super) heading_time: Option<String>,
    pub(super) cam_pos: Option<String>,
    pub(super) cam_angles: Option<String>,
    pub(super) playtime: Option<String>,
    /// Optional F2 Bottleneck Advisor lines: `(label, value, colour)`.
    pub(super) advisor: Vec<(&'static str, String, [u8; 3])>,
}

// Official ButterCream Brand Palette (sRGB 0..255).
pub(super) const O_WHITE: [u8; 3] = [255, 245, 228]; // Vanilla Frosting (#FFF5E4)
pub(super) const O_LABEL: [u8; 3] = [203, 185, 166]; // Warm Oat (#CBB9A6)
pub(super) const O_SUBTLE: [u8; 3] = [140, 120, 104]; // Cinnamon Mist (#8C7868)

/// 30 FPS and 15 FPS thresholds in milliseconds for frame-time graphs.
pub(super) const FT_30_FPS_MS: f32 = 1000.0 / 30.0;
pub(super) const FT_15_FPS_MS: f32 = 1000.0 / 15.0;

/// Returns the semantic ButterCream colour for a single frame time (ms):
/// green (`>= 30 FPS`), yellow (`15..30 FPS`), red (`< 15 FPS`).
#[inline]
pub(super) fn frametime_color(ms: f32, pal: &OverlayPalette) -> [u8; 3] {
    if !ms.is_finite() || ms <= 0.0 {
        return pal.ok;
    }
    let fps = 1000.0 / ms;
    if fps < 15.0 {
        pal.danger
    } else if fps < 30.0 {
        pal.warn
    } else {
        pal.ok
    }
}

/// Returns the semantic ButterCream colour for CPU/GPU utilization %:
/// green (`<= 50%`), yellow (`> 50% && <= 90%`), red (`> 90%`).
#[inline]
pub(super) fn load_color(pct: f32, pal: &OverlayPalette) -> [u8; 3] {
    if !pct.is_finite() {
        return pal.fg_subtle;
    }
    if pct > 90.0 {
        pal.danger
    } else if pct > 50.0 {
        pal.warn
    } else {
        pal.ok
    }
}

#[inline]
pub(super) fn temp_colour(temp_c: i32, warm_at: i32, hot_at: i32, pal: &OverlayPalette) -> [u8; 3] {
    if temp_c >= hot_at {
        pal.danger
    } else if temp_c >= warm_at {
        pal.warn
    } else {
        pal.ok
    }
}

/// Distinct dark-ground VRAM pool swatch colour shared with classic `perf.rs`.
pub(super) fn pool_color(pool: Pool) -> [u8; 3] {
    match pool {
        Pool::Streamed => [86, 156, 255],
        Pool::Textures => [255, 146, 72],
        Pool::Copies => [96, 206, 124],
        Pool::FedHeap => [236, 206, 76],
        Pool::Geometry => [184, 124, 255],
        Pool::RayTracing => [255, 98, 124],
        Pool::Bind => [80, 214, 214],
        Pool::FrameGen => [244, 124, 206],
        Pool::Sharpen => [140, 232, 176],
        Pool::Upload => [168, 196, 92],
        Pool::ReadBack => [204, 164, 126],
        Pool::Diagnostics => [164, 164, 196],
        Pool::AliasPool => [226, 232, 120],
        Pool::RayReconstruction => [118, 224, 212],
    }
}

/// Draws a sleek rounded progress bar for CPU / GPU utilization %, colored green (`<= 50%`),
/// yellow (`50..=90%`), or red (`> 90%`).
pub(super) fn draw_load_bar(
    c: &mut Canvas,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    pct: Option<f32>,
    pal: &OverlayPalette,
) {
    let r = h * 0.5;
    c.fill_rounded_rect(x, y, w, h, r, [10, 8, 7], 0.58);
    c.stroke_rounded_rect(x, y, w, h, r, 1.0, pal.border_strong, 0.55);
    let Some(raw) = pct.filter(|v| v.is_finite()) else {
        return;
    };
    let clamped = raw.clamp(0.0, 100.0);
    if clamped <= 0.0 {
        return;
    }
    let inner_pad = (1.0 * c.k).clamp(0.5, 1.5);
    let track_w = (w - inner_pad * 2.0).max(1.0);
    let track_h = (h - inner_pad * 2.0).max(1.0);
    let fill_w = (track_w * (clamped / 100.0)).max(track_h.min(track_w));
    let col = load_color(clamped, pal);
    c.fill_rounded_rect(
        x + inner_pad,
        y + inner_pad,
        fill_w,
        track_h,
        track_h * 0.5,
        col,
        0.95,
    );
    // Subtle top specular sheen for modern depth.
    if track_h >= 4.0 && fill_w >= 6.0 {
        let sheen_h = (track_h * 0.30).max(1.0);
        c.fill_rounded_rect(
            x + inner_pad + 1.0,
            y + inner_pad + 0.5,
            (fill_w - 2.0).max(1.0),
            sheen_h,
            sheen_h * 0.5,
            [255, 250, 240],
            0.22,
        );
    }
}

/// Computes the vertical frame-time scale (ms) for a sample slice so the 30 FPS line is always
/// legible while extreme one-off spikes cap cleanly instead of flattening steady gameplay.
pub(super) fn frametime_ceiling_ms(samples: &[f32]) -> f32 {
    let mut peak = 0.0f32;
    for &ms in samples {
        if ms.is_finite() && ms > 0.0 {
            peak = peak.max(ms);
        }
    }
    if peak > 72.0 {
        (peak * 1.12).clamp(80.0, 160.0)
    } else if peak > FT_30_FPS_MS {
        (peak * 1.25).clamp(50.0, 82.0)
    } else {
        45.0
    }
}

/// Computes a concise `Limiter:` badge (`CAP`, `GPU`, `CPU`, or `BAL`) using Whipped ButterCream tokens (`Q-1.3`).
pub(super) fn limiter_badge(
    fps: f64,
    gpu_util_pct: Option<f32>,
    pal: &OverlayPalette,
) -> Option<(&'static str, [u8; 3])> {
    let cap = crate::framecap::cap_fps();
    if cap > 0.0 && fps >= cap * 0.95 {
        return Some(("CAP", pal.ok));
    }
    let gpu = gpu_util_pct?;
    if !gpu.is_finite() || gpu <= 0.0 {
        return None;
    }
    if gpu >= 90.0 {
        Some(("GPU", pal.danger))
    } else if gpu <= 65.0 {
        Some(("CPU", pal.accent))
    } else {
        Some(("BAL", pal.warn))
    }
}

/// Computes the hitch threshold (`max(33.3 ms, 2.5 * median)`), returning `None` when fewer than 4 samples exist.
pub(super) fn hitch_threshold_ms(samples: &[f32]) -> Option<f32> {
    let mut valid: Vec<f32> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if valid.len() < 4 {
        return None;
    }
    valid.sort_by(f32::total_cmp);
    let median = valid[valid.len() / 2];
    Some(FT_30_FPS_MS.max(median * 2.5))
}

/// Draws a modern anti-aliased frame-time area bar graph colored strictly by FPS thresholds:
/// green (`>= 30 FPS`), yellow (`15..30 FPS`), red (`< 15 FPS`).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_frametime_graph(
    c: &mut Canvas,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    samples: &[f32],
    pal: &OverlayPalette,
    show_guides_text: bool,
) -> f32 {
    let k = c.k;
    let r = (3.5 * k).min(h * 0.25);
    c.fill_rounded_rect(x, y, w, h, r, [10, 8, 7], 0.55);
    c.stroke_rounded_rect(x, y, w, h, r, 1.0, pal.border_strong, 0.45);

    let pad_x = (3.0 * k).round().max(2.0);
    let pad_y = (3.0 * k).round().max(2.0);
    let gx0 = x + pad_x;
    let gx1 = (x + w - pad_x).max(gx0 + 1.0);
    let gy0 = y + pad_y;
    let gy1 = (y + h - pad_y).max(gy0 + 1.0);
    let gw = gx1 - gx0;
    let gh = gy1 - gy0;
    let ceiling = frametime_ceiling_ms(samples);

    let row_of = |ms: f32| -> i32 {
        let frac = (ms / ceiling).clamp(0.0, 1.0);
        (gy1 - frac * gh).round() as i32
    };
    let line_t = (1.0 * k).round().max(1.0) as i32;
    let dash = (3.0 * k).round().max(2.0) as i32;
    let gap = (3.0 * k).round().max(2.0) as i32;

    // Reference threshold lines (33.3 ms = 30 FPS yellow, 66.7 ms = 15 FPS red).
    if ceiling >= FT_30_FPS_MS {
        let ly30 = row_of(FT_30_FPS_MS);
        c.fill_hline_dashed(gx0 as i32, gx1 as i32, ly30, line_t, dash, gap, pal.warn, 0.50);
    }
    if ceiling >= FT_15_FPS_MS + 1.0 {
        let ly15 = row_of(FT_15_FPS_MS);
        c.fill_hline_dashed(gx0 as i32, gx1 as i32, ly15, line_t, dash, gap, pal.danger, 0.55);
    }

    let plot_cols = gw.floor().max(1.0) as usize;
    let max_bars = if show_guides_text {
        ((gw / (2.0 * k).max(2.0)).floor() as usize).clamp(24, plot_cols)
    } else {
        ((gw / (2.0 * k).max(1.5)).floor() as usize).clamp(20, plot_cols)
    };
    let count = samples.len().min(max_bars);
    if count > 0 {
        let slice = &samples[samples.len() - count..];
        let slot_w = gw / max_bars as f32;
        let bar_gap = if slot_w >= 3.0 { 1.0 } else { 0.0 };
        let bar_w = (slot_w - bar_gap).max(1.0).round() as i32;
        let start_col = max_bars - count;
        let cap_h = (1.5 * k).round().max(1.0) as i32;
        let hitch_ms = hitch_threshold_ms(slice);
        for (idx, &ms) in slice.iter().enumerate() {
            if !ms.is_finite() || ms <= 0.0 {
                continue;
            }
            let bx = (gx0 + (start_col + idx) as f32 * slot_w).round() as i32;
            let clipped = ms > ceiling;
            let frac = (ms / ceiling).clamp(0.0, 1.0);
            let bh = (frac * gh).round().max(1.0) as i32;
            let by = (gy1.round() as i32 - bh).max(gy0.round() as i32);
            let col = frametime_color(ms, pal);
            // Soft translucent body + crisp saturated top crest line for MangoHud/CapFrameX clarity.
            c.fill_rect(bx, by, bar_w, bh, col, 0.42);
            c.fill_rect(bx, by, bar_w, cap_h.min(bh), col, 0.96);
            if hitch_ms.is_some_and(|t| ms >= t) {
                // Berry Rose hitch dot marks spikes >= max(33.3 ms, 2.5x median) (`Q-1.3`).
                let dot_x = bx as f32 + bar_w as f32 * 0.5;
                let dot_r = (1.6 * k).max(1.2);
                let dot_y = (by as f32 - dot_r - 1.0).max(gy0 + dot_r);
                c.fill_circle(dot_x, dot_y, dot_r, pal.accent_2, 0.96);
            }
            if clipped {
                // Bright red cap tick marking a spike above the vertical ceiling.
                c.fill_rect(bx, gy0.round() as i32, bar_w, (2.0 * k).round().max(1.0) as i32, pal.danger, 1.0);
            }
        }
    }

    if show_guides_text {
        let tag_sz = 7.4 * k;
        if ceiling >= FT_30_FPS_MS {
            let ly30 = row_of(FT_30_FPS_MS) as f32;
            let ty = (ly30 - tag_sz * 1.38).max(gy0 + 0.5);
            c.text(gx0 + 2.0 * k, ty, tag_sz, 400, pal.warn, 0.90, super::canvas::Align::Left, "30 fps");
        }
        if ceiling >= FT_15_FPS_MS + 1.0 {
            let ly15 = row_of(FT_15_FPS_MS) as f32;
            let ty = (ly15 - tag_sz * 1.38).max(gy0 + 0.5);
            c.text(gx0 + 2.0 * k, ty, tag_sz, 400, pal.danger, 0.95, super::canvas::Align::Left, "15 fps");
        }
    }

    ceiling
}

/// Paints the shared outer card chrome: elevated header tint, subtle horizontal rules,
/// crisp 1px warm-oat frame, and signature 2px vertical Gold -> Berry Rose left accent bar.
pub(super) fn draw_card_chrome(
    c: &mut Canvas,
    w: u32,
    h: u32,
    header_h_px: u32,
    pal: &OverlayPalette,
) {
    let k = c.k;
    let border = (1.0 * k).round().max(1.0) as i32;
    let accent = (2.0 * k).round().max(2.0) as i32;
    c.fill_rect(0, header_h_px as i32, w as i32, border, O_LABEL, 0.22);
    c.fill_rect(0, 0, w as i32, border, O_LABEL, 0.24);
    c.fill_rect(0, h as i32 - border, w as i32, border, O_LABEL, 0.24);
    c.fill_rect(w as i32 - border, 0, border, h as i32, O_LABEL, 0.24);
    let rows_denom = h.saturating_sub(1).max(1) as f32;
    for py in 0..h {
        let t = py as f32 / rows_denom;
        let col = [
            (f32::from(pal.accent[0]) + (f32::from(pal.accent_2[0]) - f32::from(pal.accent[0])) * t)
                .round() as u8,
            (f32::from(pal.accent[1]) + (f32::from(pal.accent_2[1]) - f32::from(pal.accent[1])) * t)
                .round() as u8,
            (f32::from(pal.accent[2]) + (f32::from(pal.accent_2[2]) - f32::from(pal.accent[2])) * t)
                .round() as u8,
        ];
        c.fill_rect(0, py as i32, accent, 1, col, 0.96);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frametime_and_load_color_thresholds_match_spec() {
        let pal = OverlayPalette::BUTTERCREAM;
        // Frame time: >30 fps green, 15..30 fps yellow, <15 fps red.
        assert_eq!(frametime_color(16.6, &pal), pal.ok);
        assert_eq!(frametime_color(1000.0 / 30.0, &pal), pal.ok);
        assert_eq!(frametime_color(34.0, &pal), pal.warn);
        assert_eq!(frametime_color(50.0, &pal), pal.warn);
        assert_eq!(frametime_color(1000.0 / 15.0, &pal), pal.warn);
        assert_eq!(frametime_color(67.0, &pal), pal.danger);
        assert_eq!(frametime_color(120.0, &pal), pal.danger);

        // GPU/CPU load: <=50% green, >50%..=90% yellow, >90% red.
        assert_eq!(load_color(0.0, &pal), pal.ok);
        assert_eq!(load_color(49.9, &pal), pal.ok);
        assert_eq!(load_color(50.0, &pal), pal.ok);
        assert_eq!(load_color(50.1, &pal), pal.warn);
        assert_eq!(load_color(75.0, &pal), pal.warn);
        assert_eq!(load_color(90.0, &pal), pal.warn);
        assert_eq!(load_color(90.1, &pal), pal.danger);
        assert_eq!(load_color(99.0, &pal), pal.danger);
    }

    #[test]
    fn hitch_threshold_and_limiter_badge_use_buttercream_tokens() {
        let pal = OverlayPalette::BUTTERCREAM;
        assert_eq!(hitch_threshold_ms(&[16.0, 16.0, 16.0]), None);
        let t = hitch_threshold_ms(&[16.0, 16.0, 16.5, 16.0, 55.0]).unwrap();
        assert!((t - 40.0).abs() < 0.01, "expected 2.5x median = 40 ms, got {t}");
        assert_eq!(limiter_badge(60.0, Some(95.0), &pal), Some(("GPU", pal.danger)));
        assert_eq!(limiter_badge(60.0, Some(50.0), &pal), Some(("CPU", pal.accent)));
        assert_eq!(limiter_badge(60.0, Some(75.0), &pal), Some(("BAL", pal.warn)));
        assert_eq!(limiter_badge(60.0, None, &pal), None);
    }
}
