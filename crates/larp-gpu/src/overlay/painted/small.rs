//! The small performance panel: a sleek, compact single-line telemetry bar showing FPS
//! (plus FG when active), frame time, 1% low, and live GPU edge & hotspot temperatures.

use super::super::panels::{self, Part};
use super::canvas::{Align, Canvas};
use super::paint::{O_COOL, O_HOT, O_LABEL, O_WARM, O_WHITE, Snapshot};

/// The reference's height: layouts are drawn for a screen of this many pixels and scaled to the
/// screen's own.
const REF_H: f32 = 941.0;

/// Reference units to pixels for a screen `height` high.
pub(super) fn scale(height: u32) -> f32 {
    (height as f32 / REF_H).max(0.5)
}

#[inline]
fn temp_colour(temp_c: i32, warm_at: i32, hot_at: i32) -> [u8; 3] {
    if temp_c >= hot_at {
        O_HOT
    } else if temp_c >= warm_at {
        O_WARM
    } else {
        O_COOL
    }
}

/// The small panel: compact dark-glass telemetry pill with crisp vertical dividers and thermal
/// color-coding for GPU edge and hotspot temperatures.
pub(super) fn paint(s: &Snapshot, height: u32) -> Canvas {
    let k = scale(height) * panels::scale();
    let pal = super::super::palette();
    // Each group is separated by a crisp 1px vertical divider.
    let mut groups: Vec<Vec<(String, i32, [u8; 3])>> = Vec::with_capacity(5);

    let mut fps_group = vec![
        (format!("{:.0}", s.fps), 600, O_WHITE),
        ("FPS".into(), 400, O_LABEL),
    ];
    if s.generation.0 > 1 {
        fps_group.push(("FG".into(), 400, O_LABEL));
        fps_group.push((format!("{:.0}", s.screen_fps), 600, pal.accent));
    }
    groups.push(fps_group);

    if panels::shows(Part::SmallDetail) {
        groups.push(vec![
            (format!("{:.1}", s.frame_ms), 600, O_WHITE),
            ("ms".into(), 400, O_LABEL),
        ]);
        if s.counted {
            groups.push(vec![
                ("1%".into(), 400, O_LABEL),
                (format!("{:.0}", s.low1_fps), 600, O_WHITE),
            ]);
        }
    }

    if let Some(edge) = s.gpu_edge_c {
        groups.push(vec![
            ("GPU".into(), 400, O_LABEL),
            (format!("{edge}°C"), 600, temp_colour(edge, 75, 85)),
        ]);
    }
    if let Some(hot) = s.gpu_hotspot_c {
        groups.push(vec![
            ("HOT".into(), 400, O_LABEL),
            (format!("{hot}°C"), 600, temp_colour(hot, 88, 98)),
        ]);
    }

    let size = 12.5;
    let bar_h = 22.0;
    let pad_left = 10.0;
    let pad_right = 9.0;
    let intra_gap = 4.0;
    let sep_pad = 7.0;

    let h = (bar_h * k).ceil() as u32;
    let mut c = Canvas::new((1400.0 * k).ceil() as u32, h);
    c.k = k;

    let mut x = pad_left;
    let mut sep_xs: Vec<f32> = Vec::with_capacity(groups.len().saturating_sub(1));

    for (gi, group) in groups.iter().enumerate() {
        if gi > 0 {
            x += sep_pad;
            sep_xs.push(x);
            x += 1.0 + sep_pad;
        }
        for (ti, (t, weight, colour)) in group.iter().enumerate() {
            if ti > 0 {
                x += intra_gap;
            }
            let (drawn, lift) = if *weight >= 600 {
                (size * super::canvas::FIGURES, 1.0)
            } else {
                (size, 0.0)
            };
            let mid = bar_h * 0.5 - lift;
            x += c.text(
                x * k,
                (mid - drawn * 0.62) * k,
                size * k,
                *weight,
                *colour,
                1.0,
                Align::Left,
                t,
            ) / k;
        }
    }

    let w = (((x + pad_right) * k).ceil() as u32).min(c.w);
    let mut out = Canvas::new(w, h);
    out.k = k;
    for row in 0..h {
        let from = (row * c.w * 4) as usize;
        let to = (row * w * 4) as usize;
        out.px[to..to + (w * 4) as usize].copy_from_slice(&c.px[from..from + (w * 4) as usize]);
    }

    // Subtle 1px vertical dividers between telemetry groups.
    let sep_w = (1.0 * k).round().max(1.0) as i32;
    let sep_margin = (5.0 * k).round() as i32;
    let sep_h = (h as i32 - sep_margin * 2).max(2);
    for sx in sep_xs {
        out.fill_rect((sx * k).round() as i32, sep_margin, sep_w, sep_h, O_LABEL, 0.28);
    }

    // Crisp 1px warm-oat dark-glass outline + 2px vertical ButterCream Gold -> Berry Rose left accent bar.
    let border = (1.0 * k).round().max(1.0) as i32;
    let accent = (2.0 * k).round().max(2.0) as i32;
    out.fill_rect(0, 0, w as i32, border, O_LABEL, 0.22);
    out.fill_rect(0, h as i32 - border, w as i32, border, O_LABEL, 0.22);
    out.fill_rect(w as i32 - border, 0, border, h as i32, O_LABEL, 0.22);
    let rows_denom = (h.saturating_sub(1)).max(1) as f32;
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
        out.fill_rect(0, py as i32, accent, 1, col, 0.94);
    }

    out
}
