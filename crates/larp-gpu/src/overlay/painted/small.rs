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
    let header_ref_h = 18.0;
    let header_text_size = 9.8;
    let header_brand_size = 9.8;
    let pad_left = 10.0;
    let pad_right = 9.0;
    let intra_gap = 4.0;
    let sep_pad = 7.0;

    let logo_d = ((header_ref_h - 4.0) * k).round().max(12.0) as u32;
    let header_h_px = ((header_ref_h * k).ceil() as u32).max(logo_d + 2);
    let divider_h_px = (1.0 * k).round().max(1.0) as u32;
    let body_y_px = header_h_px + divider_h_px;
    let body_h_px = (bar_h * k).ceil() as u32;
    let h = body_y_px + body_h_px;
    let mut c = Canvas::new((1400.0 * k).ceil() as u32, h);
    c.k = k;

    // Compact branded header row: mini cupcake logo + "ButterCream" (Gold) + "vX.Y.Z" (Vanilla).
    let version = super::super::logo::version_label();
    let logo_x = ((pad_left - 2.0) * k).round() as i32;
    let logo_y = ((header_h_px.saturating_sub(logo_d)) / 2) as i32;
    let header_mid_px = header_h_px as f32 * 0.5;
    let mut hx_px = (logo_x as f32) + logo_d as f32 + 5.0 * k;
    let brand_drawn = header_brand_size * super::canvas::FIGURES;
    hx_px += c.text(
        hx_px,
        header_mid_px - brand_drawn * 0.58 * k,
        header_brand_size * k,
        600,
        pal.accent,
        1.0,
        Align::Left,
        "ButterCream",
    );
    hx_px += 4.0 * k;
    hx_px += c.text(
        hx_px,
        header_mid_px - header_text_size * 0.60 * k,
        header_text_size * k,
        400,
        O_WHITE,
        0.96,
        Align::Left,
        &version,
    );

    // Compact telemetry row below the header divider.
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
                body_y_px as f32 + (mid - drawn * 0.62) * k,
                size * k,
                *weight,
                *colour,
                1.0,
                Align::Left,
                t,
            ) / k;
        }
    }

    let body_w_px = (x + pad_right) * k;
    let head_w_px = hx_px + pad_right * k;
    let w = (body_w_px.max(head_w_px).ceil() as u32).min(c.w);
    let mut out = Canvas::new(w, h);
    out.k = k;
    // Slightly richer elevated mocha strip behind the compact header row.
    out.fill_rect(0, 0, w as i32, header_h_px as i32, pal.bg_elevated, 0.34);
    for row in 0..h {
        let from = (row * c.w * 4) as usize;
        let to = (row * w * 4) as usize;
        let src_row = &c.px[from..from + (w * 4) as usize];
        let dst_row = &mut out.px[to..to + (w * 4) as usize];
        if row < header_h_px {
            // Composite text/halo cleanly over the elevated header tint.
            for (d, s) in dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(4)) {
                let a = f32::from(s[3]) / 255.0;
                if a > 0.0 {
                    let keep = 1.0 - a;
                    d[0] = (f32::from(s[0]) + f32::from(d[0]) * keep).round().min(255.0) as u8;
                    d[1] = (f32::from(s[1]) + f32::from(d[1]) * keep).round().min(255.0) as u8;
                    d[2] = (f32::from(s[2]) + f32::from(d[2]) * keep).round().min(255.0) as u8;
                    d[3] = (f32::from(s[3]) + f32::from(d[3]) * keep).round().min(255.0) as u8;
                }
            }
        } else {
            dst_row.copy_from_slice(src_row);
        }
    }

    // Crisp anti-aliased ButterCream Cupcake emblem in the compact header.
    let sprite = super::super::logo::cupcake_sprite(logo_d, &pal);
    out.blend_rgba_sprite(logo_x, logo_y, logo_d, &sprite);

    // Subtle horizontal rule separating header strip from telemetry row.
    out.fill_rect(0, header_h_px as i32, w as i32, divider_h_px as i32, O_LABEL, 0.22);

    // Subtle 1px vertical dividers between telemetry groups.
    let sep_w = (1.0 * k).round().max(1.0) as i32;
    let sep_margin = (5.0 * k).round() as i32;
    let sep_h = (body_h_px as i32 - sep_margin * 2).max(2);
    for sx in sep_xs {
        out.fill_rect(
            (sx * k).round() as i32,
            body_y_px as i32 + sep_margin,
            sep_w,
            sep_h,
            O_LABEL,
            0.28,
        );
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
