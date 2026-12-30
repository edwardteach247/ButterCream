//! Modern compact F9 performance card: branded ButterCream header, crisp FPS/FG/lows/temp strip,
//! side-by-side GPU & CPU load progress bars (green <=50%, yellow 50-90%, red >90%), and a live
//! mini frame-time graph (green >=30 FPS, yellow 15-30 FPS, red <15 FPS).

use super::super::panels::{self, Part};
use super::canvas::{Align, Canvas};
use super::paint::{
    O_LABEL, O_WHITE, Snapshot, draw_card_chrome, draw_frametime_graph, draw_load_bar, load_color,
    temp_colour,
};

/// The reference height layouts are designed for and scaled from.
const REF_H: f32 = 941.0;

/// Reference units to pixels for a screen `height` high.
pub(super) fn scale(height: u32) -> f32 {
    (height as f32 / REF_H).max(0.5)
}

/// Paints the compact F9 telemetry card.
pub(super) fn paint(s: &Snapshot, height: u32) -> Canvas {
    let k = scale(height) * panels::scale();
    let pal = super::super::palette();
    let show_detail = panels::shows(Part::SmallDetail);

    let mut groups: Vec<Vec<(String, i32, [u8; 3])>> = Vec::with_capacity(4);
    let mut fps_group = vec![
        (format!("{:.0}", s.fps), 600, O_WHITE),
        ("FPS".into(), 400, O_LABEL),
    ];
    if s.generation.0 > 1 {
        fps_group.push(("FG".into(), 400, O_LABEL));
        fps_group.push((format!("{:.0}", s.screen_fps), 600, pal.accent));
    }
    groups.push(fps_group);
    if s.generation.0 <= 1
        && let Some((txt, col)) = &s.fg_pill
    {
        groups.push(vec![(txt.clone(), 600, *col)]);
    }

    if let Some((tag, col)) = super::super::perf::dlssnr_badge() {
        groups.push(vec![(tag.into(), 600, col)]);
    }

    if show_detail && s.counted {
        groups.push(vec![
            ("1%".into(), 400, O_LABEL),
            (format!("{:.0}", s.low1_fps), 600, O_WHITE),
        ]);
    }
    if let Some(edge) = s.gpu_edge_c {
        groups.push(vec![
            ("GPU".into(), 400, O_LABEL),
            (format!("{edge}°C"), 600, temp_colour(edge, 75, 85, &pal)),
        ]);
    }
    if let Some(hot) = s.gpu_hotspot_c {
        groups.push(vec![
            ("HOT".into(), 400, O_LABEL),
            (format!("{hot}°C"), 600, temp_colour(hot, 88, 98, &pal)),
        ]);
    }

    let pad_l = 10.0;
    let pad_r = 9.0;
    let header_ref_h = 18.0;
    let stat_ref_h = 22.0;
    let bars_ref_h = 16.0;
    let graph_ref_h = 21.0;
    let graph_gap_ref = 4.0;
    let bot_pad_ref = 5.0;

    let logo_d = ((header_ref_h - 4.0) * k).round().max(12.0) as u32;
    let header_h_px = ((header_ref_h * k).ceil() as u32).max(logo_d + 2);
    let divider_h_px = (1.0 * k).round().max(1.0) as u32;
    let stat_y_px = header_h_px + divider_h_px;
    let stat_h_px = (stat_ref_h * k).ceil() as u32;
    let bars_y_px = stat_y_px + stat_h_px;
    let bars_h_px = (bars_ref_h * k).ceil() as u32;
    let graph_y_px = bars_y_px + bars_h_px + (graph_gap_ref * k).round() as u32;
    let graph_h_px = if show_detail {
        (graph_ref_h * k).ceil() as u32
    } else {
        0
    };
    let h = if show_detail {
        graph_y_px + graph_h_px + (bot_pad_ref * k).ceil() as u32
    } else {
        bars_y_px + bars_h_px + ((bot_pad_ref - 1.0) * k).ceil() as u32
    };

    let scratch_w = (900.0 * k).ceil() as u32;
    let mut text_layer = Canvas::new(scratch_w, h);
    text_layer.k = k;

    // 1. Header width & text: cupcake logo + "ButterCream" (Gold) + "vX.Y.Z" (Vanilla) + optional ms on right.
    let version = super::super::logo::version_label();
    let header_text_size = 9.8;
    let logo_x = ((pad_l - 2.0) * k).round() as i32;
    let logo_y = ((header_h_px.saturating_sub(logo_d)) / 2) as i32;
    let header_mid = header_h_px as f32 * 0.5;
    let mut hx = logo_x as f32 + logo_d as f32 + 5.0 * k;
    let brand_drawn = header_text_size * super::canvas::FIGURES;
    hx += text_layer.text(
        hx,
        header_mid - brand_drawn * 0.58 * k,
        header_text_size * k,
        600,
        pal.accent,
        1.0,
        Align::Left,
        "ButterCream",
    );
    hx += 4.0 * k;
    hx += text_layer.text(
        hx,
        header_mid - header_text_size * 0.60 * k,
        header_text_size * k,
        400,
        O_WHITE,
        0.96,
        Align::Left,
        &version,
    );
    let ms_text = if show_detail {
        Some(format!("{:.1} ms", s.frame_ms))
    } else {
        None
    };
    let ms_w = ms_text
        .as_deref()
        .map_or(0.0, |t| text_layer.measure(9.2 * k, 400, t) + 12.0 * k);

    // 2. Hero telemetry row width & text.
    let size = 12.2;
    let intra_gap = 4.0;
    let sep_pad = 7.0;
    let mut x = pad_l;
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
            let mid = stat_ref_h * 0.5 - lift;
            x += text_layer.text(
                x * k,
                stat_y_px as f32 + (mid - drawn * 0.62) * k,
                size * k,
                *weight,
                *colour,
                1.0,
                Align::Left,
                t,
            ) / k;
        }
    }

    let min_bars_w = if show_detail { 236.0 * k } else { 188.0 * k };
    let head_w_px = hx + ms_w + pad_r * k;
    let body_w_px = (x + pad_r) * k;
    let w = (body_w_px.max(head_w_px).max(min_bars_w).ceil() as u32).min(text_layer.w);

    // Right-aligned live frame time in header strip.
    if let Some(t) = ms_text.as_deref() {
        let col = if s.frame_ms > 0.0 {
            super::paint::frametime_color(s.frame_ms as f32, &pal)
        } else {
            O_LABEL
        };
        text_layer.text_right(
            w as f32 - pad_r * k,
            header_mid - 9.0 * 0.60 * k,
            9.0 * k,
            400,
            col,
            0.96,
            t,
        );
    }

    // Build final card canvas: elevated header tint + chrome + graph + load bars + crisp text.
    let mut out = Canvas::new(w, h);
    out.k = k;
    out.fill_rect(0, 0, w as i32, header_h_px as i32, pal.bg_elevated, 0.36);

    // Side-by-side GPU & CPU utilization progress bars (green <=50%, yellow 50-90%, red >90%).
    let inner_x = pad_l * k;
    let inner_w = (w as f32 - (pad_l + pad_r) * k).max(40.0);
    let bar_col_gap = 12.0 * k;
    let col_w = (inner_w - bar_col_gap) * 0.5;
    let bar_h = (6.0 * k).round().max(5.0);
    let bar_mid = bars_y_px as f32 + bars_h_px as f32 * 0.5;
    let bar_y = bar_mid - bar_h * 0.5;
    let lbl_sz = 9.0 * k;
    let val_sz = 9.4 * k;

    for (idx, (label, pct)) in [("GPU", s.gpu_util_pct), ("CPU", s.cpu_util_pct)]
        .into_iter()
        .enumerate()
    {
        let cx = inner_x + idx as f32 * (col_w + bar_col_gap);
        let lbl_w = out.text(
            cx,
            bar_mid - lbl_sz * 0.60,
            lbl_sz,
            400,
            O_LABEL,
            0.95,
            Align::Left,
            label,
        );
        let val_str = pct
            .filter(|v| v.is_finite())
            .map_or_else(|| "—".to_owned(), |v| format!("{:.0}%", v.clamp(0.0, 100.0)));
        let val_col = pct.map_or(O_LABEL, |v| load_color(v, &pal));
        let val_w = out.measure(val_sz, 600, "100%");
        let track_x = cx + lbl_w + 4.5 * k;
        let track_w = (cx + col_w - val_w - 4.5 * k - track_x).max(16.0 * k);
        draw_load_bar(&mut out, track_x, bar_y, track_w, bar_h, pct, &pal);
        out.text_right(
            cx + col_w,
            bar_mid - val_sz * super::canvas::FIGURES * 0.56,
            val_sz,
            600,
            val_col,
            1.0,
            &val_str,
        );
    }

    // Mini frame-time graph (green >=30 FPS, yellow 15-30 FPS, red <15 FPS).
    if show_detail {
        draw_frametime_graph(
            &mut out,
            inner_x,
            graph_y_px as f32,
            inner_w,
            graph_h_px as f32,
            &s.frame_times,
            &pal,
            false,
        );
    }

    // Composite header & hero text layer cleanly over the header tint and card surface.
    out.composite_over(&text_layer);

    // Crisp anti-aliased ButterCream Cupcake emblem in the compact header.
    let sprite = super::super::logo::cupcake_sprite(logo_d, &pal);
    out.blend_rgba_sprite(logo_x, logo_y, logo_d, &sprite);

    // Subtle 1px vertical dividers between hero telemetry groups.
    let sep_w = (1.0 * k).round().max(1.0) as i32;
    let sep_margin = (5.0 * k).round() as i32;
    let sep_h = (stat_h_px as i32 - sep_margin * 2).max(2);
    for sx in sep_xs {
        out.fill_rect(
            (sx * k).round() as i32,
            stat_y_px as i32 + sep_margin,
            sep_w,
            sep_h,
            O_LABEL,
            0.28,
        );
    }

    draw_card_chrome(&mut out, w, h, header_h_px, &pal);
    out
}
