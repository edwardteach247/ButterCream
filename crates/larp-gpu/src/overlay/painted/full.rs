//! Modern full F9 performance dashboard: branded ButterCream header, hero FPS & lows block,
//! live frame-time graph (green >=30 FPS, yellow 15-30 FPS, red <15 FPS) with 30/15 FPS guides,
//! GPU & CPU load progress bars (green <=50%, yellow 50-90%, red >90%), segmented VRAM pool bar
//! with compact 2-column legend, tight system/display readout grid, and optional F2 Advisor.

use super::super::panels;
use super::canvas::{Align, Canvas};
use super::paint::{
    O_LABEL, O_SUBTLE, O_WHITE, Snapshot, draw_card_chrome, draw_frametime_graph, draw_load_bar,
    load_color,
};

const REF_H: f32 = 941.0;
const CARD_W_REF: f32 = 286.0;
const PAD_L: f32 = 12.0;
const PAD_R: f32 = 11.0;
const ROW_LEAST_BYTES: u64 = 64 << 20;

fn gb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

fn fmt_size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1}G", gb(bytes))
    } else {
        format!("{}M", bytes >> 20)
    }
}

fn scale_for(output_w: u32, output_h: u32, est_ref_h: f32) -> f32 {
    let base = (output_h as f32 / REF_H).max(0.5) * panels::scale();
    let margin = ((14 * output_h).div_ceil(941) * 2) as f32;
    let avail_w = (output_w as f32 - margin).max(160.0);
    let avail_h = (output_h as f32 - margin).max(160.0);
    base.min(avail_w / CARD_W_REF)
        .min(avail_h / est_ref_h.max(1.0))
        .max(0.45)
}

struct KvItem {
    label: &'static str,
    value: String,
    color: [u8; 3],
}

/// Paints the modernized Full F9 dashboard card.
pub(super) fn paint(s: &Snapshot, output_w: u32, output_h: u32) -> Canvas {
    let pal = super::super::palette();
    let full = s.full.as_ref();

    // Build VRAM pool legend items (compact 2-column grid).
    let (vram_legend, vram_scale_bytes, vram_segments) = if let Some(fd) = full
        && let Some(g) = fd.vram
    {
        let budget = g[0][0];
        let used = g[0][1];
        let mut parts: Vec<(&'static str, u64, [u8; 3])> = fd.vram_pools.clone();
        if fd.vram_free > 0 {
            parts.push(("Free", fd.vram_free, pal.border_strong));
        }
        parts.sort_by_key(|&(_, b, _)| std::cmp::Reverse(b));
        let named_total: u64 = parts.iter().map(|p| p.1).sum();
        let total_scale = budget.max(used).max(named_total).max(1);
        let mut segs: Vec<(u64, [u8; 3])> = parts.iter().map(|&(_, b, c)| (b, c)).collect();
        if fd.vram_unnamed > 0 {
            segs.push((fd.vram_unnamed, pal.surface_hover));
            let at = parts
                .iter()
                .position(|p| p.1 < fd.vram_unnamed)
                .unwrap_or(parts.len());
            parts.insert(at, ("Unnamed", fd.vram_unnamed, pal.fg_muted));
        }
        let small: u64 = parts
            .iter()
            .filter(|p| p.1 < ROW_LEAST_BYTES)
            .map(|p| p.1)
            .sum();
        parts.retain(|p| p.1 >= ROW_LEAST_BYTES);
        if small > 0 {
            parts.push(("Other", small, pal.fg_subtle));
        }
        // Cap displayed legend chips to 6 entries (3 rows x 2 cols) for a sleek compact footprint.
        if parts.len() > 6 {
            let overflow: u64 = parts[5..].iter().map(|p| p.1).sum();
            parts.truncate(5);
            parts.push(("Other", overflow, pal.fg_subtle));
        }
        (parts, total_scale, segs)
    } else {
        (Vec::new(), 1, Vec::new())
    };

    // Build tight 2-column system/display items.
    let mut kv: Vec<KvItem> = Vec::with_capacity(12);
    if let Some(fd) = full {
        if let Some((ow, oh)) = fd.output_res {
            kv.push(KvItem {
                label: "Output",
                value: format!("{ow}×{oh}"),
                color: O_WHITE,
            });
        }
        kv.push(KvItem {
            label: "Scale",
            value: fd.scale_label.0.clone(),
            color: if fd.scale_label.1 { pal.accent } else { O_LABEL },
        });
        if let Some((txt, col)) = &fd.fg_label {
            kv.push(KvItem {
                label: "FG",
                value: txt.clone(),
                color: *col,
            });
        }
        if let Some((txt, col)) = &fd.shown {
            kv.push(KvItem {
                label: "Shown",
                value: txt.clone(),
                color: *col,
            });
        }
        if let Some((txt, col)) = &fd.latency {
            kv.push(KvItem {
                label: "Latency",
                value: txt.clone(),
                color: *col,
            });
        }
        kv.push(KvItem {
            label: "Drops/Miss",
            value: format!("{} / {}", fd.drops, fd.misses),
            color: if fd.drops == 0 && fd.misses == 0 {
                pal.accent
            } else {
                pal.accent_2
            },
        });
        kv.push(KvItem {
            label: "Pipelines",
            value: format!("{}", fd.pipelines),
            color: O_WHITE,
        });
        if let Some((making, queued)) = fd.compiling {
            kv.push(KvItem {
                label: "Compiling",
                value: format!("{making} (+{queued})"),
                color: pal.warn,
            });
        }
        if let Some((txt, active)) = &fd.ray_regen {
            kv.push(KvItem {
                label: "Ray Regen",
                value: txt.clone(),
                color: if *active { pal.ok } else { O_LABEL },
            });
        }
        if let Some((txt, active)) = &fd.antilag {
            kv.push(KvItem {
                label: "Anti-Lag 2",
                value: txt.clone(),
                color: if *active { pal.accent } else { O_LABEL },
            });
        }
        if let Some((txt, col)) = &fd.pad {
            kv.push(KvItem {
                label: "Pad",
                value: txt.clone(),
                color: *col,
            });
        }
        if let Some(pt) = &fd.playtime {
            kv.push(KvItem {
                label: "Playtime",
                value: pt.clone(),
                color: O_LABEL,
            });
        }
    }

    let has_pos = full.is_some_and(|fd| fd.world_pos.is_some() || fd.heading_time.is_some());
    let has_gpu_sub = full.is_some_and(|fd| {
        fd.gpu_stats.is_some() || fd.copied_mb.is_some() || s.gpu_edge_c.is_some() || s.gpu_hotspot_c.is_some()
    });
    let has_cpu_sub = full.is_some_and(|fd| {
        fd.prep_ms.is_some() || fd.cpu_frame_ms.is_some() || !fd.top_threads.is_empty()
    });
    let has_vram = full.is_some_and(|fd| fd.vram.is_some());
    let vram_rows = vram_legend.len().div_ceil(2);
    let kv_rows = kv.len().div_ceil(2);
    let advisor_rows = full.map_or(0, |fd| fd.advisor.len());

    // Reference vertical layout budget.
    let header_ref = 20.0;
    let hero_ref = 35.0;
    let graph_hdr_ref = 13.0;
    let graph_box_ref = 46.0;
    let util_hdr_ref = 12.0;
    let bar_row_ref = 14.0;
    let sub_ref = 11.0;
    let mem_hdr_ref = 12.0;
    let vram_bar_ref = 10.0;
    let vram_leg_row_ref = 10.5;
    let ram_row_ref = 12.0;
    let sys_hdr_ref = 12.0;
    let kv_row_ref = 12.0;
    let pos_row_ref = 11.5;
    let adv_ref = if advisor_rows > 0 {
        16.0 + advisor_rows as f32 * 11.5 + 4.0
    } else {
        0.0
    };

    let est_ref_h = header_ref
        + 1.0
        + hero_ref
        + 6.0
        + graph_hdr_ref
        + graph_box_ref
        + 7.0
        + util_hdr_ref
        + bar_row_ref
        + if has_gpu_sub { sub_ref } else { 0.0 }
        + 4.0
        + bar_row_ref
        + if has_cpu_sub { sub_ref } else { 0.0 }
        + 7.0
        + mem_hdr_ref
        + if has_vram {
            vram_bar_ref + vram_rows as f32 * vram_leg_row_ref + 2.0
        } else {
            0.0
        }
        + ram_row_ref
        + 7.0
        + sys_hdr_ref
        + kv_rows as f32 * kv_row_ref
        + if has_pos { pos_row_ref + 1.0 } else { 0.0 }
        + if advisor_rows > 0 { 6.0 + adv_ref } else { 0.0 }
        + 7.0;

    let k = scale_for(output_w, output_h, est_ref_h);
    let w = (CARD_W_REF * k).ceil() as u32;
    let header_h_px = ((header_ref * k).ceil() as u32).max(16);
    let h = (est_ref_h * k).ceil() as u32;

    let mut out = Canvas::new(w, h);
    out.k = k;
    out.fill_rect(0, 0, w as i32, header_h_px as i32, pal.bg_elevated, 0.42);

    let x0 = PAD_L * k;
    let xr = w as f32 - PAD_R * k;
    let inner_w = (xr - x0).max(60.0);

    // 1. Header: cupcake badge + ButterCream + vX.Y.Z + FULL tag.
    let logo_d = ((header_ref - 4.0) * k).round().max(13.0) as u32;
    let logo_x = ((PAD_L - 2.0) * k).round() as i32;
    let logo_y = ((header_h_px.saturating_sub(logo_d)) / 2) as i32;
    let sprite = super::super::logo::cupcake_sprite(logo_d, &pal);
    out.blend_rgba_sprite(logo_x, logo_y, logo_d, &sprite);

    let hmid = header_h_px as f32 * 0.5;
    let hsz = 10.2 * k;
    let mut hx = logo_x as f32 + logo_d as f32 + 5.5 * k;
    hx += out.text(
        hx,
        hmid - hsz * super::canvas::FIGURES * 0.58,
        hsz,
        600,
        pal.accent,
        1.0,
        Align::Left,
        "ButterCream",
    );
    hx += 4.5 * k;
    let ver = super::super::logo::version_label();
    out.text(
        hx,
        hmid - hsz * 0.60,
        hsz * 0.96,
        400,
        O_WHITE,
        0.96,
        Align::Left,
        &ver,
    );
    let badge_w = out.measure(7.6 * k, 600, "FULL") + 8.0 * k;
    let badge_h = 11.5 * k;
    let bx = xr - badge_w;
    let by = hmid - badge_h * 0.5;
    out.fill_rounded_rect(bx, by, badge_w, badge_h, badge_h * 0.4, pal.surface_hover, 0.85);
    out.stroke_rounded_rect(bx, by, badge_w, badge_h, badge_h * 0.4, 1.0, pal.border_strong, 0.6);
    out.text_right(
        xr - 4.0 * k,
        hmid - 7.6 * super::canvas::FIGURES * 0.56 * k,
        7.6 * k,
        600,
        O_LABEL,
        0.95,
        "FULL",
    );

    let mut cy = (header_h_px as f32) + 2.5 * k;

    // Helper: faint section divider rule.
    let divider = |c: &mut Canvas, y_pos: f32| {
        c.fill_rect(x0 as i32, y_pos.round() as i32, inner_w as i32, 1, O_LABEL, 0.16);
    };

    // 2. Hero FPS row (left: big FPS + FG; right: frame ms, jitter, 1%, 0.1%, max).
    let hero_y = cy;
    let hero_fps_sz = 23.0 * k;
    let fps_str = if s.fps > 0.0 {
        format!("{:.0}", s.fps)
    } else {
        "—".to_owned()
    };
    let fps_w = out.text(
        x0,
        hero_y + 1.0 * k,
        hero_fps_sz,
        600,
        O_WHITE,
        1.0,
        Align::Left,
        &fps_str,
    );
    let mut fx = x0 + fps_w + 5.0 * k;
    if s.generation.0 > 1 {
        let fg_str = format!("{:.0}", s.screen_fps);
        out.text(
            fx,
            hero_y + 5.0 * k,
            8.2 * k,
            400,
            O_LABEL,
            0.95,
            Align::Left,
            "FG",
        );
        let fw = out.text(
            fx,
            hero_y + 13.5 * k,
            11.0 * k,
            600,
            pal.accent,
            1.0,
            Align::Left,
            &fg_str,
        );
        fx += fw + 6.0 * k;
    } else {
        out.text(
            fx,
            hero_y + 13.5 * k,
            9.5 * k,
            400,
            O_LABEL,
            0.95,
            Align::Left,
            "FPS",
        );
        fx += 24.0 * k;
    }
    let _ = fx;

    // Right stacked mini stats (2 columns x 2 rows).
    let stat_c2 = xr;
    let stat_c1 = xr - 72.0 * k;
    let r1_y = hero_y + 4.5 * k;
    let r2_y = hero_y + 18.0 * k;
    let s_lbl = 8.0 * k;
    let s_val = 9.4 * k;

    let draw_stat_pair = |c: &mut Canvas, rx: f32, ry: f32, lbl: &str, val: &str, col: [u8; 3]| {
        let vw = c.text_right(rx, ry - 0.5 * k, s_val, 600, col, 1.0, val);
        c.text_right(rx - vw - 3.5 * k, ry + 1.0 * k, s_lbl, 400, O_LABEL, 0.90, lbl);
    };
    let ft_col = super::paint::frametime_color(s.frame_ms as f32, &pal);
    draw_stat_pair(&mut out, stat_c1, r1_y, "avg", &format!("{:.1}ms", s.frame_ms), ft_col);
    let jtr_col = if s.jitter_ms <= 1.0 {
        pal.ok
    } else if s.jitter_ms <= 3.0 {
        pal.warn
    } else {
        pal.danger
    };
    draw_stat_pair(&mut out, stat_c1, r2_y, "jtr", &format!("{:.1}ms", s.jitter_ms), jtr_col);

    if s.counted {
        draw_stat_pair(&mut out, stat_c2, r1_y, "1%", &format!("{:.0}", s.low1_fps), O_WHITE);
        draw_stat_pair(&mut out, stat_c2, r2_y, "0.1%", &format!("{:.0}", s.low01_fps), O_LABEL);
    } else {
        let placeholder = s.low_label.unwrap_or("—");
        draw_stat_pair(&mut out, stat_c2, r1_y, "1%", placeholder, O_SUBTLE);
        draw_stat_pair(&mut out, stat_c2, r2_y, "0.1%", placeholder, O_SUBTLE);
    }

    cy = hero_y + hero_ref * k;
    divider(&mut out, cy);
    cy += 4.5 * k;

    // 3. Frame-Time Graph Card (green >=30 FPS, yellow 15-30 FPS, red <15 FPS).
    let ghdr_sz = 7.8 * k;
    let lw = out.text(x0, cy, ghdr_sz, 600, O_LABEL, 0.95, Align::Left, "FRAME TIME");
    let mut lx = x0 + lw + 8.0 * k;
    for &(col, txt) in &[(pal.ok, ">30"), (pal.warn, "15-30"), (pal.danger, "<15")] {
        out.fill_circle(lx + 2.2 * k, cy + 4.8 * k, 2.2 * k, col, 0.95);
        lx += 5.5 * k;
        lx += out.text(lx, cy + 0.3 * k, 7.2 * k, 400, O_LABEL, 0.85, Align::Left, txt) + 6.0 * k;
    }
    let peak_ms = s
        .frame_times
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0f32, f32::max);
    let peak_str = if s.worst_ms > 0.0 {
        format!("max {:.1}ms", s.worst_ms.max(f64::from(peak_ms)))
    } else if peak_ms > 0.0 {
        format!("peak {peak_ms:.1}ms")
    } else {
        "ms".to_owned()
    };
    let peak_col = if peak_ms > 0.0 {
        super::paint::frametime_color(peak_ms, &pal)
    } else {
        O_SUBTLE
    };
    out.text_right(xr, cy + 0.2 * k, 7.4 * k, 400, peak_col, 0.92, &peak_str);
    cy += graph_hdr_ref * k;

    draw_frametime_graph(
        &mut out,
        x0,
        cy,
        inner_w,
        graph_box_ref * k,
        &s.frame_times,
        &pal,
        true,
    );
    cy += graph_box_ref * k + 5.5 * k;
    divider(&mut out, cy);
    cy += 4.5 * k;

    // 4. Utilization Section: GPU & CPU load progress bars (green <=50%, yellow 50-90%, red >90%).
    out.text(x0, cy, 7.6 * k, 600, O_LABEL, 0.92, Align::Left, "UTILIZATION");
    cy += util_hdr_ref * k;

    let draw_util_row = |c: &mut Canvas, y_pos: f32, name: &str, pct: Option<f32>| {
        let mid = y_pos + bar_row_ref * k * 0.5;
        c.text(x0, mid - 9.0 * 0.58 * k, 9.0 * k, 600, O_WHITE, 0.96, Align::Left, name);
        let pct_str = pct
            .filter(|v| v.is_finite())
            .map_or_else(|| "—".to_owned(), |v| format!("{:.0}%", v.clamp(0.0, 100.0)));
        let pct_col = pct.map_or(O_SUBTLE, |v| load_color(v, &pal));
        let bar_x = x0 + 30.0 * k;
        let val_room = 32.0 * k;
        let bar_w = (xr - val_room - bar_x).max(40.0 * k);
        let bar_h = (8.0 * k).round().max(6.0);
        draw_load_bar(c, bar_x, mid - bar_h * 0.5, bar_w, bar_h, pct, &pal);
        c.text_right(xr, mid - 10.0 * super::canvas::FIGURES * 0.56 * k, 10.0 * k, 600, pct_col, 1.0, &pct_str);
    };

    draw_util_row(&mut out, cy, "GPU", s.gpu_util_pct);
    cy += bar_row_ref * k;
    if has_gpu_sub && let Some(fd) = full {
        let mut parts: Vec<String> = Vec::with_capacity(5);
        if let Some(gs) = fd.gpu_stats {
            if let Some(t) = gs.temp_c {
                parts.push(format!("{t}°C"));
            }
            if let Some(f) = gs.fan_pct {
                parts.push(format!("fan {f}%"));
            }
            if let Some(w_val) = gs.power_w {
                if let Some(p_pct) = gs.power_limit_pct {
                    parts.push(format!("{w_val}W ({p_pct}%)"));
                } else {
                    parts.push(format!("{w_val}W"));
                }
            }
            if let (Some(g), Some(m)) = (gs.graphics_mhz, gs.memory_mhz) {
                parts.push(format!("{g}/{m} MHz"));
            }
        } else {
            if let Some(e) = s.gpu_edge_c {
                parts.push(format!("{e}°C"));
            }
            if let Some(h_c) = s.gpu_hotspot_c {
                parts.push(format!("hot {h_c}°C"));
            }
        }
        if let Some(mb) = fd.copied_mb {
            parts.push(format!("{mb:.0} MB/f"));
        }
        let line = parts.join(" · ");
        if !line.is_empty() {
            out.text(x0 + 30.0 * k, cy, 7.3 * k, 400, O_LABEL, 0.85, Align::Left, &line);
        }
        cy += sub_ref * k;
    }
    cy += 3.5 * k;

    draw_util_row(&mut out, cy, "CPU", s.cpu_util_pct);
    cy += bar_row_ref * k;
    if has_cpu_sub && let Some(fd) = full {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if let Some(prep) = fd.prep_ms {
            parts.push(format!("prep {prep:.1}ms"));
        }
        if let Some(cf) = fd.cpu_frame_ms {
            parts.push(format!("frame {cf:.1}ms"));
        }
        for (name, pct) in fd.top_threads.iter().take(2) {
            let short: String = name.chars().take(12).collect();
            parts.push(format!("{short} {pct:.0}%"));
        }
        let line = parts.join(" · ");
        if !line.is_empty() {
            out.text(x0 + 30.0 * k, cy, 7.3 * k, 400, O_LABEL, 0.85, Align::Left, &line);
        }
        cy += sub_ref * k;
    }
    cy += 4.5 * k;
    divider(&mut out, cy);
    cy += 4.5 * k;

    // 5. Memory Section: segmented VRAM pool bar + 2-column legend + RAM / Shared.
    out.text(x0, cy, 7.6 * k, 600, O_LABEL, 0.92, Align::Left, "MEMORY");
    if let Some(fd) = full
        && let Some(g) = fd.vram
    {
        let over = g[0][1] > g[0][0];
        let v_text = format!(
            "VRAM {:.1} / {:.1} GB (t {:.1})",
            gb(g[0][1]),
            gb(g[0][0]),
            gb(fd.vram_target)
        );
        out.text_right(
            xr,
            cy,
            7.4 * k,
            400,
            if over { pal.danger } else { pal.accent },
            0.95,
            &v_text,
        );
    }
    cy += mem_hdr_ref * k;

    if has_vram && let Some(fd) = full && let Some(g) = fd.vram {
        let bh = (6.5 * k).round().max(5.0);
        let r = bh * 0.5;
        out.fill_rounded_rect(x0, cy, inner_w, bh, r, [10, 8, 7], 0.60);
        out.stroke_rounded_rect(x0, cy, inner_w, bh, r, 1.0, pal.border_strong, 0.45);
        let inner_pad = 1.0;
        let tw = (inner_w - 2.0).max(1.0);
        let th = (bh - 2.0).max(2.0);
        let tr = th * 0.5;
        let inner_y = cy + inner_pad;
        let mut sx = x0 + inner_pad;
        for &(bytes, col) in &vram_segments {
            let sw = (bytes as f64 / vram_scale_bytes as f64 * f64::from(tw)) as f32;
            if sw >= 1.0 {
                let seg_end = (sx + sw).min(x0 + inner_pad + tw);
                let px0 = sx.floor() as i32;
                let px1 = seg_end.ceil() as i32;
                let py0 = inner_y.floor() as i32;
                let py1 = (inner_y + th).ceil() as i32;
                // Clip every segment cleanly to the rounded pill inner bounds.
                let cx_mid = x0 + inner_pad + tw * 0.5;
                let cy_mid = inner_y + th * 0.5;
                let hw = (tw * 0.5 - tr).max(0.0);
                let hh = (th * 0.5 - tr).max(0.0);
                for py in py0..py1 {
                    let dy = (py as f32 + 0.5 - cy_mid).abs() - hh;
                    for px in px0..px1 {
                        let fpx = px as f32 + 0.5;
                        let dx = (fpx - cx_mid).abs() - hw;
                        let out_d = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
                        let in_d = dx.max(dy).min(0.0);
                        let pill_cov = (0.5 - (out_d + in_d - tr)).clamp(0.0, 1.0);
                        let seg_cov = ((fpx - sx).min(seg_end - fpx) + 0.5).clamp(0.0, 1.0);
                        let cov = pill_cov * seg_cov;
                        if cov > 0.0 {
                            out.fill_rect(px, py, 1, 1, col, 0.92 * cov);
                        }
                    }
                }
                sx += sw;
            }
        }
        // Budget marker line.
        let bx = (x0 + inner_pad + (g[0][0] as f64 / vram_scale_bytes as f64 * f64::from(tw)) as f32)
            .min(x0 + inner_w - 2.0);
        out.fill_rect(bx.round() as i32, (cy - 1.0).round() as i32, 1, (bh + 2.0).round() as i32, O_WHITE, 0.90);
        cy += vram_bar_ref * k;

        let col_gap = 10.0 * k;
        let cw = (inner_w - col_gap) * 0.5;
        for (i, &(name, bytes, col)) in vram_legend.iter().enumerate() {
            let row = i / 2;
            let col_idx = i % 2;
            let lx = x0 + col_idx as f32 * (cw + col_gap);
            let ly = cy + row as f32 * vram_leg_row_ref * k;
            out.fill_circle(lx + 2.3 * k, ly + 4.3 * k, 2.2 * k, col, 0.95);
            out.text(lx + 6.5 * k, ly, 7.3 * k, 400, O_LABEL, 0.90, Align::Left, name);
            out.text_right(lx + cw, ly, 7.3 * k, 400, O_WHITE, 0.92, &fmt_size(bytes));
        }
        cy += vram_rows as f32 * vram_leg_row_ref * k + 2.0 * k;
    }

    if let Some(fd) = full {
        out.text(x0, cy, 8.0 * k, 400, O_LABEL, 0.90, Align::Left, "RAM");
        out.text(x0 + 26.0 * k, cy, 8.0 * k, 400, O_WHITE, 0.95, Align::Left, &format!("{:.1} GB", fd.ram_gb));
        if let Some(g) = fd.vram && g[1][1] >= (1 << 29) {
            let over = g[1][1] > g[1][0];
            let sh = format!("Shared {:.1}/{:.1} GB", gb(g[1][1]), gb(g[1][0]));
            out.text_right(xr, cy, 7.8 * k, 400, if over { pal.danger } else { O_LABEL }, 0.92, &sh);
        }
    }
    cy += ram_row_ref * k + 4.0 * k;
    divider(&mut out, cy);
    cy += 4.5 * k;

    // 6. System & Display 2-column grid.
    out.text(x0, cy, 7.6 * k, 600, O_LABEL, 0.92, Align::Left, "PIPELINE & DISPLAY");
    cy += sys_hdr_ref * k;
    let col_gap = 10.0 * k;
    let cw = (inner_w - col_gap) * 0.5;
    for (i, item) in kv.iter().enumerate() {
        let row = i / 2;
        let col_idx = i % 2;
        let lx = x0 + col_idx as f32 * (cw + col_gap);
        let ly = cy + row as f32 * kv_row_ref * k;
        out.text(lx, ly, 7.5 * k, 400, O_LABEL, 0.88, Align::Left, item.label);
        out.text_right(lx + cw, ly, 7.6 * k, 400, item.color, 0.98, &item.value);
    }
    cy += kv_rows as f32 * kv_row_ref * k;

    if has_pos && let Some(fd) = full {
        if let Some(pos) = &fd.world_pos {
            out.text(x0, cy, 7.2 * k, 400, O_LABEL, 0.86, Align::Left, &format!("Pos {pos}"));
        }
        if let Some(ht) = &fd.heading_time {
            out.text_right(xr, cy, 7.2 * k, 400, O_LABEL, 0.90, ht);
        }
        cy += pos_row_ref * k;
    }

    // 7. Optional F2 Bottleneck Advisor callout card.
    if let Some(fd) = full && !fd.advisor.is_empty() {
        cy += 4.0 * k;
        let box_h = 14.0 * k + fd.advisor.len() as f32 * 11.5 * k + 3.0 * k;
        out.fill_rounded_rect(x0, cy, inner_w, box_h, 3.5 * k, pal.surface_hover, 0.50);
        out.stroke_rounded_rect(x0, cy, inner_w, box_h, 3.5 * k, 1.0, pal.accent, 0.45);
        out.text(x0 + 6.0 * k, cy + 3.0 * k, 7.6 * k, 600, pal.accent, 1.0, Align::Left, "ADVISOR (F2)");
        let mut ay = cy + 14.5 * k;
        for (lbl, val, col) in &fd.advisor {
            out.text(x0 + 6.0 * k, ay, 7.5 * k, 400, O_LABEL, 0.92, Align::Left, lbl);
            out.text_right(xr - 6.0 * k, ay, 7.5 * k, 600, *col, 0.98, val);
            ay += 11.5 * k;
        }
    }

    draw_card_chrome(&mut out, w, h, header_h_px, &pal);
    out
}
