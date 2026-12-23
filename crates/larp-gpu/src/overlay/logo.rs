//! Anti-aliased procedural ButterCream Cupcake emblem matching `assets/buttercream-cupcake.svg`
//! and `larp_hle::settings::look::draw_cupcake_icon`, shared by the painted sleek F9 pill and the
//! classic Simple/Full F9 panel headers with zero external image dependencies.

use std::sync::{Arc, Mutex, OnceLock};

use super::OverlayPalette;

const MAX_CACHED_SPRITES: usize = 16;

type SpriteKey = (u32, [u8; 3], [u8; 3]);
type SpriteCache = Vec<(SpriteKey, Arc<Vec<[u8; 4]>>)>;

fn blend_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|i| {
        (f32::from(a[i]) + (f32::from(b[i]) - f32::from(a[i])) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    })
}

#[inline]
fn rgb_f(c: [u8; 3]) -> [f32; 3] {
    [f32::from(c[0]) / 255.0, f32::from(c[1]) / 255.0, f32::from(c[2]) / 255.0]
}

#[inline]
fn mix_f(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Premultiplied source-over blend into `(r, g, b, a)` floats in `[0, 1]`.
#[inline]
fn over(dst: &mut [f32; 4], rgb: [f32; 3], alpha: f32) {
    let a = alpha.clamp(0.0, 1.0);
    if a <= 0.0 {
        return;
    }
    let keep = 1.0 - a;
    dst[0] = rgb[0] * a + dst[0] * keep;
    dst[1] = rgb[1] * a + dst[1] * keep;
    dst[2] = rgb[2] * a + dst[2] * keep;
    dst[3] = a + dst[3] * keep;
}

/// Smoothstep coverage for a signed distance `d` (negative = inside) over edge width `aa`.
#[inline]
fn fill_cov(d: f32, aa: f32) -> f32 {
    (0.5 - d / aa.max(1e-4)).clamp(0.0, 1.0)
}

#[inline]
fn sd_circle(u: f32, v: f32, cx: f32, cy: f32, r: f32) -> f32 {
    ((u - cx).powi(2) + (v - cy).powi(2)).sqrt() - r
}

#[inline]
fn sd_segment(u: f32, v: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (pax, pay) = (u - ax, v - ay);
    let (bax, bay) = (bx - ax, by - ay);
    let denom = bax * bax + bay * bay;
    let h = if denom > 0.0 {
        ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((pax - bax * h).powi(2) + (pay - bay * h).powi(2)).sqrt()
}

/// Signed distance to a rounded vertical trapezoid (used for the fluted wrapper cup).
#[inline]
fn sd_cup(u: f32, v: f32) -> f32 {
    const Y0: f32 = 0.14;
    const Y1: f32 = 0.67;
    const HW0: f32 = 0.45;
    const HW1: f32 = 0.31;
    const ROUND: f32 = 0.06;
    let t = ((v - Y0) / (Y1 - Y0)).clamp(0.0, 1.0);
    let hw = HW0 + (HW1 - HW0) * t - ROUND;
    let qx = u.abs() - hw;
    let qy = (v - (Y0 + Y1) * 0.5).abs() - ((Y1 - Y0) * 0.5 - ROUND);
    let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    out + inside - ROUND
}

/// Sample one sub-pixel at normalized badge coordinates `(u, v)` in `[-1, 1]`.
fn sample_cupcake(u: f32, v: f32, diameter: u32, accent: [u8; 3], accent_2: [u8; 3]) -> [f32; 4] {
    let d_f = diameter as f32;
    let aa = (1.15 / d_f).max(0.015);
    let compact = diameter < 18;
    let detailed = diameter >= 20;

    let acc = rgb_f(accent);
    let acc2 = rgb_f(accent_2);
    let vanilla = rgb_f([0xFF, 0xF5, 0xE4]);
    let vanilla_hi = rgb_f([0xFF, 0xFB, 0xF2]);
    let acc_hi = rgb_f(blend_rgb(accent, [0xFF, 0xF8, 0xE6], 0.42));
    let acc_shade = rgb_f(blend_rgb(accent, [0x70, 0x46, 0x16], 0.24));
    let tier2_top = mix_f(acc, vanilla, 0.72);
    let tier2_bot = mix_f(acc, vanilla, 0.30);
    let cherry_hi = rgb_f(blend_rgb(accent_2, [0xFF, 0xE8, 0xF0], 0.48));
    let cherry_deep = rgb_f(blend_rgb(accent_2, [0x6E, 0x18, 0x38], 0.38));

    let mut out = [0.0f32; 4];

    // 1. Circular dark-espresso radial badge (always dark so frosting pops on light & dark themes).
    let d_badge = sd_circle(u, v, 0.0, 0.0, 0.99);
    let badge_a = fill_cov(d_badge, aa);
    if badge_a <= 0.0 {
        return out;
    }
    let glow_d = (((u + 0.14).powi(2) + (v + 0.30).powi(2)).sqrt() / 1.35).clamp(0.0, 1.0);
    let bg = mix_f(rgb_f([0x2E, 0x23, 0x1D]), rgb_f([0x12, 0x0E, 0x0C]), glow_d);
    over(&mut out, bg, badge_a);

    // 2. Fluted cocoa wrapper cup.
    let d_cup = sd_cup(u, v);
    let cup_a = fill_cov(d_cup, aa);
    if cup_a > 0.0 {
        let side_t = ((u + 0.45) / 0.90).clamp(0.0, 1.0);
        let cup_base = if side_t < 0.35 {
            mix_f(rgb_f([0x4A, 0x34, 0x27]), rgb_f([0x78, 0x56, 0x41]), side_t / 0.35)
        } else {
            mix_f(rgb_f([0x78, 0x56, 0x41]), rgb_f([0x3A, 0x28, 0x1E]), (side_t - 0.35) / 0.65)
        };
        let mut cup_col = cup_base;
        let pleat_r = if compact { 0.038 } else { 0.030 };
        for rib in [-0.25f32, 0.0, 0.25] {
            let dp = sd_segment(u, v, rib, 0.18, rib * 0.70, 0.64) - pleat_r;
            let pa = fill_cov(dp, aa) * 0.72;
            cup_col = mix_f(cup_col, rgb_f([0xA6, 0x7C, 0x5E]), pa);
        }
        if !compact {
            for groove in [-0.125f32, 0.125] {
                let dg = sd_segment(u, v, groove, 0.19, groove * 0.70, 0.63) - 0.018;
                let ga = fill_cov(dg, aa) * 0.52;
                cup_col = mix_f(cup_col, rgb_f([0x28, 0x1A, 0x12]), ga);
            }
        }
        over(&mut out, cup_col, cup_a * badge_a);
    }

    // 3. 3-tier swirled whipped ButterCream frosting.
    let d_t1 = sd_segment(u, v, -0.35, 0.02, 0.35, 0.02) - 0.185;
    let a_t1 = fill_cov(d_t1, aa);
    if a_t1 > 0.0 {
        let t = ((v + 0.16) / 0.36).clamp(0.0, 1.0);
        let col = mix_f(acc_hi, acc_shade, t);
        over(&mut out, col, a_t1 * badge_a);
    }

    let d_t2 = sd_segment(u, v, -0.22, -0.17, 0.22, -0.17) - 0.16;
    let a_t2 = fill_cov(d_t2, aa);
    if a_t2 > 0.0 {
        let t = ((v + 0.33) / 0.31).clamp(0.0, 1.0);
        let col = mix_f(tier2_top, tier2_bot, t);
        over(&mut out, col, a_t2 * badge_a);
    }

    let d_t3 = sd_segment(u, v, -0.08, -0.34, 0.08, -0.34) - 0.145;
    let a_t3 = fill_cov(d_t3, aa);
    if a_t3 > 0.0 {
        let t = ((v + 0.48) / 0.28).clamp(0.0, 1.0);
        let col = mix_f(vanilla_hi, mix_f(vanilla, acc, 0.35), t);
        over(&mut out, col, a_t3 * badge_a);
    }

    // 4. Pastel sprinkles on larger badges so compact icons stay bright and crisp.
    if detailed {
        let mint = rgb_f([0x6E, 0xE7, 0xA8]);
        for &(sx, sy, col) in &[
            (-0.27f32, 0.01f32, acc2),
            (0.02, 0.05, mint),
            (0.28, -0.01, vanilla_hi),
            (-0.14, -0.16, mint),
            (0.16, -0.15, acc2),
        ] {
            let ds = sd_circle(u, v, sx, sy, 0.042);
            over(&mut out, col, fill_cov(ds, aa) * badge_a);
        }
    }

    // 5. Curved cherry stem (drawn at >=18 px so tiny badges stay clean).
    if !compact {
        let d_stem = sd_segment(u, v, 0.03, -0.66, 0.20, -0.80) - 0.034;
        over(&mut out, rgb_f([0x9B, 0x72, 0x55]), fill_cov(d_stem, aa) * badge_a);
    }

    // 6. Glossy Berry Frosting cherry perched on top + crisp cream specular highlight.
    let cherry_r = if compact { 0.205 } else { 0.18 };
    let d_cherry = sd_circle(u, v, 0.0, -0.57, cherry_r);
    let cherry_a = fill_cov(d_cherry, aa);
    if cherry_a > 0.0 {
        let cd = (((u + 0.06).powi(2) + (v + 0.63).powi(2)).sqrt() / (cherry_r * 1.45)).clamp(0.0, 1.0);
        let col = if cd < 0.40 {
            mix_f(cherry_hi, acc2, cd / 0.40)
        } else {
            mix_f(acc2, cherry_deep, (cd - 0.40) / 0.60)
        };
        over(&mut out, col, cherry_a * badge_a);
        let d_spec = sd_circle(u, v, -0.065, -0.635, if compact { 0.058 } else { 0.050 });
        over(&mut out, vanilla_hi, fill_cov(d_spec, aa) * 0.88 * badge_a);
    }

    // 7. Signature outer Gold -> Berry Rose gradient ring.
    let ring_hw = (0.056_f32).max(1.20 / d_f);
    let d_ring = (sd_circle(u, v, 0.0, 0.0, 0.99 - ring_hw)).abs() - ring_hw;
    let ring_a = fill_cov(d_ring, aa);
    if ring_a > 0.0 {
        let t = ((u + v) * 0.40 + 0.5).clamp(0.0, 1.0);
        let ring_col = if t < 0.45 {
            mix_f(acc_hi, acc, t / 0.45)
        } else {
            mix_f(acc, acc2, (t - 0.45) / 0.55)
        };
        over(&mut out, ring_col, ring_a);
    }

    out
}

/// Returns a cached `diameter x diameter` straight-alpha RGBA sprite for the active palette.
pub(super) fn cupcake_sprite(diameter: u32, pal: &OverlayPalette) -> Arc<Vec<[u8; 4]>> {
    let diameter = diameter.clamp(8, 128);
    let key: SpriteKey = (diameter, pal.accent, pal.accent_2);
    static CACHE: OnceLock<Mutex<SpriteCache>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Some((_, hit)) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(k, _)| *k == key)
    {
        return Arc::clone(hit);
    }

    // 4x4 supersampling keeps the badge ring, pleats, frosting tiers, and cherry razor-sharp
    // even at compact 12-18 px sizes.
    const SS: usize = 4;
    let inv_n = 1.0 / ((SS * SS) as f32);
    let inv_d = 2.0 / (diameter as f32);
    let mut pixels = vec![[0u8; 4]; (diameter * diameter) as usize];
    for py in 0..diameter {
        for px in 0..diameter {
            let mut acc = [0.0f32; 4];
            for sy in 0..SS {
                let v = (py as f32 + (sy as f32 + 0.5) / SS as f32) * inv_d - 1.0;
                for sx in 0..SS {
                    let u = (px as f32 + (sx as f32 + 0.5) / SS as f32) * inv_d - 1.0;
                    let s = sample_cupcake(u, v, diameter, pal.accent, pal.accent_2);
                    acc[0] += s[0];
                    acc[1] += s[1];
                    acc[2] += s[2];
                    acc[3] += s[3];
                }
            }
            let a = (acc[3] * inv_n).clamp(0.0, 1.0);
            let dst = &mut pixels[(py * diameter + px) as usize];
            if a > 0.002 {
                // Convert accumulated premultiplied RGB back to straight-alpha RGBA.
                let un = |c: f32| ((c * inv_n / a).clamp(0.0, 1.0) * 255.0).round() as u8;
                *dst = [un(acc[0]), un(acc[1]), un(acc[2]), (a * 255.0).round() as u8];
            }
        }
    }

    let sprite = Arc::new(pixels);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_CACHED_SPRITES {
        guard.remove(0);
    }
    guard.push((key, Arc::clone(&sprite)));
    sprite
}

/// Blends the ButterCream Cupcake badge onto an opaque RGB pixel buffer (`overlay.rs` panels).
#[allow(clippy::too_many_arguments)]
pub(super) fn draw_on_rgb(
    pixels: &mut [[u8; 3]],
    width: u32,
    height: u32,
    x0: i32,
    y0: i32,
    diameter: u32,
    pal: &OverlayPalette,
) {
    if diameter == 0 || width == 0 || height == 0 {
        return;
    }
    let sprite = cupcake_sprite(diameter, pal);
    let w_i = width as i32;
    let h_i = height as i32;
    for sy in 0..diameter as i32 {
        let dy = y0 + sy;
        if dy < 0 || dy >= h_i {
            continue;
        }
        let row = dy as usize * width as usize;
        for sx in 0..diameter as i32 {
            let dx = x0 + sx;
            if dx < 0 || dx >= w_i {
                continue;
            }
            let [r, g, b, a] = sprite[(sy as u32 * diameter + sx as u32) as usize];
            if a == 0 {
                continue;
            }
            let dst = &mut pixels[row + dx as usize];
            if a == 255 {
                *dst = [r, g, b];
            } else {
                let af = f32::from(a) / 255.0;
                *dst = [
                    (f32::from(dst[0]) + (f32::from(r) - f32::from(dst[0])) * af).round() as u8,
                    (f32::from(dst[1]) + (f32::from(g) - f32::from(dst[1])) * af).round() as u8,
                    (f32::from(dst[2]) + (f32::from(b) - f32::from(dst[2])) * af).round() as u8,
                ];
            }
        }
    }
}

/// Normalizes a version tag string to bare `x.y.z...` (strips a single leading `v`/`V`).
pub(super) fn clean_version(raw: &str) -> &str {
    let trimmed = raw.trim();
    match trimmed.strip_prefix(['v', 'V']) {
        Some(rest) if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) => rest,
        _ => trimmed,
    }
}

/// Display label for the ButterCream version badge (e.g. `"v6.11.1"`).
pub(super) fn version_label() -> String {
    format!("v{}", clean_version(super::VERSION))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cupcake_sprite_renders_opaque_badge_ring_and_berry_cherry_at_small_and_full_sizes() {
        let pal = OverlayPalette::BUTTERCREAM;
        for d in [12u32, 16, 20, 28] {
            let s = cupcake_sprite(d, &pal);
            assert_eq!(s.len(), (d * d) as usize);
            // Outer corners must remain transparent.
            assert_eq!(s[0][3], 0, "corner must be transparent at {d}px");
            // Center must be opaque frosting/cupcake.
            let mid = s[(d / 2 * d + d / 2) as usize];
            assert!(mid[3] > 200, "center must be opaque at {d}px: {mid:?}");
            // Top-center region must contain bright Berry Rose cherry pixels (R > G, high R).
            let has_berry = (0..d / 2)
                .flat_map(|y| (d / 4..d * 3 / 4).map(move |x| (x, y)))
                .any(|(x, y)| {
                    let [r, g, b, a] = s[(y * d + x) as usize];
                    a > 180 && r > 180 && r > g.saturating_add(40) && b > 80
                });
            assert!(has_berry, "cupcake must show berry cherry at {d}px");
            // Middle band must contain warm ButterCream gold/vanilla frosting.
            let has_cream = (d / 4..d * 3 / 4)
                .flat_map(|y| (d / 4..d * 3 / 4).map(move |x| (x, y)))
                .any(|(x, y)| {
                    let [r, g, _b, a] = s[(y * d + x) as usize];
                    a > 180 && r > 200 && g > 165
                });
            assert!(has_cream, "cupcake must show cream/gold frosting at {d}px");
        }
        assert_eq!(clean_version("v6.11.1"), "6.11.1");
        assert_eq!(clean_version("V6.12.0"), "6.12.0");
        assert_eq!(clean_version("6.11.1"), "6.11.1");
        assert!(version_label().starts_with('v'));
    }
}
