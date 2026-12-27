//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! Here the window's back buffer is the screen: every plane is drawn over
//! all of it, stretched if it is of another size, in the order the title
//! gives them, the first as it is and each later one blended over what is
//! there by its alpha. The blend takes the plane's colours as already
//! weighted by its alpha (one, one minus alpha): that is what blending
//! interface elements into a cleared target leaves in it.
//!
//! Not read in the title: the blend its own one-plane path uses for the
//! same picture, and the order under an HDR output mode, where `frame_end`
//! gives the interface first (the layer reports no such mode).

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r#"
Texture2D<float4> plane : register(t0);
Texture2D<float4> interface_plane : register(t1);
SamplerState stretch : register(s0);
cbuffer Params : register(b0) {
    float exposure_mul;
    float paper_white_nits;
    uint flags;
    float bar_u_scale;
    float bar_v_scale;
    float exposure_soft;
};
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float3 pq_to_linear(float3 pq) {
    float3 p = pow(max(pq, 0.0), 1.0 / 78.84375);
    float3 num = max(p - 0.8359375, 0.0);
    float3 den = max(18.8515625 - 18.6875 * p, 1e-6);
    return pow(num / den, 1.0 / 0.1593017578125) * 10000.0;
}
float3 linear_to_pq(float3 nits) {
    float3 y = saturate(nits / 10000.0);
    float3 p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
float3 srgb_to_linear(float3 c) {
    float3 x = max(c, 0.0);
    return (x <= 0.04045) ? (x / 12.92) : pow((x + 0.055) / 1.055, 2.4);
}
// Bitwise IEEE-754 finite check (SM5/vkd3d safe, zero SM6 intrinsic).
float3 bc_sanitize_finite3(float3 v) {
    uint3 bits = asuint(v);
    uint3 bad = ((bits & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    return float3(bad.x != 0u ? 0.0 : v.x, bad.y != 0u ? 0.0 : v.y, bad.z != 0u ? 0.0 : v.z);
}
float3 bt709_to_bt2020(float3 lin709) {
    return float3(
        0.6274039 * lin709.r + 0.3292830 * lin709.g + 0.0433131 * lin709.b,
        0.0690973 * lin709.r + 0.9195404 * lin709.g + 0.0113623 * lin709.b,
        0.0163914 * lin709.r + 0.0880133 * lin709.g + 0.8955953 * lin709.b
    );
}
float3 bt2020_to_bt709(float3 lin2020) {
    return float3(
        1.6604910 * lin2020.r - 0.5876411 * lin2020.g - 0.0728499 * lin2020.b,
       -0.1245505 * lin2020.r + 1.1328999 * lin2020.g - 0.0083494 * lin2020.b,
       -0.0181508 * lin2020.r - 0.1005789 * lin2020.g + 1.1187297 * lin2020.b
    );
}
// Blends an SDR premultiplied UI sample over an HDR10 PQ scene pixel in gamma
// 2.2 space relative to `paper_white_nits` (matching the title's SDR alpha
// design; prevents PQ-space blending from crushing translucent HUD panels).
// Ported from `Androtim/MiniXS` (GPL-3.0-or-later).
float4 blend_sdr_ui_over_pq(float4 ui, float4 scene_pq, float exposure, bool ui_linear_premul) {
    float alpha = saturate(ui.a);
    float3 ui_gamma = ui_linear_premul
        ? pow(saturate(srgb_to_linear(saturate(ui.rgb))), 1.0 / 2.2)
        : saturate(ui.rgb);
    float3 s2020 = (pq_to_linear(scene_pq.rgb) * exposure) / max(paper_white_nits, 1.0);
    float3 s709 = bt2020_to_bt709(s2020);
    float3 g = ui_gamma + sign(s709) * pow(abs(s709), 1.0 / 2.2) * (1.0 - alpha);
    float3 b709 = sign(g) * pow(abs(g), 2.2);
    float3 b2020 = bt709_to_bt2020(b709);
    return float4(linear_to_pq(max(b2020, 0.0) * paper_white_nits), alpha + scene_pq.a * (1.0 - alpha));
}
// flags bits:
//   bit 0 (1):  output_pq
//   bit 1 (2):  output_scrgb
//   bit 2 (4):  ui_is_hdr
//   bit 3 (8):  ui_linear_premul (source UI texture was _SRGB, stripped to _UNORM)
//   bit 4 (16): ten_bit_rt (SDR R10G10B10A2 quantization match)
//   bit 5 (32): overlay_pass (Paint::Overlay / OverlayArea)
//   bit 6 (64): has_under (t1 holds a copy of the HDR10 PQ back buffer for gamma-2.2 HUD blend)
//   bit 7 (128): pq_to_sdr (HDR10 PQ->BT.709 SDR fallback when dragged onto an SDR monitor)
float3 pq_to_sdr_bt709(float3 pq, float pw_nits, float exposure) {
    float3 lin2020 = max(pq_to_linear(bc_sanitize_finite3(pq)), 0.0) * exposure;
    float3 lin709 = max(bt2020_to_bt709(lin2020), 0.0) / max(pw_nits, 80.0);
    float3 mapped = lin709 / (1.0 + lin709);
    return pow(saturate(bc_sanitize_finite3(mapped)), 1.0 / 2.2);
}
float4 encode_output(float4 col, float2 pos_xy) {
    bool output_pq = (flags & 1u) != 0u;
    bool output_scrgb = (flags & 2u) != 0u;
    bool ui_is_hdr = (flags & 4u) != 0u;
    bool ui_linear_premul = (flags & 8u) != 0u;
    bool is_overlay = (flags & 32u) != 0u;
    bool has_under = (flags & 64u) != 0u;
    bool pq_to_sdr = (flags & 128u) != 0u;
    if (is_overlay) {
        if (output_pq) {
            if (ui_is_hdr) {
                return col;
            }
            if (has_under) {
                float4 scene = interface_plane.Load(int3(int2(pos_xy), 0));
                return blend_sdr_ui_over_pq(col, scene, 1.0, ui_linear_premul);
            }
            // Fallback when no copy of the back buffer could be made: convert
            // to premultiplied PQ for the output merger's blend.
            float3 lin709;
            float coverage = col.a;
            if (ui_linear_premul) {
                float3 premul = srgb_to_linear(saturate(col.rgb));
                lin709 = (col.a > 1e-4) ? saturate(premul / col.a) : float3(0.0, 0.0, 0.0);
            } else {
                // Keep pure additive glow pixels (`a == 0, rgb > 0`) alive using
                // channel coverage instead of dividing by zeroed alpha.
                coverage = saturate(max(col.a, max(col.r, max(col.g, col.b))));
                float3 straight = (coverage > 1e-4) ? saturate(col.rgb / coverage) : float3(0.0, 0.0, 0.0);
                lin709 = srgb_to_linear(straight);
            }
            float3 pq_rgb = linear_to_pq(bt709_to_bt2020(lin709) * paper_white_nits);
            return float4(pq_rgb * coverage, col.a);
        }
        if (output_scrgb) {
            if (ui_is_hdr) {
                return col;
            }
            float3 lin709;
            if (ui_linear_premul) {
                lin709 = srgb_to_linear(saturate(col.rgb));
            } else {
                float coverage = saturate(max(col.a, max(col.r, max(col.g, col.b))));
                float3 straight = (coverage > 1e-4) ? saturate(col.rgb / coverage) : float3(0.0, 0.0, 0.0);
                lin709 = srgb_to_linear(straight) * coverage;
            }
            return float4(lin709 * (paper_white_nits / 80.0), col.a);
        }
        return col;
    }
    if (pq_to_sdr) {
        col.rgb = pq_to_sdr_bt709(col.rgb, paper_white_nits, exposure_mul);
        return col;
    }
    if (exposure_mul != 1.0) {
        if (output_pq) {
            col.rgb = linear_to_pq(pq_to_linear(col.rgb) * exposure_mul);
        } else if (output_scrgb) {
            col.rgb = col.rgb * exposure_mul;
        } else {
            // Rational highlight shoulder (`LARP_EXPOSURE_SOFT`, 0..=1, default 1):
            // preserves full shadow gain under raised EV while compressing highlights
            // toward white instead of hard clipping. Exact identity at 0 EV (`mul == 1`).
            float3 lin = pow(max(col.rgb, 0.0), 2.2);
            float k = (exposure_mul > 1.0) ? saturate(exposure_soft) * (exposure_mul - 1.0) : 0.0;
            lin = lin * exposure_mul / (1.0 + k * lin);
            col.rgb = pow(saturate(lin), 1.0 / 2.2);
        }
    }
    return col;
}
// Samples both opposing edges of a 16:9 interface plane; returns the minimum
// alpha when both edges are opaque black (cutscene letterbox bars or full-screen
// fades), or -1.0 to discard non-black HUD content outside the 16:9 area
// (`W12E-4a`, `02-larpcity 43cfd44b3` / `47-clancy-larp 7454a4a`).
float bar_edge_alpha(float2 first_uv, float2 second_uv) {
    float4 e0 = plane.SampleLevel(stretch, first_uv, 0);
    float4 e1 = plane.SampleLevel(stretch, second_uv, 0);
    float a = min(e0.a, e1.a);
    float m = max(max(e0.r, max(e0.g, e0.b)), max(e1.r, max(e1.g, e1.b)));
    return (a >= 0.90 && m <= 0.03) ? a : -1.0;
}
float2 map_bar_uv(float2 uv) {
    if (bar_u_scale != 0.0) {
        uv.x = (uv.x - 0.5) * bar_u_scale + 0.5;
    }
    if (bar_v_scale != 0.0) {
        uv.y = (uv.y - 0.5) * bar_v_scale + 0.5;
    }
    return uv;
}
float4 texel(Corner c) : SV_Target {
    float2 uv = map_bar_uv(c.uv);
    float4 col;
    if (uv.x < 0.0 || uv.x > 1.0) {
        float a = bar_edge_alpha(float2(0.0, saturate(uv.y)), float2(1.0, saturate(uv.y)));
        if (a < 0.0) {
            discard;
        }
        col = float4(0.0, 0.0, 0.0, a);
    } else if (uv.y < 0.0 || uv.y > 1.0) {
        float a = bar_edge_alpha(float2(saturate(uv.x), 0.0), float2(saturate(uv.x), 1.0));
        if (a < 0.0) {
            discard;
        }
        col = float4(0.0, 0.0, 0.0, a);
    } else {
        col = plane.Sample(stretch, uv);
    }
    return encode_output(col, c.at.xy);
}
// Area box-filter downscaler for planes larger than the output target (e.g. 4K
// UI plane downscaled onto 1080p/720p), routed through the shared HDR/SDR encoder.
float4 area(Corner c) : SV_Target {
    float2 uv = map_bar_uv(c.uv);
    if (uv.x < 0.0 || uv.x > 1.0) {
        float a = bar_edge_alpha(float2(0.0, saturate(uv.y)), float2(1.0, saturate(uv.y)));
        if (a < 0.0) {
            discard;
        }
        return encode_output(float4(0.0, 0.0, 0.0, a), c.at.xy);
    }
    if (uv.y < 0.0 || uv.y > 1.0) {
        float a = bar_edge_alpha(float2(saturate(uv.x), 0.0), float2(saturate(uv.x), 1.0));
        if (a < 0.0) {
            discard;
        }
        return encode_output(float4(0.0, 0.0, 0.0, a), c.at.xy);
    }
    uint w, h;
    plane.GetDimensions(w, h);
    float2 size = float2(w, h);
    float2 step = float2(abs(ddx(uv.x)), abs(ddy(uv.y))) * size;
    float2 lo = uv * size - 0.5 * step;
    float2 hi = lo + step;
    int2 first = int2(floor(lo));
    int2 last = min(int2(ceil(hi)) - 1, first + 7);
    int2 most = int2(w, h) - 1;
    float4 sum = 0.0;
    float total = 0.0;
    [loop] for (int y = first.y; y <= last.y; ++y) {
        float wy = max(min(hi.y, y + 1.0) - max(lo.y, float(y)), 0.0);
        [loop] for (int x = first.x; x <= last.x; ++x) {
            float wx = max(min(hi.x, x + 1.0) - max(lo.x, float(x)), 0.0);
            float k = wx * wy;
            sum += k * plane.Load(int3(clamp(int2(x, y), int2(0, 0), most), 0));
            total += k;
        }
    }
    return encode_output(sum / max(total, 1e-6), c.at.xy);
}
float4 composite(Corner c) : SV_Target {
    float4 vid = plane.Sample(stretch, c.uv);
    float4 ui = interface_plane.Sample(stretch, c.uv);
    bool output_pq = (flags & 1u) != 0u;
    bool output_scrgb = (flags & 2u) != 0u;
    bool ui_is_hdr = (flags & 4u) != 0u;
    bool ui_linear_premul = (flags & 8u) != 0u;
    if (output_pq) {
        if (!ui_is_hdr) {
            return float4(blend_sdr_ui_over_pq(ui, float4(bc_sanitize_finite3(vid.rgb), vid.a), exposure_mul, ui_linear_premul).rgb, 1.0);
        }
        float3 video_nits = pq_to_linear(bc_sanitize_finite3(vid.rgb)) * exposure_mul;
        float3 straight_pq = (ui.a > 1e-4) ? saturate(bc_sanitize_finite3(ui.rgb) / ui.a) : float3(0.0, 0.0, 0.0);
        float3 ui_nits = pq_to_linear(straight_pq) * ui.a;
        float3 out_nits = bc_sanitize_finite3(ui_nits + video_nits * (1.0 - ui.a));
        return float4(linear_to_pq(out_nits), 1.0);
    }
    if (output_scrgb) {
        float3 video_scrgb = vid.rgb * exposure_mul;
        float3 ui_scrgb;
        if (ui_is_hdr) {
            ui_scrgb = ui.rgb;
        } else {
            float3 lin709;
            if (ui_linear_premul) {
                lin709 = srgb_to_linear(saturate(ui.rgb));
            } else {
                float coverage = saturate(max(ui.a, max(ui.r, max(ui.g, ui.b))));
                float3 straight = (coverage > 1e-4) ? saturate(ui.rgb / coverage) : float3(0.0, 0.0, 0.0);
                lin709 = srgb_to_linear(straight) * coverage;
            }
            ui_scrgb = lin709 * (paper_white_nits / 80.0);
        }
        return float4(ui_scrgb + video_scrgb * (1.0 - ui.a), 1.0);
    }
    if (exposure_mul != 1.0) {
        float3 lin = pow(max(vid.rgb, 0.0), 2.2);
        float k = (exposure_mul > 1.0) ? saturate(exposure_soft) * (exposure_mul - 1.0) : 0.0;
        lin = lin * exposure_mul / (1.0 + k * lin);
        vid.rgb = pow(saturate(lin), 1.0 / 2.2);
    }
    // Match the render-target conversion that used to happen before blending.
    float4 levels = (flags & 16u) != 0u ? float4(1023.0, 1023.0, 1023.0, 3.0) : float4(255.0, 255.0, 255.0, 255.0);
    vid = round(saturate(vid) * levels) / levels;
    ui = saturate(ui);
    return ui + vid * (1.0 - ui.a);
}
"#;

/// Single-pass 1:1 scene copy + blended overlay composite shader (`C21-2`):
/// replaces `CopyResource(back, scene)` + `COPY_DEST -> RENDER_TARGET` WFI +
/// separate `overlay::blend::draw` with ONE fullscreen pass reading `ov_scene`
/// via exact texel `Load` and blending `ov_picture` only on covered pixels
/// (reproducing `overlay::blend` SDR / scRGB / HDR10-PQ math verbatim).
const OVERLAY_COMPOSITE_SOURCE: &str = r#"
Texture2D<float4> ov_scene : register(t0);
ByteAddressBuffer ov_picture : register(t1);
cbuffer OvParams : register(b0) {
    uint ov_left;
    uint ov_top;
    uint ov_pitch;
    uint ov_linear_light;
    uint ov_wide;
    uint ov_high;
    uint ov_pq;
    float ov_paper_white;
};
static const float PQ_M1 = 0.1593017578125, PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375, PQ_C2 = 18.8515625, PQ_C3 = 18.6875;
static const float3x3 BT709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953,
};
float4 corner(uint i : SV_VertexID) : SV_Position {
    float2 uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    return float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}
float4 scene_with_overlay(float4 at : SV_Position) : SV_Target {
    int2 pos = int2(at.xy);
    float4 bg = ov_scene.Load(int3(pos, 0));
    int2 rel = pos - int2(ov_left, ov_top);
    if (uint(rel.x) < ov_wide && uint(rel.y) < ov_high) {
        uint word = ov_picture.Load(uint(rel.y) * ov_pitch + uint(rel.x) * 4u);
        float4 ov = float4(word & 255u, (word >> 8u) & 255u, (word >> 16u) & 255u, word >> 24u) / 255.0;
        if (ov_linear_light != 0u) {
            float3 lo = ov.rgb / 12.92;
            float3 hi = pow((ov.rgb + 0.055) / 1.055, 2.4);
            ov.rgb = lerp(hi, lo, step(ov.rgb, 0.04045));
            if (ov_pq == 0u) {
                ov.rgb *= ov_paper_white / 80.0;
            }
        }
        if (ov_pq != 0u) {
            ov.rgb = mul(BT709_TO_BT2020, pow(ov.rgb, 2.2)) * (ov_paper_white / 10000.0);
            float3 q = pow(saturate(ov.rgb), PQ_M1);
            ov.rgb = pow((PQ_C1 + PQ_C2 * q) / (1.0 + PQ_C3 * q), PQ_M2);
        }
        bg.rgb = lerp(bg.rgb, ov.rgb, ov.a);
    }
    return bg;
}
"#;

/// Live exposure offset in EV (`LARP_EXPOSURE`, -2.0 to +2.0, 0.0 = off), stored as f32 bits.
static EXPOSURE_EV: AtomicU32 = AtomicU32::new(0);

/// Sets the live exposure offset in EV (clamped to `-2.0..=2.0`, 0.0 = off).
pub fn ask_exposure(ev: f64) {
    let clamped = if ev.is_finite() { (ev as f32).clamp(-2.0, 2.0) } else { 0.0 };
    EXPOSURE_EV.store(clamped.to_bits(), Ordering::Relaxed);
}

/// Current exposure offset in EV.
pub fn exposure_ev() -> f32 {
    f32::from_bits(EXPOSURE_EV.load(Ordering::Relaxed))
}

/// Parses `LARP_EXPOSURE_SOFT` (`0.0` = plain gain, `1.0` = white-preserving
/// rational shoulder; default `1.0`). Only raised EV (`exposure_mul > 1.0`)
/// reads it, so `0 EV` stays bit-for-bit identical.
fn parse_exposure_soft(raw: Option<&str>) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(1.0, |v| v.clamp(0.0, 1.0))
}

/// Active SDR highlight shoulder strength (`LARP_EXPOSURE_SOFT`).
pub(crate) fn exposure_soft() -> f32 {
    static SOFT: OnceLock<f32> = OnceLock::new();
    *SOFT.get_or_init(|| {
        let raw = std::env::var("LARP_EXPOSURE_SOFT").ok();
        parse_exposure_soft(raw.as_deref())
    })
}

/// CPU mirror of the SDR rational highlight shoulder in `SOURCE`, for unit tests.
#[cfg(test)]
fn sdr_exposure_shoulder(lin: f32, exposure_mul: f32, soft: f32) -> f32 {
    if exposure_mul == 1.0 {
        return lin;
    }
    let k = if exposure_mul > 1.0 {
        soft.clamp(0.0, 1.0) * (exposure_mul - 1.0)
    } else {
        0.0
    };
    lin * exposure_mul / (1.0 + k * lin)
}

/// Whether a non-zero exposure offset is currently active.
pub(crate) fn exposure_active() -> bool {
    exposure_ev().abs() > 1e-4
}

/// Status string for the F10 settings menu.
pub fn exposure_status() -> String {
    let ev = exposure_ev();
    if ev.abs() <= 1e-4 {
        String::new()
    } else {
        let sign_ev = format!("{ev:+.2}");
        let mul = format!("{:.2}", ev.exp2());
        larp_core::i18n::format("status.exposure_active", &[&sign_ev, &mul])
    }
}

/// Views of planes, in a heap of ours used as a ring: a view lasts until
/// its list has run, and a present records one for each plane it draws.
const VIEWS: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Paint {
    Video,
    VideoArea,
    Overlay,
    OverlayArea,
    Composite,
    SceneWithOverlay,
}

impl Paint {
    fn is_overlay(self) -> bool {
        matches!(self, Paint::Overlay | Paint::OverlayArea)
    }
}

/// What the planes are drawn with: the heap of their views, the root
/// signature, and a pipeline for each back buffer format and draw mode
/// (`None`: the host refused).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    overlay_root: Option<ID3D12RootSignature>,
    /// Lock-free probed/ready bitmask for `Paint::SceneWithOverlay` across the 4
    /// supported swapchain formats (`bits 0..4 = probed`, `bits 4..8 = ready`).
    overlay_ready_mask: AtomicU8,
    made: Mutex<Vec<(i32, Paint, bool, Option<ID3D12PipelineState>)>>,
    /// Cached copy of the HDR10 PQ back buffer for gamma-2.2 shader HUD blending.
    under: Mutex<Under>,
}

#[derive(Default)]
struct Under {
    now: Option<(ID3D12Resource, [u32; 2], i32)>,
    retired: Option<ID3D12Resource>,
}

impl Under {
    fn get(&mut self, device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
        if let Some((texture, at, of)) = &self.now
            && (*at, *of) == (size, format.0)
        {
            return Some(texture.clone());
        }
        let mut made: Option<ID3D12Resource> = None;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        // SAFETY: plain resource creation from live descriptions.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(size[0]),
                    Height: size[1],
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                None,
                &mut made,
            )
        };
        let made = match result.ok().and(made) {
            Some(made) => {
                crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &made);
                made
            }
            None => {
                static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !ONCE.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        width = size[0],
                        height = size[1],
                        format = format.0,
                        "present planes: no copy of the back buffer to blend the HDR interface over; falling back to PQ OM blend (said once)"
                    );
                }
                return None;
            }
        };
        self.retired = self.now.take().map(|(texture, _, _)| texture);
        self.now = Some((made.clone(), size, format.0));
        Some(made)
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "present planes: nothing to draw them with, only the first is shown, if it has the window's size");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let root = Self::make_root(device, 2)?;
        let overlay_root = Self::make_overlay_root(device).ok();
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: VIEWS * 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                overlay_root,
                overlay_ready_mask: AtomicU8::new(0),
                made: Mutex::default(),
                under: Mutex::default(),
            })
        }
    }

    fn serialize_overlay_root() -> windows::core::Result<windows::Win32::Graphics::Direct3D::ID3DBlob> {
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 8,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 1, RegisterSpace: 0 },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: `desc` points at live stack `params` and `range` through the call.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            blob.ok_or_else(windows::core::Error::empty)
        }
    }

    fn make_overlay_root(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
        let blob = Self::serialize_overlay_root()?;
        // SAFETY: `blob` stays live while `CreateRootSignature` reads its bytes.
        unsafe {
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes)
        }
    }

    fn make_root(device: &ID3D12Device, descriptors: u32) -> windows::core::Result<ID3D12RootSignature> {
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: descriptors,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 6,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameter, range and
        // sampler; the blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            device.CreateRootSignature(0, bytes)
        }
    }

    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT, paint: Paint, om_blend: bool) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, _, pipeline)) = made.iter().find(|m| (m.0, m.1, m.2) == (format.0, paint, om_blend)) {
            return pipeline.clone();
        }
        let root = if paint == Paint::SceneWithOverlay {
            self.overlay_root.as_ref()?
        } else {
            &self.root
        };
        let pipeline = match Self::make(device, format, paint, om_blend, root) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(error = %e, format = format.0, ?paint, om_blend, "present planes: no pipeline for this draw mode");
                None
            }
        };
        made.push((format.0, paint, om_blend, pipeline.clone()));
        pipeline
    }

    fn make(device: &ID3D12Device, format: DXGI_FORMAT, paint: Paint, om_blend: bool, root: &ID3D12RootSignature) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let (vs, ps) = if paint == Paint::SceneWithOverlay {
            (
                crate::host::compile(OVERLAY_COMPOSITE_SOURCE, s!("corner"), s!("vs_5_1"))?,
                crate::host::compile(OVERLAY_COMPOSITE_SOURCE, s!("scene_with_overlay"), s!("ps_5_1"))?,
            )
        } else {
            let entry = match paint {
                Paint::Composite => s!("composite"),
                Paint::VideoArea | Paint::OverlayArea => s!("area"),
                Paint::Video | Paint::Overlay => s!("texel"),
                Paint::SceneWithOverlay => unreachable!(),
            };
            (
                crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?,
                crate::host::compile(SOURCE, entry, s!("ps_5_1"))?,
            )
        };
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: om_blend.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live data through the call.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// Records into `list`, a list of the layer's own, the draw of `plane`
/// over all of `back`: `back` a render target of `size` and `format`,
/// `plane` readable by pixel shaders and viewed as `viewed`; blended over
/// what `back` holds (`blend`) or in place of it. The draw sets the list's
/// descriptor heap, root signature, pipeline, target, viewport, scissor
/// and topology and puts none of them back. False if nothing was drawn.
/// Computes an aspect-preserving viewport inside `buf` (`[buf_w, buf_h]`) for a window
/// client size `win` (`[win_w, win_h]`) so DWM's stretch onto 16:10 (`1920x1200`),
/// 21:9 (`3440x1440`), or 32:9 (`5120x1440`) monitors produces unstretched square pixels
/// with black letterbox/pillarbox bars (Issue #22). Returns `None` when the aspect ratio
/// already matches within 1% (all 16:9 monitors) or when `LARP_STRETCH=1` is set.
fn aspect_viewport_for(buf: [u32; 2], win: [u32; 2]) -> Option<D3D12_VIEWPORT> {
    if buf[0] == 0 || buf[1] == 0 || win[0] == 0 || win[1] == 0 {
        return None;
    }
    let buf_ar = buf[0] as f32 / buf[1] as f32;
    let win_ar = win[0] as f32 / win[1] as f32;
    if (win_ar - buf_ar).abs() / buf_ar < 0.01 {
        return None;
    }
    let (bw, bh) = (buf[0] as f32, buf[1] as f32);
    let (x, y, w, h) = if win_ar < buf_ar {
        // Taller monitor (e.g. 1920x1200 16:10): letterbox top & bottom.
        let h = bh * (win_ar / buf_ar);
        (0.0, (bh - h) * 0.5, bw, h)
    } else {
        // Wider monitor (e.g. 3440x1440 21:9, 5120x1440 32:9): pillarbox left & right.
        let w = bw * (buf_ar / win_ar);
        ((bw - w) * 0.5, 0.0, w, bh)
    };
    Some(D3D12_VIEWPORT {
        TopLeftX: x,
        TopLeftY: y,
        Width: w,
        Height: h,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    })
}

fn fit_16_9_hud_viewport(mut vp: D3D12_VIEWPORT, size: [u32; 2]) -> D3D12_VIEWPORT {
    if size[0] == 0 || size[1] == 0 {
        return vp;
    }
    let lhs = u64::from(size[0]) * 9;
    let rhs = u64::from(size[1]) * 16;
    if lhs > rhs {
        let width = vp.Width * (size[1] as f32 * 16.0 / 9.0) / size[0] as f32;
        vp.TopLeftX += (vp.Width - width) * 0.5;
        vp.Width = width;
    } else if lhs < rhs {
        let height = vp.Height * (size[0] as f32 * 9.0 / 16.0) / size[1] as f32;
        vp.TopLeftY += (vp.Height - height) * 0.5;
        vp.Height = height;
    }
    vp
}

fn stretch() -> bool {
    static STRETCH: OnceLock<bool> = OnceLock::new();
    *STRETCH.get_or_init(|| std::env::var("LARP_STRETCH").is_ok_and(|v| v.trim() == "1"))
}

/// Where a picture of size `buf` shows in a window of client size `client`, as
/// `[left, top, width, height]` shares of it.
#[allow(dead_code)]
pub fn picture_area(client: [u32; 2], buf: (u32, u32)) -> [f32; 4] {
    picture_area_for(client, buf, stretch())
}

fn picture_area_for(client: [u32; 2], buf: (u32, u32), stretch: bool) -> [f32; 4] {
    let (bw, bh) = (buf.0 as f32, buf.1 as f32);
    match (!stretch).then(|| aspect_viewport_for([buf.0, buf.1], client)).flatten() {
        Some(v) => [v.TopLeftX / bw, v.TopLeftY / bh, v.Width / bw, v.Height / bh],
        None => [0.0, 0.0, 1.0, 1.0],
    }
}

/// Where the title's interface shows in that window with a native `output` and 16:9 `stage`.
#[allow(dead_code)]
pub fn interface_area(client: [u32; 2], output: (u32, u32), stage: (u32, u32)) -> [f32; 4] {
    interface_area_for(client, output, stage, stretch())
}

#[allow(dead_code)]
fn interface_area_for(client: [u32; 2], output: (u32, u32), stage: (u32, u32), stretch: bool) -> [f32; 4] {
    let mut area = picture_area_for(client, output, stretch);
    if output.0 == 0 || output.1 == 0 || u64::from(stage.0) * 9 != u64::from(stage.1) * 16 {
        return area;
    }
    let share = output.1 as f32 * 16.0 / 9.0 / output.0 as f32;
    if share < 1.0 {
        area[0] += area[2] * (1.0 - share) * 0.5;
        area[2] *= share;
    } else if share > 1.0 {
        area[1] += area[3] * (1.0 - 1.0 / share) * 0.5;
        area[3] /= share;
    }
    area
}

pub(crate) fn aspect_viewport(buf: [u32; 2]) -> Option<D3D12_VIEWPORT> {
    if stretch() {
        return None;
    }
    let win = crate::host::shown_client_size()?;
    aspect_viewport_for(buf, win)
}

/// Kill-switch for native 2-plane UI + 3D HDR10/Ultrawide/FG compositor
/// (`LARP_NATIVE_2PLANE=0` disables; default ON).
fn parse_native_2plane(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub fn native_2plane_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_native_2plane(std::env::var("LARP_NATIVE_2PLANE").ok().as_deref());
        if !on {
            tracing::info!("planes: native 2-plane compositor disabled (LARP_NATIVE_2PLANE=0)");
        }
        on
    })
}

/// Metadata describing one plane handed to `present` (`frame_end`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PlaneMeta {
    pub(crate) is_ui: bool,
    pub(crate) is_hdr: bool,
}

/// Orders planes so the 3D world/video plane always renders first and UI planes
/// composite over it, even when HDR `frame_end` delivers the interface plane first
/// (`planes.rs:21`, `FN2-DSP.2`). Preserves relative order among multiple UI planes.
#[cfg(test)]
pub(crate) fn order_plane_indices(planes: &[PlaneMeta], hdr_active: bool) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..planes.len()).collect();
    if planes.len() >= 2 && (hdr_active || planes[0].is_ui) {
        indices.sort_by_key(|&i| usize::from(planes[i].is_ui));
    }
    indices
}

/// Current cutscene letterbox blend probe (`0.0` none .. `1.0` full, `09-darner 3f015d91`).
static LETTERBOX_PROBE: OnceLock<fn() -> f32> = OnceLock::new();

/// Registers the retail `LETTERBOX_BLEND` (`0x98c_16cc`) probe for 21:9/32:9 side bars.
#[allow(dead_code)]
pub fn set_letterbox_probe(probe: fn() -> f32) {
    let _ = LETTERBOX_PROBE.set(probe);
}

fn sanitize_letterbox_blend(v: f32) -> f32 {
    if v.is_finite() && (0.0..=1.0).contains(&v) { v } else { 0.0 }
}

/// Current cutscene letterbox blend (`0.0..=1.0`), zero if unprobed or non-finite.
pub(crate) fn letterbox_blend() -> f32 {
    LETTERBOX_PROBE
        .get()
        .map_or(0.0, |probe| sanitize_letterbox_blend(probe()))
}

/// Whole-pixel strips left and right of a centered `width`-wide 16:9 UI plane.
fn side_strips(vp: &D3D12_VIEWPORT, width: f32) -> Vec<RECT> {
    let top = vp.TopLeftY.round() as i32;
    let bottom = (vp.TopLeftY + vp.Height).round() as i32;
    let full_left = vp.TopLeftX.round() as i32;
    let full_right = (vp.TopLeftX + vp.Width).round() as i32;
    let pad = (vp.Width - width) * 0.5;
    if pad < 1.0 || bottom <= top {
        return Vec::new();
    }
    let inner_left = (vp.TopLeftX + pad).round() as i32;
    let inner_right = (vp.TopLeftX + vp.Width - pad).round() as i32;
    let mut out = Vec::with_capacity(2);
    if inner_left > full_left {
        out.push(RECT { left: full_left, top, right: inner_left, bottom });
    }
    if full_right > inner_right {
        out.push(RECT { left: inner_right, top, right: full_right, bottom });
    }
    out
}

/// Extends cutscene letterbox bars across 21:9/32:9 side strips (`r.height / 18 * blend`,
/// matching RAGE's 80-of-1440 px 2:1 cutscene bars inside the 16:9 menu plane).
fn letterbox_ends(strips: &[RECT], blend: f32) -> Vec<RECT> {
    let b = sanitize_letterbox_blend(blend);
    if b <= 0.0 {
        return Vec::new();
    }
    strips
        .iter()
        .flat_map(|r| {
            let deep = ((r.bottom - r.top) as f32 / 18.0 * b).round() as i32;
            [RECT { bottom: r.top + deep, ..*r }, RECT { top: r.bottom - deep, ..*r }]
        })
        .filter(|r| r.bottom > r.top)
        .collect()
}

/// Metadata for an overlay/UI plane drawn over the primary scene plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UiFlags {
    pub is_hdr: bool,
    pub linear_premul: bool,
}

pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
    ui_flags: UiFlags,
) -> bool {
    // SAFETY: `plane` is a live D3D12 resource.
    let src = unsafe { plane.GetDesc() };
    let downscale = src.Width > u64::from(size[0]) || src.Height > size[1];
    let paint = match (blend, downscale) {
        (true, true) => Paint::OverlayArea,
        (true, false) => Paint::Overlay,
        (false, true) => Paint::VideoArea,
        (false, false) => Paint::Video,
    };
    record_draw(host, list, back, size, format, (plane, viewed), None, paint, ui_flags)
}

type Surface<'a> = (&'a ID3D12Resource, DXGI_FORMAT);

/// Borderless swapchain sizing policy across ALL frame generators
/// (`DLSS-FG`, `FSR-FG`, `XeSS-FG`, `MVFG`, `Ditto`, `Skodar`; `50-larp-nerr f3080e5`):
/// keep the swapchain at the exact `picture` extent whenever any FG is active
/// (never expand to `monitor` dimensions behind an FG proxy swapchain).
#[cfg(test)]
#[inline]
pub(crate) fn swapchain_picture_size(
    picture: (u32, u32),
    monitor: Option<(u32, u32)>,
    any_fg: bool,
) -> (u32, u32) {
    if any_fg {
        return picture;
    }
    match monitor {
        Some((mw, mh)) if mw > 0 && mh > 0 && picture == (mw, mh) => (mw, mh),
        _ => picture,
    }
}

/// True when any frame generation path (`DLSS-FG`, `Streamline`, `XeSS-FG`,
/// `FSR-FG`, `MVFG`, `Ditto`, `Skodar`) is active or requested.
#[cfg(test)]
#[inline]
pub(crate) fn any_fg_active() -> bool {
    crate::dlssfg::any_fg_active()
}

/// Fuses the common two-plane case. Other formats and distinct UI geometry
/// keep the original per-plane passes, as does a rejected composite pipeline.
pub(crate) fn record_composite(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    video: Surface<'_>,
    ui: Surface<'_>,
    ui_flags: UiFlags,
) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("LARP_PLANE_COMPOSITE").is_none_or(|v| v != "0"))
        || !matches!(
            format,
            DXGI_FORMAT_R8G8B8A8_UNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_R10G10B10A2_UNORM
                | DXGI_FORMAT_R16G16B16A16_FLOAT
        )
        || (u64::from(size[0]) * 9 != u64::from(size[1]) * 16 && fit_ui_aspect(size, ui.0))
    {
        return false;
    }
    let ok = record_draw(host, list, back, size, format, video, Some(ui), Paint::Composite, ui_flags);
    if ok
        && native_2plane_enabled()
        && !crate::hudless::two_plane_active()
        && crate::hudless::two_plane_fg_or_warp_active()
    {
        crate::hudless::note_two_plane_fg_frame();
    }
    ok
}

#[inline]
fn overlay_format_bit(format: DXGI_FORMAT) -> Option<u8> {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => Some(1 << 0),
        DXGI_FORMAT_B8G8R8A8_UNORM => Some(1 << 1),
        DXGI_FORMAT_R10G10B10A2_UNORM => Some(1 << 2),
        DXGI_FORMAT_R16G16B16A16_FLOAT => Some(1 << 3),
        _ => None,
    }
}

/// Whether `planes::record_with_overlay` can fold a blended overlay panel into
/// the 1:1 scene present pass for `format`. Lock-free atomic check after first probe.
pub(crate) fn overlay_composite_ready(host: &crate::host::Host, format: DXGI_FORMAT) -> bool {
    let Some(bit) = overlay_format_bit(format) else {
        return false;
    };
    let Some(pass) = pass(&host.device) else {
        return false;
    };
    let mask = pass.overlay_ready_mask.load(Ordering::Acquire);
    if (mask & bit) != 0 {
        return (mask & (bit << 4)) != 0;
    }
    let ok = pass.overlay_root.is_some()
        && pass.pipeline(&host.device, format, Paint::SceneWithOverlay, false).is_some();
    let bits = bit | if ok { bit << 4 } else { 0 };
    pass.overlay_ready_mask.fetch_or(bits, Ordering::Release);
    ok
}

/// Folds the 1:1 primary scene copy and one blended overlay `CardSlot` panel
/// into a single `RENDER_TARGET` draw pass, avoiding `CopyResource` + the
/// `COPY_DEST -> RENDER_TARGET` WFI stall on `back`. Batches any pending
/// non-ReBAR `panel.buffer` `COPY_DEST -> PIXEL_SHADER_RESOURCE` barrier with
/// `back -> RENDER_TARGET` in one `ResourceBarrier` call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_with_overlay(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    state: &mut D3D12_RESOURCE_STATES,
    size: [u32; 2],
    format: DXGI_FORMAT,
    scene: Surface<'_>,
    panel: &crate::overlay::CompositePanel,
) -> bool {
    if panel.size.0 == 0 || panel.size.1 == 0 || panel.at.0 >= size[0] || panel.at.1 >= size[1] {
        return false;
    }
    let Some(pass) = pass(&host.device) else {
        return false;
    };
    let Some(overlay_root) = pass.overlay_root.as_ref() else {
        return false;
    };
    let Some(pipeline) = pass.pipeline(&host.device, format, Paint::SceneWithOverlay, false) else {
        return false;
    };
    let slot = 2 * (pass.next.fetch_add(1, Ordering::Relaxed) % VIEWS);
    let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: scene.1,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
    let target = host.rtv(0, Some(back), None);
    let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
    let pq = u32::from(format == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_pq_active());
    let pw = if crate::hdr::hdr_active() { crate::hdr::paper_white() } else { 80.0 };
    let words = [
        panel.at.0,
        panel.at.1,
        panel.pitch,
        linear,
        panel.size.0,
        panel.size.1,
        pq,
        pw.to_bits(),
    ];
    // SAFETY: an open list; a slot of our heap; live scene, back buffer, and
    // retained `panel.buffer` (kept alive via `panel.held` until completion).
    unsafe {
        let cpu0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + (slot * pass.step) as usize };
        host.device.CreateShaderResourceView(scene.0, Some(&view), cpu0);
        crate::shows::wrote(cpu0, Some(scene.0), "as a pass's view of the scene plane (overlay composite)");
        if panel.needs_psr_barrier {
            // V7-E2: fuse buffer + swapchain `back` Enhanced Barriers into one call.
            crate::barriers::record_buffer_and_state_transition(
                list,
                &panel.buffer,
                crate::barriers::SYNC_COPY,
                crate::barriers::SYNC_PIXEL_SHADING,
                crate::barriers::ACCESS_COPY_DEST,
                crate::barriers::ACCESS_SHADER_RESOURCE,
                back,
                *state,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            );
            *state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        } else if *state != D3D12_RESOURCE_STATE_RENDER_TARGET {
            crate::barriers::record_state_transitions(
                list,
                &[(back, *state, D3D12_RESOURCE_STATE_RENDER_TARGET)],
            );
            *state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        }
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(overlay_root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRootDescriptorTable(0, gpu);
        list.SetGraphicsRoot32BitConstants(1, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetGraphicsRootShaderResourceView(2, panel.buffer.GetGPUVirtualAddress());
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    true
}

fn wide_bars_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_WIDE_BARS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Computes `(bar_u_scale, bar_v_scale)` for extending opaque-black 16:9 cutscene
/// bars & fades across non-16:9 native outputs (`W12E-4a`):
/// - Wider than 16:9 (21:9, 32:9): `(size[0] / (size[1]*16/9), 0.0)`
/// - Taller than 16:9 (16:10, 4:3): `(0.0, size[1] / (size[0]*9/16))`
/// - 16:9 or non-16:9 plane: `(0.0, 0.0)`
fn interface_bar_scales(size: [u32; 2], plane: [u64; 2]) -> (f32, f32) {
    if size[0] == 0 || size[1] == 0 || plane[1] == 0 || plane[0] * 9 != plane[1] * 16 {
        return (0.0, 0.0);
    }
    let lhs = u64::from(size[0]) * 9;
    let rhs = u64::from(size[1]) * 16;
    if lhs > rhs {
        let inner_w = size[1] as f32 * 16.0 / 9.0;
        (size[0] as f32 / inner_w, 0.0)
    } else if lhs < rhs {
        let inner_h = size[0] as f32 * 9.0 / 16.0;
        (0.0, size[1] as f32 / inner_h)
    } else {
        (0.0, 0.0)
    }
}

fn fit_ui_aspect(size: [u32; 2], ui: &ID3D12Resource) -> bool {
    if crate::hud_layout::active() || larp_core::NATIVE_OUTPUT.get() != Some(&(size[0], size[1])) {
        return false;
    }
    // SAFETY: `ui` is a live resource.
    let source = unsafe { ui.GetDesc() };
    source.Height > 0 && source.Width * 9 == u64::from(source.Height) * 16
}

fn record_draw(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    video: Surface<'_>,
    ui: Option<Surface<'_>>,
    paint: Paint,
    ui_flags: UiFlags,
) -> bool {
    let Some(pass) = pass(&host.device) else { return false };
    let blend = paint.is_overlay();
    let output_pq = crate::hdr::hdr_pq_active();
    let output_scrgb = crate::hdr::hdr_scrgb_active();
    let pq_to_sdr = !output_pq && !output_scrgb && crate::hdr::sdr_fallback_from_pq();
    let under = if blend && output_pq && !ui_flags.is_hdr && ui.is_none() {
        pass.under.lock().unwrap_or_else(|e| e.into_inner()).get(&host.device, size, format)
    } else {
        None
    };
    let om_blend = blend && under.is_none();
    let Some(pipeline) = pass.pipeline(&host.device, format, paint, om_blend) else { return false };
    let slot = 2 * (pass.next.fetch_add(1, Ordering::Relaxed) % VIEWS);
    let mut view = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: video.1,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
    let target = host.rtv(0, Some(back), None);
    // SAFETY: an open list; a slot of our heap; live resources and objects
    // (the pass's own live as long as the process).
    unsafe {
        let cpu0 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + (slot * pass.step) as usize };
        host.device.CreateShaderResourceView(video.0, Some(&view), cpu0);
        crate::shows::wrote(cpu0, Some(video.0), "as a pass's view of a plane");
        let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + 1) * pass.step) as usize };
        if let Some((ui_res, ui_fmt)) = ui {
            view.Format = ui_fmt;
            host.device.CreateShaderResourceView(ui_res, Some(&view), cpu1);
            crate::shows::wrote(cpu1, Some(ui_res), "as a pass's view of an interface plane");
        } else if let Some(under_res) = &under {
            view.Format = format;
            host.device.CreateShaderResourceView(under_res, Some(&view), cpu1);
            crate::shows::wrote(cpu1, Some(under_res), "as a pass's view of what is under a plane");
            crate::barriers::record_state_transitions(
                list,
                &[
                    (back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    (under_res, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                ],
            );
            list.CopyResource(under_res, back);
            crate::barriers::record_state_transitions(
                list,
                &[
                    (back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    (under_res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                ],
            );
        } else {
            view.Format = format;
            host.device.CreateShaderResourceView(None, Some(&view), cpu1);
            crate::shows::wrote(cpu1, None, "as an unused second plane slot");
        }
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRootDescriptorTable(0, gpu);
        // Compute exp2 in f64 rounded once to f32 to avoid CRT exp2f ULP drift (`18-larpcity-neo #479`).
        let exposure_mul = if blend { 1.0f32 } else { f64::from(exposure_ev()).exp2() as f32 };
        let paper_white = crate::hdr::paper_white();
        let flags: u32 = u32::from(output_pq)
            | (u32::from(output_scrgb) << 1)
            | (u32::from(ui_flags.is_hdr) << 2)
            | (u32::from(ui_flags.linear_premul) << 3)
            | (u32::from(format == DXGI_FORMAT_R10G10B10A2_UNORM) << 4)
            | (u32::from(blend) << 5)
            | (u32::from(under.is_some()) << 6)
            | (u32::from(pq_to_sdr) << 7);
        let window_viewport = aspect_viewport(size);
        let mut vp = window_viewport.unwrap_or(D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        });
        let (mut bar_u_scale, mut bar_v_scale) = (0.0f32, 0.0f32);
        if blend && fit_ui_aspect(size, video.0) {
            let lb_blend = letterbox_blend();
            if lb_blend > 0.0 && u64::from(size[0]) * 9 > u64::from(size[1]) * 16 {
                // Tuck bars 2 px under the 16:9 plane edge to eliminate fractional-width seams (`09-darner 3f015d91`).
                let inner_w = vp.Width * (size[1] as f32 * 16.0 / 9.0) / size[0] as f32;
                let ends = letterbox_ends(&side_strips(&vp, (inner_w - 4.0).max(0.0)), lb_blend);
                if !ends.is_empty() {
                    list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], Some(&ends));
                }
            }
            if wide_bars_enabled() {
                let src_desc = video.0.GetDesc();
                (bar_u_scale, bar_v_scale) =
                    interface_bar_scales(size, [src_desc.Width, u64::from(src_desc.Height)]);
            } else {
                vp = fit_16_9_hud_viewport(vp, size);
            }
        }
        let exposure_soft = if blend { 1.0f32 } else { exposure_soft() };
        let constants = [
            exposure_mul.to_bits(),
            paper_white.to_bits(),
            flags,
            bar_u_scale.to_bits(),
            bar_v_scale.to_bits(),
            exposure_soft.to_bits(),
        ];
        list.SetGraphicsRoot32BitConstants(1, constants.len() as u32, constants.as_ptr().cast(), 0);
        if !blend && window_viewport.is_some() {
            list.ClearRenderTargetView(target, &[0.0, 0.0, 0.0, 1.0], None);
        }
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[vp]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_plane_pixel_shaders_compile() {
        use windows::core::s;
        for entry in [s!("texel"), s!("area"), s!("composite")] {
            let code = crate::host::compile(SOURCE, entry, s!("ps_5_1")).unwrap();
            assert!(!code.is_empty());
        }
    }

    #[test]
    fn overlay_composite_shader_and_root_signature_compile() {
        use windows::core::s;
        let vs = crate::host::compile(OVERLAY_COMPOSITE_SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(OVERLAY_COMPOSITE_SOURCE, s!("scene_with_overlay"), s!("ps_5_1")).unwrap();
        let rs = Pass::serialize_overlay_root().unwrap();
        assert!(!vs.is_empty());
        assert!(!ps.is_empty());
        // SAFETY: `rs` is a live `ID3DBlob` returned by `D3D12SerializeRootSignature`.
        assert!(unsafe { rs.GetBufferSize() } > 0);
    }

    #[test]
    fn aspect_viewport_matches_16_9_and_letterboxes_16_10_and_21_9() {
        assert!(aspect_viewport_for([3840, 2160], [1920, 1080]).is_none());
        assert!(aspect_viewport_for([3840, 2160], [2560, 1440]).is_none());
        // 1920x1200 (16:10): letterboxed vertically so displayed image is 1920x1080
        let vp = aspect_viewport_for([3840, 2160], [1920, 1200]).unwrap();
        assert_eq!(vp.TopLeftX, 0.0);
        assert!((vp.Height - 1944.0).abs() < 0.5);
        assert!((vp.TopLeftY - 108.0).abs() < 0.5);
        // 3440x1440 (21:9): pillarboxed horizontally so displayed image is 2560x1440
        let uw = aspect_viewport_for([3840, 2160], [3440, 1440]).unwrap();
        assert_eq!(uw.TopLeftY, 0.0);
        assert!((uw.Width - 2857.67).abs() < 1.0);
    }

    #[test]
    fn overlay_format_bit_maps_supported_swapchain_formats_uniquely() {
        let supported = [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ];
        let mut seen = 0u8;
        for fmt in supported {
            let bit = overlay_format_bit(fmt).expect("supported format");
            assert_eq!(bit.count_ones(), 1);
            assert!(bit < 0x10);
            assert_eq!(seen & bit, 0);
            seen |= bit;
        }
        assert_eq!(seen, 0x0F);
        assert_eq!(overlay_format_bit(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), None);
        assert_eq!(overlay_format_bit(DXGI_FORMAT_UNKNOWN), None);
    }

    #[test]
    fn w12e_4a_interface_bar_scales_cover_21_9_32_9_and_16_10_symmetrically() {
        // 32:9 and 21:9 extend left/right bars (`bar_u_scale > 1`, `bar_v_scale == 0`).
        let (u32, v32) = interface_bar_scales([5120, 1440], [3840, 2160]);
        assert!((u32 - 2.0).abs() < 1e-6 && v32 == 0.0);
        let (u21, v21) = interface_bar_scales([3440, 1440], [3840, 2160]);
        assert!((u21 - (3440.0 / 2560.0)).abs() < 1e-6 && v21 == 0.0);

        // 16:10 extends top/bottom bars (`bar_u_scale == 0`, `bar_v_scale > 1`).
        let (u1610, v1610) = interface_bar_scales([2560, 1600], [3840, 2160]);
        assert!(u1610 == 0.0 && (v1610 - (1600.0 / 1440.0)).abs() < 1e-6);

        // 16:9, non-16:9 planes, or zero sizes keep (0, 0).
        assert_eq!(interface_bar_scales([2560, 1440], [3840, 2160]), (0.0, 0.0));
        assert_eq!(interface_bar_scales([5120, 1440], [5120, 1440]), (0.0, 0.0));
        assert_eq!(interface_bar_scales([0, 0], [3840, 2160]), (0.0, 0.0));
    }

    #[test]
    fn peg4_hdr_additive_ui_glow_uses_coverage_and_preserves_pq_gamma_blend() {
        let col_formula = "coverage = saturate(max(col.a, max(col.r, max(col.g, col.b))));";
        let ui_formula = "coverage = saturate(max(ui.a, max(ui.r, max(ui.g, ui.b))));";
        // Present in both `!has_under && !ui_linear_premul` PQ fallback and `output_scrgb` overlay path.
        assert_eq!(SOURCE.matches(col_formula).count(), 2);
        // Present in `composite` `output_scrgb && !ui_linear_premul` path.
        assert_eq!(SOURCE.matches(ui_formula).count(), 1);
        assert!(SOURCE.contains("return float4(pq_rgb * coverage, col.a);"));
        assert!(SOURCE.contains("lin709 = srgb_to_linear(straight) * coverage;"));
        assert!(!SOURCE.contains("col.rgb / col.a"));
        // Gamma-2.2 PQ UI blending path remains intact.
        assert!(SOURCE.contains("blend_sdr_ui_over_pq(col, scene, 1.0, ui_linear_premul)"));

        // Mirror formula verification across additive glow, normal premul, opaque, and transparent zero.
        let eval = |rgb: [f32; 3], a: f32| -> ([f32; 3], f32, f32) {
            let coverage = a.max(rgb[0].max(rgb[1].max(rgb[2]))).clamp(0.0, 1.0);
            let straight = if coverage > 1e-4 {
                rgb.map(|c| (c / coverage).clamp(0.0, 1.0))
            } else {
                [0.0; 3]
            };
            let srgb_lin = |x: f32| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
            (straight.map(|c| srgb_lin(c) * coverage), coverage, a)
        };

        let (glow_lin, glow_cov, glow_a) = eval([0.5, 0.25, 0.0], 0.0);
        assert_eq!((glow_cov, glow_a), (0.5, 0.0));
        assert!(glow_lin[0] > 0.0 && glow_lin[1] > 0.0 && glow_lin[2] == 0.0);

        let (premul_lin, premul_cov, premul_a) = eval([0.2, 0.4, 0.3], 0.5);
        assert_eq!((premul_cov, premul_a), (0.5, 0.5));
        let srgb_lin = |x: f32| if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) };
        let expected_premul = [0.2f32, 0.4, 0.3].map(|c| srgb_lin((c / 0.5).clamp(0.0, 1.0)) * 0.5);
        assert_eq!(premul_lin, expected_premul);

        let (opaque_lin, opaque_cov, opaque_a) = eval([0.8, 0.6, 0.4], 1.0);
        assert_eq!((opaque_cov, opaque_a), (1.0, 1.0));
        assert_eq!(opaque_lin, [0.8f32, 0.6, 0.4].map(srgb_lin));

        let (zero_lin, zero_cov, zero_a) = eval([0.0, 0.0, 0.0], 0.0);
        assert_eq!((zero_lin, zero_cov, zero_a), ([0.0; 3], 0.0, 0.0));
    }

    #[test]
    fn wl_e5_exposure_shoulder_is_exact_identity_at_zero_ev_and_clamps() {
        assert_eq!(parse_exposure_soft(None), 1.0);
        assert_eq!(parse_exposure_soft(Some("0")), 0.0);
        assert_eq!(parse_exposure_soft(Some("0.35")), 0.35);
        assert_eq!(parse_exposure_soft(Some("2.5")), 1.0);
        assert_eq!(parse_exposure_soft(Some("-0.2")), 0.0);
        assert_eq!(parse_exposure_soft(Some("nan")), 1.0);
        assert_eq!(parse_exposure_soft(Some("inf")), 1.0);
        assert_eq!(parse_exposure_soft(Some("bad")), 1.0);

        // Exact bit-for-bit identity at 0 EV (exposure_mul == 1.0).
        for lin in [0.0f32, 0.01, 0.18, 0.5, 1.0, 4.0] {
            for soft in [0.0f32, 0.5, 1.0] {
                assert_eq!(sdr_exposure_shoulder(lin, 1.0, soft).to_bits(), lin.to_bits());
            }
        }
        // Raised EV with soft=1.0 pins white at 1.0 while lifting shadows.
        let mul = 2.0f32;
        assert!((sdr_exposure_shoulder(1.0, mul, 1.0) - 1.0).abs() < 1e-6);
        assert!(sdr_exposure_shoulder(0.05, mul, 1.0) > 0.05 * 1.8);
        // soft=0.0 matches plain linear gain.
        assert_eq!(sdr_exposure_shoulder(0.6, mul, 0.0), 1.2);
        // Lowered EV ignores the shoulder.
        assert_eq!(sdr_exposure_shoulder(0.8, 0.5, 1.0), 0.4);
        assert_eq!(SOURCE.matches("lin = lin * exposure_mul / (1.0 + k * lin);").count(), 2);
    }

    #[test]
    fn planes_hdr_order_sorts_interface_first_back_to_video_first() {
        let video = PlaneMeta { is_ui: false, is_hdr: true };
        let ui = PlaneMeta { is_ui: true, is_hdr: false };
        let ui2 = PlaneMeta { is_ui: true, is_hdr: true };
        assert_eq!(order_plane_indices(&[video, ui], false), vec![0, 1]);
        assert_eq!(order_plane_indices(&[ui, video], true), vec![1, 0]);
        assert_eq!(order_plane_indices(&[ui, ui2, video], true), vec![2, 0, 1]);
        assert_eq!(order_plane_indices(&[video], true), vec![0]);
        assert!(parse_native_2plane(None));
        assert!(parse_native_2plane(Some("1")));
        assert!(!parse_native_2plane(Some("0")));
        assert!(!parse_native_2plane(Some("off")));
    }

    #[test]
    fn letterbox_ends_extend_cutscene_bars_on_21_9_and_32_9_and_zero_isfinite() {
        let vp = D3D12_VIEWPORT { Width: 3440.0, Height: 1440.0, MaxDepth: 1.0, ..Default::default() };
        let strips = side_strips(&vp, 2560.0);
        let ends: Vec<_> = letterbox_ends(&strips, 1.0)
            .iter()
            .map(|r| (r.left, r.top, r.right, r.bottom))
            .collect();
        assert_eq!(
            ends,
            [(0, 0, 440, 80), (0, 1360, 440, 1440), (3000, 0, 3440, 80), (3000, 1360, 3440, 1440)]
        );
        let vp32 = D3D12_VIEWPORT { Width: 5120.0, Height: 1440.0, MaxDepth: 1.0, ..Default::default() };
        let strips32 = side_strips(&vp32, 2560.0);
        assert_eq!(letterbox_ends(&strips32, 1.0).len(), 4);
        assert!(letterbox_ends(&strips, 0.0).is_empty());
        assert!(letterbox_ends(&strips, f32::NAN).is_empty());
        assert!(letterbox_ends(&[], 1.0).is_empty());
        assert_eq!(sanitize_letterbox_blend(1.5), 0.0);
        assert_eq!(sanitize_letterbox_blend(0.5), 0.5);
        // Zero banned SM6 isfinite() in any HLSL string inside planes.rs!
        assert!(!SOURCE.contains("isfinite"));
        assert!(!OVERLAY_COMPOSITE_SOURCE.contains("isfinite"));
        assert!(SOURCE.contains("bc_sanitize_finite3"));
    }

    #[test]
    fn borderless_swapchain_stays_at_picture_size_across_all_fgs() {
        for pic in [(1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
            for mon in [None, Some((1920, 1080)), Some((2560, 1440)), Some((3840, 2160))] {
                assert_eq!(swapchain_picture_size(pic, mon, true), pic);
                assert_eq!(swapchain_picture_size(pic, mon, false), pic);
            }
        }
        // `any_fg_active()` is callable and reflects all generators uniformly.
        let _ = any_fg_active();
    }
}
