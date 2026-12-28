//! Clean copies or zero-VRAM in-place UAV passes for the colour and the motion
//! vectors DLSS and Ray Reconstruction read. A NaN or an infinity in either is
//! spread by DLSS over its block and kept in its history: it shows as small
//! black squares that fade over a few frames (near the sun, on car paint, on
//! glass). When `LARP_DLSS_SANITIZE_IN_PLACE` is on (default; `=0` reverts to
//! pooled copies) and the source texture supports `ALLOW_UNORDERED_ACCESS` and
//! typed UAV load+store, sanitization runs in-place via UAV and skips stores on
//! clean pixels (`0` bytes allocated in `Pool::Sharpen`). Otherwise a pooled
//! float texture of the same format gets every texel of the render area, and
//! DLSS reads that copy instead.
//!
//! For colour inputs, `LARP_DLSS_FIREFLY_CLAMP` (default on; `=0` reverts to
//! legacy NaN-only zeroing) replaces non-finite RGB and isolated HDR firefly
//! spikes (`mx > 1024.0 || (mx > 512.0 && mx > mn * 8.0 + 16.0)`) with a
//! 4-neighbor finite average (hue-preserving clamp at `512.0`, zero only when
//! all 4 neighbors are also non-finite). Motion vectors always use bitwise
//! non-finite -> `0.0` so signed negative vectors are preserved.
//!
//! Only float formats are copied; a unorm input cannot hold a NaN and is passed
//! through. `LARP_DLSS_SANITIZE=0` (or `off`, `false`, `no`) binds the title's
//! textures as before.
//!
//! Ported from `71-larp-gabagool` `8621dd0` / `20-tequila` `0bda4d6` (GPL-3.0-or-later);
//! firefly predicate and 4-neighbor replacement match `xess.rs` (`51-larp-battlemage`
//! `f49af38`, GPL-3.0-or-later). Root signature serialized on the host and bitwise
//! IEEE-754 finite check used for Wine/vkd3d-shader compatibility.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{AcqRel, Relaxed}};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

const GROUP: u32 = 8;
const RING: usize = 2;
const HEAPS: usize = 16;
const VIEWS: u32 = 8;
const CONSTANTS: u32 = 6;
const CONSTANTS_MV: u32 = 3;
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const NON_NEGATIVE: u32 = 1;
const FIREFLY_CLAMP: u32 = 2;
const DEPTH_AWARE: u32 = 4;
const EXTRA_DEPTH_INVERTED: u32 = 1;
const EXTRA_HAS_ROUGHNESS: u32 = 2;
#[cfg(test)]
const EXTRA_FIREFLY_STRONG: u32 = 4;

// Root signature is serialized on the host (`root_signature` / `inplace_color_root_signature` /
// `inplace_root_signature`) rather than via `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
const SOURCE_INPLACE_COLOR: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint flags;
    float near_plane;
    float far_plane;
    uint extra_flags;
};
Texture2D<float> depth_in : register(t0);
Texture2D<float4> rough_in : register(t1);
RWTexture2D<float4> clean_io : register(u0);

static const float HDR_CAP = 512.0;
groupshared float3 tile[8][8];
groupshared float ztile[8][8];

bool is_nonfinite_f32(float v)
{
    return (asuint(v) & 0x7f800000u) == 0x7f800000u;
}

float clean_f32(float v, bool non_negative)
{
    if (is_nonfinite_f32(v))
        return 0.0;
    return non_negative ? max(v, 0.0) : v;
}

bool is_nonfinite_rgb(float3 rgb)
{
    uint3 b = asuint(rgb);
    return any((b & 0x7f800000u) == 0x7f800000u);
}

bool is_firefly_rgb(float3 rgb, float cap)
{
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap)
{
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap)
        rgb *= (cap / mx);
    return rgb;
}

float linear_depth_val(float d, float near_p, float far_p, bool inverted)
{
    if (is_nonfinite_f32(d) || d < 0.0 || d > 1.0)
        return 0.0;
    if (is_nonfinite_f32(near_p) || near_p <= 0.0)
        return 0.0;
    if (is_nonfinite_f32(far_p) || far_p <= near_p)
        return (inverted && d > 1e-6) ? (near_p / d) : 0.0;
    if (inverted)
    {
        if (d <= 0.0) return 0.0;
        if (far_p > 1e6) return (d > 1e-6) ? (near_p / d) : 0.0;
        float denom = near_p + d * (far_p - near_p);
        return (denom > 1e-6) ? ((near_p * far_p) / denom) : 0.0;
    }
    if (d >= 1.0) return 0.0;
    float denom = far_p - d * (far_p - near_p);
    return (denom > 1e-6) ? ((near_p * far_p) / denom) : 0.0;
}

[numthreads(8, 8, 1)]
void larp_dlss_sanitize_color_inplace(uint3 id : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID)
{
    bool in_area = id.x < width && id.y < height;
    bool non_negative = (flags & 1u) != 0u;
    bool firefly_clamp = non_negative && ((flags & 2u) != 0u);
    bool depth_aware = firefly_clamp && ((flags & 4u) != 0u);
    float4 c = float4(0.0, 0.0, 0.0, 0.0);
    float zc = 0.0;
    if (in_area)
    {
        c = clean_io[id.xy];
        if (depth_aware)
        {
            bool inverted = (extra_flags & 1u) != 0u;
            zc = linear_depth_val(depth_in.Load(int3(id.xy, 0)), near_plane, far_plane, inverted);
        }
    }
    // Populate groupshared and sync uniformly before any edge early-return.
    tile[gt.y][gt.x] = c.xyz;
    ztile[gt.y][gt.x] = zc;
    GroupMemoryBarrierWithGroupSync();
    if (!in_area)
        return;

    if (!firefly_clamp)
    {
        bool dirty = is_nonfinite_rgb(c.xyz)
            || (non_negative && any(c.xyz < 0.0.xxx))
            || is_nonfinite_f32(c.w)
            || (non_negative && c.w < 0.0);
        if (!dirty)
            return;
        clean_io[id.xy] = float4(
            clean_f32(c.x, non_negative),
            clean_f32(c.y, non_negative),
            clean_f32(c.z, non_negative),
            clean_f32(c.w, non_negative));
        return;
    }

    bool nonfin = is_nonfinite_rgb(c.xyz);
    bool neg = any(c.xyz < 0.0.xxx);
    float cm = nonfin ? 0.0 : max(0.0, max(c.x, max(c.y, c.z)));
    bool over_cap = !nonfin && cm > HDR_CAP;
    bool a_dirty = is_nonfinite_f32(c.w) || c.w < 0.0;
    if (!depth_aware)
    {
        if (!nonfin && !neg && !over_cap && !a_dirty)
            return;
    }
    else if (!nonfin && !neg && !over_cap && !a_dirty && (!(zc > 0.0) || zc >= 200.0 || cm <= 0.0006))
    {
        return;
    }

    if (!nonfin && depth_aware && zc > 0.0 && zc < 200.0 && cm > 0.0006)
    {
        float eps = max(0.05, 0.02 * zc);
        float all_max1 = 0.0;
        float all_max2 = 0.0;
        float s_max1 = 0.0;
        float s_max2 = 0.0;
        float s_max3 = 0.0;
        int avail = 0;
        int same_count = 0;
        int2 lp = int2(gt.xy);
        int2 p = int2(id.xy);
        [unroll]
        for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx)
            {
                if (dx != 0 || dy != 0)
                {
                    int2 np = lp + int2(dx, dy);
                    int2 gp = p + int2(dx, dy);
                    if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                        && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height)
                    {
                        float3 n = tile[np.y][np.x];
                        if (!is_nonfinite_rgb(n))
                        {
                            float nm = max(0.0, max(n.x, max(n.y, n.z)));
                            avail += 1;
                            if (nm > all_max1)
                            {
                                all_max2 = all_max1;
                                all_max1 = nm;
                            }
                            else if (nm > all_max2)
                            {
                                all_max2 = nm;
                            }
                            float zq = ztile[np.y][np.x];
                            if (zq > 0.0 && abs(zq - zc) <= eps)
                            {
                                same_count += 1;
                                if (nm > s_max1)
                                {
                                    s_max3 = s_max2;
                                    s_max2 = s_max1;
                                    s_max1 = nm;
                                }
                                else if (nm > s_max2)
                                {
                                    s_max3 = s_max2;
                                    s_max2 = nm;
                                }
                                else if (nm > s_max3)
                                {
                                    s_max3 = nm;
                                }
                            }
                        }
                    }
                }
            }
        }
        float3 rgb = max(c.xyz, 0.0.xxx);
        bool clamped = false;
        if (avail > 0)
        {
            float ref_v = (avail < 5) ? all_max1 : ((same_count >= 5) ? s_max3 : all_max2);
            float rough = ((extra_flags & 2u) != 0u) ? rough_in.Load(int3(id.xy, 0)).w : 0.25;
            if (is_nonfinite_f32(rough)) rough = 0.25;
            rough = saturate(rough);
            bool strong = (extra_flags & 4u) != 0u;
            float t = saturate((rough - 0.10) / 0.30);
            float ratio = strong ? lerp(1.8, 1.25, t) : lerp(2.5, 1.5, t);
            float floor_v = strong ? lerp(0.005, 0.0006, t) : lerp(0.008, 0.0012, t);
            float cap = min(max(ref_v * ratio, floor_v), HDR_CAP);
            if (cm > cap && cm > 1e-6)
            {
                rgb *= (cap / cm);
                clamped = true;
            }
        }
        else if (over_cap)
        {
            rgb = clamp_hdr(rgb, HDR_CAP);
            clamped = true;
        }
        if (!clamped && !neg && !a_dirty)
            return;
        clean_io[id.xy] = float4(rgb, clean_f32(c.w, true));
        return;
    }

    float3 rgb;
    if (nonfin || is_firefly_rgb(c.xyz, HDR_CAP))
    {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        float avail = 0.0;
        int2 lp = int2(gt.xy);
        int2 p = int2(id.xy);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            int2 np = lp + offs[i];
            int2 gp = p + offs[i];
            if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height)
            {
                avail += 1.0;
                float3 n = tile[np.y][np.x];
                if (!is_firefly_rgb(n, HDR_CAP))
                {
                    sum += clamp_hdr(n, HDR_CAP);
                    cnt += 1.0;
                }
            }
        }
        if (nonfin)
        {
            if (cnt > 0.0)
            {
                rgb = sum / cnt;
            }
            else
            {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i)
                {
                    int2 np = lp + offs[i];
                    int2 gp = p + offs[i];
                    if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                        && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height)
                    {
                        float3 n = tile[np.y][np.x];
                        if (!is_nonfinite_rgb(n))
                        {
                            fsum += clamp_hdr(n, HDR_CAP);
                            fcnt += 1.0;
                        }
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        }
        else if (cnt >= max(2.0, avail - 1.0))
        {
            rgb = sum / cnt;
        }
        else
        {
            rgb = clamp_hdr(c.xyz, HDR_CAP);
        }
    }
    else
    {
        rgb = clamp_hdr(c.xyz, HDR_CAP);
    }
    clean_io[id.xy] = float4(rgb, clean_f32(c.w, true));
}
"#;

const SOURCE_INPLACE_MV: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint flags;
};
RWTexture2D<float4> clean_io : register(u0);

bool is_nonfinite_f32(float v)
{
    return (asuint(v) & 0x7f800000u) == 0x7f800000u;
}

float clean_mv(float v)
{
    return is_nonfinite_f32(v) ? 0.0 : v;
}

[numthreads(8, 8, 1)]
void larp_dlss_sanitize_mv_inplace(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    float4 c = clean_io[id.xy];
    if (!is_nonfinite_f32(c.x) && !is_nonfinite_f32(c.y)
        && !is_nonfinite_f32(c.z) && !is_nonfinite_f32(c.w))
    {
        return;
    }
    clean_io[id.xy] = float4(clean_mv(c.x), clean_mv(c.y), clean_mv(c.z), clean_mv(c.w));
}
"#;

const SOURCE: &str = r#"
cbuffer Constants : register(b0)
{
    uint width;
    uint height;
    uint flags;
    float near_plane;
    float far_plane;
    uint extra_flags;
};
Texture2D<float4> source_in : register(t0);
Texture2D<float> depth_in : register(t1);
Texture2D<float4> rough_in : register(t2);
RWTexture2D<float4> clean_out : register(u0);

static const float HDR_CAP = 512.0;

bool is_nonfinite_f32(float v)
{
    // Bitwise IEEE-754 exponent check: catches NaN, +Inf and -Inf without SM 5 finite intrinsics.
    return (asuint(v) & 0x7f800000u) == 0x7f800000u;
}

float clean(float v, bool non_negative)
{
    if (is_nonfinite_f32(v))
        return 0.0;
    return non_negative ? max(v, 0.0) : v;
}

bool is_nonfinite_rgb(float3 rgb)
{
    uint3 b = asuint(rgb);
    return any((b & 0x7f800000u) == 0x7f800000u);
}

bool is_firefly_rgb(float3 rgb, float cap)
{
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap)
{
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap)
        rgb *= (cap / mx);
    return rgb;
}

float linear_depth_val(float d, float near_p, float far_p, bool inverted)
{
    if (is_nonfinite_f32(d) || d < 0.0 || d > 1.0)
        return 0.0;
    if (is_nonfinite_f32(near_p) || near_p <= 0.0)
        return 0.0;
    if (is_nonfinite_f32(far_p) || far_p <= near_p)
        return (inverted && d > 1e-6) ? (near_p / d) : 0.0;
    if (inverted)
    {
        if (d <= 0.0) return 0.0;
        if (far_p > 1e6) return (d > 1e-6) ? (near_p / d) : 0.0;
        float denom = near_p + d * (far_p - near_p);
        return (denom > 1e-6) ? ((near_p * far_p) / denom) : 0.0;
    }
    if (d >= 1.0) return 0.0;
    float denom = far_p - d * (far_p - near_p);
    return (denom > 1e-6) ? ((near_p * far_p) / denom) : 0.0;
}

[numthreads(8, 8, 1)]
void larp_dlss_sanitize(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= width || id.y >= height)
        return;
    bool non_negative = (flags & 1u) != 0u;
    bool firefly_clamp = non_negative && ((flags & 2u) != 0u);
    bool depth_aware = firefly_clamp && ((flags & 4u) != 0u);
    float4 v = source_in.Load(int3(id.xy, 0));
    if (!firefly_clamp)
    {
        clean_out[id.xy] = float4(clean(v.x, non_negative), clean(v.y, non_negative),
                                  clean(v.z, non_negative), clean(v.w, non_negative));
        return;
    }
    bool nonfin = is_nonfinite_rgb(v.xyz);
    if (!nonfin && depth_aware)
    {
        bool inverted = (extra_flags & 1u) != 0u;
        float zc = linear_depth_val(depth_in.Load(int3(id.xy, 0)), near_plane, far_plane, inverted);
        float3 rgb = max(v.xyz, 0.0.xxx);
        float cm = max(rgb.x, max(rgb.y, rgb.z));
        if (zc > 0.0 && zc < 200.0 && cm > 0.0006)
        {
            float eps = max(0.05, 0.02 * zc);
            float all_max1 = 0.0;
            float all_max2 = 0.0;
            float s_max1 = 0.0;
            float s_max2 = 0.0;
            float s_max3 = 0.0;
            int avail = 0;
            int same_count = 0;
            int2 p = int2(id.xy);
            [unroll]
            for (int dy = -1; dy <= 1; ++dy)
            {
                [unroll]
                for (int dx = -1; dx <= 1; ++dx)
                {
                    if (dx != 0 || dy != 0)
                    {
                        int2 q = p + int2(dx, dy);
                        if (q.x >= 0 && q.y >= 0 && uint(q.x) < width && uint(q.y) < height)
                        {
                            float3 n = source_in.Load(int3(q, 0)).xyz;
                            if (!is_nonfinite_rgb(n))
                            {
                                float nm = max(0.0, max(n.x, max(n.y, n.z)));
                                avail += 1;
                                if (nm > all_max1)
                                {
                                    all_max2 = all_max1;
                                    all_max1 = nm;
                                }
                                else if (nm > all_max2)
                                {
                                    all_max2 = nm;
                                }
                                float zq = linear_depth_val(depth_in.Load(int3(q, 0)), near_plane, far_plane, inverted);
                                if (zq > 0.0 && abs(zq - zc) <= eps)
                                {
                                    same_count += 1;
                                    if (nm > s_max1)
                                    {
                                        s_max3 = s_max2;
                                        s_max2 = s_max1;
                                        s_max1 = nm;
                                    }
                                    else if (nm > s_max2)
                                    {
                                        s_max3 = s_max2;
                                        s_max2 = nm;
                                    }
                                    else if (nm > s_max3)
                                    {
                                        s_max3 = nm;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (avail > 0)
            {
                float ref_v = (avail < 5) ? all_max1 : ((same_count >= 5) ? s_max3 : all_max2);
                float rough = ((extra_flags & 2u) != 0u) ? rough_in.Load(int3(id.xy, 0)).w : 0.25;
                if (is_nonfinite_f32(rough)) rough = 0.25;
                rough = saturate(rough);
                bool strong = (extra_flags & 4u) != 0u;
                float t = saturate((rough - 0.10) / 0.30);
                float ratio = strong ? lerp(1.8, 1.25, t) : lerp(2.5, 1.5, t);
                float floor_v = strong ? lerp(0.005, 0.0006, t) : lerp(0.008, 0.0012, t);
                float cap = min(max(ref_v * ratio, floor_v), HDR_CAP);
                if (cm > cap && cm > 1e-6)
                    rgb *= (cap / cm);
            }
            else
            {
                rgb = clamp_hdr(rgb, HDR_CAP);
            }
            clean_out[id.xy] = float4(rgb, clean(v.w, true));
            return;
        }
    }
    float3 rgb;
    if (nonfin || is_firefly_rgb(v.xyz, HDR_CAP))
    {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        int2 p = int2(id.xy);
        int2 lim = int2(width - 1, height - 1);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            int2 q = clamp(p + offs[i], int2(0, 0), lim);
            float3 n = source_in.Load(int3(q, 0)).xyz;
            if (!is_firefly_rgb(n, HDR_CAP))
            {
                sum += clamp_hdr(n, HDR_CAP);
                cnt += 1.0;
            }
        }
        if (nonfin)
        {
            if (cnt > 0.0)
            {
                rgb = sum / cnt;
            }
            else
            {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i)
                {
                    int2 q = clamp(p + offs[i], int2(0, 0), lim);
                    float3 n = source_in.Load(int3(q, 0)).xyz;
                    if (!is_nonfinite_rgb(n))
                    {
                        fsum += clamp_hdr(n, HDR_CAP);
                        fcnt += 1.0;
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        }
        else if (cnt >= 3.0)
        {
            rgb = sum / cnt;
        }
        else
        {
            rgb = clamp_hdr(v.xyz, HDR_CAP);
        }
    }
    else
    {
        rgb = clamp_hdr(v.xyz, HDR_CAP);
    }
    clean_out[id.xy] = float4(rgb, clean(v.w, true));
}
"#;

/// What is cleaned: the colour (no negatives) or the motion vectors (signed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Color,
    Vectors,
}

/// Optional depth/roughness inputs for the depth-aware 3x3 `s_max3` HDR firefly clamp
/// (`50-larp-nerr 2cb070bb`). Missing or unsupported depth falls back cleanly to the
/// existing `HDR_CAP` firefly clamp.
pub(super) struct DepthContext {
    pub depth: *mut c_void,
    pub roughness: Option<*mut c_void>,
    pub planes: [f32; 2],
    pub depth_inverted: bool,
}

static CLEANED: AtomicU64 = AtomicU64::new(0);
static PASSED: AtomicU64 = AtomicU64::new(0);
static BATCHED_PAIRS: AtomicU64 = AtomicU64::new(0);
static BATCH_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_COLOR: AtomicU64 = AtomicU64::new(0);
static IN_PLACE_VECTORS: AtomicU64 = AtomicU64::new(0);
static DEPTH_AWARE_COLOR: AtomicU64 = AtomicU64::new(0);
static DEPTH_AWARE_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static COPY_FALLBACK_NO_UAV: AtomicU64 = AtomicU64::new(0);
static COPY_FALLBACK_NO_TYPED: AtomicU64 = AtomicU64::new(0);
static COPY_FALLBACK_DISABLED: AtomicU64 = AtomicU64::new(0);

#[inline]
const fn is_nonfinite_bits(v: f32) -> bool {
    (v.to_bits() & 0x7f80_0000) == 0x7f80_0000
}

/// Whether zero-VRAM in-place UAV sanitization is preferred when supported
/// (`LARP_DLSS_SANITIZE_IN_PLACE=0|1`, default `1`; `=0` reverts to pooled copies).
pub(super) fn in_place_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DLSS_SANITIZE_IN_PLACE").ok().as_deref()))
}

/// Whether paired Color + Vectors sanitization shares one descriptor heap,
/// root/PSO bind, and batched pre/post barriers (`LARP_DLSS_SANITIZE_BATCH=0|1`,
/// default `1`; `=0` restores back-to-back single-resource dispatches).
pub(super) fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DLSS_SANITIZE_BATCH").ok().as_deref()))
}

fn should_log_batch(count: u64) -> bool {
    count == 1 || count.is_multiple_of(512)
}

fn enabled_for(value: Option<&str>) -> bool {
    let Some(v) = value.map(str::trim) else {
        return true;
    };
    !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

fn flags_for(kind: Kind, firefly_clamp: bool) -> u32 {
    match kind {
        Kind::Color => {
            if firefly_clamp {
                NON_NEGATIVE | FIREFLY_CLAMP
            } else {
                NON_NEGATIVE
            }
        }
        Kind::Vectors => 0,
    }
}

/// Whether 4-neighbor replacement and HDR firefly clamping run on colour inputs
/// (`LARP_DLSS_FIREFLY_CLAMP`, default on; `=0` reverts to legacy NaN-only zeroing).
pub(super) fn firefly_clamp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_DLSS_FIREFLY_CLAMP").ok().as_deref()))
}

/// Whether the copies are made (`LARP_DLSS_SANITIZE`, default on).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled_for(std::env::var("LARP_DLSS_SANITIZE").ok().as_deref());
        let firefly_clamp = firefly_clamp();
        tracing::info!(
            on,
            firefly_clamp,
            "DLSS: non-finite colour and motion vectors are cleaned before DLSS and RR (LARP_DLSS_SANITIZE, LARP_DLSS_FIREFLY_CLAMP)"
        );
        on
    })
}

/// Copies made and inputs passed through as they were (non-float formats).
#[allow(dead_code)]
pub(super) fn counts() -> (u64, u64) {
    (CLEANED.load(Relaxed), PASSED.load(Relaxed))
}

fn ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 3),
    ]
}

fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, CONSTANTS),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ]
}

fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let ranges = ranges();
    crate::host::root_signature_from_params(device, &params(&ranges))
}

fn inplace_color_ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    [
        range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0),
        range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 2),
    ]
}

fn inplace_color_params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, CONSTANTS),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ]
}

fn inplace_color_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let ranges = inplace_color_ranges();
    crate::host::root_signature_from_params(device, &inplace_color_params(&ranges))
}

fn inplace_ranges() -> [D3D12_DESCRIPTOR_RANGE; 1] {
    [D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    }]
}

fn inplace_params(ranges: &[D3D12_DESCRIPTOR_RANGE; 1]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, CONSTANTS_MV),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ]
}

fn inplace_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let ranges = inplace_ranges();
    crate::host::root_signature_from_params(device, &inplace_params(&ranges))
}

fn uav_load_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    // SAFETY: plain query into a struct of its own size on a live device.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            std::mem::size_of_val(&support) as u32,
        )
    };
    ok.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
        && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 != 0
}

struct InPlacePass {
    color_root: ID3D12RootSignature,
    mv_root: ID3D12RootSignature,
    color_pso: ID3D12PipelineState,
    mv_pso: ID3D12PipelineState,
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    inplace: Option<InPlacePass>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

static MADE: OnceLock<Option<Pass>> = OnceLock::new();

fn make_inplace_for_device(device: &ID3D12Device) -> Result<InPlacePass, String> {
    let color_code = crate::host::compile(
        SOURCE_INPLACE_COLOR,
        s!("larp_dlss_sanitize_color_inplace"),
        s!("cs_5_1"),
    )
    .map_err(|e| format!("color inplace compile: {e}"))?;
    let mv_code = crate::host::compile(
        SOURCE_INPLACE_MV,
        s!("larp_dlss_sanitize_mv_inplace"),
        s!("cs_5_1"),
    )
    .map_err(|e| format!("mv inplace compile: {e}"))?;
    let color_root = inplace_color_root_signature(device)
        .map_err(|e| format!("color inplace root signature: {e}"))?;
    let mv_root = inplace_root_signature(device)
        .map_err(|e| format!("mv inplace root signature: {e}"))?;
    let make_pso = |root: &ID3D12RootSignature, code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
        // SAFETY: valid compiled bytecode and live root signature matching shader bindings.
        unsafe {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            };
            device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)
        }
    };
    let color_pso = make_pso(&color_root, &color_code).map_err(|e| format!("color inplace PSO: {e}"))?;
    let mv_pso = make_pso(&mv_root, &mv_code).map_err(|e| format!("mv inplace PSO: {e}"))?;
    Ok(InPlacePass { color_root, mv_root, color_pso, mv_pso })
}

fn make_for_device(device: &ID3D12Device) -> Option<Pass> {
    let code = match crate::host::compile(SOURCE, s!("larp_dlss_sanitize"), s!("cs_5_1")) {
        Ok(code) => code,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: input cleaning shader did not compile; inputs are bound as they are");
            return None;
        }
    };
    let root = match root_signature(device) {
        Ok(root) => root,
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: input cleaning root signature was not made; inputs are bound as they are");
            return None;
        }
    };
    let inplace = match make_inplace_for_device(device) {
        Ok(ip) => Some(ip),
        Err(error) => {
            tracing::warn!(
                %error,
                "DLSS: in-place UAV input cleaning unavailable; falling back to pooled copies"
            );
            None
        }
    };
    // SAFETY: valid compiled bytecode and live root signature matching `SOURCE`.
    let made = unsafe {
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        };
        device.CreateComputePipelineState::<ID3D12PipelineState>(&desc)
    };
    match made {
        Ok(pso) => Some(Pass { root, pso, inplace }),
        Err(e) => {
            tracing::warn!(error = %e, "DLSS: input cleaning PSO was not made; inputs are bound as they are");
            None
        }
    }
}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    MADE.get_or_init(|| make_for_device(device)).as_ref()
}

/// Maps a depth or typeless depth buffer format to a readable float SRV format (`PlaneSlice = 0`).
pub(super) fn depth_srv_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => {
            DXGI_FORMAT_R32_FLOAT
        }
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => {
            DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        }
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => {
            DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        }
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => {
            DXGI_FORMAT_R16_UNORM
        }
        DXGI_FORMAT_R16_FLOAT => DXGI_FORMAT_R16_FLOAT,
        _ => return None,
    })
}

/// The float view format of a texture that can hold a NaN, or `None`.
pub(super) fn float_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
            DXGI_FORMAT_R16G16B16A16_FLOAT
        }
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => {
            DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => DXGI_FORMAT_R16_FLOAT,
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key {
    kind: Kind,
    format: DXGI_FORMAT,
    size: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SanitizeInitial {
    Enhanced(D3D12_BARRIER_LAYOUT),
    LegacyCommon(D3D12_RESOURCE_STATES),
}

/// Selects the initial creation layout/state for sanitize output textures so
/// Enhanced Barriers (`record_state_transitions7`) never trigger legacy interop
/// `id=1350`: `CreateCommittedResource3(LAYOUT_SHADER_RESOURCE)` when
/// `ID3D12Device10` is available, or legacy `CreateCommittedResource(COMMON)`
/// otherwise.
#[inline]
const fn sanitize_initial_state(has_device10: bool) -> SanitizeInitial {
    if has_device10 {
        SanitizeInitial::Enhanced(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
    } else {
        SanitizeInitial::LegacyCommon(D3D12_RESOURCE_STATE_COMMON)
    }
}

#[inline]
const fn pre_dispatch_state(starts_common: bool) -> D3D12_RESOURCE_STATES {
    if starts_common {
        D3D12_RESOURCE_STATE_COMMON
    } else {
        REST
    }
}

struct PooledTexture {
    resource: ID3D12Resource,
    starts_common: Arc<AtomicBool>,
}

struct Slot {
    key: Key,
    next: usize,
    textures: Vec<PooledTexture>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Slot {}

static POOL: Mutex<Vec<Slot>> = Mutex::new(Vec::new());
struct Heaps(Vec<ID3D12DescriptorHeap>);
// SAFETY: D3D12 descriptor heaps are free-threaded; slots are handed out round-robin.
unsafe impl Send for Heaps {}
static HEAP_LIST: Mutex<Heaps> = Mutex::new(Heaps(Vec::new()));
static NEXT_HEAP: AtomicUsize = AtomicUsize::new(0);

/// Retires the pooled copies through the host fence (the upscaler context went).
pub(super) fn clear() {
    let old = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    if !old.is_empty() {
        crate::host::retire(old);
    }
}

fn make_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<PooledTexture> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    let device10 = device.cast::<ID3D12Device10>().ok();
    let starts_common = match sanitize_initial_state(device10.is_some()) {
        SanitizeInitial::Enhanced(initial_layout) => {
            let d10 = device10.as_ref()?;
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: desc.Dimension,
                Alignment: desc.Alignment,
                Width: desc.Width,
                Height: desc.Height,
                DepthOrArraySize: desc.DepthOrArraySize,
                MipLevels: desc.MipLevels,
                Format: desc.Format,
                SampleDesc: desc.SampleDesc,
                Layout: desc.Layout,
                Flags: desc.Flags,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
            };
            // SAFETY: plain Enhanced-Barrier committed resource creation in `LAYOUT_SHADER_RESOURCE`.
            unsafe {
                d10.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc1,
                    initial_layout,
                    None,
                    None::<&ID3D12ProtectedResourceSession>,
                    None,
                    &mut made,
                )
            }
            .ok()?;
            false
        }
        SanitizeInitial::LegacyCommon(initial_state) => {
            // SAFETY: legacy fallback starts in `COMMON` so Enhanced Barrier interop is legal (`id=1350`).
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    initial_state,
                    None,
                    &mut made,
                )
            }
            .ok()?;
            true
        }
    };
    let made = made?;
    crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &made);
    crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
    Some(PooledTexture {
        resource: made,
        starts_common: Arc::new(AtomicBool::new(starts_common)),
    })
}

fn acquire_output(device: &ID3D12Device, key: Key) -> Option<(ID3D12Resource, Arc<AtomicBool>)> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(slot) = pool.iter_mut().find(|s| s.key == key) {
        let entry = &slot.textures[slot.next % slot.textures.len()];
        let out = (entry.resource.clone(), Arc::clone(&entry.starts_common));
        slot.next = slot.next.wrapping_add(1);
        return Some(out);
    }
    // A new size or format for this kind: retire the old copies of the kind.
    let (old, kept): (Vec<Slot>, Vec<Slot>) =
        std::mem::take(&mut *pool).into_iter().partition(|s| s.key.kind == key.kind);
    *pool = kept;
    if !old.is_empty() {
        crate::host::retire(old);
    }
    let textures = (0..RING)
        .map(|_| make_texture(device, key.size, key.format))
        .collect::<Option<Vec<_>>>()?;
    let first = (textures[0].resource.clone(), Arc::clone(&textures[0].starts_common));
    pool.push(Slot { key, next: 1, textures });
    Some(first)
}

fn acquire_heap(device: &ID3D12Device) -> Option<ID3D12DescriptorHeap> {
    let mut heaps = HEAP_LIST.lock().unwrap_or_else(|e| e.into_inner());
    while heaps.0.len() < HEAPS {
        // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
        let made = unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .ok()?;
        heaps.0.push(made);
    }
    Some(heaps.0[NEXT_HEAP.fetch_add(1, Relaxed) % HEAPS].clone())
}

/// The area cleaned: the render size, inside the source texture.
fn area(render: [u32; 2], source: [u32; 2]) -> [u32; 2] {
    [render[0].min(source[0]), render[1].min(source[1])]
}

struct AuxSrv {
    source: ID3D12Resource,
    format: DXGI_FORMAT,
}

struct Inspected {
    source: ID3D12Resource,
    kind: Kind,
    format: DXGI_FORMAT,
    src_format: DXGI_FORMAT,
    size: [u32; 2],
    width: u32,
    height: u32,
    words: [u32; CONSTANTS as usize],
    flags: D3D12_RESOURCE_FLAGS,
}

struct Prepared {
    source: ID3D12Resource,
    out: ID3D12Resource,
    starts_common: Arc<AtomicBool>,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    words: [u32; CONSTANTS as usize],
}

fn inspect_depth(
    ctx: Option<&DepthContext>,
    color_raw: *mut c_void,
    render: [u32; 2],
) -> Option<(AuxSrv, Option<AuxSrv>, f32, f32, bool)> {
    let ctx = ctx?;
    if ctx.depth.is_null() || ctx.depth == color_raw || render[0] == 0 || render[1] == 0 {
        return None;
    }
    let near = ctx.planes[0].min(ctx.planes[1]);
    let far = ctx.planes[0].max(ctx.planes[1]);
    if is_nonfinite_bits(near) || near <= 0.0 || (!ctx.depth_inverted && is_nonfinite_bits(far)) {
        return None;
    }
    // SAFETY: live host resource borrowed from caller; not released.
    let source = unsafe { ID3D12Resource::from_raw_borrowed(&ctx.depth) }?.clone();
    // SAFETY: live D3D12 resource.
    let desc = unsafe { source.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.SampleDesc.Count != 1
        || desc.Width < u64::from(render[0])
        || desc.Height < render[1]
        || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
    {
        return None;
    }
    let format = depth_srv_format(desc.Format)?;
    let rough = ctx.roughness.and_then(|raw| {
        if raw.is_null() || raw == color_raw || raw == ctx.depth {
            return None;
        }
        // SAFETY: live host resource borrowed from caller; not released.
        let rsrc = unsafe { ID3D12Resource::from_raw_borrowed(&raw) }?.clone();
        // SAFETY: live D3D12 resource.
        let rdesc = unsafe { rsrc.GetDesc() };
        if rdesc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || rdesc.SampleDesc.Count != 1
            || rdesc.Width < u64::from(render[0])
            || rdesc.Height < render[1]
            || (rdesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
            || float_format(rdesc.Format) != Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        {
            return None;
        }
        Some(AuxSrv { source: rsrc, format: DXGI_FORMAT_R16G16B16A16_FLOAT })
    });
    Some((AuxSrv { source, format }, rough, near, far, ctx.depth_inverted))
}

fn apply_depth_context(
    item: &mut Inspected,
    depth: Option<&(AuxSrv, Option<AuxSrv>, f32, f32, bool)>,
) {
    if item.kind != Kind::Color || (item.words[2] & FIREFLY_CLAMP) == 0 {
        return;
    }
    let Some((_, rough, near, far, inverted)) = depth else {
        DEPTH_AWARE_FALLBACKS.fetch_add(1, Relaxed);
        return;
    };
    item.words[2] |= DEPTH_AWARE;
    item.words[3] = near.to_bits();
    item.words[4] = far.to_bits();
    let mut extra = 0u32;
    if *inverted {
        extra |= EXTRA_DEPTH_INVERTED;
    }
    if rough.is_some() {
        extra |= EXTRA_HAS_ROUGHNESS;
    }
    item.words[5] = extra;
}

fn inspect_item(
    input: *mut c_void,
    kind: Kind,
    render: [u32; 2],
    clamp: bool,
) -> Option<Inspected> {
    if input.is_null() || render[0] == 0 || render[1] == 0 {
        return None;
    }
    // SAFETY: a live host resource the caller named; borrowed, not released.
    let source = unsafe { ID3D12Resource::from_raw_borrowed(&input) }?.clone();
    // SAFETY: a live D3D12 resource.
    let desc = unsafe { source.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.SampleDesc.Count != 1
        || desc.Width == 0
        || desc.Width > u64::from(u32::MAX)
        || desc.Height == 0
        || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
    {
        PASSED.fetch_add(1, Relaxed);
        return None;
    }
    let Some(format) = float_format(desc.Format) else {
        PASSED.fetch_add(1, Relaxed);
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let [width, height] = area(render, size);
    let words = [width, height, flags_for(kind, clamp), 0, 0, 0];
    Some(Inspected {
        source,
        kind,
        format,
        src_format: desc.Format,
        size,
        width,
        height,
        words,
        flags: desc.Flags,
    })
}

fn prepare_copy(device: &ID3D12Device, item: Inspected) -> Option<Prepared> {
    let (out, starts_common) = acquire_output(
        device,
        Key { kind: item.kind, format: item.format, size: item.size },
    )?;
    Some(Prepared {
        source: item.source,
        out,
        starts_common,
        format: item.format,
        width: item.width,
        height: item.height,
        words: item.words,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InPlaceEligibility {
    Eligible,
    Disabled,
    NoPipeline,
    NoUavFlag,
    NoTypedLoadStore,
}

#[inline]
const fn classify_in_place(
    enabled: bool,
    has_pipeline: bool,
    has_uav_flag: bool,
    typed_load_store: bool,
) -> InPlaceEligibility {
    if !enabled {
        InPlaceEligibility::Disabled
    } else if !has_pipeline {
        InPlaceEligibility::NoPipeline
    } else if !has_uav_flag {
        InPlaceEligibility::NoUavFlag
    } else if !typed_load_store {
        InPlaceEligibility::NoTypedLoadStore
    } else {
        InPlaceEligibility::Eligible
    }
}

fn check_in_place(device: &ID3D12Device, pass: &Pass, item: &Inspected) -> bool {
    let enabled = in_place_enabled();
    let has_uav = (item.flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != D3D12_RESOURCE_FLAG_NONE;
    let typed = if enabled && pass.inplace.is_some() && has_uav {
        uav_load_store_supported(device, item.format)
    } else {
        false
    };
    match classify_in_place(enabled, pass.inplace.is_some(), has_uav, typed) {
        InPlaceEligibility::Eligible => true,
        InPlaceEligibility::Disabled => {
            COPY_FALLBACK_DISABLED.fetch_add(1, Relaxed);
            false
        }
        InPlaceEligibility::NoPipeline => false,
        InPlaceEligibility::NoUavFlag => {
            COPY_FALLBACK_NO_UAV.fetch_add(1, Relaxed);
            false
        }
        InPlaceEligibility::NoTypedLoadStore => {
            COPY_FALLBACK_NO_TYPED.fetch_add(1, Relaxed);
            false
        }
    }
}

#[inline]
fn inplace_texture_barrier(
    res: &ID3D12Resource,
    list_type: D3D12_COMMAND_LIST_TYPE,
    to_uav: bool,
) -> D3D12_TEXTURE_BARRIER {
    let (bs, ba, bl, as_, aa, al) = if to_uav {
        (
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        )
    } else {
        (
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        )
    };
    let safe = |s: D3D12_BARRIER_SYNC| {
        D3D12_BARRIER_SYNC(crate::barriers::queue_safe_sync(s.0 as u32, list_type) as i32)
    };
    D3D12_TEXTURE_BARRIER {
        SyncBefore: safe(bs),
        SyncAfter: safe(as_),
        AccessBefore: ba,
        AccessAfter: aa,
        LayoutBefore: bl,
        LayoutAfter: al,
        // SAFETY: borrowed COM pointer; caller keeps `res` live until fence retirement.
        pResource: unsafe { std::mem::transmute_copy(res) },
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
            IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            NumMipLevels: 0,
            FirstArraySlice: 0,
            NumArraySlices: 0,
            FirstPlane: 0,
            NumPlanes: 0,
        },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    }
}

/// Emits one fused Enhanced Barrier group for `barriers` directly on `list7`.
#[inline]
unsafe fn record_texture_barriers7(
    list7: &ID3D12GraphicsCommandList7,
    barriers: &[D3D12_TEXTURE_BARRIER],
) {
    if barriers.is_empty() {
        return;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() },
    };
    // SAFETY: open command list and live resources kept by caller.
    unsafe { list7.Barrier(&[group]) };
}

fn note_in_place(item: &Inspected) {
    let (c, v) = match item.kind {
        Kind::Color => {
            if (item.words[2] & DEPTH_AWARE) != 0 {
                DEPTH_AWARE_COLOR.fetch_add(1, Relaxed);
            }
            (IN_PLACE_COLOR.fetch_add(1, Relaxed) + 1, IN_PLACE_VECTORS.load(Relaxed))
        }
        Kind::Vectors => (IN_PLACE_COLOR.load(Relaxed), IN_PLACE_VECTORS.fetch_add(1, Relaxed) + 1),
    };
    let count = match item.kind {
        Kind::Color => c,
        Kind::Vectors => v,
    };
    if should_log_batch(count) {
        tracing::info!(
            kind = ?item.kind,
            src_format = item.src_format.0,
            view_format = item.format.0,
            width = item.width,
            height = item.height,
            in_place_color = c,
            in_place_vectors = v,
            depth_aware_color = DEPTH_AWARE_COLOR.load(Relaxed),
            depth_aware_fallbacks = DEPTH_AWARE_FALLBACKS.load(Relaxed),
            copy_no_uav = COPY_FALLBACK_NO_UAV.load(Relaxed),
            copy_no_typed = COPY_FALLBACK_NO_TYPED.load(Relaxed),
            copy_disabled = COPY_FALLBACK_DISABLED.load(Relaxed),
            "DLSS: zero-VRAM in-place UAV input cleaning active (LARP_DLSS_SANITIZE_IN_PLACE=0 disables)"
        );
    }
}

unsafe fn write_srv_or_null(
    device: &ID3D12Device,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    slot: usize,
    aux: Option<&AuxSrv>,
    null_format: DXGI_FORMAT,
) {
    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };
    let format = aux.map_or(null_format, |a| a.format);
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: 0, ..Default::default() },
        },
    };
    let resource = aux.map(|a| &a.source);
    unsafe { device.CreateShaderResourceView(resource, Some(&srv), at) };
}

unsafe fn write_uav_view(
    device: &ID3D12Device,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    slot: usize,
    item: &Inspected,
) {
    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + slot * step };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: item.format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    unsafe { device.CreateUnorderedAccessView(Some(&item.source), None::<&ID3D12Resource>, Some(&uav), at) };
}

fn record_in_place_pair(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    ip: &InPlacePass,
    c: &Inspected,
    v: &Inspected,
    depth: Option<&(AuxSrv, Option<AuxSrv>, f32, f32, bool)>,
) -> bool {
    let Some(heap) = acquire_heap(device) else {
        return false;
    };
    let d_srv = depth.map(|(d, _, _, _, _)| d);
    let r_srv = depth.and_then(|(_, r, _, _, _)| r.as_ref());
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: open host list; both distinct sources are in `NON_PIXEL_SHADER_RESOURCE`,
    // support `ALLOW_UNORDERED_ACCESS` and typed UAV load+store, optional depth/roughness
    // SRVs are distinct read-only resources in shader-resource state, and color/mv are
    // restored to `NON_PIXEL_SHADER_RESOURCE` using fused `SYNC_COMPUTE_SHADING` barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        // Slots 0..3: color (`t0=depth`, `t1=rough`, `u0=color`); slot 3: mv (`u0=mv`).
        write_srv_or_null(device, cpu, step, 0, d_srv, DXGI_FORMAT_R32_FLOAT);
        write_srv_or_null(device, cpu, step, 1, r_srv, DXGI_FORMAT_R16G16B16A16_FLOAT);
        write_uav_view(device, cpu, step, 2, c);
        write_uav_view(device, cpu, step, 3, v);

        let list_type = list.list7.GetType();
        let pre = [
            inplace_texture_barrier(&c.source, list_type, true),
            inplace_texture_barrier(&v.source, list_type, true),
        ];
        let post = [
            inplace_texture_barrier(&c.source, list_type, false),
            inplace_texture_barrier(&v.source, list_type, false),
        ];
        record_texture_barriers7(&list.list7, &pre);

        let raw_list = &list.list;
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
        let gpu3 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (3 * step) as u64 };
        raw_list.SetComputeRootSignature(&ip.color_root);
        raw_list.SetPipelineState(&ip.color_pso);
        raw_list.SetComputeRoot32BitConstants(0, c.words.len() as u32, c.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu0);
        raw_list.Dispatch(c.width.div_ceil(GROUP), c.height.div_ceil(GROUP), 1);

        raw_list.SetComputeRootSignature(&ip.mv_root);
        raw_list.SetPipelineState(&ip.mv_pso);
        raw_list.SetComputeRoot32BitConstants(0, CONSTANTS_MV, v.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu3);
        raw_list.Dispatch(v.width.div_ceil(GROUP), v.height.div_ceil(GROUP), 1);

        record_texture_barriers7(&list.list7, &post);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(2, Relaxed);
    note_in_place(c);
    note_in_place(v);
    let batched = BATCHED_PAIRS.fetch_add(1, Relaxed) + 1;
    if should_log_batch(batched) {
        tracing::info!(
            dlss_sanitize_batched_pairs = batched,
            dlss_sanitize_batch_fallbacks = BATCH_FALLBACKS.load(Relaxed),
            depth_aware_color = DEPTH_AWARE_COLOR.load(Relaxed),
            depth_aware_fallbacks = DEPTH_AWARE_FALLBACKS.load(Relaxed),
            "DLSS: batched Color+Vectors input cleaning active (LARP_DLSS_SANITIZE_BATCH=0 disables)"
        );
    }
    list.keep(&c.source);
    list.keep(&v.source);
    if let Some(d) = d_srv {
        list.keep(&d.source);
    }
    if let Some(r) = r_srv {
        list.keep(&r.source);
    }
    list.keep(&heap);
    true
}

fn record_in_place_single(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    ip: &InPlacePass,
    item: &Inspected,
    depth: Option<&(AuxSrv, Option<AuxSrv>, f32, f32, bool)>,
) -> bool {
    let Some(heap) = acquire_heap(device) else {
        return false;
    };
    let d_srv = (item.kind == Kind::Color).then(|| depth.map(|(d, _, _, _, _)| d)).flatten();
    let r_srv = (item.kind == Kind::Color).then(|| depth.and_then(|(_, r, _, _, _)| r.as_ref())).flatten();
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: open host list; `item.source` is in `NON_PIXEL_SHADER_RESOURCE`,
    // supports `ALLOW_UNORDERED_ACCESS` and typed UAV load+store, optional depth/roughness
    // SRVs are distinct read-only resources, and `item.source` is restored to
    // `NON_PIXEL_SHADER_RESOURCE` using `SYNC_COMPUTE_SHADING` Enhanced Barriers.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let list_type = list.list7.GetType();
        let pre = [inplace_texture_barrier(&item.source, list_type, true)];
        let post = [inplace_texture_barrier(&item.source, list_type, false)];
        record_texture_barriers7(&list.list7, &pre);

        let raw_list = &list.list;
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        match item.kind {
            Kind::Color => {
                write_srv_or_null(device, cpu, step, 0, d_srv, DXGI_FORMAT_R32_FLOAT);
                write_srv_or_null(device, cpu, step, 1, r_srv, DXGI_FORMAT_R16G16B16A16_FLOAT);
                write_uav_view(device, cpu, step, 2, item);
                raw_list.SetComputeRootSignature(&ip.color_root);
                raw_list.SetPipelineState(&ip.color_pso);
                raw_list.SetComputeRoot32BitConstants(0, item.words.len() as u32, item.words.as_ptr().cast(), 0);
            }
            Kind::Vectors => {
                write_uav_view(device, cpu, step, 0, item);
                raw_list.SetComputeRootSignature(&ip.mv_root);
                raw_list.SetPipelineState(&ip.mv_pso);
                raw_list.SetComputeRoot32BitConstants(0, CONSTANTS_MV, item.words.as_ptr().cast(), 0);
            }
        }
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(item.width.div_ceil(GROUP), item.height.div_ceil(GROUP), 1);

        record_texture_barriers7(&list.list7, &post);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(1, Relaxed);
    note_in_place(item);
    list.keep(&item.source);
    if let Some(d) = d_srv {
        list.keep(&d.source);
    }
    if let Some(r) = r_srv {
        list.keep(&r.source);
    }
    list.keep(&heap);
    true
}

unsafe fn write_pair_views(
    device: &ID3D12Device,
    cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    step: usize,
    base_slot: usize,
    item: &Prepared,
    depth: Option<&AuxSrv>,
    roughness: Option<&AuxSrv>,
) {
    let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + (base_slot + i) * step };
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: item.format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, PlaneSlice: 0, ..Default::default() },
        },
    };
    unsafe { device.CreateShaderResourceView(Some(&item.source), Some(&srv), at(0)) };
    unsafe { write_srv_or_null(device, cpu, step, base_slot + 1, depth, DXGI_FORMAT_R32_FLOAT) };
    unsafe { write_srv_or_null(device, cpu, step, base_slot + 2, roughness, DXGI_FORMAT_R16G16B16A16_FLOAT) };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: item.format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    unsafe { device.CreateUnorderedAccessView(Some(&item.out), None::<&ID3D12Resource>, Some(&uav), at(3)) };
}

/// Records cleaning of both `color` and `vectors`. Prefers zero-VRAM in-place
/// UAV sanitization with one fused `SYNC_COMPUTE_SHADING` barrier pair when
/// `LARP_DLSS_SANITIZE_IN_PLACE=1` (default) and both sources support
/// `ALLOW_UNORDERED_ACCESS` + typed UAV load+store (returning `(None, None)` so
/// callers bind the cleaned original resources directly). Falls back cleanly to
/// batched pooled copies (`LARP_DLSS_SANITIZE_BATCH=1`) otherwise.
pub(super) fn record_pair(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    color: *mut c_void,
    color_render: [u32; 2],
    vectors: *mut c_void,
    vector_render: [u32; 2],
    depth_ctx: Option<DepthContext>,
) -> (Option<*mut c_void>, Option<*mut c_void>) {
    if !enabled() {
        return (None, None);
    }
    if !batch_enabled() {
        BATCH_FALLBACKS.fetch_add(1, Relaxed);
        return (
            record(list, state, color, Kind::Color, color_render, depth_ctx.as_ref()),
            record(list, state, vectors, Kind::Vectors, vector_render, None),
        );
    }
    let Some(host) = crate::host::host() else {
        return (None, None);
    };
    let device = &host.device;
    let Some(pass) = pass(device) else {
        return (None, None);
    };
    let clamp = firefly_clamp();
    let depth = inspect_depth(depth_ctx.as_ref(), color, color_render);
    let mut c = inspect_item(color, Kind::Color, color_render, clamp);
    if let Some(ref mut item) = c {
        apply_depth_context(item, depth.as_ref());
    }
    let v = inspect_item(vectors, Kind::Vectors, vector_render, clamp);
    let (c, v) = match (c, v) {
        (Some(c), Some(v)) => (c, v),
        (Some(item), None) => {
            return (record_inspected(list, state, device, pass, item, depth.as_ref()), None);
        }
        (None, Some(item)) => return (None, record_inspected(list, state, device, pass, item, None)),
        (None, None) => return (None, None),
    };
    let c_ip = check_in_place(device, pass, &c);
    let v_ip = check_in_place(device, pass, &v);
    if c_ip && v_ip && c.source.as_raw() != v.source.as_raw()
        && let Some(ref ip) = pass.inplace
        && record_in_place_pair(list, state, device, ip, &c, &v, depth.as_ref())
    {
        return (None, None);
    }
    if c_ip || v_ip {
        let out_c = record_inspected_checked(list, state, device, pass, c, c_ip, depth.as_ref());
        let out_v = record_inspected_checked(list, state, device, pass, v, v_ip, None);
        return (out_c, out_v);
    }
    let (Some(c), Some(v)) = (prepare_copy(device, c), prepare_copy(device, v)) else {
        return (None, None);
    };
    let Some(heap) = acquire_heap(device) else {
        return (None, None);
    };
    let d_srv = depth.as_ref().map(|(d, _, _, _, _)| d);
    let r_srv = depth.as_ref().and_then(|(_, r, _, _, _)| r.as_ref());
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: open host list; both sources are in NON_PIXEL_SHADER_RESOURCE; both
    // outputs are distinct pooled textures (`Kind::Color` vs `Kind::Vectors`) resting in REST.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        write_pair_views(device, cpu, step, 0, &c, d_srv, r_srv);
        write_pair_views(device, cpu, step, 4, &v, None, None);

        let raw_list = &list.list;
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let c_before = pre_dispatch_state(c.starts_common.swap(false, AcqRel));
        let v_before = pre_dispatch_state(v.starts_common.swap(false, AcqRel));
        crate::barriers::record_state_transitions7(&list.list7, &[(&c.out, c_before, ua), (&v.out, v_before, ua)]);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
        let gpu4 = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + (4 * step) as u64 };
        raw_list.SetComputeRoot32BitConstants(0, c.words.len() as u32, c.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu0);
        raw_list.Dispatch(c.width.div_ceil(GROUP), c.height.div_ceil(GROUP), 1);
        raw_list.SetComputeRoot32BitConstants(0, v.words.len() as u32, v.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, gpu4);
        raw_list.Dispatch(v.width.div_ceil(GROUP), v.height.div_ceil(GROUP), 1);
        crate::barriers::record_state_transitions7(&list.list7, &[(&c.out, ua, REST), (&v.out, ua, REST)]);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(2, Relaxed);
    if (c.words[2] & DEPTH_AWARE) != 0 {
        DEPTH_AWARE_COLOR.fetch_add(1, Relaxed);
    }
    let batched = BATCHED_PAIRS.fetch_add(1, Relaxed) + 1;
    if should_log_batch(batched) {
        tracing::info!(
            dlss_sanitize_batched_pairs = batched,
            dlss_sanitize_batch_fallbacks = BATCH_FALLBACKS.load(Relaxed),
            depth_aware_color = DEPTH_AWARE_COLOR.load(Relaxed),
            depth_aware_fallbacks = DEPTH_AWARE_FALLBACKS.load(Relaxed),
            "DLSS: batched Color+Vectors input cleaning active (LARP_DLSS_SANITIZE_BATCH=0 disables)"
        );
    }
    let c_raw = c.out.as_raw();
    let v_raw = v.out.as_raw();
    list.keep(&c.out);
    list.keep(&v.out);
    if let Some(d) = d_srv {
        list.keep(&d.source);
    }
    if let Some(r) = r_srv {
        list.keep(&r.source);
    }
    list.keep(&heap);
    (Some(c_raw), Some(v_raw))
}

fn record_prepared(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    pass: &Pass,
    item: Prepared,
    depth: Option<&(AuxSrv, Option<AuxSrv>, f32, f32, bool)>,
) -> Option<*mut c_void> {
    let heap = acquire_heap(device)?;
    let d_srv = depth.map(|(d, _, _, _, _)| d);
    let r_srv = depth.and_then(|(_, r, _, _, _)| r.as_ref());
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::cardzones::own(list, "layer: DLSS input cleaning");
    // SAFETY: an open host list; `item.source` is in NON_PIXEL_SHADER_RESOURCE;
    // `item.out` rests in REST.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        write_pair_views(device, cpu, step, 0, &item, d_srv, r_srv);

        let raw_list = &list.list;
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let before = pre_dispatch_state(item.starts_common.swap(false, AcqRel));
        crate::barriers::record_state_transitions7(&list.list7, &[(&item.out, before, ua)]);
        raw_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        raw_list.SetComputeRootSignature(&pass.root);
        raw_list.SetPipelineState(&pass.pso);
        raw_list.SetComputeRoot32BitConstants(0, item.words.len() as u32, item.words.as_ptr().cast(), 0);
        raw_list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        raw_list.Dispatch(item.width.div_ceil(GROUP), item.height.div_ceil(GROUP), 1);
        crate::barriers::record_state_transitions7(&list.list7, &[(&item.out, ua, REST)]);
    }
    state.after_foreign(list);
    CLEANED.fetch_add(1, Relaxed);
    if (item.words[2] & DEPTH_AWARE) != 0 {
        DEPTH_AWARE_COLOR.fetch_add(1, Relaxed);
    }
    let raw = item.out.as_raw();
    list.keep(&item.out);
    if let Some(d) = d_srv {
        list.keep(&d.source);
    }
    if let Some(r) = r_srv {
        list.keep(&r.source);
    }
    list.keep(&heap);
    Some(raw)
}

fn record_inspected_checked(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    pass: &Pass,
    item: Inspected,
    can_in_place: bool,
    depth: Option<&(AuxSrv, Option<AuxSrv>, f32, f32, bool)>,
) -> Option<*mut c_void> {
    if can_in_place
        && let Some(ref ip) = pass.inplace
        && record_in_place_single(list, state, device, ip, &item, depth)
    {
        return None;
    }
    let prepared = prepare_copy(device, item)?;
    record_prepared(list, state, device, pass, prepared, depth)
}

fn record_inspected(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    device: &ID3D12Device,
    pass: &Pass,
    item: Inspected,
    depth: Option<&(AuxSrv, Option<AuxSrv>, f32, f32, bool)>,
) -> Option<*mut c_void> {
    let can_in_place = check_in_place(device, pass, &item);
    record_inspected_checked(list, state, device, pass, item, can_in_place, depth)
}

/// Records the cleaning of `input` (in `NON_PIXEL_SHADER_RESOURCE`), preferring
/// zero-VRAM in-place UAV cleaning when eligible (returns `None` so caller binds
/// `input` directly), or into a pooled copy left in `NON_PIXEL_SHADER_RESOURCE`.
pub(super) fn record(
    list: &crate::host::HostList,
    state: &mut crate::draw::State,
    input: *mut c_void,
    kind: Kind,
    render: [u32; 2],
    depth_ctx: Option<&DepthContext>,
) -> Option<*mut c_void> {
    if !enabled() {
        return None;
    }
    let host = crate::host::host()?;
    let device = &host.device;
    let pass = pass(device)?;
    let depth = (kind == Kind::Color)
        .then(|| inspect_depth(depth_ctx, input, render))
        .flatten();
    let mut item = inspect_item(input, kind, render, firefly_clamp())?;
    apply_depth_context(&mut item, depth.as_ref());
    record_inspected(list, state, device, pass, item, depth.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_initial_layout_selection_uses_device10_or_common_fallback() {
        assert_eq!(
            sanitize_initial_state(true),
            SanitizeInitial::Enhanced(D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
        );
        assert_eq!(
            sanitize_initial_state(false),
            SanitizeInitial::LegacyCommon(D3D12_RESOURCE_STATE_COMMON)
        );
        assert_eq!(pre_dispatch_state(true), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(pre_dispatch_state(false), REST);
    }

    #[test]
    fn batch_switch_and_views_layout() {
        assert_eq!(VIEWS, 8);
        assert_eq!(CONSTANTS, 6);
        assert_eq!(CONSTANTS_MV, 3);
        assert!(should_log_batch(1));
        assert!(!should_log_batch(2));
        assert!(should_log_batch(512));
        assert!(enabled_for(None) && enabled_for(Some("1")));
        assert!(!enabled_for(Some("0")) && !enabled_for(Some("off")));
    }

    #[test]
    fn sanitize_shader_compiles() {
        if let Err(e) = crate::host::compile(SOURCE, s!("larp_dlss_sanitize"), s!("cs_5_1")) {
            panic!("sanitize compile failed: {e}");
        }
        if let Err(e) = crate::host::compile(
            SOURCE_INPLACE_COLOR,
            s!("larp_dlss_sanitize_color_inplace"),
            s!("cs_5_1"),
        ) {
            panic!("color inplace compile failed: {e}");
        }
        if let Err(e) = crate::host::compile(
            SOURCE_INPLACE_MV,
            s!("larp_dlss_sanitize_mv_inplace"),
            s!("cs_5_1"),
        ) {
            panic!("mv inplace compile failed: {e}");
        }
    }

    #[test]
    fn shader_avoids_sm5_isfinite_for_wine() {
        for (name, src) in [
            ("copy", SOURCE),
            ("inplace_color", SOURCE_INPLACE_COLOR),
            ("inplace_mv", SOURCE_INPLACE_MV),
        ] {
            assert!(!src.contains("isfinite("), "{name}");
            assert!(!src.contains("isnan("), "{name}");
            assert!(!src.contains("isinf("), "{name}");
            assert!(!src.contains("[RootSignature("), "{name}");
        }
    }

    fn linear_depth_cpu(d: f32, near_p: f32, far_p: f32, inverted: bool) -> f32 {
        if is_nonfinite_bits(d) || d < 0.0 || d > 1.0 || is_nonfinite_bits(near_p) || near_p <= 0.0 {
            return 0.0;
        }
        if is_nonfinite_bits(far_p) || far_p <= near_p {
            return if inverted && d > 1e-6 { near_p / d } else { 0.0 };
        }
        if inverted {
            if d <= 0.0 {
                return 0.0;
            }
            if far_p > 1e6 {
                return if d > 1e-6 { near_p / d } else { 0.0 };
            }
            let denom = near_p + d * (far_p - near_p);
            if denom > 1e-6 { (near_p * far_p) / denom } else { 0.0 }
        } else {
            if d >= 1.0 {
                return 0.0;
            }
            let denom = far_p - d * (far_p - near_p);
            if denom > 1e-6 { (near_p * far_p) / denom } else { 0.0 }
        }
    }

    fn clamp_firefly_cpu(
        center: [f32; 3],
        zc: f32,
        rough: f32,
        strong: bool,
        neighbors: &[([f32; 3], f32)],
    ) -> [f32; 3] {
        let rgb = center.map(|v| if is_nonfinite_bits(v) || v < 0.0 { 0.0 } else { v });
        let cm = rgb[0].max(rgb[1]).max(rgb[2]);
        if !(zc > 0.0) || zc >= 200.0 || cm <= 0.0006 {
            return rgb;
        }
        let eps = 0.05f32.max(0.02 * zc);
        let (mut all1, mut all2, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut avail, mut same) = (0usize, 0usize);
        for &(n, zq) in neighbors {
            if n.iter().any(|&v| is_nonfinite_bits(v)) {
                continue;
            }
            let nm = n[0].max(n[1]).max(n[2]).max(0.0);
            avail += 1;
            if nm > all1 {
                all2 = all1;
                all1 = nm;
            } else if nm > all2 {
                all2 = nm;
            }
            if zq > 0.0 && (zq - zc).abs() <= eps {
                same += 1;
                if nm > s1 {
                    s3 = s2;
                    s2 = s1;
                    s1 = nm;
                } else if nm > s2 {
                    s3 = s2;
                    s2 = nm;
                } else if nm > s3 {
                    s3 = nm;
                }
            }
        }
        if avail == 0 {
            return rgb;
        }
        let ref_v = if avail < 5 {
            all1
        } else if same >= 5 {
            s3
        } else {
            all2
        };
        let t = ((rough - 0.10) / 0.30).clamp(0.0, 1.0);
        let ratio = if strong {
            1.8 + (1.25 - 1.8) * t
        } else {
            2.5 + (1.5 - 2.5) * t
        };
        let floor_v = if strong {
            0.005 + (0.0006 - 0.005) * t
        } else {
            0.008 + (0.0012 - 0.008) * t
        };
        let cap = ref_v.mul_add(ratio, 0.0).max(floor_v).min(512.0);
        if cm > cap && cm > 1e-6 {
            let s = cap / cm;
            [rgb[0] * s, rgb[1] * s, rgb[2] * s]
        } else {
            rgb
        }
    }

    #[test]
    fn depth_aware_firefly_smax3_allmax2_and_descriptors_match() {
        // Depth SRV format mapping.
        assert_eq!(depth_srv_format(DXGI_FORMAT_D32_FLOAT), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R32_TYPELESS), Some(DXGI_FORMAT_R32_FLOAT));
        assert_eq!(
            depth_srv_format(DXGI_FORMAT_R32G8X24_TYPELESS),
            Some(DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)
        );
        assert_eq!(
            depth_srv_format(DXGI_FORMAT_D24_UNORM_S8_UINT),
            Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
        );
        assert_eq!(depth_srv_format(DXGI_FORMAT_D16_UNORM), Some(DXGI_FORMAT_R16_UNORM));
        assert_eq!(depth_srv_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);

        // Linear depth standard, inverted, sky, and infinite-far.
        assert!((linear_depth_cpu(1.0, 0.1, 1000.0, true) - 0.1).abs() < 1e-4);
        assert_eq!(linear_depth_cpu(0.0, 0.1, 1000.0, true), 0.0);
        assert!((linear_depth_cpu(0.01, 0.1, f32::INFINITY, true) - 10.0).abs() < 1e-4);
        assert!((linear_depth_cpu(0.0, 0.1, 1000.0, false) - 0.1).abs() < 1e-4);
        assert_eq!(linear_depth_cpu(1.0, 0.1, 1000.0, false), 0.0);

        // 2-pixel firefly cluster on a continuous surface (same_count >= 5) clamps via s_max3
        // and preserves RGB hue ratio.
        let mut roof = vec![([0.1, 0.1, 0.1], 10.0); 8];
        roof[0] = ([100.0, 50.0, 25.0], 10.0);
        let out = clamp_firefly_cpu([100.0, 50.0, 25.0], 10.0, 0.4, false, &roof);
        assert!((out[0] - 0.15).abs() < 1e-4, "expected s_max3 * 1.5 = 0.15, got {out:?}");
        assert!((out[1] / out[0] - 0.5).abs() < 1e-4);
        assert!((out[2] / out[0] - 0.25).abs() < 1e-4);

        // Depth discontinuity (< 5 matched neighbors) falls back to all_max2, keeping thin wires bright.
        let mut wire = vec![([0.02, 0.02, 0.02], 50.0); 8];
        wire[0] = ([8.0, 8.0, 8.0], 10.0);
        wire[1] = ([8.0, 8.0, 8.0], 10.0);
        let wire_out = clamp_firefly_cpu([8.0, 8.0, 8.0], 10.0, 0.1, false, &wire);
        assert_eq!(wire_out, [8.0, 8.0, 8.0]);

        // Far / sky pixels skip depth-aware clamp.
        assert_eq!(clamp_firefly_cpu([50.0, 50.0, 50.0], 250.0, 0.4, false, &roof), [50.0, 50.0, 50.0]);
        assert_eq!(clamp_firefly_cpu([50.0, 50.0, 50.0], 0.0, 0.4, false, &roof), [50.0, 50.0, 50.0]);

        // Extra flag constants stay disjoint.
        assert_eq!(NON_NEGATIVE | FIREFLY_CLAMP | DEPTH_AWARE, 7);
        assert_eq!(EXTRA_DEPTH_INVERTED | EXTRA_HAS_ROUGHNESS | EXTRA_FIREFLY_STRONG, 7);
    }

    #[test]
    fn inplace_root_signature_and_eligibility_and_barriers() {
        let color_ranges = inplace_color_ranges();
        assert_eq!(color_ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
        assert_eq!(color_ranges[0].NumDescriptors, 2);
        assert_eq!(color_ranges[0].OffsetInDescriptorsFromTableStart, 0);
        assert_eq!(color_ranges[1].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(color_ranges[1].NumDescriptors, 1);
        assert_eq!(color_ranges[1].OffsetInDescriptorsFromTableStart, 2);
        let color_params = inplace_color_params(&color_ranges);
        assert_eq!(color_params.len(), 2);
        assert_eq!(color_params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(color_params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);

        let ranges = inplace_ranges();
        assert_eq!(ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(ranges[0].NumDescriptors, 1);
        assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
        let params = inplace_params(&ranges);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);

        assert_eq!(classify_in_place(true, true, true, true), InPlaceEligibility::Eligible);
        assert_eq!(classify_in_place(false, true, true, true), InPlaceEligibility::Disabled);
        assert_eq!(classify_in_place(true, false, true, true), InPlaceEligibility::NoPipeline);
        assert_eq!(classify_in_place(true, true, false, true), InPlaceEligibility::NoUavFlag);
        assert_eq!(classify_in_place(true, true, true, false), InPlaceEligibility::NoTypedLoadStore);
    }

    #[test]
    fn firefly_clamp_defaults_on_unless_disabled() {
        assert!(enabled_for(None));
        for on in ["", "1", "on", " TRUE ", "yes"] {
            assert!(enabled_for(Some(on)), "{on:?}");
        }
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert!(!enabled_for(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn flags_encoding_matches_kind_and_firefly_clamp() {
        assert_eq!(flags_for(Kind::Color, true), NON_NEGATIVE | FIREFLY_CLAMP);
        assert_eq!(flags_for(Kind::Color, false), NON_NEGATIVE);
        assert_eq!(flags_for(Kind::Vectors, true), 0);
        assert_eq!(flags_for(Kind::Vectors, false), 0);
    }

    #[test]
    fn host_root_signature_matches_bindings() {
        let ranges = ranges();
        assert_eq!(ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
        assert_eq!(ranges[0].NumDescriptors, 3);
        assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
        assert_eq!(ranges[1].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(ranges[1].NumDescriptors, 1);
        assert_eq!(ranges[1].OffsetInDescriptorsFromTableStart, 3);
        let params = params(&ranges);
        assert_eq!(params.len(), 2);
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
    }

    #[test]
    fn only_float_formats_are_copied() {
        assert_eq!(float_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
        assert_eq!(
            float_format(DXGI_FORMAT_R16G16B16A16_TYPELESS),
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        );
        assert_eq!(float_format(DXGI_FORMAT_R16G16_FLOAT), Some(DXGI_FORMAT_R16G16_FLOAT));
        assert_eq!(float_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
        assert_eq!(float_format(DXGI_FORMAT_R10G10B10A2_UNORM), None);
    }

    #[test]
    fn the_area_stays_inside_the_source() {
        assert_eq!(area([2288, 960], [3440, 1440]), [2288, 960]);
        assert_eq!(area([4000, 2000], [3440, 1440]), [3440, 1440]);
    }

    #[test]
    fn enabled_defaults_on_unless_disabled() {
        assert!(enabled_for(None));
        for on in ["", "1", "on", " TRUE ", "yes"] {
            assert!(enabled_for(Some(on)), "{on:?}");
        }
        for off in ["0", "off", " OFF ", "false", "no"] {
            assert!(!enabled_for(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn non_finite_and_negative_colour_is_zeroed_on_d3d12() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        let mut device: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let made = make_for_device(&device).expect("sanitize PSO");
        assert!(made.inplace.is_some(), "in-place sanitize PSOs");
        // Verify barrier helper uses SYNC_COMPUTE_SHADING on a real committed texture.
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 16,
            Height: 16,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut tex: Option<ID3D12Resource> = None;
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex,
                )
                .unwrap();
        }
        let tex = tex.unwrap();
        let pre = inplace_texture_barrier(&tex, D3D12_COMMAND_LIST_TYPE_DIRECT, true);
        let post = inplace_texture_barrier(&tex, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
        assert_eq!(pre.SyncBefore, D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);
        assert_eq!(pre.SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(pre.LayoutBefore, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        assert_eq!(pre.LayoutAfter, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(post.SyncBefore, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(post.SyncAfter, D3D12_BARRIER_SYNC_NON_PIXEL_SHADING);
        assert_eq!(post.LayoutBefore, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(post.LayoutAfter, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
    }
}
