// c9da71da40af2e28, compute: ptfx_CS_PreRenderSprite (64x1x1, 0 B LDS, 0 console barriers).
//
// Native SM 6.6 replacement eliminating all 16 stripped `s_cbranch_execz` skips
// (`stripped_gone.rs:83`) and Wave64-only `Rule::WaveWideMade` exchange barriers:
// - Restores the early-out at 0x00c0 (`tid >= count`) and every per-lane/uniform skip
//   (0x04a8, 0x0544, 0x07c8, 0x1404, 0x183c, 0x186c, 0x18dc, 0x1930, 0x194c, 0x1984,
//   0x1a4c, 0x1bc0, 0x1c10, 0x1d04..0x1f6c, 0x20e4).
// - Zero `groupshared`, zero `GroupMemoryBarrierWithGroupSync()`, zero `[WaveSize(64)]`,
//   zero `WaveReadLaneFirst` inside loops — runs identically on Wave32 (Maxwell/Pascal/Ampere/Blackwell/RDNA W32)
//   and Wave64 (AMD RDNA):
//   - 0x1858: `InterlockedAdd` (no return value) via `WaveActiveCountBits(true)` + `WaveIsFirstLane()`.
//   - 0x18f4: `InterlockedMax` (signed, `v36` proven non-negative mip index) via `WaveActiveMax(int(v36))`
//     + `WaveIsFirstLane()` inside `if (v47 != 0u)`.
//   - 0x1994: coalesced bounded waterfall `InterlockedAdd` by `v36` using `WaveActiveBallot(!done).xy`,
//     `firstbitlow`, uniform-index `WaveReadLaneAt`, and `countbits` (no `while (!done)` self-loop).
// - Matches `t252`/`t253` + `BYTES_IN_HEAP_SAFE_REPLACEMENTS` ABI (`bc_table_abi.hlsli`),
//   reading CBVs/SRVs/UAVs directly without relying on translator `t128..t131` promotions.
// - Binds canonical static sampler `s3, space2` (`global_samplers_mask = 0x8`,
//   `CANONICAL_SAMPLERS[3]`: linear min/mag, point mip, clamp UVW) for `image_sample_lz` at 0x0ba0.

#include "bc_table_abi.hlsli"
#include "intel_table_atomics.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2]; // ud[1].x = table 0 (t252), ud[1].y = table 1 (t252), ud[1].z = Other(260)
};

SamplerState s3 : register(s3, space2);

precise float mul_legacy(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

bool is_finite_f32(float x)
{
    return !isnan(x) && !isinf(x);
}

float3 unpack_rgb8(uint packed)
{
    const float inv255 = asfloat(0x3b808081u);
    return float3(
        mul_legacy(inv255, float(packed & 0xffu)),
        mul_legacy(inv255, float((packed >> 8u) & 0xffu)),
        mul_legacy(inv255, float((packed >> 16u) & 0xffu)));
}

uint pack_u10x3(float3 v, float scale)
{
    const float c1023 = asfloat(0x447fc000u);
    uint rx = uint(mul_legacy(c1023, saturate(mad(v.x, scale, 0.5f))));
    uint ry = uint(mul_legacy(c1023, saturate(mad(v.y, scale, 0.5f))));
    uint rz = uint(mul_legacy(c1023, saturate(mad(v.z, scale, 0.5f))));
    return rx + (ry << 10u) + (rz << 20u);
}

uint pack_f16x2(float lo, float hi)
{
    return (f32tof16(lo) & 0xffffu) | (f32tof16(hi) << 16u);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    const uint group_x = gid.x + ud[1].z;
    const uint tid = (group_x << 6u) + gtid;
    const uint t0 = WaveReadLaneFirst(ud[1].x);
    const uint t1 = WaveReadLaneFirst(ud[1].y);

    // 0x002c..0x00bc: Uniform dispatch range check & particle index base.
    uint cb180_base;
    ByteAddressBuffer cb_180 = bc_open_cbv(t1, 0x180u, cb180_base);
    const uint4 cb180_10 = cb_180.Load4(bc_off(cb180_base, 0x10u));
    const uint s52 = cb180_10.x;
    const uint s54 = cb180_10.z;
    const uint s7_hdr = cb_180.Load(bc_off(cb180_base, 0x0cu));

    uint base_idx = s7_hdr;
    uint count = 0u;
    if ((s52 & 0x00080000u) == 0u)
    {
        uint srv20_base;
        ByteAddressBuffer srv_20 = bc_open_raw_srv(t1, 0x020u, srv20_base);
        const uint rec_off = s7_hdr << 3u;
        base_idx = srv_20.Load(bc_off(srv20_base, rec_off | 4u)) & 0x000fffffu;
        count = srv_20.Load(bc_off(srv20_base, rec_off));
    }
    else
    {
        count = cb_180.Load(bc_off(cb180_base, 0x24u));
    }

    if (tid >= count)
    {
        return; // 0x00c0: early-out restored
    }

    const uint v0 = base_idx + tid;
    const uint p_off = v0 * 164u;

    // 0x00c4..0x013c: Load particle record (table 1 +0x120, stride 164).
    uint uav120_base;
    RWByteAddressBuffer uav_120 = bc_open_raw_uav(t1, 0x120u, uav120_base);
    uint cb1a0_base;
    ByteAddressBuffer cb_1a0 = bc_open_cbv(t1, 0x1a0u, cb1a0_base);

    uint4 v25_28 = uav_120.Load4(bc_off(uav120_base, p_off));
    const float3 v19_21 = asfloat(uav_120.Load3(bc_off(uav120_base, p_off + 16u)));
    const uint v29_orig = uav_120.Load(bc_off(uav120_base, p_off + 28u));
    const uint3 v30_32 = uav_120.Load3(bc_off(uav120_base, p_off + 32u));
    const uint v22 = uav_120.Load(bc_off(uav120_base, p_off + 44u));
    const uint v23 = uav_120.Load(bc_off(uav120_base, p_off + 48u));
    const int v24 = asint(uav_120.Load(bc_off(uav120_base, p_off + 52u)));
    const uint3 v4_6_u = uav_120.Load3(bc_off(uav120_base, p_off + 100u));
    const uint4 v7_10_u = uav_120.Load4(bc_off(uav120_base, p_off + 112u));
    const float4 v15_18 = asfloat(uav_120.Load4(bc_off(uav120_base, p_off + 128u)));
    const uint v3_orig = uav_120.Load(bc_off(uav120_base, p_off + 144u));
    const uint4 v11_14 = uav_120.Load4(bc_off(uav120_base, p_off + 148u));

    const float v19 = v19_21.x;
    const float v20 = v19_21.y;
    const float v21 = v19_21.z;
    const float v4 = asfloat(v4_6_u.x);
    const float v5 = asfloat(v4_6_u.y);
    const float v6 = asfloat(v4_6_u.z);
    const float v7 = asfloat(v7_10_u.x);
    const float v8 = asfloat(v7_10_u.y);
    const float v9 = asfloat(v7_10_u.z);
    const float v15 = v15_18.x;
    const float v16_orig = v15_18.y;
    const float v17 = v15_18.z;
    const float v18 = v15_18.w;

    // 0x0148..0x0194: Angle & optional facing flip.
    float v33 = f16tof32(v29_orig & 0xffffu);
    const float v44_uv_x = saturate(f16tof32(v22 >> 16u));

    const float4 s60_63 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0xc0u)));
    if ((s52 & 0x08000000u) == 0u)
    {
        float d34 = (-v19) - s60_63.x;
        float d35 = (-v20) - s60_63.y;
        float cross_z = mad(v7, d35, -mul_legacy(v8, d34));
        if (0.0f > cross_z)
        {
            v33 = -v33;
        }
    }

    // 0x0194..0x028c: Descriptors, flags, camera ray & axis setup.
    uint cb1c0_base;
    ByteAddressBuffer cb_1c0 = bc_open_cbv(t1, 0x1c0u, cb1c0_base);
    uint cb1e0_base;
    ByteAddressBuffer cb_1e0 = bc_open_cbv(t1, 0x1e0u, cb1e0_base);
    uint cb200_base;
    ByteAddressBuffer cb_200 = bc_open_cbv(t1, 0x200u, cb200_base);
    uint srv40_base;
    ByteAddressBuffer srv_40 = bc_open_raw_srv(t1, 0x040u, srv40_base);

    const bool b_bit30 = ((v23 >> 30u) & 1u) == 1u;
    const bool b_sign = int(v23) < 0;
    const uint v41_flag = v23 & 0x40000000u;
    if ((s52 & 0x04000000u) != 0u)
    {
        v33 = 0.0f;
    }

    float v38_d = (-v19) - s60_63.x;
    float v36_d = (-v20) - s60_63.y;
    float v37_d = (-v21) - s60_63.z;
    const float inv_cam = rsqrt(mad(v37_d, v37_d, mad(v38_d, v38_d, mul_legacy(v36_d, v36_d))));
    const float v48 = mul_legacy(v38_d, inv_cam);
    const float v49 = mul_legacy(v36_d, inv_cam);
    const float v50 = mul_legacy(v37_d, inv_cam);

    const float2 s6_7_290 = asfloat(cb_1c0.Load2(bc_off(cb1c0_base, 0x290u)));
    const float2 s68_69 = asfloat(cb_1e0.Load2(bc_off(cb1e0_base, 0x10u)));
    const float v76_uv_y = mul_legacy(asfloat(0x40200000u), s6_7_290.x);

    const bool flag_no_40000 = (s52 & 0x00040000u) == 0u;
    const float v55_off = mul_legacy(s68_69.y, v48);
    const float v56_off = mul_legacy(s68_69.y, v49);
    const float v54_off = mul_legacy(s68_69.y, v50);

    float v34 = 1.0f;
    float v35 = 0.0f;
    float v40 = 0.0f;
    float v39 = 0.0f;
    float v42 = 1.0f;
    float v43 = 0.0f;
    float v45 = 0.0f;
    const float k_axis_eps = asfloat(0x3f7fffacu);

    if (flag_no_40000)
    {
        if ((s54 & 0x00000c01u) != 0u)
        {
            float ax = s60_63.y + v20;
            float ay = s60_63.x + v19;
            float az = s60_63.z + v21;
            float ainv = rsqrt(mad(az, az, mad(ay, ay, mul_legacy(ax, ax))));
            v43 = mul_legacy(ainv, ay);
            v42 = mul_legacy(ainv, ax);
            v45 = mul_legacy(ainv, az);

            if (s54 == 1u)
            {
                v39 = abs(v45);
                v34 = 1.0f;
                v35 = 0.0f;
                if (v39 < k_axis_eps)
                {
                    float hinv = rsqrt(mad(v42, v42, mul_legacy(v43, v43)));
                    v34 = mul_legacy(hinv, v42);
                    v35 = mul_legacy(hinv, -v43);
                }
                float t40 = mul_legacy(v45, v34);
                float t43 = mul_legacy(v35, v43);
                float t45 = mul_legacy(v35, v45);
                float t42 = mad(v34, v42, -t43);
                float t46 = rsqrt(mad(t42, t42, mad(t45, t45, mul_legacy(t40, t40))));
                v45 = mul_legacy(t46, t45);
                v43 = mul_legacy(t46, -t40);
                v42 = mul_legacy(t42, t46);
                v40 = 0.0f;
            }
            else
            {
                float b34 = v9;
                float b35 = v8;
                float b39 = v7;
                if (s54 == 0x400u)
                {
                    uint s6_i = cb_200.Load(bc_off(cb200_base, 0u));
                    float4 bv = asfloat(srv_40.Load4(bc_off(srv40_base, (s6_i << 7u) | 0x70u)));
                    b34 = bv.z;
                    b35 = bv.y;
                    b39 = bv.x;
                }
                float c40 = mad(b39, v45, -mul_legacy(b34, v43));
                float c34 = mad(b34, v42, -mul_legacy(b35, v45));
                float c35 = mad(b35, v43, -mul_legacy(b39, v42));
                float cinv = rsqrt(mad(c35, c35, mad(c34, c34, mul_legacy(c40, c40))));
                v40 = mul_legacy(cinv, c35);
                v35 = mul_legacy(c40, cinv);
                v34 = mul_legacy(c34, cinv);
                float n45 = mad(v35, v45, -mul_legacy(v40, v42));
                float n42 = mad(v34, v42, -mul_legacy(v35, v43));
                float n43 = mad(v40, v43, -mul_legacy(v34, v45));
                v45 = n45;
                v42 = n42;
                v43 = n43;
                v39 = 0.0f;
            }
        }
        else if ((s54 & 14u) != 0u)
        {
            float3 s12_14 = asfloat(cb_180.Load3(bc_off(cb180_base, 0xc0u)));
            float3 s8_10 = asfloat(cb_180.Load3(bc_off(cb180_base, 0xe0u)));
            v39 = 0.0f;
            v34 = s12_14.x;
            v35 = s12_14.y;
            v40 = s12_14.z;
            v45 = s8_10.x;
            v43 = s8_10.y;
            v42 = s8_10.z;
        }
        else if (s54 == 16u || s54 == 0x100u)
        {
            float ax = s60_63.y + v20;
            float ay = s60_63.x + v19;
            float az = s60_63.z + v21;
            float ainv = rsqrt(mad(az, az, mad(ay, ay, mul_legacy(ax, ax))));
            float d43 = mul_legacy(ainv, ax);
            float d42 = mul_legacy(ainv, ay);
            float d45 = mul_legacy(ainv, az);
            float dot_d = mad(d45, v9, mad(d42, v7, mul_legacy(d43, v8)));
            v39 = abs(dot_d);
            v34 = 1.0f;
            v35 = 0.0f;
            v40 = 0.0f;
            if (v39 < k_axis_eps)
            {
                float p40 = mad(d45, v7, -mul_legacy(d42, v9));
                float p35 = mad(d43, v9, -mul_legacy(d45, v8));
                float p42 = mad(d42, v8, -mul_legacy(d43, v7));
                float pinv = rsqrt(mad(p42, p42, mad(p35, p35, mul_legacy(p40, p40))));
                v34 = mul_legacy(pinv, p35);
                v35 = mul_legacy(pinv, p40);
                v40 = mul_legacy(pinv, p42);
            }
            v42 = v9;
            v43 = v8;
            v45 = v7;
        }
        else if ((s54 & 0xe0u) != 0u)
        {
            float3 s8_10 = asfloat(cb_180.Load3(bc_off(cb180_base, 0xd0u)));
            float dot_d = mad(s8_10.z, v9, mad(s8_10.x, v7, mul_legacy(s8_10.y, v8)));
            v39 = abs(dot_d);
            v34 = 1.0f;
            v35 = 0.0f;
            v40 = 0.0f;
            if (v39 < k_axis_eps)
            {
                float p40 = mad(s8_10.z, v7, -mul_legacy(s8_10.x, v9));
                float p35 = mad(s8_10.y, v9, -mul_legacy(s8_10.z, v8));
                float p42 = mad(s8_10.x, v8, -mul_legacy(s8_10.y, v7));
                float pinv = rsqrt(mad(p42, p42, mad(p35, p35, mul_legacy(p40, p40))));
                v34 = mul_legacy(pinv, p35);
                v35 = mul_legacy(pinv, p40);
                v40 = mul_legacy(pinv, p42);
            }
            v42 = v9;
            v43 = v8;
            v45 = v7;
        }
        else if (s54 == 0x200u)
        {
            v39 = abs(v9);
            v34 = 1.0f;
            v35 = 0.0f;
            if (v39 < k_axis_eps)
            {
                float hinv = rsqrt(mad(-v8, -v8, mul_legacy(v7, v7)));
                v34 = mul_legacy(-v8, hinv);
                v35 = mul_legacy(hinv, v7);
            }
            float t40 = mul_legacy(v9, v34);
            float t43 = mul_legacy(-v7, v35);
            float t42 = mul_legacy(-v9, v35);
            float t46 = mad(v34, -v8, -t43);
            float tinv = rsqrt(mad(t46, t46, mad(t42, t42, mul_legacy(t40, t40))));
            v45 = mul_legacy(tinv, t42);
            v43 = mul_legacy(tinv, t40);
            v42 = mul_legacy(t46, tinv);
            v40 = 0.0f;
        }
    }

    // 0x05a0..0x0688: Rotate quad basis by v33 (turns) and compute center + radius.
    const float inv_2pi = asfloat(0x3e22f983u);
    const float two_pi = asfloat(0x40c90fdbu);
    const float frac_t = mad(v33, inv_2pi, -trunc(mul_legacy(inv_2pi, v33)));
    const float wrap_t = (frac_t == 0.0f) ? frac_t : (frac_t - round(frac_t));
    const float rad = wrap_t * two_pi;
    const float s_rot = sin(rad);
    const float c_rot = cos(rad);

    const float v57 = v18 + v17;
    const float v45_span = v15 + v16_orig;

    const float v60 = mad(c_rot, v35, -mul_legacy(s_rot, v43));
    const float v63 = mad(c_rot, v34, -mul_legacy(s_rot, v45));
    const float v62 = mad(c_rot, v40, -mul_legacy(s_rot, v42));
    const float v58 = mad(s_rot, v35, mul_legacy(c_rot, v43));
    const float v61 = mad(s_rot, v34, mul_legacy(c_rot, v45));
    const float v59 = mad(s_rot, v40, mul_legacy(c_rot, v42));

    const float w33 = mad(v58, v45_span, mul_legacy(v60, v57));
    const float w34 = mad(v61, v45_span, mul_legacy(v63, v57));
    const float w40 = mad(v59, v45_span, mul_legacy(v62, v57));

    float ctr_x = mad(0.5f, w34, mad(-v63, v17, mad(v16_orig, -v61, v19)));
    float ctr_y = mad(0.5f, w33, mad(-v60, v17, mad(v16_orig, -v58, v20)));
    float ctr_z = mad(0.5f, w40, mad(-v62, v17, mad(v16_orig, -v59, v21)));

    const float v51 = mul_legacy(v61, v45_span);
    const float v53 = mul_legacy(v58, v45_span);
    const float v52 = mul_legacy(v59, v45_span);

    const float hr0 = mul_legacy(0.5f, w33);
    const float hr1 = mul_legacy(0.5f, w34);
    const float hr2 = mul_legacy(0.5f, w40);
    const float v65_rad = sqrt(mad(hr2, hr2, mad(hr1, hr1, mul_legacy(hr0, hr0))));

    // 0x068c..0x06ec: Optional screen/projection center override.
    if (!flag_no_40000)
    {
        float3 r0 = asfloat(cb_180.Load3(bc_off(cb180_base, 0xf0u)));
        float3 r1 = asfloat(cb_180.Load3(bc_off(cb180_base, 0x100u)));
        float3 r2 = asfloat(cb_180.Load3(bc_off(cb180_base, 0x110u)));
        float sc = asfloat(cb_180.Load(bc_off(cb180_base, 0x130u)));
        float3 off = asfloat(cb_180.Load3(bc_off(cb180_base, 0x150u)));
        float px = mad(r0.x, ctr_x, mad(r0.y, ctr_z, r0.z));
        float py = mad(r1.x, ctr_x, mad(r1.y, ctr_z, r1.z));
        float pz = mad(r2.x, ctr_x, mad(r2.y, ctr_z, r2.z));
        ctr_x = mad(sc, px, off.x);
        ctr_y = mad(sc, py, off.y);
        ctr_z = mad(sc, pz, off.z);
    }

    // 0x06f0..0x0818: Frustum & distance cull visibility test.
    const uint2 s74_75 = cb_200.Load2(bc_off(cb200_base, 0u));
    const uint fr_off = s74_75.x << 7u;
    const float4 pl0 = asfloat(srv_40.Load4(bc_off(srv40_base, fr_off)));
    const float4 pl1 = asfloat(srv_40.Load4(bc_off(srv40_base, fr_off + 16u)));
    const float4 pl2 = asfloat(srv_40.Load4(bc_off(srv40_base, fr_off + 32u)));
    const float4 pl3 = asfloat(srv_40.Load4(bc_off(srv40_base, fr_off + 48u)));
    const float4 pl4 = asfloat(srv_40.Load4(bc_off(srv40_base, fr_off | 64u)));
    const float4 pl5 = asfloat(srv_40.Load4(bc_off(srv40_base, (fr_off | 64u) + 16u)));

    const float neg_r = -v65_rad;
    uint v47 = (
        mad(pl0.x, ctr_x, mad(pl0.y, ctr_y, mad(pl0.z, ctr_z, pl0.w))) >= neg_r &&
        mad(pl1.x, ctr_x, mad(pl1.y, ctr_y, mad(pl1.z, ctr_z, pl1.w))) >= neg_r &&
        mad(pl2.x, ctr_x, mad(pl2.y, ctr_y, mad(pl2.z, ctr_z, pl2.w))) >= neg_r &&
        mad(pl3.x, ctr_x, mad(pl3.y, ctr_y, mad(pl3.z, ctr_z, pl3.w))) >= neg_r &&
        mad(pl4.x, ctr_x, mad(pl4.y, ctr_y, mad(pl4.z, ctr_z, pl4.w))) >= neg_r &&
        mad(pl5.x, ctr_x, mad(pl5.y, ctr_y, mad(pl5.z, ctr_z, pl5.w))) >= neg_r) ? 1u : 0u;

    const float s7_cull = asfloat(s7_hdr);
    if (v47 != 0u && s7_cull > 0.0f)
    {
        float3 ref_pos = asfloat(cb_1c0.Load3(bc_off(cb1c0_base, 0x2c0u)));
        float dx = ctr_x - ref_pos.x;
        float dy = ctr_y - ref_pos.y;
        float dz = ctr_z - ref_pos.z;
        float d = sqrt(mad(dz, dz, mad(dy, dy, mul_legacy(dx, dx)))) - v65_rad;
        v47 = (s7_cull >= d) ? 1u : 0u;
    }

    // 0x081c..0x0920: Pack & store tangent/binormal basis to table 1 +0x0e0 (stride 8).
    const float basis_sc = (v47 != 0u) ? 1.0f : 0.0f;
    const uint out_v40_b = pack_u10x3(float3(mul_legacy(0.5f, v61), mul_legacy(0.5f, v58), mul_legacy(0.5f, v59)), basis_sc);
    const uint out_v66_b = pack_u10x3(float3(mul_legacy(0.5f, v63), mul_legacy(0.5f, v60), mul_legacy(0.5f, v62)), basis_sc);

    uint uav0e0_base;
    RWByteAddressBuffer uav_0e0 = bc_open_raw_uav(t1, 0x0e0u, uav0e0_base);
    uav_0e0.Store(bc_off(uav0e0_base, v0 << 3u), out_v66_b);
    uav_0e0.Store(bc_off(uav0e0_base, (v0 << 3u) + 4u), out_v40_b);

    // 0x08e8..0x0904: Cross product basis normal (v34, v33, v35).
    const float n34 = mad(v60, v59, -mul_legacy(v62, v58));
    const float n33 = mad(v62, v61, -mul_legacy(v63, v59));
    const float n35 = mad(v63, v58, -mul_legacy(v60, v61));

    // 0x090c..0x0934: Grazing fade.
    float v64_fade = 1.0f;
    if ((s52 & 4u) != 0u)
    {
        v64_fade = saturate(mad(asfloat(0x48430c31u), -(v39 + asfloat(0xbf7fff58u)), 1.0f));
    }

    // 0x0940..0x0a7c: Clipping against planes at 0x78 / 0x7c.
    float v66_c = 1.0f;
    float v67_c = 0.0f;
    float out_v39 = v15;
    float out_v40 = v16_orig;
    if (flag_no_40000 && (s54 & 0x00000c01u) == 0u && (s52 & 0x00000180u) != 0u)
    {
        float dv39 = v20 - v5;
        float dv40 = v19 - v4;
        float dv67 = v21 - v6;
        float dist_p = sqrt(mad(dv67, dv67, mad(dv40, dv40, mul_legacy(dv39, dv39))));
        float dot_p = mad(dv67, v59, mad(dv40, v61, mul_legacy(dv39, v58)));
        float s_dist = (0.0f > dot_p) ? -dist_p : dist_p;

        if ((s52 & 0x00000080u) != 0u)
        {
            float c78 = asfloat(cb_180.Load(bc_off(cb180_base, 0x78u)));
            if (c78 > (s_dist + v15))
            {
                out_v40 = -v15;
            }
            else if (c78 > (s_dist - v16_orig))
            {
                out_v40 = s_dist - c78;
            }
        }
        if ((s52 & 0x00000100u) != 0u)
        {
            float c7c = asfloat(cb_180.Load(bc_off(cb180_base, 0x7cu)));
            if (c7c < (s_dist - out_v40))
            {
                out_v39 = -out_v40;
            }
            else if (c7c < (s_dist + v15))
            {
                out_v39 = c7c - s_dist;
            }
        }
        if ((s52 & 64u) != 0u)
        {
            float rcp_span = 1.0f / v45_span;
            v67_c = mul_legacy(rcp_span, v15 - out_v39);
            v66_c = mul_legacy(rcp_span, out_v40 + v15);
        }
    }

    // 0x0a80..0x0c38: Decode packed RGBA8 LUT entries & optional 2D LUT texture sample.
    const uint out_v15 = (f32tof16(1.0f - v67_c) << 16u) | (f32tof16(1.0f - v66_c) & 0xffffu);

    const uint lut_r0 = 25u + ((v23 >> 2u) & 63u);
    const uint lut_r1 = 25u + ((v23 >> 10u) & 63u);
    const uint4 lut_w0 = cb_1c0.Load4(bc_off(cb1c0_base, lut_r0 << 4u));
    const uint4 lut_w1 = cb_1c0.Load4(bc_off(cb1c0_base, lut_r1 << 4u));
    const uint c0_sel = v23 & 3u;
    const uint c1_sel = (v23 >> 8u) & 3u;
    const uint c0_pk = (c0_sel == 0u) ? lut_w0.x : ((c0_sel == 1u) ? lut_w0.y : ((c0_sel == 2u) ? lut_w0.z : lut_w0.w));
    const uint c1_pk = (c1_sel == 0u) ? lut_w1.x : ((c1_sel == 1u) ? lut_w1.y : ((c1_sel == 2u) ? lut_w1.z : lut_w1.w));

    const float inv255 = asfloat(0x3b808081u);
    float b66 = min(mul_legacy(inv255, float(c0_pk & 0xffu)), mul_legacy(inv255, float(c1_pk & 0xffu)));
    float b45 = max(mul_legacy(inv255, float((c0_pk >> 8u) & 0xffu)), mul_legacy(inv255, float((c1_pk >> 8u) & 0xffu)));
    float b16 = min(mul_legacy(inv255, float((c0_pk >> 16u) & 0xffu)), mul_legacy(inv255, float((c1_pk >> 16u) & 0xffu)));
    float b69 = max(mul_legacy(inv255, float((c0_pk >> 24u) & 0xffu)), mul_legacy(inv255, float((c1_pk >> 24u) & 0xffu)));

    if ((s52 & 0x00008000u) != 0u)
    {
        Texture2D<float4> tex_c0 = ResourceDescriptorHeap[bc_view_slot(t1, 0x0c0u)];
        float4 smp = tex_c0.SampleLevel(s3, float2(v44_uv_x, v76_uv_y), 0.0f);
        float m_rb = f16tof32(f32tof16(max(abs(smp.x), abs(smp.z))));
        float m_ga = f16tof32(f32tof16(max(abs(smp.y), abs(smp.w))));
        b66 = mad(b66, 1.0f, -m_rb);
        b45 = mad(m_rb, 1.0f, b45);
        b16 = mad(b16, 1.0f, -m_ga);
        b69 = mad(m_ga, 1.0f, b69);
    }

    const float s67 = saturate(b66);
    const float s68 = saturate(b45);
    const float s66 = saturate(1.0f - b69);
    const float s69 = saturate(1.0f - b16);
    const uint out_v44 = pack_f16x2(s67, s68);
    const uint out_v45 = pack_f16x2(s66, s69);

    // 0x0be0..0x0e68: Softness / depth-fade factor (v16).
    const float2 s12_13 = asfloat(cb_1e0.Load2(bc_off(cb1e0_base, 0u)));
    uint srv_a0_base;
    ByteAddressBuffer srv_a0 = bc_open_raw_srv(t1, 0x0a0u, srv_a0_base);

    float v16_soft = 1.0f;
    if (!((s12_13.x == 0.0f && s68_69.x == 0.0f) || (cb_180.Load(bc_off(cb180_base, 0xfcu)) & 0x00000200u) != 0u))
    {
        float4 s8_11 = asfloat(cb_180.Load4(bc_off(cb180_base, 0xb0u)));
        float k_lin = mul_legacy(s8_11.x, s12_13.x);
        float k_scr = mul_legacy(s8_11.z, s68_69.x);

        v16_soft = 0.0f;
        if (k_lin > 0.0f)
        {
            float s9_sc = asfloat(cb_180.Load(bc_off(cb180_base, 0x15cu)));
            float lx = s60_63.y + (v56_off + v20);
            float ly = s60_63.x + (v55_off + v19);
            float lz = s60_63.z + (v54_off + v21);
            float ldist = sqrt(mad(lz, lz, mad(ly, ly, mul_legacy(lx, lx))));
            float denom = max(asfloat(0x3727c5acu), mul_legacy(s8_11.x, s12_13.x - s12_13.y));
            float num = mad(s9_sc, ldist, -mul_legacy(s12_13.y, s8_11.x));
            v16_soft = saturate(mul_legacy(num, 1.0f / denom));
        }

        if (k_scr > 0.0f)
        {
            float3 off80 = asfloat(cb_1a0.Load3(bc_off(cb1a0_base, 0x80u)));
            float4 m0 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x00u)));
            float4 m1 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x10u)));
            float4 m2 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x20u)));
            float4 m3 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x30u)));
            float4 p0 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x160u)));
            float4 p1 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x170u)));
            float4 p2 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x180u)));
            float4 p3 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x190u)));

            float3 q1 = float3(mad(off80.x, v65_rad, v19), mad(off80.y, v65_rad, v20), mad(off80.z, v65_rad, v21));
            float3 w0 = mad(m0.xyz, v19, mad(m1.xyz, v20, mad(m2.xyz, v21, m3.xyz)));
            float3 w1 = mad(m0.xyz, q1.x, mad(m1.xyz, q1.y, mad(m2.xyz, q1.z, m3.xyz)));
            float4 c0 = mad(p0, w0.x, mad(p1, w0.y, mad(p2, w0.z, p3)));
            float4 c1 = mad(p0, w1.x, mad(p1, w1.y, mad(p2, w1.z, p3)));
            float iw0 = 1.0f / c0.w;
            float iw1 = 1.0f / c1.w;
            float dx = mad(c0.x, iw0, -mul_legacy(c1.x, iw1));
            float dy = mad(c0.y, iw0, -mul_legacy(c1.y, iw1));
            float fscr = saturate(mul_legacy(rsqrt(mad(dy, dy, mul_legacy(dx, dx))), k_scr));
            v16_soft = max(v16_soft, fscr);
        }
    }

    const uint out_v16 = pack_f16x2(v16_soft, v64_fade);

    // 0x0e6c..0x11d0: Screen-space projection & optional anisotropic shrink factors.
    uint srv_80_base;
    ByteAddressBuffer srv_80 = bc_open_raw_srv(t1, 0x080u, srv_80_base);
    const float2 s54_55_sz = asfloat(srv_80.Load2(bc_off(srv_80_base, 0x44u)));
    const float4 m0 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x00u)));
    const float4 m1 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x10u)));
    const float4 m2 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x20u)));
    const float4 m3 = asfloat(srv_a0.Load4(bc_off(srv_a0_base, 0x30u)));
    const float4 p0 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x160u)));
    const float4 p1 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x170u)));
    const float4 p2 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x180u)));
    const float4 p3 = asfloat(cb_1a0.Load4(bc_off(cb1a0_base, 0x190u)));

    float3 wc = mad(m0.xyz, ctr_x, mad(m1.xyz, ctr_y, mad(m2.xyz, ctr_z, m3.xyz)));
    float4 cc = mad(p0, wc.x, mad(p1, wc.y, mad(p2, wc.z, p3)));
    float iwc = 1.0f / cc.w;
    float proj_u = mul_legacy(cc.x, iwc);
    float proj_v = mul_legacy(cc.y, iwc);

    float out_s65 = 1.0f;
    float out_s56 = 1.0f;
    if (flag_no_40000)
    {
        float dv = s69 - s66;
        float du = s68 - s67;
        float mu = mad(0.5f, du, s67);
        float mv = mad(0.5f, dv, s66);
        float k69 = mul_legacy(m0.w, v17);
        float k68 = mul_legacy(out_v40, m0.w);
        float k70 = mul_legacy(m0.w, v61);
        float k71 = out_v40 + out_v39;
        float k56 = mul_legacy(v49, m0.w);
        float k65 = mul_legacy(v48, m0.w);
        float k61 = mul_legacy(m0.w, v58);
        float k72 = mul_legacy(v50, m0.w);
        float k61b = mul_legacy(m0.w, v59);
        float t70 = mul_legacy(k70, k71);
        float t58 = mul_legacy(k61, k71);
        float t59 = mul_legacy(k61b, k71);

        float3 base_p = float3(
            mad(-k68, v61, mad(v63, -k69, v19)),
            mad(-k68, v58, mad(v60, -k69, v20)),
            mad(-k68, v59, mad(v62, -k69, v21)));
        float3 p_a = base_p + float3(mad(mv, t70, mul_legacy(mu, k56)), mad(mv, t58, mul_legacy(mu, k65)), mad(mv, t59, mul_legacy(mu, k72)));
        float3 p_b = p_a + float3(0.5f * k56, 0.5f * k65, 0.5f * k72);
        float3 p_c = p_a + float3(0.5f * t70, 0.5f * t58, 0.5f * t59);

        float3 wa = mad(m0.xyz, p_a.x, mad(m1.xyz, p_a.y, mad(m2.xyz, p_a.z, m3.xyz)));
        float3 wb = mad(m0.xyz, p_b.x, mad(m1.xyz, p_b.y, mad(m2.xyz, p_b.z, m3.xyz)));
        float3 wc2 = mad(m0.xyz, p_c.x, mad(m1.xyz, p_c.y, mad(m2.xyz, p_c.z, m3.xyz)));
        float4 ca = mad(p0, wa.x, mad(p1, wa.y, mad(p2, wa.z, p3)));
        float4 cb = mad(p0, wb.x, mad(p1, wb.y, mad(p2, wb.z, p3)));
        float4 cc2 = mad(p0, wc2.x, mad(p1, wc2.y, mad(p2, wc2.z, p3)));
        float iwa = 1.0f / ca.w;
        float iwb = 1.0f / cb.w;
        float iwc2 = 1.0f / cc2.w;
        float2 uva = mad(float2(mul_legacy(ca.x, iwa), mul_legacy(ca.y, iwa)), 0.5f, 0.5f);
        float2 uvb = mad(float2(mul_legacy(cb.x, iwb), mul_legacy(cb.y, iwb)), 0.5f, 0.5f);
        float2 uvc = mad(float2(mul_legacy(cc2.x, iwc2), mul_legacy(cc2.y, iwc2)), 0.5f, 0.5f);
        float2 da = (uvb - uva) * s54_55_sz;
        float2 dc = (uvc - uva) * s54_55_sz;
        float la = sqrt(mad(da.y, da.y, mul_legacy(da.x, da.x)));
        float lc = sqrt(mad(dc.y, dc.y, mul_legacy(dc.x, dc.x)));
        const float k_eps = asfloat(0x3951b9c5u);
        out_s65 = (la > k_eps) ? mul_legacy(0.25f, 1.0f / min(0.25f, la)) : 1.0f;
        out_s56 = (lc > k_eps) ? mul_legacy(0.25f, 1.0f / min(0.25f, lc)) : 1.0f;
    }

    // 0x11d4..0x13c8: Optional motion/screen-size LOD alpha factor (v58 -> v55).
    float v58_lod = 0.0f;
    if ((s52 & 0x00400000u) != 0u)
    {
        float3 s24_26 = asfloat(cb_1a0.Load3(bc_off(cb1a0_base, 0x80u)));
        float3 s28_30 = asfloat(cb_1a0.Load3(bc_off(cb1a0_base, 0x90u)));
        float2 s60_61_a8 = asfloat(cb_180.Load2(bc_off(cb180_base, 0xa8u)));
        float s10_8c = asfloat(cb_180.Load(bc_off(cb180_base, 0x8cu)));

        float v59_c = (-ctr_y) - s60_63.y;
        float v60_c = (-ctr_x) - s60_63.x;
        float v61_c = (-ctr_z) - s60_63.z;
        float inv_dc = rsqrt(mad(v61_c, v61_c, mad(v60_c, v60_c, mul_legacy(v59_c, v59_c))));
        float hv = mul_legacy(0.5f, v57);
        float hh = 0.5f * (out_v40 + out_v39);
        float3 sp = float3(
            mad(-s28_30.x, hh, mad(hv, -s24_26.x, ctr_x)),
            mad(-s28_30.y, hh, mad(hv, -s24_26.y, ctr_y)),
            mad(-s28_30.z, hh, mad(hv, -s24_26.z, ctr_z)));
        float3 ws = mad(m0.xyz, sp.x, mad(m1.xyz, sp.y, mad(m2.xyz, sp.z, m3.xyz)));
        float4 cs = mad(p0, ws.x, mad(p1, ws.y, mad(p2, ws.z, p3)));
        float iws = 1.0f / cs.w;
        float du = mul_legacy(0.5f, abs(mad(cs.x, iws, -proj_u)));
        float dv = mul_legacy(0.5f, abs(mad(cs.y, iws, -proj_v)));
        float r_u = saturate(0.5f / mad(abs(s54_55_sz.x), du, asfloat(0x38d1b717u)));
        float r_v = saturate(0.5f / mad(abs(s54_55_sz.y), dv, asfloat(0x38d1b717u)));
        float su = mul_legacy(s60_61_a8.x, r_u);
        float sv = mul_legacy(s60_61_a8.y, r_v);
        float l_sz = max(0.0f, mad(log2(mad(sv, sv, mul_legacy(su, su))), 0.5f, -1.0f));
        float nd = abs(mad(mul_legacy(v61_c, inv_dc), n35, mad(mul_legacy(v60_c, inv_dc), n33, mul_legacy(mul_legacy(v59_c, inv_dc), n34))));
        float wt = exp2(mul_legacy(asfloat(0x3d4ccccdu), log2(nd)));
        v58_lod = mad(l_sz - s10_8c, wt, s10_8c);
    }

    const uint out_v54 = pack_f16x2(out_s65, out_s56);
    const uint out_v55 = uint(clamp(round(mul_legacy(asfloat(0x437f0000u), saturate(mul_legacy(asfloat(0x3d008081u), v58_lod)))), 0.0f, 255.0f));

    // 0x136c..0x14a8: Color tint blends.
    uint srv_60_base;
    ByteAddressBuffer srv_60 = bc_open_raw_srv(t1, 0x060u, srv_60_base);
    const float s14_tint = asfloat(srv_60.Load(bc_off(srv_60_base, 0u)));
    const float s10_tint = asfloat(cb_180.Load(bc_off(cb180_base, 0xecu)));

    float3 col = saturate(asfloat(v25_28.xyz));
    if (v24 >= 0 && s14_tint > 0.0f)
    {
        uint srv_t0_580_base;
        ByteAddressBuffer srv_t0_580 = bc_open_raw_srv(t0, 0x580u, srv_t0_580_base);
        float3 tint = unpack_rgb8(srv_t0_580.Load(bc_off(srv_t0_580_base, uint(v24) << 2u)));
        col = mad(s14_tint, tint - col, col);
    }
    if (s10_tint > 0.0f)
    {
        uint srv_00_base;
        ByteAddressBuffer srv_00 = bc_open_raw_srv(t1, 0x000u, srv_00_base);
        uint t_idx = cb_1c0.Load(bc_off(cb1c0_base, 0x2ccu));
        float3 tint = asfloat(srv_00.Load3(bc_off(srv_00_base, t_idx * 12u)));
        col = mad(s10_tint, tint - col, col);
    }
    v25_28.xyz = asuint(col);

    // 0x14ac..0x1760: Projected footprint & mip index selection.
    float3 q0 = float3(mad(-0.5f, v49, ctr_x), mad(-0.5f, v48, ctr_y), mad(-0.5f, v50, ctr_z));
    float3 q1 = float3(mad(0.5f, v49, ctr_x), mad(0.5f, v48, ctr_y), mad(0.5f, v50, ctr_z));
    float3 q2 = float3(mad(-0.5f, v51, ctr_x), mad(-0.5f, v53, ctr_y), mad(-0.5f, v52, ctr_z));
    float3 q3 = float3(mad(0.5f, v51, ctr_x), mad(0.5f, v53, ctr_y), mad(0.5f, v52, ctr_z));
    float3 wq0 = mad(m0.xyz, q0.x, mad(m1.xyz, q0.y, mad(m2.xyz, q0.z, m3.xyz)));
    float3 wq1 = mad(m0.xyz, q1.x, mad(m1.xyz, q1.y, mad(m2.xyz, q1.z, m3.xyz)));
    float3 wq2 = mad(m0.xyz, q2.x, mad(m1.xyz, q2.y, mad(m2.xyz, q2.z, m3.xyz)));
    float3 wq3 = mad(m0.xyz, q3.x, mad(m1.xyz, q3.y, mad(m2.xyz, q3.z, m3.xyz)));
    float4 cq0 = mad(p0, wq0.x, mad(p1, wq0.y, mad(p2, wq0.z, p3)));
    float4 cq1 = mad(p0, wq1.x, mad(p1, wq1.y, mad(p2, wq1.z, p3)));
    float4 cq2 = mad(p0, wq2.x, mad(p1, wq2.y, mad(p2, wq2.z, p3)));
    float4 cq3 = mad(p0, wq3.x, mad(p1, wq3.y, mad(p2, wq3.z, p3)));
    float iq0 = 1.0f / cq0.w;
    float iq1 = 1.0f / cq1.w;
    float iq2 = 1.0f / cq2.w;
    float iq3 = 1.0f / cq3.w;
    float2 d01 = (float2(mul_legacy(cq1.x, iq1), mul_legacy(cq1.y, iq1)) - float2(mul_legacy(cq0.x, iq0), mul_legacy(cq0.y, iq0))) * (0.5f * s54_55_sz);
    float2 d23 = (float2(mul_legacy(cq3.x, iq3), mul_legacy(cq3.y, iq3)) - float2(mul_legacy(cq2.x, iq2), mul_legacy(cq2.y, iq2))) * (0.5f * s54_55_sz);
    float fp_max = mul_legacy(asfloat(cb_180.Load(bc_off(cb180_base, 0x178u))), sqrt(max(
        mad(d23.y, d23.y, mul_legacy(d23.x, d23.x)),
        mad(d01.y, d01.y, mul_legacy(d01.x, d01.x)))));
    float s9_cap = asfloat(cb_180.Load(bc_off(cb180_base, 0x17cu)));
    if (is_finite_f32(s9_cap))
    {
        float len_u = mad(v50, v50, mad(v49, v49, mul_legacy(v48, v48)));
        float len_v = mad(v52, v52, mad(v51, v51, mul_legacy(v53, v53)));
        fp_max = min(fp_max, mul_legacy(s9_cap, sqrt(max(len_u, len_v))));
    }

    uint s8_mip_cap = cb_180.Load(bc_off(cb180_base, 0x16cu));
    float fp_log = round(log2(fp_max));
    uint v41_mip = min(s8_mip_cap, (fp_log > 0.0f) ? uint(fp_log) : 0u);

    // 0x1764..0x17dc: Facing flags.
    uint v48_b = v23 >> 31u;
    uint v49_b = v41_flag >> 30u;
    if ((s52 & 16u) != 0u)
    {
        float cz = mad(v7, v36_d, -mul_legacy(v8, v38_d));
        uint f_pos = b_sign ? 1u : 0u;
        uint f_neg = b_sign ? 0u : 1u;
        v48_b = ((0.0f > cz) ? f_neg : f_pos) & 1u;
    }
    if ((s52 & 32u) != 0u)
    {
        float cz = mad(v8, v37_d, -mul_legacy(v9, v36_d));
        uint f_pos = b_bit30 ? 1u : 0u;
        uint f_neg = b_bit30 ? 0u : 1u;
        v49_b = ((0.0f > cz) ? f_neg : f_pos) & 1u;
    }

    // 0x17e0..0x1a20: Bin index & wave-agnostic atomic allocations (0 barriers, 0 LDS).
    const uint v36_m = (v41_mip < 7u) ? clamp(v41_mip, 1u, 6u) : v41_mip;
    uint v37_slot = 0u;
    if (s74_75.y != 0u)
    {
        const uint s16_bin = cb_1c0.Load(bc_off(cb1c0_base, 0x2bcu));
        const uint wave_cnt = WaveActiveCountBits(true);
        if (WaveIsFirstLane())
        {
            uint uav100_base;
            RWByteAddressBuffer uav_100 = bc_open_raw_uav(t1, 0x100u, uav100_base);
#ifdef LARP_COMMITTED_GUARD
            uint _p100;
            intel_table_atomic_add(bc_view_slot(t1, 0x100u), bc_off(uav100_base, s16_bin << 2u), wave_cnt, _p100);
#else
            uav_100.InterlockedAdd(bc_off(uav100_base, s16_bin << 2u), wave_cnt);
#endif
        }

        if (v47 != 0u)
        {
            // v36_m is a clamped mip index (< 2^31); WaveActiveMax(int) matches
            // Console v_max_u32 + buffer_atomic_smax associatively across Wave32 & Wave64.
            const int wave_max = WaveActiveMax(int(v36_m));
            if (WaveIsFirstLane())
            {
                uint uav160_base;
                RWByteAddressBuffer uav_160 = bc_open_raw_uav(t1, 0x160u, uav160_base);
#ifdef LARP_COMMITTED_GUARD
                uint _p160;
                intel_table_atomic_max(bc_view_slot(t1, 0x160u), bc_off(uav160_base, s16_bin << 3u), uint(wave_max), _p160);
#else
                uav_160.InterlockedMax(bc_off(uav160_base, s16_bin << 3u), wave_max);
#endif
            }

            uint uav140_base;
            RWByteAddressBuffer uav_140 = bc_open_raw_uav(t1, 0x140u, uav140_base);
            // Bounded SM 6.0 ballot waterfall (<= 64 iters on Wave64, <= 32 on Wave32).
            // Avoids `while (!done)` + `WaveReadLaneFirst`, which DXC 1.9 lowers to a bare
            // self-loop with hoisted wave ops that hangs AMD RDNA2 Wave64 (0x887A0006).
            const uint lane = WaveGetLaneIndex();
            const uint lo_mask = (lane < 32u) ? ((1u << (lane & 31u)) - 1u) : 0xffffffffu;
            const uint hi_mask = (lane >= 32u) ? ((1u << (lane & 31u)) - 1u) : 0u;
            bool done = false;
            [loop]
            for (uint iter = 0u; iter < 64u; ++iter)
            {
                const uint2 active_mask = WaveActiveBallot(!done).xy;
                uint lead_lane;
                if (active_mask.x != 0u)
                {
                    lead_lane = firstbitlow(active_mask.x);
                }
                else if (active_mask.y != 0u)
                {
                    lead_lane = 32u + firstbitlow(active_mask.y);
                }
                else
                {
                    break;
                }
                const uint lead_key = WaveReadLaneAt(v36_m, lead_lane);
                const bool match = !done && (v36_m == lead_key);
                const uint2 m_bits = WaveActiveBallot(match).xy;
                const uint group_cnt = countbits(m_bits.x) + countbits(m_bits.y);
                uint old_cnt = 0u;
                if (lane == lead_lane)
                {
#ifdef LARP_COMMITTED_GUARD
                    intel_table_atomic_add(bc_view_slot(t1, 0x140u), bc_off(uav140_base, lead_key << 2u), group_cnt, old_cnt);
#else
                    uav_140.InterlockedAdd(bc_off(uav140_base, lead_key << 2u), group_cnt, old_cnt);
#endif
                }
                const uint base_cnt = WaveReadLaneAt(old_cnt, lead_lane);
                if (match)
                {
                    const uint lane_off = countbits(m_bits.x & lo_mask) + countbits(m_bits.y & hi_mask);
                    v37_slot = base_cnt + lane_off;
                    done = true;
                }
            }
        }
    }

    const uint out_v36 = ((v48_b != 0u) ? 0x80000000u : 0u)
        | ((v49_b != 0u) ? 0x40000000u : 0u)
        | (v47 << 29u)
        | (v36_m << 24u)
        | v37_slot;

    // 0x1a28..0x1fbc: Optional 2x2x2 cascade occupancy marking (table 0 +0x1dc0).
    if ((s74_75.y - 3u) <= 1u && flag_no_40000 && (cb_180.Load(bc_off(cb180_base, 0xfcu)) & 8u) == 0u)
    {
        uint srv_t0_600_base;
        ByteAddressBuffer srv_t0_600 = bc_open_raw_srv(t0, 0x600u, srv_t0_600_base);
        const uint4 s12_15 = cb_1a0.Load4(bc_off(cb1a0_base, 0xd0u));
        const float k_3d = asfloat(0x3d000000u); // 1/32
        float tx = trunc(mul_legacy(k_3d, ctr_x));
        float ty = trunc(mul_legacy(k_3d, ctr_y));
        float ox = float((int(s12_15.w) << 16) >> 16);
        float oy = float(int(s12_15.w) >> 16);
        float rx = mad(asfloat(0x42000000u), tx - ox, mad(asfloat(0xc2000000u), tx, ctr_x - asfloat(s12_15.x)));
        float ry = mad(asfloat(0x42000000u), ty - oy, mad(asfloat(0xc2000000u), ty, ctr_y - asfloat(s12_15.y)));
        float rz = ctr_z - asfloat(s12_15.z);
        float sc_norm = asfloat(srv_t0_600.Load(bc_off(srv_t0_600_base, 0x3e8u)));
        float inv_r = rsqrt(mad(rz, rz, mad(ry, ry, mul_legacy(rx, rx))));
        rx = mad(-mul_legacy(sc_norm, rx), inv_r, rx);
        ry = mad(-mul_legacy(sc_norm, ry), inv_r, ry);
        rz = mad(-mul_legacy(sc_norm, rz), inv_r, rz);

        const uint casc_cnt = srv_t0_600.Load(bc_off(srv_t0_600_base, 0x72cu));
        bool in_casc = false;
        uint casc_i = 0u;
        float cx = 0.0f;
        float cy = 0.0f;
        float cz = 0.0f;
        [loop]
        for (uint ci = 0u; ci < casc_cnt; ++ci)
        {
            const uint r_off = 0x4b0u + (ci << 4u);
            float4 c_vec = asfloat(srv_t0_600.Load4(bc_off(srv_t0_600_base, r_off)));
            float c_sz = asfloat(srv_t0_600.Load(bc_off(srv_t0_600_base, 0x50cu + (ci << 4u))));
            cx = mad(c_vec.w, rx, c_vec.x);
            cy = mad(c_vec.w, ry, c_vec.y);
            cz = mad(c_sz, rz, c_vec.z);
            casc_i = ci;
            if (abs(cx) <= 1.0f && abs(cy) <= 1.0f && abs(cz) <= 1.0f)
            {
                in_casc = true;
                break;
            }
        }

        if (in_casc)
        {
            const uint2 dims = srv_t0_600.Load2(bc_off(srv_t0_600_base, 0x408u));
            const uint dim_x = dims.x;
            const uint dim_y = dims.y;
            const float fdx = float(dim_x);
            const float fdy = float(dim_y);
            const float ux = mad(cx, 0.5f, 0.5f);
            const float uy = mad(cy, 0.5f, 0.5f);
            const float uz = mad(cz, 0.5f, 0.5f);

            const int ix0 = int(mad(fdx, uy, -0.5f));
            const int iy0 = int(mad(fdy, uz, -0.5f));
            const int iz0 = int(mad(fdx, ux, -0.5f));
            const int ix1 = ix0 + 1;
            const int iy1 = iy0 + 1;
            const int iz1 = iz0 + 1;

            const float fx0 = mad(-fdx, uy, 0.5f) + float(ix0);
            const float fx1 = mad(-fdx, uy, 0.5f) + float(ix1);
            const float fy0 = mad(-fdy, uz, 0.5f) + float(iy0);
            const float fy1 = mad(-fdy, uz, 0.5f) + float(iy1);
            const float fz_base = mad(-fdx, ux, 0.5f);

            RWBuffer<float4> uav_vol = ResourceDescriptorHeap[bc_view_slot(t0, 0x1dc0u)];
            const uint base_z = casc_i * dim_x * dim_x * dim_y;
            const float4 mark_val = asfloat(uint4(1u, 1u, 1u, 1u));

            [unroll]
            for (uint dz = 0u; dz < 2u; ++dz)
            {
                const int iz = iz0 + int(dz);
                const uint uz_i = uint(iz);
                const float fz = fz_base + float(iz);
                const uint z_off = uz_i * dim_y * dim_x;

                const int c_x[4] = { ix0, ix0, ix1, ix1 };
                const int c_y[4] = { iy0, iy1, iy0, iy1 };
                const float f_x[4] = { fx0, fx0, fx1, fx1 };
                const float f_y[4] = { fy0, fy1, fy0, fy1 };

                [unroll]
                for (uint k = 0u; k < 4u; ++k)
                {
                    const uint vx = uint(c_x[k]);
                    const uint vy = uint(c_y[k]);
                    if (vx < dim_x && vy < dim_y && uz_i < dim_x && int(vy | uz_i | vx) >= 0)
                    {
                        float dx = f_x[k];
                        float dy = f_y[k];
                        float inv_l = rsqrt(mad(dy, dy, mad(fz, fz, mul_legacy(dx, dx))));
                        float dot_v = saturate(mad(mul_legacy(inv_l, dy), n35, mad(mul_legacy(inv_l, fz), n33, mul_legacy(mul_legacy(inv_l, dx), n34))));
                        if (dot_v > 0.0f)
                        {
                            uav_vol[base_z + vy + vx * dim_y + z_off] = mark_val;
                        }
                    }
                }
            }
        }
    }

    // 0x1fc0..0x2074: Write back updated particle record (original v29 at +28, 0 at +56/+60/+68/+96).
    uav_120.Store(bc_off(uav120_base, p_off + 28u), v29_orig);
    uav_120.Store3(bc_off(uav120_base, p_off + 32u), v30_32);
    uav_120.Store4(bc_off(uav120_base, p_off), v25_28);
    uav_120.Store3(bc_off(uav120_base, p_off + 16u), asuint(v19_21));
    uav_120.Store(bc_off(uav120_base, p_off + 44u), v22);
    uav_120.Store(bc_off(uav120_base, p_off + 48u), v23);
    uav_120.Store(bc_off(uav120_base, p_off + 52u), asuint(v24));
    uav_120.Store(bc_off(uav120_base, p_off + 56u), 0u);
    uav_120.Store(bc_off(uav120_base, p_off + 60u), 0u);
    uav_120.Store(bc_off(uav120_base, p_off + 64u), out_v55);
    uav_120.Store(bc_off(uav120_base, p_off + 68u), 0u);
    uav_120.Store2(bc_off(uav120_base, p_off + 72u), uint2(out_v44, out_v45));
    uav_120.Store(bc_off(uav120_base, p_off + 80u), out_v15);
    uav_120.Store(bc_off(uav120_base, p_off + 84u), out_v36);
    uav_120.Store(bc_off(uav120_base, p_off + 88u), out_v16);
    uav_120.Store(bc_off(uav120_base, p_off + 92u), out_v54);
    uav_120.Store(bc_off(uav120_base, p_off + 96u), 0u);
    uav_120.Store3(bc_off(uav120_base, p_off + 100u), v4_6_u);
    uav_120.Store4(bc_off(uav120_base, p_off + 112u), v7_10_u);
    uav_120.Store4(bc_off(uav120_base, p_off + 128u), uint4(asuint(out_v39), asuint(out_v40), asuint(v17), asuint(v18)));
    uav_120.Store(bc_off(uav120_base, p_off + 144u), v3_orig);
    uav_120.Store4(bc_off(uav120_base, p_off + 148u), v11_14);
}
