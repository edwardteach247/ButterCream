// f8f50ab85e7b10bb, compute: CS_DrawBatch (64x1x1, 68 B LDS, 2 barriers).
//
// Native SM 6.6 wave-agnostic replacement eliminating all 18 stripped `s_cbranch_execz` skips
// (`stripped_gone.rs:29`), `idle_lds_reads.rs:61`, and the 7 Wave32 host exchange barriers:
// - Restores the threadgroup-uniform range early-out (`(group_x << 6) >= count`),
//   the empty-group emit early-out (`total == 0`), and every per-lane/uniform skip
//   (0x0164, 0x0290, 0x1b54, 0x1e88..0x2780, 0x3934, 0x3958, 0x3e28, 0x3e68, 0x3f10,
//   plus all curve NaN/layer/mask/zero-row skips and optional color/palette/life gates).
// - Uses 68 B `groupshared` (`g_wave_cnt[16]` + `g_base`) with exactly 2 unconditional
//   `GroupMemoryBarrierWithGroupSync()` right after the `v2 & 8` emit test:
//   - Works identically across every SM 6.6 wave size 4..128 (Intel Wave8/16,
//     NVIDIA Maxwell/Pascal/Ampere/Blackwell Wave32, AMD RDNA Wave32/Wave64).
//   - Zero `[WaveSize(64)]`, zero `WaveReadLaneAt`, zero `WaveReadLaneFirst` under partial EXEC.
//   - Preserves deterministic ascending-lane emit slot order (matching console `ds_add_rtn_u32`).
//   - Emits `uav_160` global atomic once per non-empty group right after Barrier 1 (hiding latency
//     and keeping only `v25` + `dst_idx` live across the barriers).
// - Matches `t252`/`t253` + `BYTES_IN_HEAP_SAFE_REPLACEMENTS` ABI (`bc_table_abi.hlsli`),
//   and wraps `uav_160` `InterlockedAdd` with `intel_table_atomics.hlsli` (`#ifdef LARP_COMMITTED_GUARD`).
// - Binds canonical static sampler `s3, space2` (`global_samplers_mask = 0x8`,
//   `CANONICAL_SAMPLERS[3]`: linear min/mag, point mip, clamp UVW) for all `image_sample_lz` ops.

#include "bc_table_abi.hlsli"
#include "intel_table_atomics.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3]; // ud[1].x = t0 (t252), ud[1].y = t1 (t252), ud[1].z = s6 constant, ud[2].x = Other(260)
};

SamplerState s3 : register(s3, space2);

groupshared uint g_wave_cnt[16];
groupshared uint g_base;

precise float mul_legacy(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

uint mad_u24(uint a, uint b, uint c)
{
    return (a & 0x00ffffffu) * (b & 0x00ffffffu) + c;
}

uint prng_u24(uint stream_id, uint base_v35)
{
    const uint k = 0x00c083c5u;
    const uint seed = 0x3c6ef35fu + k * stream_id;
    uint x = mad_u24(k, seed, base_v35);
    uint y = mad_u24(k, x, seed);
    x ^= (x >> 12u);
    y ^= (y >> 12u);
    uint z = mad_u24(k, y, x);
    return (z & 0x00ffffffu) ^ (z >> 12u);
}

uint2 prng_u24x2(uint stream_id, uint base_v35)
{
    const uint k = 0x00c083c5u;
    const uint seed = 0x3c6ef35fu + k * stream_id;
    uint x = mad_u24(k, seed, base_v35);
    uint y = mad_u24(k, x, seed);
    x ^= (x >> 12u);
    y ^= (y >> 12u);
    uint z = mad_u24(k, y, x);
    uint w = mad_u24(k, z, y);
    return uint2(
        (z & 0x00ffffffu) ^ (z >> 12u),
        (w & 0x00ffffffu) ^ (w >> 12u));
}

float prng_f32(uint stream_id, uint base_v35)
{
    return mul_legacy(asfloat(0x33800000u), float(prng_u24(stream_id, base_v35)));
}

float2 eval_base_f2(Texture2D<float4> tex_100, uint prop, float t)
{
    float4 c = tex_100.Load(int3(int(prop & 15u), int(prop >> 4u), 0));
    if (isnan(c.x))
    {
        float v_off = isnan(c.z) ? 0.0f : mul_legacy(asfloat(0x3a83126fu), c.z);
        return tex_100.SampleLevel(s3, float2(t, v_off + c.w), 0.0f).xy;
    }
    return c.xy;
}

float4 eval_base_f4(Texture2D<float4> tex_100, uint prop, float t)
{
    float4 c = tex_100.Load(int3(int(prop & 15u), int(prop >> 4u), 0));
    if (isnan(c.x))
    {
        float v_off = isnan(c.z) ? 0.0f : mul_legacy(asfloat(0x3a83126fu), c.z);
        return tex_100.SampleLevel(s3, float2(t, v_off + c.w), 0.0f);
    }
    return c;
}

void apply_layer_f2(
    ByteAddressBuffer srv_0c0,
    uint srv0c0_base,
    uint cb_base,
    Texture2D<float4> tex_0e0,
    uint layer,
    uint prop,
    uint3 w_particle,
    float t,
    float2 base_v,
    inout float2 acc_add,
    inout float2 acc_mul)
{
    const uint row_mask_base = cb_base + 0x4d8u;
    const uint bit = 1u << (prop & 31u);
    const uint l_shr2 = layer >> 2u;
    const uint l_and3 = layer & 3u;
    const uint off16 = (l_shr2 << 4u) | (l_and3 << 2u);

    const uint m_en = srv_0c0.Load(bc_off(srv0c0_base, row_mask_base + 16u + off16));
    if ((m_en & bit) == 0u)
    {
        return;
    }

    const float4 tx = tex_0e0.Load(int3(int(l_shr2 + ((prop << 2u) & 12u)), int(prop >> 2u), 0));
    float row_v = tx.x;
    if (l_and3 == 1u) row_v = tx.y;
    if (l_and3 == 2u) row_v = tx.z;
    if (l_and3 == 3u) row_v = tx.w;
    if (row_v == 0.0f)
    {
        return;
    }

    const uint m_def = srv_0c0.Load(bc_off(srv0c0_base, row_mask_base + 64u + off16));
    const uint m_mul = srv_0c0.Load(bc_off(srv0c0_base, row_mask_base + 112u + off16));
    const uint3 w_src = ((m_def & bit) != 0u)
        ? w_particle
        : srv_0c0.Load3(bc_off(srv0c0_base, row_mask_base));

    const uint idx = layer + 1u;
    const uint word_idx = idx >> 2u;
    uint w_word = w_src.x;
    if (word_idx == 1u) w_word = w_src.y;
    if (word_idx == 2u) w_word = w_src.z;
    const float w = saturate(mul_legacy(asfloat(0x3b808081u), float((w_word >> ((idx << 3u) & 24u)) & 0xffu)));
    const bool is_mul = ((m_mul & bit) != 0u);
    const float w_mul = is_mul ? w : 0.0f;
    const float w_add = is_mul ? 0.0f : w;

    const float2 s_val = tex_0e0.SampleLevel(s3, float2(t, row_v), 0.0f).xy;
    acc_add.x = mad(s_val.x - base_v.x, w_add, acc_add.x);
    acc_add.y = mad(s_val.y - base_v.y, w_add, acc_add.y);
    acc_mul.x = mul_legacy(mad(s_val.x - 1.0f, w_mul, 1.0f), acc_mul.x);
    acc_mul.y = mul_legacy(mad(s_val.y - 1.0f, w_mul, 1.0f), acc_mul.y);
}

void apply_layer_f4(
    ByteAddressBuffer srv_0c0,
    uint srv0c0_base,
    uint cb_base,
    Texture2D<float4> tex_0e0,
    uint layer,
    uint prop,
    uint3 w_particle,
    float t,
    float4 base_v,
    inout float4 acc_add,
    inout float4 acc_mul)
{
    const uint row_mask_base = cb_base + 0x4d8u;
    const uint bit = 1u << (prop & 31u);
    const uint l_shr2 = layer >> 2u;
    const uint l_and3 = layer & 3u;
    const uint off16 = (l_shr2 << 4u) | (l_and3 << 2u);

    const uint m_en = srv_0c0.Load(bc_off(srv0c0_base, row_mask_base + 16u + off16));
    if ((m_en & bit) == 0u)
    {
        return;
    }

    const float4 tx = tex_0e0.Load(int3(int(l_shr2 + ((prop << 2u) & 12u)), int(prop >> 2u), 0));
    float row_v = tx.x;
    if (l_and3 == 1u) row_v = tx.y;
    if (l_and3 == 2u) row_v = tx.z;
    if (l_and3 == 3u) row_v = tx.w;
    if (row_v == 0.0f)
    {
        return;
    }

    const uint m_def = srv_0c0.Load(bc_off(srv0c0_base, row_mask_base + 64u + off16));
    const uint m_mul = srv_0c0.Load(bc_off(srv0c0_base, row_mask_base + 112u + off16));
    const uint3 w_src = ((m_def & bit) != 0u)
        ? w_particle
        : srv_0c0.Load3(bc_off(srv0c0_base, row_mask_base));

    const uint idx = layer + 1u;
    const uint word_idx = idx >> 2u;
    uint w_word = w_src.x;
    if (word_idx == 1u) w_word = w_src.y;
    if (word_idx == 2u) w_word = w_src.z;
    const float w = saturate(mul_legacy(asfloat(0x3b808081u), float((w_word >> ((idx << 3u) & 24u)) & 0xffu)));
    const bool is_mul = ((m_mul & bit) != 0u);
    const float w_mul = is_mul ? w : 0.0f;
    const float w_add = is_mul ? 0.0f : w;

    const float4 s_val = tex_0e0.SampleLevel(s3, float2(t, row_v), 0.0f);
    acc_add.x = mad(s_val.x - base_v.x, w_add, acc_add.x);
    acc_add.y = mad(s_val.y - base_v.y, w_add, acc_add.y);
    acc_add.z = mad(s_val.z - base_v.z, w_add, acc_add.z);
    acc_add.w = mad(s_val.w - base_v.w, w_add, acc_add.w);
    acc_mul.x = mul_legacy(mad(s_val.x - 1.0f, w_mul, 1.0f), acc_mul.x);
    acc_mul.y = mul_legacy(mad(s_val.y - 1.0f, w_mul, 1.0f), acc_mul.y);
    acc_mul.z = mul_legacy(mad(s_val.z - 1.0f, w_mul, 1.0f), acc_mul.z);
    acc_mul.w = mul_legacy(mad(s_val.w - 1.0f, w_mul, 1.0f), acc_mul.w);
}

void eval_kf_curve_f2(
    ByteAddressBuffer srv_0c0,
    uint srv0c0_base,
    uint cb_base,
    uint num_layers,
    uint override_layer,
    Texture2D<float4> tex_0e0,
    Texture2D<float4> tex_100,
    uint prop,
    uint3 w_particle,
    float t,
    out float2 out_add,
    out float2 out_mul)
{
    const float2 base_v = eval_base_f2(tex_100, prop, t);
    float2 acc_add = base_v;
    float2 acc_mul = float2(1.0f, 1.0f);
    if (num_layers != 0u)
    {
        for (uint layer = 0u; layer < num_layers; ++layer)
        {
            if (layer != override_layer)
            {
                apply_layer_f2(
                    srv_0c0, srv0c0_base, cb_base, tex_0e0,
                    layer, prop, w_particle, t, base_v, acc_add, acc_mul);
            }
        }
        if (override_layer < num_layers)
        {
            apply_layer_f2(
                srv_0c0, srv0c0_base, cb_base, tex_0e0,
                override_layer, prop, w_particle, t, base_v, acc_add, acc_mul);
        }
    }
    out_add = acc_add;
    out_mul = acc_mul;
}

void eval_kf_curve_f4(
    ByteAddressBuffer srv_0c0,
    uint srv0c0_base,
    uint cb_base,
    uint num_layers,
    uint override_layer,
    Texture2D<float4> tex_0e0,
    Texture2D<float4> tex_100,
    uint prop,
    uint3 w_particle,
    float t,
    out float4 out_add,
    out float4 out_mul)
{
    const float4 base_v = eval_base_f4(tex_100, prop, t);
    float4 acc_add = base_v;
    float4 acc_mul = float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (num_layers != 0u)
    {
        for (uint layer = 0u; layer < num_layers; ++layer)
        {
            if (layer != override_layer)
            {
                apply_layer_f4(
                    srv_0c0, srv0c0_base, cb_base, tex_0e0,
                    layer, prop, w_particle, t, base_v, acc_add, acc_mul);
            }
        }
        if (override_layer < num_layers)
        {
            apply_layer_f4(
                srv_0c0, srv0c0_base, cb_base, tex_0e0,
                override_layer, prop, w_particle, t, base_v, acc_add, acc_mul);
        }
    }
    out_add = acc_add;
    out_mul = acc_mul;
}

uint select_prop5(uint idx, uint p0, uint p1, uint p2, uint p3, uint p4)
{
    uint p = (idx == 1u) ? p1 : p0;
    p = (idx == 2u) ? p2 : p;
    p = (idx == 3u) ? p3 : p;
    p = (idx == 4u) ? p4 : p;
    return p;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    const uint group_x = gid.x + ud[2].x;
    const uint t0 = WaveReadLaneFirst(ud[1].x);
    const uint t1 = WaveReadLaneFirst(ud[1].y);
    const uint s6 = WaveReadLaneFirst(ud[1].z);

    // 0x002c..0x0074: Uniform dispatch range check.
    Buffer<float4> buf_060 = ResourceDescriptorHeap[bc_view_slot(t1, 0x060u)];
    const uint count = asuint(buf_060.Load(int(min(s6, 134217727u))).x);
    if ((group_x << 6u) >= count)
    {
        return; // Threadgroup-uniform early exit: zero barriers, zero LDS, zero atomics.
    }

    uint srv0a0_base;
    ByteAddressBuffer srv_0a0 = bc_open_raw_srv(t1, 0x0a0u, srv0a0_base);
    uint srv020_base;
    ByteAddressBuffer srv_020 = bc_open_raw_srv(t1, 0x020u, srv020_base);
#ifdef LARP_COMMITTED_GUARD
    const uint uav160_slot = bc_view_slot(t1, 0x160u);
    const uint uav160_base = WaveReadLaneFirst(t_shifts.Load(min(uav160_slot, BC_SHIFT_MAX_SLOT) << 2u));
#else
    uint uav160_base;
    RWByteAddressBuffer uav_160 = bc_open_raw_uav(t1, 0x160u, uav160_base);
#endif

    // 0x0160..0x0290: Per-lane range and emit mask check (restores 0x0164 and 0x0290).
    const uint tid = (group_x << 6u) + gtid;
    const uint s2_base = srv_0a0.Load(bc_off(srv0a0_base, s6 * 12u + 8u));
    const uint v25 = s2_base + tid;
    bool emit = false;
    if (tid < count)
    {
        const uint v2_flag = srv_020.Load(bc_off(srv020_base, v25 * 96u + 76u));
        emit = ((v2_flag & 8u) == 0u);
    }

    // Wave-agnostic group compaction (handles SM 6.6 wave sizes 4..128) with exactly
    // 2 unconditional GroupMemoryBarrierWithGroupSync() and ascending-lane slot order.
    const uint lane_count = WaveGetLaneCount();
    const uint num_waves = max(1u, 64u / lane_count);
    const uint wave_idx = min(gtid / lane_count, 15u);
    const uint w_cnt = WaveActiveCountBits(emit);
    const uint w_off = WavePrefixCountBits(emit);
    if (WaveIsFirstLane())
    {
        g_wave_cnt[wave_idx] = w_cnt;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier 1 of 2

    uint total = 0u;
    uint prefix = 0u;
    for (uint w = 0u; w < num_waves; ++w)
    {
        const uint c = g_wave_cnt[w];
        if (w < wave_idx)
        {
            prefix += c;
        }
        total += c;
    }
    if (total == 0u)
    {
        return; // Threadgroup-uniform early exit: skips all loads, curves, and global atomic.
    }

    if (gtid == 0u)
    {
        uint base = 0u;
#ifdef LARP_COMMITTED_GUARD
        intel_table_atomic_add(uav160_slot, bc_off(uav160_base, s6 * 4u), total, base);
#else
        uav_160.InterlockedAdd(bc_off(uav160_base, s6 * 4u), total, base);
#endif
        g_base = base;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier 2 of 2

    // Open all remaining descriptors and uniform parameters before per-lane early return
    // so every WaveReadLaneFirst in bc_table_abi.hlsli runs in full-group uniform control flow.
    const uint dst_idx = g_base + prefix + w_off;
    const uint cb_base = s6 * 1420u;

    uint cb1a0_base;
    ByteAddressBuffer cb_1a0 = bc_open_cbv(t1, 0x1a0u, cb1a0_base);
    uint srv0c0_base;
    ByteAddressBuffer srv_0c0 = bc_open_raw_srv(t1, 0x0c0u, srv0c0_base);
    uint srv080_base;
    ByteAddressBuffer srv_080 = bc_open_raw_srv(t1, 0x080u, srv080_base);
    uint srv040_base;
    ByteAddressBuffer srv_040 = bc_open_raw_srv(t1, 0x040u, srv040_base);
    uint uav120_base;
    RWByteAddressBuffer uav_120 = bc_open_raw_uav(t1, 0x120u, uav120_base);
    Texture2D<float4> tex_0e0 = ResourceDescriptorHeap[bc_view_slot(t1, 0x0e0u)];
    Texture2D<float4> tex_100 = ResourceDescriptorHeap[bc_view_slot(t1, 0x100u)];

    const uint3 cb_24 = cb_1a0.Load4(bc_off(cb1a0_base, 0x20u)).yzw; // +0x24, +0x28, +0x2c
    const uint4 cb_30 = cb_1a0.Load4(bc_off(cb1a0_base, 0x30u));     // +0x30, +0x34, +0x38, +0x3c
    const uint num_layers = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x4e4u));
    const uint override_layer = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x578u));
    const uint s68 = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x258u));
    const float s_264 = asfloat(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x264u)));
    const float2 s_26c = asfloat(srv_0c0.Load2(bc_off(srv0c0_base, cb_base + 0x26cu)));
    const float4 s_28c = asfloat(srv_0c0.Load4(bc_off(srv0c0_base, cb_base + 0x28cu)));
    const uint s_2b8 = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x2b8u));
    const int n_pal = asint(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x29cu)));
    uint3 cb_40 = uint3(0u, 0u, 0u);
    if (n_pal > 1)
    {
        cb_40 = cb_1a0.Load4(bc_off(cb1a0_base, 0x40u)).xyz; // +0x40, +0x44, +0x48
    }
    uint2 cb_60 = uint2(0u, 0u);
    float s_288 = 0.0f;
    if ((s68 & 0x8000u) != 0u)
    {
        cb_60 = cb_1a0.Load2(bc_off(cb1a0_base, 0x60u)); // +0x60, +0x64
        s_288 = asfloat(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x288u)));
    }
    const float s14_blend = asfloat(srv_080.Load(bc_off(srv080_base, 0u)));
    uint srv5e0_base = 0u;
    ByteAddressBuffer srv_5e0;
    if (s14_blend > 0.0f)
    {
        srv_5e0 = bc_open_raw_srv(t0, 0x5e0u, srv5e0_base);
    }

    const uint s4_a0 = srv_0a0.Load(bc_off(srv0a0_base, s6 * 12u));
    const uint2 s4_5 = srv_040.Load2(bc_off(srv040_base, s6 * 8u));
    const bool spawn = (s4_5.x != 0u);
    uint srv000_base = 0u;
    ByteAddressBuffer srv_000;
    uint uav140_base = 0u;
    RWByteAddressBuffer uav_140;
    uint uav180_base = 0u;
    RWByteAddressBuffer uav_180;
    uint s3_31c = 0u;
    float2 s_308 = float2(0.0f, 0.0f);
    uint s7_sort = 0u;
    float3 cam_pos = float3(0.0f, 0.0f, 0.0f);
    if (spawn)
    {
        srv_000 = bc_open_raw_srv(t1, 0x000u, srv000_base);
        uav_140 = bc_open_raw_uav(t1, 0x140u, uav140_base);
        uav_180 = bc_open_raw_uav(t1, 0x180u, uav180_base);
        s3_31c = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x31cu));
        s_308 = asfloat(srv_0c0.Load2(bc_off(srv0c0_base, cb_base + 0x308u)));
        s7_sort = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x184u));
        cam_pos = asfloat(srv_0c0.Load4(bc_off(srv0c0_base, cb_base + 0x238u)).xyz);
    }

    if (!emit)
    {
        return;
    }

    // 0x01e8..0x0248: Load full 96-byte input particle record (t1 + 0x020).
    const uint p_src = v25 * 96u;
    const uint3 v15_17_u = srv_020.Load3(bc_off(srv020_base, p_src));
    const uint3 v12_14 = srv_020.Load3(bc_off(srv020_base, p_src + 12u));
    const float3 v22_24 = asfloat(srv_020.Load3(bc_off(srv020_base, p_src + 24u)));
    const float4 v18_21 = asfloat(srv_020.Load4(bc_off(srv020_base, p_src + 36u)));
    const uint v11 = srv_020.Load(bc_off(srv020_base, p_src + 52u));
    const uint v10 = srv_020.Load(bc_off(srv020_base, p_src + 56u));
    const uint v9_u = srv_020.Load(bc_off(srv020_base, p_src + 60u));
    const uint v8_u = srv_020.Load(bc_off(srv020_base, p_src + 64u));
    const uint v7_u = srv_020.Load(bc_off(srv020_base, p_src + 68u));
    const uint v1 = srv_020.Load(bc_off(srv020_base, p_src + 72u));
    uint3 v2_4 = srv_020.Load3(bc_off(srv020_base, p_src + 76u));
    uint v6 = srv_020.Load(bc_off(srv020_base, p_src + 88u));
    const uint v5 = srv_020.Load(bc_off(srv020_base, p_src + 92u));

    const float v15 = asfloat(v15_17_u.x);
    const float v16 = asfloat(v15_17_u.y);
    const float v17 = asfloat(v15_17_u.z);
    const float v7_f = asfloat(v7_u);
    const float v8_f = asfloat(v8_u);
    const float v9_f = asfloat(v9_u);
    const float v26_t = saturate(mul_legacy(v7_f, rcp(v8_f)));

    // 0x02bc..0x160c: Curves 0..3 (cb_1a0 + 0x24, +0x28, +0x2c, +0x30).
    float2 c0_add, c0_mul;
    eval_kf_curve_f2(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_24.x, v2_4, v26_t, c0_add, c0_mul);
    float2 c0 = float2(mul_legacy(c0_mul.x, c0_add.x), mul_legacy(c0_mul.y, c0_add.y));

    float2 c1_add, c1_mul;
    eval_kf_curve_f2(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_24.y, v2_4, v26_t, c1_add, c1_mul);
    float2 c1 = float2(mul_legacy(c1_mul.x, c1_add.x), mul_legacy(c1_mul.y, c1_add.y));

    float4 c2_add, c2_mul;
    eval_kf_curve_f4(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_24.z, v2_4, v26_t, c2_add, c2_mul);

    float4 c3_add, c3_mul;
    eval_kf_curve_f4(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_30.x, v2_4, v26_t, c3_add, c3_mul);

    // 0x1610..0x17b8: Size, quad extents (v31_34), and initial tint/color (v27_30).
    const float2 c1_diff = c1 - c0;
    const uint base_v35 = mad_u24(v10, 0x00c083c5u, 0x3c6ef35fu);
    const uint2 r10 = prng_u24x2(10u, base_v35);
    const float r10_x = mul_legacy(asfloat(0x33800000u), float(r10.x));
    const float r10_y = (((s68 >> 7u) & 1u) == 1u)
        ? r10_x
        : mul_legacy(asfloat(0x33800000u), float(r10.y));
    const float size_x = mul_legacy(mul_legacy(s_264, s_26c.x), mad(r10_x, c1_diff.x, c0.x));
    const float size_y = mul_legacy(mul_legacy(s_264, s_26c.y), mad(r10_y, c1_diff.y, c0.y));

    const float c2_x = mul_legacy(c2_add.x, c2_mul.x) * 0.5f;
    const float c2_y = mul_legacy(c2_mul.y, c2_add.y) * 0.5f;
    const float c2_z = mul_legacy(c2_add.z, c2_mul.z) * 0.5f;
    const float c2_w = mul_legacy(c2_mul.w, c2_add.w) * 0.5f;
    float4 v31_34 = float4(
        mul_legacy(c2_x, size_y),
        mul_legacy(c2_y, size_y),
        mul_legacy(c2_z, size_x),
        mul_legacy(c2_w, size_x));

    const float4 c3 = float4(
        mul_legacy(c3_mul.x, c3_add.x),
        mul_legacy(c3_mul.y, c3_add.y),
        mul_legacy(c3_mul.z, c3_add.z),
        mul_legacy(c3_mul.w, c3_add.w));
    float4 v27_30;
    if ((s68 & 4u) == 0u)
    {
        v31_34 = float4(
            mad(s_264, mul_legacy(c3.x, v18_21.w), v31_34.x),
            mad(s_264, mul_legacy(c3.y, v18_21.w), v31_34.y),
            mad(s_264, mul_legacy(c3.z, v18_21.w), v31_34.z),
            mad(s_264, mul_legacy(c3.w, v18_21.w), v31_34.w));
        v27_30 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    else
    {
        v27_30 = float4(
            mul_legacy(s_264, c3.x),
            mul_legacy(s_264, c3.y),
            mul_legacy(s_264, c3.z),
            mul_legacy(s_264, c3.w));
    }

    // 0x17c0..0x28c4: Curve 4 (single or multi-palette CDF blend).
    float4 c4;
    if (n_pal <= 1)
    {
        float4 c4_add, c4_mul;
        eval_kf_curve_f4(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_30.z, v2_4, v26_t, c4_add, c4_mul);
        c4 = float4(
            mul_legacy(c4_mul.x, c4_add.x),
            mul_legacy(c4_mul.y, c4_add.y),
            mul_legacy(c4_mul.z, c4_add.z),
            mul_legacy(c4_mul.w, c4_add.w));
    }
    else
    {
        float r_sel = prng_f32(3u, base_v35);
        uint idx0 = 0u;
        const float cdf0 = asfloat(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x2a0u)));
        if (r_sel > cdf0)
        {
            [loop]
            for (int k = 1; k < n_pal; ++k)
            {
                idx0 = uint(k - 1);
                if (asfloat(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 0x2a0u + uint(k) * 4u))) >= r_sel)
                {
                    break;
                }
                idx0 = uint(k);
            }
        }
        const uint idx1 = uint(min(n_pal - 1, int(idx0 + 1u)));
        float blend = r_sel;
        if (asint(s68) < 0)
        {
            const float c_lo = asfloat(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 672u + idx0 * 4u)));
            const float c_hi = asfloat(srv_0c0.Load(bc_off(srv0c0_base, cb_base + 672u + idx1 * 4u)));
            const float denom = max(asfloat(0x358637bdu), c_hi - c_lo);
            blend = round(saturate(mul_legacy(r_sel - c_lo, rcp(denom))));
        }

        const uint prop0 = select_prop5(idx0, cb_30.z, cb_30.w, cb_40.x, cb_40.y, cb_40.z);
        const uint prop1 = select_prop5(idx1, cb_30.z, cb_30.w, cb_40.x, cb_40.y, cb_40.z);
        float4 a0_add, a0_mul, a1_add, a1_mul;
        eval_kf_curve_f4(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, prop0, v2_4, v26_t, a0_add, a0_mul);
        eval_kf_curve_f4(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, prop1, v2_4, v26_t, a1_add, a1_mul);

        const float4 c4_0 = float4(
            mul_legacy(a0_mul.x, a0_add.x),
            mul_legacy(a0_mul.y, a0_add.y),
            mul_legacy(a0_mul.z, a0_add.z),
            mul_legacy(a0_mul.w, a0_add.w));
        c4 = float4(
            mad(mad(a1_mul.x, a1_add.x, -c4_0.x), blend, c4_0.x),
            mad(mad(a1_mul.y, a1_add.y, -c4_0.y), blend, c4_0.y),
            mad(mad(a1_mul.z, a1_add.z, -c4_0.z), blend, c4_0.z),
            mad(mad(a1_mul.w, a1_add.w, -c4_0.w), blend, c4_0.w));
    }

    // 0x28c8..0x29f4: Color tint and optional random palette color multiply.
    float col_r = mul_legacy(s_28c.x, c4.x);
    float col_g = mul_legacy(s_28c.y, c4.y);
    float col_b = mul_legacy(s_28c.z, c4.z);
    float col_a = mul_legacy(s_28c.w, c4.w);
    if (s_2b8 != 0u)
    {
        const uint m = 0x915f77f5u;
        const uint h = v10 * m + 0x713ccd73u;
        uint t1_h = h * m + 0x0fb4e944u;
        t1_h ^= (t1_h >> 16u);
        uint h2 = (h ^ (h >> 16u)) + (t1_h * m);
        h2 ^= (h2 >> 16u);
        const uint p_idx = h2 % s_2b8;
        const uint pal = srv_0c0.Load(bc_off(srv0c0_base, cb_base + 700u + p_idx * 4u));
        const float inv255 = asfloat(0x3b808081u);
        col_r = mul_legacy(mul_legacy(inv255, col_r), float(pal & 0xffu));
        col_g = mul_legacy(mul_legacy(inv255, col_g), float((pal >> 8u) & 0xffu));
        col_b = mul_legacy(mul_legacy(inv255, col_b), float((pal >> 16u) & 0xffu));
        col_a = mul_legacy(mul_legacy(inv255, col_a), float((pal >> 24u) & 0xffu));
    }

    // 0x29f8..0x2ef0: Curve 5 (cb_1a0 + 0x34).
    float2 c5_add, c5_mul;
    eval_kf_curve_f2(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_30.y, v2_4, v26_t, c5_add, c5_mul);
    const float c5_x = max(0.0f, mul_legacy(c5_mul.x, c5_add.x));
    const float c5_y = max(0.0f, mul_legacy(c5_mul.y, c5_add.y));
    const float v40_scale = mad(mul_legacy(asfloat(0x33800000u), c5_y - c5_x), float(prng_u24(4u, base_v35)), c5_x);

    // 0x2ef4..0x38e8: Optional Curves 6 & 7 alpha fade ratio (s68 bit 15).
    float v41_alpha = 1.0f;
    if ((s68 & 0x8000u) != 0u)
    {
        float2 c6_add, c6_mul;
        eval_kf_curve_f2(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_60.x, v2_4, v26_t, c6_add, c6_mul);
        const float c6_x = mul_legacy(c6_mul.x, c6_add.x);
        const float c6_y = mul_legacy(c6_mul.y, c6_add.y);

        float2 c7_add, c7_mul;
        eval_kf_curve_f2(srv_0c0, srv0c0_base, cb_base, num_layers, override_layer, tex_0e0, tex_100, cb_60.y, v2_4, v26_t, c7_add, c7_mul);
        const float c7_x = mul_legacy(c7_mul.x, c7_add.x);
        const float c7_span = mul_legacy(asfloat(0x33800000u), mad(c7_mul.y, c7_add.y, -c7_x));
        const float c6_span = mul_legacy(asfloat(0x33800000u), c6_y - c6_x);

        const float r44 = float(prng_u24(44u, base_v35));
        const float r45 = float(prng_u24(45u, base_v35));
        const float num = mad(c6_span, r44, (s_288 - v17) + c6_x);
        const float den = mad(c7_span, r45, c7_x);
        v41_alpha = saturate(mul_legacy(abs(num), rcp(den)));
    }

    // 0x38f0..0x39ec: Linearized RGB, final alpha, and optional override color blend.
    float out_a = mul_legacy(v41_alpha, col_a);
    float out_r = mul_legacy(col_r, col_r);
    float out_g = mul_legacy(col_g, col_g);
    float out_b = mul_legacy(col_b, col_b);
    if (s14_blend > 0.0f)
    {
        const float inv255 = asfloat(0x3b808081u);
        float ov_r = out_r;
        float ov_g = out_g;
        float ov_b = out_b;
        if (v6 < 0x01000000u)
        {
            const uint ov_idx = v6 & 0xffffu;
            if (ov_idx != 0xffffu)
            {
                const uint col_u = srv_5e0.Load(bc_off(srv5e0_base, ov_idx * 4u));
                ov_r = mul_legacy(inv255, float(col_u & 0xffu));
                ov_g = mul_legacy(inv255, float((col_u >> 8u) & 0xffu));
                ov_b = mul_legacy(inv255, float((col_u >> 16u) & 0xffu));
                if (col_u < 0x01000000u)
                {
                    v6 = col_u;
                }
            }
        }
        else
        {
            ov_r = mul_legacy(inv255, float(v6 & 0xffu));
            ov_g = mul_legacy(inv255, float((v6 >> 8u) & 0xffu));
            ov_b = mul_legacy(inv255, float((v6 >> 16u) & 0xffu));
        }
        out_r = mad(s14_blend, ov_r - out_r, out_r);
        out_g = mad(s14_blend, ov_g - out_g, out_g);
        out_b = mad(s14_blend, ov_b - out_b, out_b);
    }

    // 0x3ea4..0x3f04: Write back updated particle record (uav_120, stride 96, bit 4 cleared).
    const uint p_dst = (s4_a0 + dst_idx) * 96u;
    v2_4.x &= 0xffffffefu;
    uav_120.Store3(bc_off(uav120_base, p_dst), v15_17_u);
    uav_120.Store3(bc_off(uav120_base, p_dst + 12u), v12_14);
    uav_120.Store3(bc_off(uav120_base, p_dst + 24u), asuint(v22_24));
    uav_120.Store4(bc_off(uav120_base, p_dst + 36u), asuint(v18_21));
    uav_120.Store(bc_off(uav120_base, p_dst + 52u), v11);
    uav_120.Store(bc_off(uav120_base, p_dst + 56u), v10);
    uav_120.Store(bc_off(uav120_base, p_dst + 60u), v9_u);
    uav_120.Store(bc_off(uav120_base, p_dst + 64u), v8_u);
    uav_120.Store(bc_off(uav120_base, p_dst + 68u), v7_u);
    uav_120.Store(bc_off(uav120_base, p_dst + 72u), v1);
    uav_120.Store3(bc_off(uav120_base, p_dst + 76u), v2_4);
    uav_120.Store(bc_off(uav120_base, p_dst + 88u), v6);
    uav_120.Store(bc_off(uav120_base, p_dst + 92u), v5);

    if (!spawn)
    {
        return; // 0x3f10: skip spawn record writes when s4_5.x == 0
    }

    // 0x3a18..0x3e04: Compute spawn sprite record (uav_140, stride 164) & sort entry (uav_180, stride 8).
    const uint3 v52_54 = srv_000.Load3(bc_off(srv000_base, v25 * 12u));
    const float z_bias = mad(asfloat(0x3c010204u), float((v11 >> 24u) & 0xffu), -1.0f);
    const float z_pos = z_bias + v17;
    const float z_prev = z_bias + asfloat(v52_54.z);

    const uint v49_pack = (f32tof16(v26_t) << 16u) | (f32tof16(v40_scale) & 0xffffu);
    const uint r48 = prng_u24(48u, base_v35);
    const uint v26_pack = (f32tof16(mul_legacy(float(r48), asfloat(0x33800000u))) << 16u) | (f32tof16(v9_f) & 0xffffu);

    const uint2 r30 = prng_u24x2(30u, base_v35);
    const float f_r30_0 = mul_legacy(asfloat(0x33800000u), float(r30.x));
    const float f_r30_1 = mul_legacy(asfloat(0x33800000u), float(r30.y));
    const uint flip_x = (s_308.x > f_r30_0) ? (1u << 31u) : 0u;
    const uint flip_y = (s_308.y > f_r30_1) ? (1u << 30u) : 0u;
    const uint v50_pack = ((v1 >> 2u) & 0x3fff0000u) | (v1 & 0xffffu) | flip_x | flip_y;

    const bool keep_v22 = (((s68 & 0x4000u) | (s3_31c & 0x300u)) == 0u);
    const float dir_x = keep_v22 ? v22_24.x : mul_legacy(v18_21.x, v18_21.w);
    const float dir_y = keep_v22 ? v22_24.y : mul_legacy(v18_21.y, v18_21.w);
    const float dir_z = keep_v22 ? v22_24.z : mul_legacy(v18_21.z, v18_21.w);
    const float len2 = mad(dir_z, dir_z, mad(dir_y, dir_y, mul_legacy(dir_x, dir_x)));
    const float len = sqrt(len2);
    const float inv_len = rsqrt(len2);
    const bool valid_dir = (len > asfloat(0x38d1b717u));
    const float4 v45_48 = float4(
        valid_dir ? mul_legacy(dir_x, inv_len) : 0.0f,
        valid_dir ? mul_legacy(dir_y, inv_len) : 0.0f,
        valid_dir ? mul_legacy(dir_z, inv_len) : 1.0f,
        len);

    float sort_key = 0.0f;
    if (s7_sort == 0u || s7_sort == 1u)
    {
        const float dx = cam_pos.x - v15;
        const float dy = cam_pos.y - v16;
        const float dz = cam_pos.z - z_pos;
        const float dist = sqrt(mad(dz, dz, mad(dx, dx, mul_legacy(dy, dy))));
        sort_key = (s7_sort == 1u) ? (-dist) : dist;
    }
    else if (s7_sort == 2u)
    {
        sort_key = v7_f;
    }
    else if (s7_sort == 3u)
    {
        sort_key = -v7_f;
    }
    else if (s7_sort == 4u)
    {
        sort_key = prng_f32(42u, base_v35);
    }

    const uint v5_idx = dst_idx + (s4_5.y & 0x000fffffu);
    const uint v3_pack = (v5_idx & 0x000fffffu) | (s4_5.y & 0xfff00000u);
    uav_180.Store2(bc_off(uav180_base, v5_idx * 8u), uint2(asuint(sort_key), v3_pack));

    const uint s_dst = v5_idx * 164u;
    uav_140.Store4(bc_off(uav140_base, s_dst), asuint(float4(out_r, out_g, out_b, out_a)));
    uav_140.Store3(bc_off(uav140_base, s_dst + 16u), asuint(float3(v15, v16, z_pos)));
    uav_140.Store(bc_off(uav140_base, s_dst + 28u), v26_pack);
    uav_140.Store3(bc_off(uav140_base, s_dst + 32u), uint3(v52_54.x, v52_54.y, asuint(z_prev)));
    uav_140.Store(bc_off(uav140_base, s_dst + 44u), v49_pack);
    uav_140.Store(bc_off(uav140_base, s_dst + 48u), v50_pack);
    uav_140.Store(bc_off(uav140_base, s_dst + 52u), 0xffffffffu);
    uav_140.Store4(bc_off(uav140_base, s_dst + 56u), uint4(0u, 0u, 0u, 0u));
    uav_140.Store2(bc_off(uav140_base, s_dst + 72u), uint2(0u, 0u));
    uav_140.Store4(bc_off(uav140_base, s_dst + 80u), uint4(0u, 0u, 0u, 0u));
    uav_140.Store(bc_off(uav140_base, s_dst + 96u), 0u);
    uav_140.Store3(bc_off(uav140_base, s_dst + 100u), v12_14);
    uav_140.Store4(bc_off(uav140_base, s_dst + 112u), asuint(v45_48));
    uav_140.Store4(bc_off(uav140_base, s_dst + 128u), asuint(v31_34));
    uav_140.Store(bc_off(uav140_base, s_dst + 144u), v8_u);
    uav_140.Store4(bc_off(uav140_base, s_dst + 148u), asuint(v27_30));
}
