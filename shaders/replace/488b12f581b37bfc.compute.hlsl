#include "bc_table_abi.hlsli"

// Optimized replacement for 488b12f581b37bfc.compute (0.12 ms/f):
// 1. Replaces 2x 100-element 64-bit integer magic divisions in the 10x10 LDS tile loads
//    with exact 32-bit reciprocal multiply ((i * 205u) >> 11u for i in 0..99).
// 2. Moves screen bounds check into the 10x10 depth tile load (storing -FLT_MAX for OOB),
//    turning all 9 taps of the 3x3 depth dilation completely branchless with zero sitofp/fcmp.
// 3. Hoists duplicated constant-buffer loads (c0, c1, threshold) and cur_lin = c0 / (c1 + 1 - max_d)
//    out of all 4 bilinear disocclusion branches (4x fewer CB loads and 4x fewer divisions).
// 4. Eliminates redundant 1.0 / (w00 + w10 + w01 + w11) division (weights sum identically to 1.0).
// 5. Wave-size agnostic (no [WaveSize(64)] + GroupMemoryBarrierWithGroupSync for Wave32 safety).

cbuffer UserData : register(b0, space0) {
    uint4 ud[2];
};

groupshared float gs_depth[100];
groupshared uint gs_flags[100];

static inline uint div10_u100(uint i) {
    // Exact floor(i / 10) for all i in [0, 99]: (9*205)>>11 = 0, (10*205)>>11 = 1, (99*205)>>11 = 9.
    return (i * 205u) >> 11u;
}

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    uint base = WaveReadLaneFirst(ud[1].y);

    uint cb0Base;
    ByteAddressBuffer cb0_buf = bc_open_raw_srv(base, 0u, cb0Base);
    Texture2D<float4> tex_depth = ResourceDescriptorHeap[bc_view_slot(base, 32u)];
    Texture2D<float4> tex_flags = ResourceDescriptorHeap[bc_view_slot(base, 64u)];
    Texture2D<float4> tex_prev_mask = ResourceDescriptorHeap[bc_view_slot(base, 96u)];
    Texture2D<float4> tex_mv = ResourceDescriptorHeap[bc_view_slot(base, 128u)];
    Texture2D<float4> tex_prev_depth = ResourceDescriptorHeap[bc_view_slot(base, 160u)];
    RWTexture2D<float4> uav_mask = ResourceDescriptorHeap[bc_view_slot(base, 192u)];
    RWTexture2D<float4> uav_conf = ResourceDescriptorHeap[bc_view_slot(base, 224u)];
    uint cb1Base;
    ByteAddressBuffer cb1_buf = bc_open_raw_srv(base, 256u, cb1Base);

    float4 dim_inv = asfloat(cb1_buf.Load4(bc_off(cb1Base, 0u)));
    float width_f = dim_inv.x;
    float height_f = dim_inv.y;
    float inv_w = dim_inv.z;
    float inv_h = dim_inv.w;

    int gx = int(gid.x << 3u);
    int gy = int(gid.y << 3u);
    int px = gx + int(ltid.x);
    int py = gy + int(ltid.y);
    int base_x = gx - 1;
    int base_y = gy - 1;
    uint gtid = (ltid.y << 3u) + ltid.x;

    // Pass 1: Load 10x10 depth tile (transposed col*10 + row, matching original LDS layout),
    // storing -FLT_MAX for out-of-bounds pixels so the 3x3 max dilation is completely branchless.
    {
        uint row = div10_u100(gtid);
        uint col = gtid - row * 10u;
        int sx = base_x + int(col);
        int sy = base_y + int(row);
        bool in_b = ((sx | sy) >= 0) && (float(sx) < width_f) && (float(sy) < height_f);
        float d = in_b ? tex_depth.Load(int3(sx, sy, 0)).x : asfloat(0xFF7FFFFFu);
        gs_depth[col * 10u + row] = d;
    }
    if (gtid < 36u) {
        uint i = gtid + 64u;
        uint row = div10_u100(i);
        uint col = i - row * 10u;
        int sx = base_x + int(col);
        int sy = base_y + int(row);
        bool in_b = ((sx | sy) >= 0) && (float(sx) < width_f) && (float(sy) < height_f);
        float d = in_b ? tex_depth.Load(int3(sx, sy, 0)).x : asfloat(0xFF7FFFFFu);
        gs_depth[col * 10u + row] = d;
    }

    GroupMemoryBarrierWithGroupSync();

    // Branchless 3x3 maximum depth search in exact original tie-breaking order.
    uint d_base = ltid.x * 10u + ltid.y;
    float best_d = asfloat(0xFF7FFFFFu);
    int best_x = 0;
    int best_y = 0;

    [unroll]
    for (int dx = -1; dx <= 1; ++dx) {
        int cx = px + dx;
        uint col_off = d_base + uint(dx + 1) * 10u;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            float d = gs_depth[col_off + uint(dy + 1)];
            if (d > best_d) {
                best_d = d;
                best_x = cx;
                best_y = py + dy;
            }
        }
    }

    // Reproject using dilated motion vector.
    float2 mv = tex_mv.Load(int3(best_x, best_y, 0)).xy;
    float mv_ok = (abs(mv.x) > 0.01f || abs(mv.y) > 0.01f) ? 1.0f : 0.0f;
    float2 uv_cur = (float2(uint2(px, py)) + 0.5f) * float2(inv_w, inv_h);
    float2 uv_prev = uv_cur + (mv * mv_ok) * float2(inv_w, inv_h);
    float2 prev_pos = uv_prev * float2(width_f, height_f) - 0.5f;
    int2 prev_i = int2(floor(prev_pos));
    float2 frac_p = frac(prev_pos);

    // Pass 2: Load 10x10 flags tile into row-major LDS (gs_flags[row*10 + col]).
    {
        uint row = div10_u100(gtid);
        uint col = gtid - row * 10u;
        uint v = asuint(tex_flags.Load(int3(base_x + int(col), base_y + int(row), 0)).y);
        uint bits = (((v & 3u) == 1u) ? 1u : 0u) | (((v & 7u) == 2u) ? 4u : 0u);
        gs_flags[gtid] = (bits == 0u) ? 8u : bits;
    }
    if (gtid < 36u) {
        uint i = gtid + 64u;
        uint row = div10_u100(i);
        uint col = i - row * 10u;
        uint v = asuint(tex_flags.Load(int3(base_x + int(col), base_y + int(row), 0)).y);
        uint bits = (((v & 3u) == 1u) ? 1u : 0u) | (((v & 7u) == 2u) ? 4u : 0u);
        gs_flags[i] = (bits == 0u) ? 8u : bits;
    }

    GroupMemoryBarrierWithGroupSync();

    // 3x3 bitwise OR of dilated flag mask.
    uint f_base = ltid.y * 10u + ltid.x;
    uint mask = gs_flags[f_base + 0u] | gs_flags[f_base + 1u] | gs_flags[f_base + 2u]
              | gs_flags[f_base + 10u] | gs_flags[f_base + 11u] | gs_flags[f_base + 12u]
              | gs_flags[f_base + 20u] | gs_flags[f_base + 21u] | gs_flags[f_base + 22u];

    // Pass 3: 2x2 bilinear disocclusion confidence with hoisted constants and linear depth.
    float2 c01 = asfloat(cb0_buf.Load2(bc_off(cb0Base, 8u)));
    float c0 = c01.x;
    float c1_p1 = c01.y + 1.0f;
    float threshold = asfloat(cb1_buf.Load(bc_off(cb1Base, 20u)));
    float cur_lin = (c0 != 0.0f) ? (c0 / (c1_p1 - best_d)) : 0.0f;

    float one_m_fx = 1.0f - frac_p.x;
    float one_m_fy = 1.0f - frac_p.y;
    float w00 = one_m_fx * one_m_fy;
    float w10 = frac_p.x * one_m_fy;
    float w01 = one_m_fx * frac_p.y;
    float w11 = frac_p.x * frac_p.y;

    float conf = 0.0f;

    {
        uint pm = asuint(tex_prev_mask.Load(int3(prev_i.x, prev_i.y, 0)).x);
        bool disocc = true;
        if ((pm & mask) != 0u) {
            float pd = tex_prev_depth.Load(int3(prev_i.x, prev_i.y, 0)).x;
            disocc = saturate(cur_lin - c0 / (c1_p1 - pd)) > threshold;
        }
        if (disocc) conf += w00;
    }
    {
        uint pm = asuint(tex_prev_mask.Load(int3(prev_i.x + 1, prev_i.y, 0)).x);
        bool disocc = true;
        if ((pm & mask) != 0u) {
            float pd = tex_prev_depth.Load(int3(prev_i.x + 1, prev_i.y, 0)).x;
            disocc = saturate(cur_lin - c0 / (c1_p1 - pd)) > threshold;
        }
        if (disocc) conf += w10;
    }
    {
        uint pm = asuint(tex_prev_mask.Load(int3(prev_i.x, prev_i.y + 1, 0)).x);
        bool disocc = true;
        if ((pm & mask) != 0u) {
            float pd = tex_prev_depth.Load(int3(prev_i.x, prev_i.y + 1, 0)).x;
            disocc = saturate(cur_lin - c0 / (c1_p1 - pd)) > threshold;
        }
        if (disocc) conf += w01;
    }
    {
        uint pm = asuint(tex_prev_mask.Load(int3(prev_i.x + 1, prev_i.y + 1, 0)).x);
        bool disocc = true;
        if ((pm & mask) != 0u) {
            float pd = tex_prev_depth.Load(int3(prev_i.x + 1, prev_i.y + 1, 0)).x;
            disocc = saturate(cur_lin - c0 / (c1_p1 - pd)) > threshold;
        }
        if (disocc) conf += w11;
    }

    float f_mask = asfloat(mask);
    uav_mask[uint2(px, py)] = float4(f_mask, f_mask, f_mask, f_mask);
    uav_conf[uint2(px, py)] = float4(conf, conf, conf, conf);
}
