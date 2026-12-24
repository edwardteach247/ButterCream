// 4e0a71f8c27a9b74, compute: CS_WavePerSplineConstraint_32 (hair PBD Follow-The-Leader solver, pinned-node variant).
//
// Maxwell SM 5.2 + R580 (582.78) H2 & DXIL UB fix vs translated GFX10:
// - The original shader narrows EXEC to `lane < num_verts` (`v_cmpx_gt_i32 s1, v0`), then
//   reads lane 1 unconditionally before checking `num_verts < 2` (DXIL UB when num_verts == 1),
//   and runs 8-9 dynamic-SGPR `dx.op.waveReadLaneAt.i32` (`SHFL.IDX`) per loop iteration on
//   loop-carried positions mutated via `v_cndmask` inside partial EXEC.
// - Identical to `5da83868971acee9` except it also checks bit 31 of `flags_32` (`int(g_flags[i]) < 0`):
//   when set, vertex `i` stays pinned (`p_prev2 = p_prev1`) and updates to lanes `i` / `i - 1`
//   are skipped for that iteration.
// - Publishes per-lane inputs into `groupshared` `[32]` arrays in uniform control flow
//   (`if (active_verts >= 2u)`), synchronizes once with an unconditional
//   `GroupMemoryBarrierWithGroupSync()` across all 32 threads, and runs the sequential
//   constraint loop entirely from `groupshared` + uniform scalar/register state.
// - Zero `WaveReadLaneAt` / `SHFL.IDX` instructions; zero partial-EXEC lane reads.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (12 dwords = uint4 ud[3]):
//     ud[1].x = descriptor table 0 base offset (t252)
//     ud[1].y = b500.x (dt override uint, 12-bit / 4095 when non-zero)
//     ud[2].x = b500.w (spline batch index, stride 336 bytes in params buffer)
//     ud[2].z = Other(260) (group_base added to SV_GroupID.x)
// - t252, space1: descriptor table slot lists (bc_table_abi.hlsli)
// - t253, space1: per-slot raw buffer view byte shifts (auto-added by shader_replace)
// - t255, space1: per-slot view metadata (stride / VIEW_CONSTANT / raw shift)
// - ResourceDescriptorHeap:
//     paramsBuf    = table 0 + 672 (raw SRV, BYTES_IN_HEAP safe via bc_open_raw_srv)
//     restPosBuf   = table 0 + 480 (raw SRV, BYTES_IN_HEAP safe via bc_open_raw_srv)
//     particlesUav = table 0 + 1056 (RWByteAddressBuffer, stride 36 bytes)
//     hairBuf      = resolve_virt_slot(params[batch_off + 288] & 0x07ffffffu) (CBV or raw SRV)

#include "bc_table_abi.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_strides : register(t255, space1);

struct HairCbv
{
    uint4 data[4096];
};

// Dynamic heap SRV resolved via resolve_virt_slot() (never a bit-31 t252 word).
ByteAddressBuffer heap_bab(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }

uint read_hair_u32(uint hair_slot, uint hair_meta, uint byte_off)
{
    if ((hair_meta & 0x04000000u) != 0u)
    {
        uint row_idx = byte_off >> 4u;
        if (row_idx >= 4096u)
        {
            return 0u;
        }
        ConstantBuffer<HairCbv> cbv = ResourceDescriptorHeap[hair_slot];
        uint4 row = cbv.data[row_idx];
        uint comp = (byte_off >> 2u) & 3u;
        return (comp == 0u) ? row.x : ((comp == 1u) ? row.y : ((comp == 2u) ? row.z : row.w));
    }
    if ((hair_meta & 0x03ffffffu) != 0u)
    {
        uint sh = (hair_meta >> 25u) & 12u;
        return heap_bab(hair_slot).Load(bc_off(sh, byte_off));
    }
    return 0u;
}

precise float mul_legacy(float a, float b)
{
    return (a == 0.0f || b == 0.0f) ? 0.0f : (a * b);
}

bool is_finite_f32(float x)
{
    return !isnan(x) && !isinf(x);
}

float unpack_rest_axis(uint unorm16, uint scale_off_h)
{
    float s = mul_legacy(asfloat(0x37800080u), float(unorm16)); // 1.0 / 65535.0
    float hi = f16tof32(scale_off_h >> 16u);
    float lo = f16tof32(scale_off_h & 0xffffu);
    return mad(s, hi, lo);
}

groupshared float3 g_pos[32];
groupshared float g_seg_len[32];
groupshared float g_stiff[32];
groupshared float3 g_prev_local[32];
groupshared uint g_flags[32];

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint group_x = gid.x + ud[2].z;
    const uint lane = gtid.x;
    const uint tab = ud[1].x;
    const uint dt_bits_u = ud[1].y;
    const uint batch_off = ud[2].x * 336u;

    uint params_base;
    ByteAddressBuffer params_buf = bc_open_raw_srv(tab, 672u, params_base);

    const uint raw_virt = params_buf.Load(bc_off(params_base, batch_off + 288u)) & 0x07ffffffu;
    const uint hair_slot = resolve_virt_slot(raw_virt);
    const uint hair_meta = t_strides.Load(min(hair_slot, BC_SHIFT_MAX_SLOT) << 2u);
    const uint spline_count = read_hair_u32(hair_slot, hair_meta, 88u) & 0xffffu;
    if (group_x >= spline_count)
    {
        return;
    }

    const uint num_verts = params_buf.Load(bc_off(params_base, batch_off + 84u)) & 0xffu;
    if (num_verts == 0u)
    {
        return;
    }
    const uint active_verts = min(num_verts, 32u);
    const bool active = lane < num_verts;

    const uint rest_base_byte = params_buf.Load(bc_off(params_base, batch_off + 320u));
    const uint rest_len_table_byte = read_hair_u32(hair_slot, hair_meta, 56u);
    const uint uav_vert_offset = params_buf.Load(bc_off(params_base, batch_off + 240u));

    uint rest_base;
    ByteAddressBuffer rest_pos_buf = bc_open_raw_srv(tab, 480u, rest_base);
    uint uav_base;
    RWByteAddressBuffer particles_uav = bc_open_raw_uav(tab, 1056u, uav_base);

    const uint spline_vert_base = num_verts * group_x;
    const uint p_idx = uav_vert_offset + spline_vert_base + lane;
    const uint p_addr = p_idx * 36u;

    float3 pos = float3(0.0f, 0.0f, 0.0f);
    float3 prev_local = float3(0.0f, 0.0f, 0.0f);
    float3 rest = float3(0.0f, 0.0f, 0.0f);
    float seg_len = asfloat(0x358637bdu); // 1e-6f
    uint pack_28 = 0u;
    uint flags_32 = 0u;

    if (active)
    {
        const uint local_vert = spline_vert_base + lane;
        const uint next_lane = uint(min(max(int(num_verts) - 1, 0), max(0, int(lane) - 1) + 1));
        const uint seg_vert = spline_vert_base + next_lane;

        const uint4 rest_raw = rest_pos_buf.Load4(bc_off(rest_base, rest_base_byte + (local_vert << 4u)));
        const uint rest_sx = params_buf.Load(bc_off(params_base, batch_off + 96u));
        const uint rest_sy = params_buf.Load(bc_off(params_base, batch_off + 100u));
        const uint rest_sz = params_buf.Load(bc_off(params_base, batch_off + 104u));
        rest = float3(
            unpack_rest_axis(rest_raw.x & 0xffffu, rest_sx),
            unpack_rest_axis(rest_raw.x >> 16u, rest_sy),
            unpack_rest_axis(rest_raw.y & 0xffffu, rest_sz));

        const uint seg_len_off = rest_len_table_byte + ((seg_vert << 1u) & ~3u);
        const uint seg_len_shift = (seg_vert << 4u) & 16u;
        const uint seg_len_h = (read_hair_u32(hair_slot, hair_meta, seg_len_off) >> seg_len_shift) & 0xffffu;
        seg_len = max(asfloat(0x358637bdu), mad(f16tof32(seg_len_h), f16tof32(rest_raw.w & 0xffffu), 0.0f));

        pos = asfloat(particles_uav.Load3(bc_off(uav_base, p_addr)));
        prev_local = asfloat(particles_uav.Load3(bc_off(uav_base, p_addr + 12u)));
        pack_28 = particles_uav.Load(bc_off(uav_base, p_addr + 28u));
        flags_32 = particles_uav.Load(bc_off(uav_base, p_addr + 32u));
    }

    float3 corr = float3(0.0f, 0.0f, 0.0f);

    // Uniform branch: all 32 threads enter identically and synchronize once.
    if (active_verts >= 2u)
    {
        const float dt_f16 = f16tof32(params_buf.Load(bc_off(params_base, batch_off + 60u)) & 0xffffu);
        const float dt_raw = (dt_bits_u != 0u) ? mul_legacy(asfloat(0x39800801u), float(dt_bits_u)) : dt_f16;
        const float dt = max(asfloat(0x3b360b61u), dt_raw); // max(1/360, dt_raw)
        const float inv_dt = 1.0f / dt;
        const float stiff_dt = saturate(mad(dt, asfloat(0xc11e6667u), asfloat(0x3f951eb8u))); // dt * -9.9 + 1.165
        const float inv_dt_sq = mul_legacy(inv_dt, inv_dt);
        const float dt_sq_scale = saturate(mul_legacy(asfloat(0x44610000u), 1.0f / inv_dt_sq)); // 900 * dt^2

        const uint stiff_word_a = params_buf.Load(bc_off(params_base, batch_off + 196u)) >> 16u;
        const uint stiff_word_b = params_buf.Load(bc_off(params_base, batch_off + 160u));
        const uint mode_bit = (flags_32 >> 30u) & 1u;
        const uint stiff_u8 = ((mode_bit == 1u) ? stiff_word_a : stiff_word_b) & 0xffu;
        const float stiff = stiff_dt * (float(stiff_u8) * asfloat(0x3b808081u)); // / 255.0

        const uint tot_len_off = rest_len_table_byte + ((spline_vert_base << 1u) & ~3u);
        const uint tot_len_shift = (spline_vert_base << 4u) & 16u;
        const uint tot_len_h = (read_hair_u32(hair_slot, hair_meta, tot_len_off) >> tot_len_shift) & 0xffffu;
        float rem_len = max(asfloat(0x358637bdu), f16tof32(tot_len_h));

        const float4 mat_x = asfloat(params_buf.Load4(bc_off(params_base, batch_off)));
        const float4 mat_y = asfloat(params_buf.Load4(bc_off(params_base, batch_off + 16u)));
        const float4 mat_z = asfloat(params_buf.Load4(bc_off(params_base, batch_off + 32u)));

        g_pos[lane] = active ? pos : float3(0.0f, 0.0f, 0.0f);
        g_seg_len[lane] = active ? seg_len : asfloat(0x358637bdu);
        g_stiff[lane] = active ? stiff : 0.0f;
        g_prev_local[lane] = active ? prev_local : float3(0.0f, 0.0f, 0.0f);
        g_flags[lane] = active ? flags_32 : 0u;

        // Unconditional barrier executed by all 32 threads in uniform control flow.
        GroupMemoryBarrierWithGroupSync();

        float3 p_prev2 = g_pos[0];
        float3 p_prev1 = g_pos[1];
        float prev_seg_len = g_seg_len[0];
        const uint last_lane = active_verts - 1u;

        // `g_pos[i_next]` always satisfies `i_next >= i`, so it only reads unmodified
        // initial positions published above; no per-iteration barrier is required.
        for (uint i = 1u; i < active_verts; ++i)
        {
            const uint i_next = min(i + 1u, last_lane);
            const float stiff_i = g_stiff[i];
            const float3 p_next = g_pos[i_next];
            const float seg_next = g_seg_len[i_next];
            const bool pinned_i = (int(g_flags[i]) < 0);

            const float3 d_next = p_next - p_prev1;
            const float inv_seg_next = 1.0f / seg_next;
            const float dist_next_sq = mad(d_next.z, d_next.z, mad(d_next.y, d_next.y, mul_legacy(d_next.x, d_next.x)));
            const float stretch = mad(sqrt(dist_next_sq), inv_seg_next, -1.0f);

            const float inv_rem = 1.0f / rem_len;
            const float w_rem = saturate(mad(-prev_seg_len, inv_rem, 1.0f));
            rem_len = max(asfloat(0x358637bdu), rem_len - prev_seg_len);

            const float k = mul_legacy(
                mul_legacy(saturate(mul_legacy(stretch, w_rem + w_rem)), dt_sq_scale),
                saturate(1.0f - stiff_i));

            const float3 dir = mad(k, d_next, p_prev1 - p_prev2);
            const float dir_len2 = max(asfloat(0x34000000u), mad(dir.z, dir.z, mad(dir.x, dir.x, mul_legacy(dir.y, dir.y))));
            const float scale = mul_legacy(rsqrt(dir_len2), prev_seg_len);
            const float3 p_cand = mad(scale, dir, p_prev2);
            const float3 p_new = pinned_i ? p_prev1 : p_cand;

            if (!pinned_i)
            {
                const float stiff_inv_dt = mul_legacy(stiff_i, inv_dt);
                const float3 dp = p_cand - p_prev1;

                if (lane == i)
                {
                    const float3 pl = g_prev_local[i];
                    const float tx = mad(mat_x.z, pl.z, mad(mat_x.y, pl.y, mul_legacy(pl.x, mat_x.x)));
                    const float ty = mad(mat_y.z, pl.z, mad(mat_y.y, pl.y, mul_legacy(pl.x, mat_y.x)));
                    const float tz = mad(mat_z.z, pl.z, mad(mat_z.y, pl.y, mul_legacy(pl.x, mat_z.x)));
                    const float3 r = (p_cand - float3(mat_x.w, mat_y.w, mat_z.w)) - float3(tx, ty, tz);

                    const float3 corr_last = float3(
                        mad(r.x, inv_dt, -mul_legacy(dp.x, stiff_inv_dt)),
                        mad(r.y, inv_dt, -mul_legacy(dp.y, stiff_inv_dt)),
                        mad(r.z, inv_dt, -mul_legacy(dp.z, stiff_inv_dt)));
                    const float3 corr_mid = float3(
                        mul_legacy(r.x, inv_dt),
                        mul_legacy(r.y, inv_dt),
                        mul_legacy(r.z, inv_dt));

                    pos = p_cand;
                    corr = (i == i_next) ? corr_last : corr_mid;
                }

                if (lane + 1u == i)
                {
                    pos = p_prev2;
                    corr = float3(
                        mad(stiff_inv_dt, -dp.x, corr.x),
                        mad(stiff_inv_dt, -dp.y, corr.y),
                        mad(stiff_inv_dt, -dp.z, corr.z));
                }
            }

            p_prev2 = p_new;
            p_prev1 = p_next;
            prev_seg_len = seg_next;
        }
    }

    if (!active)
    {
        return;
    }

    const bool is_root = (lane == 0u);
    const bool finite = is_finite_f32(pos.x) && is_finite_f32(pos.y) && is_finite_f32(pos.z);

    const float3 out_corr = is_root ? float3(0.0f, 0.0f, 0.0f) : corr;
    const uint pack_xy = finite ? (f32tof16(out_corr.x) | (f32tof16(out_corr.y) << 16u)) : 0u;
    const uint pack_z = finite ? ((pack_28 & 0xffff0000u) | (f32tof16(out_corr.z) & 0xffffu)) : 0u;

    const float3 out_prev = finite ? prev_local : rest;
    const float3 out_pos = finite ? pos : rest;

    particles_uav.Store3(bc_off(uav_base, p_addr + 12u), asuint(out_prev));
    particles_uav.Store3(bc_off(uav_base, p_addr), asuint(out_pos));
    particles_uav.Store(bc_off(uav_base, p_addr + 32u), flags_32);
    particles_uav.Store2(bc_off(uav_base, p_addr + 24u), uint2(pack_xy, pack_z));
}
