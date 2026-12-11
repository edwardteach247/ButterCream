#include "bc_table_abi.hlsli"

// Optimized replacement for 8dd8d739047fe557.compute:
// 1. Eliminates redundant single-lane WaveActiveSum/WaveActiveBallot/FirstbitLo/WavePrefixSum
//    overhead inside the global prefix counter update.
// 2. Replaces 35-instruction software 64-bit reciprocal-multiply integer division with native uint div.
// 3. Coalesces per-lane global InterlockedMax + InterlockedAdd per bucket across each wave.
// 4. Dual-path Wave64 / Wave32 (and Wave16) 64-thread prefix sum (no [WaveSize(64)]).

cbuffer UserData : register(b0, space0) {
    uint4 ud[3];
};

groupshared uint gs_wsum0[4];
groupshared uint gs_wsum1[4];
groupshared uint gs_base0;
groupshared uint gs_base1;

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint tid = (gid.x << 6u) + gtid;

    uint tB = WaveReadLaneFirst(ud[1].x);
    uint tA = WaveReadLaneFirst(ud[1].y);
    uint max_bucket = WaveReadLaneFirst(ud[1].z);
    uint denom = max(WaveReadLaneFirst(ud[1].w), 1u);
    uint mode = WaveReadLaneFirst(ud[2].x);
    uint count = WaveReadLaneFirst(ud[2].y);

    uint val0 = 0u;
    uint val1 = 0u;
    bool in_bounds = tid < count;
    if (in_bounds) {
        Buffer<float4> in0 = ResourceDescriptorHeap[bc_view_slot(tA, 32u)];
        val0 = asuint(in0[tid].x);
        if (mode != 0u) {
            Buffer<float4> in1 = ResourceDescriptorHeap[bc_view_slot(tA, 0u)];
            val1 = asuint(in1[tid].x);
        }
    }

    uint prefix0 = WavePrefixSum(val0);
    uint wtotal0 = WaveActiveSum(val0);
    uint prefix1 = (mode != 0u) ? WavePrefixSum(val1) : 0u;
    uint wtotal1 = (mode != 0u) ? WaveActiveSum(val1) : 0u;

    uint ctrBase;
    RWByteAddressBuffer counter = bc_open_raw_uav(tA, 64u, ctrBase);

    uint out0;
    uint out1 = 0u;
    if (WaveGetLaneCount() >= 64u) {
        uint base0 = 0u;
        uint base1 = 0u;
        if (WaveIsFirstLane()) {
            counter.InterlockedAdd(bc_off(ctrBase, 0u), wtotal0, base0);
            if (mode != 0u) {
                counter.InterlockedAdd(bc_off(ctrBase, 4u), wtotal1, base1);
            }
        }
        out0 = WaveReadLaneFirst(base0) + prefix0;
        out1 = (mode != 0u) ? (WaveReadLaneFirst(base1) + prefix1) : 0u;
    } else {
        uint wcnt = WaveGetLaneCount();
        uint widx = gtid / wcnt;
        if (WaveIsFirstLane()) {
            gs_wsum0[widx] = wtotal0;
            if (mode != 0u) {
                gs_wsum1[widx] = wtotal1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (gtid == 0u) {
            uint numWaves = 64u / wcnt;
            uint gtotal0 = 0u;
            uint gtotal1 = 0u;
            for (uint i = 0u; i < numWaves; ++i) {
                uint s0 = gs_wsum0[i];
                gs_wsum0[i] = gtotal0;
                gtotal0 += s0;
                if (mode != 0u) {
                    uint s1 = gs_wsum1[i];
                    gs_wsum1[i] = gtotal1;
                    gtotal1 += s1;
                }
            }
            uint b0 = 0u;
            counter.InterlockedAdd(bc_off(ctrBase, 0u), gtotal0, b0);
            gs_base0 = b0;
            if (mode != 0u) {
                uint b1 = 0u;
                counter.InterlockedAdd(bc_off(ctrBase, 4u), gtotal1, b1);
                gs_base1 = b1;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        out0 = gs_base0 + gs_wsum0[widx] + prefix0;
        out1 = (mode != 0u) ? (gs_base1 + gs_wsum1[widx] + prefix1) : 0u;
    }

    if (!in_bounds) {
        return;
    }

    RWBuffer<float4> prefix_out0 = ResourceDescriptorHeap[bc_view_slot(tA, 224u)];
    float f_out0 = asfloat(out0);
    prefix_out0[tid] = float4(f_out0, f_out0, f_out0, f_out0);

    uint bucket;
    if (tid == count - 1u) {
        bucket = max_bucket - 1u;
    } else if (tid == count - 2u) {
        bucket = max_bucket - 2u;
    } else {
        uint metaBase;
        ByteAddressBuffer meta = bc_open_raw_srv(tB, 1152u, metaBase);
        bucket = meta.Load(bc_off(metaBase, tid * 116u)) >> 22u;
    }

    float f_tid = asfloat(tid);

    if (val0 != 0u) {
        uint b0Base;
        RWByteAddressBuffer b_uav0 = bc_open_raw_uav(tA, 128u, b0Base);
        RWBuffer<float4> list_out0 = ResourceDescriptorHeap[bc_view_slot(tA, 256u)];
        uint slot0 = 0u;
        [loop]
        for (;;) {
            uint cur = WaveReadLaneFirst(bucket);
            if (bucket == cur) {
                uint max_v = WaveActiveMax(val0);
                uint n_lanes = WaveActiveCountBits(true);
                uint l_off = WavePrefixCountBits(true);
                uint b_base = 0u;
                if (WaveIsFirstLane()) {
                    uint max_b = (max_v + denom - 1u) / denom;
                    uint ignored;
                    b_uav0.InterlockedMax(bc_off(b0Base, cur << 5u), max_b, ignored);
                    b_uav0.InterlockedAdd(bc_off(b0Base, (cur << 5u) + 4u), n_lanes, b_base);
                }
                slot0 = WaveReadLaneFirst(b_base) + l_off;
                break;
            }
        }
        list_out0[slot0 + bucket * count] = float4(f_tid, f_tid, f_tid, f_tid);
    }

    if (mode != 0u) {
        RWBuffer<float4> prefix_out1 = ResourceDescriptorHeap[bc_view_slot(tA, 160u)];
        float f_out1 = asfloat(out1);
        prefix_out1[tid] = float4(f_out1, f_out1, f_out1, f_out1);

        if (val1 != 0u) {
            uint b1Base;
            RWByteAddressBuffer b_uav1 = bc_open_raw_uav(tA, 192u, b1Base);
            RWBuffer<float4> list_out1 = ResourceDescriptorHeap[bc_view_slot(tA, 96u)];
            uint slot1 = 0u;
            [loop]
            for (;;) {
                uint cur = WaveReadLaneFirst(bucket);
                if (bucket == cur) {
                    uint max_v = WaveActiveMax(val1);
                    uint n_lanes = WaveActiveCountBits(true);
                    uint l_off = WavePrefixCountBits(true);
                    uint b_base = 0u;
                    if (WaveIsFirstLane()) {
                        uint max_b = (max_v + denom - 1u) / denom;
                        uint ignored;
                        b_uav1.InterlockedMax(bc_off(b1Base, cur << 5u), max_b, ignored);
                        b_uav1.InterlockedAdd(bc_off(b1Base, (cur << 5u) + 4u), n_lanes, b_base);
                    }
                    slot1 = WaveReadLaneFirst(b_base) + l_off;
                    break;
                }
            }
            list_out1[slot1 + bucket * count] = float4(f_tid, f_tid, f_tid, f_tid);
        }
    }
}
