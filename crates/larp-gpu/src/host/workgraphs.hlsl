// Unified ButterCreme D3D12 Work Graphs 1.0 library (`V3-6.3`).
// Global root signature: b0 (8 dwords), t0..t3 (root SRVs), u0..u1 (root UAVs).

ByteAddressBuffer g_src0 : register(t0);
ByteAddressBuffer g_src1 : register(t1);
ByteAddressBuffer g_src2 : register(t2);
ByteAddressBuffer g_src3 : register(t3);
RWByteAddressBuffer g_dst0 : register(u0);
RWByteAddressBuffer g_dst1 : register(u1);

struct MdeiGatherRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint job_count;
    uint jobs_offset_dw;
    uint flags;
    uint2 _pad;
};

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void MdeiGatherNode(
    DispatchNodeInputRecord<MdeiGatherRecord> input,
    uint3 tid : SV_DispatchThreadID)
{
    MdeiGatherRecord rec = input.Get();
    if (tid.x >= rec.job_count) return;
    uint jb = (rec.jobs_offset_dw + tid.x * 5u) * 4u;
    uint dst_dw = g_src1.Load(jb);
    uint src_dw = g_src1.Load(jb + 4u);
    uint prefix_dw = g_src1.Load(jb + 8u);
    uint prefix_len = g_src1.Load(jb + 12u);
    uint args_len = g_src1.Load(jb + 16u);
    uint i;
    for (i = 0u; i < prefix_len; ++i) {
        g_dst0.Store((dst_dw + i) * 4u, g_src1.Load((prefix_dw + i) * 4u));
    }
    for (i = 0u; i < args_len; ++i) {
        g_dst0.Store((dst_dw + prefix_len + i) * 4u, g_src0.Load((src_dw + i) * 4u));
    }
}

struct IndirectClampRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    uint has_count;
    uint count_offset;
    uint max_mesh_1d;
    uint budget_limit;
    uint _pad;
};

static const uint WG_SPLIT = 8u;
static const uint WG_PART = 65535u;

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void IndirectClampSplitNode(
    DispatchNodeInputRecord<IndirectClampRecord> input,
    uint3 id : SV_DispatchThreadID)
{
    IndirectClampRecord rec = input.Get();
    uint eff_count = rec.records;
    if ((rec.has_count & 1u) != 0u) {
        eff_count = min(eff_count, g_src1.Load(rec.count_offset));
    }
    if (id.x >= eff_count) return;
    uint stride_words = rec.stride / 4u;
    uint src_at = (rec.args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;

    // Zero-GS TOPO(19) rect expansion fast path.
    if ((rec.has_count & 48u) != 0u) {
        uint vcount = (g_src0.Load(src_at * 4u) / 3u) * 6u;
        uint icount = g_src0.Load((src_at + 1u) * 4u);
        uint svert = (g_src0.Load((src_at + 2u) * 4u) / 3u) * 6u;
        if ((rec.has_count & 32u) != 0u) {
            uint d4 = id.x * 4u;
            g_dst0.Store(d4 * 4u, vcount);
            g_dst0.Store((d4 + 1u) * 4u, icount);
            g_dst0.Store((d4 + 2u) * 4u, svert);
            g_dst0.Store((d4 + 3u) * 4u, g_src0.Load((src_at + 4u) * 4u));
        } else {
            g_dst0.Store(dst_at * 4u, vcount);
            g_dst0.Store((dst_at + 1u) * 4u, icount);
            g_dst0.Store((dst_at + 2u) * 4u, svert);
            g_dst0.Store((dst_at + 3u) * 4u, g_src0.Load((src_at + 3u) * 4u));
            for (uint off = 4u; off < stride_words; ++off) {
                g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
            }
        }
        return;
    }

    uint budget = rec.budget_limit;
    if (rec.kind <= 1u) {
        uint count = g_src0.Load(src_at * 4u);
        uint instances = min(g_src0.Load((src_at + 1u) * 4u), (1u << 26) / max(count, 1u));
        uint cost = count * instances;
        uint before = 0u;
        g_dst1.InterlockedAdd(0u, cost, before);
        bool over = (before >= budget) || (cost > budget - before);
        g_dst0.Store(dst_at * 4u, over ? 0u : count);
        g_dst0.Store((dst_at + 1u) * 4u, over ? 0u : instances);
        for (uint off = 2u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    } else if (rec.kind == 2u) {
        uint3 given = g_src0.Load3(src_at * 4u);
        uint3 g = uint3(0u, 0u, 0u);
        bool split = (rec.has_count & 4u) != 0u;
        if (given.y <= WG_PART && given.z <= WG_PART) {
            g = uint3(min(given.x, WG_PART), given.y, given.z);
            if (split && g.y <= 1u && g.z <= 1u && given.x <= WG_SPLIT * WG_PART) {
                g.x = given.x;
            }
        }
        uint cost = (g.x == 0u || g.y == 0u || g.z == 0u) ? 0u : min(g.x * g.y * g.z * 64u, budget + 1u);
        uint before = 0u;
        g_dst1.InterlockedAdd(0u, cost, before);
        if (before >= budget || cost > budget - before) g = uint3(0u, 0u, 0u);
        if (split) {
            for (uint p = 0u; p < WG_SPLIT; ++p) {
                uint lo = p * WG_PART;
                uint x = g.x > lo ? min(g.x - lo, WG_PART) : 0u;
                g_dst0.Store3((dst_at + p * 3u) * 4u, uint3(x, g.y, g.z));
            }
            return;
        }
        g_dst0.Store3(dst_at * 4u, g);
        for (uint off = 3u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    } else {
        uint3 g = g_src0.Load3(src_at * 4u);
        if (g.x > rec.max_mesh_1d) g = uint3(0u, 0u, 0u);
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        uint cost = g.x * g.y * g.z * 128u;
        uint before = 0u;
        g_dst1.InterlockedAdd(0u, cost, before);
        if (before >= budget || cost > budget - before) g = uint3(0u, 0u, 0u);
        g_dst0.Store3(dst_at * 4u, g);
        for (uint off = 3u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    }
}

struct CullMeshRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint meshlet_count;
    uint max_mesh_1d;
    uint dst_offset_dw;
    uint src_offset_dw;
    uint flags;
};

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(1, 1, 1)]
void CullMeshBridgeNode(DispatchNodeInputRecord<CullMeshRecord> input)
{
    CullMeshRecord rec = input.Get();
    uint count = ((rec.flags & 1u) != 0u) ? g_src0.Load(rec.src_offset_dw * 4u) : rec.meshlet_count;
    if (count > rec.max_mesh_1d) count = 0u;
    g_dst0.Store3(rec.dst_offset_dw * 4u, uint3(count, 1u, 1u));
}

struct RtBatchRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint item_count;
    uint item_offset_bytes;
    uint kind;
    uint flags;
    uint _pad;
};

uint wg_u16at(uint o, uint bias, uint src_bytes) {
    if (o + 2u > src_bytes) return 0u;
    uint a = bias + o;
    uint w = g_src1.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

uint3 wg_corners(uint t, uint triangles, uint bias, uint limit, uint first, uint words, uint blocks, uint swap, uint src_bytes) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    if (first + 4u * t + 4u > src_bytes) return uint3(0u, 0u, 0u);
    uint tri = g_src1.Load(bias + first + 4u * t);
    uint mid = tri >> 21;
    if (mid >= blocks || 12u + 16u * mid + 8u > src_bytes) return uint3(0u, 0u, 0u);
    uint2 rec = g_src1.Load2(bias + 12u + 16u * mid);
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    if (at > src_bytes) return uint3(0u, 0u, 0u);
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint3 v = uint3(
        wg_u16at(at + 2u * (base + c0), bias, src_bytes),
        wg_u16at(at + 2u * (base + c1), bias, src_bytes),
        wg_u16at(at + 2u * (base + c2), bias, src_bytes)
    );
    if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) return uint3(0u, 0u, 0u);
    return v;
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtDecodeNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    uint lo = 0u;
    uint hi = rec.item_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint gs = g_src0.Load(rec.item_offset_bytes + mid * 32u + 20u);
        if (gs <= gid.x) lo = mid; else hi = mid;
    }
    uint4 a = g_src0.Load4(rec.item_offset_bytes + lo * 32u);
    uint4 b = g_src0.Load4(rec.item_offset_bytes + lo * 32u + 16u);
    if (gid.x < b.y || gid.x >= b.z) return;
    uint t0 = ((gid.x - b.y) * 64u + gtid.x) * 2u;
    uint triangles = a.x;
    if (t0 >= triangles) return;
    uint swap = a.y & 1u;
    uint src_bytes = a.y >> 1;
    uint bias = a.z;
    uint limit = a.w;
    uint dst_off = b.x;
    if (src_bytes < 12u) return;
    uint3 h = g_src1.Load3(bias);
    uint words = h.x;
    uint blocks = h.y;
    uint first = 12u + 16u * blocks;
    uint3 p0 = wg_corners(t0, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    uint3 p1 = wg_corners(t0 + 1u, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    uint3 packed = uint3(p0.x | (p0.y << 16), p0.z | (p1.x << 16), p1.y | (p1.z << 16));
    uint out_at = dst_off + 6u * t0;
    if (t0 + 1u < triangles) {
        g_dst0.Store3(out_at, packed);
    } else {
        g_dst0.Store(out_at, packed.x);
        g_dst0.Store(out_at + 4u, p0.z);
    }
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtPositionsNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    uint lo = 0u;
    uint hi = rec.item_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint gs = g_src0.Load(rec.item_offset_bytes + mid * 32u + 20u);
        if (gs <= gid.x) lo = mid; else hi = mid;
    }
    uint4 a = g_src0.Load4(rec.item_offset_bytes + lo * 32u);
    uint4 b = g_src0.Load4(rec.item_offset_bytes + lo * 32u + 16u);
    if (gid.x < b.y || gid.x >= b.z) return;
    uint vi = (gid.x - b.y) * 64u + gtid.x;
    if (vi >= a.x) return;
    uint off = a.z + vi * a.y;
    uint2 q = g_src1.Load2(off);
    float3 p = float3(
        (float)((int)(q.x << 16) >> 16) * (1.0f / 32767.0f),
        (float)((int)q.x >> 16) * (1.0f / 32767.0f),
        (float)((int)(q.y << 16) >> 16) * (1.0f / 32767.0f)
    );
    if (a.w != 0u && any(!isfinite(p))) p = float3(0.0f, 0.0f, 0.0f);
    g_dst0.Store3(b.x + vi * 12u, asuint(p));
}

float3 wg_vertex_pos(uint i, uint fmt, uint stride, uint vertices, uint vbias) {
    if (i >= vertices) return float3(0.0f, 0.0f, 0.0f);
    uint at = vbias + i * stride;
    if (fmt == 6u) {
        return asfloat(g_src1.Load3(at));
    }
    if (fmt == 10u || fmt == 13u) {
        uint2 h = g_src1.Load2(at);
        return float3(f16tof32(h.x), f16tof32(h.x >> 16), f16tof32(h.y));
    }
    uint2 q = g_src1.Load2(at);
    return float3(
        (float)((int)(q.x << 16) >> 16) * (1.0f / 32767.0f),
        (float)((int)q.x >> 16) * (1.0f / 32767.0f),
        (float)((int)(q.y << 16) >> 16) * (1.0f / 32767.0f)
    );
}

uint wg_index_at(uint i, uint idx_size, uint ibias) {
    if (idx_size == 0u) return i;
    if (idx_size == 4u) return g_src2.Load(ibias + i * 4u);
    uint a = ibias + i * 2u;
    uint w = g_src2.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

[Shader("node")]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtTrianglesNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    uint lo = 0u;
    uint hi = rec.item_count;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1;
        uint gs = g_src0.Load(rec.item_offset_bytes + mid * 64u + 52u);
        if (gs <= gid.x) lo = mid; else hi = mid;
    }
    uint base = rec.item_offset_bytes + lo * 64u;
    uint4 a = g_src0.Load4(base);
    uint4 b = g_src0.Load4(base + 16u);
    uint4 c = g_src0.Load4(base + 32u);
    uint4 d = g_src0.Load4(base + 48u);
    if (gid.x < d.y || gid.x >= d.z) return;
    uint local_tid = (gid.x - d.y) * 64u + gtid.x;
    uint triangles = a.x;
    uint first = a.y;
    uint geometry = a.z;
    uint geometries = a.w;
    uint uav_off = d.x;
    if (local_tid == 0u) {
        if (geometry == 0u) g_dst0.Store(uav_off, geometries);
        g_dst0.Store(uav_off + 4u * (geometry + 1u), first);
        if (geometry + 1u == geometries) g_dst0.Store(uav_off + 4u * (geometries + 1u), first + triangles);
    }
    float4 r0 = float4(1, 0, 0, 0), r1 = float4(0, 1, 0, 0), r2 = float4(0, 0, 1, 0);
    if (c.z != 0u) {
        r0 = asfloat(g_src3.Load4(c.w));
        r1 = asfloat(g_src3.Load4(c.w + 16u));
        r2 = asfloat(g_src3.Load4(c.w + 32u));
    }
    uint header = 4u * (geometries + 2u);
    for (uint t = local_tid; t < triangles; t += d.w) {
        uint i0 = wg_index_at(t * 3u, c.x, c.y);
        uint i1 = wg_index_at(t * 3u + 1u, c.x, c.y);
        uint i2 = wg_index_at(t * 3u + 2u, c.x, c.y);
        float3 v0 = wg_vertex_pos(i0, b.x, b.y, b.z, b.w);
        float3 v1 = wg_vertex_pos(i1, b.x, b.y, b.z, b.w);
        float3 v2 = wg_vertex_pos(i2, b.x, b.y, b.z, b.w);
        if (c.z != 0u) {
            v0 = float3(dot(r0, float4(v0, 1)), dot(r1, float4(v0, 1)), dot(r2, float4(v0, 1)));
            v1 = float3(dot(r0, float4(v1, 1)), dot(r1, float4(v1, 1)), dot(r2, float4(v1, 1)));
            v2 = float3(dot(r0, float4(v2, 1)), dot(r1, float4(v2, 1)), dot(r2, float4(v2, 1)));
        }
        uint out_at = uav_off + header + 36u * (first + t);
        g_dst0.Store3(out_at, asuint(v0));
        g_dst0.Store3(out_at + 12u, asuint(v1));
        g_dst0.Store3(out_at + 24u, asuint(v2));
    }
}
