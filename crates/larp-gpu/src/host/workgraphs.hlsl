// Unified ButterCreme D3D12 Work Graphs 1.0 library (`V3-6.3` / `V4-D3`).
// Global root signature: b0 (8 dwords), t0..t3 (root SRVs), u0..u1 (root UAVs).

ByteAddressBuffer g_src0 : register(t0);
ByteAddressBuffer g_src1 : register(t1);
ByteAddressBuffer g_src2 : register(t2);
ByteAddressBuffer g_src3 : register(t3);
RWByteAddressBuffer g_dst0 : register(u0);
RWByteAddressBuffer g_dst1 : register(u1);

static const uint WG_SPLIT = 8u;
static const uint WG_PART = 65535u;
static const uint WG_MAX_BUDGET = 0x7FFFFFFEu;

static const uint MDEI_FLAG_CHAIN_CLAMP = 1u;
static const uint RT_BATCH_FLAG_CHAIN_TRIANGLES = 1u;
static const uint RT_PREP_FLAG_DECODE = 1u;
static const uint RT_PREP_FLAG_POSITIONS = 2u;
static const uint RT_PREP_FLAG_TRIANGLES = 4u;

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
    uint max_1d_dispatch_x;
};

struct MdeiGatherRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint job_count;
    uint jobs_offset_dw;
    uint flags;
    uint clamp_record_off_dw;
    uint _pad;
};

// Compacts `[cpu_prefix_dwords, gpu_indirect_args]` into dense MDEI records.
// When `MDEI_FLAG_CHAIN_CLAMP` is set, group 0 emits a 12-dword `IndirectClampRecord`
// read from `g_src1` at `clamp_record_off_dw * 4` directly into `IndirectClampSplitNode`
// (caller guarantees the chained clamp writes a disjoint region of `g_dst0` and binds
// the budget buffer on `g_dst1`; `g_src0` stays read-only SRV for both nodes).
[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void MdeiGatherNode(
    DispatchNodeInputRecord<MdeiGatherRecord> input,
    [MaxRecords(1)] [NodeId("IndirectClampSplitNode")] NodeOutput<IndirectClampRecord> clamp_out,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint3 tid : SV_DispatchThreadID)
{
    MdeiGatherRecord rec = input.Get();
    if (tid.x < rec.job_count) {
        uint jb = (rec.jobs_offset_dw + tid.x * 5u) * 4u;
        uint4 j0 = g_src1.Load4(jb);
        uint dst_dw = j0.x;
        uint src_dw = j0.y;
        uint prefix_dw = j0.z;
        uint prefix_len = j0.w;
        uint args_len = g_src1.Load(jb + 16u);
        uint i = 0u;
        [loop]
        for (; i + 3u < prefix_len; i += 4u) {
            g_dst0.Store4((dst_dw + i) * 4u, g_src1.Load4((prefix_dw + i) * 4u));
        }
        [loop]
        for (; i < prefix_len; ++i) {
            g_dst0.Store((dst_dw + i) * 4u, g_src1.Load((prefix_dw + i) * 4u));
        }
        [loop]
        for (uint k = 0u; k < args_len; ++k) {
            g_dst0.Store((dst_dw + prefix_len + k) * 4u, g_src0.Load((src_dw + k) * 4u));
        }
    }

    bool emit_clamp = (rec.flags & MDEI_FLAG_CHAIN_CLAMP) != 0u && gid.x == 0u;
    GroupNodeOutputRecords<IndirectClampRecord> clamp_rec =
        clamp_out.GetGroupNodeOutputRecords(emit_clamp ? 1u : 0u);
    if (emit_clamp && gtid.x == 0u) {
        uint cb = rec.clamp_record_off_dw * 4u;
        uint4 c0 = g_src1.Load4(cb);
        uint4 c1 = g_src1.Load4(cb + 16u);
        uint4 c2 = g_src1.Load4(cb + 32u);
        IndirectClampRecord dst;
        dst.dispatch_grid = uint3(clamp(c0.x, 1u, WG_PART), 1u, 1u);
        dst.kind = c0.w;
        dst.stride = c1.x;
        dst.records = c1.y;
        dst.args_offset = c1.z;
        dst.has_count = c1.w;
        dst.count_offset = c2.x;
        dst.max_mesh_1d = c2.y;
        dst.budget_limit = c2.z;
        dst.max_1d_dispatch_x = c2.w;
        clamp_rec.Get() = dst;
    }
    clamp_rec.OutputComplete();
}

groupshared uint wg_clamp_costs[64];
groupshared uint wg_clamp_fits[64];
groupshared uint wg_clamp_all_fit;

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void IndirectClampSplitNode(
    DispatchNodeInputRecord<IndirectClampRecord> input,
    uint3 id : SV_DispatchThreadID,
    uint gi : SV_GroupIndex)
{
    IndirectClampRecord rec = input.Get();
    // Diagnostic check mode (bit 3) is routed to `indirect::record_check` (group-uniform).
    if ((rec.has_count & 8u) != 0u) return;

    uint eff_count = rec.records;
    if ((rec.has_count & 1u) != 0u) {
        eff_count = min(eff_count, g_src1.Load(rec.count_offset));
    }
    uint stride_words = rec.stride / 4u;
    uint src_at = (rec.args_offset / 4u) + id.x * stride_words;
    uint dst_at = id.x * stride_words;

    // Zero-GS TOPO(19) rect expansion fast path (group-uniform across the dispatch).
    if ((rec.has_count & 48u) != 0u) {
        if (id.x < eff_count) {
            uint vcount = (g_src0.Load(src_at * 4u) / 3u) * 6u;
            uint icount = g_src0.Load((src_at + 1u) * 4u);
            uint svert = (g_src0.Load((src_at + 2u) * 4u) / 3u) * 6u;
            if ((rec.has_count & 32u) != 0u) {
                uint d4 = id.x * 4u;
                g_dst0.Store4(d4 * 4u, uint4(vcount, icount, svert, g_src0.Load((src_at + 4u) * 4u)));
            } else {
                g_dst0.Store4(dst_at * 4u, uint4(vcount, icount, svert, g_src0.Load((src_at + 3u) * 4u)));
                for (uint off = 4u; off < stride_words; ++off) {
                    g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
                }
            }
        }
        return;
    }

    bool split = (rec.has_count & 4u) != 0u;
    bool active = id.x < eff_count;
    uint budget = min(rec.budget_limit, WG_MAX_BUDGET);
    uint cost = 0u;
    uint2 draw_counts = uint2(0u, 0u);
    uint3 groups = uint3(0u, 0u, 0u);
    if (gi == 0u) {
        wg_clamp_all_fit = 0u;
    }

    if (active && rec.kind <= 1u) {
        uint2 want = g_src0.Load2(src_at * 4u);
        uint count = want.x;
        uint instances = min(want.y, (1u << 26u) / max(count, 1u));
        cost = count * instances;
        draw_counts = uint2(count, instances);
    } else if (active && rec.kind == 2u) {
        uint3 given = g_src0.Load3(src_at * 4u);
        uint3 g = uint3(0u, 0u, 0u);
        uint max_1d_x = max(rec.max_1d_dispatch_x, WG_PART);
        uint limit_x = (given.y <= 1u && given.z <= 1u) ? max_1d_x : WG_PART;
        if (given.y <= WG_PART && given.z <= WG_PART) {
            if (split) {
                g = uint3(min(given.x, WG_PART), given.y, given.z);
                if (g.y <= 1u && g.z <= 1u && given.x <= WG_SPLIT * WG_PART) {
                    g.x = given.x;
                }
            } else {
                g = uint3(min(given.x, limit_x), given.y, given.z);
            }
        }
        uint max_groups = budget / 64u;
        if (g.x == 0u || g.y == 0u || g.z == 0u) {
            cost = 0u;
        } else if (g.x > max_groups / g.y || (g.x * g.y) > max_groups / g.z) {
            cost = budget + 1u;
        } else {
            cost = g.x * g.y * g.z * 64u;
        }
        groups = g;
    } else if (active) {
        uint3 g = g_src0.Load3(src_at * 4u);
        uint max_mesh_1d = max(rec.max_mesh_1d, WG_PART);
        if (g.x > max_mesh_1d) {
            g = uint3(0u, 0u, 0u);
        }
        g = uint3(g.x, min(g.y, 1u), min(g.z, 1u));
        uint max_mesh_groups = budget / 128u;
        cost = (g.x == 0u || g.y == 0u || g.z == 0u)
            ? 0u
            : ((g.x > max_mesh_groups) ? (budget + 1u) : (g.x * 128u));
        groups = g;
    }

    wg_clamp_costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();

    uint first = id.x - gi;
    uint n = eff_count > first ? min(64u, eff_count - first) : 0u;
    if (gi == 0u && n > 0u) {
        uint total = 0u;
        for (uint i = 0u; i < n; ++i) {
            uint c = wg_clamp_costs[i];
            if (c > budget - total) {
                total = budget + 1u;
                break;
            }
            total += c;
        }
        bool all_fit = false;
        uint before = 0u;
        g_dst1.InterlockedOr(0u, 0u, before);
        if (before < budget && total > 0u && total <= 0x00100000u) {
            g_dst1.InterlockedAdd(0u, total, before);
            all_fit = (before < budget) && (total <= budget - before);
        } else if (before < budget && total == 0u) {
            all_fit = true;
        } else {
            while (before < budget) {
                uint next = before;
                all_fit = total <= budget - before;
                if (all_fit) {
                    next = before + total;
                } else {
                    for (uint j = 0u; j < n; ++j) {
                        uint c = wg_clamp_costs[j];
                        if (c > 0u && next < budget) {
                            next = (budget - next <= c) ? budget : (next + c);
                        }
                    }
                }
                if (next == before) break;
                uint prev = 0u;
                g_dst1.InterlockedCompareExchange(0u, before, next, prev);
                if (prev == before) break;
                before = prev;
            }
        }
        if (all_fit && before < budget) {
            wg_clamp_all_fit = 1u;
        } else {
            uint at = before;
            for (uint k = 0u; k < n; ++k) {
                uint c = wg_clamp_costs[k];
                uint fit = 1u;
                if (c > 0u) {
                    fit = (at < budget && budget - at >= c) ? 1u : 0u;
                    at = (at >= budget || budget - at <= c) ? budget : (at + c);
                }
                wg_clamp_fits[k] = fit;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (!active) return;
    bool over = (wg_clamp_all_fit == 0u) && (wg_clamp_fits[gi] == 0u);
    if (rec.kind <= 1u) {
        if (over) {
            draw_counts = uint2(0u, 0u);
        }
        g_dst0.Store2(dst_at * 4u, draw_counts);
        for (uint off = 2u; off < stride_words; ++off) {
            g_dst0.Store((dst_at + off) * 4u, g_src0.Load((src_at + off) * 4u));
        }
    } else {
        if (over) {
            groups = uint3(0u, 0u, 0u);
        }
        if (split) {
            for (uint p = 0u; p < WG_SPLIT; ++p) {
                uint lo = p * WG_PART;
                uint x = groups.x > lo ? min(groups.x - lo, WG_PART) : 0u;
                g_dst0.Store3((dst_at + p * 3u) * 4u, uint3(x, groups.y, groups.z));
            }
            return;
        }
        g_dst0.Store3(dst_at * 4u, groups);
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
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(1, 1, 1)]
void CullMeshBridgeNode(DispatchNodeInputRecord<CullMeshRecord> input)
{
    CullMeshRecord rec = input.Get();
    uint max_mesh_1d = max(rec.max_mesh_1d, WG_PART);
    uint count = rec.meshlet_count;
    if ((rec.flags & 1u) != 0u) {
        count = (rec.src_offset_dw <= 0x3FFFFFFFu) ? g_src0.Load(rec.src_offset_dw * 4u) : 0u;
    }
    if (count > max_mesh_1d) count = 0u;
    if (rec.dst_offset_dw <= 0x3FFFFFFDu) {
        g_dst0.Store3(rec.dst_offset_dw * 4u, uint3(count, 1u, 1u));
    }
}

struct RtBatchRecord {
    uint3 dispatch_grid : SV_DispatchGrid;
    uint item_count;
    uint item_offset_bytes;
    uint kind;
    uint flags;
    uint chain_offset_bytes;
};

struct RtStageDesc {
    uint3 dispatch_grid;
    uint item_count;
    uint item_offset_bytes;
    uint kind;
    uint flags;
    uint chain_offset_bytes;
};

struct RtPrepEntryRecord {
    uint flags;
    uint3 _pad;
    RtStageDesc decode;
    RtStageDesc positions;
    RtStageDesc triangles;
};

RtBatchRecord wg_stage_to_batch(RtStageDesc s) {
    RtBatchRecord b;
    b.dispatch_grid = uint3(clamp(s.dispatch_grid.x, 1u, WG_PART), 1u, 1u);
    b.item_count = s.item_count;
    b.item_offset_bytes = s.item_offset_bytes;
    b.kind = s.kind;
    b.flags = s.flags;
    b.chain_offset_bytes = s.chain_offset_bytes;
    return b;
}

RtBatchRecord wg_load_chained_batch(uint byte_off) {
    uint4 r0 = g_src0.Load4(byte_off);
    uint4 r1 = g_src0.Load4(byte_off + 16u);
    RtBatchRecord b;
    b.dispatch_grid = uint3(clamp(r0.x, 1u, WG_PART), 1u, 1u);
    b.item_count = r0.w;
    b.item_offset_bytes = r1.x;
    b.kind = r1.y;
    b.flags = r1.z;
    b.chain_offset_bytes = r1.w;
    return b;
}

// Thread-launch fan-out entry for RT BLAS preparation. Emits any combination of
// `RtDecodeNode`, `RtPositionsNode`, and `RtTrianglesNode` via `[NodeOutput]`
// edges in a single GPU-driven `DispatchGraph` (and acts as a zero-memory no-op
// when `flags == 0` for one-shot backing-memory initialization).
[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("thread")]
void RtPrepEntryNode(
    ThreadNodeInputRecord<RtPrepEntryRecord> input,
    [MaxRecords(1)] [NodeId("RtDecodeNode")] NodeOutput<RtBatchRecord> decode_out,
    [MaxRecords(1)] [NodeId("RtPositionsNode")] NodeOutput<RtBatchRecord> positions_out,
    [MaxRecords(1)] [NodeId("RtTrianglesNode")] NodeOutput<RtBatchRecord> triangles_out)
{
    RtPrepEntryRecord rec = input.Get();
    bool emit_dec = (rec.flags & RT_PREP_FLAG_DECODE) != 0u
        && rec.decode.item_count > 0u
        && rec.decode.dispatch_grid.x > 0u;
    bool emit_pos = (rec.flags & RT_PREP_FLAG_POSITIONS) != 0u
        && rec.positions.item_count > 0u
        && rec.positions.dispatch_grid.x > 0u;
    bool emit_tri = (rec.flags & RT_PREP_FLAG_TRIANGLES) != 0u
        && rec.triangles.item_count > 0u
        && rec.triangles.dispatch_grid.x > 0u;

    ThreadNodeOutputRecords<RtBatchRecord> dec_r = decode_out.GetThreadNodeOutputRecords(emit_dec ? 1u : 0u);
    if (emit_dec) {
        dec_r.Get() = wg_stage_to_batch(rec.decode);
    }
    dec_r.OutputComplete();

    ThreadNodeOutputRecords<RtBatchRecord> pos_r = positions_out.GetThreadNodeOutputRecords(emit_pos ? 1u : 0u);
    if (emit_pos) {
        pos_r.Get() = wg_stage_to_batch(rec.positions);
    }
    pos_r.OutputComplete();

    ThreadNodeOutputRecords<RtBatchRecord> tri_r = triangles_out.GetThreadNodeOutputRecords(emit_tri ? 1u : 0u);
    if (emit_tri) {
        tri_r.Get() = wg_stage_to_batch(rec.triangles);
    }
    tri_r.OutputComplete();
}

uint wg_u16at(uint o, uint bias, uint src_bytes) {
    if (o > src_bytes || src_bytes - o < 2u) return 0u;
    uint a = bias + o;
    uint w = g_src1.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

uint3 wg_corners(uint t, uint triangles, uint bias, uint limit, uint first, uint words, uint blocks, uint swap, uint src_bytes) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    uint tri_off = 4u * t;
    if (src_bytes - first < tri_off + 4u) return uint3(0u, 0u, 0u);
    uint tri = g_src1.Load(bias + first + tri_off);
    uint mid = tri >> 21u;
    if (mid >= blocks || 12u + 16u * mid + 8u > src_bytes) return uint3(0u, 0u, 0u);
    uint2 rec = g_src1.Load2(bias + 12u + 16u * mid);
    uint base = (((rec.x >> 14u) & 1u) << 16u) | (rec.y & 0xFFFFu);
    uint words_bytes = 4u * words;
    if (src_bytes - first < words_bytes) return uint3(0u, 0u, 0u);
    uint at = first + words_bytes;
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7u) & 0x7Fu;
    uint c2 = (tri >> 14u) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint3 v = uint3(
        wg_u16at(at + 2u * (base + c0), bias, src_bytes),
        wg_u16at(at + 2u * (base + c1), bias, src_bytes),
        wg_u16at(at + 2u * (base + c2), bias, src_bytes)
    );
    if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) return uint3(0u, 0u, 0u);
    return v;
}

// Console packed index format 53 -> R16_UINT (matches `rt::megakernel::DECODE_MEGA`).
// Every destination range in `rt.rs` is allocated with `decoded_indices(triangles) =
// (ceil(triangles / 2) * 12).next_multiple_of(256)`, so writing 12 bytes per triangle
// pair (with trailing triangle `(0, 0, 0)` when `triangles` is odd or on invalid header)
// matches `DECODE_MEGA` bit-for-bit and never writes past the allocated slice.
[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtDecodeNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    [MaxRecords(1)] [NodeId("RtTrianglesNode")] NodeOutput<RtBatchRecord> triangles_out,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    if (rec.item_count > 0u) {
        uint g = gid.x;
        uint lo = 0u;
        uint hi = rec.item_count - 1u;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1u;
            uint end_g = g_src0.Load(rec.item_offset_bytes + 32u * mid + 24u);
            if (g < end_g) hi = mid; else lo = mid + 1u;
        }
        uint4 w0 = g_src0.Load4(rec.item_offset_bytes + 32u * lo);
        uint4 w1 = g_src0.Load4(rec.item_offset_bytes + 32u * lo + 16u);
        if (g >= w1.y && g < w1.z) {
            uint triangles = w0.x;
            uint mode = w0.y;
            uint bias = w0.z;
            uint limit = w0.w;
            uint dst_offset = w1.x;
            uint p = (g - w1.y) * 64u + gtid.x;
            if (2u * p < triangles) {
                uint swap = mode >> 31u;
                uint src_bytes = mode & 0x7FFFFFFCu;
                uint3 packed = uint3(0u, 0u, 0u);
                if (src_bytes >= 12u) {
                    uint blocks = g_src1.Load(bias) & 0x1FFFFu;
                    uint words = g_src1.Load(bias + 4u);
                    if (blocks != 0u && words <= 0x1FFFFFFFu) {
                        uint first = 12u + 16u * blocks;
                        if (first <= src_bytes) {
                            uint3 a = wg_corners(2u * p, triangles, bias, limit, first, words, blocks, swap, src_bytes);
                            uint3 b = wg_corners(2u * p + 1u, triangles, bias, limit, first, words, blocks, swap, src_bytes);
                            packed = uint3(a.x | (a.y << 16u), a.z | (b.x << 16u), b.y | (b.z << 16u));
                        }
                    }
                }
                g_dst0.Store3(dst_offset + 12u * p, packed);
            }
        }
    }

    // Optional single-group handoff to `RtTrianglesNode` when caller guarantees
    // all triangle-copy SRV inputs (`g_src1..g_src3`) are already readable and
    // do not alias `g_dst0`.
    bool emit_tri = (rec.flags & RT_BATCH_FLAG_CHAIN_TRIANGLES) != 0u
        && rec.dispatch_grid.x == 1u
        && gid.x == 0u;
    if (emit_tri) {
        Barrier(UAV_MEMORY, DEVICE_SCOPE | GROUP_SYNC);
    }
    GroupNodeOutputRecords<RtBatchRecord> tri_r =
        triangles_out.GetGroupNodeOutputRecords(emit_tri ? 1u : 0u);
    if (emit_tri && gtid.x == 0u) {
        tri_r.Get() = wg_load_chained_batch(rec.chain_offset_bytes);
    }
    tri_r.OutputComplete();
}

// Console quantised vertex format 16 -> R32G32B32_FLOAT (matches `rt::megakernel::POSITIONS_MEGA`).
// 32-byte header at `bias`: float3 offset (+0), mode uint (+12), float3 scale (+16), pad (+28).
[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtPositionsNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    [MaxRecords(1)] [NodeId("RtTrianglesNode")] NodeOutput<RtBatchRecord> triangles_out,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    if (rec.item_count > 0u) {
        uint g = gid.x;
        uint lo = 0u;
        uint hi = rec.item_count - 1u;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1u;
            uint end_g = g_src0.Load(rec.item_offset_bytes + 32u * mid + 24u);
            if (g < end_g) hi = mid; else lo = mid + 1u;
        }
        uint4 w0 = g_src0.Load4(rec.item_offset_bytes + 32u * lo);
        uint4 w1 = g_src0.Load4(rec.item_offset_bytes + 32u * lo + 16u);
        if (g >= w1.y && g < w1.z) {
            uint vertices = w0.x;
            uint stride = w0.y;
            uint bias = w0.z;
            uint sanitize = w0.w;
            uint dst_offset = w1.x;
            uint v = (g - w1.y) * 64u + gtid.x;
            if (v < vertices) {
                uint4 head = g_src1.Load4(bias);
                float3 offset = asfloat(head.xyz);
                float3 scale = asfloat(g_src1.Load3(bias + 16u));
                uint2 d = g_src1.Load2(bias + 32u + stride * v);
                float3 q = float3(
                    float(d.x >> 8u),
                    float(((d.y & 0xFFFFu) << 8u) | (d.x & 0xFFu)),
                    float(d.y >> 16u)
                );
                float3 p = q * scale + offset;
                float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
                uint3 u = asuint(o);
                if (any((u & 0x7F800000u) == 0x7F800000u)) {
                    u = uint3(0x7FC00000u, 0u, 0u);
                } else if (sanitize != 0u) {
                    uint3 m = u & 0x7FFFFFFFu;
                    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
                        u = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
                    }
                }
                g_dst0.Store3(dst_offset + 12u * v, u);
            }
        }
    }

    bool emit_tri = (rec.flags & RT_BATCH_FLAG_CHAIN_TRIANGLES) != 0u
        && rec.dispatch_grid.x == 1u
        && gid.x == 0u;
    if (emit_tri) {
        Barrier(UAV_MEMORY, DEVICE_SCOPE | GROUP_SYNC);
    }
    GroupNodeOutputRecords<RtBatchRecord> tri_r =
        triangles_out.GetGroupNodeOutputRecords(emit_tri ? 1u : 0u);
    if (emit_tri && gtid.x == 0u) {
        tri_r.Get() = wg_load_chained_batch(rec.chain_offset_bytes);
    }
    tri_r.OutputComplete();
}

uint wg_byte_at(uint a) { return (g_src1.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }

uint3 wg_halves3(uint a) {
    uint2 w = g_src1.Load2(a & ~3u);
    if ((a & 2u) == 0u) return uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu);
    return uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
}

uint2 wg_halves2(uint a) {
    if ((a & 2u) == 0u) { uint w = g_src1.Load(a); return uint2(w & 0xFFFFu, w >> 16u); }
    uint2 w = g_src1.Load2(a & ~3u);
    return uint2(w.x >> 16u, w.y & 0xFFFFu);
}

uint3 wg_bytes3(uint a) {
    uint r = a & 3u;
    if (r <= 1u) {
        uint w = g_src1.Load(a & ~3u) >> (r * 8u);
        return uint3(w & 0xFFu, (w >> 8u) & 0xFFu, (w >> 16u) & 0xFFu);
    }
    return uint3(wg_byte_at(a), wg_byte_at(a + 1u), wg_byte_at(a + 2u));
}

float wg_unorm16(uint h) { return float(h) * (1.0f / 65535.0f); }
float wg_snorm16(uint h) { return max(float(asint(h << 16u) >> 16) * (1.0f / 32767.0f), -1.0f); }
float wg_unorm8(uint b) { return float(b) * (1.0f / 255.0f); }
float wg_snorm8(uint b) { return max(float(asint(b << 24u) >> 24) * (1.0f / 127.0f), -1.0f); }

// All 12 DXGI_FORMATs matching `rt::megakernel::TRIANGLES_MEGA` (`vertex_at`).
float3 wg_vertex_pos(uint v, uint fmt, uint stride, uint vertices, uint vbias) {
    if (vertices == 0u) return float3(0.0f, 0.0f, 0.0f);
    uint a = vbias + stride * min(v, vertices - 1u);
    if (fmt == 6u) return asfloat(g_src1.Load3(a));
    if (fmt == 10u) return f16tof32(wg_halves3(a));
    if (fmt == 34u) return float3(f16tof32(wg_halves2(a)), 0.0f);
    if (fmt == 13u) { uint3 h = wg_halves3(a); return float3(wg_snorm16(h.x), wg_snorm16(h.y), wg_snorm16(h.z)); }
    if (fmt == 37u) { uint2 h = wg_halves2(a); return float3(wg_snorm16(h.x), wg_snorm16(h.y), 0.0f); }
    if (fmt == 11u) { uint3 h = wg_halves3(a); return float3(wg_unorm16(h.x), wg_unorm16(h.y), wg_unorm16(h.z)); }
    if (fmt == 35u) { uint2 h = wg_halves2(a); return float3(wg_unorm16(h.x), wg_unorm16(h.y), 0.0f); }
    if (fmt == 24u) {
        uint w = g_src1.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10u) & 0x3FFu), float((w >> 20u) & 0x3FFu)) * (1.0f / 1023.0f);
    }
    if (fmt == 28u) { uint3 b = wg_bytes3(a); return float3(wg_unorm8(b.x), wg_unorm8(b.y), wg_unorm8(b.z)); }
    if (fmt == 31u) { uint3 b = wg_bytes3(a); return float3(wg_snorm8(b.x), wg_snorm8(b.y), wg_snorm8(b.z)); }
    if (fmt == 49u) return float3(wg_unorm8(wg_byte_at(a)), wg_unorm8(wg_byte_at(a + 1u)), 0.0f);
    if (fmt == 51u) return float3(wg_snorm8(wg_byte_at(a)), wg_snorm8(wg_byte_at(a + 1u)), 0.0f);
    return float3(0.0f, 0.0f, 0.0f);
}

uint3 wg_tri_indices(uint t, uint index_size, uint ibias) {
    uint k = 3u * t;
    if (index_size == 0u) return uint3(k, k + 1u, k + 2u);
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        uint2 w = g_src2.Load2(a & ~3u);
        if ((a & 2u) == 0u) return uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu);
        return uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
    }
    return g_src2.Load3(ibias + 4u * k);
}

float3 wg_placed(float3 p, uint transform, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

[Shader("node")]
[NodeIsProgramEntry]
[NodeLaunch("broadcasting")]
[NodeMaxDispatchGrid(65535, 1, 1)]
[NumThreads(64, 1, 1)]
void RtTrianglesNode(
    DispatchNodeInputRecord<RtBatchRecord> input,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    RtBatchRecord rec = input.Get();
    if (rec.item_count == 0u) return;
    uint g = gid.x;
    uint lo = 0u;
    uint hi = rec.item_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint end_g = g_src0.Load(rec.item_offset_bytes + 64u * mid + 56u);
        if (g < end_g) hi = mid; else lo = mid + 1u;
    }
    uint base = rec.item_offset_bytes + 64u * lo;
    uint4 w0 = g_src0.Load4(base);
    uint4 w1 = g_src0.Load4(base + 16u);
    uint4 w2 = g_src0.Load4(base + 32u);
    uint4 w3 = g_src0.Load4(base + 48u);
    if (g < w3.y || g >= w3.z) return;
    uint triangles = w0.x;
    uint first = w0.y;
    uint geometry = w0.z;
    uint geometries = w0.w;
    uint format = w1.x;
    uint stride = w1.y;
    uint vertices = w1.z;
    uint vbias = w1.w;
    uint index_size = w2.x;
    uint ibias = w2.y;
    uint transform = w2.z;
    uint tbias = w2.w;
    uint uav_offset = w3.x;
    uint local_tid = (g - w3.y) * 64u + gtid.x;
    uint threads = w3.w;

    if (local_tid == 0u) {
        if (geometry == 0u) g_dst0.Store(uav_offset, geometries);
        g_dst0.Store(uav_offset + 4u + 4u * geometry, first);
        if (geometry + 1u == geometries) g_dst0.Store(uav_offset + 8u + 4u * geometry, first + triangles);
    }
    if (threads == 0u) return;
    float4 r0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 r2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (transform != 0u) {
        r0 = asfloat(g_src3.Load4(tbias));
        r1 = asfloat(g_src3.Load4(tbias + 16u));
        r2 = asfloat(g_src3.Load4(tbias + 32u));
    }
    uint area = uav_offset + 4u * (geometries + 2u);
    for (uint t = local_tid; t < triangles; t += threads) {
        uint3 idx = wg_tri_indices(t, index_size, ibias);
        float3 p0 = wg_placed(wg_vertex_pos(idx.x, format, stride, vertices, vbias), transform, r0, r1, r2);
        float3 p1 = wg_placed(wg_vertex_pos(idx.y, format, stride, vertices, vbias), transform, r0, r1, r2);
        float3 p2 = wg_placed(wg_vertex_pos(idx.z, format, stride, vertices, vbias), transform, r0, r1, r2);
        uint out_at = area + 36u * (first + t);
        g_dst0.Store3(out_at, asuint(p0));
        g_dst0.Store3(out_at + 12u, asuint(p1));
        g_dst0.Store3(out_at + 24u, asuint(p2));
    }
}
