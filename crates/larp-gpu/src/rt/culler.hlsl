// V6-E4 -- Upstream Retained SoA RT Instance Frustum + Distance Compute Culler.
//
// SM 5.1 compatible (`D3DCompile(..., "main", "cs_5_1")` and DXC SM 6.x).
// Root signature (`CULLER_ROOT`, 60 DWORDs total <= 64 DWORD D3D12 limit):
//   - b0: 48 32-bit root constants (`CullerConstants` in `scene_graph.rs`)
//   - t0: `soa_arena`   (dense SoA columns laid out by `SoaGpuLayout`)
//   - t1: `blas_table`  (optional open-addressed `(guest_va, host_va)` table; dummy OK when bit 3 == 0)
//   - t2: `blas_copies` (optional position-pool copy offsets aligned with `t1`; dummy OK when bit 3 == 0)
//   - u0: `out_descs`   (compacted 64-byte `D3D12_RAYTRACING_INSTANCE_DESC` array)
//   - u1: `out_counters` (`[emitted, missed, culled, overflow]`, caller clears 4 uints to 0 per dispatch)
//   - u2: `out_copies`  (optional compacted position-pool `copy_offset` dwords when bit 2 == 1)
//
// NOTE: `out_counters[0]` counts all survivors across threadgroups; consumers feeding an
// indirect TLAS build MUST clamp `min(out_counters[0], max_out)` (overflows add to `[3]`).
//
// `cull_flags` bits (must match `CULL_FLAG_*` in `scene_graph.rs`):
//   bit 0 (1):  frustum cull against `planes[6]` (`dot(n, p) + d >= 0` inward)
//   bit 1 (2):  squared-distance cull from `cam_dist.xyz` to closest AABB point <= `cam_dist.w`
//   bit 2 (4):  write compacted `copy_offset` dwords to `out_copies` (`u2`)
//   bit 3 (8):  resolve `blas` via `blas_table` (`t1`) / `blas_copies` (`t2`)
//   bit 4 (16): skip instances with zero BLAS VA
//   bit 5 (32): skip instances with zero `InstanceMask` (`(id_mask >> 24) == 0`)
//   bit 6 (64): preserve exact slot order (`out_idx = i`); inactive/culled/non-finite slots
//               emit zeroed transforms with `InstanceMask = 0` and zero BLAS VA for fixed-NumDescs TLAS builds.

cbuffer C : register(b0) {
    uint count;         // dword  0: slot high-water mark (`RetainedSoaScene::slot_len()`)
    uint cull_flags;    // dword  1: CULL_FLAG_* bitmask
    uint table_mask;    // dword  2: power-of-2 - 1 mask for `blas_table`
    uint max_out;       // dword  3: capacity in instances of `out_descs` / `out_copies`
    uint off_min_x;     // dword  4: byte offset to float[cap] min_x
    uint off_min_y;     // dword  5: byte offset to float[cap] min_y
    uint off_min_z;     // dword  6: byte offset to float[cap] min_z
    uint off_max_x;     // dword  7: byte offset to float[cap] max_x
    uint off_max_y;     // dword  8: byte offset to float[cap] max_y
    uint off_max_z;     // dword  9: byte offset to float[cap] max_z
    uint off_row0;      // dword 10: byte offset to float4[cap] row0
    uint off_row1;      // dword 11: byte offset to float4[cap] row1
    uint off_row2;      // dword 12: byte offset to float4[cap] row2
    uint off_blas;      // dword 13: byte offset to uint2[cap] blas_gpu_va
    uint off_id_mask;   // dword 14: byte offset to uint[cap] instance_id_mask
    uint off_flags_sbt; // dword 15: byte offset to uint[cap] flags_sbt
    uint off_copy_off;  // dword 16: byte offset to uint[cap] copy_offset
    uint off_alive;     // dword 17: byte offset to uint[ceil(cap/32)] alive_bits
    uint _pad0;         // dword 18: 16-byte register alignment before `planes[0]`
    uint _pad1;         // dword 19: 16-byte register alignment before `planes[0]`
    float4 planes[6];   // dwords 20..44: (nx, ny, nz, d)
    float4 cam_dist;    // dwords 44..48: (cam_x, cam_y, cam_z, max_dist_sq)
};

ByteAddressBuffer soa_arena : register(t0);
ByteAddressBuffer blas_table : register(t1);
ByteAddressBuffer blas_copies : register(t2);
RWByteAddressBuffer out_descs : register(u0);
RWStructuredBuffer<uint> out_counters : register(u1);
RWByteAddressBuffer out_copies : register(u2);

// Bit-identical to `rt_hash_mix` in `rt.rs` and `rt_hash` in `INSTANCES`.
uint rt_hash(uint2 k) {
    uint h = ((k.x >> 8u) + (k.y << 24u)) ^ (k.y * 0x9E3779B1u);
    h ^= h >> 16u;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13u;
    h *= 0xC2B2AE35u;
    h ^= h >> 16u;
    return h;
}

groupshared uint gs_scan[64];
groupshared uint gs_miss[64];
groupshared uint gs_group_base;

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    uint i = dtid.x;
    bool preserve_order = (cull_flags & 64u) != 0u;
    bool keep = false;
    bool missed = false;
    uint4 d0 = uint4(0u, 0u, 0u, 0u);
    uint4 d1 = uint4(0u, 0u, 0u, 0u);
    uint4 d2 = uint4(0u, 0u, 0u, 0u);
    uint4 d3 = uint4(0u, 0u, 0u, 0u);
    uint inactive_id = 0u;
    uint inactive_flags_sbt = 0u;
    uint copy_off = 0xFFFFFFFFu;

    if (i < count) {
        uint alive_word = soa_arena.Load(off_alive + 4u * (i >> 5u));
        bool valid = ((alive_word >> (i & 31u)) & 1u) != 0u;

        uint2 blas = uint2(0u, 0u);
        uint id_mask = 0u;
        if (preserve_order) {
            inactive_id = soa_arena.Load(off_id_mask + 4u * i) & 0x00FFFFFFu;
            inactive_flags_sbt = soa_arena.Load(off_flags_sbt + 4u * i) & 0x0FFFFFFFu;
        }
        if (valid) {
            blas = soa_arena.Load2(off_blas + 8u * i);
            if ((cull_flags & 16u) != 0u && blas.x == 0u && blas.y == 0u) {
                valid = false;
            }
        }
        if (valid) {
            id_mask = soa_arena.Load(off_id_mask + 4u * i);
            if ((cull_flags & 32u) != 0u && (id_mask >> 24u) == 0u) {
                valid = false;
            }
        }
        if (valid) {
            float min_x = asfloat(soa_arena.Load(off_min_x + 4u * i));
            float min_y = asfloat(soa_arena.Load(off_min_y + 4u * i));
            float min_z = asfloat(soa_arena.Load(off_min_z + 4u * i));
            float max_x = asfloat(soa_arena.Load(off_max_x + 4u * i));
            float max_y = asfloat(soa_arena.Load(off_max_y + 4u * i));
            float max_z = asfloat(soa_arena.Load(off_max_z + 4u * i));

            // Reject inverted or NaN AABBs; degenerate point boxes (min == max) pass.
            valid = (min_x <= max_x) && (min_y <= max_y) && (min_z <= max_z);

            if (valid && (cull_flags & 1u) != 0u) {
                [unroll]
                for (uint p = 0u; p < 6u; ++p) {
                    float4 pl = planes[p];
                    float px = (pl.x >= 0.0f) ? max_x : min_x;
                    float py = (pl.y >= 0.0f) ? max_y : min_y;
                    float pz = (pl.z >= 0.0f) ? max_z : min_z;
                    float dist = ((pl.x * px) + (pl.y * py)) + ((pl.z * pz) + pl.w);
                    if (!(dist >= 0.0f)) {
                        valid = false;
                    }
                }
            }
            if (valid && (cull_flags & 2u) != 0u) {
                float tx = (cam_dist.x > min_x) ? cam_dist.x : min_x;
                float cx = (tx < max_x) ? tx : max_x;
                float ty = (cam_dist.y > min_y) ? cam_dist.y : min_y;
                float cy = (ty < max_y) ? ty : max_y;
                float tz = (cam_dist.z > min_z) ? cam_dist.z : min_z;
                float cz = (tz < max_z) ? tz : max_z;
                float dx = cx - cam_dist.x;
                float dy = cy - cam_dist.y;
                float dz = cz - cam_dist.z;
                float dist_sq = (dx * dx) + ((dy * dy) + (dz * dz));
                valid = (dist_sq <= cam_dist.w);
            }
        }
        if (valid) {
            d0 = soa_arena.Load4(off_row0 + 16u * i);
            d1 = soa_arena.Load4(off_row1 + 16u * i);
            d2 = soa_arena.Load4(off_row2 + 16u * i);
            // Bitwise IEEE-754 check (never SM6 isfinite()): reject NaN/Inf and |x| > 1e10
            // (0x501502F9u == asuint(1e10f); NaN/Inf have magnitude >= 0x7F800000u > 0x501502F9u).
            // (`WL-A6`, `66-native-runtime-amd` `d7a9eb80` NR3.)
            uint4 mag_mask = uint4(0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu);
            uint4 max_mag = uint4(0x501502F9u, 0x501502F9u, 0x501502F9u, 0x501502F9u);
            bool xform_ok = !any((d0 & mag_mask) > max_mag)
                && !any((d1 & mag_mask) > max_mag)
                && !any((d2 & mag_mask) > max_mag);
            if (!xform_ok) {
                d0 = uint4(0u, 0u, 0u, 0u);
                d1 = uint4(0u, 0u, 0u, 0u);
                d2 = uint4(0u, 0u, 0u, 0u);
            } else {
                // Keep only the four D3D12_RAYTRACING_INSTANCE_FLAGS bits (drop guest 0xC0).
                uint flags_sbt = soa_arena.Load(off_flags_sbt + 4u * i) & 0x0FFFFFFFu;
                if ((cull_flags & 8u) != 0u && (blas.x != 0u || blas.y != 0u)) {
                    uint slot = rt_hash(blas) & table_mask;
                    bool found = false;
                    uint2 found_gpu = uint2(0u, 0u);
                    for (uint probe = 0u; probe <= table_mask; ++probe) {
                        uint4 entry = blas_table.Load4(16u * slot);
                        if (entry.x == blas.x && entry.y == blas.y) {
                            found = true;
                            found_gpu = entry.zw;
                            break;
                        }
                        if (entry.x == 0u && entry.y == 0u) {
                            break;
                        }
                        slot = (slot + 1u) & table_mask;
                    }
                    if (found) {
                        blas = found_gpu;
                        if ((cull_flags & 4u) != 0u) {
                            copy_off = blas_copies.Load(4u * slot);
                        }
                    } else {
                        id_mask &= 0x00FFFFFFu;
                        blas = uint2(0u, 0u);
                        copy_off = 0xFFFFFFFFu;
                        missed = true;
                    }
                } else if ((cull_flags & 4u) != 0u) {
                    copy_off = soa_arena.Load(off_copy_off + 4u * i);
                }
                if ((cull_flags & 16u) == 0u || (blas.x != 0u || blas.y != 0u)) {
                    d3 = uint4(id_mask, flags_sbt, blas.x, blas.y);
                    keep = true;
                }
            }
        }
    }

    // Group-wide inclusive prefix sum for compacted output index + miss count.
    // Every lane executes all barriers unconditionally (no early return above).
    gs_scan[gtid] = keep ? 1u : 0u;
    gs_miss[gtid] = missed ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 1u; stride < 64u; stride *= 2u) {
        uint add_k = (gtid >= stride) ? gs_scan[gtid - stride] : 0u;
        uint add_m = (gtid >= stride) ? gs_miss[gtid - stride] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gs_scan[gtid] += add_k;
        gs_miss[gtid] += add_m;
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid == 63u) {
        uint group_emitted = gs_scan[63u];
        uint group_missed = gs_miss[63u];
        if (group_emitted > 0u) {
            uint base = 0u;
            InterlockedAdd(out_counters[0], group_emitted, base);
            gs_group_base = base;
        } else {
            gs_group_base = 0u;
        }
        if (group_missed > 0u) {
            uint dummy_m = 0u;
            InterlockedAdd(out_counters[1], group_missed, dummy_m);
        }
        uint group_start = dtid.x - gtid;
        uint valid_lanes = (count > group_start) ? min(64u, count - group_start) : 0u;
        uint group_culled = (valid_lanes >= group_emitted) ? (valid_lanes - group_emitted) : 0u;
        if (group_culled > 0u) {
            uint dummy_c = 0u;
            InterlockedAdd(out_counters[2], group_culled, dummy_c);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (keep) {
        uint out_idx = preserve_order ? i : (gs_group_base + gs_scan[gtid] - 1u);
        if (out_idx < max_out) {
            uint at = 64u * out_idx;
            out_descs.Store4(at, d0);
            out_descs.Store4(at + 16u, d1);
            out_descs.Store4(at + 32u, d2);
            out_descs.Store4(at + 48u, d3);
            if ((cull_flags & 4u) != 0u) {
                out_copies.Store(4u * out_idx, copy_off);
            }
        } else {
            uint dummy_o = 0u;
            InterlockedAdd(out_counters[3], 1u, dummy_o);
        }
    } else if (preserve_order && i < count) {
        if (i < max_out) {
            uint at = 64u * i;
            out_descs.Store4(at, uint4(0u, 0u, 0u, 0u));
            out_descs.Store4(at + 16u, uint4(0u, 0u, 0u, 0u));
            out_descs.Store4(at + 32u, uint4(0u, 0u, 0u, 0u));
            out_descs.Store4(at + 48u, uint4(inactive_id, inactive_flags_sbt, 0u, 0u));
            if ((cull_flags & 4u) != 0u) {
                out_copies.Store(4u * i, 0xFFFFFFFFu);
            }
        } else {
            uint dummy_o = 0u;
            InterlockedAdd(out_counters[3], 1u, dummy_o);
        }
    }
}
