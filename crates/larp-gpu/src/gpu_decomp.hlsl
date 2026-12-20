// Batched D3D12 Async Compute decompression shader (SM 6.6, cs_6_6).
//
// Dispatched with 1 threadgroup (64 lanes) per independent compressed block job.
// Supports three deterministic codecs mirrored bit-for-bit in `gpu_decomp.rs`:
//   0 = CODEC_RAW_COPY     (parallel 64-lane word copy + tail bytes)
//   1 = CODEC_LZ_BLOCK     (LZ4-style block stream: token, varlen ext, u16 offset)
//   2 = CODEC_BCPACK_TILE  (tiled BC1/4 8B or BC2/3/5/6H/7 16B block unpack)
//
// Malformed inputs or length mismatches record `STATUS_ERROR` (0xFFFFFFFF) in
// `Status[job_idx]` without out-of-bounds UAV writes.

struct DecompJob {
    uint src_offset;
    uint src_len;
    uint dst_offset;
    uint dst_len;
    uint codec;
    uint flags;
    uint seed;
    uint reserved;
};

cbuffer Params : register(b0) {
    uint g_job_count;
    uint g_mode_flags;
};

StructuredBuffer<DecompJob> g_jobs : register(t0);
ByteAddressBuffer g_src : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWStructuredBuffer<uint> g_status : register(u1);

static const uint CODEC_RAW_COPY = 0u;
static const uint CODEC_LZ_BLOCK = 1u;
static const uint CODEC_BCPACK_TILE = 2u;
static const uint STATUS_ERROR = 0xFFFFFFFFu;
static const uint BCPACK_FLAG_16B = 1u;

uint load_u8(uint addr) {
    uint word = g_src.Load(addr & ~3u);
    return (word >> ((addr & 3u) * 8u)) & 0xFFu;
}

void store_u8_accum(uint base_off, uint pos, uint b, inout uint cur_word, inout bool has_word, inout uint cur_word_idx) {
    uint word_idx = pos >> 2;
    uint shift = (pos & 3u) * 8u;
    if (has_word && word_idx != cur_word_idx) {
        g_dst.Store(base_off + (cur_word_idx << 2), cur_word);
        cur_word = 0u;
    }
    has_word = true;
    cur_word_idx = word_idx;
    cur_word |= (b & 0xFFu) << shift;
}

uint load_dst_u8_or_accum(uint base_off, uint pos, uint cur_word, bool has_word, uint cur_word_idx) {
    uint word_idx = pos >> 2;
    uint shift = (pos & 3u) * 8u;
    uint word = (has_word && word_idx == cur_word_idx)
        ? cur_word
        : g_dst.Load(base_off + (word_idx << 2));
    return (word >> shift) & 0xFFu;
}

void flush_word(uint base_off, uint cur_word, bool has_word, uint cur_word_idx) {
    if (has_word) {
        g_dst.Store(base_off + (cur_word_idx << 2), cur_word);
    }
}

uint decode_raw_copy(DecompJob job, uint lane) {
    if (job.src_len != job.dst_len) {
        return STATUS_ERROR;
    }
    uint full_words = job.src_len >> 2;
    for (uint w = lane; w < full_words; w += 64u) {
        uint off = w << 2;
        g_dst.Store(job.dst_offset + off, g_src.Load(job.src_offset + off));
    }
    uint tail = job.src_len & 3u;
    if (lane == 0u && tail != 0u) {
        uint off = full_words << 2;
        uint packed = 0u;
        for (uint i = 0u; i < tail; ++i) {
            packed |= load_u8(job.src_offset + off + i) << (i * 8u);
        }
        g_dst.Store(job.dst_offset + off, packed);
    }
    return job.dst_len;
}

uint decode_lz_block(DecompJob job) {
    uint sp = 0u;
    uint dp = 0u;
    uint cur_word = 0u;
    bool has_word = false;
    uint cur_word_idx = 0u;

    while (sp < job.src_len) {
        uint token = load_u8(job.src_offset + sp);
        sp += 1u;

        uint lit_len = token >> 4;
        if (lit_len == 15u) {
            uint ext = 255u;
            while (ext == 255u) {
                if (sp >= job.src_len) {
                    flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
                    return STATUS_ERROR;
                }
                ext = load_u8(job.src_offset + sp);
                sp += 1u;
                if (lit_len > 0xFFFFFF00u) {
                    return STATUS_ERROR;
                }
                lit_len += ext;
            }
        }
        if (sp + lit_len > job.src_len || dp + lit_len > job.dst_len) {
            flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
            return STATUS_ERROR;
        }
        for (uint i = 0u; i < lit_len; ++i) {
            uint b = load_u8(job.src_offset + sp + i);
            store_u8_accum(job.dst_offset, dp + i, b, cur_word, has_word, cur_word_idx);
        }
        sp += lit_len;
        dp += lit_len;

        if (sp == job.src_len) {
            break;
        }
        if (sp + 2u > job.src_len) {
            flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
            return STATUS_ERROR;
        }
        uint lo = load_u8(job.src_offset + sp);
        uint hi = load_u8(job.src_offset + sp + 1u);
        sp += 2u;
        uint offset = lo | (hi << 8);
        if (offset == 0u || offset > dp) {
            flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
            return STATUS_ERROR;
        }

        uint match_len = (token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            uint ext = 255u;
            while (ext == 255u) {
                if (sp >= job.src_len) {
                    flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
                    return STATUS_ERROR;
                }
                ext = load_u8(job.src_offset + sp);
                sp += 1u;
                if (match_len > 0xFFFFFF00u) {
                    return STATUS_ERROR;
                }
                match_len += ext;
            }
        }
        if (dp + match_len > job.dst_len) {
            flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
            return STATUS_ERROR;
        }
        for (uint m = 0u; m < match_len; ++m) {
            uint ref_b = load_dst_u8_or_accum(job.dst_offset, dp - offset, cur_word, has_word, cur_word_idx);
            store_u8_accum(job.dst_offset, dp, ref_b, cur_word, has_word, cur_word_idx);
            dp += 1u;
        }
    }
    flush_word(job.dst_offset, cur_word, has_word, cur_word_idx);
    return dp;
}

groupshared uint s_mode[64];
groupshared uint s_lit_idx[64];
groupshared uint s_prev_idx[64];
groupshared uint s_tile_lit_cursor;
groupshared uint s_tile_error;
groupshared uint4 s_prev_block;

uint decode_bcpack_tile(DecompJob job, uint lane) {
    uint stride = (job.flags & BCPACK_FLAG_16B) != 0u ? 16u : 8u;
    if (job.src_len < 4u) {
        return STATUS_ERROR;
    }
    uint block_count = g_src.Load(job.src_offset);
    uint expected_dst = block_count * stride;
    if (block_count == 0u || (expected_dst / stride) != block_count || expected_dst != job.dst_len) {
        return STATUS_ERROR;
    }
    uint modes_off = 4u;
    uint payload_off = (modes_off + block_count + 3u) & ~3u;
    if (payload_off > job.src_len) {
        return STATUS_ERROR;
    }

    if (lane == 0u) {
        s_tile_lit_cursor = 0u;
        s_tile_error = 0u;
        s_prev_block = uint4(0u, 0u, 0u, 0u);
    }
    GroupMemoryBarrierWithGroupSync();

    uint total_tiles = (block_count + 63u) >> 6;
    for (uint tile = 0u; tile < total_tiles; ++tile) {
        uint base_blk = tile << 6;
        uint count = min(64u, block_count - base_blk);

        if (lane == 0u) {
            uint cursor = s_tile_lit_cursor;
            uint last_src = 0xFFFFFFFFu;
            for (uint i = 0u; i < count; ++i) {
                uint mode = load_u8(job.src_offset + modes_off + base_blk + i);
                s_mode[i] = mode;
                if (mode == 0u) {
                    s_lit_idx[i] = cursor;
                    s_prev_idx[i] = cursor;
                    last_src = cursor;
                    cursor += 1u;
                } else if (mode == 1u) {
                    s_lit_idx[i] = 0u;
                    s_prev_idx[i] = last_src;
                } else if (mode == 2u) {
                    s_lit_idx[i] = 0u;
                    s_prev_idx[i] = 0xFFFFFFFEu;
                    last_src = 0xFFFFFFFEu;
                } else {
                    s_tile_error = 1u;
                    break;
                }
            }
            if (payload_off + cursor * stride > job.src_len) {
                s_tile_error = 1u;
            }
            s_tile_lit_cursor = cursor;
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_tile_error != 0u) {
            return STATUS_ERROR;
        }

        if (lane < count) {
            uint mode = s_mode[lane];
            uint dst_addr = job.dst_offset + (base_blk + lane) * stride;
            uint4 val = uint4(0u, 0u, 0u, 0u);
            if (mode == 0u) {
                uint src_addr = job.src_offset + payload_off + s_lit_idx[lane] * stride;
                if (stride == 16u) {
                    val = g_src.Load4(src_addr);
                } else {
                    val.xy = g_src.Load2(src_addr);
                }
            } else if (mode == 1u) {
                uint ref_idx = s_prev_idx[lane];
                if (ref_idx == 0xFFFFFFFFu) {
                    val = s_prev_block;
                } else if (ref_idx != 0xFFFFFFFEu) {
                    uint src_addr = job.src_offset + payload_off + ref_idx * stride;
                    if (stride == 16u) {
                        val = g_src.Load4(src_addr);
                    } else {
                        val.xy = g_src.Load2(src_addr);
                    }
                }
            }
            if (stride == 16u) {
                g_dst.Store4(dst_addr, val);
            } else {
                g_dst.Store2(dst_addr, val.xy);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (lane == 0u && count > 0u) {
            uint last = count - 1u;
            uint last_addr = job.dst_offset + (base_blk + last) * stride;
            if (stride == 16u) {
                s_prev_block = g_dst.Load4(last_addr);
            } else {
                uint2 p = g_dst.Load2(last_addr);
                s_prev_block = uint4(p.x, p.y, 0u, 0u);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return job.dst_len;
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint job_idx = gid.x;
    if (job_idx >= g_job_count) {
        return;
    }
    DecompJob job = g_jobs[job_idx];
    if ((job.src_offset & 3u) != 0u || (job.dst_offset & 3u) != 0u) {
        if (gtid.x == 0u) {
            g_status[job_idx] = STATUS_ERROR;
        }
        return;
    }

    uint written = STATUS_ERROR;
    if (job.codec == CODEC_RAW_COPY) {
        written = decode_raw_copy(job, gtid.x);
    } else if (job.codec == CODEC_LZ_BLOCK) {
        if (gtid.x == 0u) {
            written = decode_lz_block(job);
        }
    } else if (job.codec == CODEC_BCPACK_TILE) {
        written = decode_bcpack_tile(job, gtid.x);
    }

    if (gtid.x == 0u) {
        g_status[job_idx] = written;
    }
}
