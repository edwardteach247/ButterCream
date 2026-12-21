// Batched D3D12 Async Compute decompression shader (SM 6.6, cs_6_6).
//
// Dispatched with 1 threadgroup (64 lanes) per independent compressed block job.
// Supports four deterministic codecs mirrored bit-for-bit in `gpu_decomp.rs`
// (and `CODEC_XBOX_BCPACK` mirrored bit-for-bit against `larp_formats::bcpack`):
//   0 = CODEC_RAW_COPY     (parallel 64-lane word copy + tail bytes)
//   1 = CODEC_LZ_BLOCK     (LZ4-style block stream: token, varlen ext, u16 offset)
//   2 = CODEC_BCPACK_TILE  (tiled BC1/4 8B or BC2/3/5/6H/7 16B block unpack)
//   3 = CODEC_XBOX_BCPACK  (full Xbox BCPack 12/16-lane rANS + BC1/3/4/5/6H/7 decode)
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
    uint reserved; // scratch byte offset inside g_scratch for CODEC_XBOX_BCPACK
};

cbuffer Params : register(b0) {
    uint g_job_count;
    uint g_mode_flags;
};

StructuredBuffer<DecompJob> g_jobs : register(t0);
ByteAddressBuffer g_src : register(t1);
ByteAddressBuffer g_tables : register(t2);
RWByteAddressBuffer g_dst : register(u0);
RWStructuredBuffer<uint> g_status : register(u1);
RWByteAddressBuffer g_scratch : register(u2);

static const uint CODEC_RAW_COPY = 0u;
static const uint CODEC_LZ_BLOCK = 1u;
static const uint CODEC_BCPACK_TILE = 2u;
static const uint CODEC_XBOX_BCPACK = 3u;
static const uint STATUS_ERROR = 0xFFFFFFFFu;
static const uint BCPACK_FLAG_16B = 1u;

// Pre-packed `bcpack-tables.bin` offsets inside `g_tables` (verified in `gpu_decomp.rs`).
static const uint TBL_FREQ_OFF = 0u;          // 128 * 9 uint32 (4608 B)
static const uint TBL_START_OFF = 4608u;      // 128 * 10 uint32 (5120 B)
static const uint TBL_RANK1_OFF = 9728u;      // 256 B
static const uint TBL_RANK3A_OFF = 9984u;     // 64 B
static const uint TBL_RANK3C_OFF = 10048u;    // 256 B
static const uint TBL_RANK4_OFF = 10304u;     // 64 B
static const uint TBL_RANK5_OFF = 10368u;     // 64 B
static const uint TBL_CTRL7_OFF = 10432u;     // 512 uint16 (1024 B)
static const uint TBL_DICT_BC1_OFF = 11456u;  // 255 * 22 B (padded to 5612)
static const uint TBL_DICT_BC3_OFF = 17068u;  // 255 * 40 B (10200)
static const uint TBL_DICT_BC4_OFF = 27268u;  // 255 * 18 B (padded to 4592)
static const uint TBL_DICT_BC5_OFF = 31860u;  // 255 * 36 B (9180)
static const uint TBL_DICT_BC6_OFF = 41040u;  // 255 * 58 B (padded to 14792)
static const uint TBL_DICT_BC7_OFF = 55832u;  // 255 * 116 B (29580)

static const uint BCP_LOW = 1u << 24;
static const uint BCP_ROUND_BYTES = 8u;
static const uint BCP_IDLE_ROUNDS = 64u;
static const uint BCP_HISTORY = 256u;
static const uint BCP_DICTIONARY = 255u;
static const uint BCP_HIST_SLOT_BYTES = 128u;
static const uint BCP_HIST_BYTES = BCP_HISTORY * BCP_HIST_SLOT_BYTES; // 32768 B

uint load_u8(uint addr) {
    uint word = g_src.Load(addr & ~3u);
    return (word >> ((addr & 3u) * 8u)) & 0xFFu;
}

uint tbl_u8(uint addr) {
    uint word = g_tables.Load(addr & ~3u);
    return (word >> ((addr & 3u) * 8u)) & 0xFFu;
}

uint tbl_u16(uint addr) {
    return tbl_u8(addr) | (tbl_u8(addr + 1u) << 8);
}

int tbl_i16(uint addr) {
    uint v = tbl_u16(addr);
    return (v & 0x8000u) != 0u ? (int)(v | 0xFFFF0000u) : (int)v;
}

uint scratch_u8(uint addr) {
    uint word = g_scratch.Load(addr & ~3u);
    return (word >> ((addr & 3u) * 8u)) & 0xFFu;
}

uint scratch_u16(uint addr) {
    return scratch_u8(addr) | (scratch_u8(addr + 1u) << 8);
}

int scratch_i16(uint addr) {
    uint v = scratch_u16(addr);
    return (v & 0x8000u) != 0u ? (int)(v | 0xFFFF0000u) : (int)v;
}

// Byte write inside `g_scratch` using `InterlockedAnd`/`InterlockedOr` so lane 0
// writes never clobber adjacent bytes in the same 32-bit word.
void scratch_store_u8(uint addr, uint b) {
    uint word_addr = addr & ~3u;
    uint shift = (addr & 3u) * 8u;
    uint mask = ~(0xFFu << shift);
    uint dummy;
    g_scratch.InterlockedAnd(word_addr, mask, dummy);
    g_scratch.InterlockedOr(word_addr, (b & 0xFFu) << shift, dummy);
}

void scratch_store_u16(uint addr, uint v) {
    scratch_store_u8(addr, v & 0xFFu);
    scratch_store_u8(addr + 1u, (v >> 8) & 0xFFu);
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

// ============================================================================
// Real Xbox BCPack (BC1, BC3, BC4, BC5, BC6H, BC7) bit-exact `cs_6_6` decoder
// matching `larp_formats::bcpack::decode`.
// ============================================================================

groupshared uint s_l_width[16];
groupshared uint s_l_phase[16];
groupshared uint s_l_long[16];
groupshared uint s_l_reset[16];
groupshared uint s_l_model[16];
groupshared uint s_l_need[16];
groupshared uint s_l_has_latch[16];
groupshared uint s_l_latch[16];
groupshared uint s_l_has_out[16];
groupshared uint s_l_out[16];
groupshared uint s_l_stalled[16];
groupshared uint s_l_x[16];
groupshared uint s_l_left[16];
groupshared uint s_l_zeros[16];
groupshared uint s_l_rem[16];
groupshared uint s_l_moved[16];
groupshared uint s_bcp_err;
groupshared uint s_bcp_done;

static const uint BC1_WIDTHS[12] = { 7u, 7u, 4u, 5u, 4u, 4u, 5u, 4u, 7u, 7u, 7u, 7u };
static const uint BC3_WIDTHS[12] = { 3u, 3u, 7u, 5u, 5u, 5u, 5u, 4u, 5u, 4u, 7u, 7u };
static const uint BC4_WIDTHS[12] = { 7u, 7u, 7u, 7u, 5u, 5u, 5u, 5u, 5u, 5u, 5u, 5u };
static const uint BC5_WIDTHS[12] = { 3u, 3u, 7u, 7u, 5u, 5u, 5u, 5u, 5u, 5u, 5u, 5u };
static const uint BC6_WIDTHS[16] = { 3u, 3u, 7u, 7u, 7u, 4u, 4u, 4u, 5u, 5u, 5u, 7u, 7u, 7u, 7u, 4u };
static const uint BC7_WIDTHS[16] = { 3u, 3u, 7u, 7u, 7u, 7u, 7u, 6u, 6u, 4u, 5u, 7u, 7u, 7u, 7u, 4u };

static const uint ANCHOR2[64] = {
    15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,
    15u,2u,8u,2u,2u,8u,8u,15u,2u,8u,2u,2u,8u,8u,2u,2u,
    15u,15u,6u,8u,2u,8u,15u,15u,2u,8u,2u,2u,2u,15u,15u,6u,
    6u,2u,6u,8u,15u,15u,2u,2u,15u,15u,15u,15u,15u,2u,2u,15u
};
static const uint ANCHOR3A[64] = {
    3u,3u,15u,15u,8u,3u,15u,15u,8u,8u,6u,6u,6u,5u,3u,3u,
    3u,3u,8u,15u,3u,3u,6u,10u,5u,8u,8u,6u,8u,5u,15u,15u,
    8u,15u,3u,5u,6u,10u,8u,15u,15u,3u,15u,5u,15u,15u,15u,15u,
    3u,15u,5u,5u,5u,8u,5u,10u,5u,10u,8u,13u,15u,12u,3u,3u
};
static const uint ANCHOR3B[64] = {
    15u,8u,8u,3u,15u,15u,3u,8u,15u,15u,15u,15u,15u,15u,15u,8u,
    15u,8u,15u,3u,15u,8u,15u,8u,3u,15u,6u,10u,15u,15u,10u,8u,
    15u,3u,15u,10u,10u,8u,9u,10u,6u,15u,8u,15u,3u,6u,6u,8u,
    15u,3u,15u,15u,15u,15u,15u,15u,15u,15u,15u,15u,3u,15u,15u,8u
};

static const uint BC1_CODE_LUT[4] = { 0u, 2u, 3u, 1u };
static const uint BC4_CODE_LUT[8] = { 0u, 2u, 3u, 4u, 5u, 6u, 7u, 1u };

uint bcp_lane_width(uint bc, uint j) {
    if (bc == 1u) return BC1_WIDTHS[j];
    if (bc == 3u) return BC3_WIDTHS[j];
    if (bc == 4u) return BC4_WIDTHS[j];
    if (bc == 5u) return BC5_WIDTHS[j];
    if (bc == 6u) return BC6_WIDTHS[j];
    return BC7_WIDTHS[j];
}

void bcp_lane_step(uint j) {
    uint prev_phase = s_l_phase[j];
    if (prev_phase == 5u) {
        s_l_moved[j] = 0u;
        return;
    }
    if (prev_phase < 3u) {
        if (s_l_has_latch[j] == 0u) {
            s_l_moved[j] = 0u;
            return;
        }
        uint b = s_l_latch[j];
        s_l_has_latch[j] = 0u;
        s_l_need[j] = 1u;
        if (prev_phase == 0u) {
            uint grp = s_l_width[j] - (b >> 6);
            s_l_model[j] = grp * 16u + (b & 15u);
            s_l_reset[j] = (b & 0x10u) != 0u ? 1u : 0u;
            s_l_long[j] = (b & 0x20u) != 0u ? 1u : 0u;
            s_l_left[j] = 0u;
            s_l_phase[j] = 1u;
        } else if (prev_phase == 1u && s_l_long[j] != 0u) {
            s_l_left[j] = b;
            s_l_phase[j] = 2u;
        } else if (prev_phase == 1u) {
            s_l_left[j] = b + 1u;
            s_l_phase[j] = 3u;
        } else {
            s_l_left[j] = ((b << 8) | s_l_left[j]) + 257u;
            s_l_phase[j] = 3u;
        }
        s_l_moved[j] = (s_l_phase[j] != prev_phase) ? 1u : 0u;
        return;
    }

    uint x = s_l_x[j];
    uint left = s_l_left[j];
    uint zeros = s_l_zeros[j];
    if (prev_phase == 3u && x < BCP_LOW && s_l_has_latch[j] != 0u) {
        uint b = s_l_latch[j];
        s_l_has_latch[j] = 0u;
        left = left - 1u;
        x = (x << 8) | b;
    }
    if (s_l_reset[j] != 0u && left == 0u) {
        while (x != 0u && x < BCP_LOW && zeros < 2u) {
            x <<= 8;
            zeros += 1u;
        }
    }
    s_l_need[j] = (prev_phase == 3u && left != 0u && s_l_has_latch[j] == 0u) ? 1u : 0u;
    uint before = x;
    if (before > BCP_LOW && s_l_rem[j] != 0u) {
        uint model = s_l_model[j];
        uint slot = x & 0xFFFFu;
        if (slot == 0u) {
            s_bcp_err = 1u;
            s_l_moved[j] = 0u;
            return;
        }
        uint start_base = TBL_START_OFF + model * 40u;
        uint b = 0u;
        [loop]
        for (uint k = 0u; k < 9u; ++k) {
            uint next_start = g_tables.Load(start_base + (k + 1u) * 4u);
            if (next_start <= slot) {
                b = k + 1u;
            } else {
                break;
            }
        }
        uint freq_base = TBL_FREQ_OFF + model * 36u;
        uint sym = 0u;
        uint f = 0u;
        uint rem = 0u;
        if (b == 0u) {
            f = g_tables.Load(freq_base) - 1u;
            rem = slot - 1u;
        } else {
            uint st = g_tables.Load(start_base + b * 4u);
            uint fb = g_tables.Load(freq_base + b * 4u);
            uint offset = slot - st;
            uint q = offset / fb;
            sym = (1u << (b - 1u)) + q;
            f = fb;
            rem = offset - q * fb;
        }
        x = (x >> 16) * f + rem;
        s_l_out[j] = sym;
        s_l_has_out[j] = 1u;
        s_l_rem[j] -= 1u;
    }

    bool read = (prev_phase == 3u && left == 0u);
    bool drained = (prev_phase == 4u && before <= BCP_LOW);
    uint next_phase = prev_phase;
    if ((read || drained) && s_l_rem[j] == 0u) {
        next_phase = 5u;
        s_l_need[j] = 0u;
    } else if (read && before != BCP_LOW) {
        next_phase = 4u;
    } else if (read || drained) {
        if (s_l_reset[j] != 0u && before != BCP_LOW) {
            s_bcp_err = 1u;
            s_l_moved[j] = 0u;
            return;
        }
        next_phase = 0u;
        zeros = 0u;
        s_l_need[j] = (s_l_has_latch[j] == 0u) ? 1u : 0u;
        if (s_l_reset[j] != 0u) {
            x = 0u;
        }
    }
    s_l_x[j] = x;
    s_l_left[j] = left;
    s_l_zeros[j] = zeros;
    s_l_phase[j] = next_phase;
    s_l_moved[j] = (next_phase != prev_phase) ? 1u : 0u;
}

uint bcp_interleave(uint a, uint b) {
    uint sa = 0u;
    uint sb = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        sa |= ((a >> k) & 1u) << (2u * k);
        sb |= ((b >> k) & 1u) << (2u * k);
    }
    return sa | (sb << 1);
}

void bcp_refs(uint rec_addr, bool paired, out uint ep_ref, out uint ix_ref) {
    uint s0 = scratch_u8(rec_addr);
    uint s1 = scratch_u8(rec_addr + 1u);
    uint d = paired ? bcp_interleave(s0, s1) : s0;
    uint ix = paired ? bcp_interleave(scratch_u8(rec_addr + 2u), scratch_u8(rec_addr + 3u)) : s1;
    uint delta = (d >> 1) ^ (0u - (d & 1u));
    ep_ref = (ix + delta) & 0xFFu;
    ix_ref = ix & 0xFFu;
}

uint bcp_zz8(uint v, uint bits) {
    uint mask = (1u << bits) - 1u;
    return ((v >> 1) ^ ((v & 1u) != 0u ? mask : 0u)) & mask;
}

uint bcp_zz16(uint v) {
    return ((v >> 1) ^ (0u - (v & 1u))) & 0xFFFFu;
}

uint bcp_wide(uint a, uint b) {
    uint acc = 0u;
    for (uint k = 0u; k < 8u; ++k) {
        acc |= ((a >> k) & 1u) << (2u * k);
        acc |= ((b >> k) & 1u) << (2u * k + 1u);
    }
    return acc;
}

void bcp_nibbles(uint b, bool odd_first, out int n0, out int n1) {
    uint he = 0u;
    uint ho = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        he |= ((b >> (2u * k)) & 1u) << k;
        ho |= ((b >> (2u * k + 1u)) & 1u) << k;
    }
    int ze = (int)(he >> 1) ^ -(int)(he & 1u);
    int zo = (int)(ho >> 1) ^ -(int)(ho & 1u);
    if (odd_first) {
        n0 = zo;
        n1 = ze;
    } else {
        n0 = ze;
        n1 = zo;
    }
}

int bcp_add_index(int cur, uint bits, int refv, uint ref_bits) {
    uint up_c = (bits == 0u || bits > 16u) ? 0u : (((uint)cur & 0xFFFFu) << (16u - bits));
    uint up_r = (ref_bits == 0u || ref_bits > 16u) ? 0u : (((uint)refv & 0xFFFFu) << (16u - ref_bits));
    uint sum16 = (up_c + up_r) & 0xFFFFu;
    int ssum = (sum16 & 0x8000u) != 0u ? (int)(sum16 | 0xFFFF0000u) : (int)sum16;
    return bits == 0u ? 0 : (ssum >> (16u - bits));
}

void bits_put(inout uint4 v, inout uint at, uint value, uint n) {
    if (n > 0u && at < 128u) {
        uint mask = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
        uint val = value & mask;
        uint w = at >> 5;
        uint sh = at & 31u;
        uint lo = val << sh;
        uint hi = (sh == 0u) ? 0u : (val >> (32u - sh));
        if (w == 0u) {
            v.x |= lo;
            if (hi != 0u) v.y |= hi;
        } else if (w == 1u) {
            v.y |= lo;
            if (hi != 0u) v.z |= hi;
        } else if (w == 2u) {
            v.z |= lo;
            if (hi != 0u) v.w |= hi;
        } else {
            v.w |= lo;
        }
    }
    at += n;
}

uint2 bcp_pack_bc1(uint ep[8], uint ix[16]) {
    uint c0 = (ep[0] << 11) | (ep[1] << 5) | ep[2];
    uint c1 = (ep[3] << 11) | (ep[4] << 5) | ep[5];
    uint bits = 0u;
    for (uint p = 0u; p < 16u; ++p) {
        bits |= BC1_CODE_LUT[ix[p] & 3u] << (2u * p);
    }
    return uint2(c0 | (c1 << 16), bits);
}

uint2 bcp_pack_bc4(uint e0, uint e1, uint ix[16]) {
    uint lo = (e0 ^ 0x80u) | ((e1 ^ 0x80u) << 8);
    uint hi = 0u;
    for (uint p = 0u; p < 16u; ++p) {
        uint code = BC4_CODE_LUT[ix[p] & 7u];
        uint bit_pos = 16u + 3u * p;
        if (bit_pos < 32u) {
            lo |= code << bit_pos;
            if (bit_pos + 3u > 32u) {
                hi |= code >> (32u - bit_pos);
            }
        } else {
            hi |= code << (bit_pos - 32u);
        }
    }
    return uint2(lo, hi);
}

uint bcp_plain_ep(uint hist_base, uint bc, uint blk, uint r, uint ch) {
    if (r == 0u) return 0u;
    if (r <= blk) {
        uint slot = (blk - r) & 255u;
        return scratch_u8(hist_base + slot * BCP_HIST_SLOT_BYTES + ch);
    }
    uint di = r - blk - 1u;
    if (di >= BCP_DICTIONARY) return 0xFFFFFFFFu;
    if (bc == 1u) return tbl_u8(TBL_DICT_BC1_OFF + di * 22u + ch);
    if (bc == 3u) return tbl_u8(TBL_DICT_BC3_OFF + di * 40u + ch);
    if (bc == 4u) return tbl_u8(TBL_DICT_BC4_OFF + di * 18u + ch);
    return tbl_u8(TBL_DICT_BC5_OFF + di * 36u + ch);
}

uint bcp_plain_ix(uint hist_base, uint bc, uint blk, uint r, uint idx) {
    if (r == 0u) return 0u;
    if (r <= blk) {
        uint slot = (blk - r) & 255u;
        return scratch_u8(hist_base + slot * BCP_HIST_SLOT_BYTES + 8u + idx);
    }
    uint di = r - blk - 1u;
    if (di >= BCP_DICTIONARY) return 0xFFFFFFFFu;
    if (bc == 1u) return tbl_u8(TBL_DICT_BC1_OFF + di * 22u + 6u + idx);
    if (bc == 3u) return tbl_u8(TBL_DICT_BC3_OFF + di * 40u + 8u + idx);
    if (bc == 4u) return tbl_u8(TBL_DICT_BC4_OFF + di * 18u + 2u + idx);
    return tbl_u8(TBL_DICT_BC5_OFF + di * 36u + 4u + idx);
}

bool bcp_decode_plain(uint bc, uint blocks, uint hist_base, uint rec_base, uint rec_stride, uint dst_base) {
    bool paired = (bc == 3u || bc == 5u);
    uint ep_bits[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    uint ep_count = 0u;
    uint ix_bits_hi = 0u;
    uint ix_hi_count = 0u;
    uint ix_count = 16u;
    if (bc == 1u) {
        ep_bits[0]=5u; ep_bits[1]=6u; ep_bits[2]=5u; ep_bits[3]=5u; ep_bits[4]=6u; ep_bits[5]=5u;
        ep_count = 6u; ix_bits_hi = 2u; ix_hi_count = 16u; ix_count = 16u;
    } else if (bc == 3u) {
        ep_bits[0]=5u; ep_bits[1]=6u; ep_bits[2]=5u; ep_bits[3]=5u; ep_bits[4]=6u; ep_bits[5]=5u; ep_bits[6]=8u; ep_bits[7]=8u;
        ep_count = 8u; ix_bits_hi = 3u; ix_hi_count = 16u; ix_count = 32u;
    } else if (bc == 4u) {
        ep_bits[0]=8u; ep_bits[1]=8u;
        ep_count = 2u; ix_bits_hi = 3u; ix_hi_count = 16u; ix_count = 16u;
    } else {
        ep_bits[0]=8u; ep_bits[1]=8u; ep_bits[2]=8u; ep_bits[3]=8u;
        ep_count = 4u; ix_bits_hi = 3u; ix_hi_count = 32u; ix_count = 32u;
    }

    for (uint i = 0u; i < blocks; ++i) {
        uint rec = rec_base + i * rec_stride;
        uint ep_ref, ix_ref;
        bcp_refs(rec, paired, ep_ref, ix_ref);
        if (ep_ref > i + BCP_DICTIONARY || ix_ref > i + BCP_DICTIONARY) {
            return false;
        }
        uint ep[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        uint ix[32];
        for (uint z = 0u; z < 32u; ++z) ix[z] = 0u;

        if (bc == 1u) {
            ep[0] = bcp_zz8(scratch_u8(rec + 2u), 5u);
            ep[1] = bcp_zz8(scratch_u8(rec + 3u), 6u);
            ep[2] = bcp_zz8(scratch_u8(rec + 4u), 5u);
            ep[3] = bcp_zz8(scratch_u8(rec + 5u), 5u);
            ep[4] = bcp_zz8(scratch_u8(rec + 6u), 6u);
            ep[5] = bcp_zz8(scratch_u8(rec + 7u), 5u);
            for (uint q = 0u; q < 4u; ++q) {
                uint v = tbl_u8(TBL_RANK1_OFF + scratch_u8(rec + 8u + q));
                uint qb = (q >> 1) * 8u + (q & 1u) * 2u;
                ix[qb + 0u] = v & 3u;
                ix[qb + 1u] = (v >> 2) & 3u;
                ix[qb + 4u] = (v >> 4) & 3u;
                ix[qb + 5u] = (v >> 6) & 3u;
            }
        } else if (bc == 3u) {
            ep[0] = bcp_zz8(scratch_u8(rec + 14u), 5u);
            ep[1] = bcp_zz8(scratch_u8(rec + 16u), 6u);
            ep[2] = bcp_zz8(scratch_u8(rec + 18u), 5u);
            ep[3] = bcp_zz8(scratch_u8(rec + 15u), 5u);
            ep[4] = bcp_zz8(scratch_u8(rec + 17u), 6u);
            ep[5] = bcp_zz8(scratch_u8(rec + 19u), 5u);
            ep[6] = bcp_zz8(scratch_u8(rec + 4u), 8u);
            ep[7] = bcp_zz8(scratch_u8(rec + 5u), 8u);
            for (uint k = 0u; k < 8u; ++k) {
                uint v = tbl_u8(TBL_RANK3A_OFF + (scratch_u8(rec + 6u + k) & 63u));
                ix[2u * k] = v & 7u;
                ix[2u * k + 1u] = (v >> 4) & 7u;
            }
            for (uint q = 0u; q < 4u; ++q) {
                uint v = tbl_u8(TBL_RANK3C_OFF + scratch_u8(rec + 20u + q));
                uint qb = 16u + (q >> 1) * 8u + (q & 1u) * 2u;
                ix[qb + 0u] = v & 3u;
                ix[qb + 1u] = (v >> 2) & 3u;
                ix[qb + 4u] = (v >> 4) & 3u;
                ix[qb + 5u] = (v >> 6) & 3u;
            }
        } else if (bc == 4u) {
            ep[0] = bcp_zz8(scratch_u8(rec + 2u), 8u);
            ep[1] = bcp_zz8(scratch_u8(rec + 3u), 8u);
            for (uint k = 0u; k < 8u; ++k) {
                uint v = tbl_u8(TBL_RANK4_OFF + (scratch_u8(rec + 4u + k) & 63u));
                ix[2u * k] = v & 7u;
                ix[2u * k + 1u] = (v >> 4) & 7u;
            }
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                ep[c] = bcp_zz8(scratch_u8(rec + 4u + c), 8u);
            }
            for (uint k = 0u; k < 16u; ++k) {
                uint v = tbl_u8(TBL_RANK5_OFF + (scratch_u8(rec + 8u + k) & 63u));
                ix[2u * k] = v & 7u;
                ix[2u * k + 1u] = (v >> 4) & 7u;
            }
        }

        uint hslot = hist_base + (i & 255u) * BCP_HIST_SLOT_BYTES;
        for (uint c = 0u; c < ep_count; ++c) {
            uint rv = bcp_plain_ep(hist_base, bc, i, ep_ref, c);
            if (rv == 0xFFFFFFFFu) return false;
            ep[c] = (ep[c] + rv) & ((1u << ep_bits[c]) - 1u);
            scratch_store_u8(hslot + c, ep[c]);
        }
        for (uint p = 0u; p < ix_count; ++p) {
            uint rv = bcp_plain_ix(hist_base, bc, i, ix_ref, p);
            if (rv == 0xFFFFFFFFu) return false;
            uint bits = (p < ix_hi_count) ? ix_bits_hi : 2u;
            ix[p] = (ix[p] + rv) & ((1u << bits) - 1u);
            scratch_store_u8(hslot + 8u + p, ix[p]);
        }

        if (bc == 1u) {
            uint ix16[16];
            for (uint p = 0u; p < 16u; ++p) ix16[p] = ix[p];
            g_dst.Store2(dst_base + i * 8u, bcp_pack_bc1(ep, ix16));
        } else if (bc == 4u) {
            uint ix16[16];
            for (uint p = 0u; p < 16u; ++p) ix16[p] = ix[p];
            g_dst.Store2(dst_base + i * 8u, bcp_pack_bc4(ep[0], ep[1], ix16));
        } else if (bc == 3u) {
            uint ixA[16];
            uint ixC[16];
            for (uint p = 0u; p < 16u; ++p) { ixA[p] = ix[p]; ixC[p] = ix[16u + p]; }
            g_dst.Store4(dst_base + i * 16u, uint4(bcp_pack_bc4(ep[6], ep[7], ixA), bcp_pack_bc1(ep, ixC)));
        } else {
            uint ixA[16];
            uint ixB[16];
            for (uint p = 0u; p < 16u; ++p) { ixA[p] = ix[p]; ixB[p] = ix[16u + p]; }
            g_dst.Store4(dst_base + i * 16u, uint4(bcp_pack_bc4(ep[0], ep[1], ixA), bcp_pack_bc4(ep[2], ep[3], ixB)));
        }
    }
    return true;
}

uint bc6_bits_of(uint mode, uint idx) {
    // [ep0, e1..3 R, G, B]
    static const uint T[15][4] = {
        {0u,0u,0u,0u},
        {10u,5u,5u,5u},{7u,6u,6u,6u},{11u,5u,4u,4u},{11u,4u,5u,4u},{11u,4u,4u,5u},
        {9u,5u,5u,5u},{8u,6u,5u,5u},{8u,5u,6u,5u},{8u,5u,5u,6u},{6u,6u,6u,6u},
        {10u,10u,10u,10u},{11u,9u,9u,9u},{12u,8u,8u,8u},{16u,4u,4u,4u}
    };
    return T[mode][idx];
}

void bc6_put_run(inout uint4 w, inout uint at, uint ch, uint ep_idx, uint first, uint len, uint part, uint e[4][3], uint shift[4]) {
    if (ch == 3u) {
        bits_put(w, at, part, 5u);
    } else {
        uint sh = (ep_idx == 0u) ? shift[0] : shift[1u + ch];
        uint f = (e[ep_idx][ch] ^ 0x8000u) >> sh;
        bits_put(w, at, f >> first, len);
    }
}

void bc6_write_header(inout uint4 w, inout uint at, uint mode, uint part, uint e[4][3], uint shift[4]) {
    static const uint CODES[15] = { 0u,0u,1u,2u,6u,10u,14u,18u,22u,26u,30u,3u,7u,11u,15u };
    static const uint CWID[15]  = { 0u,2u,2u,5u,5u,5u,5u,5u,5u,5u,5u,5u,5u,5u,5u };
    bits_put(w, at, CODES[mode], CWID[mode]);
    // Packed runs: (ch | ep<<2 | first<<4 | len<<9), 0xFFFF = end
    #define R(c, ep, f, l) bc6_put_run(w, at, c, ep, f, l, part, e, shift)
    #define D bc6_put_run(w, at, 3u, 0u, 0u, 5u, part, e, shift)
    if (mode == 1u) {
        R(1,2,4,1); R(2,2,4,1); R(2,3,4,1); R(0,0,0,10); R(1,0,0,10); R(2,0,0,10);
        R(0,1,0,5); R(1,3,4,1); R(1,2,0,4); R(1,1,0,5); R(2,3,0,1); R(1,3,0,4);
        R(2,1,0,5); R(2,3,1,1); R(2,2,0,4); R(0,2,0,5); R(2,3,2,1); R(0,3,0,5); R(2,3,3,1); D;
    } else if (mode == 2u) {
        R(1,2,5,1); R(1,3,4,1); R(1,3,5,1); R(0,0,0,7); R(2,3,0,1); R(2,3,1,1);
        R(2,2,4,1); R(1,0,0,7); R(2,2,5,1); R(2,3,2,1); R(1,2,4,1); R(2,0,0,7);
        R(2,3,3,1); R(2,3,5,1); R(2,3,4,1); R(0,1,0,6); R(1,2,0,4); R(1,1,0,6);
        R(1,3,0,4); R(2,1,0,6); R(2,2,0,4); R(0,2,0,6); R(0,3,0,6); D;
    } else if (mode == 3u) {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,5); R(0,0,10,1); R(1,2,0,4);
        R(1,1,0,4); R(1,0,10,1); R(2,3,0,1); R(1,3,0,4); R(2,1,0,4); R(2,0,10,1);
        R(2,3,1,1); R(2,2,0,4); R(0,2,0,5); R(2,3,2,1); R(0,3,0,5); R(2,3,3,1); D;
    } else if (mode == 4u) {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,4); R(0,0,10,1); R(1,3,4,1);
        R(1,2,0,4); R(1,1,0,5); R(1,0,10,1); R(1,3,0,4); R(2,1,0,4); R(2,0,10,1);
        R(2,3,1,1); R(2,2,0,4); R(0,2,0,4); R(2,3,0,1); R(2,3,2,1); R(0,3,0,4);
        R(1,2,4,1); R(2,3,3,1); D;
    } else if (mode == 5u) {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,4); R(0,0,10,1); R(2,2,4,1);
        R(1,2,0,4); R(1,1,0,4); R(1,0,10,1); R(2,3,0,1); R(1,3,0,4); R(2,1,0,5);
        R(2,0,10,1); R(2,2,0,4); R(0,2,0,4); R(2,3,1,1); R(2,3,2,1); R(0,3,0,4);
        R(2,3,4,1); R(2,3,3,1); D;
    } else if (mode == 6u) {
        R(0,0,0,9); R(2,2,4,1); R(1,0,0,9); R(1,2,4,1); R(2,0,0,9); R(2,3,4,1);
        R(0,1,0,5); R(1,3,4,1); R(1,2,0,4); R(1,1,0,5); R(2,3,0,1); R(1,3,0,4);
        R(2,1,0,5); R(2,3,1,1); R(2,2,0,4); R(0,2,0,5); R(2,3,2,1); R(0,3,0,5); R(2,3,3,1); D;
    } else if (mode == 7u) {
        R(0,0,0,8); R(1,3,4,1); R(2,2,4,1); R(1,0,0,8); R(2,3,2,1); R(1,2,4,1);
        R(2,0,0,8); R(2,3,3,1); R(2,3,4,1); R(0,1,0,6); R(1,2,0,4); R(1,1,0,5);
        R(2,3,0,1); R(1,3,0,4); R(2,1,0,5); R(2,3,1,1); R(2,2,0,4); R(0,2,0,6); R(0,3,0,6); D;
    } else if (mode == 8u) {
        R(0,0,0,8); R(2,3,0,1); R(2,2,4,1); R(1,0,0,8); R(1,2,5,1); R(1,2,4,1);
        R(2,0,0,8); R(1,3,5,1); R(2,3,4,1); R(0,1,0,5); R(1,3,4,1); R(1,2,0,4);
        R(1,1,0,6); R(1,3,0,4); R(2,1,0,5); R(2,3,1,1); R(2,2,0,4); R(0,2,0,5);
        R(2,3,2,1); R(0,3,0,5); R(2,3,3,1); D;
    } else if (mode == 9u) {
        R(0,0,0,8); R(2,3,1,1); R(2,2,4,1); R(1,0,0,8); R(2,2,5,1); R(1,2,4,1);
        R(2,0,0,8); R(2,3,5,1); R(2,3,4,1); R(0,1,0,5); R(1,3,4,1); R(1,2,0,4);
        R(1,1,0,5); R(2,3,0,1); R(1,3,0,4); R(2,1,0,6); R(2,2,0,4); R(0,2,0,5);
        R(2,3,2,1); R(0,3,0,5); R(2,3,3,1); D;
    } else if (mode == 10u) {
        R(0,0,0,6); R(1,3,4,1); R(2,3,0,1); R(2,3,1,1); R(2,2,4,1); R(1,0,0,6);
        R(1,2,5,1); R(2,2,5,1); R(2,3,2,1); R(1,2,4,1); R(2,0,0,6); R(1,3,5,1);
        R(2,3,3,1); R(2,3,5,1); R(2,3,4,1); R(0,1,0,6); R(1,2,0,4); R(1,1,0,6);
        R(1,3,0,4); R(2,1,0,6); R(2,2,0,4); R(0,2,0,6); R(0,3,0,6); D;
    } else if (mode == 11u) {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,10); R(1,1,0,10); R(2,1,0,10);
    } else if (mode == 12u) {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,9); R(0,0,10,1); R(1,1,0,9); R(1,0,10,1); R(2,1,0,9); R(2,0,10,1);
    } else if (mode == 13u) {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,8); R(0,0,10,2); R(1,1,0,8); R(1,0,10,2); R(2,1,0,8); R(2,0,10,2);
    } else {
        R(0,0,0,10); R(1,0,0,10); R(2,0,0,10); R(0,1,0,4); R(0,0,10,6); R(1,1,0,4); R(1,0,10,6); R(2,1,0,4); R(2,0,10,6);
    }
    #undef R
    #undef D
}

bool bcp_decode_bc6(uint blocks, uint hist_base, uint rec_base, uint dst_base) {
    for (uint i = 0u; i < blocks; ++i) {
        uint rec = rec_base + i * 32u;
        uint ep_ref, ix_ref;
        bcp_refs(rec, true, ep_ref, ix_ref);
        if (ep_ref > i + BCP_DICTIONARY || ix_ref > i + BCP_DICTIONARY) return false;
        uint mode = (scratch_u8(rec + 30u) + 1u) & 0xFFu;
        if (mode < 1u || mode > 14u) return false;
        bool two = mode < 11u;
        uint shift[4];
        for (uint k = 0u; k < 4u; ++k) shift[k] = 16u - bc6_bits_of(mode, k);

        uint e0[3] = {
            bcp_zz16(bcp_wide(scratch_u8(rec + 4u), scratch_u8(rec + 5u))),
            bcp_zz16(bcp_wide(scratch_u8(rec + 6u), scratch_u8(rec + 7u))),
            bcp_zz16(bcp_wide(scratch_u8(rec + 8u), scratch_u8(rec + 9u)))
        };
        uint e1[3] = {
            bcp_zz16(bcp_wide(scratch_u8(rec + 10u), scratch_u8(rec + 11u))),
            bcp_zz16(bcp_wide(scratch_u8(rec + 12u), scratch_u8(rec + 13u))),
            bcp_zz16(bcp_wide(scratch_u8(rec + 14u), scratch_u8(rec + 15u)))
        };
        uint e2[3] = {
            two ? bcp_zz16(scratch_u8(rec + 16u)) : e0[0],
            two ? bcp_zz16(scratch_u8(rec + 18u)) : e0[1],
            two ? bcp_zz16(scratch_u8(rec + 20u)) : e0[2]
        };
        uint e3[3] = {
            two ? bcp_zz16(scratch_u8(rec + 17u)) : e1[0],
            two ? bcp_zz16(scratch_u8(rec + 19u)) : e1[1],
            two ? bcp_zz16(scratch_u8(rec + 21u)) : e1[2]
        };

        uint ref_ep[4][3];
        for (uint ek = 0u; ek < 4u; ++ek) {
            for (uint c = 0u; c < 3u; ++c) {
                if (ep_ref == 0u) {
                    ref_ep[ek][c] = 0u;
                } else if (ep_ref <= i) {
                    uint slot = (i - ep_ref) & 255u;
                    ref_ep[ek][c] = scratch_u16(hist_base + slot * BCP_HIST_SLOT_BYTES + (ek * 3u + c) * 2u);
                } else {
                    uint di = ep_ref - i - 1u;
                    ref_ep[ek][c] = tbl_u16(TBL_DICT_BC6_OFF + di * 58u + 1u + (ek * 3u + c) * 2u);
                }
            }
        }
        uint ep[4][3];
        for (uint ek = 0u; ek < 4u; ++ek) for (uint c = 0u; c < 3u; ++c) ep[ek][c] = 0u;
        uint mask0 = (0xFFFFu << shift[0]) & 0xFFFFu;
        for (uint c = 0u; c < 3u; ++c) {
            ep[0][c] = (ref_ep[0][c] + (e0[c] << shift[0])) & mask0;
        }
        for (uint c = 0u; c < 3u; ++c) {
            uint mc = (0xFFFFu << shift[1u + c]) & 0xFFFFu;
            ep[1][c] = (ref_ep[1][c] + (e1[c] << shift[1u + c])) & mc;
            if (two) {
                ep[2][c] = (ref_ep[2][c] + (e2[c] << shift[1u + c])) & mc;
                ep[3][c] = (ref_ep[3][c] + (e3[c] << shift[1u + c])) & mc;
            } else {
                ep[2][c] = ((ep[0][c] >> shift[0]) << shift[1u + c]) & 0xFFFFu;
                ep[3][c] = ep[1][c];
            }
        }

        uint rmode = 11u;
        if (ix_ref == 0u) {
            rmode = 11u;
        } else if (ix_ref <= i) {
            uint slot = (i - ix_ref) & 255u;
            rmode = scratch_u8(hist_base + slot * BCP_HIST_SLOT_BYTES + 24u);
        } else {
            uint di = ix_ref - i - 1u;
            rmode = tbl_u8(TBL_DICT_BC6_OFF + di * 58u + 25u);
        }
        uint bits = (mode >= 1u && mode <= 10u) ? 3u : 4u;
        uint rbits = (rmode >= 1u && rmode <= 10u) ? 3u : ((rmode >= 11u && rmode <= 14u) ? 4u : 0u);
        int ix[16];
        for (uint k = 0u; k < 8u; ++k) {
            int n0, n1;
            bcp_nibbles(scratch_u8(rec + 22u + k), k < 6u, n0, n1);
            for (uint h = 0u; h < 2u; ++h) {
                uint p = 2u * k + h;
                int rv = 0;
                if (ix_ref == 0u) {
                    rv = 0;
                } else if (ix_ref <= i) {
                    uint slot = (i - ix_ref) & 255u;
                    rv = scratch_i16(hist_base + slot * BCP_HIST_SLOT_BYTES + 26u + p * 2u);
                } else {
                    uint di = ix_ref - i - 1u;
                    rv = tbl_i16(TBL_DICT_BC6_OFF + di * 58u + 26u + p * 2u);
                }
                ix[p] = bcp_add_index(h == 0u ? n0 : n1, bits, rv, rbits);
            }
        }

        uint hslot = hist_base + (i & 255u) * BCP_HIST_SLOT_BYTES;
        for (uint ek = 0u; ek < 4u; ++ek) {
            for (uint c = 0u; c < 3u; ++c) {
                scratch_store_u16(hslot + (ek * 3u + c) * 2u, ep[ek][c]);
            }
        }
        scratch_store_u8(hslot + 24u, mode);
        for (uint p = 0u; p < 16u; ++p) {
            scratch_store_u16(hslot + 26u + p * 2u, (uint)ix[p] & 0xFFFFu);
        }

        uint4 w = uint4(0u, 0u, 0u, 0u);
        uint at = 0u;
        uint part = scratch_u8(rec + 31u) & 31u;
        bc6_write_header(w, at, mode, part, ep, shift);
        uint anchor = two ? ANCHOR2[part] : 0u;
        for (uint p = 0u; p < 16u; ++p) {
            bool is_short = (p == 0u || p == anchor);
            uint v = ((uint)ix[p] + (1u << (bits - 1u))) & 0xFFFFu;
            bits_put(w, at, v, bits - (is_short ? 1u : 0u));
        }
        g_dst.Store4(dst_base + i * 16u, w);
    }
    return true;
}

bool bc7_pbits(uint mode) {
    return mode == 0u || mode == 1u || mode == 3u || mode == 6u || mode == 7u;
}

void bc7_precision(uint ctrl, out uint p[4]) {
    static const uint BITS[8][4] = {
        {4u,4u,4u,0u},{6u,6u,6u,0u},{5u,5u,5u,0u},{7u,7u,7u,0u},
        {5u,5u,5u,6u},{7u,7u,7u,8u},{7u,7u,7u,7u},{5u,5u,5u,5u}
    };
    uint mode = ctrl & 7u;
    uint rot = (mode == 4u || mode == 5u) ? ((ctrl >> 3) & 3u) : 0u;
    for (uint c = 0u; c < 4u; ++c) p[c] = BITS[mode][c];
    if (rot != 0u) {
        uint tmp = p[3];
        p[3] = p[rot - 1u];
        p[rot - 1u] = tmp;
    } else if (bc7_pbits(mode)) {
        p[0] += 1u;
    }
}

bool bcp_decode_bc7(uint blocks, uint hist_base, uint rec_base, uint dst_base) {
    static const uint IX_BITS[8][2] = {
        {3u,0u},{3u,0u},{2u,0u},{2u,0u},{3u,2u},{2u,2u},{4u,0u},{2u,0u}
    };
    static const uint OFF0[4] = { 22u, 24u, 26u, 28u };
    static const uint OFF1[4] = { 12u, 14u, 16u, 20u };

    for (uint i = 0u; i < blocks; ++i) {
        uint rec = rec_base + i * 32u;
        uint ep_ref, ix_ref;
        bcp_refs(rec, true, ep_ref, ix_ref);
        if (ep_ref > i + BCP_DICTIONARY || ix_ref > i + BCP_DICTIONARY) return false;
        uint cidx = ((scratch_u8(rec + 31u) & 15u) << 5) | (scratch_u8(rec + 30u) & 31u);
        uint ctrl = tbl_u16(TBL_CTRL7_OFF + cidx * 2u);
        if (ctrl == 0u) return false;
        uint mode = ctrl & 7u;
        uint subsets = (ctrl & 0xFFu) >> 6;
        uint prec[4];
        bc7_precision(ctrl, prec);
        bool three = (subsets == 3u);

        uint stored[3][8];
        stored[0][0]=scratch_u8(rec+4u);  stored[0][1]=scratch_u8(rec+5u);  stored[0][2]=scratch_u8(rec+6u);  stored[0][3]=scratch_u8(rec+7u);
        stored[0][4]=scratch_u8(rec+8u);  stored[0][5]=scratch_u8(rec+9u);  stored[0][6]=three?0u:scratch_u8(rec+10u); stored[0][7]=three?0u:scratch_u8(rec+11u);
        stored[1][0]=scratch_u8(rec+12u); stored[1][1]=scratch_u8(rec+13u); stored[1][2]=scratch_u8(rec+14u); stored[1][3]=scratch_u8(rec+15u);
        stored[1][4]=scratch_u8(rec+16u); stored[1][5]=scratch_u8(rec+17u); stored[1][6]=three?0u:scratch_u8(rec+18u); stored[1][7]=three?0u:scratch_u8(rec+19u);
        stored[2][0]=scratch_u8(rec+20u); stored[2][1]=scratch_u8(rec+21u); stored[2][2]=three?scratch_u8(rec+10u):0u; stored[2][3]=three?scratch_u8(rec+11u):0u;
        stored[2][4]=three?scratch_u8(rec+18u):0u; stored[2][5]=three?scratch_u8(rec+19u):0u; stored[2][6]=0u; stored[2][7]=0u;

        uint rctrl = 0u;
        if (ep_ref == 0u) rctrl = 0u;
        else if (ep_ref <= i) rctrl = scratch_u16(hist_base + ((i - ep_ref) & 255u) * BCP_HIST_SLOT_BYTES);
        else rctrl = tbl_u16(TBL_DICT_BC7_OFF + (ep_ref - i - 1u) * 116u);
        uint rsub = (rctrl & 0xFFu) >> 6;
        uint common = min(subsets, rsub);
        uint cols = prec[3] > 0u ? 8u : 6u;

        uint rows[3][8];
        for (uint rr = 0u; rr < 3u; ++rr) for (uint cc = 0u; cc < 8u; ++cc) rows[rr][cc] = 0u;
        for (uint c = 0u; c < cols; ++c) {
            uint pr = prec[c >> 1];
            if (pr == 0u) continue;
            uint mask = (0xFFFFu << (16u - pr)) & 0xFFFFu;
            for (uint row = 0u; row < subsets; ++row) {
                uint v = stored[row][c];
                uint res = (((v >> 1) ^ (0u - (v & 1u))) << (16u - pr)) & 0xFFFFu;
                uint rrow = (row < common) ? row : 0u;
                uint base_v = 0u;
                if (ep_ref == 0u) base_v = 0u;
                else if (ep_ref <= i) base_v = scratch_u16(hist_base + ((i - ep_ref) & 255u) * BCP_HIST_SLOT_BYTES + 2u + (rrow * 8u + c) * 2u);
                else base_v = tbl_u16(TBL_DICT_BC7_OFF + (ep_ref - i - 1u) * 116u + 2u + (rrow * 8u + c) * 2u);
                rows[row][c] = ((base_v & mask) + res) & 0xFFFFu;
            }
        }

        uint bits0 = IX_BITS[mode][0];
        uint bits1 = IX_BITS[mode][1];
        uint rbits0 = 0u;
        uint rbits1 = 0u;
        if (ix_ref == 0u) { rbits0 = 0u; rbits1 = 0u; }
        else if (ix_ref <= i) {
            uint h = hist_base + ((i - ix_ref) & 255u) * BCP_HIST_SLOT_BYTES;
            rbits0 = scratch_u8(h + 50u);
            rbits1 = scratch_u8(h + 51u);
        } else {
            uint d = TBL_DICT_BC7_OFF + (ix_ref - i - 1u) * 116u;
            rbits0 = tbl_u8(d + 50u);
            rbits1 = tbl_u8(d + 51u);
        }

        int ix0[16];
        int ix1[16];
        for (uint p = 0u; p < 16u; ++p) { ix0[p] = 0; ix1[p] = 0; }
        for (uint set = 0u; set < 2u; ++set) {
            uint sb = (set == 0u) ? bits0 : bits1;
            if (sb == 0u) continue;
            uint rb = (set == 0u) ? rbits0 : rbits1;
            for (uint k = 0u; k < 4u; ++k) {
                uint o = (set == 0u) ? OFF0[k] : OFF1[k];
                for (uint bb = 0u; bb < 2u; ++bb) {
                    int n0, n1;
                    bcp_nibbles(scratch_u8(rec + o + bb), k < 3u, n0, n1);
                    for (uint h = 0u; h < 2u; ++h) {
                        uint p = 4u * k + 2u * bb + h;
                        int rv = 0;
                        if (ix_ref == 0u) rv = 0;
                        else if (ix_ref <= i) rv = scratch_i16(hist_base + ((i - ix_ref) & 255u) * BCP_HIST_SLOT_BYTES + 52u + (set * 16u + p) * 2u);
                        else rv = tbl_i16(TBL_DICT_BC7_OFF + (ix_ref - i - 1u) * 116u + 52u + (set * 16u + p) * 2u);
                        int val = bcp_add_index(h == 0u ? n0 : n1, sb, rv, rb);
                        if (set == 0u) ix0[p] = val;
                        else ix1[p] = val;
                    }
                }
            }
        }

        uint hslot = hist_base + (i & 255u) * BCP_HIST_SLOT_BYTES;
        scratch_store_u16(hslot, ctrl);
        for (uint rr = 0u; rr < 3u; ++rr) {
            for (uint cc = 0u; cc < 8u; ++cc) {
                scratch_store_u16(hslot + 2u + (rr * 8u + cc) * 2u, rows[rr][cc]);
            }
        }
        scratch_store_u8(hslot + 50u, bits0);
        scratch_store_u8(hslot + 51u, bits1);
        for (uint p = 0u; p < 16u; ++p) {
            scratch_store_u16(hslot + 52u + p * 2u, (uint)ix0[p] & 0xFFFFu);
            scratch_store_u16(hslot + 84u + p * 2u, (uint)ix1[p] & 0xFFFFu);
        }

        // Pack 128-bit BC7 block
        uint part = (ctrl >> 8) & ((mode == 0u) ? 15u : 63u);
        uint rot = (mode == 4u || mode == 5u) ? ((ctrl >> 3) & 3u) : 0u;
        uint4 w = uint4(0u, 0u, 0u, 0u);
        uint at = 0u;
        bits_put(w, at, 1u << mode, mode + 1u);
        if (mode == 0u) bits_put(w, at, part, 4u);
        else if (mode == 1u || mode == 2u || mode == 3u || mode == 7u) bits_put(w, at, part, 6u);
        else if (mode == 4u) { bits_put(w, at, rot, 2u); bits_put(w, at, (ctrl >> 5) & 1u, 1u); }
        else if (mode == 5u) bits_put(w, at, rot, 2u);

        uint ends = 2u * subsets;
        uint order[4] = { 0u, 1u, 2u, 3u };
        if (rot != 0u) {
            uint tmp = order[3];
            order[3] = order[rot - 1u];
            order[rot - 1u] = tmp;
        }
        for (uint oi = 0u; oi < 4u; ++oi) {
            uint ch = order[oi];
            uint pr = prec[ch];
            if (pr == 0u) continue;
            uint drop = (ch == 0u && bc7_pbits(mode)) ? 1u : 0u;
            for (uint e = 0u; e < ends; ++e) {
                uint f = rows[e >> 1][2u * ch + (e & 1u)] >> (16u - pr);
                bits_put(w, at, f >> drop, pr - drop);
            }
        }
        if (mode == 1u) {
            for (uint row = 0u; row < subsets; ++row) {
                bits_put(w, at, (rows[row][0] >> (16u - prec[0])) & 1u, 1u);
            }
        } else if (bc7_pbits(mode)) {
            for (uint e = 0u; e < ends; ++e) {
                bits_put(w, at, (rows[e >> 1][e & 1u] >> (16u - prec[0])) & 1u, 1u);
            }
        }
        uint a1 = (subsets == 2u) ? ANCHOR2[part] : ((subsets == 3u) ? ANCHOR3A[part] : 0u);
        uint a2 = (subsets == 3u) ? ANCHOR3B[part] : 0u;
        for (uint pass_i = 0u; pass_i < 2u; ++pass_i) {
            uint set = (mode == 4u) ? (1u - pass_i) : pass_i;
            if (pass_i == 1u && mode != 4u && mode != 5u) break;
            uint sb = (set == 0u) ? bits0 : bits1;
            for (uint p = 0u; p < 16u; ++p) {
                bool is_anchor = (p == 0u || (subsets >= 2u && p == a1) || (subsets == 3u && p == a2));
                uint val = (uint)((set == 0u) ? ix0[p] : ix1[p]) & 0xFFFFu;
                bits_put(w, at, val, sb - (is_anchor ? 1u : 0u));
            }
        }
        g_dst.Store4(dst_base + i * 16u, w);
    }
    return true;
}

uint decode_xbox_bcpack(DecompJob job, uint lane) {
    uint bc = job.flags & 0xFFu;
    uint block_bytes = 0u;
    uint num_lanes = 0u;
    uint per = 0u;
    if (bc == 1u) { block_bytes = 8u; num_lanes = 12u; per = 1u; }
    else if (bc == 3u) { block_bytes = 16u; num_lanes = 12u; per = 2u; }
    else if (bc == 4u) { block_bytes = 8u; num_lanes = 12u; per = 1u; }
    else if (bc == 5u) { block_bytes = 16u; num_lanes = 12u; per = 2u; }
    else if (bc == 6u) { block_bytes = 16u; num_lanes = 16u; per = 2u; }
    else if (bc == 7u) { block_bytes = 16u; num_lanes = 16u; per = 2u; }
    else { return STATUS_ERROR; }

    if (job.dst_len == 0u || (job.dst_len % block_bytes) != 0u) {
        return STATUS_ERROR;
    }
    uint blocks = job.dst_len / block_bytes;
    uint total = blocks * per;
    uint rec_stride = num_lanes * per;
    uint full_mask = (1u << num_lanes) - 1u;
    uint hist_base = job.reserved;
    uint rec_base = hist_base + BCP_HIST_BYTES;

    if (lane < num_lanes) {
        s_l_width[lane] = bcp_lane_width(bc, lane);
        s_l_phase[lane] = 0u;
        s_l_long[lane] = 0u;
        s_l_reset[lane] = 0u;
        s_l_model[lane] = 0u;
        s_l_need[lane] = 1u;
        s_l_has_latch[lane] = 0u;
        s_l_latch[lane] = 0u;
        s_l_has_out[lane] = 0u;
        s_l_out[lane] = 0u;
        s_l_stalled[lane] = 0u;
        s_l_x[lane] = 0u;
        s_l_left[lane] = 0u;
        s_l_zeros[lane] = 0u;
        s_l_rem[lane] = total;
        s_l_moved[lane] = 0u;
    }
    if (lane == 0u) {
        s_bcp_err = 0u;
        s_bcp_done = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint src_pos = 0u;
    uint pos = 0u;
    uint done_mask = 0u;
    uint idle = 0u;
    uint rec_at = 0u;
    uint max_rounds = (job.src_len + total) * 4u + 1024u;
    uint round_idx = 0u;

    [loop]
    while (round_idx < max_rounds) {
        round_idx += 1u;
        // Stage 1a: all active non-stalled rANS lanes step in parallel.
        if (lane < num_lanes && s_l_stalled[lane] == 0u) {
            bcp_lane_step(lane);
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_bcp_err != 0u) {
            return STATUS_ERROR;
        }

        // Stage 1b: deterministic 8-byte/round schedule grant & symbol delivery.
        if (lane == 0u) {
            uint taken = 0u;
            bool moved = false;
            for (uint j = 0u; j < num_lanes; ++j) {
                if (s_l_moved[j] != 0u) moved = true;
                uint bit = 1u << j;
                bool waiting = (s_l_has_out[j] != 0u) && ((done_mask & bit) != 0u);
                bool granted = false;
                if (s_l_need[j] != 0u && !waiting && taken < BCP_ROUND_BYTES && src_pos < job.src_len) {
                    s_l_latch[j] = load_u8(job.src_offset + src_pos);
                    s_l_has_latch[j] = 1u;
                    src_pos += 1u;
                    taken += 1u;
                    granted = true;
                }
                bool stalled = waiting || (s_l_need[j] != 0u && !granted);
                s_l_stalled[j] = stalled ? 1u : 0u;
                if (!stalled && s_l_has_out[j] != 0u) {
                    scratch_store_u8(rec_base + rec_at + j * per, s_l_out[j]);
                    s_l_has_out[j] = 0u;
                    done_mask |= bit;
                    moved = true;
                }
            }
            if (done_mask == full_mask) {
                pos += 1u;
                rec_at += ((pos % per) == 0u) ? (rec_stride - per + 1u) : 1u;
                done_mask = 0u;
                moved = true;
            }
            idle = (taken > 0u || moved) ? 0u : (idle + 1u);
            if (idle > BCP_IDLE_ROUNDS) {
                s_bcp_err = 1u;
            } else {
                bool all_fin = true;
                for (uint j = 0u; j < num_lanes; ++j) {
                    if (s_l_phase[j] != 5u) {
                        all_fin = false;
                        break;
                    }
                }
                if (pos >= total && all_fin) {
                    for (uint j = 0u; j < num_lanes; ++j) {
                        uint lx = s_l_x[j];
                        if (lx != BCP_LOW && lx != 0x10000u && lx != 0x100u) {
                            s_bcp_err = 1u;
                            break;
                        }
                    }
                    s_bcp_done = 1u;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (s_bcp_err != 0u) {
            return STATUS_ERROR;
        }
        if (s_bcp_done != 0u) {
            break;
        }
    }
    if (s_bcp_done == 0u) {
        return STATUS_ERROR;
    }

    // Stage 2: bit-exact block reconstruction into `g_dst`.
    if (lane == 0u) {
        bool ok = false;
        if (bc == 6u) {
            ok = bcp_decode_bc6(blocks, hist_base, rec_base, job.dst_offset);
        } else if (bc == 7u) {
            ok = bcp_decode_bc7(blocks, hist_base, rec_base, job.dst_offset);
        } else {
            ok = bcp_decode_plain(bc, blocks, hist_base, rec_base, rec_stride, job.dst_offset);
        }
        s_bcp_err = ok ? 0u : 1u;
    }
    GroupMemoryBarrierWithGroupSync();
    return (s_bcp_err == 0u) ? job.dst_len : STATUS_ERROR;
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
    } else if (job.codec == CODEC_XBOX_BCPACK) {
        written = decode_xbox_bcpack(job, gtid.x);
    }

    if (gtid.x == 0u) {
        g_status[job_idx] = written;
    }
}
