// Batched D3D12 Async Compute decompression shader (SM 6.6, cs_6_6).
//
// Dispatched with 1 threadgroup (64 lanes) per independent compressed block job (`main`),
// or 1 thread per 4x4 BC1-BC7 block (`main_blocks_detile`, `Dispatch(ceil(num_blocks / 64), 1, 1)`).
// Supports five deterministic codecs mirrored bit-for-bit in `gpu_decomp.rs`
// (and `CODEC_XBOX_BCPACK` / `CODEC_BCPACK_BLOCKS_DETILE` mirrored bit-for-bit against `larp_formats::bcpack`):
//   0 = CODEC_RAW_COPY             (parallel 64-lane word copy + tail bytes)
//   1 = CODEC_LZ_BLOCK             (LZ4-style block stream: token, varlen ext, u16 offset)
//   2 = CODEC_BCPACK_TILE          (tiled BC1/4 8B or BC2/3/5/6H/7 16B block unpack)
//   3 = CODEC_XBOX_BCPACK          (legacy single-group Xbox BCPack 12/16-lane rANS + decode)
//   4 = CODEC_BCPACK_BLOCKS_DETILE (Stage 2: 1-thread/block BC1-BC7 pack + fused AddrLib detile)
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

cbuffer BlockDetileParams : register(b1) {
    uint bd_width;
    uint bd_height;
    uint bd_depth;
    uint bd_first_slice;
    uint bd_elem_bytes;
    uint bd_bw_log2;
    uint bd_bh_log2;
    uint bd_bd_log2;
    uint bd_log2_align;
    uint bd_thick;
    uint bd_slice_size;
    uint bd_mip_offset;
    uint bd_pitch_blocks;
    uint bd_tail_x;
    uint bd_tail_y;
    uint bd_row_pitch;
    uint bd_depth_pitch;
    uint bd_dst_base;
    uint bd_bc_format;
    uint bd_num_blocks;
    uint bd_detile_enabled;
    uint bd_tiled_blk_count;
    uint bd_pat_y_off;
    uint bd_pat_z_off;
};

StructuredBuffer<DecompJob> g_jobs : register(t0);
ByteAddressBuffer g_src : register(t1);
ByteAddressBuffer g_tables : register(t2);
ByteAddressBuffer g_patterns : register(t3);
RWByteAddressBuffer g_dst : register(u0);
RWStructuredBuffer<uint> g_status : register(u1);
RWByteAddressBuffer g_scratch : register(u2);

static const uint CODEC_RAW_COPY = 0u;
static const uint CODEC_LZ_BLOCK = 1u;
static const uint CODEC_BCPACK_TILE = 2u;
static const uint CODEC_XBOX_BCPACK = 3u;
static const uint CODEC_BCPACK_BLOCKS_DETILE = 4u;
static const uint TOK_ZERO = 0u;
static const uint TOK_DICT = 1u;
static const uint TOK_RAW_BC = 2u;
static const uint TOK_DESC = 3u;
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

// Byte reads from `g_scratch` (all writes use aligned word stores — zero atomics).
uint scratch_u8(uint addr) {
    uint word = g_scratch.Load(addr & ~3u);
    return (word >> ((addr & 3u) * 8u)) & 0xFFu;
}

uint vec_byte(uint4 w0, uint4 w1, uint idx) {
    uint word = (idx < 16u)
        ? ((idx < 8u) ? ((idx < 4u) ? w0.x : w0.y) : ((idx < 12u) ? w0.z : w0.w))
        : ((idx < 24u) ? ((idx < 20u) ? w1.x : w1.y) : ((idx < 28u) ? w1.z : w1.w));
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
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
groupshared uint s_rec_even[16];
groupshared uint s_rec_odd[16];
groupshared uint s_bcp_err;
groupshared uint s_bcp_done;
// 256-slot history & 2-phase resolved-block ring (256 * 29 u32 = 29,696 B).
// Phase 1 (lane 0) resolves sequential ep_ref/ix_ref dependencies into `s_bcp_hist`;
// Phase 2 (all 64 lanes) reconstructs, bit-packs, and writes `g_dst` in parallel.
static const uint BCP_HIST_WORDS = 29u;
groupshared uint s_bcp_hist[BCP_HISTORY * BCP_HIST_WORDS];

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
    a = (a | (a << 2)) & 0x33u;
    a = (a | (a << 1)) & 0x55u;
    b = (b | (b << 2)) & 0x33u;
    b = (b | (b << 1)) & 0x55u;
    return a | (b << 1);
}

void bcp_refs_reg(uint4 r0, bool paired, out uint ep_ref, out uint ix_ref) {
    uint s0 = r0.x & 0xFFu;
    uint s1 = (r0.x >> 8) & 0xFFu;
    uint d = paired ? bcp_interleave(s0, s1) : s0;
    uint ix = paired ? bcp_interleave((r0.x >> 16) & 0xFFu, (r0.x >> 24) & 0xFFu) : s1;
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
    uint he = ((b & 0x01u) | ((b >> 1) & 0x02u) | ((b >> 2) & 0x04u) | ((b >> 3) & 0x08u));
    uint ho = (((b >> 1) & 0x01u) | ((b >> 2) & 0x02u) | ((b >> 3) & 0x04u) | ((b >> 4) & 0x08u));
    int ze = (int)(he >> 1) ^ -(int)(he & 1u);
    int zo = (int)(ho >> 1) ^ -(int)(ho & 1u);
    n0 = odd_first ? zo : ze;
    n1 = odd_first ? ze : zo;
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

uint hist_read_u8(uint slot_base, uint byte_off) {
    uint word = s_bcp_hist[slot_base + (byte_off >> 2)];
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

uint hist_read_u16(uint slot_base, uint word_off, uint u16_idx) {
    uint word = s_bcp_hist[slot_base + word_off + (u16_idx >> 1)];
    return (word >> ((u16_idx & 1u) * 16u)) & 0xFFFFu;
}

int hist_read_i16(uint slot_base, uint word_off, uint u16_idx) {
    uint v = hist_read_u16(slot_base, word_off, u16_idx);
    return (v & 0x8000u) != 0u ? (int)(v | 0xFFFF0000u) : (int)v;
}

uint bcp_plain_ep(uint bc, uint blk, uint r, uint ch) {
    if (r == 0u) return 0u;
    if (r <= blk) {
        uint slot = ((blk - r) & 255u) * BCP_HIST_WORDS;
        return hist_read_u8(slot, ch);
    }
    uint di = r - blk - 1u;
    if (di >= BCP_DICTIONARY) return 0xFFFFFFFFu;
    if (bc == 1u) return tbl_u8(TBL_DICT_BC1_OFF + di * 22u + ch);
    if (bc == 3u) return tbl_u8(TBL_DICT_BC3_OFF + di * 40u + ch);
    if (bc == 4u) return tbl_u8(TBL_DICT_BC4_OFF + di * 18u + ch);
    return tbl_u8(TBL_DICT_BC5_OFF + di * 36u + ch);
}

uint bcp_plain_ix(uint bc, uint blk, uint r, uint idx) {
    if (r == 0u) return 0u;
    if (r <= blk) {
        uint slot = ((blk - r) & 255u) * BCP_HIST_WORDS;
        return hist_read_u8(slot, 8u + idx);
    }
    uint di = r - blk - 1u;
    if (di >= BCP_DICTIONARY) return 0xFFFFFFFFu;
    if (bc == 1u) return tbl_u8(TBL_DICT_BC1_OFF + di * 22u + 6u + idx);
    if (bc == 3u) return tbl_u8(TBL_DICT_BC3_OFF + di * 40u + 8u + idx);
    if (bc == 4u) return tbl_u8(TBL_DICT_BC4_OFF + di * 18u + 2u + idx);
    return tbl_u8(TBL_DICT_BC5_OFF + di * 36u + 4u + idx);
}

bool bcp_decode_plain(uint bc, uint blocks, uint rec_base, uint rec_stride, uint dst_base, uint lane) {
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

    for (uint base_i = 0u; base_i < blocks; base_i += BCP_HISTORY) {
        uint count = min(BCP_HISTORY, blocks - base_i);
        // Phase 1 (lane 0): resolve sequential ep_ref/ix_ref chain into groupshared `s_bcp_hist`.
        if (lane == 0u) {
            bool ok = true;
            for (uint k = 0u; k < count; ++k) {
                uint i = base_i + k;
                uint rec = rec_base + i * rec_stride;
                uint4 r0 = uint4(0u, 0u, 0u, 0u);
                uint4 r1 = uint4(0u, 0u, 0u, 0u);
                if (paired) {
                    r0 = g_scratch.Load4(rec);
                    uint2 r1xy = g_scratch.Load2(rec + 16u);
                    r1 = uint4(r1xy, 0u, 0u);
                } else {
                    r0 = uint4(g_scratch.Load3(rec), 0u);
                }
                uint ep_ref, ix_ref;
                bcp_refs_reg(r0, paired, ep_ref, ix_ref);
                if (ep_ref > i + BCP_DICTIONARY || ix_ref > i + BCP_DICTIONARY) {
                    ok = false;
                    break;
                }
                uint ep[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
                uint ix[32];
                for (uint z = 0u; z < 32u; ++z) ix[z] = 0u;

                if (bc == 1u) {
                    ep[0] = bcp_zz8(vec_byte(r0, r1, 2u), 5u);
                    ep[1] = bcp_zz8(vec_byte(r0, r1, 3u), 6u);
                    ep[2] = bcp_zz8(vec_byte(r0, r1, 4u), 5u);
                    ep[3] = bcp_zz8(vec_byte(r0, r1, 5u), 5u);
                    ep[4] = bcp_zz8(vec_byte(r0, r1, 6u), 6u);
                    ep[5] = bcp_zz8(vec_byte(r0, r1, 7u), 5u);
                    for (uint q = 0u; q < 4u; ++q) {
                        uint v = tbl_u8(TBL_RANK1_OFF + vec_byte(r0, r1, 8u + q));
                        uint qb = (q >> 1) * 8u + (q & 1u) * 2u;
                        ix[qb + 0u] = v & 3u;
                        ix[qb + 1u] = (v >> 2) & 3u;
                        ix[qb + 4u] = (v >> 4) & 3u;
                        ix[qb + 5u] = (v >> 6) & 3u;
                    }
                } else if (bc == 3u) {
                    ep[0] = bcp_zz8(vec_byte(r0, r1, 14u), 5u);
                    ep[1] = bcp_zz8(vec_byte(r0, r1, 16u), 6u);
                    ep[2] = bcp_zz8(vec_byte(r0, r1, 18u), 5u);
                    ep[3] = bcp_zz8(vec_byte(r0, r1, 15u), 5u);
                    ep[4] = bcp_zz8(vec_byte(r0, r1, 17u), 6u);
                    ep[5] = bcp_zz8(vec_byte(r0, r1, 19u), 5u);
                    ep[6] = bcp_zz8(vec_byte(r0, r1, 4u), 8u);
                    ep[7] = bcp_zz8(vec_byte(r0, r1, 5u), 8u);
                    for (uint kk = 0u; kk < 8u; ++kk) {
                        uint v = tbl_u8(TBL_RANK3A_OFF + (vec_byte(r0, r1, 6u + kk) & 63u));
                        ix[2u * kk] = v & 7u;
                        ix[2u * kk + 1u] = (v >> 4) & 7u;
                    }
                    for (uint q = 0u; q < 4u; ++q) {
                        uint v = tbl_u8(TBL_RANK3C_OFF + vec_byte(r0, r1, 20u + q));
                        uint qb = 16u + (q >> 1) * 8u + (q & 1u) * 2u;
                        ix[qb + 0u] = v & 3u;
                        ix[qb + 1u] = (v >> 2) & 3u;
                        ix[qb + 4u] = (v >> 4) & 3u;
                        ix[qb + 5u] = (v >> 6) & 3u;
                    }
                } else if (bc == 4u) {
                    ep[0] = bcp_zz8(vec_byte(r0, r1, 2u), 8u);
                    ep[1] = bcp_zz8(vec_byte(r0, r1, 3u), 8u);
                    for (uint kk = 0u; kk < 8u; ++kk) {
                        uint v = tbl_u8(TBL_RANK4_OFF + (vec_byte(r0, r1, 4u + kk) & 63u));
                        ix[2u * kk] = v & 7u;
                        ix[2u * kk + 1u] = (v >> 4) & 7u;
                    }
                } else {
                    for (uint c = 0u; c < 4u; ++c) {
                        ep[c] = bcp_zz8(vec_byte(r0, r1, 4u + c), 8u);
                    }
                    for (uint kk = 0u; kk < 16u; ++kk) {
                        uint v = tbl_u8(TBL_RANK5_OFF + (vec_byte(r0, r1, 8u + kk) & 63u));
                        ix[2u * kk] = v & 7u;
                        ix[2u * kk + 1u] = (v >> 4) & 7u;
                    }
                }

                for (uint c = 0u; c < ep_count; ++c) {
                    uint rv = bcp_plain_ep(bc, i, ep_ref, c);
                    if (rv == 0xFFFFFFFFu) { ok = false; break; }
                    ep[c] = (ep[c] + rv) & ((1u << ep_bits[c]) - 1u);
                }
                if (!ok) break;
                for (uint p = 0u; p < ix_count; ++p) {
                    uint rv = bcp_plain_ix(bc, i, ix_ref, p);
                    if (rv == 0xFFFFFFFFu) { ok = false; break; }
                    uint bits = (p < ix_hi_count) ? ix_bits_hi : 2u;
                    ix[p] = (ix[p] + rv) & ((1u << bits) - 1u);
                }
                if (!ok) break;

                uint hslot = (i & 255u) * BCP_HIST_WORDS;
                s_bcp_hist[hslot + 0u] = ep[0] | (ep[1] << 8) | (ep[2] << 16) | (ep[3] << 24);
                s_bcp_hist[hslot + 1u] = ep[4] | (ep[5] << 8) | (ep[6] << 16) | (ep[7] << 24);
                for (uint m = 0u; m < 8u; ++m) {
                    uint pb = m * 4u;
                    s_bcp_hist[hslot + 2u + m] =
                        ix[pb] | (ix[pb + 1u] << 8) | (ix[pb + 2u] << 16) | (ix[pb + 3u] << 24);
                }
            }
            s_bcp_err = ok ? 0u : 1u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (s_bcp_err != 0u) return false;

        // Phase 2 (all 64 lanes): parallel block pack and coalesced write to `g_dst`.
        for (uint k = lane; k < count; k += 64u) {
            uint i = base_i + k;
            uint hslot = (i & 255u) * BCP_HIST_WORDS;
            uint ep0w = s_bcp_hist[hslot + 0u];
            uint ep1w = s_bcp_hist[hslot + 1u];
            uint ep[8] = {
                ep0w & 0xFFu, (ep0w >> 8) & 0xFFu, (ep0w >> 16) & 0xFFu, (ep0w >> 24) & 0xFFu,
                ep1w & 0xFFu, (ep1w >> 8) & 0xFFu, (ep1w >> 16) & 0xFFu, (ep1w >> 24) & 0xFFu
            };
            uint ixA[16];
            uint ixB[16];
            for (uint m = 0u; m < 4u; ++m) {
                uint wa = s_bcp_hist[hslot + 2u + m];
                ixA[m * 4u + 0u] = wa & 0xFFu;
                ixA[m * 4u + 1u] = (wa >> 8) & 0xFFu;
                ixA[m * 4u + 2u] = (wa >> 16) & 0xFFu;
                ixA[m * 4u + 3u] = (wa >> 24) & 0xFFu;
                if (paired) {
                    uint wb = s_bcp_hist[hslot + 6u + m];
                    ixB[m * 4u + 0u] = wb & 0xFFu;
                    ixB[m * 4u + 1u] = (wb >> 8) & 0xFFu;
                    ixB[m * 4u + 2u] = (wb >> 16) & 0xFFu;
                    ixB[m * 4u + 3u] = (wb >> 24) & 0xFFu;
                } else {
                    ixB[m * 4u + 0u] = 0u;
                    ixB[m * 4u + 1u] = 0u;
                    ixB[m * 4u + 2u] = 0u;
                    ixB[m * 4u + 3u] = 0u;
                }
            }
            if (bc == 1u) {
                g_dst.Store2(dst_base + i * 8u, bcp_pack_bc1(ep, ixA));
            } else if (bc == 4u) {
                g_dst.Store2(dst_base + i * 8u, bcp_pack_bc4(ep[0], ep[1], ixA));
            } else if (bc == 3u) {
                g_dst.Store4(dst_base + i * 16u, uint4(bcp_pack_bc4(ep[6], ep[7], ixA), bcp_pack_bc1(ep, ixB)));
            } else {
                g_dst.Store4(dst_base + i * 16u, uint4(bcp_pack_bc4(ep[0], ep[1], ixA), bcp_pack_bc4(ep[2], ep[3], ixB)));
            }
        }
        GroupMemoryBarrierWithGroupSync();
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

bool bcp_decode_bc6(uint blocks, uint rec_base, uint dst_base, uint lane) {
    // BC6H history layout inside `s_bcp_hist[slot]`:
    //   word 0     : mode | (part << 8)
    //   words 1..6 : ep[4][3] packed 2 u16 per word (12 values)
    //   words 7..14: ix[16]   packed 2 i16 per word (16 values)
    for (uint base_i = 0u; base_i < blocks; base_i += BCP_HISTORY) {
        uint count = min(BCP_HISTORY, blocks - base_i);
        // Phase 1 (lane 0): sequential ref resolution into groupshared `s_bcp_hist`.
        if (lane == 0u) {
            bool ok = true;
            for (uint k = 0u; k < count; ++k) {
                uint i = base_i + k;
                uint rec = rec_base + i * 32u;
                uint4 r0 = g_scratch.Load4(rec);
                uint4 r1 = g_scratch.Load4(rec + 16u);
                uint ep_ref, ix_ref;
                bcp_refs_reg(r0, true, ep_ref, ix_ref);
                if (ep_ref > i + BCP_DICTIONARY || ix_ref > i + BCP_DICTIONARY) { ok = false; break; }
                uint mode = (vec_byte(r0, r1, 30u) + 1u) & 0xFFu;
                if (mode < 1u || mode > 14u) { ok = false; break; }
                bool two = mode < 11u;
                uint shift[4];
                for (uint sk = 0u; sk < 4u; ++sk) shift[sk] = 16u - bc6_bits_of(mode, sk);

                uint e0[3] = {
                    bcp_zz16(bcp_wide(vec_byte(r0, r1, 4u), vec_byte(r0, r1, 5u))),
                    bcp_zz16(bcp_wide(vec_byte(r0, r1, 6u), vec_byte(r0, r1, 7u))),
                    bcp_zz16(bcp_wide(vec_byte(r0, r1, 8u), vec_byte(r0, r1, 9u)))
                };
                uint e1[3] = {
                    bcp_zz16(bcp_wide(vec_byte(r0, r1, 10u), vec_byte(r0, r1, 11u))),
                    bcp_zz16(bcp_wide(vec_byte(r0, r1, 12u), vec_byte(r0, r1, 13u))),
                    bcp_zz16(bcp_wide(vec_byte(r0, r1, 14u), vec_byte(r0, r1, 15u)))
                };
                uint e2[3] = {
                    two ? bcp_zz16(vec_byte(r0, r1, 16u)) : e0[0],
                    two ? bcp_zz16(vec_byte(r0, r1, 18u)) : e0[1],
                    two ? bcp_zz16(vec_byte(r0, r1, 20u)) : e0[2]
                };
                uint e3[3] = {
                    two ? bcp_zz16(vec_byte(r0, r1, 17u)) : e1[0],
                    two ? bcp_zz16(vec_byte(r0, r1, 19u)) : e1[1],
                    two ? bcp_zz16(vec_byte(r0, r1, 21u)) : e1[2]
                };

                uint ref_ep[4][3];
                uint ep_hist_slot = ((i - ep_ref) & 255u) * BCP_HIST_WORDS;
                uint ep_dict_base = (ep_ref > i) ? (TBL_DICT_BC6_OFF + (ep_ref - i - 1u) * 58u + 1u) : 0u;
                for (uint ek = 0u; ek < 4u; ++ek) {
                    for (uint c = 0u; c < 3u; ++c) {
                        uint flat = ek * 3u + c;
                        if (ep_ref == 0u) {
                            ref_ep[ek][c] = 0u;
                        } else if (ep_ref <= i) {
                            ref_ep[ek][c] = hist_read_u16(ep_hist_slot, 1u, flat);
                        } else {
                            ref_ep[ek][c] = tbl_u16(ep_dict_base + flat * 2u);
                        }
                    }
                }
                uint ep[4][3];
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

                uint ix_hist_slot = ((i - ix_ref) & 255u) * BCP_HIST_WORDS;
                uint ix_dict_base = (ix_ref > i) ? (TBL_DICT_BC6_OFF + (ix_ref - i - 1u) * 58u) : 0u;
                uint rmode = 11u;
                if (ix_ref == 0u) {
                    rmode = 11u;
                } else if (ix_ref <= i) {
                    rmode = s_bcp_hist[ix_hist_slot + 0u] & 0xFFu;
                } else {
                    rmode = tbl_u8(ix_dict_base + 25u);
                }
                uint bits = two ? 3u : 4u;
                uint rbits = (rmode >= 1u && rmode <= 10u) ? 3u : ((rmode >= 11u && rmode <= 14u) ? 4u : 0u);
                int ix[16];
                for (uint kk = 0u; kk < 8u; ++kk) {
                    int n0, n1;
                    bcp_nibbles(vec_byte(r0, r1, 22u + kk), kk < 6u, n0, n1);
                    for (uint h = 0u; h < 2u; ++h) {
                        uint p = 2u * kk + h;
                        int rv = 0;
                        if (ix_ref == 0u) {
                            rv = 0;
                        } else if (ix_ref <= i) {
                            rv = hist_read_i16(ix_hist_slot, 7u, p);
                        } else {
                            rv = tbl_i16(ix_dict_base + 26u + p * 2u);
                        }
                        ix[p] = bcp_add_index(h == 0u ? n0 : n1, bits, rv, rbits);
                    }
                }

                uint part = vec_byte(r0, r1, 31u) & 31u;
                uint hslot = (i & 255u) * BCP_HIST_WORDS;
                s_bcp_hist[hslot + 0u] = mode | (part << 8);
                s_bcp_hist[hslot + 1u] = ep[0][0] | (ep[0][1] << 16);
                s_bcp_hist[hslot + 2u] = ep[0][2] | (ep[1][0] << 16);
                s_bcp_hist[hslot + 3u] = ep[1][1] | (ep[1][2] << 16);
                s_bcp_hist[hslot + 4u] = ep[2][0] | (ep[2][1] << 16);
                s_bcp_hist[hslot + 5u] = ep[2][2] | (ep[3][0] << 16);
                s_bcp_hist[hslot + 6u] = ep[3][1] | (ep[3][2] << 16);
                for (uint m = 0u; m < 8u; ++m) {
                    s_bcp_hist[hslot + 7u + m] =
                        ((uint)ix[2u * m] & 0xFFFFu) | (((uint)ix[2u * m + 1u] & 0xFFFFu) << 16);
                }
            }
            s_bcp_err = ok ? 0u : 1u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (s_bcp_err != 0u) return false;

        // Phase 2 (all 64 lanes): parallel 128-bit BC6H bit-pack and coalesced write to `g_dst`.
        for (uint k = lane; k < count; k += 64u) {
            uint i = base_i + k;
            uint hslot = (i & 255u) * BCP_HIST_WORDS;
            uint hdr = s_bcp_hist[hslot + 0u];
            uint mode = hdr & 0xFFu;
            uint part = (hdr >> 8) & 31u;
            bool two = mode < 11u;
            uint shift[4];
            for (uint sk = 0u; sk < 4u; ++sk) shift[sk] = 16u - bc6_bits_of(mode, sk);
            uint e1w = s_bcp_hist[hslot + 1u];
            uint e2w = s_bcp_hist[hslot + 2u];
            uint e3w = s_bcp_hist[hslot + 3u];
            uint e4w = s_bcp_hist[hslot + 4u];
            uint e5w = s_bcp_hist[hslot + 5u];
            uint e6w = s_bcp_hist[hslot + 6u];
            uint ep[4][3] = {
                { e1w & 0xFFFFu, e1w >> 16, e2w & 0xFFFFu },
                { e2w >> 16, e3w & 0xFFFFu, e3w >> 16 },
                { e4w & 0xFFFFu, e4w >> 16, e5w & 0xFFFFu },
                { e5w >> 16, e6w & 0xFFFFu, e6w >> 16 }
            };
            uint bits = two ? 3u : 4u;
            uint anchor = two ? ANCHOR2[part] : 0u;
            uint4 w = uint4(0u, 0u, 0u, 0u);
            uint at = 0u;
            bc6_write_header(w, at, mode, part, ep, shift);
            for (uint m = 0u; m < 8u; ++m) {
                uint pair = s_bcp_hist[hslot + 7u + m];
                for (uint h = 0u; h < 2u; ++h) {
                    uint p = 2u * m + h;
                    uint raw_ix = (h == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                    bool is_short = (p == 0u || p == anchor);
                    uint v = (raw_ix + (1u << (bits - 1u))) & 0xFFFFu;
                    bits_put(w, at, v, bits - (is_short ? 1u : 0u));
                }
            }
            g_dst.Store4(dst_base + i * 16u, w);
        }
        GroupMemoryBarrierWithGroupSync();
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

uint bcp_magic_u32(uint fb) {
    return (fb <= 1u) ? 0u : ((0xFFFFFFFFu / fb) + 1u);
}

uint bcp_div_magic(uint offset, uint fb, uint magic) {
    if (fb <= 1u) return offset;
    return (((offset * (magic & 0xFFFFu)) >> 16) + offset * (magic >> 16)) >> 16;
}

uint bcp_bc7_stored_byte(uint4 r0, uint4 r1, bool three, uint row, uint col) {
    if (row == 0u) {
        if (col < 6u) return vec_byte(r0, r1, 4u + col);
        return three ? 0u : vec_byte(r0, r1, 4u + col);
    }
    if (row == 1u) {
        if (col < 6u) return vec_byte(r0, r1, 12u + col);
        return three ? 0u : vec_byte(r0, r1, 12u + col);
    }
    if (col < 2u) return vec_byte(r0, r1, 20u + col);
    if (!three) return 0u;
    if (col < 4u) return vec_byte(r0, r1, 8u + col);
    if (col < 6u) return vec_byte(r0, r1, 14u + col);
    return 0u;
}

bool bcp_decode_bc7(uint blocks, uint rec_base, uint dst_base, uint lane) {
    static const uint IX_BITS0[8] = { 3u, 3u, 2u, 2u, 3u, 2u, 4u, 2u };
    static const uint IX_BITS1[8] = { 0u, 0u, 0u, 0u, 2u, 2u, 0u, 0u };
    static const uint OFF0[4] = { 22u, 24u, 26u, 28u };
    static const uint OFF1[4] = { 12u, 14u, 16u, 20u };

    // BC7 history layout inside `s_bcp_hist[slot]` (29 words = 1:1 mapped to lanes 0..28):
    //   word 0      (lane 0)     : ctrl | (bits0 << 16) | (bits1 << 24)
    //   words 1..12 (lanes 1..12): rows[3][8] packed 2 u16 per word (rr=(l-1)/4, col_pair=(l-1)%4)
    //   words 13..20(lanes 13..20): ix0[16]   packed 2 i16 per word
    //   words 21..28(lanes 21..28): ix1[16]   packed 2 i16 per word
    for (uint base_i = 0u; base_i < blocks; base_i += BCP_HISTORY) {
        uint count = min(BCP_HISTORY, blocks - base_i);
        // Phase 1 (29 lanes parallel per block, zero local array spills):
        // All 64 lanes step uniformly so `GroupMemoryBarrierWithGroupSync()` stays deadlock-free.
        bool ok = true;
        for (uint k = 0u; k < count; ++k) {
            uint i = base_i + k;
            bool bad = false;
            if (lane < BCP_HIST_WORDS) {
                uint rec = rec_base + i * 32u;
                uint4 r0 = g_scratch.Load4(rec);
                uint4 r1 = g_scratch.Load4(rec + 16u);
                uint ep_ref, ix_ref;
                bcp_refs_reg(r0, true, ep_ref, ix_ref);
                if (ep_ref > i + BCP_DICTIONARY || ix_ref > i + BCP_DICTIONARY) {
                    bad = true;
                } else {
                    uint cidx = ((vec_byte(r0, r1, 31u) & 15u) << 5) | (vec_byte(r0, r1, 30u) & 31u);
                    uint ctrl_word = g_tables.Load(TBL_CTRL7_OFF + ((cidx & ~1u) * 2u));
                    uint ctrl = (ctrl_word >> ((cidx & 1u) * 16u)) & 0xFFFFu;
                    if (ctrl == 0u) {
                        bad = true;
                    } else {
                        uint mode = ctrl & 7u;
                        uint subsets = (ctrl & 0xFFu) >> 6;
                        uint bits0 = IX_BITS0[mode];
                        uint bits1 = IX_BITS1[mode];
                        uint hslot = (i & 255u) * BCP_HIST_WORDS;
                        uint out_word = 0u;
                        if (lane == 0u) {
                            out_word = (ctrl & 0xFFFFu) | (bits0 << 16) | (bits1 << 24);
                        } else if (lane <= 12u) {
                            uint ep_idx = lane - 1u;
                            uint rr = ep_idx >> 2;
                            uint cp = ep_idx & 3u;
                            if (rr < subsets) {
                                uint pr0, pr1, pr2, pr3;
                                uint rot = (mode == 4u || mode == 5u) ? ((ctrl >> 3) & 3u) : 0u;
                                static const uint B0[8] = {4u,6u,5u,7u,5u,7u,7u,5u};
                                static const uint B3[8] = {0u,0u,0u,0u,6u,8u,7u,5u};
                                pr0 = B0[mode]; pr1 = pr0; pr2 = pr0; pr3 = B3[mode];
                                if (rot == 1u) { uint t = pr3; pr3 = pr0; pr0 = t; }
                                else if (rot == 2u) { uint t = pr3; pr3 = pr1; pr1 = t; }
                                else if (rot == 3u) { uint t = pr3; pr3 = pr2; pr2 = t; }
                                else if (bc7_pbits(mode)) { pr0 += 1u; }
                                uint pr = (cp == 0u) ? pr0 : ((cp == 1u) ? pr1 : ((cp == 2u) ? pr2 : pr3));
                                if (pr > 0u) {
                                    bool three = (subsets == 3u);
                                    uint ep_hist_slot = ((i - ep_ref) & 255u) * BCP_HIST_WORDS;
                                    uint ep_dict_base = (ep_ref > i) ? (TBL_DICT_BC7_OFF + (ep_ref - i - 1u) * 116u) : 0u;
                                    uint rctrl = (ep_ref == 0u) ? 0u : ((ep_ref <= i) ? (s_bcp_hist[ep_hist_slot] & 0xFFFFu) : tbl_u16(ep_dict_base));
                                    uint common = min(subsets, (rctrl & 0xFFu) >> 6);
                                    uint rrow = (rr < common) ? rr : 0u;
                                    uint mask = (0xFFFFu << (16u - pr)) & 0xFFFFu;
                                    uint c0 = cp * 2u;
                                    uint c1 = c0 + 1u;
                                    uint v0 = bcp_bc7_stored_byte(r0, r1, three, rr, c0);
                                    uint v1 = bcp_bc7_stored_byte(r0, r1, three, rr, c1);
                                    uint res0 = (((v0 >> 1) ^ (0u - (v0 & 1u))) << (16u - pr)) & 0xFFFFu;
                                    uint res1 = (((v1 >> 1) ^ (0u - (v1 & 1u))) << (16u - pr)) & 0xFFFFu;
                                    uint bv0 = 0u, bv1 = 0u;
                                    if (ep_ref != 0u) {
                                        if (ep_ref <= i) {
                                            uint hw = s_bcp_hist[ep_hist_slot + 1u + rrow * 4u + cp];
                                            bv0 = hw & 0xFFFFu;
                                            bv1 = hw >> 16;
                                        } else {
                                            uint db = ep_dict_base + 2u + (rrow * 8u + c0) * 2u;
                                            bv0 = tbl_u16(db);
                                            bv1 = tbl_u16(db + 2u);
                                        }
                                    }
                                    uint r_c0 = ((bv0 & mask) + res0) & 0xFFFFu;
                                    uint r_c1 = ((bv1 & mask) + res1) & 0xFFFFu;
                                    out_word = r_c0 | (r_c1 << 16);
                                }
                            }
                        } else {
                            bool is_set1 = (lane >= 21u);
                            uint sb = is_set1 ? bits1 : bits0;
                            if (sb > 0u) {
                                uint m = is_set1 ? (lane - 21u) : (lane - 13u);
                                uint kk = m >> 1;
                                uint bb = m & 1u;
                                uint off = (is_set1 ? OFF1[kk] : OFF0[kk]) + bb;
                                int n0, n1;
                                bcp_nibbles(vec_byte(r0, r1, off), kk < 3u, n0, n1);
                                uint ix_hist_slot = ((i - ix_ref) & 255u) * BCP_HIST_WORDS;
                                uint ix_dict_base = (ix_ref > i) ? (TBL_DICT_BC7_OFF + (ix_ref - i - 1u) * 116u) : 0u;
                                uint rb = 0u;
                                int rv0 = 0, rv1 = 0;
                                if (ix_ref != 0u) {
                                    if (ix_ref <= i) {
                                        uint hw0 = s_bcp_hist[ix_hist_slot];
                                        rb = is_set1 ? ((hw0 >> 24) & 0xFFu) : ((hw0 >> 16) & 0xFFu);
                                        uint hw = s_bcp_hist[ix_hist_slot + lane];
                                        rv0 = (hw & 0x8000u) != 0u ? (int)(hw | 0xFFFF0000u) : (int)(hw & 0xFFFFu);
                                        uint hhi = hw >> 16;
                                        rv1 = (hhi & 0x8000u) != 0u ? (int)(hhi | 0xFFFF0000u) : (int)hhi;
                                    } else {
                                        rb = tbl_u8(ix_dict_base + (is_set1 ? 51u : 50u));
                                        uint db = ix_dict_base + (is_set1 ? 84u : 52u) + m * 4u;
                                        rv0 = tbl_i16(db);
                                        rv1 = tbl_i16(db + 2u);
                                    }
                                }
                                uint ov0 = (uint)bcp_add_index(n0, sb, rv0, rb) & 0xFFFFu;
                                uint ov1 = (uint)bcp_add_index(n1, sb, rv1, rb) & 0xFFFFu;
                                out_word = ov0 | (ov1 << 16);
                            }
                        }
                        s_bcp_hist[hslot + lane] = out_word;
                    }
                }
            }
            if (lane == 0u) {
                s_bcp_err = bad ? 1u : 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            if (s_bcp_err != 0u) {
                ok = false;
                break;
            }
        }
        if (!ok) return false;

        // Phase 2 (all 64 lanes): parallel 128-bit BC7 bit-pack and coalesced write to `g_dst`.
        for (uint k = lane; k < count; k += 64u) {
            uint i = base_i + k;
            uint hslot = (i & 255u) * BCP_HIST_WORDS;
            uint hdr = s_bcp_hist[hslot + 0u];
            uint ctrl = hdr & 0xFFFFu;
            uint bits0 = (hdr >> 16) & 0xFFu;
            uint bits1 = (hdr >> 24) & 0xFFu;
            uint mode = ctrl & 7u;
            uint subsets = (ctrl & 0xFFu) >> 6;
            uint prec[4];
            bc7_precision(ctrl, prec);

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
                    uint flat = (e >> 1) * 8u + 2u * ch + (e & 1u);
                    uint f = hist_read_u16(hslot, 1u, flat) >> (16u - pr);
                    bits_put(w, at, f >> drop, pr - drop);
                }
            }
            if (mode == 1u) {
                for (uint row = 0u; row < subsets; ++row) {
                    bits_put(w, at, (hist_read_u16(hslot, 1u, row * 8u) >> (16u - prec[0])) & 1u, 1u);
                }
            } else if (bc7_pbits(mode)) {
                for (uint e = 0u; e < ends; ++e) {
                    uint flat = (e >> 1) * 8u + (e & 1u);
                    bits_put(w, at, (hist_read_u16(hslot, 1u, flat) >> (16u - prec[0])) & 1u, 1u);
                }
            }
            uint a1 = (subsets == 2u) ? ANCHOR2[part] : ((subsets == 3u) ? ANCHOR3A[part] : 0u);
            uint a2 = (subsets == 3u) ? ANCHOR3B[part] : 0u;
            for (uint pass_i = 0u; pass_i < 2u; ++pass_i) {
                uint set = (mode == 4u) ? (1u - pass_i) : pass_i;
                if (pass_i == 1u && mode != 4u && mode != 5u) break;
                uint sb = (set == 0u) ? bits0 : bits1;
                uint hw_off = (set == 0u) ? 13u : 21u;
                for (uint m = 0u; m < 8u; ++m) {
                    uint pair = s_bcp_hist[hslot + hw_off + m];
                    for (uint h = 0u; h < 2u; ++h) {
                        uint p = 2u * m + h;
                        bool is_anchor = (p == 0u || (subsets >= 2u && p == a1) || (subsets == 3u && p == a2));
                        uint val = (h == 0u) ? (pair & 0xFFFFu) : (pair >> 16);
                        bits_put(w, at, val, sb - (is_anchor ? 1u : 0u));
                    }
                }
            }
            g_dst.Store4(dst_base + i * 16u, w);
        }
        GroupMemoryBarrierWithGroupSync();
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

    uint max_rounds = (job.src_len + total) * 4u + 1024u;
    if (WaveGetLaneCount() >= 16u) {
        // Fast path: wave 0 holds all 12/16 rANS lanes + cached model tables in
        // private registers and uses WaveActiveBallot/WaveReadLaneAt with ZERO
        // threadgroup barriers and ZERO udiv in the inner symbol loop!
        if (lane < WaveGetLaneCount()) {
            bool is_lane = (lane < num_lanes);
            uint w_width = is_lane ? bcp_lane_width(bc, lane) : 0u;
            uint w_phase = 0u;
            bool w_long = false;
            bool w_reset = false;
            bool w_need = true;
            bool w_has_latch = false;
            uint w_latch = 0u;
            bool w_has_out = false;
            uint w_out = 0u;
            bool w_stalled = false;
            uint w_x = 0u;
            uint w_left = 0u;
            uint w_zeros = 0u;
            uint w_rem = total;
            uint rec_even = 0u;
            uint rec_odd = 0u;
            // Per-lane scalar-register cache of active rANS model (reloaded only on phase 0).
            uint st1 = 0u, st2 = 0u, st3 = 0u, st4 = 0u, st5 = 0u, st6 = 0u, st7 = 0u, st8 = 0u;
            uint fb0 = 0u, fb1 = 0u, fb2 = 0u, fb3 = 0u, fb4 = 0u, fb5 = 0u, fb6 = 0u, fb7 = 0u, fb8 = 0u;
            uint mg1 = 0u, mg2 = 0u, mg3 = 0u, mg4 = 0u, mg5 = 0u, mg6 = 0u, mg7 = 0u, mg8 = 0u;

            uint active_bit = is_lane ? (1u << lane) : 0u;
            uint prefix_mask = is_lane ? (active_bit - 1u) : 0u;
            uint src_pos = 0u;
            uint win_base = 0u;
            uint win_end = 0u;
            uint win_word = 0u;
            uint pos = 0u;
            uint done_mask = 0u;
            uint idle = 0u;
            uint blk_rec_off = 0u;
            uint round_idx = 0u;
            bool w_err = false;
            bool w_done = false;

            [loop]
            while (round_idx < max_rounds) {
                round_idx += 1u;
                bool did_move = false;
                bool step_err = false;

                if (is_lane && !w_stalled && w_phase != 5u) {
                    uint prev_phase = w_phase;
                    if (prev_phase < 3u) {
                        if (w_has_latch) {
                            uint b = w_latch;
                            w_has_latch = false;
                            w_need = true;
                            if (prev_phase == 0u) {
                                uint grp = w_width - (b >> 6);
                                uint model = grp * 16u + (b & 15u);
                                uint sb = TBL_START_OFF + model * 40u;
                                uint frb = TBL_FREQ_OFF + model * 36u;
                                uint4 s14 = g_tables.Load4(sb + 4u);
                                uint4 s58 = g_tables.Load4(sb + 20u);
                                st1 = s14.x; st2 = s14.y; st3 = s14.z; st4 = s14.w;
                                st5 = s58.x; st6 = s58.y; st7 = s58.z; st8 = s58.w;
                                uint4 f03 = g_tables.Load4(frb);
                                uint4 f47 = g_tables.Load4(frb + 16u);
                                fb0 = f03.x; fb1 = f03.y; fb2 = f03.z; fb3 = f03.w;
                                fb4 = f47.x; fb5 = f47.y; fb6 = f47.z; fb7 = f47.w;
                                fb8 = g_tables.Load(frb + 32u);
                                mg1 = bcp_magic_u32(fb1); mg2 = bcp_magic_u32(fb2);
                                mg3 = bcp_magic_u32(fb3); mg4 = bcp_magic_u32(fb4);
                                mg5 = bcp_magic_u32(fb5); mg6 = bcp_magic_u32(fb6);
                                mg7 = bcp_magic_u32(fb7); mg8 = bcp_magic_u32(fb8);
                                w_reset = (b & 0x10u) != 0u;
                                w_long = (b & 0x20u) != 0u;
                                w_left = 0u;
                                w_phase = 1u;
                            } else if (prev_phase == 1u && w_long) {
                                w_left = b;
                                w_phase = 2u;
                            } else if (prev_phase == 1u) {
                                w_left = b + 1u;
                                w_phase = 3u;
                            } else {
                                w_left = ((b << 8) | w_left) + 257u;
                                w_phase = 3u;
                            }
                            did_move = (w_phase != prev_phase);
                        }
                    } else {
                        if (prev_phase == 3u && w_x < BCP_LOW && w_has_latch) {
                            w_has_latch = false;
                            w_left -= 1u;
                            w_x = (w_x << 8) | w_latch;
                        }
                        if (w_reset && w_left == 0u) {
                            if (w_x != 0u && w_x < BCP_LOW && w_zeros < 2u) { w_x <<= 8; w_zeros += 1u; }
                            if (w_x != 0u && w_x < BCP_LOW && w_zeros < 2u) { w_x <<= 8; w_zeros += 1u; }
                        }
                        w_need = (prev_phase == 3u && w_left != 0u && !w_has_latch);
                        uint before = w_x;
                        if (before > BCP_LOW && w_rem != 0u) {
                            uint slot = before & 0xFFFFu;
                            if (slot == 0u) {
                                step_err = true;
                            } else {
                                uint sym = 0u;
                                uint f = 0u;
                                uint rem = 0u;
                                if (slot < st1) {
                                    f = fb0 - 1u;
                                    rem = slot - 1u;
                                } else {
                                    uint b = 1u;
                                    uint st = st1;
                                    uint fb = fb1;
                                    uint mg = mg1;
                                    if (slot >= st5) {
                                        if (slot >= st7) {
                                            if (slot >= st8) { b = 8u; st = st8; fb = fb8; mg = mg8; }
                                            else             { b = 7u; st = st7; fb = fb7; mg = mg7; }
                                        } else {
                                            if (slot >= st6) { b = 6u; st = st6; fb = fb6; mg = mg6; }
                                            else             { b = 5u; st = st5; fb = fb5; mg = mg5; }
                                        }
                                    } else if (slot >= st3) {
                                        if (slot >= st4) { b = 4u; st = st4; fb = fb4; mg = mg4; }
                                        else             { b = 3u; st = st3; fb = fb3; mg = mg3; }
                                    } else if (slot >= st2) {
                                        b = 2u; st = st2; fb = fb2; mg = mg2;
                                    }
                                    uint off = slot - st;
                                    uint q = bcp_div_magic(off, fb, mg);
                                    sym = (1u << (b - 1u)) + q;
                                    f = fb;
                                    rem = off - q * fb;
                                }
                                w_x = (before >> 16) * f + rem;
                                w_out = sym;
                                w_has_out = true;
                                w_rem -= 1u;
                            }
                        }
                        if (!step_err) {
                            bool read = (prev_phase == 3u && w_left == 0u);
                            bool drained = (prev_phase == 4u && before <= BCP_LOW);
                            uint next_phase = prev_phase;
                            if ((read || drained) && w_rem == 0u) {
                                next_phase = 5u;
                                w_need = false;
                            } else if (read && before != BCP_LOW) {
                                next_phase = 4u;
                            } else if (read || drained) {
                                if (w_reset && before != BCP_LOW) {
                                    step_err = true;
                                } else {
                                    next_phase = 0u;
                                    w_zeros = 0u;
                                    w_need = !w_has_latch;
                                    if (w_reset) w_x = 0u;
                                }
                            }
                            w_phase = next_phase;
                            did_move = (next_phase != prev_phase);
                        }
                    }
                }

                if ((WaveActiveBallot(step_err).x & full_mask) != 0u) {
                    w_err = true;
                    break;
                }

                bool waiting = is_lane && w_has_out && ((done_mask & active_bit) != 0u);
                bool want_byte = is_lane && w_need && !waiting;
                uint want_mask = WaveActiveBallot(want_byte).x & full_mask;
                uint slot_idx = countbits(want_mask & prefix_mask);
                uint rem_src = (src_pos < job.src_len) ? (job.src_len - src_pos) : 0u;
                uint taken = min(min(countbits(want_mask), BCP_ROUND_BYTES), rem_src);
                // Coalesced 64-byte wave-resident source window (reloads every ~8 rounds).
                if (taken > 0u && src_pos + taken > win_end) {
                    win_base = src_pos & ~3u;
                    uint load_off = job.src_offset + win_base + lane * 4u;
                    win_word = (lane < 16u && (win_base + lane * 4u) < job.src_len)
                        ? g_src.Load(load_off)
                        : 0u;
                    win_end = win_base + 64u;
                }
                bool granted = want_byte && (slot_idx < taken);
                uint byte_off = src_pos + slot_idx - win_base;
                uint word_lane = min(byte_off >> 2, 15u);
                uint fetched_word = WaveReadLaneAt(win_word, word_lane);
                if (granted) {
                    w_latch = (fetched_word >> ((byte_off & 3u) * 8u)) & 0xFFu;
                    w_has_latch = true;
                }
                src_pos += taken;
                w_stalled = waiting || (want_byte && !granted);

                bool emit = is_lane && !w_stalled && w_has_out;
                uint emit_mask = WaveActiveBallot(emit).x & full_mask;
                if (emit) {
                    if (per == 2u && (pos & 1u) == 0u) rec_even = w_out;
                    else rec_odd = w_out;
                    w_has_out = false;
                }
                done_mask |= emit_mask;
                bool block_done = (done_mask == full_mask);
                if (block_done) {
                    if (per == 1u) {
                        uint l1 = min(lane + 1u, num_lanes - 1u);
                        uint l2 = min(lane + 2u, num_lanes - 1u);
                        uint l3 = min(lane + 3u, num_lanes - 1u);
                        uint b0 = rec_odd;
                        uint b1 = WaveReadLaneAt(rec_odd, l1);
                        uint b2 = WaveReadLaneAt(rec_odd, l2);
                        uint b3 = WaveReadLaneAt(rec_odd, l3);
                        if (is_lane && (lane & 3u) == 0u) {
                            g_scratch.Store(rec_base + blk_rec_off + lane, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                        }
                        blk_rec_off += 12u;
                    } else if ((pos & 1u) != 0u) {
                        uint p0 = rec_even | (rec_odd << 8);
                        uint l1 = min(lane + 1u, num_lanes - 1u);
                        uint p1 = WaveReadLaneAt(p0, l1);
                        if (is_lane && (lane & 1u) == 0u) {
                            g_scratch.Store(rec_base + blk_rec_off + lane * 2u, p0 | (p1 << 16));
                        }
                        blk_rec_off += rec_stride;
                    }
                    pos += 1u;
                    done_mask = 0u;
                }

                if (taken > 0u || emit_mask != 0u || block_done) {
                    idle = 0u;
                } else {
                    bool any_move = (WaveActiveBallot(did_move).x & full_mask) != 0u;
                    idle = any_move ? 0u : (idle + 1u);
                    if (idle > BCP_IDLE_ROUNDS) {
                        w_err = true;
                        break;
                    }
                }
                if (pos >= total) {
                    bool all_fin = (WaveActiveBallot(is_lane && w_phase != 5u).x & full_mask) == 0u;
                    if (all_fin) {
                        bool bad_x = is_lane && (w_x != BCP_LOW && w_x != 0x10000u && w_x != 0x100u);
                        w_err = (WaveActiveBallot(bad_x).x & full_mask) != 0u;
                        w_done = !w_err;
                        break;
                    }
                }
            }

            if (lane == 0u) {
                s_bcp_err = w_err ? 1u : 0u;
                s_bcp_done = w_done ? 1u : 0u;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (s_bcp_err != 0u || s_bcp_done == 0u) {
            return STATUS_ERROR;
        }
    } else {
        uint src_pos = 0u;
        uint pos = 0u;
        uint done_mask = 0u;
        uint idle = 0u;
        uint blk_rec_off = 0u;
        uint cached_word_addr = 0xFFFFFFFFu;
        uint cached_word = 0u;
        uint round_idx = 0u;

        [loop]
        while (round_idx < max_rounds) {
            round_idx += 1u;
            if (lane < num_lanes && s_l_stalled[lane] == 0u) {
                bcp_lane_step(lane);
            }
            GroupMemoryBarrierWithGroupSync();
            if (s_bcp_err != 0u) {
                return STATUS_ERROR;
            }
            if (lane == 0u) {
                uint taken = 0u;
                bool moved = false;
                bool all_fin = true;
                for (uint j = 0u; j < num_lanes; ++j) {
                    if (s_l_moved[j] != 0u) moved = true;
                    if (s_l_phase[j] != 5u) all_fin = false;
                    uint bit = 1u << j;
                    bool waiting = (s_l_has_out[j] != 0u) && ((done_mask & bit) != 0u);
                    bool granted = false;
                    if (s_l_need[j] != 0u && !waiting && taken < BCP_ROUND_BYTES && src_pos < job.src_len) {
                        uint abs_addr = job.src_offset + src_pos;
                        uint waddr = abs_addr & ~3u;
                        if (waddr != cached_word_addr) {
                            cached_word_addr = waddr;
                            cached_word = g_src.Load(waddr);
                        }
                        s_l_latch[j] = (cached_word >> ((abs_addr & 3u) * 8u)) & 0xFFu;
                        s_l_has_latch[j] = 1u;
                        src_pos += 1u;
                        taken += 1u;
                        granted = true;
                    }
                    bool stalled = waiting || (s_l_need[j] != 0u && !granted);
                    s_l_stalled[j] = stalled ? 1u : 0u;
                    if (!stalled && s_l_has_out[j] != 0u) {
                        if (per == 2u && (pos & 1u) == 0u) {
                            s_rec_even[j] = s_l_out[j];
                        } else {
                            s_rec_odd[j] = s_l_out[j];
                        }
                        s_l_has_out[j] = 0u;
                        done_mask |= bit;
                        moved = true;
                    }
                }
                if (done_mask == full_mask) {
                    if (per == 1u) {
                        uint w0 = s_rec_odd[0] | (s_rec_odd[1] << 8) | (s_rec_odd[2] << 16) | (s_rec_odd[3] << 24);
                        uint w1 = s_rec_odd[4] | (s_rec_odd[5] << 8) | (s_rec_odd[6] << 16) | (s_rec_odd[7] << 24);
                        uint w2 = s_rec_odd[8] | (s_rec_odd[9] << 8) | (s_rec_odd[10] << 16) | (s_rec_odd[11] << 24);
                        g_scratch.Store3(rec_base + blk_rec_off, uint3(w0, w1, w2));
                        blk_rec_off += 12u;
                    } else if ((pos & 1u) != 0u) {
                        uint w0 = s_rec_even[0] | (s_rec_odd[0] << 8) | (s_rec_even[1] << 16) | (s_rec_odd[1] << 24);
                        uint w1 = s_rec_even[2] | (s_rec_odd[2] << 8) | (s_rec_even[3] << 16) | (s_rec_odd[3] << 24);
                        uint w2 = s_rec_even[4] | (s_rec_odd[4] << 8) | (s_rec_even[5] << 16) | (s_rec_odd[5] << 24);
                        uint w3 = s_rec_even[6] | (s_rec_odd[6] << 8) | (s_rec_even[7] << 16) | (s_rec_odd[7] << 24);
                        uint w4 = s_rec_even[8] | (s_rec_odd[8] << 8) | (s_rec_even[9] << 16) | (s_rec_odd[9] << 24);
                        uint w5 = s_rec_even[10] | (s_rec_odd[10] << 8) | (s_rec_even[11] << 16) | (s_rec_odd[11] << 24);
                        g_scratch.Store4(rec_base + blk_rec_off, uint4(w0, w1, w2, w3));
                        if (num_lanes == 16u) {
                            uint w6 = s_rec_even[12] | (s_rec_odd[12] << 8) | (s_rec_even[13] << 16) | (s_rec_odd[13] << 24);
                            uint w7 = s_rec_even[14] | (s_rec_odd[14] << 8) | (s_rec_even[15] << 16) | (s_rec_odd[15] << 24);
                            g_scratch.Store4(rec_base + blk_rec_off + 16u, uint4(w4, w5, w6, w7));
                        } else {
                            g_scratch.Store2(rec_base + blk_rec_off + 16u, uint2(w4, w5));
                        }
                        blk_rec_off += rec_stride;
                    }
                    pos += 1u;
                    done_mask = 0u;
                    moved = true;
                }
                idle = (taken > 0u || moved) ? 0u : (idle + 1u);
                if (idle > BCP_IDLE_ROUNDS) {
                    s_bcp_err = 1u;
                } else if (pos >= total && all_fin) {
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
    }

    // Stage 2: 2-phase bit-exact block reconstruction into `g_dst`:
    //   Phase 1 (lane 0): sequential ref resolution into groupshared `s_bcp_hist`.
    //   Phase 2 (64 lanes): parallel reconstruct / bit-pack / coalesced `g_dst` store.
    bool ok = false;
    if (bc == 6u) {
        ok = bcp_decode_bc6(blocks, rec_base, job.dst_offset, lane);
    } else if (bc == 7u) {
        ok = bcp_decode_bc7(blocks, rec_base, job.dst_offset, lane);
    } else {
        ok = bcp_decode_plain(bc, blocks, rec_base, rec_stride, job.dst_offset, lane);
    }
    if (lane == 0u) {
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

// ============================================================================
// Stage 2 (`FN2-IO.1`): Massively parallel 1-thread-per-4x4-block BC1-BC7
// assembly + fused RDNA2 AddrLib tiled-to-linear subresource detile (`cs_6_6`).
// ZERO barriers, ZERO atomics on success, ZERO intermediate VRAM scratch bounce.
// ============================================================================

uint4 bcp_pack_bc6_from_words(uint mode, uint part, uint ep[4][3], uint ix_lo, uint ix_hi) {
    bool two = mode < 11u;
    uint shift[4];
    for (uint sk = 0u; sk < 4u; ++sk) shift[sk] = 16u - bc6_bits_of(mode, sk);
    uint bits = two ? 3u : 4u;
    uint anchor = two ? ANCHOR2[part] : 0u;
    uint4 w = uint4(0u, 0u, 0u, 0u);
    uint at = 0u;
    bc6_write_header(w, at, mode, part, ep, shift);
    for (uint p = 0u; p < 16u; ++p) {
        uint raw_ix = (p < 8u) ? ((ix_lo >> (p * 4u)) & 0xFu) : ((ix_hi >> ((p - 8u) * 4u)) & 0xFu);
        bool is_short = (p == 0u || p == anchor);
        uint v = (raw_ix + (1u << (bits - 1u))) & 0xFFFFu;
        bits_put(w, at, v, bits - (is_short ? 1u : 0u));
    }
    return w;
}

uint4 bcp_pack_bc7_from_rows(uint ctrl, uint bits0, uint bits1, uint rbytes[6], uint ix0_lo, uint ix0_hi, uint ix1_all) {
    uint mode = ctrl & 7u;
    uint subsets = (ctrl & 0xFFu) >> 6;
    uint prec[4];
    bc7_precision(ctrl, prec);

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
            uint flat = (e >> 1) * 8u + 2u * ch + (e & 1u);
            uint rw = rbytes[flat >> 2];
            uint u8v = (rw >> ((flat & 3u) * 8u)) & 0xFFu;
            uint f = u8v >> (8u - pr);
            bits_put(w, at, f >> drop, pr - drop);
        }
    }
    if (mode == 1u) {
        for (uint row = 0u; row < subsets; ++row) {
            uint flat = row * 8u;
            uint rw = rbytes[flat >> 2];
            uint u8v = (rw >> ((flat & 3u) * 8u)) & 0xFFu;
            bits_put(w, at, (u8v >> (8u - prec[0])) & 1u, 1u);
        }
    } else if (bc7_pbits(mode)) {
        for (uint e = 0u; e < ends; ++e) {
            uint flat = (e >> 1) * 8u + (e & 1u);
            uint rw = rbytes[flat >> 2];
            uint u8v = (rw >> ((flat & 3u) * 8u)) & 0xFFu;
            bits_put(w, at, (u8v >> (8u - prec[0])) & 1u, 1u);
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
            uint val = 0u;
            if (set == 0u) {
                val = (p < 8u) ? ((ix0_lo >> (p * 4u)) & 0xFu) : ((ix0_hi >> ((p - 8u) * 4u)) & 0xFu);
            } else {
                val = (ix1_all >> (p * 2u)) & 3u;
            }
            bits_put(w, at, val, sb - (is_anchor ? 1u : 0u));
        }
    }
    return w;
}

uint2 bcp_pack_bc1_packed(uint ep_word, uint ix_2b) {
    uint c0 = ((ep_word & 0x1Fu) << 11) | (((ep_word >> 5) & 0x3Fu) << 5) | ((ep_word >> 11) & 0x1Fu);
    uint c1 = (((ep_word >> 16) & 0x1Fu) << 11) | (((ep_word >> 21) & 0x3Fu) << 5) | ((ep_word >> 27) & 0x1Fu);
    uint bits = 0u;
    [unroll]
    for (uint p = 0u; p < 16u; ++p) {
        bits |= BC1_CODE_LUT[(ix_2b >> (2u * p)) & 3u] << (2u * p);
    }
    return uint2(c0 | (c1 << 16), bits);
}

uint2 bcp_pack_bc4_packed(uint e01_ixlo, uint ixhi) {
    uint e0 = e01_ixlo & 0xFFu;
    uint e1 = (e01_ixlo >> 8) & 0xFFu;
    uint lo = (e0 ^ 0x80u) | ((e1 ^ 0x80u) << 8);
    uint hi = 0u;
    [unroll]
    for (uint p = 0u; p < 16u; ++p) {
        uint bit_src = p * 3u;
        uint raw3 = 0u;
        if (bit_src < 16u) {
            raw3 = (e01_ixlo >> (16u + bit_src)) & 7u;
            if (bit_src + 3u > 16u) {
                raw3 |= (ixhi << (16u - bit_src)) & 7u;
            }
        } else {
            raw3 = (ixhi >> (bit_src - 16u)) & 7u;
        }
        uint code = BC4_CODE_LUT[raw3];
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

uint4 bcp_assemble_dict(uint bc, uint di, out bool ok) {
    ok = (di < BCP_DICTIONARY);
    if (!ok) {
        return uint4(0u, 0u, 0u, 0u);
    }
    if (bc == 1u) {
        uint base = TBL_DICT_BC1_OFF + di * 22u;
        uint ep[8] = {
            tbl_u8(base + 0u), tbl_u8(base + 1u), tbl_u8(base + 2u),
            tbl_u8(base + 3u), tbl_u8(base + 4u), tbl_u8(base + 5u), 0u, 0u
        };
        uint ix[16];
        for (uint p = 0u; p < 16u; ++p) ix[p] = tbl_u8(base + 6u + p);
        return uint4(bcp_pack_bc1(ep, ix), 0u, 0u);
    }
    if (bc == 4u) {
        uint base = TBL_DICT_BC4_OFF + di * 18u;
        uint ix[16];
        for (uint p = 0u; p < 16u; ++p) ix[p] = tbl_u8(base + 2u + p);
        return uint4(bcp_pack_bc4(tbl_u8(base + 0u), tbl_u8(base + 1u), ix), 0u, 0u);
    }
    if (bc == 3u) {
        uint base = TBL_DICT_BC3_OFF + di * 40u;
        uint ep[8];
        for (uint c = 0u; c < 8u; ++c) ep[c] = tbl_u8(base + c);
        uint ixA[16];
        uint ixB[16];
        for (uint p = 0u; p < 16u; ++p) {
            ixA[p] = tbl_u8(base + 8u + p);
            ixB[p] = tbl_u8(base + 24u + p);
        }
        return uint4(bcp_pack_bc4(ep[6], ep[7], ixA), bcp_pack_bc1(ep, ixB));
    }
    if (bc == 5u) {
        uint base = TBL_DICT_BC5_OFF + di * 36u;
        uint ixA[16];
        uint ixB[16];
        for (uint p = 0u; p < 16u; ++p) {
            ixA[p] = tbl_u8(base + 4u + p);
            ixB[p] = tbl_u8(base + 20u + p);
        }
        return uint4(bcp_pack_bc4(tbl_u8(base + 0u), tbl_u8(base + 1u), ixA),
                     bcp_pack_bc4(tbl_u8(base + 2u), tbl_u8(base + 3u), ixB));
    }
    if (bc == 6u) {
        uint base = TBL_DICT_BC6_OFF + di * 58u;
        uint mode = tbl_u8(base + 25u);
        if (mode < 1u || mode > 14u) { ok = false; return uint4(0u, 0u, 0u, 0u); }
        uint ep[4][3];
        for (uint ek = 0u; ek < 4u; ++ek) {
            for (uint c = 0u; c < 3u; ++c) {
                ep[ek][c] = tbl_u16(base + 1u + (ek * 3u + c) * 2u);
            }
        }
        uint ix_lo = 0u;
        uint ix_hi = 0u;
        uint mask = (mode < 11u) ? 7u : 15u;
        for (uint p = 0u; p < 16u; ++p) {
            uint v = (uint)tbl_i16(base + 26u + p * 2u) & mask;
            if (p < 8u) ix_lo |= v << (p * 4u);
            else ix_hi |= v << ((p - 8u) * 4u);
        }
        return bcp_pack_bc6_from_words(mode, 0u, ep, ix_lo, ix_hi);
    }
    uint base = TBL_DICT_BC7_OFF + di * 116u;
    uint ctrl = tbl_u16(base);
    if (ctrl == 0u) { ok = false; return uint4(0u, 0u, 0u, 0u); }
    uint bits0 = tbl_u8(base + 50u);
    uint bits1 = tbl_u8(base + 51u);
    uint rbytes[6];
    for (uint i = 0u; i < 6u; ++i) {
        uint b0 = (tbl_u16(base + 2u + i * 8u) >> 8) & 0xFFu;
        uint b1 = (tbl_u16(base + 4u + i * 8u) >> 8) & 0xFFu;
        uint b2 = (tbl_u16(base + 6u + i * 8u) >> 8) & 0xFFu;
        uint b3 = (tbl_u16(base + 8u + i * 8u) >> 8) & 0xFFu;
        rbytes[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    uint ix0_lo = 0u;
    uint ix0_hi = 0u;
    uint ix1_all = 0u;
    uint m0 = (bits0 == 0u) ? 0u : ((1u << bits0) - 1u);
    uint m1 = (bits1 == 0u) ? 0u : ((1u << bits1) - 1u);
    for (uint p = 0u; p < 16u; ++p) {
        uint v0 = (uint)tbl_i16(base + 52u + p * 2u) & m0;
        uint v1 = (uint)tbl_i16(base + 84u + p * 2u) & m1;
        if (p < 8u) ix0_lo |= v0 << (p * 4u);
        else ix0_hi |= v0 << ((p - 8u) * 4u);
        ix1_all |= (v1 & 3u) << (p * 2u);
    }
    return bcp_pack_bc7_from_rows(ctrl, bits0, bits1, rbytes, ix0_lo, ix0_hi, ix1_all);
}

[numthreads(64, 1, 1)]
void main_blocks_detile(uint3 dtid : SV_DispatchThreadID) {
    uint tid = dtid.x;
    if (tid >= bd_num_blocks) {
        return;
    }

    uint tiled_blk = tid;
    uint dst_off = bd_dst_base + tid * bd_elem_bytes;

    if (bd_detile_enabled != 0u) {
        uint xy = bd_width * bd_height;
        uint z = tid / xy;
        uint rem = tid - z * xy;
        uint y = rem / bd_width;
        uint x = rem - y * bd_width;

        uint z_idx = bd_first_slice + z;
        uint slice = bd_thick != 0u ? (z_idx >> bd_bd_log2) : z_idx;
        uint inner = bd_thick != 0u ? (z_idx & ((1u << bd_bd_log2) - 1u)) : 0u;

        uint x_t = x + bd_tail_x;
        uint y_t = y + bd_tail_y;

        uint pat_x = g_patterns.Load((x_t & ((1u << bd_bw_log2) - 1u)) << 2);
        uint pat_y = g_patterns.Load(bd_pat_y_off + ((y_t & ((1u << bd_bh_log2) - 1u)) << 2));
        uint pat_z = g_patterns.Load(bd_pat_z_off + (inner << 2));

        uint row_blocks = (y_t >> bd_bh_log2) * bd_pitch_blocks;
        uint row_off = (row_blocks << bd_log2_align) + (pat_y | pat_z);
        uint col_off = ((x_t >> bd_bw_log2) << bd_log2_align) + pat_x;
        uint src_byte_off = slice * bd_slice_size + bd_mip_offset + row_off + col_off;
        uint elem_shift = (bd_elem_bytes == 16u) ? 4u : 3u;
        tiled_blk = src_byte_off >> elem_shift;
        dst_off = bd_dst_base + z * bd_depth_pitch + y * bd_row_pitch + x * bd_elem_bytes;
    }

    if (tiled_blk >= bd_tiled_blk_count) {
        InterlockedOr(g_status[1], 1u);
        return;
    }

    uint tok = g_src.Load(tiled_blk << 2);
    uint kind = tok & 3u;
    uint payload_off = tok & ~3u;
    uint4 out_blk = uint4(0u, 0u, 0u, 0u);
    bool ok = true;

    if (kind == TOK_ZERO) {
        out_blk = uint4(0u, 0u, 0u, 0u);
    } else if (kind == TOK_DICT) {
        out_blk = bcp_assemble_dict(bd_bc_format, (tok >> 2) & 0xFFu, ok);
    } else if (kind == TOK_RAW_BC) {
        if (bd_elem_bytes == 16u) {
            out_blk = g_src.Load4(payload_off);
        } else {
            out_blk.xy = g_src.Load2(payload_off);
        }
    } else {
        // TOK_DESC: full resolved BC1-BC7 block descriptor assembly on GPU.
        if (bd_bc_format == 1u) {
            uint2 d = g_src.Load2(payload_off);
            out_blk.xy = bcp_pack_bc1_packed(d.x, d.y);
        } else if (bd_bc_format == 4u) {
            uint2 d = g_src.Load2(payload_off);
            out_blk.xy = bcp_pack_bc4_packed(d.x, d.y);
        } else if (bd_bc_format == 3u) {
            uint4 d = g_src.Load4(payload_off);
            out_blk = uint4(bcp_pack_bc4_packed(d.y, d.z), bcp_pack_bc1_packed(d.x, d.w));
        } else if (bd_bc_format == 5u) {
            uint4 d = g_src.Load4(payload_off);
            out_blk = uint4(bcp_pack_bc4_packed(d.x, d.y), bcp_pack_bc4_packed(d.z, d.w));
        } else if (bd_bc_format == 6u) {
            uint hdr = g_src.Load(payload_off);
            uint mode = hdr & 0xFFu;
            uint part = (hdr >> 8) & 31u;
            if (mode < 1u || mode > 14u) {
                ok = false;
            } else {
                uint4 e0 = g_src.Load4(payload_off + 4u);
                uint2 e1 = g_src.Load2(payload_off + 20u);
                uint2 ix = g_src.Load2(payload_off + 28u);
                uint ep[4][3] = {
                    { e0.x & 0xFFFFu, e0.x >> 16, e0.y & 0xFFFFu },
                    { e0.y >> 16, e0.z & 0xFFFFu, e0.z >> 16 },
                    { e0.w & 0xFFFFu, e0.w >> 16, e1.x & 0xFFFFu },
                    { e1.x >> 16, e1.y & 0xFFFFu, e1.y >> 16 }
                };
                out_blk = bcp_pack_bc6_from_words(mode, part, ep, ix.x, ix.y);
            }
        } else if (bd_bc_format == 7u) {
            uint4 d0 = g_src.Load4(payload_off);
            uint4 d1 = g_src.Load4(payload_off + 16u);
            uint2 d2 = g_src.Load2(payload_off + 32u);
            uint ctrl = d0.x & 0xFFFFu;
            if (ctrl == 0u) {
                ok = false;
            } else {
                uint bits0 = (d0.x >> 16) & 0xFFu;
                uint bits1 = (d0.x >> 24) & 0xFFu;
                uint rbytes[6] = { d0.y, d0.z, d0.w, d1.x, d1.y, d1.z };
                out_blk = bcp_pack_bc7_from_rows(ctrl, bits0, bits1, rbytes, d1.w, d2.x, d2.y);
            }
        } else {
            ok = false;
        }
    }

    if (!ok) {
        InterlockedOr(g_status[1], 1u);
        return;
    }

    if (bd_elem_bytes == 16u) {
        g_dst.Store4(dst_off, out_blk);
    } else {
        g_dst.Store2(dst_off, out_blk.xy);
    }
    if (tid == 0u) {
        g_status[0] = bd_num_blocks * bd_elem_bytes;
    }
}
