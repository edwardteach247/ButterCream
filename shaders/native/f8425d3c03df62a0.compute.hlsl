// f8425d3c03df62a0, compute: a half-precision matrix multiply that adds into its output, one 256-wide slice
// of the inner dimension per dispatch ("aligned" GEMM of the title's compute graph). A NATIVE implementation
// (crates/larp-gpu/src/native.rs, LARP_NATIVE_F8425D3C), not a replacement: it runs only where the
// layer proved the program's runtime contract at the dispatch, and the translation runs everywhere else.
//
// What the console program does (its disassembly, offsets the console's; recovered by DC-NATIVE-1):
//   tables: user-data dword 4 is one table; +0x00 B, +0x20 C, +0x40 A: typed buffer views read and written
//   with buffer_load/store_format_d16_xyzw (four halves an element), +0x60 a constant view (0x24-0xb0).
//   constants: dword 0 c_off, 1 a_off, 2 b_off, 4 M, 5 K, 6 N, 7 slice (0x30, 0x60, 0x0bbc).
//   group (gx, gy) of 16 x 16 threads (tx, ty) owns rows gx*64 + ty*4 + j and columns gy*64 + tx*4 + c,
//   j, c in 0..3 (0x7c, 0xa0); the inner range is [slice*256, min(slice*256 + 256, K)) (0x44-0x58), in
//   tiles of 64 (0x0b38). Per tile, A (M x K, row-major, half index row*K + k + 8*a_off, element index
//   that >> 2) and B (K x N, half index k*N + col + 8*b_off) go to LDS, an operand that is past M, N or
//   K being 0 (0x1a0-0x4c8); then per group of four inner indices k..k+3 (0x4d8-0x0b2c), for every
//   (row, col):
//       lo = fma16(a[k],   b[k],   mul16(a[k+1], b[k+1]))      v_pk_mul_f16 + v_pk_fma_f16, low half
//       hi = fma16(a[k+2], b[k+2], mul16(a[k+3], b[k+3]))      the same, high half
//       acc = add16(add16(lo, hi), acc)                         v_add_f16 (WORD_1) and v_add_f16
//   groups taken in increasing k. Then (0x0ba0-0x0d74) for every row < M with col < N the four halves of
//   C at (row*N + col + 8*c_off) >> 2 become C + acc (v_pk_add_f16), even when the slice is empty (C + 0).
//
// The rounding contract (RDNA2): every 16-bit result rounded once, to nearest even, denormals kept
// (v_pk_fma_f16 is fused: one rounding of a*b + c). Larp's translation computes each f16 operation in
// f32 and narrows the result on the bits (lower.rs f16_bits, about 48 integer operations a result; 136
// sites here) and the fused multiply-add as an f32 FMad narrowed (lower.rs "FMad in f32, as v_fma_f16"):
// two roundings, which differ from the console's one where the f32 result lands on a half tie.
//
// Variants (defines):
//   NATIVE_EXACT    the translation's arithmetic, bit for bit: f32 operations, each result narrowed to
//                   nearest even by the host's conversion, a NaN to the translation's quieted NaN.
//   (default)       native half arithmetic, two lanes a packed instruction: HMUL2, HFMA2 (fused where the
//                   driver fuses `mad`; the device test says which), HADD. The console's rounding, not the
//                   translation's.
//   NATIVE_CHECK    as above, but C + acc goes to the scratch view at heap slot ud[1].y (check mode)
//   NATIVE_COMPARE  compares the scratch against C after the translation ran; counts into the record.
// Bindings: the translation's interface exactly (user data b0, 8 dwords; t252); the views at the heap
// slots its lists give, typed as the translation's handles (RWBuffer<uint4> of the unsigned twins).

#include "../replace/view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

// NATIVE_PLANTED (device test only, never built into the layer): 1 pairs (k, k+1 | k+2, k+3), a
// rounding-level fault; 2 drops the first group of four of each tile (always inside a non-empty
// slice, so the fault is exercised in every case that has one).
#ifndef NATIVE_PLANTED
#define NATIVE_PLANTED 0
#endif
#ifndef NATIVE_TOL
#define NATIVE_TOL 0u
#endif

// The heap slot in the list entry for byte b of the table (user-data dword 4), as the translation reads it.
// Mask non-heap entries with 0x001fffffu so `LARP_PACKED_T252=1` bits 28..30 never clamp valid slots to NULL_SLOT.
uint table_entry(uint b)
{
    uint w = table_lists.Load(min(((ud[1].x + b) >> 5u) << 2u, MAX_BYTE));
    return (w >> 31u) != 0u ? w : (w & 0x001fffffu);
}

// A constant view whose list entry is e: the raw view its constants are read through, and their first byte
// (README "Descriptors").
ByteAddressBuffer cbv_view(uint e) { return ResourceDescriptorHeap[min((e >> 31u) != 0u ? HEAP_VIEW_SLOT : e, NULL_SLOT)]; }
uint cbv_base(uint e) { return (e >> 31u) != 0u ? e << 4u : 0u; }

RWBuffer<uint4> view_at(uint b) { return ResourceDescriptorHeap[min(table_entry(b), NULL_SLOT)]; }

// LDS: A as [row 64][k-quad 16] and B as [k-quad 16][col 4][col-quad 16], each element the four halves of
// one group of four inner indices in pair order (k, k+2, k+1, k+3) = the lanes of the two packed operands.
groupshared uint2 lds_a[64 * 16];
groupshared uint2 lds_b[16 * 4 * 16];

uint pair(uint lo, uint hi) { return (lo & 0xffffu) | (hi << 16u); }

#ifdef NATIVE_EXACT
// The translation's narrowing: nearest even by the host's conversion; a NaN keeps the top ten bits of its
// payload, quieted, with its sign (lower.rs f16_nan).
uint n16(float x)
{
    uint b = asuint(x);
    uint a = b & 0x7fffffffu;
    if (a > 0x7f800000u)
    {
        return ((a >> 13u) & 0x3ffu) | 0x7e00u | ((b >> 16u) & 0x8000u);
    }
    // (half)x is fptrunc, to nearest even (f32tof16 may round toward zero: lower.rs f16_bits; NVIDIA's does).
    return (uint)asuint16((half)x);
}
float w32(uint h) { return f16tof32(h); }

// One group of four for one (row, col): a = (k, k+2 | k+1, k+3) pairs, b likewise.
uint step(uint2 a, uint2 b, uint acc)
{
    precise float m_lo = w32(a.y) * w32(b.y);
    precise float m_hi = w32(a.y >> 16u) * w32(b.y >> 16u);
    uint p_lo = n16(m_lo);
    uint p_hi = n16(m_hi);
    float f_lo = mad(w32(a.x), w32(b.x), w32(p_lo));
    float f_hi = mad(w32(a.x >> 16u), w32(b.x >> 16u), w32(p_hi));
    uint q_lo = n16(f_lo);
    uint q_hi = n16(f_hi);
    precise float s = w32(q_lo) + w32(q_hi);
    uint t = n16(s);
    precise float r = w32(t) + w32(acc);
    return n16(r);
}
#define ACC_T uint
#define ACC_ZERO 0u
uint acc_bits(uint a) { return a & 0xffffu; }
uint c_add(uint c, uint a)
{
    precise float r = w32(c) + w32(a);
    return n16(r);
}
#else
half2 h2(uint w) { return asfloat16(uint16_t2(uint16_t(w & 0xffffu), uint16_t(w >> 16u))); }

half step(uint2 a, uint2 b, half acc)
{
    half2 p = h2(a.y) * h2(b.y);
    half2 q = mad(h2(a.x), h2(b.x), p);
    precise half t = q.x + q.y;
    precise half r = t + acc;
    return r;
}
#define ACC_T half
#define ACC_ZERO ((half)0)
uint acc_bits(half a) { return (uint)asuint16(a); }
uint c_add(uint c, half a)
{
    precise half r = asfloat16(uint16_t(c & 0xffffu)) + a;
    return (uint)asuint16(r);
}
#endif

#if defined(NATIVE_CHECK) || defined(NATIVE_COMPARE)
// Check mode (native.rs): ud[1].y the heap slot of the raw scratch view, ud[1].z the dispatch's groups in
// x (low 16 bits) and y (high), ud[1].w the check number. The scratch: 1024 records of 64 bytes, then
// per group 256 threads x 4 rows x 8 bytes.
static const uint RECORDS = 1024u;
static const uint RECORD_BYTES = 64u;
static const uint SCRATCH_AT = RECORDS * RECORD_BYTES;
uint record_at() { return (ud[1].w % RECORDS) * RECORD_BYTES; }
uint scratch_at(uint3 g, uint gi, uint j)
{
    uint gx = ud[1].z & 0xffffu;
    uint lin = g.x + g.y * gx;
    return SCRATCH_AT + ((lin * 256u + gi) * 4u + j) * 8u;
}
#endif

#ifdef NATIVE_COMPARE
// The order of half bit patterns as numbers (-0 and +0 one apart, NaNs past the infinities).
uint ordered(uint h) { return (h & 0x8000u) != 0u ? 0x7fffu - (h & 0x7fffu) : 0x8000u + h; }
bool is_nan(uint h) { return (h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0u; }
bool is_inf(uint h) { return (h & 0x7fffu) == 0x7c00u; }

[numthreads(16, 16, 1)]
void main(uint3 g : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    RWByteAddressBuffer chk = ResourceDescriptorHeap[min(ud[1].y, NULL_SLOT)];
    uint ce = table_entry(0x60u);
    ByteAddressBuffer cb = cbv_view(ce);
    uint base = cbv_base(ce);
    uint4 dims = cb.Load4(min(base + 16u, MAX_BYTE));      // M, K, N, slice
    uint4 offs = cb.Load4(min(base, MAX_BYTE));             // c_off, a_off, b_off
    uint M = dims.x, N = dims.z;
    RWBuffer<uint4> cv = view_at(0x20u);
    uint row0 = (g.x << 6u) + (tid.y << 2u);
    uint col = (g.y << 6u) + (tid.x << 2u);
    uint rec = record_at();
    uint elements = 0u, equal = 0u, within = 0u, beyond = 0u, classes = 0u, payloads = 0u, maxulp = 0u;
    float maxabs = 0.0f;
    [unroll] for (uint j = 0u; j < 4u; j++)
    {
        uint row = row0 | j;
        if (row >= M || col >= N)
            continue;
        uint idx = ((row * N + col) + (offs.x << 3u)) >> 2u;
        uint4 t = cv[min(idx, MAX_ELEMENT)] & 0xffffu;
        uint2 s = chk.Load2(scratch_at(g, gi, j));
        uint4 n = uint4(s.x & 0xffffu, s.x >> 16u, s.y & 0xffffu, s.y >> 16u);
        [unroll] for (uint c = 0u; c < 4u; c++)
        {
            elements++;
            uint a = t[c], b = n[c];
            if (a == b) { equal++; continue; }
            bool an = is_nan(a), bn = is_nan(b);
            if (an && bn) { payloads++; continue; }
            if (an != bn || is_inf(a) != is_inf(b)) { classes++; beyond++; continue; }
            uint d = (uint)abs((int)ordered(a) - (int)ordered(b));
            if ((a & 0x7fffu) == 0u && (b & 0x7fffu) == 0u) d = 0u;   // -0 and +0
            maxulp = max(maxulp, d);
            maxabs = max(maxabs, abs(f16tof32(a) - f16tof32(b)));
            if (d <= NATIVE_TOL) within++; else beyond++;
        }
    }
    uint o;
    chk.InterlockedAdd(rec + 8u, elements, o);
    chk.InterlockedAdd(rec + 12u, equal, o);
    chk.InterlockedAdd(rec + 16u, within, o);
    chk.InterlockedAdd(rec + 20u, beyond, o);
    chk.InterlockedAdd(rec + 24u, classes, o);
    chk.InterlockedMax(rec + 28u, maxulp, o);
    chk.InterlockedMax(rec + 32u, asuint(maxabs), o);
    chk.InterlockedAdd(rec + 36u, payloads, o);
    AllMemoryBarrierWithGroupSync();
    if (gi == 0u)
        chk.InterlockedAdd(rec + 4u, 1u, o);    // groups compared
}
#else

[numthreads(16, 16, 1)]
void main(uint3 g : SV_GroupID, uint3 tid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    uint ce = table_entry(0x60u);
    ByteAddressBuffer cb = cbv_view(ce);
    uint base = cbv_base(ce);
    uint4 dims = cb.Load4(min(base + 16u, MAX_BYTE));      // M, K, N, slice
    uint4 offs = cb.Load4(min(base, MAX_BYTE));             // c_off, a_off, b_off
    uint M = dims.x, K = dims.y, N = dims.z;
    uint k_first = dims.w << 8u;
    uint k_end = min(k_first + 256u, K);
    uint a_off = offs.y << 3u, b_off = offs.z << 3u;

    uint row0 = (g.x << 6u) + (tid.y << 2u);     // 0x7c: s2 * 64 + ty * 4
    uint col = (g.y << 6u) + (tid.x << 2u);      // 0xa0: s6 * 64 + tx * 4

    ACC_T acc[4][4];
    [unroll] for (uint i = 0u; i < 4u; i++)
        [unroll] for (uint c = 0u; c < 4u; c++)
            acc[i][c] = ACC_ZERO;

    if (k_first < k_end)
    {
        RWBuffer<uint4> bv = view_at(0x00u);
        RWBuffer<uint4> av = view_at(0x40u);
        for (uint kb = k_first; kb < k_end; kb += 64u)
        {
            // A: rows row0 + j, inner indices kb + tx*4 .. +3 (0x1a0-0x2f0).
            uint ka = kb + (tid.x << 2u);
            [unroll] for (uint j = 0u; j < 4u; j++)
            {
                uint row = row0 | j;
                uint4 v = 0u;
                if (!(row >= M || ka >= K))
                    v = av[min((ka + row * K + a_off) >> 2u, MAX_ELEMENT)] & 0xffffu;
#if NATIVE_PLANTED == 1
                lds_a[((tid.y << 2u) + j) * 16u + tid.x] = uint2(pair(v.x, v.y), pair(v.z, v.w));   // planted: pairs
#else
                lds_a[((tid.y << 2u) + j) * 16u + tid.x] = uint2(pair(v.x, v.z), pair(v.y, v.w));
#endif
            }
            // B: inner indices kb + ty*4 + j, columns col .. +3 (0x2f8-0x4c8): this thread holds all four
            // inner indices of k-quad ty for its four columns, so it writes the pairs.
            uint4 bk[4];
            [unroll] for (uint j = 0u; j < 4u; j++)
            {
                uint kr = (kb + (tid.y << 2u)) | j;
                uint4 v = 0u;
                if (!(col >= N || kr >= K))
                    v = bv[min((kr * N + col + b_off) >> 2u, MAX_ELEMENT)] & 0xffffu;
                bk[j] = v;
            }
            [unroll] for (uint c = 0u; c < 4u; c++)
#if NATIVE_PLANTED == 1
                lds_b[(tid.y * 4u + c) * 16u + tid.x] = uint2(pair(bk[0][c], bk[1][c]), pair(bk[2][c], bk[3][c]));
#else
                lds_b[(tid.y * 4u + c) * 16u + tid.x] = uint2(pair(bk[0][c], bk[2][c]), pair(bk[1][c], bk[3][c]));
#endif
            GroupMemoryBarrierWithGroupSync();    // 0x4d4

            [unroll] for (uint kq = 0u; kq < 16u; kq++)
            {
#if NATIVE_PLANTED == 2
                if (kq == 0u)
                    continue;                     // planted: one group of four dropped
#endif
                uint2 a[4], b[4];
                [unroll] for (uint j = 0u; j < 4u; j++)
                    a[j] = lds_a[((tid.y << 2u) + j) * 16u + kq];
                [unroll] for (uint c = 0u; c < 4u; c++)
                    b[c] = lds_b[(kq * 4u + c) * 16u + tid.x];
                [unroll] for (uint j = 0u; j < 4u; j++)
                    [unroll] for (uint c = 0u; c < 4u; c++)
                        acc[j][c] = step(a[j], b[c], acc[j][c]);
            }
            GroupMemoryBarrierWithGroupSync();    // 0x0b34
        }
    }

#ifdef NATIVE_CHECK
    RWByteAddressBuffer chk = ResourceDescriptorHeap[min(ud[1].y, NULL_SLOT)];
    if (all(g == 0u) && gi == 0u)
    {
        uint rec = record_at();
        [unroll] for (uint w = 4u; w < 64u; w += 4u)
            chk.Store(rec + w, 0u);
        chk.Store(rec, ud[1].w + 1u);           // the check's number, plus one
    }
#endif
    RWBuffer<uint4> cv = view_at(0x20u);
    [unroll] for (uint j = 0u; j < 4u; j++)
    {
        uint row = row0 | j;
        if (row >= M || col >= N)               // 0x0ba0-0x0bb4
            continue;
        uint idx = ((row * N + col) + (offs.x << 3u)) >> 2u;
        uint4 c4 = cv[min(idx, MAX_ELEMENT)] & 0xffffu;
        uint4 r;
        [unroll] for (uint c = 0u; c < 4u; c++)
            r[c] = c_add(c4[c], acc[j][c]);
#ifdef NATIVE_CHECK
        chk.Store2(scratch_at(g, gi, j), uint2(pair(r.x, r.y), pair(r.z, r.w)));
#else
        cv[min(idx, MAX_ELEMENT)] = r;
#endif
    }
}
#endif
