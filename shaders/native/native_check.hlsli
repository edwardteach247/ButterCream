// Check mode of the DC-NATIVE-2 native programs (crates/larp-gpu/src/native.rs, value `check` / `check-exact`).
//
// These programs write texels (or typed buffer elements) of views that none of them reads, each texel by
// one thread. In check mode the layer runs the TRANSLATION first (its result is the one the title keeps),
// then this program's check variant: for every value the native code would store, it reads the texel the
// translation stored (h), stores its own value, reads that back (n: both have now passed through the
// view's format, so channels the format lacks and its rounding are the same on both sides), and stores h
// again. h and n are compared channel by channel and counted into the check's 64-byte record:
//   [0] check number + 1 (written by every thread that counts: the same value)
//   [1] groups that ran        [2] values compared     [3] equal bits
//   [4] within tolerance       [5] beyond tolerance    [6] class changes (NaN / infinity in one only)
//   [7] largest relative difference (float bits)       [8] largest absolute difference (float bits)
//   [9] values both NaN
// The record is cleared by the layer when it hands out the check number (native.rs check_number).
// The check word (user-data dword NATIVE_CHECK_DWORD, unread by the translation): the scratch's heap slot
// in bits 0-20, the check number in bits 21-31 (the record is number % 1024).
// Tolerance: NATIVE_TOL_REL relative to the larger magnitude, with an absolute floor NATIVE_TOL_ABS;
// `check-exact` (NATIVE_EXACT) compares bits (tolerance 0).
// What it cannot see (stated, not hidden): a texel the translation writes and the native code does not
// (or the reverse) at the same thread: the device test sees it (sentinels), the check does not.

#ifndef NATIVE_CHECK_DWORD
#error "a native program with check mode names its free user-data dword (NATIVE_CHECK_DWORD)"
#endif
#ifndef NATIVE_TOL_REL
#define NATIVE_TOL_REL 0.0078125f      // 2^-7
#endif
#ifndef NATIVE_TOL_ABS
#define NATIVE_TOL_ABS 0.0078125f      // 2^-7: two codes of an 8-bit unorm channel
#endif

#ifdef NATIVE_CHECK
static uint chk_values = 0u;
static uint chk_equal = 0u;
static uint chk_within = 0u;
static uint chk_beyond = 0u;
static uint chk_class = 0u;
static uint chk_nan = 0u;
static float chk_rel = 0.0f;
static float chk_abs = 0.0f;

uint chk_word() { return ud[uint(NATIVE_CHECK_DWORD) >> 2u][uint(NATIVE_CHECK_DWORD) & 3u]; }

void chk_value(float h, float n)
{
    chk_values += 1u;
    if (asuint(h) == asuint(n)) { chk_equal += 1u; return; }
    bool hn = isnan(h), nn = isnan(n);
    if (hn && nn) { chk_nan += 1u; chk_within += 1u; return; }
    if (hn != nn || isinf(h) != isinf(n)) { chk_class += 1u; return; }
    float d = abs(h - n);
    float m = max(abs(h), abs(n));
    float r = m > 0.0f ? d / m : 0.0f;
#ifdef NATIVE_EXACT
    chk_beyond += 1u;
#else
    if (d <= NATIVE_TOL_ABS || r <= NATIVE_TOL_REL) chk_within += 1u; else chk_beyond += 1u;
#endif
    chk_abs = max(chk_abs, d);
    if (d > NATIVE_TOL_ABS) chk_rel = max(chk_rel, r);
}

void chk4(float4 h, float4 n)
{
    [unroll] for (uint c = 0u; c < 4u; c++) chk_value(h[c], n[c]);
}

// VODKA-PORT-1: an integer value (a raw uint store, a packed flag/class word). Integer outputs
// carry no float tolerance: equal bits or beyond. No class change (both are integers).
void chk_uint(uint h, uint n)
{
    chk_values += 1u;
    if (h == n) chk_equal += 1u; else chk_beyond += 1u;
}

// The native code's store of v at texel p of t, in check mode.
void check_texel(RWTexture2D<float4> t, uint2 p, float4 v)
{
    float4 h = t[p];
    t[p] = v;
    float4 n = t[p];
    t[p] = h;
    chk4(h, n);
}
void check_element(RWBuffer<float4> b, uint i, float4 v)
{
    float4 h = b[i];
    b[i] = v;
    float4 n = b[i];
    b[i] = h;
    chk4(h, n);
}
// VODKA-PORT-1: a 3-D texel store (a25ed0e3 Poisson dst), same in-place compare/restore.
void check_texel3(RWTexture3D<float4> t, uint3 p, float4 v)
{
    float4 h = t[p];
    t[p] = v;
    float4 n = t[p];
    t[p] = h;
    chk4(h, n);
}
// VODKA-PORT-1: a raw byte-address dword store (eae3498e classification counts), integer compare.
void check_raw(RWByteAddressBuffer b, uint byte_addr, uint v)
{
    uint h = b.Load(byte_addr);
    b.Store(byte_addr, v);
    uint n = b.Load(byte_addr);
    b.Store(byte_addr, h);
    chk_uint(h, n);
}

// At the end of main (every thread reaches it): the wave's sums into the record.
void check_finish(uint group_index)
{
    uint w = chk_word();
    RWByteAddressBuffer r = ResourceDescriptorHeap[min(w & 0x1fffffu, NULL_SLOT)];
    uint at = ((w >> 21u) & 1023u) * 64u;
    uint v = WaveActiveSum(chk_values), e = WaveActiveSum(chk_equal), wi = WaveActiveSum(chk_within);
    uint b = WaveActiveSum(chk_beyond), c = WaveActiveSum(chk_class), na = WaveActiveSum(chk_nan);
    float mr = WaveActiveMax(chk_rel), ma = WaveActiveMax(chk_abs);
    uint o;
    if (WaveIsFirstLane())
    {
        r.Store(at, (w >> 21u) + 1u);
        r.InterlockedAdd(at + 8u, v, o);
        r.InterlockedAdd(at + 12u, e, o);
        r.InterlockedAdd(at + 16u, wi, o);
        r.InterlockedAdd(at + 20u, b, o);
        r.InterlockedAdd(at + 24u, c, o);
        r.InterlockedMax(at + 28u, asuint(mr), o);
        r.InterlockedMax(at + 32u, asuint(ma), o);
        r.InterlockedAdd(at + 36u, na, o);
    }
    if (group_index == 0u)
        r.InterlockedAdd(at + 4u, 1u, o);
}
#define NSTORE(T, P, V) check_texel(T, P, V)
#define NSTORE_BUF(B, I, V) check_element(B, I, V)
#define NSTORE3(T, P, V) check_texel3(T, P, V)
#define NSTORE_RAW(B, A, V) check_raw(B, A, V)
#define NFINISH(GI) check_finish(GI)
#else
#define NSTORE(T, P, V) T[P] = (V)
#define NSTORE_BUF(B, I, V) B[I] = (V)
#define NSTORE3(T, P, V) T[P] = (V)
#define NSTORE_RAW(B, A, V) B.Store(A, V)
#define NFINISH(GI)
#endif
