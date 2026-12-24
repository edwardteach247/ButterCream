// Ray-traced reflections temporal reprojection, 5x5 variance clipping, and tile classification:
// - 71883e40620a567a.compute
//
// Interface (matches translation 1:1):
// - [numthreads(64, 1, 1)], [WaveSize(32)]
// - b0, space0: UserData (12 dwords / 48 bytes): ud[1].x = tabA, ud[1].y = tabB, ud[2].z = groupOffset
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
//
// Optimizations vs translated DXIL (4,847 lines -> ~900 clean lines):
// - Eliminates redundant LDS + barrier + atomicrmw for SV_GroupIndex.
// - Replaces 35-op software IEEE-754 rcp and 45-op 64-bit software unsigned division.
// - Eliminates all 50 software f32->f16 conversions (~1,250 ops) and 87 legacyF16ToF32 unpacks
//   by storing trace-res pixel coords directly as float2 in groupshared memory.
// - Replaces 65 NaN-guarded clamp expansions with clean clamp().
// - Replaces unrolled 5x5 loop + 3x duplicated reprojection evaluator with clean loops/helpers.
// - Uses native QuadReadAcrossX/Y/Diagonal for curvature estimation.
// - Collapses 120-line Wave64 ballot/prefix-sum for single-thread tile append into direct thread-0 append.
// - Hoists all uniform descriptor lookups and exposure loads out of loops and branches.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint  SHIFT_MAX_SLOT = 2097151u;
static const uint  RAW_MAX_OFFSET = 2147483584u;
static const float INV_4095_X2    = 0.000488400517f; // 2.0 / 4095.0

groupshared float3 s_ycocg[192];
groupshared float2 s_pix[192];
groupshared uint   s_tileNeedsWork;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

uint tex_slot(uint table_base, uint byte_off)
{
    return min(table_word(table_base, byte_off) & 0xcfffffffu, NULL_SLOT);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : (w & 0x0fffffffu), NULL_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    uint slot;
    if (hi)
    {
        slot = min(HEAP_VIEW_SLOT, NULL_SLOT);
        base_off = (w << 4u) | ((w >> 26u) & 12u);
    }
    else
    {
        slot = min(w & 0x0fffffffu, NULL_SLOT);
        base_off = t_shifts.Load(min(w & 0xcfffffffu, SHIFT_MAX_SLOT) << 2u);
    }
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

float3 decode_oct_normal(float3 enc)
{
    uint r = (uint)(enc.x * 255.0f);
    uint g = (uint)(enc.y * 255.0f);
    uint b = (uint)(enc.z * 255.0f);
    uint packed = r | (g << 8u) | (b << 16u);
    float ox = (float)(packed & 4095u) * INV_4095_X2 - 1.0f;
    float oy = (float)((packed >> 12u) & 4095u) * INV_4095_X2 - 1.0f;
    float oz = 1.0f - abs(ox) - abs(oy);
    float t  = saturate(-oz);
    ox += (ox >= 0.0f) ? -t : t;
    oy += (oy >= 0.0f) ? -t : t;
    return normalize(float3(ox, oy, oz));
}

float3 rgb_to_ycocg_tm(float3 col, float exposure, float tmScale)
{
    float3 c = col * exposure;
    float  luma = dot(c, float3(0.2125f, 0.7154f, 0.0721f));
    float3 s = c * rcp(luma * tmScale + 1.0f);
    float  y  = 0.25f * (s.r + s.b) + 0.5f * s.g;
    float  co = 0.5f * (s.r - s.b);
    float  cg = 0.5f * s.g - 0.25f * (s.r + s.b);
    return float3(y, co, cg);
}

uint pack_rgb9e5(float3 c)
{
    c = clamp(c, 0.0f, 65408.0f);
    float maxC = max(max(c.r, c.g), max(c.b, asfloat(0x37800000u)));
    uint expBits = (asuint(maxC) + 0x07804000u) & 0x7f800000u;
    float scale = asfloat(expBits);
    uint r = asuint(c.r + scale) & 511u;
    uint g = asuint(c.g + scale) << 9u;
    uint b = asuint(c.b + scale) << 18u;
    uint e = (expBits << 4u) + 0x10000000u;
    return e | b | g | r;
}

float eval_reproj_error(
    int2 candPix,
    float2 invFullRes,
    float3 hitPos,
    Texture2D<float4> t_prevNorm,
    Texture2D<float4> t_prevDepth,
    float3 prX, float3 prY, float3 prZ)
{
    float3 pnEnc = t_prevNorm.Load(int3(candPix, 0)).xyz;
    float  pDepth = abs(t_prevDepth.Load(int3(candPix, 0)).x);

    float2 cNdc = float2(
        ((float)candPix.x + 0.5f) * 2.0f * invFullRes.x - 1.0f,
        1.0f - ((float)candPix.y + 0.5f) * 2.0f * invFullRes.y
    );

    float3 prevRay = float3(
        prX.x * cNdc.x + prX.y * cNdc.y + prX.z,
        prY.x * cNdc.x + prY.y * cNdc.y + prY.z,
        prZ.x * cNdc.x + prZ.y * cNdc.y + prZ.z
    );
    float3 prevV = normalize(prevRay);
    float3 prevN = decode_oct_normal(pnEnc);
    float3 prevR = prevV - 2.0f * dot(prevV, prevN) * prevN;

    float3 d = hitPos - prevRay * pDepth;
    float  d2 = dot(d, d);
    return abs(d2 - sqrt(d2) * dot(prevR, d));
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    const uint tabA = ud[1].x;
    const uint tabB = ud[1].y;
    const uint g    = gid.x + ud[2].z;

    const bool isThread0 = (gtid == 0u);
    if (isThread0) s_tileNeedsWork = 0u;

    // 2x2 quad-swizzled 8x8 pixel mapping (lanes 4k..4k+3 form a 2x2 quad).
    const uint quadX = (((gtid >> 2u) & 3u) << 1u) | (gtid & 1u);
    const uint quadY = ((gtid >> 4u) << 1u) | ((gtid >> 1u) & 1u);
    const uint tileOffX = (g << 3u) & 8u;
    const uint tileOffY = (g << 2u) & 8u;

    Buffer<float4> t_tileList = ResourceDescriptorHeap[tex_slot(tabB, 0u)];
    uint packedTile = WaveReadLaneFirst(asuint(t_tileList.Load(min(g >> 2u, 134217727u)).x));

    const int2 pix = int2(
        (int)((packedTile & 0xffffu) + tileOffX + quadX),
        (int)((packedTile >> 16u) + tileOffY + quadY)
    );

    uint reflOff, expOff;
    ByteAddressBuffer cb_refl = open_cbv(tabA, 4128u, reflOff);
    ByteAddressBuffer raw_exp = open_raw(tabA, 704u, expOff);

    float2 traceRes = asfloat(cb_refl.Load2(reflOff + 0u));
    float4 fullRes  = asfloat(cb_refl.Load4(reflOff + 48u)); // fullW, fullH, invFullW, invFullH
    float  tmMul    = asfloat(cb_refl.Load(reflOff + 144u));

    Texture2D<float4> t_adapt = ResourceDescriptorHeap[tex_slot(tabA, 2752u)];
    float tmScale = WaveReadLaneFirst(tmMul * t_adapt.Load(int3(0, 0, 0)).x);
    float2 expPair = asfloat(raw_exp.Load2(expOff + 0u));
    float exposure    = expPair.x;
    float invExposure = expPair.y;

    float2 uv = (float2(pix) + 0.5f) * fullRes.zw;
    int2 tracePix = int2(uv * traceRes);

    uint scale = WaveReadLaneFirst((uint)round(fullRes.x / traceRes.x));
    int2 baseTile = int2((uint2(pix) & ~7u) / scale) - 2;
    bool wideCache = WaveReadLaneFirst(
        (scale <= 1u)
        || (fullRes.x != traceRes.x * (float)scale)
        || (fullRes.y != traceRes.y * (float)scale)
    );
    uint ldsStrideShift = wideCache ? 4u : 3u;
    int  ldsMaxCoord    = wideCache ? 11 : 7;

    // 1. Preload trace-resolution neighborhood into LDS.
    //    Exact half-res (scale == 2) fits in 8x8 (64 entries, 1 pass); full-res
    //    (scale == 1) and non-exact ratios use 12x16 (192 entries, 3 passes, rows 0..11)
    //    so cLds + [-2..2] in [0..11] never reads out of bounds (matches by_hash/code.rs).
    {
        Texture2D<float4> t_hitInfo = ResourceDescriptorHeap[tex_slot(tabB, 192u)];
        Texture2D<float4> t_rawRefl = ResourceDescriptorHeap[tex_slot(tabB, 416u)];
        Texture2D<float4> t_depth   = ResourceDescriptorHeap[tex_slot(tabA, 3008u)];
        uint loadCount = wideCache ? 192u : 64u;
        [loop]
        for (uint i = gtid; i < loadCount; i += 64u)
        {
            uint tx = wideCache ? (i >> 4u) : (i & 7u);
            uint ty = wideCache ? (i & 15u) : (i >> 3u);
            if (!wideCache || (ty < 12u))
            {
                int2 sp = clamp(baseTile + int2((int)tx, (int)ty), int2(0, 0), int2(traceRes - 1.0f));

                uint hitWord = asuint(t_hitInfo.Load(int3(sp, 0)).x);
                int2 fullSp  = sp * (int)scale;
                float3 col   = float3(0.0f, 0.0f, 0.0f);

                if (hitWord == 0xffffffffu)
                {
                    if (t_depth.Load(int3(fullSp, 0)).x != 0.0f)
                    {
                        col = t_rawRefl.Load(int3(fullSp, 0)).xyz;
                    }
                }
                else
                {
                    fullSp += int2((int)((hitWord >> 24u) & 1u), (int)((hitWord >> 25u) & 1u));
                    col = t_rawRefl.Load(int3(fullSp, 0)).xyz;
                }

                uint ldsIdx = wideCache ? i : (tx * 8u + ty);
                s_ycocg[ldsIdx] = rgb_to_ycocg_tm(col, exposure, tmScale);
                s_pix[ldsIdx]   = float2(fullSp);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // 2. Active pixel check + quad neighbor activity.
    Texture2D<uint4> t_stencil = ResourceDescriptorHeap[tex_slot(tabB, 224u)];
    uint stencil = t_stencil.Load(int3(pix, 0)).y;
    bool skipStencil = (((stencil >> 2u) & 1u) == 1u) || (stencil == 0u);
    bool inScreen    = (pix.x < (int)fullRes.x) && (pix.y < (int)fullRes.y);
    bool isActive    = inScreen && !skipStencil;

    uint actI = isActive ? 1u : 0u;
    bool allQuadActive = isActive
        && (QuadReadAcrossX(actI) != 0u)
        && (QuadReadAcrossY(actI) != 0u)
        && (QuadReadAcrossDiagonal(actI) != 0u);

    // Load per-pixel geometry for curvature (must execute before QuadReadAcross* below).
    float3 surfPos = float3(0.0f, 0.0f, 0.0f);
    float3 N       = float3(0.0f, 0.0f, 1.0f);
    float  rough   = 0.0f;
    float  linZ    = 0.0f;
    float3 rayDir  = float3(0.0f, 0.0f, 1.0f);
    float4 reflRay = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  reflDot = 0.0f;
    uint   curMeta = 0u;

    float3 meanYcc   = float3(0.0f, 0.0f, 0.0f);
    float3 sigmaYcc  = float3(0.0f, 0.0f, 0.0f);
    float3 centerYcc = float3(0.0f, 0.0f, 0.0f);

    uint viewOff, camOff;
    ByteAddressBuffer raw_view = open_raw(tabB, 32u, viewOff);
    ByteAddressBuffer cb_cam   = open_cbv(tabB, 608u, camOff);

    if (isActive)
    {
        Texture2D<float4> t_depth   = ResourceDescriptorHeap[tex_slot(tabA, 3008u)];
        Texture2D<float4> t_reflRay = ResourceDescriptorHeap[tex_slot(tabB, 64u)];
        Texture2D<float4> t_norm    = ResourceDescriptorHeap[tex_slot(tabB, 352u)];
        Texture2D<uint4>  t_meta    = ResourceDescriptorHeap[tex_slot(tabA, 1792u)];

        float rawDepth = t_depth.Load(int3(pix, 0)).x;
        reflRay = t_reflRay.Load(int3(tracePix, 0));
        float4 normEnc = t_norm.Load(int3(pix, 0));
        curMeta = t_meta.Load(int3(pix, 0)).y & 7u;

        float4 v8  = asfloat(raw_view.Load4(viewOff + 8u));
        float4 v24 = asfloat(raw_view.Load4(viewOff + 24u));
        float3 v40 = asfloat(raw_view.Load3(viewOff + 40u));
        float3 c160 = asfloat(cb_cam.Load3(camOff + 160u));

        linZ = v8.x / ((v8.y + 1.0f) - rawDepth);
        reflDot = dot(reflRay.yzw, c160);

        float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        rayDir = float3(
            v8.z  * ndc.x + v8.w  * ndc.y + v24.x,
            v24.y * ndc.x + v24.z * ndc.y + v24.w,
            v40.x * ndc.x + v40.y * ndc.y + v40.z
        );
        surfPos = rayDir * linZ;
        N       = decode_oct_normal(normEnc.xyz);
        rough   = normEnc.w;

        // 2x2 jitter hash to pick center sample when half-res.
        uint2 seed = cb_refl.Load2(reflOff + 512u);
        uint hY = (uint)(pix.y & ~1) * 1664525u + 1013904223u;
        uint hX = (hY + (uint)(pix.x & ~1)) * 1664525u + 1013904223u;
        hY += hX * 1664525u; hY ^= hY >> 16u;
        hX ^= hX >> 16u;     hX += hY * 1664525u;
        hY += hX * 1664525u;
        hX = (hX ^ (hX >> 16u)) + seed.x;
        hY = (hY ^ (hY >> 16u)) + seed.y;
        bool isCenterSample = (fullRes.x == traceRes.x)
            || ((pix.x == ((pix.x & ~1) | (int)(hX & 1u))) && (pix.y == ((pix.y & ~1) | (int)(hY & 1u))));

        int2 cLds = tracePix - baseTile;
        if (isCenterSample)
        {
            int2 cc = clamp(cLds, int2(0, 0), int2(ldsMaxCoord, ldsMaxCoord));
            centerYcc = s_ycocg[((uint)cc.x << ldsStrideShift) + (uint)cc.y];
        }

        // 3. 5x5 spatial weighted mean & variance in YCoCg (float32, zero software f16!).
        float3 m1 = float3(0.0f, 0.0f, 0.0f);
        float3 m2 = float3(0.0f, 0.0f, 0.0f);
        float  wSum = 0.0f;
        float2 pixF = float2(pix);

        [loop]
        for (int dx = -2; dx <= 2; ++dx)
        {
            int lx = cLds.x + dx;
            if (lx < 0 || lx > ldsMaxCoord) continue;
            uint colBase = (uint)lx << ldsStrideShift;
            [unroll]
            for (int dy = -2; dy <= 2; ++dy)
            {
                int ly = cLds.y + dy;
                if (ly < 0 || ly > ldsMaxCoord) continue;
                uint idx = colBase + (uint)ly;
                float3 tap = s_ycocg[idx];
                if (any(tap != 0.0f))
                {
                    float2 d = s_pix[idx] - pixF;
                    float  w = rcp(dot(d, d) * 5.0f + 1.0f);
                    m1   += tap * w;
                    m2   += (tap * tap) * w;
                    wSum += w;
                }
            }
        }

        if (wSum > 0.0f)
        {
            float invW = rcp(wSum);
            meanYcc  = m1 * invW;
            sigmaYcc = sqrt(abs(m2 * invW - meanYcc * meanYcc));
            if (!any(centerYcc != 0.0f))
            {
                centerYcc = meanYcc;
            }
        }
    }

    // 4. Surface curvature via native quad shuffles (uniform control flow!).
    float3 nxQ = QuadReadAcrossX(N);
    float3 nyQ = QuadReadAcrossY(N);
    float3 ndQ = QuadReadAcrossDiagonal(N);
    float3 pxQ = QuadReadAcrossX(surfPos);
    float3 pyQ = QuadReadAcrossY(surfPos);
    float3 pdQ = QuadReadAcrossDiagonal(surfPos);

    float curvature = 0.0f;
    if (allQuadActive)
    {
        float cX = length(N - nxQ) / max(2e-4f, length(surfPos - pxQ));
        float cY = length(N - nyQ) / max(2e-4f, length(surfPos - pyQ));
        float cD = length(N - ndQ) / max(2e-4f, length(surfPos - pdQ));
        curvature = (cX + cY + cD) * (1.0f / 3.0f);
    }

    // 5. Three-candidate temporal reprojection & blending.
    if (isActive)
    {
        float3 V = normalize(rayDir);
        float3 R = V - 2.0f * dot(V, N) * N;
        float  hitDist = abs(reflRay.x);

        float3 reflDelta = asfloat(cb_refl.Load3(reflOff + 480u));
        float3 hitPos = (surfPos - reflRay.yzw) + reflDelta + R * hitDist;

        // Curved-mirror virtual reflection point (orthonormal frame around N).
        float  sg = (N.z >= 0.0f) ? 1.0f : -1.0f;
        float  a  = rcp(sg + N.z);
        float3 T  = float3(N.x * N.x * a * sg - 1.0f, N.x * N.y * a * sg, N.x * sg);
        float3 B  = float3(N.x * N.y * a, N.y * N.y * a - sg, N.y);

        float3 rVec = R * hitDist;
        float  rU = dot(rVec, T);
        float  rV = dot(rVec, B);
        float  rW = dot(rVec, N);
        float  curvScale = rcp(1.0f + 2.0f * curvature * rW);
        float3 virtOff   = T * (rU * curvScale) + B * (rV * curvScale) - N * (rW * curvScale);
        float3 reflOrgR  = reflRay.yzw - 2.0f * dot(reflRay.yzw, N) * N;
        float3 virtPos   = (surfPos + virtOff) - reflOrgR;

        float4 m416 = asfloat(cb_cam.Load4(camOff + 416u));
        float4 m432 = asfloat(cb_cam.Load4(camOff + 432u));
        float4 m448 = asfloat(cb_cam.Load4(camOff + 448u));
        float4 m464 = asfloat(cb_cam.Load4(camOff + 464u));

        float3 prX = asfloat(cb_refl.Load3(reflOff + 432u));
        float3 prY = asfloat(cb_refl.Load3(reflOff + 448u));
        float3 prZ = asfloat(cb_refl.Load3(reflOff + 464u));

        Texture2D<float4> t_prevNorm  = ResourceDescriptorHeap[tex_slot(tabB, 320u)];
        Texture2D<float4> t_prevDepth = ResourceDescriptorHeap[tex_slot(tabB, 288u)];

        float bestErr = 3.40282347e+38f;
        int2  bestPix = int2(-1, -1);
        bool  usedVirtual = false;

        // Candidate 1: virtual reflection point.
        {
            float3 cp = float3(
                m416.x * virtPos.x + m432.x * virtPos.y + m448.x * virtPos.z + m464.x,
                m416.y * virtPos.x + m432.y * virtPos.y + m448.y * virtPos.z + m464.y,
                m416.w * virtPos.x + m432.w * virtPos.y + m448.w * virtPos.z + m464.w
            );
            float2 cUV = float2((cp.x / cp.z) * 0.5f + 0.5f, (cp.y / cp.z) * -0.5f + 0.5f);
            int2   cP  = int2(round(cUV * fullRes.xy - 0.5f));
            if (cP.x >= 0 && cP.y >= 0 && cP.x < (int)fullRes.x && cP.y < (int)fullRes.y)
            {
                bestErr = eval_reproj_error(cP, fullRes.zw, hitPos, t_prevNorm, t_prevDepth, prX, prY, prZ);
                bestPix = cP;
                usedVirtual = true;
            }
        }

        // Candidate 2: surface motion vector.
        {
            float2 velScale = asfloat(raw_view.Load2(viewOff + 76u));
            Texture2D<float4> t_vel = ResourceDescriptorHeap[tex_slot(tabA, 2112u)];
            float2 vel = t_vel.Load(int3(pix, 0)).xy;
            float2 cUV = uv + vel * velScale;
            int2   cP  = int2(round(cUV * fullRes.xy - 0.5f));
            if (cP.x >= 0 && cP.y >= 0 && cP.x < (int)fullRes.x && cP.y < (int)fullRes.y)
            {
                float err = eval_reproj_error(cP, fullRes.zw, hitPos, t_prevNorm, t_prevDepth, prX, prY, prZ);
                if (err < bestErr)
                {
                    bestErr = err;
                    bestPix = cP;
                    usedVirtual = false;
                }
            }
        }

        // Candidate 3: direct hit-point ray reprojection.
        {
            float3 hp = rayDir * (linZ + hitDist);
            float3 cp = float3(
                m416.x * hp.x + m432.x * hp.y + m448.x * hp.z + m464.x,
                m416.y * hp.x + m432.y * hp.y + m448.y * hp.z + m464.y,
                m416.w * hp.x + m432.w * hp.y + m448.w * hp.z + m464.w
            );
            float2 cUV = float2((cp.x / cp.z) * 0.5f + 0.5f, (cp.y / cp.z) * -0.5f + 0.5f);
            int2   cP  = int2(round(cUV * fullRes.xy - 0.5f));
            if (cP.x >= 0 && cP.y >= 0 && cP.x < (int)fullRes.x && cP.y < (int)fullRes.y)
            {
                float err = eval_reproj_error(cP, fullRes.zw, hitPos, t_prevNorm, t_prevDepth, prX, prY, prZ);
                if (err < bestErr)
                {
                    bestErr = err;
                    bestPix = cP;
                    usedVirtual = false;
                }
            }
        }

        // Validate history sample at bestPix.
        bool   histValid = false;
        bool   histNegDepth = false;
        uint   prevMeta = 0u;
        float3 histYcc = float3(0.0f, 0.0f, 0.0f);
        float  simWeight = 1.0f;

        if (bestPix.x >= 0)
        {
            Texture2D<float4> t_prevRefl = ResourceDescriptorHeap[tex_slot(tabB, 256u)];
            float3 prevRgb = t_prevRefl.Load(int3(bestPix, 0)).xyz;
            if (any(prevRgb != 0.0f))
            {
                float prevD = t_prevDepth.Load(int3(bestPix, 0)).x;
                float depthBias = asfloat(cb_refl.Load(reflOff + 772u));

                uint prevExpOff;
                ByteAddressBuffer raw_prevExp = open_raw(tabA, 1088u, prevExpOff);
                float prevExp = asfloat(raw_prevExp.Load(prevExpOff));

                Texture2D<uint4> t_prevMeta = ResourceDescriptorHeap[tex_slot(tabB, 160u)];
                prevMeta = t_prevMeta.Load(int3(bestPix, 0)).x;

                histYcc = rgb_to_ycocg_tm(prevRgb, prevExp, tmScale);
                histNegDepth = (prevD < 0.0f);

                float absPrevD = abs(prevD);
                float dErr = min(abs(absPrevD - linZ), abs(absPrevD - linZ - reflDot + depthBias));
                float dTol = 0.15f * max(1e-5f, linZ);
                histValid = (dErr < dTol) && (((prevMeta >> 13u) & 7u) == curMeta);

                if (usedVirtual)
                {
                    float4 pNormEnc = t_prevNorm.Load(int3(bestPix, 0));
                    float3 pN = decode_oct_normal(pNormEnc.xyz);
                    float nDot = dot(N, pN);
                    float rDiff = abs(rough - pNormEnc.w);
                    float wSim = saturate(-50.0f * (rDiff - 0.02f)) * saturate(100.0001f * (nDot - 0.99f));
                    if (hitDist != 10000.0f)
                    {
                        float errW = saturate((bestErr - 0.05f + saturate(5.0f * rough)) * 1.05263162f);
                        wSim = lerp(wSim, 1.0f, errW);
                    }
                    simWeight = wSim;
                }
            }
        }

        // Temporal accumulation & variance box clamping.
        float  variance = tmScale * sigmaYcc.x;
        uint   accumFrames = 1u;
        float3 outYcc = meanYcc;

        uint temporalEnable = cb_refl.Load(reflOff + 628u);
        if (!histValid || temporalEnable == 0u)
        {
            float minVar0 = asfloat(cb_refl.Load(reflOff + 404u));
            float minVar1 = asfloat(cb_refl.Load(reflOff + 644u));
            variance = max(max(variance, 0.4f), max(minVar0, minVar1));
        }
        else
        {
            uint4 p128 = cb_refl.Load4(reflOff + 128u);
            int maxFrames = min((int)p128.x, 31);
            int prevFrames = histNegDepth ? maxFrames : (int)((prevMeta >> 10u) & 7u);
            if (!histNegDepth && prevFrames == 0) prevFrames = maxFrames;
            accumFrames = (uint)min(maxFrames, prevFrames + 1);

            float prevVar = histNegDepth ? 0.0f : ((float)(prevMeta & 127u) * 0.00787401572f);
            variance = lerp(variance, prevVar, 0.9f);

            float loK = simWeight + 1.0f;
            float hiK = simWeight * 2.0f + 2.0f;
            float conf = (sigmaYcc.x > 0.0f)
                ? saturate(1.0f - (abs(histYcc.x - meanYcc.x) - loK * sigmaYcc.x) / ((hiK - loK) * sigmaYcc.x))
                : ((abs(histYcc.x - meanYcc.x) == 0.0f) ? 1.0f : 0.0f);

            int denom = min(maxFrames, (int)(1u << ((accumFrames - 1u) & 31u)));
            float baseBlend = any(centerYcc != 0.0f) ? (1.0f - rcp((float)denom)) : 0.98f;
            float blend = max(0.25f, conf * baseBlend);

            float3 histClamped = histYcc;
            if (cb_refl.Load(reflOff + 160u) != 0u)
            {
                float2 bestUV = (float2(bestPix) + 0.5f) * fullRes.zw;
                float  uvDist = length(bestUV - uv);
                float  clipK  = lerp(asfloat(p128.z), asfloat(p128.w), saturate(variance * 2.0f));
                float3 boxLo  = meanYcc - clipK * sigmaYcc;
                float3 boxHi  = meanYcc + clipK * sigmaYcc;
                float  relax  = saturate(1.0f - 50.0f * uvDist) * conf;
                histClamped   = lerp(clamp(histYcc, boxLo, boxHi), histYcc, relax);
            }

            outYcc = lerp(centerYcc, histClamped, blend);
        }

        // Convert YCoCg -> RGB, inverse tonemap, and write outputs.
        float3 outRgb = float3(
            outYcc.x + outYcc.y - outYcc.z,
            outYcc.x + outYcc.z,
            outYcc.x - outYcc.y - outYcc.z
        );
        float outLuma = dot(outRgb, float3(0.2125f, 0.7154f, 0.0721f));
        outRgb *= rcp(max(1.0f - outLuma * tmScale, 1e-6f)) * invExposure;

        if (cb_refl.Load(reflOff + 672u) != 0u)
        {
            RWTexture2D<float4> u_outPack = ResourceDescriptorHeap[tex_slot(tabB, 576u)];
            float packed = asfloat(pack_rgb9e5(outRgb));
            u_outPack[pix] = float4(packed, packed, packed, packed);
        }
        else
        {
            RWTexture2D<float4> u_outRgb = ResourceDescriptorHeap[tex_slot(tabB, 512u)];
            u_outRgb[pix] = float4(outRgb, 0.0f);
        }

        uint metaPacked = (curMeta << 13u) | (min(accumFrames, 7u) << 10u) | (uint)(saturate(variance) * 127.0f);
        RWTexture2D<float4> u_outMeta = ResourceDescriptorHeap[tex_slot(tabB, 544u)];
        float metaF = asfloat(metaPacked);
        u_outMeta[pix] = float4(metaF, metaF, metaF, metaF);

        // Tile variance classification.
        float varThresh = asfloat(cb_refl.Load(reflOff + 644u));
        if (saturate((rough - 0.01f) * 200.0f) * variance > varThresh)
        {
            s_tileNeedsWork = 1u;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // 6. Single-thread tile-list append (only thread 0 participates).
    if (isThread0)
    {
        uint skipEmpty = cb_refl.Load(reflOff + 648u);
        uint needsWork = s_tileNeedsWork;
        if (!(skipEmpty != 0u && needsWork == 0u))
        {
            uint cntWord = table_word(tabB, 448u);
            uint cntSlot = min(cntWord & 0xcfffffffu, NULL_SLOT);
            uint cntShift = ((cntWord >> 31u) != 0u) ? 0u : t_shifts.Load(min(cntWord & 0xcfffffffu, SHIFT_MAX_SLOT) << 2u);
            RWByteAddressBuffer u_counter = ResourceDescriptorHeap[cntSlot];
            uint dstIdx;
            u_counter.InterlockedAdd(min(cntShift, RAW_MAX_OFFSET), 1u, dstIdx);

            uint tileCols = (uint)(fullRes.x * 0.125f);
            uint packedOut = (needsWork << 24u) | (tileCols * ((uint)pix.y >> 3u) + ((uint)pix.x >> 3u));
            RWBuffer<float4> u_tileList = ResourceDescriptorHeap[tex_slot(tabB, 480u)];
            float outF = asfloat(packedOut);
            u_tileList[min(dstIdx, 134217727u)] = float4(outF, outF, outF, outF);
        }
    }
}
