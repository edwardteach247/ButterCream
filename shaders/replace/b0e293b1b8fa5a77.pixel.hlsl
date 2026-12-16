// b0e293b1b8fa5a77, pixel: PS_DeferredTextured + COLOR2 Tint + Volumetric Voxel Cutout + Dither Discard.
// Sibling of 43e24028d4a1faef (0.278 ms/frame in-world on 1440p tour-city).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (20 dwords / 80 bytes): base = ud[4].y,
//               tabA = ud[base + 2].x, tabB = ud[base + 2].y, tabC = ud[base + 2].z, matOff = ud[base + 3].z
// - s0, space0: SamplerComparisonState (rain PCF shadow)
// - s1, space0: SamplerState (rain height map)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[66, 67, 75, 82]
// - ISG1: SV_Position (reg 0), COLOR1 (reg 1), TEXCOORD0 (reg 2.xy), TEXCOORD9 (reg 2.z),
//         TEXCOORD1 (reg 3.xyz), TEXCOORD4 (reg 4.xyzw), TEXCOORD3 (reg 5.xyz),
//         COLOR2 (reg 6.xyzw), TEXCOORD10 (reg 7.xyzw), TEXCOORD17 (reg 8.xyzw nointerpolation)
// - OSG1: SV_Target0..3 (float4), SV_Target4 (float2)
//
// Cycle 6b optimizations:
// - Branchless open_raw (eliminates 15 basic-block split diamonds), precomputed tabA4/tabB4/tabC4,
//   and drops redundant UMax/UMin clamps on constant buffer offsets (~160 fewer ALU ops).
// - Replaces three 30-instruction software IEEE reciprocal refinements inside the voxel loop with native 1.0f / x.
// - Vectorizes 19 scalar voxel volume struct loads (84B) into Load4/Load3/Load and 5 material texture-slot loads.
// - Eliminates ~60 v_mul_legacy_f32 selects, dead constant-zero QuadOp branch, WaveReadLaneFirst+IsHelperLane,
//   15 QuadReadLaneAt calls, WQM ballot discard emulation, and 5 duplicate dx.op.discard calls.
// - Adds early LOD-dither discard when voxel cutouts are disabled.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[5];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerComparisonState s0 : register(s0, space0);
SamplerState           s1 : register(s1, space0);

#include "view_heap_layout.hlsli"
static const uint VIEW_TITLE_LIMIT = TITLE_LIMIT;
static const uint NULL_VIEW_SLOT   = NULL_SLOT;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

uint table_word_at(uint tab4, uint word_off4)
{
    return t_tables.Load(tab4 + word_off4);
}

ByteAddressBuffer open_cbv_at(uint tab4, uint word_off4, out uint base_off)
{
    uint w = table_word_at(tab4, word_off4);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw_at(uint tab4, uint word_off4, out uint base_off)
{
    uint w = table_word_at(tab4, word_off4);
    bool hi = (w >> 31u) != 0u;
    uint shift = t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    base_off = hi ? ((w << 4u) | ((w >> 26u) & 12u)) : shift;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_dyn_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

float safe_rcp_inf(float d)
{
    float r = rcp(d);
    return isinf(r) ? abs(r) : r;
}

struct PSInput
{
    noperspective float4   pos  : SV_Position;
    linear float4          col1 : COLOR1;
    linear float2          tc0  : TEXCOORD0;
    linear float           tc9  : TEXCOORD9;
    linear float3          tc1  : TEXCOORD1;
    linear float4          tc4  : TEXCOORD4;
    linear float3          tc3  : TEXCOORD3;
    linear float4          col2 : COLOR2;
    linear float4          tc10 : TEXCOORD10;
    nointerpolation float4 tc17 : TEXCOORD17;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
    float2 rt4 : SV_Target4;
};

PSOutput main(PSInput input)
{
    const uint base   = ud[4].y;
    const uint tabA4  = (ud[base + 2u].x >> 5u) << 2u;
    const uint tabB4  = (ud[base + 2u].y >> 5u) << 2u;
    const uint tabC4  = (ud[base + 2u].z >> 5u) << 2u;
    const uint matOff = ud[base + 3u].z;

    // 1. Vectorized load of all 5 material texture slots (matOff + 0, +4, +12, +16, +20) and issue
    //    the 4 primary material fetches FIRST so their latency overlaps with frame/voxel/dither loads.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw_at(tabA4, 344u, matBase); // 2752 / 8
    uint4 m0 = matBuf.Load4(raw_dyn_off(matBase, matOff));
    uint2 m1 = matBuf.Load2(raw_dyn_off(matBase, matOff + 16u));

    Texture2D<float4> albedoTex = ResourceDescriptorHeap[min(m0.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> maskTex   = ResourceDescriptorHeap[min(m0.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> specTex   = ResourceDescriptorHeap[min(m1.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> normTex   = ResourceDescriptorHeap[min(m1.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];

    SamplerState samp66 = SamplerDescriptorHeap[66];
    SamplerState samp67 = SamplerDescriptorHeap[67];
    SamplerState samp75 = SamplerDescriptorHeap[75];
    SamplerState samp82 = SamplerDescriptorHeap[82];

    float3 albedo = albedoTex.Sample(samp82, input.tc0).rgb;
    float3 maskS  = maskTex.Sample(samp67, input.tc0).rgb;
    float2 specS  = specTex.Sample(samp67, input.tc0).xy;
    float2 normS  = normTex.Sample(samp75, input.tc0).xy;

    // 2. Frame buffer + voxel cutout flag + early LOD-dither discard when voxel cutouts are disabled.
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw_at(tabA4, 220u, frameBase); // 1760 / 8
    const uint frameIdx = frameBuf.Load(frameBase + 1520u);

    uint voxelCfgBase;
    ByteAddressBuffer voxelCfgBuf = open_raw_at(tabA4, 36u, voxelCfgBase); // 288 / 8
    const bool voxelEnabled = (voxelCfgBuf.Load(voxelCfgBase + 40u) & 1u) != 0u;

    uint ditherBase;
    ByteAddressBuffer ditherBuf = open_raw_at(tabB4, 4u, ditherBase); // 32 / 8
    const bool invertDither = (ditherBuf.Load(ditherBase + 32u) != 0u);

    const float ign9Phase = (float)((frameIdx + 9u) & 63u);
    const float2 ign9Coord = input.pos.xy + ign9Phase * 5.58823776f;
    const float ign9 = frac(52.9829178f * frac(0.0671105608f * ign9Coord.x + 0.00583714992f * ign9Coord.y));

    if (!voxelEnabled)
    {
        float threshold = invertDither ? (1.0f - input.tc17.x) : input.tc17.x;
        if (ign9 > threshold)
        {
            discard;
        }
    }

    // 4. Camera/screen parameters (tabB + 224 -> 28) and camera world pos (tabB + 416 -> 52).
    uint camBase;
    ByteAddressBuffer camBuf = open_raw_at(tabB4, 28u, camBase);
    float4 c16 = asfloat(camBuf.Load4(camBase + 16u));
    float4 c32 = asfloat(camBuf.Load4(camBase + 32u));
    float  c48 = asfloat(camBuf.Load(camBase + 48u));
    float4 c68 = asfloat(camBuf.Load4(camBase + 68u));

    float ndcX = mad(input.pos.x * 2.0f, c68.z, -1.0f);
    float ndcY = mad(-input.pos.y * 2.0f, c68.w, 1.0f);
    float3 viewRay = float3(
        mad(c16.x, ndcX, mad(c16.y, ndcY, c16.z)),
        mad(c16.w, ndcX, mad(c32.x, ndcY, c32.y)),
        mad(c32.z, ndcX, mad(c32.w, ndcY, c48))
    ) * input.pos.w;

    uint cbB416Base;
    ByteAddressBuffer cbB416 = open_cbv_at(tabB4, 52u, cbB416Base);
    float3 camPos = asfloat(cbB416.Load3(cbB416Base + 192u));
    float3 relPos = input.tc3 - camPos;

    // 5. Object buffer (tabB + 96 -> 12): rain enable (+0) and packed object ID (+20).
    uint objBase;
    ByteAddressBuffer objBuf = open_raw_at(tabB4, 12u, objBase);
    float obj0  = asfloat(objBuf.Load(objBase));
    uint  obj20 = objBuf.Load(objBase + 20u);

    // 6. Optional volumetric voxel cutout + dither discard (runs when voxelEnabled).
    if (voxelEnabled)
    {
        float voxelFactor = 1.0f;
        uint instExtraBase;
        ByteAddressBuffer instExtraBuf = open_raw_at(tabA4, 356u, instExtraBase); // 2848 / 8
        uint instId = instExtraBuf.Load(raw_dyn_off(instExtraBase, obj20 * 48u + 36u)) & 65535u;

        uint voxelListBase;
        ByteAddressBuffer voxelListBuf = open_raw_at(tabA4, 100u, voxelListBase); // 800 / 8
        uint listOff = instId * 76u;
        uint listFlags = voxelListBuf.Load(min(voxelListBase + listOff + 72u, RAW_MAX_OFFSET));
        if ((listFlags & 16u) == 0u)
        {
            uint volCount = voxelListBuf.Load(min(voxelListBase + listOff, RAW_MAX_OFFSET));
            if (volCount != 0u)
            {
                uint voxelVolBase;
                ByteAddressBuffer voxelVolBuf = open_raw_at(tabA4, 284u, voxelVolBase); // 2272 / 8
                float maxDist = max(asfloat(voxelCfgBuf.Load(voxelCfgBase + 32u)), 0.0f);

                bool   found = false;
                uint   hitBitmaskOff = 0u;
                uint3  hitDims = uint3(0u, 0u, 0u);
                float3 hitVCoord = float3(0.0f, 0.0f, 0.0f);
                float  hitSd = 1.0f;

                uint limit = min(volCount, 128u);
                for (uint i = 0u; i < limit; ++i)
                {
                    uint volIdx = voxelListBuf.Load(raw_dyn_off(voxelListBase, listOff + 4u + i * 4u));
                    uint vOff = volIdx * 84u;

                    uint   bitmaskOff = voxelVolBuf.Load(raw_dyn_off(voxelVolBase, vOff));
                    float4 row0       = asfloat(voxelVolBuf.Load4(raw_dyn_off(voxelVolBase, vOff + 4u)));
                    float4 row1       = asfloat(voxelVolBuf.Load4(raw_dyn_off(voxelVolBase, vOff + 20u)));
                    float4 row2       = asfloat(voxelVolBuf.Load4(raw_dyn_off(voxelVolBase, vOff + 36u)));
                    uint   packedDims = voxelVolBuf.Load(raw_dyn_off(voxelVolBase, vOff + 52u));
                    float3 bMin       = asfloat(voxelVolBuf.Load3(raw_dyn_off(voxelVolBase, vOff + 56u)));
                    float3 bMax       = asfloat(voxelVolBuf.Load3(raw_dyn_off(voxelVolBase, vOff + 68u)));

                    uint3  dims  = uint3(packedDims & 1023u, (packedDims >> 10u) & 1023u, (packedDims >> 20u) & 1023u);
                    float3 fDims = float3(dims);

                    float3 d = relPos - float3(row0.w, row1.w, row2.w);
                    float3 loc = d.x * row0.xyz + d.y * row1.xyz + d.z * row2.xyz;

                    float3 voxelSize = (bMax - bMin) * rcp(fDims);
                    float3 invVoxelSize = 1.0f / voxelSize;
                    float3 vCoord = (loc - bMin) * invVoxelSize;

                    float sd;
                    if (all(vCoord >= 0.0f) && all(vCoord < fDims))
                    {
                        float3 edge = min(fDims - vCoord, vCoord) * voxelSize;
                        sd = -min(min(edge.x, edge.y), edge.z);
                    }
                    else
                    {
                        float3 clamped = clamp(vCoord, 0.0f, fDims);
                        float3 diff = (vCoord - clamped) * voxelSize;
                        sd = length(diff);
                    }

                    if (bitmaskOff != 0xffffffffu && sd <= maxDist)
                    {
                        found = true;
                        hitBitmaskOff = bitmaskOff;
                        hitDims = dims;
                        hitVCoord = vCoord;
                        hitSd = sd;
                        break;
                    }
                }

                if (found && !(hitSd > 0.0f))
                {
                    int3   baseCell   = int3(floor(hitVCoord));
                    float3 halfMinusV = 0.5f - hitVCoord;
                    float  voxelExp   = asfloat(voxelCfgBuf.Load(voxelCfgBase + 12u));
                    bool   zeroExp    = (voxelExp == 0.0f);

                    float sumAll = 0.0f;
                    float sumSet = 0.0f;

                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        int cx = baseCell.x + dx;
                        float fx = (float)cx + halfMinusV.x;
                        float fx2 = fx * fx;
                        bool xOk = ((uint)cx < hitDims.x);

                        for (int dy = -1; dy <= 1; ++dy)
                        {
                            int cy = baseCell.y + dy;
                            float fy = (float)cy + halfMinusV.y;
                            float fxy2 = mad(fy, fy, fx2);
                            bool xyOk = xOk && ((uint)cy < hitDims.y);

                            for (int dz = -1; dz <= 1; ++dz)
                            {
                                int cz = baseCell.z + dz;
                                float fz = (float)cz + halfMinusV.z;
                                float dist = sqrt(mad(fz, fz, fxy2));
                                float t = saturate((dist - 1.5f) * -0.6666666865348816f);
                                float w = zeroExp ? 1.0f : exp2(voxelExp * log2(t));

                                if (xyOk && ((uint)cz < hitDims.z))
                                {
                                    uint bitIdx = ((uint)cz * hitDims.y + (uint)cy) * hitDims.x + (uint)cx;
                                    uint wordOff = ((bitIdx >> 3u) & 0x1ffffffcu) + hitBitmaskOff;
                                    uint word = matBuf.Load(raw_dyn_off(matBase, wordOff));
                                    if ((word & (1u << (bitIdx & 31u))) != 0u)
                                    {
                                        sumSet += w;
                                    }
                                }
                                sumAll += w;
                            }
                        }
                    }

                    voxelFactor = mad(-sumSet, rcp(sumAll), 1.0f);
                }
            }
        }

        float threshold = invertDither ? mad(-voxelFactor, input.tc17.x, 1.0f) : (voxelFactor * input.tc17.x);
        if (ign9 > threshold)
        {
            discard;
        }
    }

    // 7. Wetness / rain shadow occlusion (tabA + 1600 -> 200).
    uint buf1600Base;
    ByteAddressBuffer bufA1600 = open_raw_at(tabA4, 200u, buf1600Base);
    uint2 r532 = bufA1600.Load2(buf1600Base + 532u);
    uint  p504 = bufA1600.Load(buf1600Base + 504u);
    float rainOcc;
    if ((r532.x & 1u) != 0u)
    {
        float4 p172 = asfloat(bufA1600.Load4(buf1600Base + 172u));
        float2 p188 = asfloat(bufA1600.Load2(buf1600Base + 188u));
        uint2  p468 = bufA1600.Load2(buf1600Base + 468u);

        float2 rainUV = float2(mad(p172.x, relPos.x, p172.w), mad(p172.y, relPos.y, p188.x));
        float  rainZ  = saturate(mad(p172.z, relPos.z, p188.y));

        Texture2D<float4> rainTex = ResourceDescriptorHeap[min(table_word_at(tabA4, 648u), NULL_VIEW_SLOT)];
        float rainH = rainTex.Sample(s1, rainUV).x;

        float hLo = f16tof32(p468.y);
        float hHi = f16tof32(p468.y >> 16u);
        float eLo = f16tof32(p468.x);
        float eK  = f16tof32(p468.x >> 16u);
        float eHi = f16tof32(p504);

        float t1 = saturate(((rainZ - rainH) - hHi) * safe_rcp_inf(hLo - hHi));
        rainOcc = saturate((exp2(-1.44269502f * t1 * eK) - eHi) * safe_rcp_inf(eLo - eHi));
    }
    else
    {
        float3 p148 = asfloat(bufA1600.Load3(buf1600Base + 148u));
        float3 p160 = asfloat(bufA1600.Load3(buf1600Base + 160u));
        float2 cmpUV = float2(mad(p148.x, relPos.x, p160.x), mad(p148.y, relPos.y, p160.y));
        float  cmpZ  = saturate(mad(p148.z, relPos.z, p160.z));

        Texture2D<float4> cmpTex = ResourceDescriptorHeap[min(table_word_at(tabA4, 652u), NULL_VIEW_SLOT)];
        rainOcc = cmpTex.SampleCmpLevelZero(s0, cmpUV, cmpZ);
    }

    // 8. Material constant buffer (tabC + 0).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv_at(tabC4, 0u, cbCBase);
    float2 cbC32  = asfloat(cbC.Load2(cbCBase + 32u));
    float  cbC76  = asfloat(cbC.Load(cbCBase + 76u));
    float4 cbC80  = asfloat(cbC.Load4(cbCBase + 80u));
    float  cbC96  = asfloat(cbC.Load(cbCBase + 96u));
    float  cbC116 = asfloat(cbC.Load(cbCBase + 116u));
    float  cbC132 = asfloat(cbC.Load(cbCBase + 132u));
    float2 cbC152 = asfloat(cbC.Load2(cbCBase + 152u));
    float3 cbC160 = asfloat(cbC.Load3(cbCBase + 160u));
    float3 cbC212 = asfloat(cbC.Load3(cbCBase + 212u));
    float4 cbC224 = asfloat(cbC.Load4(cbCBase + 224u));
    float3 cbC240 = asfloat(cbC.Load3(cbCBase + 240u));
    float  cbC264 = asfloat(cbC.Load(cbCBase + 264u));

    // 9. TBN frame.
    float3 N  = input.tc1;
    float3 T  = input.tc4.xyz;
    float3 B  = input.tc4.w * cross(T, N);
    float3 Tn = normalize(T);
    float3 Bn = normalize(B);
    float3 Nn = normalize(N);

    // 10. Optional detail texture layer (with optional UV rotation & stochastic tiling).
    float2 detUV = input.tc0;
    if (asuint(cbC224.w) != 0u)
    {
        float ang = cbC224.w * 0.00277777761f;
        float fracAng = ang - trunc(ang);
        float rad = (fracAng - round(fracAng)) * 6.28318548f;
        float sRot, cRot;
        sincos(rad, sRot, cRot);
        detUV = float2(mad(cRot, input.tc0.x, -sRot * input.tc0.y), mad(cRot, input.tc0.y, sRot * input.tc0.x));
    }

    float  detH    = 0.5f;
    float2 detNegN = float2(0.0f, 0.0f);
    if (!(cbC212.y == 24.0f && cbC212.z == 24.0f))
    {
        float detMask = (cbC224.x < 0.0f) ? maskS.x : cbC224.x;
        float sliceIdx = cbC224.y;
        if (cbC224.y < 0.0f)
        {
            uint3 tbl = cbC.Load3(cbCBase + 272u);
            uint sh = ((uint)(16.0f * maskS.y)) << 1u;
            uint id = ((tbl.x >> sh) & 3u) | (((tbl.y >> sh) & 3u) << 2u) | (((tbl.z >> sh) & 3u) << 4u);
            sliceIdx = (float)id;
        }
        float slice = round(trunc(sliceIdx));
        float2 duv = detUV * (cbC212.yz * input.tc9);

        Texture2DArray<float4> detTex = ResourceDescriptorHeap[min(m0.w & 0x07ffffffu, VIEW_TITLE_LIMIT)];
        float3 detS;
        if (cbC224.z != 0.0f)
        {
            float2 dux = ddx_coarse(duv);
            float2 duy = ddy_coarse(duv);
            Texture2DArray<float4> noiseTex = ResourceDescriptorHeap[min(table_word_at(tabA4, 632u), NULL_VIEW_SLOT)];
            float n  = noiseTex.SampleLevel(samp66, float3(duv * 0.02f, 0.0f), 0.0f).x * 8.0f;
            float nf = frac(n);
            float ni = floor(n);

            float t0 = ni * 0.477464795f;
            float f0 = t0 - trunc(t0);
            float off0 = sin((f0 - round(f0)) * 6.28318548f);

            float t1 = (ni + 1.0f) * 0.477464795f;
            float f1 = t1 - trunc(t1);
            float off1 = sin((f1 - round(f1)) * 6.28318548f);

            float3 d0 = detTex.SampleGrad(samp75, float3(duv + off0, slice), dux, duy).xyz;
            float3 d1 = detTex.SampleGrad(samp75, float3(duv + off1, slice), dux, duy).xyz;
            float diffSum = (d0.x + d0.y + d0.z) - (d1.x + d1.y + d1.z);
            detS = lerp(d0, d1, saturate(mad(-0.1f, diffSum, nf)));
        }
        else
        {
            detS = detTex.Sample(samp75, float3(duv, slice)).xyz;
        }

        detH = mad(detS.z - 0.5f, detMask, 0.5f);
        detNegN = -(detS.xy * 2.0f - 1.0f) * (cbC212.x * detMask);
    }

    // 11. Detail normal RNM blend -> world normal.
    float2 nBase  = normS * 2.0f - 1.0f;
    float  rnmDot = 0.5f * (nBase.x * detNegN.x + nBase.y * detNegN.y + 2.0f);
    float2 nComb  = rnmDot * nBase - detNegN;
    float  nCombZ = sqrt(max(1e-4f, 1.0f - nComb.y * nComb.y - nComb.x * nComb.x));
    float2 nScaled = (cbC116 != 1.0f) ? (nComb * cbC116) : nComb;
    float3 worldN = normalize(nScaled.x * Tn + nScaled.y * Bn + nCombZ * Nn);

    // 12. Color modulation (sRGB->linear tint, col1 lerp, and COLOR2 luma-scaled tint).
    float cavOverlay = (maskS.z < 0.5f)
        ? mad(2.0f * maskS.z, detH, -maskS.z)
        : (1.0f - 2.0f * (1.0f - maskS.z) * (1.0f - detH) - maskS.z);
    float cavMod = cbC264 * cavOverlay;

    float detRoughMod = saturate(
        specS.y
        + cbC240.y * saturate(1.0f - 2.0f * detH)
        + cbC240.z * (0.5f * saturate(2.0f * detH - 1.0f))
    );
    float detAlbedoMul = mad(saturate(detH) * 2.0f - 1.0f, cbC240.x, 1.0f);

    float3 tintLin = select(
        cbC160 > 0.04045f,
        exp2(2.4f * log2((cbC160 + 0.055f) * 0.94786733f)),
        cbC160 * 0.07739938f
    );
    float3 colMod = lerp(input.col1.rgb, tintLin, cbC152.y);
    float3 preColor = (albedo * detAlbedoMul) * colMod;

    float luma = mad(0.07209999859333038330078125f, preColor.b,
                     mad(0.2125000059604644775390625f, preColor.r,
                         0.7153999805450439453125f * preColor.g));
    float3 baseColor = lerp(preColor, input.col2.rgb * (luma * cbC32.y), cbC32.x * input.col2.a);

    // 13. Frame / wetness / puddle / curvature parameters.
    float2 f304  = asfloat(frameBuf.Load2(frameBase + 304u));
    float4 f312  = asfloat(frameBuf.Load4(frameBase + 312u));
    float2 f1728 = asfloat(frameBuf.Load2(frameBase + 1728u));

    float p232 = asfloat(bufA1600.Load(buf1600Base + 232u));
    uint  p548 = bufA1600.Load(buf1600Base + 548u);

    Texture2D<float4> puddleTex = ResourceDescriptorHeap[min(table_word_at(tabA4, 392u), NULL_VIEW_SLOT)];
    float2 puddleUV = mad(asfloat(r532.y), viewRay.xy - camPos.xy, 0.5f);
    float  puddle   = puddleTex.SampleLevel(samp66, puddleUV, 0.0f).x;

    float3 viewDir = -normalize(viewRay);
    float  fres    = saturate(1.0f - dot(worldN, viewDir));
    float  fres2   = fres * fres;
    float  fres4   = fres2 * fres2;
    float  fres10  = (fres4 * fres4) * fres2;
    float  rough1  = mad(fres10, detRoughMod * cbC80.z, detRoughMod);

    float wetBias = 0.503921568f - f16tof32(p504 >> 16u);
    float wetMin  = f16tof32(p548);
    float wetMax  = f16tof32(p548 >> 16u);
    float midWet  = max(min(puddle, wetMin), min(max(puddle, wetMin), wetMax));
    float upFade  = saturate((N.z - p232) * 1.53846157f);
    float rainWet = (midWet * rainOcc * upFade) * wetBias;

    float wA = (obj0 <= 0.0f) ? rainWet : 0.0f;
    float wetness = clamp(mad(-saturate(1.0f - 10.0f * wA), cbC80.y, wA), -1.0f, 1.0f);

    // 14. Depth-curve AO / curvature encode.
    float dNorm = saturate((input.pos.w - f312.x) * safe_rcp_inf(f312.y - f312.x));
    float g = 1.0f - sqrt(abs(f312.z));
    float k = (f312.z > 0.0f) ? rcp(g) : g;
    float curve;
    if (dNorm < f312.w)
    {
        curve = (f312.w * dNorm) * rcp(mad(f312.w - dNorm, k, dNorm));
    }
    else
    {
        float denom = (1.00000095f - dNorm) - (f312.w - dNorm) * k;
        curve = mad((1.0f - f312.w) * (dNorm - 1.0f), rcp(denom), 1.0f);
    }
    curve = saturate(curve);

    float aoWeight   = lerp(f304.x, f304.y, curve) * (cbC80.x + cbC76 * ((maskS.z - 0.49411765f) + cavMod));
    float geomNdotV  = max(0.17364f, dot(N, viewDir));
    float signedCurv = aoWeight * rcp(2.87952089f * geomNdotV * f304.y);
    float sqrtCurv   = sqrt(abs(signedCurv));
    float encCurv    = saturate(mad(signedCurv < 0.0f ? -sqrtCurv : sqrtCurv, 0.5f, 0.5f));

    // 15. Uniform emissive material classification + IGN dither (phase +19).
    float emissive = saturate(saturate(-cbC152.x) + cbC96);
    bool  hasEmiss = (emissive > 0.0f);

    float  ign19Phase = (float)((frameIdx + 19u) & 63u);
    float2 ign19Coord = input.pos.xy + ign19Phase * 5.58823776f;
    float  ign19      = frac(52.9829178f * frac(0.0671105608f * ign19Coord.x + 0.00583714992f * ign19Coord.y));

    // 16. Toksvig normal-variance specular AA.
    float rough2 = rough1;
    if (cbC132 > 0.0f)
    {
        float3 dnx = ddx_coarse(worldN);
        float3 dny = ddy_coarse(worldN);
        float  varN = dot(dnx, dnx) + dot(dny, dny);
        float  aaScale = asfloat(frameBuf.Load(frameBase + 1568u)) + 1.0f;
        rough2 = saturate(rough1 + sqrt(min(0.18f, (cbC132 * 0.15915494f) * varN * aaScale)));
    }

    // 17. 12+12-bit Octahedral normal packing into 3x8-bit UNORM.
    float  invL1 = rcp(abs(worldN.x) + abs(worldN.y) + abs(worldN.z));
    float2 oct   = worldN.xy * invL1;
    float  negZ  = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? negZ : -negZ;
    oct.y += (oct.y >= 0.0f) ? negZ : -negZ;
    uint ox    = (uint)mad(2047.5f, oct.x, 2047.5f);
    uint oy    = (uint)mad(2047.5f, oct.y, 2047.5f);
    uint opack = ox | (oy << 12u);

    // 18. Diffuse / F0 split + motion vector + outputs.
    float  maxBase = max(max(baseColor.r, baseColor.g), baseColor.b);
    float  f0T     = saturate((maxBase - f1728.x) * safe_rcp_inf(f1728.y - f1728.x));
    float  f0Scale = saturate(mad(cbC80.w, 0.04f, 0.04f));
    float  f0Bias  = f0T * f0Scale;
    float3 diff    = baseColor * saturate(1.0f - specS.x);
    float3 f0      = mad(-specS.x, baseColor - f0Bias, 1.0f - f0Bias);
    float3 f0Enc   = sqrt(1.0f - sqrt(f0));

    float  ditherOff = mad(ign19, 0.00784313772f, -0.00392156886f);
    float2 motionVec = (input.tc10.xy * rcp(input.tc10.w) - input.pos.xy) + c68.xy * 0.5f;

    PSOutput output;
    output.rt0 = float4(diff, hasEmiss ? 0.019607843831181526f : 0.0f);
    output.rt1 = float4(
        1.0f - rough2,
        (float)(opack & 255u) * 0.00392156886f,
        (float)((opack >> 8u) & 255u) * 0.00392156886f,
        (float)((opack >> 16u) & 255u) * 0.00392156886f
    );
    output.rt2 = float4(f0Enc, hasEmiss ? emissive : 0.5f);
    output.rt3 = float4(
        saturate(encCurv + ditherOff),
        saturate(wetness + ditherOff),
        (float)(obj20 & 255u) * 0.00392156886f,
        (float)((obj20 >> 8u) & 255u) * 0.00392156886f
    );
    output.rt4 = motionVec;
    return output;
}
