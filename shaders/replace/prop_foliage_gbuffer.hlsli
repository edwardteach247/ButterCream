// Shared HLSL 6.6 implementation for PS_PropFoliageDeferredTo_GBuffer:
//   - 6539386abadf88c7.pixel.hlsl (FOLIAGE_JITTER_TABLE_B_OFF = 224u, FOLIAGE_CAM_CBV_TABLE_B_OFF = 384u)
//   - 64ea0f3428db6a24.pixel.hlsl (FOLIAGE_JITTER_TABLE_B_OFF = 192u, FOLIAGE_CAM_CBV_TABLE_B_OFF = 320u)
//
// Interface (matches translation 1:1):
// - b1, space0: UserData (16 dwords):
//     ud[2].x = slot 0 table (A), ud[2].y = slot 1 table (B), ud[2].z = slot 2 table (C),
//     ud[3].z = slot 4 Constants dword 1 (matByteOff).
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - No static samplers (uses SamplerDescriptorHeap[82, 75, 67]).
// - ISG1 matches paired Mesh Shaders (89a62261 / adc5c689) registers 0..9 identically.
// - OSG1: SV_Target0 (xyzw), SV_Target1 (xyzw), SV_Target2 (xy).
//
// Optimizations vs translated DXIL (1,762 IR insts, live_quad_kills=2, 31 quadReadLaneAt):
// - Native HLSL `discard` eliminates software live_quad_kills tracking and lets hardware kill
//   all-dead foliage quads immediately at Kill #1 before voxel occlusion & normal/spec samples.
// - `if (!IsHelperLane())` skips the voxel volume loop and 27-tap bitfield reads for helper/killed
//   lanes while keeping helper lanes alive for valid normal/spec Sample() and ddx/ddy derivatives.
// - Native `ddx_coarse`/`ddy_coarse` eliminates all 31 manual `quadReadLaneAt` swizzles.
// - Skips grazing-angle derivative/cross/normalize/pow completely when `grazingExp == 0`.
// - Hoists voxel volume descriptor handle + `maxDist` out of the volume loop and vectorizes the
//   84-byte volume struct from 20 scalar loads into 4x Load4 + Load3 + Load.
// - Walks the 27-tap voxel loop in (oz, oy, ox) unit-stride X order with 32-bit bitfield word
//   sharing (`cachedWordOff`/`cachedWord`), slice Z/YZ radius pruning, and hoisted falloff mode.
// - Eliminates all 67 v_mul_legacy_f32 5-inst sequences and 3 bogus WaveReadLaneFirst calls.

cbuffer UserData : register(b1, space0)
{
    uint4 ud[4];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

#include "view_heap_layout.hlsli"
static const uint TITLE_VIEW_LIMIT = TITLE_LIMIT;
static const uint NULL_VIEW_SLOT = NULL_SLOT;
static const uint SHIFT_MAX_SLOT   = 2097151u;
static const uint RAW_MAX_OFFSET   = 2147483584u;

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
}

ByteAddressBuffer open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw(uint table_base, uint byte_off, out uint base_off)
{
    uint w = table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? ((w << 4u) | ((w >> 26u) & 12u)) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

uint title_slot(uint idx)
{
    return resolve_virt_slot(idx & 0x07ffffffu);
}

float3 safe_normalize(float3 v)
{
    float l2 = dot(v, v);
    return (l2 > 0.0f) ? (v * rsqrt(l2)) : float3(0.0f, 0.0f, 0.0f);
}

float rdn_frac(float x)
{
    float r = frac(x);
    return (r >= 1.0f) ? asfloat(0x3f7fffffu) : r;
}

struct PSInput
{
    noperspective float4 svPos        : SV_Position;   // reg 0: xyzw
    linear float4        tc0          : TEXCOORD0;     // reg 1: xyzw
    linear float3        tc1          : TEXCOORD1;     // reg 2: xyz
    linear float         color3       : COLOR3;        // reg 2: w
    linear float3        tc11         : TEXCOORD11;    // reg 3: xyz
    linear float3        tc2          : TEXCOORD2;     // reg 4: xyz
    linear float3        tc3          : TEXCOORD3;     // reg 5: xyz
    linear float3        tc4          : TEXCOORD4;     // reg 6: xyz
    nointerpolation uint tc5          : TEXCOORD5;     // reg 7: x
    nointerpolation uint isFrontFace  : SV_IsFrontFace;// reg 7: y
    linear float4        color1       : COLOR1;        // reg 8: xyzw
    linear float4        tc6          : TEXCOORD6;     // reg 9: xyzw
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput inp)
{
    const uint tabA       = ud[2].x;
    const uint tabB       = ud[2].y;
    const uint tabC       = ud[2].z;
    const uint matByteOff = ud[3].z;

    const float2 uv = inp.tc0.xy;
    const float faceSign = (inp.isFrontFace != 0u) ? 1.0f : -1.0f;

    // Bindless texture indices from buffer at table A + 0xac0 (2752), also used as voxel bitfield buffer.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw(tabA, 2752u, matBase);
    uint3 texIndices = matBuf.Load3(raw_off(matBase, matByteOff));
    const uint albedoSlot = title_slot(texIndices.x);
    const uint specSlot   = title_slot(texIndices.y);
    const uint normSlot   = title_slot(texIndices.z);

    // Sample albedo texture (SamplerDescriptorHeap[82]) before Kill #1.
    Texture2D<float4> albedoTex = ResourceDescriptorHeap[albedoSlot];
    SamplerState sampAlbedo = SamplerDescriptorHeap[82];
    float4 albedo = albedoTex.Sample(sampAlbedo, uv);

    // Open material CBV (table C + 0x000) and batch-load fadeEnable/baseCutoff/grazingExp/maxCutoff (0x98..0xa4).
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv(tabC, 0u, cbCBase);
    uint4 cbC98 = cbC.Load4(min(cbCBase + 152u, RAW_MAX_OFFSET));
    const uint  fadeEnable = cbC98.x;
    const float baseCutoff = asfloat(cbC98.y);
    const float grazingExp = asfloat(cbC98.z);
    const float maxCutoff  = asfloat(cbC98.w);

    [branch]
    if (grazingExp != 0.0f)
    {
        float3 dpdx = ddx_coarse(inp.tc11);
        float3 dpdy = ddy_coarse(inp.tc11);
        float3 faceN = safe_normalize(cross(dpdx, dpdy));
        float3 viewN = safe_normalize(inp.tc11);
        float ndotv = abs(dot(viewN, faceN));
        float thresh = min(maxCutoff, baseCutoff + (1.0f - exp2(grazingExp * log2(ndotv))));
        if (thresh > saturate(albedo.a))
        {
            discard;
        }
    }
    else
    {
        [branch]
        if (baseCutoff != 0.0f)
        {
            float thresh = min(maxCutoff, baseCutoff);
            if (thresh > saturate(albedo.a))
            {
                discard;
            }
        }
    }

    // Object metadata lookup: table B + 0x60 -> table A + 0xb20 -> table A + 0x320.
    uint propBase;
    ByteAddressBuffer propBuf = open_raw(tabB, 96u, propBase);
    uint propIdx = propBuf.Load(raw_off(propBase, 20u));

    uint objTblBase;
    ByteAddressBuffer objTblBuf = open_raw(tabA, 2848u, objTblBase);
    uint objPacked = objTblBuf.Load(raw_off(objTblBase, propIdx * 48u + 36u));
    const uint objOff = (objPacked & 0xffffu) * 76u;

    uint voxCfgBase;
    ByteAddressBuffer voxCfgBuf = open_raw(tabA, 288u, voxCfgBase);
    uint voxGlobalFlags = voxCfgBuf.Load(raw_off(voxCfgBase, 40u));

    uint objVoxBase;
    ByteAddressBuffer objVoxBuf = open_raw(tabA, 800u, objVoxBase);
    uint objFlags = objVoxBuf.Load(raw_off(objVoxBase, objOff + 72u));

    // Distance fade & Interleaved Gradient Noise dither test (Kill #2) hoisted before
    // normal/spec sampling and used to bound/skip voxel occlusion whenever the dither
    // outcome is already decided for all voxOcc in [0, 1].
    uint frmBase;
    ByteAddressBuffer frmBuf = open_raw(tabA, 1760u, frmBase); // 0x6e0
    uint3 fadeAndFrame = frmBuf.Load3(raw_off(frmBase, 1512u)); // 0x5e8, 0x5ec, 0x5f0
    const uint frameIdx = fadeAndFrame.z;

    int uvInt = int(10.0f * uv.y);
    float maxOpacity = inp.color3;
    float mvFadeScale = 1.0f;
    const bool doDistFade = ((objFlags & 2u) == 0u) && (fadeEnable != 0u);
    [branch]
    if (doDistFade)
    {
        float2 fadeRange = asfloat(fadeAndFrame.xy);
        float fadeT = saturate(fadeRange.y * (inp.svPos.w - fadeRange.x));
        float fadeT3 = (fadeT * fadeT) * fadeT;
        maxOpacity *= fadeT;
        mvFadeScale = fadeT3;
        uvInt = int(fadeT3 * float(uvInt));
    }

    uint seed = (((uint(uvInt) << 4u) | 9u) + frameIdx) & 63u;
    float2 ignPos = mad(asfloat(0x40b2d2d8u), float(seed), inp.svPos.xy);
    float ign = rdn_frac(mad(asfloat(0x3d897143u), ignPos.x, asfloat(0x3bbf4590u) * ignPos.y));
    ign = rdn_frac(asfloat(0x4253ee82u) * ign);

    uint ditherCfgBase;
    ByteAddressBuffer ditherCfgBuf = open_raw(tabA, 1600u, ditherCfgBase); // 0x640
    float4 ditherCfg = asfloat(ditherCfgBuf.Load4(raw_off(ditherCfgBase, 608u))); // 0x260..0x26c
    const float ditherFadeW = ditherCfg.x;
    const float alphaMul    = ditherCfg.w;

    uint ditherInvBase;
    ByteAddressBuffer ditherInvBuf = open_raw(tabB, 32u, ditherInvBase); // 0x20
    const uint ditherInv = ditherInvBuf.Load(raw_off(ditherInvBase, 32u));

    float3 c84 = asfloat(cbC.Load3(min(cbCBase + 132u, RAW_MAX_OFFSET))); // 0x84: normalScale, grazingRoughScale, alphaScale
    const float alphaVal = saturate((c84.z * albedo.a) * alphaMul);

    const float invOp1 = 1.0f - maxOpacity;
    const float f1 = (ditherInv != 0u) ? (ditherFadeW * invOp1) : mad(-ditherFadeW, invOp1, 1.0f);
    const bool voxEnabled = ((voxGlobalFlags & 1u) == 1u) && ((objFlags & 16u) == 0u);

    [branch]
    if (!voxEnabled)
    {
        if (ign > alphaVal * f1)
        {
            discard;
        }
    }
    else
    {
        const float f0 = (ditherInv != 0u) ? ditherFadeW : mad(-ditherFadeW, 1.0f, 1.0f);
        const float fadeMin = min(f0, f1);
        const float fadeMax = max(f0, f1);

        if (ign > alphaVal * fadeMax)
        {
            discard;
        }

        // Only evaluate voxel occlusion when voxOcc in [0, 1] can actually flip Kill #2.
        if (f0 != f1 && ign >= alphaVal * fadeMin)
        {
            float voxOcc = 1.0f;
            if (!IsHelperLane())
            {
                uint volCount = min(objVoxBuf.Load(raw_off(objVoxBase, objOff)), 128u);
                [branch]
                if (volCount > 0u)
                {
                    uint camBase;
                    ByteAddressBuffer camCb = open_cbv(tabB, FOLIAGE_CAM_CBV_TABLE_B_OFF, camBase);
                    float3 camOrigin = asfloat(camCb.Load3(min(camBase + 192u, RAW_MAX_OFFSET)));
                    float3 relPos = inp.tc4 - camOrigin;

                    uint voxDescBase;
                    ByteAddressBuffer voxDescBuf = open_raw(tabA, 2272u, voxDescBase);
                    float maxDist = max(asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 32u))), 0.0f);

                    bool foundVol = false;
                    uint foundBfOff = 0xffffffffu;
                    uint3 foundDims = uint3(0u, 0u, 0u);
                    float3 foundGridPos = float3(0.0f, 0.0f, 0.0f);
                    float foundSdf = 1.0f;

                    for (uint vi = 0u; vi < volCount; ++vi)
                    {
                        uint volIdx = objVoxBuf.Load(raw_off(objVoxBase, objOff + 4u + (vi << 2u)));
                        uint volOff = volIdx * 84u;

                        uint bfByteOff = voxDescBuf.Load(raw_off(voxDescBase, volOff));
                        if (bfByteOff == 0xffffffffu)
                        {
                            continue;
                        }
                        float4 r0 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 4u)));
                        float4 r1 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 20u)));
                        float4 r2 = asfloat(voxDescBuf.Load4(raw_off(voxDescBase, volOff + 36u)));
                        uint4 dMin = voxDescBuf.Load4(raw_off(voxDescBase, volOff + 52u));
                        float3 bMax = asfloat(voxDescBuf.Load3(raw_off(voxDescBase, volOff + 68u)));

                        uint dimsPacked = dMin.x;
                        float3 bMin = asfloat(dMin.yzw);
                        float3 d = relPos - float3(r0.w, r1.w, r2.w);
                        float3 local = d.x * r0.xyz + d.y * r1.xyz + d.z * r2.xyz;

                        // Exact AABB outer reject before division/sqrt: if outside by > maxDist on any axis, SDF > maxDist.
                        if (any(local < (bMin - maxDist)) || any(local > (bMax + maxDist)))
                        {
                            continue;
                        }

                        uint3 dims = uint3(dimsPacked & 1023u, (dimsPacked >> 10u) & 1023u, (dimsPacked >> 20u) & 1023u);
                        float3 fDims = float3(dims);
                        float3 extent = bMax - bMin;
                        float3 invVoxelSize = fDims * rcp(extent);
                        float3 gridPos = (local - bMin) * invVoxelSize;

                        float sdf;
                        if (all(gridPos >= 0.0f) && all(gridPos < fDims))
                        {
                            float3 voxelSize = extent * rcp(fDims);
                            float3 edgeDist = min(fDims - gridPos, gridPos) * voxelSize;
                            sdf = -min(edgeDist.x, min(edgeDist.y, edgeDist.z));
                        }
                        else
                        {
                            float3 clamped = clamp(local, bMin, bMax);
                            sdf = length(local - clamped);
                        }

                        if (sdf <= maxDist)
                        {
                            foundVol = true;
                            foundBfOff = bfByteOff;
                            foundDims = dims;
                            foundGridPos = gridPos;
                            foundSdf = sdf;
                            break;
                        }
                    }

                    [branch]
                    if (foundVol && foundSdf <= 0.0f)
                    {
                        float falloffExp = asfloat(voxCfgBuf.Load(raw_off(voxCfgBase, 12u)));
                        int3 baseCell = int3(floor(foundGridPos));
                        float3 fracOff = 0.5f - foundGridPos;
                        const float NEG_TWO_THIRDS = asfloat(0xbf2aaaabu);

                        float occSum = 0.0f;
                        float wSum = 0.0f;

                        // Walk (oz, oy, ox) along unit-stride X so adjacent taps in the same
                        // 32-bit bitfield word share one Load, and hoist falloff mode outside.
                        #define FOLIAGE_VOXEL_PASS(PRUNE_RAD, CALC_W)                                              \
                            for (int oz = -1; oz <= 1; ++oz)                                                       \
                            {                                                                                      \
                                int cz = baseCell.z + oz;                                                          \
                                float dz = fracOff.z + float(cz);                                                  \
                                float dz2 = dz * dz;                                                               \
                                if ((PRUNE_RAD) && dz2 >= 2.25f) continue;                                         \
                                bool inZ = (uint(cz) < foundDims.z);                                               \
                                uint zRow = inZ ? (uint(cz) * foundDims.y) : 0u;                                   \
                                for (int oy = -1; oy <= 1; ++oy)                                                   \
                                {                                                                                  \
                                    int cy = baseCell.y + oy;                                                      \
                                    float dy = fracOff.y + float(cy);                                              \
                                    float dyz2 = mad(dy, dy, dz2);                                                 \
                                    if ((PRUNE_RAD) && dyz2 >= 2.25f) continue;                                    \
                                    bool inYZ = inZ && (uint(cy) < foundDims.y);                                   \
                                    uint yzRow = inYZ ? (zRow + uint(cy)) * foundDims.x : 0u;                      \
                                    uint cachedWordOff = 0xffffffffu;                                              \
                                    uint cachedWord = 0u;                                                          \
                                    for (int ox = -1; ox <= 1; ++ox)                                               \
                                    {                                                                              \
                                        int cx = baseCell.x + ox;                                                  \
                                        float dx = fracOff.x + float(cx);                                          \
                                        float d2 = mad(dx, dx, dyz2);                                              \
                                        if ((PRUNE_RAD) && d2 >= 2.25f) continue;                                  \
                                        float w = (CALC_W);                                                        \
                                        if (inYZ && (uint(cx) < foundDims.x))                                      \
                                        {                                                                          \
                                            uint bitIdx = yzRow + uint(cx);                                        \
                                            uint wordOff = (bitIdx >> 5u) << 2u;                                   \
                                            if (wordOff != cachedWordOff)                                          \
                                            {                                                                      \
                                                cachedWord = matBuf.Load(raw_off(matBase, foundBfOff + wordOff));  \
                                                cachedWordOff = wordOff;                                           \
                                            }                                                                      \
                                            if ((cachedWord & (1u << (bitIdx & 31u))) != 0u)                       \
                                            {                                                                      \
                                                occSum += w;                                                       \
                                            }                                                                      \
                                        }                                                                          \
                                        wSum += w;                                                                 \
                                    }                                                                              \
                                }                                                                                  \
                            }

                        [branch]
                        if (falloffExp > 0.0f)
                        {
                            [branch]
                            if (falloffExp == 1.0f)
                            {
                                FOLIAGE_VOXEL_PASS(true, saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS))
                            }
                            else if (falloffExp == 2.0f)
                            {
                                FOLIAGE_VOXEL_PASS(true, saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS) * saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS))
                            }
                            else
                            {
                                FOLIAGE_VOXEL_PASS(true, exp2(falloffExp * log2(saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS))))
                            }
                        }
                        else
                        {
                            [branch]
                            if (falloffExp == 0.0f)
                            {
                                FOLIAGE_VOXEL_PASS(false, 1.0f)
                            }
                            else
                            {
                                FOLIAGE_VOXEL_PASS(false, exp2(falloffExp * log2(saturate((sqrt(d2) - 1.5f) * NEG_TWO_THIRDS))))
                            }
                        }

                        #undef FOLIAGE_VOXEL_PASS

                        voxOcc = mad(-occSum, rcp(wSum), 1.0f);
                    }
                }
            }

            float opacity = voxOcc * maxOpacity;
            float invOp = 1.0f - opacity;
            float fadeFactor = (ditherInv != 0u) ? (ditherFadeW * invOp) : mad(-ditherFadeW, invOp, 1.0f);
            if (ign > alphaVal * fadeFactor)
            {
                discard;
            }
        }
    }

    // Sample normal & spec/rough/tint maps only for quads surviving both Kill #1 and Kill #2
    // (implicit derivatives remain valid for partial 2x2 quads via helper-lane demotion).
    Texture2D<float4> normTex = ResourceDescriptorHeap[normSlot];
    Texture2D<float4> specTex = ResourceDescriptorHeap[specSlot];
    SamplerState sampNorm = SamplerDescriptorHeap[75];
    SamplerState sampSpec = SamplerDescriptorHeap[67];

    float2 normRG = normTex.Sample(sampNorm, uv).xy;
    float4 specSample = specTex.Sample(sampSpec, uv);

    // Material constants from cbC.
    float2 c20 = asfloat(cbC.Load2(min(cbCBase + 32u, RAW_MAX_OFFSET)));  // 0x20: tintStrength, lumaScale

    // Tangent-space normal -> world-space normal.
    float2 nTS_xy = mad(normRG, 2.0f, -1.0f);
    float nTS_z = sqrt(max(asfloat(0x38d1b717u), mad(-nTS_xy.x, nTS_xy.x, mad(-nTS_xy.y, nTS_xy.y, 1.0f))));
    if (c84.x != 1.0f)
    {
        nTS_xy *= c84.x;
    }

    float3 vtxN = inp.tc1 * faceSign;
    float3 N_ws = safe_normalize(inp.tc2 * nTS_xy.x + inp.tc3 * nTS_xy.y + vtxN * nTS_z);

    // Specular anti-aliasing from coarse normal derivatives + grazing roughness boost.
    float3 dNdx = ddx_coarse(N_ws);
    float3 dNdy = ddy_coarse(N_ws);
    float normVar = dot(dNdy, dNdy) + dot(dNdx, dNdx);

    float roughMipBias = asfloat(frmBuf.Load(raw_off(frmBase, 1568u))); // 0x620

    const float INV_TWO_PI = asfloat(0x3e22f983u);
    float specAA = sqrt(min(asfloat(0x3e3851ecu), (INV_TWO_PI * normVar) * (roughMipBias + 1.0f)));

    float3 viewDir = safe_normalize(inp.tc4);
    float fres1 = saturate(1.0f + dot(N_ws, viewDir));
    float fres2 = fres1 * fres1;
    float fres4 = fres2 * fres2;
    float fres10 = (fres4 * fres4) * fres2;
    float baseRough = mad(fres10, mad(c84.y + 1.0f, specSample.g, -specSample.g), specSample.g);
    float roughness = saturate(baseRough + specAA);

    // Albedo vertex tinting.
    float luma = mad(asfloat(0x3d93a92au), albedo.b, mad(asfloat(0x3e59999au), albedo.r, asfloat(0x3f372474u) * albedo.g));
    float tintLuma = c20.y * luma;
    float tintMask = c20.x * (specSample.a * inp.color1.w);
    float3 tintedAlbedo = mad(mad(tintLuma, inp.color1.rgb, -albedo.rgb), tintMask, albedo.rgb);

    // Motion vectors (scaled by distance-fade cube when active).
    uint jitterBase;
    ByteAddressBuffer jitterBuf = open_raw(tabB, FOLIAGE_JITTER_TABLE_B_OFF, jitterBase);
    float2 jitterDelta = asfloat(jitterBuf.Load2(raw_off(jitterBase, 68u))); // 0x44, 0x48

    float invPrevW = rcp(inp.tc6.w);
    float2 mv = mad(jitterDelta, 0.5f, mad(inp.tc6.xy, invPrevW, -inp.svPos.xy));
    if (doDistFade)
    {
        mv *= mvFadeScale;
    }

    // Octahedral normal encoding.
    float invL1 = rcp(abs(N_ws.y) + abs(N_ws.x) + abs(N_ws.z));
    float nx = N_ws.x * invL1;
    float ny = N_ws.y * invL1;
    float negNz = saturate(N_ws.z * (-invL1));
    float encX = mad(mad(N_ws.x, invL1, (nx >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);
    float encY = mad(mad(N_ws.y, invL1, (ny >= 0.0f) ? negNz : -negNz), 0.5f, 0.5f);

    float invSpecR = 1.0f - specSample.r;

    PSOutput outp;
    outp.rt0 = float4(tintedAlbedo, 1.0f - roughness);
    outp.rt1 = float4(encX, encY, invSpecR, invSpecR);
    outp.rt2 = mv;
    return outp;
}
