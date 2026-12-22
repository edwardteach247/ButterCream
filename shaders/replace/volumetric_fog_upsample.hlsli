// Shared volumetric fog bilateral upsample & composite compute shader:
// - 577248728544d74b.compute
// - e9f044cc2135ac16.compute
//
// Interface (matches translation 1:1):
// - [numthreads(64, 1, 1)], [WaveSize(32)]
// - b0, space0: UserData (8 dwords / 32 bytes): ud[1].x = tabA, ud[1].y = tabB
// - s0, space0: SamplerState (gather sampler)
// - s1, space0: SamplerState (linear clamp sampler)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
//
// Optimizations vs translated DXIL (2,959 lines -> ~380 clean lines):
// - Eliminates redundant LDS + GroupMemoryBarrierWithGroupSync + InterlockedAdd just to compute SV_GroupIndex.
// - Eliminates all 145 WaveReadLaneAt + 26 WaveGetLaneIndex + 100 fsub/bitcast derivative emulations (-> SampleLevel 0).
// - Hoists all texture handles out of branches and the 9-tap fallback loop (48 -> ~10 descriptor loads).
// - Eliminates 64-bit integer address arithmetic for the 9-tap offset table.
// - Unifies both maskBit == 0 and maskBit != 0 code paths into a single clean flow.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

static const float2 kFallbackOffsets[9] =
{
    float2(-1.0f,  1.0f),
    float2( 1.0f,  1.0f),
    float2( 1.0f, -1.0f),
    float2(-1.0f, -1.0f),
    float2(-1.0f,  0.0f),
    float2( 0.0f,  1.0f),
    float2( 1.0f,  0.0f),
    float2( 0.0f, -1.0f),
    float2( 0.0f,  0.0f)
};

uint table_word(uint table_base, uint byte_off)
{
    return t_tables.Load(((table_base + byte_off) >> 5u) << 2u);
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

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, RAW_MAX_OFFSET);
}

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    const uint tabA = ud[1].x;
    const uint tabB = ud[1].y;

    const uint2 pix = uint2((gid.x << 3u) + (gtid & 7u), (gid.y << 3u) + ((gtid >> 3u) & 7u));
    const uint  maskBitIdx = pix.y & 15u;
    const uint  maskBit    = 1u << maskBitIdx;

    // 1. Frame buffer (tabA + 288) for mask dimensions & frame index.
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw(tabA, 288u, frameBase);
    uint2 maskDim = frameBuf.Load2(frameBase + 900u);
    uint2 maskPix = min(uint2(pix.x, pix.y >> 4u), maskDim - 1u);

    Texture2D<uint4> maskTex = ResourceDescriptorHeap[min(table_word(tabA, 2272u) & 0xcfffffffu, NULL_SLOT)];
    uint maskWord = maskTex.Load(int3(maskPix, 0)).x;
    bool secondPath = ((maskWord & maskBit) != 0u);

    // 2. Full-res depth (tabB + 32) and camera params (tabB + 0, tabA + 3232).
    Texture2D<float4> depthTex = ResourceDescriptorHeap[min(table_word(tabB, 32u) & 0xcfffffffu, NULL_SLOT)];
    float rawDepth = depthTex.Load(int3(pix, 0)).x;

    uint cb3232Base;
    ByteAddressBuffer cb3232 = open_cbv(tabA, 3232u, cb3232Base);
    float2 depthProj = asfloat(cb3232.Load2(cb3232Base + 424u)); // +416.zw

    uint camBase;
    ByteAddressBuffer camBuf = open_raw(tabB, 0u, camBase);
    float2 invRes = asfloat(camBuf.Load2(camBase + 76u));
    float2 uv     = (float2(pix) + 0.5f) * invRes;

    float linDepth = depthProj.x / ((depthProj.y + 1.0f) - rawDepth);
    bool  isSky    = (rawDepth <= 0.0f);

    // Default identity fog (transmittance = 1, inscatter = 0) if secondPath depth check skips upsampling.
    float3 trans     = float3(1.0f, 1.0f, 1.0f);
    float3 inscatter = float3(0.0f, 0.0f, 0.0f);
    bool   doUpsample = true;

    if (secondPath)
    {
        float2 depthProj2 = asfloat(camBuf.Load2(camBase + 8u));
        Texture2D<float4> depthTex2 = ResourceDescriptorHeap[min(table_word(tabB, 160u) & 0xcfffffffu, NULL_SLOT)];
        float rawDepth2 = depthTex2.Load(int3(pix, 0)).x;
        float linDepth2 = depthProj2.x / ((depthProj2.y + 1.0f) - rawDepth2);
        if (!(linDepth2 <= linDepth))
        {
            doUpsample = false;
        }
    }

    if (doUpsample)
    {
        // 3. Blue-noise jitter radius + sky ray-sphere distance.
        uint frameIdx = frameBuf.Load(frameBase + 1520u);
        float2 lowStep  = asfloat(cb3232.Load2(cb3232Base + 432u));
        float2 radRange = asfloat(cb3232.Load2(cb3232Base + 1264u));
        float3 radCurve = asfloat(cb3232.Load3(cb3232Base + 1280u));

        Texture2D<float4> transTex    = ResourceDescriptorHeap[min(table_word(tabB, 96u) & 0xcfffffffu, NULL_SLOT)];
        Texture2D<float4> inscatTex   = ResourceDescriptorHeap[min(table_word(tabB, 64u) & 0xcfffffffu, NULL_SLOT)];
        Texture2D<float4> lowDepthTex = ResourceDescriptorHeap[min(table_word(tabB, 128u) & 0xcfffffffu, NULL_SLOT)];

        float4 gAlpha = transTex.GatherAlpha(s0, uv);
        float  maxG   = max(max(gAlpha.x, gAlpha.y), max(gAlpha.z, gAlpha.w));
        float  gScale = mad(-0.3333333433f, min(3.0f, maxG * 3.0f), 1.0f);

        float radT = saturate(mad(linDepth, radCurve.y, radCurve.z));
        float rad  = mad(mad(radCurve.x - radRange.y, radT, radRange.y - radRange.x), gScale, radRange.x);

        Texture2DArray<float4> bnTex = ResourceDescriptorHeap[min(table_word(tabA, 2400u) & 0xcfffffffu, NULL_SLOT)];
        uint2 bnPix = pix & 63u;
        float bn0 = bnTex.Load(int4(bnPix.x, bnPix.y, 0, 0)).x;
        float bn1 = bnTex.Load(int4(bnPix.y, bnPix.x, 0, 0)).x;
        float phase = (float)(frameIdx & 15u) * 0.6180340052f;
        float2 jit = float2(frac(bn0 + phase), frac(bn1 + phase)) * (rad * lowStep);

        float targetDepth = linDepth;
        if (isSky)
        {
            float skyR = asfloat(cb3232.Load(cb3232Base + 2332u));
            uint cbCamBase;
            ByteAddressBuffer cbCam = open_cbv(tabB, 224u, cbCamBase);
            float camZ = asfloat(cbCam.Load(cbCamBase + 200u));
            float h = (skyR + 1.0f + max(camZ, 0.0f)) - camZ;
            float c = h * h - skyR * skyR;

            float2 ndc = float2(mad(uv.x, 2.0f, -1.0f), mad(uv.y, -2.0f, 1.0f));
            float3 m0 = asfloat(camBuf.Load3(camBase + 16u));
            float3 m1 = asfloat(camBuf.Load3(camBase + 28u));
            float3 m2 = asfloat(camBuf.Load3(camBase + 40u));
            float3 ray = float3(
                mad(m0.x, ndc.x, mad(m0.y, ndc.y, m0.z)),
                mad(m1.x, ndc.x, mad(m1.y, ndc.y, m1.z)),
                mad(m2.x, ndc.x, mad(m2.y, ndc.y, m2.z))
            );
            float a = dot(ray, ray);
            float b = 2.0f * h * ray.z;
            float disc = b * b - 4.0f * a * c;
            if (a != 0.0f && disc >= 0.0f)
            {
                float sDisc = sqrt(disc);
                float inv2a = 1.0f / (2.0f * a);
                float t0 = (-b - sDisc) * inv2a;
                float t1 = (sDisc - b) * inv2a;
                targetDepth = (t0 < 0.0f && t1 < 0.0f) ? (2.0f * skyR) : min(2.0f * skyR, min(t0, t1));
            }
            else
            {
                targetDepth = 2.0f * skyR;
            }
        }

        // 4. Primary 2x2 jittered bilateral upsample (zero WaveReadLaneAt).
        float2 uv00 = float2(uv.x - 0.5f * jit.x, uv.y + 0.5f * jit.y);
        float2 uv10 = float2(uv.x + 0.5f * jit.x, uv.y + 0.5f * jit.y);
        float2 uv11 = float2(uv.x + 0.5f * jit.x, uv.y - 0.5f * jit.y);
        float2 uv01 = float2(uv.x - 0.5f * jit.x, uv.y - 0.5f * jit.y);

        float maxFogD = asfloat(camBuf.Load(camBase + 56u));
        float d00 = lowDepthTex.SampleLevel(s1, uv00, 0.0f).x;
        float d10 = lowDepthTex.SampleLevel(s1, uv10, 0.0f).x;
        float d11 = lowDepthTex.SampleLevel(s1, uv11, 0.0f).x;
        float d01 = lowDepthTex.SampleLevel(s1, uv01, 0.0f).x;

        bool farTarget = (targetDepth > maxFogD);
        float e00 = (farTarget && d00 > maxFogD) ? 0.0f : abs(d00 - targetDepth);
        float e10 = (farTarget && d10 > maxFogD) ? 0.0f : abs(d10 - targetDepth);
        float e11 = (farTarget && d11 > maxFogD) ? 0.0f : abs(d11 - targetDepth);
        float e01 = (farTarget && d01 > maxFogD) ? 0.0f : abs(d01 - targetDepth);

        bool ok00 = (e00 / max(1e-5f, d00)) < 0.25f;
        bool ok10 = (e10 / max(1e-5f, d10)) < 0.25f;
        bool ok11 = (e11 / max(1e-5f, d11)) < 0.25f;
        bool ok01 = (e01 / max(1e-5f, d01)) < 0.25f;

        float3 sumInsc = float3(0.0f, 0.0f, 0.0f);
        float3 sumTran = float3(0.0f, 0.0f, 0.0f);
        float  weight  = 0.0f;

        if (ok00 || ok10 || ok11 || ok01)
        {
            if (ok00) { sumInsc += inscatTex.SampleLevel(s1, uv00, 0.0f).rgb; sumTran += transTex.SampleLevel(s1, uv00, 0.0f).rgb; weight += 1.0f; }
            if (ok10) { sumInsc += inscatTex.SampleLevel(s1, uv10, 0.0f).rgb; sumTran += transTex.SampleLevel(s1, uv10, 0.0f).rgb; weight += 1.0f; }
            if (ok11) { sumInsc += inscatTex.SampleLevel(s1, uv11, 0.0f).rgb; sumTran += transTex.SampleLevel(s1, uv11, 0.0f).rgb; weight += 1.0f; }
            if (ok01) { sumInsc += inscatTex.SampleLevel(s1, uv01, 0.0f).rgb; sumTran += transTex.SampleLevel(s1, uv01, 0.0f).rgb; weight += 1.0f; }
            float invW = 1.0f / weight;
            inscatter = sumInsc * invW;
            trans     = sumTran * invW;
        }
        else
        {
            // 5. 9-tap bilateral fallback search (stops once 4 valid taps found).
            for (uint i = 0u; i < 9u; ++i)
            {
                float2 suv = uv + lowStep * kFallbackOffsets[i];
                float  sd  = lowDepthTex.SampleLevel(s1, suv, 0.0f).x;
                float  err = (farTarget && sd > maxFogD) ? 0.0f : abs(sd - targetDepth);
                if ((err / max(1e-5f, sd)) < 0.25f)
                {
                    sumInsc += inscatTex.SampleLevel(s1, suv, 0.0f).rgb;
                    sumTran += transTex.SampleLevel(s1, suv, 0.0f).rgb;
                    weight  += 1.0f;
                    if (weight == 4.0f)
                    {
                        break;
                    }
                }
            }

            if (weight > 0.0f)
            {
                float invW = 1.0f / weight;
                inscatter = sumInsc * invW;
                trans     = sumTran * invW;
            }
            else
            {
                // 6. 3D froxel volume fallback.
                uint fogExpBase;
                ByteAddressBuffer fogExpBuf = open_raw(tabA, 192u, fogExpBase);
                float fogScale = asfloat(fogExpBuf.Load(fogExpBase + 4u));

                uint froxBase;
                ByteAddressBuffer froxBuf = open_raw(tabA, 256u, froxBase);
                float  froxMaxZ = asfloat(froxBuf.Load(froxBase + 576u));
                float2 froxLog  = asfloat(froxBuf.Load2(froxBase + 592u));
                float  froxZ    = froxLog.x * log2(mad(saturate(targetDepth / froxMaxZ), froxLog.y, 1.0f));

                Texture3D<float4> froxInscTex = ResourceDescriptorHeap[min(table_word(tabA, 2496u) & 0xcfffffffu, NULL_SLOT)];
                Texture3D<float4> froxTranTex = ResourceDescriptorHeap[min(table_word(tabA, 1216u) & 0xcfffffffu, NULL_SLOT)];
                inscatter = froxInscTex.SampleLevel(s1, float3(uv, froxZ), 0.0f).rgb * fogScale;
                trans     = froxTranTex.SampleLevel(s1, float3(uv, froxZ), 0.0f).rgb;
            }
        }

        // 7. Fog intensity / exposure scale (tabA + 192).
        uint fogExpBase;
        ByteAddressBuffer fogExpBuf = open_raw(tabA, 192u, fogExpBase);
        float2 fogMul = asfloat(fogExpBuf.Load2(fogExpBase));
        inscatter *= (fogMul.x * fogMul.y);

        // 8. Interior fog attenuation (when non-sky and entity has interior flag).
        if (!isSky)
        {
            float4 intCfg = asfloat(cb3232.Load4(cb3232Base + 2944u));
            if (intCfg.x > 0.0f)
            {
                Texture2D<float4> gbuf3 = ResourceDescriptorHeap[min(table_word(tabA, 2208u) & 0xcfffffffu, NULL_SLOT)];
                float2 objEnc = gbuf3.Load(int3(pix, 0)).zw;
                uint objId = ((uint)(objEnc.y * 255.0f) << 8u) | (uint)(objEnc.x * 255.0f);
                if (objId != 65535u)
                {
                    uint entBase;
                    ByteAddressBuffer entBuf = open_raw(tabA, 512u, entBase);
                    uint roomId = entBuf.Load(raw_off(entBase, objId * 48u + 12u)) >> 16u;

                    uint roomBase;
                    ByteAddressBuffer roomBuf = open_raw(tabA, 32u, roomBase);
                    uint roomFlags = roomBuf.Load(raw_off(roomBase, roomId * 32u + 4u));
                    if ((roomFlags & 32772u) == 4u)
                    {
                        Texture2D<uint4> intMaskTex = ResourceDescriptorHeap[min(table_word(tabA, 736u) & 0xcfffffffu, NULL_SLOT)];
                        uint intMask = intMaskTex.Load(int3(maskPix, 0)).x;
                        bool intBit = (intMask & maskBit) != 0u;
                        if (intBit == secondPath)
                        {
                            float t = saturate((linDepth - intCfg.z) / max(1e-4f, intCfg.w - intCfg.z));
                            float k = mad(intCfg.y - 1.0f, t, 1.0f);
                            float atten = intCfg.x * k;
                            inscatter *= (1.0f - atten);
                            trans = lerp(trans, float3(1.0f, 1.0f, 1.0f), atten);
                        }
                    }
                }
            }
        }
    }

    // 9. Composite onto scene color RWTexture2D (tabB + 192).
    RWTexture2D<float4> outTex = ResourceDescriptorHeap[min(table_word(tabB, 192u) & 0xcfffffffu, NULL_SLOT)];
    float4 dst = outTex[pix];
    float  maxT = max(max(trans.r, trans.g), trans.b);
    float  inLuma = dot(inscatter, float3(0.212500006f, 0.715399981f, 0.0720999986f));
    outTex[pix] = float4(mad(dst.rgb, trans, inscatter), mad(dst.a, maxT, inLuma));
}
