// Temporal Anti-Aliasing (TAA) resolve + auxiliary mask temporal filter compute shader:
// - df11dcd012cd7382.compute
//
// Interface (matches translation 1:1):
// - [numthreads(64, 1, 1)], [WaveSize(32)]
// - b0, space0: UserData (8 dwords / 32 bytes): ud[1].x = tabA, ud[1].y = tabB
// - s0, space0: SamplerState (linear clamp)
// - s1, space0: SamplerState (point/linear clamp for aux masks)
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
//
// Optimizations vs translated DXIL (2,607 lines):
// - Hoists all 3 descriptor lookups and uniform exposure load out of the 10x10 LDS preload loop.
// - Replaces 64-bit signed integer div-by-10 with 32-bit unsigned div/mod.
// - Replaces 40-op manual atan2 + 15-op sin range reduction with clean HLSL atan2/sin.
// - Eliminates dead @lds[600..663] zero-store (reduces LDS from 3072 B to 2400 B).
// - Replaces 6 redundant 6-op int clamps and 10 redundant 14-op NaN-guarded float clamps with clamp().
// - Eliminates redundant second load of t_stencil (tabB + 32) at the same pixel coordinate.
// - Combines exposure (+0) and invExposure (+4) into one Load2 from raw_exp (tabA + 128).
// - Uses SV_GroupIndex directly and WaveActiveAnyTrue() instead of WaveActiveBallot+Countbits.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint  SHIFT_MAX_SLOT = 2097151u;
static const float DEG_TO_HALF_RAD = 0.00872664626f; // pi / 360
static const float RAD_TO_DEG      = 57.2957764f;

groupshared float  s_depth[100];
groupshared float4 s_ycocg[100];
groupshared float  s_luma[100];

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

float3 rgb_to_ycocg(float3 c)
{
    float y  = 0.25f * (c.r + c.b) + 0.5f * c.g;
    float co = 0.5f * (c.r - c.b);
    float cg = 0.5f * c.g - 0.25f * (c.r + c.b);
    return float3(y, co, cg);
}

float3 ycocg_to_rgb(float3 ycc)
{
    float r = ycc.x + ycc.y - ycc.z;
    float g = ycc.x + ycc.z;
    float b = ycc.x - ycc.y - ycc.z;
    return float3(r, g, b);
}

float perceptual_luma_hk(float3 c)
{
    float X = 0.4124564f * c.r + 0.3575761f * c.g + 0.1804375f * c.b;
    float Y = 0.2126729f * c.r + 0.7151522f * c.g + 0.0721750f * c.b;
    float Z = 0.0193339f * c.r + 0.1191920f * c.g + 0.9503041f * c.b;

    float Xn = X * 1.05218852f;
    float Zn = Z * 0.91844237f;

    float fx = (Xn > 0.008856f) ? pow(abs(Xn), 1.0f / 3.0f) : (8.1933918f * X + 0.137931034f);
    float fy = (Y  > 0.008856f) ? pow(abs(Y),  1.0f / 3.0f) : (7.78700018f * Y + 0.137931034f);
    float fz = (Zn > 0.008856f) ? pow(abs(Zn), 1.0f / 3.0f) : (7.15191078f * Z + 0.137931034f);

    float a = 500.0f * (fx - fy);
    float b = 200.0f * (fy - fz);
    float C = sqrt(a * a + b * b);

    float hRad = atan2(b, a);
    float hDeg = (hRad >= 0.0f) ? (hRad * RAD_TO_DEG) : (hRad * RAD_TO_DEG + 360.0f);
    float hk   = abs(sin((hDeg - 90.0f) * DEG_TO_HALF_RAD));

    float L = 116.0f * fy - 16.0f;
    float L_hk = L + max(0.0f, 2.9f - 2.9f * fy) * C * (0.116f * hk + 0.085f);
    return L_hk * 0.01f;
}

float4 sample_catmull_rom_5tap(Texture2D<float4> tex, float2 uv, float2 res, float2 invRes)
{
    float2 tc = uv * res - 0.5f;
    float2 f0 = floor(tc);
    float2 center = f0 + 0.5f;
    float2 f = uv * res - center;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5f * (f3 + f);
    float2 w1 = 1.5f * f3 - 2.5f * f2 + 1.0f;
    float2 w3 = 0.5f * (f3 - f2);
    float2 w2 = 1.0f - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 tc0  = (f0 - 0.5f) * invRes;
    float2 tc12 = (center + w2 / w12) * invRes;
    float2 tc3  = (f0 + 2.5f) * invRes;

    float4 sTop    = tex.SampleLevel(s0, float2(tc12.x, tc0.y),  0.0f);
    float4 sLeft   = tex.SampleLevel(s0, float2(tc0.x,  tc12.y), 0.0f);
    float4 sCenter = tex.SampleLevel(s0, float2(tc12.x, tc12.y), 0.0f);
    float4 sRight  = tex.SampleLevel(s0, float2(tc3.x,  tc12.y), 0.0f);
    float4 sBot    = tex.SampleLevel(s0, float2(tc12.x, tc3.y),  0.0f);

    float wTop    = w12.x * w0.y;
    float wLeft   = w0.x  * w12.y;
    float wCenter = w12.x * w12.y;
    float wRight  = w3.x  * w12.y;
    float wBot    = w12.x * w3.y;

    float wSum = wTop + wLeft + wCenter + wRight + wBot;
    float4 sum = sTop * wTop + sLeft * wLeft + sCenter * wCenter + sRight * wRight + sBot * wBot;
    return max(sum * rcp(wSum), 0.0f);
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

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex)
{
    const uint tabA = ud[1].x;
    const uint tabB = ud[1].y;

    const uint lx = gtid & 7u;
    const uint ly = (gtid >> 3u) & 7u;
    const uint2 pix = uint2((gid.x << 3u) + lx, (gid.y << 3u) + ly);

    // Load exposure adaptation & TAA constants.
    Texture2D<float4> t_adapt = ResourceDescriptorHeap[tex_slot(tabB, 288u)];
    float adaptVal = t_adapt.Load(int3(0, 0, 0)).x;

    uint taaOff, expOff;
    ByteAddressBuffer cb_taa  = open_cbv(tabB, 704u, taaOff);
    ByteAddressBuffer raw_exp = open_raw(tabA, 128u, expOff);

    float3 p176 = asfloat(cb_taa.Load3(taaOff + 176u));
    float  tonemapScale = p176.y * adaptVal + p176.z;
    float2 expPair = asfloat(raw_exp.Load2(expOff + 0u));
    float  exposure    = expPair.x;
    float  invExposure = expPair.y;

    // 1. Preload 10x10 neighborhood into LDS (hoisted descriptors & exposure!).
    Texture2D<float4> t_color = ResourceDescriptorHeap[tex_slot(tabB, 224u)];
    Texture2D<float4> t_depth = ResourceDescriptorHeap[tex_slot(tabB, 128u)];

    int2 groupBase = int2((int)(gid.x << 3u) - 1, (int)(gid.y << 3u) - 1);
    for (uint i = gtid; i < 100u; i += 64u)
    {
        uint ty = i / 10u;
        uint tx = i - ty * 10u;
        int2 sp = groupBase + int2((int)tx, (int)ty);

        float4 rawCol = t_color.Load(int3(sp, 0));
        float  rawDep = t_depth.Load(int3(sp, 0)).x;

        float4 c = max(rawCol * exposure, 0.0f);
        float  lumaHK = perceptual_luma_hk(c.rgb * tonemapScale);

        float3 ycc = rgb_to_ycocg(c.rgb);
        float  invW = rcp(ycc.x * tonemapScale + 1.0f);

        uint ldsIdx = tx * 10u + ty;
        s_ycocg[ldsIdx] = float4(ycc * invW, c.a);
        s_luma[ldsIdx]  = lumaHK;
        s_depth[ldsIdx] = rawDep;
    }

    GroupMemoryBarrierWithGroupSync();

    // 2. Read per-frame TAA CBV parameters.
    float4 p0   = asfloat(cb_taa.Load4(taaOff + 0u));    // srcRes.xy, srcInvRes.xy
    float4 p32  = asfloat(cb_taa.Load4(taaOff + 32u));   // histRes.xy, outInvRes.xy
    float4 p48  = asfloat(cb_taa.Load4(taaOff + 48u));   // camDelta.xyz, camRotW
    uint4  p96  = cb_taa.Load4(taaOff + 96u);            // flags0, ?, rgb9e5Flag, w0
    float2 p160 = asfloat(cb_taa.Load2(taaOff + 160u));  // velThresh, flickerEnable(uint)
    uint   flickerEnable = asuint(p160.y);

    float2 invHistRes = rcp(p32.xy);
    float2 uv         = (float2(pix) + 0.5f) * p32.zw;
    float2 srcCoordF  = uv * p0.xy;
    int2   srcCoord   = int2(floor(srcCoordF));
    int2   srcMax     = int2(p0.xy - 1.0f);

    int cx_m1 = clamp(srcCoord.x - 1, 0, srcMax.x);
    int cx_0  = clamp(srcCoord.x,     0, srcMax.x);
    int cx_p1 = clamp(srcCoord.x + 1, 0, srcMax.x);
    int cy_m1 = clamp(srcCoord.y - 1, 0, srcMax.y);
    int cy_0  = clamp(srcCoord.y,     0, srcMax.y);
    int cy_p1 = clamp(srcCoord.y + 1, 0, srcMax.y);

    // 3. Gather 3x3 neighborhood from LDS.
    uint c0 = lx * 10u + ly;
    uint c1 = (lx + 1u) * 10u + ly;
    uint c2 = (lx + 2u) * 10u + ly;

    float4 n0 = s_ycocg[c0];      float d0 = s_depth[c0];
    float4 n1 = s_ycocg[c0 + 1u]; float d1 = s_depth[c0 + 1u];
    float4 n2 = s_ycocg[c0 + 2u]; float d2 = s_depth[c0 + 2u];
    float4 n3 = s_ycocg[c1];      float d3 = s_depth[c1];
    float4 n4 = s_ycocg[c1 + 1u]; float d4 = s_depth[c1 + 1u];
    float4 n5 = s_ycocg[c1 + 2u]; float d5 = s_depth[c1 + 2u];
    float4 n6 = s_ycocg[c2];      float d6 = s_depth[c2];
    float4 n7 = s_ycocg[c2 + 1u]; float d7 = s_depth[c2 + 1u];
    float4 n8 = s_ycocg[c2 + 2u]; float d8 = s_depth[c2 + 2u];

    // Closest (max in reverse-Z) depth in 3x3 for velocity dilation.
    float maxD = -3.40282347e+38f;
    int2  bestCoord = int2(0, 0);
    if (d0 > maxD) { maxD = d0; bestCoord = int2(cx_m1, cy_m1); }
    if (d1 > maxD) { maxD = d1; bestCoord = int2(cx_m1, cy_0);  }
    if (d2 > maxD) { maxD = d2; bestCoord = int2(cx_m1, cy_p1); }
    if (d3 > maxD) { maxD = d3; bestCoord = int2(cx_0,  cy_m1); }
    if (d4 > maxD) { maxD = d4; bestCoord = int2(cx_0,  cy_0);  }
    if (d5 > maxD) { maxD = d5; bestCoord = int2(cx_0,  cy_p1); }
    if (d6 > maxD) { maxD = d6; bestCoord = int2(cx_p1, cy_m1); }
    if (d7 > maxD) { maxD = d7; bestCoord = int2(cx_p1, cy_0);  }
    if (d8 > maxD) { maxD = d8; bestCoord = int2(cx_p1, cy_p1); }

    Texture2D<float4> t_react = ResourceDescriptorHeap[tex_slot(tabB, 160u)];
    float4 react = t_react.SampleLevel(s0, uv, 0.0f);

    uint4  p80  = cb_taa.Load4(taaOff + 80u);
    float4 p112 = asfloat(cb_taa.Load4(taaOff + 112u));
    float4 p128 = asfloat(cb_taa.Load4(taaOff + 128u));
    float  w0   = asfloat(p96.w);

    Texture2D<float4> t_vel = ResourceDescriptorHeap[tex_slot(tabB, 320u)];
    float2 velDil = t_vel.Load(int3(bestCoord, 0)).xy;
    if (abs(velDil.x) <= 0.01f && abs(velDil.y) <= 0.01f) velDil = float2(0.0f, 0.0f);

    float2 velCtr = t_vel.Load(int3(srcCoord, 0)).xy;
    if (abs(velCtr.x) <= 0.01f && abs(velCtr.y) <= 0.01f) velCtr = float2(0.0f, 0.0f);

    bool isReactive = react.w > 0.0f;
    float velDilLen = length(velDil * p0.zw);
    bool useCenterVel = isReactive || (velDilLen > abs(p160.x));

    int2   selCoord = useCenterVel ? srcCoord : bestCoord;
    float  selDepth = useCenterVel ? d4 : maxD;
    float2 selVel   = useCenterVel ? velCtr : velDil;

    // 3x3 mean, stddev, min, max, and weighted average in YCoCg.
    float3 m1 = (n0.xyz + n1.xyz + n2.xyz + n3.xyz + n4.xyz + n5.xyz + n6.xyz + n7.xyz + n8.xyz) * (1.0f / 9.0f);
    float3 m2 = (n0.xyz*n0.xyz + n1.xyz*n1.xyz + n2.xyz*n2.xyz + n3.xyz*n3.xyz + n4.xyz*n4.xyz
               + n5.xyz*n5.xyz + n6.xyz*n6.xyz + n7.xyz*n7.xyz + n8.xyz*n8.xyz) * (1.0f / 9.0f);
    float3 sigma = sqrt(abs(m2 - m1 * m1));

    float3 boxMin = min(min(min(n0.xyz, n1.xyz), min(n2.xyz, n3.xyz)),
                        min(min(n4.xyz, n5.xyz), min(min(n6.xyz, n7.xyz), n8.xyz)));
    float3 boxMax = max(max(max(n0.xyz, n1.xyz), max(n2.xyz, n3.xyz)),
                        max(max(n4.xyz, n5.xyz), max(max(n6.xyz, n7.xyz), n8.xyz)));

    float wSum = max(1.0f, w0 + p112.x + p112.y + p112.z + p112.w + p128.x + p128.y + p128.z + p128.w);
    float invWSum = rcp(wSum);
    float4 filt = (n0 * w0 + n1 * p112.x + n2 * p112.y + n3 * p112.z + n4 * p112.w
                 + n5 * p128.x + n6 * p128.y + n7 * p128.z + n8 * p128.w) * invWSum;
    float3 filtYcc = clamp(filt.xyz, boxMin, boxMax);

    // 4. Reproject & sample history with 5-tap Catmull-Rom.
    float2 prevUV = uv + selVel * p0.zw;
    float2 selUV  = float2(selCoord) * p0.zw;

    Texture2D<float4> t_conf = ResourceDescriptorHeap[tex_slot(tabB, 416u)];
    float conf = t_conf.SampleLevel(s0, selUV, 0.0f).x;

    uint prevExpOff, viewOff;
    ByteAddressBuffer raw_prevExp = open_raw(tabA, 224u, prevExpOff);
    float prevExp = asfloat(raw_prevExp.Load(prevExpOff));

    Texture2D<float4> t_hist = ResourceDescriptorHeap[tex_slot(tabB, 448u)];
    float4 histRaw = sample_catmull_rom_5tap(t_hist, prevUV, p32.xy, invHistRes);
    float3 histYccRaw = rgb_to_ycocg(histRaw.rgb * prevExp);
    float3 histYcc    = histYccRaw * rcp(histYccRaw.x * tonemapScale + 1.0f);

    float diffLen = length(abs(histYcc - filtYcc) * adaptVal);
    float confMod = (1.0f - 0.5f * react.x * saturate(diffLen * 4.0f)) * conf;

    // 5. World-space reprojection & dynamic motion check.
    ByteAddressBuffer raw_view = open_raw(tabB, 0u, viewOff);
    float4 v8  = asfloat(raw_view.Load4(viewOff + 8u));
    float4 v24 = asfloat(raw_view.Load4(viewOff + 24u));
    float3 v40 = asfloat(raw_view.Load3(viewOff + 40u));

    float linZ = v8.x / ((v8.y + 1.0f) - selDepth);
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    float3 rayDir = float3(
        v8.z  * ndc.x + v8.w  * ndc.y + v24.x,
        v24.y * ndc.x + v24.z * ndc.y + v24.w,
        v40.x * ndc.x + v40.y * ndc.y + v40.z
    );
    float3 relPos = rayDir * linZ;
    float3 worldPos = relPos + p48.xyz;

    uint camOff;
    ByteAddressBuffer cb_cam = open_cbv(tabB, 672u, camOff);
    float4 m416 = asfloat(cb_cam.Load4(camOff + 416u));
    float4 m432 = asfloat(cb_cam.Load4(camOff + 432u));
    float4 m448 = asfloat(cb_cam.Load4(camOff + 448u));
    float4 m464 = asfloat(cb_cam.Load4(camOff + 464u));

    float3 clipPrev = float3(
        m416.x * relPos.x + m432.x * relPos.y + m448.x * relPos.z + m464.x,
        m416.y * relPos.x + m432.y * relPos.y + m448.y * relPos.z + m464.y,
        m416.w * relPos.x + m432.w * relPos.y + m448.w * relPos.z + m464.w
    );
    float2 staticPrevUV = float2(
        (clipPrev.x / clipPrev.z) * 0.5f + 0.5f,
        (clipPrev.y / clipPrev.z) * -0.5f + 0.5f
    );

    float4 m352 = asfloat(cb_cam.Load4(camOff + 352u));
    float4 m368 = asfloat(cb_cam.Load4(camOff + 368u));
    float4 m384 = asfloat(cb_cam.Load4(camOff + 384u));
    float4 m400 = asfloat(cb_cam.Load4(camOff + 400u));

    float3 clipPrev2 = float3(
        m352.x * worldPos.x + m368.x * worldPos.y + m384.x * worldPos.z + m400.x,
        m352.y * worldPos.x + m368.y * worldPos.y + m384.y * worldPos.z + m400.y,
        m352.w * worldPos.x + m368.w * worldPos.y + m384.w * worldPos.z + m400.w
    );
    float2 camMotionUV = float2(
        (uv.x - 0.5f) - 0.5f * (clipPrev2.x / clipPrev2.z),
        (uv.y - 0.5f) + 0.5f * (clipPrev2.y / clipPrev2.z)
    );

    float2 dynDiff  = (prevUV - staticPrevUV) * p0.xy;
    float  dynLen   = max(1e-6f, length(dynDiff * float2(2560.0f, 1440.0f) * p0.zw));
    float2 camDiff  = camMotionUV * p0.xy;
    float  camLen   = max(1e-6f, length(camDiff * float2(2560.0f, 1440.0f) * p0.zw));

    int2 floorSrc = int2(srcCoordF);
    Texture2D<uint4> t_matFlags = ResourceDescriptorHeap[tex_slot(tabA, 352u)];
    uint matFlag = t_matFlags.Load(int3(floorSrc, 0)).y;

    float dynDiv = ((matFlag & 23u) == 16u) ? 0.1f : 5.0f;
    float motionFactor = max(saturate(dynLen / dynDiv), saturate(camLen * 0.05f));

    float baseGamma = isReactive ? 1.0f : (((p80.w >> 2u) & 1u) == 1u ? 2.5f : 2.0f);
    float gammaEnd  = isReactive ? 0.5f : 1.0f;
    float gamma = lerp(baseGamma, gammaEnd, motionFactor);

    Texture2D<float4> t_disocc = ResourceDescriptorHeap[tex_slot(tabB, 352u)];
    float4 dG = t_disocc.GatherRed(s0, uv);
    float disocc = saturate(10.0f * max(max(dG.x, dG.y), max(dG.z, dG.w)));
    gamma = lerp(gamma, 0.5f, disocc);
    gamma = lerp(gamma, min(p176.x, gamma), react.z);
    gamma = lerp(gamma, 0.25f, saturate(length(camDiff) * (isReactive ? 1.0f : 0.0f)));

    float4 p144 = asfloat(cb_taa.Load4(taaOff + 144u));
    float confAdj = lerp(confMod, min(p144.x, confMod), isReactive ? 1.0f : 0.0f);

    float selVelScaled = max(1e-6f, length(selVel * float2(2560.0f, 1440.0f) * p0.zw));
    float nearFade = saturate(1.0f - linZ * (1.0f / 15.0f));
    gamma = lerp(gamma, 0.25f, saturate(selVelScaled * 0.01f) * nearFade);

    // Clip history toward mean using variance box (AABB ray clip).
    float3 ext = sigma * (p144.z * gamma) + 1e-8f;
    float3 delta = histYcc - m1;
    float3 ratio = abs(delta) / ext;
    float  maxRatio = max(max(ratio.x, ratio.y), ratio.z);
    float3 clippedHist = (maxRatio > 1.0f) ? (m1 + delta * rcp(maxRatio)) : histYcc;

    // 6. Optional flicker / thin-edge suppression pass.
    float ctrVelScaled = max(1e-6f, length(velCtr * float2(2560.0f, 1440.0f) * p0.zw));
    float ctrVelSat = saturate(ctrVelScaled);
    float baseFlickerMax = max(0.0f, (float)p96.x);

    bool skipFlicker = (flickerEnable == 0u) || (!WaveActiveAnyTrue(ctrVelSat < 1.0f)) || (!WaveActiveAnyTrue(d4 != 0.0f));
    float outFlicker = 0.0f;
    float outFlickerAlpha = 0.0f;
    float outFlickerW = baseFlickerMax;
    float isFlickerFlag = 0.0f;

    if (!skipFlicker)
    {
        float2 ctrPrevUV = uv + velCtr * p0.zw;
        Texture2D<float4> t_prevFlicker = ResourceDescriptorHeap[tex_slot(tabB, 96u)];
        float prevFlicker = t_prevFlicker.SampleLevel(s0, ctrPrevUV, 0.0f).x;

        float l0 = s_luma[c0];      float l1 = s_luma[c0 + 1u]; float l2 = s_luma[c0 + 2u];
        float l3 = s_luma[c1];      float l4 = s_luma[c1 + 1u]; float l5 = s_luma[c1 + 2u];
        float l6 = s_luma[c2];      float l7 = s_luma[c2 + 1u]; float l8 = s_luma[c2 + 2u];

        float minL = min(min(min(l0, l1), min(l2, l3)), min(min(l4, l5), min(min(l6, l7), l8)));
        float maxL = max(max(max(l0, l1), max(l2, l3)), max(max(l4, l5), max(max(l6, l7), l8)));
        float invRangeL = rcp(maxL - minL);

        uint mask = 16u;
        if (abs(l0 - l4) * invRangeL <= 0.75f) mask |= 1u;
        if (abs(l1 - l4) * invRangeL <= 0.75f) mask |= 2u;
        if (abs(l2 - l4) * invRangeL <= 0.75f) mask |= 4u;
        if (abs(l3 - l4) * invRangeL <= 0.75f) mask |= 8u;
        if (abs(l5 - l4) * invRangeL <= 0.75f) mask |= 32u;
        if (abs(l6 - l4) * invRangeL <= 0.75f) mask |= 64u;
        if (abs(l7 - l4) * invRangeL <= 0.75f) mask |= 128u;
        if (abs(l8 - l4) * invRangeL <= 0.75f) mask |= 256u;

        float meanL = (l0 + l1 + l2 + l3 + l4 + l5 + l6 + l7 + l8) * (1.0f / 9.0f);
        float sqL   = (l0*l0 + l1*l1 + l2*l2 + l3*l3 + l4*l4 + l5*l5 + l6*l6 + l7*l7 + l8*l8) * (1.0f / 9.0f);
        float stdL  = sqrt(abs(sqL - meanL * meanL));

        bool edgeOK = (!isReactive) && (mask != 16u) && ((mask & 54u) != 54u) && ((mask & 27u) != 27u)
                   && ((mask & 216u) != 216u) && ((mask & 432u) != 432u) && ((mask & 495u) != 495u);
        float edgeMask = edgeOK ? 1.0f : 0.0f;

        float currFlicker = saturate(saturate(3.0f * stdL) * edgeMask);
        float blendedFlicker = lerp(currFlicker, prevFlicker, clamp(confAdj, 0.0f, 0.95f));

        bool skyCamMoved = (d4 == 0.0f) && (any(abs(p48) > 0.0f));
        float suppress = max(max(max(ctrVelSat, skyCamMoved ? 1.0f : 0.0f), (react.x > 0.0f) ? 1.0f : 0.0f),
                             max(max(edgeMask * 0.1f, saturate(10.0f * react.z)), (disocc > 0.0f) ? 1.0f : 0.0f));

        outFlickerAlpha = saturate((1.0f - suppress) * (histRaw.w + (1.0f / 3.0f)));
        outFlicker      = outFlickerAlpha * blendedFlicker;
        if (outFlicker > 0.1f)
        {
            isFlickerFlag = 1.0f;
            outFlickerW = max(baseFlickerMax, 1.0f);
        }
    }

    // 7. Blend current & history.
    float3 finalYcc = m1;
    bool inBounds = (prevUV.x >= 0.0f && prevUV.x <= 1.0f && prevUV.y >= 0.0f && prevUV.y <= 1.0f);
    if (inBounds)
    {
        float blendT = p144.w * confAdj;
        float farFade = saturate(1.0f - 499.999969f * selDepth);
        float slowFade = saturate(1.0f - 10.0f * selVelScaled);
        float maxBlend = lerp(p144.x, p144.y, farFade * slowFade);
        float maxBlendFlicker = lerp(maxBlend, 0.98f * blendT, isFlickerFlag);
        float alpha = clamp(blendT, 0.0f, maxBlendFlicker);

        float3 currBlend = lerp(m1, filtYcc, blendT);
        float  histRelax = (outFlickerW * confAdj) * saturate(1.0f - 2.0f * dynLen);
        float3 histBlend = lerp(clippedHist, histYcc, histRelax);
        finalYcc = lerp(currBlend, histBlend, alpha);
    }

    // Inverse tonemap & YCoCg -> RGB.
    float3 outRgb = ycocg_to_rgb(finalYcc) * rcp(max(1.0f - finalYcc.x * tonemapScale, 1e-6f)) * invExposure;

    // 8. Auxiliary mask temporal filter (only when p64.z != 0).
    uint4 p64 = cb_taa.Load4(taaOff + 64u);
    float4 aux0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float2 aux1 = float2(0.0f, 0.0f);

    if (p64.z != 0u)
    {
        Texture2D<uint4> t_stencil = ResourceDescriptorHeap[tex_slot(tabB, 32u)];
        uint stencilY = t_stencil.Load(int3(floorSrc, 0)).y;
        bool useCurrUV = ((stencilY >> 7u) & 1u) == 1u;
        int2 auxCoord = int2((useCurrUV ? uv : prevUV) * p0.xy);

        Texture2D<uint4> t_aux0 = ResourceDescriptorHeap[tex_slot(tabB, 64u)];
        uint a0Word = t_aux0.Load(int3(auxCoord, 0)).x;
        if ((int)p64.w < 0)
        {
            aux0 = saturate(float4(a0Word & 15u, (a0Word >> 4u) & 15u, (a0Word >> 8u) & 15u, (a0Word >> 12u) & 15u) * (1.0f / 15.0f));
        }
        else
        {
            float v = saturate((float)(a0Word & 255u) * (1.0f / 255.0f));
            aux0 = float4(v, v, v, v);
        }

        if (p96.x == 0u)
        {
            Texture2D<float4> t_aux0Hist = ResourceDescriptorHeap[tex_slot(tabB, 384u)];
            float4 hC = t_aux0Hist.SampleLevel(s1, uv, 0.0f);
            float4 hU = t_aux0Hist.SampleLevel(s1, uv + float2(0.0f, -p0.w), 0.0f);
            float4 hL = t_aux0Hist.SampleLevel(s1, uv + float2(-p0.z, 0.0f), 0.0f);
            float4 hR = t_aux0Hist.SampleLevel(s1, uv + float2( p0.z, 0.0f), 0.0f);
            float4 hD = t_aux0Hist.SampleLevel(s1, uv + float2(0.0f,  p0.w), 0.0f);
            float4 lo = min(min(min(hC, hU), min(hL, hR)), hD);
            float4 hi = max(max(max(hC, hU), max(hL, hR)), hD);
            aux0 = lerp(hC, clamp(aux0, lo, hi), asfloat(p80.y));
        }

        // Note: reuses stencilY from the first load (identical coordinate floorSrc!).
        Texture2D<uint4> t_aux1 = ResourceDescriptorHeap[tex_slot(tabB, 256u)];
        uint a1Word = t_aux1.Load(int3(auxCoord, 0)).x;
        if ((int)p80.x < 0)
        {
            aux1 = saturate(float2(a1Word & 15u, (a1Word >> 4u) & 15u) * (1.0f / 15.0f));
        }
        else
        {
            float v = saturate((float)(a1Word & 255u) * (1.0f / 255.0f));
            aux1 = float2(v, v);
        }

        if (p96.x == 0u)
        {
            Texture2D<float4> t_aux1Hist = ResourceDescriptorHeap[tex_slot(tabB, 192u)];
            float2 hC = t_aux1Hist.SampleLevel(s1, uv, 0.0f).xy;
            float2 hU = t_aux1Hist.SampleLevel(s1, uv + float2(0.0f, -p0.w), 0.0f).xy;
            float2 hL = t_aux1Hist.SampleLevel(s1, uv + float2(-p0.z, 0.0f), 0.0f).xy;
            float2 hR = t_aux1Hist.SampleLevel(s1, uv + float2( p0.z, 0.0f), 0.0f).xy;
            float2 hD = t_aux1Hist.SampleLevel(s1, uv + float2(0.0f,  p0.w), 0.0f).xy;
            float2 lo = min(min(min(hC, hU), min(hL, hR)), hD);
            float2 hi = max(max(max(hC, hU), max(hL, hR)), hD);
            aux1 = lerp(hC, clamp(aux1, lo, hi), asfloat(p80.z));
        }
    }

    // 9. Write UAV outputs.
    RWTexture2D<float4> u_outMain = ResourceDescriptorHeap[tex_slot(tabB, 640u)];
    u_outMain[pix] = float4(outRgb, filt.w);

    if (flickerEnable != 0u)
    {
        RWTexture2D<float4> u_outFlicker = ResourceDescriptorHeap[tex_slot(tabB, 576u)];
        u_outFlicker[pix] = float4(outFlicker, outFlicker, outFlicker, outFlicker);
    }

    if (p96.z != 0u)
    {
        RWTexture2D<float4> u_outPack = ResourceDescriptorHeap[tex_slot(tabB, 608u)];
        float packed = asfloat(pack_rgb9e5(outRgb));
        u_outPack[pix] = float4(packed, packed, packed, packed);
    }
    else
    {
        RWTexture2D<float4> u_outHist = ResourceDescriptorHeap[tex_slot(tabB, 544u)];
        u_outHist[pix] = float4(outRgb, outFlickerAlpha);
    }

    RWTexture2D<float4> u_outAux0 = ResourceDescriptorHeap[tex_slot(tabB, 480u)];
    RWTexture2D<float4> u_outAux1 = ResourceDescriptorHeap[tex_slot(tabB, 512u)];
    u_outAux0[pix] = aux0;
    u_outAux1[pix] = float4(aux1.x, aux1.y, aux1.x, aux1.x);
}
