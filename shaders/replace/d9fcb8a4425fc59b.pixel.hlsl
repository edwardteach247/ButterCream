// d9fcb8a4425fc59b, pixel: PS_DeferredTexturedStdNC variant (foliage / terrain / world deferred G-buffer).
// Sibling of 43fc2af1f70920f1 with 80-byte UserData (`base = ud[4].y`) and camOffset CBV at `tabB + 320u`.
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (20 dwords / 80 bytes): base = ud[4].y,
//               tabA = ud[base + 2].x, tabB = ud[base + 2].y, tabC = ud[base + 2].z, matOff = ud[base + 3].z
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - SamplerDescriptorHeap[67] and SamplerDescriptorHeap[82]
// - ISG1: SV_ClipDistance0 (reg 0), SV_Position (reg 1), TEXCOORD0 (reg 2, uint4 nointerp),
//         TEXCOORD1 (reg 3, float4), TEXCOORD2 (reg 4, float4), TEXCOORD4 (reg 5.xy),
//         TEXCOORD5 (reg 5.zw), TEXCOORD6 (reg 6.xyz), TEXCOORD7 (reg 6.w), SV_IsFrontFace (reg 7)
// - OSG1: SV_Target0 (float4), SV_Target1 (float4, xyz used), SV_Target2 (float2)
//
// Cycle 6c optimizations:
// - Branchless open_raw (eliminates 5 basic-block split diamonds), precomputed tabA4/tabB4/tabC4,
//   and drops redundant UMax/UMin clamps on constant buffer offsets.
// - Drops unused SV_Barycentrics, replaces WQM ballot discard + QuadReadLaneAt Toksvig AA with native SM 6.6.
// - Issues albedo, normal, and spec texture fetches in parallel before alpha-test discard #3 to hide latency
//   on surviving quads (verified faster on RTX 4080 via static-porch CardTimes).

cbuffer UserData : register(b0, space0)
{
    uint4 ud[5];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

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

struct PSInput
{
    linear float          clipDist    : SV_ClipDistance0;
    noperspective float4  pos         : SV_Position;
    nointerpolation uint4 tc0         : TEXCOORD0;
    linear float4         tc1         : TEXCOORD1;
    linear float4         tc2         : TEXCOORD2;
    linear float2         tc4         : TEXCOORD4;
    linear float2         tc5         : TEXCOORD5;
    linear float3         tc6         : TEXCOORD6;
    linear float          tc7         : TEXCOORD7;
    bool                  isFrontFace : SV_IsFrontFace;
};

struct PSOutput
{
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

PSOutput main(PSInput input)
{
    const uint base   = ud[4].y;
    const uint tabA4  = (ud[base + 2u].x >> 5u) << 2u;
    const uint tabB4  = (ud[base + 2u].y >> 5u) << 2u;
    const uint tabC4  = (ud[base + 2u].z >> 5u) << 2u;
    const uint matOff = ud[base + 3u].z;

    // 1. Temporal Interleaved Gradient Noise + LOD dither discard #1.
    uint frameBase;
    ByteAddressBuffer frameBuf = open_raw_at(tabA4, 220u, frameBase); // 1760 / 8
    uint frameIdx = frameBuf.Load(frameBase + 1520u);
    float ignPhase = (float)((frameIdx + 9u) & 63u);

    float2 ignCoord = input.pos.xy + ignPhase * 5.58823776f;
    float ign = frac(52.9829178f * frac(0.0671105608f * ignCoord.x + 0.00583714992f * ignCoord.y));

    float lodFade = f16tof32(input.tc0.y >> 16u);
    if (ign > lodFade * lodFade)
    {
        discard;
    }

    // 2. Material CBV (tabC + 0) + depth fade dither #2.
    uint cbCBase;
    ByteAddressBuffer cbC = open_cbv_at(tabC4, 0u, cbCBase);
    uint depthFadeEnabled = cbC.Load(cbCBase + 200u);

    // Sample LOD before potential depth-fade discard so derivatives remain valid across quads.
    uint matBase;
    ByteAddressBuffer matBuf = open_raw_at(tabA4, 344u, matBase); // 2752 / 8
    uint3 texSlots = matBuf.Load3(raw_dyn_off(matBase, matOff));

    Texture2D<float4> albedoTex = ResourceDescriptorHeap[min(texSlots.x & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    SamplerState samp82 = SamplerDescriptorHeap[82];
    float lod = albedoTex.CalculateLevelOfDetail(samp82, input.tc5);
    bool lodLeZero = (lod <= 0.0f);

    if (depthFadeEnabled != 0u)
    {
        float2 df = asfloat(frameBuf.Load2(frameBase + 1512u));
        float fade2 = saturate((input.pos.w - df.x) * df.y);
        if (ign > fade2)
        {
            discard;
        }
    }

    // 3. Issue albedo, normal, and spec fetches in parallel to hide texture latency on surviving quads.
    Texture2D<float4> specTex = ResourceDescriptorHeap[min(texSlots.y & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    Texture2D<float4> normTex = ResourceDescriptorHeap[min(texSlots.z & 0x07ffffffu, VIEW_TITLE_LIMIT)];
    SamplerState samp67 = SamplerDescriptorHeap[67];

    float4 albedo     = albedoTex.Sample(samp82, input.tc5);
    float2 normSample = normTex.Sample(samp67, input.tc5).xy;
    float3 specSample = specTex.Sample(samp67, input.tc5).xyz;

    // 4. Overlap uniform CBV/alpha loads with texture fetch latency, then evaluate alpha-test discard #3.
    float  normalScale       = asfloat(cbC.Load(cbCBase + 44u));
    float4 cbC176            = asfloat(cbC.Load4(cbCBase + 176u));
    float  grazingRoughBoost = asfloat(cbC.Load(cbCBase + 256u));

    uint alphaBase;
    ByteAddressBuffer alphaBuf = open_raw_at(tabA4, 200u, alphaBase); // 1600 / 8
    float globalAlpha = asfloat(alphaBuf.Load(alphaBase + 628u));

    float alpha = saturate(cbC176.z * albedo.a * globalAlpha);
    if (lodLeZero)
    {
        if (ign > alpha * 2.0f)
        {
            discard;
        }
    }
    else
    {
        float alphaRef = asfloat(alphaBuf.Load(alphaBase + 12u));
        if (alpha < alphaRef)
        {
            discard;
        }
    }

    // 5. Decode octahedral vertex normal from tc0.z.
    float2 vtxOct = float2(f16tof32(input.tc0.z), f16tof32(input.tc0.z >> 16u)) * 2.0f - 1.0f;
    float  vtxNz  = 1.0f - abs(vtxOct.x) - abs(vtxOct.y);
    float  vtxT   = saturate(-vtxNz);
    vtxOct.x += (vtxOct.x >= 0.0f) ? -vtxT : vtxT;
    vtxOct.y += (vtxOct.y >= 0.0f) ? -vtxT : vtxT;
    float3 vtxN = normalize(float3(vtxOct.x, vtxOct.y, vtxNz));

    // 6. Reconstruct tangent-space normal and blend toward vertex normal.
    float3 N = input.tc1.xyz;
    float3 T = input.tc2.xyz;
    float  bSign = f16tof32(input.tc0.w >> 16u);
    float3 B = bSign * cross(T, N);
    float3 Nfaced = input.isFrontFace ? N : -N;

    float2 nxy = normSample * 2.0f - 1.0f;
    float  nzMap = sqrt(max(1e-4f, 1.0f - nxy.y * nxy.y - nxy.x * nxy.x));
    float3 mappedN = (normalScale * nxy.x) * T + (normalScale * nxy.y) * B + nzMap * Nfaced;

    uint instBase;
    ByteAddressBuffer instBuf = open_raw_at(tabA4, 316u, instBase); // 2528 / 8
    float instNormalBlend = asfloat(instBuf.Load(instBase + 24u));
    uint  instFlags       = instBuf.Load(instBase);

    float nBlend = (instNormalBlend >= 0.0f) ? instNormalBlend : cbC176.x;
    float blendFactor = saturate(input.tc1.w + nBlend);
    float3 worldN = normalize(lerp(mappedN, vtxN, blendFactor));

    // 7. Grazing-angle roughness boost + Toksvig normal-variance specular AA.
    //    Note: camOffset CBV is at tabB + 320u (word_off4 = 40) in d9fcb8a4425fc59b.
    uint cbB320Base;
    ByteAddressBuffer cbB320 = open_cbv_at(tabB4, 40u, cbB320Base);
    float3 camOffset = asfloat(cbB320.Load3(cbB320Base + 192u));
    float3 viewDir = normalize(input.tc6 + camOffset);

    float rough0 = saturate(input.tc2.w + specSample.y);
    float fres   = saturate(1.0f + dot(worldN, viewDir));
    float fres2  = fres * fres;
    float fres4  = fres2 * fres2;
    float fres10 = (fres4 * fres4) * fres2;
    float rough1 = mad(fres10, rough0 * grazingRoughBoost, rough0);

    float3 dnx = ddx_coarse(worldN);
    float3 dny = ddy_coarse(worldN);
    float  varN = dot(dnx, dnx) + dot(dny, dny);
    float  aaScale = asfloat(frameBuf.Load(frameBase + 1568u)) + 1.0f;
    float  roughAA = sqrt(min(0.18f, (varN * 0.15915494f) * aaScale));
    float  smoothness = saturate(1.0f - (rough1 + roughAA));

    // 8. Albedo tinting.
    float3 tint = float3(
        f16tof32(input.tc0.x),
        f16tof32(input.tc0.x >> 16u),
        f16tof32(input.tc0.y)
    );
    bool instBit0 = (instFlags & 1u) != 0u;
    uint cbC176wBits = asuint(cbC176.w);
    float3 outAlbedo;
    if (instBit0 && cbC176wBits != 0u)
    {
        float luma = dot(albedo.rgb, float3(0.2125f, 0.7154f, 0.0721f));
        float s = saturate(16.0f * cbC176.w * luma);
        outAlbedo = lerp(albedo.rgb, tint * s, specSample.z);
    }
    else
    {
        outAlbedo = albedo.rgb * lerp(1.0f, tint, cbC176.w);
    }

    // 9. Octahedral encode of worldN -> SV_Target1.xy, (1 - specSample.x) -> SV_Target1.z.
    float  invL1 = rcp(abs(worldN.x) + abs(worldN.y) + abs(worldN.z));
    float2 oct   = worldN.xy * invL1;
    float  negZ  = saturate(-worldN.z * invL1);
    oct.x += (oct.x >= 0.0f) ? negZ : -negZ;
    oct.y += (oct.y >= 0.0f) ? negZ : -negZ;

    // 10. Motion vector -> SV_Target2.
    uint dimBase;
    ByteAddressBuffer dimBuf = open_raw_at(tabB4, 16u, dimBase); // 128 / 8
    float2 halfScreen = asfloat(dimBuf.Load2(dimBase + 68u)) * 0.5f;
    float2 motionVec  = (input.tc4 * rcp(input.tc7) - input.pos.xy) + halfScreen;

    PSOutput output;
    output.rt0 = float4(outAlbedo, smoothness);
    output.rt1 = float4(oct * 0.5f + 0.5f, 1.0f - specSample.x, 0.0f);
    output.rt2 = motionVec;
    return output;
}
