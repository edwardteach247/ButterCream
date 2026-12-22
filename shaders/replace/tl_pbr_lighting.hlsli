// Clustered deferred lighting, a full-screen pixel program of the title's TL_PS_*_PBR_MATERIAL_* family.
// Written from the console listing of 48e74d16cbfa45e3 (TL_PS_NoDir_PBR_MATERIAL_STANDARD); byte offsets in
// the comments are that listing's. TL_SUN adds the directional light of the variants with one
// (1cd9bc634417a981, PBR_MATERIAL_STANDARD): tl_pbr_sun.hlsli. The title's program and the translation keep ~40 values live through the
// light loop; this one is laid out so the loop holds only what it reads.
//
// Interface (the translation's): user data b1 space0, 12 dwords (dword 8 table A, dword 9 table B);
// t252 (the tables' lists of view slots) and t253 (raw view shifts) space1; immediate samplers s0..s4.
// In: SV_Position (xy read). Out: SV_Target0 float4, SV_Target1 uint.
//
// Views are reached as the translation reaches them (translated with the host's heap: 1 000 000 views, title
// slots ending at TITLE_LIMIT): a texture at byte o of a table is heap slot min(t252[(T + o) >> 5], NULL_SLOT);
// a buffer view there is the heap view (list word's top bit set: HEAP_VIEW_SLOT, byte base word << 4) or the
// list word's slot, whose byte base is 0 for a constant view and the slot's t253 shift for a raw view; a
// view index read from memory is clamped to TITLE_LIMIT. Indexed buffers are raw, index * stride + offset.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b1, space0) { uint4 ud[3]; };

ByteAddressBuffer t_lists  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s_clamp_lin   : register(s0, space0); // 0x92 / 0x14500000
SamplerState s_clamp_tri   : register(s1, space0); // 0x92 / 0x18500000
SamplerState s_wrap_tri    : register(s2, space0); // 0x00 / 0x18500000
SamplerState s_border_tri  : register(s3, space0); // 0x1b6 / 0x18500000
SamplerState s_clamp_point : register(s4, space0); // 0x92 / 0x14000000

struct PSOut {
    float4 rt0 : SV_Target0;
    uint   rt1 : SV_Target1;
};

// ---- views ----------------------------------------------------------------------------------------------

uint list_word(uint t, uint o) { return t_lists.Load(((t + o) >> 5) << 2); }

uint view_slot(uint t, uint o) { return min(list_word(t, o), NULL_SLOT); }
Texture2D<float4> tex2(uint t, uint o) { return ResourceDescriptorHeap[view_slot(t, o)]; }
Texture2D<uint4>  tex2u(uint t, uint o) { return ResourceDescriptorHeap[view_slot(t, o)]; }
uint title_slot(uint i) { return resolve_virt_slot(i); }

struct Raw { ByteAddressBuffer b; uint base; };

// A raw (shader resource) view: its base is the slot's shift (or BC W8D-3 off-16 BYTES_IN_HEAP).
Raw raw_view(uint t, uint o)
{
    uint w = list_word(t, o);
    bool heap = (w >> 31) != 0;
    Raw r;
    r.b = ResourceDescriptorHeap[min(heap ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
    r.base = heap ? ((w << 4u) | ((w >> 26u) & 12u)) : t_shifts.Load(min(w, 2097151u) << 2u);
    return r;
}
// A constant view: its constants begin at byte 0 of the view at the slot.
Raw cb_view(uint t, uint o)
{
    uint w = list_word(t, o);
    bool heap = (w >> 31) != 0;
    Raw r;
    r.b = ResourceDescriptorHeap[min(heap ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
    r.base = heap ? (w << 4) : 0u;
    return r;
}
// The translation's byte address through a raw view: base + offset, unless the offset is negative.
uint at(Raw r, uint off) { return int(off) < 0 ? off : r.base + off; }
uint   ld1(Raw r, uint off) { return r.b.Load(at(r, off)); }
uint2  ld2(Raw r, uint off) { return r.b.Load2(at(r, off)); }
uint4  ld4(Raw r, uint off) { return r.b.Load4(at(r, off)); }
float  ldf(Raw r, uint off) { return asfloat(ld1(r, off)); }
float4 ldf4(Raw r, uint off) { return asfloat(ld4(r, off)); }

// ---- console operations ---------------------------------------------------------------------------------

float h_lo(uint w) { return f16tof32(w); }
float h_hi(uint w) { return f16tof32(w >> 16); }
float ub(uint w, uint k) { return float((w >> (8 * k)) & 255u); }
float med3(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
// fast acos of the console code, of -x: x < 0 gives p*s, else pi - p*s.
float acos_neg(float x)
{
    float ax = abs(x);
    float p = mad(asfloat(0xbb8edf71u), ax, asfloat(0x3c9f7a3du));
    p = mad(p, ax, asfloat(0xbd38da84u));
    p = mad(p, ax, asfloat(0x3db42b3cu));
    p = mad(p, ax, asfloat(0xbe5bae85u));
    p = mad(p, ax, asfloat(0x3fc90fdbu));
    float s = sqrt(1.0f - ax);
    return x < -0.0f ? p * s : mad(-p, s, asfloat(0x40490fdbu));
}
// f32 to f16, rounded to nearest even as the console's mode sets it (the translation's sequence).
uint f16_rne(float x)
{
    uint m = asuint(x) & 0x7fffffffu;
    float a = asfloat(m);
    uint h = f32tof16(a);
    float lo = f16tof32(h);
    float d = a - lo;
    float hh = (f16tof32(h + 1u) - lo) * 0.5f;
    h += (d > hh || (d == hh && (h & 1u) != 0u)) ? 1u : 0u;
    if (m >= 1199566848u && m <= 2139095040u) h = 31744u;
    return (h | ((asuint(x) >> 16) & 32768u)) & 65535u;
}

// ---- table offsets (table A = user data dword 8, B = dword 9) -------------------------------------------

#define A_MATBUF    0x0e0u   // raw, 32-byte rows
#define A_LIGHTPROJ 0x140u   // constants: per light 8 bytes
#define A_EXPO      0x2a0u
#define A_SSRCB     0x2c0u
#define A_FRAME     0x300u
#define A_LIGHTS    0x360u   // constants: 512-byte light records
#define A_SUNCB     0x3a0u
#define A_COLORS    0x3c0u   // constants: 16-byte light colours
#define A_MATIDX    0x540u   // raw, 48-byte rows
#define A_FOG       0x580u
#define A_WATER     0x1620u
#define A_LIGHTCB   0x1640u
#define A_WATERBOX  0x1680u
#define B_VIEW      0x000u
#define B_SHADOWOFS 0x060u
#define B_CAMERA    0x080u
#define B_CAUSHALF  0x120u   // half-res caustic words (gathered)
#define B_CLUSTERS  0x140u   // 3-D cluster words
#define B_WATERCAM  0x180u

// The material row's bits (0x348-0x378 and the twins): 0x540[id] dword 3 >> 16 indexes 0xe0's 32-byte rows.
uint mat_row(uint ta, uint id)
{
    Raw mi = raw_view(ta, A_MATIDX);
    return ld1(mi, id * 48u + 12u) >> 16;
}

// A value every lane computes alike from the light record: kept in a scalar register, as the console code
// keeps it (its v_readfirstlane of the light's axes and sizes).
float U(float v) { return WaveReadLaneFirst(v); }
float3 U3(float3 v) { return float3(WaveReadLaneFirst(v.x), WaveReadLaneFirst(v.y), WaveReadLaneFirst(v.z)); }

bool lg(float a, float b) { return a < b || a > b; }   // v_cmp_lg: ordered and unequal
static const float K255 = asfloat(0x3b808081u);        // 1/255
static const float KPI  = asfloat(0x3ea2f983u);        // 1/pi
float sgn_sqrt_u(float x) { float s = sqrt(abs(x)); return mad(x < 0.0f ? -s : s, 0.5f, 0.5f); }
float lut_v(float ratio) { return sqrt(saturate(mad(rsqrt(ratio), asfloat(0x3c257eb5u), asfloat(0xbc257eb5u)))); }

// What one light gives the loop (the console's registers at 0x3468).
struct LightOut {
    float3 ld;      // diffuse direction (v63, v65, v64)
    float3 ls;      // specular direction (v71, v72, v70)
    float  sa;      // specular attenuation (v66)
    float  df;      // diffuse factor (v68)
    float  gate;    // intensity; the BRDF runs where it is > 0 (v74)
    float  invls;   // 1 / |specular vector| (v69)
    float  d2;      // squared distance the texture fade reads (v59)
    float3 ta;      // projector colour (v76..v78)
    float3 tbd;     // second texture, diffuse sample (v87..v89)
    float3 tbs;     // second texture, specular sample (v80..v82)
#ifdef TL_SHEEN
    float  fa;      // fuzz attenuation (the area table's second channel)
    float  vdlf;    // -V . fuzz direction
#endif
};

#ifdef TL_SHEEN
// The sheen visibility term exp(L(x)) for sheen alpha sa: a fitted curve, split at x = 0.5.
float charlie_l(float x, float sa)
{
    float om = 1.0f - sa;
    float r = mad(-om, om, 1.0f);
    float d = mad(r, asfloat(0xbf3423b8u), asfloat(0xbfa31023u));
    float c = mad(r, asfloat(0x3cf78ff0u), asfloat(0x3e2c0ad0u));
    float b = mad(r, asfloat(0x3f0169c0u), asfloat(0x4054c227u));
    float a = mad(r, asfloat(0xc071bda0u), asfloat(0x41ca9893u));
    float e = asfloat(0x3f0a0470u) * r;
    float l;
    if (x < 0.5f) {
        l = mad(d, x, e + asfloat(0xc09b826bu));
        l = mad(a, rcp(mad(exp2(log2(x) * c), b, 1.0f)), l);
    } else {
        float x1 = 1.0f - x;
        float h = mad(asfloat(0xbeb423b8u), r, e + asfloat(0xc0afe46fu));
        l = mad(-d, x1, asfloat(0x409b826bu) - e);
        h = mad(a, rcp(mad(exp2(-c), b, 1.0f)), h);
        l = mad(2.0f, h, l);
        l = mad(-a, rcp(mad(exp2(log2(x1) * c), b, 1.0f)), l);
    }
    return exp2(asfloat(0x3fb8aa3bu) * l);
}

// The cloth's per-pixel terms (0x7c4-0x960): sheen colour, and the fuzz weight w42, phase g43 and strength
// s44 where the fuzz input (0xbc0 .w) is positive. Read again where used rather than kept through the loop;
// xy.z is a mip level that is 0 but not known to the compiler inside the loop, so the reads stay there.
struct Cloth { float3 shc; float w42, g43, s44; };
Cloth cloth(uint ta, int3 xy)
{
    Cloth c;
    const float smask = 1.0f - tex2(ta, 0xfa0).Load(xy, int2(0, 0)).y;
    float3 g13 = tex2(ta, 0x13c0).Load(xy, int2(0, 0)).xyz;
    float c94w = tex2(ta, 0xbc0).Load(xy, int2(0, 0)).w;
    c.shc = float3(g13.x * smask, g13.y * smask, g13.z * smask);
    c.w42 = 1.0f; c.g43 = 0.0f; c.s44 = 0.0f;
    if (c94w > 0.0f) {
        float u = saturate(smask * c94w);
        float b = saturate(u + u);
        float q = asfloat(0x3e4ccccdu) * u;
        if (q > 0.0f) {
            float e = exp2(rcp(max(asfloat(0x38d1b717u), q)) * mad(b * b, asfloat(0x3dbb208eu), asfloat(0xbdc4f9d9u)));
            c.s44 = (0.25f * e) * mad(e, e, 3.0f);
        }
        c.g43 = asfloat(0x3f666666u) * saturate((u + -0.5f) * 2.0f);
        c.w42 = mad(asfloat(0xbf19999au), b, 1.0f);
    }
    return c;
}
#endif

// The subsurface profile's colour (0x740-0x7c0), from the 0x920 target.
float3 sss_profile(uint ta, float4 g73)
{
    float l15 = max(0.0f, 15.0f * g73.z);
    float fl = floor(l15), ff = frac(l15);
    float u0 = mad(g73.x, asfloat(0x3d700000u), asfloat(0x3b000000u));
    float vv = mad(g73.y, asfloat(0x3f700000u), asfloat(0x3d000000u));
    Texture2D<float4> t93 = tex2(ta, 0xba0);
    float3 la = t93.SampleLevel(s_clamp_tri, float2(mad(0.0625f, fl, u0), vv), 0).xyz;
    float3 lb = t93.SampleLevel(s_clamp_tri, float2(mad(0.0625f, fl + 1.0f, u0), vv), 0).xyz;
    return KPI * mad(lb - la, ff, la);
}

// Water absorption (0x4f0-0x740): computed where a light asks for it (record +0x18 bit 18), not kept.
float3 water_sigma(uint ta, uint tb, float3 P)
{
    Raw wcam = cb_view(tb, B_WATERCAM);
    Raw wat = cb_view(ta, A_WATER);
    float4 wc = ldf4(wcam, 0xc0);
    float pwx = P.x - wc.x, pwy = P.y - wc.y;
    {
        float4 w730 = ldf4(wat, 0x730);
        uint wfl = ld1(wat, 0x73c);
        float4 w740 = ldf4(wat, 0x740);
        float3 sa = w730.xyz, sb = w740.xyz;
        if ((wfl & 8u) != 0u) {
            Raw wb = cb_view(ta, A_WATERBOX);
            float4 b1 = ldf4(wb, 0), b0 = ldf4(wb, 16);
            float2 uh = float2((pwx - b0.x) * rcp(b0.z), mad(-(pwy - b0.y), rcp(b0.w), 1.0f));
            float2 ul = float2((pwx - b1.x) * rcp(b1.z), mad(-(pwy - b1.y), rcp(b1.w), 1.0f));
            float4 A = tex2(ta, 0xe80).SampleLevel(s_clamp_lin, uh, 0);
            float4 B = tex2(ta, 0x860).SampleLevel(s_clamp_lin, ul, 0);
            float4 C = tex2(ta, 0x1380).SampleLevel(s_clamp_lin, uh, 0);
            float4 D = tex2(ta, 0x6e0).SampleLevel(s_clamp_lin, ul, 0);
            float hx = b0.z * 0.5f, hy = b0.w * 0.5f;
            float ex = saturate(abs((pwx - hx) - b0.x) * rcp(hx));
            float ey = saturate(abs((pwy - hy) - b0.y) * rcp(hy));
            float e = saturate(asfloat(0x40a00001u) * (max(ex, ey) + asfloat(0xbf4ccccdu)));
            float sm = (e * e) * mad(-2.0f, e, 3.0f);
            float4 m = mad(sm, B - A, A), n = mad(sm, D - C, C);
            sa = float3(m.x * m.w, m.y * m.w, m.z * m.w);
            sb = float3(n.x * n.w, n.y * n.w, n.z * n.w);
        }
        if ((wfl & 40u) == 40u) { sa *= w730.xyz; sb *= w740.xyz; }
        if ((wfl & 16u) != 0u) {
            float4 w700 = ldf4(wat, 0x700), w710 = ldf4(wat, 0x710);
            sa = mad(w700.w, w700.xyz - sa, sa);
            sb = mad(w700.w, w710.xyz - sb, sb);
        }
        return max(sb, sa);
    }
}

PSOut tl_main(float4 frag)
{
    const uint ta = ud[2].x;
    const uint tb = ud[2].y;
    const uint x = uint(frag.x), y = uint(frag.y);
    const float fx = float(x), fy = float(y);
    const int3 xy = int3(x, y, 0);

    // ---- G-buffer and view (0x00-0x2e0) ----
    float4 g0 = tex2(ta, 0x1240).Load(xy);
    Raw cam = raw_view(tb, B_CAMERA);
    float4 c44 = ldf4(cam, 0x44);                       // w, h, 1/w, 1/h
    Raw fr = raw_view(ta, A_FRAME);
    uint2 dim61 = ld2(fr, 0x384);
    uint flags = ld1(fr, 0x70c);
#ifdef TL_SHEEN
    float3 gfa = tex2(ta, 0xfa0).Load(xy).yzw;
    float2 g125 = gfa.yz;
#else
    float2 g125 = tex2(ta, 0xfa0).Load(xy).zw;
#endif
    uint stencil = asuint(tex2(ta, 0x6c0).Load(xy).y);
#ifdef TL_SHEEN
    float4 c94w = tex2(ta, 0xbc0).Load(xy);
    float3 c94 = c94w.xyz;
#else
    float3 c94 = tex2(ta, 0xbc0).Load(xy).xyz;
#endif
    uint bits61 = tex2u(ta, 0x7a0).Load(int3(min(dim61.x - 1u, x), min(dim61.y - 1u, y >> 4), 0)).x;
    float d124 = tex2(ta, 0xf80).Load(xy).x;
    float4 g73 = tex2(ta, 0x920).Load(xy);
    float4 c10 = ldf4(cam, 0x10);
    float4 c1c = ldf4(cam, 0x1c);
    float4 c2c = ldf4(cam, 0x2c);
    const bool flagA = (flags & 0x200000u) == 0u;
    const bool inmask = (bits61 & (1u << (y & 15u))) != 0u;

    uint b9 = uint(255.0f * g0.y), b10 = uint(255.0f * g0.z), b11 = uint(255.0f * g0.w);
    uint p01 = (b10 << 8) | b9;
    uint p24 = (b11 << 16) | p01;
    float ox = mad(asfloat(0x3a000801u), float(p01 & 0xfffu), -1.0f);
    float oy = mad(asfloat(0x3a000801u), float((p24 >> 12) & 0xfffu), -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float tt = saturate(-oz);
    float nx = ox + (ox >= 0.0f ? -tt : tt);
    float ny = oy + (oy >= 0.0f ? -tt : tt);
    float ni = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    const float3 N = float3(nx * ni, ny * ni, ni * oz);
    const float rough0 = 1.0f - g0.x;
    const uint matid = (uint(255.0f * g125.y) << 8) | uint(255.0f * g125.x);
    float m41 = ((stencil >> 3) & 1u) == 1u ? 1.0f : 0.0f;

    float3 F0;
    F0.x = (c94.x * c94.x) * mad(-c94.x, c94.x, 2.0f);
    F0.y = (c94.y * c94.y) * mad(-c94.y, c94.y, 2.0f);
    F0.z = (c94.z * c94.z) * mad(-c94.z, c94.z, 2.0f);

    float ndcx = mad((0.5f + fx) + (0.5f + fx), c44.z, -1.0f);
    float ndcy = mad(-((0.5f + fy) + (0.5f + fy)), c44.w, 1.0f);
    float r0 = mad(c10.x, ndcx, mad(ndcy, c10.y, c10.z));
    float r1 = mad(c1c.x, ndcx, mad(c1c.y, ndcy, c1c.z));
    float r2 = mad(c1c.w, ndcx, mad(c2c.x, ndcy, c2c.y));

    Raw mb = raw_view(ta, A_MATBUF);
    float wet = 0.0f;
    if (!flagA) {
        uint s7 = stencil & 7u;
        if (s7 == 2u) wet = float((uint(255.0f * g73.w) >> 7) & 1u);
        else if (s7 == 0u || (stencil & 3u) == 1u) wet = ub(ld1(mb, mat_row(ta, matid) * 32u + 24u), 0) * K255;
    }

    // ---- position (0x384) ----
    float dfn = c2c.w - c2c.z, dnf = c2c.w * c2c.z;
    float lin = dnf * rcp(mad(dfn, abs(d124), c2c.z));
    const float3 P = float3(lin * r0, lin * r1, lin * r2);

    Raw wcam = cb_view(tb, B_WATERCAM);
    Raw wat = cb_view(ta, A_WATER);
    float wdepth = 0.0f;
    if (inmask) {
        float s13 = ldf(wcam, 0xc8);
        float s28 = ldf(wat, 0x930);
        if (!lg(s28, -1.0f)) s28 = ldf(wat, 0x74c);
        float a = tex2(ta, 0x1480).Load(xy).x, b = tex2(ta, 0xa60).Load(xy).x;
        float w = -1000.0f;
        if (a > 0.0f || b > 0.0f) {
            if (b > a) w = ldf(fr, 0x370);
            else w = mad(dnf * rcp(mad(dfn, a, c2c.z)), r2, -s13);
        }
        w = lg(w, -1000.0f) ? w : s28;
        w = (s13 - P.z) + w;
        wdepth = max(max(w, 0.0f), asfloat(0x38d1b717u));
    }

    // ---- water absorption (0x4f0-0x740) ----
    float4 wc = ldf4(wcam, 0xc0);
    float pwx = P.x - wc.x, pwy = P.y - wc.y;

    // ---- subsurface profile, roughness, view (0x740-0x9a0) ----
#ifndef TL_SHEEN
    float3 sss = sss_profile(ta, g73);
#endif
#ifdef TL_SHEEN
    // ---- cloth: sheen colour, roughness, fuzz (0x7c4-0x960, 0x974-0xa1c) ----
    const float smask = 1.0f - gfa.x;
    float g13w = tex2(ta, 0x13c0).Load(xy).w;
    const bool fz = c94w.w > 0.0f;
    float sgl = g13w;
    if (wdepth <= 0.0f) {
        Raw s2c = raw_view(ta, A_SSRCB);
        uint hw = ld1(s2c, 0x1c0);
        float h0 = f16tof32(hw), ri = rcp(f16tof32(hw >> 16) - h0);
        ri = isinf(ri) ? abs(ri) : ri;
        float t = min(1.0f, max(-(ri * h0), 0.0f));
        t = min(asfloat(0x3f666666u), (ldf(s2c, 0x1ac) * t) + (1.0f - g13w));
        sgl = 1.0f - t;
    }
    float rr = mad(sgl - rough0, smask, rough0);
#else
    float4 f634 = ldf4(fr, 0x634);
    float rr = saturate(rough0 + f634.x);
    rr = mad(f634.z, f634.y - rr, rr);
#endif
    float vinv = rsqrt(mad(r2, r2, mad(r0, r0, r1 * r1)));
    const float3 Vr = float3(vinv * r0, vinv * r1, vinv * r2);
    const float f90 = saturate(mad(16.5f, F0.z, mad(16.5f, F0.x, 16.5f * F0.y)));
    float t35 = Vr.y * N.y;
    float dvn = 2.0f * mad(Vr.z, N.z, mad(Vr.x, N.x, t35));
    float nvneg = mad(-Vr.z, N.z, mad(-Vr.x, N.x, -t35));
    const float3 R = float3(mad(vinv, r0, -(dvn * N.x)), mad(vinv, r1, -(dvn * N.y)), mad(vinv, r2, -(dvn * N.z)));
    const float nv = max(asfloat(0x38d1b717u), abs(nvneg));
    if (wdepth > 0.0f) {
        float3 s = sqrt(F0);
        float3 r = saturate(mad(asfloat(0x40151eb8u), s, asfloat(0xbea8f5c4u)) * rcp(mad(asfloat(0xbea8f5c4u), s, asfloat(0x40151eb8u))));
        F0 = r * r;
    }
    Raw lcb = cb_view(ta, A_LIGHTCB);
    float desat = 0.0f;
    if (matid != 0xffffu) {
        if (((ld1(mb, mat_row(ta, matid) * 32u + 4u) >> 2) & 1u) == 1u) desat = ldf(lcb, 0x1ec);
    }
    float2 lc1d8 = asfloat(ld2(lcb, 0x1d8));
    m41 = max(m41, tex2(ta, 0x1400).Load(xy).x);

    // ---- caustics (0xa88-0x146c) ----
    float causA = 0.0f, causB = 0.0f;
    if (!(lc1d8.y <= 0.0f && lc1d8.x <= 0.0f)) {
        uint4 g = asuint(tex2(tb, B_CAUSHALF).GatherRed(s_clamp_lin, float2((fx + 1.0f) * c44.z, (fy + 1.0f) * c44.w)));
        const float k31 = asfloat(0x3d042108u), k63 = asfloat(0x3c820821u);
        float4 f6 = saturate(float4((g >> 6) & 31u) * k31);
        float4 f11 = saturate(float4((g >> 11) & 31u) * k31);
        if (any(f6 > 0.0f) || any(f11 > 0.0f)) {
            Texture2D<float4> td = tex2(ta, 0xdc0);
            uint mx = uint(c44.x - 1.0f), my = uint(c44.y - 1.0f);
            uint bx = x & ~1u, by = y & ~1u;
            uint x0 = min(mx, bx), x1 = min(mx, bx + 2u), y0 = min(my, by), y1 = min(my, by + 2u);
            float d11 = td.Load(int3(x1, y1, 0)).x, d00 = td.Load(int3(x0, y0, 0)).x;
            float d01 = td.Load(int3(x0, y1, 0)).x, d10 = td.Load(int3(x1, y0, 0)).x;
            float thr = 0.125f * max(asfloat(0x3727c5acu), lin);
            float hx = frac(0.5f * fx), hy = frac(0.5f * fy);
            float omx = 1.0f - hx, omy = 1.0f - hy;
            float w11 = (hy * hx) * (abs(mad(dnf, rcp(mad(dfn, d11, c2c.z)), -lin)) < thr ? 1.0f : 0.0f);
            float w00 = (omy * omx) * (abs(mad(dnf, rcp(mad(dfn, d00, c2c.z)), -lin)) < thr ? 1.0f : 0.0f);
            float v01 = abs(mad(dnf, rcp(mad(dfn, d01, c2c.z)), -lin)) < thr ? 1.0f : 0.0f;
            float v10 = abs(mad(dnf, rcp(mad(dfn, d10, c2c.z)), -lin)) < thr ? 1.0f : 0.0f;
            float w01 = (omx * hy) * v01, w10 = (omy * hx) * v10;
            float wsum = mad(omx * hy, v01, w11) + mad(omy * hx, v10, w00);
            float4 q = saturate(float4(g & 63u) * k63);
            float qa = mad(q.z, w10, mad(q.w, w00, mad(q.x, w01, q.y * w11)));
            float aa = mad(f6.z, w10, mad(f6.w, w00, mad(f6.x, w01, f6.y * w11)));
            float ba = mad(f11.z, w10, mad(f11.w, w00, mad(f11.x, w01, f11.y * w11)));
            float inv = rcp(wsum);
            float dc = saturate(qa * inv);
            float om = saturate(mad(-qa, inv, 1.0f));
            float ca = saturate(aa * inv), cbv = saturate(ba * inv);
            float2 lc1e4 = asfloat(ld2(lcb, 0x1e4));
            float t = dc + asfloat(0x3e4ccccdu);
            float e = mad(rcp(t * t), asfloat(0x3d23d70au), asfloat(0xbcea4a8cu)) - om;
            causA = (lc1d8.x * ca) * mad(lc1e4.y, e, om);
            causB = lc1d8.y * (om * cbv);
            if (causA > 0.0f || causB > 0.0f) {
                float wz = P.z - wc.z;
                float azn = saturate((abs(N.z) + -0.5f) * 2.0f);
                float ez = exp2(mad(-lc1e4.x, dc, -0.5f)) * wz;
                uint fidx = ld1(fr, 0x5f0);
                float tm = ldf(fr, 0x608);
                float fo = float(fidx & 63u) * asfloat(0x40b2d2d8u);
                float axn = saturate((abs(N.x) + -0.5f) * 2.0f);
                float n = mad(asfloat(0x3d897143u), fo + fx, asfloat(0x3bbf4590u) * (fo + fy));
                float ayn = saturate((abs(N.y) + -0.5f) * 2.0f);
                float w75c = ldf(wat, 0x75c);
                float4 w764 = ldf4(wat, 0x764);
                n = frac(asfloat(0x4253ee82u) * frac(n));
                float sxy = axn + ayn;
                n = (sxy + azn) * n;
                float toff = asfloat(0x3cc391d1u) * tm;
                bool cB2 = n < axn;
                bool cA2 = n < sxy || cB2;
                float cu = cA2 ? ez : pwy;
                float cv = cB2 ? pwy : pwx;
                float sacc0 = ldf(wat, 0xacc);
                float k = w764.x;
                float2 n2 = tex2(ta, 0xa80).SampleLevel(s_wrap_tri, float2((k * cv) * 0.075f, mad(k, cu, toff) * 0.075f), 0).yz;
                float lod = max(0.0f, log2(mad(sacc0 * dc, w764.z, 1.0f)));
                Texture2D<float4> t155 = tex2(ta, 0x1360);
                float c1 = t155.SampleLevel(s_wrap_tri, float2((mad(k, cv, 0.5f) - toff) - n2.x, mad(k, cu, 0.5f) - n2.y), lod).z;
                float c2 = t155.SampleLevel(s_wrap_tri, float2(mad(k, cv, toff) + n2.x, mad(k, cu, n2.y)), lod).z;
                float ci = w75c * ((c1 + c2) * 0.5f);
                causB = ci * causB;
                causA = ci * causA;
            }
        }
    }

    // ---- caustic light (0x1470-0x1588) ----
    float3 dacc = 0.0f, tacc = 0.0f, sacc = 0.0f; // tacc is scaled by sss once after the loop
#ifdef TL_SUN
    #include "tl_pbr_sun.hlsli"
#endif
    if (causA > 0.0f) {
        float wz = max(0.0f, P.z - wc.z);
        float u = exp2(0.25f * log2(asfloat(0x3903126fu) * wz));
        Texture1D<float4> t153 = ResourceDescriptorHeap[view_slot(ta, 0x1320)];
        float3 lut = t153.SampleLevel(s_clamp_lin, u, 0).xyz;
        Raw sun = raw_view(ta, A_SUNCB);
        float s2 = ldf(sun, 0x54);
        Raw vw = raw_view(tb, B_VIEW);
        float4 v110 = ldf4(vw, 0x110), v12c = ldf4(vw, 0x12c);
        float c = KPI * causA;
        float tz = v110.z - (v110.z + v110.z);
        float dl = saturate(mad(-tz, N.z, mad(-v110.x, N.x, -v110.y * N.y)));
        float om = 1.0f - abs(0.0f - tz);
        c = c * dl;
        float o2 = om * om;
        o2 = o2 * o2;
        c = (asfloat(0x3ca3d70au) + (asfloat(0x3f7ae148u) * om) * o2) * c;
        dacc = mad(float3((s2 * v12c.x) * lut.x, (s2 * v12c.y) * lut.y, (s2 * v12c.z) * lut.z), c, dacc);
    }

    // ---- clustered lights (0x158c-0x39fc) ----
    Raw lr = raw_view(ta, A_LIGHTS);
    Texture3D<uint4> tcl = ResourceDescriptorHeap[view_slot(tb, B_CLUSTERS)];
    const uint cx = uint(0.125f * (0.5f + fx)), cy = uint(0.125f * (0.5f + fy));
    uint w0 = tcl.Load(int4(cx, cy, 0, 0)).x;
    if (w0 != 0xffffffffu) {
        uint lo = WaveActiveMin(w0 & 0xffffu), hi = WaveActiveMax(w0 >> 16);
        for (uint wi = lo; wi <= hi; ++wi) {
            uint m = tcl.Load(int4(cx, cy, wi + 1u, 0)).x;
            uint mask = WaveActiveBitOr(m);
            while (mask != 0u) {
                uint b = firstbitlow(mask);
                mask &= mask - 1u;
                if ((m & (1u << b)) == 0u) continue;
                uint L = b + (wi << 5);
                uint rb = L << 9;
                #include "tl_pbr_light.hlsli"
            }
            if (wi == 0xffffffffu) break;
        }
    }

    // ---- image-based terms (0x3a00-0x3cdc) ----
    // Values the loop does not read are loaded again here rather than kept through it.
#ifdef TL_SHEEN
    const int3 xq = int3(int(0.5f + fx), int(0.5f + fy), 0); // x and y are not kept through the loop
#else
    const int3 xq = xy;
#endif
    g73 = tex2(ta, 0x920).Load(xq, int2(0, 0));
    g125 = tex2(ta, 0xfa0).Load(xq, int2(0, 0)).zw;
    const uint matid2 = (uint(255.0f * g125.y) << 8) | uint(255.0f * g125.x);
#ifdef TL_SHEEN
    {
        // ta >> 31 is 0: the camera terms are read and made again here rather than kept through the loop
        const float4 c2cq = ldf4(cam, 0x2cu + ((ta >> 31) << 4));
        lin = (c2cq.w * c2cq.z) * rcp(mad(c2cq.w - c2cq.z, abs(tex2(ta, 0xf80).Load(xq, int2(0, 0)).x), c2cq.z));
    }
#else
    lin = dnf * rcp(mad(dfn, abs(tex2(ta, 0xf80).Load(xq, int2(0, 0)).x), c2c.z));
#endif
    pwx = P.x - wc.x;
    float2 c4c = asfloat(ld2(cam, 0x4c));
    Raw ex = raw_view(ta, A_EXPO);
    float2 expo = asfloat(ld2(ex, 0));
    float2 uvh = float2(c4c.x * (0.5f + fx), c4c.y * (0.5f + fy));
    float3 lut = tex2(ta, 0x1080).SampleLevel(s_clamp_tri, float2(nv, rr), 0).xyz;
    float3 gi = tex2(ta, 0x720).SampleLevel(s_clamp_point, uvh, 0).xyz;
    float3 sp = tex2(ta, 0xfc0).SampleLevel(s_clamp_lin, uvh, 0).xyz;
    float3 fdiff = f90 - F0;
    float il_ = rcp(lut.y) + -1.0f;
#ifdef TL_SHEEN
    // (0x4508-0x47c8) The cloth's environment: with a sheen colour the specular reads 0x640 and the sheen 0x720,
    // without one the other way round; both scaled down by the sheen's albedo.
    float3 g50 = tex2(ta, 0x640).SampleLevel(s_clamp_point, uvh, 0).xyz;
    const int3 xyp = int3(xq.xy, int(asuint(0.5f + fx) >> 31)); // the reads before the loop are not reused
    const Cloth clp = cloth(ta, xyp);
    const float3 shc = clp.shc;
    float3 sss = sss_profile(ta, g73);
    if (fz && clp.s44 > 0.0f) sss = sss * clp.w42;
    const float shm = max(max(shc.x, shc.y), shc.z);
    const float dfgB = tex2(ta, 0x1080).SampleLevel(s_clamp_tri, float2(nv, 1.0f - tex2(ta, 0x1240).Load(xyp).x), 0).w;
    const bool hasSh = shc.x > 0.0f || shc.y > 0.0f || shc.z > 0.0f;
    float3 e1 = hasSh ? g50 : gi, e2 = hasSh ? gi : g50;
    float3 espc = mad(lut.x, fdiff, lut.y * F0);
    float3 gg = expo.x * e1;
    float glum = mad(asfloat(0x3d93a92au), gg.z, mad(asfloat(0x3e59999au), gg.x, asfloat(0x3f372474u) * gg.y));
    gg = mad(mad(e1, -expo.x, glum), desat, gg);
    float3 gg2 = expo.x * e2;
    float glum2 = mad(asfloat(0x3d93a92au), gg2.z, mad(asfloat(0x3e59999au), gg2.x, asfloat(0x3f372474u) * gg2.y));
    gg2 = mad(mad(e2, -expo.x, glum2), desat, gg2);
    float sbase = max(0.0f, mad(-shm, dfgB, 1.0f));
    float3 amb = (expo.x * (((1.0f - espc) * lut.z) * sp)) * sbase;
    float3 env = mad(dfgB * shc, gg2, ((mad(il_, F0, 1.0f) * espc) * gg) * sbase);
#else
    float3 gg = expo.x * gi;
    float glum = mad(asfloat(0x3d93a92au), gg.z, mad(asfloat(0x3e59999au), gg.x, asfloat(0x3f372474u) * gg.y));
    float3 tdif = mad(-lut.x, fdiff, mad(-lut.y, F0, 1.0f)) * lut.z;
    float3 espc = mad(lut.x, fdiff, lut.y * F0);
    float3 gd = mad(gi, -expo.x, glum);
    float3 amb = expo.x * (tdif * sp);
    gg = mad(gd, desat, gg);
    float3 env = (mad(il_, F0, 1.0f) * espc) * gg;
#endif
    uint fogsel = (stencil & 3u) == 1u ? 1u : 0u;
    if (!inmask) fogsel |= (ld1(mb, mat_row(ta, matid2) * 32u + 4u) >> 1) & 1u;
    if (fogsel != 0u) {
        Raw fg = raw_view(ta, A_FOG);
        float4 f90_ = ldf4(fg, 0x90), fa4 = ldf4(fg, 0xa4), f00 = ldf4(fg, 0);
        float f18 = ldf(fg, 0x18);
        float pw = exp2(f90_.w * log2(saturate(1.0f - nv)));
        float tt3 = saturate(lin * rcp(f90_.x));
        float nz = saturate(fa4.z + N.z);
        tt3 = mad(f90_.z - f90_.y, tt3, f90_.y);
        pw = mad(fa4.y - fa4.x, pw, fa4.x);
        pw = f18 * ((nz * tt3) * pw);
        float3 kf = f00.xyz * pw;
        amb = mad(kf, amb, amb);
        env = mad(kf, env, env);
    }
    Raw ssr = raw_view(ta, A_SSRCB);
    float s14 = ldf(ssr, 0x228);
    float3 dsum = mad(amb, causB, amb + dacc);
    float3 ssum = env + sacc;
    if (!((stencil & 7u) == 6u || s14 <= 0.0f)) {
        float2 dimB = float2(ld2(lcb, 0x210));
        uint2 tc = uint2(dimB.x * uvh.x, dimB.y * uvh.y);
        float3 bn = mad(tex2(ta, 0x10c0).Load(int3(tc, 0)).xyz, 2.0f, -1.0f);
        float bl2 = mad(bn.z, bn.z, mad(bn.x, bn.x, bn.y * bn.y));
        float bl = saturate(sqrt(bl2));
        if (bl < 1.0f && bl2 > 0.0f) {
            float4 l44 = ldf4(lcb, 0x44);
            float ibl = rcp(max(asfloat(0x38d1b717u), bl));
            float ib = rsqrt(bl2);
            float3 bd = float3(mad(mad(-ib, bn.x, N.x), bl, ib * bn.x), mad(mad(-ib, bn.y, N.y), bl, ib * bn.y), mad(mad(-ib, bn.z, N.z), bl, ib * bn.z));
            bd *= rsqrt(mad(bd.z, bd.z, mad(bd.x, bd.x, bd.y * bd.y)));
            float rmx = max(asfloat(0x3dcccccdu), rr);
            float dd_ = rmx - bl;
#ifdef TL_SHEEN
            const float vinvq = asfloat(asuint(vinv) | (asuint(0.5f + fx) >> 31));
            const float3 Vq = float3(vinvq * r0, vinvq * r1, vinvq * r2);
            const float dvnq = 2.0f * mad(Vq.z, N.z, mad(Vq.x, N.x, Vq.y * N.y));
            const float3 Rq = float3(mad(vinvq, r0, -(dvnq * N.x)), mad(vinvq, r1, -(dvnq * N.y)), mad(vinvq, r2, -(dvnq * N.z)));
            float dr = mad(bd.z, Rq.z, mad(bd.x, Rq.x, bd.y * Rq.y)) * ibl;
#else
            float dr = mad(bd.z, R.z, mad(bd.x, R.x, bd.y * R.y)) * ibl;
#endif
            float pa = asfloat(0x40490fdbu) * abs(dd_);
            float ids = rcp(l44.z - l44.y);
            ids = isinf(ids) ? abs(ids) : ids;
            float pb = mad(asfloat(0x40490fdbu), rmx + bl, -pa);
            float k8 = mad(abs(dd_), asfloat(0xc0490fdbu), asfloat(0x3fc90fdbu));
            k8 = mad(mad(dr * dr, asfloat(0xbf32b8b7u), asfloat(0xbf5f66e8u)), dr, k8);
            k8 = saturate(mad(-k8, rcp(pb), 1.0f));
            k8 = saturate(ids * (k8 - l44.y));
            k8 = mad(max(0.0f, mad(-l44.x, rr, s14)), k8 + -1.0f, 1.0f);
            ssum = k8 * ssum;
        }
    }
    float3 outc = ssum + sss * tacc;
    if (!inmask) {
        float s4_ = ldf(lcb, 0x1ec);
        uint row = mat_row(ta, matid2);
        uint w4 = ld1(mb, row * 32u + 4u);
        float rim = (1.0f - s4_) * (ub(w4, 3) * K255);
        if (asuint(rim) != 0u) {
            float w20 = ldf(mb, row * 32u + 20u);
            float3 rc = asfloat(ld4(lcb, (((w4 >> 2) & 14u) + 14u) * 16u).xyz);
            float tm = ldf(fr, 0x608);
            float4 lb0 = ldf4(lcb, 0xb0), ld0 = ldf4(lcb, 0xd0);
            float sd = mad(ld0.x, lin, ld0.y);
            float ph = (lb0.x * tm) + (w20 + pwx);
            float frc = mad(ph, 0.15915494f, -trunc(0.15915494f * ph));
            float sn = sin(frc * 6.28318548f);
            float pls = abs(sn) * rcp(max(asfloat(0x3c23d70au), mad(abs(sn), 1.0f - ld0.z, ld0.z)));
            float dl = mad(asfloat(0x3d93a92au), dsum.z, mad(asfloat(0x3e59999au), dsum.x, asfloat(0x3f372474u) * dsum.y));
            float smo = saturate((sd * sd) * mad(-2.0f, sd, 3.0f));
            float3 rcm = (((rc * rim) * pls) * smo) * lb0.w;
            outc = mad(rcm, max(asfloat(0x3e4ccccdu), dl), outc);
        }
    }

    // ---- output (0x40b0-0x41e0) ----
    float l40 = ldf(lcb, 0x40);
    float dl2 = mad(asfloat(0x3d93a92au), dsum.z, mad(asfloat(0x3e59999au), dsum.x, asfloat(0x3f372474u) * dsum.y));
    float3 so = expo.y * outc;
    dsum = mad(dl2 - dsum, desat, dsum);
    float3 Dd = expo.y * dsum;
    float4 rt0;
#ifdef TL_SHEEN
    rt0.x = mad(expo.y, outc.x, Dd.x * g73.x);
    rt0.y = mad(expo.y, outc.y, Dd.y * g73.y);
    rt0.z = mad(expo.y, outc.z, Dd.z * g73.z);
#else
    rt0.x = mad(Dd.x, g73.x, so.x);
    rt0.y = mad(Dd.y, g73.y, so.y);
    rt0.z = mad(Dd.z, g73.z, so.z);
#endif
    float3 sa2 = mad(l40, Dd, so);
    rt0.w = mad(asfloat(0x3d93a92au), sa2.z, mad(asfloat(0x3e59999au), sa2.x, asfloat(0x3f372474u) * sa2.y));
    uint hx = f16_rne(min(65504.0f, Dd.x)), hy = f16_rne(min(65504.0f, Dd.y)), hz = f16_rne(min(65504.0f, Dd.z));
    PSOut o;
    o.rt0 = rt0;
    o.rt1 = ((hy << 7) & 0x3ff000u) | ((hx << 17) & 0xffc00000u) | ((hz >> 3) & 0xffcu);
    return o;
}
