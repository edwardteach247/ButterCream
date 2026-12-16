// sun_leaf_alpha.hlsli: an alpha test for the sun's shadow rays that the console code does not have, used
// by the replacements of the twenty RTShadowTrace32HQ / RTShadowTrace32TemporalHQ programs (the sun's
// ray-traced shadows above the title's own setting).
//
// What the console does (every candidate body of those programs; the reading is in the note above
// candidate_decision in e8c962358d862e3f.compute.hlsl): for a non-opaque candidate with the hit record
// r = (instance +52 & 0x3FFF) + the triangle's geometry index of the 116-byte records R,
// - R[r] +4 bit 5 set: the material's texture at a UV made from the candidate's world position decides;
// - else R[r] & 7 == 3: the candidate commits, the whole triangle;
// - else it is rejected.
// No body reads the triangle's own texture coordinates, so a leaf card of the second kind shadows as its
// whole triangles. The local lights' programs do read them (trace_shadow_rays.hlsli, alpha test 1).
//
// What this adds: sun_leaf_alpha() is called where a body takes the second path and has found
// R[r] & 7 == 3, and the candidate commits only if it also passes. It is alpha test 1 of
// shadow_rays_body_at() in trace_shadow_rays.hlsli on the same record, with the same reads:
// - no test, the console's commit stands, where R[r] & 0x3C000 is not 0 or R[r] +84 (the threshold) is
//   not above 0: the cases in which that body runs no alpha test either;
// - the triangle's three vertices from the buffer at R[r] +12 by the candidate's primitive index (the
//   primitive's word: three 7-bit places in its cluster's list of 16-bit vertex numbers), their order
//   by R[r] +4 bit 6;
// - each vertex's UV from the buffer at R[r] +16: its stream word +12 gives the kind (2: two floats;
//   else two signed 16-bit fractions times the scale at +124), the stride and the first byte;
// - the UV at the candidate's barycentrics, times and plus R[r] +68..+83, into the texture at R[r] +52;
//   the candidate passes where its alpha (channel 4) is at least R[r] +84.
// So far the test can only take shadow away from a triangle the console shadows whole.
//
// What this adds for the third path: in the twenty programs the same test also decides a candidate of any
// other kind (R[r] & 7 != 3), which the console's body rejects, where the test is one the local lights'
// body would make (R[r] & 0x3C000 is 0 and R[r] +84 is above 0): such a candidate commits where its alpha
// passes. That adds shadow the console's sun code does not cast: a cut-out that is not of kind 3 shadows
// by its alpha, as it does from a local light. A candidate of another kind for which no test is made
// stays rejected (the local lights' body commits it whole where R[r] +84 is not above 0; that is not
// taken over: a see-through triangle without a test would shadow as a solid one). The first path is
// untouched.
//
// Which see-through hits the third path counts: those the game's own alpha pass counts (3d121c93c7f9a057,
// GatherAlphaVBuffer, the candidate body of its site 1, which traces with no culling): a hit on the
// triangle's front face unless R[r] bit 9 is set, one on its back face only where bit 8 is set and bit 9 is
// not. Bit 8 is the material's two-sidedness. Counted in play (RTX 4090, RT sun shadows Ultra), 99% or more
// of the third path's commits on a grating and on a fence grating had it set, and 99.5% or more of those on
// a road marking had it clear (each looked at alone, then the fence with a marking beside it). A decal's
// front faces out from the surface it lies on, so the sun's ray from that surface meets its back: a
// one-sided decal no longer shadows the road under it, and a two-sided cut-out (a fence, a grating) shadows
// from either side as before. The candidate's face comes from the program's loop (sun_note_front, in its
// test before the site's body).
//
// Departures from trace_shadow_rays.hlsli's test, all ours:
// - the texture's level is 0. The local lights' level rises with the ray's t by a factor of their pass
//   (ShadowRaysPass.lod_scale), which the sun's programs do not have;
// - the sampler is the body's own (the one of its first path), and the UV is taken into 0..1 before the
//   sample, as the local lights' sampler would repeat it: the body's sampler words are not read;
// - alpha test 2 (R[r] bit 18: a second texture through a palette of the local lights' pass, table
//   slot 0 +0x1C0) is not made: where the sun's pass has that palette is not read, so such a candidate
//   is decided by test 1 alone.
// Not established: that every record that reaches the test names buffers and a texture as the local
// lights' body expects (it makes the same reads for any record that passes the two conditions above,
// whatever its low bits, but its rays take instances by another mask, 0xD5, than the sun's, 0xE5 near
// and 0xA0 far); what the kinds other than 3 are, and so what now shadows that did not; nothing here was
// run on a card.
//
// Needs, from the file that includes it: view_heap_layout.hlsli (NULL_SLOT, TITLE_LIMIT) and
// `view_shifts`, the program's t253 space1. It binds nothing of its own: the heap views are read as
// the bodies already read them (README "Descriptors"), buffers raw, and the sampler is the body's.

#ifndef LARP_SUN_LEAF_ALPHA_INCLUDED
#define LARP_SUN_LEAF_ALPHA_INCLUDED

// The face of the candidate the program's loop is testing (RayQuery CandidateTriangleFrontFace), noted in its
// test before the site's body runs; read by the third path (sun_alpha_commits).
static bool sun_cand_front = true;

bool sun_note_front(bool front)
{
    sun_cand_front = front;
    return true;
}

ByteAddressBuffer sun_leaf_raw(uint i) { ByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
Texture2D<float4> sun_leaf_tex(uint i) { Texture2D<float4> r = ResourceDescriptorHeap[i]; return r; }

// A byte offset through the raw view with hoisted shift `shift`: plus the bytes the view begins before the
// console's (t253), except where the sum passes 2^32 (shifted_by() of trace_shadow_rays.hlsli).
uint sun_leaf_shift(uint slot)
{
    return view_shifts.Load<uint>(min(slot, 2097151u) * 4u);
}

uint sun_leaf_off(uint shift, uint off)
{
    uint clamped = (min(off, 2147483584u) >> 2u) * 4u;
    uint b = clamped + shift;
    return b < shift ? clamped : b;
}

// A view heap slot from a record's word: its low 27 bits, kept inside the title's slots (TITLE_LIMIT < NULL_SLOT).
uint sun_leaf_slot(uint word)
{
    return resolve_virt_slot(word & 0x07FFFFFFu);
}

// One of the 16-bit vertex numbers of a cluster's list, at byte `at` of the already-bound geometry buffer.
uint sun_leaf_vertex(ByteAddressBuffer geoBuf, uint geoShift, uint at)
{
    uint w = geoBuf.Load<uint>(sun_leaf_off(geoShift, 2147483644u & at));
    return (1u == (1u & (at >> 1u))) ? (w >> 16u) : (65535u & w);
}

// The UV of the vertex at byte `at` of the already-bound UV buffer: two floats, or two signed 16-bit fractions
// (not below -1) times `scale` (using constant reciprocal instead of 6 IEEE FP32 divisions).
float2 sun_leaf_uv(ByteAddressBuffer uvBuf, uint uvShift, uint at, bool floats, float scale)
{
    if (floats)
    {
        return asfloat(uvBuf.Load2(sun_leaf_off(uvShift, at)));
    }
    uint w = uvBuf.Load<uint>(sun_leaf_off(uvShift, at));
    const float INV_32767 = 1.0f / 32767.0f;
    float sx = max(float(int(w << 16u) >> 16) * INV_32767, -1.0f);
    float sy = max(float(int(w) >> 16) * INV_32767, -1.0f);
    return float2(scale * sx, scale * sy);
}

// Whether a candidate of the body's second or third path (R[r] +4 bit 5 clear) commits. `whole`: the
// console's own decision, R[r] & 7 == 3, which stands where no alpha test is made; where one is made the
// candidate commits where its triangle's alpha passes, whatever `whole` is. `records`: the view heap slot
// of R as the body has it; `at`: 116 r, the record's byte offset in R; `primitive` and `bary`: the
// candidate's primitive index and barycentrics; `s`: the body's sampler.
bool sun_alpha_commits(bool whole, uint records, uint at, uint primitive, float2 bary, SamplerState s)
{
    ByteAddressBuffer recBuf = sun_leaf_raw(records);
    uint recShift = sun_leaf_shift(records);
    uint kinds = recBuf.Load<uint>(sun_leaf_off(recShift, at));
    float threshold = asfloat(recBuf.Load<uint>(sun_leaf_off(recShift, at + 84u)));
    if ((0u != (245760u & kinds)) || !(0.0f < threshold))
    {
        return whole;
    }
    // The third path counts a see-through hit as the game's alpha pass does (header): never with R[r] bit 9,
    // and on the triangle's back face only where the material is two-sided (bit 8).
    if (!whole && ((0u != (512u & kinds)) || (!sun_cand_front && (0u == (256u & kinds)))))
    {
        return false;
    }
    // Batch-load R[r] +4..+16 in one Load4 (word +4 flags, +8 unused, +12 geometry slot, +16 uvs slot).
    uint4 rec4 = recBuf.Load4(sun_leaf_off(recShift, at + 4u));
    bool swapped = 1u == (1u & (rec4.x >> 6u));
    uint geometry = sun_leaf_slot(rec4.z);
    uint uvs = sun_leaf_slot(rec4.w);

    // The triangle's vertices: hoist geometry descriptor + shift once (1 NonUniform lookup instead of 8).
    ByteAddressBuffer geoBuf = sun_leaf_raw(NonUniformResourceIndex(geometry));
    uint geoShift = sun_leaf_shift(geometry);
    uint2 head = geoBuf.Load2(sun_leaf_off(geoShift, 0u));
    uint words = ((head.x << 4u) & 2097136u) | 12u;
    uint p = geoBuf.Load<uint>(sun_leaf_off(geoShift, (primitive << 2u) + words));
    uint cluster = 12u + (32752u & (p >> 17u));
    uint2 cl = geoBuf.Load2(sun_leaf_off(geoShift, cluster));
    uint list = (words + (head.y << 2u)) + ((((cl.x << 2u) & 65536u) | (65535u & cl.y)) << 1u);
    uint corner0 = sun_leaf_vertex(geoBuf, geoShift, list + (254u & (p << 1u)));
    uint corner1 = sun_leaf_vertex(geoBuf, geoShift, list + (254u & (p >> 6u)));
    uint corner2 = sun_leaf_vertex(geoBuf, geoShift, list + (254u & (p >> 13u)));

    // Their UVs: hoist UV descriptor + shift once (1 NonUniform lookup instead of 5..8).
    ByteAddressBuffer uvBuf = sun_leaf_raw(NonUniformResourceIndex(uvs));
    uint uvShift = sun_leaf_shift(uvs);
    uint stream = uvBuf.Load<uint>(sun_leaf_off(uvShift, 12u));
    bool floats = 2u == (15u & stream);
    uint stride = 60u & (stream >> 3u);
    uint first = 33554428u & (stream >> 7u);
    float scale = floats ? 0.0f : asfloat(uvBuf.Load<uint>(sun_leaf_off(uvShift, 124u)));
    uint c0 = swapped ? corner2 : corner0;
    uint c2 = swapped ? corner0 : corner2;
    float2 uv0 = sun_leaf_uv(uvBuf, uvShift, ((c0 & 0x00FFFFFFu) * stride) + first, floats, scale);
    float2 uv1 = sun_leaf_uv(uvBuf, uvShift, ((corner1 & 0x00FFFFFFu) * stride) + first, floats, scale);
    float2 uv2 = sun_leaf_uv(uvBuf, uvShift, ((c2 & 0x00FFFFFFu) * stride) + first, floats, scale);

    // The candidate's UV (weights 1 - bary.x - bary.y, bary.x, bary.y), through R[r] +68..+80 (one Load4).
    float w0 = 1.0f - bary.x - bary.y;
    float2 uv = uv0 * w0 + uv1 * bary.x + uv2 * bary.y;
    float4 fit = asfloat(recBuf.Load4(sun_leaf_off(recShift, at + 68u)));
    float2 t_uv = fit.xy * uv + fit.zw;
    uint image = sun_leaf_slot(recBuf.Load<uint>(sun_leaf_off(recShift, at + 52u)));
    float2 wrapped = frac(t_uv);
    float alpha = sun_leaf_tex(NonUniformResourceIndex(image)).SampleLevel(s, wrapped, 0.0f).w;
    return alpha >= threshold;
}

// The test for a candidate the console's body commits whole (R[r] & 7 == 3) and for no other: whether it
// passes its triangle's alpha test, or no test is made.
bool sun_leaf_alpha(uint records, uint at, uint primitive, float2 bary, SamplerState s)
{
    return sun_alpha_commits(true, records, at, primitive, bary, s);
}

#endif
