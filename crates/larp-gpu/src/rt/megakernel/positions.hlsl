// Batched megakernel for console quantised vertex format 16 -> R32G32B32_FLOAT (`V3-6.2`).
// Precompiled at build time to SM 6.6 DXIL (`cs_6_6`) by `crates/larp-gpu/build.rs`.

cbuffer C : register(b0) { uint item_count; uint pad0; uint pad1; uint pad2; };
ByteAddressBuffer items : register(t0);
ByteAddressBuffer vb : register(t1);
RWByteAddressBuffer outb : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    if (item_count == 0u) return;
    uint g = gid.x;
    uint lo = 0u;
    uint hi = item_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint end_g = items.Load(32u * mid + 24u);
        if (g < end_g) hi = mid; else lo = mid + 1u;
    }
    uint4 w0 = items.Load4(32u * lo);
    uint4 w1 = items.Load4(32u * lo + 16u);
    if (g >= w1.z) return;
    uint vertices = w0.x;
    uint stride = w0.y;
    uint bias = w0.z;
    uint sanitize = w0.w;
    uint dst_offset = w1.x;
    uint v = (g - w1.y) * 64u + tid.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 u = asuint(o);
    if (any((u & 0x7F800000u) == 0x7F800000u)) {
        u = uint3(0x7FC00000u, 0u, 0u);
    } else if (sanitize != 0u) {
        uint3 m = u & 0x7FFFFFFFu;
        if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
            u = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
        }
    }
    outb.Store3(dst_offset + 12u * v, u);
}
