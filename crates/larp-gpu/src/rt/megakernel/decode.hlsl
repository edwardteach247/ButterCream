// Batched megakernel for packed console index format 53 -> R16_UINT (`V3-6.2`).
// Precompiled at build time to SM 6.6 DXIL (`cs_6_6`) by `crates/larp-gpu/build.rs`.

cbuffer C : register(b0) { uint item_count; uint pad0; uint pad1; uint pad2; };
ByteAddressBuffer items : register(t0);
ByteAddressBuffer ib : register(t1);
RWByteAddressBuffer outb : register(u0);

uint u16at(uint o, uint bias, uint src_bytes) {
    if (o + 2u > src_bytes) return 0u;
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}

uint3 corners(uint t, uint triangles, uint bias, uint limit, uint first, uint words, uint blocks, uint swap, uint src_bytes) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    if (first + 4u * t + 4u > src_bytes) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint mid = tri >> 21;
    if (mid >= blocks || 12u + 16u * mid + 8u > src_bytes) return uint3(0u, 0u, 0u);
    uint2 rec = ib.Load2(bias + 12u + 16u * mid);
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = first + 4u * words;
    if (at > src_bytes) return uint3(0u, 0u, 0u);
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint3 v = uint3(
        u16at(at + 2u * (base + c0), bias, src_bytes),
        u16at(at + 2u * (base + c1), bias, src_bytes),
        u16at(at + 2u * (base + c2), bias, src_bytes)
    );
    if (limit != 0u && (v.x >= limit || v.y >= limit || v.z >= limit)) return uint3(0u, 0u, 0u);
    return v;
}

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
    uint triangles = w0.x;
    uint mode = w0.y;
    uint bias = w0.z;
    uint limit = w0.w;
    uint dst_offset = w1.x;
    uint p = (g - w1.y) * 64u + tid.x;
    if (2u * p >= triangles) return;
    uint swap = mode >> 31;
    uint src_bytes = mode & 0x7FFFFFFCu;
    if (src_bytes < 12u) {
        outb.Store3(dst_offset + 12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    if (blocks == 0u || words > 0x1FFFFFFFu) {
        outb.Store3(dst_offset + 12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint first = 12u + 16u * blocks;
    if (first > src_bytes) {
        outb.Store3(dst_offset + 12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint3 a = corners(2u * p, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    uint3 b = corners(2u * p + 1u, triangles, bias, limit, first, words, blocks, swap, src_bytes);
    outb.Store3(dst_offset + 12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
