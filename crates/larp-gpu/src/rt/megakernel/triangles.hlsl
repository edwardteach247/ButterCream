// Batched megakernel for BLAS triangle position pool copies (`V3-6.2`, vectorized
// `Load2`/`Load3`, constant reciprocals, loop-hoisted 3x4 transform).
// Precompiled at build time to SM 6.6 DXIL (`cs_6_6`) by `crates/larp-gpu/build.rs`.

cbuffer C : register(b0) { uint item_count; uint pad0; uint pad1; uint pad2; };
ByteAddressBuffer items : register(t0);
ByteAddressBuffer vb : register(t1);
ByteAddressBuffer ib : register(t2);
ByteAddressBuffer tf : register(t3);
RWByteAddressBuffer outb : register(u0);

uint byte_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }
uint3 halves3(uint a) {
    uint2 w = vb.Load2(a & ~3u);
    if ((a & 2u) == 0u) return uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu);
    return uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
}
uint2 halves2(uint a) {
    if ((a & 2u) == 0u) { uint w = vb.Load(a); return uint2(w & 0xFFFFu, w >> 16u); }
    uint2 w = vb.Load2(a & ~3u);
    return uint2(w.x >> 16u, w.y & 0xFFFFu);
}
uint3 bytes3(uint a) {
    uint r = a & 3u;
    if (r <= 1u) {
        uint w = vb.Load(a & ~3u) >> (r * 8u);
        return uint3(w & 0xFFu, (w >> 8u) & 0xFFu, (w >> 16u) & 0xFFu);
    }
    return uint3(byte_at(a), byte_at(a + 1u), byte_at(a + 2u));
}
float unorm16(uint h) { return float(h) * (1.0 / 65535.0); }
float snorm16(uint h) { return max(float(asint(h << 16u) >> 16) * (1.0 / 32767.0), -1.0); }
float unorm8(uint b) { return float(b) * (1.0 / 255.0); }
float snorm8(uint b) { return max(float(asint(b << 24u) >> 24) * (1.0 / 127.0), -1.0); }

float3 vertex_at(uint v, uint format, uint stride, uint vertices, uint vbias) {
    uint a = vbias + stride * min(v, vertices - 1u);
    if (format == 6u) return asfloat(vb.Load3(a));
    if (format == 10u) return f16tof32(halves3(a));
    if (format == 34u) return float3(f16tof32(halves2(a)), 0.0);
    if (format == 13u) { uint3 h = halves3(a); return float3(snorm16(h.x), snorm16(h.y), snorm16(h.z)); }
    if (format == 37u) { uint2 h = halves2(a); return float3(snorm16(h.x), snorm16(h.y), 0.0); }
    if (format == 11u) { uint3 h = halves3(a); return float3(unorm16(h.x), unorm16(h.y), unorm16(h.z)); }
    if (format == 35u) { uint2 h = halves2(a); return float3(unorm16(h.x), unorm16(h.y), 0.0); }
    if (format == 24u) {
        uint w = vb.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) * (1.0 / 1023.0);
    }
    if (format == 28u) { uint3 b = bytes3(a); return float3(unorm8(b.x), unorm8(b.y), unorm8(b.z)); }
    if (format == 31u) { uint3 b = bytes3(a); return float3(snorm8(b.x), snorm8(b.y), snorm8(b.z)); }
    if (format == 49u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), 0.0);
    if (format == 51u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), 0.0);
    return float3(0.0, 0.0, 0.0);
}

uint3 tri_indices(uint t, uint index_size, uint ibias) {
    uint k = 3u * t;
    if (index_size == 0u) return uint3(k, k + 1u, k + 2u);
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        uint2 w = ib.Load2(a & ~3u);
        if ((a & 2u) == 0u) return uint3(w.x & 0xFFFFu, w.x >> 16u, w.y & 0xFFFFu);
        return uint3(w.x >> 16u, w.y & 0xFFFFu, w.y >> 16u);
    }
    return ib.Load3(ibias + 4u * k);
}

float3 placed(float3 p, uint transform, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    if (item_count == 0u) return;
    uint g = gid.x;
    uint lo = 0u;
    uint hi = item_count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        uint end_g = items.Load(64u * mid + 56u);
        if (g < end_g) hi = mid; else lo = mid + 1u;
    }
    uint4 w0 = items.Load4(64u * lo);
    uint4 w1 = items.Load4(64u * lo + 16u);
    uint4 w2 = items.Load4(64u * lo + 32u);
    uint4 w3 = items.Load4(64u * lo + 48u);
    if (g >= w3.z) return;
    uint triangles = w0.x;
    uint first = w0.y;
    uint geometry = w0.z;
    uint geometries = w0.w;
    uint format = w1.x;
    uint stride = w1.y;
    uint vertices = w1.z;
    uint vbias = w1.w;
    uint index_size = w2.x;
    uint ibias = w2.y;
    uint transform = w2.z;
    uint tbias = w2.w;
    uint uav_offset = w3.x;
    uint local_tid = (g - w3.y) * 64u + tid.x;
    uint threads = w3.w;

    if (local_tid == 0u) {
        if (geometry == 0u) outb.Store(uav_offset, geometries);
        outb.Store(uav_offset + 4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(uav_offset + 8u + 4u * geometry, first + triangles);
    }
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    uint area = uav_offset + 4u * (geometries + 2u);
    for (uint t = local_tid; t < triangles; t += threads) {
        uint3 idx = tri_indices(t, index_size, ibias);
        float3 p0 = placed(vertex_at(idx.x, format, stride, vertices, vbias), transform, r0, r1, r2);
        float3 p1 = placed(vertex_at(idx.y, format, stride, vertices, vbias), transform, r0, r1, r2);
        float3 p2 = placed(vertex_at(idx.z, format, stride, vertices, vbias), transform, r0, r1, r2);
        uint at = area + 36u * (first + t);
        outb.Store3(at, asuint(p0));
        outb.Store3(at + 12u, asuint(p1));
        outb.Store3(at + 24u, asuint(p2));
    }
}
