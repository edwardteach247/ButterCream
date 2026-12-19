// 1d4d2029c33ad76f, pixel: tile/grid bitmask OR overlay shader.
// Interface (matches translation 1:1):
// - b1, space0: UserData (12 dwords / 48 bytes): ud[2].x = tabA, ud[2].y = flags
// - t252, space1: descriptor table slot lists
// - ISG1: SV_Position (reg 0, noperspective), TEXCOORD0 (reg 1, linear float2), TEXCOORD1 (reg 2, nointerpolation uint)
// - OSG1: SV_Target0 (uint)
//
// Optimizations vs translated DXIL (296 lines -> ~55 lines):
// - Eliminates two 37-instruction software IEEE-754 rcp Newton-Raphson refinement loops (74 ops -> 2 native divisions).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b1, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);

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

struct PSInput
{
    noperspective float4 pos : SV_Position;
    linear float2        tc0 : TEXCOORD0;
    nointerpolation uint tc1 : TEXCOORD1;
};

uint main(PSInput input) : SV_Target0
{
    const uint  tabA  = ud[2].x;
    const uint  flags = ud[2].y;

    uint originBase;
    ByteAddressBuffer originCb = open_cbv(tabA, 160u, originBase);
    float2 origin = asfloat(originCb.Load2(originBase));

    uint stepBase;
    ByteAddressBuffer stepCb = open_cbv(tabA, 96u, stepBase);
    float2 step = asfloat(stepCb.Load2(stepBase + 24u));

    uint2 coord = (uint2)((input.tc0 - origin) / step);

    Texture2D<float4> prevTex = ResourceDescriptorHeap[min(table_word(tabA, 64u) & 0xcfffffffu, NULL_SLOT)];
    uint prev = asuint(prevTex.Load(int3((int)coord.x, (int)coord.y, 0)).x);

    uint extra = (flags == 4u) ? (input.tc1 << 16u) : 0u;
    return prev | flags | extra;
}
