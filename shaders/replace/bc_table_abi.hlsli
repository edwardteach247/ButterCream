// ButterCreme-FullNative shared SM 6.6 host table & raw-shift ABI helpers.
// Matches ButterCreme's descriptor table slot list (t252, space1), per-slot raw view
// byte shift table (t253, space1), and dynamic 1M/2M view heap layout (view_heap_layout.hlsli).
#ifndef LARP_BC_TABLE_ABI_HLSLI
#define LARP_BC_TABLE_ABI_HLSLI

#include "view_heap_layout.hlsli"

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint BC_SHIFT_MAX_SLOT = 2097151u;
static const uint BC_RAW_MAX_OFFSET = 2147483584u;

uint bc_table_word(uint table_base, uint byte_off)
{
    return WaveReadLaneFirst(t_tables.Load(((table_base + byte_off) >> 5u) << 2u));
}

uint bc_view_slot(uint table_base, uint byte_off)
{
    return min(bc_table_word(table_base, byte_off), NULL_SLOT);
}

ByteAddressBuffer bc_open_cbv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = bc_table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

ByteAddressBuffer bc_open_raw_srv(uint table_base, uint byte_off, out uint base_off)
{
    uint w = bc_table_word(table_base, byte_off);
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? ((w << 4u) | ((w >> 26u) & 12u)) : WaveReadLaneFirst(t_shifts.Load(min(w, BC_SHIFT_MAX_SLOT) << 2u));
    return ResourceDescriptorHeap[min(hi ? HEAP_VIEW_SLOT : w, NULL_SLOT)];
}

RWByteAddressBuffer bc_open_raw_uav(uint table_base, uint byte_off, out uint base_off)
{
    uint w = bc_table_word(table_base, byte_off);
    base_off = WaveReadLaneFirst(t_shifts.Load(min(w, BC_SHIFT_MAX_SLOT) << 2u));
    return ResourceDescriptorHeap[min(w, NULL_SLOT)];
}

uint bc_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min((sum < base_off) ? off : sum, BC_RAW_MAX_OFFSET);
}

#endif
