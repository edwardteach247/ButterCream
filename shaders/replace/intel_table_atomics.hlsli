#ifdef LARP_COMMITTED_GUARD
// Ported from 51-larp-battlemage (b28bbe2, bf77580, GPL-3.0-or-later):
// Intel Xe2 silently drops raw `RWByteAddressBuffer` atomics on typed `R32_UINT`/`R32_SINT`
// buffer UAVs for bins >= 64. Callers pass the already-shifted byte offset `off` (typed views
// always have `SLOT_SHIFTS == 0`).
//
// ButterCreme `SLOT_STRIDES` (`t255, space1`, `crates/larp-shader/src/emit/shader.rs:61-74`):
//   bits  0..25: VIEW_STRIDE_BITS (0x03ffffffu) -- NOT 0x3fffffffu (bits 26..29 hold
//                VIEW_CONSTANT, VIEW_SHIFT_MASK, and VIEW_STRUCTURE).
//   bit  30:     VIEW_SIGNED      (0x40000000u)
//   bit  31:     VIEW_INTEGER     (0x80000000u)
#ifndef LARP_HAS_VIEW_STRIDES
ByteAddressBuffer view_strides : register(t255, space1);
#endif
#ifndef LARP_VIEW_STRIDES_BUF
#define LARP_VIEW_STRIDES_BUF view_strides
#endif
RWBuffer<uint> larp_uav_uint(uint i) { RWBuffer<uint> r = ResourceDescriptorHeap[i]; return r; }
RWBuffer<int> larp_uav_int(uint i) { RWBuffer<int> r = ResourceDescriptorHeap[i]; return r; }
RWByteAddressBuffer larp_uav_raw(uint i) { RWByteAddressBuffer r = ResourceDescriptorHeap[i]; return r; }
void intel_table_atomic_add(uint slot, uint off, uint addend, out uint prev)
{
    uint word = LARP_VIEW_STRIDES_BUF.Load<uint>(min(slot, 2097151u) * 4u);
    if ((word & 0x80000000u) != 0u && (word & 0x03ffffffu) == 4u)
    {
        if ((word & 0x40000000u) != 0u)
        {
            int p;
            InterlockedAdd(larp_uav_int(slot)[off >> 2u], asint(addend), p);
            prev = asuint(p);
        }
        else
        {
            InterlockedAdd(larp_uav_uint(slot)[off >> 2u], addend, prev);
        }
    }
    else
    {
        larp_uav_raw(slot).InterlockedAdd(off, addend, prev);
    }
}
void intel_table_atomic_max(uint slot, uint off, uint val, out uint prev)
{
    uint word = LARP_VIEW_STRIDES_BUF.Load<uint>(min(slot, 2097151u) * 4u);
    if ((word & 0x80000000u) != 0u && (word & 0x03ffffffu) == 4u)
    {
        if ((word & 0x40000000u) != 0u)
        {
            int p;
            InterlockedMax(larp_uav_int(slot)[off >> 2u], asint(val), p);
            prev = asuint(p);
        }
        else
        {
            InterlockedMax(larp_uav_uint(slot)[off >> 2u], val, prev);
        }
    }
    else
    {
        larp_uav_raw(slot).InterlockedMax(off, val, prev);
    }
}
#endif
