// FRONTGROVE-P9-PORT P9-A, after Frontgrove's p9_wave_binning.hlsli (git.gtahub.st/Zeonymous/Frontgrove
// d7187fe, GPL-3.0-or-later; credit Zeonymous). Included by 6d7fe7745ab9c6d8.compute.hlsl only when it is
// built with -DLARP_P9_WAVE_MATCH=1 (the P9 variant, LARP_P9_6D7FE774=1); the default build never reads it.
//
// Exact per-wave integer histogram for the program's 32-lane wave ([WaveSize(32)]): every active lane
// takes part in WaveMatch; for each distinct bin one leader (its lowest lane) adds the number of lanes
// with that bin, the sentinel 65535 left out, as the serialized WaveReadLaneFirst loop it replaces did
// (same leader, same sum, same address). No returned atomic value is read. The table slot, its bound,
// the view-shift index bound and the byte-offset clamp are the replacement's own: the slot bound is
// NULL_SLOT (view_heap_layout.hlsli: 999999 on the 1M-slot heap, 2097151 on the wide heap; Frontgrove's
// literal 999999u would be wrong on the wide heap), the shift table index bound 2097151u as in the
// loops it replaces and at every other view_shifts read of the program.
void p9_count_bin(uint bin, uint table_base, uint entry_byte_offset)
{
    const uint peers = WaveMatch(bin).x;
    if (bin != 65535u && WaveGetLaneIndex() == (uint)firstbitlow(peers))
    {
        const uint slot = min(_50.Load<uint>(((table_base + entry_byte_offset) >> 5u) << 2u), NULL_SLOT);
        RWByteAddressBuffer counter = heap_uav_raw(slot);
        const uint shift = view_shifts.Load<uint>(min(slot, 2097151u) * 4u);
        uint unused;
        counter.InterlockedAdd(shifted_by(shift, (min(bin * 4u, 2147483584u) >> 2u) * 4u), countbits(peers), unused);
    }
}
