// The two host waves of a 64-thread group as the console's one wave of 64 lanes, for a tile's reductions:
// a minimum or a sum the console makes with dpp8, row_mirror, v_permlanex16 and a read of lane 32. That chain is a
// balanced tree over the lanes (each step adds a lane's subtree to its neighbour's, and adding is commutative), so
// the steps below give its bits, where WaveActiveSum may add in any order, and where WaveActive* stops at the
// host wave's 32 lanes. For code every lane of the group reaches (the console's exec there is all 64 lanes).
//
// Off unless LARP_TILE_64 is defined as 1: the programs then reduce over each host wave alone, as before.
#ifndef LARP_TILE_64
#define LARP_TILE_64 0
#endif

#if LARP_TILE_64
// Each host wave's words.
groupshared uint tile_halves[2][12];

float tile_sum32(float x)
{
    precise float s = x;
    [unroll] for (uint step = 1u; step < 32u; step <<= 1u)
    {
        s = s + WaveReadLaneAt(s, WaveGetLaneIndex() ^ step);
    }
    return s;
}
// (min() of a number and a NaN is the number on both sides)
float tile_min32(float x)
{
    [unroll] for (uint step = 1u; step < 32u; step <<= 1u)
    {
        x = min(x, WaveReadLaneAt(x, WaveGetLaneIndex() ^ step));
    }
    return x;
}
// What one host wave has for the group: `n` from 0 to 11, the same value in every lane. Then one meeting
// (GroupMemoryBarrierWithGroupSync), then tile_got(half, n) in either wave.
void tile_put(uint half, uint n, uint word)
{
    if (WaveIsFirstLane())
    {
        tile_halves[half][n] = word;
    }
}
uint tile_got(uint half, uint n) { return tile_halves[half][n]; }
float tile_sum(uint n)
{
    precise float s = asfloat(tile_halves[1][n]) + asfloat(tile_halves[0][n]);
    return s;
}
float tile_min(uint n) { return min(asfloat(tile_halves[1][n]), asfloat(tile_halves[0][n])); }
// Whether every lane of the group holds lane 0's word: each wave's first word at `n`, whether its lanes
// agree on it at `n + 1`.
void tile_put_same(uint half, uint n, uint word)
{
    uint first = WaveReadLaneFirst(word);
    bool same = WaveActiveAllTrue(word == first);
    tile_put(half, n, first);
    tile_put(half, n + 1u, same ? 1u : 0u);
}
bool tile_same(uint n)
{
    return tile_halves[0][n] == tile_halves[1][n] && (tile_halves[0][n + 1u] & tile_halves[1][n + 1u]) == 1u;
}
#endif
