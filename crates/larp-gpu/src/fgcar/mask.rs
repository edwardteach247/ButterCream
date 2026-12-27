//! The car's mark each frame and the distortion field made of it (bounded indirect
//! `cs_5_1` FXC passes adapted from `02-larpcity 7732142a2 #1435`, GPL-3.0-or-later),
//! from our copies of the frame's depth, stencil and motion vectors.
//! Zero DXC, zero `isfinite()`. Uses ButterCream's Enhanced Barrier helpers.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r##"
// Marks the player's car for FSR 3.1 frame generation (crates/larp-gpu/src/fgcar).
//
// The stencil marks every vehicle alike (0x42 body, 0x41 person, 0x40 other),
// so the car is the still body pixel nearest to where the chase camera holds
// it (Anchor); bodies at about its depth seed the mark, which then spreads
// over vehicle pixels until the depth jumps. Around the car's box the field
// also marks a fading zone where its shadow can fall.
//
// PASS 0 NEAREST, 1 MARK, 2 ROWS, 3 COLUMNS, 4 FIELD, 5 LINES, 6 UNDER, 7 CLEAR,
// run as CLEAR, NEAREST, MARK, ROWS/COLUMNS/UNDER each behind a LINES, FIELD.
// Only CLEAR and FIELD go over the whole picture.
//
// The box around the mark is kept from MARK on. A row or column outside it has
// nothing to spread, so LINES asks for those inside it only: none without a car,
// and none once a pass has added nothing. FIELD looks for marks near the box.

Texture2D<uint2> Stencil : register(t0);
Texture2D<float2> Motion : register(t1);
Texture2D<float> Depth : register(t2);
Texture2D<uint> MarkBefore : register(t3);   // the previous frame's mark
RWTexture2D<uint> Mark : register(u0);       // this frame's mark, render size
RWTexture2D<float2> Field : register(u1);    // the distortion field, render size
RWTexture2D<uint> Nearest : register(u2);    // 1x1: the candidate nearest Anchor, packed, complemented
// 9x1: the mark's least x and y, most x and y; Left; the previous frame's four.
RWTexture2D<uint> Box : register(u3);
RWByteAddressBuffer Lines : register(u4);    // the groups of ROWS, of COLUMNS and of UNDER

cbuffer Settings : register(b0)
{
    uint2 RenderSize;
    uint2 VectorsSize;    // the part of the motion vector texture in use
    float2 MotionScale;   // motion vectors to pixels of VectorsSize
    uint StencilBits;     // the stencil bits of anything a vehicle is made of
    uint SeedMask;        // (stencil & SeedMask) == SeedValue: a vehicle's body
    uint SeedValue;
    uint DepthInverted;   // 1: depth 1 is near
    uint BeforeValid;     // 0: no previous frame's mark (reset): the field's y is its x
    float Unit;           // the field's value for a marked pixel: under half a pixel
    float ZoneUnit;       // one pixel: the zone is 0.26 to 0.38 of it, for its weight
    uint ShadowZone;      // 1: mark the shadow's zone
    float Zoom;           // from the previous frame to this: the field of view's change (1 none)
}

// The zoom, 16 bits in the field's row 0 (x, highest first, 0 or Unit), for
// the patched passes; it covers 1 +- ZoomRange.
static const uint ZoomBits = 16;
static const float ZoomRange = 0.1f;

uint ZoomCode()
{
    return uint(clamp(round((Zoom - 1.0f) * (32768.0f / ZoomRange)) + 32768.0f, 1.0f, 65534.0f));
}

// How far the zoom moves a pixel still against the camera (the car), in render pixels.
float ZoomPx(int2 p)
{
    return length(float2(p) + 0.5f - 0.5f * float2(RenderSize)) * abs(1.0f - 1.0f / max(Zoom, 0.5f));
}

// The most a car pixel may move between real frames, in render pixels.
static const float StillPx = 4.0f;
// Where the chase camera holds the car, in fractions of the screen.
static const float2 Anchor = float2(0.5f, 0.75f);
// No seed further from Anchor than this, in fractions of the screen's height.
static const float AnchorReach = 0.15f;
// Seeds: candidates within this ratio of distance from the camera of the nearest to Anchor.
static const float SeedDepthRatio = 1.25f;
// Neighbours further apart in distance than this ratio are not joined.
static const float JumpRatio = 1.04f;
// The field reaches this far past the mark, in render pixels (bilinear
// lookups, anti-aliased outline).
static const int Dilate = 2;
// A strip under the body, which the stencil leaves out (underside, contact
// shadow): BelowShare of the height plus half the road's motion, at most
// MostBelowShare. Its weight falls from 1 at the body to 0, stored as 0.41 to
// 0.43 of a pixel, or 0.44 to 0.46 in x where it is also the shadow's zone.
static const float BelowShare = 0.025f;
static const float MostBelowShare = 0.12f;

float StripLevel(float weight, bool zone)
{
    return Unit * ((zone ? 0.44f : 0.41f) + 0.02f * saturate(weight)) / 0.49f;
}

// The strip also fades out sideways past the body, by this share of its depth.
static const float SideShare = 0.5f;
static const int SideLeastPx = 4;
static const int SideMostPx = 32;
// UNDER: with the road moving at least this fast (render pixels per real
// frame), what under the car moves at most this share of it moves with the car.
static const float UnderLeastRoadPx = 12.0f;
static const float UnderStillShare = 0.2f;

// A pixel's motion between real frames, in render pixels.
float MotionPx(int2 p)
{
    const float2 toVectors = float2(VectorsSize) / float2(RenderSize);
    const uint2 v = min(uint2((float2(p) + 0.5f) * toVectors), VectorsSize - 1);
    return length(Motion.Load(int3(v, 0)) * MotionScale / toVectors);
}

bool NoBox(uint4 box) { return box.x > box.z || box.y > box.w; }

// The road's motion just under the car, in render pixels: 0 without a box.
float RoadMotionPx(uint4 box)
{
    if (NoBox(box))
        return 0.0f;
    const int2 under = int2((box.x + box.z) / 2, min(box.w + uint(BelowShare * float(RenderSize.y)) + 2, RenderSize.y - 1));
    return MotionPx(under);
}

// How far below the body the strip reaches at most, and how far it does, in render pixels.
int MostBelowPx() { return int(MostBelowShare * float(RenderSize.y) + 0.5f); }
int BelowPx(uint4 box)
{
    const float height = float(RenderSize.y);
    return int(min(BelowShare * height + 0.5f * RoadMotionPx(box), MostBelowShare * height) + 0.5f);
}

uint4 LoadBox() { return uint4(Box[uint2(0, 0)], Box[uint2(1, 0)], Box[uint2(2, 0)], Box[uint2(3, 0)]); }
uint4 LoadBoxBefore() { return uint4(Box[uint2(5, 0)], Box[uint2(6, 0)], Box[uint2(7, 0)], Box[uint2(8, 0)]); }

// How many of ROWS and COLUMNS still have to run, as far as is known. Either
// one is done with after one run until the other adds a mark, so 0 is the end;
// at first both have to.
static const uint2 Left = uint2(4, 0);

// Whether a mark can lie within Dilate of p. UNDER marks below the box, by BelowPx at most.
bool NearMark(int2 p, uint4 box)
{
    return !NoBox(box) && p.x >= int(box.x) - Dilate && p.x <= int(box.z) + Dilate && p.y >= int(box.y) - Dilate
        && p.y <= int(box.w) + MostBelowPx() + Dilate;
}

// The shadow's zone: the car's box grown by these shares of its width to the
// sides, and of its height above and below.
static const float ZoneSides = 0.8f;
static const float ZoneAbove = 0.3f;
static const float ZoneBelow = 1.0f;

uint StencilAt(int2 p) { return Stencil.Load(int3(p, 0)).g; }
bool Vehicle(int2 p) { return (StencilAt(p) & StencilBits) != 0; }
bool Body(int2 p) { return (StencilAt(p) & SeedMask) == SeedValue; }

// Proportional to 1 / distance with either depth direction: only ratios are used.
float Nearness(int2 p)
{
    const float z = Depth.Load(int3(p, 0));
    return max(DepthInverted != 0 ? z : 1.0f - z, 1e-12f);
}

bool Joined(float a, float b) { return max(a, b) <= min(a, b) * JumpRatio; }

bool Still(int2 p) { return MotionPx(p) <= StillPx + ZoomPx(p); }

float FromAnchor(uint2 p) { return length(float2(p) + 0.5f - Anchor * float2(RenderSize)); }

// How far off this frame's box the previous frame's mark is looked for, in render pixels.
static const int Slack = 8;

bool MarkedAt(int2 q, bool previous)
{
    return previous ? MarkBefore.Load(int3(q, 0)) != 0 : Mark[q] != 0;
}

// The strip's weight at p (0 none), from the nearest marked pixel above in
// this column or up to `side` columns away (sampled, at most 17).
float StripWeight(int2 p, uint4 box, int below, int side, bool previous)
{
    const float span = float(max(below - Dilate, 1));
    const int step = max(1, side / 8);
    const int least = int(box.x) - Dilate - Slack;
    const int most = int(box.z) + Dilate + Slack;
    const int taps = side / step;
    float best = 0.0f;
    // From the middle out (0, 1, -1, 2, ...): the nearer columns weigh most and cut the search short.
    for (int j = 0; j <= 2 * taps; ++j)
    {
        const int k = ((j & 1) != 0 ? (j + 1) / 2 : -(j / 2)) * step;
        const int x = p.x + k;
        const float across = 1.0f - float(abs(k)) / float(side + 1);
        if (x < max(least, 0) || x > min(most, int(RenderSize.x) - 1) || across <= best)
            continue;
        for (int up = Dilate + 1; up <= below; ++up)
        {
            const float weight = (1.0f - float(up - Dilate - 1) / span) * across;
            if (weight <= best)
                break;
            if (MarkedAt(int2(x, max(p.y - up, 0)), previous))
            {
                best = weight;
                break;
            }
        }
    }
    return best;
}

bool Candidate(uint2 p)
{
    return FromAnchor(p) <= AnchorReach * float(RenderSize.y) && Body(int2(p)) && Still(int2(p));
}

// NEAREST and MARK start here; `seed_groups` in mask.rs covers all candidates from here on.
uint2 FirstCandidate()
{
    return uint2(max(Anchor * float2(RenderSize) - AnchorReach * float(RenderSize.y) - 1.0f, 0.0f));
}

// UNDER starts here, in the middle of the box.
uint2 FirstUnder(uint4 box) { return uint2(box.x, (box.y + box.w) / 2); }

// Distance from Anchor in the high 12 bits, nearness in the low 20.
uint Pack(uint2 p)
{
    const uint distance = min(uint(round(FromAnchor(p))), 4095u);
    return (distance << 20) | (asuint(Nearness(int2(p))) >> 11);
}

float PackedNearness(uint packed) { return asfloat((packed & 0xfffffu) << 11); }

#if PASS == 0

groupshared uint GroupNearest;

[numthreads(8, 8, 1)]
void main(uint2 thread : SV_DispatchThreadID, uint t : SV_GroupIndex)
{
    const uint2 p = thread + FirstCandidate();
    if (t == 0)
        GroupNearest = 0;
    // This frame's box starts from none.
    if (all(thread == 0))
    {
        const uint4 before = LoadBox();
        Box[uint2(5, 0)] = before.x;
        Box[uint2(6, 0)] = before.y;
        Box[uint2(7, 0)] = before.z;
        Box[uint2(8, 0)] = before.w;
        Box[Left] = 2u;
        Box[uint2(0, 0)] = 0xffffffffu;
        Box[uint2(1, 0)] = 0xffffffffu;
        Box[uint2(2, 0)] = 0u;
        Box[uint2(3, 0)] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all(p < RenderSize) && Candidate(p))
    {
        uint ignored;
        InterlockedMax(GroupNearest, ~Pack(p), ignored);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0 && GroupNearest != 0)
    {
        uint ignored;
        InterlockedMax(Nearest[uint2(0, 0)], GroupNearest, ignored);
    }
}

#elif PASS == 1

groupshared uint GroupBox[4];

[numthreads(8, 8, 1)]
void main(uint2 thread : SV_DispatchThreadID, uint t : SV_GroupIndex)
{
    const uint2 p = thread + FirstCandidate();
    if (t == 0)
    {
        GroupBox[0] = 0xffffffffu;
        GroupBox[1] = 0xffffffffu;
        GroupBox[2] = 0u;
        GroupBox[3] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (all(p < RenderSize))
    {
        const uint nearest = Nearest[uint2(0, 0)];
        bool seed = false;
        if (nearest != 0 && Candidate(p))
        {
            const float a = Nearness(int2(p));
            const float b = PackedNearness(~nearest);
            seed = max(a, b) <= min(a, b) * SeedDepthRatio;
        }
        if (seed)
        {
            Mark[p] = 1u;
            uint ignored;
            InterlockedMin(GroupBox[0], p.x, ignored);
            InterlockedMin(GroupBox[1], p.y, ignored);
            InterlockedMax(GroupBox[2], p.x, ignored);
            InterlockedMax(GroupBox[3], p.y, ignored);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0 && GroupBox[0] <= GroupBox[2])
    {
        uint ignored;
        InterlockedMin(Box[uint2(0, 0)], GroupBox[0], ignored);
        InterlockedMin(Box[uint2(1, 0)], GroupBox[1], ignored);
        InterlockedMax(Box[uint2(2, 0)], GroupBox[2], ignored);
        InterlockedMax(Box[uint2(3, 0)], GroupBox[3], ignored);
    }
}

#elif PASS == 2 || PASS == 3

// One line per group, 16 pixels a thread, a bit each. A run's start is the prefix
// maximum of run starts; a marked pixel flags its run, and the whole run is marked.
static const uint LineThreads = 256;
static const uint PerThread = 16;
groupshared int Carry[LineThreads];
groupshared uint Runs[LineThreads * PerThread / 32];
groupshared uint Least;   // the marked pixels of the line, first and last
groupshared uint Most;
groupshared uint Added;   // whether the line got a new mark

// ROWS grows the box in x and COLUMNS in y; neither changes which lines there are for itself.
#if PASS == 2
static const uint Along = 0;
#else
static const uint Along = 1;
#endif

int2 LinePixel(uint lineIndex, uint i)
{
#if PASS == 2
    return int2(i, lineIndex);
#else
    return int2(lineIndex, i);
#endif
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex)
{
    const uint lineIndex = group.x + Box[uint2(1 - Along, 0)];
#if PASS == 2
    const uint length = min(RenderSize.x, LineThreads * PerThread);
#else
    const uint length = min(RenderSize.y, LineThreads * PerThread);
#endif
    const uint first = t * PerThread;
    const uint count = first < length ? min(length - first, PerThread) : 0;
    uint vehicles = 0;
    uint starts = 0;
    bool before = first > 0 && count > 0 && Vehicle(LinePixel(lineIndex, first - 1));
    float beforeNear = before ? Nearness(LinePixel(lineIndex, first - 1)) : 0.0f;
    [loop]
    for (uint k = 0; k < count; ++k)
    {
        const int2 p = LinePixel(lineIndex, first + k);
        const bool vehicle = Vehicle(p);
        float near = 0.0f;
        [branch]
        if (vehicle)
        {
            near = Nearness(p);
            vehicles |= 1u << k;
            if (!before || !Joined(near, beforeNear))
                starts |= 1u << k;
        }
        before = vehicle;
        beforeNear = near;
    }
    if (t < LineThreads * PerThread / 32)
        Runs[t] = 0;
    if (t == 0)
    {
        Least = 0xffffffffu;
        Most = 0u;
        Added = 0u;
    }
    Carry[t] = starts != 0 ? int(first + firstbithigh(starts)) : -1;
    GroupMemoryBarrierWithGroupSync();
    for (uint offset = 1; offset < LineThreads; offset <<= 1)
    {
        const int earlier = t >= offset ? Carry[t - offset] : -1;
        GroupMemoryBarrierWithGroupSync();
        Carry[t] = max(Carry[t], earlier);
        GroupMemoryBarrierWithGroupSync();
    }
    const int carried = t > 0 ? Carry[t - 1] : -1;
    uint marked = 0;
    uint left = vehicles;
    [loop]
    while (left != 0)
    {
        const uint k = firstbitlow(left);
        left &= left - 1;
        if (Mark[LinePixel(lineIndex, first + k)] != 0)
        {
            marked |= 1u << k;
            const uint own = starts & ((2u << k) - 1);
            const uint run = own != 0 ? first + firstbithigh(own) : uint(carried);
            uint ignored;
            InterlockedOr(Runs[run >> 5], 1u << (run & 31), ignored);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint all = 0;
    left = vehicles;
    [loop]
    while (left != 0)
    {
        const uint k = firstbitlow(left);
        left &= left - 1;
        const uint own = starts & ((2u << k) - 1);
        const uint run = own != 0 ? first + firstbithigh(own) : uint(carried);
        if (((Runs[run >> 5] >> (run & 31)) & 1) != 0)
        {
            all |= 1u << k;
            if (((marked >> k) & 1) == 0)
                Mark[LinePixel(lineIndex, first + k)] = 1u;
        }
    }
    if (all != 0)
    {
        uint ignored;
        InterlockedMin(Least, first + firstbitlow(all), ignored);
        InterlockedMax(Most, first + firstbithigh(all), ignored);
        if (all != marked)
            InterlockedOr(Added, 1u, ignored);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0 && Least <= Most)
    {
        uint ignored;
        InterlockedMin(Box[uint2(Along, 0)], Least, ignored);
        InterlockedMax(Box[uint2(Along + 2, 0)], Most, ignored);
        if (Added != 0)
            InterlockedMax(Box[Left], 1u, ignored);
    }
}

#elif PASS == 4

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
    // The next frame's NEAREST starts from none.
    if (all(p == 0))
        Nearest[uint2(0, 0)] = 0;
    if (any(p >= RenderSize))
        return;
    bool now = false;
    bool before = false;
    const int2 last = int2(RenderSize) - 1;
    const uint4 box = LoadBox();
    [branch]
    if (NearMark(int2(p), box))
    {
        for (int y = -Dilate; y <= Dilate; ++y)
        {
            for (int x = -Dilate; x <= Dilate; ++x)
                now = now || Mark[clamp(int2(p) + int2(x, y), int2(0, 0), last)] != 0;
        }
    }
    [branch]
    if (BeforeValid != 0 && NearMark(int2(p), LoadBoxBefore()))
    {
        for (int v = -Dilate; v <= Dilate; ++v)
        {
            for (int u = -Dilate; u <= Dilate; ++u)
                before = before || MarkBefore.Load(int3(clamp(int2(p) + int2(u, v), int2(0, 0), last), 0)) != 0;
        }
    }
    const bool body = now;
    const bool bodyBefore = before;
    float weightNow = 0.0f;
    float weightBefore = 0.0f;
    // Near the box only (the previous frame's mark may lie a little off it).
    [branch]
    if (!NoBox(box) && int(p.y) > int(box.y) && int(p.y) <= int(box.w) + MostBelowPx() + Slack
        && int(p.x) >= int(box.x) - SideMostPx - Slack && int(p.x) <= int(box.z) + SideMostPx + Slack)
    {
        const int below = BelowPx(box);
        const int side = clamp(int(SideShare * float(below)), SideLeastPx, SideMostPx);
        const bool reached = int(p.y) <= int(box.w) + below + Slack && int(p.x) >= int(box.x) - side - Slack
            && int(p.x) <= int(box.z) + side + Slack;
        if (reached && !body)
            weightNow = StripWeight(int2(p), box, below, side, false);
        if (reached && !bodyBefore && BeforeValid != 0)
            weightBefore = StripWeight(int2(p), box, below, side, true);
    }
    now = body || weightNow > 0.0f;
    before = bodyBefore || weightBefore > 0.0f;
    float zone = 0.0f;
    if (!now && ShadowZone != 0)
    {
        if (box.x <= box.z && box.y <= box.w)
        {
            const float2 size = float2(box.zw - box.xy) + 1.0f;
            const float2 at = float2(p) + 0.5f;
            // How far past the box, as a share of the growth on that side.
            const float2 lead = max(float2(box.xy) - at, 0.0f) / (size * float2(ZoneSides, ZoneAbove));
            const float2 trail = max(at - (float2(box.zw) + 1.0f), 0.0f) / (size * float2(ZoneSides, ZoneBelow));
            const float past = max(max(lead.x, lead.y), max(trail.x, trail.y));
            zone = saturate(2.0f * (1.0f - past));
            // Not over traffic, which moves on its own.
            if (zone > 0.0f && Vehicle(int2(p)))
                zone = 0.0f;
        }
    }
    float2 field;
    field.x = body ? Unit : (now ? StripLevel(weightNow, ShadowZone != 0) : (zone > 0.0f ? ZoneUnit * (0.26f + 0.12f * zone) : 0.0f));
    if (BeforeValid == 0)
        field.y = body || now ? (body ? Unit : StripLevel(weightNow, false)) : 0.0f;
    else
        field.y = bodyBefore ? Unit : (before ? StripLevel(weightBefore, false) : 0.0f);
    if (p.y == 0 && p.x < ZoomBits)
        field = float2(((ZoomCode() >> (ZoomBits - 1 - p.x)) & 1u) != 0 ? Unit : 0.0f, 0.0f);
    Field[p] = field;
}

#elif PASS == 5

[numthreads(1, 1, 1)]
void main()
{
    const uint4 box = LoadBox();
    const uint left = Box[Left];
    const bool none = NoBox(box) || left == 0;
    Box[Left] = left - min(left, 1u);
    Lines.Store3(0, uint3(none ? 0u : box.w - box.y + 1, 1, 1));
    Lines.Store3(12, uint3(none ? 0u : box.z - box.x + 1, 1, 1));
    const uint2 last = uint2(box.z, min(box.w + uint(BelowPx(box)), RenderSize.y - 1));
    Lines.Store3(24, NoBox(box) ? uint3(0, 0, 0) : uint3((last - FirstUnder(box)) / 8 + 1, 1));
}

#elif PASS == 6

// Below the car's middle: vehicle pixels at the car's depth (exhaust, hitch),
// and at speed whatever stays with the car, join the mark.
[numthreads(8, 8, 1)]
void main(uint2 thread : SV_DispatchThreadID)
{
    const uint4 box = LoadBox();
    const uint2 p = thread + FirstUnder(box);
    if (any(p >= RenderSize) || p.x > box.z || int(p.y) > int(box.w) + BelowPx(box))
        return;
    if (Mark[p] != 0)
        return;
    // Whatever its motion vectors say: the title may give them none.
    const uint nearest = Nearest[uint2(0, 0)];
    if (nearest != 0 && Vehicle(int2(p)))
    {
        const float a = Nearness(int2(p));
        const float b = PackedNearness(~nearest);
        if (max(a, b) <= min(a, b) * SeedDepthRatio)
        {
            Mark[p] = 1u;
            return;
        }
    }
    const float road = RoadMotionPx(box);
    if (road >= UnderLeastRoadPx && MotionPx(int2(p)) <= max(StillPx, UnderStillShare * road) + ZoomPx(int2(p)))
        Mark[p] = 1u;
}

#elif PASS == 7

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
    Mark[p] = 0u;
}

#endif
"##;

/// The shader's PASS numbers.
const NEAREST: usize = 0;
const MARK: usize = 1;
const ROWS: usize = 2;
const COLUMNS: usize = 3;
const FIELD: usize = 4;
const LINES: usize = 5;
const UNDER: usize = 6;
const CLEAR: usize = 7;
const PASSES: usize = 8;

/// Rounds of spreading the mark along rows, then columns, at most: the shader ends them when nothing is added.
const SPREADS: usize = 4;
/// The longest line a spread takes (256 threads of 16 pixels).
const LONGEST: u32 = 4096;

/// Indirect dispatch arguments for ROWS, COLUMNS, and UNDER written by LINES.
const ARGUMENTS: u64 = size_of::<D3D12_DISPATCH_ARGUMENTS>() as u64;
const LINES_BYTES: u64 = 3 * ARGUMENTS;

/// t0-t3: stencil, motion, depth, previous mark; u0-u3: mark, field, nearest seed, box.
/// (u4, the lines buffer, is a root descriptor.)
const TABLE: u32 = 8;
const SRVS: u32 = 4;
/// A ring of tables, each in use until its list has run.
const TABLES: u32 = 32;

/// Stencil: any vehicle part, and a vehicle's body (`stencil & BODY_MASK == BODY`).
const VEHICLE_STENCIL: u32 = 0x40;
const BODY_MASK: u32 = 0x43;
const BODY: u32 = 0x42;

const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

#[repr(C)]
#[derive(Clone, Copy)]
struct Settings {
    render: [u32; 2],
    vectors_size: [u32; 2],
    motion_scale: [f32; 2],
    stencil_bits: u32,
    seed_mask: u32,
    seed_value: u32,
    depth_inverted: u32,
    before_valid: u32,
    unit: f32,
    zone_unit: f32,
    shadow_zone: u32,
    zoom: f32,
}
const SETTINGS: u32 = (size_of::<Settings>() / 4) as u32;
const _: () = assert!(size_of::<Settings>() == 60);

struct Shared {
    root: ID3D12RootSignature,
    pipelines: Vec<ID3D12PipelineState>,
    indirect: ID3D12CommandSignature,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| Shared::new(device)).as_ref().map_err(Clone::clone)
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Shared, String> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SRVS, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, TABLE - SRVS, SRVS),
        ];
        let params = [
            crate::host::root_param_constants(0, SETTINGS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, TABLE - SRVS),
        ];
        let root = crate::host::root_signature_from_params(device, &params)
            .map_err(|e| format!("its root signature ({e})"))?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain creation.
        let views: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: TABLE * TABLES,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
        }
        .map_err(|e| format!("its heap ({e})"))?;
        let mut pipelines = Vec::with_capacity(PASSES);
        for pass in 0..PASSES {
            let source = format!("#define PASS {pass}\n{SOURCE}");
            let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| format!("its pass {pass} did not compile ({e})"))?;
            // SAFETY: the description points at the live code and root signature through the call.
            let pso = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("its pass {pass}'s pipeline ({e})"))?;
            pipelines.push(pso);
        }
        let dispatch =
            D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
        let indirect = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: size_of::<D3D12_DISPATCH_ARGUMENTS>() as u32,
            NumArgumentDescs: 1,
            pArgumentDescs: &dispatch,
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: descriptor points at live stack argument; out pointer is local.
        unsafe { device.CreateCommandSignature(&indirect, None, &mut signature) }
            .map_err(|e| format!("its indirect dispatch ({e})"))?;
        let indirect = signature.ok_or("its indirect dispatch (none was made)")?;
        // SAFETY: plain queries of a live heap and device.
        unsafe {
            Ok(Shared {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                root,
                pipelines,
                indirect,
                next: AtomicU32::new(0),
            })
        }
    }
}

/// The depth and stencil plane formats of a depth texture with a stencil.
fn plane_views(format: DXGI_FORMAT) -> Option<(DXGI_FORMAT, DXGI_FORMAT)> {
    match format {
        DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
            Some((DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT))
        }
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT => {
            Some((DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_X24_TYPELESS_G8_UINT))
        }
        _ => None,
    }
}

fn motion_view(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    match format {
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => Some(DXGI_FORMAT_R16G16_FLOAT),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => Some(DXGI_FORMAT_R32G32_FLOAT),
        _ => None,
    }
}

/// One frame's inputs, in [`REST`].
pub(crate) struct Inputs<'a> {
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub render: [u32; 2],
    pub vectors_size: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
    /// Also mark the zone where the car's shadow can fall.
    pub shadow: bool,
    /// Vertical field of view, in radians.
    pub fov: f32,
}

/// Groups of 8 pixels covering the 0.15-height anchor box (`AnchorReach`) on each axis.
fn seed_groups(height: u32) -> u32 {
    (height * 3).div_ceil(10).saturating_add(4).div_ceil(8)
}

fn sane_fov(fov: f32) -> bool {
    fov > 0.01 && fov < 3.1
}

/// The screen-space scale of things still against the camera when the field
/// of view goes from `before` (sane) to `now`, within 10%.
fn zoom(before: f32, now: f32) -> f32 {
    if !sane_fov(now) {
        return 1.0;
    }
    ((before / 2.0).tan() / (now / 2.0).tan()).clamp(0.9, 1.1)
}

pub(crate) struct Mask {
    size: [u32; 2],
    /// This frame's and the previous frame's, by turns; `next` is written next.
    marks: [ID3D12Resource; 2],
    next: usize,
    before_valid: bool,
    fov_before: Option<f32>,
    /// 1x1 and 9x1, resting in unordered access: the nearest seed, and current + previous box + `Left`.
    nearest: ID3D12Resource,
    bounds: ID3D12Resource,
    /// Indirect dispatch arguments for ROWS, COLUMNS, and UNDER (`COMMON` between lists).
    lines: ID3D12Resource,
    field: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Mask {}

fn texture(size: [u32; 2], format: DXGI_FORMAT, state: D3D12_RESOURCE_STATES, what: &str) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    // Committed, so zeroed.
    crate::dlssfg::texture(&desc, state).ok_or_else(|| format!("{what} could not be made"))
}

fn lines_buffer() -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: LINES_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_COMMON)
        .ok_or_else(|| "the box's lines could not be made".to_owned())
}

impl Mask {
    pub(crate) fn new(size: [u32; 2]) -> Result<Mask, String> {
        let host = crate::host::host().ok_or("no host device")?;
        shared(&host.device)?;
        if size[0] > LONGEST || size[1] > LONGEST {
            return Err(format!("render size {}x{} is past the spread's {LONGEST}", size[0], size[1]));
        }
        Ok(Mask {
            size,
            marks: [
                texture(size, DXGI_FORMAT_R32_UINT, REST, "a mark")?,
                texture(size, DXGI_FORMAT_R32_UINT, REST, "a mark")?,
            ],
            next: 0,
            before_valid: false,
            fov_before: None,
            nearest: texture([1, 1], DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "the nearest seed")?,
            bounds: texture([9, 1], DXGI_FORMAT_R32_UINT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "the mark's box")?,
            lines: lines_buffer()?,
            field: texture(size, DXGI_FORMAT_R16G16_FLOAT, REST, "the distortion field")?,
        })
    }

    pub(crate) fn size(&self) -> [u32; 2] {
        self.size
    }

    /// Records this frame's mark into `list`; returns the field, left in [`REST`].
    pub(crate) fn record(&mut self, list: &ID3D12GraphicsCommandList, f: &Inputs) -> Result<&ID3D12Resource, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let shared = shared(device)?;
        if f.render != self.size {
            return Err(format!("the frame's render size {:?} is not the mark's {:?}", f.render, self.size));
        }
        // SAFETY: live resources.
        let (depth_desc, vectors_desc) = unsafe { (f.depth.GetDesc(), f.vectors.GetDesc()) };
        let (depth_format, stencil_format) = plane_views(depth_desc.Format)
            .ok_or_else(|| format!("the depth (format {}) has no stencil", depth_desc.Format.0))?;
        let motion_format =
            motion_view(vectors_desc.Format).ok_or_else(|| format!("motion vectors of format {}", vectors_desc.Format.0))?;
        if depth_desc.Width < u64::from(f.render[0]) || depth_desc.Height < f.render[1] {
            return Err("the depth is smaller than the render size".to_owned());
        }
        if vectors_desc.Width < u64::from(f.vectors_size[0]) || vectors_desc.Height < f.vectors_size[1] {
            return Err("the motion vectors are smaller than their size in use".to_owned());
        }
        if f.reset {
            self.before_valid = false;
            self.fov_before = None;
        }
        let zoom = self.fov_before.map_or(1.0, |before| zoom(before, f.fov));
        self.fov_before = sane_fov(f.fov).then_some(f.fov);
        let write = self.next;
        let before = 1 - write;
        let settings = Settings {
            render: f.render,
            vectors_size: [f.vectors_size[0].max(1), f.vectors_size[1].max(1)],
            motion_scale: f.vectors_scale.map(|v| if v == 0.0 { 1.0 } else { v }),
            stencil_bits: VEHICLE_STENCIL,
            seed_mask: BODY_MASK,
            seed_value: BODY,
            depth_inverted: u32::from(f.depth_inverted),
            before_valid: u32::from(self.before_valid),
            unit: super::field_unit(f.render),
            zone_unit: super::zone_unit(f.render),
            shadow_zone: u32::from(f.shadow),
            zoom,
        };

        let slot = shared.next.fetch_add(1, Relaxed) % TABLES * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
        let table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) };
        let srv = |resource: &ID3D12Resource, format: DXGI_FORMAT, plane: u32, at: u32| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: plane, ..Default::default() },
                },
            };
            // SAFETY: a live resource and a slot of our heap.
            unsafe { device.CreateShaderResourceView(resource, Some(&desc), cpu(at)) };
        };
        let uav = |resource: &ID3D12Resource, format: DXGI_FORMAT, at: u32| {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            // SAFETY: a live resource and a slot of our heap.
            unsafe { device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&desc), cpu(at)) };
        };
        srv(f.depth, stencil_format, 1, 0);
        srv(f.vectors, motion_format, 0, 1);
        srv(f.depth, depth_format, 0, 2);
        srv(&self.marks[before], DXGI_FORMAT_R32_UINT, 0, 3);
        uav(&self.marks[write], DXGI_FORMAT_R32_UINT, 4);
        uav(&self.field, DXGI_FORMAT_R16G16_FLOAT, 5);
        uav(&self.nearest, DXGI_FORMAT_R32_UINT, 6);
        uav(&self.bounds, DXGI_FORMAT_R32_UINT, 7);

        let groups = [self.size[0].div_ceil(8), self.size[1].div_ceil(8)];
        let seeds = seed_groups(self.size[1]);
        // SAFETY: an open list; every resource is in its resting state, left
        // there, and kept by the caller until the list has run.
        unsafe {
            crate::barriers::record_state_transitions(
                list,
                &[
                    (&self.marks[write], REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&self.field, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                    (&self.lines, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                ],
            );
            list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
            list.SetComputeRootSignature(&shared.root);
            list.SetComputeRoot32BitConstants(0, SETTINGS, (&raw const settings).cast(), 0);
            list.SetComputeRootDescriptorTable(1, table);
            list.SetComputeRootUnorderedAccessView(2, self.lines.GetGPUVirtualAddress());
            let dispatch = |pass: usize, x: u32, y: u32| {
                list.SetPipelineState(&shared.pipelines[pass]);
                list.Dispatch(x, y, 1);
                crate::barriers::uav_enhanced(list, None, crate::barriers::SYNC_COMPUTE_SHADING);
            };
            let in_box = |pass: usize, at: u64| {
                dispatch(LINES, 1, 1);
                let (written, read) = (
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                );
                crate::barriers::record_state_transitions(list, &[(&self.lines, written, read)]);
                list.SetPipelineState(&shared.pipelines[pass]);
                list.ExecuteIndirect(&shared.indirect, 1, &self.lines, at, None::<&ID3D12Resource>, 0);
                crate::barriers::uav_enhanced(list, None, crate::barriers::SYNC_COMPUTE_SHADING);
                crate::barriers::record_state_transitions(list, &[(&self.lines, read, written)]);
            };
            dispatch(CLEAR, groups[0], groups[1]);
            dispatch(NEAREST, seeds, seeds);
            dispatch(MARK, seeds, seeds);
            for _ in 0..SPREADS {
                in_box(ROWS, 0);
                in_box(COLUMNS, ARGUMENTS);
            }
            in_box(UNDER, 2 * ARGUMENTS);
            dispatch(FIELD, groups[0], groups[1]);
            crate::barriers::record_state_transitions(
                list,
                &[
                    (&self.marks[write], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST),
                    (&self.field, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST),
                    (&self.lines, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
                ],
            );
        }
        self.next = before;
        self.before_valid = true;
        Ok(&self.field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_groups_cover_anchor_box_and_all_8_fxc_cs_5_1_passes_compile_without_isfinite() {
        assert!(!SOURCE.contains("isfinite("));
        assert_eq!(seed_groups(1440), 55);
        assert_eq!(seed_groups(1080), 41);
        assert_eq!(seed_groups(720), 28);
        for pass in 0..PASSES {
            let source = format!("#define PASS {pass}\n{SOURCE}");
            let code = crate::host::compile(
                &source,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
            )
            .unwrap_or_else(|e| panic!("fgcar mask pass {pass} failed FXC cs_5_1: {e}"));
            assert!(!code.is_empty());
        }
    }
}
