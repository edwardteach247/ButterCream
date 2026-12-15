// LARP_SHADOW_HISTORY (apps/larp/build.rs, larp-gpu/src/shader_replace.rs; off by default): a named
// deviation from the title in its distant sun shadow, 17829ac71aab4e8d, afeea48bbb9913ad,
// a1b20bc47e3c9597 and e8c962358d862e3f (the four tile classes of one pass; they write one image).
// Included by all four; with the define unset this file declares nothing and the programs are as before.
//
// The title keeps a history word per 2 x 2 pixels (bits 0-7 the square root of the light, bits 8-11
// the count) and beside it one depth per word (table 1 +256, an image of HALF the size). A word stands
// for the nearest or the farthest of its four pixels, in turn from frame to frame and from word to word
// like a chess board. So where a word holds two surfaces (a twig before a wall) it is the one's now and
// the other's next: the title finds the last word's depth on another surface, refuses it and starts
// again from ONE ray (0 or 1), every frame. The jitter does the same along a silhouette. Here such a
// refusal, and no other, takes the history of the words beside it that are this surface: of the 3 x 3
// about the place those whose depth passes the title's own test, the four nearest at weight 1 and the
// corners at 1/2. (A mean, not the first that fits: a fixed choice would move the light one way.)
//
// LARP_SHADOW_HISTORY=1 (careful): only where nothing was uncovered, that is, where what the word was
//   in the last frame still stands within a pixel of it and goes along with this surface.
// LARP_SHADOW_HISTORY=2 (strong): also where this surface was uncovered (a twig that moved off it), if a
//   word beside it was this surface; and where there is none and nothing was uncovered and the pixel
//   itself has not moved, the old value held to the range of this frame's rays on the same surface, at
//   half its count (not in a1b20bc4 and e8c96235, which trace every word and read no rays beside it).
//
// Never kept (the title's restart stays): a place off the screen; the title's own reset; a surface that
// moved in the world (the title's own test of it, unchanged, refuses every word); a word that was this
// surface and had no count; a depth image that is not of half the size.
#ifdef LARP_SHADOW_HISTORY

struct ShadowHistoryIn
{
    uint table;       // table 1's byte offset (root word _89)
    uint view_entry;  // the list's dword of the constants with the previous view's rows
    uint camera;      // raw view slot: +4 pixel size, +8/+12 depth, +16..+48 the view's rows
    uint2 pixel;      // the full-size pixel this history word stands for now
    float depth;      // its view depth, with the title's sign
    float2 old_uv;    // its place in the last frame
    float2 size;      // full size, and its inverse
    float2 inv_size;
    float3 light;     // the sun's direction
    float tolerance;  // the title's factor of slope and material
    float most;       // the title's most frames here (0: none kept)
    bool sampled;     // this frame's ray was this word's
    float4 rays;      // this frame's light: own, and the quad's three
    float4 depths;    // their depths
    float beside;     // the title's relative depth tolerance between them
};

uint shadow_history_slot(uint at)
{
    return min(_39.Load<uint>((at >> 5u) << 2u), NULL_SLOT);
}

float shadow_history_camera(uint slot, uint at)
{
    return asfloat(heap_srv_raw(slot).Load<uint>(shifted(slot, at)));
}

// The title's measure (its test of each tap): how far `now` and `then`, depths along this pixel's two
// rays, lie apart across the sun's direction, over what it allows at depth `now`; below 1 is the same.
float shadow_history_gap(float now, float then, float3 ray_now, float3 ray_then, float3 moved, float3 light, float allow)
{
    float3 d = moved + ray_now * now - ray_then * then;
    float along = dot(light, d);
    return sqrt(max(dot(d, d) - along * along, 0.0f)) / (allow * now);
}

// Whether a refused word keeps a history, and then its light and its count.
bool shadow_history_keep(ShadowHistoryIn i, out float light_kept, out float count_kept)
{
    light_kept = 0.0f;
    count_kept = 0.0f;
    if (!(i.most > 0.0f) || any(i.old_uv <= 0.0f) || any(i.old_uv >= 1.0f))
    {
        return false;
    }
    Texture2D<float4> words = heap_tex2d(shadow_history_slot(i.table + 192u));
    Texture2D<float4> depth_now = heap_tex2d(shadow_history_slot(i.table + 224u));
    Texture2D<float4> depth_then = heap_tex2d(shadow_history_slot(i.table + 256u));
    Texture2D<float4> motion = heap_tex2d(shadow_history_slot(i.table + 288u));

    float3 row0 = float3(shadow_history_camera(i.camera, 16u), shadow_history_camera(i.camera, 20u), shadow_history_camera(i.camera, 24u));
    float3 row1 = float3(shadow_history_camera(i.camera, 28u), shadow_history_camera(i.camera, 32u), shadow_history_camera(i.camera, 36u));
    float3 row2 = float3(shadow_history_camera(i.camera, 40u), shadow_history_camera(i.camera, 44u), shadow_history_camera(i.camera, 48u));
    float2 uv = (float2(i.pixel) + 0.5f) * i.inv_size;
    float3 at_now = float3(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 1.0f);
    float3 at_then = float3(i.old_uv.x * 2.0f - 1.0f, 1.0f - i.old_uv.y * 2.0f, 1.0f);
    float3 ray_now = float3(dot(row0, at_now), dot(row1, at_now), dot(row2, at_now));
    float3 old0 = table_cbv(i.view_entry, 0u).xyz;
    float3 old1 = table_cbv(i.view_entry, 1u).xyz;
    float3 old2 = table_cbv(i.view_entry, 2u).xyz;
    float3 ray_then = float3(dot(old0, at_then), dot(old1, at_then), dot(old2, at_then));
    float3 moved = table_cbv(i.view_entry, 3u).xyz;
    // (8 pixels for the things held in the hand, else 48: the title's)
    float allow = i.tolerance * (i.depth < 0.0f ? 8.0f : 48.0f) * shadow_history_camera(i.camera, 4u) / i.size.y;

    uint2 words_size;
    depth_then.GetDimensions(words_size.x, words_size.y);
    if (any(abs(float2(words_size) * 2.0f - i.size) > 1.0f))
    {
        return false;
    }
    float here = abs(i.depth);
    int2 last = int2(i.size) - 1;
    int2 half_last = int2(words_size) - 1;
    int2 place = clamp(int2(floor(i.old_uv * i.size)) >> 1, 0, half_last);
    float before = abs(depth_then.Load(int3(place, 0)).x);
    if (shadow_history_gap(here, before, ray_now, ray_then, moved, i.light, allow) < 1.0f)
    {
        return false; // the surface was here and had no history: the title's start
    }

    // What the word was in the last frame must still stand within a pixel of its four and go along with
    // this surface: then only the turn or the jitter changed which of the two it is.
    float2 own_motion = motion.Load(int3(i.pixel, 0)).xy;
    float scale = shadow_history_camera(i.camera, 8u);
    float bias = shadow_history_camera(i.camera, 12u) + 1.0f;
    // (the farthest depth, whichever end of the buffer it is at: two such are the sky in both frames)
    float sky = max(abs(scale / bias), abs(scale / (bias - 1.0f)));
    bool still = false;
    for (int n = 0; n < 16 && !still; ++n)
    {
        int2 p = ((int2(i.pixel) >> 1) << 1) + int2(n % 4 - 1, n / 4 - 1);
        if (any(p < 0) || any(p > last))
        {
            continue;
        }
        float other = abs(scale / (bias - depth_now.Load(int3(p, 0)).x));
        bool same = shadow_history_gap(other, before, ray_now, ray_then, moved, i.light, allow) < 1.0f
            || min(other, before) >= min(0.9f * sky, 65000.0f);
        still = same && all(abs(motion.Load(int3(p, 0)).xy - own_motion) <= 0.5f);
    }
#if LARP_SHADOW_HISTORY < 2
    if (!still)
    {
        return false;
    }
#endif

    // The words about the place that were this surface.
    float weights = 0.0f;
    for (int dy = -1; dy <= 1; ++dy)
    {
        for (int dx = -1; dx <= 1; ++dx)
        {
            int2 w = place + int2(dx, dy);
            if (any(w < 0) || any(w > half_last))
            {
                continue;
            }
            uint word = asuint(words.Load(int3(w, 0)).x);
            uint count = (word >> 8u) & 15u;
            if (count == 0u
                || !(shadow_history_gap(here, abs(depth_then.Load(int3(w, 0)).x), ray_now, ray_then, moved, i.light, allow) < 1.0f))
            {
                continue;
            }
            float weight = (dx != 0 && dy != 0) ? 0.5f : 1.0f;
            float root = float(word & 255u) / 255.0f;
            light_kept += weight * root * root;
            count_kept += weight * float(count);
            weights += weight;
        }
    }
    if (weights > 0.0f)
    {
        light_kept /= weights;
        count_kept = min(count_kept / weights, i.most);
    }
#if LARP_SHADOW_HISTORY >= 2
    if (still && !(count_kept > 0.0f) && all(abs(i.old_uv * i.size - (float2(i.pixel) + 0.5f)) <= 1.0f))
    {
        uint word = asuint(words.Load(int3(place, 0)).x);
        uint count = (word >> 8u) & 15u;
        float low = 2.0f;
        float high = -1.0f;
        for (int r = 0; r < 4; ++r)
        {
            if (abs(1.0f - here / abs(i.depths[r])) < i.beside)
            {
                low = min(low, i.rays[r]);
                high = max(high, i.rays[r]);
            }
        }
        if (count != 0u && low <= high)
        {
            float root = float(word & 255u) / 255.0f;
            light_kept = clamp(root * root, low, high);
            count_kept = float(max(count >> 1u, 1u));
        }
    }
#endif
    if (!(count_kept > 0.0f))
    {
        return false;
    }
    if (i.sampled)
    {
        // (the title's blend of its own ray into a history it took)
        count_kept = min(count_kept + 1.0f, i.most);
        light_kept += (i.rays.x - light_kept) / max(count_kept, 1.0f);
    }
    return true;
}

#endif // LARP_SHADOW_HISTORY
