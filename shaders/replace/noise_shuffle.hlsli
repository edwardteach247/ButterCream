// RT-CYCLE (LARP_RT_NOISE_SHUFFLE, larp-gpu shader_replace.rs): the blue-noise volume the title's
// ray-traced shadow and reflection passes read (128 x 128 x 8 values in a typed buffer, read at
// x | y << 7 | layer << 14) takes its layer from a frame count: layer = (counter << shift >> 14) & 7,
// shift 14 for the full-rate programs (a new layer each frame, 8 frames a pass through the layers),
// 13, 12 and 11 for the half-, quarter- and eighth-rate ones (16, 32 and 64 frames a pass). After
// one pass a pixel reads the same 8 values again in the same order, so whatever noise the pass
// leaves repeats exactly with the pass's period (the 32-frame cycle measured under the bridge).
//
// With LARP_NOISE_SHUFFLE defined (the `noise-shuffle` builds, read only with LARP_RT_NOISE_SHUFFLE=1)
// each pass reads the volume moved by an offset in x and y (wrapping at 128, the volume's tile) taken
// from a hash of the pass's number, counter >> (17 - shift): within a pass the layers and their order
// are the title's, from one pass to the next a pixel reads another 8 values. Without the define
// (every default build) LARP_NOISE_AT(index, counter, shift) is (index) and the text the compiler
// sees is today's.
//
// Diagnostics (RT-CYCLE controls, never defaults; built only with LARP_NOISE_DIAG_BUILDS=1 at build
// time): LARP_NOISE_FREEZE (`noise-freeze`) reads layer 0 always, no pass through the layers;
// LARP_NOISE_OFFSET=<n>u (`noise-plus<n>`) reads the layer of counter + n, the title's sequence moved
// by n counts (n frames for the programs whose counter is the frame). With LARP_NOISE_GATE as well
// (the `-alt` builds) either does so only while bit 7 of the program's own counter is set: 128 counts
// as the title has it, 128 changed, so one capture holds both and its two halves can be compared.
//
// The final composite's dither (7c649c422f6208e4, PS_Composite: a 64 x 64 x 32 texture array at
// x & 63, y & 63 and layer frame & 31, the frame the dword at 0x5f0 of its raw view) goes through
// LARP_DITHER_LAYER(layer, frame): (layer) in every default build; LARP_DITHER_FREEZE (`dither-freeze`)
// layer 0; LARP_DITHER_OFFSET=<n>u (`dither-plus<n>`) the layer of frame + n; LARP_DITHER_STAMP
// (`dither-stamp`) leaves the dither and writes the frame word into the picture's top left corner.
// LARP_DITHER_GATE gates the dither's freeze or offset by bit 7 of its frame word likewise.
#ifndef LARP_NOISE_SHUFFLE_HLSLI
#define LARP_NOISE_SHUFFLE_HLSLI

#if defined(LARP_NOISE_SHUFFLE)
// lowbias32 (C. Wellons): every bit of the pass number moves both offsets.
uint larp_noise_hash(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// `index` read as x | y << 7 | layer << 14 (and whatever lies above, kept), moved by the pass's
// offset in x and y modulo 128; the layer is untouched.
uint larp_noise_shuffle(uint index, uint counter, uint shift)
{
    uint h = larp_noise_hash(counter >> (17u - shift));
    uint dx = h & 127u;
    uint dy = (h >> 7u) & 127u;
    return (index & ~16383u) | ((index + dx) & 127u) | ((index + (dy << 7u)) & 16256u);
}
#define LARP_NOISE_AT(index, counter, shift) larp_noise_shuffle((index), (counter), (shift))
#elif defined(LARP_NOISE_FREEZE) && defined(LARP_NOISE_GATE)
#define LARP_NOISE_AT(index, counter, shift) ((((counter) & 128u) != 0u) ? ((index) & ~114688u) : (index))
#elif defined(LARP_NOISE_FREEZE)
#define LARP_NOISE_AT(index, counter, shift) ((index) & ~114688u)
#elif defined(LARP_NOISE_OFFSET) && defined(LARP_NOISE_GATE)
#define LARP_NOISE_AT(index, counter, shift) ((((counter) & 128u) != 0u) ? (((index) & ~114688u) | ((((counter) + LARP_NOISE_OFFSET) << (shift)) & 114688u)) : (index))
#elif defined(LARP_NOISE_OFFSET)
#define LARP_NOISE_AT(index, counter, shift) (((index) & ~114688u) | ((((counter) + LARP_NOISE_OFFSET) << (shift)) & 114688u))
#else
#define LARP_NOISE_AT(index, counter, shift) (index)
#endif

#if defined(LARP_DITHER_FREEZE) && defined(LARP_DITHER_GATE)
#define LARP_DITHER_LAYER(layer, frame) ((((frame) & 128u) != 0u) ? 0u : (layer))
#elif defined(LARP_DITHER_FREEZE)
#define LARP_DITHER_LAYER(layer, frame) 0u
#elif defined(LARP_DITHER_OFFSET) && defined(LARP_DITHER_GATE)
#define LARP_DITHER_LAYER(layer, frame) ((((frame) & 128u) != 0u) ? (((frame) + LARP_DITHER_OFFSET) & 31u) : (layer))
#elif defined(LARP_DITHER_OFFSET)
#define LARP_DITHER_LAYER(layer, frame) (((frame) + LARP_DITHER_OFFSET) & 31u)
#else
#define LARP_DITHER_LAYER(layer, frame) (layer)
#endif

#ifdef LARP_DITHER_STAMP
// The frame word as a clock in the picture (`dither-stamp`, diagnostic): the top row of cells of 8 x 8
// pixels, 24 across from the left, cell i white where bit i of the word is set and black where not.
void larp_stamp(inout float4 target, float2 position, uint frame)
{
    uint cell = uint(position.x) / 8u;
    if (uint(position.y) < 8u && cell < 24u)
    {
        float v = ((frame >> cell) & 1u) != 0u ? 1.0f : 0.0f;
        target = float4(v, v, v, v);
    }
}
#endif

#endif
