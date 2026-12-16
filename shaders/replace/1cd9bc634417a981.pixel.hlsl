// 1cd9bc634417a981, pixel: TL_PS_PBR_MATERIAL_STANDARD, the clustered deferred lighting of standard
// materials with the directional light. The program is tl_pbr_lighting.hlsli with tl_pbr_sun.hlsli.

#define TL_SUN 1
#include "tl_pbr_lighting.hlsli"

PSOut main(float4 pos : SV_Position) { return tl_main(pos); }
