// 78a7a69c077ecfdc, pixel: TL_PS_PBR_MATERIAL_SHEEN, the clustered deferred lighting of cloth materials with
// the directional light. The program is tl_pbr_lighting.hlsli with the cloth terms and tl_pbr_sun.hlsli.

#define TL_SHEEN 1
#define TL_SUN 1
#include "tl_pbr_lighting.hlsli"

PSOut main(float4 pos : SV_Position) { return tl_main(pos); }
