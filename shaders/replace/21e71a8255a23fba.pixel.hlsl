// 21e71a8255a23fba, pixel: TL_PS_NoDir_PBR_MATERIAL_SHEEN, the clustered deferred lighting of cloth (sheen and
// fuzz) with no directional light. The program is tl_pbr_lighting.hlsli with TL_SHEEN.

#define TL_SHEEN 1
#include "tl_pbr_lighting.hlsli"

PSOut main(float4 pos : SV_Position) { return tl_main(pos); }
