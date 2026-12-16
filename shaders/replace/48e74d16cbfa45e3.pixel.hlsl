// 48e74d16cbfa45e3, pixel: TL_PS_NoDir_PBR_MATERIAL_STANDARD, the clustered deferred lighting of standard
// materials with no directional light. The program is tl_pbr_lighting.hlsli.

#include "tl_pbr_lighting.hlsli"

PSOut main(float4 pos : SV_Position) { return tl_main(pos); }
