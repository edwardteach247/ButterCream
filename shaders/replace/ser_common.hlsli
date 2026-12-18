#ifndef LARP_SER_COMMON_INCLUDED
#define LARP_SER_COMMON_INCLUDED

// DXR 1.2 Shader Execution Reordering (`lib_6_9`) helpers for converted RT
// compute passes (`V3-6.1`). Strictly gated at runtime on
// `hostcaps::ser_actually_reorders()` + `LARP_RT_SER`, so hardware without
// real SER reordering keeps the `cs_6_6` / `cs_6_10` compute replacement.

struct [raypayload] LarpSerEmptyPayload
{
    uint unused : write(caller) : read(closesthit);
};

// Reconstructs the 32-lane compute-group `(WorkGroupID, LocalInvocationIndex)`
// from `DispatchRaysIndex()` when dispatched with
// `Width = group_count_x * 32`, `Height = group_count_y`, `Depth = group_count_z`.
uint3 larp_ser_group_id_32()
{
    uint3 idx = DispatchRaysIndex();
    return uint3(idx.x >> 5u, idx.y, idx.z);
}

uint larp_ser_local_index_32()
{
    return DispatchRaysIndex().x & 31u;
}

// NOTE (V5-B2 / GH #10E/#13): All `6_9/*.raygen.hlsl` SER shaders use inline
// `RayQuery<...>` + hint-only `dx::MaybeReorderThread(hint, bits)` because the
// RayGen-only RTPSO has NULL `HitGroupTable` and `MissShaderTable` (calling
// `dx::HitObject::TraceRay` / `MaybeReorderThread(HitObject, ...)` with NULL
// hit/miss tables is DXR 1.2 spec UB and caused Blackwell 0x887A0006 TDRs).

// Hint-only coherence reorder helpers safe with a 1-entry RayGen-only SBT.
void larp_ser_reorder_material_hint(bool hit, uint instance_idx, uint geom_idx)
{
    uint hint = 0u;
    if (hit)
    {
        hint = 0x1000u
            | ((instance_idx & 0xFFu) << 4u)
            | (geom_idx & 0xFu);
    }
    dx::MaybeReorderThread(hint, 13u);
}

void larp_ser_reorder_hit_miss_hint(bool hit)
{
    dx::MaybeReorderThread(hit ? 1u : 0u, 1u);
}

void larp_ser_reorder_facing_hint(bool hit, bool front_face, uint instance_idx)
{
    uint hint = 0u;
    if (hit)
    {
        uint facing = front_face ? 1u : 2u;
        hint = facing | ((instance_idx & 0x3Fu) << 2u);
    }
    dx::MaybeReorderThread(hint, 8u);
}

#endif
