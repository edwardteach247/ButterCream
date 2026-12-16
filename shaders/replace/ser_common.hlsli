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

// Traces a ray via DXR 1.2 `dx::HitObject::TraceRay` without invoking
// ClosestHit/Miss shaders (safe with a 1-entry RayGen-only SBT).
dx::HitObject larp_ser_trace(
    RaytracingAccelerationStructure scene,
    uint ray_flags,
    uint instance_mask,
    RayDesc ray)
{
    LarpSerEmptyPayload payload;
    payload.unused = 0u;
    return dx::HitObject::TraceRay(
        scene,
        ray_flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
        instance_mask,
        0u,
        0u,
        0u,
        ray,
        payload);
}

// Reorders threads by hit/miss + instance/geometry coherence for divergent
// post-trace shading / surface-cache fetches (e.g. DeferredGather).
void larp_ser_reorder_material(dx::HitObject hit)
{
    uint hint = 0u;
    if (hit.IsHit())
    {
        hint = 0x1000u
            | ((hit.GetInstanceIndex() & 0xFFu) << 4u)
            | (hit.GetGeometryIndex() & 0xFu);
    }
    dx::MaybeReorderThread(hit, hint, 13u);
}

// Reorders threads by hit/miss coherence (e.g. shadow passes where misses
// cascade to a second trace or skip stores).
void larp_ser_reorder_hit_miss(dx::HitObject hit)
{
    uint hint = hit.IsHit() ? 1u : 0u;
    dx::MaybeReorderThread(hit, hint, 1u);
}

// Reorders threads by hit + front/back facing + instance coherence (e.g.
// multi-ray depth / back-face classification loops).
void larp_ser_reorder_facing(dx::HitObject hit)
{
    uint hint = 0u;
    if (hit.IsHit())
    {
        uint facing = (hit.GetHitKind() == HIT_KIND_TRIANGLE_FRONT_FACE) ? 1u : 2u;
        hint = facing | ((hit.GetInstanceIndex() & 0x3Fu) << 2u);
    }
    dx::MaybeReorderThread(hit, hint, 8u);
}

#endif
