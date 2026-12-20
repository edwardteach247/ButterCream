// Shared SM 6.10 DXR Triangle Position Fetch helper (`W13F-1`).
// Included optionally by SM 6.10 replacement shaders (`shaders/replace/6_10/`).
// Requires DXC with `cs_6_10` support (e.g. `sm610-preview` `dxcompiler 1.10.2611.19`+;
// Windows SDK `10.0.26100.0` `dxcompiler 1.9.2602.17` rejects `-T cs_6_10`).

#ifndef LARP_SM610_POSITION_FETCH_HELPER_HLSLI
#define LARP_SM610_POSITION_FETCH_HELPER_HLSLI

#ifndef LARP_HAS_SM610_POSFETCH
#define LARP_HAS_SM610_POSFETCH \
    (__SHADER_TARGET_MAJOR > 6 || (__SHADER_TARGET_MAJOR == 6 && __SHADER_TARGET_MINOR >= 10))
#endif

#if LARP_HAS_SM610_POSFETCH
// Fetches object-space triangle vertex positions `(v0, v1, v2)` directly from a
// BLAS built with `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS`
// (`0x100`), avoiding `u254` position-pool SRV traffic and extra VRAM copies.
template<uint RayFlags>
bool larp_fetch_committed_triangle_positions(
    RayQuery<RayFlags> q,
    out float3 p0,
    out float3 p1,
    out float3 p2)
{
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        p0 = float3(0.0f, 0.0f, 0.0f);
        p1 = float3(0.0f, 0.0f, 0.0f);
        p2 = float3(0.0f, 0.0f, 0.0f);
        return false;
    }
    BuiltInTrianglePositions positions = q.CommittedTriangleObjectPositions();
    p0 = positions.p0;
    p1 = positions.p1;
    p2 = positions.p2;
    return true;
}

// Transforms fetched object-space triangle vertices into world space using the
// committed instance's 3x4 `ObjectToWorld` matrix.
template<uint RayFlags>
bool larp_fetch_committed_triangle_world_positions(
    RayQuery<RayFlags> q,
    out float3 w0,
    out float3 w1,
    out float3 w2)
{
    float3 p0, p1, p2;
    if (!larp_fetch_committed_triangle_positions(q, p0, p1, p2)) {
        w0 = p0;
        w1 = p1;
        w2 = p2;
        return false;
    }
    float3x4 o2w = q.CommittedObjectToWorld3x4();
    w0 = mul(o2w, float4(p0, 1.0f));
    w1 = mul(o2w, float4(p1, 1.0f));
    w2 = mul(o2w, float4(p2, 1.0f));
    return true;
}
#endif // LARP_HAS_SM610_POSFETCH

#endif // LARP_SM610_POSITION_FETCH_HELPER_HLSLI
