#ifndef LARP_NO_RT_RAYQUERY_INCLUDED
#define LARP_NO_RT_RAYQUERY_INCLUDED

#ifdef LARP_NO_INLINE_RT
// Host shim for inline RayQuery replacements when hardware ray tracing is off
// (LARP_HW_RT=0 / LARP_RT=0 / ray_tracing=off / DXR < 1.1). Every trace returns a
// clean miss with zero acceleration-structure reads, and -O3 strips t248..t250 /
// SFI0 tier-1.1 flags so the shader compiles and binds cleanly under no-rt.
#ifndef RaytracingAccelerationStructure
#define RaytracingAccelerationStructure ByteAddressBuffer
#endif

template<uint FLAGS>
struct LarpNoRtRayQuery
{
    float _tmax;

    void TraceRayInline(ByteAddressBuffer tlas, uint flags, uint mask, RayDesc ray)
    {
        _tmax = ray.TMax;
    }

    bool Proceed() { return false; }
    void Abort() {}
    void CommitNonOpaqueTriangleHit() {}

    float CandidateTriangleRayT() { return _tmax; }
    bool CandidateTriangleFrontFace() { return false; }
    float2 CandidateTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    uint CandidateInstanceID() { return 0u; }
    uint CandidateInstanceIndex() { return 0u; }
    uint CandidateInstanceContributionToHitGroupIndex() { return 0u; }
    uint CandidateGeometryIndex() { return 0u; }
    uint CandidatePrimitiveIndex() { return 0u; }

    uint CommittedStatus() { return 0u; }
    float CommittedRayT() { return _tmax; }
    bool CommittedTriangleFrontFace() { return false; }
    float2 CommittedTriangleBarycentrics() { return float2(0.0f, 0.0f); }
    uint CommittedInstanceID() { return 0u; }
    uint CommittedInstanceIndex() { return 0u; }
    uint CommittedInstanceContributionToHitGroupIndex() { return 0u; }
    uint CommittedGeometryIndex() { return 0u; }
    uint CommittedPrimitiveIndex() { return 0u; }
};

#define RayQuery LarpNoRtRayQuery
#endif

#endif
