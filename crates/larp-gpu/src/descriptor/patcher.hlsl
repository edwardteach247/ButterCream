// V6-E3: GPU-Driven Write-Time Descriptor / Indirection Table Patcher.
//
// Compiles cleanly under both SM 6.x (`dxc -T cs_6_6 -E main -O3`) and FXC
// (`cs_5_1`) for runtime fallback via `crate::host::compile`.
//
// Root signature is built in Rust (`crate::host::root_signature_from_params`)
// rather than `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
//
// Root parameter layout:
//   slot 0 -> b0: PatchParams (8 x uint, 32 bytes, 16-byte aligned)
//   slot 1 -> t0: ByteAddressBuffer patch_records (PatchRecord[], 16 bytes each)
//   slot 2 -> t1: ByteAddressBuffer src_table     (uint[src_table_count])
//   slot 3 -> u0: RWByteAddressBuffer dst_table   (uint[dst_table_count])
//   slot 4 -> u1: RWByteAddressBuffer dst_meta    (uint[dst_meta_count])
//
// Equivalent StructuredBuffer<PatchRecord> layout (exact match with Rust
// `descriptor::mirror::patcher::PatchRecord`, 16 B / align 16):
//   struct PatchRecord {
//       uint dst_slot;
//       uint src_and_flags; // (flags << 24) | (src_or_phys & 0x00FFFFFFu)
//       uint meta;
//       uint epoch_lo;
//   };
//
// Note: Callers guarantee each `dst_slot` (and each physical `meta_slot`
// when `PATCH_FLAG_META_AT_PHYS` is set) appears at most once per dispatch
// via CPU-side last-write-wins coalescing in `PatchBatchEncoder`, so no
// atomics are needed and all writes are conflict-free. If any record sets
// `PATCH_FLAG_COPY_FROM_SRC`, `t1` (`src_table`) must not alias a slot written
// in `u0` (`dst_table`) during the same dispatch.

static const uint PATCH_FLAG_SET_NULL      = 1u << 0;
static const uint PATCH_FLAG_COPY_FROM_SRC = 1u << 1;
static const uint PATCH_FLAG_WRITE_META    = 1u << 2;
static const uint PATCH_FLAG_META_ONLY     = 1u << 3;
static const uint PATCH_FLAG_CLEAR_META    = 1u << 4;
static const uint PATCH_FLAG_META_AT_PHYS  = 1u << 5;

static const uint PATCH_FLAGS_SHIFT        = 24u;
static const uint PATCH_SRC_INDEX_MASK     = 0x00FFFFFFu;

cbuffer PatchParams : register(b0)
{
    uint patch_count;
    uint dst_table_count;
    uint null_phys_slot;
    uint src_byte_offset;
    uint src_table_count;
    uint dst_meta_count;
    uint dispatch_flags;
    uint batch_epoch_lo;
};

ByteAddressBuffer patch_records : register(t0);
ByteAddressBuffer src_table     : register(t1);
RWByteAddressBuffer dst_table   : register(u0);
RWByteAddressBuffer dst_meta    : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    if (idx >= patch_count)
    {
        return;
    }

    uint4 rec = patch_records.Load4(src_byte_offset + idx * 16u);
    uint dst_slot = rec.x;
    uint flags = rec.y >> PATCH_FLAGS_SHIFT;
    uint src_or_phys = rec.y & PATCH_SRC_INDEX_MASK;
    bool meta_only = (flags & PATCH_FLAG_META_ONLY) != 0u;
    bool meta_at_phys = (flags & PATCH_FLAG_META_AT_PHYS) != 0u;
    uint meta_slot = dst_slot;

    if (!meta_only)
    {
        if (dst_slot >= dst_table_count)
        {
            // Strictly protects the permanent `title_null` sentinel stored at
            // index `IndirectionTable::virtual_count`.
            return;
        }
        uint value;
        if ((flags & PATCH_FLAG_SET_NULL) != 0u)
        {
            value = null_phys_slot;
        }
        else if ((flags & PATCH_FLAG_COPY_FROM_SRC) != 0u)
        {
            value = (src_or_phys < src_table_count)
                ? src_table.Load(src_or_phys * 4u)
                : null_phys_slot;
        }
        else
        {
            value = src_or_phys;
        }
        dst_table.Store(dst_slot * 4u, value);
        if (meta_at_phys)
        {
            meta_slot = value;
        }
    }
    else if (meta_at_phys)
    {
        meta_slot = src_or_phys;
    }

    // Never clobber `dst_meta[null_phys_slot]` when clearing/nulling a virtual
    // slot under physical-indexed `SLOT_META` addressing.
    bool allow_meta = !meta_at_phys
        || ((flags & PATCH_FLAG_SET_NULL) == 0u && meta_slot != null_phys_slot);
    if (allow_meta && meta_slot < dst_meta_count)
    {
        if ((flags & PATCH_FLAG_CLEAR_META) != 0u)
        {
            dst_meta.Store(meta_slot * 4u, 0u);
        }
        else if ((flags & PATCH_FLAG_WRITE_META) != 0u)
        {
            dst_meta.Store(meta_slot * 4u, rec.z);
        }
    }
}
