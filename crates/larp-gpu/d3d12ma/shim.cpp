// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"
#include <unordered_map>

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

struct AllocInfoKey {
    UINT64 width;
    UINT32 height;
    UINT32 dimension;
    UINT16 depth_or_array;
    UINT16 mip_levels;
    UINT32 format;
    UINT32 sample_count;
    UINT32 sample_quality;
    UINT32 layout;
    UINT32 flags;

    bool operator==(const AllocInfoKey& o) const {
        return width == o.width && height == o.height && dimension == o.dimension &&
               depth_or_array == o.depth_or_array && mip_levels == o.mip_levels &&
               format == o.format && sample_count == o.sample_count &&
               sample_quality == o.sample_quality && layout == o.layout && flags == o.flags;
    }
};

struct AllocInfoKeyHash {
    size_t operator()(const AllocInfoKey& k) const {
        UINT64 h = 14695981039346656037ULL;
        auto mix = [&](UINT64 v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.width);
        mix((static_cast<UINT64>(k.height) << 32) | k.dimension);
        mix((static_cast<UINT64>(k.depth_or_array) << 48) | (static_cast<UINT64>(k.mip_levels) << 32) | k.format);
        mix((static_cast<UINT64>(k.sample_count) << 32) | k.sample_quality);
        mix((static_cast<UINT64>(k.layout) << 32) | k.flags);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct AllocInfoCached {
    D3D12_RESOURCE_ALLOCATION_INFO whole;
    D3D12_RESOURCE_ALLOCATION_INFO small_4k;
    bool has_small;
};

static const size_t ALLOC_INFO_CACHE_CAP = 16384;
static const size_t TLS_INFO_SLOTS = 128;

typedef int (*LarpMayGrowFn)(UINT64 block_bytes);

static const int POOL_COUNT = 5;
static const UINT64 REGULAR_SPLIT_BYTES = 512ULL << 10;
static const UINT64 SMALL_SPLIT_BYTES = 16ULL << 10;

struct Heaps {
    D3D12MA::Allocator* allocator;
    // [0] regular non-RT/DS <= 512 KiB (or all regular non-RT/DS when !sharded),
    // [1] regular non-RT/DS > 512 KiB,
    // [2] RT/DS targets (MSAA allowed, optional high residency priority),
    // [3] 4 KiB small non-RT/DS <= 16 KiB (or all 4 KiB small when !sharded),
    // [4] 4 KiB small non-RT/DS > 16 KiB.
    D3D12MA::Pool* pools[POOL_COUNT];
    UINT64 block;
    bool sharded;
    SRWLOCK info_lock;
    std::unordered_map<AllocInfoKey, AllocInfoCached, AllocInfoKeyHash> info_cache;
};

static bool sharded_pools_enabled() {
    char buf[32] = {};
    DWORD n = GetEnvironmentVariableA("LARP_D3D12MA_SHARDS", buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0 || n >= sizeof(buf)) return true;
    const char* s = buf;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    size_t len = 0;
    while (s[len] != '\0') ++len;
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) --len;
    auto eq_ci = [&](const char* lit, size_t lit_len) {
        if (len != lit_len) return false;
        for (size_t i = 0; i < lit_len; ++i) {
            char c = s[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
            if (c != lit[i]) return false;
        }
        return true;
    };
    return !(eq_ci("0", 1) || eq_ci("off", 3) || eq_ci("false", 5));
}

static D3D12MA::Pool* pick_pool(Heaps* heaps, bool on_small, int target, UINT64 size) {
    if (target) {
        return heaps->pools[2];
    }
    if (on_small) {
        return heaps->pools[(heaps->sharded && size > SMALL_SPLIT_BYTES) ? 4 : 3];
    }
    return heaps->pools[(heaps->sharded && size > REGULAR_SPLIT_BYTES) ? 1 : 0];
}

struct AllocInfoTlsEntry {
    const Heaps* heaps;
    AllocInfoKey key;
    AllocInfoCached value;
};

static thread_local AllocInfoTlsEntry tls_info_cache[TLS_INFO_SLOTS] = {};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps of `block` bytes.
extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, int rtds_high_priority, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps made = {};
    made.block = block;
    const bool sharded = sharded_pools_enabled();
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < POOL_COUNT; ++i) {
        const bool is_target = (i == 2);
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(is_target) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        // Non-RT/DS pools ([0], [1], [3], [4]) never hold MSAA textures; denying MSAA on
        // them drops D3D12 heap alignment from 4 MiB to 64 KiB, saving WDDM padding.
        pool.Flags = is_target ? D3D12MA::POOL_FLAG_NONE : D3D12MA::POOL_FLAG_MSAA_TEXTURES_ALWAYS_COMMITTED;
        pool.BlockSize = block;
        // Keep one block warm for primary pools ([0] regular <=512 KiB, [2] RT/DS targets,
        // [3] 4 KiB <=16 KiB) so transitions never stall on 0<->1 block churn; overflow
        // shards ([1] regular >512 KiB, [4] 4 KiB >16 KiB) start at 0 blocks.
        pool.MinBlockCount = (i == 0 || i == 2 || i == 3) ? 1 : 0;
        if (rtds_high_priority && is_target) {
            pool.ResidencyPriority = D3D12_RESIDENCY_PRIORITY_HIGH;
        }
        hr = made.allocator->CreatePool(&pool, &made.pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return hr;
    }
    Heaps* out = new Heaps();
    out->allocator = made.allocator;
    for (int i = 0; i < POOL_COUNT; ++i) out->pools[i] = made.pools[i];
    out->block = block;
    out->sharded = sharded;
    InitializeSRWLock(&out->info_lock);
    out->info_cache.reserve(2048);
    *heaps = out;
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = device->GetResourceAllocationInfo(0, 1, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// Resolves `GetResourceAllocationInfo` for default alignment (and 4 KiB small
// alignment when eligible), caching immutable device answers by exact shape
// under a shared SRWLOCK to eliminate redundant D3D12 runtime/UMD crossings
// across thousands of repeated streamed mip shapes.
static bool cached_alloc_info(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                              AllocInfoCached* out) {
    if (asked->Alignment != 0) {
        D3D12_RESOURCE_DESC desc = *asked;
        out->whole = device->GetResourceAllocationInfo(0, 1, &desc);
        if (out->whole.SizeInBytes == UINT64_MAX) return false;
        out->small_4k = out->whole;
        out->has_small = false;
        return true;
    }
    const AllocInfoKey key = {
        asked->Width,
        asked->Height,
        static_cast<UINT32>(asked->Dimension),
        asked->DepthOrArraySize,
        asked->MipLevels,
        static_cast<UINT32>(asked->Format),
        asked->SampleDesc.Count,
        asked->SampleDesc.Quality,
        static_cast<UINT32>(asked->Layout),
        static_cast<UINT32>(asked->Flags),
    };
    // Lock-free per-thread L1 direct-mapped cache in front of `info_lock`
    // (`LARP_TEXHEAP_FAST=cache` / LarpCeption f23fa82, NoxVI / REA): eliminates
    // cross-thread SRWLOCK atomic traffic across streaming/detile workers.
    const size_t tls_idx = AllocInfoKeyHash{}(key) & (TLS_INFO_SLOTS - 1);
    AllocInfoTlsEntry& tls_slot = tls_info_cache[tls_idx];
    if (tls_slot.heaps == heaps && tls_slot.key == key) {
        *out = tls_slot.value;
        return out->whole.SizeInBytes != UINT64_MAX;
    }
    AcquireSRWLockShared(&heaps->info_lock);
    auto it = heaps->info_cache.find(key);
    if (it != heaps->info_cache.end()) {
        *out = it->second;
        ReleaseSRWLockShared(&heaps->info_lock);
        tls_slot.heaps = heaps;
        tls_slot.key = key;
        tls_slot.value = *out;
        return out->whole.SizeInBytes != UINT64_MAX;
    }
    ReleaseSRWLockShared(&heaps->info_lock);

    D3D12_RESOURCE_DESC desc = *asked;
    AllocInfoCached computed = {};
    computed.whole = device->GetResourceAllocationInfo(0, 1, &desc);
    if (computed.whole.SizeInBytes == UINT64_MAX) return false;
    computed.small_4k = computed.whole;
    computed.has_small = on_4k(device, &desc, &computed.small_4k);

    AcquireSRWLockExclusive(&heaps->info_lock);
    if (heaps->info_cache.size() < ALLOC_INFO_CACHE_CAP) {
        heaps->info_cache.emplace(key, computed);
    }
    ReleaseSRWLockExclusive(&heaps->info_lock);
    tls_slot.heaps = heaps;
    tls_slot.key = key;
    tls_slot.value = computed;
    *out = computed;
    return true;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4. When `late_grow` is non-null, existing heaps are tried
// first with `ALLOCATION_FLAG_NEVER_ALLOCATE` and `late_grow(block)` is queried only if a new heap
// block is actually needed (eliminating per-texture `cardmem::may_grow` lock traffic).
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     LarpMayGrowFn late_grow, ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    *how = 0;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    if (info->SizeInBytes > heaps->block || desc->SampleDesc.Count > 1) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &piece);
        *how = 2;
    } else {
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = pick_pool(heaps, on_small, target, info->SizeInBytes);
        // Use D3D12MA's default O(1) TLSF first-fit (`nextListIndex`) instead of
        // `STRATEGY_MIN_MEMORY` (which linearly walks `prevListIndex` under the
        // exclusive pool mutex, causing 35-51 ms `create_tex` lock-convoy hitches).
        if (late_grow != nullptr) {
            in.Flags = D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            if (FAILED(hr)) {
                const int may = late_grow(heaps->block);
                in.Flags = D3D12MA::ALLOCATION_FLAG_NONE;
                hr = heaps->allocator->AllocateMemory(&in, info, &piece);
                if (!may) {
                    *how = 1;
                }
            }
        } else {
            in.Flags = grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            if (FAILED(hr) && !grow) {
                in.Flags = D3D12MA::ALLOCATION_FLAG_NONE;
                hr = heaps->allocator->AllocateMemory(&in, info, &piece);
                *how = 1;
            }
        }
    }
    if (FAILED(hr)) return hr;
    hr = device->CreatePlacedResource(piece->GetHeap(), piece->GetOffset(), desc, state, nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

static HRESULT texture_with(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                            D3D12_RESOURCE_STATES state, BOOL grow, LarpMayGrowFn late_grow,
                            ID3D12Resource** texture, UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    AllocInfoCached info_set = {};
    if (!cached_alloc_info(heaps, device, asked, &info_set)) return E_INVALIDARG;
    D3D12_RESOURCE_DESC desc = *asked;
    if (info_set.has_small) {
        desc.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        *bytes = info_set.small_4k.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info_set.small_4k, true, state, grow, late_grow, texture, how))) {
            *how += 4;
            *saved = info_set.whole.SizeInBytes - info_set.small_4k.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = info_set.whole.SizeInBytes;
    return place(heaps, device, &desc, &info_set.whole, false, state, grow, late_grow, texture, how);
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    return texture_with(heaps, device, asked, state, grow, nullptr, texture, bytes, how, saved);
}

// `larp_d3d12ma_texture` with late budget query: tries existing heaps first and queries `late_grow`
// only when a pool needs a new block.
extern "C" HRESULT larp_d3d12ma_texture_late(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                                D3D12_RESOURCE_STATES state, LarpMayGrowFn late_grow,
                                                ID3D12Resource** texture, UINT64* bytes, UINT32* how, UINT64* saved) {
    return texture_with(heaps, device, asked, state, TRUE, late_grow, texture, bytes, how, saved);
}

static HRESULT alloc_with(
    Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked, BOOL grow, LarpMayGrowFn late_grow,
    BOOL allow_4k, ID3D12Heap** out_heap, UINT64* out_offset, void** out_piece, UINT64* out_bytes,
    UINT64* out_alignment, UINT32* out_how, UINT64* out_saved) {
    *out_heap = nullptr;
    *out_offset = 0;
    *out_piece = nullptr;
    *out_bytes = 0;
    *out_alignment = 0;
    *out_how = 0;
    *out_saved = 0;
    AllocInfoCached info_set = {};
    if (!cached_alloc_info(heaps, device, asked, &info_set)) return E_INVALIDARG;
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = info_set.whole;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    bool on_small = false;
    if (allow_4k && info_set.has_small) {
        desc.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        info = info_set.small_4k;
        on_small = true;
    }
    if (info.SizeInBytes > heaps->block || desc.SampleDesc.Count > 1) {
        return E_OUTOFMEMORY;
    }
    const int target = (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::ALLOCATION_DESC in = {};
    in.CustomPool = pick_pool(heaps, on_small, target, info.SizeInBytes);
    // Use D3D12MA's default O(1) TLSF first-fit (`nextListIndex`) instead of
    // `STRATEGY_MIN_MEMORY` to eliminate exclusive pool-mutex streaming hitches.
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    UINT32 how = 0;
    if (late_grow != nullptr) {
        in.Flags = D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
        hr = heaps->allocator->AllocateMemory(&in, &info, &piece);
        if (FAILED(hr)) {
            const int may = late_grow(heaps->block);
            in.Flags = D3D12MA::ALLOCATION_FLAG_NONE;
            hr = heaps->allocator->AllocateMemory(&in, &info, &piece);
            if (!may) {
                how = 1;
            }
        }
    } else {
        in.Flags = grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
        hr = heaps->allocator->AllocateMemory(&in, &info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = D3D12MA::ALLOCATION_FLAG_NONE;
            hr = heaps->allocator->AllocateMemory(&in, &info, &piece);
            how = 1;
        }
    }
    if (FAILED(hr) || !piece) return FAILED(hr) ? hr : E_OUTOFMEMORY;
    *out_heap = piece->GetHeap();
    *out_offset = piece->GetOffset();
    *out_piece = piece;
    *out_bytes = info.SizeInBytes;
    *out_alignment = desc.Alignment;
    if (on_small) {
        how += 4;
        *out_saved = whole.SizeInBytes - info.SizeInBytes;
    }
    *out_how = how;
    return S_OK;
}

// Allocates a D3D12MA piece for a texture of `asked` without calling `CreatePlacedResource`,
// so the Rust caller can call `ID3D12Device10::CreatePlacedResource2` (with enhanced barrier
// initial layout, clear value, and castable formats) and then attach the piece via
// `larp_d3d12ma_attach_piece` (or release it via `larp_d3d12ma_release_piece` on failure).
// Returns E_OUTOFMEMORY for textures larger than `heaps->block` so the caller commits them.
extern "C" HRESULT larp_d3d12ma_alloc(
    Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked, BOOL grow, BOOL allow_4k,
    ID3D12Heap** out_heap, UINT64* out_offset, void** out_piece, UINT64* out_bytes, UINT64* out_alignment,
    UINT32* out_how, UINT64* out_saved) {
    return alloc_with(heaps, device, asked, grow, nullptr, allow_4k, out_heap, out_offset, out_piece, out_bytes,
                      out_alignment, out_how, out_saved);
}

extern "C" HRESULT larp_d3d12ma_alloc_late(
    Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked, LarpMayGrowFn late_grow, BOOL allow_4k,
    ID3D12Heap** out_heap, UINT64* out_offset, void** out_piece, UINT64* out_bytes, UINT64* out_alignment,
    UINT32* out_how, UINT64* out_saved) {
    return alloc_with(heaps, device, asked, TRUE, late_grow, allow_4k, out_heap, out_offset, out_piece, out_bytes,
                      out_alignment, out_how, out_saved);
}

// Attaches `piece` to `texture`'s private data and drops the caller's temporary ref on `piece`.
extern "C" HRESULT larp_d3d12ma_attach_piece(ID3D12Resource* texture, void* piece_raw) {
    D3D12MA::Allocation* piece = static_cast<D3D12MA::Allocation*>(piece_raw);
    HRESULT hr = texture->SetPrivateDataInterface(PIECE, piece);
    piece->Release();
    return hr;
}

// Releases an unattached `piece` (when `CreatePlacedResource2` fails).
extern "C" void larp_d3d12ma_release_piece(void* piece_raw) {
    if (piece_raw) {
        static_cast<D3D12MA::Allocation*>(piece_raw)->Release();
    }
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own atomic counts; no pass over its heaps, no mutex, no DXGI QueryVideoMemoryInfo syscall).
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Statistics stats = {};
    heaps->allocator->GetLocalStatistics(&stats);
    *all = stats.BlockBytes;
    *taken = stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `larp_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}
