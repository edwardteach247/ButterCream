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
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <new>
#include <tuple>
#include <utility>
#include <vector>

// D3D12 Tight Alignment (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`, Agility SDK 1.616+).
// Defined explicitly so headers without Agility SDK 1.616+ enums compile cleanly.
static constexpr D3D12_RESOURCE_FLAGS LARP_TIGHT_ALIGNMENT_FLAG =
    static_cast<D3D12_RESOURCE_FLAGS>(0x400);
static constexpr D3D12_FEATURE LARP_FEATURE_TIGHT_ALIGNMENT =
    static_cast<D3D12_FEATURE>(54);

struct LarpTightAlignmentFeature {
    UINT32 SupportTier;
};

static bool env_eq_ci(const char* name, const char* a, const char* b = nullptr, const char* c = nullptr, const char* d = nullptr) {
    char buf[32] = {};
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0 || n >= sizeof(buf)) return false;
    const char* s = buf;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    size_t len = 0;
    while (s[len] != '\0') ++len;
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) --len;
    auto match = [&](const char* lit) {
        if (!lit) return false;
        size_t i = 0;
        for (; lit[i] != '\0'; ++i) {
            if (i >= len) return false;
            char ch = s[i];
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
            if (ch != lit[i]) return false;
        }
        return i == len;
    };
    return match(a) || match(b) || match(c) || match(d);
}

static bool probe_tight_alignment(ID3D12Device* device) {
    if (env_eq_ci("LARP_TIGHT_ALIGNMENT", "0", "off", "false", "no")) return false;
    LarpTightAlignmentFeature feat = {};
    const HRESULT hr = device->CheckFeatureSupport(LARP_FEATURE_TIGHT_ALIGNMENT, &feat, sizeof(feat));
    return SUCCEEDED(hr) && feat.SupportTier >= 1;
}

// `V3-4.5` (D-OFF #8): Auto-gate `ALLOCATION_FLAG_STRATEGY_MIN_MEMORY` on
// `cardmem::low_vram()` (`< 10 GiB` GPUs) when `LARP_TEXHEAP_FIT` is unset,
// preserving O(1) TLSF first-fit (`ALLOCATION_FLAG_NONE`) on `>= 10 GiB` cards.
static std::atomic<int> g_texheap_low_vram{0};
static std::atomic<int> g_texheap_ultra_low_vram{0};
static std::atomic<UINT64> g_texheap_ultra_large_mb{16};

extern "C" void larp_d3d12ma_set_low_vram(int low_vram) {
    g_texheap_low_vram.store(low_vram ? 1 : 0, std::memory_order_relaxed);
}

extern "C" void larp_d3d12ma_set_ultra_low_vram(int ultra_low_vram) {
    g_texheap_ultra_low_vram.store(ultra_low_vram ? 1 : 0, std::memory_order_relaxed);
}

extern "C" void larp_d3d12ma_set_ultra_large_mb(UINT64 mb) {
    const UINT64 clamped = mb < 16ULL ? 16ULL : (mb > 64ULL ? 64ULL : mb);
    g_texheap_ultra_large_mb.store(clamped, std::memory_order_relaxed);
}

static D3D12MA::ALLOCATION_FLAGS texheap_fit_strategy() {
    static const int env_override = []() -> int {
        if (env_eq_ci("LARP_TEXHEAP_FIT", "min", "min_memory", "min-memory")) return 1;
        if (env_eq_ci("LARP_TEXHEAP_FIT", "0", "none", "fast", "default")) return 2;
        return 0;
    }();
    if (env_override == 1) return D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY;
    if (env_override == 2) return D3D12MA::ALLOCATION_FLAG_NONE;
    return g_texheap_low_vram.load(std::memory_order_relaxed)
        ? D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY
        : D3D12MA::ALLOCATION_FLAG_NONE;
}

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

// Exact field-wise key for per-device GetResourceAllocationInfo(0, 1, &desc) caching
// (adapted from L3-vibox c7b4606d, GPL-3.0-or-later). Alignment is part of the key so
// default (0) and 4 KiB (4096) probes stay strictly distinct.
struct AllocKey {
    UINT32 dimension;
    UINT64 alignment;
    UINT64 width;
    UINT32 height;
    UINT16 depth_or_array;
    UINT16 mip_levels;
    UINT32 format;
    UINT32 sample_count;
    UINT32 sample_quality;
    UINT32 layout;
    UINT32 flags;
};

static inline AllocKey make_alloc_key(const D3D12_RESOURCE_DESC* d) noexcept {
    AllocKey k = {};
    k.dimension = static_cast<UINT32>(d->Dimension);
    k.alignment = d->Alignment;
    k.width = d->Width;
    k.height = d->Height;
    k.depth_or_array = d->DepthOrArraySize;
    k.mip_levels = d->MipLevels;
    k.format = static_cast<UINT32>(d->Format);
    k.sample_count = d->SampleDesc.Count;
    k.sample_quality = d->SampleDesc.Quality;
    k.layout = static_cast<UINT32>(d->Layout);
    k.flags = static_cast<UINT32>(d->Flags);
    return k;
}

static inline bool alloc_key_eq(const AllocKey& a, const AllocKey& b) noexcept {
    return a.dimension == b.dimension && a.alignment == b.alignment && a.width == b.width &&
           a.height == b.height && a.depth_or_array == b.depth_or_array &&
           a.mip_levels == b.mip_levels && a.format == b.format &&
           a.sample_count == b.sample_count && a.sample_quality == b.sample_quality &&
           a.layout == b.layout && a.flags == b.flags;
}

static inline UINT64 alloc_key_hash(const AllocKey& k) noexcept {
    UINT64 h = 14695981039346656037ULL;
    auto mix = [&](UINT64 v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(k.width);
    mix((static_cast<UINT64>(k.height) << 32) | k.format);
    mix(k.alignment);
    mix((static_cast<UINT64>(k.dimension) << 48) | (static_cast<UINT64>(k.depth_or_array) << 32) |
        (static_cast<UINT64>(k.mip_levels) << 16) | k.layout);
    mix((static_cast<UINT64>(k.flags) << 32) | (static_cast<UINT64>(k.sample_count) << 16) |
        k.sample_quality);
    return h ^ (h >> 33);
}

struct AllocInfoCached {
    D3D12_RESOURCE_ALLOCATION_INFO whole;
    D3D12_RESOURCE_ALLOCATION_INFO small_4k;
    D3D12_RESOURCE_ALLOCATION_INFO tight;
    bool has_small;
    bool has_tight;
};

static constexpr UINT32 ALLOC_CACHE_CAP = 4096;
static constexpr UINT32 ALLOC_CACHE_MAX_LOAD = ALLOC_CACHE_CAP / 2;
static const size_t TLS_INFO_SLOTS = 512;

struct AllocSlot {
    AllocKey key;
    AllocInfoCached value;
    bool occupied;
};

typedef int (*LarpMayGrowFn)(UINT64 block_bytes);

// Pool layout:
//  [0]     regular non-RT/DS <= 512 KiB (or all regular non-RT/DS when !sharded)
//  [1]     regular non-RT/DS > 512 KiB
//  [2]     RT/DS targets (MSAA allowed, optional high residency priority)
//  [3..7]  4 KiB/tight small non-RT/DS <= 16 KiB (up to 4 thread-sticky shards of `small_block`;
//          1 shard on low-VRAM 8 GB GPUs so peak slack is <= prior single-pool slack)
//  [7..9]  4 KiB/tight small non-RT/DS 16..128 KiB (up to 2 thread-sticky shards of `small_block`;
//          1 shard on low-VRAM 8 GB GPUs)
//  [9]     4 KiB/tight small non-RT/DS 128 KiB..1 MiB (`block`)
//  [10]    large non-RT/DS (> block, up to large_block = max(2*block, 64 MiB; 16 MiB on ultra-low VRAM))
//  [11]    large / MSAA RT/DS targets (up to large_block, eliminates CreateCommittedResource3)
static const int REGULAR_SMALL_POOL = 0;
static const int REGULAR_LARGE_POOL = 1;
static const int TARGET_POOL = 2;
static const int SMALL_TINY_BASE = 3;
static const int SMALL_TINY_SHARDS = 4;
static const int SMALL_MID_BASE = 7;
static const int SMALL_MID_SHARDS = 2;
static const int SMALL_LARGE_POOL = 9;
static const int LARGE_NON_RT_POOL = 10;
static const int LARGE_RT_DS_POOL = 11;
static const int POOL_COUNT = 12;

static const UINT64 REGULAR_SPLIT_BYTES = 512ULL << 10;
static const UINT64 SMALL_TINY_SPLIT_BYTES = 16ULL << 10;
static const UINT64 SMALL_MID_SPLIT_BYTES = 128ULL << 10;

static UINT64 small_block_for(UINT64 block) {
    const UINT64 quarter = block / 4ULL;
    const UINT64 lo = 4ULL << 20;
    const UINT64 hi = 16ULL << 20;
    const UINT64 clamped = quarter < lo ? lo : (quarter > hi ? hi : quarter);
    return clamped < block ? clamped : block;
}

static UINT64 large_block_for(UINT64 block, bool ultra_low_blocks) {
    const UINT64 doubled = block * 2ULL;
    // On ultra_low_vram (<= 4.5 GiB), default the large-pool floor to 16 MiB
    // even at 8 MiB regular blocks (LARP_TEXHEAP_ULTRA_LARGE_MB=16..=64 overrides;
    // =32 restores the prior 32 MiB floor) so 9..16 MiB textures don't pin 32 MiB blocks.
    const UINT64 ultra_mb = g_texheap_ultra_large_mb.load(std::memory_order_relaxed);
    const UINT64 ultra_floor = (ultra_mb < 16ULL ? 16ULL : (ultra_mb > 64ULL ? 64ULL : ultra_mb)) << 20;
    const UINT64 floor = ultra_low_blocks ? ultra_floor : (64ULL << 20);
    return doubled > floor ? doubled : floor;
}

struct Heaps {
    D3D12MA::Allocator* allocator;
    D3D12MA::Pool* pools[POOL_COUNT];
    UINT64 block;
    UINT64 small_block;
    UINT64 large_block;
    int small_tiny_shards;
    int small_mid_shards;
    bool sharded;
    bool tight_alignment;
    SRWLOCK info_lock;
    UINT32 info_cache_used;
    std::atomic<UINT64> alloc_cache_hits;
    std::atomic<UINT64> alloc_cache_misses;
    AllocSlot info_cache[ALLOC_CACHE_CAP];
};

// Direct `D3D12MA::Allocation` private-data ownership (Cycle 20):
// `D3D12MA::Allocation` already inherits `D3D12MA::IUnknownImpl : IUnknown` and
// lives in sharded `PoolAllocator<Allocation>` slabs, so attaching it directly
// via `SetPrivateDataInterface(PIECE, allocation)` eliminates per-texture CRT
// `new Piece` / `delete this` heap allocations while preserving exact COM
// refcount lifetime safety across cloned `ID3D12Resource` handles.
// Pool index (`0..POOL_COUNT-1`, or `-1` for committed own-heap) is stored in
// `Allocation::m_pPrivateData` encoded as `(pool + 1)`.
static inline void* encode_pool_idx(int pool) noexcept {
    return reinterpret_cast<void*>(static_cast<intptr_t>(pool + 1));
}

static inline int decode_pool_idx(void* raw) noexcept {
    return static_cast<int>(reinterpret_cast<intptr_t>(raw)) - 1;
}

static D3D12MA::Allocation* alloc_of(ID3D12Resource* texture) {
    IUnknown* held = nullptr;
    UINT size = sizeof(held);
    if (FAILED(texture->GetPrivateData(PIECE, &size, &held)) || size != sizeof(held) || !held) return nullptr;
    return static_cast<D3D12MA::Allocation*>(held);
}

struct TexTimingTls {
    UINT64 info_us;
    UINT64 alloc_us;
    UINT64 grow_us;
    UINT64 placed_us;
    INT32 pool_idx;
    bool active;
};

static thread_local TexTimingTls g_tls_tex_timing = {};

static inline UINT64 tex_qpc_now() noexcept {
    LARGE_INTEGER v = {};
    QueryPerformanceCounter(&v);
    return static_cast<UINT64>(v.QuadPart);
}

static inline UINT64 tex_qpc_us(UINT64 start, UINT64 end) noexcept {
    static const UINT64 freq = []() -> UINT64 {
        LARGE_INTEGER f = {};
        QueryPerformanceFrequency(&f);
        return f.QuadPart > 0 ? static_cast<UINT64>(f.QuadPart) : 1ULL;
    }();
    if (end <= start) return 0;
    const UINT64 dt = end - start;
    const UINT64 sec = dt / freq;
    const UINT64 rem = dt % freq;
    return sec * 1000000ULL + (rem * 1000000ULL) / freq;
}

extern "C" void larp_d3d12ma_tex_timing_begin() {
    g_tls_tex_timing.info_us = 0;
    g_tls_tex_timing.alloc_us = 0;
    g_tls_tex_timing.grow_us = 0;
    g_tls_tex_timing.placed_us = 0;
    g_tls_tex_timing.pool_idx = -2;
    g_tls_tex_timing.active = true;
}

extern "C" void larp_d3d12ma_tex_timing_end(UINT64* out_info_us, UINT64* out_alloc_us, UINT64* out_grow_us,
                                            UINT64* out_placed_us, INT32* out_pool_idx) {
    if (out_info_us) *out_info_us = g_tls_tex_timing.info_us;
    if (out_alloc_us) *out_alloc_us = g_tls_tex_timing.alloc_us;
    if (out_grow_us) *out_grow_us = g_tls_tex_timing.grow_us;
    if (out_placed_us) *out_placed_us = g_tls_tex_timing.placed_us;
    if (out_pool_idx) *out_pool_idx = g_tls_tex_timing.pool_idx;
    g_tls_tex_timing.active = false;
}

static HRESULT made_at(ID3D12Device* device, D3D12MA::Allocation* allocation, const D3D12_RESOURCE_DESC* desc,
                       D3D12_RESOURCE_STATES state, ID3D12Resource** texture, UINT64* out_heap) {
    *texture = nullptr;
    if (out_heap) *out_heap = 0;
    ID3D12Heap* const heap = allocation->GetHeap();
    const int pool_idx = decode_pool_idx(allocation->GetPrivateData());
    const UINT64 tp0 = g_tls_tex_timing.active ? tex_qpc_now() : 0;
    HRESULT hr = device->CreatePlacedResource(heap, allocation->GetOffset(), desc, state, nullptr,
                                              IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, allocation);
    if (g_tls_tex_timing.active) {
        g_tls_tex_timing.placed_us += tex_qpc_us(tp0, tex_qpc_now());
        g_tls_tex_timing.pool_idx = static_cast<INT32>(pool_idx);
    }
    // Destroy an unattached placed resource BEFORE releasing its backing allocation.
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    } else if (SUCCEEDED(hr) && out_heap && pool_idx >= 0) {
        *out_heap = reinterpret_cast<UINT64>(heap);
    }
    allocation->Release();
    return hr;
}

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

struct PoolGroup {
    int base;
    int count;
};

static inline uint32_t tls_small_shard_id() noexcept {
    static std::atomic<uint32_t> next{0};
    static thread_local uint32_t shard = next.fetch_add(1, std::memory_order_relaxed);
    return shard;
}

static bool is_small_block_pool(const Heaps* heaps, int pool_idx) {
    if (!heaps->sharded) return false;
    return (pool_idx >= SMALL_TINY_BASE && pool_idx < SMALL_TINY_BASE + SMALL_TINY_SHARDS) ||
           (pool_idx >= SMALL_MID_BASE && pool_idx < SMALL_MID_BASE + SMALL_MID_SHARDS);
}

static PoolGroup pick_pool_group(const Heaps* heaps, bool on_small, int target, UINT64 size, UINT sample_count) {
    if (target) {
        return (size > heaps->block || sample_count > 1) ? PoolGroup{LARGE_RT_DS_POOL, 1} : PoolGroup{TARGET_POOL, 1};
    }
    if (size > heaps->block) {
        return PoolGroup{LARGE_NON_RT_POOL, 1};
    }
    if (on_small) {
        if (!heaps->sharded) {
            return PoolGroup{SMALL_TINY_BASE, 1};
        }
        if (size <= SMALL_TINY_SPLIT_BYTES) {
            return PoolGroup{SMALL_TINY_BASE, heaps->small_tiny_shards};
        }
        if (size <= SMALL_MID_SPLIT_BYTES && heaps->small_mid_shards > 0) {
            return PoolGroup{SMALL_MID_BASE, heaps->small_mid_shards};
        }
        return PoolGroup{SMALL_LARGE_POOL, 1};
    }
    return (heaps->sharded && size > REGULAR_SPLIT_BYTES) ? PoolGroup{REGULAR_LARGE_POOL, 1}
                                                          : PoolGroup{REGULAR_SMALL_POOL, 1};
}

static UINT64 pool_block_size(const Heaps* heaps, int pool_idx) {
    if (pool_idx == LARGE_NON_RT_POOL || pool_idx == LARGE_RT_DS_POOL) return heaps->large_block;
    if (is_small_block_pool(heaps, pool_idx)) return heaps->small_block;
    return heaps->block;
}

// Allocates from a 1- or N-shard pool group:
// 1. Tries this thread's sticky shard with `NEVER_ALLOCATE` (zero cross-shard lock contention).
// 2. On multi-shard groups, probes sibling shards with `NEVER_ALLOCATE` before minting a new
//    heap block so unbalanced per-thread churn never wastes VRAM.
// 3. Only if all shards are full does it query `late_grow` / grow a block on the sticky shard.
static HRESULT allocate_in_pool_group(Heaps* heaps, PoolGroup group, const D3D12_RESOURCE_ALLOCATION_INFO* info,
                                      BOOL grow, LarpMayGrowFn late_grow, D3D12MA::Allocation** out_alloc,
                                      int* out_pool_idx, UINT32* out_how) {
    *out_alloc = nullptr;
    const int count = group.count > 0 ? group.count : 1;
    const int s0 = (count > 1) ? static_cast<int>(tls_small_shard_id() % static_cast<uint32_t>(count)) : 0;
    const int primary_idx = group.base + s0;
    const UINT64 grow_bytes = pool_block_size(heaps, primary_idx);
    // Use D3D12MA's default O(1) TLSF first-fit (`nextListIndex`) instead of
    // `STRATEGY_MIN_MEMORY` (which linearly walks `prevListIndex` under the
    // exclusive pool mutex, causing 35-51 ms `create_tex` lock-convoy hitches).
    const D3D12MA::ALLOCATION_FLAGS fit = texheap_fit_strategy();

    D3D12MA::ALLOCATION_DESC in = {};
    in.Flags = D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE | fit;
    HRESULT hr = E_OUTOFMEMORY;
    const UINT64 ta0 = g_tls_tex_timing.active ? tex_qpc_now() : 0;
    for (int k = 0; k < count; ++k) {
        const int idx = group.base + ((s0 + k) % count);
        D3D12MA::Pool* const pool = heaps->pools[idx];
        if (!pool) continue;
        in.CustomPool = pool;
        in.pPrivateData = encode_pool_idx(idx);
        hr = heaps->allocator->AllocateMemory(&in, info, out_alloc);
        if (SUCCEEDED(hr) && *out_alloc) {
            if (g_tls_tex_timing.active) {
                g_tls_tex_timing.alloc_us += tex_qpc_us(ta0, tex_qpc_now());
                g_tls_tex_timing.pool_idx = static_cast<INT32>(idx);
            }
            *out_pool_idx = idx;
            return S_OK;
        }
    }

    in.CustomPool = heaps->pools[primary_idx];
    in.pPrivateData = encode_pool_idx(primary_idx);
    in.Flags = fit;
    const UINT64 tg0 = g_tls_tex_timing.active ? tex_qpc_now() : 0;
    if (late_grow != nullptr) {
        const int may = late_grow(grow_bytes);
        hr = heaps->allocator->AllocateMemory(&in, info, out_alloc);
        if (!may) {
            *out_how = 1;
        }
    } else {
        hr = heaps->allocator->AllocateMemory(&in, info, out_alloc);
        if (!grow) {
            *out_how = 1;
        }
    }
    if (g_tls_tex_timing.active) {
        const UINT64 now = tex_qpc_now();
        g_tls_tex_timing.grow_us += tex_qpc_us(tg0, now);
        g_tls_tex_timing.alloc_us += tex_qpc_us(ta0, now);
        g_tls_tex_timing.pool_idx = static_cast<INT32>(primary_idx);
    }
    if (SUCCEEDED(hr) && *out_alloc) {
        *out_pool_idx = primary_idx;
        return S_OK;
    }
    return FAILED(hr) ? hr : E_OUTOFMEMORY;
}

struct AllocInfoTlsEntry {
    const Heaps* heaps;
    AllocKey key;
    AllocInfoCached value;
};

static thread_local AllocInfoTlsEntry tls_info_cache[TLS_INFO_SLOTS] = {};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps of `block` / `small_block` / `large_block` bytes.
extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, int rtds_high_priority, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    const bool ultra_low_blocks = g_texheap_ultra_low_vram.load(std::memory_order_relaxed) != 0;
    Heaps made = {};
    made.block = block;
    made.small_block = small_block_for(block);
    made.large_block = large_block_for(block, ultra_low_blocks);
    const bool sharded = sharded_pools_enabled();
    const bool low_vram = g_texheap_low_vram.load(std::memory_order_relaxed) != 0;
    made.sharded = sharded;
    made.small_tiny_shards = (sharded && !low_vram) ? SMALL_TINY_SHARDS : 1;
    made.small_mid_shards = !sharded ? 0 : (low_vram ? 1 : SMALL_MID_SHARDS);

    auto pool_needed = [&](int i) -> bool {
        if (i >= SMALL_TINY_BASE + made.small_tiny_shards && i < SMALL_TINY_BASE + SMALL_TINY_SHARDS) return false;
        if (i >= SMALL_MID_BASE + made.small_mid_shards && i < SMALL_MID_BASE + SMALL_MID_SHARDS) return false;
        if (i == SMALL_LARGE_POOL && !sharded) return false;
        return true;
    };

    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < POOL_COUNT; ++i) {
        if (!pool_needed(i)) {
            made.pools[i] = nullptr;
            continue;
        }
        const bool is_target = (i == TARGET_POOL || i == LARGE_RT_DS_POOL);
        const bool is_large = (i == LARGE_NON_RT_POOL || i == LARGE_RT_DS_POOL);
        const bool is_small = is_small_block_pool(&made, i);
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        // Non-RT/DS pools use D3D12MA_RECOMMENDED_HEAP_FLAGS (CREATE_NOT_ZEROED) for speed;
        // RT/DS pools stay zeroed so newly placed RT/DS textures never trigger D3D12 id=1422
        // or expose uninitialized VRAM if read/copied before an initial Clear/Discard.
        pool.HeapFlags = is_target ? holds(true) : (holds(false) | D3D12MA_RECOMMENDED_HEAP_FLAGS);
        // Non-RT/DS pools never hold MSAA textures; denying MSAA drops D3D12 heap
        // alignment from 4 MiB to 64 KiB, saving WDDM padding.
        pool.Flags = is_target ? D3D12MA::POOL_FLAG_NONE : D3D12MA::POOL_FLAG_MSAA_TEXTURES_ALWAYS_COMMITTED;
        pool.BlockSize = is_large ? made.large_block : (is_small ? made.small_block : block);
        // Keep one block warm for primary pools ([0] regular <=512 KiB, [2] RT/DS targets,
        // [3] primary <=16 KiB small shard); sibling shards & overflow/large pools start at
        // 0 blocks and pop pre-warmed spares on demand. On ultra-low VRAM (<= 4.5 GiB),
        // use MinBlockCount = 0 so empty blocks can release completely.
        pool.MinBlockCount = (!ultra_low_blocks &&
            (i == REGULAR_SMALL_POOL || i == TARGET_POOL || i == SMALL_TINY_BASE)) ? 1 : 0;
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
    Heaps* out = new (std::nothrow) Heaps();
    if (!out) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return E_OUTOFMEMORY;
    }
    out->allocator = made.allocator;
    for (int i = 0; i < POOL_COUNT; ++i) out->pools[i] = made.pools[i];
    out->block = block;
    out->small_block = made.small_block;
    out->large_block = made.large_block;
    out->small_tiny_shards = made.small_tiny_shards;
    out->small_mid_shards = made.small_mid_shards;
    out->sharded = sharded;
    out->tight_alignment = probe_tight_alignment(device);
    InitializeSRWLock(&out->info_lock);
    out->info_cache_used = 0;
    out->alloc_cache_hits.store(0, std::memory_order_relaxed);
    out->alloc_cache_misses.store(0, std::memory_order_relaxed);
    *heaps = out;
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static inline D3D12_RESOURCE_ALLOCATION_INFO raw_allocation_info(ID3D12Device* device,
                                                                 const D3D12_RESOURCE_DESC* desc) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO out = {};
    device->GetResourceAllocationInfo(&out, 0, 1, desc);
    return out;
#endif
}

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
// Exact 4 KiB tile-shape check matching D3D12's small-resource placement rule
// (mirroring `GetSmallAlignmentTileShape` / `CanUseSmallAlignment` in D3D12MemAlloc.cpp):
// 4 KiB alignment is only legal when mip 0 spans <= 16 4 KiB tiles. Previously checking
// `bx * by * bz * bpb <= 65536` mis-allowed shapes like 64x64x1 R32_UINT TEXTURE3D
// (32 tiles of 16x8x8 > 16 max), triggering D3D12 id=1380 warnings and wasted crossings.
static bool mip0_may_fit_64k(const D3D12_RESOURCE_DESC* desc) {
    if (desc->Width == 0 || desc->Height == 0) return false;
    UINT64 bx = desc->Width;
    UINT64 by = (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) ? 1 : desc->Height;
    UINT64 bz = (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) ? desc->DepthOrArraySize : 1;
    if (bz == 0) return false;
    bool compressed = false;
    UINT64 bpb = 0; // bytes per pixel or per 4x4 block
    switch (desc->Format) {
        case DXGI_FORMAT_BC1_TYPELESS: case DXGI_FORMAT_BC1_UNORM: case DXGI_FORMAT_BC1_UNORM_SRGB:
        case DXGI_FORMAT_BC4_TYPELESS: case DXGI_FORMAT_BC4_UNORM: case DXGI_FORMAT_BC4_SNORM:
            compressed = true; bx = (bx + 3) / 4; by = (by + 3) / 4; bpb = 8; break;
        case DXGI_FORMAT_BC2_TYPELESS: case DXGI_FORMAT_BC2_UNORM: case DXGI_FORMAT_BC2_UNORM_SRGB:
        case DXGI_FORMAT_BC3_TYPELESS: case DXGI_FORMAT_BC3_UNORM: case DXGI_FORMAT_BC3_UNORM_SRGB:
        case DXGI_FORMAT_BC5_TYPELESS: case DXGI_FORMAT_BC5_UNORM: case DXGI_FORMAT_BC5_SNORM:
        case DXGI_FORMAT_BC6H_TYPELESS: case DXGI_FORMAT_BC6H_UF16: case DXGI_FORMAT_BC6H_SF16:
        case DXGI_FORMAT_BC7_TYPELESS: case DXGI_FORMAT_BC7_UNORM: case DXGI_FORMAT_BC7_UNORM_SRGB:
            compressed = true; bx = (bx + 3) / 4; by = (by + 3) / 4; bpb = 16; break;
        case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT:
        case DXGI_FORMAT_R32G32B32A32_UINT: case DXGI_FORMAT_R32G32B32A32_SINT:
            bpb = 16; break;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_UINT:
        case DXGI_FORMAT_R16G16B16A16_SNORM: case DXGI_FORMAT_R16G16B16A16_SINT:
        case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT:
        case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R32G32_SINT:
            bpb = 8; break;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM:
        case DXGI_FORMAT_R10G10B10A2_UINT: case DXGI_FORMAT_R11G11B10_FLOAT:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_UINT:
        case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R8G8B8A8_SINT:
        case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_TYPELESS:
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8X8_UNORM:
        case DXGI_FORMAT_B8G8R8X8_TYPELESS: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT:
        case DXGI_FORMAT_R16G16_UNORM: case DXGI_FORMAT_R16G16_UINT:
        case DXGI_FORMAT_R16G16_SNORM: case DXGI_FORMAT_R16G16_SINT:
        case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT:
        case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
        case DXGI_FORMAT_R9G9B9E5_SHAREDEXP:
            bpb = 4; break;
        case DXGI_FORMAT_R8G8_TYPELESS: case DXGI_FORMAT_R8G8_UNORM:
        case DXGI_FORMAT_R8G8_UINT: case DXGI_FORMAT_R8G8_SNORM: case DXGI_FORMAT_R8G8_SINT:
        case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT:
        case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R16_UINT:
        case DXGI_FORMAT_R16_SNORM: case DXGI_FORMAT_R16_SINT:
            bpb = 2; break;
        case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM:
        case DXGI_FORMAT_R8_UINT: case DXGI_FORMAT_R8_SNORM: case DXGI_FORMAT_R8_SINT:
        case DXGI_FORMAT_A8_UNORM:
            bpb = 1; break;
        default:
            return true;
    }
    UINT64 tw = 0, th = 1, td = 1;
    switch (desc->Dimension) {
        case D3D12_RESOURCE_DIMENSION_TEXTURE1D:
            if (compressed) return false;
            tw = 4096 / bpb;
            break;
        case D3D12_RESOURCE_DIMENSION_TEXTURE2D:
            switch (bpb) {
                case 1:  tw = 64; th = 64; break;
                case 2:  tw = 64; th = 32; break;
                case 4:  tw = 32; th = 32; break;
                case 8:  tw = 32; th = 16; break;
                case 16: tw = 16; th = 16; break;
                default: return false;
            }
            break;
        case D3D12_RESOURCE_DIMENSION_TEXTURE3D:
            switch (bpb) {
                case 1:  tw = 16; th = 16; td = 16; break;
                case 2:  tw = 16; th = 16; td = 8;  break;
                case 4:  tw = 16; th = 8;  td = 8;  break;
                case 8:  tw = 8;  th = 8;  td = 8;  break;
                case 16: tw = 8;  th = 8;  td = 4;  break;
                default: return false;
            }
            break;
        default:
            return false;
    }
    if (bx > tw * 16 || by > th * 16 || bz > td * 16) return false;
    const UINT64 tx = (bx + tw - 1) / tw;
    const UINT64 ty = (by + th - 1) / th;
    const UINT64 tz = (bz + td - 1) / td;
    return (tx * ty <= 16) && (tx * ty * tz <= 16);
}

static bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) ||
        !mip0_may_fit_64k(desc))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = raw_allocation_info(device, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// D3D12 Tight Alignment (`D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT`) for non-target, single-sample
// non-buffer textures (`14-minixs` `on_tight`): cached inside `AllocInfoCached` so repeated shapes
// pay zero extra `GetResourceAllocationInfo` crossings.
static bool on_tight(ID3D12Device* device, const D3D12_RESOURCE_DESC* asked, UINT64 block,
                     const D3D12_RESOURCE_ALLOCATION_INFO* best, D3D12_RESOURCE_ALLOCATION_INFO* out_tight) {
    if (asked->Alignment != 0 || asked->SampleDesc.Count != 1 ||
        asked->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (asked->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                         D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                         D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)) != 0 ||
        asked->Layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE ||
        asked->Layout == D3D12_TEXTURE_LAYOUT_64KB_STANDARD_SWIZZLE)
        return false;
    D3D12_RESOURCE_DESC cand = *asked;
    cand.Alignment = 0;
    cand.Flags = static_cast<D3D12_RESOURCE_FLAGS>(cand.Flags | LARP_TIGHT_ALIGNMENT_FLAG);
    const D3D12_RESOURCE_ALLOCATION_INFO tight = raw_allocation_info(device, &cand);
    if (tight.SizeInBytes != UINT64_MAX && tight.SizeInBytes > 0 && tight.SizeInBytes <= block &&
        (tight.SizeInBytes % 4) == 0 && tight.Alignment > 0 &&
        (tight.Alignment & (tight.Alignment - 1)) == 0 && tight.SizeInBytes < best->SizeInBytes) {
        *out_tight = tight;
        return true;
    }
    return false;
}

// Resolves `GetResourceAllocationInfo` using a lock-free TLS L1 cache backed by a
// per-device flat 4096-slot open-addressing hash table (`ALLOC_CACHE_MAX_LOAD = 2048`):
// zero heap-node allocations, shared-lock reads on L2 hits, unlocked driver queries
// on misses, and bounded append-only exclusive insert of valid answers only (never
// caches `UINT64_MAX` or `0`). Alignment is part of `AllocKey`, so default (`0`) and
// explicit-alignment queries never alias.
static bool cached_alloc_info(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                              AllocInfoCached* out) {
    const AllocKey key = make_alloc_key(asked);
    const UINT64 hash = alloc_key_hash(key);
    // Lock-free per-thread L1 direct-mapped cache in front of `info_lock`
    // (`LARP_TEXHEAP_FAST=cache` / LarpCeption f23fa82, NoxVI / REA): eliminates
    // cross-thread SRWLOCK atomic traffic across streaming/detile workers.
    const size_t tls_idx = static_cast<size_t>(hash) & (TLS_INFO_SLOTS - 1);
    AllocInfoTlsEntry& tls_slot = tls_info_cache[tls_idx];
    if (tls_slot.heaps == heaps && alloc_key_eq(tls_slot.key, key)) {
        *out = tls_slot.value;
        heaps->alloc_cache_hits.fetch_add(1, std::memory_order_relaxed);
        return out->whole.SizeInBytes != UINT64_MAX && out->whole.SizeInBytes > 0;
    }

    const UINT32 mask = ALLOC_CACHE_CAP - 1;
    const UINT32 start = static_cast<UINT32>(hash) & mask;
    AcquireSRWLockShared(&heaps->info_lock);
    for (UINT32 step = 0; step < ALLOC_CACHE_CAP; ++step) {
        const AllocSlot& slot = heaps->info_cache[(start + step) & mask];
        if (!slot.occupied) break;
        if (alloc_key_eq(slot.key, key)) {
            const AllocInfoCached hit = slot.value;
            ReleaseSRWLockShared(&heaps->info_lock);
            tls_slot.heaps = heaps;
            tls_slot.key = key;
            tls_slot.value = hit;
            *out = hit;
            heaps->alloc_cache_hits.fetch_add(1, std::memory_order_relaxed);
            return hit.whole.SizeInBytes != UINT64_MAX && hit.whole.SizeInBytes > 0;
        }
    }
    ReleaseSRWLockShared(&heaps->info_lock);

    heaps->alloc_cache_misses.fetch_add(1, std::memory_order_relaxed);
    D3D12_RESOURCE_DESC desc = *asked;
    AllocInfoCached computed = {};
    computed.whole = raw_allocation_info(device, &desc);
    if (computed.whole.SizeInBytes == UINT64_MAX || computed.whole.SizeInBytes == 0) return false;
    computed.small_4k = computed.whole;
    computed.tight = computed.whole;
    if (asked->Alignment == 0) {
        // When Agility SDK tight alignment is supported, probe it first against `whole`:
        // tight alignment is always <= 4 KiB alignment, so skipping `on_4k` when `on_tight`
        // succeeds cuts cold-shape `GetResourceAllocationInfo` calls from 3 -> 2.
        computed.has_tight = heaps->tight_alignment && on_tight(device, asked, heaps->block, &computed.whole, &computed.tight);
        computed.has_small = !computed.has_tight && on_4k(device, &desc, &computed.small_4k);
    }

    AcquireSRWLockExclusive(&heaps->info_lock);
    if (heaps->info_cache_used < ALLOC_CACHE_MAX_LOAD) {
        for (UINT32 step = 0; step < ALLOC_CACHE_CAP; ++step) {
            AllocSlot& slot = heaps->info_cache[(start + step) & mask];
            if (!slot.occupied) {
                slot.key = key;
                slot.value = computed;
                slot.occupied = true;
                heaps->info_cache_used += 1;
                break;
            }
            if (alloc_key_eq(slot.key, key)) {
                break;
            }
        }
    }
    ReleaseSRWLockExclusive(&heaps->info_lock);
    tls_slot.heaps = heaps;
    tls_slot.key = key;
    tls_slot.value = computed;
    *out = computed;
    return true;
}

// Cached `GetResourceAllocationInfo(0, 1, desc).SizeInBytes` for `HostTexture::new`,
// turning per-texture D3D12 runtime crossings into a lock-free TLS L1 lookup.
extern "C" UINT64 larp_d3d12ma_alloc_bytes(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
    if (!device || !desc) return 0;
    if (heaps) {
        const bool is_tight = (desc->Flags & LARP_TIGHT_ALIGNMENT_FLAG) != 0;
        const bool is_4k = !is_tight && desc->Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        const bool is_default_align = !is_tight && (desc->Alignment == 0 ||
            desc->Alignment == D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT ||
            (desc->Alignment == D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT && desc->SampleDesc.Count > 1));
        if (is_tight || is_4k || is_default_align) {
            D3D12_RESOURCE_DESC base = *desc;
            base.Alignment = 0;
            if (is_tight) {
                base.Flags = static_cast<D3D12_RESOURCE_FLAGS>(base.Flags & ~LARP_TIGHT_ALIGNMENT_FLAG);
            }
            AllocInfoCached info = {};
            if (cached_alloc_info(heaps, device, &base, &info)) {
                if (is_tight && info.has_tight) return info.tight.SizeInBytes;
                if (is_4k && info.has_small) return info.small_4k.SizeInBytes;
                if (is_default_align) return info.whole.SizeInBytes;
            }
        }
    }
    const D3D12_RESOURCE_ALLOCATION_INFO info = raw_allocation_info(device, desc);
    return info.SizeInBytes == UINT64_MAX ? 0 : info.SizeInBytes;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4. When `late_grow` is non-null, existing heaps are tried
// first with `ALLOCATION_FLAG_NEVER_ALLOCATE` and `late_grow(block)` is queried only if a new heap
// block is actually needed (eliminating per-texture `cardmem::may_grow` lock traffic).
// Non-RT/DS textures routed to `LARGE_NON_RT_POOL` (p10) satisfy
// `size > heaps->block`. Whenever `size + heaps->block >= heaps->large_block`,
// NO second p10 texture can ever share that block (`size + other > large_block`),
// so pooling strictly wastes `large_block - size` bytes of unpairable slack.
// Route those (and >large_block) directly to exact-size `CREATE_NOT_ZEROED`
// dedicated allocations. Never touches `p1` (<= block), avoiding `how=6` churn.
static inline bool prefer_dedicated_non_rt(const Heaps* heaps, int target, UINT64 size) noexcept {
    if (target || heaps->block == 0) return false;
    if (size > heaps->large_block) return true;
    return size > heaps->block && heaps->large_block <= size + heaps->block;
}

static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     LarpMayGrowFn late_grow, ID3D12Resource** texture, UINT64* out_heap, UINT32* how) {
    *texture = nullptr;
    if (out_heap) *out_heap = 0;
    *how = 0;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* allocation = nullptr;
    HRESULT hr;
    int pool_idx = -1;
    if (prefer_dedicated_non_rt(heaps, target, info->SizeInBytes) ||
        info->SizeInBytes > heaps->large_block ||
        (desc->SampleDesc.Count > 1 && !target)) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = target ? holds(target) : (holds(target) | D3D12MA_RECOMMENDED_HEAP_FLAGS);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        own.pPrivateData = encode_pool_idx(-1);
        const UINT64 ta0 = g_tls_tex_timing.active ? tex_qpc_now() : 0;
        hr = heaps->allocator->AllocateMemory(&own, info, &allocation);
        if (g_tls_tex_timing.active) {
            g_tls_tex_timing.alloc_us += tex_qpc_us(ta0, tex_qpc_now());
            g_tls_tex_timing.pool_idx = -1;
        }
        *how = 2;
    } else {
        const PoolGroup group = pick_pool_group(heaps, on_small, target, info->SizeInBytes, desc->SampleDesc.Count);
        hr = allocate_in_pool_group(heaps, group, info, grow, late_grow, &allocation, &pool_idx, how);
    }
    if (FAILED(hr) || !allocation) return FAILED(hr) ? hr : E_OUTOFMEMORY;
    return made_at(device, allocation, desc, state, texture, out_heap);
}

static HRESULT texture_with(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                            D3D12_RESOURCE_STATES state, BOOL grow, LarpMayGrowFn late_grow,
                            ID3D12Resource** texture, UINT64* out_heap, UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    if (out_heap) *out_heap = 0;
    *how = 0;
    *saved = 0;
    AllocInfoCached info_set = {};
    const UINT64 ti0 = g_tls_tex_timing.active ? tex_qpc_now() : 0;
    const bool got_info = cached_alloc_info(heaps, device, asked, &info_set);
    if (g_tls_tex_timing.active) {
        g_tls_tex_timing.info_us += tex_qpc_us(ti0, tex_qpc_now());
    }
    if (!got_info) return E_INVALIDARG;
    D3D12_RESOURCE_DESC desc = *asked;
    if (info_set.has_tight) {
        desc.Alignment = 0;
        desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(desc.Flags | LARP_TIGHT_ALIGNMENT_FLAG);
        const bool use_small_pool = info_set.tight.Alignment < 65536 && info_set.tight.SizeInBytes <= (1ULL << 20);
        *bytes = info_set.tight.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info_set.tight, use_small_pool, state, grow, late_grow, texture, out_heap, how))) {
            *how += 4;
            *saved = info_set.whole.SizeInBytes - info_set.tight.SizeInBytes;
            return S_OK;
        }
        desc = *asked;
    }
    if (info_set.has_small) {
        desc.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        *bytes = info_set.small_4k.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info_set.small_4k, true, state, grow, late_grow, texture, out_heap, how))) {
            *how += 4;
            *saved = info_set.whole.SizeInBytes - info_set.small_4k.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = info_set.whole.SizeInBytes;
    return place(heaps, device, &desc, &info_set.whole, false, state, grow, late_grow, texture, out_heap, how);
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
    return texture_with(heaps, device, asked, state, grow, nullptr, texture, nullptr, bytes, how, saved);
}

// `larp_d3d12ma_texture` with late budget query: tries existing heaps first and queries `late_grow`
// only when a pool needs a new block, also returning `out_heap` (`0` for own-heap) so callers can
// skip an immediate `GetPrivateData(PIECE)` COM query.
extern "C" HRESULT larp_d3d12ma_texture_late(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                                D3D12_RESOURCE_STATES state, LarpMayGrowFn late_grow,
                                                ID3D12Resource** texture, UINT64* out_heap, UINT64* bytes,
                                                UINT32* how, UINT64* saved) {
    return texture_with(heaps, device, asked, state, TRUE, late_grow, texture, out_heap, bytes, how, saved);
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
    const UINT64 ti0 = g_tls_tex_timing.active ? tex_qpc_now() : 0;
    const bool got_info = cached_alloc_info(heaps, device, asked, &info_set);
    if (g_tls_tex_timing.active) {
        g_tls_tex_timing.info_us += tex_qpc_us(ti0, tex_qpc_now());
    }
    if (!got_info) return E_INVALIDARG;
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = info_set.whole;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    bool on_small = false;
    bool used_tight = false;
    if (allow_4k && info_set.has_tight) {
        desc.Alignment = 0;
        desc.Flags = static_cast<D3D12_RESOURCE_FLAGS>(desc.Flags | LARP_TIGHT_ALIGNMENT_FLAG);
        info = info_set.tight;
        on_small = info.Alignment < 65536 && info.SizeInBytes <= (1ULL << 20);
        used_tight = true;
    } else if (allow_4k && info_set.has_small) {
        desc.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        info = info_set.small_4k;
        on_small = true;
    }
    const int target = (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    if (prefer_dedicated_non_rt(heaps, target, info.SizeInBytes) ||
        info.SizeInBytes > heaps->large_block ||
        (desc.SampleDesc.Count > 1 && !target)) {
        // Return S_FALSE (not E_OUTOFMEMORY) so `texheap::place_texture2` falls back
        // directly to `CreateCommittedResource3` without firing fake `reclaim_emergency`.
        return S_FALSE;
    }
    const PoolGroup group = pick_pool_group(heaps, on_small, target, info.SizeInBytes, desc.SampleDesc.Count);
    D3D12MA::Allocation* allocation = nullptr;
    int pool_idx = -1;
    UINT32 how = 0;
    HRESULT hr = allocate_in_pool_group(heaps, group, &info, grow, late_grow, &allocation, &pool_idx, &how);
    if (FAILED(hr) || !allocation) return FAILED(hr) ? hr : E_OUTOFMEMORY;
    *out_heap = allocation->GetHeap();
    *out_offset = allocation->GetOffset();
    *out_piece = allocation;
    *out_bytes = info.SizeInBytes;
    *out_alignment = desc.Alignment;
    if (used_tight) {
        how |= 4 | 8;
        *out_saved = whole.SizeInBytes - info.SizeInBytes;
    } else if (on_small) {
        how += 4;
        *out_saved = whole.SizeInBytes - info.SizeInBytes;
    }
    *out_how = how;
    return S_OK;
}

extern "C" BOOL larp_d3d12ma_tight_alignment(Heaps* heaps) {
    return (heaps && heaps->tight_alignment) ? 1 : 0;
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

// Attaches `allocation` to `texture`'s private data and drops the caller's temporary ref on
// `allocation` ONLY on success (on failure the caller must drop `texture` first and then call
// `larp_d3d12ma_release_piece(piece)` so the resource never outlives its allocation).
extern "C" HRESULT larp_d3d12ma_attach_piece(ID3D12Resource* texture, void* piece_raw) {
    D3D12MA::Allocation* alloc = static_cast<D3D12MA::Allocation*>(piece_raw);
    HRESULT hr = texture->SetPrivateDataInterface(PIECE, alloc);
    if (SUCCEEDED(hr)) {
        alloc->Release();
    }
    return hr;
}

// Releases an unattached `allocation` (when `CreatePlacedResource2` fails).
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
        if (!pool) continue;
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}

// Where `texture`'s piece lies: its heap (as a number; 0 for own-heap or unplaced),
// the bytes taken in that heap, and the heap's block size (lock-free atomic query).
extern "C" void larp_d3d12ma_where(Heaps* /*heaps*/, ID3D12Resource* texture, UINT64* heap, UINT64* taken, UINT64* size) {
    *heap = 0;
    *taken = 0;
    *size = 0;
    D3D12MA::Allocation* alloc = alloc_of(texture);
    if (!alloc) return;
    if (decode_pool_idx(alloc->GetPrivateData()) >= 0) {
        *heap = reinterpret_cast<UINT64>(alloc->GetHeap());
        *taken = alloc->GetBlockTakenBytes();
        *size = alloc->GetBlockSize();
    }
    alloc->Release();
}

// Sparse non-target pool heaps holding at most `most` thousandths of block size,
// sparsest first, plus total free bytes across the denser heaps of the listed pools
// (zero global mutex). Per-pool room check adapted from `26-mandy 0c7d2adbb` /
// `skuza-oss/vodka v0.7.2` (GPL-3.0-or-later): a texture moves only within its own
// pool (`relocate`), so a sparse heap is listed only when denser heaps of its OWN
// pool have free space elsewhere.
extern "C" void larp_d3d12ma_sparse(Heaps* heaps, UINT64 most, UINT64* sparse, UINT64 cap, UINT64* count, UINT64* free) {
    *count = 0;
    *free = 0;
    struct CollectCtx {
        UINT64 most;
        int current_pool = 0;
        std::vector<std::tuple<UINT64, int, ID3D12Heap*>> found;
        UINT64 elsewhere[POOL_COUNT] = {};
        UINT64 sparse_count[POOL_COUNT] = {};
        UINT64 sparse_free[POOL_COUNT] = {};
        UINT64 max_sparse_free[POOL_COUNT] = {};
    };
    CollectCtx* ctx = new (std::nothrow) CollectCtx{most, 0, {}, {}, {}, {}, {}};
    if (!ctx) return;
    auto cb = [](ID3D12Heap* heap, UINT64 taken, UINT64 block_size, void* raw) {
        auto* c = static_cast<CollectCtx*>(raw);
        if (taken == 0 || block_size == 0) return;
        const UINT64 avail = block_size - (std::min)(taken, block_size);
        try {
            if (taken * 1000 <= block_size * c->most) {
                c->found.emplace_back(taken, c->current_pool, heap);
                c->sparse_count[c->current_pool] += 1;
                c->sparse_free[c->current_pool] += avail;
                if (avail > c->max_sparse_free[c->current_pool]) {
                    c->max_sparse_free[c->current_pool] = avail;
                }
            } else {
                c->elsewhere[c->current_pool] += avail;
            }
        } catch (...) {
        }
    };
    for (int i = 0; i < POOL_COUNT; ++i) {
        if (i == TARGET_POOL || i == LARGE_RT_DS_POOL || !heaps->pools[i]) continue;
        ctx->current_pool = i;
        heaps->pools[i]->CollectBlockUsage(cb, ctx);
    }
    // Check contiguous holes strictly inside denser destination blocks (`W23A-6`).
    // Copyright (C) 2026 Moriz Brasco (AMER) (GPL-3.0-or-later, Section 7(b)).
    // Adapted from `48-amer 8d746e0`: prevents large holes in sparse source heaps
    // from masquerading as usable destination space when `RelocateFilterGuard` runs.
    bool pool_viable[POOL_COUNT] = {};
    for (int i = 0; i < POOL_COUNT; ++i) {
        if (i == TARGET_POOL || i == LARGE_RT_DS_POOL || !heaps->pools[i]) continue;
        const bool is_small_4k = (i >= SMALL_TINY_BASE && i <= SMALL_LARGE_POOL);
        const UINT64 min_hole = is_small_4k ? (16ULL << 10) : (64ULL << 10);
        if (ctx->elsewhere[i] > 0) {
            const UINT64 max_hole = heaps->pools[i]->MaxUnusedRangeInDenserBlocks(most);
            pool_viable[i] = max_hole >= min_hole;
        } else if (ctx->sparse_count[i] >= 2) {
            const UINT64 max_hole = heaps->pools[i]->MaxUnusedRangeInDenserBlocks(0);
            pool_viable[i] = max_hole >= min_hole;
        }
    }
    std::sort(ctx->found.begin(), ctx->found.end());
    bool listed[POOL_COUNT] = {};
    for (const auto& [bytes, pool, heap] : ctx->found) {
        if (*count == cap) break;
        if (pool < 0 || pool >= POOL_COUNT) continue;
        // Also consolidate pools where >= 2 sparse heaps exist even when no heap
        // exceeds `most` (otherwise `elsewhere == 0` permanently skips the pool),
        // gated on a real contiguous hole inside eligible destination blocks.
        if (!pool_viable[pool]) continue;
        sparse[(*count)++] = reinterpret_cast<UINT64>(heap);
        listed[pool] = true;
    }
    UINT64 room = 0;
    for (int i = 0; i < POOL_COUNT; ++i) {
        if (!listed[i]) continue;
        if (ctx->elsewhere[i] > 0) {
            room += ctx->elsewhere[i];
        } else if (ctx->sparse_count[i] >= 2) {
            room += ctx->sparse_free[i] - (std::min)(ctx->max_sparse_free[i], ctx->sparse_free[i]);
        }
    }
    *free = room;
    delete ctx;
}

// Relocates `old` into a denser non-draining existing heap of the same non-target pool
// (`NEVER_ALLOCATE` — never mints a new heap). Filters `old_heap`, draining blocks,
// and sparser blocks inside `BlockVector::AllocatePage` so TLSF never wastes its
// single attempt colliding with `old_heap` or a sparser block.
struct RelocateFilterGuard {
    RelocateFilterGuard(const ID3D12Heap* exclude, UINT64 min_taken) {
        D3D12MA::SetLarpRelocateFilter(exclude, min_taken);
    }
    ~RelocateFilterGuard() {
        D3D12MA::SetLarpRelocateFilter(nullptr, 0);
    }
};

extern "C" HRESULT larp_d3d12ma_relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old,
                                         D3D12_RESOURCE_STATES state, int mark_drain, ID3D12Resource** texture,
                                         UINT64* out_heap, UINT64* bytes) {
    *texture = nullptr;
    if (out_heap) *out_heap = 0;
    *bytes = 0;
    D3D12MA::Allocation* from = alloc_of(old);
    if (!from) return E_FAIL;
    const int pool = decode_pool_idx(from->GetPrivateData());
    ID3D12Heap* const old_heap = from->GetHeap();
    const UINT64 old_taken = from->GetBlockTakenBytes();
    D3D12_RESOURCE_ALLOCATION_INFO info = {};
    info.SizeInBytes = from->GetSize();
    info.Alignment = from->GetAlignment();
    from->Release();
    if (pool < 0 || pool >= POOL_COUNT || pool == TARGET_POOL || pool == LARGE_RT_DS_POOL || !heaps->pools[pool]) {
        return E_FAIL;
    }
#if defined(_MSC_VER) || !defined(_WIN32)
    const D3D12_RESOURCE_DESC desc = old->GetDesc();
#else
    D3D12_RESOURCE_DESC desc;
    old->GetDesc(&desc);
#endif
    if (info.SizeInBytes == 0 || info.Alignment == 0) {
        info = device->GetResourceAllocationInfo(0, 1, &desc);
    }
    if (info.SizeInBytes == UINT64_MAX || info.SizeInBytes == 0) return E_FAIL;
    D3D12MA::ALLOCATION_DESC in = {};
    in.CustomPool = heaps->pools[pool];
    in.pPrivateData = encode_pool_idx(pool);
    in.Flags = static_cast<D3D12MA::ALLOCATION_FLAGS>(texheap_fit_strategy() | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
    D3D12MA::Allocation* allocation = nullptr;
    HRESULT hr = E_FAIL;
    {
        RelocateFilterGuard filter_guard(old_heap, old_taken);
        hr = heaps->allocator->AllocateMemory(&in, &info, &allocation);
    }
    // `NEVER_ALLOCATE` never calls `CreateHeap`; map filter miss (`E_OUTOFMEMORY`)
    // back to `E_FAIL` so Rust classifies it as `RefusalKind::NoFit`, not OOM.
    if (FAILED(hr) || !allocation) return (hr == E_OUTOFMEMORY || SUCCEEDED(hr)) ? E_FAIL : hr;
    bool denser = false;
    if (allocation->GetHeap() != old_heap) {
        const UINT64 new_size = allocation->GetSize();
        const UINT64 there_with_self = allocation->GetBlockTakenBytes();
        const UINT64 there = there_with_self >= new_size ? (there_with_self - new_size) : 0;
        denser = there >= old_taken;
    }
    if (!denser) {
        allocation->Release();
        return E_FAIL;
    }
    const UINT64 size = allocation->GetSize();
    hr = made_at(device, allocation, &desc, state, texture, out_heap);
    if (SUCCEEDED(hr)) {
        *bytes = size;
        if (mark_drain != 0 && old_heap != nullptr) {
            heaps->pools[pool]->LarpCompactDrain(reinterpret_cast<UINT64>(old_heap));
        }
    }
    return hr;
}

// ---------------------------------------------------------------------------
// Empty-block retention (`47-clancy-larp c3da859`) & thin-heap draining
// (`02-larpcity e20f8f16f`).

extern "C" void larp_d3d12ma_keep_empty_heaps(BOOL keep) {
    D3D12MA::SetKeepEmptyBlocks(keep);
}

extern "C" UINT64 larp_d3d12ma_empty_bytes(Heaps* heaps) {
    if (!heaps) return 0;
    UINT64 empty = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        if (pool) empty += pool->GetEmptyBlockBytes();
    }
    return empty;
}

extern "C" UINT64 larp_d3d12ma_oldest_empty_ms(Heaps* heaps) {
    if (!heaps) return 0;
    UINT64 oldest = UINT64_MAX;
    bool found = false;
    for (D3D12MA::Pool* pool : heaps->pools) {
        UINT64 at = 0;
        if (pool && pool->GetOldestEmptySince(&at) && at < oldest) {
            oldest = at;
            found = true;
        }
    }
    if (!found) return 0;
    const UINT64 now = GetTickCount64();
    return now >= oldest ? (now - oldest) : 0;
}

// Releases empty blocks oldest-first across all active pools until total empty
// block bytes <= `max_bytes` (or every remaining empty block is pinned by
// `MinBlockCount`). Returns total bytes released.
extern "C" UINT64 larp_d3d12ma_keep_empty(Heaps* heaps, UINT64 max_bytes) {
    if (!heaps) return 0;
    const UINT64 before = larp_d3d12ma_empty_bytes(heaps);
    while (larp_d3d12ma_empty_bytes(heaps) > max_bytes) {
        std::pair<UINT64, D3D12MA::Pool*> candidates[POOL_COUNT];
        int n = 0;
        for (D3D12MA::Pool* pool : heaps->pools) {
            UINT64 at = 0;
            if (pool && pool->GetOldestEmptySince(&at)) {
                candidates[n++] = {at, pool};
            }
        }
        if (n == 0) break;
        std::sort(candidates, candidates + n, [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        bool released_any = false;
        for (int i = 0; i < n; ++i) {
            if (candidates[i].second->ReleaseOldestEmptyBlock()) {
                released_any = true;
                break;
            }
        }
        if (!released_any) break;
    }
    const UINT64 after = larp_d3d12ma_empty_bytes(heaps);
    return before >= after ? (before - after) : 0;
}

// Credits a placed texture's D3D12MA piece as pending return until GPU
// retirement releases the underlying `ID3D12Resource`.
extern "C" BOOL larp_d3d12ma_leaving_resource(ID3D12Resource* texture) {
    if (!texture) return FALSE;
    D3D12MA::Allocation* alloc = alloc_of(texture);
    if (!alloc) return FALSE;
    const BOOL ok = alloc->LarpLeaving();
    alloc->Release();
    return ok;
}

extern "C" UINT32 larp_d3d12ma_pool_count() {
    return static_cast<UINT32>(POOL_COUNT);
}

// Writes 6 UINT64 values per pool into `out_state` (`pool_cap * 6` entries):
// `[revision, pending, draining, blocks, taken, block_size]`.
extern "C" void larp_d3d12ma_pool_state(Heaps* heaps, UINT64* out_state, UINT32 pool_cap) {
    if (!heaps || !out_state) return;
    const UINT32 limit = pool_cap < static_cast<UINT32>(POOL_COUNT) ? pool_cap : static_cast<UINT32>(POOL_COUNT);
    for (UINT32 i = 0; i < limit; ++i) {
        UINT64* s = out_state + (static_cast<size_t>(i) * 6);
        D3D12MA::Pool* pool = heaps->pools[i];
        if (!pool) {
            s[0] = s[1] = s[2] = s[3] = s[4] = s[5] = 0;
            continue;
        }
        pool->LarpState(s, s + 1, s + 2, s + 3, s + 4);
        s[5] = pool_block_size(heaps, static_cast<int>(i));
    }
}

extern "C" BOOL larp_d3d12ma_sparse_pool(Heaps* heaps, UINT32 pool, UINT64 revision, UINT64 most,
                                         UINT64* pairs, UINT64 capacity, UINT64* count) {
    if (!heaps || !count || pool >= static_cast<UINT32>(POOL_COUNT) ||
        static_cast<int>(pool) == TARGET_POOL || static_cast<int>(pool) == LARGE_RT_DS_POOL ||
        most > 1000 || !heaps->pools[pool]) {
        if (count) *count = 0;
        return FALSE;
    }
    return heaps->pools[pool]->LarpSparse(revision, most, pairs, capacity, count);
}

extern "C" BOOL larp_d3d12ma_drain_pool(Heaps* heaps, UINT32 pool, UINT64 heap, UINT64 taken) {
    if (!heaps || pool >= static_cast<UINT32>(POOL_COUNT) ||
        static_cast<int>(pool) == TARGET_POOL || static_cast<int>(pool) == LARGE_RT_DS_POOL ||
        !heaps->pools[pool]) {
        return FALSE;
    }
    return heaps->pools[pool]->LarpDrain(heap, taken);
}

extern "C" void larp_d3d12ma_alloc_cache_stats(Heaps* heaps, UINT64* hits, UINT64* misses, UINT32* entries) {
    if (!heaps) {
        if (hits) *hits = 0;
        if (misses) *misses = 0;
        if (entries) *entries = 0;
        return;
    }
    if (hits) *hits = heaps->alloc_cache_hits.load(std::memory_order_relaxed);
    if (misses) *misses = heaps->alloc_cache_misses.load(std::memory_order_relaxed);
    if (entries) {
        AcquireSRWLockShared(&heaps->info_lock);
        *entries = heaps->info_cache_used;
        ReleaseSRWLockShared(&heaps->info_lock);
    }
}
