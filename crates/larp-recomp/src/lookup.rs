//! Clean-room Rust surgical recompilation of hot compact lookup functions
//! (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_LookupShaderParamSet` (`+0x1d7580`, 94 B — #18 hottest self across
//!   both render and worker threads): inlines the 2-level call chain
//!   `+0x4f42210` → `+0x4f42240` directly into the entry loop and hoists the
//!   30-bit key mask once per call.
//! - `vic_OpenHashLookupU32` (`+0x47dc0`, 161 B — #29 hottest self): replaces
//!   convoluted pointer-subtraction linear probing with clean `(idx + 1) & mask`
//!   power-of-two probing.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::{FunctionTarget, RecompStatus};

use larp_titledb::rvadb::recomp::lookup as rvadb;

pub const LOOKUP_SHADER_PARAM_RVA: usize = rvadb::LOOKUP_SHADER_PARAM_RVA;
pub const OPEN_HASH_LOOKUP_U32_RVA: usize = rvadb::OPEN_HASH_LOOKUP_U32_RVA;
pub const FIND_NEXT_PRIME_RVA: usize = rvadb::FIND_NEXT_PRIME_RVA;
pub const LOOKUP_CHAINED_MAP_U32_RVA: usize = rvadb::LOOKUP_CHAINED_MAP_U32_RVA;
pub const LOOKUP_GLOBAL_CHAINED_U64_RVA: usize = rvadb::LOOKUP_GLOBAL_CHAINED_U64_RVA;
pub const FIND_KEY_IN_CHAINED_TABLES_RVA: usize = rvadb::FIND_KEY_IN_CHAINED_TABLES_RVA;
pub const MURMUR3_LOOKUP_U16_RVA: usize = rvadb::MURMUR3_LOOKUP_U16_RVA;
pub const MURMUR3_LOCKED_LOOKUP_PTR_RVA: usize = rvadb::MURMUR3_LOCKED_LOOKUP_PTR_RVA;
pub const LOOKUP_ENTITY_FADE_PARAMS_RVA: usize = rvadb::LOOKUP_ENTITY_FADE_PARAMS_RVA;
pub const RT_SWISSTABLE_A_RVA: usize = rvadb::RT_SWISSTABLE_A_RVA;
pub const RT_SWISSTABLE_B_RVA: usize = rvadb::RT_SWISSTABLE_B_RVA;

use rvadb::{
    ENTITY_FADE_BASE2_RVA, ENTITY_FADE_COUNT_RVA, ENTITY_FADE_TABLE_RVA, FRAME_STAMP_RVA,
    GLOBAL_CHAINED_U64_BUCKETS_RVA, GLOBAL_CHAINED_U64_COUNT_RVA, MURMUR3_PTR_CAP_RVA,
    MURMUR3_PTR_CS_RVA, MURMUR3_PTR_ENTRIES_RVA, MURMUR3_TABLE1_RVA, MURMUR3_TABLE2_RVA,
    RT_SWISSTABLE_A_REHASH_RVA, RT_SWISSTABLE_B_REHASH_RVA,
};
const TLS_SUBRENDER_FLAG_OFFSET: usize = 0x1110;

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

#[repr(C, align(64))]
struct EntityFadeGlobals {
    meta: std::sync::atomic::AtomicPtr<u8>,
    tls_off: AtomicUsize,
}

/// Read-only sentinel meta block (`count == 0` at `+0x0c`) so calling
/// `recomp_lookup_entity_fade_params` before `apply()` returns the exact OOB
/// default (`[1.0, 1.0, 0, 0, 0]`, `out_f` untouched) with zero null-check branch.
static ZERO_ENTITY_FADE_META: [u32; 6] = [0; 6];

/// Single cache-line-isolated read-mostly block holding both:
/// - `+0x00`: precomputed `base + ENTITY_FADE_BASE2_RVA` (`base2` at `+0x00`,
///   `count` at `+0x0c`, `tbl` at `+0x10` — all on one 32B half-line).
/// - `+0x08`: `TEB->TlsSlots[i]` byte offset (`larp_loader::direct_tls_block_offset()`),
///   eliminating the cross-module `SYNC_FAST_PACKED` cache line & `shr 48` shift.
/// Written once during init and isolated from mutable counters so the hot lookup
/// touches only this read-only line.
static ENTITY_FADE_GLOBALS: EntityFadeGlobals = EntityFadeGlobals {
    meta: std::sync::atomic::AtomicPtr::new(
        (&raw const ZERO_ENTITY_FADE_META).cast_mut().cast(),
    ),
    tls_off: AtomicUsize::new(0),
};

const _: () = {
    assert!(ENTITY_FADE_COUNT_RVA - ENTITY_FADE_BASE2_RVA == 0x0c);
    assert!(ENTITY_FADE_TABLE_RVA - ENTITY_FADE_BASE2_RVA == 0x10);
    assert!(std::mem::size_of_val(&ZERO_ENTITY_FADE_META) >= 0x18);
    assert!(std::mem::offset_of!(EntityFadeGlobals, meta) == 0);
    assert!(std::mem::offset_of!(EntityFadeGlobals, tls_off) == 8);
};

pub(crate) const LOOKUP_SHADER_PARAM_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x66, 0x85, 0xd2,
    0x74, 0x44, 0x0f, 0xb7, 0xda, 0x44, 0x89, 0xc6, 0x48, 0x89, 0xcf, 0x45,
];

pub(crate) const OPEN_HASH_LOOKUP_U32_PROLOGUE: &[u8] = &[
    0x56, 0x83, 0x79, 0x1c, 0x00, 0x74, 0x6a, 0x83, 0xfa, 0xff, 0x0f, 0x84,
    0x84, 0x00, 0x00, 0x00, 0x44, 0x8b, 0x49, 0x18, 0x45, 0x85, 0xc9, 0x74,
];

pub(crate) const FIND_NEXT_PRIME_PROLOGUE: &[u8] = &[
    0x31, 0xd2, 0x4c, 0x8d, 0x05, 0xc7, 0x86, 0x20, 0x06, 0x48, 0x81, 0xfa,
    0xf4, 0x00, 0x00, 0x00, 0x74, 0x0d, 0x42, 0x8b, 0x04, 0x02, 0x48, 0x83,
];

pub(crate) const LOOKUP_CHAINED_MAP_U32_PROLOGUE: &[u8] = &[
    0x85, 0xd2, 0x74, 0x2a, 0x41, 0x89, 0xd2, 0x44, 0x89, 0xc0, 0x31, 0xd2,
    0x41, 0xf7, 0xf2, 0x48, 0x8b, 0x04, 0xd1, 0x48, 0x85, 0xc0, 0x74, 0x16,
];

pub(crate) const MURMUR3_LOOKUP_U16_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x44, 0x0f, 0xb6, 0xc2, 0x41, 0xc1, 0xe0, 0x04, 0x85,
    0xc9, 0x0f, 0x84, 0xc2, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x15, 0x1e, 0xe9,
];

pub(crate) const LOOKUP_GLOBAL_CHAINED_U64_PROLOGUE: &[u8] = &[
    0x44, 0x8b, 0x05, 0x19, 0x52, 0x9a, 0x06, 0x4d, 0x85, 0xc0, 0x74, 0x31,
    0x48, 0x89, 0xc8, 0x31,
];

pub(crate) const FIND_KEY_IN_CHAINED_TABLES_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38,
];

pub(crate) const MURMUR3_LOCKED_LOOKUP_PTR_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x85, 0xc9, 0x75, 0x08, 0x31, 0xc0, 0x48,
    0x83, 0xc4, 0x20, 0x5e,
];

/// First 16 bytes of `LOOKUP_ENTITY_FADE_PARAMS_RVA` (`RVA 0x04DA_33F0`, #1 guest address in Wave 2 uProf at 0.195 IPC),
/// stopping before `cmp [rip + 0x27855a6], ecx` (zero RIP-relative bytes in prologue).
pub(crate) const LOOKUP_ENTITY_FADE_PARAMS_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x4c, 0x8b, 0x5c, 0x24, 0x58, 0x48,
    0x8b, 0x44, 0x24, 0x50,
];

/// First 26 bytes of `RT_SWISSTABLE_A_RVA` (`RVA 0x04EE_2B60`, `RT_SwissTableFindOrInsertA`,
/// called 3x per item in `RVA 0x0326_0DB0` `build_b` + `RVA 0x0326_1FD0`, zero RIP-relative bytes).
pub(crate) const RT_SWISSTABLE_A_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x48, 0xbe, 0xcd, 0x8c, 0x55, 0xed, 0xd7, 0xaf,
    0x51, 0xff,
];

/// First 26 bytes of `RT_SWISSTABLE_B_RVA` (`RVA 0x055B_B360`, `RT_SwissTableFindOrInsertB`,
/// identical layout to A with rehash helper at `+0x200a950`, zero RIP-relative bytes).
pub(crate) const RT_SWISSTABLE_B_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x48, 0xbf, 0xcd, 0x8c, 0x55, 0xed, 0xd7, 0xaf,
    0x51, 0xff,
];

/// Exact 61-element prime table at `DAT_1462fe8d0` (`game_scarlett_master.exe` 1.0.2.1).
const RAGE_PRIMES: [u32; 61] = [
    11, 29, 53, 103, 211, 409, 647, 821, 1031, 1291, 1627, 2053, 2591, 3251,
    4099, 5167, 6521, 8209, 10331, 13007, 16411, 20663, 26017, 32771, 41299,
    52021, 65537, 82571, 104033, 131101, 165161, 208067, 262147, 330287,
    416147, 524309, 660563, 832291, 1048583, 1321139, 1664543, 2097169,
    2417201, 2818513, 3235093, 3686087, 4137607, 4586297, 5135761, 5536877,
    6136327, 6736417, 7288063, 7938773, 8587351, 9188701, 9788423, 10588511,
    11088151, 11740151, 11740151,
];

/// Precomputed Lemire reciprocals `ceil(2^64 / p)` for each entry of [`RAGE_PRIMES`].
const RAGE_PRIME_RECIPS: [u64; 61] = {
    let mut out = [0u64; 61];
    let mut i = 0;
    while i < 61 {
        let p = RAGE_PRIMES[i] as u64;
        out[i] = (u64::MAX / p) + 1;
        i += 1;
    }
    out
};

/// Precomputed floor-reciprocals `floor(2^64 / p)` for Barrett 64-bit modulo.
const RAGE_PRIME_FLOOR_RECIPS: [u64; 61] = {
    let mut out = [0u64; 61];
    let mut i = 0;
    while i < 61 {
        let p = RAGE_PRIMES[i] as u128;
        out[i] = ((1u128 << 64) / p) as u64;
        i += 1;
    }
    out
};

/// Fast exact `key % d` without hardware `DIV` for power-of-two sizes and all
/// RAGE prime table sizes.
#[inline(always)]
pub(crate) fn fast_rem_u32(key: u32, d: u32) -> u32 {
    if d.is_power_of_two() {
        return key & d.wrapping_sub(1);
    }
    if let Ok(idx) = RAGE_PRIMES.binary_search(&d) {
        let lowbits = RAGE_PRIME_RECIPS[idx].wrapping_mul(u64::from(key));
        return ((u128::from(lowbits) * u128::from(d)) >> 64) as u32;
    }
    key % d
}

/// Fast exact `key % (d as u64)` for 64-bit keys using Barrett reduction
/// (zero hardware `DIV` for power-of-two sizes and all RAGE primes).
#[inline(always)]
pub(crate) fn fast_rem_u64_by_u32(key: u64, d: u32) -> u32 {
    if d.is_power_of_two() {
        return (key as u32) & d.wrapping_sub(1);
    }
    if let Ok(idx) = RAGE_PRIMES.binary_search(&d) {
        let m = RAGE_PRIME_FLOOR_RECIPS[idx];
        let q = ((u128::from(key) * u128::from(m)) >> 64) as u64;
        let d64 = u64::from(d);
        let mut r = key.wrapping_sub(q.wrapping_mul(d64));
        if r >= d64 {
            r -= d64;
        }
        return r as u32;
    }
    (key % u64::from(d)) as u32
}

#[inline(always)]
fn murmur3_fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// Per-thread 2-way 128-set-associative cache (256 entries, 4 KiB = 1 page for `entries`)
/// for `lookup_shader_param`:
/// - Each entry is packed to exactly 16 bytes (`align(16)`) and `entries` starts at offset 0
///   of a 64B-aligned struct, so every 2-way set (32 B) sits strictly inside one 64B cache line
///   and positive hits touch only that single 4 KiB page.
/// - Hit (`slot < n`, i.e. `slot != u8::MAX` since `n <= 255`): re-reads the single
///   8-byte `(packed_key, val)` pair at `slot` to confirm key+value freshness in 1 L1
///   load (100% immune to any mutation) without touching `FRAME_STAMP_RVA`.
/// - Miss (`slot == u8::MAX`): validated against `(table, needle, n, off)` plus the
///   per-frame `miss_valid` bitset and `miss_stamp` (O(1) reset once per frame).
const SHADER_PARAM_CACHE_SETS: usize = 128;
const SHADER_PARAM_CACHE_WAYS: usize = 2;
const SHADER_PARAM_CACHE_LEN: usize = SHADER_PARAM_CACHE_SETS * SHADER_PARAM_CACHE_WAYS;

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ShaderParamCacheEntry {
    table: usize,
    needle: u32,
    off: u16,
    n: u8,
    slot: u8,
}

const _: () = {
    assert!(std::mem::size_of::<ShaderParamCacheEntry>() == 16);
    assert!(std::mem::offset_of!(ShaderParamCacheEntry, table) == 0);
    assert!(std::mem::offset_of!(ShaderParamCacheEntry, needle) == 8);
    assert!(std::mem::offset_of!(ShaderParamCacheEntry, off) == 12);
    assert!(std::mem::offset_of!(ShaderParamCacheEntry, n) == 14);
    assert!(std::mem::offset_of!(ShaderParamCacheEntry, slot) == 15);
    assert!(SHADER_PARAM_CACHE_LEN == 256);
    assert!(std::mem::offset_of!(ShaderParamCache, entries) == 0);
};

impl ShaderParamCacheEntry {
    const EMPTY: Self = Self { table: 0, needle: 0, off: 0, n: 0, slot: 0 };
}

#[repr(C, align(64))]
struct ShaderParamCache {
    // Kept at offset 0 (exactly 4096 B = 1 page) so positive hits never touch the
    // miss/eviction metadata line below.
    entries: [ShaderParamCacheEntry; SHADER_PARAM_CACHE_LEN],
    miss_valid: [u64; SHADER_PARAM_CACHE_LEN / 64],
    replace_way: [u64; SHADER_PARAM_CACHE_SETS / 64],
    miss_stamp: u32,
    // Per-thread Stage 0 counters for `lookup_shader_param_multi_avx2` (cold metadata line;
    // flushed to relaxed global atomics once every 4,096 calls per thread — zero per-call
    // atomic contention and never touched by `count == 1` positive hits).
    multi_pending_calls: u32,
    multi_pending_hits: u64,
    multi_pending_misses: u64,
}

impl ShaderParamCache {
    const EMPTY: Self = Self {
        entries: [ShaderParamCacheEntry::EMPTY; SHADER_PARAM_CACHE_LEN],
        miss_valid: [0; SHADER_PARAM_CACHE_LEN / 64],
        replace_way: [0; SHADER_PARAM_CACHE_SETS / 64],
        miss_stamp: 0,
        multi_pending_calls: 0,
        multi_pending_hits: 0,
        multi_pending_misses: 0,
    };

    #[inline(always)]
    fn is_miss_valid(&self, cidx: usize, cur_stamp: u32) -> bool {
        self.miss_stamp == cur_stamp && ((self.miss_valid[cidx >> 6] >> (cidx & 63)) & 1) != 0
    }

    #[inline(always)]
    fn mark_miss(&mut self, cidx: usize, cur_stamp: u32) {
        if self.miss_stamp != cur_stamp {
            self.miss_valid = [0; SHADER_PARAM_CACHE_LEN / 64];
            self.miss_stamp = cur_stamp;
        }
        self.miss_valid[cidx >> 6] |= 1u64 << (cidx & 63);
    }

    #[inline(always)]
    fn select_slot(&mut self, set: usize, table: usize, needle: u32) -> usize {
        let base_idx = set * SHADER_PARAM_CACHE_WAYS;
        let e0 = &self.entries[base_idx];
        if e0.table == table && e0.needle == needle {
            return base_idx;
        }
        let e1 = &self.entries[base_idx + 1];
        if e1.table == table && e1.needle == needle {
            return base_idx + 1;
        }
        if e0.table == 0 {
            return base_idx;
        }
        if e1.table == 0 {
            return base_idx + 1;
        }
        let word = &mut self.replace_way[set >> 6];
        let mask = 1u64 << (set & 63);
        let way = usize::from((*word & mask) != 0);
        *word ^= mask;
        base_idx + way
    }
}

thread_local! {
    static SHADER_PARAM_CACHE: std::cell::UnsafeCell<ShaderParamCache> =
        const { std::cell::UnsafeCell::new(ShaderParamCache::EMPTY) };
}

/// Returns the set index in `0..SHADER_PARAM_CACHE_SETS` from a pre-multiplied
/// `needle_hash = needle.wrapping_mul(0x85eb_ca6b)`.
#[inline(always)]
fn shader_param_cache_idx_hashed(table: usize, needle_hash: u32) -> usize {
    let h = ((table >> 4) as u32).wrapping_mul(0x9e37_79b9) ^ needle_hash;
    ((h >> 25) ^ h) as usize & (SHADER_PARAM_CACHE_SETS - 1)
}

/// Returns the set index in `0..SHADER_PARAM_CACHE_SETS`.
#[inline(always)]
fn shader_param_cache_idx(table: usize, needle: u32) -> usize {
    shader_param_cache_idx_hashed(table, needle.wrapping_mul(0x85eb_ca6b))
}

#[cfg(target_arch = "x86_64")]
const SHADER_PARAM_MULTI_FLUSH_CALLS: u32 = 4096;

#[cfg(target_arch = "x86_64")]
static SHADER_PARAM_MULTI_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_arch = "x86_64")]
static SHADER_PARAM_MULTI_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(target_arch = "x86_64")]
static SHADER_PARAM_MULTI_MISSES: AtomicU64 = AtomicU64::new(0);
#[cfg(target_arch = "x86_64")]
static SHADER_PARAM_MULTI_FLUSHES: AtomicU64 = AtomicU64::new(0);

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn flush_shader_param_multi_stats(cache: *mut ShaderParamCache) {
    let (dc, dh, dm) = unsafe {
        let c = &mut *cache;
        let out = (
            u64::from(c.multi_pending_calls),
            c.multi_pending_hits,
            c.multi_pending_misses,
        );
        c.multi_pending_calls = 0;
        c.multi_pending_hits = 0;
        c.multi_pending_misses = 0;
        out
    };
    let calls = SHADER_PARAM_MULTI_CALLS.fetch_add(dc, Relaxed).wrapping_add(dc);
    let hits = SHADER_PARAM_MULTI_HITS.fetch_add(dh, Relaxed).wrapping_add(dh);
    let misses = SHADER_PARAM_MULTI_MISSES.fetch_add(dm, Relaxed).wrapping_add(dm);
    let flush = SHADER_PARAM_MULTI_FLUSHES.fetch_add(1, Relaxed).wrapping_add(1);
    if flush.is_power_of_two() {
        tracing::info!(
            multi_calls = calls,
            hits,
            misses,
            "shader_param_multi_avx2 stats (Stage 0)"
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn read_u16_split_cold(p: *const u8) -> u16 {
    unsafe { u16::from_le_bytes([p.read(), p.add(1).read()]) }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn read_u32_split_cold(p: *const u8) -> u32 {
    let split = 64 - (p as usize & 63);
    let mut bytes = [0u8; 4];
    unsafe {
        for (i, b) in bytes[..split].iter_mut().enumerate() {
            *b = p.add(i).read();
        }
        for (i, b) in bytes[split..4].iter_mut().enumerate() {
            *b = p.add(split + i).read();
        }
    }
    u32::from_le_bytes(bytes)
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
unsafe fn read_u64_split_cold(p: *const u8) -> u64 {
    let split = 64 - (p as usize & 63);
    let mut bytes = [0u8; 8];
    unsafe {
        for (i, b) in bytes[..split].iter_mut().enumerate() {
            *b = p.add(i).read();
        }
        for (i, b) in bytes[split..8].iter_mut().enumerate() {
            *b = p.add(split + i).read();
        }
    }
    u64::from_le_bytes(bytes)
}

/// Reads a guest `u16` without issuing a 64B cache-line-crossing (or 4K page-crossing)
/// load on Zen 4 (`MISALIGNED_LOADS`, PMCx047).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_u16_no_split(p: *const u8) -> u16 {
    if (p as usize & 63) <= 62 {
        unsafe { p.cast::<u16>().read_unaligned() }
    } else {
        unsafe { read_u16_split_cold(p) }
    }
}

/// Reads a guest `u32` without issuing a 64B cache-line-crossing (or 4K page-crossing)
/// load on Zen 4 (`MISALIGNED_LOADS`, PMCx047).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_u32_no_split(p: *const u8) -> u32 {
    if (p as usize & 63) <= 60 {
        unsafe { p.cast::<u32>().read_unaligned() }
    } else {
        unsafe { read_u32_split_cold(p) }
    }
}

/// Reads a guest `u64` without issuing a 64B cache-line-crossing (or 4K page-crossing)
/// load on Zen 4 (`MISALIGNED_LOADS`, PMCx047).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn read_u64_no_split(p: *const u8) -> u64 {
    if (p as usize & 63) <= 56 {
        unsafe { p.cast::<u64>().read_unaligned() }
    } else {
        unsafe { read_u64_split_cold(p) }
    }
}

/// AVX2 pair scan inlined into the outlined [`probe_shader_param_miss_cold`] helper
/// (avoiding a 16-byte `Option<(u8, u32, u32)>` `sret` bounce while keeping the hot
/// cache-probe path integer-only with zero YMM usage and zero `vzeroupper`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn scan_shader_param_pairs_avx2(
    pairs: *const u32,
    n: usize,
    target: u32,
) -> Option<(u8, u32, u32)> {
    use std::arch::x86_64::{
        __m128i, __m256i, _MM_HINT_T0, _mm_and_si128, _mm_castsi128_ps, _mm_cmpeq_epi32,
        _mm_loadu_si128, _mm_movemask_ps, _mm_prefetch, _mm_set1_epi32, _mm256_and_si256,
        _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        _mm256_set1_epi32,
    };

    let mut j = 0usize;
    unsafe {
        if n >= 4 {
            let v256_mask = _mm256_set1_epi32(!3u32 as i32);
            let v256_needle = _mm256_set1_epi32(target as i32);
            // 2x4 = 8-pair unroll using paired 256-bit loads and a single combined hit mask.
            while j + 8 <= n {
                let p = pairs.add(j * 2);
                if j + 16 < n {
                    _mm_prefetch(p.add(32).cast(), _MM_HINT_T0);
                }
                let v0 = _mm256_loadu_si256(p as *const __m256i);
                let v1 = _mm256_loadu_si256(p.add(8) as *const __m256i);
                let eq0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, v256_mask), v256_needle);
                let eq1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, v256_mask), v256_needle);
                let hit0 = (_mm256_movemask_ps(_mm256_castsi256_ps(eq0)) as u32) & 0x55;
                let hit1 = (_mm256_movemask_ps(_mm256_castsi256_ps(eq1)) as u32) & 0x55;
                let combined = hit0 | (hit1 << 8);
                if combined != 0 {
                    let lane = combined.trailing_zeros() as usize;
                    return Some((
                        (j + (lane >> 1)) as u8,
                        p.add(lane).read(),
                        p.add(lane + 1).read(),
                    ));
                }
                j += 8;
            }
            if j + 4 <= n {
                let p = pairs.add(j * 2);
                let v = _mm256_loadu_si256(p as *const __m256i);
                let eq = _mm256_cmpeq_epi32(_mm256_and_si256(v, v256_mask), v256_needle);
                let hit = (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32) & 0x55;
                if hit != 0 {
                    let lane = hit.trailing_zeros() as usize;
                    return Some((
                        (j + (lane >> 1)) as u8,
                        p.add(lane).read(),
                        p.add(lane + 1).read(),
                    ));
                }
                j += 4;
            }
        }
        if j + 2 <= n {
            let p = pairs.add(j * 2);
            let v128 = _mm_loadu_si128(p as *const __m128i);
            let eq = _mm_cmpeq_epi32(
                _mm_and_si128(v128, _mm_set1_epi32(!3u32 as i32)),
                _mm_set1_epi32(target as i32),
            );
            let hit = (_mm_movemask_ps(_mm_castsi128_ps(eq)) as u32) & 0x5;
            if hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                return Some((
                    (j + (lane >> 1)) as u8,
                    p.add(lane).read(),
                    p.add(lane + 1).read(),
                ));
            }
            j += 2;
        }
        if j < n {
            let packed = pairs.add(j * 2).read();
            if (packed & !3u32) == target {
                return Some((j as u8, packed, pairs.add(j * 2 + 1).read()));
            }
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
const STAMP_UNLOADED: u64 = u64::MAX;

/// Outlined 4-register `extern "C"` miss + AVX2 scan + cache-fill helper so the
/// inlined [`probe_shader_param_hit`] path stays compact, integer-only, and free of
/// `sret` stack slots, `xmm6` saves, and repeated non-cold call-site spills.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe extern "C" fn probe_shader_param_miss_cold(
    cache: *mut ShaderParamCache,
    table: *const u8,
    needle: u32,
    cur_stamp: *mut u64,
) -> u8 {
    unsafe {
        let n = table.add(3).read() as usize;
        let off = read_u16_no_split(table.add(0x0e));
        let pairs = table.add(usize::from(off)) as *const u32;
        let set = shader_param_cache_idx(table as usize, needle);
        let cache = &mut *cache;
        match scan_shader_param_pairs_avx2(pairs, n, needle << 2) {
            Some((found_slot, packed, val)) => {
                let cidx = cache.select_slot(set, table as usize, needle);
                cache.entries[cidx] = ShaderParamCacheEntry {
                    table: table as usize,
                    needle,
                    off,
                    n: n as u8,
                    slot: found_slot,
                };
                // No need to clear `miss_valid[cidx]`: it is only consulted when
                // `slot == u8::MAX`, which is only written right before `mark_miss`.
                u8::from((packed & 3) == 0 && val != u32::MAX)
            }
            None => {
                let base = IMAGE_BASE.load(Relaxed);
                if base != 0 {
                    let stamp = if !cur_stamp.is_null() && *cur_stamp != STAMP_UNLOADED {
                        *cur_stamp
                    } else {
                        let loaded = u64::from(((base + FRAME_STAMP_RVA) as *const u32).read());
                        if !cur_stamp.is_null() {
                            *cur_stamp = loaded;
                        }
                        loaded
                    };
                    let cidx = cache.select_slot(set, table as usize, needle);
                    cache.entries[cidx] = ShaderParamCacheEntry {
                        table: table as usize,
                        needle,
                        off,
                        n: n as u8,
                        slot: u8::MAX,
                    };
                    cache.mark_miss(cidx, stamp as u32);
                }
                0
            }
        }
    }
}

/// Scalar integer-only cache-probe fast path with branchless 2-way tag matching
/// and 64B split-safe guest reads. Returns `Some(found)` on a confirmed positive
/// hit, valid cached miss, or empty table (`n == 0`); returns `None` when the caller
/// should invoke [`probe_shader_param_miss_cold`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn probe_shader_param_hit(
    cache: &ShaderParamCache,
    table: *const u8,
    needle: u32,
    needle_hash: u32,
    image_base: usize,
    cur_stamp: &mut u64,
) -> Option<bool> {
    unsafe {
        let n = table.add(3).read() as usize;
        if n == 0 {
            return Some(false);
        }
        let off = read_u16_no_split(table.add(0x0e));
        let base_idx = shader_param_cache_idx_hashed(table as usize, needle_hash) * SHADER_PARAM_CACHE_WAYS;
        let set_ptr = cache.entries.as_ptr().add(base_idx) as *const u64;
        let want_hi = u64::from(needle) | (u64::from(off) << 32) | ((n as u64) << 48);
        // Both ways occupy one 32B-aligned half cache line; match both tags branchlessly
        // so Zen 4 avoids mispredicting way-0 vs way-1 vs miss.
        let lo0 = set_ptr.read();
        let hi0 = set_ptr.add(1).read();
        let lo1 = set_ptr.add(2).read();
        let hi1 = set_ptr.add(3).read();
        let table_u64 = table as u64;
        let miss0 = (lo0 ^ table_u64) | ((hi0 ^ want_hi) << 8);
        let miss1 = (lo1 ^ table_u64) | ((hi1 ^ want_hi) << 8);
        let hit0 = miss0 == 0;
        let hit1 = miss1 == 0;
        if !(hit0 | hit1) {
            return None;
        }
        let hi = core::hint::select_unpredictable(hit0, hi0, hi1);
        let way = usize::from(!hit0);
        let slot = (hi >> 56) as u8;
        if slot != u8::MAX {
            let pair_p = table.add(usize::from(off)).add(usize::from(slot) * 8);
            let packed = read_u32_no_split(pair_p);
            // `needle` is already 30-bit (`key & 0x3fff_ffff`), so `(packed >> 2) == needle`
            // compares directly against the register-resident `needle`.
            if (packed >> 2) == needle {
                let val = read_u32_no_split(pair_p.add(4));
                return Some(((packed & 3) == 0) & (val != u32::MAX));
            }
        } else if image_base != 0 {
            let mut stamp = *cur_stamp;
            if stamp == STAMP_UNLOADED {
                stamp = u64::from(read_u32_no_split((image_base + FRAME_STAMP_RVA) as *const u8));
                *cur_stamp = stamp;
            }
            if cache.is_miss_valid(base_idx + way, stamp as u32) {
                return Some(false);
            }
        }
        None
    }
}

/// Outlined multi-table (`count >= 2`) pipeline for [`lookup_shader_param_avx512`]
/// so `count == 0` / `count == 1` avoid saving callee-saved registers and multi-table
/// hits share a single inlined [`probe_shader_param_hit`] copy.
///
/// # Safety
/// Caller must guarantee the CPU supports AVX2 (required by
/// [`probe_shader_param_miss_cold`]) and `count >= 2` with `array` holding `count`
/// valid parameter tables.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe extern "C" fn lookup_shader_param_multi_avx2(
    array: *const *const *const u8,
    count: usize,
    needle: u32,
) -> u8 {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

    let image_base = IMAGE_BASE.load(Relaxed);
    let needle_hash = needle.wrapping_mul(0x85eb_ca6b);
    let mut cur_stamp = STAMP_UNLOADED;
    let cache_ptr = SHADER_PARAM_CACHE.with(std::cell::UnsafeCell::get);
    let mut local_hits = 0u64;
    let mut local_misses = 0u64;

    // SAFETY: `count >= 2` and `array` holds `count` valid parameter tables.
    // Issue 2-level non-stalling prefetch: warm `next_obj + 0xc98` (3,224 B past
    // `next_obj`, missed by the HW stream prefetcher) and `array[i + 2]`'s `obj`
    // slot while probing `table[i]`.
    unsafe {
        let mut i = 0usize;
        let ret = loop {
            let cur_entry = read_u64_no_split(array.add(i).cast()) as *const *const u8;
            let cur_obj = read_u64_no_split(cur_entry.cast()) as *const u8;
            let cur_raw = read_u64_no_split(cur_obj.add(0xc98)) as *const u8;
            let next_i = i + 1;
            if next_i < count {
                let next_entry = read_u64_no_split(array.add(next_i).cast()) as *const *const u8;
                let next_obj = read_u64_no_split(next_entry.cast()) as *const u8;
                _mm_prefetch(next_obj.add(0xc98).cast(), _MM_HINT_T0);
                if next_i + 1 < count {
                    let next2_entry =
                        read_u64_no_split(array.add(next_i + 1).cast()) as *const *const u8;
                    _mm_prefetch(next2_entry.cast(), _MM_HINT_T0);
                }
            }
            let table = cur_raw.add(8);
            match probe_shader_param_hit(
                &*cache_ptr,
                table,
                needle,
                needle_hash,
                image_base,
                &mut cur_stamp,
            ) {
                Some(true) => {
                    local_hits += 1;
                    break 1;
                }
                Some(false) => {
                    local_hits += 1;
                }
                None => {
                    local_misses += 1;
                    let mut stamp_slot = cur_stamp;
                    let found =
                        probe_shader_param_miss_cold(cache_ptr, table, needle, &mut stamp_slot);
                    cur_stamp = stamp_slot;
                    if found != 0 {
                        break 1;
                    }
                }
            }
            i = next_i;
            if i == count {
                break 0;
            }
        };
        let c = &mut *cache_ptr;
        c.multi_pending_calls = c.multi_pending_calls.wrapping_add(1);
        c.multi_pending_hits = c.multi_pending_hits.wrapping_add(local_hits);
        c.multi_pending_misses = c.multi_pending_misses.wrapping_add(local_misses);
        if c.multi_pending_calls >= SHADER_PARAM_MULTI_FLUSH_CALLS {
            flush_shader_param_multi_stats(cache_ptr);
        }
        ret
    }
}

/// Replaces `FUN_1401d7580` (inlining `FUN_144f42210` and `FUN_144f42240`).
///
/// Unified 2-way 128-set (256-entry) 16B-aligned per-thread cache (zero 64B line splits,
/// 4 KiB single-page `entries`, hoisted `IMAGE_BASE` / lazy `FRAME_STAMP_RVA` load,
/// branchless 2-way `u64` tag compare, split-safe guest reads) with an outlined
/// `extern "C"` AVX2 miss helper so the `count == 1` fast path stays a zero-callee-save
/// tail-calling leaf and `count >= 2` tail-calls the scalar multi-table loop.
/// # Safety
/// Caller must guarantee the CPU supports AVX2 (required by the outlined
/// [`probe_shader_param_miss_cold`] and [`lookup_shader_param_multi_avx2`] callees)
/// and `count >= 1` with `array` holding `count` valid parameter tables.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn lookup_shader_param_avx512(
    array: *const *const *const u8,
    count: usize,
    needle: u32,
) -> u8 {
    // SAFETY: `count >= 1` and `array` holds `count` valid parameter tables.
    unsafe {
        if count == 1 {
            let cache_ptr = SHADER_PARAM_CACHE.with(std::cell::UnsafeCell::get);
            let obj = read_u64_no_split((read_u64_no_split(array.cast()) as *const u8).cast())
                as *const u8;
            let table = (read_u64_no_split(obj.add(0xc98)) as *const u8).add(8);
            let image_base = IMAGE_BASE.load(Relaxed);
            let needle_hash = needle.wrapping_mul(0x85eb_ca6b);
            let mut cur_stamp = STAMP_UNLOADED;
            if let Some(found) = probe_shader_param_hit(
                &*cache_ptr,
                table,
                needle,
                needle_hash,
                image_base,
                &mut cur_stamp,
            ) {
                return u8::from(found);
            }
            return probe_shader_param_miss_cold(cache_ptr, table, needle, std::ptr::null_mut());
        }
        lookup_shader_param_multi_avx2(array, count, needle)
    }
}

/// Direct AVX2 detour entry installed at load time on AVX2+ hosts (`V3-2.8`,
/// removes AVX-512 requirement so all AVX2 hosts get the 3-stage prefetch + 64-entry cache).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe extern "win64" fn recomp_lookup_shader_param_avx512(
    array: *const *const *const u8,
    count: u16,
    key: u32,
) -> u8 {
    if count == 0 {
        return 0;
    }
    unsafe { lookup_shader_param_avx512(array, usize::from(count), key & 0x3fff_ffff) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lookup_shader_param_avx2(
    array: *const *const *const u8,
    count: usize,
    needle: u32,
) -> u8 {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_set1_epi32,
    };

    let v_mask = _mm256_set1_epi32(!3u32 as i32);
    let v_needle = _mm256_set1_epi32((needle << 2) as i32);

    // SAFETY: `array` holds `count` valid double-indirected parameter tables.
    unsafe {
        for i in 0..count {
            let obj = *(*array.add(i));
            let table = (obj.add(0xc98) as *const *const u8).read().add(8);
            let n = table.add(3).read() as usize;
            if n == 0 {
                continue;
            }
            let off = (table.add(0x0e) as *const u16).read() as usize;
            let pairs = table.add(off) as *const u32;
            let mut j = 0usize;
            let mut matched = false;
            while j + 4 <= n {
                let p = pairs.add(j * 2);
                let v = _mm256_loadu_si256(p as *const __m256i);
                let eq = _mm256_cmpeq_epi32(_mm256_and_si256(v, v_mask), v_needle);
                let hit = (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32) & 0x55;
                if hit != 0 {
                    let lane = hit.trailing_zeros() as usize;
                    let packed = p.add(lane).read();
                    if (packed & 3) == 0 && p.add(lane + 1).read() != u32::MAX {
                        return 1;
                    }
                    matched = true;
                    break;
                }
                j += 4;
            }
            if !matched {
                while j < n {
                    let packed = pairs.add(j * 2).read();
                    if (packed >> 2) == needle {
                        if (packed & 3) == 0 && pairs.add(j * 2 + 1).read() != u32::MAX {
                            return 1;
                        }
                        break;
                    }
                    j += 1;
                }
            }
        }
    }
    0
}

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
unsafe fn lookup_shader_param_scalar(
    array: *const *const *const u8,
    count: usize,
    needle: u32,
) -> u8 {
    // SAFETY: `array` holds `count` valid double-indirected parameter tables.
    unsafe {
        for i in 0..count {
            let obj = *(*array.add(i));
            let table = (obj.add(0xc98) as *const *const u8).read().add(8);
            let n = table.add(3).read() as usize;
            if n == 0 {
                continue;
            }
            let off = (table.add(0x0e) as *const u16).read() as usize;
            let pairs = table.add(off) as *const u32;
            for j in 0..n {
                let packed = pairs.add(j * 2).read();
                if (packed >> 2) == needle {
                    if (packed & 3) == 0 && pairs.add(j * 2 + 1).read() != u32::MAX {
                        return 1;
                    }
                    break;
                }
            }
        }
    }
    0
}

pub extern "win64" fn recomp_lookup_shader_param(
    array: *const *const *const u8,
    count: u16,
    key: u32,
) -> u8 {
    if count == 0 {
        return 0;
    }
    let needle = key & 0x3fff_ffff;
    let count = usize::from(count);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512F checked at runtime; `array` satisfies title contract.
        return unsafe { lookup_shader_param_avx512(array, count, needle) };
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: AVX2 enabled at compile time; `array` satisfies title contract.
        unsafe { lookup_shader_param_avx2(array, count, needle) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; `array` satisfies title contract.
            return unsafe { lookup_shader_param_avx2(array, count, needle) };
        }
        // SAFETY: `array` satisfies title contract.
        unsafe { lookup_shader_param_scalar(array, count, needle) }
    }
}

const OPEN_HASH_MISSING: u64 = u64::MAX;

#[cold]
#[inline(never)]
unsafe extern "C" fn open_hash_lookup_direct_cold(map: *const u8, key: u32) -> u64 {
    // Direct-indexed / single-entry mode (`[map + 0x1c] == 0`).
    unsafe {
        let count = (map.add(0x6c) as *const u16).read() as u32;
        if count == 1 {
            if key == 0 {
                return 0;
            }
            let inner = (map.add(0x28) as *const *const u8).read();
            if (inner.add(0x1c) as *const u32).read() == key {
                return 0;
            }
            return OPEN_HASH_MISSING;
        }
        if count > key {
            return u64::from(key);
        }
        OPEN_HASH_MISSING
    }
}

#[cold]
#[inline(never)]
unsafe extern "win64" fn open_hash_lookup_direct_to_out_cold(
    map: *const u8,
    key: u32,
    out_val: *mut u32,
) -> u8 {
    unsafe {
        let res = open_hash_lookup_direct_cold(map, key);
        if res != OPEN_HASH_MISSING {
            out_val.write(res as u32);
            1
        } else {
            0
        }
    }
}

#[inline(always)]
unsafe fn open_hash_lookup_u32_scalar(entries: *const u64, cap: u32, key: u32) -> Option<u32> {
    let mask = cap.wrapping_sub(1);
    let mut idx = key & mask;
    unsafe {
        loop {
            let kv = entries.add(idx as usize).read();
            let k = kv as u32;
            if k == key {
                return Some((kv >> 32) as u32);
            }
            if k == u32::MAX {
                return None;
            }
            idx = idx.wrapping_add(1) & mask;
        }
    }
}

/// 4-wide AVX2 linear-probe over packed `{ key: u32, val: u32 }` entries:
/// tests key match and `u32::MAX` empty sentinel across 4 slots in one vector
/// load + one `stop != 0` branch (replacing 2 serial branches per slot).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn open_hash_lookup_u32_avx2(entries: *const u64, cap: u32, key: u32) -> Option<u32> {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256,
        _mm256_movemask_ps, _mm256_set1_epi32,
    };
    let mask = cap.wrapping_sub(1);
    let idx = key & mask;
    let mut base = idx & !3;
    let mut active = 0x55u32 & (0xFFu32 << ((idx & 3) * 2));
    let mut checked = 4u32 - (idx & 3);
    let v_key = _mm256_set1_epi32(key as i32);
    let v_empty = _mm256_set1_epi32(-1);
    // SAFETY: caller guarantees `cap >= 4 && cap.is_power_of_two()` and `entries`
    // holds `cap` valid `{ key: u32, val: u32 }` entries, so `[base, base + 4)`
    // is always strictly within `[0, cap)`.
    unsafe {
        loop {
            let ptr = entries.add(base as usize);
            let v = _mm256_loadu_si256(ptr.cast::<__m256i>());
            let hit = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, v_key)))
                as u32)
                & active;
            let emp = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, v_empty)))
                as u32)
                & active;
            let stop = hit | emp;
            if stop != 0 {
                let lsb = stop & stop.wrapping_neg();
                if (hit & lsb) != 0 {
                    let lane = stop.trailing_zeros();
                    return Some((ptr.add((lane >> 1) as usize).read() >> 32) as u32);
                }
                return None;
            }
            if checked >= cap {
                return None;
            }
            checked = checked.wrapping_add(4);
            base = base.wrapping_add(4) & mask;
            active = 0x55u32;
        }
    }
}

#[inline(always)]
unsafe fn open_hash_lookup_u32_hash(map: *const u8, key: u32) -> Option<u32> {
    if key == u32::MAX {
        return None;
    }
    unsafe {
        let cap = (map.add(0x18) as *const u32).read();
        if cap == 0 {
            return None;
        }
        let entries = (map.add(0x20) as *const *const u64).read();
        if cap >= 4 && cap.is_power_of_two() {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                return open_hash_lookup_u32_avx2(entries, cap, key);
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    return open_hash_lookup_u32_avx2(entries, cap, key);
                }
            }
        }
        open_hash_lookup_u32_scalar(entries, cap, key)
    }
}

#[inline(always)]
unsafe fn open_hash_lookup_u32_inner(map: *const u8, key: u32) -> Option<u32> {
    unsafe {
        if (map.add(0x1c) as *const u32).read() == 0 {
            let res = open_hash_lookup_direct_cold(map, key);
            return (res != OPEN_HASH_MISSING).then_some(res as u32);
        }
        open_hash_lookup_u32_hash(map, key)
    }
}

/// Replaces `FUN_140047dc0`: open-addressed power-of-two `u32 -> u32` lookup
/// using 4-wide AVX2 linear probing (`stop = hit | empty` cuts serial branch
/// mispredicts) and a tail-called direct-index fallback (zero stack frame).
pub extern "win64" fn recomp_open_hash_lookup_u32(
    map: *const u8,
    key: u32,
    out_val: *mut u32,
) -> u8 {
    // SAFETY: `map` and `out_val` follow the title's `FUN_140047dc0` contract.
    unsafe {
        if (map.add(0x1c) as *const u32).read() == 0 {
            return open_hash_lookup_direct_to_out_cold(map, key, out_val);
        }
        if let Some(val) = open_hash_lookup_u32_hash(map, key) {
            out_val.write(val);
            1
        } else {
            0
        }
    }
}

/// Replacement for `HASH_FindNextPrimeTableSize` (`+0x00f6200`, 840 xrefs).
/// Binary-searches the 61-element prime table instead of scanning linearly.
pub extern "win64" fn recomp_find_next_prime(min_size: u32) -> u32 {
    let idx = RAGE_PRIMES.partition_point(|&p| p <= min_size);
    RAGE_PRIMES.get(idx).copied().unwrap_or(0)
}

/// Replacement for `HASH_LookupChainedMapU32` (`+0x50cef40`, 1,326 xrefs).
/// Eliminates hardware `DIV` via Lemire reciprocal multiplication for RAGE
/// prime bucket counts and bitmask for power-of-two bucket counts.
pub extern "win64" fn recomp_lookup_chained_map_u32(
    buckets: *const *const u8,
    bucket_count: u32,
    key: u32,
    default_val: u32,
) -> u32 {
    if bucket_count == 0 {
        return default_val;
    }
    let idx = fast_rem_u32(key, bucket_count) as usize;
    // SAFETY: verified against `+0x50cef40`: node layout `{ key: u32, val: u32, next: *const Node }`.
    unsafe {
        let mut node = buckets.add(idx).read();
        while !node.is_null() {
            if (node as *const u32).read() == key {
                let val = (node.add(4) as *const u32).read();
                return if val == u32::MAX { default_val } else { val };
            }
            node = (node.add(8) as *const *const u8).read();
        }
    }
    default_val
}

#[inline(always)]
unsafe fn probe_murmur3_u16_table(table_desc: *const u8, key: u32, hash: u32) -> Option<u16> {
    // SAFETY: table descriptor layout `{ cap: u32, _pad: u32, entries: *const Entry8 }`.
    unsafe {
        let cap = (table_desc as *const u32).read();
        if cap == 0 {
            return None;
        }
        let entries = (table_desc.add(8) as *const *const u8).read();
        let mask = cap.wrapping_sub(1);
        let mut idx = hash & mask;
        loop {
            let slot = entries.add((idx as usize) * 8);
            let k = (slot as *const u32).read();
            if k == key {
                return Some((slot.add(4) as *const u16).read());
            }
            if k == 0 {
                return None;
            }
            idx = idx.wrapping_add(1) & mask;
        }
    }
}

/// Replacement for `HASH_Murmur3LookupU16` (`+0x08e8930`, 2,269 xrefs).
/// Computes the Murmur3 finalizer once instead of twice and probes both
/// open-addressed power-of-two tables cleanly via `(idx + 1) & mask`.
pub extern "win64" fn recomp_murmur3_lookup_u16(key: u32, table_idx: u8) -> u16 {
    if key == 0 {
        return 0;
    }
    let base = IMAGE_BASE.load(Relaxed);
    let off = usize::from(table_idx) * 16;
    let hash = murmur3_fmix32(key);
    // SAFETY: globals at `+0x75c7268` and `+0x75c72a8` verified against `+0x08e8930`.
    unsafe {
        if let Some(val) = probe_murmur3_u16_table((base + MURMUR3_TABLE1_RVA + off) as *const u8, key, hash) {
            return val;
        }
        probe_murmur3_u16_table((base + MURMUR3_TABLE2_RVA + off) as *const u8, key, hash).unwrap_or(0)
    }
}

/// Replacement for `HASH_LookupGlobalChainedMapU64` (`+0x165d660`, 376 xrefs):
/// replaces 64-bit hardware `DIV` with Barrett floor-reciprocal reduction.
pub extern "win64" fn recomp_lookup_global_chained_u64(key: u64) -> usize {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x165d660`.
    unsafe {
        let n = ((base + GLOBAL_CHAINED_U64_COUNT_RVA) as *const u32).read();
        if n == 0 {
            return 0;
        }
        let buckets = ((base + GLOBAL_CHAINED_U64_BUCKETS_RVA) as *const *const *const u8).read();
        let idx = fast_rem_u64_by_u32(key, n) as usize;
        let mut node = buckets.add(idx).read();
        while !node.is_null() {
            if (node as *const u64).read() == key {
                return (node.add(8) as *const usize).read();
            }
            node = (node.add(0x10) as *const *const u8).read();
        }
        0
    }
}

/// Replacement for `HASH_FindKeyInChainedTables` (`+0x00746e0`, 675 xrefs):
/// walks chained open-addressed sub-tables returning hits directly in registers
/// (eliminating the per-iteration `&mut local` stack store/reload) and
/// prefetching the next sub-table header & count.
pub extern "win64" fn recomp_find_key_in_chained_tables(
    container: *const u8,
    key: u32,
    out_idx: *mut u32,
) -> u8 {
    // SAFETY: verified instruction-by-instruction against `+0x00746e0`.
    unsafe {
        let count = (container.add(0x14) as *const i32).read();
        if count <= 0 {
            return 0;
        }
        let n = count as usize;
        let tables = container.add(0x18) as *const *const u8;
        let mut acc = 0u32;
        for i in 0..n {
            let tbl = tables.add(i).read();
            #[cfg(target_arch = "x86_64")]
            if i + 1 < n {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let next = tables.add(i + 1).read();
                _mm_prefetch(next.add(0x18).cast(), _MM_HINT_T0);
                _mm_prefetch(next.add(0x6c).cast(), _MM_HINT_T0);
            }
            if let Some(local) = open_hash_lookup_u32_inner(tbl, key) {
                out_idx.write(acc.wrapping_add(local));
                return 1;
            }
            acc = acc.wrapping_add(u32::from((tbl.add(0x6c) as *const u16).read()));
        }
        0
    }
}

/// Replacement for `HASH_Murmur3LockedLookupPtr` (`+0x4f61f30`, 959 xrefs):
/// uses concurrent shared `SRWLOCK` when `sync::apply` has upgraded `MURMUR3_PTR_CS`
/// (eliminating reader-vs-reader CS lock contention across all recording/job workers,
/// `V3-2.6`) and probes the power-of-two Murmur3 table cleanly via `(idx + 1) & mask`.
///
/// Note: a plain seqlock cannot replace `MURMUR3_SRW` solely inside `lookup.rs`
/// because writer hooks live in `sync.rs` (`MURMUR3_SRW` is private there) and
/// the retail rehash (`+0x20996b0`, called from `+0x1c18572`) immediately
/// tail-jumps to `ENGINE_FREE` (`+0x4d9c130`) on the old `entries` buffer without
/// QSBR/deferred reclamation.
pub extern "win64" fn recomp_murmur3_locked_lookup_ptr(key: u32) -> usize {
    if key == 0 {
        return 0;
    }
    // Compute the Murmur3 finalizer before entering the critical section.
    let hash = murmur3_fmix32(key);
    let base = IMAGE_BASE.load(Relaxed);
    #[cfg(windows)]
    let use_srw = super::sync::murmur3_srw_active();
    #[cfg(not(windows))]
    let use_srw = false;
    let cs = (base + MURMUR3_PTR_CS_RVA) as *mut u8;
    // SAFETY: verified instruction-by-instruction against `+0x4f61f30`.
    unsafe {
        #[cfg(windows)]
        if use_srw {
            super::sync::murmur3_read_lock();
        } else {
            super::sync::recomp_critical_section_lock(cs);
        }
        #[cfg(not(windows))]
        super::sync::recomp_critical_section_lock(cs);
        let cap = ((base + MURMUR3_PTR_CAP_RVA) as *const u32).read();
        let mut res = 0usize;
        if cap != 0 {
            let mask = cap.wrapping_sub(1);
            let entries = ((base + MURMUR3_PTR_ENTRIES_RVA) as *const *const u8).read();
            let mut idx = (hash & mask) as usize;
            loop {
                let entry = entries.add(idx << 4);
                let k = (entry as *const u32).read();
                if k == 0 {
                    break;
                }
                if k == key {
                    res = (entry.add(8) as *const usize).read();
                    break;
                }
                idx = (idx + 1) & (mask as usize);
            }
        }
        #[cfg(windows)]
        if use_srw {
            super::sync::murmur3_read_unlock();
        } else {
            super::sync::recomp_critical_section_unlock(cs);
        }
        #[cfg(not(windows))]
        super::sync::recomp_critical_section_unlock(cs);
        res
    }
}

/// Generation-tagged 256-entry 32B-aligned TLS cache for `LOOKUP_ENTITY_FADE_PARAMS_RVA` (`RVA 0x04DA_33F0`) on subrender
/// recording threads, eliminating repeated 3-level pointer chases (`0.203 IPC`)
/// during draw-list recording where entity fade records are immutable for the frame.
/// `vals` sits at offset 0 (32B-aligned, zero misaligned loads/stores) and `stamp` +
/// `valid` occupy the first 64B header line so they never 4K-alias with `entries[0]`.
const ENTITY_FADE_CACHE_LEN: usize = 256;
const ENTITY_FADE_CACHE_SHIFT: u32 = 24;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct EntityFadeCacheEntry {
    vals: [u32; 6],
    idx: u32,
    write_f: u8,
}

const _: () = {
    assert!(std::mem::size_of::<EntityFadeCacheEntry>() == 32);
    assert!(std::mem::offset_of!(EntityFadeCacheEntry, vals) == 0);
};

impl EntityFadeCacheEntry {
    const EMPTY: Self = Self {
        vals: [0; 6],
        idx: u32::MAX,
        write_f: 0,
    };
}

#[repr(C, align(64))]
struct EntityFadeCache {
    stamp: u32,
    valid: [u64; ENTITY_FADE_CACHE_LEN / 64],
    entries: [EntityFadeCacheEntry; ENTITY_FADE_CACHE_LEN],
}

impl EntityFadeCache {
    const EMPTY: Self = Self {
        stamp: 0,
        valid: [0; ENTITY_FADE_CACHE_LEN / 64],
        entries: [EntityFadeCacheEntry::EMPTY; ENTITY_FADE_CACHE_LEN],
    };

    #[cfg(test)]
    #[inline(always)]
    fn get(&mut self, slot: usize, idx: u32, stamp: u32) -> Option<([u32; 6], bool)> {
        if self.stamp != stamp {
            self.valid = [0; ENTITY_FADE_CACHE_LEN / 64];
            self.stamp = stamp;
            return None;
        }
        let bit_set = ((self.valid[slot >> 6] >> (slot & 63)) & 1) != 0;
        let ce = &self.entries[slot];
        if bit_set && ce.idx == idx {
            Some((ce.vals, ce.write_f != 0))
        } else {
            None
        }
    }

    #[inline(always)]
    fn insert(&mut self, slot: usize, idx: u32, stamp: u32, vals: [u32; 6], write_f: bool) {
        if self.stamp != stamp {
            self.valid = [0; ENTITY_FADE_CACHE_LEN / 64];
            self.stamp = stamp;
        }
        self.entries[slot] = EntityFadeCacheEntry { vals, idx, write_f: u8::from(write_f) };
        self.valid[slot >> 6] |= 1u64 << (slot & 63);
    }
}

thread_local! {
    static ENTITY_FADE_CACHE: std::cell::UnsafeCell<EntityFadeCache> =
        const { std::cell::UnsafeCell::new(EntityFadeCache::EMPTY) };
}

#[inline(always)]
unsafe fn lookup_entity_fade_params_core(
    idx: u32,
    count: u32,
    tbl: *const u8,
    base2: *const u8,
) -> ([u32; 6], bool) {
    if count <= idx {
        return ([0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0], false);
    }
    unsafe {
        let entry = tbl.add((idx as usize) * 24);
        // 24-byte `entry` records straddle a 64B cache-line boundary 37.5% of the time
        // between `+0x00` and `+0x14` (`flags`): prefetch `+0x00` before reading `+0x14`
        // so both cache lines fetch in parallel instead of serially.
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_prefetch(entry.cast(), std::arch::x86_64::_MM_HINT_T0);
        let flags = entry.add(0x14).read();
        if (flags & 1) == 0 {
            return ([0; 6], true);
        }
        let r14 = (entry as *const u32).read() as usize;
        let edi = (entry.add(4) as *const u32).read() as usize;
        let sub_idx = (entry.add(0x0c) as *const u32).read() as usize;
        let node = (base2.add((r14 << 5) + 8) as *const *const u8).read().add(edi << 6);
        if (flags & 6) == 2 {
            let arr = (node.add(8) as *const *const u8).read().add(sub_idx << 4);
            let v4 = (arr.add(4) as *const u32).read();
            let v8 = (arr.add(8) as *const u32).read();
            return ([v4, v4, 0, 0, v8, v8], true);
        }
        // `rec` is a 32-byte record (`sub_idx << 5`); read all words unconditionally
        // so `a`, `b`, and `d` lower to branchless `cmov` selects.
        let rec = (node.add(0x18) as *const *const u8).read().add(sub_idx << 5);
        let v4 = (rec.add(4) as *const u32).read();
        let v8 = (rec.add(8) as *const u32).read();
        let e = (rec.add(0x0c) as *const u32).read();
        let f = (rec.add(0x10) as *const u32).read();
        let c = (rec.add(0x14) as *const u32).read();
        let d_raw = (rec.add(0x1c) as *const u32).read();
        let flag2 = (flags & 2) != 0;
        let flag8 = (flags & 8) != 0;
        let a = if !flag2 && flag8 { 0x3f80_0000 } else { v4 };
        let b = if flag2 { v4 } else if flag8 { 0x3f80_0000 } else { v8 };
        let d = if flag2 { 0 } else { d_raw };
        ([a, b, c, d, e, f], true)
    }
}

#[inline(always)]
fn entity_fade_cache_slot(idx: u32) -> usize {
    ((idx.wrapping_mul(0x9e37_79b9) >> ENTITY_FADE_CACHE_SHIFT) as usize)
        & (ENTITY_FADE_CACHE_LEN - 1)
}

#[inline(always)]
unsafe fn write_entity_fade_outputs(
    vals: [u32; 6],
    write_f: bool,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        out_a.write(vals[0]);
        out_b.write(vals[1]);
        out_c.write(vals[2]);
        out_d.write(vals[3]);
        out_e.write(vals[4]);
        if write_f {
            out_f.write(vals[5]);
        }
    }
}

#[inline(always)]
unsafe fn write_entity_fade_oob(
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
) {
    unsafe {
        out_a.write(0x3f80_0000);
        out_b.write(0x3f80_0000);
        out_c.write(0);
        out_d.write(0);
        out_e.write(0);
    }
}

/// Direct uncached lookup writing `out_a..out_f` in exact order per branch without
/// collecting a 6-word tuple at a shared join block. Hoists `base2` onto the same
/// cache-line fetch as `count` and `tbl`, issues `base2[r14]` before reading
/// `edi`/`sub_idx`, and loads the entire 32-byte `rec` into two volatile XMM
/// registers (on `sse4.1+`) before storing `out_a..out_f` with branchless `cmov`
/// selects (zero store-to-load aliasing barriers, zero conditional memory operands,
/// and minimal GPR pressure).
#[cfg(any(test, not(all(windows, target_arch = "x86_64", target_feature = "avx"))))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn lookup_entity_fade_params_write_from(
    idx: u32,
    count: u32,
    tbl: *const u8,
    base2_slot: *const *const u8,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        if count <= idx {
            write_entity_fade_oob(out_a, out_b, out_c, out_d, out_e);
            return;
        }
        // `base2` sits at `+0x00` of the same 32B half-line as `count` (`+0x0c`) and
        // `tbl` (`+0x10`): load it before chasing `entry` so it overlaps the DRAM miss.
        let base2 = *base2_slot;
        let entry = tbl.add((idx as usize) * 24);
        // 24-byte `entry` records straddle a 64B cache-line boundary 37.5% of the time
        // between `+0x00` (`r14`/`edi`/`sub_idx`) and `+0x14` (`flags`): prefetch `+0x00`
        // before reading `+0x14` so both cache lines fetch in parallel while disabled
        // records still skip line-0 scalar loads and never dereference `base2`.
        #[cfg(target_arch = "x86_64")]
        std::arch::x86_64::_mm_prefetch(entry.cast(), std::arch::x86_64::_MM_HINT_T0);
        let flags = entry.add(0x14).read();
        if (flags & 1) == 0 {
            out_a.write(0);
            out_b.write(0);
            out_c.write(0);
            out_d.write(0);
            out_e.write(0);
            out_f.write(0);
            return;
        }
        let r14 = (entry as *const u32).read() as usize;
        // Start the dependent `base2[r14]` load immediately while reading `edi`/`sub_idx`
        // from the already-resident entry line.
        let node_table = (base2.add((r14 << 5) + 8) as *const *const u8).read();
        let edi = (entry.add(4) as *const u32).read() as usize;
        let sub_idx = (entry.add(0x0c) as *const u32).read() as usize;
        let node = node_table.add(edi << 6);
        if (flags & 6) == 2 {
            let arr = (node.add(8) as *const *const u8).read().add(sub_idx << 4);
            let packed = (arr.add(4) as *const u64).read_unaligned();
            let v4 = packed as u32;
            let v8 = (packed >> 32) as u32;
            out_a.write(v4);
            out_b.write(v4);
            out_c.write(0);
            out_d.write(0);
            out_e.write(v8);
            out_f.write(v8);
            return;
        }
        // `rec` is always a 32-byte record (`sub_idx << 5`); load `[rec..rec+0x20]` into
        // two volatile 128-bit XMM registers (VEX-128 on `x86-64-v3`, no `vzeroupper`)
        // before writing `out_a..out_f` so stores never introduce aliasing/store-forwarding
        // barriers, memory operands stay unconditional, and GPRs stay free.
        let rec = (node.add(0x18) as *const *const u8).read().add(sub_idx << 5);
        #[cfg(all(target_arch = "x86_64", target_feature = "sse4.1"))]
        let (v4, v8, e, f, c, d_raw) = {
            use std::arch::x86_64::{_mm_extract_epi32, _mm_loadu_si128};
            let lo = _mm_loadu_si128(rec.cast());
            let hi = _mm_loadu_si128(rec.add(0x10).cast());
            (
                _mm_extract_epi32::<1>(lo) as u32,
                _mm_extract_epi32::<2>(lo) as u32,
                _mm_extract_epi32::<3>(lo) as u32,
                _mm_extract_epi32::<0>(hi) as u32,
                _mm_extract_epi32::<1>(hi) as u32,
                _mm_extract_epi32::<3>(hi) as u32,
            )
        };
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse4.1")))]
        let (v4, v8, e, f, c, d_raw) = (
            (rec.add(4) as *const u32).read(),
            (rec.add(8) as *const u32).read(),
            (rec.add(0x0c) as *const u32).read(),
            (rec.add(0x10) as *const u32).read(),
            (rec.add(0x14) as *const u32).read(),
            (rec.add(0x1c) as *const u32).read(),
        );
        // `flag2` overrides `flag8` for both `a` and `b`, and forces `d = 0`:
        // test bit 3 once (`flag8`), then bit 1 once (`flag2`), lowering to cmov.
        let flag2 = (flags & 2) != 0;
        let flag8 = (flags & 8) != 0;
        let a_non2 = core::hint::select_unpredictable(flag8, 0x3f80_0000u32, v4);
        let b_non2 = core::hint::select_unpredictable(flag8, 0x3f80_0000u32, v8);
        let a = core::hint::select_unpredictable(flag2, v4, a_non2);
        let b = core::hint::select_unpredictable(flag2, v4, b_non2);
        let d = core::hint::select_unpredictable(flag2, 0u32, d_raw);
        out_a.write(a);
        out_b.write(b);
        out_c.write(c);
        out_d.write(d);
        out_e.write(e);
        out_f.write(f);
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn lookup_entity_fade_params_write_at(
    meta: *const u8,
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        if meta.is_null() {
            write_entity_fade_oob(out_a, out_b, out_c, out_d, out_e);
            return;
        }
        let count = (meta.add(ENTITY_FADE_COUNT_RVA - ENTITY_FADE_BASE2_RVA) as *const u32).read();
        let tbl = (meta.add(ENTITY_FADE_TABLE_RVA - ENTITY_FADE_BASE2_RVA) as *const *const u8).read();
        let base2_slot = meta as *const *const u8;
        lookup_entity_fade_params_write_from(
            idx, count, tbl, base2_slot, out_a, out_b, out_c, out_d, out_e, out_f,
        );
    }
}

// Zero-frame Windows x64 leaf assembly for `LOOKUP_ENTITY_FADE_PARAMS_RVA`
// (`global_asm!` + full `.seh_proc`/`.seh_endprologue`/`.seh_endproc` metadata,
// matching `larp-gpu::safecopy` and keeping `NAKED_ATTR_ALLOWLIST = 0/0/0`).
// - Single `.text` copy shared by `larp_recomp_lookup_entity_fade_params` and
//   `larp_lookup_entity_fade_params_write`.
// - Expects `ecx = idx`, `rdx = out_a`, `r8 = out_b`, `r9 = out_c`,
//   `[rsp+0x28..0x38] = out_d..out_f`.
// - Touches only volatile GPRs (`rax, rcx, rdx, r8, r9, r10, r11`), zero XMM
//   registers (0 pushes, 0 pops, 0 `sub rsp`, no `vzeroupper` needed).
#[cfg(all(windows, target_arch = "x86_64", target_feature = "avx"))]
core::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl larp_recomp_lookup_entity_fade_params",
    ".def larp_recomp_lookup_entity_fade_params; .scl 2; .type 32; .endef",
    ".seh_proc larp_recomp_lookup_entity_fade_params",
    "larp_recomp_lookup_entity_fade_params:",
    ".seh_endprologue",
    "lea r11, [rip + {globals}]",
    "mov r10, qword ptr [r11]",
    "mov rax, qword ptr [r11 + 8]",
    "test rax, rax",
    "jz {cached}",
    "mov rax, qword ptr gs:[rax]",
    "test rax, rax",
    "jz {cached}",
    "cmp byte ptr [rax + {subrender_off}], 0",
    "jne {cached}",
    ".Lfade_write_from_r10:",
    "cmp dword ptr [r10 + 0x0c], ecx",
    "jbe 2f",
    "mov r11, qword ptr [r10]",
    "mov r10, qword ptr [r10 + 0x10]",
    "mov eax, ecx",
    "lea rcx, [rax + 2*rax]",
    "lea r10, [r10 + 8*rcx]",
    // 24-byte `entry` straddles a 64B cache line 37.5% of the time between `+0x00`
    // (`r14`/`edi`/`sub_idx`) and `+0x14` (`flags`); prefetch `+0x00` before reading
    // `+0x14` so both lines fetch in parallel (W31 uProf hit `entity_fade_params` at CPI 5.38).
    "prefetcht0 byte ptr [r10]",
    "movzx eax, byte ptr [r10 + 0x14]",
    "test al, 1",
    "jz 3f",

    "mov ecx, dword ptr [r10]",
    "shl rcx, 5",
    "mov r11, qword ptr [r11 + rcx + 8]",
    "mov ecx, dword ptr [r10 + 4]",
    "mov r10d, dword ptr [r10 + 0x0c]",
    "shl rcx, 6",
    "add r11, rcx",

    "mov ecx, eax",
    "and cl, 6",
    "cmp cl, 2",
    "je 4f",

    "mov r11, qword ptr [r11 + 0x18]",
    "shl r10, 5",
    "add r11, r10",
    "mov r10d, dword ptr [r11 + 0x04]",
    "mov ecx, 0x3f800000",
    "test al, 8",
    "cmove ecx, r10d",
    "test al, 2",
    "cmovne ecx, r10d",
    "mov dword ptr [rdx], ecx",
    "mov edx, dword ptr [r11 + 0x08]",
    "mov ecx, 0x3f800000",
    "test al, 8",
    "cmovne edx, ecx",
    "test al, 2",
    "cmovne edx, r10d",
    "mov dword ptr [r8], edx",
    "mov ecx, 0",
    "mov eax, dword ptr [r11 + 0x1c]",
    "cmovne eax, ecx",
    "mov r8d, dword ptr [r11 + 0x14]",
    "mov edx, dword ptr [r11 + 0x0c]",
    "mov ecx, dword ptr [r11 + 0x10]",
    "mov r10, qword ptr [rsp + 0x28]",
    "mov r11, qword ptr [rsp + 0x30]",
    "mov dword ptr [r9], r8d",
    "mov r9, qword ptr [rsp + 0x38]",
    "mov dword ptr [r10], eax",
    "mov dword ptr [r11], edx",
    "mov dword ptr [r9], ecx",
    "ret",

    "2:",
    "mov r10, qword ptr [rsp + 0x28]",
    "mov r11, qword ptr [rsp + 0x30]",
    "mov dword ptr [rdx], 0x3f800000",
    "mov dword ptr [r8], 0x3f800000",
    "mov dword ptr [r9], 0",
    "mov dword ptr [r10], 0",
    "mov dword ptr [r11], 0",
    "ret",

    "3:",
    "mov r10, qword ptr [rsp + 0x28]",
    "mov r11, qword ptr [rsp + 0x30]",
    "mov rcx, qword ptr [rsp + 0x38]",
    "xor eax, eax",
    "mov dword ptr [rdx], eax",
    "mov dword ptr [r8], eax",
    "mov dword ptr [r9], eax",
    "mov dword ptr [r10], eax",
    "mov dword ptr [r11], eax",
    "mov dword ptr [rcx], eax",
    "ret",

    "4:",
    "mov r11, qword ptr [r11 + 8]",
    "shl r10, 4",
    "mov rax, qword ptr [r11 + r10 + 4]",
    "mov r10, qword ptr [rsp + 0x28]",
    "mov r11, qword ptr [rsp + 0x30]",
    "mov rcx, qword ptr [rsp + 0x38]",
    "mov dword ptr [rdx], eax",
    "mov dword ptr [r8], eax",
    "mov dword ptr [r9], 0",
    "mov dword ptr [r10], 0",
    "shr rax, 32",
    "mov dword ptr [r11], eax",
    "mov dword ptr [rcx], eax",
    "ret",
    ".seh_endproc",

    ".p2align 4",
    ".globl larp_lookup_entity_fade_params_write",
    ".def larp_lookup_entity_fade_params_write; .scl 2; .type 32; .endef",
    ".seh_proc larp_lookup_entity_fade_params_write",
    "larp_lookup_entity_fade_params_write:",
    ".seh_endprologue",
    "mov r10, qword ptr [rip + {globals}]",
    "jmp .Lfade_write_from_r10",
    ".seh_endproc",

    globals = sym ENTITY_FADE_GLOBALS,
    subrender_off = const TLS_SUBRENDER_FLAG_OFFSET,
    cached = sym lookup_entity_fade_params_cached,
);

#[cfg(all(windows, target_arch = "x86_64", target_feature = "avx"))]
unsafe extern "win64" {
    /// Replacement for `LOOKUP_ENTITY_FADE_PARAMS_RVA` (`RVA 0x04DA_33F0`).
    /// Zero-frame `global_asm!` leaf with full `.seh_proc` metadata.
    pub fn larp_recomp_lookup_entity_fade_params(
        idx: u32,
        out_a: *mut u32,
        out_b: *mut u32,
        out_c: *mut u32,
        out_d: *mut u32,
        out_e: *mut u32,
        out_f: *mut u32,
    );
    /// Direct uncached leaf loading `ENTITY_FADE_GLOBALS.meta` (used by cold
    /// `cached` fallback and directly verified by unit tests).
    fn larp_lookup_entity_fade_params_write(
        idx: u32,
        out_a: *mut u32,
        out_b: *mut u32,
        out_c: *mut u32,
        out_d: *mut u32,
        out_e: *mut u32,
        out_f: *mut u32,
    );
}

#[cfg(all(windows, target_arch = "x86_64", target_feature = "avx"))]
use self::larp_lookup_entity_fade_params_write as lookup_entity_fade_params_write;
#[cfg(all(windows, target_arch = "x86_64", target_feature = "avx"))]
pub use self::larp_recomp_lookup_entity_fade_params as recomp_lookup_entity_fade_params;

#[cfg(not(all(windows, target_arch = "x86_64", target_feature = "avx")))]
#[inline(always)]
unsafe fn lookup_entity_fade_params_write(
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    // `ENTITY_FADE_GLOBALS.meta` is initialized to `&ZERO_ENTITY_FADE_META` and only
    // ever overwritten with a non-null `base + ENTITY_FADE_BASE2_RVA` in `apply()`.
    let meta = ENTITY_FADE_GLOBALS.meta.load(Relaxed) as *const u8;
    unsafe {
        let count = (meta.add(ENTITY_FADE_COUNT_RVA - ENTITY_FADE_BASE2_RVA) as *const u32).read();
        let tbl = (meta.add(ENTITY_FADE_TABLE_RVA - ENTITY_FADE_BASE2_RVA) as *const *const u8).read();
        let base2_slot = meta as *const *const u8;
        lookup_entity_fade_params_write_from(
            idx, count, tbl, base2_slot, out_a, out_b, out_c, out_d, out_e, out_f,
        );
    }
}

/// Outlined cache-miss + fill path sharing the exact 7-arg `win64` signature so
/// [`lookup_entity_fade_params_cached`] can tail-call it directly.
#[inline(never)]
unsafe extern "win64" fn lookup_entity_fade_params_miss_and_fill(
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    let base = IMAGE_BASE.load(Relaxed);
    if base == 0 {
        unsafe {
            write_entity_fade_oob(out_a, out_b, out_c, out_d, out_e);
        }
        return;
    }
    unsafe {
        let stamp = ((base + FRAME_STAMP_RVA) as *const u32).read();
        let count = ((base + ENTITY_FADE_COUNT_RVA) as *const u32).read();
        let tbl = ((base + ENTITY_FADE_TABLE_RVA) as *const *const u8).read();
        let base2 = ((base + ENTITY_FADE_BASE2_RVA) as *const *const u8).read();
        let (vals, write_f) = lookup_entity_fade_params_core(idx, count, tbl, base2);
        if stamp != 0 {
            let cache = &mut *ENTITY_FADE_CACHE.with(std::cell::UnsafeCell::get);
            cache.insert(entity_fade_cache_slot(idx), idx, stamp, vals, write_f);
        }
        write_entity_fade_outputs(vals, write_f, out_a, out_b, out_c, out_d, out_e, out_f);
    }
}

/// Outlined subrender-worker (`tls + 0x1110 != 0`) cached lookup and cold
/// unpopulated-TEB fallback sharing the exact 7-arg `win64` signature so
/// [`recomp_lookup_entity_fade_params`] has a single tail-call (`jmp`) target
/// with zero `sub rsp` / stack-arg copy overhead on the dominant uncached path.
#[inline(never)]
unsafe extern "win64" fn lookup_entity_fade_params_cached(
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        let mut tls = super::sync::current_title_tls_block_fast();
        if tls.is_null() {
            tls = super::sync::current_title_tls_block();
        }
        #[cfg(target_arch = "x86_64")]
        if ENTITY_FADE_GLOBALS.tls_off.load(Relaxed) == 0
            && let Some(off) = larp_loader::direct_tls_block_offset()
            && off != 0
        {
            ENTITY_FADE_GLOBALS
                .tls_off
                .store(off, std::sync::atomic::Ordering::Release);
        }
        if tls.is_null() || tls.add(TLS_SUBRENDER_FLAG_OFFSET).read() == 0 {
            lookup_entity_fade_params_write(idx, out_a, out_b, out_c, out_d, out_e, out_f);
            return;
        }
        let base = IMAGE_BASE.load(Relaxed);
        if base == 0 {
            lookup_entity_fade_params_write(idx, out_a, out_b, out_c, out_d, out_e, out_f);
            return;
        }
        let stamp = ((base + FRAME_STAMP_RVA) as *const u32).read();
        if stamp == 0 {
            lookup_entity_fade_params_write(idx, out_a, out_b, out_c, out_d, out_e, out_f);
            return;
        }
        let cache = &*ENTITY_FADE_CACHE.with(std::cell::UnsafeCell::get);
        let slot = entity_fade_cache_slot(idx);
        let entry = &cache.entries[slot];
        if cache.stamp != stamp
            || ((cache.valid[slot >> 6] >> (slot & 63)) & 1) == 0
            || entry.idx != idx
        {
            lookup_entity_fade_params_miss_and_fill(idx, out_a, out_b, out_c, out_d, out_e, out_f);
            return;
        }
        out_a.write(entry.vals[0]);
        out_b.write(entry.vals[1]);
        out_c.write(entry.vals[2]);
        out_d.write(entry.vals[3]);
        out_e.write(entry.vals[4]);
        if entry.write_f != 0 {
            out_f.write(entry.vals[5]);
        }
    }
}

/// Replacement for `LOOKUP_ENTITY_FADE_PARAMS_RVA` (`RVA 0x04DA_33F0`, #1 guest address in Wave 2 uProf, `0.195 IPC`):
/// verified instruction-by-instruction against `RVA 0x04DA_33F0..0x04DA_3528`.
/// On Windows x64 (`avx`), see `global_asm!` above (`larp_recomp_lookup_entity_fade_params`).
#[cfg(not(all(windows, target_arch = "x86_64", target_feature = "avx")))]
pub extern "win64" fn recomp_lookup_entity_fade_params(
    idx: u32,
    out_a: *mut u32,
    out_b: *mut u32,
    out_c: *mut u32,
    out_d: *mut u32,
    out_e: *mut u32,
    out_f: *mut u32,
) {
    unsafe {
        let tls = super::sync::current_title_tls_block_fast();
        if tls.is_null() || tls.add(TLS_SUBRENDER_FLAG_OFFSET).read() != 0 {
            lookup_entity_fade_params_cached(idx, out_a, out_b, out_c, out_d, out_e, out_f);
            return;
        }
        lookup_entity_fade_params_write(idx, out_a, out_b, out_c, out_d, out_e, out_f);
    }
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    IMAGE_BASE.store(base, Relaxed);
    if base != 0 {
        ENTITY_FADE_GLOBALS
            .meta
            .store((base + ENTITY_FADE_BASE2_RVA) as *mut u8, std::sync::atomic::Ordering::Release);
    }
    #[cfg(target_arch = "x86_64")]
    if let Some(off) = larp_loader::direct_tls_block_offset()
        && off != 0
    {
        ENTITY_FADE_GLOBALS
            .tls_off
            .store(off, std::sync::atomic::Ordering::Release);
    }
    let param_lookup_entry = {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            recomp_lookup_shader_param_avx512 as *const () as usize
        } else {
            recomp_lookup_shader_param as *const () as usize
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            recomp_lookup_shader_param as *const () as usize
        }
    };
    let targets = [
        FunctionTarget {
            name: "vic_LookupShaderParamSet",
            offset: LOOKUP_SHADER_PARAM_RVA,
            prologue: LOOKUP_SHADER_PARAM_PROLOGUE,
            replacement: param_lookup_entry,
        },
        FunctionTarget {
            name: "vic_OpenHashLookupU32",
            offset: OPEN_HASH_LOOKUP_U32_RVA,
            prologue: OPEN_HASH_LOOKUP_U32_PROLOGUE,
            replacement: recomp_open_hash_lookup_u32 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_FindNextPrimeTableSize",
            offset: FIND_NEXT_PRIME_RVA,
            prologue: FIND_NEXT_PRIME_PROLOGUE,
            replacement: recomp_find_next_prime as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_LookupChainedMapU32",
            offset: LOOKUP_CHAINED_MAP_U32_RVA,
            prologue: LOOKUP_CHAINED_MAP_U32_PROLOGUE,
            replacement: recomp_lookup_chained_map_u32 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_LookupGlobalChainedMapU64",
            offset: LOOKUP_GLOBAL_CHAINED_U64_RVA,
            prologue: LOOKUP_GLOBAL_CHAINED_U64_PROLOGUE,
            replacement: recomp_lookup_global_chained_u64 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_FindKeyInChainedTables",
            offset: FIND_KEY_IN_CHAINED_TABLES_RVA,
            prologue: FIND_KEY_IN_CHAINED_TABLES_PROLOGUE,
            replacement: recomp_find_key_in_chained_tables as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_Murmur3LookupU16",
            offset: MURMUR3_LOOKUP_U16_RVA,
            prologue: MURMUR3_LOOKUP_U16_PROLOGUE,
            replacement: recomp_murmur3_lookup_u16 as *const () as usize,
        },
        FunctionTarget {
            name: "HASH_Murmur3LockedLookupPtr",
            offset: MURMUR3_LOCKED_LOOKUP_PTR_RVA,
            prologue: MURMUR3_LOCKED_LOOKUP_PTR_PROLOGUE,
            replacement: recomp_murmur3_locked_lookup_ptr as *const () as usize,
        },
        FunctionTarget {
            name: "ENTITY_LookupFadeParams",
            offset: LOOKUP_ENTITY_FADE_PARAMS_RVA,
            prologue: LOOKUP_ENTITY_FADE_PARAMS_PROLOGUE,
            replacement: recomp_lookup_entity_fade_params as *const () as usize,
        },
        FunctionTarget {
            name: "RT_SwissTableFindOrInsertA",
            offset: RT_SWISSTABLE_A_RVA,
            prologue: RT_SWISSTABLE_A_PROLOGUE,
            replacement: recomp_rt_swisstable_find_or_insert_a as *const () as usize,
        },
        FunctionTarget {
            name: "RT_SwissTableFindOrInsertB",
            offset: RT_SWISSTABLE_B_RVA,
            prologue: RT_SWISSTABLE_B_PROLOGUE,
            replacement: recomp_rt_swisstable_find_or_insert_b as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    for t in &targets {
        if let Some(reason) = super::detour_skip_reason(t.offset) {
            match reason {
                super::DetourSkipReason::ViperCompat => tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [lookup]: deferred for VIper compatibility (VIPER_OFF=1 or LARP_VIPER_COMPAT=0 restores)"
                ),
                super::DetourSkipReason::ColdCrossModule => tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [lookup]: retired cold cross-module detour (default OFF; LARP_RECOMP_COLD_LOCKS=1 restores)"
                ),
            }
            continue;
        }
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [lookup]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [lookup]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [lookup]: detour install failed"
                );
            }
        }
    }
    replaced
}

// ---- `V3-2.2`: Recompiled `RT_SWISSTABLE_A_RVA` (`RVA 0x04EE_2B60`) & `RT_SWISSTABLE_B_RVA` (`RVA 0x055B_B360`) RT SwissTable find-or-insert ----

const RT_SWISS_GROUP_BYTES: usize = 0x790;
const RT_SWISS_ENTRY_BYTES: usize = 0x78;
const RT_SWISS_CACHE_LEN: usize = 1024;
const RT_SWISS_CACHE_SHIFT: u32 = 64 - RT_SWISS_CACHE_LEN.trailing_zeros();

#[derive(Clone, Copy)]
struct RtSwissCacheEntry {
    groups: usize,
    key: u64,
    slot: u32,
}

impl RtSwissCacheEntry {
    const EMPTY: Self = Self { groups: 0, key: 0, slot: 0 };
}

thread_local! {
    static RT_SWISS_CACHE: std::cell::UnsafeCell<[RtSwissCacheEntry; RT_SWISS_CACHE_LEN]> =
        const { std::cell::UnsafeCell::new([RtSwissCacheEntry::EMPTY; RT_SWISS_CACHE_LEN]) };
}

#[inline(always)]
fn rt_swiss_cache_idx(groups: usize, key: u64) -> usize {
    let h = (key ^ (key >> 27) ^ ((groups as u64) >> 4)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h >> RT_SWISS_CACHE_SHIFT) as usize) & (RT_SWISS_CACHE_LEN - 1)
}

#[inline(always)]
fn rt_swiss_fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k
}

#[inline(always)]
unsafe fn rt_swiss_write_out(out: *mut u8, groups: *mut u8, total_slots: u32, slot: u32, inserted: u8) -> *mut u8 {
    unsafe {
        (out as *mut *mut u8).write(groups);
        (out.add(8) as *mut u32).write(total_slots);
        (out.add(12) as *mut u32).write(slot);
        out.add(16).write(inserted);
    }
    groups
}

/// Bit-exact Rust recompilation of `RT_SWISSTABLE_A_RVA` (`RVA 0x04EE_2B60`) and
/// `RT_SWISSTABLE_B_RVA` (`RVA 0x055B_B360`, `phase 78` `RVA 0x0326_0DB0` Loops 1–3 &
/// `RVA 0x0326_1FD0` SwissTable find-or-insert), fronted by a 256-entry direct-mapped
/// mutation-safe TLS hit cache (re-validates live `groups`, `tag < 0x80`, and `entry.key == key`).
#[inline]
unsafe fn rt_swisstable_find_or_insert_impl(
    table: *mut u8,
    out: *mut u8,
    key_ptr: *const u64,
    rehash_fn: unsafe extern "win64" fn(*mut u8, u32),
) -> *mut u8 {
    unsafe {
        let key = key_ptr.read();
        // Fast mutation-safe TLS cache hit probe (eliminates fmix64 + SIMD tag scan on
        // repeated lookups across `build_b` (`RVA 0x0326_0DB0`)'s 3 loops over `items_634c`).
        let group_count = (table as *const u32).read();
        if group_count != 0 {
            let groups = (table.add(8) as *const *mut u8).read();
            let total_slots = group_count << 4;
            let cidx = rt_swiss_cache_idx(groups as usize, key);
            let hit = RT_SWISS_CACHE.with(|cell| {
                let ce = (&*cell.get())[cidx];
                if ce.groups == groups as usize && ce.key == key && ce.slot < total_slots {
                    let g = (ce.slot >> 4) as usize;
                    let lane = (ce.slot & 0xf) as usize;
                    let grp = groups.add(g * RT_SWISS_GROUP_BYTES);
                    let tag = grp.add(lane).read();
                    if tag < 0x80 {
                        let entry_key = (grp.add(0x10 + lane * RT_SWISS_ENTRY_BYTES) as *const u64).read();
                        if entry_key == key {
                            return Some(ce.slot);
                        }
                    }
                }
                None
            });
            if let Some(slot) = hit {
                return rt_swiss_write_out(out, groups, total_slots, slot, 0);
            }
        }

        let hash = rt_swiss_fmix64(key);
        let tag = (hash as u8) & 0x7f;

        loop {
            let group_count = (table as *const u32).read();
            if group_count == 0 {
                rehash_fn(table, 0);
                continue;
            }
            let mask = group_count - 1;
            let groups = (table.add(8) as *const *mut u8).read();
            let mut g_idx = ((hash as u32) >> 7) & mask;

            #[cfg(target_arch = "x86_64")]
            let (tag_vec, empty_vec) = {
                use std::arch::x86_64::_mm_set1_epi8;
                (_mm_set1_epi8(tag as i8), _mm_set1_epi8(-128i8))
            };

            loop {
                let grp = groups.add((g_idx as usize) * RT_SWISS_GROUP_BYTES);
                let (mut match_mask, empty_mask): (u32, u32) = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8, __m128i};
                        let ctrl = _mm_load_si128(grp as *const __m128i);
                        let eq = _mm_cmpeq_epi8(ctrl, tag_vec);
                        let em = _mm_cmpeq_epi8(ctrl, empty_vec);
                        ((_mm_movemask_epi8(eq) as u32) & 0xffff, (_mm_movemask_epi8(em) as u32) & 0xffff)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let mut mm = 0u32;
                        let mut em = 0u32;
                        for lane in 0..16usize {
                            let b = grp.add(lane).read();
                            if b == tag {
                                mm |= 1u32 << lane;
                            } else if b == 0x80 {
                                em |= 1u32 << lane;
                            }
                        }
                        (mm, em)
                    }
                };

                while match_mask != 0 {
                    let lane = match_mask.trailing_zeros() as usize;
                    let entry = grp.add(0x10 + lane * RT_SWISS_ENTRY_BYTES);
                    if (entry as *const u64).read() == key {
                        let slot = (g_idx << 4) | (lane as u32);
                        let total_slots = group_count << 4;
                        let cidx = rt_swiss_cache_idx(groups as usize, key);
                        RT_SWISS_CACHE.with(|cell| {
                            (&mut *cell.get())[cidx] = RtSwissCacheEntry {
                                groups: groups as usize,
                                key,
                                slot,
                            };
                        });
                        return rt_swiss_write_out(out, groups, total_slots, slot, 0);
                    }
                    match_mask &= match_mask - 1;
                }

                if empty_mask != 0 {
                    let threshold = ((u64::from(group_count.wrapping_mul(0x570)))
                        .wrapping_mul(0x51eb_851f))
                        >> 37;
                    let len = (table.add(4) as *const u32).read();
                    if len == threshold as u32 {
                        rehash_fn(table, len.wrapping_add(len));
                        break;
                    }
                    let lane = empty_mask.trailing_zeros() as usize;
                    grp.add(lane).write(tag);
                    (table.add(4) as *mut u32).write(len + 1);
                    let slot = (g_idx << 4) | (lane as u32);
                    let total_slots = group_count << 4;
                    let entry = grp.add(0x10 + lane * RT_SWISS_ENTRY_BYTES);
                    (entry as *mut u64).write(key);
                    let prev_flags = (entry.add(8) as *const u32).read();
                    (entry.add(8) as *mut u32).write((prev_flags & 0x180) | 0xffff_0000);
                    std::ptr::write_bytes(entry.add(0x10), 0, 0x30);
                    (entry.add(0x40) as *mut u64).write(0xffff_0000_0000_0000u64);
                    std::ptr::write_bytes(entry.add(0x48), 0, 0x30);
                    let cidx = rt_swiss_cache_idx(groups as usize, key);
                    RT_SWISS_CACHE.with(|cell| {
                        (&mut *cell.get())[cidx] = RtSwissCacheEntry {
                            groups: groups as usize,
                            key,
                            slot,
                        };
                    });
                    return rt_swiss_write_out(out, groups, total_slots, slot, 1);
                }

                g_idx = (g_idx + 1) & mask;
            }
        }
    }
}

/// Direct intra-crate SwissTable find-or-insert for `rt_build.rs`, bypassing
/// the guest indirect call and detour stub while passing `base` explicitly so it
/// remains valid even when `LARP_RECOMP_LOOKUP=0`.
#[inline]
pub(crate) unsafe fn rt_swisstable_find_or_insert_direct(
    base: usize,
    table: *mut u8,
    is_a: bool,
    key: u64,
) -> (*mut u8, *mut u8) {
    #[repr(C)]
    struct Out {
        groups: *mut u8,
        total_slots: u32,
        slot: u32,
        inserted: u8,
        _pad: [u8; 7],
    }
    let rehash: unsafe extern "win64" fn(*mut u8, u32) = unsafe {
        std::mem::transmute(
            base + if is_a { RT_SWISSTABLE_A_REHASH_RVA } else { RT_SWISSTABLE_B_REHASH_RVA },
        )
    };
    let mut out = Out {
        groups: std::ptr::null_mut(),
        total_slots: 0,
        slot: 0,
        inserted: 0,
        _pad: [0; 7],
    };
    unsafe {
        rt_swisstable_find_or_insert_impl(table, (&raw mut out).cast::<u8>(), &key, rehash);
        let lane = (out.slot & 0xf) as usize;
        let grp = (out.slot >> 4) as usize;
        let val = out.groups.add(grp * RT_SWISS_GROUP_BYTES + lane * RT_SWISS_ENTRY_BYTES + 0x18);
        (out.groups, val)
    }
}

pub unsafe extern "win64" fn recomp_rt_swisstable_find_or_insert_a(
    table: *mut u8,
    out: *mut u8,
    key_ptr: *const u64,
) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    let rehash: unsafe extern "win64" fn(*mut u8, u32) =
        unsafe { std::mem::transmute(base + RT_SWISSTABLE_A_REHASH_RVA) };
    unsafe { rt_swisstable_find_or_insert_impl(table, out, key_ptr, rehash) }
}

pub unsafe extern "win64" fn recomp_rt_swisstable_find_or_insert_b(
    table: *mut u8,
    out: *mut u8,
    key_ptr: *const u64,
) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    let rehash: unsafe extern "win64" fn(*mut u8, u32) =
        unsafe { std::mem::transmute(base + RT_SWISSTABLE_B_REHASH_RVA) };
    unsafe { rt_swisstable_find_or_insert_impl(table, out, key_ptr, rehash) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_shader_param_matches_inlined_table_semantics() {
        let mut table_mem = vec![0u8; 64];
        // table starts at +8; header has count at +3 and pairs offset at +0x0e.
        let t = unsafe { table_mem.as_mut_ptr().add(8) };
        unsafe {
            t.add(3).write(3); // 3 entries
            (t.add(0x0e) as *mut u16).write(0x10);
            let pairs = t.add(0x10) as *mut u32;
            // Entry 0: key=10, flags=1 (ignored), val=7
            pairs.add(0).write((10 << 2) | 1);
            pairs.add(1).write(7);
            // Entry 1: key=20, flags=0, val=u32::MAX (missing)
            pairs.add(2).write(20 << 2);
            pairs.add(3).write(u32::MAX);
            // Entry 2: key=30, flags=0, val=99 (hit)
            pairs.add(4).write(30 << 2);
            pairs.add(5).write(99);
        }

        let mut obj = vec![0u8; 0xd00];
        unsafe {
            (obj.as_mut_ptr().add(0xc98) as *mut *mut u8).write(table_mem.as_mut_ptr());
        }
        let obj_ptr: *const u8 = obj.as_ptr();
        let entry_ptr: *const *const u8 = &obj_ptr;
        let arr = [entry_ptr];

        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 0, 30), 0);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 10), 0);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 20), 0);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 30 | 0xc000_0000), 1);
        assert_eq!(recomp_lookup_shader_param(arr.as_ptr(), 1, 40), 0);
    }

    #[test]
    fn open_hash_lookup_covers_hash_probe_wraparound_and_direct_modes() {
        let mut entries = [u32::MAX; 8]; // cap = 4 pairs
        // key=3 hashes to 3, key=7 collides and wraps to 0.
        entries[3 * 2] = 3;
        entries[3 * 2 + 1] = 300;
        entries[0] = 7;
        entries[1] = 700;

        let mut map_words = [0u64; 16];
        let map = map_words.as_mut_ptr() as *mut u8;
        unsafe {
            (map.add(0x1c) as *mut u32).write(1); // hash mode
            (map.add(0x18) as *mut u32).write(4); // cap
            (map.add(0x20) as *mut *const u32).write(entries.as_ptr());
        }
        let mut out = 0u32;
        assert_eq!(recomp_open_hash_lookup_u32(map, 7, &mut out), 1);
        assert_eq!(out, 700);
        assert_eq!(recomp_open_hash_lookup_u32(map, 11, &mut out), 0);
        assert_eq!(recomp_open_hash_lookup_u32(map, u32::MAX, &mut out), 0);

        // Direct-indexed mode (`[map + 0x1c] == 0`, count = 5).
        unsafe {
            (map.add(0x1c) as *mut u32).write(0);
            (map.add(0x6c) as *mut u16).write(5);
        }
        assert_eq!(recomp_open_hash_lookup_u32(map, 4, &mut out), 1);
        assert_eq!(out, 4);
        assert_eq!(recomp_open_hash_lookup_u32(map, 5, &mut out), 0);

        // Single-element mode (count = 1).
        let mut inner_words = [0u64; 4];
        let inner = inner_words.as_mut_ptr() as *mut u8;
        unsafe {
            (inner.add(0x1c) as *mut u32).write(0xabc);
            (map.add(0x6c) as *mut u16).write(1);
            (map.add(0x28) as *mut *const u8).write(inner);
        }
        out = 999;
        assert_eq!(recomp_open_hash_lookup_u32(map, 0, &mut out), 1);
        assert_eq!(out, 0);
        out = 999;
        assert_eq!(recomp_open_hash_lookup_u32(map, 0xabc, &mut out), 1);
        assert_eq!(out, 0);
        assert_eq!(recomp_open_hash_lookup_u32(map, 0xdef, &mut out), 0);
    }

    #[test]
    fn open_hash_lookup_avx2_and_scalar_parity_across_caps_offsets_and_edge_cases() {
        for &cap in &[1usize, 2, 4, 8, 16, 32] {
            let mask = cap - 1;
            // Extra trailing/leading slots let us test misaligned `entries` (`+1`/`+2`/`+3` u64s).
            let mut backing = vec![u64::MAX; cap + 4];
            let mut map_words = [0u64; 16];
            let map = map_words.as_mut_ptr() as *mut u8;
            for align_shift in 0usize..4 {
                let entries = unsafe { backing.as_mut_ptr().add(align_shift) };
                unsafe {
                    (map.add(0x1c) as *mut u32).write(1);
                    (map.add(0x18) as *mut u32).write(cap as u32);
                    (map.add(0x20) as *mut *const u64).write(entries);
                }
                // Empty table: every starting bucket misses without clobbering `out`.
                unsafe {
                    std::ptr::write_bytes(entries, 0xFF, cap * std::mem::size_of::<u64>());
                }
                for bucket in 0..cap {
                    let key = bucket as u32;
                    let mut out = 0xdead_beefu32;
                    assert_eq!(recomp_open_hash_lookup_u32(map, key, &mut out), 0);
                    assert_eq!(out, 0xdead_beef);
                }
                // Populate single hit at every slot, checking `val == key` & `val == u32::MAX`
                // are masked out by `0x55` (keys occupy even lanes only).
                for slot in 0..cap {
                    unsafe {
                        std::ptr::write_bytes(entries, 0xFF, cap * std::mem::size_of::<u64>());
                        let key = (slot as u32) | (cap as u32);
                        let val = if slot & 1 == 0 { u32::MAX } else { key.wrapping_add(cap as u32) };
                        entries.add(slot).write(u64::from(key) | (u64::from(val) << 32));
                        let mut out = 0x1234_5678u32;
                        assert_eq!(recomp_open_hash_lookup_u32(map, key, &mut out), 1);
                        assert_eq!(out, val);
                        assert_eq!(recomp_open_hash_lookup_u32(map, u32::MAX, &mut out), 0);
                        assert_eq!(out, val);
                        // Value equal to a missing probe key must never trigger a false hit.
                        if val != u32::MAX && val != key {
                            assert_eq!(recomp_open_hash_lookup_u32(map, val, &mut out), 0);
                        }
                        if cap >= 4 {
                            let scalar = open_hash_lookup_u32_scalar(entries, cap as u32, key);
                            assert_eq!(scalar, Some(val));
                            #[cfg(target_arch = "x86_64")]
                            if std::arch::is_x86_feature_detected!("avx2") {
                                assert_eq!(
                                    open_hash_lookup_u32_avx2(entries, cap as u32, key),
                                    scalar
                                );
                            }
                        }
                    }
                }
                // Collision chain wrapping across 4-entry boundaries & `cap - 1 -> 0`,
                // plus an empty hole blocking a later duplicate-bucket key.
                if cap >= 4 {
                    unsafe {
                        std::ptr::write_bytes(entries, 0xFF, cap * std::mem::size_of::<u64>());
                        let start = cap - 1;
                        let chain_len = (cap - 2).min(6);
                        for step in 0..chain_len {
                            let pos = (start + step) & mask;
                            let k = (start as u32) + ((step as u32 + 1) * (cap as u32));
                            let v = 10_000 + step as u32;
                            entries.add(pos).write(u64::from(k) | (u64::from(v) << 32));
                        }
                        // Leave `(start + chain_len) & mask` empty, place blocked key right after.
                        let blocked_pos = (start + chain_len + 1) & mask;
                        let blocked_k = (start as u32) + (99 * (cap as u32));
                        if blocked_pos != start {
                            entries
                                .add(blocked_pos)
                                .write(u64::from(blocked_k) | (777u64 << 32));
                        }
                        for step in 0..chain_len {
                            let k = (start as u32) + ((step as u32 + 1) * (cap as u32));
                            let mut out = 0u32;
                            assert_eq!(recomp_open_hash_lookup_u32(map, k, &mut out), 1);
                            assert_eq!(out, 10_000 + step as u32);
                        }
                        if blocked_pos != start {
                            let mut out = 0x55aa_55aau32;
                            assert_eq!(recomp_open_hash_lookup_u32(map, blocked_k, &mut out), 0);
                            assert_eq!(out, 0x55aa_55aa);
                        }
                        // Full table with no empty sentinel and absent key terminates with `None`.
                        #[cfg(target_arch = "x86_64")]
                        if std::arch::is_x86_feature_detected!("avx2") {
                            for i in 0..cap {
                                let k = 0x1000 + i as u32;
                                entries.add(i).write(u64::from(k) | (u64::from(i as u32) << 32));
                            }
                            for probe in 0..cap {
                                assert_eq!(
                                    open_hash_lookup_u32_avx2(entries, cap as u32, probe as u32),
                                    None
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_rem_and_next_prime_match_reference() {
        for &p in &RAGE_PRIMES {
            for &k in &[0u32, 1, 2, p - 1, p, p + 1, 0x1234_5678, u32::MAX - 1, u32::MAX] {
                assert_eq!(fast_rem_u32(k, p), k % p, "fast_rem_u32({k}, {p})");
            }
            let p64 = u64::from(p);
            for &k in &[
                0u64,
                1,
                p64 - 1,
                p64,
                p64 + 1,
                u64::from(u32::MAX),
                1u64 << 32,
                0x1234_5678_9abc_def0,
                u64::MAX - 1,
                u64::MAX,
            ] {
                assert_eq!(
                    u64::from(fast_rem_u64_by_u32(k, p)),
                    k % p64,
                    "fast_rem_u64_by_u32({k}, {p})"
                );
            }
        }
        assert_eq!(recomp_find_next_prime(0), 11);
        assert_eq!(recomp_find_next_prime(11), 29);
        assert_eq!(recomp_find_next_prime(102), 103);
        assert_eq!(recomp_find_next_prime(11_740_150), 11_740_151);
        assert_eq!(recomp_find_next_prime(11_740_151), 0);
    }

    #[test]
    fn chained_map_u32_handles_collisions_and_sentinel_default() {
        #[repr(C)]
        struct Node {
            key: u32,
            val: u32,
            next: *const Node,
        }
        let n2 = Node { key: 53 + 7, val: u32::MAX, next: std::ptr::null() };
        let n1 = Node { key: 7, val: 42, next: &n2 };
        let mut buckets = [std::ptr::null::<u8>(); 53];
        buckets[7] = (&n1 as *const Node).cast::<u8>();

        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 53, 7, 99), 42);
        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 53, 60, 99), 99);
        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 53, 12, 99), 99);
        assert_eq!(recomp_lookup_chained_map_u32(buckets.as_ptr(), 0, 7, 99), 99);
    }

    #[test]
    fn shader_param_avx2_matches_scalar_across_lengths_and_break_semantics() {
        for n in 0usize..=25 {
            // Table layout: 8-byte header prefix, then `table`:
            // table[3] = n (u8), table[0x0e..0x10] = offset (u16 = 0x10), pairs at table + 0x10.
            let mut raw_table = vec![0u8; 8 + 0x10 + n * 8 + 32];
            raw_table[8 + 3] = n as u8;
            raw_table[8 + 0x0e..8 + 0x10].copy_from_slice(&0x10u16.to_le_bytes());
            let pairs = unsafe { raw_table.as_mut_ptr().add(8 + 0x10) as *mut u32 };
            for j in 0..n {
                let (k, flags, val) = match j {
                    2 => (0x100 + j as u32, 1u32, 77u32),          // non-zero low flags -> break without match
                    5 => (0x100 + j as u32, 0u32, u32::MAX),       // sentinel val -> break without match
                    6 => (0x100 + 2, 0u32, 99u32),                 // duplicate key after j=2 (must NOT match due to break!)
                    _ => (0x100 + j as u32, 0u32, 1000 + j as u32),
                };
                unsafe {
                    pairs.add(j * 2).write((k << 2) | flags);
                    pairs.add(j * 2 + 1).write(val);
                }
            }
            let mut obj = vec![0u8; 0xca0];
            unsafe {
                (obj.as_mut_ptr().add(0xc98) as *mut *const u8).write(raw_table.as_ptr());
            }
            let obj_ptr = obj.as_ptr();
            let entry: *const *const u8 = &obj_ptr;
            let array = [entry];

            for probe in [0u32, 0x99, 0x100, 0x101, 0x102, 0x103, 0x104, 0x105, 0x107, 0x10e, 0x115, 0x118, 0xc000_0103] {
                let needle = probe & 0x3fff_ffff;
                let expected = unsafe { lookup_shader_param_scalar(array.as_ptr(), 1, needle) };
                let got = recomp_lookup_shader_param(array.as_ptr(), 1, probe);
                assert_eq!(got, expected, "n={n} probe={probe:#x}");
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let got_avx2 = unsafe { lookup_shader_param_avx2(array.as_ptr(), 1, needle) };
                    assert_eq!(got_avx2, expected, "avx2 n={n} probe={probe:#x}");
                    // `lookup_shader_param_avx512` now runs pure AVX2 with the TLS cache.
                    let got_cached_1 = unsafe { lookup_shader_param_avx512(array.as_ptr(), 1, needle) };
                    let got_cached_2 = unsafe { lookup_shader_param_avx512(array.as_ptr(), 1, needle) };
                    assert_eq!(got_cached_1, expected, "cached1 n={n} probe={probe:#x}");
                    assert_eq!(got_cached_2, expected, "cached2 n={n} probe={probe:#x}");
                }
            }
        }
    }

    #[test]
    fn shader_param_pipeline_multi_count_max_slot_and_cache_epochs() {
        let mut raw_tables: Vec<Vec<u8>> = Vec::new();
        let mut objs: Vec<Vec<u8>> = Vec::new();
        for t_idx in 0usize..10 {
            let n = if t_idx == 9 { 255usize } else { t_idx * 3 };
            let mut raw = vec![0u8; 8 + 0x10 + n * 8];
            raw[8 + 3] = n as u8;
            raw[8 + 0x0e..8 + 0x10].copy_from_slice(&0x10u16.to_le_bytes());
            let pairs = unsafe { raw.as_mut_ptr().add(8 + 0x10) as *mut u32 };
            for j in 0..n {
                unsafe {
                    pairs.add(j * 2).write(((t_idx * 1000 + j) as u32) << 2);
                    pairs.add(j * 2 + 1).write(j as u32);
                }
            }
            let mut obj = vec![0u8; 0xca0];
            unsafe {
                (obj.as_mut_ptr().add(0xc98) as *mut *const u8).write(raw.as_ptr());
            }
            raw_tables.push(raw);
            objs.push(obj);
        }
        let obj_ptrs: Vec<*const u8> = objs.iter().map(|o| o.as_ptr()).collect();
        let entry_ptrs: Vec<*const *const u8> = obj_ptrs.iter().map(|p| p as *const *const u8).collect();

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            for count in 1usize..=10 {
                // Hit in table 1 (first non-empty), middle, last, and miss (incl. slot 254 when n == 255).
                for probe in [0u32, 1000, 1002, 2005, 5014, 9000, 9254, 9999] {
                    let expected = unsafe { lookup_shader_param_scalar(entry_ptrs.as_ptr(), count, probe) };
                    let got1 = unsafe { lookup_shader_param_avx512(entry_ptrs.as_ptr(), count, probe) };
                    let got2 = unsafe { lookup_shader_param_avx512(entry_ptrs.as_ptr(), count, probe) };
                    assert_eq!(got1, expected, "count={count} probe={probe} pass1");
                    assert_eq!(got2, expected, "count={count} probe={probe} pass2");
                }
            }
            // Live mutation at cached hit slot 254 must be observed immediately.
            let last_pairs = unsafe { raw_tables[9].as_mut_ptr().add(8 + 0x10) as *mut u32 };
            unsafe { last_pairs.add(254 * 2 + 1).write(u32::MAX) };
            assert_eq!(unsafe { lookup_shader_param_avx512(entry_ptrs.as_ptr(), 10, 9254) }, 0);
        }

        // Verify per-frame miss_valid bitset reset, 2-way set placement & eviction,
        // without invalidating positive slots.
        let mut sc = ShaderParamCache::EMPTY;
        assert!(!sc.is_miss_valid(7, 1));
        sc.mark_miss(7, 1);
        assert!(sc.is_miss_valid(7, 1));
        assert!(!sc.is_miss_valid(7, 2));
        sc.mark_miss(255, 2);
        assert!(sc.is_miss_valid(255, 2));
        let s0 = sc.select_slot(5, 0x1000, 1);
        sc.entries[s0].table = 0x1000;
        sc.entries[s0].needle = 1;
        let s1 = sc.select_slot(5, 0x2000, 2);
        assert_ne!(s0, s1);
        assert_eq!(s0 / SHADER_PARAM_CACHE_WAYS, 5);
        assert_eq!(s1 / SHADER_PARAM_CACHE_WAYS, 5);
        sc.entries[s1].table = 0x2000;
        sc.entries[s1].needle = 2;
        assert_eq!(sc.select_slot(5, 0x1000, 1), s0);
        assert_eq!(sc.select_slot(5, 0x2000, 2), s1);
        assert_eq!(sc.select_slot(5, 0x3000, 3), s0);
        assert_eq!(sc.select_slot(5, 0x4000, 4), s1);

        // Verify EntityFadeCache epoch invalidation.
        let mut fc = EntityFadeCache::EMPTY;
        assert_eq!(fc.get(12, 42, 10), None);
        fc.insert(12, 42, 10, [1, 2, 3, 4, 5, 6], true);
        assert_eq!(fc.get(12, 42, 10), Some(([1, 2, 3, 4, 5, 6], true)));
        assert_eq!(fc.get(12, 42, 11), None);
        assert_eq!(fc.get(12, 99, 11), None);
    }

    #[test]
    fn entity_fade_params_core_covers_all_flag_modes() {
        let mut arr16 = [0u32; 8];
        arr16[1] = 11; // v4
        arr16[2] = 22; // v8
        let mut rec32 = [0u32; 8];
        rec32[1] = 101; // v4
        rec32[2] = 202; // v8
        rec32[3] = 303; // e
        rec32[4] = 404; // f
        rec32[5] = 505; // c
        rec32[7] = 707; // d_raw
        let mut node = [0usize; 8];
        node[1] = arr16.as_ptr() as usize; // +8
        node[3] = rec32.as_ptr() as usize; // +0x18
        let mut base2 = [0usize; 4];
        base2[1] = node.as_ptr() as usize; // +8

        let base2_ptr = base2.as_ptr().cast::<u8>();
        let mut entry = [0u8; 24];
        let mut run = |flags: u8, idx: u32, count: u32| -> ([u32; 6], bool) {
            entry[0x14] = flags;
            let (vals, write_f) = unsafe {
                lookup_entity_fade_params_core(idx, count, entry.as_ptr(), base2_ptr)
            };
            let mut out = [0xdead_beefu32; 6];
            unsafe {
                lookup_entity_fade_params_write_from(
                    idx,
                    count,
                    entry.as_ptr(),
                    &base2_ptr,
                    &mut out[0],
                    &mut out[1],
                    &mut out[2],
                    &mut out[3],
                    &mut out[4],
                    &mut out[5],
                );
            }
            assert_eq!(&out[..5], &vals[..5], "flags={flags:#x} idx={idx}");
            if write_f {
                assert_eq!(out[5], vals[5], "flags={flags:#x} idx={idx} out_f");
            } else {
                assert_eq!(out[5], 0xdead_beef, "out_f must stay untouched when count <= idx");
            }
            (vals, write_f)
        };
        assert_eq!(run(0xff, 1, 1), ([0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0], false));
        assert_eq!(run(0, 0, 1), ([0; 6], true));
        assert_eq!(run(1 | 2, 0, 1), ([11, 11, 0, 0, 22, 22], true)); // (flags & 6) == 2
        assert_eq!(run(1 | 2 | 4, 0, 1), ([101, 101, 505, 0, 303, 404], true)); // flag2
        assert_eq!(run(1 | 8, 0, 1), ([0x3f80_0000, 0x3f80_0000, 505, 707, 303, 404], true)); // flag8
        assert_eq!(run(1, 0, 1), ([101, 202, 505, 707, 303, 404], true)); // default
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn probe_shader_param_hit_branchless_two_way_cases() {
        let make_table = |n: u8, off: u16, entries: &[(u32, u32, u32)]| -> Vec<u8> {
            let mut raw = vec![0u8; usize::from(off) + entries.len() * 8 + 16];
            raw[3] = n;
            raw[0x0e..0x10].copy_from_slice(&off.to_le_bytes());
            for (slot, &(key, flags, val)) in entries.iter().enumerate() {
                let p = usize::from(off) + slot * 8;
                raw[p..p + 4].copy_from_slice(&((key << 2) | flags).to_le_bytes());
                raw[p + 4..p + 8].copy_from_slice(&val.to_le_bytes());
            }
            raw
        };

        let t0 = make_table(3, 0x10, &[(0x11, 0, 42), (0x22, 1, 9), (0x33, 0, u32::MAX)]);
        let t1 = make_table(2, 0x10, &[(0x44, 0, 77), (0x55, 0, 88)]);
        let t0_ptr = t0.as_ptr() as usize;
        let t1_ptr = t1.as_ptr() as usize;

        // Compute a synthetic base pointer so `fake_base + FRAME_STAMP_RVA` points at `stamp_word`
        // without allocating ~177 MiB or touching global `IMAGE_BASE` across parallel tests.
        let stamp_word = 0x1234u32;
        let fake_base = (&raw const stamp_word as usize).wrapping_sub(FRAME_STAMP_RVA);

        let needle0 = 0x11u32;
        let hash0 = needle0.wrapping_mul(0x85eb_ca6b);
        let real_set = shader_param_cache_idx_hashed(t0_ptr, hash0);
        let real_base = real_set * SHADER_PARAM_CACHE_WAYS;

        let mut cache = ShaderParamCache::EMPTY;
        // Way 0 positive hit (`slot = 0`, `flags = 0`, valid `val`).
        cache.entries[real_base] = ShaderParamCacheEntry {
            table: t0_ptr,
            needle: needle0,
            off: 0x10,
            n: 3,
            slot: 0,
        };
        // Way 1 holds a colliding/different entry in the same set.
        cache.entries[real_base + 1] = ShaderParamCacheEntry {
            table: t1_ptr,
            needle: needle0,
            off: 0x10,
            n: 2,
            slot: 1,
        };
        let mut stamp = STAMP_UNLOADED;
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t0.as_ptr(), needle0, hash0, fake_base, &mut stamp) },
            Some(true)
        );
        // Way 1 hit with matching set index (put `t1` with key `0x44` into way 1, dummy in way 0).
        let needle_t1 = 0x44u32;
        let hash_t1 = needle_t1.wrapping_mul(0x85eb_ca6b);
        let set_t1 = shader_param_cache_idx_hashed(t1_ptr, hash_t1);
        let base_t1 = set_t1 * SHADER_PARAM_CACHE_WAYS;
        cache.entries[base_t1] = ShaderParamCacheEntry {
            table: 0xdead_0000,
            needle: 0x99,
            off: 0x10,
            n: 1,
            slot: 0,
        };
        cache.entries[base_t1 + 1] = ShaderParamCacheEntry {
            table: t1_ptr,
            needle: needle_t1,
            off: 0x10,
            n: 2,
            slot: 0,
        };
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t1.as_ptr(), needle_t1, hash_t1, fake_base, &mut stamp) },
            Some(true)
        );
        // Tag mismatch (different `n` or `off`) -> miss (`None`).
        cache.entries[base_t1 + 1].n = 3;
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t1.as_ptr(), needle_t1, hash_t1, fake_base, &mut stamp) },
            None
        );
        cache.entries[base_t1 + 1].n = 2;
        cache.entries[base_t1 + 1].off = 0x14;
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t1.as_ptr(), needle_t1, hash_t1, fake_base, &mut stamp) },
            None
        );
        // Both ways occupied by other keys -> miss (`None`).
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t1.as_ptr(), 0x55, 0x55u32.wrapping_mul(0x85eb_ca6b), fake_base, &mut stamp) },
            None
        );
        // Valid cached miss in way 1, then stale stamp eviction.
        let miss_needle = 0x77u32;
        let miss_hash = miss_needle.wrapping_mul(0x85eb_ca6b);
        let miss_base = shader_param_cache_idx_hashed(t0_ptr, miss_hash) * SHADER_PARAM_CACHE_WAYS;
        cache.entries[miss_base] = ShaderParamCacheEntry {
            table: 0xbeef_0000,
            needle: 0x1,
            off: 0x10,
            n: 1,
            slot: 0,
        };
        cache.entries[miss_base + 1] = ShaderParamCacheEntry {
            table: t0_ptr,
            needle: miss_needle,
            off: 0x10,
            n: 3,
            slot: u8::MAX,
        };
        cache.mark_miss(miss_base + 1, stamp_word);
        let mut stamp_mut = STAMP_UNLOADED;
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t0.as_ptr(), miss_needle, miss_hash, fake_base, &mut stamp_mut) },
            Some(false)
        );
        assert_eq!(stamp_mut, u64::from(stamp_word));
        // Stale frame stamp forces cache miss (`None`) so caller rescans.
        let mut stale_stamp = u64::from(stamp_word + 1);
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t0.as_ptr(), miss_needle, miss_hash, fake_base, &mut stale_stamp) },
            None
        );
        // Non-zero low flags or sentinel value in cached positive slot return `Some(false)`.
        let flag_needle = 0x22u32;
        let flag_hash = flag_needle.wrapping_mul(0x85eb_ca6b);
        let flag_base = shader_param_cache_idx_hashed(t0_ptr, flag_hash) * SHADER_PARAM_CACHE_WAYS;
        cache.entries[flag_base] = ShaderParamCacheEntry {
            table: t0_ptr,
            needle: flag_needle,
            off: 0x10,
            n: 3,
            slot: 1,
        };
        assert_eq!(
            unsafe { probe_shader_param_hit(&cache, t0.as_ptr(), flag_needle, flag_hash, fake_base, &mut stamp_mut) },
            Some(false)
        );
        let sentinel_needle = 0x33u32;
        let sentinel_hash = sentinel_needle.wrapping_mul(0x85eb_ca6b);
        let sentinel_base =
            shader_param_cache_idx_hashed(t0_ptr, sentinel_hash) * SHADER_PARAM_CACHE_WAYS;
        cache.entries[sentinel_base] = ShaderParamCacheEntry {
            table: t0_ptr,
            needle: sentinel_needle,
            off: 0x10,
            n: 3,
            slot: 2,
        };
        assert_eq!(
            unsafe {
                probe_shader_param_hit(
                    &cache,
                    t0.as_ptr(),
                    sentinel_needle,
                    sentinel_hash,
                    fake_base,
                    &mut stamp_mut,
                )
            },
            Some(false)
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn lookup_shader_param_multi_avx2_counts_and_unaligned_addresses() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        #[repr(align(64))]
        struct AlignedBuf([u8; 4096]);

        // Test aligned tables across count = 0, 1, 2, 4, 8 plus mixed hits/misses & Stage 0 stats.
        let mut raw_tables: Vec<Box<AlignedBuf>> = Vec::new();
        let mut objs: Vec<Vec<u8>> = Vec::new();
        for t_idx in 0usize..8 {
            let mut raw = Box::new(AlignedBuf([0u8; 4096]));
            let n = if t_idx == 0 { 0 } else { 4 };
            // Place `table` at `cur_raw + 8`, with `off = 0x10` (aligned) or odd/split below.
            let t = 8usize;
            raw.0[t + 3] = n as u8;
            raw.0[t + 0x0e..t + 0x10].copy_from_slice(&0x10u16.to_le_bytes());
            for j in 0..n {
                let p = t + 0x10 + j * 8;
                let key = (t_idx as u32) * 100 + j as u32;
                let (flags, val) = if j == 2 { (1u32, 55u32) } else { (0u32, 1000 + j as u32) };
                raw.0[p..p + 4].copy_from_slice(&((key << 2) | flags).to_le_bytes());
                raw.0[p + 4..p + 8].copy_from_slice(&val.to_le_bytes());
            }
            let mut obj = vec![0u8; 0xca8];
            let raw_ptr = raw.0.as_ptr() as usize;
            obj[0xc98..0xca0].copy_from_slice(&raw_ptr.to_le_bytes());
            raw_tables.push(raw);
            objs.push(obj);
        }
        let obj_ptrs: Vec<*const u8> = objs.iter().map(|o| o.as_ptr()).collect();
        let entry_ptrs: Vec<*const *const u8> =
            obj_ptrs.iter().map(|p| p as *const *const u8).collect();

        // `count = 0` via public AVX2 detour entry.
        assert_eq!(
            unsafe { recomp_lookup_shader_param_avx512(entry_ptrs.as_ptr(), 0, 100) },
            0
        );

        let before = SHADER_PARAM_CACHE.with(|c| {
            let s = unsafe { &*c.get() };
            (s.multi_pending_calls, s.multi_pending_hits, s.multi_pending_misses)
        });
        for count in [1u16, 2, 4, 8] {
            for probe in [100u32, 102, 301, 703, 999] {
                let expected =
                    unsafe { lookup_shader_param_scalar(entry_ptrs.as_ptr(), usize::from(count), probe) };
                let got1 =
                    unsafe { recomp_lookup_shader_param_avx512(entry_ptrs.as_ptr(), count, probe) };
                let got2 =
                    unsafe { recomp_lookup_shader_param_avx512(entry_ptrs.as_ptr(), count, probe) };
                assert_eq!(got1, expected, "count={count} probe={probe} pass1");
                assert_eq!(got2, expected, "count={count} probe={probe} pass2");
            }
        }
        let after = SHADER_PARAM_CACHE.with(|c| {
            let s = unsafe { &*c.get() };
            (s.multi_pending_calls, s.multi_pending_hits, s.multi_pending_misses)
        });
        assert!(after.0 > before.0, "multi_calls must advance: {before:?} -> {after:?}");
        assert!(after.1 > before.1, "hits must advance on repeated probes: {before:?} -> {after:?}");
        assert!(after.2 > before.2, "misses must advance on cold probes: {before:?} -> {after:?}");

        // Explicitly place `cur_raw`, `table + 0x0e` (`u16` @ 63), `pair_p` (`u32` @ 61..63),
        // and `obj + 0xc98` (`u64` @ 57..63) across 64-byte cache-line boundaries.
        // Note: `0xc98 % 64 == 24`, so `obj_start in 33..40` puts `obj + 0xc98` at `57..63`;
        // `table = raw_off + 8`, so `raw_off == 41` puts `table + 0x0e` at `63`.
        for (idx, align_shift) in [33usize, 36, 39, 41, 55, 57, 60, 62, 63].into_iter().enumerate() {
            let mut raw = Box::new(AlignedBuf([0u8; 4096]));
            let raw_off = align_shift;
            let t = raw_off + 8;
            let target_mod = [61usize, 62, 63, 61, 62, 63, 60, 62, 63][idx];
            let pair_off = ((128 - (t & 63)) + target_mod) as u16;
            assert_eq!((t + usize::from(pair_off)) & 63, target_mod);
            if align_shift == 41 {
                assert_eq!((t + 0x0e) & 63, 63);
            }
            if align_shift == 33 || align_shift == 36 || align_shift == 39 {
                assert!(((align_shift + 0xc98) & 63) > 56);
            }
            raw.0[t + 3] = 2;
            raw.0[t + 0x0e..t + 0x10].copy_from_slice(&pair_off.to_le_bytes());
            let p0 = t + usize::from(pair_off);
            raw.0[p0..p0 + 4].copy_from_slice(&((0xabcdu32 << 2)).to_le_bytes());
            raw.0[p0 + 4..p0 + 8].copy_from_slice(&777u32.to_le_bytes());
            let p1 = p0 + 8;
            raw.0[p1..p1 + 4].copy_from_slice(&((0x1234u32 << 2) | 1).to_le_bytes());
            raw.0[p1 + 4..p1 + 8].copy_from_slice(&888u32.to_le_bytes());

            let mut obj_buf = Box::new(AlignedBuf([0u8; 4096]));
            let obj_start = align_shift;
            let raw_ptr = unsafe { raw.0.as_ptr().add(raw_off) } as usize;
            obj_buf.0[obj_start + 0xc98..obj_start + 0xca0]
                .copy_from_slice(&raw_ptr.to_le_bytes());
            let obj_ptr = unsafe { obj_buf.0.as_ptr().add(obj_start) };
            let entry_arr = [obj_ptr, obj_ptr];
            let entries = [entry_arr.as_ptr(), unsafe { entry_arr.as_ptr().add(1) }];

            for probe in [0xabcdu32, 0x1234, 0x5555] {
                let want = u8::from(probe == 0xabcd);
                let got1 = unsafe { lookup_shader_param_multi_avx2(entries.as_ptr(), 2, probe) };
                let got2 = unsafe { lookup_shader_param_multi_avx2(entries.as_ptr(), 2, probe) };
                assert_eq!(got1, want, "align_shift={align_shift} probe={probe:#x} pass1");
                assert_eq!(got2, want, "align_shift={align_shift} probe={probe:#x} pass2");
            }
        }
    }

    #[test]
    fn entity_fade_params_split_cacheline_24b_entry() {
        #[repr(align(64))]
        struct AlignedLine([u8; 256]);

        let mut arr16 = [0u32; 8];
        arr16[1] = 11;
        arr16[2] = 22;
        let mut rec32 = [0u32; 8];
        rec32[1] = 101;
        rec32[2] = 202;
        rec32[3] = 303;
        rec32[4] = 404;
        rec32[5] = 505;
        rec32[7] = 707;
        let mut node = [0usize; 8];
        node[1] = arr16.as_ptr() as usize;
        node[3] = rec32.as_ptr() as usize;
        let mut base2 = [0usize; 4];
        base2[1] = node.as_ptr() as usize;
        let base2_ptr = base2.as_ptr().cast::<u8>();

        // Test every 4-byte starting offset (incl. 44, 48, 52, 56, 60 where the 24B entry
        // straddles the 64B cache-line boundary between `+0x00` and `+0x14`).
        let mut tbl_buf = Box::new(AlignedLine([0u8; 256]));
        for start in (0usize..64).step_by(4) {
            for (flags, want, want_f) in [
                (0u8, [0u32; 6], true),
                (1 | 2, [11, 11, 0, 0, 22, 22], true),
                (1 | 2 | 4, [101, 101, 505, 0, 303, 404], true),
                (1 | 8, [0x3f80_0000, 0x3f80_0000, 505, 707, 303, 404], true),
                (1, [101, 202, 505, 707, 303, 404], true),
            ] {
                tbl_buf.0.fill(0);
                // Put active entry at index 2 (`start + 48`, straddling 64B line boundary).
                let e = start + 48;
                tbl_buf.0[e + 0x14] = flags;
                let mut out = [0xdead_beefu32; 6];
                let tbl_ptr = unsafe { tbl_buf.0.as_ptr().add(start) };
                unsafe {
                    lookup_entity_fade_params_write_from(
                        2,
                        3,
                        tbl_ptr,
                        &base2_ptr,
                        &mut out[0],
                        &mut out[1],
                        &mut out[2],
                        &mut out[3],
                        &mut out[4],
                        &mut out[5],
                    );
                }
                assert_eq!(&out[..5], &want[..5], "start={start} flags={flags:#x}");
                assert_eq!(out[5], if want_f { want[5] } else { 0xdead_beef });
                // Verify `count <= idx` leaves `out_f` untouched on split boundary.
                let mut oob = [0xdead_beefu32; 6];
                unsafe {
                    lookup_entity_fade_params_write_from(
                        2,
                        2,
                        tbl_ptr,
                        &base2_ptr,
                        &mut oob[0],
                        &mut oob[1],
                        &mut oob[2],
                        &mut oob[3],
                        &mut oob[4],
                        &mut oob[5],
                    );
                }
                assert_eq!(oob, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0xdead_beef]);
            }
        }
    }

    #[test]
    fn entity_fade_params_parity_flags_oob_null_meta_and_cache_invalidation() {
        /// Verbatim copy of the original pre-optimization scalar logic for
        /// bit-for-bit parity comparison.
        unsafe fn reference_orig(
            idx: u32,
            count: u32,
            tbl: *const u8,
            base2: *const u8,
        ) -> ([u32; 6], bool) {
            if count <= idx {
                return ([0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0], false);
            }
            unsafe {
                let entry = tbl.add((idx as usize) * 24);
                let flags = entry.add(0x14).read();
                if (flags & 1) == 0 {
                    return ([0; 6], true);
                }
                let r14 = (entry as *const u32).read() as usize;
                let edi = (entry.add(4) as *const u32).read() as usize;
                let sub_idx = (entry.add(0x0c) as *const u32).read() as usize;
                let node = (base2.add((r14 << 5) + 8) as *const *const u8)
                    .read()
                    .add(edi << 6);
                if (flags & 6) == 2 {
                    let arr = (node.add(8) as *const *const u8).read().add(sub_idx << 4);
                    let v4 = (arr.add(4) as *const u32).read();
                    let v8 = (arr.add(8) as *const u32).read();
                    return ([v4, v4, 0, 0, v8, v8], true);
                }
                let rec = (node.add(0x18) as *const *const u8).read().add(sub_idx << 5);
                let v4 = (rec.add(4) as *const u32).read();
                let v8 = (rec.add(8) as *const u32).read();
                let e = (rec.add(0x0c) as *const u32).read();
                let f = (rec.add(0x10) as *const u32).read();
                let c = (rec.add(0x14) as *const u32).read();
                let d_raw = (rec.add(0x1c) as *const u32).read();
                let flag2 = (flags & 2) != 0;
                let flag8 = (flags & 8) != 0;
                let a = if !flag2 && flag8 { 0x3f80_0000 } else { v4 };
                let b = if flag2 {
                    v4
                } else if flag8 {
                    0x3f80_0000
                } else {
                    v8
                };
                let d = if flag2 { 0 } else { d_raw };
                ([a, b, c, d, e, f], true)
            }
        }

        // Build 2 `base2` slots, 2 `node`s per slot, 2 `arr16` and 2 `rec32` records per node
        // (16-byte / 32-byte aligned buffers matching real guest stride layout).
        #[repr(align(32))]
        struct AlignedRecs([u32; 16]);
        #[repr(align(16))]
        struct AlignedArrs([u32; 8]);

        let arr_a = AlignedArrs([0xaaaa_0000, 0x3e80_0000, 0x3f00_0000, 0xaaaa_0003, 0xbbbb_0000, 0x3d80_0000, 0x3f40_0000, 0xbbbb_0003]);
        let rec_a = AlignedRecs([
            0x0000_cafe, 0x3e11_1111, 0x3e22_2222, 0x3e33_3333,
            0x3e44_4444, 0x3e55_5555, 0x0000_babe, 0x3e77_7777,
            0x1111_cafe, 0x3f11_1111, 0x3f22_2222, 0x3f33_3333,
            0x3f44_4444, 0x3f55_5555, 0x1111_babe, 0x3f77_7777,
        ]);
        let mut nodes = [0usize; 16]; // 2 nodes x 64B
        nodes[1] = arr_a.0.as_ptr() as usize; // node 0 +0x08
        nodes[3] = rec_a.0.as_ptr() as usize; // node 0 +0x18
        nodes[8 + 1] = arr_a.0.as_ptr() as usize; // node 1 +0x08
        nodes[8 + 3] = rec_a.0.as_ptr() as usize; // node 1 +0x18

        let mut base2_arr = [0usize; 8]; // 2 slots x 32B
        base2_arr[1] = nodes.as_ptr() as usize; // r14=0 +0x08
        base2_arr[4 + 1] = nodes.as_ptr() as usize; // r14=1 +0x08

        let mut tbl = vec![0u8; 24 * 3];
        #[repr(C)]
        struct FakeMeta {
            base2: *const u8,
            pad: u32,
            count: u32,
            tbl: *const u8,
        }
        let mut meta = FakeMeta {
            base2: base2_arr.as_ptr().cast(),
            pad: 0,
            count: 3,
            tbl: tbl.as_ptr(),
        };

        // Exhaustively test all 4-bit flag values 0..=15 (explicitly covering {1, 2, 6, 8})
        // plus non-zero `r14`, `edi`, `sub_idx`.
        for &(r14, edi, sub_idx) in &[(0u32, 0u32, 0u32), (1, 1, 1)] {
            for flags in 0u8..=15 {
                let e = 24usize;
                tbl[e..e + 4].copy_from_slice(&r14.to_le_bytes());
                tbl[e + 4..e + 8].copy_from_slice(&edi.to_le_bytes());
                tbl[e + 0x0c..e + 0x10].copy_from_slice(&sub_idx.to_le_bytes());
                tbl[e + 0x14] = flags;

                let (want_vals, want_f) = unsafe {
                    reference_orig(1, meta.count, meta.tbl, meta.base2)
                };
                let (core_vals, core_f) = unsafe {
                    lookup_entity_fade_params_core(1, meta.count, meta.tbl, meta.base2)
                };
                assert_eq!((core_vals, core_f), (want_vals, want_f));

                let mut out = [0xdead_beefu32; 6];
                unsafe {
                    lookup_entity_fade_params_write_at(
                        (&raw const meta).cast(),
                        1,
                        &mut out[0],
                        &mut out[1],
                        &mut out[2],
                        &mut out[3],
                        &mut out[4],
                        &mut out[5],
                    );
                }
                assert_eq!(&out[..5], &want_vals[..5], "flags={flags:#x} sub={sub_idx}");
                assert_eq!(out[5], if want_f { want_vals[5] } else { 0xdead_beef });
            }
        }

        // OOB cases: `count == 0`, `count == idx`, `count < idx` leave `out_f` untouched.
        for &(count, idx) in &[(0u32, 0u32), (3, 3), (3, 99)] {
            meta.count = count;
            let mut out = [0xcafe_babeu32; 6];
            unsafe {
                lookup_entity_fade_params_write_at(
                    (&raw const meta).cast(),
                    idx,
                    &mut out[0],
                    &mut out[1],
                    &mut out[2],
                    &mut out[3],
                    &mut out[4],
                    &mut out[5],
                );
            }
            assert_eq!(out, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0xcafe_babe]);
        }

        // Null meta pointer and uninitialized global `ZERO_ENTITY_FADE_META` sentinel.
        let mut null_out = [0x1122_3344u32; 6];
        unsafe {
            lookup_entity_fade_params_write_at(
                std::ptr::null(),
                0,
                &mut null_out[0],
                &mut null_out[1],
                &mut null_out[2],
                &mut null_out[3],
                &mut null_out[4],
                &mut null_out[5],
            );
        }
        assert_eq!(null_out, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0x1122_3344]);

        let mut uninit_out = [0x5566_7788u32; 6];
        #[allow(unused_unsafe)]
        unsafe {
            recomp_lookup_entity_fade_params(
                0,
                &mut uninit_out[0],
                &mut uninit_out[1],
                &mut uninit_out[2],
                &mut uninit_out[3],
                &mut uninit_out[4],
                &mut uninit_out[5],
            );
        }
        assert_eq!(uninit_out, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0x5566_7788]);

        // Uninitialized `IMAGE_BASE == 0` guard on `miss_and_fill` & `cached`.
        let mut uninit_miss = [0x7788_99aau32; 6];
        unsafe {
            lookup_entity_fade_params_miss_and_fill(
                0,
                &mut uninit_miss[0],
                &mut uninit_miss[1],
                &mut uninit_miss[2],
                &mut uninit_miss[3],
                &mut uninit_miss[4],
                &mut uninit_miss[5],
            );
        }
        assert_eq!(uninit_miss, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0x7788_99aa]);

        // `EntityFadeCache` bitset coverage across all four 64-bit words, collision
        // overwrite, `write_f == false` preservation, and stamp-bump invalidation.
        let mut cache = EntityFadeCache::EMPTY;
        for &slot in &[0usize, 63, 64, 127, 128, 191, 192, 255] {
            let idx = (slot as u32) + 1000;
            let vals = [slot as u32, 1, 2, 3, 4, 5];
            let write_f = (slot & 1) == 0;
            cache.insert(slot, idx, 7, vals, write_f);
            assert_eq!(cache.get(slot, idx, 7), Some((vals, write_f)));
            assert_eq!(cache.get(slot, idx + 1, 7), None);
        }
        // Colliding index overwrites existing slot under the same stamp.
        cache.insert(64, 9999, 7, [9; 6], false);
        assert_eq!(cache.get(64, 1064, 7), None);
        assert_eq!(cache.get(64, 9999, 7), Some(([9; 6], false)));
        // Bumping stamp clears all four valid bitset words in one shot.
        assert_eq!(cache.get(0, 1000, 8), None);
        assert_eq!(cache.valid, [0; ENTITY_FADE_CACHE_LEN / 64]);
        assert_eq!(cache.get(255, 1255, 8), None);
        assert_eq!(cache.get(64, 9999, 8), None);
        // Re-insert under stamp 8 works cleanly.
        cache.insert(255, 1255, 8, [42; 6], true);
        assert_eq!(cache.get(255, 1255, 8), Some(([42; 6], true)));

        // Exercise the exact `naked_asm!` / production `lookup_entity_fade_params_write`
        // entry across all 16 flag values, non-zero indices, dirty upper 32 bits of
        // `rcx` (Win64 ABI), and OOB counts. Restores `ZERO_ENTITY_FADE_META` on drop.
        {
            struct MetaGuard(*mut u8);
            impl Drop for MetaGuard {
                fn drop(&mut self) {
                    ENTITY_FADE_GLOBALS
                        .meta
                        .store(self.0, std::sync::atomic::Ordering::Release);
                }
            }
            let prev = ENTITY_FADE_GLOBALS
                .meta
                .swap((&raw mut meta).cast(), std::sync::atomic::Ordering::AcqRel);
            let _guard = MetaGuard(prev);
            #[cfg(all(windows, target_arch = "x86_64", target_feature = "avx"))]
            let call_write = |idx: u32,
                              out: &mut [u32; 6]| unsafe {
                type DirtyIdxFn = unsafe extern "win64" fn(
                    u64,
                    *mut u32,
                    *mut u32,
                    *mut u32,
                    *mut u32,
                    *mut u32,
                    *mut u32,
                );
                let f: DirtyIdxFn = std::mem::transmute(
                    lookup_entity_fade_params_write
                        as unsafe extern "win64" fn(
                            u32,
                            *mut u32,
                            *mut u32,
                            *mut u32,
                            *mut u32,
                            *mut u32,
                            *mut u32,
                        ),
                );
                f(
                    0xdead_beef_0000_0000u64 | u64::from(idx),
                    &mut out[0],
                    &mut out[1],
                    &mut out[2],
                    &mut out[3],
                    &mut out[4],
                    &mut out[5],
                );
            };
            #[cfg(not(all(windows, target_arch = "x86_64", target_feature = "avx")))]
            let call_write = |idx: u32,
                              out: &mut [u32; 6]| unsafe {
                lookup_entity_fade_params_write(
                    idx,
                    &mut out[0],
                    &mut out[1],
                    &mut out[2],
                    &mut out[3],
                    &mut out[4],
                    &mut out[5],
                );
            };
            for &(r14, edi, sub_idx) in &[(0u32, 0u32, 0u32), (1, 1, 1)] {
                for flags in 0u8..=15 {
                    let e = 24usize;
                    tbl[e..e + 4].copy_from_slice(&r14.to_le_bytes());
                    tbl[e + 4..e + 8].copy_from_slice(&edi.to_le_bytes());
                    tbl[e + 0x0c..e + 0x10].copy_from_slice(&sub_idx.to_le_bytes());
                    tbl[e + 0x14] = flags;
                    unsafe { (&raw mut meta.count).write(3) };
                    let (want_vals, want_f) = unsafe {
                        reference_orig(1, 3, tbl.as_ptr(), base2_arr.as_ptr().cast())
                    };
                    let mut out = [0xa5a5_5a5au32; 6];
                    call_write(1, &mut out);
                    assert_eq!(&out[..5], &want_vals[..5], "asm flags={flags:#x} sub={sub_idx}");
                    assert_eq!(out[5], if want_f { want_vals[5] } else { 0xa5a5_5a5a });
                }
            }
            for &(count, idx) in &[(0u32, 0u32), (3, 3), (3, 99)] {
                unsafe { (&raw mut meta.count).write(count) };
                let mut out = [0x1234_5678u32; 6];
                call_write(idx, &mut out);
                assert_eq!(out, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0x1234_5678]);
            }
        }

        // Direct `write_entity_fade_outputs` parity for `write_f == false` vs `true`.
        let mut wf_out = [0x9999_9999u32; 6];
        unsafe {
            write_entity_fade_outputs(
                [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 777],
                false,
                &mut wf_out[0],
                &mut wf_out[1],
                &mut wf_out[2],
                &mut wf_out[3],
                &mut wf_out[4],
                &mut wf_out[5],
            );
        }
        assert_eq!(wf_out, [0x3f80_0000, 0x3f80_0000, 0, 0, 0, 0x9999_9999]);
    }

    #[test]
    fn rt_swisstable_find_or_insert_matches_layout_and_tls_cache() {
        #[repr(align(16))]
        struct GroupBuf([u8; RT_SWISS_GROUP_BYTES * 4]);
        let mut storage = Box::new(GroupBuf([0x80u8; RT_SWISS_GROUP_BYTES * 4]));
        // Fill entries with non-zero bytes so we verify exact zeroing + flag preservation.
        for g in 0..4 {
            let base = g * RT_SWISS_GROUP_BYTES;
            for b in &mut storage.0[base + 0x10..base + RT_SWISS_GROUP_BYTES] {
                *b = 0x55;
            }
        }

        #[repr(C)]
        struct Table {
            group_count: u32,
            len: u32,
            groups: *mut u8,
        }
        let mut tbl = Table {
            group_count: 4,
            len: 0,
            groups: storage.0.as_mut_ptr(),
        };
        unsafe extern "win64" fn dummy_rehash(_: *mut u8, _: u32) {
            panic!("unexpected rehash");
        }
        let mut out = [0u8; 24];
        let key1 = 0x1234_5678_9abc_def0u64;
        let key2 = 0xfedc_ba98_7654_3210u64;
        unsafe {
            // Insert key1
            let ret = rt_swisstable_find_or_insert_impl(
                (&raw mut tbl).cast(),
                out.as_mut_ptr(),
                &key1,
                dummy_rehash,
            );
            assert_eq!(ret, tbl.groups);
            assert_eq!(out[16], 1); // inserted
            assert_eq!(tbl.len, 1);
            let slot1 = (out.as_ptr().add(12) as *const u32).read();
            let g1 = (slot1 >> 4) as usize;
            let l1 = (slot1 & 0xf) as usize;
            let entry1 = tbl.groups.add(g1 * RT_SWISS_GROUP_BYTES + 0x10 + l1 * RT_SWISS_ENTRY_BYTES);
            assert_eq!((entry1 as *const u64).read(), key1);
            // 0x55555555 & 0x180 == 0x100 -> | 0xffff0000 == 0xffff0100
            assert_eq!((entry1.add(8) as *const u32).read(), 0xffff_0100);
            assert_eq!((entry1.add(0x40) as *const u64).read(), 0xffff_0000_0000_0000);
            assert_eq!((entry1.add(0x10) as *const u64).read(), 0);
            assert_eq!((entry1.add(0x48) as *const u64).read(), 0);

            // Second lookup hits TLS cache -> inserted == 0, same slot
            let _ = rt_swisstable_find_or_insert_impl(
                (&raw mut tbl).cast(),
                out.as_mut_ptr(),
                &key1,
                dummy_rehash,
            );
            assert_eq!(out[16], 0);
            assert_eq!((out.as_ptr().add(12) as *const u32).read(), slot1);

            // Insert key2, then verify lookup still finds both
            let _ = rt_swisstable_find_or_insert_impl(
                (&raw mut tbl).cast(),
                out.as_mut_ptr(),
                &key2,
                dummy_rehash,
            );
            assert_eq!(out[16], 1);
            assert_eq!(tbl.len, 2);

            // Simulate deletion of key1 (tag = 0x80) -> TLS cache MUST NOT return stale hit!
            tbl.groups.add(g1 * RT_SWISS_GROUP_BYTES + l1).write(0x80);
            let _ = rt_swisstable_find_or_insert_impl(
                (&raw mut tbl).cast(),
                out.as_mut_ptr(),
                &key1,
                dummy_rehash,
            );
            assert_eq!(out[16], 1); // re-inserted safely!
        }

        // Verify 1024-entry RT SwissTable TLS cache spans all 10 bits cleanly.
        assert_eq!(RT_SWISS_CACHE_LEN, 1024);
        let mut seen_high = false;
        for k in 0..2048u64 {
            let idx = rt_swiss_cache_idx(0x1000_0000, k.wrapping_mul(0x1234_5678_9ABC_DEF1));
            assert!(idx < RT_SWISS_CACHE_LEN);
            if idx >= 512 {
                seen_high = true;
            }
        }
        assert!(seen_high, "10-bit cache index must address upper half of 1024-slot table");
    }
}
