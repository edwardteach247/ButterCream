// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `46-ravana` (`523f11e7`, Sandakelum Senevirathna, GPL-3.0-or-later).
//! Native Rust surgical recompilations of three hot retail 1.0.2.1 title jobs
//! (`game_scarlett_master.exe`; sphere choice `+0x54c03e0` is already replaced by
//! `spatial::vic_SpatialRadiusCullAvx2` in [`super::spatial`]):
//!
//! - `find` (`+0x0047dc0`, 283 call sites): open-addressed key lookup / run index.
//! - `empty` (`+0x55ae100`): AVX2 16-buckets-at-once bucket table empty onto free list.
//! - `release` (`+0x4e53ad0`): runtime-dispatched AVX-512 (64 B/step + 32 B tail) or
//!   AVX2 (32 B/step) 7-plane job-graph dependant release with zero-borrow skip,
//!   early borrow-clear stop, and dirty plane-7 store skip.
//!
//! Every entry checks exact retail 1.0.2.1 prologue bytes before patching; SIMD
//! replacements are additionally gated on runtime CPUID detection.

use larp_titledb::rvadb::recomp::title_jobs as rvadb;

use super::{FunctionTarget, RecompStatus};

pub const FIND_KEY_INDEX_RVA: usize = rvadb::FIND_KEY_INDEX_RVA;
pub const EMPTY_BUCKET_TABLE_RVA: usize = rvadb::EMPTY_BUCKET_TABLE_RVA;
pub const RELEASE_DEPENDANTS_RVA: usize = rvadb::RELEASE_DEPENDANTS_RVA;

pub(crate) const EMPTY_BUCKET_TABLE_PROLOGUE: &[u8] =
    &[0x56, 0x48, 0x8b, 0x81, 0x10, 0x00, 0x0f, 0x00];
pub(crate) const RELEASE_DEPENDANTS_PROLOGUE: &[u8] = &[
    0x48, 0x0f, 0xbf, 0xc2, 0x48, 0xc7, 0xc2, 0xe0, 0xfd, 0xff, 0xff,
];

#[cfg(test)]
#[inline(always)]
unsafe fn read_u16(at: usize) -> u16 {
    // SAFETY: caller guarantees `at` is readable for 2 bytes.
    unsafe { std::ptr::with_exposed_provenance::<u16>(at).read_unaligned() }
}

#[inline(always)]
unsafe fn read_u32(at: usize) -> u32 {
    // SAFETY: caller guarantees `at` is readable for 4 bytes.
    unsafe { std::ptr::with_exposed_provenance::<u32>(at).read_unaligned() }
}

#[inline(always)]
unsafe fn read_usize(at: usize) -> usize {
    // SAFETY: caller guarantees `at` is readable for `size_of::<usize>()` bytes.
    unsafe { std::ptr::with_exposed_provenance::<usize>(at).read_unaligned() }
}

#[inline(always)]
unsafe fn write_u8(at: usize, value: u8) {
    // SAFETY: caller guarantees `at` is writable for 1 byte.
    unsafe { std::ptr::with_exposed_provenance_mut::<u8>(at).write(value) };
}

#[inline(always)]
unsafe fn write_u32(at: usize, value: u32) {
    // SAFETY: caller guarantees `at` is writable for 4 bytes.
    unsafe { std::ptr::with_exposed_provenance_mut::<u32>(at).write_unaligned(value) };
}

#[inline(always)]
unsafe fn write_usize(at: usize, value: usize) {
    // SAFETY: caller guarantees `at` is writable for `size_of::<usize>()` bytes.
    unsafe { std::ptr::with_exposed_provenance_mut::<usize>(at).write_unaligned(value) };
}

// -----------------------------------------------------------------------------
// 1. Key index lookup (`+0x0047dc0`, 283 call sites)
// -----------------------------------------------------------------------------

#[cfg(test)]
const IDX_CAPACITY_AT: usize = 0x18;
#[cfg(test)]
const IDX_ENTRIES_AT: usize = 0x1c;
#[cfg(test)]
const IDX_PAIRS_AT: usize = 0x20;
#[cfg(test)]
const IDX_ITEM_AT: usize = 0x28;
#[cfg(test)]
const IDX_RUN_AT: usize = 0x6c;
#[cfg(test)]
const IDX_ITEM_KEY_AT: usize = 0x1c;
#[cfg(test)]
const IDX_PAIR_BYTES: usize = 8;
#[cfg(test)]
const IDX_PLACE_AT: usize = 4;
#[cfg(test)]
const IDX_EMPTY: u32 = u32::MAX;

/// Replacement for `find(index, key, found) -> bool` (`+0x0047dc0`): returns 1
/// in `eax` and writes the slot to `found`, else 0 with `found` untouched.
///
/// # Safety
/// Matches the title's ABI contract: `index` is a valid index whose hash table
/// (when `entries != 0`) contains at least one `u32::MAX` sentinel slot, and
/// `found` points to 4 writable bytes.
#[cfg(test)]
pub(crate) unsafe extern "system" fn find_key_index(index: usize, key: u32, found: usize) -> u32 {
    let place = if unsafe { read_u32(index + IDX_ENTRIES_AT) } == 0 {
        let run = u32::from(unsafe { read_u16(index + IDX_RUN_AT) });
        if key < run {
            Some(key)
        } else if run == 1 {
            let item = unsafe { read_usize(index + IDX_ITEM_AT) };
            (unsafe { read_u32(item + IDX_ITEM_KEY_AT) } == key).then_some(0)
        } else {
            None
        }
    } else {
        let capacity = unsafe { read_u32(index + IDX_CAPACITY_AT) };
        if key == IDX_EMPTY || capacity == 0 || !capacity.is_power_of_two() {
            None
        } else {
            let mask = capacity - 1;
            let pairs = unsafe { read_usize(index + IDX_PAIRS_AT) };
            let mut at = key & mask;
            let mut hit = None;
            for _ in 0..capacity {
                let pair = pairs + (at as usize) * IDX_PAIR_BYTES;
                let held = unsafe { read_u32(pair) };
                if held == key {
                    hit = Some(unsafe { read_u32(pair + IDX_PLACE_AT) });
                    break;
                }
                if held == IDX_EMPTY {
                    break;
                }
                at = (at + 1) & mask;
            }
            hit
        }
    };
    let Some(place) = place else {
        return 0;
    };
    unsafe { write_u32(found, place) };
    1
}

// -----------------------------------------------------------------------------
// 2. Bucket table empty onto free list (`+0x55ae100`, AVX2 16 buckets/step)
// -----------------------------------------------------------------------------

const BKT_TABLE_AT: usize = 0xf_0010;
const BKT_MARK_AT: usize = 0xf_001c;
const BKT_MARK: u32 = 0x3000;
const BKT_BUCKETS_AT: usize = 0;
const BKT_COUNT_AT: usize = 8;
const BKT_NODES_AT: usize = 0x10;
const BKT_FREE_AT: usize = 0x28;
const BKT_FREE_LINK_AT: usize = 0;
const BKT_CHAIN_LINK_AT: usize = 0x20;
const BKT_BYTES: usize = 8;
const BKT_GROUP: usize = 16;

#[derive(Clone, Copy)]
struct FreeList {
    head: usize,
    left: u32,
}

impl FreeList {
    #[inline(always)]
    unsafe fn take(&mut self, bucket: usize) {
        let mut node = unsafe { read_usize(bucket) };
        while node != 0 {
            let next = unsafe { read_usize(node + BKT_CHAIN_LINK_AT) };
            unsafe { write_usize(node + BKT_FREE_LINK_AT, self.head) };
            self.head = node;
            self.left = self.left.wrapping_sub(1);
            node = next;
        }
        unsafe { write_usize(bucket, 0) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn held_mask_16(at: usize) -> u32 {
    use std::arch::x86_64::{
        _mm256_castsi256_pd, _mm256_cmpeq_epi64, _mm256_loadu_si256, _mm256_movemask_pd,
        _mm256_setzero_si256,
    };
    let zero = _mm256_setzero_si256();
    let mut mask = 0u32;
    for q in 0..(BKT_GROUP / 4) {
        // SAFETY: caller guarantees 128 readable bytes starting at `at`.
        let v = unsafe {
            _mm256_loadu_si256(std::ptr::with_exposed_provenance(at + q * 4 * BKT_BYTES))
        };
        let eq = _mm256_cmpeq_epi64(v, zero);
        let nulls = _mm256_movemask_pd(_mm256_castsi256_pd(eq)).cast_unsigned();
        mask |= (!nulls & 0xF) << (q * 4);
    }
    mask
}

/// Replacement for `empty(owner) -> table` (`+0x55ae100`), scanning 16 buckets
/// per step with AVX2 and only writing non-null buckets back to zero.
///
/// # Safety
/// Requires AVX2 support and exclusive access to `owner`'s bucket table and nodes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe extern "system" fn empty_bucket_table_avx2(owner: usize) -> usize {
    let table = unsafe { read_usize(owner + BKT_TABLE_AT) };
    let count = unsafe { read_u32(table + BKT_COUNT_AT) } as usize;
    let left = unsafe { read_u32(table + BKT_NODES_AT) };
    if left != 0 && count != 0 {
        let first = unsafe { read_usize(table + BKT_BUCKETS_AT) };
        let head = unsafe { read_usize(table + BKT_FREE_AT) };
        let mut free = FreeList { head, left };
        let mut at = 0usize;
        while free.left != 0 && count - at >= BKT_GROUP {
            let mut held = unsafe { held_mask_16(first + at * BKT_BYTES) };
            while held != 0 && free.left != 0 {
                let bucket = at + held.trailing_zeros() as usize;
                held &= held - 1;
                unsafe { free.take(first + bucket * BKT_BYTES) };
            }
            at += BKT_GROUP;
        }
        while free.left != 0 && at < count {
            let bucket = first + at * BKT_BYTES;
            if unsafe { read_usize(bucket) } != 0 {
                unsafe { free.take(bucket) };
            }
            at += 1;
        }
        unsafe { write_usize(table + BKT_FREE_AT, free.head) };
    }
    unsafe { write_u32(table + BKT_NODES_AT, 0) };
    unsafe { write_u32(owner + BKT_MARK_AT, BKT_MARK) };
    table
}

// -----------------------------------------------------------------------------
// 3. Job-graph dependants' release (`+0x4e53ad0`, AVX-512 64 B/step or AVX2 32 B/step)
// -----------------------------------------------------------------------------
// Zero-borrow skip, early borrow-clear stop, dirty plane-7 skip, and AVX-512
// 64 B/step + 32 B tail adapted from `L8-pengvin-rdna1 @ 15ce40ed8` (`GPL-3.0-or-later`).

const JG_ROWS_AT: usize = 0x1aa0;
const JG_PLANES_AT: usize = 0x310;
const JG_PLANE_BYTES: usize = 0x220;
const JG_MAX_JOBS: usize = JG_PLANE_BYTES * 8; // 0x220 * 8 = 4352 bit-sliced jobs
const JG_COUNT_PLANES: usize = 7;
const JG_RELEASED_AT: usize = 0x1850;
const JG_WIDE: usize = 32;
const JG_HALF: usize = 16;
const JG_AVX512_WIDE: usize = 64;
const JG_AVX512_BODY: usize = 512; // JG_PLANE_BYTES (0x220 = 544) = 8 * 64 + 32

/// Validates the 16-bit signed job index carried in `edx` (`0..JG_MAX_JOBS`).
/// Rejects `-1` (`0xFFFF`) sentinel / out-of-range job indices (`BNT-125`) that
/// would otherwise wrap `i16 -> i32 -> u32 * 0x220` to `+2.3 TiB` past `rows`.
#[inline(always)]
fn job_index(job: u32) -> Option<usize> {
    let [lo, hi, ..] = job.to_le_bytes();
    let idx = i32::from(i16::from_le_bytes([lo, hi]));
    if idx < 0 || (idx as usize) >= JG_MAX_JOBS {
        return None;
    }
    Some(idx as usize)
}

#[cold]
fn log_invalid_job_index_once(graph: usize, job: u32, rows: usize) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            graph = format_args!("{graph:#x}"),
            job = format_args!("{job:#x}"),
            rows = format_args!("{rows:#x}"),
            max_jobs = JG_MAX_JOBS,
            "surgical recomp [title_jobs]: out-of-range job index in release_dependants; skipping (BNT-125)"
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lower_chunk<const HALVED: bool>(row: usize, planes: usize) {
    use std::arch::x86_64::{
        __m256i, _mm_loadu_si128, _mm_storeu_si128, _mm256_andnot_si256,
        _mm256_castsi256_si128, _mm256_loadu_si256, _mm256_or_si256, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm256_testz_si256, _mm256_xor_si256, _mm256_zextsi128_si256,
    };
    let load = |addr: usize| -> __m256i {
        if HALVED {
            // SAFETY: caller guarantees 16 readable bytes at `addr`.
            _mm256_zextsi128_si256(unsafe {
                _mm_loadu_si128(std::ptr::with_exposed_provenance(addr))
            })
        } else {
            // SAFETY: caller guarantees 32 readable bytes at `addr`.
            unsafe { _mm256_loadu_si256(std::ptr::with_exposed_provenance(addr)) }
        }
    };
    let store = |addr: usize, v: __m256i| {
        if HALVED {
            // SAFETY: caller guarantees 16 writable bytes at `addr`.
            unsafe {
                _mm_storeu_si128(
                    std::ptr::with_exposed_provenance_mut(addr),
                    _mm256_castsi256_si128(v),
                );
            }
        } else {
            // SAFETY: caller guarantees 32 writable bytes at `addr`.
            unsafe { _mm256_storeu_si256(std::ptr::with_exposed_provenance_mut(addr), v) };
        }
    };

    let mut borrow = load(row);
    let mut waiting = _mm256_setzero_si256();
    if _mm256_testz_si256(borrow, borrow) != 0 {
        // Zero-borrow fast path: skip all 7 RMW stores; still OR planes 0..7 so
        // plane 7 is checked without dirtying its cache line when already consistent.
        for bit in 0..JG_COUNT_PLANES {
            waiting = _mm256_or_si256(waiting, load(planes + bit * JG_PLANE_BYTES));
        }
    } else {
        for bit in 0..JG_COUNT_PLANES {
            let addr = planes + bit * JG_PLANE_BYTES;
            let bits = load(addr);
            if _mm256_testz_si256(borrow, borrow) == 0 {
                let next = _mm256_xor_si256(bits, borrow);
                borrow = _mm256_andnot_si256(bits, borrow);
                waiting = _mm256_or_si256(waiting, next);
                store(addr, next);
            } else {
                waiting = _mm256_or_si256(waiting, bits);
            }
        }
    }
    let p7 = planes + JG_COUNT_PLANES * JG_PLANE_BYTES;
    let old_p7 = load(p7);
    let diff = _mm256_xor_si256(waiting, old_p7);
    if _mm256_testz_si256(diff, diff) == 0 {
        store(p7, waiting);
    }
}

/// Replacement for `release(graph, job)` (`+0x4e53ad0`), decrementing all 7
/// bit-sliced count planes modulo 128 in 256-job AVX2 chunks (with 16-byte
/// peeled ends when `planes` is 16-byte offset from 32-byte alignment).
///
/// # Safety
/// Requires AVX2 support and exclusive access to `graph`'s planes for the call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe extern "system" fn release_dependants_avx2(graph: usize, job: u32) {
    if graph == 0 {
        return;
    }
    let rows = unsafe { read_usize(graph + JG_ROWS_AT) };
    let Some(idx) = job_index(job) else {
        log_invalid_job_index_once(graph, job, rows);
        return;
    };
    if rows == 0 {
        return;
    }
    let row = rows.wrapping_add(idx * JG_PLANE_BYTES);
    let planes = graph + JG_PLANES_AT;
    let head = planes & JG_HALF;
    if head != 0 {
        unsafe { lower_chunk::<true>(row, planes) };
    }
    for at in (head..(JG_PLANE_BYTES - head)).step_by(JG_WIDE) {
        unsafe { lower_chunk::<false>(row.wrapping_add(at), planes + at) };
    }
    if head != 0 {
        let at = JG_PLANE_BYTES - JG_HALF;
        unsafe { lower_chunk::<true>(row.wrapping_add(at), planes + at) };
    }
    unsafe { write_u8(graph + JG_RELEASED_AT, 1) };
}

/// Replacement for `release(graph, job)` (`+0x4e53ad0`), decrementing all 7
/// bit-sliced count planes modulo 128 in 512-job (64 B) AVX-512F chunks plus a
/// 32-byte AVX2 tail, with zero-borrow skip, early borrow-clear stop, and dirty
/// plane-7 store skip.
///
/// # Safety
/// Requires AVX-512F + AVX2 support and exclusive access to `graph`'s planes for the call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
pub(crate) unsafe extern "system" fn release_dependants_avx512(graph: usize, job: u32) {
    use std::arch::x86_64::{
        _mm512_andnot_si512, _mm512_cmpneq_epi64_mask, _mm512_loadu_si512, _mm512_or_si512,
        _mm512_setzero_si512, _mm512_storeu_si512, _mm512_test_epi64_mask, _mm512_xor_si512,
    };
    if graph == 0 {
        return;
    }
    let rows = unsafe { read_usize(graph + JG_ROWS_AT) };
    let Some(idx) = job_index(job) else {
        log_invalid_job_index_once(graph, job, rows);
        return;
    };
    if rows == 0 {
        return;
    }
    let row = rows.wrapping_add(idx * JG_PLANE_BYTES);
    let planes = graph + JG_PLANES_AT;

    // `JG_PLANE_BYTES` = 0x220 = 544 = 8 * 64 + 32.
    for at in (0..JG_AVX512_BODY).step_by(JG_AVX512_WIDE) {
        let mut borrow =
            unsafe { _mm512_loadu_si512(std::ptr::with_exposed_provenance(row.wrapping_add(at))) };
        let mut waiting = _mm512_setzero_si512();
        if _mm512_test_epi64_mask(borrow, borrow) == 0 {
            for bit in 0..JG_COUNT_PLANES {
                let addr = planes + bit * JG_PLANE_BYTES + at;
                let old = unsafe { _mm512_loadu_si512(std::ptr::with_exposed_provenance(addr)) };
                waiting = _mm512_or_si512(waiting, old);
            }
        } else {
            for bit in 0..JG_COUNT_PLANES {
                let addr = planes + bit * JG_PLANE_BYTES + at;
                let old = unsafe { _mm512_loadu_si512(std::ptr::with_exposed_provenance(addr)) };
                if _mm512_test_epi64_mask(borrow, borrow) != 0 {
                    let next = _mm512_xor_si512(old, borrow);
                    borrow = _mm512_andnot_si512(old, borrow);
                    waiting = _mm512_or_si512(waiting, next);
                    unsafe {
                        _mm512_storeu_si512(std::ptr::with_exposed_provenance_mut(addr), next);
                    }
                } else {
                    waiting = _mm512_or_si512(waiting, old);
                }
            }
        }
        let p7 = planes + JG_COUNT_PLANES * JG_PLANE_BYTES + at;
        let old_p7 = unsafe { _mm512_loadu_si512(std::ptr::with_exposed_provenance(p7)) };
        if _mm512_cmpneq_epi64_mask(waiting, old_p7) != 0 {
            unsafe {
                _mm512_storeu_si512(std::ptr::with_exposed_provenance_mut(p7), waiting);
            }
        }
    }

    // Remaining 32-byte tail at offset 512.
    unsafe { lower_chunk::<false>(row.wrapping_add(JG_AVX512_BODY), planes + JG_AVX512_BODY) };
    unsafe { write_u8(graph + JG_RELEASED_AT, 1) };
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    // Note: `FIND_KEY_INDEX_RVA` (`+0x0047dc0`) is already surgically recompiled
    // by `lookup::vic_OpenHashLookupU32` when `LARP_RECOMP_LOOKUP` is on; keep
    // `find_key_index` tested in Rust while avoiding a duplicate prologue mismatch WARN.
    let mut targets = Vec::with_capacity(2);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        targets.push(FunctionTarget {
            name: "TITLE_EmptyBucketTableAvx2",
            offset: EMPTY_BUCKET_TABLE_RVA,
            prologue: EMPTY_BUCKET_TABLE_PROLOGUE,
            replacement: empty_bucket_table_avx2 as *const () as usize,
        });
        if is_x86_feature_detected!("avx512f") {
            targets.push(FunctionTarget {
                name: "TITLE_ReleaseDependantsAvx512",
                offset: RELEASE_DEPENDANTS_RVA,
                prologue: RELEASE_DEPENDANTS_PROLOGUE,
                replacement: release_dependants_avx512 as *const () as usize,
            });
        } else {
            targets.push(FunctionTarget {
                name: "TITLE_ReleaseDependantsAvx2",
                offset: RELEASE_DEPENDANTS_RVA,
                prologue: RELEASE_DEPENDANTS_PROLOGUE,
                replacement: release_dependants_avx2 as *const () as usize,
            });
        }
    } else {
        tracing::info!("surgical recomp [title_jobs]: AVX2 absent; keeping stock empty/release");
    }

    let mut replaced = 0usize;
    for t in &targets {
        match unsafe { super::install_detour(base, size, pool, t) } {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [title_jobs]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [title_jobs]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [title_jobs]: detour install failed"
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn find_key_index_matches_run_and_open_addressing_models() {
        let mut idx = vec![0u8; 0x80];
        let mut item = vec![0u8; 0x24];
        let mut out = 0xdead_beefu32;

        // Run of 5 entries (entries == 0).
        unsafe {
            write_u32(idx.as_mut_ptr() as usize + IDX_ENTRIES_AT, 0);
            *(idx.as_mut_ptr().add(IDX_RUN_AT) as *mut u16) = 5;
            assert_eq!(find_key_index(idx.as_ptr() as usize, 3, &raw mut out as usize), 1);
            assert_eq!(out, 3);
            out = 0xdead_beef;
            assert_eq!(find_key_index(idx.as_ptr() as usize, 5, &raw mut out as usize), 0);
            assert_eq!(out, 0xdead_beef);

            // Run of 1 falls back to item key at +0x1C -> place 0.
            *(idx.as_mut_ptr().add(IDX_RUN_AT) as *mut u16) = 1;
            write_usize(idx.as_mut_ptr() as usize + IDX_ITEM_AT, item.as_ptr() as usize);
            write_u32(item.as_mut_ptr() as usize + IDX_ITEM_KEY_AT, 0x1234_5678);
            assert_eq!(find_key_index(idx.as_ptr() as usize, 0x1234_5678, &raw mut out as usize), 1);
            assert_eq!(out, 0);
            assert_eq!(find_key_index(idx.as_ptr() as usize, 99, &raw mut out as usize), 0);

            // Open-addressed table with wraparound and sentinel.
            let cap = 16usize;
            let mut pairs = vec![u32::MAX; cap * 2];
            pairs[15 * 2] = 15;
            pairs[15 * 2 + 1] = 101;
            pairs[0] = 31; // collides at slot 15, wraps to slot 0
            pairs[1] = 202;
            write_u32(idx.as_mut_ptr() as usize + IDX_ENTRIES_AT, 2);
            write_u32(idx.as_mut_ptr() as usize + IDX_CAPACITY_AT, cap as u32);
            write_usize(idx.as_mut_ptr() as usize + IDX_PAIRS_AT, pairs.as_ptr() as usize);

            assert_eq!(find_key_index(idx.as_ptr() as usize, 31, &raw mut out as usize), 1);
            assert_eq!(out, 202);
            assert_eq!(find_key_index(idx.as_ptr() as usize, u32::MAX, &raw mut out as usize), 0);
            assert_eq!(find_key_index(idx.as_ptr() as usize, 47, &raw mut out as usize), 0);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn empty_bucket_table_avx2_matches_scalar_reference() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        #[repr(align(32))]
        struct Owner(Vec<u8>);
        let mut seed = 0x51a0_c0de_1234_5678u64;
        for &count in &[0usize, 1, 15, 16, 17, 63, 64, 65, 257] {
            for case in 0..8 {
                let nodes_cap = (count + 8).max(16);
                let mut nodes_a = vec![0u64; nodes_cap * 6]; // 48B per node
                let mut nodes_b = vec![0u64; nodes_cap * 6];
                let mut buckets_a = vec![0usize; count];
                let mut buckets_b = vec![0usize; count];
                let mut next_node = 0usize;
                let mut total_nodes = 0u32;
                for b in 0..count {
                    if (next_u64(&mut seed) % 3) == 0 && next_node < nodes_cap {
                        let chain_len = ((next_u64(&mut seed) % 3) + 1) as usize;
                        let mut head_a = 0usize;
                        let mut head_b = 0usize;
                        for _ in 0..chain_len {
                            if next_node >= nodes_cap {
                                break;
                            }
                            let idx = next_node;
                            next_node += 1;
                            let ptr_a = unsafe { nodes_a.as_mut_ptr().add(idx * 6) } as usize;
                            let ptr_b = unsafe { nodes_b.as_mut_ptr().add(idx * 6) } as usize;
                            unsafe {
                                write_usize(ptr_a + BKT_CHAIN_LINK_AT, head_a);
                                write_usize(ptr_b + BKT_CHAIN_LINK_AT, head_b);
                            }
                            head_a = ptr_a;
                            head_b = ptr_b;
                            total_nodes += 1;
                        }
                        buckets_a[b] = head_a;
                        buckets_b[b] = head_b;
                    }
                }
                let initial_left = if case == 0 {
                    total_nodes.saturating_sub(1) // tests wrapping/early stop
                } else {
                    total_nodes
                };

                let mut table_a = vec![0u8; 0x40];
                let mut table_b = vec![0u8; 0x40];
                let mut owner_a = Owner(vec![0u8; BKT_TABLE_AT + 0x40]);
                let mut owner_b = Owner(vec![0u8; BKT_TABLE_AT + 0x40]);
                unsafe {
                    write_usize(table_a.as_mut_ptr() as usize + BKT_BUCKETS_AT, buckets_a.as_ptr() as usize);
                    write_u32(table_a.as_mut_ptr() as usize + BKT_COUNT_AT, count as u32);
                    write_u32(table_a.as_mut_ptr() as usize + BKT_NODES_AT, initial_left);
                    write_usize(table_a.as_mut_ptr() as usize + BKT_FREE_AT, 0);

                    write_usize(table_b.as_mut_ptr() as usize + BKT_BUCKETS_AT, buckets_b.as_ptr() as usize);
                    write_u32(table_b.as_mut_ptr() as usize + BKT_COUNT_AT, count as u32);
                    write_u32(table_b.as_mut_ptr() as usize + BKT_NODES_AT, initial_left);
                    write_usize(table_b.as_mut_ptr() as usize + BKT_FREE_AT, 0);

                    write_usize(owner_a.0.as_mut_ptr() as usize + BKT_TABLE_AT, table_a.as_ptr() as usize);
                    write_usize(owner_b.0.as_mut_ptr() as usize + BKT_TABLE_AT, table_b.as_ptr() as usize);

                    // Scalar reference on `a`.
                    let mut free_a = FreeList { head: 0, left: initial_left };
                    for b in 0..count {
                        if free_a.left == 0 {
                            break;
                        }
                        if buckets_a[b] != 0 {
                            free_a.take(buckets_a.as_mut_ptr().add(b) as usize);
                        }
                    }
                    write_usize(table_a.as_mut_ptr() as usize + BKT_FREE_AT, free_a.head);
                    write_u32(table_a.as_mut_ptr() as usize + BKT_NODES_AT, 0);
                    write_u32(owner_a.0.as_mut_ptr() as usize + BKT_MARK_AT, BKT_MARK);

                    // AVX2 implementation on `b`.
                    let ret = empty_bucket_table_avx2(owner_b.0.as_mut_ptr() as usize);
                    assert_eq!(ret, table_b.as_ptr() as usize);

                    // Compare freed node sequences by index offset.
                    let walk = |mut head: usize, base: usize| {
                        let mut out = Vec::new();
                        while head != 0 {
                            out.push((head - base) / 48);
                            head = read_usize(head + BKT_FREE_LINK_AT);
                        }
                        out
                    };
                    assert_eq!(
                        walk(read_usize(table_a.as_ptr() as usize + BKT_FREE_AT), nodes_a.as_ptr() as usize),
                        walk(read_usize(table_b.as_ptr() as usize + BKT_FREE_AT), nodes_b.as_ptr() as usize)
                    );
                    assert_eq!(read_u32(table_b.as_ptr() as usize + BKT_NODES_AT), 0);
                    assert_eq!(read_u32(owner_b.0.as_ptr() as usize + BKT_MARK_AT), BKT_MARK);
                    assert_eq!(
                        buckets_a.iter().map(|&p| p == 0).collect::<Vec<_>>(),
                        buckets_b.iter().map(|&p| p == 0).collect::<Vec<_>>(),
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn scalar_release_reference(planes: &mut [u8], row: &[u8]) {
        for byte_i in 0..JG_PLANE_BYTES {
            for bit_i in 0..8u8 {
                let mask = 1u8 << bit_i;
                if row[byte_i] & mask != 0 {
                    let mut val = 0u8;
                    for p in 0..JG_COUNT_PLANES {
                        if planes[p * JG_PLANE_BYTES + byte_i] & mask != 0 {
                            val |= 1u8 << p;
                        }
                    }
                    val = val.wrapping_sub(1) & 0x7f;
                    for p in 0..JG_COUNT_PLANES {
                        let dst = &mut planes[p * JG_PLANE_BYTES + byte_i];
                        if (val >> p) & 1 != 0 {
                            *dst |= mask;
                        } else {
                            *dst &= !mask;
                        }
                    }
                }
                let mut any = false;
                for p in 0..JG_COUNT_PLANES {
                    if planes[p * JG_PLANE_BYTES + byte_i] & mask != 0 {
                        any = true;
                    }
                }
                let dst = &mut planes[JG_COUNT_PLANES * JG_PLANE_BYTES + byte_i];
                if any {
                    *dst |= mask;
                } else {
                    *dst &= !mask;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn release_dependants_avx512_and_avx2_match_scalar_all_cases() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let has_avx512 = is_x86_feature_detected!("avx512f");
        #[repr(align(64))]
        struct Buf([u8; 0x2000]);

        let fill_row = |seed: &mut u64, case: &str| -> Vec<u8> {
            let mut rows = vec![0u8; JG_PLANE_BYTES * 3];
            let dst = &mut rows[(2 * JG_PLANE_BYTES)..(3 * JG_PLANE_BYTES)];
            match case {
                "zero" => {}
                "sparse" => {
                    dst[0] = 0x01;
                    dst[15] = 0x80;
                    dst[63] = 0x04;
                    dst[128] = 0x10;
                    dst[255] = 0x20;
                    dst[511] = 0x40;
                    dst[512] = 0x02;
                    dst[JG_PLANE_BYTES - 1] = 0x81;
                }
                "borrow_wrap" => dst.fill(0xff),
                _ => {
                    for b in dst.iter_mut() {
                        *b = next_u64(seed) as u8;
                    }
                }
            }
            rows
        };

        let fill_planes = |seed: &mut u64, case: &str| -> Vec<u8> {
            let mut p = vec![0u8; 8 * JG_PLANE_BYTES];
            match case {
                "borrow_wrap" => {
                    // Mix 0 (wraps to 0x7f), 1 (clears p7), 2 (borrow stops at bit 1),
                    // 0x40 (borrow propagates to bit 6), and 0x7f (decrements to 0x7e).
                    for byte_i in 0..JG_PLANE_BYTES {
                        let count = match byte_i % 5 {
                            0 => 0u8,
                            1 => 1u8,
                            2 => 2u8,
                            3 => 0x40u8,
                            _ => 0x7fu8,
                        };
                        for bit in 0..JG_COUNT_PLANES {
                            if (count >> bit) & 1 != 0 {
                                p[bit * JG_PLANE_BYTES + byte_i] = 0xff;
                            }
                        }
                        p[JG_COUNT_PLANES * JG_PLANE_BYTES + byte_i] =
                            if count != 0 { 0xff } else { 0x00 };
                    }
                }
                "zero" => {
                    // Deliberately stale plane 7 on half the bytes, consistent on the rest.
                    for b in p[..(JG_COUNT_PLANES * JG_PLANE_BYTES)].iter_mut() {
                        *b = next_u64(seed) as u8;
                    }
                    for byte_i in 0..JG_PLANE_BYTES {
                        let mut any = 0u8;
                        for bit in 0..JG_COUNT_PLANES {
                            any |= p[bit * JG_PLANE_BYTES + byte_i];
                        }
                        p[JG_COUNT_PLANES * JG_PLANE_BYTES + byte_i] = if byte_i & 1 == 0 {
                            any
                        } else {
                            !any
                        };
                    }
                }
                _ => {
                    for b in &mut p {
                        *b = next_u64(seed) as u8;
                    }
                }
            }
            p
        };

        let mut seed = 0xcafe_babe_9876_5432u64;
        for &case in &["zero", "sparse", "dense", "borrow_wrap"] {
            for &offset in &[0usize, 8usize, 16usize] {
                let rows = fill_row(&mut seed, case);
                let initial = fill_planes(&mut seed, case);
                let mut expected = initial.clone();
                scalar_release_reference(
                    &mut expected,
                    &rows[(2 * JG_PLANE_BYTES)..(3 * JG_PLANE_BYTES)],
                );

                // AVX2 path.
                let mut graph_buf = Buf([0u8; 0x2000]);
                let graph = unsafe { graph_buf.0.as_mut_ptr().add(offset) } as usize;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        initial.as_ptr(),
                        std::ptr::with_exposed_provenance_mut(graph + JG_PLANES_AT),
                        initial.len(),
                    );
                    write_usize(graph + JG_ROWS_AT, rows.as_ptr() as usize);
                    write_u8(graph + JG_RELEASED_AT, 0);
                    release_dependants_avx2(graph, 2);
                    let got = std::slice::from_raw_parts(
                        std::ptr::with_exposed_provenance::<u8>(graph + JG_PLANES_AT),
                        expected.len(),
                    );
                    assert_eq!(got, expected.as_slice(), "avx2 case={case} offset={offset}");
                    assert_eq!(
                        std::ptr::with_exposed_provenance::<u8>(graph + JG_RELEASED_AT).read(),
                        1
                    );
                }

                // AVX-512 path (when supported by this CPU).
                if has_avx512 {
                    let mut graph_buf = Buf([0u8; 0x2000]);
                    let graph = unsafe { graph_buf.0.as_mut_ptr().add(offset) } as usize;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            initial.as_ptr(),
                            std::ptr::with_exposed_provenance_mut(graph + JG_PLANES_AT),
                            initial.len(),
                        );
                        write_usize(graph + JG_ROWS_AT, rows.as_ptr() as usize);
                        write_u8(graph + JG_RELEASED_AT, 0);
                        release_dependants_avx512(graph, 2);
                        let got = std::slice::from_raw_parts(
                            std::ptr::with_exposed_provenance::<u8>(graph + JG_PLANES_AT),
                            expected.len(),
                        );
                        assert_eq!(
                            got,
                            expected.as_slice(),
                            "avx512 case={case} offset={offset}"
                        );
                        assert_eq!(
                            std::ptr::with_exposed_provenance::<u8>(graph + JG_RELEASED_AT).read(),
                            1
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bnt125_release_dependants_ignores_sentinel_and_oob_job_index() {
        assert_eq!(job_index(0), Some(0));
        assert_eq!(job_index(4351), Some(4351));
        assert_eq!(job_index(0x0001_0005), Some(5));
        assert_eq!(job_index(0xFFFF), None);
        assert_eq!(job_index(0xFFFF_FFFF), None);
        assert_eq!(job_index(0x8000), None);
        assert_eq!(job_index(JG_MAX_JOBS as u32), None);
        assert_eq!(job_index((JG_MAX_JOBS + 100) as u32), None);

        #[repr(align(64))]
        struct Buf([u8; 0x2000]);

        let mut graph_buf = Buf([0xA5u8; 0x2000]);
        let graph = graph_buf.0.as_mut_ptr() as usize;
        let sentinel_rows = vec![0x5Au8; JG_PLANE_BYTES];
        unsafe {
            write_usize(graph + JG_ROWS_AT, sentinel_rows.as_ptr() as usize);
            write_u8(graph + JG_RELEASED_AT, 0);
            if is_x86_feature_detected!("avx2") {
                release_dependants_avx2(graph, 0xFFFF);
                release_dependants_avx2(graph, 0xFFFF_FFFF);
                release_dependants_avx2(graph, JG_MAX_JOBS as u32);
                assert_eq!(
                    std::ptr::with_exposed_provenance::<u8>(graph + JG_RELEASED_AT).read(),
                    0
                );
                // Null `rows` pointer must also return cleanly without faulting.
                write_usize(graph + JG_ROWS_AT, 0);
                release_dependants_avx2(graph, 0);
                assert_eq!(
                    std::ptr::with_exposed_provenance::<u8>(graph + JG_RELEASED_AT).read(),
                    0
                );
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx2") {
                write_usize(graph + JG_ROWS_AT, sentinel_rows.as_ptr() as usize);
                release_dependants_avx512(graph, 0xFFFF);
                release_dependants_avx512(graph, JG_MAX_JOBS as u32);
                write_usize(graph + JG_ROWS_AT, 0);
                release_dependants_avx512(graph, 0);
                assert_eq!(
                    std::ptr::with_exposed_provenance::<u8>(graph + JG_RELEASED_AT).read(),
                    0
                );
            }
        }
    }
}
