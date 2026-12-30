//! Native-Rust replacement for the pre-render bucket loop (`0x4eea9a0`, 205 B):
//! replaces per-item `lock xadd [rcx], 1` cache-line bouncing with clamped
//! batch-4 CAS claims (`cursor` never overshoots `total`; exhausted buckets exit
//! on a single relaxed load with zero atomic RMWs), prefetches the next owned
//! record's entity header and `+0x28` object slot, and preserves the 3-way
//! devirtualized call dispatch plus indirect fallback.
//!
//! Baked ON (same as the previous `LARP_RECOMP_TUPDATE_OPT` prefetch patch,
//! retired in NS3-4.4); fails closed unless the exact 205 B retail 1.0.2.1
//! body hash and 6 B entry prologue match.

use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

const BODY: usize = 0x04ee_a9a0;
const BODY_LEN: usize = 205;
const BODY_HASH: &str = "45f47cb8dab55d69db4cbedb32a0707c35425df3fa9306bf026103bbe8940e01";
/// First 3 whole instructions at `0x4eea9a0`: `push r15; push r14; push r12` (6 B >= 5 B jump).
const PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54];

/// Retail `1.0.2.1` globals and devirtualized callee RVAs referenced by `0x4eea9a0`.
#[cfg(windows)]
const GLOBAL_PARAM_RVA: usize = 0x077a_e494;
#[cfg(windows)]
const GLOBAL_ENTRIES_RVA: usize = 0x077a_e168;
#[cfg(windows)]
const CALLEE_0_RVA: usize = 0x0007_92d0;
#[cfg(windows)]
const CALLEE_1_RVA: usize = 0x0008_eee0;
#[cfg(windows)]
const CALLEE_2_RVA: usize = 0x04ee_aa70;

#[cfg(windows)]
const ENTRY_STRIDE: usize = 32;
#[cfg(windows)]
const ENTRY_FLAGS_OFF: usize = 0x0c;
#[cfg(windows)]
const ENTRY_TAG_OFF: usize = 0x10;
#[cfg(windows)]
const ENTITY_OBJ_OFF: usize = 0x28;
#[cfg(windows)]
const VTABLE_UPDATE_OFF: usize = 0x10;

/// Number of indices claimed per atomic CAS (clamped to `total - cur`).
const CLAIM_BATCH: u32 = 4;

/// Retail pre-render work bucket passed in `RCX` to `0x4eea9a0`.
///
/// Layout verified from `game_scarlett_master.exe` `1.0.2.1` (`0x4eea9bf..0x4eea9c6`):
/// - `+0x00`: `cursor` (next index to claim)
/// - `+0x04`: `total` (exclusive upper bound)
#[repr(C)]
pub struct TUpdateBucket {
    pub cursor: AtomicU32,
    pub total: AtomicU32,
}

/// Stage-0 telemetry snapshot for the `0x4eea9a0` native batch detour.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TUpdateStats {
    pub buckets_processed: u64,
    pub items_processed: u64,
}

#[cfg(windows)]
struct TUpdateState {
    param_addr: AtomicUsize,
    entries_ptr_addr: AtomicUsize,
    callee_0: AtomicUsize,
    callee_1: AtomicUsize,
    callee_2: AtomicUsize,
    first_hit_logged: AtomicBool,
    buckets_processed: AtomicU64,
    items_processed: AtomicU64,
}

#[cfg(windows)]
static STATE: TUpdateState = TUpdateState {
    param_addr: AtomicUsize::new(0),
    entries_ptr_addr: AtomicUsize::new(0),
    callee_0: AtomicUsize::new(0),
    callee_1: AtomicUsize::new(0),
    callee_2: AtomicUsize::new(0),
    first_hit_logged: AtomicBool::new(false),
    buckets_processed: AtomicU64::new(0),
    items_processed: AtomicU64::new(0),
};

/// Returns current Stage-0 counters for `0x4eea9a0`.
#[cfg(windows)]
#[inline]
pub fn stats() -> TUpdateStats {
    TUpdateStats {
        buckets_processed: STATE.buckets_processed.load(Ordering::Relaxed),
        items_processed: STATE.items_processed.load(Ordering::Relaxed),
    }
}

#[cfg(windows)]
#[cold]
fn log_first_hit(total: u32) {
    if !STATE.first_hit_logged.swap(true, Ordering::Relaxed) {
        tracing::info!(
            rva = format_args!("{BODY:#x}"),
            batch = CLAIM_BATCH,
            first_total = total,
            "T_update [0x4eea9a0]: Stage-0 first hit confirmed (native batch-4 CAS + prefetch)"
        );
    }
}

/// Claims up to `CLAIM_BATCH` disjoint indices `[start, end)` strictly within `0..=total`.
///
/// Uses a clamped `compare_exchange_weak` loop so `cursor` never overshoots `total`
/// (preserving exact `cursor == total` termination even for non-multiples of 4) and
/// exhausted buckets exit on a single relaxed load with zero atomic RMW traffic.
#[inline]
fn claim_batch(cursor: &AtomicU32, total_slot: &AtomicU32) -> Option<(u32, u32)> {
    let mut cur = cursor.load(Ordering::Relaxed);
    loop {
        let total = total_slot.load(Ordering::Relaxed);
        if cur >= total {
            return None;
        }
        let step = (total - cur).min(CLAIM_BATCH);
        let next = cur + step;
        match cursor.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((cur, next)),
            Err(observed) => cur = observed,
        }
    }
}

/// Pure zero-dependency single-chunk BLAKE3-256 (`data.len() <= 1024`),
/// matching `blake3::hash(data)` bit-for-bit without adding crate dependencies.
fn blake3_single_chunk(data: &[u8]) -> [u8; 32] {
    debug_assert!(data.len() <= 1024);
    const IV: [u32; 8] = [
        0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
        0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
    ];
    const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    const CHUNK_START: u32 = 1 << 0;
    const CHUNK_END: u32 = 1 << 1;
    const ROOT: u32 = 1 << 3;

    #[inline]
    fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
        s[d] = (s[d] ^ s[a]).rotate_right(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(12);
        s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
        s[d] = (s[d] ^ s[a]).rotate_right(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_right(7);
    }

    fn compress(cv: &[u32; 8], block: &[u8; 64], block_len: u32, flags: u32) -> [u32; 16] {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            *w = u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let mut s = [
            cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
            IV[0], IV[1], IV[2], IV[3], 0, 0, block_len, flags,
        ];
        for r in 0..7 {
            g(&mut s, 0, 4, 8, 12, m[0], m[1]);
            g(&mut s, 1, 5, 9, 13, m[2], m[3]);
            g(&mut s, 2, 6, 10, 14, m[4], m[5]);
            g(&mut s, 3, 7, 11, 15, m[6], m[7]);
            g(&mut s, 0, 5, 10, 15, m[8], m[9]);
            g(&mut s, 1, 6, 11, 12, m[10], m[11]);
            g(&mut s, 2, 7, 8, 13, m[12], m[13]);
            g(&mut s, 3, 4, 9, 14, m[14], m[15]);
            if r < 6 {
                let mut next = [0u32; 16];
                for i in 0..16 {
                    next[i] = m[MSG_PERM[i]];
                }
                m = next;
            }
        }
        for i in 0..8 {
            s[i] ^= s[i + 8];
            s[i + 8] ^= cv[i];
        }
        s
    }

    let mut cv = IV;
    let total_blocks = data.len().div_ceil(64).max(1);
    for b in 0..total_blocks {
        let start = b * 64;
        let end = (start + 64).min(data.len());
        let mut block = [0u8; 64];
        block[..end - start].copy_from_slice(&data[start..end]);
        let mut flags = 0u32;
        if b == 0 {
            flags |= CHUNK_START;
        }
        if b + 1 == total_blocks {
            flags |= CHUNK_END | ROOT;
        }
        let out = compress(&cv, &block, (end - start) as u32, flags);
        if b + 1 == total_blocks {
            let mut digest = [0u8; 32];
            for i in 0..8 {
                digest[i * 4..i * 4 + 4].copy_from_slice(&out[i].to_le_bytes());
            }
            return digest;
        }
        cv.copy_from_slice(&out[..8]);
    }
    unreachable!()
}

fn hex_digest(bytes: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn verify_body(body: &[u8]) -> bool {
    body.len() == BODY_LEN
        && body.starts_with(&PROLOGUE)
        && hex_digest(blake3_single_chunk(body)) == BODY_HASH
}

#[cfg(windows)]
type UpdateFn = unsafe extern "win64" fn(*const u8, *const u8, u32, u64);

#[cfg(windows)]
#[inline(always)]
unsafe fn prefetch_t0(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Executes one claimed batch `[start, end)` from `entries`, prefetching the next
/// owned record's entity header and `+0x28` object slot before dispatching the
/// 3-way devirtualized callee (or indirect fallback).
///
/// # Safety
/// - `entries` must be readable for 32-byte records covering indices `start..end`.
/// - Records with `flags & 1 != 0` must hold a valid entity pointer at `+0x00`
///   whose `+0x28` slot points to an object with a valid vtable at `+0x00` and
///   callable `UpdateFn` at vtable `+0x10`.
#[cfg(windows)]
#[inline]
unsafe fn run_batch(
    entries: *const u8,
    start: u32,
    end: u32,
    param: u32,
    callees: [usize; 3],
    total_hint: u32,
) {
    let [callee_0, callee_1, callee_2] = callees;
    let mut idx = start;
    while idx < end {
        let entry = unsafe { entries.add((idx as usize) * ENTRY_STRIDE) };
        let next_idx = idx + 1;
        if next_idx < end {
            // Next record is exclusively owned by this thread; warm both the
            // entity header and its `+0x28` object pointer slot before invoking.
            let next_entry = unsafe { entry.add(ENTRY_STRIDE) };
            let next_flags = unsafe { *next_entry.add(ENTRY_FLAGS_OFF) };
            if (next_flags & 1) != 0 {
                let next_entity = unsafe { (next_entry as *const *const u8).read_unaligned() };
                if !next_entity.is_null() {
                    unsafe {
                        prefetch_t0(next_entity);
                        prefetch_t0(next_entity.wrapping_byte_add(ENTITY_OBJ_OFF));
                    }
                }
            }
        } else if next_idx < total_hint {
            // Non-faulting prefetch of the likely next cache line without reading
            // unclaimed record fields.
            unsafe { prefetch_t0(entry.wrapping_byte_add(ENTRY_STRIDE)) };
        }

        let flags = unsafe { *entry.add(ENTRY_FLAGS_OFF) };
        let entity = if (flags & 1) != 0 {
            unsafe { (entry as *const *const u8).read_unaligned() }
        } else {
            std::ptr::null()
        };
        // Retail (`0x4eeaa69`) sets `rdx = 0` and immediately dereferences
        // `[rdx + 0x28]`, which cannot complete normally on Windows; skip safely
        // instead of invoking UB on a null pointer dereference.
        if !entity.is_null() {
            let obj = unsafe { (entity.add(ENTITY_OBJ_OFF) as *const *const u8).read_unaligned() };
            let tag = unsafe { (entry.add(ENTRY_TAG_OFF) as *const u64).read_unaligned() } >> 8;
            let vtable = unsafe { (obj as *const *const u8).read_unaligned() };
            let fn_addr = unsafe { (vtable.add(VTABLE_UPDATE_OFF) as *const usize).read_unaligned() };
            // Preserve 3 separate monomorphic call sites matching retail's 3-way
            // devirtualization (`0x400792d0`, `0x4008eee0`, `0x4eeaa70`) plus fallback.
            if fn_addr == callee_0 {
                let f: UpdateFn = unsafe { std::mem::transmute::<usize, UpdateFn>(callee_0) };
                unsafe { f(obj, entity, param, tag) };
            } else if fn_addr == callee_1 {
                let f: UpdateFn = unsafe { std::mem::transmute::<usize, UpdateFn>(callee_1) };
                unsafe { f(obj, entity, param, tag) };
            } else if fn_addr == callee_2 {
                let f: UpdateFn = unsafe { std::mem::transmute::<usize, UpdateFn>(callee_2) };
                unsafe { f(obj, entity, param, tag) };
            } else {
                let f: UpdateFn = unsafe { std::mem::transmute::<usize, UpdateFn>(fn_addr) };
                unsafe { f(obj, entity, param, tag) };
            }
        }
        idx = next_idx;
    }
}

/// Core batch-claiming loop for `0x4eea9a0`. Returns the number of indices claimed.
///
/// # Safety
/// Caller guarantees `bucket` is valid for concurrent atomic access and `entries`
/// satisfies [`run_batch`]'s contract for all indices `< bucket.total`.
#[cfg(windows)]
unsafe fn run_tupdate_bucket(
    bucket: *mut TUpdateBucket,
    entries: *const u8,
    param: u32,
    callees: [usize; 3],
) -> u64 {
    let bucket_ref = unsafe { &*bucket };
    let mut claimed = 0u64;
    while let Some((start, end)) = claim_batch(&bucket_ref.cursor, &bucket_ref.total) {
        let total_hint = bucket_ref.total.load(Ordering::Relaxed);
        unsafe { run_batch(entries, start, end, param, callees, total_hint) };
        claimed += u64::from(end - start);
    }
    claimed
}

/// Native Win64 replacement for retail `0x4eea9a0` (`T_update` pre-render bucket loop).
///
/// # Safety
/// Must only be invoked via the verified retail `0x4eea9a0` detour after [`install`]
/// has populated `STATE`.
#[cfg(windows)]
pub unsafe extern "win64" fn recomp_tupdate_bucket(bucket: *mut TUpdateBucket) {
    if bucket.is_null() {
        return;
    }
    let bucket_ref = unsafe { &*bucket };
    let initial_total = bucket_ref.total.load(Ordering::Relaxed);
    if bucket_ref.cursor.load(Ordering::Relaxed) >= initial_total {
        return;
    }
    let entries_ptr_addr = STATE.entries_ptr_addr.load(Ordering::Acquire);
    if entries_ptr_addr == 0 {
        return;
    }
    let param_addr = STATE.param_addr.load(Ordering::Relaxed);
    let entries = unsafe { (entries_ptr_addr as *const *const u8).read_unaligned() };
    if entries.is_null() {
        return;
    }
    let param = unsafe { (param_addr as *const u32).read_unaligned() };
    let callees = [
        STATE.callee_0.load(Ordering::Relaxed),
        STATE.callee_1.load(Ordering::Relaxed),
        STATE.callee_2.load(Ordering::Relaxed),
    ];

    let claimed = unsafe { run_tupdate_bucket(bucket, entries, param, callees) };
    if claimed > 0 {
        if !STATE.first_hit_logged.load(Ordering::Relaxed) {
            log_first_hit(initial_total);
        }
        STATE.buckets_processed.fetch_add(1, Ordering::Relaxed);
        STATE.items_processed.fetch_add(claimed, Ordering::Relaxed);
    }
}

/// Installs the native batch-4 CAS + prefetch detour for retail `0x4eea9a0`.
/// Baked ON (`LARP_RECOMP_TUPDATE_OPT` retired in NS3-4.4); fails closed unless
/// the entire 205 B body matches `BODY_HASH` and the 6 B prologue matches `PROLOGUE`.
///
/// # Safety
/// The entire image at `base` and of length `size` must be mapped and readable,
/// and no guest code may run until this function returns.
#[cfg(windows)]
pub unsafe fn install(base: usize, size: usize) {
    if base == 0
        || BODY.checked_add(BODY_LEN).is_none_or(|end| end > size)
        || GLOBAL_PARAM_RVA.checked_add(4).is_none_or(|end| end > size)
        || GLOBAL_ENTRIES_RVA.checked_add(8).is_none_or(|end| end > size)
        || CALLEE_0_RVA >= size
        || CALLEE_1_RVA >= size
        || CALLEE_2_RVA >= size
    {
        tracing::warn!("T_update pre-render hint: title image is too short");
        return;
    }
    // SAFETY: caller guarantees `base..base + size` is readable mapped image memory.
    let body = unsafe { std::slice::from_raw_parts((base + BODY) as *const u8, BODY_LEN) };
    if !verify_body(body) {
        tracing::warn!("T_update pre-render hint: title body differs at 0x4eea9a0");
        return;
    }

    // Publish global addresses and devirtualized callee targets before installing
    // the relay jump (`entries_ptr_addr` Release pairs with Acquire in detour).
    STATE.callee_0.store(base + CALLEE_0_RVA, Ordering::Relaxed);
    STATE.callee_1.store(base + CALLEE_1_RVA, Ordering::Relaxed);
    STATE.callee_2.store(base + CALLEE_2_RVA, Ordering::Relaxed);
    STATE.param_addr.store(base + GLOBAL_PARAM_RVA, Ordering::Relaxed);
    STATE.entries_ptr_addr.store(base + GLOBAL_ENTRIES_RVA, Ordering::Release);

    // SAFETY: `PROLOGUE` is 3 whole instructions (6 B), verified against the exact
    // 205 B BLAKE3 hash above, and no guest threads are running yet.
    match unsafe {
        larp_loader::replace(base + BODY, &PROLOGUE, recomp_tupdate_bucket as *const () as usize)
    } {
        Ok(()) => tracing::info!(
            rva = format_args!("{BODY:#x}"),
            batch = CLAIM_BATCH,
            "T_update: native batch-4 CAS + prefetch detour active at 0x4eea9a0"
        ),
        Err(error) => {
            STATE.entries_ptr_addr.store(0, Ordering::Release);
            tracing::warn!(%error, "T_update native detour unavailable");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blake3_single_chunk_matches_official_test_vectors() {
        // Official BLAKE3 test vectors for len=0, len=3 ("abc"), and len=64 (`0..64`).
        assert_eq!(
            hex_digest(blake3_single_chunk(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_digest(blake3_single_chunk(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        let seq64: Vec<u8> = (0..64u8).collect();
        assert_eq!(
            hex_digest(blake3_single_chunk(&seq64)),
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"
        );
    }

    #[test]
    fn verify_body_checks_length_prologue_and_hash() {
        let mut fake = [0x90u8; BODY_LEN];
        fake[..PROLOGUE.len()].copy_from_slice(&PROLOGUE);
        assert_eq!(PROLOGUE.len(), 6);
        assert!(!verify_body(&fake[..BODY_LEN - 1]));
        assert!(!verify_body(&fake));
        fake[0] = 0xCC;
        assert!(!verify_body(&fake));
    }

    #[test]
    fn claim_batch_clamps_tail_without_overshoot_and_handles_empty() {
        // Empty bucket: zero claim, cursor stays at 0.
        let empty = TUpdateBucket {
            cursor: AtomicU32::new(0),
            total: AtomicU32::new(0),
        };
        assert_eq!(claim_batch(&empty.cursor, &empty.total), None);
        assert_eq!(empty.cursor.load(Ordering::Relaxed), 0);

        // Already past total: untouched, returns None.
        let past = TUpdateBucket {
            cursor: AtomicU32::new(7),
            total: AtomicU32::new(5),
        };
        assert_eq!(claim_batch(&past.cursor, &past.total), None);
        assert_eq!(past.cursor.load(Ordering::Relaxed), 7);

        // Smaller than batch size (3 < 4).
        let small = TUpdateBucket {
            cursor: AtomicU32::new(0),
            total: AtomicU32::new(3),
        };
        assert_eq!(claim_batch(&small.cursor, &small.total), Some((0, 3)));
        assert_eq!(claim_batch(&small.cursor, &small.total), None);
        assert_eq!(small.cursor.load(Ordering::Relaxed), 3);

        // Non-multiple of 4 (5 = 4 + 1): exact clamp, no overshoot.
        let tail = TUpdateBucket {
            cursor: AtomicU32::new(0),
            total: AtomicU32::new(5),
        };
        assert_eq!(claim_batch(&tail.cursor, &tail.total), Some((0, 4)));
        assert_eq!(claim_batch(&tail.cursor, &tail.total), Some((4, 5)));
        assert_eq!(claim_batch(&tail.cursor, &tail.total), None);
        assert_eq!(tail.cursor.load(Ordering::Relaxed), 5);

        // Exact multiple of 4 (8 = 4 + 4).
        let exact = TUpdateBucket {
            cursor: AtomicU32::new(0),
            total: AtomicU32::new(8),
        };
        assert_eq!(claim_batch(&exact.cursor, &exact.total), Some((0, 4)));
        assert_eq!(claim_batch(&exact.cursor, &exact.total), Some((4, 8)));
        assert_eq!(claim_batch(&exact.cursor, &exact.total), None);
        assert_eq!(exact.cursor.load(Ordering::Relaxed), 8);

        // Near u32::MAX: no integer overflow.
        let hi = TUpdateBucket {
            cursor: AtomicU32::new(u32::MAX - 2),
            total: AtomicU32::new(u32::MAX),
        };
        assert_eq!(
            claim_batch(&hi.cursor, &hi.total),
            Some((u32::MAX - 2, u32::MAX))
        );
        assert_eq!(claim_batch(&hi.cursor, &hi.total), None);
        assert_eq!(hi.cursor.load(Ordering::Relaxed), u32::MAX);
    }

    #[cfg(windows)]
    mod win_tests {
        use super::*;
        use std::sync::Mutex;

        #[repr(C)]
        struct MockVtable {
            _slot0: usize,
            _slot1: usize,
            update: usize,
        }

        #[repr(C)]
        struct MockObj {
            vtable: *const MockVtable,
            recorder: *const MockRecorder,
        }

        #[repr(C)]
        struct MockEntity {
            _pad: [u8; ENTITY_OBJ_OFF],
            obj: *const MockObj,
        }

        #[repr(C, align(8))]
        struct MockEntry {
            entity: usize,
            _pad0: u32,
            flags: u8,
            _pad1: [u8; 3],
            tag: u64,
            _pad2: u64,
        }

        struct MockRecorder {
            log: Mutex<Vec<(u8, usize, usize, u32, u64)>>,
        }

        unsafe fn record_hit(kind: u8, obj: *const u8, entity: *const u8, param: u32, tag: u64) {
            let mock_obj = unsafe { &*obj.cast::<MockObj>() };
            let rec = unsafe { &*mock_obj.recorder };
            rec.log
                .lock()
                .unwrap()
                .push((kind, obj as usize, entity as usize, param, tag));
        }

        unsafe extern "win64" fn mock_0(obj: *const u8, entity: *const u8, param: u32, tag: u64) {
            unsafe { record_hit(0, obj, entity, param, tag) };
        }
        unsafe extern "win64" fn mock_1(obj: *const u8, entity: *const u8, param: u32, tag: u64) {
            unsafe { record_hit(1, obj, entity, param, tag) };
        }
        unsafe extern "win64" fn mock_2(obj: *const u8, entity: *const u8, param: u32, tag: u64) {
            unsafe { record_hit(2, obj, entity, param, tag) };
        }
        unsafe extern "win64" fn mock_other(
            obj: *const u8,
            entity: *const u8,
            param: u32,
            tag: u64,
        ) {
            unsafe { record_hit(9, obj, entity, param, tag) };
        }

        #[test]
        fn run_tupdate_bucket_dispatches_all_targets_and_skips_absent_and_empty() {
            assert_eq!(std::mem::size_of::<MockEntry>(), ENTRY_STRIDE);
            assert_eq!(std::mem::offset_of!(MockEntry, flags), ENTRY_FLAGS_OFF);
            assert_eq!(std::mem::offset_of!(MockEntry, tag), ENTRY_TAG_OFF);
            assert_eq!(std::mem::offset_of!(MockEntity, obj), ENTITY_OBJ_OFF);
            assert_eq!(std::mem::offset_of!(MockVtable, update), VTABLE_UPDATE_OFF);

            let rec = MockRecorder {
                log: Mutex::new(Vec::new()),
            };
            let vts = [
                MockVtable { _slot0: 0, _slot1: 0, update: mock_0 as *const () as usize },
                MockVtable { _slot0: 0, _slot1: 0, update: mock_1 as *const () as usize },
                MockVtable { _slot0: 0, _slot1: 0, update: mock_2 as *const () as usize },
                MockVtable { _slot0: 0, _slot1: 0, update: mock_other as *const () as usize },
            ];
            let objs: Vec<MockObj> = (0..9)
                .map(|i| MockObj {
                    vtable: &vts[i % 4],
                    recorder: &rec,
                })
                .collect();
            let entities: Vec<MockEntity> = objs
                .iter()
                .map(|o| MockEntity { _pad: [0; ENTITY_OBJ_OFF], obj: o })
                .collect();
            let entries: Vec<MockEntry> = (0..9)
                .map(|i| {
                    // Mark index 4 absent with a poison non-null pointer to prove flags&1 guards it.
                    let absent = i == 4;
                    MockEntry {
                        entity: if absent { 0x10 } else { &entities[i] as *const _ as usize },
                        _pad0: 0,
                        flags: if absent { 0xFE } else { 0x01 },
                        _pad1: [0; 3],
                        tag: ((i as u64) << 8) | 0x5A,
                        _pad2: 0,
                    }
                })
                .collect();

            // Empty bucket performs zero dispatches.
            let mut empty = TUpdateBucket {
                cursor: AtomicU32::new(0),
                total: AtomicU32::new(0),
            };
            let callees = [
                mock_0 as *const () as usize,
                mock_1 as *const () as usize,
                mock_2 as *const () as usize,
            ];
            let empty_claimed = unsafe {
                run_tupdate_bucket(&mut empty, std::ptr::null(), 0xCAFE_1234, callees)
            };
            assert_eq!(empty_claimed, 0);
            assert!(rec.log.lock().unwrap().is_empty());

            // 9 items (4 + 4 + 1): verifies all 3 devirt callees, fallback, and absent skip.
            let mut bucket = TUpdateBucket {
                cursor: AtomicU32::new(0),
                total: AtomicU32::new(9),
            };
            let claimed = unsafe {
                run_tupdate_bucket(&mut bucket, entries.as_ptr().cast::<u8>(), 0xCAFE_1234, callees)
            };
            assert_eq!(claimed, 9);
            assert_eq!(bucket.cursor.load(Ordering::Relaxed), 9);

            let log = rec.log.lock().unwrap();
            assert_eq!(log.len(), 8);
            let kinds = [0u8, 1, 2, 9];
            let mut seen = 0usize;
            for i in 0..9 {
                if i == 4 {
                    continue;
                }
                assert_eq!(
                    log[seen],
                    (
                        kinds[i % 4],
                        &objs[i] as *const _ as usize,
                        &entities[i] as *const _ as usize,
                        0xCAFE_1234,
                        i as u64,
                    )
                );
                seen += 1;
            }
        }

        #[test]
        fn run_tupdate_bucket_multithreaded_disjoint_no_overshoot() {
            const TOTAL: usize = 257; // non-multiple of CLAIM_BATCH (4)
            struct SendPtr(*const u8);
            unsafe impl Send for SendPtr {}
            unsafe impl Sync for SendPtr {}

            struct HitRecorder {
                hits: [AtomicU32; TOTAL],
            }
            unsafe extern "win64" fn count_hit(
                obj: *const u8,
                _entity: *const u8,
                _param: u32,
                tag: u64,
            ) {
                let rec = unsafe { &*(*obj.cast::<MockObj>()).recorder.cast::<HitRecorder>() };
                rec.hits[tag as usize].fetch_add(1, Ordering::Relaxed);
            }

            let rec = HitRecorder {
                hits: std::array::from_fn(|_| AtomicU32::new(0)),
            };
            let vt = MockVtable {
                _slot0: 0,
                _slot1: 0,
                update: count_hit as *const () as usize,
            };
            let obj = MockObj {
                vtable: &vt,
                recorder: (&rec as *const HitRecorder).cast::<MockRecorder>(),
            };
            let entity = MockEntity {
                _pad: [0; ENTITY_OBJ_OFF],
                obj: &obj,
            };
            let entries: Vec<MockEntry> = (0..TOTAL)
                .map(|i| MockEntry {
                    entity: &entity as *const _ as usize,
                    _pad0: 0,
                    flags: 1,
                    _pad1: [0; 3],
                    tag: ((i as u64) << 8) | 0xA5,
                    _pad2: 0,
                })
                .collect();
            let bucket = TUpdateBucket {
                cursor: AtomicU32::new(0),
                total: AtomicU32::new(TOTAL as u32),
            };
            let entries_ptr = SendPtr(entries.as_ptr().cast::<u8>());
            let bucket_ptr = SendPtr((&bucket as *const TUpdateBucket).cast::<u8>());
            let total_claimed = AtomicU64::new(0);

            std::thread::scope(|s| {
                for _ in 0..4 {
                    let entries_ptr = &entries_ptr;
                    let bucket_ptr = &bucket_ptr;
                    let total_claimed = &total_claimed;
                    s.spawn(move || {
                        let c = unsafe {
                            run_tupdate_bucket(
                                bucket_ptr.0.cast_mut().cast::<TUpdateBucket>(),
                                entries_ptr.0,
                                7,
                                [count_hit as *const () as usize, 0, 0],
                            )
                        };
                        total_claimed.fetch_add(c, Ordering::Relaxed);
                    });
                }
            });

            assert_eq!(bucket.cursor.load(Ordering::Relaxed), TOTAL as u32);
            assert_eq!(total_claimed.load(Ordering::Relaxed), TOTAL as u64);
            for (i, h) in rec.hits.iter().enumerate() {
                assert_eq!(h.load(Ordering::Relaxed), 1, "index {i} dispatched wrong count");
            }
        }
    }
}
