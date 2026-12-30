//! Clean-room native-Rust recompilation of retail `1.0.2.1`
//! `fwExtensionList::find` (`0x0507_05D0..0x0507_060B`, 60 B leaf, NO `.pdata`,
//! Opt-Loop Wave 33 `#4+#21`).
//!
//! Bit-exact zero-UB match to the retail BMI2 bitmask gate (`1u64.wrapping_shl(ext_id)`
//! truncated to `u32` ANDed against `(flags >> 31) as u32`, so `ext_id in 32..=63`
//! always returns null and `>= 64` wraps mod 64), followed by a 4x-unrolled linear
//! scan with strictly bounds-checked `_mm_prefetch` (`_MM_HINT_T0`).
//!
//! Telemetry uses thread-local 256-call batching to keep the hot loop free of
//! shared atomic RMWs across worker threads.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use larp_titledb::rvadb::recomp::opt_w33::ext_find as db;

#[cfg(windows)]
use super::{FunctionTarget, RecompStatus};

const HOT_COUNTER_BATCH: u32 = 256;

#[repr(C, align(64))]
struct ExtFindAtomics {
    calls: AtomicU64,
    hits: AtomicU64,
    steps: AtomicU64,
}

static HIT_ATOMICS: ExtFindAtomics = ExtFindAtomics {
    calls: AtomicU64::new(0),
    hits: AtomicU64::new(0),
    steps: AtomicU64::new(0),
};

static FIRST_HIT_LOGGED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static LOCAL_SEEN: Cell<bool> = const { Cell::new(false) };
    static LOCAL_PENDING: Cell<(u32, u32, u32)> = const { Cell::new((0, 0, 0)) };
}

/// Stage-0 telemetry snapshot for `fwExtensionList::find` (`0x0507_05D0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExtFindStats {
    pub calls: u64,
    pub hits: u64,
    pub steps: u64,
}

/// Returns current relaxed Stage-0 counters for `fwExtensionList::find`.
#[inline]
pub fn stats() -> ExtFindStats {
    ExtFindStats {
        calls: HIT_ATOMICS.calls.load(Relaxed),
        hits: HIT_ATOMICS.hits.load(Relaxed),
        steps: HIT_ATOMICS.steps.load(Relaxed),
    }
}

#[cold]
fn log_first_hit(ext_id: u32, found: bool, steps: u32) {
    if !FIRST_HIT_LOGGED.swap(true, Relaxed) {
        tracing::info!(
            rva = format_args!("{:#x}", db::RVA),
            ext_id,
            found,
            steps,
            "opt_w33 [#4+#21 ext_find]: Stage-0 first hit confirmed"
        );
    }
}

#[inline(always)]
fn record_sample(ext_id: u32, found: bool, steps: u32) {
    LOCAL_SEEN.with(|seen| {
        if !seen.get() {
            seen.set(true);
            HIT_ATOMICS.calls.fetch_add(1, Relaxed);
            if found {
                HIT_ATOMICS.hits.fetch_add(1, Relaxed);
            }
            HIT_ATOMICS.steps.fetch_add(u64::from(steps), Relaxed);
            log_first_hit(ext_id, found, steps);
        } else {
            LOCAL_PENDING.with(|pending| {
                let (c, h, s) = pending.get();
                let nc = c.wrapping_add(1);
                let nh = h.wrapping_add(u32::from(found));
                let ns = s.wrapping_add(steps);
                if nc >= HOT_COUNTER_BATCH {
                    pending.set((0, 0, 0));
                    HIT_ATOMICS.calls.fetch_add(u64::from(nc), Relaxed);
                    if nh != 0 {
                        HIT_ATOMICS.hits.fetch_add(u64::from(nh), Relaxed);
                    }
                    if ns != 0 {
                        HIT_ATOMICS.steps.fetch_add(u64::from(ns), Relaxed);
                    }
                } else {
                    pending.set((nc, nh, ns));
                }
            });
        }
    });
}

#[inline(always)]
unsafe fn prefetch_t0(ptr: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Bit-exact core logic for retail `fwExtensionList::find` (`0x0507_05D0`).
///
/// Returns `(matched_extension_or_null, entries_visited)`.
///
/// # Safety
/// - `list` must be readable for at least `0x18` bytes (`count: u32` at `+0x04`,
///   `arr: *const *mut u8` at `+0x08`, `flags: u64` at `+0x10`).
/// - When the bitmask test passes and `count > 0`, `arr` must be readable for
///   `count` pointer slots and each visited extension must be readable for a
///   `u32` ID at `+0x10`.
#[inline(always)]
pub(crate) unsafe fn ext_list_find_core(list: *const u8, ext_id: u32) -> (*mut u8, u32) {
    // Exact match to:
    //   mov rax, [rcx + 0x10]
    //   mov r8d, 1
    //   shlx r8, r8, rdx       ; 64-bit shift count masked by 63
    //   shr rax, 0x1f
    //   test r8d, eax          ; low 32 bits only -> ext_id in 32..=63 always returns null
    let flags = unsafe { list.add(0x10).cast::<u64>().read_unaligned() };
    let bit = 1u64.wrapping_shl(ext_id) as u32;
    if (bit & ((flags >> 31) as u32)) == 0 {
        return (std::ptr::null_mut(), 0);
    }

    let count = unsafe { list.add(0x04).cast::<u32>().read_unaligned() } as usize;
    if count == 0 {
        return (std::ptr::null_mut(), 0);
    }

    let arr = unsafe { list.add(0x08).cast::<*const *mut u8>().read_unaligned() };
    let mut i = 0usize;
    while i + 4 <= count {
        // `i + 2 < i + 4 <= count`, so reading `arr[i + 2]` is strictly in-bounds.
        let pf2 = unsafe { arr.add(i + 2).read_unaligned() };
        unsafe { prefetch_t0(pf2.cast_const().wrapping_byte_add(0x10)) };

        let p0 = unsafe { arr.add(i).read_unaligned() };
        if unsafe { p0.add(0x10).cast::<u32>().read_unaligned() } == ext_id {
            return (p0, (i + 1) as u32);
        }
        let p1 = unsafe { arr.add(i + 1).read_unaligned() };
        if unsafe { p1.add(0x10).cast::<u32>().read_unaligned() } == ext_id {
            return (p1, (i + 2) as u32);
        }

        if i + 4 < count {
            // Strictly in-bounds prefetch of the next 4-entry chunk head.
            let pf4 = unsafe { arr.add(i + 4).read_unaligned() };
            unsafe { prefetch_t0(pf4.cast_const().wrapping_byte_add(0x10)) };
        }
        let p2 = unsafe { arr.add(i + 2).read_unaligned() };
        if unsafe { p2.add(0x10).cast::<u32>().read_unaligned() } == ext_id {
            return (p2, (i + 3) as u32);
        }
        let p3 = unsafe { arr.add(i + 3).read_unaligned() };
        if unsafe { p3.add(0x10).cast::<u32>().read_unaligned() } == ext_id {
            return (p3, (i + 4) as u32);
        }
        i += 4;
    }

    while i < count {
        if i + 2 < count {
            let pf = unsafe { arr.add(i + 2).read_unaligned() };
            unsafe { prefetch_t0(pf.cast_const().wrapping_byte_add(0x10)) };
        }
        let p = unsafe { arr.add(i).read_unaligned() };
        if unsafe { p.add(0x10).cast::<u32>().read_unaligned() } == ext_id {
            return (p, (i + 1) as u32);
        }
        i += 1;
    }

    (std::ptr::null_mut(), count as u32)
}

/// Win64 detour replacement for retail `fwExtensionList::find` (`0x0507_05D0`).
///
/// # Safety
/// Must only be invoked with a valid guest `fwExtensionList` pointer matching
/// [`ext_list_find_core`]'s contract.
pub unsafe extern "win64" fn recomp_ext_list_find(list: *const u8, ext_id: u32) -> *mut u8 {
    let (ptr, steps) = unsafe { ext_list_find_core(list, ext_id) };
    record_sample(ext_id, !ptr.is_null(), steps);
    ptr
}

/// Installs the verified `fwExtensionList::find` detour into `pool` (before `pool.seal()`).
///
/// # Safety
/// Caller guarantees `[base, base + size)` is mapped readable retail `1.0.2.1`
/// image memory and no guest thread is executing yet.
#[cfg(windows)]
pub(crate) unsafe fn install(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
) -> usize {
    let target = FunctionTarget {
        name: "fwExtensionList::find",
        offset: db::RVA,
        prologue: db::PROLOGUE,
        replacement: recomp_ext_list_find as *const () as usize,
    };
    match unsafe { super::install_detour(base, size, pool, &target) } {
        RecompStatus::Done => {
            tracing::info!(
                func = target.name,
                offset = format_args!("{:#x}", target.offset),
                "opt_w33 [#4+#21 ext_find]: verified 19B prologue OK; unrolled detour active"
            );
            1
        }
        RecompStatus::Differs => {
            tracing::warn!(
                func = target.name,
                offset = format_args!("{:#x}", target.offset),
                "opt_w33 [#4+#21 ext_find]: prologue differs, skipped"
            );
            0
        }
        RecompStatus::Failed(why) => {
            tracing::warn!(
                func = target.name,
                offset = format_args!("{:#x}", target.offset),
                why,
                "opt_w33 [#4+#21 ext_find]: detour install failed"
            );
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    struct MockExt {
        _pad: [u8; 0x10],
        id: u32,
        _tail: u32,
    }

    #[repr(C)]
    struct MockExtList {
        _pad0: u32,
        count: u32,
        arr: *const *mut u8,
        flags: u64,
    }

    fn make_ext(id: u32) -> MockExt {
        MockExt {
            _pad: [0; 0x10],
            id,
            _tail: 0,
        }
    }

    #[test]
    fn ext_list_find_layout_matches_retail_offsets() {
        assert_eq!(std::mem::offset_of!(MockExt, id), 0x10);
        assert_eq!(std::mem::offset_of!(MockExtList, count), 0x04);
        assert_eq!(std::mem::offset_of!(MockExtList, arr), 0x08);
        assert_eq!(std::mem::offset_of!(MockExtList, flags), 0x10);
    }

    #[test]
    fn ext_list_find_bitmask_0_to_31_32_to_63_and_64_to_95_wrap() {
        let mut exts: Vec<MockExt> = (0..96u32).map(make_ext).collect();
        let ptrs: Vec<*mut u8> = exts
            .iter_mut()
            .map(|e| (e as *mut MockExt).cast::<u8>())
            .collect();

        // 0..=31: bit `31 + ext_id` gates lookup (bits 31..=62 of `flags`).
        for id in 0..32u32 {
            let bit_mask = 1u64 << (31 + id);
            let list_set = MockExtList {
                _pad0: 0,
                count: ptrs.len() as u32,
                arr: ptrs.as_ptr(),
                flags: bit_mask,
            };
            let (found, steps) =
                unsafe { ext_list_find_core((&list_set as *const MockExtList).cast(), id) };
            assert_eq!(found, ptrs[id as usize], "ext_id={id} must hit when bit set");
            assert_eq!(steps, id + 1);

            let list_clear = MockExtList {
                flags: !bit_mask,
                ..list_set
            };
            let (miss, miss_steps) =
                unsafe { ext_list_find_core((&list_clear as *const MockExtList).cast(), id) };
            assert!(miss.is_null(), "ext_id={id} must miss when bit cleared");
            assert_eq!(miss_steps, 0);
        }

        // 32..=63: `1u64.wrapping_shl(ext_id) as u32 == 0` -> ALWAYS returns null even with all bits set.
        let list_all = MockExtList {
            _pad0: 0,
            count: ptrs.len() as u32,
            arr: ptrs.as_ptr(),
            flags: u64::MAX,
        };
        for id in 32..64u32 {
            let (found, steps) =
                unsafe { ext_list_find_core((&list_all as *const MockExtList).cast(), id) };
            assert!(found.is_null(), "ext_id={id} must always return null");
            assert_eq!(steps, 0);
        }

        // 64..=95: wraps mod 64 -> gated by bit `31 + (ext_id - 64)`, but still compares full u32 ID.
        for id in 64..96u32 {
            let wrapped = id - 64;
            let bit_mask = 1u64 << (31 + wrapped);
            let list_set = MockExtList {
                _pad0: 0,
                count: ptrs.len() as u32,
                arr: ptrs.as_ptr(),
                flags: bit_mask,
            };
            let (found, steps) =
                unsafe { ext_list_find_core((&list_set as *const MockExtList).cast(), id) };
            assert_eq!(found, ptrs[id as usize], "ext_id={id} must wrap mod 64 and match full id");
            assert_eq!(steps, id + 1);

            let list_clear = MockExtList {
                flags: !bit_mask,
                ..list_set
            };
            let (miss, miss_steps) =
                unsafe { ext_list_find_core((&list_clear as *const MockExtList).cast(), id) };
            assert!(miss.is_null(), "ext_id={id} must miss when wrapped bit cleared");
            assert_eq!(miss_steps, 0);
        }

        // Verify wrapped bit does not match a different u32 ID (id=0 present, searching ext_id=64).
        let mut only_zero = make_ext(0);
        let one_ptr = [(&mut only_zero as *mut MockExt).cast::<u8>()];
        let list_wrap_miss = MockExtList {
            _pad0: 0,
            count: 1,
            arr: one_ptr.as_ptr(),
            flags: 1u64 << 31,
        };
        let (found, steps) =
            unsafe { ext_list_find_core((&list_wrap_miss as *const MockExtList).cast(), 64) };
        assert!(found.is_null());
        assert_eq!(steps, 1);
    }

    #[test]
    fn ext_list_find_empty_and_sizes_1_to_16_positions() {
        // count == 0 returns null without dereferencing `arr`.
        let empty = MockExtList {
            _pad0: 0,
            count: 0,
            arr: std::ptr::null(),
            flags: u64::MAX,
        };
        let (found, steps) =
            unsafe { ext_list_find_core((&empty as *const MockExtList).cast(), 0) };
        assert!(found.is_null());
        assert_eq!(steps, 0);

        for count in 1..=16usize {
            let mut exts: Vec<MockExt> = (0..count as u32).map(make_ext).collect();
            let ptrs: Vec<*mut u8> = exts
                .iter_mut()
                .map(|e| (e as *mut MockExt).cast::<u8>())
                .collect();
            let list = MockExtList {
                _pad0: 0,
                count: count as u32,
                arr: ptrs.as_ptr(),
                flags: u64::MAX,
            };
            let list_ptr = (&list as *const MockExtList).cast::<u8>();

            // First, middle, last hit.
            for pos in [0usize, count / 2, count - 1] {
                let (hit, hit_steps) = unsafe { ext_list_find_core(list_ptr, pos as u32) };
                assert_eq!(hit, ptrs[pos], "count={count} pos={pos}");
                assert_eq!(hit_steps, (pos + 1) as u32);
            }

            // Miss with bit enabled.
            let (miss, miss_steps) = unsafe { ext_list_find_core(list_ptr, 31) };
            assert!(miss.is_null(), "count={count} miss");
            assert_eq!(miss_steps, count as u32);
        }
    }
}
