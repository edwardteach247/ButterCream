//! Clean-room native-Rust recompilation of retail `1.0.2.1` filtered
//! draw-bucket dispatch (`0x0013_9BB0..0x0013_9F96`, 998 B, `.pdata`,
//! Opt-Loop Wave 33 `#15`).
//!
//! Preserves every branch, jump-table mask case (`pass_idx <= 7`), `tls+0x76c`
//! save/restore (`0x000C_4DE0` / `0x04F5_DA20`), `tls+0x10e8` lazy init
//! (`0x055D_B994`), `bucket+0x28` reload after every indirect call (`vcall+0x50`,
//! `filter_cb`, `flush_cb`), `state+0x19` bits `6..=7` preservation,
//! `tzcnt(0) == 32` (`trailing_zeros()`), and `prev_batch == 0` final-flush skip.
//!
//! Optimizations vs retail:
//! - Inlines `current_title_tls_block()` (eliminating `0x000C_4DE0`,
//!   `0x04F5_DA20`, and redundant `gs:[0x58]` + `_tls_index` reloads).
//! - Collapses retail's three redundant writes to `[state + 0x19]` into one byte write.
//! - Issues strictly bounds-checked `_mm_prefetch` (`_MM_HINT_T0`) for the next
//!   entry and next filter-matching object when `i + 1 < count`.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use larp_titledb::rvadb::recomp::opt_w33::bucket_filter as db;
#[cfg(windows)]
use larp_titledb::rvadb::resolve_rva;

const HOT_COUNTER_BATCH: u32 = 256;

#[repr(C, align(64))]
struct BucketFilterAtomics {
    calls: AtomicU64,
    entries_scanned: AtomicU64,
    dispatched: AtomicU64,
}

static HIT_ATOMICS: BucketFilterAtomics = BucketFilterAtomics {
    calls: AtomicU64::new(0),
    entries_scanned: AtomicU64::new(0),
    dispatched: AtomicU64::new(0),
};

static FIRST_HIT_LOGGED: AtomicBool = AtomicBool::new(false);
static TLS_LAZY_INIT_ADDR: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LOCAL_SEEN: Cell<bool> = const { Cell::new(false) };
    static LOCAL_PENDING: Cell<(u32, u32, u32)> = const { Cell::new((0, 0, 0)) };
}

/// Stage-0 telemetry snapshot for filtered draw-bucket dispatch (`0x0013_9BB0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BucketFilterStats {
    pub calls: u64,
    pub entries_scanned: u64,
    pub dispatched: u64,
}

/// Returns current relaxed Stage-0 counters for `0x0013_9BB0`.
#[inline]
pub fn stats() -> BucketFilterStats {
    BucketFilterStats {
        calls: HIT_ATOMICS.calls.load(Relaxed),
        entries_scanned: HIT_ATOMICS.entries_scanned.load(Relaxed),
        dispatched: HIT_ATOMICS.dispatched.load(Relaxed),
    }
}

#[cold]
fn log_first_hit(pass_idx: u32, scanned: u32, dispatched: u32) {
    if !FIRST_HIT_LOGGED.swap(true, Relaxed) {
        tracing::info!(
            rva = format_args!("{:#x}", db::RVA),
            pass_idx,
            scanned,
            dispatched,
            "opt_w33 [#15 bucket_filter]: Stage-0 first hit confirmed"
        );
    }
}

#[inline(always)]
fn record_sample(pass_idx: u32, scanned: u32, dispatched: u32) {
    LOCAL_SEEN.with(|seen| {
        if !seen.get() {
            seen.set(true);
            HIT_ATOMICS.calls.fetch_add(1, Relaxed);
            HIT_ATOMICS
                .entries_scanned
                .fetch_add(u64::from(scanned), Relaxed);
            HIT_ATOMICS
                .dispatched
                .fetch_add(u64::from(dispatched), Relaxed);
            log_first_hit(pass_idx, scanned, dispatched);
        } else {
            LOCAL_PENDING.with(|pending| {
                let (c, sc, d) = pending.get();
                let nc = c.wrapping_add(1);
                let nsc = sc.wrapping_add(scanned);
                let nd = d.wrapping_add(dispatched);
                if nc >= HOT_COUNTER_BATCH {
                    pending.set((0, 0, 0));
                    HIT_ATOMICS.calls.fetch_add(u64::from(nc), Relaxed);
                    if nsc != 0 {
                        HIT_ATOMICS
                            .entries_scanned
                            .fetch_add(u64::from(nsc), Relaxed);
                    }
                    if nd != 0 {
                        HIT_ATOMICS.dispatched.fetch_add(u64::from(nd), Relaxed);
                    }
                } else {
                    pending.set((nc, nsc, nd));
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

pub(crate) type LazyTlsInitFn = unsafe extern "win64" fn();
pub(crate) type VCall50Fn = unsafe extern "win64" fn(*mut u8) -> u8;
pub(crate) type VCall30Fn = unsafe extern "win64" fn(*mut u8, *mut u8);
pub(crate) type FilterFn =
    unsafe extern "win64" fn(u32, u32, u32, u32, u32, f32, *mut u8, u32) -> u8;
pub(crate) type FlushFn = unsafe extern "win64" fn(u32, u32, u32, u32, u16, u16);

/// Exact match to retail jump table `0x0674_FBAC` (`pass_idx <= 7`) and case `1`
/// context-tag bitset (`0x0000_0030_0000_0001` shifted over `0x30..=0x55`).
#[inline(always)]
pub(crate) fn compute_reject_mask(base_mask: u32, pass_idx: u32, ctx_tag: u32) -> u32 {
    match pass_idx {
        0 => base_mask | 0x04,
        1 => {
            let in_low_range = ctx_tag.wrapping_sub(0x15) < 8;
            let hi_off = ctx_tag.wrapping_sub(0x30);
            let in_hi_set =
                hi_off <= 0x25 && ((0x0000_0030_0000_0001u64 >> hi_off) & 1) != 0;
            if in_low_range || in_hi_set {
                base_mask | 0x8000_0000
            } else {
                base_mask | 0x08
            }
        }
        2 => base_mask | 0x10,
        3 => base_mask | 0x20,
        6 => base_mask | 0x40,
        7 => base_mask | 0x80,
        _ => base_mask, // cases 4, 5, and > 7 leave reject_mask unchanged.
    }
}

/// Collapses retail's three redundant writes to `[state + 0x19]` into one byte
/// write preserving bits `6..=7` while updating bits `0..=4` and bit `5` (`w1e >> 14`).
#[inline(always)]
pub(crate) fn merge_state_19(old_19: u8, w1e: u16) -> u8 {
    (old_19 & 0xC0) | ((w1e as u8) & 0x1F) | (((w1e >> 9) as u8) & 0x20)
}

/// Exact match to `bextr(w1e, 0x0805)` gated by bit 13 (`0xFFFF` when bit 13 is 0).
#[inline(always)]
pub(crate) fn compute_state_1a(w1e: u16) -> u16 {
    if (w1e & (1 << 13)) != 0 {
        (w1e >> 5) & 0xFF
    } else {
        0xFFFF
    }
}

/// Bit-exact core implementation of retail `0x0013_9BB0`.
///
/// Returns `(entries_scanned, entries_dispatched)`.
///
/// # Safety
/// - `tls` must point to a valid title TLS block readable/writable at `+0x08`,
///   `+0x76C`, and `+0x10E8` (pointing to a struct readable at `+0x1C`).
/// - `bucket` must be readable at `+0x24` (`i32` count) and `+0x28` (entry array
///   pointer of 32-byte records); callbacks may reallocate `+0x28`, so it is
///   reloaded after every indirect call.
/// - `state` must satisfy retail's layout across `+0x00..+0x4D`, and non-null
///   entry objects must provide valid Win64 vtable slots `+0x30` and (when
///   `state+0x4C != 0`) `+0x50`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn bucket_filter_dispatch_core(
    tls: *mut u8,
    tls_lazy_init: LazyTlsInitFn,
    bucket: *mut u8,
    pass_idx: u32,
    arg2: u32,
    arg3: u32,
    arg4: u32,
    arg5: u32,
    state: *mut u8,
    arg7: u32,
) -> (u32, u32) {
    let prev_tls_flag = unsafe { tls.add(0x76C).cast::<u32>().read_unaligned() };
    unsafe { tls.add(0x76C).cast::<u32>().write_unaligned(1) };

    unsafe {
        state.add(0x20).cast::<u32>().write_unaligned(pass_idx);
        state.add(0x1C).cast::<u32>().write_unaligned(arg4);
        state.add(0x24).cast::<u32>().write_unaligned(arg2);
    }

    if unsafe { tls.add(0x08).read() } == 0 {
        unsafe { tls_lazy_init() };
    }
    let tls_ctx = unsafe { tls.add(0x10E8).cast::<*const u8>().read_unaligned() };
    let ctx_tag = unsafe { tls_ctx.add(0x1C).cast::<u32>().read_unaligned() };

    unsafe {
        state.add(0x10).cast::<u32>().write_unaligned(ctx_tag);
        state.add(0x14).cast::<u32>().write_unaligned(arg5);
        state.add(0x18).write(0xFF);
        state.add(0x2C).cast::<u32>().write_unaligned(arg3);
    }

    let base_mask = unsafe { state.add(0x40).cast::<u32>().read_unaligned() };
    let reject_mask = compute_reject_mask(base_mask, pass_idx, ctx_tag);

    let count = unsafe { bucket.add(0x24).cast::<i32>().read_unaligned() };
    let mut dispatched = 0u32;
    if count > 0 {
        let n = count as usize;
        let req_w12 = unsafe { state.add(0x48).cast::<u16>().read_unaligned() };
        let rej_w12 = unsafe { state.add(0x4A).cast::<u16>().read_unaligned() };
        let req_d14 = unsafe { state.add(0x44).cast::<u32>().read_unaligned() };
        let do_vcall50 = unsafe { state.add(0x4C).read() } != 0;
        let filter_raw = unsafe { state.cast::<usize>().read_unaligned() };
        let filter_cb: Option<FilterFn> = if filter_raw == 0 {
            None
        } else {
            Some(unsafe { std::mem::transmute::<usize, FilterFn>(filter_raw) })
        };
        let ctx_payload = unsafe { state.add(0x10) };

        let mut did_init_state28 = false;
        let mut prev_batch: u16 = 0;

        for i in 0..n {
            let off = i * 32;
            let mut entries = unsafe { bucket.add(0x28).cast::<*const u8>().read_unaligned() };
            if i + 1 < n {
                unsafe { prefetch_t0(entries.add(off + 32)) };
            }
            let entry = unsafe { entries.add(off) };
            let d14 = unsafe { entry.add(0x14).cast::<u32>().read_unaligned() };
            if ((!d14 & reject_mask) | (d14 & req_d14)) != 0 {
                continue;
            }
            let w12 = unsafe { entry.add(0x12).cast::<u16>().read_unaligned() };
            if ((!w12 & req_w12) | (w12 & rej_w12)) != 0 {
                continue;
            }
            let obj = unsafe { entry.add(0x08).cast::<*mut u8>().read_unaligned() };
            if obj.is_null() {
                continue;
            }

            // Strictly bounds-checked prefetch of the next matching object ahead of indirect calls.
            if i + 1 < n {
                let next = unsafe { entries.add(off + 32) };
                let nd14 = unsafe { next.add(0x14).cast::<u32>().read_unaligned() };
                if ((!nd14 & reject_mask) | (nd14 & req_d14)) == 0 {
                    let nw12 = unsafe { next.add(0x12).cast::<u16>().read_unaligned() };
                    if ((!nw12 & req_w12) | (nw12 & rej_w12)) == 0 {
                        let nobj = unsafe { next.add(0x08).cast::<*mut u8>().read_unaligned() };
                        if !nobj.is_null() {
                            unsafe { prefetch_t0(nobj.cast_const()) };
                        }
                    }
                }
            }

            // Retail initializes `[state + 0x28]` once on the first non-null filtered object
            // and marks `cl = 1` even if `vcall+0x50 < 4` or `filter_cb == 0`.
            if !did_init_state28 {
                let s24 = unsafe { state.add(0x24).cast::<u32>().read_unaligned() };
                let s20 = unsafe { state.add(0x20).read() };
                let lo = 1u32.wrapping_shl(u32::from(s20)) & 0xFF;
                let hi = (s24 << 8) & 0xFFFF;
                unsafe { state.add(0x28).cast::<u32>().write_unaligned(lo | hi) };
                did_init_state28 = true;
            }

            if do_vcall50 {
                let vtbl = unsafe { obj.cast::<*const usize>().read_unaligned() };
                let f50: VCall50Fn = unsafe {
                    std::mem::transmute::<usize, VCall50Fn>(vtbl.byte_add(0x50).read_unaligned())
                };
                let res = unsafe { f50(obj) };
                unsafe { state.add(0x18).write(res) };
                if res < 4 {
                    continue;
                }
                entries = unsafe { bucket.add(0x28).cast::<*const u8>().read_unaligned() };
            }

            let entry = unsafe { entries.add(off) };
            if let Some(filter) = filter_cb {
                let f_val = unsafe { entry.add(0x18).cast::<f32>().read_unaligned() };
                let w1e = unsafe { entry.add(0x1E).cast::<u16>().read_unaligned() };
                let bit_idx = u32::from(w1e & 0x1F).trailing_zeros(); // tzcnt(0) == 32
                let ok = unsafe {
                    filter(
                        pass_idx,
                        arg4,
                        arg5,
                        arg7,
                        bit_idx,
                        f_val,
                        obj,
                        u32::from(w12),
                    )
                };
                if ok == 0 {
                    continue;
                }
                entries = unsafe { bucket.add(0x28).cast::<*const u8>().read_unaligned() };
            }

            let mut entry = unsafe { entries.add(off) };
            let w1c_pre = unsafe { entry.add(0x1C).cast::<u16>().read_unaligned() };
            let cur_batch = w1c_pre & 0xFFFE;
            let flush_raw = unsafe { state.add(0x08).cast::<usize>().read_unaligned() };
            if flush_raw != 0 && prev_batch != cur_batch {
                let flush: FlushFn = unsafe { std::mem::transmute::<usize, FlushFn>(flush_raw) };
                unsafe { flush(pass_idx, arg4, arg5, arg7, prev_batch, cur_batch) };
                entries = unsafe { bucket.add(0x28).cast::<*const u8>().read_unaligned() };
                entry = unsafe { entries.add(off) };
            }

            let w1e = unsafe { entry.add(0x1E).cast::<u16>().read_unaligned() };
            let old_19 = unsafe { state.add(0x19).read() };
            unsafe {
                state.add(0x19).write(merge_state_19(old_19, w1e));
                state
                    .add(0x1A)
                    .cast::<u16>()
                    .write_unaligned(compute_state_1a(w1e));
            }

            let w1c = unsafe { entry.add(0x1C).cast::<u16>().read_unaligned() };
            unsafe {
                state.add(0x3C).write(((w1c >> 10) & 1) as u8);
                state.add(0x3D).write(((w1c >> 11) & 1) as u8);
                state.add(0x3E).write(u8::from((w1c & 0x0C) != 0));
            }

            let w10 = unsafe { entry.add(0x10).cast::<u16>().read_unaligned() };
            let lo5 = u32::from(w10 & 0x1F);
            let hi11 = u32::from(w10 >> 5);
            unsafe {
                state
                    .add(0x30)
                    .cast::<u32>()
                    .write_unaligned(if lo5 == 0x1F { u32::MAX } else { lo5 });
                state
                    .add(0x34)
                    .cast::<u32>()
                    .write_unaligned(if hi11 == 0x7FF { u32::MAX } else { hi11 });
            }

            let vtbl = unsafe { obj.cast::<*const usize>().read_unaligned() };
            let f30: VCall30Fn = unsafe {
                std::mem::transmute::<usize, VCall30Fn>(vtbl.byte_add(0x30).read_unaligned())
            };
            unsafe { f30(obj, ctx_payload) };

            prev_batch = cur_batch;
            dispatched = dispatched.wrapping_add(1);
        }

        let final_flush_raw = unsafe { state.add(0x08).cast::<usize>().read_unaligned() };
        if final_flush_raw != 0 && prev_batch != 0 {
            let flush: FlushFn =
                unsafe { std::mem::transmute::<usize, FlushFn>(final_flush_raw) };
            unsafe { flush(pass_idx, arg4, arg5, arg7, prev_batch, 0) };
        }
    }

    if prev_tls_flag != 1 {
        unsafe { tls.add(0x76C).cast::<u32>().write_unaligned(prev_tls_flag) };
    }
    (count.max(0) as u32, dispatched)
}

/// Win64 detour entry for retail filtered draw-bucket dispatch (`0x0013_9BB0`).
///
/// # Safety
/// Must only be invoked via the verified retail `0x0013_9BB0` detour after
/// [`install`] has populated `TLS_LAZY_INIT_ADDR`.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn recomp_bucket_filter_dispatch(
    bucket: *mut u8,
    pass_idx: u32,
    arg2: u32,
    arg3: u32,
    arg4: u32,
    arg5: u32,
    state: *mut u8,
    arg7: u32,
) {
    let tls = unsafe { super::sync::current_title_tls_block() };
    let init_addr = TLS_LAZY_INIT_ADDR.load(Relaxed);
    let init_fn: LazyTlsInitFn = unsafe { std::mem::transmute::<usize, LazyTlsInitFn>(init_addr) };
    let (scanned, dispatched) = unsafe {
        bucket_filter_dispatch_core(
            tls,
            init_fn,
            bucket,
            pass_idx,
            arg2,
            arg3,
            arg4,
            arg5,
            state,
            arg7,
        )
    };
    record_sample(pass_idx, scanned, dispatched);
}

/// Installs the BOLT-safe verified detour for retail `0x0013_9BB0` into `pool`
/// (before `pool.seal()`).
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
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mask = db::PROLOGUE_MASK;
    let needed = larp_titledb::mask_byte_len(mask);
    if needed < 5 || base == 0 || db::RVA.checked_add(needed).is_none_or(|end| end > size) {
        tracing::warn!(
            offset = format_args!("{:#x}", db::RVA),
            "opt_w33 [#15 bucket_filter]: image too short or bad mask"
        );
        return 0;
    }

    TLS_LAZY_INIT_ADDR.store(resolve_rva(base, db::TLS_LAZY_INIT_RVA), Relaxed);

    let at = resolve_rva(base, db::RVA);
    let live = unsafe { std::slice::from_raw_parts(at as *const u8, needed) };
    let bolt_dest = if larp_titledb::verify_prologue_bytes(
        "bucket_filter_dispatch",
        live,
        mask,
        None,
    )
    .is_ok()
    {
        None
    } else if let Some(dest) =
        unsafe { larp_titledb::TitleDb::follow_bolt_trampoline(base, size, at, needed) }
    {
        let relocated = unsafe { std::slice::from_raw_parts(dest as *const u8, needed) };
        if larp_titledb::verify_prologue_bytes("bucket_filter_dispatch", relocated, mask, None)
            .is_ok()
        {
            Some(dest)
        } else {
            tracing::warn!(
                offset = format_args!("{:#x}", db::RVA),
                "opt_w33 [#15 bucket_filter]: BOLT target prologue differs, skipped"
            );
            return 0;
        }
    } else {
        tracing::warn!(
            offset = format_args!("{:#x}", db::RVA),
            "opt_w33 [#15 bucket_filter]: prologue differs, skipped"
        );
        return 0;
    };

    let replacement = recomp_bucket_filter_dispatch as *const () as usize;
    let Some(stub_addr) = pool.emit_tail_jump(replacement) else {
        tracing::warn!(
            offset = format_args!("{:#x}", db::RVA),
            "opt_w33 [#15 bucket_filter]: no room in detour pool"
        );
        return 0;
    };
    let Some(jump_at) = super::rel32_jump(at, stub_addr) else {
        tracing::warn!(
            offset = format_args!("{:#x}", db::RVA),
            "opt_w33 [#15 bucket_filter]: detour stub out of rel32 reach"
        );
        return 0;
    };

    let write_jump = |dst: usize, bytes: &[u8; 5]| -> Result<(), &'static str> {
        let mut old = 0u32;
        if !unsafe {
            larp_loader::protect_for_patch(dst, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old)
        } {
            return Err("VirtualProtect RWX failed");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
            larp_loader::restore_after_patch(dst, bytes.len(), old);
            FlushInstructionCache(GetCurrentProcess(), dst as *const _, bytes.len());
        }
        Ok(())
    };

    if let Some(dest) = bolt_dest {
        let Some(jump_dest) = super::rel32_jump(dest, stub_addr) else {
            tracing::warn!(
                offset = format_args!("{:#x}", db::RVA),
                "opt_w33 [#15 bucket_filter]: BOLT .texthot target out of rel32 reach"
            );
            return 0;
        };
        if let Err(why) = write_jump(dest, &jump_dest) {
            tracing::warn!(
                offset = format_args!("{:#x}", db::RVA),
                why,
                "opt_w33 [#15 bucket_filter]: BOLT target jump write failed"
            );
            return 0;
        }
    }

    match write_jump(at, &jump_at) {
        Ok(()) => {
            tracing::info!(
                offset = format_args!("{:#x}", db::RVA),
                bolt_followed = bolt_dest.is_some(),
                "opt_w33 [#15 bucket_filter]: verified 26B prologue OK; detour active"
            );
            1
        }
        Err(why) => {
            tracing::warn!(
                offset = format_args!("{:#x}", db::RVA),
                why,
                "opt_w33 [#15 bucket_filter]: detour jump write failed"
            );
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicPtr;

    #[test]
    fn compute_reject_mask_matches_all_jump_table_cases_and_ctx_tag_bitset() {
        let base = 0x100u32;
        assert_eq!(compute_reject_mask(base, 0, 0), base | 0x04);
        assert_eq!(compute_reject_mask(base, 2, 0), base | 0x10);
        assert_eq!(compute_reject_mask(base, 3, 0), base | 0x20);
        assert_eq!(compute_reject_mask(base, 4, 0), base);
        assert_eq!(compute_reject_mask(base, 5, 0), base);
        assert_eq!(compute_reject_mask(base, 6, 0), base | 0x40);
        assert_eq!(compute_reject_mask(base, 7, 0), base | 0x80);
        assert_eq!(compute_reject_mask(base, 8, 0), base);
        assert_eq!(compute_reject_mask(base, 99, 0), base);

        // Case 1: 0x15..=0x1C and {0x30, 0x54, 0x55} set bit 31; everything else sets 0x08.
        for tag in 0..=0x60u32 {
            let expected = if (0x15..=0x1C).contains(&tag) || matches!(tag, 0x30 | 0x54 | 0x55) {
                base | 0x8000_0000
            } else {
                base | 0x08
            };
            assert_eq!(compute_reject_mask(base, 1, tag), expected, "tag={tag:#x}");
        }
    }

    #[test]
    fn merge_state_19_and_compute_state_1a_match_retail_bitfields() {
        // Preserves bits 6..=7 of old_19, replaces bits 0..=4 with w1e[0..=4], bit 5 with w1e[14].
        assert_eq!(merge_state_19(0b1110_0101, 0b0000_0000_0000_1010), 0b1100_1010);
        assert_eq!(merge_state_19(0b1000_0000, (1 << 14) | 0x15), 0b1011_0101);
        assert_eq!(merge_state_19(0b0101_1111, 0xFFFF), 0b0111_1111);
        assert_eq!(merge_state_19(0b0011_1111, 0x0000), 0b0000_0000);

        // Bit 13 clear -> 0xFFFF sentinel; bit 13 set -> (w1e >> 5) & 0xFF.
        assert_eq!(compute_state_1a(0x1FFE), 0xFFFF);
        assert_eq!(compute_state_1a((1 << 13) | (0xAB << 5)), 0xAB);
        assert_eq!(compute_state_1a(0xFFFF), 0xFF);
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct MockEntry {
        _pad0: u64,
        obj: usize,
        w10: u16,
        w12: u16,
        d14: u32,
        f18: f32,
        w1c: u16,
        w1e: u16,
    }

    struct MockRecorder {
        events: Mutex<Vec<String>>,
        bucket_ptr: *mut u8,
        reallocated_entries: AtomicPtr<MockEntry>,
    }

    #[repr(C)]
    struct MockVtable {
        _slots: [usize; 6], // +0x00..+0x2F
        vcall30: usize,     // +0x30
        _slots2: [usize; 3],
        vcall50: usize, // +0x50
    }

    #[repr(C)]
    struct MockObj {
        vtable: *const MockVtable,
        recorder: *const MockRecorder,
        id: u32,
        v50_ret: u8,
    }

    thread_local! {
        static TEST_REC: Cell<usize> = const { Cell::new(0) };
        static LAZY_CALLS: Cell<u32> = const { Cell::new(0) };
    }

    unsafe extern "win64" fn mock_lazy_init() {
        LAZY_CALLS.with(|c| c.set(c.get() + 1));
    }

    unsafe extern "win64" fn mock_vcall50(obj: *mut u8) -> u8 {
        let o = unsafe { &*obj.cast::<MockObj>() };
        let rec = unsafe { &*o.recorder };
        rec.events
            .lock()
            .unwrap()
            .push(format!("v50:id={}:ret={}", o.id, o.v50_ret));
        // Simulate indirect call mutating `bucket+0x28` to a relocated entry buffer.
        let reloc = o.recorder;
        let reloc_ptr = unsafe { (*reloc).reallocated_entries.load(Relaxed) };
        if !reloc_ptr.is_null() {
            unsafe {
                rec.bucket_ptr
                    .add(0x28)
                    .cast::<*const MockEntry>()
                    .write_unaligned(reloc_ptr.cast_const());
            }
        }
        o.v50_ret
    }

    unsafe extern "win64" fn mock_vcall30(obj: *mut u8, payload: *mut u8) {
        let o = unsafe { &*obj.cast::<MockObj>() };
        let rec = unsafe { &*o.recorder };
        let s19 = unsafe { payload.add(0x09).read() };
        let s1a = unsafe { payload.add(0x0A).cast::<u16>().read_unaligned() };
        let s30 = unsafe { payload.add(0x20).cast::<u32>().read_unaligned() };
        let s34 = unsafe { payload.add(0x24).cast::<u32>().read_unaligned() };
        let s3c = unsafe { payload.add(0x2C).read() };
        let s3d = unsafe { payload.add(0x2D).read() };
        let s3e = unsafe { payload.add(0x2E).read() };
        rec.events.lock().unwrap().push(format!(
            "v30:id={}:s19={s19:#x}:s1a={s1a:#x}:s30={s30:#x}:s34={s34:#x}:f={s3c}{s3d}{s3e}",
            o.id
        ));
    }

    unsafe extern "win64" fn mock_filter(
        pass_idx: u32,
        a4: u32,
        a5: u32,
        a7: u32,
        tzcnt_bits: u32,
        fval: f32,
        obj: *mut u8,
        w12: u32,
    ) -> u8 {
        let o = unsafe { &*obj.cast::<MockObj>() };
        let rec = unsafe { &*o.recorder };
        rec.events.lock().unwrap().push(format!(
            "flt:id={}:p={pass_idx}:a={a4},{a5},{a7}:tz={tzcnt_bits}:f={fval:.1}:w12={w12:#x}",
            o.id
        ));
        u8::from(o.id != 2)
    }

    unsafe extern "win64" fn mock_flush(
        pass_idx: u32,
        a4: u32,
        a5: u32,
        a7: u32,
        prev_batch: u16,
        cur_batch: u16,
    ) {
        let rec_ptr = TEST_REC.with(Cell::get) as *const MockRecorder;
        let rec = unsafe { &*rec_ptr };
        rec.events.lock().unwrap().push(format!(
            "fls:p={pass_idx}:a={a4},{a5},{a7}:{prev_batch:#x}->{cur_batch:#x}"
        ));
    }

    #[test]
    fn bucket_filter_dispatch_preserves_tls_reload_tzcnt_flush_and_bitfields() {
        assert_eq!(std::mem::size_of::<MockEntry>(), 32);
        assert_eq!(std::mem::offset_of!(MockVtable, vcall30), 0x30);
        assert_eq!(std::mem::offset_of!(MockVtable, vcall50), 0x50);

        let vt = MockVtable {
            _slots: [0; 6],
            vcall30: mock_vcall30 as *const () as usize,
            _slots2: [0; 3],
            vcall50: mock_vcall50 as *const () as usize,
        };

        let mut tls_ctx = [0u8; 0x20];
        tls_ctx[0x1C..0x20].copy_from_slice(&0x15u32.to_le_bytes()); // case 1 -> bit 31
        let mut tls = vec![0u8; 0x1100];
        tls[0x08] = 0; // triggers lazy init once
        tls[0x76C..0x770].copy_from_slice(&7u32.to_le_bytes());
        let ctx_addr = tls_ctx.as_ptr() as usize;
        tls[0x10E8..0x10F0].copy_from_slice(&ctx_addr.to_le_bytes());

        let mut bucket = [0u8; 0x40];
        let rec = MockRecorder {
            events: Mutex::new(Vec::new()),
            bucket_ptr: bucket.as_mut_ptr(),
            reallocated_entries: AtomicPtr::new(std::ptr::null_mut()),
        };
        let obj1 = MockObj { vtable: &vt, recorder: &rec, id: 1, v50_ret: 3 }; // < 4 skips
        let obj2 = MockObj { vtable: &vt, recorder: &rec, id: 2, v50_ret: 4 }; // filter returns 0
        let obj3 = MockObj { vtable: &vt, recorder: &rec, id: 3, v50_ret: 5 }; // dispatches batch 0x0c14
        let obj4 = MockObj { vtable: &vt, recorder: &rec, id: 4, v50_ret: 6 }; // dispatches batch 0x20

        let entries = [
            // Rejected by d14 (missing bit 31 required by pass_idx=1 & ctx_tag=0x15).
            MockEntry { obj: &obj1 as *const _ as usize, d14: 0, ..MockEntry::default() },
            // Passes filters, but vcall50 returns 3 -> skipped (still sets state+0x28 once!).
            MockEntry { obj: &obj1 as *const _ as usize, d14: 0x8000_0000, ..MockEntry::default() },
            // Passes vcall50, rejected by filter_cb (id=2). w1e&0x1F == 0 -> tzcnt(0) == 32.
            MockEntry {
                obj: &obj2 as *const _ as usize,
                d14: 0x8000_0000,
                f18: 2.5,
                w1e: 0,
                ..MockEntry::default()
            },
            // Dispatched (id=3): w10 = (0x1F | (0x7FF << 5)) -> s30=MAX, s34=MAX;
            // w1c = 0x0011 | (1<<10) | (1<<11) | 0x04 = 0x0C15 -> batch=0x0C14, flags=111;
            // w1e = (1<<14) | (1<<13) | (0x34<<5) | 0x04 -> tz=2, s19=(0xC0|0x20|0x04)=0xE4, s1a=0x34
            // (overridden to 0x35 in `relocated` to prove reload after vcall50!).
            MockEntry {
                obj: &obj3 as *const _ as usize,
                d14: 0x8000_0000,
                w10: 0xFFFF,
                w1c: 0x0011 | (1 << 10) | (1 << 11) | 0x04,
                w1e: (1 << 14) | (1 << 13) | (0x34 << 5) | 0x04,
                f18: 1.0,
                w12: 0x0003,
                ..MockEntry::default()
            },
            // Dispatched (id=4): triggers batch flush 0x0c14 -> 0x20 and sentinel s1a=0xFFFF.
            MockEntry {
                obj: &obj4 as *const _ as usize,
                d14: 0x8000_0000,
                w10: 0x0007 | (0x0123 << 5),
                w1c: 0x0020,
                w1e: 0x0008, // tz=3, bit 13 clear -> 0xFFFF, bit 14 clear -> s19=(0xC0|0x08)=0xC8
                f18: 4.0,
                w12: 0x0003,
                ..MockEntry::default()
            },
        ];

        // Relocated copy modifies index 3's w1e so reading s1a=0x35 proves `bucket+0x28` reload.
        let mut relocated = entries;
        relocated[3].w1e = (1 << 14) | (1 << 13) | (0x35 << 5) | 0x04;
        rec.reallocated_entries
            .store(relocated.as_mut_ptr(), Relaxed);

        bucket[0x24..0x28].copy_from_slice(&(entries.len() as i32).to_le_bytes());
        let ent_ptr = entries.as_ptr() as usize;
        bucket[0x28..0x30].copy_from_slice(&ent_ptr.to_le_bytes());

        let mut state = [0u8; 0x50];
        let flt_ptr = mock_filter as *const () as usize;
        let fls_ptr = mock_flush as *const () as usize;
        state[0x00..0x08].copy_from_slice(&flt_ptr.to_le_bytes());
        state[0x08..0x10].copy_from_slice(&fls_ptr.to_le_bytes());
        state[0x19] = 0b1100_0000; // bits 6..=7 must be preserved
        state[0x4C] = 1; // enable vcall50

        TEST_REC.with(|t| t.set((&rec as *const MockRecorder) as usize));
        LAZY_CALLS.with(|c| c.set(0));

        let (scanned, dispatched) = unsafe {
            bucket_filter_dispatch_core(
                tls.as_mut_ptr(),
                mock_lazy_init,
                bucket.as_mut_ptr(),
                1,
                0x00AB,
                0x55,
                11,
                22,
                state.as_mut_ptr(),
                33,
            )
        };

        assert_eq!(scanned, 5);
        assert_eq!(dispatched, 2);
        assert_eq!(LAZY_CALLS.with(Cell::get), 1);
        // `tls+0x76c` restored to original 7.
        assert_eq!(u32::from_le_bytes(tls[0x76C..0x770].try_into().unwrap()), 7);
        // `state+0x28` initialized once: ((0xAB << 8) & 0xFFFF) | (1 << 1) = 0xAB02.
        assert_eq!(u32::from_le_bytes(state[0x28..0x2C].try_into().unwrap()), 0xAB02);

        let events = rec.events.lock().unwrap();
        assert_eq!(
            *events,
            vec![
                "v50:id=1:ret=3",
                "v50:id=2:ret=4",
                "flt:id=2:p=1:a=11,22,33:tz=32:f=2.5:w12=0x0",
                "v50:id=3:ret=5",
                "flt:id=3:p=1:a=11,22,33:tz=2:f=1.0:w12=0x3",
                "fls:p=1:a=11,22,33:0x0->0xc14",
                // s1a=0x35 (NOT 0x34) proves `bucket+0x28` was reloaded after vcall50!
                "v30:id=3:s19=0xe4:s1a=0x35:s30=0xffffffff:s34=0xffffffff:f=111",
                "v50:id=4:ret=6",
                "flt:id=4:p=1:a=11,22,33:tz=3:f=4.0:w12=0x3",
                "fls:p=1:a=11,22,33:0xc14->0x20",
                "v30:id=4:s19=0xc8:s1a=0xffff:s30=0x7:s34=0x123:f=000",
                "fls:p=1:a=11,22,33:0x20->0x0",
            ]
        );
    }

    #[test]
    fn bucket_filter_dispatch_skips_final_flush_when_prev_batch_zero_or_empty() {
        let vt = MockVtable {
            _slots: [0; 6],
            vcall30: mock_vcall30 as *const () as usize,
            _slots2: [0; 3],
            vcall50: mock_vcall50 as *const () as usize,
        };
        let tls_ctx = [0u8; 0x20];
        let mut tls = vec![0u8; 0x1100];
        tls[0x08] = 1; // already initialized
        tls[0x76C..0x770].copy_from_slice(&1u32.to_le_bytes());
        let ctx_addr = tls_ctx.as_ptr() as usize;
        tls[0x10E8..0x10F0].copy_from_slice(&ctx_addr.to_le_bytes());

        let mut bucket = [0u8; 0x40];
        let rec = MockRecorder {
            events: Mutex::new(Vec::new()),
            bucket_ptr: bucket.as_mut_ptr(),
            reallocated_entries: AtomicPtr::new(std::ptr::null_mut()),
        };
        let obj = MockObj { vtable: &vt, recorder: &rec, id: 9, v50_ret: 4 };
        let entries = [MockEntry {
            obj: &obj as *const _ as usize,
            w1c: 0x0001, // masked with 0xFFFE == 0 -> prev_batch stays 0
            ..MockEntry::default()
        }];

        let mut state = [0u8; 0x50];
        let fls_ptr = mock_flush as *const () as usize;
        state[0x08..0x10].copy_from_slice(&fls_ptr.to_le_bytes());
        TEST_REC.with(|t| t.set((&rec as *const MockRecorder) as usize));

        // Non-empty with batch 0: dispatches vcall30, NO flush calls.
        bucket[0x24..0x28].copy_from_slice(&1i32.to_le_bytes());
        let ent_ptr = entries.as_ptr() as usize;
        bucket[0x28..0x30].copy_from_slice(&ent_ptr.to_le_bytes());
        let (scanned, dispatched) = unsafe {
            bucket_filter_dispatch_core(
                tls.as_mut_ptr(),
                mock_lazy_init,
                bucket.as_mut_ptr(),
                4,
                0,
                0,
                0,
                0,
                state.as_mut_ptr(),
                0,
            )
        };
        assert_eq!((scanned, dispatched), (1, 1));
        assert!(rec.events.lock().unwrap().iter().all(|e| !e.starts_with("fls:")));

        // Empty bucket (count == 0): zero events, zero flushes.
        rec.events.lock().unwrap().clear();
        bucket[0x24..0x28].copy_from_slice(&0i32.to_le_bytes());
        let (scanned0, dispatched0) = unsafe {
            bucket_filter_dispatch_core(
                tls.as_mut_ptr(),
                mock_lazy_init,
                bucket.as_mut_ptr(),
                4,
                0,
                0,
                0,
                0,
                state.as_mut_ptr(),
                0,
            )
        };
        assert_eq!((scanned0, dispatched0), (0, 0));
        assert!(rec.events.lock().unwrap().is_empty());
    }
}
