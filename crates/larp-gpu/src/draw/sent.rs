//! Cached host root-argument state (`Sent`), inline root-constant diffing,
//! and root rebind/spill helpers.

use super::*;

/// D3D12 root signatures have at most 64 DWORDs, so root parameter indices are < 64.
pub(super) const SENT_INLINE: usize = 64;
/// Compact 4-slot keyed inline root-constant history per bind point (idea adapted
/// from `01-vodka` `9ac7af7`), covering any root constant parameter index (`param < 255`,
/// e.g. `GlobalCompute` param 14 and `GlobalMesh`/`GlobalVs` params 7–8) up to 24 dwords
/// in just 800 bytes total inside `State` (zero nested `Vec<Vec<u32>>` pointer chases).
pub(super) const SENT_CONST_SLOTS: usize = 4;
pub(super) const SENT_WORDS_INLINE: usize = 24;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct InlineConst {
    pub(super) words: [u32; SENT_WORDS_INLINE],
    pub(super) param: u8,
    pub(super) len: u8,
}

impl Default for InlineConst {
    fn default() -> Self {
        Self { param: u8::MAX, len: 0, words: [0; SENT_WORDS_INLINE] }
    }
}

/// Cache-dense root argument tracker: 64-byte `kinds` arrays (one cache line
/// per bind point) let `Sent::begin` clear in one SIMD store and `Sent::set`
/// check/update `(kind, value)` without striding over `Vec<u32>` constant blocks.
#[repr(C, align(64))]
pub(super) struct Sent {
    /// When `mdei_capture_active` is true, intercepts `set_srv`/`set_table`/
    /// `set`/`constants`/`begin` into the inline `mdei_capture` buffer without
    /// zeroing `words` or mutating `Sent` / `list.list`.
    pub(super) mdei_capture_active: bool,
    pub(super) root_arg_range: bool,
    pub(super) const_used: [u8; 2],
    pub(super) kinds: [[u8; SENT_INLINE]; 2],
    /// Direct O(1) map from inline root param (`p < SENT_INLINE`) to slot in
    /// `inline_consts` (`u8::MAX` = unmapped), eliminating the 4-slot search loop.
    pub(super) const_slot: [[u8; SENT_INLINE]; 2],
    pub(super) values: [[u64; SENT_INLINE]; 2],
    pub(super) inline_consts: [[InlineConst; SENT_CONST_SLOTS]; 2],
    pub(super) extra: [Vec<(u8, u64)>; 2],
    pub(super) words: [Vec<Vec<u32>>; 2],
    /// Last `barriers::cbv_write_barrier_epoch()` observed per bind point (`0=gfx, 1=cmp`).
    pub(super) cbv_epoch: [u64; 2],
    /// Root descriptor slots (`param < 64`) modified by MDEI `ExecuteIndirect(N)` and
    /// cleared from `kinds[c]` (so subsequent shaders using `param` always rebind fresh),
    /// while preserving `draws[n - 1]`'s live GPU VA in `values[c][p]`. When a writable
    /// barrier occurs before `Set*RootSignature` or a rebind of `param`, `rebind_cbvs_cold`
    /// rebinds these hardware-live CBV/SRV/UAV slots so subsequent draws/dispatches never
    /// observe undefined bindings or emit `id=1003`.
    pub(super) mdei_clobbered_cbv: [u64; 2],
    pub(super) mdei_clobbered_srv: [u64; 2],
    pub(super) mdei_clobbered_uav: [u64; 2],
    pub(super) mdei_capture: MdeiRootCapture,
}

impl Default for Sent {
    fn default() -> Self {
        Self {
            kinds: [[0; SENT_INLINE]; 2],
            const_slot: [[u8::MAX; SENT_INLINE]; 2],
            const_used: [0; 2],
            root_arg_range: root_arg_range_enabled(),
            values: [[0; SENT_INLINE]; 2],
            extra: Default::default(),
            inline_consts: [[InlineConst::default(); SENT_CONST_SLOTS]; 2],
            words: Default::default(),
            cbv_epoch: [0; 2],
            mdei_clobbered_cbv: [0; 2],
            mdei_clobbered_srv: [0; 2],
            mdei_clobbered_uav: [0; 2],
            mdei_capture_active: false,
            mdei_capture: MdeiRootCapture::default(),
        }
    }
}

/// Default ON (`LARP_ROOT_ARG_RANGE=0` disables): writes only the changed
/// `[first..last]` dword span in `Set*Root32BitConstants` instead of
/// re-emitting the entire root-constant block on every draw.
#[inline(always)]
pub(super) fn root_arg_range_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = !std::env::var("LARP_ROOT_ARG_RANGE").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(on, "draw: root-constant delta-range emission (LARP_ROOT_ARG_RANGE)");
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

const _: () = {
    assert!(std::mem::size_of::<InlineConst>() == 128);
    assert!(std::mem::align_of::<InlineConst>() == 64);
    assert!(std::mem::offset_of!(InlineConst, words) == 0);
    assert!(std::mem::align_of::<Sent>() == 64);
    assert!(std::mem::offset_of!(Sent, kinds) == 4);
    assert!(std::mem::offset_of!(Sent, inline_consts) % 64 == 0);
};

/// Fused diff-and-update for a 64-byte-aligned [`InlineConst`] (`src.len() <= SENT_WORDS_INLINE`):
/// loads `src` once, returns the minimal changed `[start, end)` span matching
/// [`constant_diff_span`], and writes the already-loaded registers back into `ic.words[..len]`
/// without re-loading `src`. Uses 16-byte SSE2 tails for `9..=12` and `17..=20` so
/// 8/12/16/20/24-dword blocks perform strictly non-overlapping aligned accesses with
/// zero 64-byte cache-line splits.
#[inline]
pub(super) fn diff_and_update_inline_const(ic: &mut InlineConst, src: &[u32]) -> Option<(usize, usize)> {
    let len = src.len();
    debug_assert!(len <= SENT_WORDS_INLINE);
    if len == 0 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let dp = ic.words.as_mut_ptr();
        let sp = src.as_ptr();
        if len >= 8 {
            // SAFETY: `InlineConst` is 64-byte aligned with `words` at offset 0 (`24` `u32`s),
            // and `8 <= len <= 24` keeps every load/store strictly within `[0, len)`.
            let mask: u32 = unsafe {
                let a0 = _mm256_load_si256(dp.cast());
                let b0 = _mm256_loadu_si256(sp.cast());
                let d0 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a0, b0))) as u32)) & 0xFF;
                if len == 8 {
                    if d0 == 0 {
                        return None;
                    }
                    _mm256_store_si256(dp.cast(), b0);
                    d0
                } else if len <= 12 {
                    let tail = len - 4;
                    let a1 = _mm_loadu_si128(dp.add(tail).cast());
                    let b1 = _mm_loadu_si128(sp.add(tail).cast());
                    let d1 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a1, b1))) as u32)) & 0xF;
                    let m = d0 | (d1 << tail);
                    if m == 0 {
                        return None;
                    }
                    _mm256_store_si256(dp.cast(), b0);
                    _mm_storeu_si128(dp.add(tail).cast(), b1);
                    m
                } else if len <= 16 {
                    let tail = len - 8;
                    let a1 = _mm256_loadu_si256(dp.add(tail).cast());
                    let b1 = _mm256_loadu_si256(sp.add(tail).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))) as u32)) & 0xFF;
                    let m = d0 | (d1 << tail);
                    if m == 0 {
                        return None;
                    }
                    _mm256_store_si256(dp.cast(), b0);
                    _mm256_storeu_si256(dp.add(tail).cast(), b1);
                    m
                } else if len <= 20 {
                    let tail = len - 4;
                    let a1 = _mm256_load_si256(dp.add(8).cast());
                    let b1 = _mm256_loadu_si256(sp.add(8).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))) as u32)) & 0xFF;
                    let a2 = _mm_loadu_si128(dp.add(tail).cast());
                    let b2 = _mm_loadu_si128(sp.add(tail).cast());
                    let d2 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a2, b2))) as u32)) & 0xF;
                    let m = d0 | (d1 << 8) | (d2 << tail);
                    if m == 0 {
                        return None;
                    }
                    _mm256_store_si256(dp.cast(), b0);
                    _mm256_store_si256(dp.add(8).cast(), b1);
                    _mm_storeu_si128(dp.add(tail).cast(), b2);
                    m
                } else {
                    let tail = len - 8;
                    let a1 = _mm256_load_si256(dp.add(8).cast());
                    let b1 = _mm256_loadu_si256(sp.add(8).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))) as u32)) & 0xFF;
                    let a2 = _mm256_loadu_si256(dp.add(tail).cast());
                    let b2 = _mm256_loadu_si256(sp.add(tail).cast());
                    let d2 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a2, b2))) as u32)) & 0xFF;
                    let m = d0 | (d1 << 8) | (d2 << tail);
                    if m == 0 {
                        return None;
                    }
                    _mm256_store_si256(dp.cast(), b0);
                    _mm256_store_si256(dp.add(8).cast(), b1);
                    _mm256_storeu_si256(dp.add(tail).cast(), b2);
                    m
                }
            };
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
        if len >= 4 {
            // SAFETY: `dp` is 32-byte aligned and `4 <= len < 8` keeps both 16B ops inside `[0, len)`.
            let mask: u32 = unsafe {
                let a0 = _mm_load_si128(dp.cast());
                let b0 = _mm_loadu_si128(sp.cast());
                let d0 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a0, b0))) as u32)) & 0xF;
                if len == 4 {
                    if d0 == 0 {
                        return None;
                    }
                    _mm_store_si128(dp.cast(), b0);
                    d0
                } else {
                    let tail = len - 4;
                    let a1 = _mm_loadu_si128(dp.add(tail).cast());
                    let b1 = _mm_loadu_si128(sp.add(tail).cast());
                    let d1 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a1, b1))) as u32)) & 0xF;
                    let m = d0 | (d1 << tail);
                    if m == 0 {
                        return None;
                    }
                    _mm_store_si128(dp.cast(), b0);
                    _mm_storeu_si128(dp.add(tail).cast(), b1);
                    m
                }
            };
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
        let mut mask = 0u32;
        for i in 0..len {
            // SAFETY: `i < len <= SENT_WORDS_INLINE`.
            unsafe {
                let v = *sp.add(i);
                if *dp.add(i) != v {
                    *dp.add(i) = v;
                    mask |= 1u32 << i;
                }
            }
        }
        if mask == 0 {
            return None;
        }
        return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let (start, end) = constant_diff_span(&ic.words[..len], src)?;
        // SAFETY: `start < end <= len <= SENT_WORDS_INLINE`, non-overlapping.
        unsafe { copy_u32_inline(src.as_ptr().add(start), ic.words.as_mut_ptr().add(start), end - start) };
        Some((start, end))
    }
}

/// Returns `Some((start, end))` for the minimal differing slice `old[start..end]`
/// vs `new[start..end]` when lengths match, or `None` when identical.
/// For inline lengths (`len <= 24`, covering ~100% of root constants), uses
/// branchless overlapping SIMD diff masks + `tzcnt`/`lzcnt` with zero loops.
#[inline]
pub(super) fn constant_diff_span(old: &[u32], new: &[u32]) -> Option<(usize, usize)> {
    debug_assert_eq!(old.len(), new.len());
    let len = new.len();
    if len == 0 {
        return None;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        let op = old.as_ptr();
        let np = new.as_ptr();
        if len >= 8 && len <= 24 {
            // SAFETY: `8 <= len <= 24` ensures every load stays within `[0, len)`.
            let mask: u32 = unsafe {
                let d0 = {
                    let a = _mm256_loadu_si256(op.cast());
                    let b = _mm256_loadu_si256(np.cast());
                    (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32)) & 0xFF
                };
                if len == 8 {
                    d0
                } else if len <= 12 {
                    let tail_off = len - 4;
                    let a = _mm_loadu_si128(op.add(tail_off).cast());
                    let b = _mm_loadu_si128(np.add(tail_off).cast());
                    let d1 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b))) as u32)) & 0xF;
                    d0 | (d1 << tail_off)
                } else if len <= 16 {
                    let tail_off = len - 8;
                    let a = _mm256_loadu_si256(op.add(tail_off).cast());
                    let b = _mm256_loadu_si256(np.add(tail_off).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32)) & 0xFF;
                    d0 | (d1 << tail_off)
                } else if len <= 20 {
                    let tail_off = len - 4;
                    let a1 = _mm256_loadu_si256(op.add(8).cast());
                    let b1 = _mm256_loadu_si256(np.add(8).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))) as u32)) & 0xFF;
                    let a2 = _mm_loadu_si128(op.add(tail_off).cast());
                    let b2 = _mm_loadu_si128(np.add(tail_off).cast());
                    let d2 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a2, b2))) as u32)) & 0xF;
                    d0 | (d1 << 8) | (d2 << tail_off)
                } else {
                    let tail_off = len - 8;
                    let a1 = _mm256_loadu_si256(op.add(8).cast());
                    let b1 = _mm256_loadu_si256(np.add(8).cast());
                    let d1 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))) as u32)) & 0xFF;
                    let a2 = _mm256_loadu_si256(op.add(tail_off).cast());
                    let b2 = _mm256_loadu_si256(np.add(tail_off).cast());
                    let d2 = (!(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a2, b2))) as u32)) & 0xFF;
                    d0 | (d1 << 8) | (d2 << tail_off)
                }
            };
            if mask == 0 {
                return None;
            }
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
        if len >= 4 && len < 8 {
            // SAFETY: `4 <= len < 8` ensures both 16-byte SSE2 loads stay in bounds.
            let mask: u32 = unsafe {
                let d0 = {
                    let a = _mm_loadu_si128(op.cast());
                    let b = _mm_loadu_si128(np.cast());
                    (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b))) as u32)) & 0xF
                };
                if len == 4 {
                    d0
                } else {
                    let tail_off = len - 4;
                    let a = _mm_loadu_si128(op.add(tail_off).cast());
                    let b = _mm_loadu_si128(np.add(tail_off).cast());
                    let d1 = (!(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, b))) as u32)) & 0xF;
                    d0 | (d1 << tail_off)
                }
            };
            if mask == 0 {
                return None;
            }
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
        if len < 4 {
            let mut mask = 0u32;
            for i in 0..len {
                // SAFETY: `i < len`.
                if unsafe { *op.add(i) != *np.add(i) } {
                    mask |= 1u32 << i;
                }
            }
            if mask == 0 {
                return None;
            }
            return Some((mask.trailing_zeros() as usize, 32 - mask.leading_zeros() as usize));
        }
    }
    constant_diff_span_long(old, new)
}

#[cold]
#[inline(never)]
pub(super) fn constant_diff_span_long(old: &[u32], new: &[u32]) -> Option<(usize, usize)> {
    let len = new.len();
    let mut start = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        while start + 8 <= len {
            // SAFETY: `start + 8 <= len` guarantees 32 readable bytes in both slices.
            let eq = unsafe {
                let a = _mm256_loadu_si256(old.as_ptr().add(start).cast());
                let b = _mm256_loadu_si256(new.as_ptr().add(start).cast());
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32
            };
            let diff = (!eq) & 0xFF;
            if diff != 0 {
                start += diff.trailing_zeros() as usize;
                break;
            }
            start += 8;
        }
    }
    while start + 2 <= len {
        // SAFETY: `start + 2 <= len` guarantees 8 readable bytes in both slices.
        let (a, b) = unsafe {
            (
                old.as_ptr().add(start).cast::<u64>().read_unaligned(),
                new.as_ptr().add(start).cast::<u64>().read_unaligned(),
            )
        };
        if a != b {
            if old[start] == new[start] {
                start += 1;
            }
            break;
        }
        start += 2;
    }
    if start < len && old[start] == new[start] {
        start += 1;
    }
    if start >= len {
        return None;
    }
    let mut end = len;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        while end >= start + 8 {
            // SAFETY: `end - 8 >= start` and `end <= len` guarantees 32 readable bytes.
            let eq = unsafe {
                let a = _mm256_loadu_si256(old.as_ptr().add(end - 8).cast());
                let b = _mm256_loadu_si256(new.as_ptr().add(end - 8).cast());
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b))) as u32
            };
            let diff = (!eq) & 0xFF;
            if diff != 0 {
                end -= (diff.leading_zeros() - 24) as usize;
                return Some((start, end));
            }
            end -= 8;
        }
    }
    while end >= start + 2 {
        // SAFETY: `end - 2 >= start` and `end <= len` guarantees 8 readable bytes.
        let (a, b) = unsafe {
            (
                old.as_ptr().add(end - 2).cast::<u64>().read_unaligned(),
                new.as_ptr().add(end - 2).cast::<u64>().read_unaligned(),
            )
        };
        if a != b {
            if old[end - 1] == new[end - 1] {
                end -= 1;
            }
            return Some((start, end));
        }
        end -= 2;
    }
    while end > start + 1 && old[end - 1] == new[end - 1] {
        end -= 1;
    }
    Some((start, end))
}

/// Inline overlapping SIMD copy for small `u32` spans (`n <= SENT_WORDS_INLINE = 24`,
/// i.e. 4..=96 bytes), eliminating IAT calls into `vcruntime140.dll!MoveSmall4`
/// (`1.19%` of whole-process ETW CPU) on every root-constant update.
///
/// # Safety
/// `src` and `dst` must be valid for `n` `u32` elements and must not overlap.
#[inline]
pub(super) unsafe fn copy_u32_inline(src: *const u32, dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges.
    unsafe {
        if n == 0 {
            return;
        }
        if n == 1 {
            *dst = *src;
            return;
        }
        if n <= 3 {
            dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
            *dst.add(n - 1) = *src.add(n - 1);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if n <= 7 {
                let a = _mm_loadu_si128(src.cast());
                let b = _mm_loadu_si128(src.add(n - 4).cast());
                _mm_storeu_si128(dst.cast(), a);
                _mm_storeu_si128(dst.add(n - 4).cast(), b);
                return;
            }
            if n == 8 {
                _mm256_storeu_si256(dst.cast(), _mm256_loadu_si256(src.cast()));
                return;
            }
            if n <= 12 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm_loadu_si128(src.add(n - 4).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm_storeu_si128(dst.add(n - 4).cast(), b);
                return;
            }
            if n <= 16 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(n - 8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(n - 8).cast(), b);
                return;
            }
            if n <= 20 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                let c = _mm_loadu_si128(src.add(n - 4).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm_storeu_si128(dst.add(n - 4).cast(), c);
                return;
            }
            if n <= SENT_WORDS_INLINE {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                let c = _mm256_loadu_si256(src.add(n - 8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm256_storeu_si256(dst.add(n - 8).cast(), c);
                return;
            }
        }
        std::ptr::copy_nonoverlapping(src, dst, n);
    }
}

/// Strictly ascending, non-overlapping inline copy for `u32` spans (`n <= 128`
/// on AVX2, `n < 32` otherwise), safe and write-combining friendly for ReBAR /
/// upload-heap destinations (`State::put`, `stage_lists_pack_chunks`), avoiding
/// CRT `memcpy` / `MoveSmall4` calls.
///
/// # Safety
/// `src` and `dst` must be valid for `n` `u32` elements and must not overlap.
#[allow(unused_mut)]
#[inline]
pub(super) unsafe fn copy_u32_seq_inline(mut src: *const u32, mut dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges; every
    // store covers a strictly ascending, disjoint sub-range of `0..n`.
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if n > 128 {
                std::ptr::copy_nonoverlapping(src, dst, n);
                return;
            }
            let mut rem = n;
            while rem >= 32 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                let c = _mm256_loadu_si256(src.add(16).cast());
                let d = _mm256_loadu_si256(src.add(24).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm256_storeu_si256(dst.add(16).cast(), c);
                _mm256_storeu_si256(dst.add(24).cast(), d);
                src = src.add(32);
                dst = dst.add(32);
                rem -= 32;
            }
            if (rem & 16) != 0 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                src = src.add(16);
                dst = dst.add(16);
            }
            if (rem & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), _mm256_loadu_si256(src.cast()));
                src = src.add(8);
                dst = dst.add(8);
            }
            if (rem & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_loadu_si128(src.cast()));
                src = src.add(4);
                dst = dst.add(4);
            }
            if (rem & 2) != 0 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
                src = src.add(2);
                dst = dst.add(2);
            }
            if (rem & 1) != 0 {
                dst.write(src.read());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            if n >= 32 {
                std::ptr::copy_nonoverlapping(src, dst, n);
                return;
            }
            let mut i = 0;
            while i + 2 <= n {
                dst.add(i).cast::<u64>().write_unaligned(src.add(i).cast::<u64>().read_unaligned());
                i += 2;
            }
            if i < n {
                dst.add(i).write(src.add(i).read());
            }
        }
    }
}

#[inline(always)]
pub(super) fn zero_u64_inline(slice: &mut [u64]) {
    let n = slice.len();
    let p = slice.as_mut_ptr();
    // SAFETY: `p` is valid for `n` `u64`s.
    unsafe {
        if n <= 8 {
            if n >= 1 { p.write(0); }
            if n >= 2 { p.add(1).write(0); }
            if n >= 3 { p.add(2).write(0); }
            if n >= 4 { p.add(3).write(0); }
            if n >= 5 { p.add(4).write(0); }
            if n >= 6 { p.add(5).write(0); }
            if n >= 7 { p.add(6).write(0); }
            if n == 8 { p.add(7).write(0); }
        } else {
            std::ptr::write_bytes(p, 0, n);
        }
    }
}

/// Ascending non-overlapping inline copy for `u16` spans (`n <= 128` = `<= 256 B`),
/// avoiding CRT `memcpy` / `MoveSmall4` calls on small descriptor `at` tables.
///
/// # Safety
/// `src` and `dst` must be valid for `n` `u16` elements and must not overlap.
#[cfg(test)]
#[allow(unused_mut)]
#[inline(always)]
pub(super) unsafe fn copy_u16_seq_inline(mut src: *const u16, mut dst: *mut u16, n: usize) {
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges.
    unsafe {
        if n > 128 {
            std::ptr::copy_nonoverlapping(src, dst, n);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let mut rem = n;
            while rem >= 32 {
                let a = _mm256_loadu_si256(src.cast());
                let b = _mm256_loadu_si256(src.add(16).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(16).cast(), b);
                src = src.add(32);
                dst = dst.add(32);
                rem -= 32;
            }
            if (rem & 16) != 0 {
                _mm256_storeu_si256(dst.cast(), _mm256_loadu_si256(src.cast()));
                src = src.add(16);
                dst = dst.add(16);
            }
            if (rem & 8) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_loadu_si128(src.cast()));
                src = src.add(8);
                dst = dst.add(8);
            }
            if (rem & 4) != 0 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read_unaligned());
                src = src.add(4);
                dst = dst.add(4);
            }
            if (rem & 2) != 0 {
                dst.cast::<u32>().write_unaligned(src.cast::<u32>().read_unaligned());
                src = src.add(2);
                dst = dst.add(2);
            }
            if (rem & 1) != 0 {
                dst.write(src.read());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut i = 0;
            while i + 4 <= n {
                dst.add(i).cast::<u64>().write_unaligned(src.add(i).cast::<u64>().read_unaligned());
                i += 4;
            }
            while i < n {
                dst.add(i).write(src.add(i).read());
                i += 1;
            }
        }
    }
}

/// Strictly ascending, non-overlapping inline copy from a 32-byte-aligned `u32`
/// source (`WordsBlock`-backed `table_reuse` slabs) into `dst`.
///
/// # Safety
/// `src` must be 32-byte aligned and valid for `n` `u32` elements; `dst` must
/// be valid for `n` `u32` elements and must not overlap `src`.
#[allow(unused_mut)]
#[inline]
pub(super) unsafe fn copy_u32_aligned32_src_inline(mut src: *const u32, mut dst: *mut u32, n: usize) {
    debug_assert!((src as usize).is_multiple_of(32));
    // SAFETY: caller guarantees `src` is 32-byte aligned and both ranges are valid and non-overlapping.
    unsafe {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            if n > 128 {
                std::ptr::copy_nonoverlapping(src, dst, n);
                return;
            }
            let mut rem = n;
            while rem >= 32 {
                let a = _mm256_load_si256(src.cast());
                let b = _mm256_load_si256(src.add(8).cast());
                let c = _mm256_load_si256(src.add(16).cast());
                let d = _mm256_load_si256(src.add(24).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                _mm256_storeu_si256(dst.add(16).cast(), c);
                _mm256_storeu_si256(dst.add(24).cast(), d);
                src = src.add(32);
                dst = dst.add(32);
                rem -= 32;
            }
            if (rem & 16) != 0 {
                let a = _mm256_load_si256(src.cast());
                let b = _mm256_load_si256(src.add(8).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(8).cast(), b);
                src = src.add(16);
                dst = dst.add(16);
            }
            if (rem & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), _mm256_load_si256(src.cast()));
                src = src.add(8);
                dst = dst.add(8);
            }
            if (rem & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_load_si128(src.cast()));
                src = src.add(4);
                dst = dst.add(4);
            }
            if (rem & 2) != 0 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read());
                src = src.add(2);
                dst = dst.add(2);
            }
            if (rem & 1) != 0 {
                dst.write(src.read());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            if n >= 32 {
                std::ptr::copy_nonoverlapping(src, dst, n);
                return;
            }
            let mut i = 0;
            while i + 2 <= n {
                dst.add(i).cast::<u64>().write_unaligned(src.add(i).cast::<u64>().read());
                i += 2;
            }
            if i < n {
                dst.add(i).write(src.add(i).read());
            }
        }
    }
}

/// Strictly ascending, non-overlapping inline copy from a 32-byte-aligned `u16`
/// source (`AtBlock`-backed `table_reuse` slabs) into `dst`.
///
/// # Safety
/// `src` must be 32-byte aligned and valid for `n` `u16` elements; `dst` must
/// be valid for `n` `u16` elements and must not overlap `src`.
#[allow(unused_mut)]
#[inline(always)]
pub(super) unsafe fn copy_u16_aligned32_src_inline(mut src: *const u16, mut dst: *mut u16, n: usize) {
    debug_assert!((src as usize).is_multiple_of(32));
    // SAFETY: caller guarantees `src` is 32-byte aligned and both ranges are valid and non-overlapping.
    unsafe {
        if n > 128 {
            std::ptr::copy_nonoverlapping(src, dst, n);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let mut rem = n;
            while rem >= 32 {
                let a = _mm256_load_si256(src.cast());
                let b = _mm256_load_si256(src.add(16).cast());
                _mm256_storeu_si256(dst.cast(), a);
                _mm256_storeu_si256(dst.add(16).cast(), b);
                src = src.add(32);
                dst = dst.add(32);
                rem -= 32;
            }
            if (rem & 16) != 0 {
                _mm256_storeu_si256(dst.cast(), _mm256_load_si256(src.cast()));
                src = src.add(16);
                dst = dst.add(16);
            }
            if (rem & 8) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_load_si128(src.cast()));
                src = src.add(8);
                dst = dst.add(8);
            }
            if (rem & 4) != 0 {
                dst.cast::<u64>().write_unaligned(src.cast::<u64>().read());
                src = src.add(4);
                dst = dst.add(4);
            }
            if (rem & 2) != 0 {
                dst.cast::<u32>().write_unaligned(src.cast::<u32>().read());
                src = src.add(2);
                dst = dst.add(2);
            }
            if (rem & 1) != 0 {
                dst.write(src.read());
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut i = 0;
            while i + 4 <= n {
                dst.add(i).cast::<u64>().write_unaligned(src.add(i).cast::<u64>().read());
                i += 4;
            }
            while i < n {
                dst.add(i).write(src.add(i).read());
                i += 1;
            }
        }
    }
}

/// Ascending inline copy of 32-byte-aligned raw descriptor records (`n <= 32` = `<= 1 KiB`),
/// avoiding CRT `memcpy` / `MoveSmall4` / `Mov0YmmBlocks` calls on `table_reuse` hits.
///
/// # Safety
/// `src` and `dst` must be 32-byte aligned, valid for `n` elements, and non-overlapping.
#[inline(always)]
pub(super) unsafe fn copy_raw_records_inline(src: *const RawRecord, dst: *mut RawRecord, n: usize) {
    debug_assert!((src as usize).is_multiple_of(32));
    debug_assert!((dst as usize).is_multiple_of(32));
    // SAFETY: caller guarantees valid non-overlapping `n`-element ranges; `RawRecord` is align(32), size 32.
    unsafe {
        if n > 32 {
            std::ptr::copy_nonoverlapping(src, dst, n);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let mut i = 0usize;
            while i < n {
                let v = _mm256_load_si256(src.add(i).cast());
                _mm256_store_si256(dst.add(i).cast(), v);
                i += 1;
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut i = 0usize;
            while i < n {
                dst.add(i).write(src.add(i).read());
                i += 1;
            }
        }
    }
}

/// Ascending inline zero-fill for small byte ranges (`n <= 256`), avoiding CRT
/// `memset` / `SetSmall8` calls on `direct_place` padded scratch buffers.
///
/// # Safety
/// `dst` must be valid for `n` writable bytes.
#[allow(unused_mut)]
#[inline(always)]
pub(super) unsafe fn zero_bytes_inline(mut dst: *mut u8, n: usize) {
    // SAFETY: caller guarantees `dst` is valid for `n` bytes.
    unsafe {
        if n > 256 {
            std::ptr::write_bytes(dst, 0, n);
            return;
        }
        let mut rem = n;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let z = _mm256_setzero_si256();
            while rem >= 32 {
                _mm256_storeu_si256(dst.cast(), z);
                dst = dst.add(32);
                rem -= 32;
            }
            if (rem & 16) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_setzero_si128());
                dst = dst.add(16);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            while rem >= 16 {
                dst.cast::<u64>().write_unaligned(0);
                dst.cast::<u64>().add(1).write_unaligned(0);
                dst = dst.add(16);
                rem -= 16;
            }
        }
        if (rem & 8) != 0 {
            dst.cast::<u64>().write_unaligned(0);
            dst = dst.add(8);
        }
        if (rem & 4) != 0 {
            dst.cast::<u32>().write_unaligned(0);
            dst = dst.add(4);
        }
        if (rem & 2) != 0 {
            dst.cast::<u16>().write_unaligned(0);
            dst = dst.add(2);
        }
        if (rem & 1) != 0 {
            dst.write(0);
        }
    }
}

#[inline(always)]
pub(super) fn replace_copy_u32_blocks_inline(dst: &mut Vec<u32>, src: &[table_reuse::WordsBlock], n: usize) {
    debug_assert!(n <= src.len().saturating_mul(8));
    dst.clear();
    if dst.capacity() < n {
        dst.reserve(n);
    }
    // SAFETY: `dst` has capacity >= `n`, `src` is 32-byte aligned with at least `n`
    // initialized `u32` elements and does not alias `dst`, `u32` is `Copy`.
    unsafe {
        copy_u32_aligned32_src_inline(src.as_ptr().cast::<u32>(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
}

#[inline(always)]
pub(super) fn replace_copy_u16_blocks_inline(dst: &mut Vec<u16>, src: &[table_reuse::AtBlock], n: usize) {
    debug_assert!(n <= src.len().saturating_mul(16));
    dst.clear();
    if dst.capacity() < n {
        dst.reserve(n);
    }
    // SAFETY: `dst` has capacity >= `n`, `src` is 32-byte aligned with at least `n`
    // initialized `u16` elements and does not alias `dst`, `u16` is `Copy`.
    unsafe {
        copy_u16_aligned32_src_inline(src.as_ptr().cast::<u16>(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
}

#[cfg(test)]
#[inline(always)]
pub(super) fn replace_copy_u32_inline(dst: &mut Vec<u32>, src: &[u32]) {
    let n = src.len();
    dst.clear();
    if dst.capacity() < n {
        dst.reserve(n);
    }
    // SAFETY: `dst` has capacity >= `n`, `src` does not alias `dst`, `u32` is `Copy`.
    unsafe {
        copy_u32_seq_inline(src.as_ptr(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
}

#[cfg(test)]
#[inline(always)]
pub(super) fn replace_copy_u16_inline(dst: &mut Vec<u16>, src: &[u16]) {
    let n = src.len();
    dst.clear();
    if dst.capacity() < n {
        dst.reserve(n);
    }
    // SAFETY: `dst` has capacity >= `n`, `src` does not alias `dst`, `u16` is `Copy`.
    unsafe {
        copy_u16_seq_inline(src.as_ptr(), dst.as_mut_ptr(), n);
        dst.set_len(n);
    }
}

#[inline(always)]
pub(super) fn replace_zero_u64_inline(dst: &mut Vec<u64>, n: usize) {
    dst.clear();
    if dst.capacity() < n {
        dst.reserve(n);
    }
    // SAFETY: `dst` has capacity >= `n` and `0` is a valid `u64`.
    unsafe {
        zero_u64_inline(std::slice::from_raw_parts_mut(dst.as_mut_ptr(), n));
        dst.set_len(n);
    }
}

#[inline(always)]
pub(super) fn grow_zero_u16_inline(dst: &mut Vec<u16>, n: usize) {
    let old = dst.len();
    if old >= n {
        return;
    }
    let add = n - old;
    if dst.capacity() < n {
        dst.reserve(add);
    }
    // SAFETY: `dst` has capacity >= `n` and `0` is a valid `u16`.
    unsafe {
        zero_u16_inline(dst.as_mut_ptr().add(old), add);
        dst.set_len(n);
    }
}

#[inline(always)]
pub(super) fn grow_fill_u32_inline(dst: &mut Vec<u32>, n: usize, val: u32) {
    let old = dst.len();
    if old >= n {
        return;
    }
    let add = n - old;
    if dst.capacity() < n {
        dst.reserve(add);
    }
    // SAFETY: `dst` has capacity >= `n` and `u32` is `Copy`.
    unsafe {
        fill_u32_inline(std::slice::from_raw_parts_mut(dst.as_mut_ptr().add(old), add), val);
        dst.set_len(n);
    }
}

/// # Safety
/// `dst` must be valid for `n` `u32` elements.
#[allow(unused_mut)]
#[inline(always)]
pub(super) unsafe fn zero_u32_inline(mut dst: *mut u32, n: usize) {
    // SAFETY: caller guarantees `dst` is valid for `n` `u32`s.
    unsafe {
        if n >= 32 {
            std::ptr::write_bytes(dst, 0, n);
            return;
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let z256 = _mm256_setzero_si256();
            if (n & 16) != 0 {
                _mm256_storeu_si256(dst.cast(), z256);
                _mm256_storeu_si256(dst.add(8).cast(), z256);
                dst = dst.add(16);
            }
            if (n & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), z256);
                dst = dst.add(8);
            }
            if (n & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm_setzero_si128());
                dst = dst.add(4);
            }
            if (n & 2) != 0 {
                dst.cast::<u64>().write_unaligned(0);
                dst = dst.add(2);
            }
            if (n & 1) != 0 {
                dst.write(0);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            for i in 0..n {
                dst.add(i).write(0);
            }
        }
    }
}

/// # Safety
/// `dst` must be valid for `n` `u16` elements.
#[inline(always)]
pub(super) unsafe fn zero_u16_inline(mut dst: *mut u16, n: usize) {
    // SAFETY: caller guarantees `dst` is valid for `n` `u16`s.
    unsafe {
        if n >= 32 {
            std::ptr::write_bytes(dst, 0, n);
            return;
        }
        if (n & 16) != 0 {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            std::arch::x86_64::_mm256_storeu_si256(dst.cast(), std::arch::x86_64::_mm256_setzero_si256());
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for i in 0..4 {
                dst.cast::<u64>().add(i).write_unaligned(0);
            }
            dst = dst.add(16);
        }
        if (n & 8) != 0 {
            dst.cast::<u64>().write_unaligned(0);
            dst.cast::<u64>().add(1).write_unaligned(0);
            dst = dst.add(8);
        }
        if (n & 4) != 0 {
            dst.cast::<u64>().write_unaligned(0);
            dst = dst.add(4);
        }
        if (n & 2) != 0 {
            dst.cast::<u32>().write_unaligned(0);
            dst = dst.add(2);
        }
        if (n & 1) != 0 {
            dst.write(0);
        }
    }
}

#[inline(always)]
pub(super) fn fill_u32_inline(slice: &mut [u32], val: u32) {
    let n = slice.len();
    let mut dst = slice.as_mut_ptr();
    // SAFETY: `dst` is valid for `n` `u32`s.
    unsafe {
        if n >= 32 {
            slice.fill(val);
            return;
        }
        let pair = (u64::from(val) << 32) | u64::from(val);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let v256 = _mm256_set1_epi32(val as i32);
            if (n & 16) != 0 {
                _mm256_storeu_si256(dst.cast(), v256);
                _mm256_storeu_si256(dst.add(8).cast(), v256);
                dst = dst.add(16);
            }
            if (n & 8) != 0 {
                _mm256_storeu_si256(dst.cast(), v256);
                dst = dst.add(8);
            }
            if (n & 4) != 0 {
                _mm_storeu_si128(dst.cast(), _mm256_castsi256_si128(v256));
                dst = dst.add(4);
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let mut i = 0;
            while i + 4 <= n {
                dst.add(i).cast::<u64>().write_unaligned(pair);
                dst.add(i + 2).cast::<u64>().write_unaligned(pair);
                i += 4;
            }
            dst = dst.add(i);
        }
        if (n & 2) != 0 {
            dst.cast::<u64>().write_unaligned(pair);
            dst = dst.add(2);
        }
        if (n & 1) != 0 {
            dst.write(val);
        }
    }
}

#[inline(always)]
pub(super) fn copy_vbvs_inline(dst: &mut [D3D12_VERTEX_BUFFER_VIEW], src: &[D3D12_VERTEX_BUFFER_VIEW], n: usize) {
    debug_assert!(n <= dst.len() && n <= src.len());
    if n <= 8 {
        // SAFETY: `n <= dst.len()` and `n <= src.len()`; non-overlapping slices.
        unsafe {
            let d = dst.as_mut_ptr();
            let s = src.as_ptr();
            if n >= 1 { d.write(s.read()); }
            if n >= 2 { d.add(1).write(s.add(1).read()); }
            if n >= 3 { d.add(2).write(s.add(2).read()); }
            if n >= 4 { d.add(3).write(s.add(3).read()); }
            if n >= 5 { d.add(4).write(s.add(4).read()); }
            if n >= 6 { d.add(5).write(s.add(5).read()); }
            if n >= 7 { d.add(6).write(s.add(6).read()); }
            if n == 8 { d.add(7).write(s.add(7).read()); }
        }
    } else {
        dst[..n].copy_from_slice(&src[..n]);
    }
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    #[inline]
    pub(super) fn begin(&mut self, compute: bool) {
        if self.mdei_capture_active {
            self.mdei_capture.incompatible = true;
            return;
        }
        let c = usize::from(compute);
        self.kinds[c].fill(0);
        if self.const_used[c] != 0 {
            self.const_slot[c].fill(u8::MAX);
            self.const_used[c] = 0;
            for ic in &mut self.inline_consts[c] {
                ic.param = u8::MAX;
            }
        }
        if !self.extra[c].is_empty() {
            self.extra[c].iter_mut().for_each(|e| e.0 = 0);
        }
        self.mdei_clobbered_cbv[c] = 0;
        self.mdei_clobbered_srv[c] = 0;
        self.mdei_clobbered_uav[c] = 0;
        self.cbv_epoch[c] = crate::barriers::cbv_write_barrier_epoch();
    }

    /// Rebinds any currently active root CBVs (`DATA_STATIC_WHILE_SET_AT_EXECUTE`)
    /// after a writable `Global`/`Buffer` barrier occurred on this thread so D3D12
    /// never reports `id=1003` — without flipping root CBVs to `DATA_VOLATILE`
    /// (which forces NVIDIA `go_idle` WFIs, `pipeline/host.rs:4802`).
    #[inline(always)]
    pub(super) fn sync_cbvs(&mut self, list: &HostList, compute: bool) {
        if self.mdei_capture_active {
            return;
        }
        let c = usize::from(compute);
        let ep = crate::barriers::cbv_write_barrier_epoch();
        if ep == self.cbv_epoch[c] && !crate::host::d3d12_debug() {
            return;
        }
        self.rebind_cbvs_cold(list, compute, c, ep);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn rebind_cbvs_cold(&mut self, list: &HostList, compute: bool, c: usize, ep: u64) {
        self.cbv_epoch[c] = ep;
        let cbv_k = Arg::Cbv as u8;
        let srv_k = Arg::Srv as u8;
        let uav_k = Arg::Uav as u8;
        let tbl_k = Arg::Table as u8;
        let l = &list.list;
        let bind_one = |kind: u8, param: u32, val: u64| {
            // SAFETY: open list; active root CBV/SRV/UAV/table slot already bound with live VA/handle.
            unsafe {
                if kind == cbv_k {
                    if compute {
                        l.SetComputeRootConstantBufferView(param, val);
                    } else {
                        l.SetGraphicsRootConstantBufferView(param, val);
                    }
                } else if kind == srv_k {
                    if compute {
                        l.SetComputeRootShaderResourceView(param, val);
                    } else {
                        l.SetGraphicsRootShaderResourceView(param, val);
                    }
                } else if kind == uav_k {
                    if compute {
                        l.SetComputeRootUnorderedAccessView(param, val);
                    } else {
                        l.SetGraphicsRootUnorderedAccessView(param, val);
                    }
                } else {
                    let h = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: val };
                    if compute {
                        l.SetComputeRootDescriptorTable(param, h);
                    } else {
                        l.SetGraphicsRootDescriptorTable(param, h);
                    }
                }
            }
        };
        for p in 0..SENT_INLINE {
            let k = self.kinds[c][p];
            if k == cbv_k || k == srv_k || k == tbl_k {
                let val = self.values[c][p];
                if val != 0 && val != u64::MAX {
                    bind_one(k, p as u32, val);
                }
            }
        }
        for (idx, &(k, val)) in self.extra[c].iter().enumerate() {
            if (k == cbv_k || k == srv_k || k == tbl_k) && val != 0 && val != u64::MAX {
                bind_one(k, (SENT_INLINE + idx) as u32, val);
            }
        }
        self.for_each_clobbered_slot(c, bind_one);
    }

    #[inline]
    fn for_each_clobbered_slot(&self, c: usize, mut f: impl FnMut(u8, u32, u64)) {
        for (kind, mut stale) in [
            (Arg::Cbv as u8, self.mdei_clobbered_cbv[c]),
            (Arg::Srv as u8, self.mdei_clobbered_srv[c]),
            (Arg::Uav as u8, self.mdei_clobbered_uav[c]),
        ] {
            while stale != 0 {
                let p = stale.trailing_zeros() as usize;
                stale &= stale - 1;
                let val = self.values[c][p];
                if val != 0 && val != u64::MAX {
                    f(kind, p as u32, val);
                }
            }
        }
    }

    /// Invalidates a root descriptor modified by MDEI `ExecuteIndirect(N)` while
    /// keeping `last_va` (held alive by `list`) available to `rebind_cbvs_cold` so
    /// subsequent draws/dispatches on the same root signature that omit `param`
    /// never observe an undefined CBV/SRV/UAV binding or trigger `D3D12_DEBUG id=1003`.
    #[inline]
    pub(super) fn forget_mdei_desc(
        &mut self,
        compute: bool,
        param: u32,
        desc_kind: u8,
        last_va: u64,
    ) {
        self.forget(compute, param);
        let p = param as usize;
        if p < SENT_INLINE && last_va != 0 && last_va != u64::MAX {
            let c = usize::from(compute);
            let bit = 1u64 << p;
            match desc_kind {
                crate::indirect::MDEI_DESC_CBV => {
                    self.values[c][p] = last_va;
                    self.mdei_clobbered_cbv[c] |= bit;
                    self.mdei_clobbered_srv[c] &= !bit;
                    self.mdei_clobbered_uav[c] &= !bit;
                }
                crate::indirect::MDEI_DESC_SRV => {
                    self.values[c][p] = last_va;
                    self.mdei_clobbered_srv[c] |= bit;
                    self.mdei_clobbered_cbv[c] &= !bit;
                    self.mdei_clobbered_uav[c] &= !bit;
                }
                crate::indirect::MDEI_DESC_UAV => {
                    self.values[c][p] = last_va;
                    self.mdei_clobbered_uav[c] |= bit;
                    self.mdei_clobbered_cbv[c] &= !bit;
                    self.mdei_clobbered_srv[c] &= !bit;
                }
                _ => {
                    self.mdei_clobbered_cbv[c] &= !bit;
                    self.mdei_clobbered_srv[c] &= !bit;
                    self.mdei_clobbered_uav[c] &= !bit;
                }
            }
        }
    }

    #[inline]
    pub(super) fn forget(&mut self, compute: bool, param: u32) {
        let c = usize::from(compute);
        let p = param as usize;
        if p < SENT_INLINE {
            self.kinds[c][p] = 0;
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                self.const_slot[c][p] = u8::MAX;
                self.inline_consts[c][s as usize].param = u8::MAX;
            }
        } else {
            if let Some(e) = self.extra[c].get_mut(p - SENT_INLINE) {
                e.0 = 0;
            }
            if param < u32::from(u8::MAX) {
                let p8 = param as u8;
                for ic in &mut self.inline_consts[c] {
                    if ic.param == p8 {
                        ic.param = u8::MAX;
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn words_mut(&mut self, compute: bool, param: u32) -> &mut Vec<u32> {
        let words = &mut self.words[usize::from(compute)];
        let p = param as usize;
        if words.len() <= p {
            words.resize_with(p + 1, Vec::new);
        }
        &mut words[p]
    }

    pub(super) fn retained_bytes(&self) -> usize {
        let mut bytes = retained_vec_bytes(&self.extra[0])
            + retained_vec_bytes(&self.extra[1])
            + retained_vec_bytes(&self.words[0])
            + retained_vec_bytes(&self.words[1]);
        for v in self.words.iter().flatten() {
            bytes += retained_vec_bytes(v);
        }
        bytes
    }

    #[cold]
    #[inline(never)]
    pub(super) fn set_extra(&mut self, c: usize, p: usize, k: u8, value: u64, table: bool) -> bool {
        use crate::tablefill::N;
        let idx = p - SENT_INLINE;
        let extra = &mut self.extra[c];
        if extra.len() <= idx {
            extra.resize(idx + 1, (0, 0));
        }
        if extra[idx] == (k, value) {
            tablefill_add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return false;
        }
        extra[idx] = (k, value);
        true
    }

    #[inline(always)]
    pub(super) fn record_arg(&mut self, compute: bool, param: u32, kind: Arg, value: u64) -> bool {
        use crate::tablefill::N;
        let table = kind == Arg::Table;
        let c = usize::from(compute);
        let p = param as usize;
        let k = kind as u8;
        if p < SENT_INLINE {
            if self.kinds[c][p] == k && self.values[c][p] == value {
                tablefill_add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
                return false;
            }
            self.kinds[c][p] = k;
            self.values[c][p] = value;
            let clear = !(1u64 << p);
            self.mdei_clobbered_cbv[c] &= clear;
            self.mdei_clobbered_srv[c] &= clear;
            self.mdei_clobbered_uav[c] &= clear;
            tablefill_add(if table { N::RootTables } else { N::RootViews }, 1);
            return true;
        }
        if self.set_extra(c, p, k, value, table) {
            tablefill_add(if table { N::RootTables } else { N::RootViews }, 1);
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub(super) fn begin_mdei_capture(&mut self) {
        self.mdei_capture_active = true;
        self.mdei_capture.desc_len = 0;
        self.mdei_capture.desc_mask = 0;
        self.mdei_capture.const_len = 0;
        self.mdei_capture.const_mask = 0;
        self.mdei_capture.table_changed = false;
        self.mdei_capture.incompatible = false;
    }

    #[inline(always)]
    pub(super) fn end_mdei_capture(&mut self) {
        self.mdei_capture_active = false;
    }

    #[inline(always)]
    pub(super) fn mdei_capture(&self) -> &MdeiRootCapture {
        &self.mdei_capture
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn take_mdei_capture(&mut self) -> MdeiRootCapture {
        self.mdei_capture_active = false;
        std::mem::take(&mut self.mdei_capture)
    }

    /// Returns `(desc_kind, baseline_gpu_va)` for a root descriptor (`SRV`, `CBV`, or `UAV`).
    #[inline]
    pub(super) fn baseline_desc(&self, compute: bool, param: u8) -> Option<(u8, u64)> {
        let c = usize::from(compute);
        let p = usize::from(param);
        if p >= SENT_INLINE {
            return None;
        }
        let k = self.kinds[c][p];
        let dk = if k == Arg::Srv as u8 {
            crate::indirect::MDEI_DESC_SRV
        } else if k == Arg::Cbv as u8 {
            crate::indirect::MDEI_DESC_CBV
        } else if k == Arg::Uav as u8 {
            crate::indirect::MDEI_DESC_UAV
        } else {
            return None;
        };
        Some((dk, self.values[c][p]))
    }

    /// Replays all Draw #0 baseline compute root arguments onto `list.list`
    /// after an in-line mid-list `gather_cs` clobbered the compute root signature.
    pub(super) unsafe fn rebind_all_compute(&self, list: &HostList) {
        let c = 1usize;
        for p in 0..SENT_INLINE {
            let k = self.kinds[c][p];
            if k == 0 {
                continue;
            }
            let param = p as u32;
            let val = self.values[c][p];
            unsafe {
                if k == Arg::Srv as u8 {
                    list.list.SetComputeRootShaderResourceView(param, val);
                } else if k == Arg::Cbv as u8 {
                    list.list.SetComputeRootConstantBufferView(param, val);
                } else if k == Arg::Uav as u8 {
                    list.list.SetComputeRootUnorderedAccessView(param, val);
                } else if k == Arg::Table as u8 {
                    list.list
                        .SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: val });
                } else if k == Arg::Constants as u8 {
                    let s = self.const_slot[c][p];
                    if s != u8::MAX {
                        let ic = &self.inline_consts[c][s as usize];
                        if ic.len > 0 {
                            list.list.SetComputeRoot32BitConstants(
                                param,
                                u32::from(ic.len),
                                ic.words.as_ptr().cast(),
                                0,
                            );
                        }
                    } else if let Some(w) = self.words[c].get(p)
                        && !w.is_empty()
                    {
                        list.list
                            .SetComputeRoot32BitConstants(param, w.len() as u32, w.as_ptr().cast(), 0);
                    }
                }
            }
        }
        for (idx, &(k, val)) in self.extra[c].iter().enumerate() {
            if k == 0 {
                continue;
            }
            let param = (SENT_INLINE + idx) as u32;
            unsafe {
                if k == Arg::Srv as u8 {
                    list.list.SetComputeRootShaderResourceView(param, val);
                } else if k == Arg::Cbv as u8 {
                    list.list.SetComputeRootConstantBufferView(param, val);
                } else if k == Arg::Uav as u8 {
                    list.list.SetComputeRootUnorderedAccessView(param, val);
                } else if k == Arg::Table as u8 {
                    list.list
                        .SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: val });
                } else if k == Arg::Constants as u8
                    && let Some(w) = self.words[c].get(param as usize)
                    && !w.is_empty()
                {
                    list.list
                        .SetComputeRoot32BitConstants(param, w.len() as u32, w.as_ptr().cast(), 0);
                }
            }
        }
    }

    #[inline]
    pub(super) fn baseline_const_words(&self, compute: bool, param: u8) -> Option<&[u32]> {
        let c = usize::from(compute);
        let p = usize::from(param);
        if p >= SENT_INLINE || self.kinds[c][p] != Arg::Constants as u8 {
            return None;
        }
        let s = self.const_slot[c][p];
        if s == u8::MAX {
            return None;
        }
        let ic = &self.inline_consts[c][s as usize];
        Some(&ic.words[..usize::from(ic.len)])
    }

    #[inline]
    pub(super) fn capture_desc(&mut self, compute: bool, param: u32, kind: Arg, value: u64) {
        let c = usize::from(compute);
        let p = param as usize;
        let k = kind as u8;
        let same_as_base = p < SENT_INLINE && self.kinds[c][p] == k && self.values[c][p] == value;
        if same_as_base {
            return;
        }
        let cap = &mut self.mdei_capture;
        // Require exact baseline `Arg` kind match (`Arg::Srv`/`Arg::Cbv`/`Arg::Uav`) —
        // automatically excludes tabled root UAVs (`Arg::Table`)!
        if p >= SENT_INLINE || self.kinds[c][p] != k {
            cap.incompatible = true;
            return;
        }
        let dk = match kind {
            Arg::Srv => crate::indirect::MDEI_DESC_SRV,
            Arg::Cbv => crate::indirect::MDEI_DESC_CBV,
            Arg::Uav => crate::indirect::MDEI_DESC_UAV,
            _ => {
                cap.incompatible = true;
                return;
            }
        };
        let p8 = param as u8;
        for i in 0..usize::from(cap.desc_len) {
            if cap.descs[i].0 == p8 {
                cap.descs[i].2 = value;
                return;
            }
        }
        let len = usize::from(cap.desc_len);
        if len < cap.descs.len() {
            cap.descs[len] = (p8, dk, value);
            cap.desc_len += 1;
            cap.desc_mask |= 1u64 << p8;
        } else {
            cap.incompatible = true;
        }
    }

    #[inline]
    pub(super) fn capture_srv(&mut self, compute: bool, param: u32, value: u64) {
        self.capture_desc(compute, param, Arg::Srv, value);
    }

    #[inline]
    pub(super) fn capture_table(&mut self, compute: bool, param: u32, value: u64) {
        let c = usize::from(compute);
        let p = param as usize;
        let same_as_base = if p < SENT_INLINE {
            self.kinds[c][p] == Arg::Table as u8 && self.values[c][p] == value
        } else {
            self.extra[c]
                .get(p - SENT_INLINE)
                .is_some_and(|&(k, v)| k == Arg::Table as u8 && v == value)
        };
        if !same_as_base {
            self.mdei_capture.table_changed = true;
        }
    }

    #[inline]
    pub(super) fn capture_constants(&mut self, compute: bool, param: u32, values: &[u32]) {
        let c = usize::from(compute);
        let p = param as usize;
        if values.len() > SENT_WORDS_INLINE || p >= SENT_INLINE || self.kinds[c][p] != Arg::Constants as u8 {
            self.mdei_capture.incompatible = true;
            return;
        }
        let slot = self.const_slot[c][p];
        if slot == u8::MAX {
            self.mdei_capture.incompatible = true;
            return;
        }
        let ic = &self.inline_consts[c][slot as usize];
        let base_len = usize::from(ic.len);
        if values.len() != base_len {
            self.mdei_capture.incompatible = true;
            return;
        }
        let Some((s, e)) = constant_diff_span(&ic.words[..base_len], values) else {
            return;
        };
        let cap = &mut self.mdei_capture;
        let p8 = param as u8;
        let target = if let Some(idx) = (0..usize::from(cap.const_len)).find(|&i| cap.consts[i].param == p8) {
            idx
        } else if usize::from(cap.const_len) < cap.consts.len() {
            let idx = usize::from(cap.const_len);
            cap.const_len += 1;
            idx
        } else {
            cap.incompatible = true;
            return;
        };
        let dst = &mut cap.consts[target];
        dst.param = p8;
        dst.len = values.len() as u8;
        dst.diff_start = s as u8;
        dst.diff_end = e as u8;
        // SAFETY: `values.len() <= SENT_WORDS_INLINE`; `values` and `dst.words` do not overlap.
        unsafe { copy_u32_inline(values.as_ptr(), dst.words.as_mut_ptr(), values.len()) };
        cap.const_mask |= 1u64 << p8;
    }

    #[inline(always)]
    pub(super) unsafe fn set_srv(&mut self, list: &HostList, compute: bool, param: u32, value: u64) {
        if self.mdei_capture_active {
            self.capture_srv(compute, param, value);
            return;
        }
        if self.record_arg(compute, param, Arg::Srv, value) {
            // SAFETY: caller guarantees an open list with `param` in the bound root signature.
            unsafe {
                if compute {
                    list.list.SetComputeRootShaderResourceView(param, value);
                } else {
                    list.list.SetGraphicsRootShaderResourceView(param, value);
                }
            }
        }
    }

    #[inline(always)]
    pub(super) unsafe fn set_table(&mut self, list: &HostList, compute: bool, param: u32, value: u64) {
        if self.mdei_capture_active {
            self.capture_table(compute, param, value);
            return;
        }
        if self.record_arg(compute, param, Arg::Table, value) {
            // SAFETY: caller guarantees an open list with `param` in the bound root signature.
            unsafe {
                let h = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value };
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, h);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, h);
                }
            }
        }
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    #[inline(always)]
    pub(super) unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        if self.mdei_capture_active {
            match kind {
                Arg::Srv | Arg::Cbv | Arg::Uav => self.capture_desc(compute, param, kind, value),
                Arg::Table => self.capture_table(compute, param, value),
                Arg::Constants => {
                    self.mdei_capture.incompatible = true;
                }
            }
            return;
        }
        if !self.record_arg(compute, param, kind, value) {
            return;
        }
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants are set whole (Sent::constants)"),
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn constants_spill(
        &mut self,
        compute: bool,
        param: u32,
        values: &[u32],
        was_const: bool,
    ) -> Option<(usize, usize)> {
        use crate::tablefill::N;
        let c = usize::from(compute);
        let p = param as usize;
        let range_enabled = self.root_arg_range;
        let prev_slot = if p < SENT_INLINE {
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                self.const_slot[c][p] = u8::MAX;
                Some(s as usize)
            } else {
                None
            }
        } else if param < u32::from(u8::MAX) {
            let p8 = param as u8;
            self.inline_consts[c].iter().position(|ic| ic.param == p8)
        } else {
            None
        };
        if let Some(slot_idx) = prev_slot {
            let ic = &mut self.inline_consts[c][slot_idx];
            let prev_len = if was_const { ic.len as usize } else { 0 };
            let migrated = ic.words;
            ic.param = u8::MAX;
            ic.len = 0;
            let had_words = self.words_mut(compute, param);
            had_words.clear();
            if prev_len > 0 {
                crate::tablefill::extend_u32_fast(had_words, &migrated[..prev_len]);
            }
        }
        let had_words = self.words_mut(compute, param);
        if was_const && !had_words.is_empty() {
            if had_words.len() == values.len() {
                if range_enabled {
                    let Some((s, e)) = constant_diff_span(had_words.as_slice(), values) else {
                        tablefill_add(N::RootConstantsSame, 1);
                        return None;
                    };
                    // SAFETY: `s <= e <= had_words.len() == values.len()`; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr().add(s), had_words.as_mut_ptr().add(s), e - s) };
                    Some((s, e))
                } else {
                    if had_words.as_slice() == values {
                        tablefill_add(N::RootConstantsSame, 1);
                        return None;
                    }
                    // SAFETY: equal lengths; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr(), had_words.as_mut_ptr(), values.len()) };
                    Some((0, values.len()))
                }
            } else if range_enabled {
                let common = had_words.len().min(values.len());
                if values.len() <= had_words.len() {
                    let Some((s, e)) = constant_diff_span(&had_words[..common], values) else {
                        tablefill_add(N::RootConstantsSame, 1);
                        return None;
                    };
                    // SAFETY: `s <= e <= values.len() <= had_words.len()`; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr().add(s), had_words.as_mut_ptr().add(s), e - s) };
                    Some((s, e))
                } else {
                    let s = constant_diff_span(&had_words[..common], &values[..common])
                        .map_or(common, |(s, _)| s);
                    had_words.resize(values.len(), 0);
                    // SAFETY: `s <= values.len() == had_words.len()`; disjoint slices.
                    unsafe { copy_u32_inline(values.as_ptr().add(s), had_words.as_mut_ptr().add(s), values.len() - s) };
                    Some((s, values.len()))
                }
            } else {
                had_words.clear();
                crate::tablefill::extend_u32_fast(had_words, values);
                Some((0, values.len()))
            }
        } else {
            had_words.clear();
            crate::tablefill::extend_u32_fast(had_words, values);
            Some((0, values.len()))
        }
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    pub(super) unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::N;
        let c = usize::from(compute);
        let p = param as usize;
        let k = Arg::Constants as u8;
        if !self.mdei_capture_active
            && p < SENT_INLINE
            && values.len() <= SENT_WORDS_INLINE
            && self.root_arg_range
            && self.kinds[c][p] == k
        {
            let s = self.const_slot[c][p] as usize;
            if s < SENT_CONST_SLOTS {
                let ic = &mut self.inline_consts[c][s];
                let len = values.len();
                if ic.len as usize == len {
                    let Some((start, end)) = diff_and_update_inline_const(ic, values) else {
                        tablefill_add(N::RootConstantsSame, 1);
                        return;
                    };
                    tablefill_add(N::RootConstants, 1);
                    let (l, count) = (&list.list, (end - start) as u32);
                    // SAFETY: the caller's; D3D12 preserves untouched words outside [start, end).
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, count, values.as_ptr().add(start).cast(), start as u32);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, count, values.as_ptr().add(start).cast(), start as u32);
                        }
                    }
                    return;
                }
            }
        }
        // SAFETY: forwarded from caller.
        unsafe { self.constants_slow(list, compute, param, values) };
    }

    // Intentionally NOT `#[cold]`: runs on every first root-constant bind after
    // `Sent::begin()` (`SetRootSignature`) and on length transitions, so keeping
    // it in hot `.text` avoids `.text.unlikely` iTLB / L1I misses (`0.16%` ETW).
    #[inline(never)]
    pub(super) unsafe fn constants_slow(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        if self.mdei_capture_active {
            self.capture_constants(compute, param, values);
            return;
        }
        use crate::tablefill::N;
        let c = usize::from(compute);
        let p = param as usize;
        let k = Arg::Constants as u8;
        let was_const = if p < SENT_INLINE {
            self.kinds[c][p] == k
        } else {
            self.extra[c].get(p - SENT_INLINE).is_some_and(|e| e.0 == k)
        };
        let use_inline = if values.len() <= SENT_WORDS_INLINE && p < SENT_INLINE {
            let s = self.const_slot[c][p];
            if s != u8::MAX {
                Some((s as usize, true))
            } else if !was_const {
                let next = self.const_used[c] as usize;
                if next < SENT_CONST_SLOTS {
                    self.const_used[c] = (next + 1) as u8;
                    self.const_slot[c][p] = next as u8;
                    Some((next, false))
                } else if let Some(empty) = self.inline_consts[c].iter().position(|ic| ic.param == u8::MAX) {
                    self.const_slot[c][p] = empty as u8;
                    Some((empty, false))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let range_enabled = self.root_arg_range;
        let (start, end) = if let Some((slot_idx, matched)) = use_inline {
            let ic = &mut self.inline_consts[c][slot_idx];
            let old_len = if was_const && matched { ic.len as usize } else { 0 };
            let buf = &mut ic.words;
            if was_const && old_len > 0 {
                if old_len == values.len() {
                    if range_enabled {
                        let Some((s, e)) = constant_diff_span(&buf[..old_len], values) else {
                            tablefill_add(N::RootConstantsSame, 1);
                            return;
                        };
                        // SAFETY: `s < e <= values.len() <= SENT_WORDS_INLINE`, non-overlapping.
                        unsafe {
                            copy_u32_inline(values.as_ptr().add(s), buf.as_mut_ptr().add(s), e - s);
                        }
                        (s, e)
                    } else {
                        if &buf[..old_len] == values {
                            tablefill_add(N::RootConstantsSame, 1);
                            return;
                        }
                        unsafe {
                            copy_u32_inline(values.as_ptr(), buf.as_mut_ptr(), values.len());
                        }
                        (0, values.len())
                    }
                } else if range_enabled {
                    let common = old_len.min(values.len());
                    if values.len() <= old_len {
                        let Some((s, e)) = constant_diff_span(&buf[..common], values) else {
                            tablefill_add(N::RootConstantsSame, 1);
                            return;
                        };
                        unsafe {
                            copy_u32_inline(values.as_ptr().add(s), buf.as_mut_ptr().add(s), e - s);
                        }
                        (s, e)
                    } else {
                        let s = constant_diff_span(&buf[..common], &values[..common])
                            .map_or(common, |(s, _)| s);
                        unsafe {
                            copy_u32_inline(
                                values.as_ptr().add(s),
                                buf.as_mut_ptr().add(s),
                                values.len() - s,
                            );
                        }
                        ic.len = values.len() as u8;
                        (s, values.len())
                    }
                } else {
                    unsafe {
                        copy_u32_inline(values.as_ptr(), buf.as_mut_ptr(), values.len());
                    }
                    ic.len = values.len() as u8;
                    (0, values.len())
                }
            } else {
                ic.param = param as u8;
                ic.len = values.len() as u8;
                unsafe {
                    copy_u32_inline(values.as_ptr(), buf.as_mut_ptr(), values.len());
                }
                (0, values.len())
            }
        } else {
            let Some(span) = self.constants_spill(compute, param, values, was_const) else {
                return;
            };
            span
        };
        if p < SENT_INLINE {
            self.kinds[c][p] = k;
            let clear = !(1u64 << p);
            self.mdei_clobbered_cbv[c] &= clear;
            self.mdei_clobbered_srv[c] &= clear;
            self.mdei_clobbered_uav[c] &= clear;
        } else {
            let idx = p - SENT_INLINE;
            let extra = &mut self.extra[c];
            if extra.len() <= idx {
                extra.resize(idx + 1, (0, 0));
            }
            extra[idx].0 = k;
        }
        tablefill_add(N::RootConstants, 1);
        let (l, count) = (&list.list, (end - start) as u32);
        // SAFETY: the caller's; D3D12 preserves untouched words outside [start, end).
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, values[start..].as_ptr().cast(), start as u32);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, values[start..].as_ptr().cast(), start as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mdei_clobbered_descriptors_persist_until_rebind_or_begin() {
        let mut sent = Sent::default();
        assert_eq!(sent.mdei_clobbered_cbv, [0, 0]);
        assert_eq!(sent.mdei_clobbered_srv, [0, 0]);
        assert_eq!(sent.mdei_clobbered_uav, [0, 0]);

        // Seed compute root slots 2 (CBV), 5 (SRV), 9 (UAV).
        assert!(sent.record_arg(true, 2, Arg::Cbv, 0x1000_0100));
        assert!(sent.record_arg(true, 5, Arg::Srv, 0x2000_0200));
        assert!(sent.record_arg(true, 9, Arg::Uav, 0x3000_0300));

        // Simulate MDEI ExecuteIndirect(N) ending with new VAs on params 2, 5, and 9.
        sent.forget_mdei_desc(true, 2, crate::indirect::MDEI_DESC_CBV, 0x1000_0900);
        sent.forget_mdei_desc(true, 5, crate::indirect::MDEI_DESC_SRV, 0x2000_0900);
        sent.forget_mdei_desc(true, 9, crate::indirect::MDEI_DESC_UAV, 0x3000_0900);

        // `kinds` MUST be cleared so subsequent shaders using 2/5/9 rebind fresh.
        assert_eq!(sent.kinds[1][2], 0);
        assert_eq!(sent.kinds[1][5], 0);
        assert_eq!(sent.kinds[1][9], 0);
        // Live `draws[n - 1]` VAs stay in `values` for `rebind_cbvs_cold` across CBV/SRV/UAV.
        assert_eq!(sent.values[1][2], 0x1000_0900);
        assert_eq!(sent.values[1][5], 0x2000_0900);
        assert_eq!(sent.values[1][9], 0x3000_0900);
        assert_eq!(sent.mdei_clobbered_cbv[1], 1u64 << 2);
        assert_eq!(sent.mdei_clobbered_srv[1], 1u64 << 5);
        assert_eq!(sent.mdei_clobbered_uav[1], 1u64 << 9);
        assert_eq!(sent.mdei_clobbered_cbv[0], 0);
        assert_eq!(sent.mdei_clobbered_srv[0], 0);
        assert_eq!(sent.mdei_clobbered_uav[0], 0);

        // Rebinding param 2 clears only bit 2 and records the fresh slot.
        assert!(sent.record_arg(true, 2, Arg::Cbv, 0x4000_0000));
        assert_eq!(sent.mdei_clobbered_cbv[1], 0);
        assert_eq!(sent.mdei_clobbered_srv[1], 1u64 << 5);
        assert_eq!(sent.mdei_clobbered_uav[1], 1u64 << 9);
        assert_eq!(sent.values[1][2], 0x4000_0000);

        // Switching compute root signature (`begin(true)`) clears remaining masks.
        sent.begin(true);
        assert_eq!(sent.mdei_clobbered_cbv[1], 0);
        assert_eq!(sent.mdei_clobbered_srv[1], 0);
        assert_eq!(sent.mdei_clobbered_uav[1], 0);

        // Zero / sentinel VAs are ignored cleanly without latching stale bits.
        sent.forget_mdei_desc(false, 3, crate::indirect::MDEI_DESC_CBV, 0);
        sent.forget_mdei_desc(false, 4, crate::indirect::MDEI_DESC_SRV, u64::MAX);
        sent.forget_mdei_desc(false, 6, crate::indirect::MDEI_DESC_UAV, 0);
        sent.forget_mdei_desc(false, 7, crate::indirect::MDEI_DESC_UAV, u64::MAX);
        assert_eq!(sent.mdei_clobbered_cbv[0], 0);
        assert_eq!(sent.mdei_clobbered_srv[0], 0);
        assert_eq!(sent.mdei_clobbered_uav[0], 0);
    }

    #[test]
    fn mdei_clobbered_uav_cold_rebind_and_kind_switch() {
        let mut sent = Sent::default();
        assert!(sent.record_arg(false, 4, Arg::Uav, 0x5000_0100));
        assert!(sent.record_arg(true, 9, Arg::Uav, 0x6000_0100));

        sent.forget_mdei_desc(false, 4, crate::indirect::MDEI_DESC_UAV, 0x5000_0900);
        sent.forget_mdei_desc(true, 9, crate::indirect::MDEI_DESC_UAV, 0x6000_0900);

        let mut gfx_rebinds = Vec::new();
        sent.for_each_clobbered_slot(0, |k, p, v| gfx_rebinds.push((k, p, v)));
        assert_eq!(gfx_rebinds, vec![(Arg::Uav as u8, 4, 0x5000_0900)]);

        let mut cmp_rebinds = Vec::new();
        sent.for_each_clobbered_slot(1, |k, p, v| cmp_rebinds.push((k, p, v)));
        assert_eq!(cmp_rebinds, vec![(Arg::Uav as u8, 9, 0x6000_0900)]);

        // Rebinding graphics param 4 clears only its clobbered bit and updates its value.
        assert!(sent.record_arg(false, 4, Arg::Uav, 0x5000_1200));
        assert_eq!(sent.mdei_clobbered_uav[0], 0);
        assert_eq!(sent.values[0][4], 0x5000_1200);
        assert_eq!(sent.mdei_clobbered_uav[1], 1u64 << 9);

        // Changing kind on compute param 9 moves ownership out of `mdei_clobbered_uav`.
        sent.forget_mdei_desc(true, 9, crate::indirect::MDEI_DESC_CBV, 0x7000_0900);
        assert_eq!(sent.mdei_clobbered_uav[1], 0);
        assert_eq!(sent.mdei_clobbered_cbv[1], 1u64 << 9);
        sent.forget_mdei_desc(true, 9, crate::indirect::MDEI_DESC_UAV, 0x8000_0900);
        assert_eq!(sent.mdei_clobbered_cbv[1], 0);
        assert_eq!(sent.mdei_clobbered_uav[1], 1u64 << 9);
        sent.forget_mdei_desc(true, 9, u8::MAX, 0x9000_0900);
        assert_eq!(sent.mdei_clobbered_uav[1], 0);
        assert_eq!(sent.mdei_clobbered_cbv[1], 0);
        assert_eq!(sent.mdei_clobbered_srv[1], 0);
    }
}
