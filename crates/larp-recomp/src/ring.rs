//! Clean-room Rust surgical recompilation of the title's per-frame constant
//! ring allocator (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_ConstantRingBumpAllocFast` (`+0x4d9d9a0`, 69 B)
//! - `vic_ConstantRingIncPageUsers` (`+0x4d9f420`, 39 B)
//! - `vic_ConstantRingAllocGraphics` (`+0x4d9f3e0`, 30 B)
//! - `vic_ConstantRingAllocCompute` (`+0x4e32420`, 30 B)
//!
//! In the original binary, every per-draw constant buffer allocation traverses
//! five nested calls/thunks and executes a hardware 64-bit `div` instruction
//! to divide `(ptr - ring_base)` by the 256 KiB page size. Here the entire
//! fast path (optional 256-byte CBV alignment raise, top-down bump allocation,
//! and power-of-two shift page-refcount increment) is collapsed into one
//! inlined Rust function, falling back to the title's page-acquisition slow
//! path (`+0x4d9f450` / `+0x4e32460`) only when a 256 KiB page runs out.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::{Relaxed, Release}};

use larp_titledb::rvadb::recomp::ring as ring_rva;

use super::{FunctionTarget, RecompStatus};

// ---------------------------------------------------------------------------
// Image offsets & verified prologue signatures (game_scarlett_master.exe 1.0.2.1).

pub const RING_BUMP_FAST_RVA: usize = 0x4d9_d9a0;
pub const RING_INC_USERS_RVA: usize = 0x4d9_f420;
pub const RING_ALLOC_GFX_RVA: usize = 0x4d9_f3e0;
pub const RING_ALLOC_CMP_RVA: usize = 0x4e3_2420;
pub const RING_RELEASE_PAGE_RVA: usize = 0x4da_9f50;
pub const SET_BOUND_SRV_ENC_RVA: usize = 0x4d9_dcb0;
pub const SET_BOUND_SRV_DIR_RVA: usize = 0x000_4430;
pub const SET_BOUND_CBV_DIR_RVA: usize = 0x000_6b10;

const RING_SLOW_GFX_RVA: usize = 0x4d9_f450;
const RING_SLOW_CMP_RVA: usize = 0x4e3_2460;
const CHECK_FLUSH_NEEDED_RVA: usize = 0x4e8_8f60;
const SUBMIT_AND_RELEASE_RING_RVA: usize = 0x005_6cb0;
const WAIT_GFX_FLUSH_RVA: usize = 0x003_7a50;

const RING_BASE_GLOBAL_RVA: usize = 0x75d_f1b8;
const RING_RECORDS_GLOBAL_RVA: usize = 0x75d_f1c0;
const RING_PAGE_SIZE_GLOBAL_RVA: usize = 0x75d_f1cc;

const GFX_RING_CTX_OFFSET: usize = 0x12780;
const CMP_RING_CTX_OFFSET: usize = 0x12300;
const BOUND_SRV_TABLE_OFF: usize = 0xe800;
const BOUND_CBV_TABLE_OFF: usize = 0xdb40;
const PAGE_RECORD_STRIDE: usize = 0x58;
const PAGE_RECORD_USERS_OFF: usize = 0x20;

pub(crate) const BUMP_FAST_PROLOGUE: &[u8] = &[
    0x4c, 0x8b, 0x91, 0x90, 0x00, 0x00, 0x00, 0x4c, 0x8b, 0x1d, 0x0a, 0x18,
    0x84, 0x02, 0x89, 0xd0, 0x44, 0x8b, 0x89, 0x98, 0x00, 0x00, 0x00, 0x41,
];

pub(crate) const INC_USERS_PROLOGUE: &[u8] = &[
    0x48, 0x89, 0xc8, 0x48, 0x2b, 0x05, 0x8e, 0xfd, 0x83, 0x02, 0x8b, 0x0d,
    0x9c, 0xfd, 0x83, 0x02, 0x31, 0xd2, 0x48, 0xf7, 0xf1, 0x48, 0x8b, 0x0d,
];

pub(crate) const ALLOC_GFX_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x48, 0x89,
    0xc1, 0x48, 0x89, 0xc6, 0xe8, 0x2b, 0x00, 0x00, 0x00, 0x48, 0x89, 0xf0,
];

pub(crate) const ALLOC_CMP_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0xe8, 0x16, 0x00, 0x00, 0x00, 0x48, 0x89,
    0xc1, 0x48, 0x89, 0xc6, 0xe8, 0xeb, 0xcf, 0xf6, 0xff, 0x48, 0x89, 0xf0,
];

pub(crate) const RELEASE_PAGE_PROLOGUE: &[u8] = &[
    0x48, 0x89, 0xd0, 0x48, 0x2b, 0x05, 0x5e, 0x52, 0x83, 0x02, 0x44, 0x8b,
    0x05, 0x6b, 0x52, 0x83, 0x02, 0x31, 0xd2, 0x49, 0xf7, 0xf0, 0x89, 0xc0,
];

pub(crate) const SET_BOUND_SRV_ENC_PROLOGUE: &[u8] = &[
    0x0f, 0xb7, 0xd2, 0x41, 0xb1, 0x01, 0xc1, 0xea, 0x02, 0xe9, 0x72, 0x67,
    0x26, 0xfb,
];

pub(crate) const SET_BOUND_SRV_DIR_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89,
    0xd7, 0x48, 0x8b, 0x94, 0xd1, 0x00, 0xe8, 0x00, 0x00, 0x4c, 0x89, 0xc6,
];

pub(crate) const SET_BOUND_CBV_DIR_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89,
    0xd7, 0x48, 0x8b, 0x94, 0xd1, 0x40, 0xdb, 0x00, 0x00, 0x4c, 0x89, 0xc6,
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static MIN_ALIGN: AtomicU32 = AtomicU32::new(1);

// ---------------------------------------------------------------------------
// Pure inlined core operations (exact bit-for-bit semantics of the title).

/// Top-down aligned bump allocation inside a context's current ring page
/// (`ctx + 0x90`: cursor, `ctx + 0x98`: bytes left).
///
/// Exact arithmetic equivalence to `vic_ConstantRingBumpAllocFast`:
/// `next = ((cursor - (size + ring_base)) & !(align - 1)) + ring_base`.
///
/// # Safety
/// `ctx_ring` must be valid for reads/writes at `+0x90` (`u64`) and `+0x98` (`u32`).
#[inline(always)]
pub(crate) unsafe fn bump_alloc_fast_inner(ctx_ring: *mut u8, size: u32, align: u32, ring_base: u64) -> *mut u8 {
    // SAFETY: delegated to caller.
    unsafe {
        let cursor = *(ctx_ring.add(0x90) as *const u64);
        let left = *(ctx_ring.add(0x98) as *const u32);
        let mask = align.wrapping_sub(1) as u64;
        let rel = cursor.wrapping_sub((size as u64).wrapping_add(ring_base));
        let next = (rel & !mask).wrapping_add(ring_base);
        let consumed = (cursor as u32).wrapping_sub(next as u32);
        if left < consumed {
            return std::ptr::null_mut();
        }
        *(ctx_ring.add(0x90) as *mut u64) = next;
        *(ctx_ring.add(0x98) as *mut u32) = left - consumed;
        next as *mut u8
    }
}

/// Increments the page-user count for `ptr` inside the constant ring, replacing
/// the title's 64-bit `div` with a single-cycle shift whenever `page_size` is
/// a power of two (always true for 256 KiB pages).
///
/// # Safety
/// `ptr` must lie within the ring backed by `records_base` with stride `0x58`.
#[inline(always)]
pub(crate) unsafe fn inc_page_users_inner(ptr: *mut u8, ring_base: u64, page_size: u32, records_base: usize) {
    let offset = (ptr as u64).wrapping_sub(ring_base);
    let page_idx = if page_size.is_power_of_two() {
        (offset >> page_size.trailing_zeros()) as u32 as usize
    } else {
        compute_page_idx_div_cold(offset, page_size)
    };
    // SAFETY: verified against `FUN_144d9f420` (`records + idx * 0x58 + 0x20`).
    unsafe {
        let counter = (records_base + page_idx * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *mut u32;
        *counter = (*counter).wrapping_add(1);
    }
}

type SlowAllocFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8;

#[cold]
#[inline(never)]
unsafe fn ring_alloc_slow_cold(
    base: usize,
    slow_rva: usize,
    ctx_ring: *mut u8,
    size: u32,
    eff_align: u32,
) -> *mut u8 {
    // SAFETY: `base + slow_rva` is the verified title slow-alloc entry.
    unsafe {
        let slow: SlowAllocFn = std::mem::transmute(base + slow_rva);
        slow(ctx_ring, size, eff_align)
    }
}

#[cold]
#[inline(never)]
fn null_base_ctx_cold(ctx_offset: usize, size: u32, align: u32) -> *mut u8 {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, Relaxed) {
        tracing::error!(
            ctx_offset = format_args!("{ctx_offset:#x}"),
            size,
            align,
            "surgical recomp [ring]: null grcContext passed to constant ring allocator (GH #90 BNT-112)"
        );
    }
    std::ptr::null_mut()
}

#[inline(always)]
unsafe fn ring_alloc_entry(base_ctx: *mut u8, size: u32, align: u32, ctx_offset: usize, slow_rva: usize) -> *mut u8 {
    if base_ctx.is_null() {
        return null_base_ctx_cold(ctx_offset, size, align);
    }
    let base = IMAGE_BASE.load(Relaxed);
    let min_align = MIN_ALIGN.load(Relaxed);
    let eff_align = align.max(min_align);
    // SAFETY: globals live inside the mapped title image; `base_ctx` is a valid context.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let ctx_ring = base_ctx.wrapping_add(ctx_offset);
        let mut ptr = bump_alloc_fast_inner(ctx_ring, size, eff_align, ring_base);
        if ptr.is_null() {
            ptr = ring_alloc_slow_cold(base, slow_rva, ctx_ring, size, eff_align);
            if ptr.is_null() {
                return ptr;
            }
        }
        let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
        inc_page_users_inner(ptr, ring_base, page_size, records_base);
        ptr
    }
}

// ---------------------------------------------------------------------------
// Exported Win64 ABI replacements.

/// Replacement for `vic_ConstantRingBumpAllocFast` (`+0x4d9d9a0`).
unsafe extern "win64" fn recomp_ring_bump_fast(ctx_ring: *mut u8, size: u32, align: u32) -> *mut u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set before detours are installed.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        bump_alloc_fast_inner(ctx_ring, size, align, ring_base)
    }
}

/// Replacement for `vic_ConstantRingIncPageUsers` (`+0x4d9f420`).
unsafe extern "win64" fn recomp_ring_inc_users(ptr: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set before detours are installed.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
        inc_page_users_inner(ptr, ring_base, page_size, records_base);
    }
}

/// Replacement for `vic_ConstantRingAllocGraphics` (`+0x4d9f3e0`).
unsafe extern "win64" fn recomp_ring_alloc_gfx(base_ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
    // SAFETY: verified against `+0x4d9f3e0` -> `+0x4d9f400` -> `+0x4d9f410` -> `+0x4d9f450`.
    unsafe { ring_alloc_entry(base_ctx, size, align, GFX_RING_CTX_OFFSET, RING_SLOW_GFX_RVA) }
}

#[cold]
#[inline(never)]
fn compute_page_idx_div_cold(offset: u64, page_size: u32) -> usize {
    if page_size == 0 {
        return 0;
    }
    (offset / u64::from(page_size)) as u32 as usize
}

#[inline(always)]
unsafe fn retire_ring_page_inline(ctx: *mut u8, record: *mut u8) {
    // SAFETY: verified against `+0x4da9f80`.
    unsafe {
        *(record.add(0x40) as *mut u64) = 0;
        let tail_slot = ctx.add(0x12200) as *mut *mut *mut u8;
        let tail = *tail_slot;
        *tail = record;
        *tail_slot = record.add(0x38) as *mut *mut u8;
        let count_slot = ctx.add(0x12208) as *mut u32;
        *count_slot = (*count_slot).wrapping_add(1);
    }
}

#[cold]
#[inline(never)]
unsafe fn retire_ring_page_cold(ctx: *mut u8, record: *mut u8) {
    // SAFETY: verified against `+0x4da9f80`.
    unsafe { retire_ring_page_inline(ctx, record) };
}

/// Decrements the page-user count for `ptr` inside the constant ring
/// (`MEM_ReleaseConstantRingPageForPtr` `+0x4da9f50` + `MEM_DecConstantRingPageUsers`
/// `+0x4da9f80`), replacing the title's 64-bit hardware `DIV` with a single-cycle
/// power-of-two shift (`100%` hit rate across all title ring page sizes).
/// Non-power-of-two division and `next == 0` retirement are outlined so hot callers
/// remain panic-free leaf functions.
///
/// # Safety
/// `ctx` and `ptr` must match the contract of `MEM_ReleaseConstantRingPageForPtr`.
#[inline(always)]
pub(crate) unsafe fn release_page_users_inner(
    ctx: *mut u8,
    ptr: *mut u8,
    ring_base: u64,
    page_size: u32,
    records_base: usize,
) -> u8 {
    let offset = (ptr as u64).wrapping_sub(ring_base);
    let page_idx = if page_size.is_power_of_two() {
        (offset >> page_size.trailing_zeros()) as u32 as usize
    } else {
        compute_page_idx_div_cold(offset, page_size)
    };
    // SAFETY: verified against `+0x4da9f50` and `+0x4da9f80`.
    unsafe {
        let record = (records_base + page_idx * PAGE_RECORD_STRIDE) as *mut u8;
        let counter = record.add(PAGE_RECORD_USERS_OFF) as *mut u32;
        let next = (*counter).wrapping_sub(1);
        *counter = next;
        if next == 0 {
            retire_ring_page_cold(ctx, record);
            1
        } else {
            0
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn retire_and_maybe_flush_cold<const ALLOW_FLUSH: bool>(
    ctx: *mut u8,
    record: *mut u8,
    base: usize,
) {
    // SAFETY: mirrors `+0x4da9f80` followed by `+0x0004462..+0x00044bf` / `+0x0006b42..+0x0006b9f`.
    unsafe {
        retire_ring_page_inline(ctx, record);
        if !ALLOW_FLUSH {
            return;
        }
        let sync_ptr = *(ctx.add(0x12198) as *const *const u32);
        if (*sync_ptr & 0x0c00_0000) != 0 {
            return;
        }
        let check: unsafe extern "win64" fn(*mut u8) -> u8 =
            std::mem::transmute(base + CHECK_FLUSH_NEEDED_RVA);
        if check(ctx) == 0 {
            return;
        }
        let sync_ptr = *(ctx.add(0x12198) as *const *mut u32);
        let sync_word = &*(sync_ptr as *const AtomicU32);
        let wait_fn: unsafe extern "win64" fn(*mut u32, u8, u8) =
            std::mem::transmute(base + WAIT_GFX_FLUSH_RVA);
        while (sync_word.load(std::sync::atomic::Ordering::Acquire) & 0x0e00_0000) != 0x0200_0000 {
            wait_fn(sync_ptr, 0, 1);
        }
        let submit: unsafe extern "win64" fn(*mut u8) =
            std::mem::transmute(base + SUBMIT_AND_RELEASE_RING_RVA);
        submit(ctx);
    }
}

/// Out-of-line slow path for replacing a non-null bound ring pointer (22.5% of
/// calls), parameterized by `ALLOW_FLUSH` so all 4 arguments fit in Win64
/// registers (`rcx/rdx/r8/r9`) and `set_bound_ring_ptr_inner` compiles to a
/// zero-stack leaf with a direct `jmp` tail call. Inlines the `next != 0`
/// common path and merges page retirement + optional flush into a single cold
/// call so `*entry = new_ptr` still runs AFTER any flush (matching title order).
#[inline(never)]
unsafe fn release_old_bound_ptr_and_store<const ALLOW_FLUSH: bool>(
    ctx: *mut u8,
    entry: *mut *mut u8,
    old_ptr: *mut u8,
    new_ptr: *mut u8,
) {
    // SAFETY: verified against `+0x0004430` (`+0xe800`) and `+0x0006b10` (`+0xdb40`).
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
        let offset = (old_ptr as u64).wrapping_sub(ring_base);
        let page_idx = if page_size.is_power_of_two() {
            (offset >> page_size.trailing_zeros()) as u32 as usize
        } else {
            compute_page_idx_div_cold(offset, page_size)
        };
        let record = (records_base + page_idx * PAGE_RECORD_STRIDE) as *mut u8;
        let counter = record.add(PAGE_RECORD_USERS_OFF) as *mut u32;
        let next = (*counter).wrapping_sub(1);
        *counter = next;
        if next == 0 {
            retire_and_maybe_flush_cold::<ALLOW_FLUSH>(ctx, record, base);
        }
        *entry = new_ptr;
    }
}

#[inline(always)]
unsafe fn set_bound_ring_ptr_inner(
    ctx: *mut u8,
    slot: usize,
    new_ptr: *mut u8,
    allow_flush: u8,
    table_off: usize,
) {
    // SAFETY: verified against `+0x0004430` (`+0xe800`) and `+0x0006b10` (`+0xdb40`).
    unsafe {
        let entry = (ctx.add(table_off) as *mut *mut u8).add(slot);
        let old_ptr = *entry;
        if old_ptr.is_null() {
            *entry = new_ptr;
            return;
        }
        if allow_flush != 0 {
            release_old_bound_ptr_and_store::<true>(ctx, entry, old_ptr, new_ptr);
        } else {
            release_old_bound_ptr_and_store::<false>(ctx, entry, old_ptr, new_ptr);
        }
    }
}

/// Replacement for `vic_ConstantRingAllocCompute` (`+0x4e32420`).
unsafe extern "win64" fn recomp_ring_alloc_cmp(base_ctx: *mut u8, size: u32, align: u32) -> *mut u8 {
    // SAFETY: verified against `+0x4e32420` -> `+0x4e32440` -> `+0x4e32450` -> `+0x4e32460`.
    unsafe { ring_alloc_entry(base_ctx, size, align, CMP_RING_CTX_OFFSET, RING_SLOW_CMP_RVA) }
}

/// Replacement for `MEM_ReleaseConstantRingPageForPtr` (`+0x4da9f50`).
unsafe extern "win64" fn recomp_ring_release_page(ctx: *mut u8, ptr: *mut u8) -> u8 {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set before detours are installed.
    unsafe {
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_GLOBAL_RVA) as *const usize);
        release_page_users_inner(ctx, ptr, ring_base, page_size, records_base)
    }
}

/// Replacement for `GFX_SetBoundSrvRingPtrEncoded` (`+0x4d9dcb0`, 1,668 xrefs).
unsafe extern "win64" fn recomp_set_bound_srv_enc(ctx: *mut u8, encoded_slot: u16, new_ptr: *mut u8) {
    // SAFETY: verified against `+0x4d9dcb0` (`(slot & 0xffff) >> 2`, `allow_flush = 1`).
    unsafe { set_bound_ring_ptr_inner(ctx, usize::from(encoded_slot >> 2), new_ptr, 1, BOUND_SRV_TABLE_OFF) }
}

type WriteDynamicCbvRecFn = unsafe extern "win64" fn(*mut u8, u32, u64, u32, u32);

/// Replacement for `vic_PushDynamicCbvGraphics` (`+0x378c0`, called via the
/// `+0x4e3d460` thunk which adds `GFX_RING_CTX_OFFSET` to `base_ctx`).
///
/// Guards null `grcContext` (`ctx_ring <= GFX_RING_CTX_OFFSET`), null `src`
/// (when `len > 0`), and null ring allocations before `memcpy` and
/// `vic_WriteDynamicCbvRecordGraphics` (`+0x4da8e70`) (`BNT-126`, GH #92).
unsafe extern "win64" fn recomp_push_dynamic_cbv_gfx(
    ctx_ring: *mut u8,
    reg_code: u32,
    src: *const u8,
    len: u32,
) -> *mut u8 {
    if ctx_ring.is_null() || (ctx_ring as usize) <= GFX_RING_CTX_OFFSET {
        return null_base_ctx_cold(GFX_RING_CTX_OFFSET, len, 16);
    }
    if src.is_null() && len > 0 {
        return std::ptr::null_mut();
    }
    let base_ctx = ctx_ring.wrapping_sub(GFX_RING_CTX_OFFSET);
    // SAFETY: `ctx_ring > GFX_RING_CTX_OFFSET` checked above; `ring_alloc_entry`
    // handles fast/slow allocation and page-user refcounting.
    unsafe {
        let dst = ring_alloc_entry(base_ctx, len, 16, GFX_RING_CTX_OFFSET, RING_SLOW_GFX_RVA);
        if dst.is_null() {
            return std::ptr::null_mut();
        }
        if len > 0 {
            std::ptr::copy_nonoverlapping(src, dst, len as usize);
        }
        let base = IMAGE_BASE.load(Relaxed);
        let ring_base = *((base + RING_BASE_GLOBAL_RVA) as *const u64);
        let heap_base = *((base + ring_rva::PUSH_CBV_HEAP_BASE_PTR_RVA) as *const u64);
        let rel_off = (dst as u64).wrapping_sub(ring_base) as u32;
        let write_rec: WriteDynamicCbvRecFn =
            std::mem::transmute(base + ring_rva::WRITE_DYNAMIC_CBV_REC_GFX_RVA);
        write_rec(ctx_ring, reg_code, heap_base, rel_off, len);
        dst
    }
}

/// Replacement for `GFX_SetBoundSrvRingPtrDirect` (`+0x0004430`).
unsafe extern "win64" fn recomp_set_bound_srv_dir(ctx: *mut u8, slot: usize, new_ptr: *mut u8, allow_flush: u8) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: verified against `+0x0004430`.
    unsafe { set_bound_ring_ptr_inner(ctx, slot, new_ptr, allow_flush, BOUND_SRV_TABLE_OFF) }
}

/// Replacement for `GFX_SetBoundCbvRingPtrDirect` (`+0x0006b10`).
unsafe extern "win64" fn recomp_set_bound_cbv_dir(ctx: *mut u8, slot: usize, new_ptr: *mut u8, allow_flush: u8) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: verified against `+0x0006b10`.
    unsafe { set_bound_ring_ptr_inner(ctx, slot, new_ptr, allow_flush, BOUND_CBV_TABLE_OFF) }
}

// ---------------------------------------------------------------------------
// Installer.

/// Installs the constant-ring surgical recompilations.
/// Returns `(replaced_count, entries_owned)` where `entries_owned` is true
/// when both `+0x4d9f3e0` and `+0x4e32420` were replaced.
///
/// # Safety
/// The title image of `size` bytes at `base` stays mapped and no thread runs
/// its code yet.
#[cfg(windows)]
pub(crate) unsafe fn install(
    base: usize,
    size: usize,
    cbv_min_align: u32,
    pool: &mut super::DetourPool,
) -> (usize, bool) {
    IMAGE_BASE.store(base, Release);
    MIN_ALIGN.store(cbv_min_align.max(1), Release);

    let targets = [
        FunctionTarget {
            name: "vic_ConstantRingBumpAllocFast",
            offset: RING_BUMP_FAST_RVA,
            prologue: BUMP_FAST_PROLOGUE,
            replacement: recomp_ring_bump_fast as *const () as usize,
        },
        FunctionTarget {
            name: "vic_ConstantRingIncPageUsers",
            offset: RING_INC_USERS_RVA,
            prologue: INC_USERS_PROLOGUE,
            replacement: recomp_ring_inc_users as *const () as usize,
        },
        FunctionTarget {
            name: "vic_ConstantRingAllocGraphics",
            offset: RING_ALLOC_GFX_RVA,
            prologue: ALLOC_GFX_PROLOGUE,
            replacement: recomp_ring_alloc_gfx as *const () as usize,
        },
        FunctionTarget {
            name: "vic_ConstantRingAllocCompute",
            offset: RING_ALLOC_CMP_RVA,
            prologue: ALLOC_CMP_PROLOGUE,
            replacement: recomp_ring_alloc_cmp as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_ReleaseConstantRingPageForPtr",
            offset: RING_RELEASE_PAGE_RVA,
            prologue: RELEASE_PAGE_PROLOGUE,
            replacement: recomp_ring_release_page as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_SetBoundSrvRingPtrEncoded",
            offset: SET_BOUND_SRV_ENC_RVA,
            prologue: SET_BOUND_SRV_ENC_PROLOGUE,
            replacement: recomp_set_bound_srv_enc as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_SetBoundSrvRingPtrDirect",
            offset: SET_BOUND_SRV_DIR_RVA,
            prologue: SET_BOUND_SRV_DIR_PROLOGUE,
            replacement: recomp_set_bound_srv_dir as *const () as usize,
        },
        FunctionTarget {
            name: "GFX_SetBoundCbvRingPtrDirect",
            offset: SET_BOUND_CBV_DIR_RVA,
            prologue: SET_BOUND_CBV_DIR_PROLOGUE,
            replacement: recomp_set_bound_cbv_dir as *const () as usize,
        },
        FunctionTarget {
            name: "vic_PushDynamicCbvGraphics",
            offset: ring_rva::PUSH_DYNAMIC_CBV_GFX_RVA,
            prologue: ring_rva::PUSH_DYNAMIC_CBV_GFX_PROLOGUE,
            replacement: recomp_push_dynamic_cbv_gfx as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    let mut gfx_ok = false;
    let mut cmp_ok = false;

    for target in &targets {
        // SAFETY: delegated to caller.
        let status = unsafe { super::install_detour(base, size, pool, target) };
        if status == RecompStatus::Done {
            replaced += 1;
            if target.offset == RING_ALLOC_GFX_RVA {
                gfx_ok = true;
            }
            if target.offset == RING_ALLOC_CMP_RVA {
                cmp_ok = true;
            }
            tracing::info!(func = target.name, offset = format_args!("{:#x}", target.offset), "surgical recomp [ring]: replaced");
        } else {
            tracing::warn!(func = target.name, ?status, "surgical recomp [ring]: target left untouched");
        }
    }

    (replaced, gfx_ok && cmp_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference model translating the x86-64 instructions of
    /// `vic_ConstantRingBumpAllocFast` verbatim for differential testing.
    fn reference_bump(cursor: u64, left: u32, size: u32, align: u32, ring_base: u64) -> (u64, u64, u32) {
        let r8 = align.wrapping_sub(1) as u64;
        let rax = (size as u64).wrapping_add(ring_base);
        let rdx = cursor.wrapping_sub(rax);
        let next = (!r8 & rdx).wrapping_add(ring_base);
        let consumed = (cursor as u32).wrapping_sub(next as u32);
        let (new_left, borrow) = left.overflowing_sub(consumed);
        if borrow {
            (0, cursor, left)
        } else {
            (next, next, new_left)
        }
    }

    #[test]
    fn bump_alloc_matches_title_instructions_bit_for_bit() {
        let ring_base = 0x34e1_0000u64;
        let page_size = 0x40000u32;
        let mut ctx = vec![0u8; 0x100];
        let mut cursor = ring_base + u64::from(page_size);
        let mut left = page_size;
        unsafe {
            *(ctx.as_mut_ptr().add(0x90) as *mut u64) = cursor;
            *(ctx.as_mut_ptr().add(0x98) as *mut u32) = left;
        }

        for &(size, align) in &[
            (16u32, 16u32),
            (48, 256),
            (1, 256),
            (128, 16),
            (4096, 256),
            (65536, 4096),
            (200_000, 256), // overflows remaining bytes -> must return null and leave state unchanged
        ] {
            let (exp_ret, exp_cursor, exp_left) = reference_bump(cursor, left, size, align, ring_base);
            let got_ret = unsafe { bump_alloc_fast_inner(ctx.as_mut_ptr(), size, align, ring_base) } as u64;
            let got_cursor = unsafe { *(ctx.as_ptr().add(0x90) as *const u64) };
            let got_left = unsafe { *(ctx.as_ptr().add(0x98) as *const u32) };
            assert_eq!((got_ret, got_cursor, got_left), (exp_ret, exp_cursor, exp_left));
            cursor = got_cursor;
            left = got_left;
        }
    }

    #[test]
    fn inc_page_users_matches_division_for_pow2_and_non_pow2() {
        let ring_base = 0x34e1_0000u64;
        let num_pages = 64usize;
        let records = vec![0u8; num_pages * PAGE_RECORD_STRIDE];

        // Power-of-two (256 KiB): shift path.
        for page in [0usize, 1, 17, 63] {
            let ptr = (ring_base + (page as u64) * 0x40000 + 0x1230) as *mut u8;
            unsafe { inc_page_users_inner(ptr, ring_base, 0x40000, records.as_ptr() as usize) };
            let count = unsafe { *(records.as_ptr().add(page * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *const u32) };
            assert_eq!(count, 1);
        }

        // Non-power-of-two fallback (e.g. 0x30000).
        let ptr = (ring_base + 5 * 0x30000 + 0x40) as *mut u8;
        unsafe { inc_page_users_inner(ptr, ring_base, 0x30000, records.as_ptr() as usize) };
        let count = unsafe { *(records.as_ptr().add(5 * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *const u32) };
        assert_eq!(count, 1);
    }

    #[cfg(windows)]
    static RING_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(windows)]
    #[test]
    fn ring_alloc_entry_fast_path_min_align_and_slow_fallback() {
        use std::sync::atomic::AtomicUsize;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

        let _guard = RING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        static SLOW_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SLOW_ALIGN_SEEN: AtomicU32 = AtomicU32::new(0);
        static SLOW_RET: AtomicUsize = AtomicUsize::new(0);

        extern "win64" fn fake_slow_gfx(_ctx_ring: *mut u8, _size: u32, align: u32) -> *mut u8 {
            SLOW_CALLS.fetch_add(1, Relaxed);
            SLOW_ALIGN_SEEN.store(align, Relaxed);
            SLOW_RET.load(Relaxed) as *mut u8
        }

        SLOW_CALLS.store(0, Relaxed);
        SLOW_ALIGN_SEEN.store(0, Relaxed);
        SLOW_RET.store(0, Relaxed);

        let img_size = 0x800_0000usize;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), img_size, MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            for rva in [RING_SLOW_GFX_RVA, RING_BASE_GLOBAL_RVA] {
                let page = (base + rva) & !0xfff;
                assert!(!VirtualAlloc(page as *const _, 0x2000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            }

            let stub = super::super::tail_jump_stub(fake_slow_gfx as *const () as usize);
            std::ptr::copy_nonoverlapping(stub.as_ptr(), (base + RING_SLOW_GFX_RVA) as *mut u8, stub.len());

            let ring_base = 0x34e1_0000u64;
            let page_size = 0x40000u32;
            let records = vec![0u8; 8 * PAGE_RECORD_STRIDE];
            *((base + RING_BASE_GLOBAL_RVA) as *mut u64) = ring_base;
            *((base + RING_RECORDS_GLOBAL_RVA) as *mut usize) = records.as_ptr() as usize;
            *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *mut u32) = page_size;

            let mut full_ctx = vec![0u8; GFX_RING_CTX_OFFSET + 0x100];
            let ctx_ring = full_ctx.as_mut_ptr().add(GFX_RING_CTX_OFFSET);
            // Start on page 2 with 512 bytes left.
            *(ctx_ring.add(0x90) as *mut u64) = ring_base + 2 * u64::from(page_size) + 512;
            *(ctx_ring.add(0x98) as *mut u32) = 512;

            let prev_base = IMAGE_BASE.swap(base, Release);
            let prev_align = MIN_ALIGN.swap(256, Release);

            // Fast path: request 48 bytes at align 16 -> raised to 256, succeeds from page 2.
            let p1 = recomp_ring_alloc_gfx(full_ctx.as_mut_ptr(), 48, 16);
            assert_eq!(p1 as u64, ring_base + 2 * u64::from(page_size) + 256);
            assert_eq!((p1 as u64) % 256, 0);
            assert_eq!(SLOW_CALLS.load(Relaxed), 0);
            assert_eq!(*(records.as_ptr().add(2 * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *const u32), 1);

            // Slow path: request 512 bytes when only 256 remain -> calls slow_gfx with align=256,
            // increments page 3 users on returned pointer.
            let slow_ptr = (ring_base + 3 * u64::from(page_size) + 0x1000) as usize;
            SLOW_RET.store(slow_ptr, Relaxed);
            let p2 = recomp_ring_alloc_gfx(full_ctx.as_mut_ptr(), 512, 16);
            assert_eq!(p2 as usize, slow_ptr);
            assert_eq!(SLOW_CALLS.load(Relaxed), 1);
            assert_eq!(SLOW_ALIGN_SEEN.load(Relaxed), 256);
            assert_eq!(*(records.as_ptr().add(3 * PAGE_RECORD_STRIDE + PAGE_RECORD_USERS_OFF) as *const u32), 1);

            // Null `grcContext` guard (GH #90 BNT-112): returns null cleanly instead of reading `0x12810`.
            assert!(recomp_ring_alloc_gfx(std::ptr::null_mut(), 0xd0, 0x100).is_null());
            assert!(recomp_ring_alloc_cmp(std::ptr::null_mut(), 0xd0, 0x100).is_null());

            IMAGE_BASE.store(prev_base, Release);
            MIN_ALIGN.store(prev_align, Release);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }

    #[cfg(windows)]
    #[test]
    fn push_dynamic_cbv_gfx_guards_nulls_and_forwards_valid_record() {
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
            VirtualAlloc, VirtualFree,
        };

        let _guard = RING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        static WRITE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static SEEN_CTX: AtomicUsize = AtomicUsize::new(0);
        static SEEN_REG: AtomicU32 = AtomicU32::new(0);
        static SEEN_HEAP: AtomicU64 = AtomicU64::new(0);
        static SEEN_OFF: AtomicU32 = AtomicU32::new(0);
        static SEEN_LEN: AtomicU32 = AtomicU32::new(0);

        extern "win64" fn fake_slow_null(_ctx_ring: *mut u8, _size: u32, _align: u32) -> *mut u8 {
            std::ptr::null_mut()
        }
        extern "win64" fn fake_write_rec(
            ctx_ring: *mut u8,
            reg_code: u32,
            heap_base: u64,
            rel_off: u32,
            len: u32,
        ) {
            WRITE_CALLS.fetch_add(1, Relaxed);
            SEEN_CTX.store(ctx_ring as usize, Relaxed);
            SEEN_REG.store(reg_code, Relaxed);
            SEEN_HEAP.store(heap_base, Relaxed);
            SEEN_OFF.store(rel_off, Relaxed);
            SEEN_LEN.store(len, Relaxed);
        }

        WRITE_CALLS.store(0, Relaxed);
        let img_size = 0x800_0000usize;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), img_size, MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(base, 0);
            for rva in [
                RING_SLOW_GFX_RVA,
                ring_rva::WRITE_DYNAMIC_CBV_REC_GFX_RVA,
                RING_BASE_GLOBAL_RVA,
                ring_rva::PUSH_CBV_HEAP_BASE_PTR_RVA,
            ] {
                let page = (base + rva) & !0xfff;
                assert!(!VirtualAlloc(page as *const _, 0x2000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            }

            let slow_stub = super::super::tail_jump_stub(fake_slow_null as *const () as usize);
            std::ptr::copy_nonoverlapping(slow_stub.as_ptr(), (base + RING_SLOW_GFX_RVA) as *mut u8, slow_stub.len());
            let write_stub = super::super::tail_jump_stub(fake_write_rec as *const () as usize);
            std::ptr::copy_nonoverlapping(
                write_stub.as_ptr(),
                (base + ring_rva::WRITE_DYNAMIC_CBV_REC_GFX_RVA) as *mut u8,
                write_stub.len(),
            );

            let page_size = 0x1000u32;
            let ring_mem = VirtualAlloc(std::ptr::null(), page_size as usize, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            assert!(!ring_mem.is_null());
            let ring_base = ring_mem as u64;
            let heap_base = 0x0000_1234_5678_0000u64;
            let records = vec![0u8; 4 * PAGE_RECORD_STRIDE];
            *((base + RING_BASE_GLOBAL_RVA) as *mut u64) = ring_base;
            *((base + ring_rva::PUSH_CBV_HEAP_BASE_PTR_RVA) as *mut u64) = heap_base;
            *((base + RING_RECORDS_GLOBAL_RVA) as *mut usize) = records.as_ptr() as usize;
            *((base + RING_PAGE_SIZE_GLOBAL_RVA) as *mut u32) = page_size;

            let mut full_ctx = vec![0u8; GFX_RING_CTX_OFFSET + 0x100];
            let ctx_ring = full_ctx.as_mut_ptr().add(GFX_RING_CTX_OFFSET);
            *(ctx_ring.add(0x90) as *mut u64) = ring_base + 512;
            *(ctx_ring.add(0x98) as *mut u32) = 512;

            let prev_base = IMAGE_BASE.swap(base, Release);
            let prev_align = MIN_ALIGN.swap(256, Release);
            let payload: [u8; 16] = [0x11; 16];

            // BNT-126: null ctx_ring, NULL+0x12780 ctx_ring, null src, and null ring alloc all bail cleanly.
            assert!(recomp_push_dynamic_cbv_gfx(std::ptr::null_mut(), 7, payload.as_ptr(), 16).is_null());
            assert!(recomp_push_dynamic_cbv_gfx(GFX_RING_CTX_OFFSET as *mut u8, 7, payload.as_ptr(), 16).is_null());
            assert!(recomp_push_dynamic_cbv_gfx(ctx_ring, 7, std::ptr::null(), 16).is_null());
            assert!(recomp_push_dynamic_cbv_gfx(ctx_ring, 7, payload.as_ptr(), 1024).is_null());
            assert_eq!(WRITE_CALLS.load(Relaxed), 0);

            // Null ctx guards on direct bound-ring setters.
            recomp_set_bound_cbv_dir(std::ptr::null_mut(), 0, std::ptr::null_mut(), 1);
            recomp_set_bound_srv_dir(std::ptr::null_mut(), 0, std::ptr::null_mut(), 1);

            // Valid push copies bytes and invokes `+0x4da8e70` with `(ctx_ring, reg_code, heap_base, rel_off, len)`.
            let dst = recomp_push_dynamic_cbv_gfx(ctx_ring, 7, payload.as_ptr(), 16);
            assert_eq!(dst as u64, ring_base + 256);
            assert_eq!(std::slice::from_raw_parts(dst, 16), &payload);
            assert_eq!(WRITE_CALLS.load(Relaxed), 1);
            assert_eq!(SEEN_CTX.load(Relaxed), ctx_ring as usize);
            assert_eq!(SEEN_REG.load(Relaxed), 7);
            assert_eq!(SEEN_HEAP.load(Relaxed), heap_base);
            assert_eq!(SEEN_OFF.load(Relaxed), 256);
            assert_eq!(SEEN_LEN.load(Relaxed), 16);

            IMAGE_BASE.store(prev_base, Release);
            MIN_ALIGN.store(prev_align, Release);
            VirtualFree(ring_mem, 0, MEM_RELEASE);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }
}
