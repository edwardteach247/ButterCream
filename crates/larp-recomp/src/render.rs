//! Clean-room Rust surgical recompilation of hot render-thread descriptor &
//! material binding functions (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_BindShaderMaterialParams` (`+0x4da8bd0`, 568 B — #4 hottest self on
//!   render threads): inlines texture handle resolution (`+0x4ee12a0`), base
//!   offset subtraction (`+0x4da8e10`), 4-byte root-constant updates
//!   (`+0x4da1210` / `+0x4e89080`), dynamic CBV record emission
//!   (`+0x4da8e30` → `+0x4da8e40` → `+0x4da8e70`), and null-slot fast paths for
//!   `+0x4da8e20` (`+0x6b10`) and `+0x4d9dcb0` (`+0x4430`).
//! - `vic_ClearBoundDescriptorSlots` (`+0x4da9ec0`, 129 B — 908 self on render
//!   threads): scans the contiguous 18 KiB pointer array `0xdb40..0x12180`
//!   (2,248 pointers = 562 × 32-byte AVX2 vectors) with `_mm256_testz_si256`
//!   instead of 2,248 scalar qword loads + branches.
//! - `vic_BindGraphicsDescriptorTables` (`+0x248c2a0`, 1,027 B — 4,293 incl on
//!   render threads) & `vic_BindComputeDescriptorTables` (`+0x248c6b0`, 935 B —
//!   978 incl): collapses the 7-hop thunk chain (`+0x2484aa0` → `+0x4d9f400` →
//!   `+0x4d9f410` → `+0x4d9f450` → `+0x49a0` → `+0x4d9d990` → `+0x4d9d9a0`)
//!   into an inline Rust `bump_alloc_fast_inner` fast path, and invokes
//!   `tables::fill_graphics_direct` / `tables::fill_compute_direct` directly in
//!   Rust with zero detour round-trips.

use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Relaxed, Release},
};

use super::{FunctionTarget, RecompStatus};

use larp_titledb::rvadb::recomp::render as rvadb;
use larp_titledb::rvadb::resolve_rva;

// ---------------------------------------------------------------------------
// Image offsets & verified prologue signatures (game_scarlett_master.exe 1.0.2.1).

pub const BIND_SHADER_PARAMS_RVA: usize = rvadb::BIND_SHADER_PARAMS_RVA;
pub const CLEAR_BOUND_SLOTS_RVA: usize = rvadb::CLEAR_BOUND_SLOTS_RVA;
pub const BIND_GFX_TABLES_RVA: usize = rvadb::BIND_GFX_TABLES_RVA;
pub const BIND_CMP_TABLES_RVA: usize = rvadb::BIND_CMP_TABLES_RVA;
pub const BIND_GFX_TABLES_ALT_RVA: usize = rvadb::BIND_GFX_TABLES_ALT_RVA;
pub const BIND_DRAW_VERTEX_STREAMS_RVA: usize = rvadb::BIND_DRAW_VERTEX_STREAMS_RVA;
pub const INDIRECT_DRAW_DISPATCH_RVA: usize = rvadb::INDIRECT_DRAW_DISPATCH_RVA;
pub const INDIRECT_DRAW_OFFSET_RVA: usize = rvadb::INDIRECT_DRAW_OFFSET_RVA;

// Callees & globals verified against Ghidra + PE disassembly.
use rvadb::{
    CLEAR_CBV_TRACKED_RVA, CLEAR_SLOTS_PRE_RVA, CLEAR_SRV_TRACKED_RVA, CMP_ALLOC_SLOW_RVA,
    CMP_ENSURE_CMDLIST_RVA, CMP_PRE_BIND_RVA, CMP_TABLE_FILL_RVA, DEFAULT_CBV_REG_RVA,
    DESC_GPU_OFFSET_RVA, DESC_STRIDE_RVA, DEVICE_PTR_RVA, DRAW_VERTEX_STREAMS_VBUF_PATCH0_RVA,
    DRAW_VERTEX_STREAMS_VBUF_PATCH1_RVA, DRAW_VERTEX_STREAMS_VBUF_PATCH_END_RVA,
    DUMMY_VB_GLOBAL_RVA, DUMMY_VB_INIT_RVA, FLUSH_STATE_FULL_RVA, FRAME_STAMP_RVA,
    GFX_ALLOC_SLOW_RVA, GFX_CBV_DIRTY_HELPER_RVA, GFX_ENSURE_CMDLIST_RVA, GFX_NULL_CBV_DESC_RVA,
    GFX_NULL_SRV_DESCS_RVA, GFX_NULL_UAV_DESCS_RVA, GFX_PRE_BIND_RVA, GFX_SRV_DIRTY_HELPER_RVA,
    GFX_TABLE_FILL_RVA, HEAP_BASE_PTR_RVA, INDIRECT_ARG_BUF_RVA, INDIRECT_CMD_SIG_RVA,
    MAP_VERTEX_SLOT_RVA, MAP_VERTEX_SLOT_TABLE_RVA, MESH_BIND_GEOM_RVA, MESH_CHECK_READY_RVA,
    PRE_DRAW_NOTIFY_RVA, RING_BASE_PTR_RVA, RING_PAGE_SIZE_RVA, RING_RECORDS_PTR_RVA,
    ROOT_CBV0_REMAP_BASE_RVA, ROOT_CBV0_REMAP_DST_RVA, ROOT_CBV0_REMAP_SIZE_RVA,
    TEX_HANDLE_TABLE_RVA, TLS_LAZY_INIT_RVA,
};

#[allow(dead_code)]
pub(crate) const BIND_SHADER_PARAMS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x28, 0x41, 0x0f, 0xb6, 0x28, 0x4c, 0x89, 0xc6, 0x48,
];

pub(crate) const CLEAR_BOUND_SLOTS_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xce, 0xe8, 0x42, 0x0b,
    0x0e, 0x00, 0xbf, 0x40, 0xdb, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x2e,
];

pub(crate) const BIND_GFX_TABLES_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48,
];

pub(crate) const BIND_CMP_TABLES_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xb9, 0x48, 0x23, 0x01, 0x00, 0x48,
];

pub(crate) const BIND_GFX_TABLES_ALT_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38, 0x48, 0x8b, 0xa9, 0x28, 0x23, 0x01, 0x00, 0x48,
];

/// First 24 bytes of `vic_BindDrawVertexStreams` (`+0x0033cc0`), stopping cleanly
/// right before `mov rcx, gs:[0x58]` at `+0x0033cd8`.
#[allow(dead_code)]
pub(crate) const BIND_DRAW_VERTEX_STREAMS_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x48, 0x48, 0x89, 0x54, 0x24, 0x38, 0x49, 0x89, 0xce,
];

pub(crate) const INDIRECT_DRAW_DISPATCH_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48,
    0x83, 0xec, 0x40, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x44, 0x89,
];

pub(crate) const INDIRECT_DRAW_OFFSET_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
    0x38, 0x48, 0x8b, 0xb9, 0xc8, 0x27, 0x01, 0x00, 0x48, 0x89, 0xd6, 0x48,
];

/// Callback into `larp_hle::rootsize::learned(compute, address, size)` so the
/// recompiled `vic_BindDrawVertexStreams` (`+0x0033cc0`) preserves `pieces.rs`'s
/// exact `gctx_set_root_srv` contract (`vbuf+0x38`, no window move, root-size
/// tracking) with zero detour overhead.
pub type RootSizeLearnedFn = fn(bool, u64, u64);

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
static MATERIAL_BIND_READY: AtomicBool = AtomicBool::new(false);
static ROOTSIZE_LEARNED: AtomicUsize = AtomicUsize::new(0);

/// Whether the native-Rust `vic_BindShaderMaterialParams` (`+0x4da8bd0`) path
/// is verified and enabled (`LARP_RECOMP=0` or `LARP_RECOMP_RENDER=0` disables).
/// Used by `apps/larp/src/heap_events.rs::material_binding` so the `heapfeed`
/// synchronization wrapper invokes native Rust instead of x86-64 guest code.
#[inline(always)]
pub fn material_bind_enabled() -> bool {
    // Written once during init before any title thread starts.
    MATERIAL_BIND_READY.load(Relaxed)
}

// ---------------------------------------------------------------------------
// 1. `vic_BindShaderMaterialParams` (`+0x4da8bd0`).

type ClearTrackedFn = unsafe extern "win64" fn(*mut u8, usize, usize, u8);
type CreateCbvFn = unsafe extern "win64" fn(*mut u8, *const CbvDesc, *mut u8);

#[repr(C)]
struct CbvDesc {
    gpu_addr: u64,
    size_bytes: u32,
}

#[cold]
#[inline(never)]
unsafe extern "C" fn create_cbv_slow_cold(dev: *mut u8, gpu_addr: u64, size_plus_15: u32, desc_dst: *mut u8) {
    unsafe {
        let desc = CbvDesc { gpu_addr, size_bytes: size_plus_15 & !15 };
        let vtable = *(dev as *const *const usize);
        let create_cbv: CreateCbvFn = std::mem::transmute(*vtable.add(0x88 / 8));
        create_cbv(dev, &desc, desc_dst);
    }
}

/// Inlined `vic_WriteDynamicCbvRecordGraphics` (`+0x4da8e70`) + `+0x4da8e30`/`+0x4da8e40`.
/// Returns `true` only when the cold COM `CreateConstantBufferView` fallback executed
/// (so callers can skip reloading `mat` pointers on the direct descriptor-write fast path).
#[inline(always)]
unsafe fn write_dynamic_cbv_gfx(
    ctx: *mut u8,
    reg_code: u16,
    buf_ptr: usize,
    cb_size: u32,
    heap_base: u64,
    dev: *mut u8,
) -> bool {
    // SAFETY: offsets verified directly against `+0x4da8e30`, `+0x4da8e40`, `+0x4da8e70`.
    unsafe {
        let rel_off = (buf_ptr as u32).wrapping_sub(heap_base as u32);
        let slot = (reg_code as usize) >> 2;
        // `ctx + 0x12780 - 0xb340 = ctx + 0x7440`
        let slot_base = ctx.add(0x7440 + (slot << 6));

        (slot_base.add(0x08) as *mut u32).write(cb_size >> 4);
        let flags_ptr = slot_base.add(0x0c) as *mut u16;
        let old_flags = (slot_base.add(0x0c) as *const u32).read();
        flags_ptr.write(((old_flags & 0xffff_f000) | 0x10) as u16);
        (slot_base.add(0x14) as *mut u32).write(rel_off);
        (slot_base.add(0x20) as *mut u64).write(0);

        let desc_dst = *(slot_base.add(0x38) as *const *mut u8);
        let gpu_addr = heap_base.wrapping_add(rel_off as u64);
        let size_plus_15 = cb_size.wrapping_add(15);

        let aliased = if *dev.add(0x18) == 0 {
            (desc_dst as *mut u64).write(gpu_addr.wrapping_add(0x0010_0000_0000_0000));
            (desc_dst.add(8) as *mut u64)
                .write(0x0002_403c_0000_0000u64 | ((size_plus_15 >> 4) as u64));
            false
        } else {
            create_cbv_slow_cold(dev, gpu_addr, size_plus_15, desc_dst);
            true
        };

        // `ctx + 0x12780 - 0x12760 = ctx + 0x20`; `ctx + 0x12780 - 0xd240 = ctx + 0x5540`.
        let dirty = ctx.add(0x20) as *mut u64;
        dirty.write(dirty.read() | (0x1000u64 << (reg_code & 3)));
        (ctx.add(0x5540 + slot * 8) as *mut *mut u8).write(slot_base);
        aliased
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn clear_tracked_slot_cold(ctx: *mut u8, slot: usize, base: usize, rva: usize) {
    unsafe {
        let clear_fn: ClearTrackedFn = std::mem::transmute(base + rva);
        clear_fn(ctx, slot, 0, 1);
    }
}

/// Fast-path for `+0x4da8e20` → `+0x6b10`: skips the call entirely when the
/// tracked slot at `ctx + 0xdb40 + slot * 8` is already zero.
#[inline(always)]
unsafe fn clear_tracked_cbv_slot(ctx: *mut u8, slot: usize, base: usize) -> bool {
    // SAFETY: matches `+0x6b10` lines `140006b1d..140006b6f`.
    unsafe {
        if *(ctx.add(0xdb40 + slot * 8) as *const usize) != 0 {
            clear_tracked_slot_cold(ctx, slot, base, CLEAR_CBV_TRACKED_RVA);
            true
        } else {
            false
        }
    }
}

/// Fast-path for `+0x4d9dcb0` → `+0x4430`: skips the call entirely when the
/// tracked slot at `ctx + 0xe800 + slot * 8` is already zero.
#[inline(always)]
unsafe fn clear_tracked_srv_slot(ctx: *mut u8, slot: usize, base: usize) {
    // SAFETY: matches `+0x4430` lines `14000443d..14000448f`.
    unsafe {
        if *(ctx.add(0xe800 + slot * 8) as *const usize) != 0 {
            clear_tracked_slot_cold(ctx, slot, base, CLEAR_SRV_TRACKED_RVA);
        }
    }
}

/// Inlined `+0x4ee12a0`: resolves an already-loaded shader texture/resource slot entry.
#[inline(always)]
unsafe fn resolve_material_resource_raw(raw: usize, global_tbl: *const u8) -> usize {
    // SAFETY: verified against `+0x4ee12a0`.
    unsafe {
        if (raw as isize) >= 0 {
            return raw;
        }
        let masked = raw & 0x7fff_ffff_ffff_ffff;
        if masked == 0 {
            return raw;
        }
        let handle = *((masked as *const u8).add(6) as *const u16) as usize;
        let entry = global_tbl.add(handle << 4);
        let flags = (entry.add(0x0c) as *const u32).read();
        let b14 = entry.add(0x0e).read();
        if b14.min(flags as u8) == 0 {
            return 0;
        }
        let obj = *(entry as *const *const u8);
        *(obj.add(0x28) as *const usize)
    }
}

/// Callback invoked by [`recomp_bind_shader_material_params_fused`] when an
/// unstamped (`stamp == 0`) material texture-index table or CBV block handle is
/// encountered right before it is bound and stamped (`heapfeed::written`).
pub type UnstampedMaterialFn = unsafe fn(ptr: usize, bytes: usize);

/// Sentinel `param_idx` for [`reload_aliased_material_state_cold`] selecting
/// the default-CBV branch (re-reads index from reloaded `*m00` and leaves
/// `size_map`/`reg_map` null). Dynamic CBV bytecode indices are `u8` (`0..=255`).
const DEFAULT_CBV_RELOAD_IDX: usize = usize::MAX;

#[repr(C)]
struct AliasedMaterialState {
    m00: *const u8,
    buf_tbl: *mut u8,
    size_map: *const u16,
    reg_map: *const u16,
    heap_base: u64,
    dev: *mut u8,
}

/// Shared cold reload + frame-stamp helper for both CBV branches of
/// `bind_shader_material_params_inner`. Keeps the hot non-aliased path and
/// dynamic-CBV loop compact and marks `if aliased` cold so LLVM places the
/// reload trampoline out of line (cutting IC/ITLB footprint in `material_binding`).
#[cold]
#[inline(never)]
unsafe extern "C" fn reload_aliased_material_state_cold(
    mat: *const u8,
    base: usize,
    stamp_now: u64,
    param_idx: usize,
    out: *mut AliasedMaterialState,
) {
    // SAFETY: called only after a CBV slow path (`create_cbv_slow_cold` or
    // `clear_tracked_slot_cold`) returned `aliased = true` with valid `mat`,
    // `base`, and `out`.
    unsafe {
        let m0 = *(mat as *const *const u8);
        let m00 = *(m0 as *const *const u8);
        let buf_tbl = *(mat.add(0x30) as *const *mut u8);
        let heap_base = *((base + HEAP_BASE_PTR_RVA) as *const u64);
        let dev = *((base + DEVICE_PTR_RVA) as *const *mut u8);
        let (size_map, reg_map, idx) = if param_idx == DEFAULT_CBV_RELOAD_IDX {
            (std::ptr::null(), std::ptr::null(), (*m00) as usize)
        } else {
            (
                *(m00.add(0x18) as *const *const u16),
                *(m00.add(0x28) as *const *const u16),
                param_idx,
            )
        };
        let sp = buf_tbl.add((idx << 4) + 8) as *mut u64;
        if sp.read() != stamp_now {
            sp.write(stamp_now);
        }
        out.write(AliasedMaterialState {
            m00,
            buf_tbl,
            size_map,
            reg_map,
            heap_base,
            dev,
        });
    }
}

/// Core implementation of `vic_BindShaderMaterialParams` (`+0x4da8bd0`), fused
/// with `heap_events::material_binding` (`V3-2.8`):
/// - Walks `mat` and `bc` ONCE (hoisting `m0`, `m00`, `buf_tbl`, `res_tbl`,
///   `slot_map`, `size_map`, `reg_map`, `stamp_now` out of the hot loops).
/// - Prefetches ahead by 2 entries on texture and CBV handle arrays (`_mm_prefetch`).
/// - When `on_unstamped` is `Some`, announces any `stamp == 0` table/block handle
///   BEFORE writing `stamp_now` and returns `saw_zero`.
#[inline(always)]
unsafe fn bind_shader_material_params_inner(
    mat: *const u8,
    ctx: *mut u8,
    mut bc: *const u8,
    base: usize,
    on_unstamped: Option<UnstampedMaterialFn>,
) -> bool {
    let mut saw_zero = false;
    // SAFETY: all offsets verified against `+0x4da8bd0` disassembly and `heap_events.rs`.
    unsafe {
        let m0 = *(mat as *const *const u8);
        let mut m00 = *(m0 as *const *const u8);
        let mut buf_tbl = *(mat.add(0x30) as *const *mut u8);
        // Hoist per-call global reads once (kept live per call, never cached across frames).
        let stamp_now = *((base + FRAME_STAMP_RVA) as *const u32) as u64;
        let mut heap_base = *((base + HEAP_BASE_PTR_RVA) as *const u64);
        let mut dev = *((base + DEVICE_PTR_RVA) as *const *mut u8);
        let global_tbl = *((base + TEX_HANDLE_TABLE_RVA) as *const *const u8);
        let b0 = *bc;

        if b0 != 0xff {
            let idx = (*m00) as usize;
            let entry = buf_tbl.add(idx << 4);
            let buf_ptr = *(entry as *const usize);
            let stamp_ptr = entry.add(8) as *mut u64;
            let old_stamp = stamp_ptr.read();
            if let Some(cb) = on_unstamped
                && !buf_tbl.is_null()
                && buf_ptr != 0
                && old_stamp == 0
            {
                let slots = usize::from(*m0.add(0xcfd));
                if slots != 0 {
                    saw_zero = true;
                    cb(buf_ptr, slots * 4);
                }
            }
            let rel = buf_ptr.wrapping_sub(heap_base as usize) as u32;
            let slot = (b0 & 0x7f) as usize;

            // Inlined `+0x4da1210` (b0 >= 0) / `+0x4e89080` → `+0x4e89380` (b0 < 0), 1 dword.
            let dst_off = if (b0 & 0x80) == 0 { 0x47a48 } else { 0x475a0 };
            let dst = ctx.add(dst_off + slot * 4) as *mut u32;
            if *dst != rel {
                *dst = rel;
                let dirty_byte = ctx.add(0x24);
                *dirty_byte |= 0x40;
            }
            // Skip redundant store when already stamped for this frame so shared material
            // handles stay in Shared (S) state across concurrent subrender workers (0 RFOs).
            if old_stamp != stamp_now {
                stamp_ptr.write(stamp_now);
            }
        } else if *bc.add(1) != 0 {
            let cb_words = *m0.add(0xcfd) as u32;
            let idx = (*m00) as usize;
            let entry = buf_tbl.add(idx << 4);
            let buf_ptr = *(entry as *const usize);
            let stamp_ptr = entry.add(8) as *mut u64;
            let old_stamp = stamp_ptr.read();
            if let Some(cb) = on_unstamped
                && !buf_tbl.is_null()
                && buf_ptr != 0
                && cb_words != 0
                && old_stamp == 0
            {
                saw_zero = true;
                cb(buf_ptr, (cb_words as usize) * 4);
            }
            let mut aliased = false;
            if cb_words != 0 {
                let reg_code = *((base + DEFAULT_CBV_REG_RVA) as *const u16);
                if reg_code != 0 {
                    aliased |= write_dynamic_cbv_gfx(ctx, reg_code, buf_ptr, cb_words << 2, heap_base, dev);
                    let slot = (reg_code as usize) >> 2;
                    aliased |= clear_tracked_cbv_slot(ctx, slot, base);
                    (ctx.add(0x70c0 + slot * 2) as *mut u16).write(0);
                }
            }
            if aliased {
                let mut reloaded = std::mem::MaybeUninit::<AliasedMaterialState>::uninit();
                reload_aliased_material_state_cold(
                    mat,
                    base,
                    stamp_now,
                    DEFAULT_CBV_RELOAD_IDX,
                    reloaded.as_mut_ptr(),
                );
                let r = reloaded.assume_init();
                m00 = r.m00;
                buf_tbl = r.buf_tbl;
                heap_base = r.heap_base;
                dev = r.dev;
            } else if old_stamp != stamp_now {
                stamp_ptr.write(stamp_now);
            }
        }

        let tex_count = *bc.add(2) as usize;
        bc = bc.add(3);

        // Bind texture / SRV slots with hoisted pointers + register-carried prefetch
        // (avoids reloading `*bc` and `*res_tbl.add(param_idx)` after the 1-ahead peek;
        // 2-ahead prefetches gated on `tex_count >= 4` to avoid wasted walks on small materials).
        if tex_count != 0 {
            let res_tbl = *(mat.add(0x10) as *const *const usize);
            let slot_map = *(m00.add(0x30) as *const *const u16);
            let mut param_idx = *bc as usize;
            let mut cur_raw = *res_tbl.add(param_idx);
            #[cfg(target_arch = "x86_64")]
            if tex_count >= 4 {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let next1 = *bc.add(1) as usize;
                _mm_prefetch(res_tbl.add(next1).cast(), _MM_HINT_T0);
                _mm_prefetch(slot_map.add(next1).cast(), _MM_HINT_T0);
            }
            for i in 0..tex_count {
                let (next_idx, next_raw) = if i + 1 < tex_count {
                    #[cfg(target_arch = "x86_64")]
                    if tex_count >= 4 && i + 2 < tex_count {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        let next2 = *bc.add(2) as usize;
                        _mm_prefetch(res_tbl.add(next2).cast(), _MM_HINT_T0);
                        _mm_prefetch(slot_map.add(next2).cast(), _MM_HINT_T0);
                    }
                    let next1 = *bc.add(1) as usize;
                    let raw1 = *res_tbl.add(next1);
                    #[cfg(target_arch = "x86_64")]
                    if (raw1 as isize) < 0 {
                        let masked1 = raw1 & 0x7fff_ffff_ffff_ffff;
                        if masked1 != 0 {
                            std::arch::x86_64::_mm_prefetch(
                                (masked1 as *const u8).add(6).cast(),
                                std::arch::x86_64::_MM_HINT_T0,
                            );
                        }
                    }
                    (next1, raw1)
                } else {
                    (0, 0)
                };
                let reg_code = *slot_map.add(param_idx);
                if reg_code != 0 {
                    let tex_val = resolve_material_resource_raw(cur_raw, global_tbl);
                    let slot = (reg_code as usize) >> 2;
                    let cur = ctx.add(0x40 + slot * 8) as *mut usize;
                    if *cur != tex_val {
                        *cur = tex_val;
                        let dirty = ctx.add(0x20) as *mut u64;
                        dirty.write(dirty.read() | (1u64 << (reg_code & 3)));
                        clear_tracked_srv_slot(ctx, slot, base);
                        (ctx.add(0x6200 + slot * 2) as *mut u16).write(0);
                    }
                }
                bc = bc.add(1);
                param_idx = next_idx;
                cur_raw = next_raw;
            }
        }

        // Bind dynamic CBV slots with hoisted maps/globals + fused unstamped check
        // (2-ahead prefetches gated on `cbv_count >= 4`).
        let cbv_count = *bc as usize;
        if cbv_count != 0 {
            let mut size_map = *(m00.add(0x18) as *const *const u16);
            let mut reg_map = *(m00.add(0x28) as *const *const u16);
            let blocks_n = (*m00) as usize;
            #[cfg(target_arch = "x86_64")]
            if cbv_count >= 4 {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let n1 = *bc.add(2) as usize;
                _mm_prefetch(buf_tbl.add(n1 << 4).cast(), _MM_HINT_T0);
                _mm_prefetch(size_map.add(n1).cast(), _MM_HINT_T0);
                _mm_prefetch(reg_map.add(n1).cast(), _MM_HINT_T0);
            }
            for i in 0..cbv_count {
                #[cfg(target_arch = "x86_64")]
                if cbv_count >= 4 && i + 2 < cbv_count {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    let next_idx = *bc.add(i + 3) as usize;
                    _mm_prefetch(buf_tbl.add(next_idx << 4).cast(), _MM_HINT_T0);
                    _mm_prefetch(size_map.add(next_idx).cast(), _MM_HINT_T0);
                    _mm_prefetch(reg_map.add(next_idx).cast(), _MM_HINT_T0);
                }
                let param_idx = *bc.add(i + 1) as usize;
                let cb_size = *size_map.add(param_idx) as u32;
                let entry = buf_tbl.add(param_idx << 4);
                let buf_ptr = *(entry as *const usize);
                let stamp_ptr = entry.add(8) as *mut u64;
                let old_stamp = stamp_ptr.read();
                if let Some(cb) = on_unstamped
                    && !buf_tbl.is_null()
                    && param_idx < blocks_n
                    && old_stamp == 0
                {
                    saw_zero = true;
                    if buf_ptr != 0 && cb_size != 0 {
                        cb(buf_ptr, cb_size as usize);
                    }
                }
                let mut aliased = false;
                if cb_size != 0 {
                    let reg_code = *reg_map.add(param_idx);
                    if reg_code != 0 {
                        aliased |= write_dynamic_cbv_gfx(ctx, reg_code, buf_ptr, cb_size, heap_base, dev);
                        let slot = (reg_code as usize) >> 2;
                        aliased |= clear_tracked_cbv_slot(ctx, slot, base);
                        (ctx.add(0x70c0 + slot * 2) as *mut u16).write(0);
                    }
                }
                if aliased {
                    let mut reloaded = std::mem::MaybeUninit::<AliasedMaterialState>::uninit();
                    reload_aliased_material_state_cold(
                        mat,
                        base,
                        stamp_now,
                        param_idx,
                        reloaded.as_mut_ptr(),
                    );
                    let r = reloaded.assume_init();
                    buf_tbl = r.buf_tbl;
                    size_map = r.size_map;
                    reg_map = r.reg_map;
                    heap_base = r.heap_base;
                    dev = r.dev;
                } else if old_stamp != stamp_now {
                    stamp_ptr.write(stamp_now);
                }
            }
        }
    }
    saw_zero
}

pub extern "win64" fn recomp_bind_shader_material_params(
    mat: *const u8,
    ctx: *mut u8,
    bc: *const u8,
) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: `IMAGE_BASE` is set once before detours are installed.
    let _ = unsafe { bind_shader_material_params_inner(mat, ctx, bc, base, None) };
}

/// Single-pass fused entry point for `heap_events::material_binding` (`V3-2.8`),
/// returning `saw_zero` so `heap_events` can skip `SeqCst` / `setters_done` when
/// every handle was already stamped and no setter touched this material stripe.
#[inline]
pub unsafe fn recomp_bind_shader_material_params_fused(
    mat: *const u8,
    ctx: *mut u8,
    bc: *const u8,
    on_unstamped: UnstampedMaterialFn,
) -> bool {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { bind_shader_material_params_inner(mat, ctx, bc, base, Some(on_unstamped)) }
}

// ---------------------------------------------------------------------------
// 2. `vic_ClearBoundDescriptorSlots` (`+0x4da9ec0`) with AVX2 zero-skipping.

type ClearPreFn = unsafe extern "win64" fn(*mut u8);
#[cfg(test)]
type ReleaseSlotFn = unsafe extern "win64" fn(*mut u8, usize);

const CLEAR_SLOTS_START: usize = 0xdb40;
const CLEAR_SLOTS_END: usize = 0x12180;
const CLEAR_SLOTS_COUNT: usize = (CLEAR_SLOTS_END - CLEAR_SLOTS_START) / 8; // 2,248 pointers
const _: () = assert!(CLEAR_SLOTS_COUNT.is_multiple_of(8));

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn drain_slots_block_avx512<F: FnMut(*mut u8, usize)>(
    ctx: *mut u8,
    p: *mut usize,
    vecs: usize,
    release: &mut F,
) {
    use std::arch::x86_64::{__m512i, _mm512_loadu_si512, _mm512_test_epi64_mask};
    for v_idx in 0..vecs {
        let off = v_idx * 8;
        let v = unsafe { _mm512_loadu_si512(p.add(off) as *const __m512i) };
        let mut mask = _mm512_test_epi64_mask(v, v);
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let slot_ptr = unsafe { p.add(off + k) };
            let val = unsafe { slot_ptr.read() };
            // `mask` from `_mm512_test_epi64_mask(v, v)` already proves `val != 0`.
            release(ctx, val);
            unsafe { slot_ptr.write(0) };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn clear_slots_avx512_with<F: FnMut(*mut u8, usize)>(ctx: *mut u8, mut release: F) {
    use std::arch::x86_64::{
        __m512i, _mm512_loadu_si512, _mm512_or_si512, _mm512_ternarylogic_epi64,
        _mm512_test_epi64_mask,
    };

    const _: () = assert!(CLEAR_SLOTS_COUNT == 17 * 128 + 72);
    const FULL_END: usize = 17 * 128;

    let base_ptr = unsafe { ctx.add(CLEAR_SLOTS_START) as *mut usize };
    let mut i = 0usize;
    // Unroll 16 ZMMs (128 pointers = 1024 bytes/iter) with 3-input `vpternlogq(0xFE)`
    // OR reduction (7 ternary ORs + 1 binary OR = 8 ops for 16 ZMMs); halves loop
    // iterations & branch checks on the 95.8% all-zero scan while keeping the
    // non-zero drain outlined.
    while i < FULL_END {
        let p = unsafe { base_ptr.add(i) };
        let v0 = unsafe { _mm512_loadu_si512(p as *const __m512i) };
        let v1 = unsafe { _mm512_loadu_si512(p.add(8) as *const __m512i) };
        let v2 = unsafe { _mm512_loadu_si512(p.add(16) as *const __m512i) };
        let v3 = unsafe { _mm512_loadu_si512(p.add(24) as *const __m512i) };
        let v4 = unsafe { _mm512_loadu_si512(p.add(32) as *const __m512i) };
        let v5 = unsafe { _mm512_loadu_si512(p.add(40) as *const __m512i) };
        let v6 = unsafe { _mm512_loadu_si512(p.add(48) as *const __m512i) };
        let v7 = unsafe { _mm512_loadu_si512(p.add(56) as *const __m512i) };
        let v8 = unsafe { _mm512_loadu_si512(p.add(64) as *const __m512i) };
        let v9 = unsafe { _mm512_loadu_si512(p.add(72) as *const __m512i) };
        let v10 = unsafe { _mm512_loadu_si512(p.add(80) as *const __m512i) };
        let v11 = unsafe { _mm512_loadu_si512(p.add(88) as *const __m512i) };
        let v12 = unsafe { _mm512_loadu_si512(p.add(96) as *const __m512i) };
        let v13 = unsafe { _mm512_loadu_si512(p.add(104) as *const __m512i) };
        let v14 = unsafe { _mm512_loadu_si512(p.add(112) as *const __m512i) };
        let v15 = unsafe { _mm512_loadu_si512(p.add(120) as *const __m512i) };
        let a = _mm512_ternarylogic_epi64::<0xFE>(v0, v1, v2);
        let b = _mm512_ternarylogic_epi64::<0xFE>(v3, v4, v5);
        let c = _mm512_ternarylogic_epi64::<0xFE>(v6, v7, v8);
        let d = _mm512_ternarylogic_epi64::<0xFE>(v9, v10, v11);
        let e = _mm512_ternarylogic_epi64::<0xFE>(v12, v13, v14);
        let f = _mm512_ternarylogic_epi64::<0xFE>(a, b, c);
        let g = _mm512_ternarylogic_epi64::<0xFE>(d, e, v15);
        let any = _mm512_or_si512(f, g);
        if _mm512_test_epi64_mask(any, any) != 0 {
            unsafe { drain_slots_block_avx512(ctx, p, 16, &mut release) };
        }
        i += 128;
    }
    // Exact static 72-slot (9-ZMM) tail (`2,248 = 17 * 128 + 72`): perfect 3-ary tree.
    let tail_p = unsafe { base_ptr.add(FULL_END) };
    let t0 = unsafe { _mm512_loadu_si512(tail_p as *const __m512i) };
    let t1 = unsafe { _mm512_loadu_si512(tail_p.add(8) as *const __m512i) };
    let t2 = unsafe { _mm512_loadu_si512(tail_p.add(16) as *const __m512i) };
    let t3 = unsafe { _mm512_loadu_si512(tail_p.add(24) as *const __m512i) };
    let t4 = unsafe { _mm512_loadu_si512(tail_p.add(32) as *const __m512i) };
    let t5 = unsafe { _mm512_loadu_si512(tail_p.add(40) as *const __m512i) };
    let t6 = unsafe { _mm512_loadu_si512(tail_p.add(48) as *const __m512i) };
    let t7 = unsafe { _mm512_loadu_si512(tail_p.add(56) as *const __m512i) };
    let t8 = unsafe { _mm512_loadu_si512(tail_p.add(64) as *const __m512i) };
    let ta = _mm512_ternarylogic_epi64::<0xFE>(t0, t1, t2);
    let tb = _mm512_ternarylogic_epi64::<0xFE>(t3, t4, t5);
    let tc = _mm512_ternarylogic_epi64::<0xFE>(t6, t7, t8);
    let t_any = _mm512_ternarylogic_epi64::<0xFE>(ta, tb, tc);
    if _mm512_test_epi64_mask(t_any, t_any) != 0 {
        unsafe { drain_slots_block_avx512(ctx, tail_p, 9, &mut release) };
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn clear_slots_avx512(ctx: *mut u8, release: ReleaseSlotFn) {
    unsafe { clear_slots_avx512_with(ctx, |c, v| release(c, v)) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn clear_slots_avx2_with<F: FnMut(*mut u8, usize)>(ctx: *mut u8, mut release: F) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256};

    let base_ptr = unsafe { ctx.add(CLEAR_SLOTS_START) as *mut usize };
    let mut i = 0usize;
    while i + 16 <= CLEAR_SLOTS_COUNT {
        let p = unsafe { base_ptr.add(i) };
        let v0 = unsafe { _mm256_loadu_si256(p as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(p.add(4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(p.add(8) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(p.add(12) as *const __m256i) };
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            for (off, v) in [(0usize, v0), (4, v1), (8, v2), (12, v3)] {
                if _mm256_testz_si256(v, v) == 0 {
                    for k in 0..4 {
                        let slot_ptr = unsafe { p.add(off + k) };
                        let val = unsafe { slot_ptr.read() };
                        if val != 0 {
                            release(ctx, val);
                            unsafe { slot_ptr.write(0) };
                        }
                    }
                }
            }
        }
        i += 16;
    }
    while i < CLEAR_SLOTS_COUNT {
        let p = unsafe { base_ptr.add(i) };
        let v = unsafe { _mm256_loadu_si256(p as *const __m256i) };
        if _mm256_testz_si256(v, v) == 0 {
            for k in 0..4 {
                let slot_ptr = unsafe { p.add(k) };
                let val = unsafe { slot_ptr.read() };
                if val != 0 {
                    release(ctx, val);
                    unsafe { slot_ptr.write(0) };
                }
            }
        }
        i += 4;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn clear_slots_avx2(ctx: *mut u8, release: ReleaseSlotFn) {
    unsafe { clear_slots_avx2_with(ctx, |c, v| release(c, v)) };
}

unsafe fn clear_slots_scalar_with<F: FnMut(*mut u8, usize)>(ctx: *mut u8, mut release: F) {
    let base_ptr = unsafe { ctx.add(CLEAR_SLOTS_START) as *mut usize };
    for i in 0..CLEAR_SLOTS_COUNT {
        let slot_ptr = unsafe { base_ptr.add(i) };
        let val = unsafe { slot_ptr.read() };
        if val != 0 {
            release(ctx, val);
            unsafe { slot_ptr.write(0) };
        }
    }
}

#[cfg(test)]
unsafe fn clear_slots_scalar(ctx: *mut u8, release: ReleaseSlotFn) {
    unsafe { clear_slots_scalar_with(ctx, |c, v| release(c, v)) };
}

/// Direct AVX-512F detour entry installed at load time on AVX-512 hosts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
pub unsafe extern "win64" fn recomp_clear_bound_descriptor_slots_avx512(ctx: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe {
        let pre: ClearPreFn = std::mem::transmute(base + CLEAR_SLOTS_PRE_RVA);
        pre(ctx);
        let ring_base = *((base + RING_BASE_PTR_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_PTR_RVA) as *const usize);
        let release = |c: *mut u8, val: usize| {
            let _ = super::ring::release_page_users_inner(
                c,
                val as *mut u8,
                ring_base,
                page_size,
                records_base,
            );
        };
        clear_slots_avx512_with(ctx, release);
    }
}

pub extern "win64" fn recomp_clear_bound_descriptor_slots(ctx: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: matches `+0x4da9ec0` exactly; inlines `+0x4da9f50` (`MEM_ReleaseConstantRingPageForPtr`)
    // with hoisted ring globals to avoid indirect detour + per-slot global reloads.
    unsafe {
        let pre: ClearPreFn = std::mem::transmute(base + CLEAR_SLOTS_PRE_RVA);
        pre(ctx);
        let ring_base = *((base + RING_BASE_PTR_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_PTR_RVA) as *const usize);
        let release = |c: *mut u8, val: usize| {
            let _ = super::ring::release_page_users_inner(
                c,
                val as *mut u8,
                ring_base,
                page_size,
                records_base,
            );
        };
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                clear_slots_avx512_with(ctx, release);
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                clear_slots_avx2_with(ctx, release);
                return;
            }
        }
        clear_slots_scalar_with(ctx, release);
    }
}

// ---------------------------------------------------------------------------
// 3. `vic_BindGraphicsDescriptorTables` (`+0x248c2a0`) &
//    `vic_BindComputeDescriptorTables` (`+0x248c6b0`).

/// One descriptor-table bind entry matching `larp_gpu::list::DirectTableEntry`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct DirectTableEntry {
    slot: u32,
    _pad: u32,
    handle: u64,
    layout: u64,
}

/// Direct `larp-gpu::list` function pointers registered at startup to bypass
/// the always-false inline ring check (`put == 0`) and COM vtable double
/// dereferences on hot render-thread calls.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DirectListHooks {
    pub vtable_std: usize,
    pub vtable_newer: usize,
    pub set_pipeline: usize,
    pub set_cmp_table: usize,
    pub set_gfx_table: usize,
    pub set_cmp_tables_batch: usize,
    pub set_gfx_tables_batch: usize,
    pub orig_gfx_fill: usize,
    pub orig_cmp_fill: usize,
    pub set_cmp_constants: usize,
    pub set_gfx_constants: usize,
    pub set_cmp_srv: usize,
    pub set_gfx_srv: usize,
    pub set_cmp_uav: usize,
    pub set_gfx_uav: usize,
    pub execute_indirect: usize,
    pub execute_indirect_gfx_va: usize,
    pub execute_indirect_gfx_buf: usize,
}

static DIRECT_VT_STD: AtomicUsize = AtomicUsize::new(0);
static DIRECT_VT_NEWER: AtomicUsize = AtomicUsize::new(0);
static DIRECT_SET_PSO: AtomicUsize = AtomicUsize::new(0);
static DIRECT_CMP_TABLE: AtomicUsize = AtomicUsize::new(0);
static DIRECT_GFX_TABLE: AtomicUsize = AtomicUsize::new(0);
static DIRECT_CMP_TABLES_BATCH: AtomicUsize = AtomicUsize::new(0);
static DIRECT_GFX_TABLES_BATCH: AtomicUsize = AtomicUsize::new(0);
static ORIG_GFX_FILL: AtomicUsize = AtomicUsize::new(0);
static ORIG_CMP_FILL: AtomicUsize = AtomicUsize::new(0);
static DIRECT_CMP_CONSTS: AtomicUsize = AtomicUsize::new(0);
static DIRECT_GFX_CONSTS: AtomicUsize = AtomicUsize::new(0);
static DIRECT_CMP_SRV: AtomicUsize = AtomicUsize::new(0);
static DIRECT_GFX_SRV: AtomicUsize = AtomicUsize::new(0);
static DIRECT_CMP_UAV: AtomicUsize = AtomicUsize::new(0);
static DIRECT_GFX_UAV: AtomicUsize = AtomicUsize::new(0);
static DIRECT_EXEC_INDIRECT: AtomicUsize = AtomicUsize::new(0);
static DIRECT_EXEC_INDIRECT_GFX_VA: AtomicUsize = AtomicUsize::new(0);
static DIRECT_EXEC_INDIRECT_GFX_BUF: AtomicUsize = AtomicUsize::new(0);
static FLUSH_RELAYS_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Records which flush entry points `grc_flush` already hooked with relays
/// (`bit 0 = draw_bindings / Alt`, `bit 1 = compute_wide / Gfx`, `bit 2 = compute_narrow / Cmp`)
/// so `apply` logs an informational relay-chained message instead of a misleading
/// prologue-differs warning (`GH #89` / `BNT-059`).
pub fn set_flush_relays_mask(mask: u8) {
    FLUSH_RELAYS_MASK.store(mask, Release);
}

#[inline]
const fn flush_relay_bit(offset: usize) -> u8 {
    match offset {
        BIND_GFX_TABLES_ALT_RVA => 1 << 0,
        BIND_GFX_TABLES_RVA => 1 << 1,
        BIND_CMP_TABLES_RVA => 1 << 2,
        _ => 0,
    }
}

/// Registers `larp-gpu::list` direct entry points. Must be called before title threads spawn.
pub fn set_direct_list_hooks(hooks: DirectListHooks) {
    DIRECT_SET_PSO.store(hooks.set_pipeline, Relaxed);
    DIRECT_CMP_TABLE.store(hooks.set_cmp_table, Relaxed);
    DIRECT_GFX_TABLE.store(hooks.set_gfx_table, Relaxed);
    DIRECT_CMP_TABLES_BATCH.store(hooks.set_cmp_tables_batch, Relaxed);
    DIRECT_GFX_TABLES_BATCH.store(hooks.set_gfx_tables_batch, Relaxed);
    ORIG_GFX_FILL.store(hooks.orig_gfx_fill, Relaxed);
    ORIG_CMP_FILL.store(hooks.orig_cmp_fill, Relaxed);
    DIRECT_CMP_CONSTS.store(hooks.set_cmp_constants, Relaxed);
    DIRECT_GFX_CONSTS.store(hooks.set_gfx_constants, Relaxed);
    DIRECT_CMP_SRV.store(hooks.set_cmp_srv, Relaxed);
    DIRECT_GFX_SRV.store(hooks.set_gfx_srv, Relaxed);
    DIRECT_CMP_UAV.store(hooks.set_cmp_uav, Relaxed);
    DIRECT_GFX_UAV.store(hooks.set_gfx_uav, Relaxed);
    DIRECT_EXEC_INDIRECT.store(hooks.execute_indirect, Relaxed);
    DIRECT_EXEC_INDIRECT_GFX_VA.store(hooks.execute_indirect_gfx_va, Relaxed);
    DIRECT_EXEC_INDIRECT_GFX_BUF.store(hooks.execute_indirect_gfx_buf, Relaxed);
    DIRECT_VT_STD.store(hooks.vtable_std, Release);
    DIRECT_VT_NEWER.store(hooks.vtable_newer, Release);
    tracing::info!(
        direct_table_bridge = hooks.orig_gfx_fill != 0 && hooks.set_gfx_tables_batch != 0,
        "surgical recomp [render]: direct larp-gpu::list bypass active"
    );
}

#[inline(always)]
unsafe fn is_direct_larp_list(cmd_list: *mut u8) -> bool {
    let vt_newer = DIRECT_VT_NEWER.load(Relaxed);
    if vt_newer == 0 {
        return false;
    }
    let vt = unsafe { *(cmd_list as *const usize) };
    vt == vt_newer || vt == DIRECT_VT_STD.load(Relaxed)
}

type VoidCtxFn = unsafe extern "win64" fn(*mut u8);
type SetPsoVtableFn = unsafe extern "win64" fn(*mut u8, *const u8);
type SetRootSigVtableFn = unsafe extern "win64" fn(*mut u8, *const u8);
type SetRootTableVtableFn = unsafe extern "win64" fn(*mut u8, u32, u64);
type SetRootTablesBatchFn = unsafe extern "C" fn(*mut u8, *const DirectTableEntry, usize);
type SetRootViewVtableFn = unsafe extern "win64" fn(*mut u8, u32, u64);
type SetRootConstsVtableFn = unsafe extern "win64" fn(*mut u8, u32, u32, *const u32, u32);
type RingAllocSlowFn = unsafe extern "win64" fn(*mut u8, u32, u32) -> *mut u8;
type FillTableFn = unsafe extern "win64" fn(*mut u8, *const u8, *mut u8);

#[inline(always)]
unsafe fn emit_root_table(cmd_list: *mut u8, root_idx: u32, gpu_handle: u64) {
    // SAFETY: exact D3D12.X packet encoding verified against `+0x248c42c..+0x248c46b`.
    unsafe {
        if is_direct_larp_list(cmd_list) {
            let f: SetRootTableVtableFn = std::mem::transmute(DIRECT_CMP_TABLE.load(Relaxed));
            f(cmd_list, root_idx, gpu_handle);
            return;
        }
        let cur = *(cmd_list.add(0x18) as *const *mut u8);
        let end = *(cmd_list.add(0x30) as *const *mut u8);
        if cur < end {
            let hdr = *(cmd_list.add(0x344 + (root_idx as usize) * 4) as *const u32);
            if hdr <= 0x3fff_ffff {
                *cmd_list.add(0x140) = 1;
            }
            (cur as *mut u32).write(hdr);
            (cur.add(4) as *mut u32).write(gpu_handle as u32);
            (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(8));
        } else {
            let vt = *(cmd_list as *const *const usize);
            let f: SetRootTableVtableFn = std::mem::transmute(*vt.add(0x118 / 8));
            f(cmd_list, root_idx, gpu_handle);
        }
    }
}

#[inline(always)]
unsafe fn emit_root_view(cmd_list: *mut u8, root_idx: u32, gpu_va: u64, vtable_off: usize) {
    // SAFETY: exact D3D12.X packet encoding verified against `+0x248c4ed..+0x248c52d`.
    unsafe {
        if is_direct_larp_list(cmd_list) {
            let fn_addr = if vtable_off == 0x158 {
                DIRECT_CMP_SRV.load(Relaxed)
            } else {
                DIRECT_CMP_UAV.load(Relaxed)
            };
            let f: SetRootViewVtableFn = std::mem::transmute(fn_addr);
            f(cmd_list, root_idx, gpu_va);
            return;
        }
        let cur = *(cmd_list.add(0x18) as *const *mut u8);
        let end = *(cmd_list.add(0x30) as *const *mut u8);
        if cur < end {
            let hdr = *(cmd_list.add(0x344 + (root_idx as usize) * 4) as *const u32);
            if hdr <= 0x3fff_ffff {
                *cmd_list.add(0x140) = 1;
            }
            (cur as *mut u32).write(hdr);
            (cur.add(4) as *mut u64).write_unaligned(gpu_va);
            (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(12));
        } else {
            let vt = *(cmd_list as *const *const usize);
            let f: SetRootViewVtableFn = std::mem::transmute(*vt.add(vtable_off / 8));
            f(cmd_list, root_idx, gpu_va);
        }
    }
}

type GfxDirtySlotHelperFn = unsafe extern "win64" fn(*mut u8, usize, *const u8, usize) -> *const u8;

#[cfg(test)]
thread_local! {
    static TEST_GFX_SRV_DIRTY_HOOK: std::cell::Cell<Option<GfxDirtySlotHelperFn>> =
        const { std::cell::Cell::new(None) };
    static TEST_GFX_CBV_DIRTY_HOOK: std::cell::Cell<Option<GfxDirtySlotHelperFn>> =
        const { std::cell::Cell::new(None) };
}

#[cold]
#[inline(never)]
unsafe extern "C" fn resolve_dirty_gfx_srv_cold(
    base: usize,
    ctx: *mut u8,
    slot: usize,
    view_ptr: *mut *const u8,
    flag_val: u16,
) -> *const u8 {
    unsafe {
        #[cfg(test)]
        if let Some(hook) = TEST_GFX_SRV_DIRTY_HOOK.with(|h| h.get()) {
            let updated = hook(ctx, slot, *view_ptr, usize::from(flag_val));
            *view_ptr = updated;
            return updated;
        }
        let helper: GfxDirtySlotHelperFn = std::mem::transmute(base + GFX_SRV_DIRTY_HELPER_RVA);
        let updated = helper(ctx, slot, *view_ptr, usize::from(flag_val));
        *view_ptr = updated;
        updated
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn resolve_dirty_gfx_cbv_cold(
    base: usize,
    ctx: *mut u8,
    slot: usize,
    view_ptr: *mut *const u8,
    flag_val: u16,
) -> *const u8 {
    unsafe {
        #[cfg(test)]
        if let Some(hook) = TEST_GFX_CBV_DIRTY_HOOK.with(|h| h.get()) {
            let updated = hook(ctx, slot, *view_ptr, usize::from(flag_val));
            *view_ptr = updated;
            return updated;
        }
        let helper: GfxDirtySlotHelperFn = std::mem::transmute(base + GFX_CBV_DIRTY_HELPER_RVA);
        let updated = helper(ctx, slot, *view_ptr, usize::from(flag_val));
        *view_ptr = updated;
        updated
    }
}

#[inline(always)]
unsafe fn copy_desc32(src: *const u8, dst: *mut u8) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256};
        _mm256_storeu_si256(dst.cast::<__m256i>(), _mm256_loadu_si256(src.cast::<__m256i>()));
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, 32);
    }
}

#[inline(always)]
unsafe fn prefetch_t0_ptr(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch(p.cast(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = p;
}

#[cfg(test)]
const GFX_DIRTY_SENTINEL: *const u8 = std::ptr::without_provenance(1);

#[cfg(test)]
#[inline(always)]
unsafe fn fetch_gfx_flagged_view(
    p: *const u32,
    flags: *const u16,
    views: *const *const u8,
    view_desc_off: usize,
) -> (u32, *const u8) {
    // SAFETY: caller guarantees `p` is in-bounds and `e & 0x7FF` is within `flags`/`views`.
    unsafe {
        let e = *p;
        let slot = (e & 0x7FF) as usize;
        if *flags.add(slot) == 0 {
            let view = *views.add(slot);
            if !view.is_null() {
                prefetch_t0_ptr(view.add(view_desc_off));
            }
            (e, view)
        } else {
            (e, GFX_DIRTY_SENTINEL)
        }
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn fetch_gfx_uav_view(p: *const u32, views: *const *const u8) -> (u32, *const u8) {
    // SAFETY: caller guarantees `p` is in-bounds and `e & 0x7FF` is within `views`.
    unsafe {
        let e = *p;
        let view = *views.add((e & 0x7FF) as usize);
        if !view.is_null() {
            prefetch_t0_ptr(view.add(0x18));
        }
        (e, view)
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn resolve_gfx_kind_desc(
    e: u32,
    view: *const u8,
    null_descs: *const *const u8,
) -> *const u8 {
    // SAFETY: caller guarantees `view` is null or readable at `+0x18`, and `null_descs` has 5 slots.
    unsafe {
        if !view.is_null() {
            *(view.add(0x18) as *const *const u8)
        } else {
            let kind = if (e as i16) < 0 { 4 } else { ((e >> 12) & 3) as usize };
            *null_descs.add(kind)
        }
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn resolve_gfx_stage_kind(
    e: u32,
    view: *const u8,
    null_descs: *const *const u8,
) -> *const u8 {
    // SAFETY: `addr > 1` is a clean non-null view; `0` is null; `1` is `GFX_DIRTY_SENTINEL`.
    unsafe {
        if view.addr() > 1 {
            let desc_ptr = *(view.add(0x18) as *const *const u8);
            prefetch_t0_ptr(desc_ptr);
            desc_ptr
        } else if view.is_null() {
            let kind = if (e as i16) < 0 { 4 } else { ((e >> 12) & 3) as usize };
            *null_descs.add(kind)
        } else {
            GFX_DIRTY_SENTINEL
        }
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn resolve_gfx_stage_uav(
    e: u32,
    view: *const u8,
    null_uavs: *const *const u8,
) -> *const u8 {
    // SAFETY: caller guarantees `view` is null or readable at `+0x18`, and `null_uavs` has 5 slots.
    unsafe {
        if !view.is_null() {
            let desc_ptr = *(view.add(0x18) as *const *const u8);
            prefetch_t0_ptr(desc_ptr);
            desc_ptr
        } else {
            let kind = if (e as i16) < 0 { 4 } else { ((e >> 12) & 3) as usize };
            *null_uavs.add(kind)
        }
    }
}

#[cfg(test)]
#[inline(always)]
unsafe fn resolve_gfx_stage_cbv(view: *const u8, null_cbv_desc: *const u8) -> *const u8 {
    // SAFETY: `addr > 1` is a clean non-null CBV view readable at `+0x38`.
    unsafe {
        if view.addr() > 1 {
            let desc_ptr = *(view.add(0x38) as *const *const u8);
            prefetch_t0_ptr(desc_ptr);
            desc_ptr
        } else if view.is_null() {
            null_cbv_desc
        } else {
            GFX_DIRTY_SENTINEL
        }
    }
}

static GFX_TABLE_OPT_CALLS: AtomicU64 = AtomicU64::new(0);
static GFX_TABLE_OPT_SHORT: AtomicU64 = AtomicU64::new(0);
static GFX_TABLE_OPT_LONG: AtomicU64 = AtomicU64::new(0);
static GFX_TABLE_OPT_LOGGED: AtomicBool = AtomicBool::new(false);
const GFX_TABLE_OPT_FLUSH_BATCH: u32 = 4096;

#[derive(Clone, Copy)]
struct GfxTableOptTls {
    calls: u32,
    short: u32,
    long: u32,
}

thread_local! {
    static GFX_TABLE_OPT_TLS: std::cell::Cell<GfxTableOptTls> = const {
        std::cell::Cell::new(GfxTableOptTls {
            calls: 0,
            short: 0,
            long: 0,
        })
    };
}

#[cold]
#[inline(never)]
fn flush_gfx_table_opt_counters(calls: u32, short_batched: u32, long_pipelined: u32) {
    let total = GFX_TABLE_OPT_CALLS.fetch_add(u64::from(calls), Relaxed) + u64::from(calls);
    let total_short =
        GFX_TABLE_OPT_SHORT.fetch_add(u64::from(short_batched), Relaxed) + u64::from(short_batched);
    let total_long =
        GFX_TABLE_OPT_LONG.fetch_add(u64::from(long_pipelined), Relaxed) + u64::from(long_pipelined);
    if !GFX_TABLE_OPT_LOGGED.swap(true, Relaxed) || (total & 0xFF_FFFF) == 0 {
        tracing::info!(
            calls = total,
            short_batched = total_short,
            long_pipelined = total_long,
            "render: gfx_table_opt active"
        );
    }
}

#[inline(always)]
fn gfx_section_bucket(n: usize) -> u32 {
    if n >= 4 {
        1 << 16
    } else if n >= 2 {
        1
    } else {
        0
    }
}

#[inline(always)]
fn count_gfx_table_opt(short_long: u32) {
    let flush = GFX_TABLE_OPT_TLS.with(|c| {
        let mut st = c.get();
        st.calls = st.calls.wrapping_add(1);
        st.short = st.short.wrapping_add(short_long & 0xFFFF);
        st.long = st.long.wrapping_add(short_long >> 16);
        if st.calls >= GFX_TABLE_OPT_FLUSH_BATCH {
            c.set(GfxTableOptTls {
                calls: 0,
                short: 0,
                long: 0,
            });
            Some(st)
        } else {
            c.set(st);
            None
        }
    });
    if let Some(st) = flush {
        flush_gfx_table_opt_counters(st.calls, st.short, st.long);
    }
}

#[inline(always)]
fn gfx_dst_off(e: u32) -> usize {
    ((e >> 11) & 0x7FE0) as usize
}

#[inline(always)]
unsafe fn resolve_gfx_slot_ptr_clean<const IS_CBV: bool>(
    e: u32,
    view: *const u8,
    null_descs: *const *const u8,
) -> *const *const u8 {
    // SAFETY: caller guarantees `flag == 0` (or unflagged UAV), so `view` is
    // null or readable at `+0x18` (SRV/UAV) / `+0x38` (CBV), and `null_descs`
    // has 5 slots for SRV/UAV (`!IS_CBV`) or 1 slot for CBV (`IS_CBV`).
    // `wrapping_add` avoids strict-provenance UB on the discarded arm of `cmov`.
    if IS_CBV {
        if view.is_null() {
            null_descs
        } else {
            view.wrapping_add(0x38).cast::<*const u8>()
        }
    } else {
        let kind = if (e as i16) < 0 {
            4
        } else {
            ((e >> 12) & 3) as usize
        };
        if view.is_null() {
            unsafe { null_descs.add(kind) }
        } else {
            view.wrapping_add(0x18).cast::<*const u8>()
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_gfx_flagged_dirty_cold<const IS_CBV: bool>(
    base: usize,
    ctx: *mut u8,
    entries: *const u32,
    count: usize,
    flags: *mut u16,
    views: *mut *const u8,
    null_descs: *const *const u8,
    dst: *mut u8,
) {
    // SAFETY: caller guarantees `entries[..count]` are in-bounds and each
    // `e & 0x7FF` indexes valid slots in `flags` and `views`. Re-reading both
    // arrays per entry preserves exact sequential side effects when a dirty
    // helper updates or re-dirties slots.
    unsafe {
        for i in 0..count {
            let e = *entries.add(i);
            let slot = (e & 0x7FF) as usize;
            let flag_ptr = flags.add(slot);
            let view_ptr = views.add(slot);
            let flag_val = *flag_ptr;
            let view = if flag_val != 0 {
                *flag_ptr = 0;
                if IS_CBV {
                    resolve_dirty_gfx_cbv_cold(base, ctx, slot, view_ptr, flag_val)
                } else {
                    resolve_dirty_gfx_srv_cold(base, ctx, slot, view_ptr, flag_val)
                }
            } else {
                *view_ptr
            };
            let desc_ptr = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e, view, null_descs);
            copy_desc32(desc_ptr, dst.add(gfx_dst_off(e)));
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_gfx_flagged_short<const IS_CBV: bool>(
    base: usize,
    ctx: *mut u8,
    entries: *const u32,
    n: usize,
    flags: *mut u16,
    views: *mut *const u8,
    null_descs: *const *const u8,
    dst: *mut u8,
) {
    debug_assert!((1..=3).contains(&n));
    unsafe {
        match n {
            1 => {
                let e0 = *entries;
                let s0 = (e0 & 0x7FF) as usize;
                let f0 = *flags.add(s0);
                let v0 = *views.add(s0);
                if f0 == 0 {
                    let d0 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e0, v0, null_descs);
                    copy_desc32(d0, dst.add(gfx_dst_off(e0)));
                } else {
                    fill_gfx_flagged_dirty_cold::<IS_CBV>(
                        base, ctx, entries, 1, flags, views, null_descs, dst,
                    );
                }
            }
            2 => {
                let e0 = *entries;
                let e1 = *entries.add(1);
                let s0 = (e0 & 0x7FF) as usize;
                let s1 = (e1 & 0x7FF) as usize;
                let f0 = *flags.add(s0);
                let v0 = *views.add(s0);
                let f1 = *flags.add(s1);
                let v1 = *views.add(s1);
                if (f0 | f1) == 0 {
                    let d0 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e0, v0, null_descs);
                    let d1 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e1, v1, null_descs);
                    copy_desc32(d0, dst.add(gfx_dst_off(e0)));
                    copy_desc32(d1, dst.add(gfx_dst_off(e1)));
                } else {
                    fill_gfx_flagged_dirty_cold::<IS_CBV>(
                        base, ctx, entries, 2, flags, views, null_descs, dst,
                    );
                }
            }
            _ => {
                let e0 = *entries;
                let e1 = *entries.add(1);
                let e2 = *entries.add(2);
                let s0 = (e0 & 0x7FF) as usize;
                let s1 = (e1 & 0x7FF) as usize;
                let s2 = (e2 & 0x7FF) as usize;
                let f0 = *flags.add(s0);
                let v0 = *views.add(s0);
                let f1 = *flags.add(s1);
                let v1 = *views.add(s1);
                let f2 = *flags.add(s2);
                let v2 = *views.add(s2);
                if (f0 | f1 | f2) == 0 {
                    let d0 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e0, v0, null_descs);
                    let d1 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e1, v1, null_descs);
                    let d2 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(e2, v2, null_descs);
                    copy_desc32(d0, dst.add(gfx_dst_off(e0)));
                    copy_desc32(d1, dst.add(gfx_dst_off(e1)));
                    copy_desc32(d2, dst.add(gfx_dst_off(e2)));
                } else {
                    fill_gfx_flagged_dirty_cold::<IS_CBV>(
                        base, ctx, entries, 3, flags, views, null_descs, dst,
                    );
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_gfx_flagged_wave4<const IS_CBV: bool, const PREFETCH_NEXT: bool>(
    base: usize,
    ctx: *mut u8,
    p_start: *const u32,
    flags: *mut u16,
    views: *mut *const u8,
    null_descs: *const *const u8,
    dst: *mut u8,
) {
    unsafe {
        // Unconditionally issue flags[slot] and views[slot] for the 4-entry wave
        // (MLP = 8 loads). Any non-zero flag diverts strictly before dereferencing
        // or prefetching `view`, keeping the clean wave free of sentinel checks.
        let e0 = *p_start;
        let e1 = *p_start.add(1);
        let e2 = *p_start.add(2);
        let e3 = *p_start.add(3);
        let slot0 = (e0 & 0x7FF) as usize;
        let slot1 = (e1 & 0x7FF) as usize;
        let slot2 = (e2 & 0x7FF) as usize;
        let slot3 = (e3 & 0x7FF) as usize;
        let f0 = *flags.add(slot0);
        let v0 = *views.add(slot0);
        let f1 = *flags.add(slot1);
        let v1 = *views.add(slot1);
        let f2 = *flags.add(slot2);
        let v2 = *views.add(slot2);
        let f3 = *flags.add(slot3);
        let v3 = *views.add(slot3);
        if (f0 | f1 | f2 | f3) != 0 {
            fill_gfx_flagged_dirty_cold::<IS_CBV>(
                base, ctx, p_start, 4, flags, views, null_descs, dst,
            );
            return;
        }
        let s0_ptr = resolve_gfx_slot_ptr_clean::<IS_CBV>(e0, v0, null_descs);
        let s1_ptr = resolve_gfx_slot_ptr_clean::<IS_CBV>(e1, v1, null_descs);
        let s2_ptr = resolve_gfx_slot_ptr_clean::<IS_CBV>(e2, v2, null_descs);
        let s3_ptr = resolve_gfx_slot_ptr_clean::<IS_CBV>(e3, v3, null_descs);
        let d0 = *s0_ptr;
        let d1 = *s1_ptr;
        let d2 = *s2_ptr;
        let d3 = *s3_ptr;
        if PREFETCH_NEXT {
            let ne0 = *p_start.add(4);
            let ne1 = *p_start.add(5);
            let ne2 = *p_start.add(6);
            let ne3 = *p_start.add(7);
            let ns0 = (ne0 & 0x7FF) as usize;
            let ns1 = (ne1 & 0x7FF) as usize;
            let ns2 = (ne2 & 0x7FF) as usize;
            let ns3 = (ne3 & 0x7FF) as usize;
            let nf0 = *flags.add(ns0);
            let nv0 = *views.add(ns0);
            let nf1 = *flags.add(ns1);
            let nv1 = *views.add(ns1);
            let nf2 = *flags.add(ns2);
            let nv2 = *views.add(ns2);
            let nf3 = *flags.add(ns3);
            let nv3 = *views.add(ns3);
            if (nf0 | nf1 | nf2 | nf3) == 0 {
                let nd0 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(ne0, nv0, null_descs);
                let nd1 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(ne1, nv1, null_descs);
                let nd2 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(ne2, nv2, null_descs);
                let nd3 = *resolve_gfx_slot_ptr_clean::<IS_CBV>(ne3, nv3, null_descs);
                prefetch_t0_ptr(nd0);
                prefetch_t0_ptr(nd1);
                prefetch_t0_ptr(nd2);
                prefetch_t0_ptr(nd3);
            }
        }
        copy_desc32(d0, dst.add(gfx_dst_off(e0)));
        copy_desc32(d1, dst.add(gfx_dst_off(e1)));
        copy_desc32(d2, dst.add(gfx_dst_off(e2)));
        copy_desc32(d3, dst.add(gfx_dst_off(e3)));
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_gfx_flagged_section<const IS_CBV: bool>(
    base: usize,
    ctx: *mut u8,
    entries: *const u32,
    n: usize,
    flags: *mut u16,
    views: *mut *const u8,
    null_descs: *const *const u8,
    dst: *mut u8,
) {
    unsafe {
        let mut p_start = entries;
        let mut rem = n;
        // Peeled 4-wide clean wave loop: unconditional next-wave lookahead prefetch
        // with zero `rem > 2` branch or sliding-window register rotation/spills.
        while rem >= 8 {
            fill_gfx_flagged_wave4::<IS_CBV, true>(
                base, ctx, p_start, flags, views, null_descs, dst,
            );
            p_start = p_start.add(4);
            rem -= 4;
        }
        if rem >= 4 {
            fill_gfx_flagged_wave4::<IS_CBV, false>(
                base, ctx, p_start, flags, views, null_descs, dst,
            );
            p_start = p_start.add(4);
            rem -= 4;
        }
        if rem != 0 {
            fill_gfx_flagged_short::<IS_CBV>(
                base, ctx, p_start, rem, flags, views, null_descs, dst,
            );
        }
    }
}

#[inline(always)]
unsafe fn fill_gfx_uav_wave4<const PREFETCH_NEXT: bool, const PREFETCH_VIEWS: bool>(
    p_start: *const u32,
    uav_views: *const *const u8,
    null_uavs: *const *const u8,
    dst: *mut u8,
) {
    unsafe {
        let e0 = *p_start;
        let e1 = *p_start.add(1);
        let e2 = *p_start.add(2);
        let e3 = *p_start.add(3);
        let v0 = *uav_views.add((e0 & 0x7FF) as usize);
        let v1 = *uav_views.add((e1 & 0x7FF) as usize);
        let v2 = *uav_views.add((e2 & 0x7FF) as usize);
        let v3 = *uav_views.add((e3 & 0x7FF) as usize);
        let s0_ptr = resolve_gfx_slot_ptr_clean::<false>(e0, v0, null_uavs);
        let s1_ptr = resolve_gfx_slot_ptr_clean::<false>(e1, v1, null_uavs);
        let s2_ptr = resolve_gfx_slot_ptr_clean::<false>(e2, v2, null_uavs);
        let s3_ptr = resolve_gfx_slot_ptr_clean::<false>(e3, v3, null_uavs);
        let d0 = *s0_ptr;
        let d1 = *s1_ptr;
        let d2 = *s2_ptr;
        let d3 = *s3_ptr;
        if PREFETCH_NEXT {
            let ne0 = *p_start.add(4);
            let ne1 = *p_start.add(5);
            let ne2 = *p_start.add(6);
            let ne3 = *p_start.add(7);
            if PREFETCH_VIEWS {
                let vf0 = *p_start.add(8);
                let vf1 = *p_start.add(9);
                let vf2 = *p_start.add(10);
                let vf3 = *p_start.add(11);
                prefetch_t0_ptr(uav_views.add((vf0 & 0x7FF) as usize).cast());
                prefetch_t0_ptr(uav_views.add((vf1 & 0x7FF) as usize).cast());
                prefetch_t0_ptr(uav_views.add((vf2 & 0x7FF) as usize).cast());
                prefetch_t0_ptr(uav_views.add((vf3 & 0x7FF) as usize).cast());
            }
            let nv0 = *uav_views.add((ne0 & 0x7FF) as usize);
            let nv1 = *uav_views.add((ne1 & 0x7FF) as usize);
            let nv2 = *uav_views.add((ne2 & 0x7FF) as usize);
            let nv3 = *uav_views.add((ne3 & 0x7FF) as usize);
            let nd0 = *resolve_gfx_slot_ptr_clean::<false>(ne0, nv0, null_uavs);
            let nd1 = *resolve_gfx_slot_ptr_clean::<false>(ne1, nv1, null_uavs);
            let nd2 = *resolve_gfx_slot_ptr_clean::<false>(ne2, nv2, null_uavs);
            let nd3 = *resolve_gfx_slot_ptr_clean::<false>(ne3, nv3, null_uavs);
            prefetch_t0_ptr(nd0);
            prefetch_t0_ptr(nd1);
            prefetch_t0_ptr(nd2);
            prefetch_t0_ptr(nd3);
        }
        copy_desc32(d0, dst.add(gfx_dst_off(e0)));
        copy_desc32(d1, dst.add(gfx_dst_off(e1)));
        copy_desc32(d2, dst.add(gfx_dst_off(e2)));
        copy_desc32(d3, dst.add(gfx_dst_off(e3)));
    }
}

#[inline(always)]
unsafe fn fill_gfx_uav_section(
    entries: *const u32,
    n: usize,
    uav_views: *const *const u8,
    null_uavs: *const *const u8,
    dst: *mut u8,
) {
    debug_assert!(n >= 1);
    unsafe {
        let mut p_start = entries;
        let mut rem = n;
        while rem >= 12 {
            fill_gfx_uav_wave4::<true, true>(p_start, uav_views, null_uavs, dst);
            p_start = p_start.add(4);
            rem -= 4;
        }
        if rem >= 8 {
            fill_gfx_uav_wave4::<true, false>(p_start, uav_views, null_uavs, dst);
            p_start = p_start.add(4);
            rem -= 4;
        }
        if rem >= 4 {
            fill_gfx_uav_wave4::<false, false>(p_start, uav_views, null_uavs, dst);
            p_start = p_start.add(4);
            rem -= 4;
        }
        match rem {
            0 => {}
            1 => {
                let e = *p_start;
                let view = *uav_views.add((e & 0x7FF) as usize);
                let desc_ptr = *resolve_gfx_slot_ptr_clean::<false>(e, view, null_uavs);
                copy_desc32(desc_ptr, dst.add(gfx_dst_off(e)));
            }
            2 => {
                let e0 = *p_start;
                let e1 = *p_start.add(1);
                let v0 = *uav_views.add((e0 & 0x7FF) as usize);
                let v1 = *uav_views.add((e1 & 0x7FF) as usize);
                let d0 = *resolve_gfx_slot_ptr_clean::<false>(e0, v0, null_uavs);
                let d1 = *resolve_gfx_slot_ptr_clean::<false>(e1, v1, null_uavs);
                copy_desc32(d0, dst.add(gfx_dst_off(e0)));
                copy_desc32(d1, dst.add(gfx_dst_off(e1)));
            }
            _ => {
                let e0 = *p_start;
                let e1 = *p_start.add(1);
                let e2 = *p_start.add(2);
                let v0 = *uav_views.add((e0 & 0x7FF) as usize);
                let v1 = *uav_views.add((e1 & 0x7FF) as usize);
                let v2 = *uav_views.add((e2 & 0x7FF) as usize);
                let d0 = *resolve_gfx_slot_ptr_clean::<false>(e0, v0, null_uavs);
                let d1 = *resolve_gfx_slot_ptr_clean::<false>(e1, v1, null_uavs);
                let d2 = *resolve_gfx_slot_ptr_clean::<false>(e2, v2, null_uavs);
                copy_desc32(d0, dst.add(gfx_dst_off(e0)));
                copy_desc32(d1, dst.add(gfx_dst_off(e1)));
                copy_desc32(d2, dst.add(gfx_dst_off(e2)));
            }
        }
    }
}

#[inline(always)]
unsafe fn prefetch_gfx_flagged_head(
    entries: *const u32,
    n: usize,
    flags: *const u16,
    views: *const *const u8,
) {
    unsafe {
        let head = n.min(4);
        let mut k = 0;
        while k < head {
            let s = (*entries.add(k) & 0x7FF) as usize;
            prefetch_t0_ptr(flags.add(s).cast());
            prefetch_t0_ptr(views.add(s).cast());
            k += 1;
        }
    }
}

#[inline(always)]
unsafe fn prefetch_gfx_uav_head(entries: *const u32, n: usize, views: *const *const u8) {
    unsafe {
        let head = n.min(4);
        let mut k = 0;
        while k < head {
            let s = (*entries.add(k) & 0x7FF) as usize;
            prefetch_t0_ptr(views.add(s).cast());
            k += 1;
        }
    }
}

/// Native Rust replacement for `GFX_TABLE_FILL_RVA` (`+0x4d9efd0`, 544 B —
/// **Rank #5 exclusive guest hotspot** in Admin ETW C-MID!).
///
/// Kept `#[inline(never)]` so `for i in 0..4` unrolling in
/// `recomp_bind_gfx_descriptor_tables_alt` does not duplicate 4 copies across
/// multiple L1I/iTLB pages, with rare dirty-slot callbacks outlined behind
/// `extern "C"` boundaries so the 3 descriptor-copy loops stay compact with
/// zero SEH frames and a single `vzeroupper` at epilogue.
/// - Uses register-only waves for `2..=3`-entry short sections and 1-wave
///   next-descriptor lookahead prefetch for `>= 8`-entry loops.
#[inline(never)]
unsafe fn fill_gfx_table_native(
    base: usize,
    ring_ctx: *mut u8,
    layout: *const u8,
    dst: *mut u8,
) {
    // SAFETY: offsets verified directly against `GFX_TABLE_FILL_RVA..GFX_SRV_DIRTY_HELPER_RVA` (`RVA 0x04D9_EFD0..0x04D9_F1F0`) disassembly.
    unsafe {
        let ctx = ring_ctx.sub(0x12780);
        let n_srv = usize::from(*layout.add(0x0B));
        let n_uav = usize::from(*layout.add(0x0D));
        let n_cbv = usize::from(*layout.add(0x0F));
        let srv_entries = layout.add(0x18) as *const u32;
        let uav_entries = srv_entries.add(n_srv);
        let cbv_entries = uav_entries.add(n_uav);
        let short_long =
            gfx_section_bucket(n_srv) + gfx_section_bucket(n_uav) + gfx_section_bucket(n_cbv);

        // Prime the first wave of UAV/CBV table entries while the preceding loop runs.
        if n_srv != 0 {
            if n_cbv != 0 {
                prefetch_gfx_flagged_head(
                    cbv_entries,
                    n_cbv,
                    ring_ctx.sub(0xB6C0) as *const u16,
                    ring_ctx.sub(0xD240) as *const *const u8,
                );
            }
            if n_uav != 0 {
                prefetch_gfx_uav_head(
                    uav_entries,
                    n_uav,
                    ring_ctx.sub(0xEDC0) as *const *const u8,
                );
            }
        } else if n_uav != 0 && n_cbv != 0 {
            prefetch_gfx_flagged_head(
                cbv_entries,
                n_cbv,
                ring_ctx.sub(0xB6C0) as *const u16,
                ring_ctx.sub(0xD240) as *const *const u8,
            );
        }

        // 1. SRV entries (`[layout + 0x0B]`).
        if n_srv != 0 {
            fill_gfx_flagged_section::<false>(
                base,
                ctx,
                srv_entries,
                n_srv,
                ring_ctx.sub(0xC580) as *mut u16,
                ring_ctx.sub(0x12740) as *mut *const u8,
                (base + GFX_NULL_SRV_DESCS_RVA) as *const *const u8,
                dst,
            );
        }

        // 2. UAV entries (`[layout + 0x0D]`).
        if n_uav != 0 {
            fill_gfx_uav_section(
                uav_entries,
                n_uav,
                ring_ctx.sub(0xEDC0) as *const *const u8,
                (base + GFX_NULL_UAV_DESCS_RVA) as *const *const u8,
                dst,
            );
        }

        // 3. CBV entries (`[layout + 0x0F]`).
        if n_cbv != 0 {
            fill_gfx_flagged_section::<true>(
                base,
                ctx,
                cbv_entries,
                n_cbv,
                ring_ctx.sub(0xB6C0) as *mut u16,
                ring_ctx.sub(0xD240) as *mut *const u8,
                (base + GFX_NULL_CBV_DESC_RVA) as *const *const u8,
                dst,
            );
        }

        count_gfx_table_opt(short_long);
    }
}

/// Baseline implementation retained strictly for unit equivalence verification.
#[cfg(test)]
#[cold]
#[inline(never)]
unsafe fn fill_gfx_table_native_baseline(
    base: usize,
    ring_ctx: *mut u8,
    layout: *const u8,
    dst: *mut u8,
) {
    // SAFETY: offsets verified directly against `GFX_TABLE_FILL_RVA..GFX_SRV_DIRTY_HELPER_RVA` (`RVA 0x04D9_EFD0..0x04D9_F1F0`) disassembly.
    unsafe {
        let ctx = ring_ctx.sub(0x12780);
        let n_srv = usize::from(*layout.add(0x0B));
        let n_uav = usize::from(*layout.add(0x0D));
        let n_cbv = usize::from(*layout.add(0x0F));
        let srv_entries = layout.add(0x18) as *const u32;
        let uav_entries = srv_entries.add(n_srv);
        let cbv_entries = uav_entries.add(n_uav);

        // Prime the first UAV/CBV table entries while the preceding loop runs.
        if n_srv != 0 {
            if n_cbv != 0 {
                let s0 = (*cbv_entries & 0x7FF) as usize;
                prefetch_t0_ptr((ring_ctx.sub(0xB6C0) as *const u16).add(s0).cast());
                prefetch_t0_ptr((ring_ctx.sub(0xD240) as *const *const u8).add(s0).cast());
            }
            if n_uav != 0 {
                let s0 = (*uav_entries & 0x7FF) as usize;
                prefetch_t0_ptr((ring_ctx.sub(0xEDC0) as *const *const u8).add(s0).cast());
            }
        } else if n_uav != 0 && n_cbv != 0 {
            let s0 = (*cbv_entries & 0x7FF) as usize;
            prefetch_t0_ptr((ring_ctx.sub(0xB6C0) as *const u16).add(s0).cast());
            prefetch_t0_ptr((ring_ctx.sub(0xD240) as *const *const u8).add(s0).cast());
        }

        // 1. SRV entries (`[layout + 0x0B]`).
        if n_srv != 0 {
            let srv_flags = ring_ctx.sub(0xC580) as *mut u16;
            let srv_views = ring_ctx.sub(0x12740) as *mut *const u8;
            let null_srvs = (base + GFX_NULL_SRV_DESCS_RVA) as *const *const u8;
            if n_srv >= 4 {
                let mut p_cur = srv_entries;
                let p_end = srv_entries.add(n_srv);
                let (mut e0, v0) = fetch_gfx_flagged_view(p_cur, srv_flags, srv_views, 0x18);
                let (mut e1, v1) = fetch_gfx_flagged_view(p_cur.add(1), srv_flags, srv_views, 0x18);
                let (mut e2, mut v2) =
                    fetch_gfx_flagged_view(p_cur.add(2), srv_flags, srv_views, 0x18);
                let (mut e3, mut v3) =
                    fetch_gfx_flagged_view(p_cur.add(3), srv_flags, srv_views, 0x18);
                p_cur = p_cur.add(4);
                let mut d0 = resolve_gfx_stage_kind(e0, v0, null_srvs);
                let mut d1 = resolve_gfx_stage_kind(e1, v1, null_srvs);

                while p_cur < p_end {
                    let desc_ptr = if d0.addr() != 1 {
                        d0
                    } else {
                        let slot = (e0 & 0x7FF) as usize;
                        let flag_ptr = srv_flags.add(slot);
                        let view_ptr = srv_views.add(slot);
                        let flag_val = *flag_ptr;
                        let view = if flag_val != 0 {
                            d1 = GFX_DIRTY_SENTINEL;
                            v2 = GFX_DIRTY_SENTINEL;
                            v3 = GFX_DIRTY_SENTINEL;
                            *flag_ptr = 0;
                            resolve_dirty_gfx_srv_cold(base, ctx, slot, view_ptr, flag_val)
                        } else {
                            *view_ptr
                        };
                        resolve_gfx_kind_desc(e0, view, null_srvs)
                    };
                    copy_desc32(desc_ptr, dst.add(((e0 >> 11) & 0x7FE0) as usize));

                    // Fetch i+4 after any dirty callback above so flags/views are live.
                    let (e4, v4) = fetch_gfx_flagged_view(p_cur, srv_flags, srv_views, 0x18);
                    p_cur = p_cur.add(1);
                    let d2 = resolve_gfx_stage_kind(e2, v2, null_srvs);

                    e0 = e1;
                    d0 = d1;
                    e1 = e2;
                    d1 = d2;
                    e2 = e3;
                    v2 = v3;
                    e3 = e4;
                    v3 = v4;
                }

                for rem in 0..4usize {
                    let desc_ptr = if d0.addr() != 1 {
                        d0
                    } else {
                        let slot = (e0 & 0x7FF) as usize;
                        let flag_ptr = srv_flags.add(slot);
                        let view_ptr = srv_views.add(slot);
                        let flag_val = *flag_ptr;
                        let view = if flag_val != 0 {
                            d1 = GFX_DIRTY_SENTINEL;
                            v2 = GFX_DIRTY_SENTINEL;
                            v3 = GFX_DIRTY_SENTINEL;
                            *flag_ptr = 0;
                            resolve_dirty_gfx_srv_cold(base, ctx, slot, view_ptr, flag_val)
                        } else {
                            *view_ptr
                        };
                        resolve_gfx_kind_desc(e0, view, null_srvs)
                    };
                    copy_desc32(desc_ptr, dst.add(((e0 >> 11) & 0x7FE0) as usize));

                    let d2 = if rem < 2 {
                        resolve_gfx_stage_kind(e2, v2, null_srvs)
                    } else {
                        GFX_DIRTY_SENTINEL
                    };
                    e0 = e1;
                    d0 = d1;
                    e1 = e2;
                    d1 = d2;
                    e2 = e3;
                    v2 = v3;
                }
            } else {
                for i in 0..n_srv {
                    let e = *srv_entries.add(i);
                    let slot = (e & 0x7FF) as usize;
                    let flag_ptr = srv_flags.add(slot);
                    let view_ptr = srv_views.add(slot);
                    let flag_val = *flag_ptr;
                    let view = if flag_val != 0 {
                        *flag_ptr = 0;
                        resolve_dirty_gfx_srv_cold(base, ctx, slot, view_ptr, flag_val)
                    } else {
                        *view_ptr
                    };
                    let desc_ptr = resolve_gfx_kind_desc(e, view, null_srvs);
                    copy_desc32(desc_ptr, dst.add(((e >> 11) & 0x7FE0) as usize));
                }
            }
        }

        // 2. UAV entries (`[layout + 0x0D]`).
        if n_uav != 0 {
            let uav_views = ring_ctx.sub(0xEDC0) as *const *const u8;
            let null_uavs = (base + GFX_NULL_UAV_DESCS_RVA) as *const *const u8;
            if n_uav >= 4 {
                let mut p_cur = uav_entries;
                let p_end = uav_entries.add(n_uav);
                let (mut e0, v0) = fetch_gfx_uav_view(p_cur, uav_views);
                let (mut e1, v1) = fetch_gfx_uav_view(p_cur.add(1), uav_views);
                let (mut e2, mut v2) = fetch_gfx_uav_view(p_cur.add(2), uav_views);
                let (mut e3, mut v3) = fetch_gfx_uav_view(p_cur.add(3), uav_views);
                p_cur = p_cur.add(4);
                let mut d0 = resolve_gfx_stage_uav(e0, v0, null_uavs);
                let mut d1 = resolve_gfx_stage_uav(e1, v1, null_uavs);

                while p_cur < p_end {
                    copy_desc32(d0, dst.add(((e0 >> 11) & 0x7FE0) as usize));
                    let (e4, v4) = fetch_gfx_uav_view(p_cur, uav_views);
                    p_cur = p_cur.add(1);
                    let d2 = resolve_gfx_stage_uav(e2, v2, null_uavs);

                    e0 = e1;
                    d0 = d1;
                    e1 = e2;
                    d1 = d2;
                    e2 = e3;
                    v2 = v3;
                    e3 = e4;
                    v3 = v4;
                }

                for rem in 0..4usize {
                    copy_desc32(d0, dst.add(((e0 >> 11) & 0x7FE0) as usize));
                    let d2 = if rem < 2 {
                        resolve_gfx_stage_uav(e2, v2, null_uavs)
                    } else {
                        std::ptr::null()
                    };
                    e0 = e1;
                    d0 = d1;
                    e1 = e2;
                    d1 = d2;
                    e2 = e3;
                    v2 = v3;
                }
            } else {
                for i in 0..n_uav {
                    let e = *uav_entries.add(i);
                    let view = *uav_views.add((e & 0x7FF) as usize);
                    let desc_ptr = resolve_gfx_kind_desc(e, view, null_uavs);
                    copy_desc32(desc_ptr, dst.add(((e >> 11) & 0x7FE0) as usize));
                }
            }
        }

        // 3. CBV entries (`[layout + 0x0F]`).
        if n_cbv != 0 {
            let cbv_flags = ring_ctx.sub(0xB6C0) as *mut u16;
            let cbv_views = ring_ctx.sub(0xD240) as *mut *const u8;
            let null_cbv_desc = *((base + GFX_NULL_CBV_DESC_RVA) as *const *const u8);
            if n_cbv >= 4 {
                let mut p_cur = cbv_entries;
                let p_end = cbv_entries.add(n_cbv);
                let (mut e0, v0) = fetch_gfx_flagged_view(p_cur, cbv_flags, cbv_views, 0x38);
                let (mut e1, v1) = fetch_gfx_flagged_view(p_cur.add(1), cbv_flags, cbv_views, 0x38);
                let (mut e2, mut v2) =
                    fetch_gfx_flagged_view(p_cur.add(2), cbv_flags, cbv_views, 0x38);
                let (mut e3, mut v3) =
                    fetch_gfx_flagged_view(p_cur.add(3), cbv_flags, cbv_views, 0x38);
                p_cur = p_cur.add(4);
                let mut d0 = resolve_gfx_stage_cbv(v0, null_cbv_desc);
                let mut d1 = resolve_gfx_stage_cbv(v1, null_cbv_desc);

                while p_cur < p_end {
                    let desc_ptr = if d0.addr() != 1 {
                        d0
                    } else {
                        let slot = (e0 & 0x7FF) as usize;
                        let flag_ptr = cbv_flags.add(slot);
                        let view_ptr = cbv_views.add(slot);
                        let flag_val = *flag_ptr;
                        let view = if flag_val != 0 {
                            d1 = GFX_DIRTY_SENTINEL;
                            v2 = GFX_DIRTY_SENTINEL;
                            v3 = GFX_DIRTY_SENTINEL;
                            *flag_ptr = 0;
                            resolve_dirty_gfx_cbv_cold(base, ctx, slot, view_ptr, flag_val)
                        } else {
                            *view_ptr
                        };
                        if !view.is_null() {
                            *(view.add(0x38) as *const *const u8)
                        } else {
                            null_cbv_desc
                        }
                    };
                    copy_desc32(desc_ptr, dst.add(((e0 >> 11) & 0x7FE0) as usize));

                    // Fetch k+4 after any dirty callback above so flags/views are live.
                    let (e4, v4) = fetch_gfx_flagged_view(p_cur, cbv_flags, cbv_views, 0x38);
                    p_cur = p_cur.add(1);
                    let d2 = resolve_gfx_stage_cbv(v2, null_cbv_desc);

                    e0 = e1;
                    d0 = d1;
                    e1 = e2;
                    d1 = d2;
                    e2 = e3;
                    v2 = v3;
                    e3 = e4;
                    v3 = v4;
                }

                for rem in 0..4usize {
                    let desc_ptr = if d0.addr() != 1 {
                        d0
                    } else {
                        let slot = (e0 & 0x7FF) as usize;
                        let flag_ptr = cbv_flags.add(slot);
                        let view_ptr = cbv_views.add(slot);
                        let flag_val = *flag_ptr;
                        let view = if flag_val != 0 {
                            d1 = GFX_DIRTY_SENTINEL;
                            v2 = GFX_DIRTY_SENTINEL;
                            v3 = GFX_DIRTY_SENTINEL;
                            *flag_ptr = 0;
                            resolve_dirty_gfx_cbv_cold(base, ctx, slot, view_ptr, flag_val)
                        } else {
                            *view_ptr
                        };
                        if !view.is_null() {
                            *(view.add(0x38) as *const *const u8)
                        } else {
                            null_cbv_desc
                        }
                    };
                    copy_desc32(desc_ptr, dst.add(((e0 >> 11) & 0x7FE0) as usize));

                    let d2 = if rem < 2 {
                        resolve_gfx_stage_cbv(v2, null_cbv_desc)
                    } else {
                        GFX_DIRTY_SENTINEL
                    };
                    e0 = e1;
                    d0 = d1;
                    e1 = e2;
                    d1 = d2;
                    e2 = e3;
                    v2 = v3;
                }
            } else {
                for k in 0..n_cbv {
                    let e = *cbv_entries.add(k);
                    let slot = (e & 0x7FF) as usize;
                    let flag_ptr = cbv_flags.add(slot);
                    let view_ptr = cbv_views.add(slot);
                    let flag_val = *flag_ptr;
                    let view = if flag_val != 0 {
                        *flag_ptr = 0;
                        resolve_dirty_gfx_cbv_cold(base, ctx, slot, view_ptr, flag_val)
                    } else {
                        *view_ptr
                    };
                    let desc_ptr = if !view.is_null() {
                        *(view.add(0x38) as *const *const u8)
                    } else {
                        null_cbv_desc
                    };
                    copy_desc32(desc_ptr, dst.add(((e >> 11) & 0x7FE0) as usize));
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn bind_descriptor_tables_impl<const IS_COMPUTE: bool>(ctx: *mut u8, base: usize) {
    let ring_off: usize = if IS_COMPUTE { 0x12300 } else { 0x12780 };
    let cmd_list_off: usize = if IS_COMPUTE { 0x12348 } else { 0x127c8 };
    let ensure_rva: usize = if IS_COMPUTE { CMP_ENSURE_CMDLIST_RVA } else { GFX_ENSURE_CMDLIST_RVA };
    let pso_cache_off: usize = if IS_COMPUTE { 0x31cc8 } else { 0x32148 };
    let root_sig_cache_off: usize = if IS_COMPUTE { 0x31cd0 } else { 0x32150 };
    let root_sig_dirty_off: usize = if IS_COMPUTE { 0x24 } else { 0x1252c };
    let pre_bind_rva: usize = if IS_COMPUTE { CMP_PRE_BIND_RVA } else { GFX_PRE_BIND_RVA };
    let dirty_mask_off: usize = if IS_COMPUTE { 0x20 } else { 0x12528 };
    let persistent_gpu_off: usize = if IS_COMPUTE { 0x31ce0 } else { 0x32160 };
    let cached_gpu_off: usize = if IS_COMPUTE { 0x31d00 } else { 0x479e0 };
    let alloc_slow_rva: usize = if IS_COMPUTE { CMP_ALLOC_SLOW_RVA } else { GFX_ALLOC_SLOW_RVA };
    let fill_fallback_rva: usize = if IS_COMPUTE {
        CMP_TABLE_FILL_RVA
    } else {
        GFX_TABLE_FILL_RVA
    };
    let root_consts_off: usize = if IS_COMPUTE { 0x47120 } else { 0x475a0 };

    // SAFETY: verified instruction-for-instruction against `+0x248c2a0` and `+0x248c6b0`.
    unsafe {
        let ring_ctx = ctx.add(ring_off);
        let mut cmd_list = *(ctx.add(cmd_list_off) as *const *mut u8);
        if cmd_list.is_null() {
            let ensure: VoidCtxFn = std::mem::transmute(base + ensure_rva);
            ensure(ring_ctx);
            cmd_list = *(ctx.add(cmd_list_off) as *const *mut u8);
        }

        let pipe = *(ctx.add(0x10) as *const *const u8);

        // 1. Pipeline state update (if changed).
        let pso = *(pipe.add(0x120) as *const *const u8);
        if *(ctx.add(pso_cache_off) as *const *const u8) != pso {
            let skip_pso = !IS_COMPUTE
                && ((*(pipe.add(0x50) as *const u64) & 0x0300_0000_0000_0000) == 0x0200_0000_0000_0000);
            if !skip_pso {
                (ctx.add(pso_cache_off) as *mut *const u8).write(pso);
                std::ptr::copy_nonoverlapping(pso.add(0x10), cmd_list.add(0x544), 32);

                if is_direct_larp_list(cmd_list) {
                    let set_pso: SetPsoVtableFn = std::mem::transmute(DIRECT_SET_PSO.load(Relaxed));
                    set_pso(cmd_list, pso);
                } else {
                    let cur = *(cmd_list.add(0x18) as *const *mut u8);
                    let end = *(cmd_list.add(0x30) as *const *mut u8);
                    if cur < end {
                        std::ptr::copy_nonoverlapping(pso.add(0x10), cur, 28);
                        (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(0x1c));
                        *cmd_list.add(0x140) = 1;
                        let w20 = *(pso.add(0x20) as *const u32);
                        *cmd_list.add(0x141) = ((w20 >> 20) & 1) as u8;
                    } else {
                        let vt = *(cmd_list as *const *const usize);
                        let set_pso: SetPsoVtableFn = std::mem::transmute(*vt.add(0xc8 / 8));
                        set_pso(cmd_list, pso);
                    }
                }

                if !IS_COMPUTE {
                    (ctx.add(0x123b0) as *mut u64).write(0);
                    (ctx.add(0x12520) as *mut u64).write(0x0000_03ff_fffd_ffff);
                }
            }
        }

        // 2. Root signature update (if changed).
        let root_sig = *(pipe.add(0x118) as *const *const u8);
        if *(ctx.add(root_sig_cache_off) as *const *const u8) != root_sig {
            if !is_direct_larp_list(cmd_list) {
                let vt = *(cmd_list as *const *const usize);
                let set_rs: SetRootSigVtableFn = std::mem::transmute(*vt.add(0x108 / 8));
                set_rs(cmd_list, root_sig);
            }
            let rs_after = *(pipe.add(0x118) as *const *const u8);
            (ctx.add(root_sig_cache_off) as *mut *const u8).write(rs_after);
            let dirty_b = ctx.add(root_sig_dirty_off);
            *dirty_b |= 0x70;
        }

        // 3. Title pre-bind hook.
        let pre_bind: VoidCtxFn = std::mem::transmute(base + pre_bind_rva);
        pre_bind(ring_ctx);

        // 4. Bind up to 4 root descriptor tables.
        //    Direct tablefill bridge (Phase 16C): invoke the pre-detour table filler
        //    directly (bypassing `tablefill::NOTE` TLS) and flush all updated tables
        //    into `larp-gpu` in one batched call.
        let skip_tables = !IS_COMPUTE && *(pipe.add(0x108) as *const i32) == -1;
        if !skip_tables {
            let stride = *((base + DESC_STRIDE_RVA) as *const u32);
            let ring_base = *((base + RING_BASE_PTR_RVA) as *const u64);
            let gpu_offset = *((base + DESC_GPU_OFFSET_RVA) as *const u64);
            let orig_fill = if IS_COMPUTE {
                ORIG_CMP_FILL.load(Relaxed)
            } else {
                ORIG_GFX_FILL.load(Relaxed)
            };
            let batch_fn = DIRECT_CMP_TABLES_BATCH.load(Relaxed);
            let use_bridge =
                is_direct_larp_list(cmd_list) && batch_fn != 0 && orig_fill != 0 && gpu_offset == 0;

            if use_bridge {
                let fill: FillTableFn = std::mem::transmute(orig_fill);
                let mut batch = [std::mem::MaybeUninit::<DirectTableEntry>::uninit(); 4];
                let mut batch_len = 0usize;

                for i in 0..4usize {
                    let root_idx = *pipe.add(0x108 + i);
                    if root_idx == 0xff {
                        continue;
                    }
                    let dirty = *(ctx.add(dirty_mask_off) as *const u64);
                    let layout = *(pipe.add(0xe8 + i * 8) as *const *const u8);
                    let persistent = *(ctx.add(persistent_gpu_off + i * 8) as *const u64);

                    let table_dirty = ((dirty >> i) & 0x1011) != 0;
                    let cached = *(ctx.add(cached_gpu_off + i * 8) as *const u64);

                    if table_dirty || cached == 0 {
                        let (gpu_handle, layout_raw) = if persistent != 0 {
                            (persistent, 0u64)
                        } else {
                            let count = *(layout.add(8) as *const u16) as u32;
                            let bytes = count.wrapping_mul(stride);
                            // Collapsed 7-hop thunk chain -> direct inline bump alloc!
                            let mut cpu_ptr =
                                super::ring::bump_alloc_fast_inner(ring_ctx, bytes, stride, ring_base);
                            if cpu_ptr.is_null() {
                                let slow: RingAllocSlowFn = std::mem::transmute(base + alloc_slow_rva);
                                cpu_ptr = slow(ring_ctx, bytes, stride);
                            }
                            if IS_COMPUTE {
                                fill(ring_ctx, layout, cpu_ptr);
                            } else {
                                fill_gfx_table_native(base, ring_ctx, layout, cpu_ptr);
                            }
                            (cpu_ptr as u64, layout as u64)
                        };
                        (ctx.add(cached_gpu_off + i * 8) as *mut u64).write(gpu_handle);
                        let ridx = *pipe.add(0x108 + i) as u32;
                        batch[batch_len].write(DirectTableEntry {
                            slot: ridx,
                            _pad: 0,
                            handle: gpu_handle,
                            layout: layout_raw,
                        });
                        batch_len += 1;
                    } else if (dirty & (1u64 << 17)) != 0 {
                        batch[batch_len].write(DirectTableEntry {
                            slot: root_idx as u32,
                            _pad: 0,
                            handle: cached,
                            layout: 0,
                        });
                        batch_len += 1;
                    }
                }
                if batch_len != 0 {
                    let f: SetRootTablesBatchFn = std::mem::transmute(batch_fn);
                    f(cmd_list, batch.as_ptr().cast::<DirectTableEntry>(), batch_len);
                }
            } else {
                for i in 0..4usize {
                    let root_idx = *pipe.add(0x108 + i);
                    if root_idx == 0xff {
                        continue;
                    }
                    let dirty = *(ctx.add(dirty_mask_off) as *const u64);
                    let layout = *(pipe.add(0xe8 + i * 8) as *const *const u8);
                    let persistent = *(ctx.add(persistent_gpu_off + i * 8) as *const u64);

                    let table_dirty = ((dirty >> i) & 0x1011) != 0;
                    let cached = *(ctx.add(cached_gpu_off + i * 8) as *const u64);

                    if table_dirty || cached == 0 {
                        let gpu_handle = if persistent != 0 {
                            persistent
                        } else {
                            let count = *(layout.add(8) as *const u16) as u32;
                            let bytes = count.wrapping_mul(stride);
                            // Collapsed 7-hop thunk chain -> direct inline bump alloc!
                            let mut cpu_ptr =
                                super::ring::bump_alloc_fast_inner(ring_ctx, bytes, stride, ring_base);
                            if cpu_ptr.is_null() {
                                let slow: RingAllocSlowFn = std::mem::transmute(base + alloc_slow_rva);
                                cpu_ptr = slow(ring_ctx, bytes, stride);
                            }
                            let fill: FillTableFn = std::mem::transmute(base + fill_fallback_rva);
                            fill(ring_ctx, layout, cpu_ptr);
                            (cpu_ptr as u64).wrapping_add(gpu_offset)
                        };
                        (ctx.add(cached_gpu_off + i * 8) as *mut u64).write(gpu_handle);
                        let ridx = *pipe.add(0x108 + i) as u32;
                        emit_root_table(cmd_list, ridx, gpu_handle);
                    } else if (dirty & (1u64 << 17)) != 0 {
                        emit_root_table(cmd_list, root_idx as u32, cached);
                    }
                }
            }
        }

        // 5. Root CBVs (bit 36 = 0x24).
        let mut dirty = *(ctx.add(dirty_mask_off) as *const u64);
        if (dirty & (1u64 << 36)) != 0 {
            let mut count = *pipe.add(0x111);
            if count != 0 {
                let mut k = 0usize;
                while k < count as usize {
                    let ridx = (*pipe.add(0x110) as usize + k) as u32;
                    let gpu_va = *(ctx.add(CTX_CMP_ROOT_SRV_VA_OFF + k * 8) as *const u64);
                    emit_root_view(cmd_list, ridx, gpu_va, 0x158);
                    count = *pipe.add(0x111);
                    k += 1;
                }
                dirty = *(ctx.add(dirty_mask_off) as *const u64);
            }
        }

        // 6. Root SRVs (bit 37 = 0x25).
        if (dirty & (1u64 << 37)) != 0 {
            let mut count = *pipe.add(0x113);
            if count != 0 {
                let mut k = 0usize;
                while k < count as usize {
                    let ridx = (*pipe.add(0x112) as usize + k) as u32;
                    let gpu_va = *(ctx.add(0xdb00 + k * 8) as *const u64);
                    emit_root_view(cmd_list, ridx, gpu_va, 0x168);
                    count = *pipe.add(0x113);
                    k += 1;
                }
                dirty = *(ctx.add(dirty_mask_off) as *const u64);
            }
        }

        // 7. Root 32-bit constants (bit 38 = 0x26).
        if (dirty & (1u64 << 38)) != 0 {
            let count = *pipe.add(0x10f) as u32;
            if count != 0 {
                let ridx = *pipe.add(0x10e) as u32;
                let src = ctx.add(root_consts_off) as *const u32;
                if is_direct_larp_list(cmd_list) {
                    let set_consts: SetRootConstsVtableFn = std::mem::transmute(DIRECT_CMP_CONSTS.load(Relaxed));
                    set_consts(cmd_list, ridx, count, src, 0);
                } else {
                    let cur = *(cmd_list.add(0x18) as *const *mut u8);
                    let end = *(cmd_list.add(0x30) as *const *mut u8);
                    if cur < end {
                        let hdr = *(cmd_list.add(0x344 + (ridx as usize) * 4) as *const u32);
                        if hdr <= 0x3fff_ffff {
                            *cmd_list.add(0x140) = 1;
                        }
                        let pkt = hdr.wrapping_add(count.wrapping_sub(1) << 16);
                        (cur as *mut u32).write(pkt);
                        std::ptr::copy_nonoverlapping(src, cur.add(4) as *mut u32, count as usize);
                        (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(4 + (count as usize) * 4));
                    } else {
                        let vt = *(cmd_list as *const *const usize);
                        let set_consts: SetRootConstsVtableFn = std::mem::transmute(*vt.add(0x138 / 8));
                        set_consts(cmd_list, ridx, count, src, 0);
                    }
                }
            }
        }

        // Clear dirty mask.
        (ctx.add(dirty_mask_off) as *mut u64).write(0);
    }
}

pub extern "win64" fn recomp_bind_gfx_descriptor_tables(ctx: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { bind_descriptor_tables_impl::<false>(ctx, base) };
}

pub extern "win64" fn recomp_bind_cmp_descriptor_tables(ctx: *mut u8) {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { bind_descriptor_tables_impl::<true>(ctx, base) };
}

// ---------------------------------------------------------------------------
// 3b. `vic_BindGraphicsDescriptorTablesAlt` (`+0x0032130`, FLUSH_STATE_LIGHT).
//
// Fast-path graphics descriptor/root-view/root-constant flusher used on every
// draw and ExecuteIndirect when only table/root dirty bits are set. Collapses
// the 7-hop ring allocator thunk (`+0x2484aa0`) into inline `bump_alloc_fast_inner`
// and calls `tables::fill_graphics_direct` directly in Rust.

#[inline(always)]
fn adjust_gfx_packet_hdr(hdr: u32, extra_add: u32, stage_flags: u8) -> u32 {
    let h = hdr.wrapping_add(extra_add);
    if (h & 0xff00) < 0xe100 && (stage_flags & 3) != 0 {
        h.wrapping_add(0x400)
    } else {
        h
    }
}

#[cold]
#[inline(never)]
unsafe fn emit_gfx_root_table_legacy(cmd_list: *mut u8, root_idx: u32, gpu_handle: u64) {
    // SAFETY: exact D3D12.X graphics root-table packet encoding verified against
    // `+0x00321ec..+0x0032296` and `+0x003222a..+0x00322e8`.
    unsafe {
        let cur = *(cmd_list.add(0x18) as *const *mut u8);
        let end = *(cmd_list.add(0x30) as *const *mut u8);
        if cur < end {
            let mut hdr = *(cmd_list.add(0x144 + (root_idx as usize) * 4) as *const u32);
            if hdr < 0x4000_0000 {
                *cmd_list.add(0x140) = 1;
            } else {
                hdr = adjust_gfx_packet_hdr(hdr, 0, *cmd_list.add(0x548));
            }
            (cur as *mut u32).write(hdr);
            (cur.add(4) as *mut u32).write(gpu_handle as u32);
            (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(8));
        } else {
            let vt = *(cmd_list as *const *const usize);
            let f: SetRootTableVtableFn = std::mem::transmute(*vt.add(0x120 / 8));
            f(cmd_list, root_idx, gpu_handle);
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn emit_gfx_root_view_legacy(cmd_list: *mut u8, root_idx: u32, gpu_va: u64, vtable_off: usize) -> bool {
    // SAFETY: exact D3D12.X graphics root-view packet encoding verified against
    // `+0x003230e..+0x003238c` (SRV) and `+0x00323b3..+0x0032425` (UAV).
    unsafe {
        let cur = *(cmd_list.add(0x18) as *const *mut u8);
        let end = *(cmd_list.add(0x30) as *const *mut u8);
        if cur < end {
            let mut hdr = *(cmd_list.add(0x144 + (root_idx as usize) * 4) as *const u32);
            if hdr < 0x4000_0000 {
                *cmd_list.add(0x140) = 1;
            } else {
                hdr = adjust_gfx_packet_hdr(hdr, 0x100, *cmd_list.add(0x548));
            }
            (cur as *mut u32).write(hdr);
            (cur.add(4) as *mut u64).write_unaligned(gpu_va);
            (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(12));
            false
        } else {
            let vt = *(cmd_list as *const *const usize);
            let f: SetRootViewVtableFn = std::mem::transmute(*vt.add(vtable_off / 8));
            f(cmd_list, root_idx, gpu_va);
            true
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn emit_gfx_root_consts_legacy(cmd_list: *mut u8, ridx: u32, count: u32, src: *const u32) {
    unsafe {
        let cur = *(cmd_list.add(0x18) as *const *mut u8);
        let end = *(cmd_list.add(0x30) as *const *mut u8);
        if cur < end {
            let mut hdr = *(cmd_list.add(0x144 + (ridx as usize) * 4) as *const u32);
            if hdr < 0x4000_0000 {
                *cmd_list.add(0x140) = 1;
            } else {
                let extra = match count {
                    1 => 0,
                    2 => 0x100,
                    4 => 0x200,
                    _ => 0x300,
                };
                hdr = adjust_gfx_packet_hdr(hdr, extra, *cmd_list.add(0x548));
            }
            let pkt = hdr.wrapping_add(count.wrapping_sub(1) << 16);
            (cur as *mut u32).write(pkt);
            std::ptr::copy_nonoverlapping(src, cur.add(4) as *mut u32, count as usize);
            (cmd_list.add(0x18) as *mut *mut u8).write(cur.add(4 + (count as usize) * 4));
        } else {
            let vt = *(cmd_list as *const *const usize);
            let set_consts: SetRootConstsVtableFn = std::mem::transmute(*vt.add(0x140 / 8));
            set_consts(cmd_list, ridx, count, src, 0);
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn ensure_gfx_cmd_list_cold(ctx: *mut u8, ring_ctx: *mut u8, base: usize) -> *mut u8 {
    unsafe {
        let ensure: VoidCtxFn = std::mem::transmute(base + GFX_ENSURE_CMDLIST_RVA);
        ensure(ring_ctx);
        *(ctx.add(0x127c8) as *const *mut u8)
    }
}

#[cold]
#[inline(never)]
unsafe fn alloc_gfx_ring_slow_cold(ring_ctx: *mut u8, bytes: u32, stride: u32, base: usize) -> *mut u8 {
    unsafe {
        let slow: RingAllocSlowFn = std::mem::transmute(base + GFX_ALLOC_SLOW_RVA);
        slow(ring_ctx, bytes, stride)
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn bind_gfx_tables_fallback_cold(
    ctx: *mut u8,
    pipe: *const u8,
    ring_ctx: *mut u8,
    cmd_list: *mut u8,
    dirty: u64,
    base: usize,
    stride: u32,
    ring_base: u64,
    gpu_offset: u64,
    direct: bool,
    force_rebind: bool,
) {
    unsafe {
        let direct_table_addr = DIRECT_GFX_TABLE.load(Relaxed);
        let fill: FillTableFn = std::mem::transmute(base + GFX_TABLE_FILL_RVA);

        for i in 0..4usize {
            let root_idx = *pipe.add(0x50 + i);
            if root_idx == 0xff {
                continue;
            }
            let table_dirty = ((dirty >> i) & 0x1011) != 0;
            let cached = *(ctx.add(0x32180 + i * 8) as *const u64);

            if table_dirty || cached == 0 {
                let persistent = *(ctx.add(0x32160 + i * 8) as *const u64);
                let gpu_handle = if persistent != 0 {
                    persistent
                } else {
                    let layout = *(pipe.add(0x30 + i * 8) as *const *const u8);
                    let count = *(layout.add(8) as *const u16) as u32;
                    if count == 0 {
                        continue;
                    }
                    let bytes = count.wrapping_mul(stride);
                    let mut cpu_ptr =
                        super::ring::bump_alloc_fast_inner(ring_ctx, bytes, stride, ring_base);
                    if cpu_ptr.is_null() {
                        cpu_ptr = alloc_gfx_ring_slow_cold(ring_ctx, bytes, stride, base);
                    }
                    fill(ring_ctx, layout, cpu_ptr);
                    (cpu_ptr as u64).wrapping_add(gpu_offset)
                };
                (ctx.add(0x32180 + i * 8) as *mut u64).write(gpu_handle);
                if direct {
                    let f: SetRootTableVtableFn = std::mem::transmute(direct_table_addr);
                    f(cmd_list, root_idx as u32, gpu_handle);
                } else {
                    emit_gfx_root_table_legacy(cmd_list, root_idx as u32, gpu_handle);
                }
            } else if force_rebind {
                if direct {
                    let f: SetRootTableVtableFn = std::mem::transmute(direct_table_addr);
                    f(cmd_list, root_idx as u32, cached);
                } else {
                    emit_gfx_root_table_legacy(cmd_list, root_idx as u32, cached);
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn emit_gfx_root_views_legacy_loop(
    ctx: *mut u8,
    pipe: *const u8,
    cmd_list: *mut u8,
    mut count: u8,
    rbase_off: usize,
    count_off: usize,
    va_base_off: usize,
    vtable_off: usize,
) {
    unsafe {
        let mut k = 0usize;
        while k < count as usize {
            let ridx = (*pipe.add(rbase_off) as usize + k) as u32;
            let gpu_va = *(ctx.add(va_base_off + k * 8) as *const u64);
            if emit_gfx_root_view_legacy(cmd_list, ridx, gpu_va, vtable_off) {
                count = *pipe.add(count_off);
            }
            k += 1;
        }
    }
}

#[inline(always)]
unsafe fn bind_gfx_descriptor_tables_alt_inner(ctx: *mut u8, dirty: u64, base: usize) {
    // SAFETY: verified instruction-for-instruction against `+0x0032130..+0x0032518`.
    unsafe {
        let pipe = *(ctx.add(0x12328) as *const *const u8);
        let ring_ctx = ctx.add(0x12780);
        let mut cmd_list = *(ctx.add(0x127c8) as *const *mut u8);
        if cmd_list.is_null() {
            cmd_list = ensure_gfx_cmd_list_cold(ctx, ring_ctx, base);
        }

        // Hoist `is_direct_larp_list` and hot direct fn pointers once per call.
        let direct = is_direct_larp_list(cmd_list);

        // 1. Bind up to 4 graphics root descriptor tables.
        //    Direct tablefill bridge (Phase 16C): call `fill_gfx_table_native`
        //    (bypassing `tablefill::NOTE` TLS) and flush all updated tables
        //    into `larp-gpu` in one batched call.
        let stride = *((base + DESC_STRIDE_RVA) as *const u32);
        let ring_base = *((base + RING_BASE_PTR_RVA) as *const u64);
        let gpu_offset = *((base + DESC_GPU_OFFSET_RVA) as *const u64);
        let orig_fill = ORIG_GFX_FILL.load(Relaxed);
        let batch_fn = DIRECT_GFX_TABLES_BATCH.load(Relaxed);
        let use_bridge = direct && batch_fn != 0 && orig_fill != 0 && gpu_offset == 0;
        let force_rebind = (dirty & (1u64 << 16)) != 0;

        if use_bridge {
            let mut batch = [std::mem::MaybeUninit::<DirectTableEntry>::uninit(); 4];
            let mut batch_len = 0usize;

            for i in 0..4usize {
                let root_idx = *pipe.add(0x50 + i);
                if root_idx == 0xff {
                    continue;
                }
                let table_dirty = ((dirty >> i) & 0x1011) != 0;
                let cached = *(ctx.add(0x32180 + i * 8) as *const u64);

                if table_dirty || cached == 0 {
                    // Defer `persistent` & `layout` loads to dirty/uncached tables only.
                    let persistent = *(ctx.add(0x32160 + i * 8) as *const u64);
                    let (gpu_handle, layout_raw) = if persistent != 0 {
                        (persistent, 0u64)
                    } else {
                        let layout = *(pipe.add(0x30 + i * 8) as *const *const u8);
                        let count = *(layout.add(8) as *const u16) as u32;
                        if count == 0 {
                            continue;
                        }
                        let bytes = count.wrapping_mul(stride);
                        let mut cpu_ptr =
                            super::ring::bump_alloc_fast_inner(ring_ctx, bytes, stride, ring_base);
                        if cpu_ptr.is_null() {
                            cpu_ptr = alloc_gfx_ring_slow_cold(ring_ctx, bytes, stride, base);
                        }
                        fill_gfx_table_native(base, ring_ctx, layout, cpu_ptr);
                        (cpu_ptr as u64, layout as u64)
                    };
                    (ctx.add(0x32180 + i * 8) as *mut u64).write(gpu_handle);
                    batch[batch_len].write(DirectTableEntry {
                        slot: root_idx as u32,
                        _pad: 0,
                        handle: gpu_handle,
                        layout: layout_raw,
                    });
                    batch_len += 1;
                } else if force_rebind {
                    batch[batch_len].write(DirectTableEntry {
                        slot: root_idx as u32,
                        _pad: 0,
                        handle: cached,
                        layout: 0,
                    });
                    batch_len += 1;
                }
            }
            if batch_len != 0 {
                let f: SetRootTablesBatchFn = std::mem::transmute(batch_fn);
                f(cmd_list, batch.as_ptr().cast::<DirectTableEntry>(), batch_len);
            }
        } else {
            bind_gfx_tables_fallback_cold(
                ctx,
                pipe,
                ring_ctx,
                cmd_list,
                dirty,
                base,
                stride,
                ring_base,
                gpu_offset,
                direct,
                force_rebind,
            );
        }

        // 2. Graphics root CBVs (bit 36 = 0x24).
        if (dirty & (1u64 << 36)) != 0 {
            let count = *pipe.add(0x59);
            if count != 0 {
                if direct {
                    let f: SetRootViewVtableFn = std::mem::transmute(DIRECT_GFX_SRV.load(Relaxed));
                    let rbase = *pipe.add(0x58) as u32;
                    for k in 0..count as usize {
                        let gpu_va = *(ctx.add(CTX_GFX_ROOT_SRV_VA_OFF + k * 8) as *const u64);
                        f(cmd_list, rbase + k as u32, gpu_va);
                    }
                } else {
                    emit_gfx_root_views_legacy_loop(
                        ctx,
                        pipe,
                        cmd_list,
                        count,
                        0x58,
                        0x59,
                        CTX_GFX_ROOT_SRV_VA_OFF,
                        0x160,
                    );
                }
            }
        }

        // 3. Graphics root SRVs (bit 37 = 0x25).
        if (dirty & (1u64 << 37)) != 0 {
            let count = *pipe.add(0x5b);
            if count != 0 {
                if direct {
                    let f: SetRootViewVtableFn = std::mem::transmute(DIRECT_GFX_UAV.load(Relaxed));
                    let rbase = *pipe.add(0x5a) as u32;
                    for k in 0..count as usize {
                        let gpu_va = *(ctx.add(0xda80 + k * 8) as *const u64);
                        f(cmd_list, rbase + k as u32, gpu_va);
                    }
                } else {
                    emit_gfx_root_views_legacy_loop(ctx, pipe, cmd_list, count, 0x5a, 0x5b, 0xda80, 0x170);
                }
            }
        }

        // 4. Graphics root 32-bit constants (bit 38 = 0x26).
        if (dirty & (1u64 << 38)) != 0 {
            let count = *pipe.add(0x57) as u32;
            if count != 0 {
                let ridx = *pipe.add(0x56) as u32;
                let src = ctx.add(0x47a48) as *const u32;
                if direct {
                    let set_consts: SetRootConstsVtableFn = std::mem::transmute(DIRECT_GFX_CONSTS.load(Relaxed));
                    set_consts(cmd_list, ridx, count, src, 0);
                } else {
                    emit_gfx_root_consts_legacy(cmd_list, ridx, count, src);
                }
            }
        }
    }
}

pub extern "win64" fn recomp_bind_gfx_descriptor_tables_alt(ctx: *mut u8, dirty: u64) {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe { bind_gfx_descriptor_tables_alt_inner(ctx, dirty, base) };
}

// ---------------------------------------------------------------------------
// 3c. `vic_BindDrawVertexStreams` (`+0x0033cc0`, #2 hottest self on render
//     threads): collapses 16 `tls::redirect` thunk calls into a single inline
//     `gs:[0x58]` TLS read and inlines `MAP_VERTEX_SLOT_RVA` (`RVA 0x0078_B960`, slot lookup),
//     `DUMMY_VB_INIT_RVA` (`RVA 0x043A_4AB0`, dummy VB singleton), and `RVA 0x04F8_0240` (root CBV0 bind).

type LazyTlsInitFn = unsafe extern "win64" fn();
type MeshCheckReadyFn = unsafe extern "win64" fn(*const u8) -> u8;
type MeshBindGeomFn = unsafe extern "win64" fn(*mut u8, usize);
type MapVertexSlotFn = unsafe extern "win64" fn(u32) -> i32;
type GetDummyVbFn = unsafe extern "win64" fn() -> usize;

#[cold]
#[inline(never)]
unsafe extern "C" fn clear_vertex_stream_state_cold(ctx: *mut u8) {
    unsafe {
        std::ptr::write_bytes(ctx.add(0x12420), 0, 256);
        std::ptr::write_bytes(ctx.add(0x12538), 0, 256);
        *ctx.add(0x12523) |= 0x20;
        (ctx.add(0x12530) as *mut u32).write(0);
    }
}

#[inline(always)]
unsafe fn clear_vertex_stream_state(ctx: *mut u8) {
    // SAFETY: exact match to `+0x0033e2b..+0x0033ecc` and `+0x003426b..+0x003430c`.
    // Outlining the 512B zeroing + count reset keeps YMM stores, `vzeroupper`,
    // and redundant zero stores out of consecutive mesh/pulling draws.
    unsafe {
        if *(ctx.add(0x12530) as *const u32) != 0 {
            clear_vertex_stream_state_cold(ctx);
        }
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn release_prev_cbv0_cold(ctx: *mut u8, prev: usize, base: usize) {
    unsafe {
        let ring_base = *((base + RING_BASE_PTR_RVA) as *const u64);
        let page_size = *((base + RING_PAGE_SIZE_RVA) as *const u32);
        let records_base = *((base + RING_RECORDS_PTR_RVA) as *const usize);
        let _ = super::ring::release_page_users_inner(
            ctx,
            prev as *mut u8,
            ring_base,
            page_size,
            records_base,
        );
    }
}

/// Verified `grcContext` root SRV VA/size slot offsets (`hooks.rs:1789-1793`,
/// `pieces.rs:288-306`).
const CTX_GFX_ROOT_SRV_VA_OFF: usize = 0xda40;
const CTX_GFX_ROOT_SRV_SIZE_OFF: usize = 0xda60;
const CTX_CMP_ROOT_SRV_VA_OFF: usize = 0xdac0;
const CTX_CMP_ROOT_SRV_SIZE_OFF: usize = 0xdae0;
#[cfg(test)]
const CTX_ROOT_SRV_SLOTS: usize = 4;

/// Reads `(gpu_va, size)` directly from `grcContext + 0xDA40/+0xDA60` (graphics)
/// or `+0xDAC0/+0xDAE0` (compute).
#[cfg(test)]
#[inline(always)]
unsafe fn read_root_srv_size(ctx: *const u8, compute: bool, slot: usize) -> u64 {
    debug_assert!(slot < CTX_ROOT_SRV_SLOTS);
    let base = if compute {
        CTX_CMP_ROOT_SRV_SIZE_OFF
    } else {
        CTX_GFX_ROOT_SRV_SIZE_OFF
    };
    unsafe { *(ctx.add(base + slot * 8) as *const u64) }
}

#[cfg(test)]
#[inline(always)]
unsafe fn read_root_srv_va(ctx: *const u8, compute: bool, slot: usize) -> u64 {
    debug_assert!(slot < CTX_ROOT_SRV_SLOTS);
    let base = if compute {
        CTX_CMP_ROOT_SRV_VA_OFF
    } else {
        CTX_GFX_ROOT_SRV_VA_OFF
    };
    unsafe { *(ctx.add(base + slot * 8) as *const u64) }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn bind_root_cbv0_remap_cold(ctx: *mut u8, mut vptr: u64, size: u32, base: usize) {
    unsafe {
        let rbase = *((base + ROOT_CBV0_REMAP_BASE_RVA) as *const u64);
        let (diff, borrow) = vptr.overflowing_sub(rbase);
        if !borrow {
            let rend = rbase.wrapping_add(*((base + ROOT_CBV0_REMAP_SIZE_RVA) as *const u64));
            if rend > vptr {
                vptr = diff.wrapping_add(*((base + ROOT_CBV0_REMAP_DST_RVA) as *const u64));
            }
        }
        (ctx.add(CTX_GFX_ROOT_SRV_VA_OFF) as *mut u64).write(vptr);
        (ctx.add(CTX_GFX_ROOT_SRV_SIZE_OFF) as *mut u64).write(u64::from(size));
        *ctx.add(0x24) |= 0x10;
    }
}

#[inline(always)]
unsafe fn bind_root_cbv0_inline(
    ctx: *mut u8,
    vptr: u64,
    size: u32,
    base: usize,
    learned_ptr: usize,
) {
    // SAFETY: verified instruction-for-instruction against `FUN_144f80240` (`+0x4f80240`)
    // and `apps/larp/src/pieces.rs::graphics_root_view`.
    unsafe {
        let prev = *(ctx.add(0x47a00) as *const usize);
        if prev != 0 {
            (ctx.add(0x47a00) as *mut usize).write(0);
            release_prev_cbv0_cold(ctx, prev, base);
        }
        if learned_ptr != 0 {
            // `pieces.rs::graphics_root_view`: address stored as given (no window move),
            // and size stored directly at `ctx + 0xDA60`. Notify `rootsize::learned`
            // directly (no `extern "C"` `#[inline(never)]` trampoline) and skip null
            // `vptr == 0` binds (`rootsize::learned` returns immediately on 0).
            // NOTE (B-12): `list.rs::state::{graphics,compute}_srv` still consumes
            // TLS `SET[compute]` rather than `ctx + 0xDA60/+0xDAE0`, so removing the
            // callback completely requires pairing with `larp-gpu::list`/`rootsize`.
            let size64 = u64::from(size);
            (ctx.add(CTX_GFX_ROOT_SRV_VA_OFF) as *mut u64).write(vptr);
            (ctx.add(CTX_GFX_ROOT_SRV_SIZE_OFF) as *mut u64).write(size64);
            *ctx.add(0x24) |= 0x10;
            if vptr != 0 {
                let learned: RootSizeLearnedFn = std::mem::transmute(learned_ptr);
                learned(false, vptr, size64);
            }
        } else {
            bind_root_cbv0_remap_cold(ctx, vptr, size, base);
        }
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn map_vertex_slot_slow_cold(stream_id: u32) -> i32 {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let f: MapVertexSlotFn = std::mem::transmute(base + MAP_VERTEX_SLOT_RVA);
        f(stream_id)
    }
}

#[inline(always)]
unsafe fn map_vertex_slot_inline(stream_id: u32, slot_table: *const i32) -> i32 {
    // SAFETY: verified against `FUN_14078b960` (`+0x078b960`).
    const TRAP_MASK: u64 = 0x000f_fff0_08cc_c0ee;
    let idx = (stream_id & 0xff) as usize;
    unsafe {
        if (TRAP_MASK & (1u64 << (idx & 63))) == 0 {
            *slot_table.add(idx)
        } else {
            map_vertex_slot_slow_cold(stream_id)
        }
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn get_dummy_vb_init_cold() -> usize {
    unsafe {
        let base = IMAGE_BASE.load(Relaxed);
        let init: GetDummyVbFn = std::mem::transmute(base + DUMMY_VB_INIT_RVA);
        init()
    }
}

#[inline(always)]
unsafe fn get_dummy_vb_inline(base: usize) -> usize {
    // SAFETY: verified against `FUN_1443a4ab0` (`+0x43a4ab0`).
    unsafe {
        let cached = *((base + DUMMY_VB_GLOBAL_RVA) as *const usize);
        if cached != 0 {
            cached
        } else {
            get_dummy_vb_init_cold()
        }
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn tls_lazy_init_cold(base: usize) {
    unsafe {
        let init: LazyTlsInitFn = std::mem::transmute(base + TLS_LAZY_INIT_RVA);
        init();
    }
}

/// Retail `PRE_DRAW_NOTIFY_RVA` (`RVA 0x04F2_2150`) sets `cl = 1` and tail-jumps to
/// `RVA 0x0009_3250`, which checks `[tls + 0x08] != 0` (already guaranteed) and
/// immediately returns whenever `(tls[0x8a0] & 0x09) != 0x09`.
#[cold]
#[inline(never)]
unsafe extern "C" fn pre_draw_notify_cold(base: usize) {
    unsafe {
        let pre_notify: LazyTlsInitFn = std::mem::transmute(base + PRE_DRAW_NOTIFY_RVA);
        pre_notify();
    }
}

#[cold]
#[inline(never)]
unsafe extern "C" fn fill_missing_mapped_slots_wide_cold(
    vb_slots: *mut usize,
    meta_slots: *mut u64,
    limit: usize,
    bound_mask: u64,
) -> bool {
    let base = IMAGE_BASE.load(Relaxed);
    let mut dirty = false;
    let mut dummy_vb = 0usize;
    unsafe {
        for s in 0..limit {
            if (bound_mask & (1u64 << (s & 63))) == 0 {
                if dummy_vb == 0 {
                    dummy_vb = get_dummy_vb_inline(base);
                }
                let p_vb = vb_slots.add(s);
                let p_meta = meta_slots.add(s);
                if p_vb.read() != dummy_vb || p_meta.read() != 4 {
                    p_vb.write(dummy_vb);
                    p_meta.write(4);
                    dirty = true;
                }
            }
        }
    }
    dirty
}

/// Outlined mesh-shader geometry path (`140033db0..140033f68`) so its call sites
/// and register pressure stay out of the standard IA vertex-stream binding fast path.
#[inline(never)]
unsafe extern "C" fn bind_mesh_vertex_streams_out(
    geom: *const u8,
    ctx: *mut u8,
    ctx_slot: *const *mut u8,
) -> u32 {
    let base = IMAGE_BASE.load(Relaxed);
    unsafe {
        let m40 = *(geom.add(0x40) as *const *const u8);
        let check_ready: MeshCheckReadyFn = std::mem::transmute(base + MESH_CHECK_READY_RVA);
        if check_ready(m40) == 0 {
            return 0;
        }
        // Overlap `vbuf` and `*(m40)` L2 refills with vertex-stream state clear & CBV0 check.
        let vbuf = *(geom.add(0x08) as *const *const u8);
        let m40_inner = *(m40 as *const *const u8);
        prefetch_t0_ptr(vbuf);
        prefetch_t0_ptr(m40_inner.add(0x28));

        if *(ctx.add(0x12320) as *const usize) != 0 {
            (ctx.add(0x12320) as *mut usize).write(0);
            *ctx.add(0x12522) |= 0x80;
        }
        clear_vertex_stream_state(ctx);

        // `pieces.rs` patches both `+0x0033EF9` and `+0x003433E` (`vbuf+0x18` -> `vbuf+0x38`)
        // so streamed buffers supply their piece GPU address rather than CPU system memory.
        let learned_ptr = ROOTSIZE_LEARNED.load(Relaxed);
        let vbuf_off = if learned_ptr != 0 { 0x38 } else { 0x18 };
        let vptr = *(vbuf.add(vbuf_off) as *const u64);
        if *(ctx.add(0xda40) as *const u64) != vptr {
            let stride = ((*(vbuf.add(0x0c) as *const u16)) & 0xfff) as u32;
            let size = stride.wrapping_mul(*(vbuf.add(0x08) as *const u32));
            bind_root_cbv0_inline(ctx, vptr, size, base, learned_ptr);
        }

        let m28 = *(m40_inner.add(0x28) as *const usize);
        let bind_geom: MeshBindGeomFn = std::mem::transmute(base + MESH_BIND_GEOM_RVA);
        bind_geom(ctx_slot.read(), m28);
        2
    }
}

/// Outlined vertex-pulling path (`1400341fc..140034368`) keeping its call sites out of
/// the standard IA vertex-stream binding fast path.
#[inline(never)]
unsafe extern "C" fn bind_vertex_pulling_streams_out(
    ctx: *mut u8,
    vbuf0: *const u8,
    v40: *const u8,
) -> u32 {
    unsafe {
        if *(v40 as *const u32) == 0 {
            return 0;
        }
        if *(ctx.add(0x12320) as *const usize) != 0 {
            (ctx.add(0x12320) as *mut usize).write(0);
            *ctx.add(0x12522) |= 0x80;
        }
        clear_vertex_stream_state(ctx);

        // `pieces.rs` patches both `+0x0033EF9` and `+0x003433E` (`vbuf+0x18` -> `vbuf+0x38`)
        // so streamed buffers supply their piece GPU address rather than CPU system memory.
        let base = IMAGE_BASE.load(Relaxed);
        let learned_ptr = ROOTSIZE_LEARNED.load(Relaxed);
        let vbuf_off = if learned_ptr != 0 { 0x38 } else { 0x18 };
        let vptr = *(vbuf0.add(vbuf_off) as *const u64);
        if *(ctx.add(0xda40) as *const u64) != vptr {
            let stride = ((*(vbuf0.add(0x0c) as *const u16)) & 0xfff) as u32;
            let size = stride.wrapping_mul(*(vbuf0.add(0x08) as *const u32));
            bind_root_cbv0_inline(ctx, vptr, size, base, learned_ptr);
        }
        1
    }
}

/// Core IA vertex-stream binding loop for both `decl_mapped = true` and `false`.
/// Splitting `decl_mapped` outside the loop removes the per-stream branch and drops
/// dead loop-carried state (`last_count` on mapped; `slot_table`/`bound_mask`/`max_slot`/
/// `slot >= 0` on direct), keeping `elem_arr`, `v40`, `override_mask`, and `slot_table`
/// in registers with zero inner-loop stack spills.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn bind_ia_vertex_streams_loop(
    ctx: *mut u8,
    vbuf0: *const u8,
    v40: *const u8,
    elem_arr: *const u32,
    mut pipe_mask: u64,
    mut decl_mask: u64,
    decl_mapped: bool,
    override_mask: u32,
    base: usize,
) {
    unsafe {
        let vb_slots = ctx.add(0x12420) as *mut usize;
        let meta_slots = ctx.add(0x12538) as *mut u64;
        let vb_ptr = vbuf0 as usize;
        let mut elem_idx: usize = 0;
        let mut dirty_vb = false;

        if decl_mapped {
            let slot_table = (base + MAP_VERTEX_SLOT_TABLE_RVA) as *const i32;
            let mut max_slot: i32 = -1;
            let mut bound_mask: u64 = 0;

            loop {
                let stream_id = (*elem_arr.add(elem_idx)) >> 26;
                let slot = map_vertex_slot_inline(stream_id, slot_table);

                if slot >= 0 {
                    let s = slot as usize;
                    let p_vb = vb_slots.add(s);
                    let p_meta = meta_slots.add(s);
                    if (override_mask & (1u32 << (stream_id & 31))) != 0 {
                        let dummy_vb = get_dummy_vb_inline(base);
                        if p_vb.read() != dummy_vb || p_meta.read() != 4 {
                            p_vb.write(dummy_vb);
                            p_meta.write(4);
                            dirty_vb = true;
                        }
                    } else if *v40.add(0x104 + stream_id as usize) != 0 {
                        let stride_b = *v40.add(0xd0 + stream_id as usize) as u64;
                        let off_u32 = *(v40.add((stream_id as usize) * 4) as *const u32) as u64;
                        let packed = (off_u32 << 32) | stride_b;
                        if p_vb.read() != vb_ptr || p_meta.read() != packed {
                            p_vb.write(vb_ptr);
                            p_meta.write(packed);
                            dirty_vb = true;
                        }
                    } else if p_vb.read() != 0 {
                        p_vb.write(0);
                        p_meta.write(0);
                        dirty_vb = true;
                    }
                    bound_mask |= 1u64 << (s & 63);
                }

                let shift = decl_mask.trailing_zeros().wrapping_add(1);
                if max_slot <= slot {
                    max_slot = slot;
                }
                pipe_mask = pipe_mask.wrapping_shr(shift);
                if pipe_mask == 0 {
                    break;
                }
                decl_mask = decl_mask.wrapping_shr(shift);
                elem_idx += 1;
                if decl_mask == 0 {
                    break;
                }
            }

            let final_count = if max_slot >= 0 {
                let limit = (max_slot + 1) as usize;
                if limit <= 64 {
                    let full_mask = if limit == 64 { u64::MAX } else { (1u64 << limit) - 1 };
                    let mut missing = full_mask & !bound_mask;
                    if missing != 0 {
                        let dummy_vb = get_dummy_vb_inline(base);
                        while missing != 0 {
                            let s = missing.trailing_zeros() as usize;
                            missing &= missing - 1;
                            let p_vb = vb_slots.add(s);
                            let p_meta = meta_slots.add(s);
                            if p_vb.read() != dummy_vb || p_meta.read() != 4 {
                                p_vb.write(dummy_vb);
                                p_meta.write(4);
                                dirty_vb = true;
                            }
                        }
                    }
                } else {
                    dirty_vb |= fill_missing_mapped_slots_wide_cold(
                        vb_slots, meta_slots, limit, bound_mask,
                    );
                }
                limit as u32
            } else {
                0
            };
            (ctx.add(0x12530) as *mut u32).write(final_count);
        } else {
            let mut last_count: u32;

            loop {
                let stream_id = (*elem_arr.add(elem_idx)) >> 26;
                let s = elem_idx;
                let p_vb = vb_slots.add(s);
                let p_meta = meta_slots.add(s);
                if (override_mask & (1u32 << (stream_id & 31))) != 0 {
                    let dummy_vb = get_dummy_vb_inline(base);
                    if p_vb.read() != dummy_vb || p_meta.read() != 4 {
                        p_vb.write(dummy_vb);
                        p_meta.write(4);
                        dirty_vb = true;
                    }
                    last_count = (s + 1) as u32;
                } else if *v40.add(0x104 + stream_id as usize) != 0 {
                    let stride_b = *v40.add(0xd0 + stream_id as usize) as u64;
                    let off_u32 = *(v40.add((stream_id as usize) * 4) as *const u32) as u64;
                    let packed = (off_u32 << 32) | stride_b;
                    if p_vb.read() != vb_ptr || p_meta.read() != packed {
                        p_vb.write(vb_ptr);
                        p_meta.write(packed);
                        dirty_vb = true;
                    }
                    last_count = (s + 1) as u32;
                } else {
                    if p_vb.read() != 0 {
                        p_vb.write(0);
                        p_meta.write(0);
                        dirty_vb = true;
                    }
                    last_count = s as u32;
                }

                let shift = decl_mask.trailing_zeros().wrapping_add(1);
                pipe_mask = pipe_mask.wrapping_shr(shift);
                if pipe_mask == 0 {
                    break;
                }
                decl_mask = decl_mask.wrapping_shr(shift);
                elem_idx += 1;
                if decl_mask == 0 {
                    break;
                }
            }

            (ctx.add(0x12530) as *mut u32).write(last_count);
        }

        if dirty_vb {
            *ctx.add(0x12523) |= 0x20;
        }
    }
}

/// Core implementation of `vic_BindDrawVertexStreams` (`+0x0033cc0`).
#[inline(always)]
unsafe fn bind_draw_vertex_streams_inner(geom: *const u8, mask_ptr: *const u32) -> u32 {
    // SAFETY: verified instruction-for-instruction against `+0x0033cc0..+0x003445f`.
    unsafe {
        // Prefetch `geom` and `mask_ptr` immediately so they overlap the TLS -> ctx -> pipe loads.
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch(geom.cast(), _MM_HINT_T0);
            _mm_prefetch(mask_ptr.cast(), _MM_HINT_T0);
        }

        // Single inline TLS lookup + lazy init check (replaces 16 `tls::redirect` calls!).
        let tls = super::sync::current_title_tls_block();
        if tls.add(0x08).read() == 0 {
            tls_lazy_init_cold(IMAGE_BASE.load(Relaxed));
        }
        let ctx_slot = tls.add(0x12a8) as *const *mut u8;
        let mut ctx = ctx_slot.read();
        let pipe = *(ctx.add(0x12328) as *const *const u8);

        let p79 = *pipe.add(0x79);
        if *ctx.add(0x1237d) != p79 {
            *ctx.add(0x1237d) = p79;
            let bit18 = u64::from(*ctx.add(0x123fd) != p79) << 18;
            let dirty_ptr = ctx.add(0x12520) as *mut u64;
            dirty_ptr.write((dirty_ptr.read() & !0x4_0000u64) | bit18);
        }

        let p8 = *(pipe.add(0x08) as *const *const u8);
        if !p8.is_null()
            && ((*(p8.add(0x50) as *const u64) & 0x0300_0000_0000_0000) == 0x0300_0000_0000_0000)
        {
            return bind_mesh_vertex_streams_out(geom, ctx, ctx_slot);
        }

        // Prefetch `vbuf0` and `decl` (and reuse those loads on the common fast path
        // where `(tls[0x8a0] & 0x09) != 0x09` skips `PRE_DRAW_NOTIFY_RVA`).
        let mut p8 = p8;
        let mut vbuf0 = std::ptr::null::<u8>();
        let mut decl_cached = std::ptr::null::<u8>();
        if !p8.is_null() {
            vbuf0 = *(geom.add(0x08) as *const *const u8);
            decl_cached = *(geom.add(0x20) as *const *const u8);
            prefetch_t0_ptr(vbuf0);
            prefetch_t0_ptr(vbuf0.wrapping_add(0x40));
            prefetch_t0_ptr(decl_cached);
            prefetch_t0_ptr(decl_cached.wrapping_add(0x118));
        }

        // Standard / vertex-pulling geometry path (`140033f6d..14003444c`).
        if (tls.add(0x8a0).read() & 0x09) == 0x09 {
            pre_draw_notify_cold(IMAGE_BASE.load(Relaxed));
            ctx = ctx_slot.read();
            p8 = *(pipe.add(0x08) as *const *const u8);
            vbuf0 = *(geom.add(0x08) as *const *const u8);
            decl_cached = *(geom.add(0x20) as *const *const u8);
        }

        let g10 = *(geom.add(0x10) as *const usize);
        if *(ctx.add(0x12638) as *const usize) != g10 {
            (ctx.add(0x12638) as *mut usize).write(g10);
            *ctx.add(0x12523) |= 0x01;
        }

        if p8.is_null() {
            return 0;
        }
        let v40 = *(vbuf0.add(0x40) as *const *const u8);
        prefetch_t0_ptr(v40);

        if (*p8.add(0x56) & 0x10) != 0 {
            return bind_vertex_pulling_streams_out(ctx, vbuf0, v40);
        }

        // Standard IA vertex stream binding (`140033fd3..140034447`).
        // Prefetch `v40+0xc0`/`v40+0x100` and `ctx+0x12420` (`vb_slots`) early so
        // they overlap `decl` reads (`meta_slots` at `ctx+0x12538` shares the
        // `ctx+0x12520` cache line already touched above).
        prefetch_t0_ptr(v40.wrapping_add(0xc0));
        prefetch_t0_ptr(v40.wrapping_add(0x100));
        prefetch_t0_ptr(ctx.add(0x12420));
        let pipe_mask = *(p8.add(0x48) as *const u64);
        let decl = decl_cached;
        let elem_arr = *(decl.add(0x118) as *const *const u32);
        prefetch_t0_ptr(elem_arr.cast());
        let decl_mask = *(decl.add(0x08) as *const u64);
        let decl_mapped = (*decl.add(0x55) as i8) < 0;

        if *(ctx.add(0x12320) as *const *const u8) != decl {
            (ctx.add(0x12320) as *mut *const u8).write(decl);
            *ctx.add(0x12522) |= 0x80;
        }

        if pipe_mask == 0 || decl_mask == 0 {
            if decl_mapped {
                (ctx.add(0x12530) as *mut u32).write(0);
            }
            return 1;
        }

        bind_ia_vertex_streams_loop(
            ctx,
            vbuf0,
            v40,
            elem_arr,
            pipe_mask,
            decl_mask,
            decl_mapped,
            *mask_ptr,
            IMAGE_BASE.load(Relaxed),
        );
        1
    }
}

pub extern "win64" fn recomp_bind_draw_vertex_streams(geom: *const u8, mask_ptr: *const u32) -> u32 {
    unsafe { bind_draw_vertex_streams_inner(geom, mask_ptr) }
}

// ---------------------------------------------------------------------------
// 4. `vic_IndirectDrawDispatch` (`+0x4e33e10`) &
//    `vic_IndirectDrawOffset` (`+0x555e800`) — hot render-thread ExecuteIndirect
//    frontends (#5 & #11 on render threads).

type DirtyCbFn = unsafe extern "win64" fn(*mut u8, u64, usize);
type FlushStateFn = unsafe extern "win64" fn(*mut u8, u64);
type ExecuteIndirectVtableFn =
    unsafe extern "win64" fn(*mut u8, *const u8, u32, usize, u64, usize, u64);
type ExecuteIndirectGfxVaFn = unsafe extern "win64" fn(*mut u8, *const u8, u32, u64);
type ExecuteIndirectGfxBufFn = unsafe extern "win64" fn(*mut u8, *const u8, usize, u64);

const DIRTY_MASK_LO: u64 = 0x0000_03ff_fffd_ffff;
const DIRTY_MASK_HI: u64 = 0x0000_0372_0002_f0ff;
const DIRTY_TABLE_BITS: u64 = 0x0000_0070_0000_f0ff;

/// Shared state-flush prefix for `+0x4e33e10` and `+0x555e800`.
/// Replaces both `LOCK CMPXCHG` retry loops (`+0x4000000` / `-0x4000000`) with
/// single `fetch_add` / `fetch_sub` (`LOCK XADD`) instructions.
#[inline(always)]
unsafe fn indirect_draw_flush_prefix(ctx: *mut u8, base: usize) -> *mut u8 {
    // SAFETY: offsets verified directly against `+0x4e33e10` and `+0x555e800`.
    unsafe {
        let ring_ctx = ctx.add(0x12780);
        let mut cmd_list = *(ctx.add(0x127c8) as *const *mut u8);
        if cmd_list.is_null() {
            let ensure: VoidCtxFn = std::mem::transmute(base + GFX_ENSURE_CMDLIST_RVA);
            ensure(ring_ctx);
            cmd_list = *(ctx.add(0x127c8) as *const *mut u8);
        }

        let d0 = *(ctx.add(0x20) as *const u64);
        let cur_lo = *(ctx.add(0x12520) as *const u64);
        let cur_hi = *(ctx.add(0x12528) as *const u64);
        let merged_lo = (d0 & DIRTY_MASK_LO) | cur_lo;
        let merged_hi = (d0 & DIRTY_MASK_HI) | cur_hi;
        (ctx.add(0x12520) as *mut u64).write(merged_lo);
        (ctx.add(0x12528) as *mut u64).write(merged_hi);
        (ctx.add(0x20) as *mut u64).write(0);

        let mut flush_bits = merged_lo;
        if (merged_lo & 0x0000_0300_0000_0000) != 0 {
            let cb_addr = *(ctx.add(0x122c0) as *const usize);
            if cb_addr != 0 {
                let ref_atomic = &*(*(ctx.add(0x12198) as *const *const AtomicU32));
                ref_atomic.fetch_add(0x0400_0000, AcqRel);
                let cb: DirtyCbFn = std::mem::transmute(cb_addr);
                let user = *(ctx.add(0x122c8) as *const usize);
                cb(ctx, merged_lo, user);
                ref_atomic.fetch_sub(0x0400_0000, AcqRel);
                flush_bits = *(ctx.add(0x12520) as *const u64);
            }
        }

        if (flush_bits & !DIRTY_TABLE_BITS) != 0 {
            let d1 = *(ctx.add(0x20) as *const u64);
            (ctx.add(0x20) as *mut u64).write(0);
            let p_hi = ctx.add(0x12528) as *mut u64;
            p_hi.write(p_hi.read() | d1);
            (ctx.add(0x12520) as *mut u64).write(0);
            let full_flush: FlushStateFn = std::mem::transmute(base + FLUSH_STATE_FULL_RVA);
            full_flush(ctx, flush_bits | d1);
        } else if flush_bits != 0 {
            let d1 = *(ctx.add(0x20) as *const u64);
            (ctx.add(0x20) as *mut u64).write(0);
            let p_hi = ctx.add(0x12528) as *mut u64;
            p_hi.write(p_hi.read() | d1);
            (ctx.add(0x12520) as *mut u64).write(0);
            bind_gfx_descriptor_tables_alt_inner(ctx, flush_bits | d1, base);
        }

        if (merged_lo & DIRTY_TABLE_BITS) != 0 {
            let p_hi = ctx.add(0x12528) as *mut u64;
            p_hi.write(p_hi.read() | DIRTY_TABLE_BITS);
        }

        *ctx.add(0x121a4) = 1;
        let pre_bind: VoidCtxFn = std::mem::transmute(base + GFX_PRE_BIND_RVA);
        pre_bind(ring_ctx);
        cmd_list
    }
}

/// Replacement for `FUN_144e33e10` (`+0x4e33e10`).
pub extern "win64" fn recomp_indirect_draw_dispatch(ctx: *mut u8, arg_obj: *const u8, extra_off: u32) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4e33e10` lines `144e33f4d..144e33ffc`.
    unsafe {
        let cmd_list = indirect_draw_flush_prefix(ctx, base);
        if *(ctx.add(0x32148) as *const usize) != 0 {
            let arg_buf = *(arg_obj.add(0x20) as *const usize);
            let flags = *(arg_obj.add(0x10) as *const u16);
            let base_off = if (flags & 0x2040) != 0 {
                *(arg_obj.add(0x14) as *const u32)
            } else {
                0
            };
            let arg_offset = base_off.wrapping_add(extra_off) as u64;
            let cmd_sig = *((base + INDIRECT_CMD_SIG_RVA) as *const *const u8);
            if is_direct_larp_list(cmd_list) {
                if arg_buf != 0 && arg_buf == *((base + INDIRECT_ARG_BUF_RVA) as *const usize) {
                    let heap_base = *((base + HEAP_BASE_PTR_RVA) as *const u64);
                    let direct_va = DIRECT_EXEC_INDIRECT_GFX_VA.load(Relaxed);
                    if heap_base != 0 && direct_va != 0 {
                        let exec_va: ExecuteIndirectGfxVaFn = std::mem::transmute(direct_va);
                        exec_va(cmd_list, cmd_sig, 1, heap_base.wrapping_add(arg_offset));
                        return;
                    }
                }
                let direct_buf = DIRECT_EXEC_INDIRECT_GFX_BUF.load(Relaxed);
                if direct_buf != 0 {
                    let exec_buf: ExecuteIndirectGfxBufFn = std::mem::transmute(direct_buf);
                    exec_buf(cmd_list, cmd_sig, arg_buf, arg_offset);
                    return;
                }
                let exec_ind: ExecuteIndirectVtableFn =
                    std::mem::transmute(DIRECT_EXEC_INDIRECT.load(Relaxed));
                exec_ind(cmd_list, cmd_sig, 1, arg_buf, arg_offset, 0, 0);
            } else {
                let vt = *(cmd_list as *const *const usize);
                let exec_ind: ExecuteIndirectVtableFn = std::mem::transmute(*vt.add(0x1e8 / 8));
                exec_ind(cmd_list, cmd_sig, 1, arg_buf, arg_offset, 0, 0);
            }
        }
    }
}

/// Replacement for `FUN_14555e800` (`+0x555e800`).
pub extern "win64" fn recomp_indirect_draw_offset(ctx: *mut u8, ptr: u64) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x555e800` lines `14555e93c..14555e97c`.
    unsafe {
        let cmd_list = indirect_draw_flush_prefix(ctx, base);
        if *(ctx.add(0x32148) as *const usize) != 0 {
            let heap_base = *((base + HEAP_BASE_PTR_RVA) as *const u64);
            let arg_buf = *((base + INDIRECT_ARG_BUF_RVA) as *const usize);
            let cmd_sig = *((base + INDIRECT_CMD_SIG_RVA) as *const *const u8);
            let direct_va = DIRECT_EXEC_INDIRECT_GFX_VA.load(Relaxed);
            if direct_va != 0 && is_direct_larp_list(cmd_list) && arg_buf != 0 && heap_base != 0 {
                let exec_va: ExecuteIndirectGfxVaFn = std::mem::transmute(direct_va);
                exec_va(cmd_list, cmd_sig, 1, ptr);
            } else {
                let arg_offset = ptr.wrapping_sub(heap_base);
                let exec_ind: ExecuteIndirectVtableFn = if is_direct_larp_list(cmd_list) {
                    std::mem::transmute(DIRECT_EXEC_INDIRECT.load(Relaxed))
                } else {
                    let vt = *(cmd_list as *const *const usize);
                    std::mem::transmute(*vt.add(0x1e8 / 8))
                };
                exec_ind(cmd_list, cmd_sig, 1, arg_buf, arg_offset, 0, 0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Installation.

#[cfg(windows)]
pub(crate) unsafe fn apply(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
    rootsize_learned: Option<RootSizeLearnedFn>,
) -> usize {
    IMAGE_BASE.store(base, Release);
    ROOTSIZE_LEARNED.store(rootsize_learned.map_or(0, |f| f as usize), Release);

    let clear_slots_entry = {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f") {
            recomp_clear_bound_descriptor_slots_avx512 as *const () as usize
        } else {
            recomp_clear_bound_descriptor_slots as *const () as usize
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            recomp_clear_bound_descriptor_slots as *const () as usize
        }
    };
    let targets = [
        FunctionTarget {
            name: "vic_ClearBoundDescriptorSlots",
            offset: CLEAR_BOUND_SLOTS_RVA,
            prologue: CLEAR_BOUND_SLOTS_PROLOGUE,
            replacement: clear_slots_entry,
        },
        FunctionTarget {
            name: "vic_BindGraphicsDescriptorTables",
            offset: BIND_GFX_TABLES_RVA,
            prologue: BIND_GFX_TABLES_PROLOGUE,
            replacement: recomp_bind_gfx_descriptor_tables as *const () as usize,
        },
        FunctionTarget {
            name: "vic_BindComputeDescriptorTables",
            offset: BIND_CMP_TABLES_RVA,
            prologue: BIND_CMP_TABLES_PROLOGUE,
            replacement: recomp_bind_cmp_descriptor_tables as *const () as usize,
        },
        FunctionTarget {
            name: "vic_BindGraphicsDescriptorTablesAlt",
            offset: BIND_GFX_TABLES_ALT_RVA,
            prologue: BIND_GFX_TABLES_ALT_PROLOGUE,
            replacement: recomp_bind_gfx_descriptor_tables_alt as *const () as usize,
        },
        FunctionTarget {
            name: "vic_IndirectDrawDispatch",
            offset: INDIRECT_DRAW_DISPATCH_RVA,
            prologue: INDIRECT_DRAW_DISPATCH_PROLOGUE,
            replacement: recomp_indirect_draw_dispatch as *const () as usize,
        },
        FunctionTarget {
            name: "vic_IndirectDrawOffset",
            offset: INDIRECT_DRAW_OFFSET_RVA,
            prologue: INDIRECT_DRAW_OFFSET_PROLOGUE,
            replacement: recomp_indirect_draw_offset as *const () as usize,
        },
    ];

    let flush_relays_mask = FLUSH_RELAYS_MASK.load(std::sync::atomic::Ordering::Acquire);
    let mut replaced = 0usize;
    for t in &targets {
        if flush_relay_bit(t.offset) & flush_relays_mask != 0 {
            tracing::info!(
                func = t.name,
                offset = format_args!("{:#x}", t.offset),
                "surgical recomp [render]: already hooked by grc_flush relay; direct detour skipped (fallback chained behind relay)"
            );
            continue;
        }
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [render]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [render]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [render]: detour install failed"
                );
            }
        }
    }

    // 7. `vic_BindDrawVertexStreams` (`+0x0033cc0`, #2 hottest CPU self on render threads):
    // Only install once `pieces::install` has supplied `rootsize_learned` and patched
    // the two `vbuf+0x38` loads at `+0x0033EF9` and `+0x003433E`.
    if rootsize_learned.is_some()
        && DRAW_VERTEX_STREAMS_VBUF_PATCH_END_RVA <= size
        && unsafe {
            std::slice::from_raw_parts(
                resolve_rva(base, DRAW_VERTEX_STREAMS_VBUF_PATCH0_RVA) as *const u8,
                4,
            ) == [0x48, 0x8b, 0x50, 0x38]
                && std::slice::from_raw_parts(
                    resolve_rva(base, DRAW_VERTEX_STREAMS_VBUF_PATCH1_RVA) as *const u8,
                    4,
                ) == [0x49, 0x8b, 0x51, 0x38]
        }
    {
        let t = FunctionTarget {
            name: "vic_BindDrawVertexStreams",
            offset: BIND_DRAW_VERTEX_STREAMS_RVA,
            prologue: BIND_DRAW_VERTEX_STREAMS_PROLOGUE,
            replacement: recomp_bind_draw_vertex_streams as *const () as usize,
        };
        match unsafe { super::install_detour(base, size, pool, &t) } {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [render]: replaced (pieces-aware vbuf+0x38 + rootsize)"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [render]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [render]: detour install failed"
                );
            }
        }
    }

    // 8. `vic_BindShaderMaterialParams` (`+0x4da8bd0`, #4 hottest CPU self on render threads):
    // `heap_events.rs::material_binding` detours the first 6 bytes (`+0..+6`); verify the
    // untouched 18-byte prologue tail (`+6..+24`) before enabling the fused native path.
    if BIND_SHADER_PARAMS_RVA + BIND_SHADER_PARAMS_PROLOGUE.len() <= size {
        let live_tail = unsafe {
            std::slice::from_raw_parts(
                (base + BIND_SHADER_PARAMS_RVA + 6) as *const u8,
                BIND_SHADER_PARAMS_PROLOGUE.len() - 6,
            )
        };
        if super::same_code(live_tail, &BIND_SHADER_PARAMS_PROLOGUE[6..]) {
            MATERIAL_BIND_READY.store(true, Release);
            replaced += 1;
            tracing::info!(
                func = "vic_BindShaderMaterialParams",
                offset = format_args!("{:#x}", BIND_SHADER_PARAMS_RVA),
                "surgical recomp [render]: fused into heap_events::material_binding"
            );
        } else {
            tracing::warn!(
                func = "vic_BindShaderMaterialParams",
                offset = format_args!("{:#x}", BIND_SHADER_PARAMS_RVA),
                "surgical recomp [render]: prologue tail differs, fused path skipped"
            );
        }
    }

    replaced
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static RELEASED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    unsafe extern "win64" fn record_release(_ctx: *mut u8, val: usize) {
        RELEASED.lock().unwrap().push(val);
    }

    #[test]
    fn clear_slots_avx2_and_scalar_preserve_exact_order_and_zero_all() {
        let mut ctx_words = vec![0u64; (CLEAR_SLOTS_END + 64) / 8];
        let ctx = ctx_words.as_mut_ptr() as *mut u8;
        let base_ptr = unsafe { ctx.add(CLEAR_SLOTS_START) as *mut usize };
        let indices = [0usize, 3, 4, 17, 407, 408, 1025, CLEAR_SLOTS_COUNT - 1];
        for (k, &idx) in indices.iter().enumerate() {
            unsafe { base_ptr.add(idx).write(0x1000 + k) };
        }

        RELEASED.lock().unwrap().clear();
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe { clear_slots_avx2(ctx, record_release) };
        } else {
            unsafe { clear_slots_scalar(ctx, record_release) };
        }

        let got = RELEASED.lock().unwrap().clone();
        let expected: Vec<usize> = (0..indices.len()).map(|k| 0x1000 + k).collect();
        assert_eq!(got, expected);
        for i in 0..CLEAR_SLOTS_COUNT {
            assert_eq!(unsafe { base_ptr.add(i).read() }, 0);
        }
    }

    static RELEASED_AVX512: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    unsafe extern "win64" fn record_release_avx512(_ctx: *mut u8, val: usize) {
        RELEASED_AVX512.lock().unwrap().push(val);
    }

    /// AVX-512 equivalence: the 8-pointers-per-`_mm512_loadu_si512` path must
    /// release slots in exactly the same ascending order as AVX2/scalar and
    /// invalidate all slots.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn clear_slots_avx512_matches_scalar_exact_order_and_zero_all() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            eprintln!("skipping clear_slots_avx512 equivalence test: CPU lacks avx512f");
            return;
        }
        let mut ctx_words = vec![0u64; (CLEAR_SLOTS_END + 64) / 8];
        let ctx = ctx_words.as_mut_ptr() as *mut u8;
        let base_ptr = unsafe { ctx.add(CLEAR_SLOTS_START) as *mut usize };
        // Spans a fully-populated 8-lane group (40..=47), adjacent lanes, a
        // sparse middle region and the very last slot.
        let indices = [
            0usize,
            3,
            4,
            17,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            407,
            408,
            1025,
            CLEAR_SLOTS_COUNT - 1,
        ];
        let expected: Vec<usize> = (0..indices.len()).map(|k| 0x1000 + k).collect();
        let refill = |base_ptr: *mut usize| {
            for (k, &idx) in indices.iter().enumerate() {
                unsafe { base_ptr.add(idx).write(0x1000 + k) };
            }
        };

        // Scalar reference order.
        refill(base_ptr);
        RELEASED_AVX512.lock().unwrap().clear();
        unsafe { clear_slots_scalar(ctx, record_release_avx512) };
        let scalar_released = RELEASED_AVX512.lock().unwrap().clone();
        assert_eq!(scalar_released, expected, "scalar release order");
        for i in 0..CLEAR_SLOTS_COUNT {
            assert_eq!(unsafe { base_ptr.add(i).read() }, 0);
        }

        // AVX-512 must reproduce the exact same order and invalidation.
        refill(base_ptr);
        RELEASED_AVX512.lock().unwrap().clear();
        unsafe { clear_slots_avx512(ctx, record_release_avx512) };
        let avx512_released = RELEASED_AVX512.lock().unwrap().clone();
        assert_eq!(avx512_released, expected, "avx512 release order");
        for i in 0..CLEAR_SLOTS_COUNT {
            assert_eq!(unsafe { base_ptr.add(i).read() }, 0);
        }

        // A second pass over the already-zeroed array must release nothing.
        RELEASED_AVX512.lock().unwrap().clear();
        unsafe { clear_slots_avx512(ctx, record_release_avx512) };
        assert!(RELEASED_AVX512.lock().unwrap().is_empty());
    }

    #[test]
    fn gfx_packet_hdr_adjustment_matches_title_rules() {
        // Below 0xe100 with stage flag bits (&3) set -> +0x400.
        assert_eq!(adjust_gfx_packet_hdr(0xc000_d000, 0, 1), 0xc000_d400);
        assert_eq!(adjust_gfx_packet_hdr(0xc000_d000, 0x100, 2), 0xc000_d500);
        // Stage flags clear -> no +0x400.
        assert_eq!(adjust_gfx_packet_hdr(0xc000_d000, 0, 0), 0xc000_d000);
        assert_eq!(adjust_gfx_packet_hdr(0xc000_d000, 0x100, 0x04), 0xc000_d100);
        // At or above 0xe100 -> no +0x400 even with stage flags set.
        assert_eq!(adjust_gfx_packet_hdr(0xc000_e100, 0, 3), 0xc000_e100);
        assert_eq!(adjust_gfx_packet_hdr(0xc000_e000, 0x100, 3), 0xc000_e100);
    }

    #[test]
    fn copy_desc32_preserves_exact_bytes_across_unaligned_offsets() {
        let mut src = [0u8; 96];
        for (i, b) in src.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        for s_off in [0usize, 1, 7, 16, 24, 32, 48] {
            for d_off in [0usize, 3, 15, 32, 40] {
                let mut dst = [0xaau8; 96];
                unsafe { copy_desc32(src.as_ptr().add(s_off), dst.as_mut_ptr().add(d_off)) };
                assert_eq!(&dst[d_off..d_off + 32], &src[s_off..s_off + 32]);
                assert!(dst[..d_off].iter().all(|&b| b == 0xaa));
                assert!(dst[d_off + 32..].iter().all(|&b| b == 0xaa));
            }
        }
    }

    #[test]
    fn fill_gfx_table_native_copies_srv_uav_cbv_and_null_descs() {
        let mut ctx_buf = vec![0u8; 0x13000];
        let ring_ctx = unsafe { ctx_buf.as_mut_ptr().add(0x12780) };

        let make_desc = |tag: u8| -> [u8; 32] {
            let mut d = [0u8; 32];
            for (i, b) in d.iter_mut().enumerate() {
                *b = tag.wrapping_add(i as u8);
            }
            d
        };
        let descs: Vec<[u8; 32]> = (1..=20u8).map(make_desc).collect();
        let null_srv_descs: Vec<[u8; 32]> = (0xa0..0xa5u8).map(make_desc).collect();
        let null_uav_descs: Vec<[u8; 32]> = (0xb0..0xb5u8).map(make_desc).collect();
        let null_cbv_desc = make_desc(0xc0);

        // Allocate views with descriptor pointer at +0x18 (SRV/UAV) and +0x38 (CBV).
        let mut views = vec![[0usize; 8]; 20];
        for i in 0..20 {
            views[i][0x18 / 8] = descs[i].as_ptr() as usize;
            views[i][0x38 / 8] = descs[i].as_ptr() as usize;
        }

        // Pack the three null-descriptor global tables at their exact relative RVAs
        // (`0x00` SRV[5], `0x30` UAV[5], `0x58` CBV).
        let mut null_globals = vec![0usize; 12];
        for k in 0..5 {
            null_globals[k] = null_srv_descs[k].as_ptr() as usize;
            null_globals[6 + k] = null_uav_descs[k].as_ptr() as usize;
        }
        null_globals[11] = null_cbv_desc.as_ptr() as usize;
        let fake_base = (null_globals.as_ptr() as usize).wrapping_sub(GFX_NULL_SRV_DESCS_RVA);
        assert_eq!(fake_base + GFX_NULL_SRV_DESCS_RVA, null_globals.as_ptr() as usize);

        unsafe {
            let srv_views = ring_ctx.sub(0x12740) as *mut *const u8;
            let uav_views = ring_ctx.sub(0xEDC0) as *mut *const u8;
            let cbv_views = ring_ctx.sub(0xD240) as *mut *const u8;
            for i in 0..5 {
                *srv_views.add(i) = views[i].as_ptr().cast();
            }
            for i in 0..3 {
                *uav_views.add(i) = views[8 + i].as_ptr().cast();
            }
            for i in 0..4 {
                *cbv_views.add(i) = views[14 + i].as_ptr().cast();
            }
        }

        // Helper: `slot` in 0..11, `kind` in 0..3 (or `neg` sets bit 15 -> kind 4), `dst_slot` in 0..1024.
        let enc = |slot: u32, kind: u32, neg: bool, dst_slot: u32| -> u32 {
            slot | (kind << 12) | (u32::from(neg) << 15) | ((dst_slot * 32) << 11)
        };
        let entries = [
            // 7 SRVs (exercises i+1, i+2, i+3 prefetch + null kind 2 & kind 4)
            enc(0, 0, false, 0),
            enc(1, 0, false, 1),
            enc(2, 0, false, 2),
            enc(3, 0, false, 3),
            enc(4, 0, false, 4),
            enc(5, 2, false, 5), // null -> kind 2
            enc(6, 1, true, 6),  // null -> kind 4
            // 4 UAVs
            enc(0, 0, false, 7),
            enc(1, 0, false, 8),
            enc(2, 0, false, 9),
            enc(3, 3, false, 10), // null -> kind 3
            // 5 CBVs
            enc(0, 0, false, 11),
            enc(1, 0, false, 12),
            enc(2, 0, false, 13),
            enc(3, 0, false, 14),
            enc(4, 0, false, 15), // null -> null_cbv_desc
        ];
        let mut layout = vec![0u8; 0x18 + entries.len() * 4];
        layout[0x0B] = 7;
        layout[0x0D] = 4;
        layout[0x0F] = 5;
        for (i, &e) in entries.iter().enumerate() {
            layout[0x18 + i * 4..0x18 + (i + 1) * 4].copy_from_slice(&e.to_le_bytes());
        }

        let mut dst = vec![0u8; 16 * 32];
        unsafe { fill_gfx_table_native(fake_base, ring_ctx, layout.as_ptr(), dst.as_mut_ptr()) };

        let expected: [&[u8; 32]; 16] = [
            &descs[0], &descs[1], &descs[2], &descs[3], &descs[4], &null_srv_descs[2], &null_srv_descs[4],
            &descs[8], &descs[9], &descs[10], &null_uav_descs[3],
            &descs[14], &descs[15], &descs[16], &descs[17], &null_cbv_desc,
        ];
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(&dst[i * 32..(i + 1) * 32], exp.as_slice(), "slot {i} mismatch");
        }
    }

    #[test]
    fn fill_gfx_table_native_handles_short_and_empty_sections() {
        let mut ctx_buf = vec![0u8; 0x13000];
        let ring_ctx = unsafe { ctx_buf.as_mut_ptr().add(0x12780) };
        let desc = [0x42u8; 32];
        let null_desc = [0xeeu8; 32];
        let mut view = [0usize; 8];
        view[0x18 / 8] = desc.as_ptr() as usize;
        view[0x38 / 8] = desc.as_ptr() as usize;

        let null_globals = [null_desc.as_ptr() as usize; 12];
        let fake_base = (null_globals.as_ptr() as usize).wrapping_sub(GFX_NULL_SRV_DESCS_RVA);
        unsafe {
            let srv_views = ring_ctx.sub(0x12740) as *mut *const u8;
            let uav_views = ring_ctx.sub(0xEDC0) as *mut *const u8;
            let cbv_views = ring_ctx.sub(0xD240) as *mut *const u8;
            for i in 0..4 {
                *srv_views.add(i) = view.as_ptr().cast();
                *uav_views.add(i) = view.as_ptr().cast();
                *cbv_views.add(i) = view.as_ptr().cast();
            }
        }
        let enc = |slot: u32, dst_slot: u32| slot | ((dst_slot * 32) << 11);
        for (n_srv, n_uav, n_cbv) in [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3), (2, 1, 2)] {
            let total = n_srv + n_uav + n_cbv;
            let mut layout = vec![0u8; 0x18 + total * 4];
            layout[0x0B] = n_srv as u8;
            layout[0x0D] = n_uav as u8;
            layout[0x0F] = n_cbv as u8;
            for i in 0..total {
                let e = enc((i % 3) as u32, i as u32);
                layout[0x18 + i * 4..0x18 + (i + 1) * 4].copy_from_slice(&e.to_le_bytes());
            }
            let mut dst = vec![0u8; total * 32];
            unsafe { fill_gfx_table_native(fake_base, ring_ctx, layout.as_ptr(), dst.as_mut_ptr()) };
            for i in 0..total {
                assert_eq!(&dst[i * 32..(i + 1) * 32], &desc, "({n_srv},{n_uav},{n_cbv}) slot {i}");
            }
        }
    }

    #[test]
    fn fill_gfx_table_native_handles_multi_chunk_sections() {
        let mut ctx_buf = vec![0u8; 0x13000];
        let ring_ctx = unsafe { ctx_buf.as_mut_ptr().add(0x12780) };

        let make_desc = |tag: u8| -> [u8; 32] {
            let mut d = [0u8; 32];
            for (i, b) in d.iter_mut().enumerate() {
                *b = tag.wrapping_mul(13).wrapping_add(i as u8);
            }
            d
        };
        let descs: Vec<[u8; 32]> = (1..=60u8).map(make_desc).collect();
        let null_srv_descs: Vec<[u8; 32]> = (0xa0..0xa5u8).map(make_desc).collect();
        let null_uav_descs: Vec<[u8; 32]> = (0xb0..0xb5u8).map(make_desc).collect();
        let null_cbv_desc = make_desc(0xc0);

        let mut views = vec![[0usize; 8]; 60];
        for i in 0..60 {
            views[i][0x18 / 8] = descs[i].as_ptr() as usize;
            views[i][0x38 / 8] = descs[i].as_ptr() as usize;
        }
        let mut null_globals = vec![0usize; 12];
        for k in 0..5 {
            null_globals[k] = null_srv_descs[k].as_ptr() as usize;
            null_globals[6 + k] = null_uav_descs[k].as_ptr() as usize;
        }
        null_globals[11] = null_cbv_desc.as_ptr() as usize;
        let fake_base = (null_globals.as_ptr() as usize).wrapping_sub(GFX_NULL_SRV_DESCS_RVA);

        unsafe {
            let srv_views = ring_ctx.sub(0x12740) as *mut *const u8;
            let uav_views = ring_ctx.sub(0xEDC0) as *mut *const u8;
            let cbv_views = ring_ctx.sub(0xD240) as *mut *const u8;
            for i in 0..19 {
                if i % 5 != 4 {
                    *srv_views.add(i) = views[i].as_ptr().cast();
                }
            }
            for i in 0..18 {
                if i % 6 != 5 {
                    *uav_views.add(i) = views[20 + i].as_ptr().cast();
                }
            }
            for i in 0..17 {
                if i % 7 != 6 {
                    *cbv_views.add(i) = views[40 + i].as_ptr().cast();
                }
            }
        }

        let enc = |slot: u32, kind: u32, neg: bool, dst_slot: u32| -> u32 {
            slot | (kind << 12) | (u32::from(neg) << 15) | ((dst_slot * 32) << 11)
        };
        let mut entries = Vec::new();
        let mut expected: Vec<&[u8; 32]> = Vec::new();
        for i in 0..19u32 {
            let dst_slot = entries.len() as u32;
            let neg = i == 14;
            let kind = (i % 4) as u32;
            entries.push(enc(i, kind, neg, dst_slot));
            if i % 5 != 4 {
                expected.push(&descs[i as usize]);
            } else if neg {
                expected.push(&null_srv_descs[4]);
            } else {
                expected.push(&null_srv_descs[kind as usize]);
            }
        }
        for i in 0..18u32 {
            let dst_slot = entries.len() as u32;
            let kind = (i % 4) as u32;
            entries.push(enc(i, kind, false, dst_slot));
            if i % 6 != 5 {
                expected.push(&descs[20 + i as usize]);
            } else {
                expected.push(&null_uav_descs[kind as usize]);
            }
        }
        for i in 0..17u32 {
            let dst_slot = entries.len() as u32;
            entries.push(enc(i, 0, false, dst_slot));
            if i % 7 != 6 {
                expected.push(&descs[40 + i as usize]);
            } else {
                expected.push(&null_cbv_desc);
            }
        }

        let mut layout = vec![0u8; 0x18 + entries.len() * 4];
        layout[0x0B] = 19;
        layout[0x0D] = 18;
        layout[0x0F] = 17;
        for (i, &e) in entries.iter().enumerate() {
            layout[0x18 + i * 4..0x18 + (i + 1) * 4].copy_from_slice(&e.to_le_bytes());
        }
        let mut dst = vec![0u8; entries.len() * 32];
        unsafe { fill_gfx_table_native(fake_base, ring_ctx, layout.as_ptr(), dst.as_mut_ptr()) };
        for (i, exp) in expected.iter().enumerate() {
            assert_eq!(&dst[i * 32..(i + 1) * 32], exp.as_slice(), "multi-chunk slot {i}");
        }
    }

    #[test]
    fn bind_ia_vertex_streams_loop_direct_and_mapped_semantics() {
        let mut ctx = vec![0u8; 0x12800];
        let vbuf0 = [0x11u8; 64];
        let mut v40 = vec![0u8; 0x140];
        // Stream 0 active: offset 0x100, stride 24. Stream 4 inactive. Stream 5 active: offset 0x200, stride 32.
        v40[0..4].copy_from_slice(&0x100u32.to_le_bytes());
        v40[0xd0] = 24;
        v40[0x104] = 1;
        v40[5 * 4..5 * 4 + 4].copy_from_slice(&0x200u32.to_le_bytes());
        v40[0xd0 + 5] = 32;
        v40[0x104 + 5] = 1;

        // Direct (`decl_mapped = false`): streams 0, 5, 4 at elem_idx 0, 1, 2.
        let elems = [0u32 << 26, 5u32 << 26, 4u32 << 26];
        unsafe {
            // Pre-populate slot 2 so inactive stream 4 must clear it and set dirty_vb.
            let vb_slots = ctx.as_mut_ptr().add(0x12420) as *mut usize;
            let meta_slots = ctx.as_mut_ptr().add(0x12538) as *mut u64;
            vb_slots.add(2).write(0xdead_beef);
            meta_slots.add(2).write(0x1234);
            bind_ia_vertex_streams_loop(
                ctx.as_mut_ptr(),
                vbuf0.as_ptr(),
                v40.as_ptr(),
                elems.as_ptr(),
                0b111,
                0b111,
                false,
                0,
                0,
            );
            assert_eq!(vb_slots.add(0).read(), vbuf0.as_ptr() as usize);
            assert_eq!(meta_slots.add(0).read(), (0x100u64 << 32) | 24);
            assert_eq!(vb_slots.add(1).read(), vbuf0.as_ptr() as usize);
            assert_eq!(meta_slots.add(1).read(), (0x200u64 << 32) | 32);
            assert_eq!(vb_slots.add(2).read(), 0);
            assert_eq!(meta_slots.add(2).read(), 0);
            assert_eq!((ctx.as_ptr().add(0x12530) as *const u32).read(), 2);
            assert_ne!(ctx[0x12523] & 0x20, 0);

            // Re-running with identical state must not re-set dirty bit.
            ctx[0x12523] = 0;
            bind_ia_vertex_streams_loop(
                ctx.as_mut_ptr(),
                vbuf0.as_ptr(),
                v40.as_ptr(),
                elems.as_ptr(),
                0b111,
                0b111,
                false,
                0,
                0,
            );
            assert_eq!(ctx[0x12523] & 0x20, 0);
        }

        // Mapped (`decl_mapped = true`): stream 0 -> slot 0, stream 4 -> slot 1 (no gaps -> no dummy_vb read).
        let mut slot_table = [-1i32; 16];
        // Stream IDs 0 and 4 are both clear in `TRAP_MASK = 0x000f_fff0_08cc_c0ee` (bits 0 and 4 == 0).
        slot_table[0] = 0;
        slot_table[4] = 1;
        let fake_base = (slot_table.as_ptr() as usize).wrapping_sub(MAP_VERTEX_SLOT_TABLE_RVA);
        let mapped_elems = [0u32 << 26, 4u32 << 26];
        ctx.fill(0);
        unsafe {
            bind_ia_vertex_streams_loop(
                ctx.as_mut_ptr(),
                vbuf0.as_ptr(),
                v40.as_ptr(),
                mapped_elems.as_ptr(),
                0b11,
                0b11,
                true,
                0,
                fake_base,
            );
            let vb_slots = ctx.as_ptr().add(0x12420) as *const usize;
            let meta_slots = ctx.as_ptr().add(0x12538) as *const u64;
            assert_eq!(vb_slots.add(0).read(), vbuf0.as_ptr() as usize);
            assert_eq!(meta_slots.add(0).read(), (0x100u64 << 32) | 24);
            assert_eq!(vb_slots.add(1).read(), 0);
            assert_eq!((ctx.as_ptr().add(0x12530) as *const u32).read(), 2);
            assert_ne!(ctx[0x12523] & 0x20, 0);
        }
    }

    #[test]
    fn fill_gfx_table_native_pipelined_copies_srvs_uavs_cbvs_and_nulls() {
        // Fake ring_ctx buffer covering `[ring_ctx - 0x12780 .. ring_ctx]`.
        let mut backing = vec![0u8; 0x13000];
        let ring_ctx = unsafe { backing.as_mut_ptr().add(0x12800) };

        // Fake descriptors (distinct 32-byte patterns).
        let desc_srv0 = [0x11u8; 32];
        let desc_srv1 = [0x22u8; 32];
        let desc_null_srv = [0xA0u8; 32];
        let desc_uav0 = [0x33u8; 32];
        let desc_null_uav = [0xB0u8; 32];
        let desc_cbv0 = [0x44u8; 32];
        let desc_null_cbv = [0xC0u8; 32];

        // Fake view objects: SRV/UAV desc ptr at `+0x18`, CBV desc ptr at `+0x38`.
        let mut view_srv0 = [0u8; 0x40];
        let mut view_srv1 = [0u8; 0x40];
        let mut view_uav0 = [0u8; 0x40];
        let mut view_cbv0 = [0u8; 0x40];
        unsafe {
            (view_srv0.as_mut_ptr().add(0x18) as *mut *const u8).write(desc_srv0.as_ptr());
            (view_srv1.as_mut_ptr().add(0x18) as *mut *const u8).write(desc_srv1.as_ptr());
            (view_uav0.as_mut_ptr().add(0x18) as *mut *const u8).write(desc_uav0.as_ptr());
            (view_cbv0.as_mut_ptr().add(0x38) as *mut *const u8).write(desc_cbv0.as_ptr());
        }

        // Fake null descriptor tables laid out at exact RVAs relative to `fake_base`.
        // `GFX_NULL_SRV_DESCS_RVA` = `0x75e7540`, `GFX_NULL_UAV_DESCS_RVA` = `0x75e7570`, `GFX_NULL_CBV_DESC_RVA` = `0x75e7598`.
        let mut null_block = [0usize; 16];
        let base_off = GFX_NULL_SRV_DESCS_RVA;
        null_block[2] = desc_null_srv.as_ptr() as usize; // kind 2
        null_block[(GFX_NULL_UAV_DESCS_RVA - base_off) / 8 + 4] = desc_null_uav.as_ptr() as usize; // kind 4 (sign bit set)
        null_block[(GFX_NULL_CBV_DESC_RVA - base_off) / 8] = desc_null_cbv.as_ptr() as usize;
        let fake_base = (null_block.as_ptr() as usize).wrapping_sub(base_off);

        // Bind views into `ring_ctx` tables (flags stay 0).
        unsafe {
            let srv_views = ring_ctx.sub(0x12740) as *mut *const u8;
            *srv_views.add(3) = view_srv0.as_ptr();
            *srv_views.add(7) = view_srv1.as_ptr();
            // slot 5 stays null -> uses null_srvs[kind=2]
            let uav_views = ring_ctx.sub(0xEDC0) as *mut *const u8;
            *uav_views.add(2) = view_uav0.as_ptr();
            // slot 9 stays null -> uses null_uavs[kind=4]
            let cbv_views = ring_ctx.sub(0xD240) as *mut *const u8;
            *cbv_views.add(4) = view_cbv0.as_ptr();
            // slot 6 stays null -> uses null_cbv_desc
        }

        // Build layout: 3 SRVs, 2 UAVs, 2 CBVs.
        // Entry encoding: slot = e & 0x7FF, dst_slot = (e >> 16) & 0x3FF -> dst_off = ((e >> 11) & 0x7FE0) = dst_slot * 32.
        let mut layout = vec![0u8; 0x18 + 7 * 4];
        layout[0x0B] = 3;
        layout[0x0D] = 2;
        layout[0x0F] = 2;
        let entries: [u32; 7] = [
            (0u32 << 16) | 3,                   // SRV 0 -> dst[0]
            (1u32 << 16) | (2u32 << 12) | 5,    // SRV 1 (null, kind=2) -> dst[1]
            (2u32 << 16) | 7,                   // SRV 2 -> dst[2]
            (3u32 << 16) | 2,                   // UAV 0 -> dst[3]
            (4u32 << 16) | 0x8000 | 9,          // UAV 1 (null, sign bit -> kind=4) -> dst[4]
            (5u32 << 16) | 4,                   // CBV 0 -> dst[5]
            (6u32 << 16) | 6,                   // CBV 1 (null) -> dst[6]
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(entries.as_ptr(), layout.as_mut_ptr().add(0x18) as *mut u32, entries.len());
        }

        let mut dst = [0u8; 7 * 32];
        unsafe {
            fill_gfx_table_native(fake_base, ring_ctx, layout.as_ptr(), dst.as_mut_ptr());
        }
        assert_eq!(&dst[0..32], &desc_srv0);
        assert_eq!(&dst[32..64], &desc_null_srv);
        assert_eq!(&dst[64..96], &desc_srv1);
        assert_eq!(&dst[96..128], &desc_uav0);
        assert_eq!(&dst[128..160], &desc_null_uav);
        assert_eq!(&dst[160..192], &desc_cbv0);
        assert_eq!(&dst[192..224], &desc_null_cbv);
    }

    #[test]
    fn fill_gfx_table_native_opt_matches_baseline_across_sizes_and_null_kinds() {
        let mut backing = vec![0u8; 0x13000];
        let ring_ctx = unsafe { backing.as_mut_ptr().add(0x12800) };

        let make_desc = |seed: u8| -> [u8; 32] {
            std::array::from_fn(|i| seed.wrapping_mul(31).wrapping_add(i as u8))
        };
        let descs: Vec<[u8; 32]> = (1..=32u8).map(make_desc).collect();
        let null_srvs: Vec<[u8; 32]> = (0x80..0x85u8).map(make_desc).collect();
        let null_uavs: Vec<[u8; 32]> = (0x90..0x95u8).map(make_desc).collect();
        let null_cbv = make_desc(0xA5);

        let mut views = vec![[0usize; 8]; 32];
        for i in 0..32 {
            views[i][0x18 / 8] = descs[i].as_ptr() as usize;
            views[i][0x38 / 8] = descs[(i + 11) % 32].as_ptr() as usize;
        }

        let mut null_globals = [0usize; 16];
        let base_off = GFX_NULL_SRV_DESCS_RVA;
        for k in 0..5 {
            null_globals[k] = null_srvs[k].as_ptr() as usize;
            null_globals[(GFX_NULL_UAV_DESCS_RVA - base_off) / 8 + k] = null_uavs[k].as_ptr() as usize;
        }
        null_globals[(GFX_NULL_CBV_DESC_RVA - base_off) / 8] = null_cbv.as_ptr() as usize;
        let fake_base = (null_globals.as_ptr() as usize).wrapping_sub(base_off);

        unsafe {
            let srv_views = ring_ctx.sub(0x12740) as *mut *const u8;
            let uav_views = ring_ctx.sub(0xEDC0) as *mut *const u8;
            let cbv_views = ring_ctx.sub(0xD240) as *mut *const u8;
            // Interleave valid and null slots to exercise branchless cmov selection.
            for s in 0..24usize {
                if s % 3 != 1 {
                    *srv_views.add(s) = views[s].as_ptr().cast();
                    *uav_views.add(s) = views[(s + 5) % 32].as_ptr().cast();
                    *cbv_views.add(s) = views[(s + 9) % 32].as_ptr().cast();
                }
            }
        }

        let enc = |slot: u32, kind: u32, neg: bool, dst_slot: u32| -> u32 {
            slot | (kind << 12) | (u32::from(neg) << 15) | ((dst_slot * 32) << 11)
        };
        let counts = [0usize, 1, 2, 3, 4, 5, 6, 7, 12];
        for &ns in &counts {
            for &nu in &[0usize, 1, 2, 3, 4, 6, 7] {
                for &nc in &[0usize, 1, 2, 3, 4, 6, 8] {
                    let total = ns + nu + nc;
                    let mut layout = vec![0u8; 0x18 + total * 4];
                    layout[0x0B] = ns as u8;
                    layout[0x0D] = nu as u8;
                    layout[0x0F] = nc as u8;
                    for i in 0..total {
                        let kind = (i % 4) as u32;
                        let neg = i % 5 == 4;
                        let e = enc((i % 24) as u32, kind, neg, i as u32);
                        layout[0x18 + i * 4..0x18 + (i + 1) * 4].copy_from_slice(&e.to_le_bytes());
                    }
                    let mut dst_base = vec![0xCCu8; total * 32];
                    let mut dst_opt = vec![0xCCu8; total * 32];
                    unsafe {
                        fill_gfx_table_native_baseline(
                            fake_base,
                            ring_ctx,
                            layout.as_ptr(),
                            dst_base.as_mut_ptr(),
                        );
                        fill_gfx_table_native(
                            fake_base,
                            ring_ctx,
                            layout.as_ptr(),
                            dst_opt.as_mut_ptr(),
                        );
                    }
                    assert_eq!(
                        dst_opt, dst_base,
                        "mismatch for (n_srv={ns}, n_uav={nu}, n_cbv={nc})"
                    );
                }
            }
        }

        // Stage 0 counter increments cleanly across batch flush.
        let before = GFX_TABLE_OPT_CALLS.load(Relaxed);
        flush_gfx_table_opt_counters(1, 2, 3);
        assert!(GFX_TABLE_OPT_CALLS.load(Relaxed) >= before + 1);
        assert!(GFX_TABLE_OPT_SHORT.load(Relaxed) >= 2);
        assert!(GFX_TABLE_OPT_LONG.load(Relaxed) >= 3);
    }

    #[test]
    fn fill_gfx_table_native_opt_matches_baseline_dirty_and_varlen() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct DirtyCall {
            is_cbv: bool,
            slot: usize,
            old_view: usize,
            flag_val: usize,
        }
        #[derive(Default)]
        struct DirtyTestCtx {
            calls: Vec<DirtyCall>,
            updated_view: usize,
            mutate_srv: Option<(usize, u16, usize)>,
            mutate_cbv: Option<(usize, u16, usize)>,
            redirty_self: bool,
            redirty_val: u16,
            srv_flags_base: usize,
            srv_views_base: usize,
            cbv_flags_base: usize,
            cbv_views_base: usize,
        }
        struct HookGuard;
        impl Drop for HookGuard {
            fn drop(&mut self) {
                TEST_GFX_SRV_DIRTY_HOOK.with(|h| h.set(None));
                TEST_GFX_CBV_DIRTY_HOOK.with(|h| h.set(None));
            }
        }

        unsafe extern "win64" fn dispatch<const IS_CBV: bool>(
            ctx: *mut u8,
            slot: usize,
            old_view: *const u8,
            flag_val: usize,
        ) -> *const u8 {
            unsafe {
                let st = &mut **(ctx.cast::<*mut DirtyTestCtx>());
                st.calls.push(DirtyCall {
                    is_cbv: IS_CBV,
                    slot,
                    old_view: old_view.addr(),
                    flag_val,
                });
                let (flags_base, views_base, mutate_slot) = if IS_CBV {
                    (st.cbv_flags_base, st.cbv_views_base, st.mutate_cbv)
                } else {
                    (st.srv_flags_base, st.srv_views_base, st.mutate_srv)
                };
                if st.redirty_self {
                    *(flags_base as *mut u16).add(slot) = st.redirty_val;
                }
                if let Some((mslot, mflag, mview)) = mutate_slot {
                    *(flags_base as *mut u16).add(mslot) = mflag;
                    *(views_base as *mut *const u8).add(mslot) = mview as *const u8;
                }
                st.updated_view as *const u8
            }
        }

        let make_desc = |seed: u8| -> [u8; 32] {
            std::array::from_fn(|i| seed.wrapping_mul(37).wrapping_add(i as u8))
        };
        let descs: Vec<[u8; 32]> = (1..=40u8).map(make_desc).collect();
        let null_srvs: Vec<[u8; 32]> = (0x80..0x85u8).map(make_desc).collect();
        let null_uavs: Vec<[u8; 32]> = (0x90..0x95u8).map(make_desc).collect();
        let null_cbv = make_desc(0xA5);
        let mut views = vec![[0usize; 8]; 40];
        for i in 0..40 {
            views[i][0x18 / 8] = descs[i].as_ptr() as usize;
            views[i][0x38 / 8] = descs[(i + 7) % 40].as_ptr() as usize;
        }
        let mut null_globals = [0usize; 16];
        let base_off = GFX_NULL_SRV_DESCS_RVA;
        for k in 0..5 {
            null_globals[k] = null_srvs[k].as_ptr() as usize;
            null_globals[(GFX_NULL_UAV_DESCS_RVA - base_off) / 8 + k] = null_uavs[k].as_ptr() as usize;
        }
        null_globals[(GFX_NULL_CBV_DESC_RVA - base_off) / 8] = null_cbv.as_ptr() as usize;
        let fake_base = (null_globals.as_ptr() as usize).wrapping_sub(base_off);

        let enc = |slot: u32, kind: u32, neg: bool, dst_slot: u32| -> u32 {
            slot | (kind << 12) | (u32::from(neg) << 15) | ((dst_slot * 32) << 11)
        };

        let run_pair = |n_srv: usize,
                        n_uav: usize,
                        n_cbv: usize,
                        srv_entries: &[u32],
                        uav_entries: &[u32],
                        cbv_entries: &[u32],
                        dirty_srv: &[(usize, u16, usize)],
                        dirty_cbv: &[(usize, u16, usize)],
                        mutate_srv: Option<(usize, u16, usize)>,
                        mutate_cbv: Option<(usize, u16, usize)>,
                        redirty_self: bool,
                        label: &str| {
            let total = n_srv + n_uav + n_cbv;
            let mut layout = vec![0u8; 0x18 + total * 4];
            layout[0x0B] = n_srv as u8;
            layout[0x0D] = n_uav as u8;
            layout[0x0F] = n_cbv as u8;
            let mut off = 0x18;
            for &e in srv_entries.iter().chain(uav_entries).chain(cbv_entries) {
                layout[off..off + 4].copy_from_slice(&e.to_le_bytes());
                off += 4;
            }

            let run_one = |is_opt: bool| -> (Vec<u8>, Vec<DirtyCall>, Vec<u16>, Vec<u16>, Vec<usize>, Vec<usize>) {
                let mut aligned_backing = vec![0u64; 0x13000 / 8];
                let ring_ctx = unsafe { (aligned_backing.as_mut_ptr() as *mut u8).add(0x12800) };
                let ctx_ptr = unsafe { ring_ctx.sub(0x12780) };
                let sf = unsafe { ring_ctx.sub(0xC580) as *mut u16 };
                let sv = unsafe { ring_ctx.sub(0x12740) as *mut *const u8 };
                let uv = unsafe { ring_ctx.sub(0xEDC0) as *mut *const u8 };
                let cf = unsafe { ring_ctx.sub(0xB6C0) as *mut u16 };
                let cv = unsafe { ring_ctx.sub(0xD240) as *mut *const u8 };

                unsafe {
                    for s in 0..24usize {
                        if s % 4 != 2 {
                            *sv.add(s) = views[s].as_ptr().cast();
                            *uv.add(s) = views[(s + 5) % 40].as_ptr().cast();
                            *cv.add(s) = views[(s + 9) % 40].as_ptr().cast();
                        }
                    }
                    for &(slot, flag, init_view) in dirty_srv {
                        *sf.add(slot) = flag;
                        *sv.add(slot) = init_view as *const u8;
                    }
                    for &(slot, flag, init_view) in dirty_cbv {
                        *cf.add(slot) = flag;
                        *cv.add(slot) = init_view as *const u8;
                    }
                }

                let mut state = DirtyTestCtx {
                    calls: Vec::new(),
                    updated_view: views[39].as_ptr() as usize,
                    mutate_srv,
                    mutate_cbv,
                    redirty_self,
                    redirty_val: 9,
                    srv_flags_base: sf as usize,
                    srv_views_base: sv as usize,
                    cbv_flags_base: cf as usize,
                    cbv_views_base: cv as usize,
                };
                unsafe {
                    std::ptr::write(ctx_ptr.cast::<*mut DirtyTestCtx>(), &mut state);
                }
                let _guard = HookGuard;
                TEST_GFX_SRV_DIRTY_HOOK.with(|h| h.set(Some(dispatch::<false>)));
                TEST_GFX_CBV_DIRTY_HOOK.with(|h| h.set(Some(dispatch::<true>)));

                let mut dst = vec![0xCCu8; total.max(1) * 32];
                unsafe {
                    if is_opt {
                        fill_gfx_table_native(
                            fake_base,
                            ring_ctx,
                            layout.as_ptr(),
                            dst.as_mut_ptr(),
                        );
                    } else {
                        fill_gfx_table_native_baseline(
                            fake_base,
                            ring_ctx,
                            layout.as_ptr(),
                            dst.as_mut_ptr(),
                        );
                    }
                }
                let out_sf = unsafe { std::slice::from_raw_parts(sf, 24).to_vec() };
                let out_cf = unsafe { std::slice::from_raw_parts(cf, 24).to_vec() };
                let out_sv = unsafe {
                    std::slice::from_raw_parts(sv as *const usize, 24).to_vec()
                };
                let out_cv = unsafe {
                    std::slice::from_raw_parts(cv as *const usize, 24).to_vec()
                };
                (dst, state.calls, out_sf, out_cf, out_sv, out_cv)
            };

            let (dst_b, calls_b, sf_b, cf_b, sv_b, cv_b) = run_one(false);
            let (dst_o, calls_o, sf_o, cf_o, sv_o, cv_o) = run_one(true);
            assert_eq!(dst_o, dst_b, "{label}: dst mismatch");
            assert_eq!(calls_o, calls_b, "{label}: dirty call log mismatch");
            assert_eq!(sf_o, sf_b, "{label}: srv_flags mismatch");
            assert_eq!(cf_o, cf_b, "{label}: cbv_flags mismatch");
            assert_eq!(sv_o, sv_b, "{label}: srv_views mismatch");
            assert_eq!(cv_o, cv_b, "{label}: cbv_views mismatch");
        };

        // 1. Clean variable-length sweep `0..=64` across all 3 sections (covers
        //    short `1..=3`, single-wave `4..=7`, peeled prefetch `>= 8`, and unaligned tails).
        for n in 0..=64usize {
            let srvs: Vec<u32> = (0..n).map(|i| enc((i % 24) as u32, (i % 4) as u32, i % 5 == 4, i as u32)).collect();
            let uavs: Vec<u32> = (0..n).map(|i| enc((i % 24) as u32, (i % 4) as u32, i == 7 || i == 31, (n + i) as u32)).collect();
            let cbvs: Vec<u32> = (0..n).map(|i| enc((i % 24) as u32, 0, false, (2 * n + i) as u32)).collect();
            run_pair(
                n, n, n, &srvs, &uavs, &cbvs, &[], &[], None, None, false,
                &format!("clean n={n}"),
            );
        }

        const SENTINEL_ADDR: usize = 1;
        assert_eq!(GFX_DIRTY_SENTINEL.addr(), SENTINEL_ADDR);

        // 2. Dirty SRV/CBV sweep covering v0, v1, v2, v3, f4 (index 4), mid, tail,
        //    `addr() == 1` (`GFX_DIRTY_SENTINEL`), and null initial view across lengths 1..=17
        //    plus peeled-wave boundaries 24, 32, 64.
        for n in (1..=17usize).chain([24usize, 32, 64]) {
            for &pos in &[0usize, 1, 2, 3, 4, 5, 8, 9, n / 2, n.saturating_sub(2), n - 1] {
                if pos >= n {
                    continue;
                }
                let srvs: Vec<u32> = (0..n).map(|i| enc((i % 24) as u32, (i % 4) as u32, i % 6 == 5, i as u32)).collect();
                let cbvs: Vec<u32> = (0..n).map(|i| enc((i % 24) as u32, 0, false, (n + i) as u32)).collect();
                let init_views: &[usize] = if matches!(pos, 2 | 3 | 4) {
                    &[SENTINEL_ADDR, 0]
                } else if pos % 2 == 0 {
                    &[SENTINEL_ADDR]
                } else {
                    &[0]
                };
                for &init_view in init_views {
                    run_pair(
                        n, 0, n, &srvs, &[], &cbvs,
                        &[(pos % 24, 3, init_view)],
                        &[(pos % 24, 5, init_view)],
                        None, None, false,
                        &format!("dirty n={n} pos={pos} init={init_view}"),
                    );
                }
            }
        }

        // 3. Duplicate slots (earlier dirty slot reused later in table), callback
        //    side effects mutating a later slot's flag+view, self re-dirtying (proves
        //    `*flag_ptr = 0` executes before callback), and overlapping `dst_slot`.
        let dup_srvs: Vec<u32> = [0, 1, 2, 3, 4, 2, 4, 5, 6, 7]
            .into_iter()
            .enumerate()
            .map(|(dst, slot)| enc(slot, (dst % 4) as u32, false, dst as u32))
            .collect();
        let dup_cbvs: Vec<u32> = [0, 1, 2, 3, 4, 3, 5, 6, 7, 8]
            .into_iter()
            .enumerate()
            .map(|(dst, slot)| enc(slot, 0, false, (10 + dst) as u32))
            .collect();
        run_pair(
            dup_srvs.len(), 0, dup_cbvs.len(), &dup_srvs, &[], &dup_cbvs,
            &[(2, 7, SENTINEL_ADDR), (4, 11, 0)],
            &[(3, 13, SENTINEL_ADDR)],
            Some((5, 2, views[38].as_ptr() as usize)),
            None,
            true,
            "srv dup+mutate+redirty",
        );
        run_pair(
            dup_srvs.len(), 0, dup_cbvs.len(), &dup_srvs, &[], &dup_cbvs,
            &[(4, 11, SENTINEL_ADDR)],
            &[(4, 13, SENTINEL_ADDR)],
            None,
            Some((6, 4, views[37].as_ptr() as usize)),
            true,
            "cbv f4+mutate+redirty",
        );
        // Overlapping `dst_slot` writes must preserve exact ascending entry order.
        let overlap_srvs: Vec<u32> = (0..7u32).map(|i| enc(i, 0, false, i % 3)).collect();
        let overlap_cbvs: Vec<u32> = (0..5u32).map(|i| enc(i, 0, false, i % 2)).collect();
        run_pair(
            overlap_srvs.len(), 0, overlap_cbvs.len(), &overlap_srvs, &[], &overlap_cbvs,
            &[(3, 1, SENTINEL_ADDR), (6, 2, 0)],
            &[(2, 4, SENTINEL_ADDR)],
            None, None, false,
            "overlap dst_slot",
        );
    }

    #[cfg(windows)]
    #[test]
    fn bind_shader_material_params_aliased_reload_and_saw_zero() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        struct VirtualBase(usize);
        impl Drop for VirtualBase {
            fn drop(&mut self) {
                unsafe {
                    VirtualFree(self.0 as *mut _, 0, MEM_RELEASE);
                }
            }
        }

        struct AliasSwapState {
            calls: usize,
            mat: *mut u8,
            base: usize,
            new_m0: *const u8,
            new_buf_tbl: *mut u8,
            new_heap_base: u64,
            new_dev: *mut u8,
        }

        #[repr(C)]
        struct FakeDev {
            vtable: *const usize,
            _pad0: u64,
            _pad1: u64,
            use_slow: u8,
            _pad2: [u8; 7],
            state: *mut AliasSwapState,
        }
        assert_eq!(std::mem::offset_of!(FakeDev, use_slow), 0x18);

        static UNSTAMPED_CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST_UNSTAMPED_PTR: AtomicUsize = AtomicUsize::new(0);
        static LAST_UNSTAMPED_BYTES: AtomicUsize = AtomicUsize::new(0);
        static WATCHED_STAMP_ADDR: AtomicUsize = AtomicUsize::new(0);
        static STAMP_AT_CALLBACK: AtomicU64 = AtomicU64::new(u64::MAX);

        unsafe fn record_unstamped(ptr: usize, bytes: usize) {
            let addr = WATCHED_STAMP_ADDR.load(Relaxed);
            if addr != 0 {
                STAMP_AT_CALLBACK.store(unsafe { *(addr as *const u64) }, Relaxed);
            }
            LAST_UNSTAMPED_PTR.store(ptr, Relaxed);
            LAST_UNSTAMPED_BYTES.store(bytes, Relaxed);
            UNSTAMPED_CALLS.fetch_add(1, Relaxed);
        }

        unsafe extern "win64" fn fake_create_cbv(
            dev: *mut u8,
            _desc: *const CbvDesc,
            _desc_dst: *mut u8,
        ) {
            unsafe {
                let fdev = &*(dev as *const FakeDev);
                let st = &mut *fdev.state;
                st.calls += 1;
                *(st.mat as *mut *const u8) = st.new_m0;
                *(st.mat.add(0x30) as *mut *mut u8) = st.new_buf_tbl;
                *((st.base + HEAP_BASE_PTR_RVA) as *mut u64) = st.new_heap_base;
                *((st.base + DEVICE_PTR_RVA) as *mut *mut u8) = st.new_dev;
            }
        }

        let reset_cb_state = || {
            UNSTAMPED_CALLS.store(0, Relaxed);
            LAST_UNSTAMPED_PTR.store(0, Relaxed);
            LAST_UNSTAMPED_BYTES.store(0, Relaxed);
            WATCHED_STAMP_ADDR.store(0, Relaxed);
            STAMP_AT_CALLBACK.store(u64::MAX, Relaxed);
        };
        let stamp_idx = |entry: usize| entry * 2 + 1;
        let ptr_idx = |entry: usize| entry * 2;
        const FRAME_STAMP: u64 = 0x42;

        let img_size = FRAME_STAMP_RVA + 0x2000;
        let vbase = VirtualBase(unsafe {
            VirtualAlloc(std::ptr::null(), img_size, MEM_RESERVE, PAGE_READWRITE) as usize
        });
        assert_ne!(vbase.0, 0);
        let base = vbase.0;
        for rva in [
            HEAP_BASE_PTR_RVA,
            DEFAULT_CBV_REG_RVA,
            DEVICE_PTR_RVA,
            TEX_HANDLE_TABLE_RVA,
            FRAME_STAMP_RVA,
        ] {
            let page = (base + rva) & !0xfff;
            let committed = unsafe { VirtualAlloc(page as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
            assert!(!committed.is_null());
        }

        let mut vtable = [0usize; 0x90 / 8];
        vtable[0x88 / 8] = fake_create_cbv as *const () as usize;

        let mut ctx = vec![0u64; 0x10000 / 8];
        let mut desc_dst_1 = [0u64; 4];
        let mut desc_dst_2 = [0u64; 4];
        let reset_ctx = |ctx: &mut [u64], d1: &mut [u64; 4], d2: &mut [u64; 4]| {
            ctx.fill(0);
            d1.fill(0);
            d2.fill(0);
            unsafe {
                let p = ctx.as_mut_ptr() as *mut u8;
                (p.add(0x7440 + (1 << 6) + 0x38) as *mut *mut u8).write(d1.as_mut_ptr().cast());
                (p.add(0x7440 + (2 << 6) + 0x38) as *mut *mut u8).write(d2.as_mut_ptr().cast());
            }
        };

        let mut mat_buf = [0usize; 8];
        let mat = mat_buf.as_mut_ptr() as *mut u8;
        let mut m0_a = vec![0u64; 0xd10 / 8];
        let mut m0_b = vec![0u64; 0xd10 / 8];
        let mut m00_a = vec![0u64; 0x40 / 8];
        let mut m00_b = vec![0u64; 0x40 / 8];
        let mut buf_tbl_a = vec![0u64; 8];
        let mut buf_tbl_b = vec![0u64; 8];
        let size_map_a: [u16; 4] = [32, 0, 0, 0];
        let reg_map_a: [u16; 4] = [4, 0, 0, 0];
        let size_map_b: [u16; 4] = [0, 48, 0, 0];
        let reg_map_b: [u16; 4] = [0, 8, 0, 0];

        let mut dev_b = FakeDev {
            vtable: vtable.as_ptr(),
            _pad0: 0,
            _pad1: 0,
            use_slow: 0,
            _pad2: [0; 7],
            state: std::ptr::null_mut(),
        };
        let mut swap = AliasSwapState {
            calls: 0,
            mat,
            base,
            new_m0: m0_b.as_ptr().cast(),
            new_buf_tbl: buf_tbl_b.as_mut_ptr().cast(),
            new_heap_base: 0x2000,
            new_dev: (&raw mut dev_b).cast(),
        };
        let mut dev_a = FakeDev {
            vtable: vtable.as_ptr(),
            _pad0: 0,
            _pad1: 0,
            use_slow: 1,
            _pad2: [0; 7],
            state: &raw mut swap,
        };

        unsafe {
            *((base + FRAME_STAMP_RVA) as *mut u32) = FRAME_STAMP as u32;
            *((base + DEFAULT_CBV_REG_RVA) as *mut u16) = 4; // slot 1
            *((base + TEX_HANDLE_TABLE_RVA) as *mut *const u8) = std::ptr::null();
        }

        // 1. Default-CBV branch (`b0 == 0xff, bc[1] == 1, cbv_count == 0`) with `aliased == true`:
        //    proves `on_unstamped` fires before stamping, `saw_zero == true`, reload picks up
        //    `m0_b -> m00_b -> idx2 = 2` and `buf_tbl_b`, and `size_map`/`reg_map` stay untouched.
        m0_a[0] = m00_a.as_ptr() as u64;
        unsafe { m0_a.as_mut_ptr().cast::<u8>().add(0xcfd).write(4) }; // 4 words = 16 B
        m00_a[0] = 1;
        buf_tbl_a[ptr_idx(1)] = 0x1100;
        buf_tbl_a[stamp_idx(1)] = 0;
        m0_b[0] = m00_b.as_ptr() as u64;
        m00_b[0] = 2;
        m00_b[0x18 / 8] = 0xdead;
        m00_b[0x28 / 8] = 0xdead;
        buf_tbl_b[ptr_idx(2)] = 0x2200;
        buf_tbl_b[stamp_idx(2)] = 7;
        reset_ctx(&mut ctx, &mut desc_dst_1, &mut desc_dst_2);
        reset_cb_state();
        swap.calls = 0;
        unsafe {
            WATCHED_STAMP_ADDR.store(buf_tbl_a.as_ptr().add(stamp_idx(1)) as usize, Relaxed);
            *(mat as *mut *const u8) = m0_a.as_ptr().cast();
            *(mat.add(0x30) as *mut *mut u8) = buf_tbl_a.as_mut_ptr().cast();
            *((base + HEAP_BASE_PTR_RVA) as *mut u64) = 0x1000;
            *((base + DEVICE_PTR_RVA) as *mut *mut u8) = (&raw mut dev_a).cast();
        }
        let bc_default = [0xffu8, 1, 0, 0];
        let saw_zero = unsafe {
            bind_shader_material_params_inner(
                mat,
                ctx.as_mut_ptr().cast(),
                bc_default.as_ptr(),
                base,
                Some(record_unstamped),
            )
        };
        assert!(saw_zero);
        assert_eq!(swap.calls, 1);
        assert_eq!(UNSTAMPED_CALLS.load(Relaxed), 1);
        assert_eq!(LAST_UNSTAMPED_PTR.load(Relaxed), 0x1100);
        assert_eq!(LAST_UNSTAMPED_BYTES.load(Relaxed), 16);
        assert_eq!(STAMP_AT_CALLBACK.load(Relaxed), 0);
        assert_eq!(buf_tbl_a[stamp_idx(1)], 0);
        assert_eq!(buf_tbl_b[stamp_idx(2)], FRAME_STAMP);
        assert_eq!(unsafe { *(ctx.as_ptr().cast::<u8>().add(0x70c0 + 2) as *const u16) }, 0);

        // 2. Default-CBV reload propagates `m00_b`/`buf_tbl_b`/`heap_base`/`dev_b` into CBV loop.
        m00_b[0x18 / 8] = size_map_b.as_ptr() as u64;
        m00_b[0x28 / 8] = reg_map_b.as_ptr() as u64;
        buf_tbl_b[ptr_idx(1)] = 0x2400;
        buf_tbl_b[stamp_idx(1)] = FRAME_STAMP;
        buf_tbl_b[stamp_idx(2)] = 7;
        reset_ctx(&mut ctx, &mut desc_dst_1, &mut desc_dst_2);
        reset_cb_state();
        swap.calls = 0;
        unsafe {
            *(mat as *mut *const u8) = m0_a.as_ptr().cast();
            *(mat.add(0x30) as *mut *mut u8) = buf_tbl_a.as_mut_ptr().cast();
            *((base + HEAP_BASE_PTR_RVA) as *mut u64) = 0x1000;
            *((base + DEVICE_PTR_RVA) as *mut *mut u8) = (&raw mut dev_a).cast();
        }
        let bc_default_then_cbv = [0xffu8, 1, 0, 1, 1];
        let saw_zero = unsafe {
            bind_shader_material_params_inner(
                mat,
                ctx.as_mut_ptr().cast(),
                bc_default_then_cbv.as_ptr(),
                base,
                Some(record_unstamped),
            )
        };
        assert!(saw_zero);
        assert_eq!(swap.calls, 1);
        assert_eq!(UNSTAMPED_CALLS.load(Relaxed), 1);
        assert_eq!(buf_tbl_b[stamp_idx(2)], FRAME_STAMP);
        assert_eq!(desc_dst_2[0], 0x0010_0000_0000_2400u64);
        assert_eq!(desc_dst_2[1], 0x0002_403c_0000_0003u64);

        // 3. Dynamic-CBV loop (`cbv_count == 2`) with `aliased == true` on iter 0:
        //    proves reload stamps `param_idx = 0` (NOT `*m00_b == 3`) and propagates
        //    reloaded `buf_tbl_b`, `size_map_b`, `reg_map_b`, `heap_base`, and `dev_b` to iter 1.
        m00_a[0] = 3;
        m00_a[0x18 / 8] = size_map_a.as_ptr() as u64;
        m00_a[0x28 / 8] = reg_map_a.as_ptr() as u64;
        buf_tbl_a[ptr_idx(0)] = 0x1200;
        buf_tbl_a[stamp_idx(0)] = 0;
        m00_b[0] = 3;
        buf_tbl_b[ptr_idx(0)] = 0x2300;
        buf_tbl_b[stamp_idx(0)] = 9;
        buf_tbl_b[ptr_idx(1)] = 0x2400;
        buf_tbl_b[stamp_idx(1)] = FRAME_STAMP;
        buf_tbl_b[ptr_idx(3)] = 0x2500;
        buf_tbl_b[stamp_idx(3)] = 5;
        reset_ctx(&mut ctx, &mut desc_dst_1, &mut desc_dst_2);
        reset_cb_state();
        swap.calls = 0;
        unsafe {
            WATCHED_STAMP_ADDR.store(buf_tbl_a.as_ptr().add(stamp_idx(0)) as usize, Relaxed);
            *(mat as *mut *const u8) = m0_a.as_ptr().cast();
            *(mat.add(0x30) as *mut *mut u8) = buf_tbl_a.as_mut_ptr().cast();
            *((base + HEAP_BASE_PTR_RVA) as *mut u64) = 0x1000;
            *((base + DEVICE_PTR_RVA) as *mut *mut u8) = (&raw mut dev_a).cast();
        }
        let bc_cbv_loop = [0xffu8, 0, 0, 2, 0, 1];
        let saw_zero = unsafe {
            bind_shader_material_params_inner(
                mat,
                ctx.as_mut_ptr().cast(),
                bc_cbv_loop.as_ptr(),
                base,
                Some(record_unstamped),
            )
        };
        assert!(saw_zero);
        assert_eq!(swap.calls, 1);
        assert_eq!(UNSTAMPED_CALLS.load(Relaxed), 1);
        assert_eq!(LAST_UNSTAMPED_PTR.load(Relaxed), 0x1200);
        assert_eq!(LAST_UNSTAMPED_BYTES.load(Relaxed), 32);
        assert_eq!(STAMP_AT_CALLBACK.load(Relaxed), 0);
        assert_eq!(buf_tbl_a[stamp_idx(0)], 0);
        assert_eq!(buf_tbl_b[stamp_idx(0)], FRAME_STAMP);
        assert_eq!(buf_tbl_b[stamp_idx(3)], 5);
        assert_eq!(desc_dst_2[0], 0x0010_0000_0000_2400u64);
        assert_eq!(desc_dst_2[1], 0x0002_403c_0000_0003u64);

        // 4. Non-aliased already-stamped fast path returns `saw_zero == false`.
        reset_ctx(&mut ctx, &mut desc_dst_1, &mut desc_dst_2);
        reset_cb_state();
        swap.calls = 0;
        let bc_stamped = [0xffu8, 0, 0, 1, 1];
        let saw_zero = unsafe {
            bind_shader_material_params_inner(
                mat,
                ctx.as_mut_ptr().cast(),
                bc_stamped.as_ptr(),
                base,
                Some(record_unstamped),
            )
        };
        assert!(!saw_zero);
        assert_eq!(swap.calls, 0);
        assert_eq!(UNSTAMPED_CALLS.load(Relaxed), 0);
        assert_eq!(desc_dst_2[0], 0x0010_0000_0000_2400u64);
        assert_eq!(desc_dst_2[1], 0x0002_403c_0000_0003u64);
        reset_cb_state();
    }

    #[test]
    fn flush_relay_bit_matches_exact_entry_points() {
        assert_eq!(flush_relay_bit(BIND_GFX_TABLES_ALT_RVA), 1 << 0);
        assert_eq!(flush_relay_bit(BIND_GFX_TABLES_RVA), 1 << 1);
        assert_eq!(flush_relay_bit(BIND_CMP_TABLES_RVA), 1 << 2);
        assert_eq!(flush_relay_bit(CLEAR_BOUND_SLOTS_RVA), 0);
        assert_eq!(flush_relay_bit(INDIRECT_DRAW_DISPATCH_RVA), 0);
    }

    #[test]
    fn b12_root_srv_direct_sizes_match_learned_callback_and_separate_gfx_cmp() {
        use std::sync::atomic::AtomicU64;
        static CALLS: AtomicU64 = AtomicU64::new(0);
        static LAST_ADDR: AtomicU64 = AtomicU64::new(0);
        static LAST_SIZE: AtomicU64 = AtomicU64::new(0);
        fn record(compute: bool, addr: u64, size: u64) {
            assert!(!compute);
            CALLS.fetch_add(1, Relaxed);
            LAST_ADDR.store(addr, Relaxed);
            LAST_SIZE.store(size, Relaxed);
        }

        CALLS.store(0, Relaxed);
        LAST_ADDR.store(0, Relaxed);
        LAST_SIZE.store(0, Relaxed);

        let mut ctx = vec![0u8; 0x48000];
        let learned_ptr = record as RootSizeLearnedFn as usize;
        unsafe {
            bind_root_cbv0_inline(ctx.as_mut_ptr(), 0x0000_0040_0010_2000, 0x1800, 0, learned_ptr);
            assert_eq!(read_root_srv_va(ctx.as_ptr(), false, 0), 0x0000_0040_0010_2000);
            assert_eq!(read_root_srv_size(ctx.as_ptr(), false, 0), 0x1800);
            assert_eq!(ctx[0x24] & 0x10, 0x10);
            assert_eq!(CALLS.load(Relaxed), 1);
            assert_eq!(LAST_ADDR.load(Relaxed), read_root_srv_va(ctx.as_ptr(), false, 0));
            assert_eq!(LAST_SIZE.load(Relaxed), read_root_srv_size(ctx.as_ptr(), false, 0));

            // Null `vptr == 0` updates context fields and skips redundant `learned` callback.
            ctx[0x24] = 0;
            bind_root_cbv0_inline(ctx.as_mut_ptr(), 0, 0x400, 0, learned_ptr);
            assert_eq!(read_root_srv_va(ctx.as_ptr(), false, 0), 0);
            assert_eq!(read_root_srv_size(ctx.as_ptr(), false, 0), 0x400);
            assert_eq!(ctx[0x24] & 0x10, 0x10);
            assert_eq!(CALLS.load(Relaxed), 1);

            // Verify all 4 graphics (+0xDA40/+0xDA60) and compute (+0xDAC0/+0xDAE0) slots stay disjoint.
            for slot in 0..CTX_ROOT_SRV_SLOTS {
                let gva = 0x1000_0000 + slot as u64 * 0x100;
                let gsz = 0x200 + slot as u64 * 0x40;
                let cva = 0x2000_0000 + slot as u64 * 0x100;
                let csz = 0x800 + slot as u64 * 0x80;
                (ctx.as_mut_ptr().add(CTX_GFX_ROOT_SRV_VA_OFF + slot * 8) as *mut u64).write(gva);
                (ctx.as_mut_ptr().add(CTX_GFX_ROOT_SRV_SIZE_OFF + slot * 8) as *mut u64).write(gsz);
                (ctx.as_mut_ptr().add(CTX_CMP_ROOT_SRV_VA_OFF + slot * 8) as *mut u64).write(cva);
                (ctx.as_mut_ptr().add(CTX_CMP_ROOT_SRV_SIZE_OFF + slot * 8) as *mut u64).write(csz);
            }
            for slot in 0..CTX_ROOT_SRV_SLOTS {
                assert_eq!(read_root_srv_va(ctx.as_ptr(), false, slot), 0x1000_0000 + slot as u64 * 0x100);
                assert_eq!(read_root_srv_size(ctx.as_ptr(), false, slot), 0x200 + slot as u64 * 0x40);
                assert_eq!(read_root_srv_va(ctx.as_ptr(), true, slot), 0x2000_0000 + slot as u64 * 0x100);
                assert_eq!(read_root_srv_size(ctx.as_ptr(), true, slot), 0x800 + slot as u64 * 0x80);
            }
        }
    }
}
