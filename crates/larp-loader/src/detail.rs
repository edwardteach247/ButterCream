//! Tree 3D far-LOD distance lockstep (ported from `victory-xmem`, GPL-3.0-or-later):
//! keeps 3D tree far-LOD (`GetDrawableLodDistances` `+0x5579ce0`, `GetEntityLodDistances`
//! `+0x4e65350`, `CEntityBatch` grid overlap `+0xde1e1f`, and `0x0f0f` cold-start batch ctor
//! masks) synchronized with the octahedral impostor near-cull (`+0x68bd138` / `+0x7676738`)
//! whenever `treeQuality` is High (`1.5x`) or Ultra (`2.0x`), eliminating disappearing-tree
//! gaps between 3D geometry and distant impostors.
//!
//! On by default for verified build 1.0.2.1 (`b99f876b74d4a77f`); set `LARP_TREE_LOD_SYNC=0`
//! (or `off`) to disable. When `scale <= 1.0`, the impostor floor short-circuits cleanly.

use std::sync::atomic::{AtomicU32, Ordering};
#[cfg(windows)]
use std::sync::atomic::AtomicUsize;

const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// RAGE 9 tree distance globals & `.rdata` constants (build 1.0.2.1 RVAs).
const TREE_DIST_SCALE_GLOBAL: usize = 0x68bd138;
const TREE_RUNTIME_DIST_SCALE_GLOBAL: usize = 0x7676738;
const TREE_LOD_SCALE_TABLE_GLOBAL: usize = 0xa15e080;
const TREE_LOD_SCALE_0_GLOBAL: usize = 0xa15e100;
const TREE_SIZE_SCALE_GLOBAL: usize = 0x68bd190;
const RDATA_ONE_F32: usize = 0x5fc6ed8;
const RDATA_HALF_F32: usize = 0x5fc6edc;
const RDATA_NEG_ONE_F32: usize = 0x5fc6f48;
const RDATA_TWENTY_F32: usize = 0x6159ce0;
const RDATA_FIVE_F32: usize = 0x615a2c4;

/// Retail `1.0.2.1` `GetDrawableLodDistances` (`+0x5579ce0`, 319 B) & default
/// `vtable[+0x180]` LOD-scale callee (`+0x4e656e0`, 762 B).
const TREE_DRAWABLE_LOD_LEN: usize = 319;
const TREE_DRAWABLE_LOD_HASH: &str =
    "2fe3238c1cb2e4a4651548a3cffa116fdd6ca5a10d5be0b2a83e3f77ad0c387a";
const TREE_DEFAULT_LOD_SCALE_FN: Site = Site {
    at: 0x4e656e0,
    what: "default drawable LOD scale callee",
    bytes: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x38],
};
const DRAWABLE_VTABLE_LOD_SCALE_OFF: usize = 0x180;
const DRAWABLE_LOD_FLAGS_OFF: usize = 0x33c;
const TLS_INIT_BYTE_OFF: usize = 0x08;
const TLS_LOD_FLAGS_OFF: usize = 0x12d8;

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

/// `+0x5579ce0`: `GetDrawableLodDistances(this, out_lodDists, out_fadeWidths)` 7-byte prologue.
const TREE_DRAWABLE_LOD_ENTRY: Site = Site {
    at: 0x5579ce0,
    what: "tree 3D last-LOD distance sync",
    bytes: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
};

/// `+0x4e65350`: `GetEntityLodDistances(this, out_vec4)` 6-byte prologue.
const TREE_ENTITY_LOD_ENTRY: Site = Site {
    at: 0x4e65350,
    what: "tree 3D entity-LOD distance sync",
    bytes: &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53],
};

/// `+0xde1e1f`: `CEntityBatch` occupancy-grid LOD mask overwrite (`vmovss [rsp+rax*4+0x60], xmm0`).
const TREE_GRID_LOD_OVERWRITE: Site = Site {
    at: 0xde1e1f,
    what: "tree occupancy-grid last-LOD overlap",
    bytes: &[0xc5, 0xfa, 0x11, 0x44, 0x84, 0x60],
};

/// Cold-start `0x0f0f` masks for `type 0x06` and `type 0x1b` `CEntityBatch` ctors.
const TREE_BATCH_06_CTOR_MASK1: Site = Site {
    at: 0x4f43844,
    what: "tree batch type 0x06 ctor mask[0]",
    bytes: &[0xc6, 0x86, 0xd1, 0x02, 0x00, 0x00, 0x00],
};
const TREE_BATCH_06_CTOR_MASK2: Site = Site {
    at: 0x4f43870,
    what: "tree batch type 0x06 ctor mask[1]",
    bytes: &[0xc6, 0x86, 0xd2, 0x02, 0x00, 0x00, 0x00],
};
const TREE_BATCH_1B_CTOR_MASK1: Site = Site {
    at: 0x118edc2,
    what: "tree batch type 0x1b ctor mask[0]",
    bytes: &[0xc6, 0x86, 0xd1, 0x02, 0x00, 0x00, 0x00],
};
const TREE_BATCH_1B_CTOR_MASK2: Site = Site {
    at: 0x118edfc,
    what: "tree batch type 0x1b ctor mask[1]",
    bytes: &[0xc6, 0x86, 0xd2, 0x02, 0x00, 0x00, 0x00],
};

#[derive(Clone, Copy)]
struct TreeLodAddrs {
    scale: usize,
    runtime_scale: usize,
    lod_scale_table: usize,
    lod_scale0: usize,
    size_scale: usize,
    one: usize,
    twenty: usize,
    default_lod_scale_fn: usize,
}

#[cfg(windows)]
static DRAWABLE_LOD_BASE: AtomicUsize = AtomicUsize::new(0);

/// Exact x86 `vminss a, b` semantics: returns `b` when `!(a < b)` (preserving
/// hardware NaN and `(-0.0, +0.0)` tie behavior).
#[inline(always)]
fn vminss(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Exact x86 `vmaxss a, b` semantics: returns `b` when `!(a > b)` (preserving
/// hardware NaN and `(-0.0, +0.0)` tie behavior).
#[inline(always)]
fn vmaxss(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Pure inline fast path for retail `0x4e656e0` once the thread's static TLS
/// block has completed lazy init (`byte [tls_block + 0x08] != 0`).
///
/// Offsets verified verbatim from `game_scarlett_master.exe` `1.0.2.1`:
/// - `al = *(this + 0x33c)`, `flags = *(tls_block + 0x12d8)`, `hi = (flags & 0x26) != 0`
/// - `(al & 0x1a) == 2`: `table[hi ? 0x130 : 0xb0] * table[hi ? 0x108 : 0x88]`
/// - `else if (al & 0x04) != 0`: `table[hi ? 0x134 : 0xb4] * table[hi ? 0x10c : 0x8c]`
/// - `else`: `table[hi ? 0x100 : 0x80]`
///
/// # Safety
/// `table` must be readable through offset `+0x138`.
#[inline]
unsafe fn drawable_lod_scale_from_tls(al: u8, flags: u32, table: *const u8) -> f32 {
    let hi = (flags & 0x26) != 0;
    if (al & 0x1a) == 2 {
        let a_off = if hi { 0x130 } else { 0xb0 };
        let b_off = if hi { 0x108 } else { 0x88 };
        unsafe {
            (table.add(a_off) as *const f32).read_unaligned()
                * (table.add(b_off) as *const f32).read_unaligned()
        }
    } else if (al & 0x04) != 0 {
        let a_off = if hi { 0x134 } else { 0xb4 };
        let b_off = if hi { 0x10c } else { 0x8c };
        unsafe {
            (table.add(a_off) as *const f32).read_unaligned()
                * (table.add(b_off) as *const f32).read_unaligned()
        }
    } else {
        let off = if hi { 0x100 } else { 0x80 };
        unsafe { (table.add(off) as *const f32).read_unaligned() }
    }
}

#[cold]
unsafe fn call_lod_scale_fn(this: *const u8, fn_addr: usize) -> f32 {
    type LodScaleFn = unsafe extern "win64" fn(*const u8) -> f32;
    let f: LodScaleFn = unsafe { std::mem::transmute::<usize, LodScaleFn>(fn_addr) };
    unsafe { f(this) }
}

/// Checks whether `this` matches the tree-impostor guard (`type` `0x06`/`0x1b`,
/// non-null `arch = [this + 0x320]`, and `byte [arch + 0x24] != 0`).
///
/// # Safety
/// Non-null `this` must be readable through `+0x328`; non-null `arch` through `+0x25`.
#[inline]
unsafe fn is_impostor_tree(this: *const u8) -> Option<*const u8> {
    if this.is_null() {
        return None;
    }
    let ty = unsafe { *this.add(0x138) };
    if ty != 0x06 && ty != 0x1b {
        return None;
    }
    let arch = unsafe { (this.add(0x320) as *const *const u8).read_unaligned() };
    if arch.is_null() || unsafe { *arch.add(0x24) } == 0 {
        return None;
    }
    Some(arch)
}

/// Applies the octahedral-impostor far-LOD distance lockstep floor to `dist`.
///
/// # Safety
/// `this` must be readable through `+0x338`, `arch` through `+0x5c`, and all
/// `TreeLodAddrs` pointers must be valid readable addresses.
#[inline]
unsafe fn apply_impostor_floor(this: *const u8, arch: *const u8, dist: f32, addrs: TreeLodAddrs) -> f32 {
    let scale = f32::from_bits(unsafe { (*(addrs.scale as *const AtomicU32)).load(Ordering::Relaxed) });
    let mut scaled = dist * scale;
    let one = unsafe { (addrs.one as *const f32).read_unaligned() };
    if scale > one {
        let arch_dist = unsafe { (arch.add(0x58) as *const f32).read_unaligned() };
        let runtime_scale =
            f32::from_bits(unsafe { (*(addrs.runtime_scale as *const AtomicU32)).load(Ordering::Relaxed) });
        let ls0 = unsafe { (addrs.lod_scale0 as *const f32).read_unaligned() };
        let ls1 = unsafe { ((addrs.lod_scale0 + 0x80) as *const f32).read_unaligned() };
        let size_mul = unsafe { (this.add(0x328) as *const f32).read_unaligned() }
            * unsafe { (addrs.size_scale as *const f32).read_unaligned() };
        let lod_scale_max = vmaxss(ls0, ls1);
        let size_clamped = vmaxss(size_mul, one);
        let twenty = unsafe { (addrs.twenty as *const f32).read_unaligned() };
        let floor = ((arch_dist * runtime_scale) * lod_scale_max) * size_clamped
            + unsafe { (this.add(0x334) as *const f32).read_unaligned() }
            + twenty;
        scaled = vmaxss(scaled, floor);
    }
    scaled
}

/// Fused native-Rust implementation of retail `GetDrawableLodDistances` (`+0x5579ce0`,
/// 319 B) + inline fast path of `0x4e656e0` + tree-impostor far-LOD lockstep floor.
///
/// Eliminates both the double-hook trampoline round-trip and the indirect call to
/// `0x4e656e0` on initialized threads while preserving exact `vminss`/`vmaxss` NaN
/// semantics and pre-floor fade-width outputs.
///
/// # Safety
/// `this`, `out_lods`, `out_fades`, `addrs`, and (when non-zero) `tls_block` must
/// satisfy the retail `1.0.2.1` object layouts.
unsafe fn get_drawable_lod_distances_impl(
    this: *const u8,
    out_lods: *mut [f32; 4],
    out_fades: *mut [f32; 4],
    addrs: TreeLodAddrs,
    tls_block: usize,
) -> u32 {
    let draw_info = unsafe { (this.add(0x08) as *const *const u8).read_unaligned() };
    let mut lods = [0.0f32; 4];
    let mut count = 0u32;
    if unsafe { (draw_info.add(0x50) as *const u64).read_unaligned() } != 0 {
        lods[0] = unsafe { (draw_info.add(0x70) as *const f32).read_unaligned() };
        if unsafe { (draw_info.add(0x58) as *const u64).read_unaligned() } != 0 {
            lods[1] = unsafe { (draw_info.add(0x74) as *const f32).read_unaligned() };
            if unsafe { (draw_info.add(0x60) as *const u64).read_unaligned() } != 0 {
                lods[2] = unsafe { (draw_info.add(0x78) as *const f32).read_unaligned() };
                if unsafe { (draw_info.add(0x68) as *const u64).read_unaligned() } != 0 {
                    lods[3] = unsafe { (draw_info.add(0x7c) as *const f32).read_unaligned() };
                    count = 3;
                } else {
                    count = 2;
                }
            } else {
                count = 1;
            }
        }
    }

    let vtable = unsafe { (this as *const *const u8).read_unaligned() };
    let vfn = unsafe { (vtable.add(DRAWABLE_VTABLE_LOD_SCALE_OFF) as *const usize).read_unaligned() };
    let lod_scale = if vfn == addrs.default_lod_scale_fn {
        if tls_block != 0
            && unsafe { *(tls_block.wrapping_add(TLS_INIT_BYTE_OFF) as *const u8) } != 0
        {
            let al = unsafe { *this.add(DRAWABLE_LOD_FLAGS_OFF) };
            let flags = unsafe { (tls_block.wrapping_add(TLS_LOD_FLAGS_OFF) as *const u32).read_unaligned() };
            unsafe { drawable_lod_scale_from_tls(al, flags, addrs.lod_scale_table as *const u8) }
        } else {
            unsafe { call_lod_scale_fn(this, addrs.default_lod_scale_fn) }
        }
    } else {
        // Mirror retail store order before calling an unknown virtual override.
        unsafe { out_lods.write_unaligned(lods) };
        unsafe { call_lod_scale_fn(this, vfn) }
    };

    // Match retail `vbroadcastss xmm0, xmm0; vmulps xmm0, xmm0, [rdi]` operand order.
    lods[0] = lod_scale * lods[0];
    lods[1] = lod_scale * lods[1];
    lods[2] = lod_scale * lods[2];
    lods[3] = lod_scale * lods[3];

    let cap0 = if count == 1 { 20.0f32 } else { 5.0f32 };
    let cap1 = if count == 2 { 20.0f32 } else { 5.0f32 };
    let cap2 = if count == 3 { 20.0f32 } else { 5.0f32 };
    let fades = [
        vminss(cap0, 0.5f32 * lods[0]),
        vminss(cap1, (lods[1] - lods[0]) * 0.5f32),
        vminss(cap2, (lods[2] - lods[1]) * 0.5f32),
        -1.0f32,
    ];
    unsafe { out_fades.write_unaligned(fades) };

    // Apply the tree-impostor far-LOD lockstep floor after fades are computed,
    // matching the original post-return thunk semantics bit-for-bit.
    if let Some(arch) = unsafe { is_impostor_tree(this) } {
        let idx = count as usize;
        if lods[idx] > 0.0f32 {
            lods[idx] = unsafe { apply_impostor_floor(this, arch, lods[idx], addrs) };
        }
    }
    unsafe { out_lods.write_unaligned(lods) };
    count
}

#[cfg(windows)]
unsafe extern "win64" fn recomp_get_drawable_lod_distances(
    this: *const u8,
    out_lods: *mut [f32; 4],
    out_fades: *mut [f32; 4],
) -> u32 {
    let base = DRAWABLE_LOD_BASE.load(Ordering::Acquire);
    let addrs = TreeLodAddrs {
        scale: base + TREE_DIST_SCALE_GLOBAL,
        runtime_scale: base + TREE_RUNTIME_DIST_SCALE_GLOBAL,
        lod_scale_table: base + TREE_LOD_SCALE_TABLE_GLOBAL,
        lod_scale0: base + TREE_LOD_SCALE_0_GLOBAL,
        size_scale: base + TREE_SIZE_SCALE_GLOBAL,
        one: base + RDATA_ONE_F32,
        twenty: base + RDATA_TWENTY_F32,
        default_lod_scale_fn: base + TREE_DEFAULT_LOD_SCALE_FN.at,
    };
    let tls_block = unsafe { crate::tls::current_title_tls_block() };
    unsafe { get_drawable_lod_distances_impl(this, out_lods, out_fades, addrs, tls_block) }
}

fn patch_rel32(code: &mut [u8], disp_pos: usize, target: usize) {
    let disp = i32::try_from((target as isize) - ((disp_pos + 4) as isize))
        .expect("branch target fits in rel32");
    code[disp_pos..disp_pos + 4].copy_from_slice(&disp.to_le_bytes());
}

fn emit_tree_guard_and_orig(prologue: &[u8], resume_addr: usize) -> (Vec<u8>, usize) {
    let mut c = Vec::with_capacity(200);
    // test rcx, rcx ; jz .orig
    c.extend([0x48, 0x85, 0xc9]);
    let jz_null = c.len();
    c.extend([0x74, 0x00]);
    // movzx eax, byte ptr [rcx + 0x138]
    c.extend([0x0f, 0xb6, 0x81, 0x38, 0x01, 0x00, 0x00]);
    // cmp al, 0x06 ; je .check_arch
    c.extend([0x3c, 0x06]);
    let je_type = c.len();
    c.extend([0x74, 0x00]);
    // cmp al, 0x1b ; jne .orig
    c.extend([0x3c, 0x1b]);
    let jne_type = c.len();
    c.extend([0x75, 0x00]);
    let check_arch = c.len();
    c[je_type + 1] = (check_arch - (je_type + 2)) as u8;
    // mov rax, qword ptr [rcx + 0x320] ; test rax, rax ; jz .orig
    c.extend([0x48, 0x8b, 0x81, 0x20, 0x03, 0x00, 0x00]);
    c.extend([0x48, 0x85, 0xc0]);
    let jz_arch = c.len();
    c.extend([0x74, 0x00]);
    // cmp byte ptr [rax + 0x24], 0 ; jne .tree_path
    c.extend([0x80, 0x78, 0x24, 0x00]);
    let jne_tree = c.len();
    c.extend([0x75, 0x00]);
    // .orig: displaced prologue + jmp qword ptr [rip + 0] ; dq resume_addr
    let orig = c.len();
    for j in [jz_null, jne_type, jz_arch] {
        let disp = i8::try_from((orig as isize) - ((j + 2) as isize))
            .expect("tree guard branch fits in rel8");
        c[j + 1] = disp as u8;
    }
    c.extend(prologue);
    c.extend([0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    c.extend((resume_addr as u64).to_le_bytes());
    let tree_path = c.len();
    let tree_disp = i8::try_from((tree_path as isize) - ((jne_tree + 2) as isize))
        .expect("tree path branch fits in rel8");
    c[jne_tree + 1] = tree_disp as u8;
    (c, orig)
}

fn emit_impostor_floor(c: &mut Vec<u8>, a: TreeLodAddrs) {
    // movabs r9, one ; vucomiss xmm1, dword ptr [r9] ; jbe rel32 .store
    c.extend([0x49, 0xb9]);
    c.extend((a.one as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x78, 0x2e, 0x09]);
    c.extend([0x0f, 0x86]);
    let jbe_store = c.len();
    c.extend([0, 0, 0, 0]);
    // mov r9, qword ptr [rcx + 0x320] ; vmovss xmm2, dword ptr [r9 + 0x58]
    c.extend([0x4c, 0x8b, 0x89, 0x20, 0x03, 0x00, 0x00]);
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x51, 0x58]);
    // movabs r9, runtime_scale ; vmulss xmm2, xmm2, dword ptr [r9]
    c.extend([0x49, 0xb9]);
    c.extend((a.runtime_scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x6a, 0x59, 0x11]);
    // movabs r9, lod_scale0 ; vmovss xmm3, [r9] ; vmaxss xmm3, xmm3, [r9+0x80] ; vmulss xmm2, xmm2, xmm3
    c.extend([0x49, 0xb9]);
    c.extend((a.lod_scale0 as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x19]);
    c.extend([0xc4, 0xc1, 0x62, 0x5f, 0x99, 0x80, 0x00, 0x00, 0x00]);
    c.extend([0xc5, 0xea, 0x59, 0xd3]);
    // vmovss xmm3, [rcx+0x328] ; movabs r9, size_scale ; vmulss xmm3, xmm3, [r9]
    c.extend([0xc5, 0xfa, 0x10, 0x99, 0x28, 0x03, 0x00, 0x00]);
    c.extend([0x49, 0xb9]);
    c.extend((a.size_scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x62, 0x59, 0x19]);
    // movabs r9, one ; vmaxss xmm3, xmm3, [r9] ; vmulss xmm2, xmm2, xmm3
    c.extend([0x49, 0xb9]);
    c.extend((a.one as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x62, 0x5f, 0x19]);
    c.extend([0xc5, 0xea, 0x59, 0xd3]);
    // vaddss xmm2, xmm2, [rcx+0x334] ; movabs r9, twenty ; vaddss xmm2, xmm2, [r9] ; vmaxss xmm0, xmm0, xmm2
    c.extend([0xc5, 0xea, 0x58, 0x91, 0x34, 0x03, 0x00, 0x00]);
    c.extend([0x49, 0xb9]);
    c.extend((a.twenty as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x6a, 0x58, 0x11]);
    c.extend([0xc5, 0xfa, 0x5f, 0xc2]);
    let store = c.len();
    patch_rel32(c, jbe_store, store);
}

fn tree_entity_lod_thunk(addrs: TreeLodAddrs, resume_addr: usize) -> Vec<u8> {
    let (mut c, orig) = emit_tree_guard_and_orig(TREE_ENTITY_LOD_ENTRY.bytes, resume_addr);
    c.extend([0x48, 0x83, 0xec, 0x38]);
    c.extend([0x48, 0x89, 0x4c, 0x24, 0x20]);
    let call_disp = ((orig as isize) - ((c.len() + 5) as isize)) as i32;
    c.push(0xe8);
    c.extend(call_disp.to_le_bytes());
    c.extend([0x48, 0x8b, 0x4c, 0x24, 0x20]);
    c.extend([0xc5, 0xfa, 0x10, 0x00]);
    c.extend([0xc5, 0xe8, 0x57, 0xd2]);
    c.extend([0xc5, 0xf8, 0x2e, 0xc2]);
    c.extend([0x0f, 0x86]);
    let jbe_zero = c.len();
    c.extend([0, 0, 0, 0]);
    c.extend([0x49, 0xb8]);
    c.extend((addrs.scale as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x10, 0x08]);
    c.extend([0xc5, 0xfa, 0x59, 0xc1]);
    emit_impostor_floor(&mut c, addrs);
    c.extend([0xc5, 0xfa, 0x11, 0x00]);
    c.extend([0x49, 0xb9]);
    c.extend((addrs.twenty as u64).to_le_bytes());
    c.extend([0xc4, 0xc1, 0x7a, 0x58, 0x01]);
    c.extend([0xc5, 0xfa, 0x11, 0x40, 0x04]);
    let done = c.len();
    patch_rel32(&mut c, jbe_zero, done);
    c.extend([0xc5, 0xf8, 0x10, 0x00]);
    c.extend([0x48, 0x83, 0xc4, 0x38, 0xc3]);
    c
}

fn tree_grid_lod_thunk(resume_addr: usize) -> Vec<u8> {
    let mut c = Vec::with_capacity(38);
    c.extend([0xc5, 0xfa, 0x58, 0x05]);
    c.extend(26i32.to_le_bytes());
    c.extend([0xc5, 0xfa, 0x5f, 0x44, 0x84, 0x60]);
    c.extend(TREE_GRID_LOD_OVERWRITE.bytes);
    c.extend([0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    c.extend((resume_addr as u64).to_le_bytes());
    c.extend(20.0f32.to_le_bytes());
    c
}

fn site_matches(base: usize, size: usize, site: &Site) -> bool {
    if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: bounds checked against mapped image size.
    unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) == site.bytes }
}

#[cfg(windows)]
unsafe fn install_entry_thunk(base: usize, site: &Site, thunk: &[u8]) -> Result<(), String> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let entry = base + site.at;
    let page = crate::tls::near(entry, 0).map_err(|e| format!("no executable page near {}: {e}", site.what))?;
    let disp = i32::try_from(page as isize - (entry as isize + 5))
        .map_err(|_| format!("thunk page out of rel32 reach for {}", site.what))?;
    // SAFETY: fresh 4096-byte writable allocation from `tls::near`.
    unsafe {
        std::ptr::copy_nonoverlapping(thunk.as_ptr(), page, thunk.len());
        let mut old = 0;
        if VirtualProtect(page as *const _, 4096, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(format!("VirtualProtect failed for {}", site.what));
        }
        FlushInstructionCache(GetCurrentProcess(), page as *const _, thunk.len());
    }
    let mut jump = vec![0xe9];
    jump.extend(disp.to_le_bytes());
    jump.resize(site.bytes.len(), 0x90);
    // SAFETY: caller guarantees mapped image before title execution; `patch` checks expected bytes.
    unsafe { crate::patch(entry, site.bytes, &jump) }.map_err(|e| format!("{}: {e}", site.what))
}

/// Installs the 7-site tree 3D far-LOD lockstep thunks & `0x0f0f` cold-start batch masks
/// on verified build 1.0.2.1 unless `LARP_TREE_LOD_SYNC=0|off|false`.
///
/// # Safety
/// `base..base+size` must be the mapped title image and no title thread may be running yet.
#[cfg(windows)]
pub unsafe fn install_tree_lod_sync(blake3_hex: &str, base: usize, size: usize) {
    if matches!(
        std::env::var("LARP_TREE_LOD_SYNC").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    ) {
        tracing::info!("tree LOD sync: disabled via LARP_TREE_LOD_SYNC=0");
        return;
    }
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::debug!("tree LOD sync: not build 1.0.2.1; skipped");
        return;
    }
    let ctor_sites = [
        &TREE_BATCH_06_CTOR_MASK1,
        &TREE_BATCH_06_CTOR_MASK2,
        &TREE_BATCH_1B_CTOR_MASK1,
        &TREE_BATCH_1B_CTOR_MASK2,
    ];
    for site in [
        &TREE_DRAWABLE_LOD_ENTRY,
        &TREE_DEFAULT_LOD_SCALE_FN,
        &TREE_ENTITY_LOD_ENTRY,
        &TREE_GRID_LOD_OVERWRITE,
    ]
    .into_iter()
    .chain(ctor_sites)
    {
        if !site_matches(base, size, site) {
            tracing::warn!(site = site.what, rva = format_args!("{:#x}", site.at), "tree LOD sync: bytes differ; skipped");
            return;
        }
    }
    if TREE_DRAWABLE_LOD_ENTRY
        .at
        .checked_add(TREE_DRAWABLE_LOD_LEN)
        .is_none_or(|end| end > size)
    {
        tracing::warn!("tree LOD sync: GetDrawableLodDistances extends past image; skipped");
        return;
    }
    // SAFETY: checked inside mapped image.
    let drawable_body = unsafe {
        std::slice::from_raw_parts(
            (base + TREE_DRAWABLE_LOD_ENTRY.at) as *const u8,
            TREE_DRAWABLE_LOD_LEN,
        )
    };
    if blake3::hash(drawable_body).to_hex().as_str() != TREE_DRAWABLE_LOD_HASH {
        tracing::warn!("tree LOD sync: GetDrawableLodDistances 319B body hash differs; skipped");
        return;
    }
    for (rva, expected) in [
        (TREE_SIZE_SCALE_GLOBAL, 1.0f32),
        (RDATA_ONE_F32, 1.0f32),
        (RDATA_HALF_F32, 0.5f32),
        (RDATA_NEG_ONE_F32, -1.0f32),
        (RDATA_TWENTY_F32, 20.0f32),
        (RDATA_FIVE_F32, 5.0f32),
    ] {
        if rva.checked_add(4).is_none_or(|end| end > size) {
            tracing::warn!("tree LOD sync: constant outside image; skipped");
            return;
        }
        // SAFETY: checked inside mapped image.
        let bits = unsafe { ((base + rva) as *const u32).read_unaligned() };
        if bits != expected.to_bits() {
            tracing::warn!(rva = format_args!("{rva:#x}"), "tree LOD sync: .rdata constant differs; skipped");
            return;
        }
    }
    if TREE_LOD_SCALE_TABLE_GLOBAL.checked_add(0x138).is_none_or(|end| end > size)
        || TREE_LOD_SCALE_0_GLOBAL.checked_add(0x84).is_none_or(|end| end > size)
    {
        return;
    }
    let addrs = TreeLodAddrs {
        scale: base + TREE_DIST_SCALE_GLOBAL,
        runtime_scale: base + TREE_RUNTIME_DIST_SCALE_GLOBAL,
        lod_scale_table: base + TREE_LOD_SCALE_TABLE_GLOBAL,
        lod_scale0: base + TREE_LOD_SCALE_0_GLOBAL,
        size_scale: base + TREE_SIZE_SCALE_GLOBAL,
        one: base + RDATA_ONE_F32,
        twenty: base + RDATA_TWENTY_F32,
        default_lod_scale_fn: base + TREE_DEFAULT_LOD_SCALE_FN.at,
    };
    DRAWABLE_LOD_BASE.store(base, Ordering::Release);
    if let Err(e) = unsafe {
        crate::replace(
            base + TREE_DRAWABLE_LOD_ENTRY.at,
            TREE_DRAWABLE_LOD_ENTRY.bytes,
            recomp_get_drawable_lod_distances as *const () as usize,
        )
    } {
        DRAWABLE_LOD_BASE.store(0, Ordering::Release);
        tracing::warn!("tree LOD sync: {}: {e}", TREE_DRAWABLE_LOD_ENTRY.what);
        return;
    }
    let entity_thunk = tree_entity_lod_thunk(
        addrs,
        base + TREE_ENTITY_LOD_ENTRY.at + TREE_ENTITY_LOD_ENTRY.bytes.len(),
    );
    let grid_thunk = tree_grid_lod_thunk(
        base + TREE_GRID_LOD_OVERWRITE.at + TREE_GRID_LOD_OVERWRITE.bytes.len(),
    );
    for (site, thunk) in [
        (&TREE_ENTITY_LOD_ENTRY, entity_thunk.as_slice()),
        (&TREE_GRID_LOD_OVERWRITE, grid_thunk.as_slice()),
    ] {
        if let Err(e) = unsafe { install_entry_thunk(base, site, thunk) } {
            tracing::warn!("tree LOD sync: {e}");
            return;
        }
    }
    for site in ctor_sites {
        let mut init_all = site.bytes.to_vec();
        *init_all.last_mut().expect("ctor mask imm8") = 0x0f;
        if let Err(e) = unsafe { crate::patch(base + site.at, site.bytes, &init_all) } {
            tracing::warn!("tree LOD sync: {}: {e}", site.what);
            return;
        }
    }
    tracing::info!(
        "tree LOD sync: fused GetDrawableLodDistances + entity/grid far-LOD lockstep + 0x0f0f batch masks installed (LARP_TREE_LOD_SYNC=0 disables)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_lod_sync_thunks_encode_expected_targets() {
        let addrs = TreeLodAddrs {
            scale: 0x1_468b_d138usize,
            runtime_scale: 0x1_4767_6738usize,
            lod_scale_table: 0x1_4a15_e080usize,
            lod_scale0: 0x1_4a15_e100usize,
            size_scale: 0x1_468b_d190usize,
            one: 0x1_45fc_6ed8usize,
            twenty: 0x1_4615_9ce0usize,
            default_lod_scale_fn: 0x1_44e6_56e0usize,
        };
        let e_thunk = tree_entity_lod_thunk(addrs, 0x1_44e6_5356);
        assert_eq!(e_thunk.len(), 293);
        assert_eq!(&e_thunk[0x26..0x2c], TREE_ENTITY_LOD_ENTRY.bytes);
        let g_thunk = tree_grid_lod_thunk(0x1_40de_1e25);
        assert_eq!(g_thunk.len(), 38);
        assert_eq!(f32::from_le_bytes(g_thunk[34..38].try_into().unwrap()), 20.0f32);
    }

    #[test]
    fn drawable_lod_scale_matches_all_tls_cases() {
        let mut table = [0u8; 0x138];
        let set_f32 = |buf: &mut [u8; 0x138], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Low bank (flags & 0x26 == 0)
        set_f32(&mut table, 0x80, 1.25);
        set_f32(&mut table, 0x88, 2.0);
        set_f32(&mut table, 0x8c, 3.0);
        set_f32(&mut table, 0xb0, 4.0);
        set_f32(&mut table, 0xb4, 5.0);
        // High bank (flags & 0x26 != 0)
        set_f32(&mut table, 0x100, 1.5);
        set_f32(&mut table, 0x108, 6.0);
        set_f32(&mut table, 0x10c, 7.0);
        set_f32(&mut table, 0x130, 8.0);
        set_f32(&mut table, 0x134, 9.0);

        unsafe {
            // Case A: (al & 0x1a) == 2 (including al == 0x06, beating bit 0x04).
            assert_eq!(drawable_lod_scale_from_tls(0x02, 0x00, table.as_ptr()), 8.0);
            assert_eq!(drawable_lod_scale_from_tls(0x06, 0x00, table.as_ptr()), 8.0);
            assert_eq!(drawable_lod_scale_from_tls(0x02, 0x02, table.as_ptr()), 48.0);
            assert_eq!(drawable_lod_scale_from_tls(0x02, 0x20, table.as_ptr()), 48.0);
            // Case B: (al & 0x1a) != 2 && (al & 0x04) != 0.
            assert_eq!(drawable_lod_scale_from_tls(0x04, 0x00, table.as_ptr()), 15.0);
            assert_eq!(drawable_lod_scale_from_tls(0x04, 0x04, table.as_ptr()), 63.0);
            assert_eq!(drawable_lod_scale_from_tls(0x04, 0x26, table.as_ptr()), 63.0);
            // Case C: default.
            assert_eq!(drawable_lod_scale_from_tls(0x00, 0x00, table.as_ptr()), 1.25);
            assert_eq!(drawable_lod_scale_from_tls(0x18, 0x00, table.as_ptr()), 1.25);
            assert_eq!(drawable_lod_scale_from_tls(0x00, 0x06, table.as_ptr()), 1.5);
            assert_eq!(drawable_lod_scale_from_tls(0x00, 0x20, table.as_ptr()), 1.5);
        }
    }

    #[cfg(windows)]
    #[test]
    fn fused_get_drawable_lod_distances_handles_normal_tree_override_cold_tls_and_nan() {
        static CALL_COUNT: AtomicU32 = AtomicU32::new(0);
        unsafe extern "win64" fn mock_default_scale(_this: *const u8) -> f32 {
            CALL_COUNT.fetch_add(1, Ordering::Relaxed);
            2.0
        }
        unsafe extern "win64" fn mock_override_scale(_this: *const u8) -> f32 {
            0.5
        }

        let mut vtable_default = vec![0usize; (DRAWABLE_VTABLE_LOD_SCALE_OFF / 8) + 1];
        vtable_default[DRAWABLE_VTABLE_LOD_SCALE_OFF / 8] = mock_default_scale as *const () as usize;
        let mut vtable_override = vec![0usize; (DRAWABLE_VTABLE_LOD_SCALE_OFF / 8) + 1];
        vtable_override[DRAWABLE_VTABLE_LOD_SCALE_OFF / 8] = mock_override_scale as *const () as usize;

        let scale = AtomicU32::new(2.0f32.to_bits());
        let runtime_scale = AtomicU32::new(2.0f32.to_bits());
        let mut lod_table = [0u8; 0x138];
        lod_table[0x80..0x84].copy_from_slice(&1.0f32.to_le_bytes());
        lod_table[0x100..0x104].copy_from_slice(&1.0f32.to_le_bytes());
        let size_scale = 1.0f32;
        let one = 1.0f32;
        let twenty = 20.0f32;
        let addrs = TreeLodAddrs {
            scale: &scale as *const AtomicU32 as usize,
            runtime_scale: &runtime_scale as *const AtomicU32 as usize,
            lod_scale_table: lod_table.as_ptr() as usize,
            lod_scale0: lod_table.as_ptr() as usize + 0x80,
            size_scale: &size_scale as *const f32 as usize,
            one: &one as *const f32 as usize,
            twenty: &twenty as *const f32 as usize,
            default_lod_scale_fn: mock_default_scale as *const () as usize,
        };

        let mut tls = vec![0u8; TLS_LOD_FLAGS_OFF + 4];
        tls[TLS_INIT_BYTE_OFF] = 1;
        let mut draw_info = [0u8; 0x80];
        let set_ptr = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let set_f32 = |buf: &mut [u8], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        set_ptr(&mut draw_info, 0x50, 1);
        set_ptr(&mut draw_info, 0x58, 1);
        set_ptr(&mut draw_info, 0x60, 1);
        set_ptr(&mut draw_info, 0x68, 0);
        set_f32(&mut draw_info, 0x70, 12.0);
        set_f32(&mut draw_info, 0x74, 32.0);
        set_f32(&mut draw_info, 0x78, 48.0);

        let mut arch = [0u8; 0x60];
        arch[0x24] = 1;
        set_f32(&mut arch, 0x58, 35.0);

        let mut model = [0u8; 0x340];
        set_ptr(&mut model, 0x00, vtable_default.as_ptr() as usize as u64);
        set_ptr(&mut model, 0x08, draw_info.as_ptr() as usize as u64);
        model[0x138] = 0x06;
        set_ptr(&mut model, 0x320, arch.as_ptr() as usize as u64);
        set_f32(&mut model, 0x328, 1.0);
        set_f32(&mut model, 0x334, 10.0);

        let (mut lods, mut fades) = ([0.0f32; 4], [0.0f32; 4]);
        // Impostor tree with scale=2.0: inline TLS path (0 fallback calls), pre-floor fades.
        let count = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert_eq!(count, 2);
        assert_eq!(CALL_COUNT.load(Ordering::Relaxed), 0);
        assert_eq!(lods, [12.0, 32.0, 100.0, 0.0]);
        assert_eq!(fades, [5.0, 10.0, 5.0, -1.0]);

        // Impostor tree with scale=0.5: floor bypassed, far LOD scaled down.
        scale.store(0.5f32.to_bits(), Ordering::Relaxed);
        let count = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert_eq!(count, 2);
        assert_eq!(lods, [12.0, 32.0, 24.0, 0.0]);
        assert_eq!(fades, [5.0, 10.0, 5.0, -1.0]);

        // Non-tree drawable (type 0x01) + all 4 slots populated (count=3, cap2=20.0).
        scale.store(2.0f32.to_bits(), Ordering::Relaxed);
        model[0x138] = 0x01;
        set_ptr(&mut draw_info, 0x68, 1);
        set_f32(&mut draw_info, 0x7c, 120.0);
        let count = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert_eq!(count, 3);
        assert_eq!(lods, [12.0, 32.0, 48.0, 120.0]);
        assert_eq!(fades, [5.0, 5.0, 8.0, -1.0]);

        // [draw_info+0x50] != 0 && [draw_info+0x58] == 0 yields count=0 with lods[0] preserved.
        set_ptr(&mut draw_info, 0x58, 0);
        let count = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert_eq!(count, 0);
        assert_eq!(lods, [12.0, 0.0, 0.0, 0.0]);

        // NaN propagates through vminss(cap0, 0.5 * NaN) just like hardware `vminss`.
        set_f32(&mut draw_info, 0x70, f32::NAN);
        let _ = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert!(lods[0].is_nan());
        assert!(fades[0].is_nan());

        // Cold TLS (byte +0x08 == 0) falls back to `default_lod_scale_fn` (returns 2.0).
        set_f32(&mut draw_info, 0x70, 10.0);
        tls[TLS_INIT_BYTE_OFF] = 0;
        let _ = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert_eq!(CALL_COUNT.load(Ordering::Relaxed), 1);
        assert_eq!(lods[0], 20.0);

        // Virtual override calls vtable[+0x180] directly (returns 0.5).
        set_ptr(&mut model, 0x00, vtable_override.as_ptr() as usize as u64);
        let _ = unsafe {
            get_drawable_lod_distances_impl(
                model.as_ptr(),
                &mut lods,
                &mut fades,
                addrs,
                tls.as_ptr() as usize,
            )
        };
        assert_eq!(CALL_COUNT.load(Ordering::Relaxed), 1);
        assert_eq!(lods[0], 5.0);
    }

    #[cfg(windows)]
    #[test]
    fn tree_grid_lod_thunk_preserves_overlap_without_clobbering_live_regs() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let anchor = 0u32;
        let page = crate::tls::near(&anchor as *const _ as usize, 0).unwrap();
        let base_addr = page as usize;
        let harness_off = 0x000usize;
        let thunk_off = 0x100usize;
        let mut harness = Vec::new();
        harness.extend([0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00]);
        harness.extend([0x44, 0x89, 0xc8]);
        harness.extend([0x44, 0x89, 0x44, 0x84, 0x60]);
        let jmp_pos = harness.len();
        harness.push(0xe9);
        harness.extend(((thunk_off as isize - (jmp_pos + 5) as isize) as i32).to_le_bytes());
        let resume_addr = base_addr + harness_off + harness.len();
        harness.extend([0xc4, 0xa1, 0x7a, 0x10, 0x44, 0x8c, 0x60]);
        harness.extend([0xc5, 0xfa, 0x58, 0xc1]);
        harness.extend([0x48, 0x81, 0xc4, 0x88, 0x00, 0x00, 0x00]);
        harness.push(0xc3);

        let thunk = tree_grid_lod_thunk(resume_addr);
        unsafe {
            std::ptr::copy_nonoverlapping(harness.as_ptr(), page.add(harness_off), harness.len());
            std::ptr::copy_nonoverlapping(thunk.as_ptr(), page.add(thunk_off), thunk.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page as *const _, 4096, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x200);
        }
        let run: extern "C" fn(f32, f32, u32, u32) -> f32 =
            unsafe { std::mem::transmute(base_addr + harness_off) };
        assert_eq!(run(75.0, 0.25, 110.0f32.to_bits(), 2), 110.25);
        assert_eq!(run(75.0, 0.25, 48.0f32.to_bits(), 2), 95.25);
    }

    #[cfg(windows)]
    #[test]
    fn tree_lod_sync_thunks_scale_only_far_lod_for_impostor_trees() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        let scale = AtomicU32::new(2.0f32.to_bits());
        let runtime_scale = AtomicU32::new(2.0f32.to_bits());
        let mut lod_scale_buf = Box::new([0u8; 0x84]);
        let size_scale = 1.0f32;
        let one = 1.0f32;
        let twenty = 20.0f32;
        unsafe {
            std::ptr::write_volatile(lod_scale_buf.as_mut_ptr() as *mut f32, 1.0);
            std::ptr::write_volatile(lod_scale_buf.as_mut_ptr().add(0x80) as *mut f32, 1.0);
        }
        let mut mock_entity = TREE_ENTITY_LOD_ENTRY.bytes.to_vec();
        mock_entity.extend([
            0x48, 0x83, 0xec, 0x50,
            0xc5, 0xf8, 0x29, 0x74, 0x24, 0x20,
            0xc7, 0x02, 0x00, 0x00, 0x40, 0x42,
            0xc7, 0x42, 0x04, 0x00, 0x00, 0x88, 0x42,
            0xc7, 0x42, 0x08, 0x00, 0x00, 0x80, 0x3f,
            0xc7, 0x42, 0x0c, 0x00, 0x00, 0x80, 0x3f,
            0x48, 0x89, 0xd0,
            0x48, 0x83, 0xc4, 0x50,
            0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5e, 0xc3,
        ]);
        let addrs = TreeLodAddrs {
            scale: &scale as *const AtomicU32 as usize,
            runtime_scale: &runtime_scale as *const AtomicU32 as usize,
            lod_scale_table: lod_scale_buf.as_ptr() as usize,
            lod_scale0: lod_scale_buf.as_ptr() as usize,
            size_scale: &size_scale as *const f32 as usize,
            one: &one as *const f32 as usize,
            twenty: &twenty as *const f32 as usize,
            default_lod_scale_fn: 0,
        };
        let page = crate::tls::near(addrs.scale, 0).unwrap();
        let base_addr = page as usize;
        let (e_mock_off, e_thunk_off) = (0x100, 0x400);
        let e_thunk = tree_entity_lod_thunk(addrs, base_addr + e_mock_off + TREE_ENTITY_LOD_ENTRY.bytes.len());
        unsafe {
            std::ptr::copy_nonoverlapping(mock_entity.as_ptr(), page.add(e_mock_off), mock_entity.len());
            std::ptr::copy_nonoverlapping(e_thunk.as_ptr(), page.add(e_thunk_off), e_thunk.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page as *const _, 4096, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), page as *const _, 0x600);
        }
        let hooked_entity: extern "C" fn(*const u8, *mut [f32; 4]) -> *mut [f32; 4] =
            unsafe { std::mem::transmute(base_addr + e_thunk_off) };
        let mut model = Box::new([0u8; 0x340]);
        let mut arch = Box::new([0u8; 0x60]);
        let mut ent = [0.0f32; 4];
        unsafe {
            std::ptr::write_volatile(&mut arch[0x24], 1);
            std::ptr::write_volatile(arch.as_mut_ptr().add(0x58) as *mut f32, 35.0);
            std::ptr::write_volatile(&mut model[0x138], 0x06);
            std::ptr::write_volatile(model.as_mut_ptr().add(0x320) as *mut u64, arch.as_ptr() as usize as u64);
            std::ptr::write_volatile(model.as_mut_ptr().add(0x328) as *mut f32, 1.0);
            std::ptr::write_volatile(model.as_mut_ptr().add(0x334) as *mut f32, 10.0);
        }
        assert_eq!(hooked_entity(model.as_ptr(), &mut ent), &mut ent as *mut _);
        assert_eq!(ent, [100.0, 120.0, 1.0, 1.0]);
    }
}
