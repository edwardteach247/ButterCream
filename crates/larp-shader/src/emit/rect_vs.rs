//! Pure-Rust DXIL emission for the 5 `TOPO(19)` (`RECTANGLES`) zero-GS vertex
//! shaders (`NS3-5.1` Wave 3 — eliminates the last 5 build-time `dxc.exe` `.hlsl`
//! replacements):
//!
//! 1. `1d7b30217b395cd8` — tiled-lighting `TOPO(19)` zero-GS vertex shader
//! 2. `23f70fe3863757dc` — tiled-lighting `TOPO(19)` zero-GS vertex shader
//! 3. `25ebc92075b62822` — tiled-lighting `TOPO(19)` zero-GS vertex shader
//! 4. `72c739b61097456d` — tiled-lighting `TOPO(19)` zero-GS vertex shader
//! 5. `e732a8b4bea4c0dd` — `VS_TileGridDefaultPass` (8×8 DoF composite tile grid)
//!
//! On Xbox, RAGE draws `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` (`TOPO(19)`, 3 vertices
//! per rectangle) without a geometry shader. On PC D3D12, `larp-gpu` expands each
//! 3-vertex rectangle into 6 triangle-list vertices (two CCW triangles) and strips
//! vertex-buffer inputs (`InputLayout` empty, `GS` omitted). Each shader synthesizes
//! all 6 corner positions purely from `SV_VertexID` (and `SV_InstanceID` for DoF)
//! with zero allocas, zero constant-array loads, and zero `dxc.exe` dependency.

use std::sync::atomic::{AtomicU64, Ordering};

use super::bitcode::{Attr, Bin, Cast, Term, Ty, V, pred};
use super::container::SigElement;
use super::shader::{
    IN_HEAP_UNITS, SLOT_TABLES, Shader, TABLE_SLOT_MASK, USER_ZERO, flags, heap_view_slot,
};
use super::{HostShader, StoreProvenance, UserData};
use crate::dxbc::Container;
use crate::native::{HwStage, NativeProgram, RootType};

/// Sorted container hashes of all 5 `TOPO(19)` zero-GS vertex shaders emitted
/// natively by this module (matches `larp-gpu`'s `ZERO_GS_RECT_VS`).
pub const ZERO_GS_RECT_VS_HASHES: &[u64] = &[
    0x1d7b_3021_7b39_5cd8, // tiled-lighting TOPO(19) VS
    0x23f7_0fe3_8637_57dc, // tiled-lighting TOPO(19) VS
    0x25eb_c920_75b6_2822, // tiled-lighting TOPO(19) VS
    0x72c7_39b6_1097_456d, // tiled-lighting TOPO(19) VS
    0xe732_a8b4_bea4_c0dd, // VS_TileGridDefaultPass (DoF composite)
];

/// `VS_TileGridDefaultPass` (8×8 pixel tile grid, DoF composite).
const HASH_TILE_GRID_DOF: u64 = 0xe732_a8b4_bea4_c0dd;

/// Bitmasks encoding the 6 CCW triangle-list corner offsets over `[0, s] x [0, s]`:
///
/// ```text
/// corner 0: (0, 0)  \
/// corner 1: (0, s)   > Tri 0 (CCW in NDC where y decreases downward)
/// corner 2: (s, 0)  /
/// corner 3: (s, 0)  \
/// corner 4: (0, s)   > Tri 1
/// corner 5: (s, s)  /
/// ```
///
/// Bit `i` is `1` when corner `i` has offset `s`, `0` when offset `0`:
/// - X: bits `{2, 3, 5}` = `0b10_1100` = `0x2C`
/// - Y: bits `{1, 4, 5}` = `0b11_0010` = `0x32`
const CORNER_X_MASK: u32 = 0b10_1100;
const CORNER_Y_MASK: u32 = 0b11_0010;

/// IEEE-754 `1.0f / 65535.0f` (`0x37800080`), matching RAGE's material-class depth encoding.
const INV_65535_BITS: u32 = 0x3780_0080;

/// Quiet NaN (`asfloat(0xFFFFFFFFu)`), matching the console shader's hardware primitive cull.
const CULL_QNAN_BITS: u32 = 0xFFFF_FFFF;

static EMITTED_TILED_LIGHT: AtomicU64 = AtomicU64::new(0);
static EMITTED_TILE_GRID_DOF: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ZeroGsKind {
    TiledLight,
    TileGridDof,
}

fn classify(hash: u64) -> Option<ZeroGsKind> {
    if hash == HASH_TILE_GRID_DOF {
        Some(ZeroGsKind::TileGridDof)
    } else if ZERO_GS_RECT_VS_HASHES.binary_search(&hash).is_ok() {
        Some(ZeroGsKind::TiledLight)
    } else {
        None
    }
}

/// Returns whether `hash` is one of the 5 `TOPO(19)` zero-GS vertex shaders
/// emitted directly in pure Rust by [`super::translate`].
pub fn is_zero_gs_rect_vs(hash: u64) -> bool {
    ZERO_GS_RECT_VS_HASHES.binary_search(&hash).is_ok()
}

/// Hex-string convenience wrapper around [`is_zero_gs_rect_vs`] for `larp-gpu`.
pub fn is_zero_gs_rect_vs_hex(hash: &str) -> bool {
    hash.len() == 16 && u64::from_str_radix(hash, 16).is_ok_and(is_zero_gs_rect_vs)
}

/// Stage 0 counters `(tiled_light_emitted, tile_grid_dof_emitted)` for verification.
pub fn stage0_stats() -> (u64, u64) {
    (
        EMITTED_TILED_LIGHT.load(Ordering::Relaxed),
        EMITTED_TILE_GRID_DOF.load(Ordering::Relaxed),
    )
}

/// Pure-Rust entry point for emitting any of the 5 `TOPO(19)` zero-GS vertex
/// shaders by container hash, with zero `dxc.exe` dependency.
pub fn emit_zero_gs_rect_vs(hash: u64) -> Option<HostShader> {
    let kind = classify(hash)?;
    let (shader, _stores) = build_kind(kind);
    Some(shader)
}

/// Intercepts the 5 `TOPO(19)` zero-GS vertex shaders inside [`super::translate`]
/// and records exact [`StoreProvenance`] (`no_stores`) for [`super::translate_with_stores`].
pub(super) fn try_emit(c: &Container, native: &NativeProgram) -> Option<HostShader> {
    if native.stage != HwStage::Vs {
        return None;
    }
    let kind = classify(super::by_hash::hash(c))?;
    let (shader, stores) = build_kind(kind);
    super::LAST_STORE_PROVENANCE.with(|s| *s.borrow_mut() = Some(stores));
    super::LAST_DIRECT_MANIFEST.with(|s| *s.borrow_mut() = None);
    Some(shader)
}

fn build_kind(kind: ZeroGsKind) -> (HostShader, StoreProvenance) {
    match kind {
        ZeroGsKind::TiledLight => {
            let out = emit_tiled_light_vs();
            EMITTED_TILED_LIGHT.fetch_add(1, Ordering::Relaxed);
            out
        }
        ZeroGsKind::TileGridDof => {
            let out = emit_tile_grid_dof_vs();
            EMITTED_TILE_GRID_DOF.fetch_add(1, Ordering::Relaxed);
            out
        }
    }
}

/// Emits the shared `t252` descriptor-table slot read:
/// `t_tables.Load(((table_base + byte_off) >> 5u) << 2u)`.
fn table_word(
    s: &mut Shader,
    b: usize,
    t252: V,
    res_i32: Ty,
    table_base: V,
    byte_off: u32,
) -> V {
    let off = s.m.i32(byte_off);
    let sum = s.m.bin(b, Bin::Add, table_base, off);
    let k5 = s.m.i32(5);
    let idx = s.m.bin(b, Bin::LShr, sum, k5);
    let k2 = s.m.i32(2);
    let byte_addr = s.m.bin(b, Bin::Shl, idx, k2);
    let undef = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let r = s.op(
        b,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[t252, byte_addr, undef, mask, align],
    );
    s.m.extract(b, r, 0)
}

/// Unpacks a non-heap `t252` view slot, stripping packed shift/structure tag bits
/// (`28..30`) when `LARP_PACKED_T252` is enabled (matching `lower.rs`).
fn unpack_slot(s: &mut Shader, b: usize, word: V, packed: bool) -> V {
    if packed {
        let mask = s.m.i32(TABLE_SLOT_MASK);
        s.m.bin(b, Bin::And, word, mask)
    } else {
        word
    }
}

/// Opens a table-listed constant buffer view from `t252` (`CONSTANTS_IN_HEAP`
/// in-place graphics-heap offset OR dedicated raw view heap slot), returning
/// `(raw_srv_handle, base_byte_offset)`.
#[allow(clippy::too_many_arguments)]
fn open_cbv(
    s: &mut Shader,
    b: usize,
    t252: V,
    res_i32: Ty,
    table_base: V,
    byte_off: u32,
    packed: bool,
    first_lane: bool,
) -> (V, V) {
    let mut w = table_word(s, b, t252, res_i32, table_base, byte_off);
    if first_lane {
        s.flags |= flags::WAVE_OPS;
        w = s.op(b, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[w]);
    }
    let zero = s.m.i32(0);
    let in_heap = s.m.cmp(b, pred::SLT, w, zero);
    let heap_view = s.m.i32(heap_view_slot());
    let raw_slot = unpack_slot(s, b, w, packed);
    let slot = s.m.select(b, in_heap, heap_view, raw_slot);
    let units = if super::load_groups_enabled() {
        let keep = s.m.i32(IN_HEAP_UNITS);
        s.m.bin(b, Bin::And, w, keep)
    } else {
        w
    };
    let k4 = s.m.i32(4);
    let offset = s.m.bin(b, Bin::Shl, units, k4);
    let base_off = s.m.select(b, in_heap, offset, zero);
    let h = s.heap_handle(b, slot, false, false, (11, 0));
    (h, base_off)
}

/// Computes the 2D corner offset `(cx, cy)` for `corner` in `0..=5` over
/// `[0.0, scale] x [0.0, scale]` using pure ALU bit tests (zero allocas/tables).
fn corner_offset(s: &mut Shader, b: usize, corner: V, scale_f32: f32) -> (V, V) {
    let zero_i = s.m.i32(0);
    let one_i = s.m.i32(1);
    let zero_f = s.m.f32(0.0f32.to_bits());
    let scale = s.m.f32(scale_f32.to_bits());

    let x_mask = s.m.i32(CORNER_X_MASK);
    let x_shr = s.m.bin(b, Bin::LShr, x_mask, corner);
    let x_bit = s.m.bin(b, Bin::And, x_shr, one_i);
    let x_on = s.m.cmp(b, pred::NE, x_bit, zero_i);
    let cx = s.m.select(b, x_on, scale, zero_f);

    let y_mask = s.m.i32(CORNER_Y_MASK);
    let y_shr = s.m.bin(b, Bin::LShr, y_mask, corner);
    let y_bit = s.m.bin(b, Bin::And, y_shr, one_i);
    let y_on = s.m.cmp(b, pred::NE, y_bit, zero_i);
    let cy = s.m.select(b, y_on, scale, zero_f);

    (cx, cy)
}

/// Loads a user-data cbuffer row (`row`), optionally adding `USER_ZERO` at
/// `zero_row` when `LARP_USER_ZERO=all` is active on NVIDIA.
fn load_user_row(s: &mut Shader, b: usize, ud_h: V, row: u32, zero_row: Option<u32>) -> V {
    let row_v = s.m.i32(row);
    let idx = if let Some(zr) = zero_row {
        let z_row = s.m.i32(zr);
        let zr_val = s.op(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            s.t.cbuf_ret,
            59,
            &[ud_h, z_row],
        );
        let z = s.m.extract(b, zr_val, 0);
        s.m.bin(b, Bin::Add, row_v, z)
    } else {
        row_v
    };
    s.op(
        b,
        "cbufferLoadLegacy.i32",
        Attr::ReadOnly,
        s.t.cbuf_ret,
        59,
        &[ud_h, idx],
    )
}

fn sv_vertex_id_sig(row: u32) -> SigElement {
    SigElement {
        name: "SV_VertexID".into(),
        index: 0,
        kind: 1,
        comp: 5,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }
}

fn sv_instance_id_sig(row: u32) -> SigElement {
    SigElement {
        name: "SV_InstanceID".into(),
        index: 0,
        kind: 2,
        comp: 5,
        interp: 0,
        row: Some(row),
        col: 0,
        cols: 1,
        usage: 1,
        half: false,
    }
}

fn sv_position_sig(row: u32) -> SigElement {
    SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    }
}

fn texcoord0_xy_sig(row: u32) -> SigElement {
    SigElement {
        name: "TEXCOORD".into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 2,
        usage: 3,
        half: false,
    }
}

/// Emits the shared zero-GS vertex shader for the 4 tiled-lighting `TOPO(19)`
/// hashes (`1d7b30217b395cd8`, `23f70fe3863757dc`, `25ebc92075b62822`,
/// `72c739b61097456d`), matching `tiled_light_rect.hlsli` bit-for-bit.
fn emit_tiled_light_vs() -> (HostShader, StoreProvenance) {
    let dense = super::user_data_dense();
    let zeroed = super::lower::user_zero_wanted(HwStage::Vs);
    let packed = super::packed_t252_enabled();

    let (ud_row, base_idx, zero_row, total_ud) = match (dense, zeroed) {
        (false, false) => (2u32, 8u32, None, 12u32),
        (false, true) => (2u32, 8u32, Some(3u32), 13u32),
        (true, false) => (0u32, 0u32, None, 4u32),
        (true, true) => (0u32, 0u32, Some(1u32), 5u32),
    };

    let mut s = Shader::new(false);
    s.inputs = vec![sv_vertex_id_sig(0)];
    s.outputs = vec![sv_position_sig(0)];
    s.user_data = total_ud;

    let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
    let entry = s.entry;
    let ud_h = s.user_data_handle();
    let t252 = s.root_srv_handle(SLOT_TABLES);

    let i32_undef = s.m.undef(s.t.i32);
    let zero_i = s.m.i32(0);
    let one_i = s.m.i32(1);
    let align4 = s.m.i32(4);
    let col0_i8 = s.m.i8(0);
    let mask1_i8 = s.m.i8(1);
    let mask7_i8 = s.m.i8(7);

    // Load SV_VertexID (input sig 0, row 0, col 0).
    let vid = s.op(
        entry,
        "loadInput.i32",
        Attr::ReadNone,
        s.t.i32,
        4,
        &[zero_i, zero_i, col0_i8, i32_undef],
    );

    // UserData: ud[row] = (tabA, tabB, matClass, mode).
    let ud = load_user_row(&mut s, entry, ud_h, ud_row, zero_row);
    let tab_a = s.m.extract(entry, ud, 0);
    let tab_b = s.m.extract(entry, ud, 1);
    let mat_class = s.m.extract(entry, ud, 2);
    let mode = s.m.extract(entry, ud, 3);

    // Constant buffer b5 at table A + 0x1640 (byte 5696, dword 1424).
    let (cb5_h, cb5_base) = open_cbv(&mut s, entry, t252, res_i32, tab_a, 5696, packed, false);
    let hdr = s.op(
        entry,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[cb5_h, cb5_base, i32_undef, mask7_i8, align4],
    );
    let hdr0 = s.m.extract(entry, hdr, 0);
    let hdr1 = s.m.extract(entry, hdr, 1);
    let inv_tile_cols = s.m.cast(entry, Cast::Bitcast, hdr0, s.t.f32);
    let inv_tile_rows = s.m.cast(entry, Cast::Bitcast, hdr1, s.t.f32);
    let cb_vpt = s.m.extract(entry, hdr, 2);

    let k16 = s.m.i32(16);
    let off16 = s.m.bin(entry, Bin::Add, cb5_base, k16);
    let ntx_res = s.op(
        entry,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[cb5_h, off16, i32_undef, mask1_i8, align4],
    );
    let num_tiles_x = s.m.extract(entry, ntx_res, 0);

    // Material depth encoding: float(matClass) * (1.0f / 65535.0f).
    let mat_f = s.m.cast(entry, Cast::UiToFp, mat_class, s.t.f32);
    let inv_65535 = s.m.f32(INV_65535_BITS);
    let z = s.m.bin(entry, Bin::Mul, mat_f, inv_65535);
    let nan_val = s.m.f32(CULL_QNAN_BITS);

    // Early cull if cbVpt == 0 || numTilesX == 0.
    let vpt_zero = s.m.cmp(entry, pred::EQ, cb_vpt, zero_i);
    let ntx_zero = s.m.cmp(entry, pred::EQ, num_tiles_x, zero_i);
    let invalid = s.m.bin(entry, Bin::Or, vpt_zero, ntx_zero);

    let b_vpt_check = s.m.new_block();
    let b_vpt3 = s.m.new_block();
    let b_vpt_other = s.m.new_block();
    let b_tex85 = s.m.new_block();
    let b_tex86 = s.m.new_block();
    let b_cb_flags = s.m.new_block();
    let b_mode_check = s.m.new_block();
    let b_mode_12 = s.m.new_block();
    let b_tex87 = s.m.new_block();
    let b_emit = s.m.new_block();
    let b_exit = s.m.new_block();

    s.m.terminate(entry, Term::CondBr(invalid, b_exit, b_vpt_check));

    // Host expands 3-vertex TOPO(19) rectangles into 6 triangle-list vertices per tile.
    let k3 = s.m.i32(3);
    let is_vpt3 = s.m.cmp(b_vpt_check, pred::EQ, cb_vpt, k3);
    s.m.terminate(b_vpt_check, Term::CondBr(is_vpt3, b_vpt3, b_vpt_other));

    let six = s.m.i32(6);
    let tile_idx_3 = s.m.bin(b_vpt3, Bin::UDiv, vid, six);
    let prod_3 = s.m.bin(b_vpt3, Bin::Mul, tile_idx_3, six);
    s.m.terminate(b_vpt3, Term::Br(b_tex85));

    let tile_idx_n = s.m.bin(b_vpt_other, Bin::UDiv, vid, cb_vpt);
    let prod_n = s.m.bin(b_vpt_other, Bin::Mul, tile_idx_n, cb_vpt);
    s.m.terminate(b_vpt_other, Term::Br(b_tex85));

    // b_tex85: tile coordinates + primary material bitmask (t85 at table B + 0x0e0).
    let tile_idx = s.m.phi(b_tex85, s.t.i32);
    let vert_base = s.m.phi(b_tex85, s.t.i32);
    s.m.set_phi(tile_idx, vec![(tile_idx_3, b_vpt3), (tile_idx_n, b_vpt_other)]);
    s.m.set_phi(vert_base, vec![(prod_3, b_vpt3), (prod_n, b_vpt_other)]);
    let local_vert = s.m.bin(b_tex85, Bin::Sub, vid, vert_base);

    let tile_y = s.m.bin(b_tex85, Bin::UDiv, tile_idx, num_tiles_x);
    let tile_y_mul = s.m.bin(b_tex85, Bin::Mul, tile_y, num_tiles_x);
    let tile_x = s.m.bin(b_tex85, Bin::Sub, tile_idx, tile_y_mul);

    let k30 = s.m.i32(30);
    let k31 = s.m.i32(31);
    let group_idx = s.m.bin(b_tex85, Bin::UDiv, mat_class, k30);
    let group_mul = s.m.bin(b_tex85, Bin::Mul, group_idx, k30);
    let bit_in_group = s.m.bin(b_tex85, Bin::Sub, mat_class, group_mul);
    let bit_in_group_m = s.m.bin(b_tex85, Bin::And, bit_in_group, k31);
    let mask85 = s.m.bin(b_tex85, Bin::Shl, one_i, bit_in_group_m);

    let w85 = table_word(&mut s, b_tex85, t252, res_i32, tab_b, 224);
    let slot85 = unpack_slot(&mut s, b_tex85, w85, packed);
    let h85 = s.heap_handle(b_tex85, slot85, false, false, (2, 1033));
    let tex85 = s.op(
        b_tex85,
        "textureLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        66,
        &[h85, zero_i, tile_x, tile_y, i32_undef, i32_undef, i32_undef, i32_undef],
    );
    let tex85_x = s.m.extract(b_tex85, tex85, 0);
    let m85 = s.m.cast(b_tex85, Cast::Bitcast, tex85_x, s.t.i32);
    let hit85 = s.m.bin(b_tex85, Bin::And, m85, mask85);
    let cull85 = s.m.cmp(b_tex85, pred::EQ, hit85, zero_i);
    s.m.terminate(b_tex85, Term::CondBr(cull85, b_exit, b_tex86));

    // b_tex86: secondary group bitmask (t86 at table B + 0x0c0).
    let w86 = table_word(&mut s, b_tex86, t252, res_i32, tab_b, 192);
    let slot86 = unpack_slot(&mut s, b_tex86, w86, packed);
    let h86 = s.heap_handle(b_tex86, slot86, false, false, (2, 1033));
    let tex86 = s.op(
        b_tex86,
        "textureLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        66,
        &[h86, zero_i, tile_x, tile_y, i32_undef, i32_undef, i32_undef, i32_undef],
    );
    let tex86_x = s.m.extract(b_tex86, tex86, 0);
    let m86 = s.m.cast(b_tex86, Cast::Bitcast, tex86_x, s.t.i32);
    let grp_bit = s.m.bin(b_tex86, Bin::And, group_idx, k31);
    let mask86 = s.m.bin(b_tex86, Bin::Shl, one_i, grp_bit);
    let hit86 = s.m.bin(b_tex86, Bin::And, m86, mask86);
    let m86_zero = s.m.cmp(b_tex86, pred::EQ, hit86, zero_i);
    s.m.terminate(b_tex86, Term::CondBr(m86_zero, b_cb_flags, b_mode_check));

    // b_cb_flags: when t86 bit is 0 AND (cb5[+0x3c] & 2) != 0, cull the tile.
    let k60 = s.m.i32(60);
    let off60 = s.m.bin(b_cb_flags, Bin::Add, cb5_base, k60);
    let flags_res = s.op(
        b_cb_flags,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[cb5_h, off60, i32_undef, mask1_i8, align4],
    );
    let cb_flags = s.m.extract(b_cb_flags, flags_res, 0);
    let k2 = s.m.i32(2);
    let flags_bit = s.m.bin(b_cb_flags, Bin::And, cb_flags, k2);
    let cull_flags = s.m.cmp(b_cb_flags, pred::NE, flags_bit, zero_i);
    s.m.terminate(b_cb_flags, Term::CondBr(cull_flags, b_exit, b_mode_check));

    // b_mode_check: optional tertiary float test (t87 at table B + 0x100).
    let mode_zero = s.m.cmp(b_mode_check, pred::EQ, mode, zero_i);
    s.m.terminate(b_mode_check, Term::CondBr(mode_zero, b_emit, b_mode_12));

    let neg1 = s.m.i32(u32::MAX);
    let mode_m1 = s.m.bin(b_mode_12, Bin::Add, mode, neg1);
    let is_1_or_2 = s.m.cmp(b_mode_12, pred::IULT, mode_m1, k2);
    s.m.terminate(b_mode_12, Term::CondBr(is_1_or_2, b_tex87, b_exit));

    // b_tex87: mode == 1 -> pass if v87 > 0.0; mode == 2 -> pass if v87 == 0.0.
    let w87 = table_word(&mut s, b_tex87, t252, res_i32, tab_b, 256);
    let slot87 = unpack_slot(&mut s, b_tex87, w87, packed);
    let h87 = s.heap_handle(b_tex87, slot87, false, false, (2, 1033));
    let tex87 = s.op(
        b_tex87,
        "textureLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        66,
        &[h87, zero_i, tile_x, tile_y, i32_undef, i32_undef, i32_undef, i32_undef],
    );
    let v87 = s.m.extract(b_tex87, tex87, 0);
    let fzero = s.m.f32(0.0f32.to_bits());
    let is_mode1 = s.m.cmp(b_tex87, pred::EQ, mode, one_i);
    let gt0 = s.m.cmp(b_tex87, pred::OGT, v87, fzero);
    let eq0 = s.m.cmp(b_tex87, pred::OEQ, v87, fzero);
    let pass87 = s.m.select(b_tex87, is_mode1, gt0, eq0);
    s.m.terminate(b_tex87, Term::CondBr(pass87, b_emit, b_exit));

    // b_emit: synthesize corner NDC position for surviving tile.
    let five = s.m.i32(5);
    let clamped_vert = s.op(
        b_emit,
        "binary.i32",
        Attr::ReadNone,
        s.t.i32,
        40,
        &[local_vert, five],
    );
    let (cx, cy) = corner_offset(&mut s, b_emit, clamped_vert, 1.0);
    let tile_x_f = s.m.cast(b_emit, Cast::UiToFp, tile_x, s.t.f32);
    let tile_y_f = s.m.cast(b_emit, Cast::UiToFp, tile_y, s.t.f32);
    let px = s.m.bin(b_emit, Bin::Add, tile_x_f, cx);
    let py = s.m.bin(b_emit, Bin::Add, tile_y_f, cy);

    let two_cols = s.m.bin(b_emit, Bin::Add, inv_tile_cols, inv_tile_cols);
    let neg_one = s.m.f32((-1.0f32).to_bits());
    let pos_one = s.m.f32(1.0f32.to_bits());
    let neg_zero = s.m.f32((-0.0f32).to_bits());
    let ndc_x = s.op(
        b_emit,
        "tertiary.f32",
        Attr::ReadNone,
        s.t.f32,
        46,
        &[two_cols, px, neg_one],
    );
    let two_rows = s.m.bin(b_emit, Bin::Add, inv_tile_rows, inv_tile_rows);
    let neg_two_rows = s.m.bin(b_emit, Bin::Sub, neg_zero, two_rows);
    let ndc_y = s.op(
        b_emit,
        "tertiary.f32",
        Attr::ReadNone,
        s.t.f32,
        46,
        &[neg_two_rows, py, pos_one],
    );
    s.m.terminate(b_emit, Term::Br(b_exit));

    // b_exit: emit SV_Position (culled tiles get quiet NaN in xy).
    let out_x = s.m.phi(b_exit, s.t.f32);
    let out_y = s.m.phi(b_exit, s.t.f32);
    s.m.set_phi(
        out_x,
        vec![
            (nan_val, entry),
            (nan_val, b_tex85),
            (nan_val, b_cb_flags),
            (nan_val, b_mode_12),
            (nan_val, b_tex87),
            (ndc_x, b_emit),
        ],
    );
    s.m.set_phi(
        out_y,
        vec![
            (nan_val, entry),
            (nan_val, b_tex85),
            (nan_val, b_cb_flags),
            (nan_val, b_mode_12),
            (nan_val, b_tex87),
            (ndc_y, b_emit),
        ],
    );
    for (col, val) in [(0u8, out_x), (1, out_y), (2, z), (3, pos_one)] {
        let col_i8 = s.m.i8(col);
        let args = [zero_i, zero_i, col_i8, val];
        s.op(b_exit, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b_exit, Term::Ret);

    let ud_reg = s.user_data_reg() as u8;
    let mut stores = StoreProvenance::no_stores();
    let dxil = s.finish_with_stores(&mut stores);

    let mut user_data = vec![
        UserData { index: base_idx, slot: 0, root: RootType::Table, dword: 0 },
        UserData { index: base_idx + 1, slot: 1, root: RootType::Table, dword: 0 },
        UserData { index: base_idx + 2, slot: 2, root: RootType::Constants, dword: 0 },
        UserData { index: base_idx + 3, slot: 2, root: RootType::Constants, dword: 1 },
    ];
    if let Some(zr) = zero_row {
        user_data.push(UserData {
            index: zr * 4,
            slot: 0,
            root: RootType::Other(USER_ZERO),
            dword: 0,
        });
    }

    let shader = HostShader {
        stage: HwStage::Vs,
        dxil,
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_TABLES],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: vec![(0, 1424, 64, 0)],
        slot_views: vec![(1, 6), (1, 7), (1, 8)],
        user_data_reg: ud_reg,
        packed_t252: packed,
        direct_constants: Vec::new(),
        direct_manifest: None,
    };
    (shader, stores)
}

/// Emits the zero-GS vertex shader for `e732a8b4bea4c0dd`
/// (`VS_TileGridDefaultPass`, 8×8 pixel tile grid, DoF composite), matching
/// `e732a8b4bea4c0dd.vertex.hlsl` bit-for-bit.
fn emit_tile_grid_dof_vs() -> (HostShader, StoreProvenance) {
    let dense = super::user_data_dense();
    let zeroed = super::lower::user_zero_wanted(HwStage::Vs);
    let packed = super::packed_t252_enabled();

    let (ud_row, ud_col, ud_idx, zero_row, total_ud) = match (dense, zeroed) {
        (false, false) => (2u32, 1u32, 9u32, None, 12u32),
        (false, true) => (2u32, 1u32, 9u32, Some(3u32), 13u32),
        (true, false) => (0u32, 0u32, 0u32, None, 4u32),
        (true, true) => (0u32, 0u32, 0u32, Some(1u32), 5u32),
    };

    let mut s = Shader::new(false);
    s.inputs = vec![sv_vertex_id_sig(0), sv_instance_id_sig(1)];
    s.outputs = vec![sv_position_sig(0), texcoord0_xy_sig(1)];
    s.user_data = total_ud;

    let res_i32 = s.m.named_struct("dx.types.ResRet.i32", vec![s.t.i32; 5]);
    let b = s.entry;
    let ud_h = s.user_data_handle();
    let t252 = s.root_srv_handle(SLOT_TABLES);

    let i32_undef = s.m.undef(s.t.i32);
    let zero_i = s.m.i32(0);
    let one_i = s.m.i32(1);
    let col0_i8 = s.m.i8(0);
    let mask3_i8 = s.m.i8(3);
    let align4 = s.m.i32(4);

    // Load SV_VertexID (sig 0) and SV_InstanceID (sig 1).
    let vid = s.op(
        b,
        "loadInput.i32",
        Attr::ReadNone,
        s.t.i32,
        4,
        &[zero_i, zero_i, col0_i8, i32_undef],
    );
    let inst_id = s.op(
        b,
        "loadInput.i32",
        Attr::ReadNone,
        s.t.i32,
        4,
        &[one_i, zero_i, col0_i8, i32_undef],
    );

    // UserData: slot 1 table B (ud[2].y in console layout).
    let ud = load_user_row(&mut s, b, ud_h, ud_row, zero_row);
    let tab_b_raw = s.m.extract(b, ud, ud_col);
    s.flags |= flags::WAVE_OPS;
    let tab_b = s.op(
        b,
        "waveReadLaneFirst.i32",
        Attr::NoUnwind,
        s.t.i32,
        118,
        &[tab_b_raw],
    );

    // Tile coordinate list: Buffer<float4> at table B + 0x20 (dword 8, slot_view (1,1)).
    let w_tiles = table_word(&mut s, b, t252, res_i32, tab_b, 32);
    let w_tiles = s.op(
        b,
        "waveReadLaneFirst.i32",
        Attr::NoUnwind,
        s.t.i32,
        118,
        &[w_tiles],
    );
    let slot_tiles = unpack_slot(&mut s, b, w_tiles, packed);
    let tile_list_h = s.heap_handle(b, slot_tiles, false, false, (10, 1033));
    let tile_loaded = s.op(
        b,
        "bufferLoad.f32",
        Attr::ReadOnly,
        s.t.res_ret,
        68,
        &[tile_list_h, inst_id, i32_undef],
    );
    let tile_f = s.m.extract(b, tile_loaded, 0);
    let packed_xy = s.m.cast(b, Cast::Bitcast, tile_f, s.t.i32);
    let mask_lo16 = s.m.i32(0xFFFF);
    let k16 = s.m.i32(16);
    let tile_x_u = s.m.bin(b, Bin::And, packed_xy, mask_lo16);
    let tile_y_u = s.m.bin(b, Bin::LShr, packed_xy, k16);
    let tile_x = s.m.cast(b, Cast::UiToFp, tile_x_u, s.t.f32);
    let tile_y = s.m.cast(b, Cast::UiToFp, tile_y_u, s.t.f32);

    // Screen inverse resolution: CBV at table B + 0xe0 (byte 224, dword 56), float2 at +16.
    let (cb9_h, cb9_base) = open_cbv(&mut s, b, t252, res_i32, tab_b, 224, packed, true);
    let cb9_off = s.m.bin(b, Bin::Add, cb9_base, k16);
    let inv_loaded = s.op(
        b,
        "rawBufferLoad.i32",
        Attr::ReadOnly,
        res_i32,
        139,
        &[cb9_h, cb9_off, i32_undef, mask3_i8, align4],
    );
    let inv_x_bits = s.m.extract(b, inv_loaded, 0);
    let inv_y_bits = s.m.extract(b, inv_loaded, 1);
    let inv_x_raw = s.m.cast(b, Cast::Bitcast, inv_x_bits, s.t.f32);
    let inv_y_raw = s.m.cast(b, Cast::Bitcast, inv_y_bits, s.t.f32);
    let inv_x = s.op(b, "waveReadLaneFirst.f32", Attr::NoUnwind, s.t.f32, 118, &[inv_x_raw]);
    let inv_y = s.op(b, "waveReadLaneFirst.f32", Attr::NoUnwind, s.t.f32, 118, &[inv_y_raw]);

    // 8x8 tile corners from vid % 6 (pure ALU bit tests).
    let k6 = s.m.i32(6);
    let corner = s.m.bin(b, Bin::URem, vid, k6);
    let (cx, cy) = corner_offset(&mut s, b, corner, 8.0);
    let px = s.m.bin(b, Bin::Add, tile_x, cx);
    let py = s.m.bin(b, Bin::Add, tile_y, cy);

    let two_inv_x = s.m.bin(b, Bin::Add, inv_x, inv_x);
    let two_inv_y = s.m.bin(b, Bin::Add, inv_y, inv_y);
    let neg_one = s.m.f32((-1.0f32).to_bits());
    let neg_zero = s.m.f32((-0.0f32).to_bits());
    let zero_f = s.m.f32(0.0f32.to_bits());
    let one_f = s.m.f32(1.0f32.to_bits());

    let ndc_x = s.op(
        b,
        "tertiary.f32",
        Attr::ReadNone,
        s.t.f32,
        46,
        &[two_inv_x, px, neg_one],
    );
    let ndc_y_raw = s.op(
        b,
        "tertiary.f32",
        Attr::ReadNone,
        s.t.f32,
        46,
        &[two_inv_y, py, neg_one],
    );
    let ndc_y = s.m.bin(b, Bin::Sub, neg_zero, ndc_y_raw);
    let uv_x = s.m.bin(b, Bin::Mul, inv_x, px);
    let uv_y = s.m.bin(b, Bin::Mul, inv_y, py);

    // Output 0: SV_Position = float4(ndc.x, -ndc.y, 0.0, 1.0).
    for (col, val) in [(0u8, ndc_x), (1, ndc_y), (2, zero_f), (3, one_f)] {
        let col_i8 = s.m.i8(col);
        let args = [zero_i, zero_i, col_i8, val];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    // Output 1: TEXCOORD0 = float2(uv.x, uv.y).
    for (col, val) in [(0u8, uv_x), (1, uv_y)] {
        let col_i8 = s.m.i8(col);
        let args = [one_i, zero_i, col_i8, val];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
    }
    s.m.terminate(b, Term::Ret);

    let ud_reg = s.user_data_reg() as u8;
    let mut stores = StoreProvenance::no_stores();
    let dxil = s.finish_with_stores(&mut stores);

    let mut user_data = vec![UserData {
        index: ud_idx,
        slot: 1,
        root: RootType::Table,
        dword: 0,
    }];
    if let Some(zr) = zero_row {
        user_data.push(UserData {
            index: zr * 4,
            slot: 0,
            root: RootType::Other(USER_ZERO),
            dword: 0,
        });
    }

    let shader = HostShader {
        stage: HwStage::Vs,
        dxil,
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_TABLES],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: vec![(1, 56, 24, 0)],
        slot_views: vec![(1, 1)],
        user_data_reg: ud_reg,
        packed_t252: packed,
        direct_constants: Vec::new(),
        direct_manifest: None,
    };
    (shader, stores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_sorted_and_corner_bitmasks_match_ccw_quads() {
        assert!(ZERO_GS_RECT_VS_HASHES.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(ZERO_GS_RECT_VS_HASHES.len(), 5);
        let expected = [
            (0.0f32, 0.0f32),
            (0.0, 1.0),
            (1.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (1.0, 1.0),
        ];
        for (idx, &(ex, ey)) in expected.iter().enumerate() {
            let x = if ((CORNER_X_MASK >> idx) & 1) != 0 { 1.0 } else { 0.0 };
            let y = if ((CORNER_Y_MASK >> idx) & 1) != 0 { 1.0 } else { 0.0 };
            assert_eq!((x, y), (ex, ey), "corner {idx}");
        }
        for &h in ZERO_GS_RECT_VS_HASHES {
            assert!(is_zero_gs_rect_vs(h));
            assert!(is_zero_gs_rect_vs_hex(&format!("{h:016x}")));
        }
        assert!(!is_zero_gs_rect_vs(0));
        assert!(!is_zero_gs_rect_vs_hex("0000000000000000"));
    }
}
