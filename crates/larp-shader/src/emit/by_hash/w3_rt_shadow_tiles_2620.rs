// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Legend[FAC] (FiXaFAiL) — original 64-light LDS + 48/tile
// conservative group-demand algorithm (`shaders/replace/2620618869072a85.compute.hlsl`).
// Pure-Rust GFX10 code-patch & Wave32/Intel lowering (`NS3-5.1` Wave 3).
//
// Reuse and adaptation are welcome under GPL-3.0-or-later; please preserve
// attribution to Legend[FAC] (FiXaFAiL) in derived works.
//
//! Pure-Rust retirement of `2620618869072a85.compute.hlsl`
//! (`CS_RTConstantCostShadowsTileClassificationNormalCones`, `2,633` LOC).
//!
//! ### What the console program does and why the `.hlsl` existed
//! - Thread group `[8, 8, 1]` (one console Wave64 = 64 independent 16×16 screen tiles;
//!   `0` bytes guest LDS, `0` console barriers).
//! - Each lane unions four 8×8 light-list masks (12 dwords) into VGPRs `v5..v16` via six
//!   `v_movreld_b32` waterfall loops (`0x0168..0x056c`) and reads them back via two
//!   `v_movrels_b32` waterfall loops (`0x0b68`, `0x2510`).
//! - Pass 1 (`0x0b58..0x237c`) and Pass 2 (`0x2500..0x3044`) cap shadow lights per tile at
//!   **16** (`0x0bb4`, `0x255c`) because FP16 weights were packed in 8 VGPRs (`v23..v30`).
//!   At night depth discontinuities (vehicle silhouettes), the union of four 8×8 cells
//!   exceeds 16 lights, causing shadow popping (`8,302` unset local shadow mappings across
//!   78 control frames vs `0` across 80 frames with the 64-light lift; Legend[FAC] `d3822531`).
//! - Native translation (`Rule::WaveWideMade` in `big5.rs`) also widened all 7 epilogue
//!   queue-counter compaction idioms (`0x2980..0x2ec0`), exploding to `34` cross-half
//!   barriers on `nv_w32`/`amd_w32` and `144` barriers on `intel_w32` (`8,223..8,974` insts).
//!
//! ### Pure-Rust GFX10 Patch Design (0 `dxc.exe`, 0 allocas, 3 barriers, 16 -> 64 lift)
//! Keeps 100% of the console's tile-bounds, normal-cone, gobo-sampling, foveation, and
//! shadow-info math untouched (`0x062c..0x21b3`, `0x2348..0x2507`, `0x26d8..0x297f`) while:
//! 1. **SOA bank-conflict-free LDS (`11,264 B` = `2,816` dwords, `own_barriers: Some(2816)`):**
//!    - `0x0000..0x1FFF` (`8,192 B`): Phase 0..2 dword `0` is `g_total_demand`; Phase 3 is
//!      `g_weights[pair][lane]` at `(pair << 8) + (lane << 2)` (`pair = 0..31`, `lane = 0..63`).
//!    - `0x2000..0x2BFF` (`3,072 B`): `g_masks[word][lane]` at `0x2000 + (word << 8) + (lane << 2)`
//!      (`word = 0..11`, `lane = 0..63`). Eliminates all 8 `v_movrel*` waterfall loops and
//!      DXC's `1` alloca.
//! 2. **Uniform 3-barrier conservative group-demand capacity check (`0x3100..` trampoline):**
//!    - Runs at `0x05e0` before ANY early-out (`EXEC` = all 64 lanes).
//!    - Sums `min(demand, 64)` across all 64 lanes into `LDS[0]` via `ds_add_u32` between
//!      3 uniform `s_barrier`s (zero → atomic add → broadcast read), computing
//!      `v18 = (total <= 48 * tileCount.x * tileCount.y) ? 64 : 48` (Legend[FAC]'s exact
//!      48-entries/cell queue bound). No barrier occurs after the early-out.
//! 3. **Pass 1 & Pass 2 (`v18` cap + LDS weights):**
//!    - Replaces `16` at `0x0bb4`/`0x255c` with `v18` (`64` or `48`).
//!    - Replaces `v23..v30` 16-way mux/pack trees (`0x21fc..0x2348`, `0x25cc..0x26d8`) with
//!      direct lane-private `ds_write_b32` / `ds_read_b32` (zero `vcc` clobber, zero RMW).
//! 4. **Wave-local epilogue (`Rule::LocalWaves` + `own_barriers: Some(2816)`):**
//!    - On `nv_w32` / `amd_w32` / `amd_w64`: keeps the 7 wave-compacted queue pushes natively
//!      (`WaveActiveCountBits` + `WavePrefixCountBits` + `WaveReadLaneFirst` — 32×/64× fewer
//!      global atomics than `.hlsl` and **0** epilogue barriers -> **3** barriers total).
//!    - On `intel_w32` (`host_intel_wave_none()`): replaces the 7 queue pushes with direct
//!      per-lane `buffer_atomic_add` (matching `.hlsl`), dropping all epilogue wave ops so
//!      Intel emits `WaveSize = None` (`SIMD16`/`SIMD32`) with **3** barriers (`144 -> 3`).
//!
//! Kill-switch: shares `LARP_BIG5_RULE_FIX=0` (0 new env flags; default ON).

use super::{Code, Rule, big5};

pub(crate) const HASH: u64 = 0x2620_6188_6907_2a85;
pub(crate) const CODE_LEN: usize = 12_544;
pub(crate) const CODE_FNV: u64 = 0xb65c_23c4_01d0_60aa;
/// `8,192 B` (`g_weights[32][64]`) + `3,072 B` (`g_masks[12][64]`) = `11,264 B` (`2,816` dwords).
pub(crate) const LDS_DWORDS: u32 = 2_816;
pub(crate) const LDS_BYTES: u32 = LDS_DWORDS * 4;
const MASKS_LDS_OFF: u16 = 0x2000;
const TRAMPOLINE_AT: usize = 0x3100;

// ---------------------------------------------------------------------------
// Compact compile-time GFX10 instruction encoders (verified by unit tests via
// `crate::gfx10::decode`).
// ---------------------------------------------------------------------------

const fn v(n: u32) -> u32 {
    256 + n
}
const fn s(n: u32) -> u32 {
    n
}
const fn imm(n: u32) -> u32 {
    assert!(n <= 64);
    128 + n
}
const NEG1: u32 = 193;
const NULL: u32 = 125;
const EXEC_LO: u32 = 126;
const LIT: u32 = 0xFF;

const S_NOP: u32 = 0xBF80_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F; // vmcnt=63, expcnt=7, lgkmcnt=0
const S_WAITCNT_VM0: u32 = 0xBF8C_3F70; // vmcnt=0,  expcnt=7, lgkmcnt=63

const fn sopp_branch(op: u32, at: usize, to: usize) -> u32 {
    let rel = (to as isize - at as isize - 4) / 4;
    assert!(rel >= i16::MIN as isize && rel <= i16::MAX as isize);
    (0x17F << 23) | (op << 16) | (rel as i16 as u16 as u32)
}
const fn s_branch(at: usize, to: usize) -> u32 {
    sopp_branch(0x02, at, to)
}
const fn s_cbranch_scc1(at: usize, to: usize) -> u32 {
    sopp_branch(0x05, at, to)
}
const fn s_cbranch_execz(at: usize, to: usize) -> u32 {
    sopp_branch(0x08, at, to)
}
const fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    (0x17D << 23) | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (src0 & 0xFF)
}
const fn sop2(op: u32, sdst: u32, src0: u32, src1: u32) -> u32 {
    (0b10 << 30) | ((op & 0x7F) << 23) | ((sdst & 0x7F) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}
const fn sopc(op: u32, src0: u32, src1: u32) -> u32 {
    (0x17E << 23) | ((op & 0x7F) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}
const fn smem(op: u32, sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        (0x3D << 26) | ((op & 0xFF) << 18) | ((sdata & 0x7F) << 6) | ((sbase >> 1) & 0x3F),
        (NULL << 25) | (offset & 0x1F_FFFF),
    ]
}
const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    (0x3F << 25) | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF)
}
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    ((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
}
const fn vop3(op: u32, dst: u32, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    [
        (0x35 << 26) | ((op & 0x3FF) << 16) | (dst & 0xFF),
        (src0 & 0x1FF) | ((src1 & 0x1FF) << 9) | ((src2 & 0x1FF) << 18),
    ]
}
const fn ds(op: u32, vdst: u32, addr: u32, data0: u32, offset: u16) -> [u32; 2] {
    [
        (0x36 << 26) | ((op & 0xFF) << 18) | (offset as u32),
        ((vdst & 0xFF) << 24) | ((data0 & 0xFF) << 8) | (addr & 0xFF),
    ]
}
const fn mubuf_atomic_add(vdata: u32, vaddr: u32, srsrc: u32) -> [u32; 2] {
    [
        (0x38 << 26) | (0x32 << 18) | (1 << 14) | (1 << 13), // buffer_atomic_add, glc=1, idxen=1
        (imm(0) << 24) | (((srsrc >> 2) & 0x1F) << 16) | ((vdata & 0xFF) << 8) | (vaddr & 0xFF),
    ]
}

// Named opcode helpers.
const fn s_mov_b32(d: u32, a: u32) -> u32 { sop1(0x03, d, a) }
const fn s_mov_b64(d: u32, a: u32) -> u32 { sop1(0x04, d, a) }
const fn s_and_saveexec_b64(d: u32, a: u32) -> u32 { sop1(0x24, d, a) }
const fn s_add_u32(d: u32, a: u32, b: u32) -> u32 { sop2(0x00, d, a, b) }
const fn s_and_b64(d: u32, a: u32, b: u32) -> u32 { sop2(0x0F, d, a, b) }
const fn s_cmp_lt_u32(a: u32, b: u32) -> u32 { sopc(0x0A, a, b) }
const fn s_load_dwordx4(d: u32, base: u32, off: u32) -> [u32; 2] { smem(0x02, d, base, off) }
const fn s_buffer_load_dwordx4(d: u32, base: u32, off: u32) -> [u32; 2] { smem(0x0A, d, base, off) }

const fn v_mov_b32(d: u32, a: u32) -> u32 { vop1(0x01, d, a) }
const fn v_cvt_f32_u32(d: u32, a: u32) -> u32 { vop1(0x06, d, a) }
const fn v_cvt_u32_f32(d: u32, a: u32) -> u32 { vop1(0x07, d, a) }

const fn v_min_u32(d: u32, a: u32, b: u32) -> u32 { vop2(0x13, d, a, b) }
const fn v_max_u32(d: u32, a: u32, b: u32) -> u32 { vop2(0x14, d, a, b) }
const fn v_lshrrev_b32(d: u32, shift: u32, src: u32) -> u32 { vop2(0x16, d, shift, src) }
const fn v_lshlrev_b32(d: u32, shift: u32, src: u32) -> u32 { vop2(0x1A, d, shift, src) }
const fn v_and_b32(d: u32, a: u32, b: u32) -> u32 { vop2(0x1B, d, a, b) }
const fn v_or_b32(d: u32, a: u32, b: u32) -> u32 { vop2(0x1C, d, a, b) }
const fn v_add_nc_u32(d: u32, a: u32, b: u32) -> u32 { vop2(0x25, d, a, b) }
const fn v_sub_nc_u32(d: u32, a: u32, b: u32) -> u32 { vop2(0x26, d, a, b) }

const fn v_cmp_lt_f32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x001, sdst, a, b, 0) }
const fn v_cmp_lt_u32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x0C1, sdst, a, b, 0) }
const fn v_cmp_eq_u32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x0C2, sdst, a, b, 0) }
const fn v_cmp_le_u32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x0C3, sdst, a, b, 0) }
const fn v_cmp_gt_u32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x0C4, sdst, a, b, 0) }
const fn v_cmp_ne_u32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x0C5, sdst, a, b, 0) }
const fn v_cmp_ge_u32(sdst: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x0C6, sdst, a, b, 0) }
const fn v_cndmask_b32(d: u32, f: u32, t: u32, mask: u32) -> [u32; 2] { vop3(0x101, d, f, t, mask) }
const fn v_mul_lo_u32(d: u32, a: u32, b: u32) -> [u32; 2] { vop3(0x169, d, a, b, 0) }
const fn v_lshl_add_u32(d: u32, a: u32, shift: u32, add: u32) -> [u32; 2] {
    vop3(0x346, d, a, shift, add)
}
const fn v_bcnt_u32_b32(d: u32, bits: u32, acc: u32) -> [u32; 2] { vop3(0x364, d, bits, acc, 0) }
const fn v_lshl_or_b32(d: u32, a: u32, shift: u32, or_v: u32) -> [u32; 2] {
    vop3(0x36F, d, a, shift, or_v)
}

const fn ds_add_u32(addr: u32, data: u32, off: u16) -> [u32; 2] { ds(0x00, 0, addr, data, off) }
const fn ds_write_b32(addr: u32, data: u32, off: u16) -> [u32; 2] { ds(0x0D, 0, addr, data, off) }
const fn ds_read_b32(vdst: u32, addr: u32, off: u16) -> [u32; 2] { ds(0x36, vdst, addr, 0, off) }

struct Asm<const N: usize> {
    base: usize,
    words: [u32; N],
    len: usize,
}

impl<const N: usize> Asm<N> {
    const fn new(base: usize) -> Self {
        Self { base, words: [S_NOP; N], len: 0 }
    }
    const fn pc(&self) -> usize {
        self.base + self.len * 4
    }
    const fn w1(&mut self, w0: u32) {
        self.words[self.len] = w0;
        self.len += 1;
    }
    const fn w2(&mut self, w: [u32; 2]) {
        self.w1(w[0]);
        self.w1(w[1]);
    }
    const fn lit(&mut self, w0: u32, lit: u32) {
        self.w1(w0);
        self.w1(lit);
    }
    const fn finish(self) -> [u32; N] {
        assert!(self.len == N, "Asm word count mismatch");
        self.words
    }
}

// ---------------------------------------------------------------------------
// Stretch payloads (common across NV / AMD / Intel)
// ---------------------------------------------------------------------------

/// `0x0000..0x0018` (24B `v_nop` padding): compute lane byte offset `v17 = ((tid.y<<3)|tid.x) << 2`
/// before `0x0030` overwrites `v0, v1` with `dispatch.xy`, and zero `v19` (even-slot FP16 latch).
const PROLOGUE: [u32; 4] = {
    let mut a = Asm::<4>::new(0x0000);
    a.w2(v_lshl_or_b32(17, v(1), imm(3), v(0))); // v17 = (tid.y << 3) | tid.x
    a.w1(v_lshlrev_b32(17, imm(2), 17)); // v17 = lane << 2 (0..252)
    a.w1(v_mov_b32(19, imm(0))); // v19 = 0
    a.finish()
};

/// Mask store into `g_masks[idx][lane]` at `0x2000 + (idx << 8) + v17` (`v29` is dead at all 6 sites).
const fn build_mask_store(idx_vreg: u32) -> [u32; 4] {
    let mut a = Asm::<4>::new(0);
    a.w2(v_lshl_add_u32(29, v(idx_vreg), imm(8), v(17)));
    a.w2(ds_write_b32(29, 28, MASKS_LDS_OFF));
    a.finish()
}
const MASK_STORE_V26: [u32; 4] = build_mask_store(26);
const MASK_STORE_V27: [u32; 4] = build_mask_store(27);

/// `0x05e0..0x062c`: jump to uniform capacity-check trampoline (`0x3100`) while all 64 lanes
/// are still active in `EXEC`.
const JUMP_TO_TRAMPOLINE: [u32; 1] = [s_branch(0x05e0, TRAMPOLINE_AT)];

/// `0x0b60..0x0b8c`: Pass 1 load `v75 = g_masks[v49][lane]`.
const PASS1_MASK_LOAD: [u32; 5] = {
    let mut a = Asm::<5>::new(0x0b60);
    a.w2(v_lshl_add_u32(75, v(49), imm(8), v(17)));
    a.w2(ds_read_b32(75, 75, MASKS_LDS_OFF));
    a.w1(S_WAITCNT_LGKM0);
    a.finish()
};

/// `0x0bb4..0x0bbc`: Pass 1 cap `v18 > v52` (`count < limit`, lifting 16 -> 64/48).
const PASS1_CAP: [u32; 2] = v_cmp_gt_u32(8, v(18), v(52));

/// `0x21fc..0x2348`: Pass 1 weight store to `g_weights[v52 >> 1][lane]` (no `vcc` clobber,
/// no LDS read-modify-write; `v19` holds the even half-word for the paired odd store).
const PASS1_WEIGHT_STORE: [u32; 18] = {
    let mut a = Asm::<18>::new(0x21fc);
    a.lit(v_and_b32(81, LIT, 81), 0x0000_FFFF); // v81 &= 0xffff
    a.w1(v_lshrrev_b32(80, imm(1), 52)); // v80 = pair = count >> 1 (0..31)
    a.w1(v_and_b32(82, imm(1), 52)); // v82 = count & 1
    a.w2(v_cmp_eq_u32(2, imm(0), v(82))); // s[2:3] = is_even
    a.w2(v_cndmask_b32(19, v(19), v(81), s(2))); // if even: v19 = halfWeight
    a.w2(v_lshl_or_b32(83, v(81), imm(16), v(19))); // v83 = (halfWeight << 16) | v19
    a.w2(v_cndmask_b32(83, v(83), v(81), s(2))); // v83 = even ? halfWeight : packed
    a.w2(v_lshl_add_u32(80, v(80), imm(8), v(17))); // v80 = (pair << 8) + v17
    a.w2(ds_write_b32(80, 83, 0)); // g_weights[pair][lane] = v83
    a.w1(v_mov_b32(52, v(84))); // count = v84 (count + 1)
    let br_pc = a.pc();
    a.w1(s_branch(br_pc, 0x2348)); // skip dead v23..v30 mux tree
    a.finish()
};

/// `0x2508..0x2534`: Pass 2 load `v31 = g_masks[v21][lane]`.
const PASS2_MASK_LOAD: [u32; 5] = {
    let mut a = Asm::<5>::new(0x2508);
    a.w2(v_lshl_add_u32(31, v(21), imm(8), v(17)));
    a.w2(ds_read_b32(31, 31, MASKS_LDS_OFF));
    a.w1(S_WAITCNT_LGKM0);
    a.finish()
};

/// `0x255c..0x2564`: Pass 2 cap `v18 > v38` (`rank < limit`, lifting 16 -> 64/48).
const PASS2_CAP: [u32; 2] = v_cmp_gt_u32(2, v(18), v(38));

/// `0x25cc..0x26d8`: Pass 2 weight load from `g_weights[v38 >> 1][lane]` into `v42` (low 16b)
/// and `v38 += 1` (zero SGPR/VCC clobber; keeps `buffer_load_dwordx2` at `0x25c4` in flight).
const PASS2_WEIGHT_LOAD: [u32; 13] = {
    let mut a = Asm::<13>::new(0x25cc);
    a.w1(v_lshrrev_b32(42, imm(1), 38)); // v42 = pair = rank >> 1 (0..31)
    a.w2(v_lshl_add_u32(42, v(42), imm(8), v(17))); // v42 = (pair << 8) + v17
    a.w2(ds_read_b32(42, 42, 0)); // v42 = g_weights[pair][lane]
    a.w1(v_and_b32(43, imm(1), 38)); // v43 = rank & 1
    a.w1(v_lshlrev_b32(43, imm(4), 43)); // v43 = (rank & 1) << 4 (0 or 16)
    a.w1(v_add_nc_u32(38, imm(1), 38)); // rank += 1
    a.w1(S_WAITCNT_LGKM0); // wait only for ds_read_b32
    a.w1(v_lshrrev_b32(42, v(43), 42)); // v42 >>= shift
    a.lit(v_and_b32(42, LIT, 42), 0x0000_FFFF); // v42 &= 0xffff
    let br_pc = a.pc();
    a.w1(s_branch(br_pc, 0x26d8)); // jump to v_fma_mix_f32
    a.finish()
};

/// `0x3100..0x3278`: uniform 64-lane capacity check (Legend[FAC]'s 48/tile group-demand bound)
/// + screen-bounds / empty-tile early-out. Preserves `s[4:5]`, `s[6:7]`, `s[56:57]`, `v0..v4`,
/// `v17`, `v19`, `v21`, `v22`; produces `s[44:47]`, `s[32:35]`, and `v18 = limit` (`64` or `48`).
const TRAMPOLINE: [u32; 94] = {
    let mut a = Asm::<94>::new(TRAMPOLINE_AT);

    // 1. Load CB descriptor & screen dimensions (matching original 0x05f0..0x060c).
    //    `s_waitcnt lgkmcnt(0)` also drains all 12 prior `g_masks` LDS stores.
    a.w2(s_load_dwordx4(44, 56, 0x80)); // s[44:47] = CB desc (tableB + 0x80)
    a.w1(S_WAITCNT_LGKM0);
    a.w2(s_buffer_load_dwordx4(32, 44, 0x44)); // s[32:35] = (W, H, 1/W, 1/H)
    a.w1(S_WAITCNT_LGKM0);

    // 2. Compute tiles = (uint2(W, H) + 15) >> 4 and inside mask s[82:83].
    a.w1(v_cvt_u32_f32(23, s(32))); // v23 = uint(W)
    a.w1(v_cvt_u32_f32(24, s(33))); // v24 = uint(H)
    a.w1(v_add_nc_u32(23, imm(15), 23));
    a.w1(v_add_nc_u32(24, imm(15), 24));
    a.w1(v_lshrrev_b32(23, imm(4), 23)); // v23 = tiles_x
    a.w1(v_lshrrev_b32(24, imm(4), 24)); // v24 = tiles_y
    a.w2(v_cmp_lt_u32(82, v(0), v(23))); // s[82:83] = tile.x < tiles_x
    a.w2(v_cmp_lt_u32(0, v(1), v(24))); // s[0:1] = tile.y < tiles_y
    a.w1(s_and_b64(82, s(82), s(0))); // s[82:83] = inside
    a.w1(v_min_u32(22, imm(11), 22)); // clamp max_hi <= 11 for provable g_masks bounds

    // 3. Uniform 12-word loop accumulating per-lane `demand` (v20) over g_masks[0..11][lane].
    a.w1(v_mov_b32(20, imm(0))); // v20 = demand = 0
    a.w1(s_mov_b32(81, imm(0))); // s81 = word = 0
    let loop_demand = a.pc();
    a.w2(v_lshl_add_u32(25, s(81), imm(8), v(17))); // v25 = (word << 8) + v17
    a.w2(ds_read_b32(26, 25, MASKS_LDS_OFF)); // v26 = g_masks[word][lane]
    a.w2(v_cmp_ge_u32(0, s(81), v(21))); // word >= min_lo
    a.w2(v_cmp_le_u32(2, s(81), v(22))); // word <= max_hi
    a.w1(s_and_b64(0, s(0), s(2)));
    a.w1(s_and_b64(0, s(0), s(82))); // inside && min_lo <= word <= max_hi
    a.w1(S_WAITCNT_LGKM0);
    a.w2(v_cndmask_b32(26, imm(0), v(26), s(0))); // zero outside active range
    a.w2(v_bcnt_u32_b32(20, v(26), v(20))); // demand += countbits(bits)
    a.w1(s_add_u32(81, s(81), imm(1))); // word += 1
    a.w1(s_cmp_lt_u32(s(81), imm(12))); // word < 12
    let br_loop = a.pc();
    a.w1(s_cbranch_scc1(br_loop, loop_demand));

    // 4. Three-barrier group-demand check reusing LDS[0] before g_weights is written.
    a.w1(v_mov_b32(25, imm(0))); // v25 = LDS byte offset 0
    a.w2(v_cmp_eq_u32(0, imm(0), v(17))); // lane == 0
    a.w1(s_and_saveexec_b64(2, s(0)));
    let skip_br_idx = a.len;
    a.w1(0); // placeholder for s_cbranch_execz SKIP_ZERO
    a.w2(ds_write_b32(25, 25, 0)); // LDS[0] = 0
    a.w1(S_WAITCNT_LGKM0);
    let skip_zero = a.pc();
    a.words[skip_br_idx] = s_cbranch_execz(a.base + skip_br_idx * 4, skip_zero);
    a.w1(s_mov_b64(EXEC_LO, s(2))); // restore all 64 lanes
    a.w1(S_BARRIER); // === Barrier #1 ===

    a.w1(v_min_u32(26, imm(64), 20)); // min(demand, 64)
    a.w2(ds_add_u32(25, 26, 0)); // InterlockedAdd(LDS[0], min(demand, 64))
    a.w1(S_WAITCNT_LGKM0);
    a.w1(S_BARRIER); // === Barrier #2 ===

    a.w2(ds_read_b32(26, 25, 0)); // v26 = total group demand
    a.lit(v_and_b32(27, LIT, 0), 0xFFFF_FFF8); // v27 = groupStart.x = tile.x & ~7
    a.lit(v_and_b32(28, LIT, 1), 0xFFFF_FFF8); // v28 = groupStart.y = tile.y & ~7
    a.w1(v_max_u32(29, v(23), 27)); // saturating_sub(tiles_x, groupStart.x)
    a.w1(v_max_u32(30, v(24), 28)); // saturating_sub(tiles_y, groupStart.y)
    a.w1(v_sub_nc_u32(29, v(29), 27));
    a.w1(v_sub_nc_u32(30, v(30), 28));
    a.w1(v_min_u32(29, imm(8), 29)); // tileCount.x = min(8, ...)
    a.w1(v_min_u32(30, imm(8), 30)); // tileCount.y = min(8, ...)
    a.w2(v_mul_lo_u32(29, v(29), v(30))); // tileCount.x * tileCount.y
    a.w2(v_mul_lo_u32(29, imm(48), v(29))); // cap = 48 * tileCount.x * tileCount.y
    a.w1(S_WAITCNT_LGKM0);
    a.w2(v_cmp_le_u32(0, v(26), v(29))); // total <= cap
    a.w2(v_cndmask_b32(18, imm(48), imm(64), s(0))); // v18 = limit (64 or 48)
    a.w1(S_BARRIER); // === Barrier #3 === (all lanes finished reading LDS[0])

    // 5. Early-out: keep active tiles (`inside && demand != 0 && range != -1 && tile < W,H`).
    //    No barrier exists anywhere after this point.
    a.w2(v_lshl_or_b32(25, v(22), imm(16), v(21)));
    a.w2(v_cmp_ne_u32(0, NEG1, v(25)));
    a.w2(v_cmp_ne_u32(2, imm(0), v(20))); // demand != 0
    a.w1(s_and_b64(0, s(0), s(2)));
    a.w1(s_and_b64(0, s(0), s(82))); // && inside
    a.w1(v_cvt_f32_u32(23, v(0)));
    a.w1(v_cvt_f32_u32(24, v(1)));
    a.w2(v_cmp_lt_f32(2, v(23), s(32))); // float(tile.x) < screenW
    a.w1(s_and_b64(0, s(0), s(2)));
    a.w2(v_cmp_lt_f32(2, v(24), s(33))); // float(tile.y) < screenH
    a.w1(s_and_b64(0, s(0), s(2)));
    a.w1(s_and_saveexec_b64(0, s(0)));
    let br_exit = a.pc();
    a.w1(s_cbranch_execz(br_exit, 0x3048)); // exit -> s_endpgm
    let br_resume = a.pc();
    a.w1(s_branch(br_resume, 0x062c)); // resume Pass 1 setup
    a.finish()
};

const fn patch(from: usize, to: usize, words: &'static [u32]) -> Code {
    Code {
        len: CODE_LEN,
        fnv: CODE_FNV,
        from,
        to,
        words,
        every_host: true,
    }
}

/// Common 64-light LDS + 3-barrier capacity-check stretches (all targets: NV, AMD, Intel).
const COMMON_RULES: &[Code] = &[
    patch(0x0000, 0x0018, &PROLOGUE),
    // Six unrolled mask stores (`v_movreld_b32 v5, v28` -> `g_masks[idx][lane]` in LDS).
    patch(0x0168, 0x0184, &MASK_STORE_V26),
    patch(0x0230, 0x024c, &MASK_STORE_V27),
    patch(0x02f8, 0x0314, &MASK_STORE_V26),
    patch(0x03c0, 0x03dc, &MASK_STORE_V27),
    patch(0x0488, 0x04a4, &MASK_STORE_V26),
    patch(0x0550, 0x056c, &MASK_STORE_V27),
    // Early-out -> uniform 3-barrier capacity-check trampoline at 0x3100.
    patch(0x05e0, 0x062c, &JUMP_TO_TRAMPOLINE),
    // Pass 1: mask load from LDS, `v18` (64/48) cap, dead `v23..v29` shifts cleared, weight store.
    patch(0x0b60, 0x0b8c, &PASS1_MASK_LOAD),
    patch(0x0bb4, 0x0bbc, &PASS1_CAP),
    patch(0x21bc, 0x21cc, &[]), // clear dead v23..v26 shifts
    patch(0x21d4, 0x21e0, &[]), // clear dead v52==7 cmp & v29 shift
    patch(0x21fc, 0x2348, &PASS1_WEIGHT_STORE),
    // Pass 2: mask load from LDS, `v18` (64/48) cap, dead `v23..v24` shifts cleared, weight load.
    patch(0x2508, 0x2534, &PASS2_MASK_LOAD),
    patch(0x255c, 0x2564, &PASS2_CAP),
    patch(0x25a8, 0x25b0, &[]), // clear dead v23..v24 shifts
    patch(0x25cc, 0x26d8, &PASS2_WEIGHT_LOAD),
    // Appended uniform capacity-check trampoline (`0x3100..0x3278`).
    patch(TRAMPOLINE_AT, TRAMPOLINE_AT + TRAMPOLINE.len() * 4, &TRAMPOLINE),
];

// ---------------------------------------------------------------------------
// Intel `Wave=NONE` (`host_intel_wave_none()`) per-lane queue reservations
// ---------------------------------------------------------------------------
// Replaces the 7 wave-compacted epilogue queue pushes (`0x2980..0x2ec0`) with
// direct per-lane `buffer_atomic_add` (matching the `.hlsl` replacement), so
// Intel Arc lowers with `WaveSize = None` (`SIMD16`/`SIMD32`) and 0 epilogue
// barriers (`144 -> 3` total barriers). NV/AMD keep the native Wave32/Wave64
// compacted queue pushes under `Rule::LocalWaves` (32x/64x fewer global atomics
// and 0 epilogue barriers).

const INTEL_Q1: [u32; 15] = {
    let mut a = Asm::<15>::new(0x2980);
    a.w1(v_mov_b32(40, imm(4)));
    a.w1(v_mov_b32(41, imm(12)));
    a.w2(mubuf_atomic_add(40, 41, 40)); // v40 = atomic_add(counters[12], 4)
    a.w2(v_lshl_or_b32(39, v(39), imm(22), v(33)));
    a.lit(v_or_b32(41, LIT, 39), 0x8000_0000);
    a.lit(v_or_b32(42, LIT, 39), 0x8000_0001);
    a.lit(v_or_b32(43, LIT, 39), 0x8000_0800);
    a.lit(v_or_b32(39, LIT, 39), 0x8000_0801);
    a.w1(S_WAITCNT_VM0);
    a.finish()
};

const INTEL_Q2: [u32; 5] = {
    let mut a = Asm::<5>::new(0x2a88);
    a.w1(v_mov_b32(43, imm(4)));
    a.w1(v_mov_b32(44, imm(12)));
    a.w2(mubuf_atomic_add(43, 44, 40)); // v43 = atomic_add(counters[12], 4)
    a.w1(S_WAITCNT_VM0);
    a.finish()
};

const INTEL_Q3: [u32; 7] = {
    let mut a = Asm::<7>::new(0x2b20);
    a.w2(s_load_dwordx4(0, 56, 0x2c0));
    a.w1(v_mov_b32(43, imm(4)));
    a.w1(v_mov_b32(44, imm(11)));
    a.w2(mubuf_atomic_add(43, 44, 40)); // v43 = atomic_add(counters[11], 4)
    a.w1(S_WAITCNT_VM0);
    a.finish()
};

const INTEL_Q4: [u32; 9] = {
    let mut a = Asm::<9>::new(0x2c20);
    a.w2(s_load_dwordx4(0, 56, 0x2a0));
    a.w1(v_mov_b32(40, imm(1)));
    a.w1(v_mov_b32(41, imm(7)));
    a.w2(mubuf_atomic_add(40, 41, 40)); // v40 = atomic_add(counters[7], 1)
    a.w2(v_lshl_or_b32(39, v(39), imm(22), v(33)));
    a.w1(S_WAITCNT_VM0);
    a.finish()
};

const INTEL_Q5: [u32; 11] = {
    let mut a = Asm::<11>::new(0x2cb8);
    a.w2(s_load_dwordx4(0, 56, 0x220));
    a.w1(v_mov_b32(40, imm(2)));
    a.w1(v_mov_b32(41, imm(8)));
    a.w2(mubuf_atomic_add(40, 41, 40)); // v40 = atomic_add(counters[8], 2)
    a.w2(v_lshl_or_b32(39, v(39), imm(22), v(33)));
    a.lit(v_or_b32(41, LIT, 39), 0x0000_0800);
    a.w1(S_WAITCNT_VM0);
    a.finish()
};

const fn build_intel_q4w(base: usize, table_off: u32, queue_idx: u32) -> [u32; 14] {
    let mut a = Asm::<14>::new(base);
    a.w2(s_load_dwordx4(0, 56, table_off));
    a.w1(v_mov_b32(40, imm(4)));
    a.w1(v_mov_b32(41, imm(queue_idx)));
    a.w2(mubuf_atomic_add(40, 41, 40)); // v40 = atomic_add(counters[queue_idx], 4)
    a.w2(v_lshl_or_b32(39, v(39), imm(22), v(33)));
    a.w1(v_or_b32(41, imm(1), 39));
    a.lit(v_or_b32(42, LIT, 39), 0x0000_0800);
    a.lit(v_or_b32(43, LIT, 39), 0x0000_0801);
    a.w1(S_WAITCNT_VM0);
    a.finish()
}

const INTEL_Q6: [u32; 14] = build_intel_q4w(0x2d68, 0x280, 9);
const INTEL_Q7: [u32; 14] = build_intel_q4w(0x2e38, 0x240, 10);

const INTEL_QUEUE_RULES: &[Code] = &[
    patch(0x2980, 0x2a0c, &INTEL_Q1),
    patch(0x2a88, 0x2aec, &INTEL_Q2),
    patch(0x2b20, 0x2b8c, &INTEL_Q3),
    patch(0x2c20, 0x2c90, &INTEL_Q4),
    patch(0x2cb8, 0x2d34, &INTEL_Q5),
    patch(0x2d68, 0x2df0, &INTEL_Q6),
    patch(0x2e38, 0x2ec0, &INTEL_Q7),
];

// ---------------------------------------------------------------------------
// Public hooks wired into `emit/by_hash.rs`
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn enabled() -> bool {
    big5::big5_rule_fix_enabled()
}

pub(super) fn code_rules() -> &'static [Code] {
    if enabled() { COMMON_RULES } else { &[] }
}

pub(super) fn intel_queue_rules() -> &'static [Code] {
    if enabled() && crate::emit::lower::host_intel_wave_none() {
        INTEL_QUEUE_RULES
    } else {
        &[]
    }
}

pub(super) fn lds_bytes(len: usize, fnv: u64) -> Option<u32> {
    (enabled() && len == CODE_LEN && fnv == CODE_FNV).then_some(LDS_BYTES)
}

pub(super) fn own_barriers(h: u64) -> Option<u32> {
    (enabled() && h == HASH).then_some(LDS_DWORDS)
}

pub(super) fn rule_override(h: u64) -> Option<Rule> {
    (enabled() && h == HASH).then_some(Rule::LocalWaves)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::decode;

    fn decode_stretch(base: usize, words: &[u32]) -> Vec<String> {
        let mut bytes = vec![0u8; base + words.len() * 4 + 4];
        for (i, &w) in words.iter().enumerate() {
            bytes[base + i * 4..][..4].copy_from_slice(&w.to_le_bytes());
        }
        // Append s_endpgm so decode terminates cleanly on straight-line stretches.
        let end = base + words.len() * 4;
        bytes[end..end + 4].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        // Verify every instruction from `base` decodes cleanly via instruction bytes.
        let slice = &bytes[base..];
        let insts = decode(slice).expect("stretch must decode cleanly");
        insts.iter().map(|i| i.text(true)).collect()
    }

    #[test]
    fn stretches_fit_non_overlapping_and_decode_cleanly() {
        for table in [COMMON_RULES, INTEL_QUEUE_RULES] {
            for r in table {
                assert_eq!(r.len, CODE_LEN);
                assert_eq!(r.fnv, CODE_FNV);
                assert!(r.from < r.to, "empty stretch at {:#x}", r.from);
                assert!(
                    r.words.len() * 4 <= r.to - r.from,
                    "stretch {:#x}..{:#x} overflows by {} bytes",
                    r.from,
                    r.to,
                    r.words.len() * 4 - (r.to - r.from)
                );
            }
            for w in table.windows(2) {
                assert!(
                    w[0].to <= w[1].from,
                    "overlapping stretches {:#x}..{:#x} and {:#x}..{:#x}",
                    w[0].from,
                    w[0].to,
                    w[1].from,
                    w[1].to
                );
            }
        }
        // Decode straight-line stretches individually and verify key mnemonics.
        let pro = decode_stretch(0, &PROLOGUE);
        assert!(pro[0].contains("v_lshl_or_b32 v17, v1, 3, v0"), "{pro:?}");
        assert!(pro[1].contains("v_lshlrev_b32 v17, 2, v17"), "{pro:?}");
        assert!(pro[2].contains("v_mov_b32 v19, 0"), "{pro:?}");

        let ms26 = decode_stretch(0, &MASK_STORE_V26);
        assert!(ms26[0].contains("v_lshl_add_u32 v29, v26, 8, v17"), "{ms26:?}");
        assert!(ms26[1].contains("ds_write_b32 v29, v28 offset:8192"), "{ms26:?}");

        let p1cap = decode_stretch(0, &PASS1_CAP);
        assert!(p1cap[0].contains("v_cmp_gt_u32 s[8:9], v18, v52"), "{p1cap:?}");

        let p2cap = decode_stretch(0, &PASS2_CAP);
        assert!(p2cap[0].contains("v_cmp_gt_u32 s[2:3], v18, v38"), "{p2cap:?}");

        let iq1 = decode_stretch(0, &INTEL_Q1);
        assert!(
            iq1.iter().any(|l| l.contains("buffer_atomic_add v40, v41, s[40:43], 0 idxen glc")),
            "{iq1:?}"
        );
    }
}
