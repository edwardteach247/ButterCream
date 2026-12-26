//! Pure-Rust GFX10 structural rewrite for `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`).
//!
//! Why the retail console program bloats on Wave32 hosts (111,608 B DXIL, 14,987 insts,
//! 17 barriers, 1,024 B LDS, 95 texture samples):
//! 1. The retail binary duplicates the entire shadow evaluation body verbatim across two
//!    material-flag paths (`0x1084..0x46ec` Path A and `0x4708..0x7d74` Path B).
//! 2. Inside each copy, the 12-tap PCSS blocker search + 12 penumbra rings (`0x1db8..0x255c`)
//!    and the 12-step contact-shadow march (Mode 0 + Mode 1, `0x3100..0x468c`) are completely
//!    unrolled (95 texture samples total).
//! 3. Four cross-lane sites (`0x0034..0x010c` tile readfirstlane, `0x25d8` redundant
//!    `v_readfirstlane_b32` of uniform `s53`, `0x3f88` Mode 1 `s_bcnt1_i32_b64` probe exchange,
//!    and `0x7d9c..0x7e68` epilogue PCSS tile-mark) sit behind `s_cbranch_execz`, forcing
//!    `emit` onto `ir::without_skips` (`STRIPPED_GONE`) with 17 barriers and 1,024 B LDS.
//!
//! This module rewrites `(len = 32512, fnv = 0x9100_dd4c_7737_4d21)` directly in GFX10 machine
//! code (before `gfx10::decode` / `ir::build`), keeping ~80% of the unique shading math verbatim
//! while:
//! - Eliminating all cross-lane instructions (0 wave ops, works on `nv_w32`, `amd_w32`,
//!   `amd_w64`, and `intel_w32` with `LARP_INTEL_WAVE_NONE=1`);
//! - Unifying Path A and Path B into a single body (`is_path_b = (v17 & 0x490) != 0`);
//! - Folding the 9-bit wide-tile reader (`wide_tiles.rs`), 27-branch `MAT_FLAGS` tree, 12-tap
//!   PCSS blocker + ring loops (0-ULP exact), and 12-step contact-shadow march into structured
//!   scalar-counted loops (16 total texture samples);
//! - Using a strict 3-phase 36-byte (9-dword) LDS layout (`wave_flags[0..7]` for 4 console
//!   waves x 2 paths, `tile_mark = lds[8]`) separated by exactly 2 top-level `s_barrier`s:
//!     * Phase 0 (before Barrier 1): single `ds_write_b32` zeroing `lds[0..8]`
//!     * Phase 1 (Barrier 1..Barrier 2): `ds_or_b32` atomics only (`lds[8]` + `lds[wave_slot]`)
//!     * Phase 2 (after Barrier 2): `ds_read_b32` only (Mode 1 tail + `gi == 0` tile mark)
//!   so `lower::lds_wave_ordered` needs 0 extra fences on every host profile.

use std::collections::HashMap;

use crate::gfx10::{Encoding, Instruction};

/// Retail GFX10 code length and FNV-1a key of `191ecaed66eea3b1`.
pub(super) const CODE_LEN: usize = 32_512;
pub(super) const CODE_FNV: u64 = 0x9100_dd4c_7737_4d21;

/// 9 dwords = 36 bytes: `lds[0..3]` Path A wave flags, `lds[4..7]` Path B wave flags,
/// `lds[8]` threadgroup PCSS tile-mark flag.
pub(super) const LDS_BYTES: u32 = 36;

/// Distinct `by_hash::rules_for` cache-key tag for this rewrite.
const DIGEST_TAG: u64 = 0x5733_3139_3145_0001;
const DIGEST_VERSION: u64 = 1;

#[inline]
pub(super) fn matches(code: &[u8]) -> bool {
    code.len() == CODE_LEN && super::code_key(code) == CODE_FNV
}

pub(super) fn lds_bytes(code: &[u8]) -> Option<u32> {
    matches(code).then_some(LDS_BYTES)
}

pub(super) fn feed_digest(f: &mut super::Feed, program: Option<&crate::NativeProgram>) -> bool {
    let Some(p) = program else {
        return false;
    };
    if !matches(&p.code) {
        return false;
    }
    f.u64(DIGEST_TAG);
    f.u64(DIGEST_VERSION);
    true
}

/// Rewrites `191ecaed66eea3b1`'s GFX10 code in place; returns `true` when applied.
pub(super) fn rewrite(code: &mut Vec<u8>) -> bool {
    if !matches(code) {
        return false;
    }
    let rewritten = build_rewritten(code);
    *code = rewritten;
    true
}

// ---------------------------------------------------------------------------
// Exact constant tables verified against retail `191ecaed66eea3b1` GFX10 code
// ---------------------------------------------------------------------------

/// 17 non-zero output bits of `MAT_FLAGS[0..31]` (`0x03e0..0x05ec`).
/// Bit `i` of `mask` is the value of output bit `bit_pos` for material index `i`.
const MAT_FLAG_BIT_MASKS: [(u8, u32); 17] = [
    (0, 0x0003_e002),
    (1, 0x0071_0008),
    (2, 0x000c_2004),
    (3, 0x001c_0080),
    (4, 0x0800_0020),
    (5, 0x2068_0000),
    (6, 0x0180_0010),
    (7, 0x0000_0040),
    (9, 0x02c0_0200),
    (10, 0x0060_0000),
    (12, 0x0c02_0100),
    (13, 0x2000_0000),
    (14, 0x0000_0400),
    (15, 0x0300_d800),
    (16, 0x0000_9000),
    (17, 0x0c00_0000),
    (18, 0x1000_0000),
];

/// 12-tap PCSS spiral radii (`0x1df4..0x22d8`); weights `1.0 - r` match retail to 0 ULP.
const PCSS_RADII: [u32; 12] = [
    0x3d35_04f3,
    0x3dc2_beed,
    0x3e21_4c66,
    0x3e6b_26a9,
    0x3e9e_debe,
    0x3ecc_1ca0,
    0x3efc_fb72,
    0x3f18_9d5f,
    0x3f34_52f1,
    0x3f51_8867,
    0x3f70_2af7,
    0x3f88_152f,
];

/// 12-tap PCSS cos/sin magnitudes & 12-bit tap masks (`0x1db8..0x22d8`).
const PCSS_COS15: u32 = 0x3f77_46ea;
const PCSS_SIN15: u32 = 0x3e84_83ef;
const PCSS_COS45: u32 = 0x3f35_04f1;
const PCSS_MASK_IS_COS15: u32 = 0x861;
const PCSS_MASK_IS_COS45: u32 = 0x492;
const PCSS_MASK_COS_NEG: u32 = 0x4ad;
const PCSS_MASK_SIN_NEG: u32 = 0x56a;

/// 12-tap PCSS penumbra annulus upper bounds (`0x23a8..0x252c`).
/// Lower bound `k` is `-ring_hi[k-1]` (`xor 0x8000_0000`) starting from `PCSS_RING_NEG_LO0`.
const PCSS_RING_NEG_LO0: u32 = 0xba80_0000;
const PCSS_RING_HI: [u32; 12] = [
    0x3aff_ffff,
    0x3c14_25ee,
    0x3ccb_425e,
    0x3d58_0000,
    0x3dc5_2f69,
    0x3e22_bda2,
    0x3e79_ffff,
    0x3eb5_f683,
    0x3efe_097c,
    0x3f2b_8001,
    0x3f61_5096,
    0x3f90_ad07,
];

// ---------------------------------------------------------------------------
// Minimal GFX10 assembler + CFG relocator
// ---------------------------------------------------------------------------

// Scalar/VALU operand codes
const S_VCC: u32 = 106;
const S_NULL: u32 = 125;
const S_EXEC: u32 = 126;
const K_ZERO: u32 = 128;
const K_NEG1: u32 = 193;
const K_ONE: u32 = 242;
const K_NEG_ONE: u32 = 243;
const K_LIT: u32 = 255;

#[inline]
const fn k_int(n: u32) -> u32 {
    debug_assert!(n <= 64);
    128 + n
}

#[inline]
const fn v_op(v: u8) -> u32 {
    256 + v as u32
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Label(usize);

enum Reloc {
    Label(Label),
    Orig(usize),
}

struct Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    orig_to_new: HashMap<usize, usize>,
    ext_targets: HashMap<usize, Label>,
    fixups: Vec<(usize, Reloc)>,
}

impl Asm {
    fn new() -> Self {
        Self {
            words: Vec::with_capacity(4096),
            labels: Vec::new(),
            orig_to_new: HashMap::with_capacity(2048),
            ext_targets: HashMap::new(),
            fixups: Vec::with_capacity(128),
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.words.len() * 4
    }

    fn label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    fn bind(&mut self, l: Label) {
        assert!(self.labels[l.0].is_none(), "label {} bound twice", l.0);
        self.labels[l.0] = Some(self.pos());
    }

    fn redirect_orig(&mut self, orig_target: usize, to: Label) {
        self.ext_targets.insert(orig_target, to);
    }

    #[inline]
    fn w(&mut self, word: u32) {
        self.words.push(word);
    }

    // ---- SOPP ----
    fn sopp(&mut self, op: u32, imm: u16) {
        self.w(0xBF80_0000 | (op << 16) | u32::from(imm));
    }

    fn s_endpgm(&mut self) {
        self.sopp(0x01, 0);
    }

    fn s_barrier(&mut self) {
        self.sopp(0x0a, 0);
    }

    fn s_waitcnt_lgkm0(&mut self) {
        self.sopp(0x0c, 0xc07f);
    }

    fn s_waitcnt_vm0(&mut self) {
        self.sopp(0x0c, 0x3f70);
    }

    fn branch_to(&mut self, op: u32, target: Reloc) {
        let idx = self.words.len();
        self.w(0xBF80_0000 | (op << 16));
        self.fixups.push((idx, target));
    }

    fn s_cbranch_scc1(&mut self, l: Label) {
        self.branch_to(0x05, Reloc::Label(l));
    }

    fn s_cbranch_execz(&mut self, l: Label) {
        self.branch_to(0x08, Reloc::Label(l));
    }

    // ---- SOP1 ----
    fn sop1(&mut self, op: u32, sdst: u32, ssrc0: u32, lit: Option<u32>) {
        self.w(0xBE80_0000 | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (ssrc0 & 0xFF));
        if let Some(v) = lit {
            debug_assert_eq!(ssrc0, K_LIT);
            self.w(v);
        }
    }

    fn s_mov_b32(&mut self, sdst: u32, ssrc0: u32) {
        self.sop1(0x03, sdst, ssrc0, None);
    }

    fn s_mov_b32_lit(&mut self, sdst: u32, lit: u32) {
        self.sop1(0x03, sdst, K_LIT, Some(lit));
    }

    fn s_mov_b64(&mut self, sdst: u32, ssrc0: u32) {
        self.sop1(0x04, sdst, ssrc0, None);
    }

    fn s_brev_b32(&mut self, sdst: u32, ssrc0: u32) {
        self.sop1(0x0b, sdst, ssrc0, None);
    }

    fn s_and_saveexec_b64(&mut self, sdst: u32, ssrc0: u32) {
        self.sop1(0x24, sdst, ssrc0, None);
    }

    // ---- SOPK ----
    fn s_movk_i32(&mut self, sdst: u32, imm: u16) {
        self.w(0xB000_0000 | ((sdst & 0x7F) << 16) | u32::from(imm));
    }

    // ---- SOP2 ----
    fn sop2(&mut self, op: u32, sdst: u32, ssrc0: u32, ssrc1: u32, lit: Option<u32>) {
        self.w(
            0x8000_0000
                | ((op & 0x7F) << 23)
                | ((sdst & 0x7F) << 16)
                | ((ssrc1 & 0xFF) << 8)
                | (ssrc0 & 0xFF),
        );
        if let Some(v) = lit {
            debug_assert!(ssrc0 == K_LIT || ssrc1 == K_LIT);
            debug_assert!(!(ssrc0 == K_LIT && ssrc1 == K_LIT));
            self.w(v);
        }
    }

    fn s_add_u32(&mut self, d: u32, a: u32, b: u32) {
        self.sop2(0x00, d, a, b, None);
    }

    fn s_add_i32(&mut self, d: u32, a: u32, b: u32) {
        self.sop2(0x02, d, a, b, None);
    }

    fn s_cselect_b32_lit0(&mut self, d: u32, lit_true: u32, false_src: u32) {
        self.sop2(0x0a, d, K_LIT, false_src, Some(lit_true));
    }

    fn s_and_b64(&mut self, d: u32, a: u32, b: u32) {
        self.sop2(0x0f, d, a, b, None);
    }

    fn s_or_b64(&mut self, d: u32, a: u32, b: u32) {
        self.sop2(0x11, d, a, b, None);
    }

    fn s_xor_b32(&mut self, d: u32, a: u32, b: u32) {
        self.sop2(0x12, d, a, b, None);
    }

    fn s_xor_b32_lit1(&mut self, d: u32, a: u32, lit: u32) {
        self.sop2(0x12, d, a, K_LIT, Some(lit));
    }

    fn s_lshl_b32(&mut self, d: u32, a: u32, b: u32) {
        self.sop2(0x1e, d, a, b, None);
    }

    fn s_bfe_u32_lit(&mut self, d: u32, a: u32, packed: u32) {
        self.sop2(0x27, d, a, K_LIT, Some(packed));
    }

    // ---- SOPC ----
    fn sopc(&mut self, op: u32, ssrc0: u32, ssrc1: u32, lit: Option<u32>) {
        self.w(0xBF00_0000 | ((op & 0x7F) << 16) | ((ssrc1 & 0xFF) << 8) | (ssrc0 & 0xFF));
        if let Some(v) = lit {
            debug_assert!(ssrc0 == K_LIT || ssrc1 == K_LIT);
            self.w(v);
        }
    }

    fn s_cmp_eq_u32(&mut self, a: u32, b: u32) {
        self.sopc(0x06, a, b, None);
    }

    fn s_cmp_lt_u32(&mut self, a: u32, b: u32) {
        self.sopc(0x0a, a, b, None);
    }

    fn s_bitcmp1_b32_lit0(&mut self, mask_lit: u32, bit_reg: u32) {
        self.sopc(0x0d, K_LIT, bit_reg, Some(mask_lit));
    }

    // ---- SMEM ----
    fn smem(&mut self, op: u32, sdata: u32, sbase: u32, offset: u32, soffset: u32) {
        debug_assert_eq!(sbase & 1, 0);
        self.w(0xF400_0000 | ((op & 0xFF) << 18) | ((sdata & 0x7F) << 6) | ((sbase >> 1) & 0x3F));
        self.w(((soffset & 0x7F) << 25) | (offset & 0x1F_FFFF));
    }

    fn s_load_dwordx4(&mut self, sdata: u32, sbase: u32, offset: u32) {
        self.smem(0x02, sdata, sbase, offset, S_NULL);
    }

    fn s_load_dwordx8(&mut self, sdata: u32, sbase: u32, offset: u32) {
        self.smem(0x03, sdata, sbase, offset, S_NULL);
    }

    fn s_load_dwordx8_soff(&mut self, sdata: u32, sbase: u32, soffset: u32) {
        self.smem(0x03, sdata, sbase, 0, soffset);
    }

    fn s_buffer_load_dword(&mut self, sdata: u32, sbase: u32, offset: u32) {
        self.smem(0x08, sdata, sbase, offset, S_NULL);
    }

    fn s_buffer_load_dword_soff(&mut self, sdata: u32, sbase: u32, soffset: u32) {
        self.smem(0x08, sdata, sbase, 0, soffset);
    }

    fn s_buffer_load_dwordx4(&mut self, sdata: u32, sbase: u32, offset: u32) {
        self.smem(0x0a, sdata, sbase, offset, S_NULL);
    }

    // ---- VOP1 ----
    fn vop1(&mut self, op: u32, vdst: u8, src0: u32, lit: Option<u32>) {
        self.w(0x7E00_0000 | (u32::from(vdst) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF));
        if let Some(v) = lit {
            debug_assert_eq!(src0, K_LIT);
            self.w(v);
        }
    }

    fn v_mov_b32(&mut self, vdst: u8, src0: u32) {
        self.vop1(0x01, vdst, src0, None);
    }

    fn v_cvt_f32_u32(&mut self, vdst: u8, src0: u32) {
        self.vop1(0x06, vdst, src0, None);
    }

    fn v_cvt_u32_f32(&mut self, vdst: u8, src0: u32) {
        self.vop1(0x07, vdst, src0, None);
    }

    fn v_cvt_i32_f32(&mut self, vdst: u8, src0: u32) {
        self.vop1(0x08, vdst, src0, None);
    }

    fn v_rcp_f32(&mut self, vdst: u8, src0: u32) {
        self.vop1(0x2a, vdst, src0, None);
    }

    fn v_sqrt_f32(&mut self, vdst: u8, src0: u32) {
        self.vop1(0x33, vdst, src0, None);
    }

    // ---- VOP2 ----
    fn vop2(&mut self, op: u32, vdst: u8, src0: u32, vsrc1: u8, lit: Option<u32>) {
        self.w(
            ((op & 0x3F) << 25)
                | (u32::from(vdst) << 17)
                | (u32::from(vsrc1) << 9)
                | (src0 & 0x1FF),
        );
        if let Some(v) = lit {
            debug_assert_eq!(src0, K_LIT);
            self.w(v);
        }
    }

    fn v_cndmask_b32_vcc(&mut self, d: u8, f_src0: u32, t_vsrc1: u8) {
        self.vop2(0x01, d, f_src0, t_vsrc1, None);
    }

    fn v_add_f32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x03, d, a, b, None);
    }

    fn v_add_f32_lit(&mut self, d: u8, lit: u32, b: u8) {
        self.vop2(0x03, d, K_LIT, b, Some(lit));
    }

    fn v_sub_f32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x04, d, a, b, None);
    }

    fn v_mul_legacy_f32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x07, d, a, b, None);
    }

    fn v_mul_f32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x08, d, a, b, None);
    }

    fn v_min_f32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x0f, d, a, b, None);
    }

    fn v_lshrrev_b32(&mut self, d: u8, sh: u32, v: u8) {
        self.vop2(0x16, d, sh, v, None);
    }

    fn v_lshlrev_b32(&mut self, d: u8, sh: u32, v: u8) {
        self.vop2(0x1a, d, sh, v, None);
    }

    fn v_and_b32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x1b, d, a, b, None);
    }

    fn v_and_b32_lit(&mut self, d: u8, lit: u32, b: u8) {
        self.vop2(0x1b, d, K_LIT, b, Some(lit));
    }

    fn v_or_b32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x1c, d, a, b, None);
    }

    fn v_or_b32_lit(&mut self, d: u8, lit: u32, b: u8) {
        self.vop2(0x1c, d, K_LIT, b, Some(lit));
    }

    fn v_add_nc_u32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x25, d, a, b, None);
    }

    fn v_fmac_f32(&mut self, d: u8, a: u32, b: u8) {
        self.vop2(0x2b, d, a, b, None);
    }

    // ---- VOPC (dst = vcc) ----
    fn vopc(&mut self, op: u32, src0: u32, vsrc1: u8) {
        self.w(0x7C00_0000 | ((op & 0xFF) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF));
    }

    fn v_cmp_lt_f32_vcc(&mut self, a: u32, b: u8) {
        self.vopc(0x01, a, b);
    }

    fn v_cmp_le_f32_vcc(&mut self, a: u32, b: u8) {
        self.vopc(0x03, a, b);
    }

    fn v_cmp_gt_f32_vcc(&mut self, a: u32, b: u8) {
        self.vopc(0x04, a, b);
    }

    fn v_cmp_eq_u32_vcc(&mut self, a: u32, b: u8) {
        self.vopc(0xc2, a, b);
    }

    fn v_cmp_gt_u32_vcc(&mut self, a: u32, b: u8) {
        self.vopc(0xc4, a, b);
    }

    fn v_cmp_ne_u32_vcc(&mut self, a: u32, b: u8) {
        self.vopc(0xc5, a, b);
    }

    // ---- VOP3 ----
    #[allow(clippy::too_many_arguments)]
    fn vop3(
        &mut self,
        op: u32,
        dst: u32,
        src0: u32,
        src1: u32,
        src2: u32,
        abs: u32,
        neg: u32,
        clamp: bool,
        lit: Option<u32>,
    ) {
        self.w(
            0xD400_0000
                | ((op & 0x3FF) << 16)
                | (u32::from(clamp) << 15)
                | ((abs & 7) << 8)
                | (dst & 0xFF),
        );
        self.w(
            ((neg & 7) << 29)
                | ((src2 & 0x1FF) << 18)
                | ((src1 & 0x1FF) << 9)
                | (src0 & 0x1FF),
        );
        if let Some(v) = lit {
            debug_assert!(src0 == K_LIT || src1 == K_LIT || src2 == K_LIT);
            self.w(v);
        }
    }

    fn v_cmp_lt_f32_sdst(&mut self, sdst: u32, a: u32, b: u32, abs: u32) {
        self.vop3(0x001, sdst, a, b, 0, abs, 0, false, None);
    }

    fn v_cmp_gt_f32_sdst(&mut self, sdst: u32, a: u32, b: u32) {
        self.vop3(0x004, sdst, a, b, 0, 0, 0, false, None);
    }

    fn v_cmp_eq_u32_sdst(&mut self, sdst: u32, a: u32, b: u32) {
        self.vop3(0x0c2, sdst, a, b, 0, 0, 0, false, None);
    }

    fn v_cmp_ne_u32_sdst(&mut self, sdst: u32, a: u32, b: u32) {
        self.vop3(0x0c5, sdst, a, b, 0, 0, 0, false, None);
    }

    fn v_cndmask_b32(&mut self, d: u8, f_src: u32, t_src: u32, cond_sgpr: u32) {
        self.vop3(0x101, u32::from(d), f_src, t_src, cond_sgpr, 0, 0, false, None);
    }

    fn v_add_f32_vop3(&mut self, d: u8, a: u32, b: u32, clamp: bool) {
        self.vop3(0x103, u32::from(d), a, b, 0, 0, 0, clamp, None);
    }

    fn v_sub_f32_vop3(&mut self, d: u8, a: u32, b: u32) {
        self.vop3(0x104, u32::from(d), a, b, 0, 0, 0, false, None);
    }

    fn v_mul_legacy_f32_clamp(&mut self, d: u8, a: u32, b: u32) {
        self.vop3(0x107, u32::from(d), a, b, 0, 0, 0, true, None);
    }

    fn v_bfe_u32(&mut self, d: u8, src0: u32, off: u32, width: u32, lit: Option<u32>) {
        self.vop3(0x148, u32::from(d), src0, off, width, 0, 0, false, lit);
    }

    fn v_fma_f32(&mut self, d: u8, a: u32, b: u32, c: u32, neg: u32, clamp: bool) {
        self.vop3(0x14b, u32::from(d), a, b, c, 0, neg, clamp, None);
    }

    fn v_mul_lo_u32(&mut self, d: u8, a: u32, b: u32) {
        self.vop3(0x169, u32::from(d), a, b, 0, 0, 0, false, None);
    }

    fn v_lshl_or_b32(&mut self, d: u8, a: u32, sh: u32, or_v: u32) {
        self.vop3(0x36f, u32::from(d), a, sh, or_v, 0, 0, false, None);
    }

    // ---- DS (LDS) ----
    fn ds_write_b32(&mut self, addr: u8, data: u8, offset0: u8) {
        self.w(0xD800_0000 | (0x0d << 18) | u32::from(offset0));
        self.w((u32::from(data) << 8) | u32::from(addr));
    }

    fn ds_or_b32(&mut self, addr: u8, data: u8, offset0: u8) {
        self.w(0xD800_0000 | (0x0a << 18) | u32::from(offset0));
        self.w((u32::from(data) << 8) | u32::from(addr));
    }

    fn ds_read_b32(&mut self, vdst: u8, addr: u8, offset0: u8) {
        self.w(0xD800_0000 | (0x36 << 18) | u32::from(offset0));
        self.w((u32::from(vdst) << 24) | u32::from(addr));
    }

    // ---- MUBUF ----
    fn buffer_load_format_x(&mut self, vdata: u8, vaddr: u8, srsrc: u32) {
        debug_assert_eq!(srsrc & 3, 0);
        self.w(0xE000_2000); // op=0x00, idxen=1
        self.w((K_ZERO << 24) | ((srsrc >> 2) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr));
    }

    fn buffer_store_format_xyzw(&mut self, vdata: u8, vaddr: u8, srsrc: u32) {
        debug_assert_eq!(srsrc & 3, 0);
        self.w(0xE000_2000 | (0x07 << 18)); // op=0x07, idxen=1
        self.w((K_ZERO << 24) | ((srsrc >> 2) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr));
    }

    // ---- MIMG (contiguous non-NSA 2D dim=1) ----
    fn image_sample_lz_2d_x(&mut self, vdata: u8, vaddr: u8, srsrc: u32, ssamp: u32) {
        debug_assert_eq!(srsrc & 3, 0);
        debug_assert_eq!(ssamp & 3, 0);
        // op=0x27 (image_sample_lz), dmask=0x1, dim=1, unorm=0, nsa=0
        self.w(0xF000_0000 | (0x27 << 18) | (0x1 << 8) | (1 << 3));
        self.w(
            ((ssamp >> 2) << 21)
                | ((srsrc >> 2) << 16)
                | (u32::from(vdata) << 8)
                | u32::from(vaddr),
        );
    }

    fn image_store_2d_xyzw(&mut self, vdata: u8, vaddr: u8, srsrc: u32) {
        debug_assert_eq!(srsrc & 3, 0);
        // op=0x08 (image_store), unorm=1 (integer pixel coords), dmask=0xf, dim=1, nsa=0
        self.w(0xF000_0000 | (0x08 << 18) | (1 << 12) | (0xf << 8) | (1 << 3));
        self.w(((srsrc >> 2) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr));
    }

    /// Copies decoded instructions in `[from, to)` verbatim, recording their new offsets and
    /// deferring all `SOPP` relative branches for final relocation.
    fn copy_relocated(&mut self, orig: &[Instruction], from: usize, to: usize) {
        for inst in orig {
            if inst.offset < from {
                continue;
            }
            if inst.offset >= to {
                break;
            }
            self.orig_to_new.insert(inst.offset, self.pos());
            let name = inst.name().unwrap_or("");
            if inst.encoding == Encoding::Sopp
                && (name == "s_branch" || name.starts_with("s_cbranch_"))
            {
                let delta = 4 * i64::from(inst.words[0] as u16 as i16);
                let orig_target = usize::try_from(inst.offset as i64 + 4 + delta)
                    .expect("valid retail branch target");
                let op = (inst.words[0] >> 16) & 0x7F;
                self.branch_to(op, Reloc::Orig(orig_target));
            } else {
                for &w in inst.words.as_slice() {
                    self.w(w);
                }
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        for (idx, reloc) in self.fixups {
            let target_byte = match reloc {
                Reloc::Label(l) => self.labels[l.0]
                    .unwrap_or_else(|| panic!("unbound label {}", l.0)),
                Reloc::Orig(orig_pc) => {
                    if let Some(&lbl) = self.ext_targets.get(&orig_pc) {
                        self.labels[lbl.0]
                            .unwrap_or_else(|| panic!("unbound redirect label for {orig_pc:#x}"))
                    } else {
                        *self.orig_to_new.get(&orig_pc).unwrap_or_else(|| {
                            panic!("missing relocated target for retail offset {orig_pc:#x}")
                        })
                    }
                }
            };
            let from_next = (idx + 1) * 4;
            let delta_bytes = target_byte as i64 - from_next as i64;
            assert_eq!(delta_bytes & 3, 0, "unaligned branch target");
            let delta_dwords = delta_bytes / 4;
            let imm = i16::try_from(delta_dwords)
                .unwrap_or_else(|_| panic!("branch delta {delta_dwords} out of i16 range"));
            self.words[idx] = (self.words[idx] & 0xFFFF_0000) | u32::from(imm as u16);
        }
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Helper code generators (MAT_FLAGS, PCSS loops, Contact Shadow march)
// ---------------------------------------------------------------------------

/// Replaces `0x03e0..0x05ec` (27 nested `s_cbranch_execz`) with branchless 17-bit mask lookup.
/// Input: `v27` in `0..31`; Output: `v17 = MAT_FLAGS[v27]`; Clobbers: `v6` (redefined at `0x05f8`).
fn emit_mat_flags(a: &mut Asm) {
    // Bit 0 initializes v17 directly.
    let (b0, m0) = MAT_FLAG_BIT_MASKS[0];
    debug_assert_eq!(b0, 0);
    a.v_bfe_u32(17, K_LIT, v_op(27), k_int(1), Some(m0));
    for &(bit, mask) in &MAT_FLAG_BIT_MASKS[1..] {
        a.v_bfe_u32(6, K_LIT, v_op(27), k_int(1), Some(mask));
        a.v_lshl_or_b32(17, v_op(6), k_int(u32::from(bit)), v_op(17));
    }
}

/// Emits scalar table select `sdst = table[idx_sgpr]` for a 12-entry `u32` constant table.
fn emit_scalar_lut12(a: &mut Asm, sdst: u32, idx_sgpr: u32, table: &[u32; 12]) {
    a.s_mov_b32_lit(sdst, table[0]);
    for (k, &val) in table.iter().enumerate().skip(1) {
        a.s_cmp_eq_u32(idx_sgpr, k_int(k as u32));
        a.s_cselect_b32_lit0(sdst, val, sdst);
    }
}

/// Replaces `0x1db8..0x255c` (12 unrolled PCSS blocker taps + 12 unrolled penumbra rings) with
/// two bounded scalar-counted loops (`1` `image_sample_lz` total, 0 LDS, 0-ULP exact).
///
/// Preserves: `s[8:9]` (`lit_side_m8`), `s[44:47]` (saved execs), `s53..s89`, `v25..v28`.
/// Output at `0x255c`: `v39 = pcss_out`.
fn emit_pcss(a: &mut Asm, orig: &[Instruction]) {
    // Finish setup from 0x1dc0..0x1dd0 (s[32:39]=e_0_360 and s40=0x92 already loaded before 0x1db8).
    a.v_mul_legacy_f32(31, v_op(31), 55); // ty *= v55 (0x1dc0)
    a.s_mov_b32_lit(41, 0x00c0_0000);
    a.s_brev_b32(42, k_int(40));
    a.s_mov_b32(43, K_ZERO);
    a.s_waitcnt_lgkm0();

    // ---- Loop 1: 12-tap blocker search ----
    // v40 = blocker_depth_sum, v41 = blocker_weight_sum, v62 = 12-bit blocker bitmask.
    a.v_mov_b32(40, K_ZERO);
    a.v_mov_b32(41, K_ZERO);
    a.v_mov_b32(62, K_ZERO);
    a.s_mov_b32(10, K_ZERO); // k = 0

    let tap_loop = a.label();
    a.bind(tap_loop);

    // Decode (cx -> s12, cy -> s13) from 12-bit masks using only 3 float magnitudes.
    a.s_bitcmp1_b32_lit0(PCSS_MASK_IS_COS45, 10);
    a.s_mov_b32_lit(12, PCSS_SIN15);
    a.s_cselect_b32_lit0(12, PCSS_COS45, 12);
    a.s_mov_b32_lit(13, PCSS_COS15);
    a.s_cselect_b32_lit0(13, PCSS_COS45, 13);

    a.s_bitcmp1_b32_lit0(PCSS_MASK_IS_COS15, 10);
    a.s_cselect_b32_lit0(12, PCSS_COS15, 12);
    a.s_cselect_b32_lit0(13, PCSS_SIN15, 13);

    a.s_bitcmp1_b32_lit0(PCSS_MASK_COS_NEG, 10);
    a.s_cselect_b32_lit0(15, 0x8000_0000, K_ZERO);
    a.s_xor_b32(12, 12, 15);

    a.s_bitcmp1_b32_lit0(PCSS_MASK_SIN_NEG, 10);
    a.s_cselect_b32_lit0(15, 0x8000_0000, K_ZERO);
    a.s_xor_b32(13, 13, 15);

    // Select radius r -> s14, neg_r -> s15.
    emit_scalar_lut12(a, 14, 10, &PCSS_RADII);
    a.s_xor_b32_lit1(15, 14, 0x8000_0000);

    // dx = cx * sx(v38) + cy * sy(v37); dy = cy * tx(v29) - cx * ty(v31)
    a.v_mul_legacy_f32(42, 12, 38);
    a.v_fma_f32(42, 13, v_op(37), v_op(42), 0, false);
    a.v_mul_legacy_f32(43, 13, 29);
    a.v_fma_f32(43, 12, v_op(31), v_op(43), 1, false); // neg src0 -> (-cx)*ty + cy*tx

    // tap_u = sm_u(v25) + r * dx, tap_v = sm_v(v26) + r * dy, z_ref = sm_z(v27) - r * dz_scale(v32)
    a.v_fma_f32(44, 14, v_op(42), v_op(25), 0, false);
    a.v_fma_f32(45, 14, v_op(43), v_op(26), 0, false);
    a.v_fma_f32(43, 15, v_op(32), v_op(27), 0, false);

    a.image_sample_lz_2d_x(42, 44, 32, 40);
    a.s_waitcnt_vm0();

    // is_blocker = (z_ref > sample_z)
    a.v_cmp_gt_f32_vcc(v_op(43), 42);

    // v62 |= is_blocker ? (1 << k) : 0
    a.s_lshl_b32(16, k_int(1), 10);
    a.v_cndmask_b32(44, K_ZERO, 16, S_VCC);
    a.v_or_b32(62, v_op(44), 62);

    // w = 1.0 - r (0-ULP exact to retail weights for all 12 taps)
    a.v_sub_f32_vop3(44, K_ONE, 14);
    a.v_cndmask_b32_vcc(44, K_ZERO, 44);
    a.v_add_f32(41, v_op(44), 41); // blocker_weight_sum += w_eff
    a.v_fmac_f32(40, v_op(44), 42); // blocker_depth_sum += w_eff * sample_z

    a.s_add_u32(10, 10, k_int(1));
    a.s_cmp_lt_u32(10, k_int(12));
    a.s_cbranch_scc1(tap_loop);

    // ---- Post-tap penumbra sizing (0x234c..0x23a8 verbatim + 0x23b0..0x23b4) ----
    a.v_mov_b32(29, v_op(41)); // v29 = blocker_weight_sum
    a.copy_relocated(orig, 0x234c, 0x23a8);
    a.v_rcp_f32(32, v_op(31)); // 0x23b0: inv_pen_r2
    a.v_mul_legacy_f32(29, v_op(29), 30); // 0x23b4: pcss_blend

    // ---- Loop 2: 12-ring penumbra annulus integration ----
    // v31 = pen_r2, v35 = vis_sum (initialized by 0x237c), v62 = 12-bit blocker mask.
    a.s_mov_b32(10, K_ZERO); // k = 0
    a.s_mov_b32_lit(12, PCSS_RING_NEG_LO0); // neg_ring_lo

    let ring_loop = a.label();
    a.bind(ring_loop);

    emit_scalar_lut12(a, 13, 10, &PCSS_RING_HI);
    a.v_min_f32(36, 13, 31); // min(ring_hi, pen_r2)
    a.v_add_f32_vop3(36, 12, v_op(36), true); // saturate(min(ring_hi, pen_r2) - ring_lo)

    // is_blocker = ((v62 >> k) & 1) != 0 -> if blocker, contribute 0; else ring_contrib
    a.v_lshrrev_b32(42, 10, 62);
    a.v_and_b32(42, k_int(1), 42);
    a.v_cmp_ne_u32_vcc(K_ZERO, 42);
    a.v_cndmask_b32(36, v_op(36), K_ZERO, S_VCC);
    a.v_add_f32(35, v_op(36), 35);

    a.s_xor_b32_lit1(12, 13, 0x8000_0000); // next neg_ring_lo = -ring_hi
    a.s_add_u32(10, 10, k_int(1));
    a.s_cmp_lt_u32(10, k_int(12));
    a.s_cbranch_scc1(ring_loop);

    // ---- Post-ring smoothstep (0x2530..0x255c) ----
    a.v_mul_legacy_f32(31, v_op(35), 32); // 0x2530 (vis = vis_sum * inv_pen_r2)
    a.copy_relocated(orig, 0x2534, 0x255c);
}

/// Emits branchless single-step contact shadow evaluation (`0x3110..0x3198`).
///
/// Inputs:
/// - `v29` = sampled depth (signed), `v28` = ray `sz`
/// - `r_step_t`, `r_thick_scale`, `r_neg_op`, `r_eff_pos_op`, `r_neg_bias`, `r_pos_bias`
/// - `v16` = `use_rel_test` (`-1` or `0`), `s55` = `s55_zbias`
/// Output: `v34` = step visibility contribution.
/// Clobbers: `v29, v30, v31, v32, v34, v35, v36`, `vcc`, `s[18:19]`.
#[allow(clippy::too_many_arguments)]
fn emit_eval_contact_step(
    a: &mut Asm,
    r_step_t: u8,
    r_thick_scale: u8,
    r_neg_op: u8,
    r_eff_pos_op: u8,
    r_neg_bias: u8,
    r_pos_bias: u8,
) {
    // is_neg = (0.0 > samp), depth_abs = abs(samp)
    a.v_cmp_gt_f32_vcc(K_ZERO, 29);
    a.v_and_b32_lit(30, 0x7fff_ffff, 29);
    a.v_cndmask_b32_vcc(29, v_op(r_eff_pos_op), r_neg_op); // op
    a.v_cndmask_b32_vcc(31, v_op(r_pos_bias), r_neg_bias); // bias

    // Path A: relative thickness test (use_rel_test == -1)
    a.v_add_f32_vop3(32, 55, K_ONE, false); // one_p = s55 + 1.0
    a.v_sub_f32(34, v_op(32), 30); // one_p - depth_abs
    a.v_sub_f32(35, v_op(32), 28); // one_p - sz
    a.v_mul_legacy_f32(34, v_op(31), 34); // bias * (one_p - depth_abs)
    a.v_cmp_lt_f32_sdst(18, v_op(35), v_op(34), 0); // outer = (one_p - sz) < bias*(one_p - depth_abs)
    a.v_cmp_lt_f32_vcc(v_op(30), 28); // inner = (depth_abs < sz)
    a.v_cndmask_b32(35, K_NEG_ONE, K_ZERO, S_VCC); // inner ? 0.0 : -1.0
    a.v_fma_f32(35, v_op(35), v_op(29), K_ONE, 0, false); // 1.0 + (-1 or 0) * op
    a.v_cndmask_b32(34, K_ONE, v_op(35), 18); // rel_contrib

    // Path B: absolute thickness test (use_rel_test == 0)
    a.v_mul_legacy_f32(35, v_op(r_thick_scale), r_step_t); // half_w = thick_scale * step_t
    a.v_fma_f32(32, v_op(r_thick_scale), v_op(r_step_t), v_op(28), 0, false); // center = fma(thick, step_t, sz)
    a.v_sub_f32(32, v_op(32), 30); // diff = center - depth_abs
    a.v_sub_f32(36, K_ONE, 29); // 1.0 - op
    a.v_cmp_lt_f32_sdst(S_VCC, v_op(32), v_op(35), 1); // |diff| < half_w (abs bit 0 on src0)
    a.v_cndmask_b32_vcc(35, K_ONE, 36); // abs_contrib

    // Select by use_rel_test (v16 == -1)
    a.v_cmp_eq_u32_vcc(K_NEG1, 16);
    a.v_cndmask_b32_vcc(34, v_op(35), 34);
}

// ---------------------------------------------------------------------------
// Full program rewrite
// ---------------------------------------------------------------------------

fn build_rewritten(orig_bytes: &[u8]) -> Vec<u8> {
    let orig = crate::gfx10::decode(orig_bytes).expect("retail 191ecaed GFX10 decode");
    let mut a = Asm::new();

    // Top-level labels for LIFO convergence onto Barrier 2 and epilogue.
    let end_vis = a.label();
    let end_enter_shadow = a.label();
    let end_stencil = a.label();
    let end_in_bounds = a.label();

    // Redirect retail jumps that exited into Path B / ambient lift / epilogue.
    a.redirect_orig(0x7d78, end_stencil); // from 0x1004 (v23 == 7 stencil skip)
    a.redirect_orig(0x46b4, end_vis); // from 0x26d4 & 0x2acc (vis / contact skip)

    // =========================================================================
    // 1. PROLOGUE: Phase 0 LDS zeroing (1 ds_write_b32) + Barrier 1 + tile load
    // =========================================================================
    // Save full exec mask in s[90:91]; compute flat group thread id v59 = (tid.y << 4) | tid.x.
    a.s_mov_b64(90, S_EXEC);
    a.v_lshl_or_b32(59, v_op(1), k_int(4), v_op(0));

    // Phase 0: gi < 9 => lds[gi] = 0 (single ds_write_b32 in the entire shader).
    let after_lds_zero = a.label();
    a.v_cmp_gt_u32_vcc(k_int(9), 59); // 9 > gi
    a.s_and_saveexec_b64(94, S_VCC);
    a.s_cbranch_execz(after_lds_zero);
    a.v_lshlrev_b32(2, k_int(2), 59);
    a.v_mov_b32(3, K_ZERO);
    a.ds_write_b32(2, 3, 0);
    a.s_waitcnt_lgkm0();
    a.bind(after_lds_zero);
    a.s_mov_b64(S_EXEC, 90);

    // Barrier 1 (top-level, full exec).
    a.s_barrier();

    // Scalar table pointers & uniform tile-list load (0 v_readfirstlane, 0 wave ops).
    a.s_mov_b32(80, 5); // s[80:81] = Table1
    a.s_mov_b32(81, K_ZERO);
    a.s_mov_b32(16, 7); // s16 = tgid_x
    a.s_mov_b32(5, K_ZERO); // s[4:5] = Table0
    a.s_load_dwordx4(0, 80, 0x80); // e_1_80 (target dims)
    a.s_load_dwordx4(8, 80, 0xc0); // e_1_c0 (frame idx)
    a.s_load_dwordx4(12, 80, 0x20); // e_1_20 (tile offset table)
    a.s_waitcnt_lgkm0();

    a.s_buffer_load_dword(7, 8, 0x0); // frame idx word
    a.s_buffer_load_dwordx4(64, 0, 0x44); // s[64:67] = (target_w, target_h, inv_w, inv_h)
    a.s_load_dwordx4(8, 4, 0x780); // e_0_780 (cascade tile list R32_UINT UAV)
    a.s_waitcnt_lgkm0();

    a.s_bfe_u32_lit(7, 7, 0x0005_0000); // & 31
    a.s_lshl_b32(7, 7, k_int(3)); // << 3
    a.s_buffer_load_dword_soff(7, 12, 7); // tile list base
    a.s_waitcnt_lgkm0();
    a.s_add_i32(7, 7, 16); // base + tgid_x
    a.v_mov_b32(2, 7);
    a.buffer_load_format_x(2, 2, 8); // tile word (R32_UINT via cascade_tiles)
    a.s_waitcnt_vm0();

    // Unpack 9-bit wide tile format (wide_tiles.rs) into VGPRs v56=tile_x, v57=tile_y, v58=flags.
    a.v_bfe_u32(56, v_op(2), K_ZERO, k_int(9), None);
    a.v_lshlrev_b32(56, k_int(4), 56);
    a.v_bfe_u32(57, v_op(2), k_int(9), k_int(8), None);
    a.v_lshlrev_b32(57, k_int(4), 57);
    a.v_lshrrev_b32(58, k_int(16), 2);
    a.v_or_b32(58, k_int(1), 58);

    // s[6:7] = ResourceHeap (s7 = 0, matching 0x0110).
    a.s_mov_b32(7, K_ZERO);

    // Pixel coords & bounds test (0x0114..0x013c), keeping post_flags v60 = 0 on all lanes.
    a.v_add_nc_u32(0, v_op(56), 0);
    a.v_add_nc_u32(1, v_op(57), 1);
    a.v_cvt_f32_u32(3, v_op(0));
    a.v_cvt_f32_u32(4, v_op(1));
    a.v_cmp_gt_f32_vcc(64, 3); // target_w > px
    a.v_cmp_gt_f32_sdst(0, 65, v_op(4)); // target_h > py
    a.s_and_b64(0, S_VCC, 0);
    a.v_mov_b32(60, K_ZERO); // post_flags = 0

    a.s_and_saveexec_b64(94, 0); // s[94:95] == s[90:91]
    a.s_mov_b64(92, S_EXEC); // s[92:93] = in_bounds_exec (for post-Barrier-2 stores)
    a.s_cbranch_execz(end_in_bounds);

    // =========================================================================
    // 2. G-BUFFER / NORMAL / DEPTH / MAT_FLAGS (0x0140..0x1008)
    // =========================================================================
    a.copy_relocated(&orig, 0x0140, 0x01a4);
    // Skip 0x01a4 (s_and_b32 s88, s85, 0x2004)
    a.copy_relocated(&orig, 0x01ac, 0x01bc);
    // Skip 0x01bc (s_cmp_eq_u32 s88, 0)
    a.copy_relocated(&orig, 0x01c0, 0x0240);
    // Replace 0x0240 (s_cselect_b64 s76, exec, 0) using VGPR tile_flags v58
    a.v_and_b32_lit(61, 0x2004, 58);
    a.v_cmp_eq_u32_sdst(76, K_ZERO, v_op(61));
    a.copy_relocated(&orig, 0x0244, 0x0254);
    // Replace 0x0254..0x0260 (s_and_b32 s3, s85, 8; cmp; cselect s72) using v58
    a.v_and_b32(61, k_int(8), 58);
    a.v_cmp_eq_u32_sdst(72, K_ZERO, v_op(61));
    a.copy_relocated(&orig, 0x0260, 0x03e0);

    // Replace 0x03e0..0x05f0 (27-branch MAT_FLAGS + s_mov_b64 exec, s0)
    emit_mat_flags(&mut a);

    // Copy 0x05f0..0x1008 verbatim (includes 0x0ff0 s66=exec and 0x1004 -> end_stencil).
    a.copy_relocated(&orig, 0x05f0, 0x1008);

    // =========================================================================
    // 3. UNIFIED PATH A + PATH B ENTRY (replaces 0x1008..0x1084 & eliminates Path B copy)
    // =========================================================================
    a.s_load_dwordx8(8, 4, 0x4a0); // e_0_4a0 (needed at 0x1084 by both Path A & Path B)
    a.s_load_dwordx4(0, 80, 0x0); // e_1_0 (sun dir for Path A NdotL test)
    a.v_and_b32_lit(61, 0x0490, 17); // v61 != 0 => Path B
    a.s_waitcnt_lgkm0();
    a.s_buffer_load_dwordx4(0, 0, 0x110);
    a.s_waitcnt_lgkm0();

    // Path A NdotL test (0x1040..0x105c verbatim math)
    a.v_mul_legacy_f32(6, 1, 12);
    a.v_fma_f32(3, v_op(11), 0, v_op(6), 6, false); // -(v11*s0) - v6 (exact 0x1044)
    a.v_mov_b32(6, K_ZERO);
    a.v_fma_f32(3, v_op(10), 2, v_op(3), 1, false); // (-v10)*s2 + v3 (exact 0x1050)
    a.v_add_f32_lit(37, 0x3c23_d70a, 3); // 0.01 + ndotl
    a.v_mov_b32(3, K_ZERO);
    a.v_mov_b32(4, K_ZERO);
    a.v_mov_b32(5, K_ZERO);
    a.v_mov_b32(8, K_ZERO);

    // enter_shadow = is_path_b || (0.0 <= 0.01 + ndotl); pack v61 = is_path_b ? 4 : 0
    a.v_cmp_le_f32_vcc(K_ZERO, 37); // 0.0 <= 0.01 + ndotl
    a.v_cmp_ne_u32_sdst(0, K_ZERO, v_op(61)); // s[0:1] = is_path_b
    a.v_cndmask_b32(61, K_ZERO, k_int(4), 0); // v61 = is_path_b ? 4 : 0 (for wave_slot)
    a.s_or_b64(0, S_VCC, 0);
    a.s_and_saveexec_b64(74, 0); // s[74:75] = stencil_pass exec
    a.s_cbranch_execz(end_enter_shadow);
    a.v_mov_b32(60, k_int(1)); // post_flags |= 1 (ambient lift after Barrier 2)

    // =========================================================================
    // 4. SHADOW CASCADE + RE-ROLLED 12-TAP PCSS (0x1084..0x2664)
    // =========================================================================
    a.copy_relocated(&orig, 0x1084, 0x1db8);
    emit_pcss(&mut a, &orig);
    a.copy_relocated(&orig, 0x255c, 0x25d0);

    // Replace 0x25d0..0x25f0 (drops redundant v_readfirstlane_b32 s8, v4 of uniform s53).
    a.v_cvt_i32_f32(4, 53);
    a.v_min_f32(3, K_ONE, 3);
    a.v_cmp_eq_u32_vcc(k_int(3), 4);
    a.v_min_f32(4, v_op(3), 6);
    a.v_cndmask_b32_vcc(3, v_op(4), 3);

    a.copy_relocated(&orig, 0x25f0, 0x2664);

    // Phase 1 atomic: mark lds[8] (byte offset 32) if any active lane had used_pcss (vcc from 0x2658).
    let after_pcss_mark = a.label();
    a.s_and_saveexec_b64(94, S_VCC);
    a.s_cbranch_execz(after_pcss_mark);
    a.v_mov_b32(40, k_int(32));
    a.v_mov_b32(41, k_int(1));
    a.ds_or_b32(40, 41, 0);
    a.bind(after_pcss_mark);
    a.s_mov_b64(S_EXEC, 94);

    // =========================================================================
    // 5. CONTACT SHADOW SETUP + UNIFIED STEPS 0..3 + MODE 1 PROBE (0x2664..0x30fc + loops)
    // =========================================================================
    a.copy_relocated(&orig, 0x2664, 0x30fc);
    a.s_waitcnt_lgkm0(); // ensure heap_tex s[8:15] from 0x30f0 is ready

    // Loop 3: Contact shadow steps 0..3 (unified Mode 0 & Mode 1, 1 image_sample_lz).
    a.v_mov_b32(62, K_ONE); // acc = 1.0
    a.s_mov_b32(16, K_ZERO); // step = 0
    let cs_head_loop = a.label();
    let cs_head_sample = a.label();
    a.bind(cs_head_loop);
    a.s_cmp_eq_u32(16, K_ZERO);
    a.s_cbranch_scc1(cs_head_sample);
    // Advance pos & step for steps 1, 2, 3
    a.v_add_f32(7, v_op(27), 7); // pos_u += step_u
    a.v_add_f32(9, v_op(25), 9); // pos_v += step_v
    a.v_add_f32(26, v_op(22), 26); // pos_z += step_z
    a.v_mul_f32(27, v_op(12), 27); // step_u *= step_scale
    a.v_mul_f32(25, v_op(12), 25); // step_v *= step_scale
    a.v_mul_f32(22, v_op(12), 22); // step_z *= step_scale
    a.v_mul_f32(23, v_op(12), 23); // step_t *= step_scale

    a.bind(cs_head_sample);
    a.v_fma_f32(29, v_op(27), v_op(24), v_op(7), 0, false); // su
    a.v_fma_f32(30, v_op(25), v_op(24), v_op(9), 0, false); // sv
    a.v_fma_f32(28, v_op(22), v_op(24), v_op(26), 0, false); // sz
    a.image_sample_lz_2d_x(29, 29, 8, 0);
    a.s_waitcnt_vm0();
    emit_eval_contact_step(&mut a, 23, 14, 13, 17, 15, 21);
    a.v_mul_legacy_f32(62, v_op(34), 62); // acc *= contrib
    a.s_add_u32(16, 16, k_int(1));
    a.s_cmp_lt_u32(16, k_int(4));
    a.s_cbranch_scc1(cs_head_loop);

    // Compute console-wave slot v32 = (gi >> 6) | (is_path_b ? 4 : 0) in 0..7.
    a.v_lshrrev_b32(32, k_int(6), 59);
    a.v_or_b32(32, v_op(61), 32);

    // Mode 1 probe (0x3f30..0x3f88) + Phase-1 atomic ds_or_b32 wave_flags[wave_slot] |= 1.
    let after_mode1_probe = a.label();
    let after_probe_or = a.label();
    a.v_and_b32(33, k_int(32), 18); // mode1 = (v18 & 32) != 0
    a.v_cmp_ne_u32_vcc(K_ZERO, 33);
    a.s_and_saveexec_b64(94, S_VCC);
    a.s_cbranch_execz(after_mode1_probe);
    a.s_load_dwordx8(40, 4, 0x540); // e_0_540 probe texture
    a.v_add_f32(34, v_op(27), 7); // eu = pos_u + step_u
    a.v_add_f32(35, v_op(25), 9); // ev = pos_v + step_v
    a.v_sub_f32(36, v_op(20), 34); // end_u - eu
    a.v_sub_f32(37, v_op(19), 35); // end_v - ev
    a.v_fma_f32(34, v_op(36), v_op(24), v_op(34), 0, false); // pu
    a.v_fma_f32(35, v_op(37), v_op(24), v_op(35), 0, false); // pv
    a.s_waitcnt_lgkm0();
    a.image_sample_lz_2d_x(34, 34, 40, 0);
    a.s_waitcnt_vm0();
    a.v_cmp_gt_f32_vcc(K_ZERO, 34); // 0.0 > probe_d
    a.s_and_saveexec_b64(96, S_VCC);
    a.s_cbranch_execz(after_probe_or);
    a.v_lshlrev_b32(35, k_int(2), 32); // byte offset = wave_slot * 4 (0..28)
    a.v_mov_b32(36, k_int(1));
    a.ds_or_b32(35, 36, 0);
    a.bind(after_probe_or);
    a.s_mov_b64(S_EXEC, 96);
    a.bind(after_mode1_probe);
    a.s_mov_b64(S_EXEC, 94);

    // Pack post_flags (v60) and continuation state (v63..v79) for post-Barrier-2 steps 4..11.
    // v60 bits: 0=enter_shadow(already 1), 1=do_contact(2), 2=use_rel_test(4), 3=mode1(8),
    //           4=allow_pos_tail(16), 5..7=wave_slot(0..7).
    a.v_or_b32(60, k_int(2), 60);
    a.v_cmp_eq_u32_vcc(K_NEG1, 16);
    a.v_cndmask_b32(33, K_ZERO, k_int(4), S_VCC);
    a.v_or_b32(60, v_op(33), 60);
    a.v_and_b32(33, k_int(32), 18);
    a.v_cmp_ne_u32_vcc(K_ZERO, 33);
    a.v_cndmask_b32(33, K_ZERO, k_int(8), S_VCC);
    a.v_or_b32(60, v_op(33), 60);
    a.v_and_b32(33, k_int(0x30), 18);
    a.v_cmp_eq_u32_vcc(K_ZERO, 33);
    a.v_cndmask_b32(33, K_ZERO, k_int(16), S_VCC);
    a.v_or_b32(60, v_op(33), 60);
    a.v_lshl_or_b32(60, v_op(32), k_int(5), v_op(60));

    // Save continuation state across Barrier 2.
    a.v_mov_b32(63, v_op(7)); // cs_pos_u
    a.v_mov_b32(64, v_op(9)); // cs_pos_v
    a.v_mov_b32(65, v_op(26)); // cs_pos_z
    a.v_mov_b32(66, v_op(27)); // cs_step_u
    a.v_mov_b32(67, v_op(25)); // cs_step_v
    a.v_mov_b32(68, v_op(22)); // cs_step_z
    a.v_mov_b32(69, v_op(23)); // cs_step_t
    a.v_mov_b32(70, v_op(12)); // cs_scale
    a.v_mov_b32(71, v_op(24)); // cs_jitter
    a.v_mov_b32(72, v_op(14)); // cs_thick_scale
    a.v_mov_b32(73, v_op(13)); // cs_neg_op
    a.v_mov_b32(74, v_op(17)); // cs_pos_op
    a.v_mov_b32(75, v_op(15)); // cs_neg_bias
    a.v_mov_b32(76, v_op(21)); // cs_pos_bias
    a.v_mov_b32(77, v_op(2)); // cs_depth_v2
    a.v_mov_b32(78, v_op(10)); // cs_v10_fade
    a.v_mov_b32(79, v_op(11)); // cs_v11_fade

    // =========================================================================
    // 6. LIFO EXEC RESTORES + BARRIER 2 (top-level, full exec == s[90:91])
    // =========================================================================
    a.s_mov_b64(S_EXEC, 28); // from 0x30c8
    a.bind(end_vis);
    a.s_mov_b64(S_EXEC, 24); // from 0x26c4 (also target of 0x26d4 & 0x2acc)
    a.bind(end_enter_shadow);
    a.s_mov_b64(S_EXEC, 74); // from unified 0x1008
    a.bind(end_stencil);
    a.s_mov_b64(S_EXEC, 66); // from 0x0ff0 (target of 0x1004)
    a.bind(end_in_bounds);
    a.s_mov_b64(S_EXEC, 90); // full_exec

    a.s_waitcnt_lgkm0();
    a.s_barrier();

    // =========================================================================
    // 7. PHASE 2 (ds_read_b32 only): CONTACT TAIL (4..11) + AMBIENT LIFT + STORES + TILE MARK
    // =========================================================================
    // 7a. Contact-shadow continuation steps 4..11 + combine (0x3f88..0x46b0).
    let after_cs_tail = a.label();
    let after_cs_tail_loop = a.label();
    a.v_and_b32(30, k_int(2), 60);
    a.v_cmp_ne_u32_vcc(K_ZERO, 30);
    a.s_and_saveexec_b64(94, S_VCC);
    a.s_cbranch_execz(after_cs_tail);

    // Read wave_flags[wave_slot] (Phase 2 ds_read_b32).
    a.v_bfe_u32(32, v_op(60), k_int(5), k_int(3), None);
    a.v_lshlrev_b32(32, k_int(2), 32);
    a.ds_read_b32(33, 32, 0);
    a.s_waitcnt_lgkm0();

    // do_tail = !mode1 || (wave_flags[wave_slot] != 0)
    a.v_cmp_ne_u32_vcc(K_ZERO, 33);
    a.v_and_b32(34, k_int(8), 60);
    a.v_cmp_eq_u32_sdst(18, K_ZERO, v_op(34));
    a.s_or_b64(18, S_VCC, 18);
    a.s_and_saveexec_b64(96, 18);
    a.s_cbranch_execz(after_cs_tail_loop);

    // Reload s55 (e_1_120+0x3c), heap_tex s[8:15] (e_0_880+0x218 << 5), samp_4 s[0:3].
    a.s_load_dwordx4(12, 80, 0x120);
    a.s_load_dwordx4(0, 4, 0x880);
    a.s_waitcnt_lgkm0();
    a.s_buffer_load_dword(55, 12, 0x3c);
    a.s_buffer_load_dword(0, 0, 0x218);
    a.s_waitcnt_lgkm0();
    a.s_lshl_b32(0, 0, k_int(5));
    a.s_load_dwordx8_soff(8, 6, 0);
    a.s_movk_i32(0, 0x1b6);
    a.s_mov_b32_lit(1, 0x00c0_0000);
    a.s_brev_b32(2, k_int(40));
    a.s_mov_b32(3, K_ZERO);
    a.s_waitcnt_lgkm0();

    // Effective tail pos_op in v33: allow_pos_tail ? cs_pos_op(v74) : 0.0
    a.v_and_b32(34, k_int(16), 60);
    a.v_cmp_ne_u32_vcc(K_ZERO, 34);
    a.v_cndmask_b32_vcc(33, K_ZERO, 74);

    // Unpack use_rel_test into v16 (-1 or 0)
    a.v_and_b32(34, k_int(4), 60);
    a.v_cmp_ne_u32_vcc(K_ZERO, 34);
    a.v_cndmask_b32(16, K_ZERO, K_NEG1, S_VCC);

    // Loop 4: steps 4..11 (8 iterations, 1 image_sample_lz).
    a.s_mov_b32(16, K_ZERO);
    let cs_tail_loop = a.label();
    a.bind(cs_tail_loop);
    a.v_add_f32(63, v_op(66), 63); // pos_u += step_u
    a.v_add_f32(64, v_op(67), 64); // pos_v += step_v
    a.v_add_f32(65, v_op(68), 65); // pos_z += step_z
    a.v_mul_f32(66, v_op(70), 66); // step_u *= scale
    a.v_mul_f32(67, v_op(70), 67); // step_v *= scale
    a.v_mul_f32(68, v_op(70), 68); // step_z *= scale
    a.v_mul_f32(69, v_op(70), 69); // step_t *= scale
    a.v_fma_f32(29, v_op(66), v_op(71), v_op(63), 0, false); // su
    a.v_fma_f32(30, v_op(67), v_op(71), v_op(64), 0, false); // sv
    a.v_fma_f32(28, v_op(68), v_op(71), v_op(65), 0, false); // sz
    a.image_sample_lz_2d_x(29, 29, 8, 0);
    a.s_waitcnt_vm0();
    emit_eval_contact_step(&mut a, 69, 72, 73, 33, 75, 76);
    a.v_mul_legacy_f32(62, v_op(34), 62); // acc *= contrib
    a.s_add_u32(16, 16, k_int(1));
    a.s_cmp_lt_u32(16, k_int(8));
    a.s_cbranch_scc1(cs_tail_loop);

    a.bind(after_cs_tail_loop);
    a.s_mov_b64(S_EXEC, 96);

    // Contact-shadow fade combine into v8 (0x4690..0x46b0 exact).
    a.v_add_f32(9, K_NEG_ONE, 62); // acc - 1.0
    a.v_mul_legacy_f32_clamp(2, v_op(79), v_op(77)); // saturate(v11_fade * depth_v2)
    a.v_fma_f32(9, v_op(9), v_op(78), K_ONE, 0, false); // cs_k
    a.v_sub_f32(7, v_op(62), 9); // acc - cs_k
    a.v_fma_f32(9, v_op(7), v_op(2), v_op(9), 0, true); // cs_vis = saturate(fma(acc-cs_k, d, cs_k))
    a.v_mul_legacy_f32(8, v_op(9), 8); // out_v8 *= cs_vis

    a.bind(after_cs_tail);
    a.s_mov_b64(S_EXEC, 94);

    // 7b. Shadow ambient lift blend (0x46b8..0x46ec exact).
    let after_ambient_lift = a.label();
    a.v_and_b32(30, k_int(1), 60);
    a.v_cmp_ne_u32_vcc(K_ZERO, 30);
    a.s_and_saveexec_b64(94, S_VCC);
    a.s_cbranch_execz(after_ambient_lift);
    a.s_load_dwordx4(0, 80, 0x120);
    a.v_sub_f32(2, K_ONE, 8);
    a.v_sub_f32(14, K_ONE, 3);
    a.v_sub_f32(9, K_ONE, 4);
    a.v_sub_f32(10, K_ONE, 5);
    a.s_waitcnt_lgkm0();
    a.s_buffer_load_dword(0, 0, 0x58);
    a.s_waitcnt_lgkm0();
    a.v_fmac_f32(8, 0, 2);
    a.v_fmac_f32(3, 0, 14);
    a.v_fmac_f32(4, 0, 9);
    a.v_fmac_f32(5, 0, 10);
    a.bind(after_ambient_lift);
    a.s_mov_b64(S_EXEC, 94);

    // 7c. Output image stores (0x7d80..0x7db8 exact) on in_bounds_exec s[92:93].
    let after_stores = a.label();
    a.s_mov_b64(S_EXEC, 92);
    a.s_cbranch_execz(after_stores);
    a.s_load_dwordx8(8, 4, 0x7e0);
    a.s_load_dwordx8(16, 4, 0x7c0);
    a.v_sqrt_f32(7, v_op(8));
    a.v_mov_b32(6, v_op(3));
    a.v_mov_b32(8, v_op(7));
    a.v_mov_b32(9, v_op(7));
    a.v_mov_b32(10, v_op(7));
    a.s_waitcnt_lgkm0();
    a.image_store_2d_xyzw(7, 0, 8);
    a.image_store_2d_xyzw(3, 0, 16);
    a.bind(after_stores);
    a.s_mov_b64(S_EXEC, 90);

    // 7d. Epilogue PCSS tile mark (0x7de0..0x7e68): gi == 0 && lds[8] != 0 -> tile_buf[i] |= 0x4000.
    let after_mark_gi = a.label();
    let after_mark_nz = a.label();
    a.v_cmp_eq_u32_vcc(K_ZERO, 59); // gi == 0
    a.s_and_saveexec_b64(94, S_VCC);
    a.s_cbranch_execz(after_mark_gi);
    a.v_mov_b32(30, k_int(32)); // byte offset 32 = lds[8]
    a.ds_read_b32(31, 30, 0);
    a.s_waitcnt_lgkm0();
    a.v_cmp_ne_u32_vcc(K_ZERO, 31);
    a.s_and_saveexec_b64(96, S_VCC);
    a.s_cbranch_execz(after_mark_nz);
    a.s_load_dwordx4(0, 4, 0x780); // e_0_780 cascade tile typed UAV
    a.v_cvt_u32_f32(0, 64); // uint(target_w)
    a.v_cvt_u32_f32(1, 65); // uint(target_h)
    a.v_add_nc_u32(0, k_int(15), 0);
    a.v_add_nc_u32(1, k_int(15), 1);
    a.v_lshrrev_b32(0, k_int(4), 0); // nx
    a.v_lshrrev_b32(1, k_int(4), 1); // ny
    a.v_lshrrev_b32(2, k_int(4), 57); // tile_y >> 4
    a.v_lshrrev_b32(3, k_int(4), 56); // tile_x >> 4
    a.v_mul_lo_u32(2, v_op(0), v_op(2)); // nx * ty
    a.v_mul_lo_u32(1, v_op(1), v_op(0)); // ny * nx
    a.v_add_nc_u32(2, v_op(3), 2); // nx * ty + tx
    a.v_lshlrev_b32(1, k_int(1), 1); // (ny * nx) << 1
    a.v_add_nc_u32(4, v_op(2), 1); // i = (nx*ty + tx) + ((ny*nx)<<1)
    a.s_waitcnt_lgkm0();
    a.buffer_load_format_x(0, 4, 0);
    a.s_waitcnt_vm0();
    a.v_or_b32_lit(0, 0x4000, 0);
    a.v_mov_b32(1, v_op(0));
    a.v_mov_b32(2, v_op(0));
    a.v_mov_b32(3, v_op(0));
    a.buffer_store_format_xyzw(0, 4, 0);
    a.bind(after_mark_nz);
    a.s_mov_b64(S_EXEC, 96);
    a.bind(after_mark_gi);
    a.s_mov_b64(S_EXEC, 94);

    a.s_endpgm();
    a.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat_flags_bitmasks_match_all_32_materials() {
        const EXPECTED: [u32; 32] = [
            0x00000, 0x00001, 0x00004, 0x00002, 0x00040, 0x00010, 0x00080, 0x00008,
            0x01000, 0x00200, 0x04000, 0x08000, 0x18000, 0x00005, 0x08001, 0x18001,
            0x00003, 0x01001, 0x0000c, 0x0002c, 0x0000a, 0x00422, 0x00622, 0x00240,
            0x08040, 0x08200, 0x21000, 0x21010, 0x40000, 0x02020, 0x00000, 0x00000,
        ];
        for (i, &want) in EXPECTED.iter().enumerate() {
            let mut got = 0u32;
            for &(bit, mask) in &MAT_FLAG_BIT_MASKS {
                if ((mask >> i) & 1) != 0 {
                    got |= 1u32 << bit;
                }
            }
            assert_eq!(got, want, "MAT_FLAGS mismatch at material {i}");
        }
    }

    #[test]
    fn pcss_weights_and_rings_match_retail_zero_ulp() {
        const EXPECTED_W: [u32; 12] = [
            0x3f74_afb1, 0x3f67_a822, 0x3f57_ace6, 0x3f45_3656, 0x3f30_90a1, 0x3f19_f1b0,
            0x3f01_8247, 0x3ece_c542, 0x3e97_5a1e, 0x3e39_de64, 0x3d7d_5090, 0xbd81_52f0,
        ];
        for (k, (&r, &w)) in PCSS_RADII.iter().zip(EXPECTED_W.iter()).enumerate() {
            let got = (1.0f32 - f32::from_bits(r)).to_bits();
            assert_eq!(got, w, "PCSS weight mismatch at tap {k}");
        }
        assert_eq!(PCSS_RING_NEG_LO0 ^ 0x8000_0000, 0x3a80_0000);
        for w in PCSS_RING_HI.windows(2) {
            assert!(f32::from_bits(w[0]) < f32::from_bits(w[1]));
        }
    }

    #[test]
    fn assembler_encodes_valid_gfx10_primitives() {
        let mut a = Asm::new();
        emit_mat_flags(&mut a);
        emit_eval_contact_step(&mut a, 23, 14, 13, 17, 15, 21);
        a.ds_write_b32(2, 3, 0);
        a.ds_or_b32(35, 36, 0);
        a.ds_read_b32(31, 30, 0);
        a.image_sample_lz_2d_x(29, 29, 8, 0);
        a.image_store_2d_xyzw(7, 0, 8);
        a.buffer_load_format_x(0, 4, 0);
        a.buffer_store_format_xyzw(0, 4, 0);
        a.s_barrier();
        a.s_endpgm();
        let bytes = a.finish();
        let insts = crate::gfx10::decode(&bytes).expect("synthetic primitives decode cleanly");
        assert!(insts.iter().all(|i| i.name().is_some()));
        assert_eq!(insts.last().and_then(|i| i.name()), Some("s_endpgm"));
    }
}
