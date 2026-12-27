//! NS3-5.1 Wave 3 pure-Rust GFX10 lowerings for the 3 remaining `skip16 CardTimes`
//! GPU regressions (`fd46520032208bed`, `89a622617919c92a`, `adc5c689b0552cc2`).
//!
//! 1. `fd46520032208bed` (`CS_LuminanceHistogram`):
//!    - Overrides `by_hash/whole.rs`'s `Rule::LanePairs` back to `None` so Wave32
//!      hosts run native `NumThreads=(8,8,1)` (cutting 4->2 samples and ~1.9k->~750
//!      insts), activate `OWN_PART_LDS`, and enable Intel `WaveSize=None`.
//!    - Expands LDS from `8,192 B` (`[64][32]`) to `8,448 B` (`[64][33]`) for zero
//!      bank conflicts on clear, accumulate, and reduction.
//!    - Hoists `tex_lut[2,0]`, `tex_lut[3,0]`, `buf_exp[0]`, all 72 spline-setup ops,
//!      `1/log_range`, and vertical color-grade out of the 64x pixel loop; collapses
//!      the 320-inst FP32 reduction into exact integer sums + 2 multiplies.
//!    - Cuts barriers `17 -> 1` on `nv_w32`/`amd_w32`/`intel_w32` and `17 -> 2`
//!      (`0` in any loop) on `amd_w64`.
//!
//! 2. `89a622617919c92a` (Skinned 4-bone Prop Foliage MS) &
//!    `adc5c689b0552cc2` (Rigid Prop Foliage MS):
//!    - Console bytecode unrolled BOTH frames (`cur` + `prev`) AND inlined the 5-stage
//!      world wind field 4 times (`27 KB` wind stretch, `66 sampleLevel + 4 textureGather`,
//!      `12.9k / 12.2k` DXIL insts, `110 KB / 104 KB` DXIL).
//!    - Replaces only the self-contained wind region (`0x1024..0x79d4` skinned /
//!      `0x0be0..0x7590` rigid), preserving 100% of the prologue (meshlet/indirect/VB/
//!      skinning), epilogue (`OSG1` exports), and trailing `@code` cantilever LUTs.
//!    - Re-rolls into ONE 2-frame loop with ONE 2-pass `eval_wind_field`, ONE unified
//!      ancestor+own branch cantilever loop, hoisted tree/branch/PRNG/time setup, and
//!      `sameInstPos` / `sameTrunkPose` skip on static foliage: cuts image ops
//!      `70 (66+4g) -> 20 (19+1g)` (`-71%`) and DXIL insts `12.9k/12.2k -> ~4.5k-5.5k`.
//!
//! Runtime kill-switch: `LARP_W3_FOLIAGE_HIST=0` disables all Wave 3 overrides and
//! yields distinct `rules_for` cache digests for clean A/B bisection.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

use super::{Code, Rule};
use crate::gfx10::{Encoding, NULL, opcode};

pub(crate) const HIST_HASH: u64 = 0xfd46_5200_3220_8bed;
pub(crate) const HIST_LEN: usize = 2816;
pub(crate) const HIST_FNV: u64 = 0x7ebe_ae6e_3b6b_3fc3;
pub(crate) const HIST_LDS_BYTES: u32 = 64 * 33 * 4; // 8,448 B bank-conflict-free g_lds[64][33]

#[cfg(test)]
pub(crate) const FOLIAGE_SKIN_HASH: u64 = 0x89a6_2261_7919_c92a;
pub(crate) const FOLIAGE_SKIN_LEN: usize = 32576;
pub(crate) const FOLIAGE_SKIN_FNV: u64 = 0x54cd_7ebf_a450_65d9;

#[cfg(test)]
pub(crate) const FOLIAGE_RIGID_HASH: u64 = 0xadc5_c689_b055_2cc2;
pub(crate) const FOLIAGE_RIGID_LEN: usize = 31424;
pub(crate) const FOLIAGE_RIGID_FNV: u64 = 0x6940_bcb1_3aee_8639;

static W3_RULE_HITS: AtomicU64 = AtomicU64::new(0);
static W3_CODE_HITS: AtomicU64 = AtomicU64::new(0);
static W3_STAGE0_LOGGED: Once = Once::new();

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_enabled<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_ENABLED.set(self.0);
        }
    }
    let _restore = Restore(TEST_ENABLED.replace(Some(on)));
    f()
}

/// Whether `LARP_W3_FOLIAGE_HIST` is enabled (default ON; `0`/`false`/`off`/`no` disables).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_W3_FOLIAGE_HIST")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Stage 0 activation counter for `w3_foliage_hist` overrides.
#[cfg(test)]
pub(crate) fn stage0_hits() -> (u64, u64) {
    (
        W3_RULE_HITS.load(Ordering::Relaxed),
        W3_CODE_HITS.load(Ordering::Relaxed),
    )
}

fn log_stage0(first_tag: &'static str) {
    W3_STAGE0_LOGGED.call_once(|| {
        let r = W3_RULE_HITS.load(Ordering::Relaxed);
        let c = W3_CODE_HITS.load(Ordering::Relaxed);
        eprintln!(
            "larp-shader: stage0 ns3_51_w3_foliage_hist active first={first_tag} rule_hits={r} code_hits={c} (LARP_W3_FOLIAGE_HIST=0 reverts)"
        );
    });
}

/// Overrides `by_hash/whole.rs` (`Rule::LanePairs`) for `fd46520032208bed` back to `None`.
pub(super) fn rule_override(h: u64) -> Option<Option<Rule>> {
    if !enabled() {
        return None;
    }
    if h == HIST_HASH {
        W3_RULE_HITS.fetch_add(1, Ordering::Relaxed);
        log_stage0("fd46520032208bed:rule_none");
        return Some(None);
    }
    None
}

/// Bank-conflict-free LDS sizing (`8,448 B`) for `fd46520032208bed`.
pub(super) fn lds_bytes(len: usize, fnv: u64) -> Option<u32> {
    if !enabled() {
        return None;
    }
    if len == HIST_LEN && fnv == HIST_FNV {
        return Some(HIST_LDS_BYTES);
    }
    None
}

/// Code replacement rules for `fd46520032208bed` (Wave32 vs Wave64 host variants)
/// and the two foliage mesh shaders (`89a622617919c92a` and `adc5c689b0552cc2`).
pub(super) fn code_rules() -> &'static [Code] {
    if !enabled() {
        return &[];
    }
    W3_CODE_HITS.fetch_add(1, Ordering::Relaxed);
    log_stage0("code_rules");
    if super::super::host_uses_wave32() {
        static RULES_W32: OnceLock<&'static [Code]> = OnceLock::new();
        RULES_W32.get_or_init(|| build_code_rules(true))
    } else {
        static RULES_W64: OnceLock<&'static [Code]> = OnceLock::new();
        RULES_W64.get_or_init(|| build_code_rules(false))
    }
}

fn build_code_rules(wave32_host: bool) -> &'static [Code] {
    let hist_words: &'static [u32] = Box::leak(build_hist_words(wave32_host).into_boxed_slice());
    static FOLIAGE_WORDS: OnceLock<(&'static [u32], &'static [u32])> = OnceLock::new();
    let &(skin_words, rigid_words) = FOLIAGE_WORDS.get_or_init(|| {
        (
            Box::leak(build_foliage_wind(&SKIN_CFG).into_boxed_slice()),
            Box::leak(build_foliage_wind(&RIGID_CFG).into_boxed_slice()),
        )
    });
    let rules = vec![
        Code {
            len: HIST_LEN,
            fnv: HIST_FNV,
            from: 0x001c,
            to: 0x0a7c,
            words: hist_words,
            every_host: true,
        },
        Code {
            len: FOLIAGE_SKIN_LEN,
            fnv: FOLIAGE_SKIN_FNV,
            from: SKIN_CFG.wind_start,
            to: SKIN_CFG.wind_end,
            words: skin_words,
            every_host: true,
        },
        Code {
            len: FOLIAGE_RIGID_LEN,
            fnv: FOLIAGE_RIGID_FNV,
            from: RIGID_CFG.wind_start,
            to: RIGID_CFG.wind_end,
            words: rigid_words,
            every_host: true,
        },
    ];
    Box::leak(rules.into_boxed_slice())
}

// ============================================================================
// Minimal Pure-Rust GFX10 Assembler (`Asm`)
// ============================================================================

const VCC_LO: u8 = 106;
const EXEC_LO: u8 = 126;
const LIT: u32 = 255;

// Inline constants (shared 8/9-bit source operand encoding).
const K_0: u32 = 128;
const K_1: u32 = 129;
const K_2: u32 = 130;
const K_3: u32 = 131;
const K_4: u32 = 132;
const K_5: u32 = 133;
const K_6: u32 = 134;
const K_8: u32 = 136;
const K_12: u32 = 140;
const K_16: u32 = 144;
const K_28: u32 = 156;
const K_31: u32 = 159;
const K_32: u32 = 160;
const K_60: u32 = 188;
const K_64: u32 = 192;
const K_NEG_1: u32 = 193;
const F_HALF: u32 = 240;
const F_NEG_HALF: u32 = 241;
const F_1: u32 = 242;
const F_NEG_1: u32 = 243;
const F_2: u32 = 244;
const F_NEG_2: u32 = 245;

#[inline]
const fn s(r: u8) -> u32 {
    r as u32
}

#[inline]
const fn v(r: u8) -> u32 {
    256 + r as u32
}

const DIM_1D: u8 = 0;
const DIM_2D: u8 = 1;
const DIM_3D: u8 = 2;

const ABS0: u8 = 1;
const ABS1: u8 = 2;
const NEG0: u8 = 1;
const NEG1: u8 = 2;
const NEG2: u8 = 4;

struct Asm {
    base_offset: usize,
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize)>, // (word_index_of_branch, label_id)
}

impl Asm {
    fn new(base_offset: usize) -> Self {
        Self {
            base_offset,
            words: Vec::new(),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    fn cur_byte_offset(&self) -> usize {
        self.base_offset + self.words.len() * 4
    }

    fn label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    fn bind(&mut self, id: usize) {
        assert!(self.labels[id].is_none(), "label {id} bound twice");
        self.labels[id] = Some(self.words.len());
    }

    fn finish(mut self) -> Vec<u32> {
        for (at, lbl) in self.fixups {
            let target = self.labels[lbl].expect("unbound label");
            let delta = target as isize - (at as isize + 1);
            let imm = i16::try_from(delta).expect("branch delta overflow") as u16;
            self.words[at] = (self.words[at] & 0xFFFF_0000) | u32::from(imm);
        }
        self.words
    }

    fn op(enc: Encoding, name: &str) -> u32 {
        u32::from(opcode(enc, name).unwrap_or_else(|| panic!("unknown GFX10 op {enc:?} {name}")))
    }

    // ---- Scalar ALU & Control ----

    fn sop1(&mut self, name: &str, sdst: u8, ssrc0: u32, lit: Option<u32>) {
        debug_assert!(sdst < 128 && ssrc0 < 256);
        let op = Self::op(Encoding::Sop1, name);
        self.words
            .push(0xBE80_0000 | (u32::from(sdst) << 16) | (op << 8) | ssrc0);
        if ssrc0 == LIT {
            self.words.push(lit.expect("missing literal for SOP1"));
        }
    }

    fn sop2(&mut self, name: &str, sdst: u8, ssrc0: u32, ssrc1: u32, lit: Option<u32>) {
        debug_assert!(sdst < 128 && ssrc0 < 256 && ssrc1 < 256);
        let op = Self::op(Encoding::Sop2, name);
        self.words.push(
            0x8000_0000 | (op << 23) | (u32::from(sdst) << 16) | (ssrc1 << 8) | ssrc0,
        );
        if ssrc0 == LIT || ssrc1 == LIT {
            self.words.push(lit.expect("missing literal for SOP2"));
        }
    }

    fn sopc(&mut self, name: &str, ssrc0: u32, ssrc1: u32, lit: Option<u32>) {
        debug_assert!(ssrc0 < 256 && ssrc1 < 256);
        let op = Self::op(Encoding::Sopc, name);
        self.words
            .push(0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0);
        if ssrc0 == LIT || ssrc1 == LIT {
            self.words.push(lit.expect("missing literal for SOPC"));
        }
    }

    fn sopp(&mut self, name: &str, imm: u16) {
        let op = Self::op(Encoding::Sopp, name);
        self.words.push(0xBF80_0000 | (op << 16) | u32::from(imm));
    }

    fn br(&mut self, name: &str, lbl: usize) {
        let at = self.words.len();
        self.sopp(name, 0);
        self.fixups.push((at, lbl));
    }

    fn branch_abs_byte(&mut self, target_byte: usize) {
        let next_byte = self.cur_byte_offset() + 4;
        let delta_words = (target_byte as isize - next_byte as isize) / 4;
        let imm = i16::try_from(delta_words).expect("abs branch delta overflow") as u16;
        self.sopp("s_branch", imm);
    }

    fn s_getpc_addr(&mut self, dst_lo: u8, target_byte: usize) {
        debug_assert!(dst_lo & 1 == 0);
        let pc_after = self.cur_byte_offset() + 4;
        let delta = (target_byte as isize - pc_after as isize) as i32 as u32;
        self.sop1("s_getpc_b64", dst_lo, 0, None);
        self.sop2("s_add_u32", dst_lo, s(dst_lo), LIT, Some(delta));
        self.sop2("s_addc_u32", dst_lo + 1, s(dst_lo + 1), K_0, None);
    }

    fn s_mov_b32(&mut self, dst: u8, src: u32) {
        self.sop1("s_mov_b32", dst, src, None);
    }

    fn s_mov_lit(&mut self, dst: u8, lit: u32) {
        self.sop1("s_mov_b32", dst, LIT, Some(lit));
    }

    fn s_mov_b64(&mut self, dst: u8, src: u32) {
        self.sop1("s_mov_b64", dst, src, None);
    }

    fn s_and_saveexec_b64(&mut self, dst: u8, src: u32) {
        self.sop1("s_and_saveexec_b64", dst, src, None);
    }

    fn s_waitcnt_lgkm0(&mut self) {
        self.sopp("s_waitcnt", 0xC07F);
    }

    fn s_waitcnt_vm0(&mut self) {
        self.sopp("s_waitcnt", 0x3F70);
    }

    fn s_barrier(&mut self) {
        self.sopp("s_barrier", 0);
    }

    fn s_endpgm(&mut self) {
        self.sopp("s_endpgm", 0);
    }

    // ---- SMEM ----

    fn smem(&mut self, name: &str, sdata: u8, sbase: u8, offset: u32, soffset: u8) {
        debug_assert!(sbase & 1 == 0 && offset < (1 << 20));
        let op = Self::op(Encoding::Smem, name);
        let w0 = 0xF400_0000 | (op << 18) | (u32::from(sdata) << 6) | u32::from(sbase >> 1);
        let w1 = (u32::from(soffset) << 25) | (offset & 0x001F_FFFF);
        self.words.push(w0);
        self.words.push(w1);
    }

    // ---- VALU ----

    fn vop1(&mut self, name: &str, vdst: u8, src0: u32, lit: Option<u32>) {
        let op = Self::op(Encoding::Vop1, name);
        self.words
            .push(0x7E00_0000 | (u32::from(vdst) << 17) | (op << 9) | (src0 & 0x1FF));
        if src0 == LIT {
            self.words.push(lit.expect("missing literal for VOP1"));
        }
    }

    fn vop2(&mut self, name: &str, vdst: u8, src0: u32, vsrc1: u8, lit: Option<u32>) {
        let op = Self::op(Encoding::Vop2, name);
        self.words.push(
            (op << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF),
        );
        if src0 == LIT {
            self.words.push(lit.expect("missing literal for VOP2"));
        }
    }

    fn vopc(&mut self, name: &str, src0: u32, vsrc1: u8, lit: Option<u32>) {
        let op = Self::op(Encoding::Vopc, name);
        self.words
            .push(0x7C00_0000 | (op << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF));
        if src0 == LIT {
            self.words.push(lit.expect("missing literal for VOPC"));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vop3(
        &mut self,
        name: &str,
        vdst: u8,
        src0: u32,
        src1: u32,
        src2: u32,
        clamp: bool,
        abs: u8,
        neg: u8,
        lit: Option<u32>,
    ) {
        let op = Self::op(Encoding::Vop3, name);
        let w0 = 0xD400_0000
            | (op << 16)
            | (u32::from(clamp) << 15)
            | (u32::from(abs & 7) << 8)
            | u32::from(vdst);
        let w1 = (u32::from(neg & 7) << 29)
            | ((src2 & 0x1FF) << 18)
            | ((src1 & 0x1FF) << 9)
            | (src0 & 0x1FF);
        self.words.push(w0);
        self.words.push(w1);
        if src0 == LIT || src1 == LIT || src2 == LIT {
            self.words.push(lit.expect("missing literal for VOP3"));
        }
    }

    fn v_mov_b32(&mut self, dst: u8, src: u32) {
        self.vop1("v_mov_b32", dst, src, None);
    }

    fn v_fma_f32(&mut self, dst: u8, a: u32, b: u32, c: u32, clamp: bool, neg: u8) {
        self.vop3("v_fma_f32", dst, a, b, c, clamp, 0, neg, None);
    }

    fn v_fma_lit(&mut self, dst: u8, a: u32, b: u32, c: u32, clamp: bool, neg: u8, lit: u32) {
        self.vop3("v_fma_f32", dst, a, b, c, clamp, 0, neg, Some(lit));
    }

    fn v_mul_f32_sat(&mut self, dst: u8, a: u32, b: u32) {
        self.vop3("v_mul_legacy_f32", dst, a, b, 0, true, 0, 0, None);
    }

    fn v_add_f32_sat(&mut self, dst: u8, a: u32, b: u32) {
        self.vop3("v_add_f32", dst, a, b, 0, true, 0, 0, None);
    }

    fn v_sub_f32_sat(&mut self, dst: u8, a: u32, b: u32) {
        self.vop3("v_sub_f32", dst, a, b, 0, true, 0, 0, None);
    }

    fn v_cndmask(&mut self, dst: u8, f_val: u32, t_val: u32, mask_s: u8, lit: Option<u32>) {
        self.vop3("v_cndmask_b32", dst, f_val, t_val, s(mask_s), false, 0, 0, lit);
    }

    fn v_cmp3(&mut self, name: &str, sdst: u8, a: u32, b: u32, abs: u8, lit: Option<u32>) {
        self.vop3(name, sdst, a, b, 0, false, abs, 0, lit);
    }

    // ---- DS ----

    fn ds(&mut self, name: &str, vdst: u8, vaddr: u8, vdata0: u8, vdata1: u8, off0: u8, off1: u8) {
        let op = Self::op(Encoding::Ds, name);
        let w0 = 0xD800_0000 | (op << 18) | (u32::from(off1) << 8) | u32::from(off0);
        let w1 = (u32::from(vdst) << 24)
            | (u32::from(vdata1) << 16)
            | (u32::from(vdata0) << 8)
            | u32::from(vaddr);
        self.words.push(w0);
        self.words.push(w1);
    }

    // ---- MUBUF ----

    #[allow(clippy::too_many_arguments)]
    fn mubuf(
        &mut self,
        name: &str,
        vdata: u8,
        vaddr: u8,
        srsrc: u8,
        soffset: u32,
        offset: u16,
        offen: bool,
        idxen: bool,
    ) {
        debug_assert!(srsrc & 3 == 0 && offset < 4096);
        let op = Self::op(Encoding::Mubuf, name);
        let w0 = 0xE000_0000
            | ((op >> 7) << 25)
            | ((op & 0x7F) << 18)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(offset);
        let w1 = ((soffset & 0xFF) << 24)
            | (u32::from(srsrc >> 2) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        self.words.push(w0);
        self.words.push(w1);
    }

    // ---- GLOBAL ----

    fn global_load_dword(&mut self, vdst: u8, vaddr: u8, saddr: u8, offset: u16) {
        debug_assert!(offset < 2048);
        let op = Self::op(Encoding::Global, "global_load_dword");
        let w0 = 0xDC00_0000 | (op << 18) | (2 << 14) | u32::from(offset & 0xFFF);
        let w1 = (u32::from(vdst) << 24) | (u32::from(saddr) << 16) | u32::from(vaddr);
        self.words.push(w0);
        self.words.push(w1);
    }

    // ---- MIMG ----

    #[allow(clippy::too_many_arguments)]
    fn mimg(
        &mut self,
        name: &str,
        vdata: u8,
        vaddrs: &[u8],
        srsrc: u8,
        ssamp: Option<u8>,
        dmask: u8,
        dim: u8,
        unorm: bool,
        a16: bool,
    ) {
        debug_assert!(!vaddrs.is_empty() && vaddrs.len() <= 5);
        debug_assert!(srsrc & 3 == 0);
        let op = Self::op(Encoding::Mimg, name);
        let nsa_dwords = if vaddrs.len() > 1 {
            ((vaddrs.len() - 1).div_ceil(4)) as u32
        } else {
            0
        };
        let w0 = 0xF000_0000
            | ((op & 0x7F) << 18)
            | (u32::from(unorm) << 12)
            | (u32::from(dmask & 0xF) << 8)
            | (u32::from(dim & 7) << 3)
            | (nsa_dwords << 1)
            | (op >> 7);
        let samp_field = ssamp.map_or(0, |r| {
            debug_assert!(r & 3 == 0);
            u32::from(r >> 2)
        });
        let w1 = (u32::from(a16) << 30)
            | (samp_field << 21)
            | (u32::from(srsrc >> 2) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddrs[0]);
        self.words.push(w0);
        self.words.push(w1);
        if nsa_dwords > 0 {
            let mut extra = 0u32;
            for (i, &reg) in vaddrs[1..].iter().enumerate() {
                extra |= u32::from(reg) << (8 * i);
            }
            self.words.push(extra);
        }
    }
}

// ============================================================================
// Shader 1: `fd46520032208bed` (`CS_LuminanceHistogram`)
// ============================================================================

fn build_hist_words(wave32_host: bool) -> Vec<u32> {
    let mut a = Asm::new(0x001c);

    // Entry inputs (preserved from original header 0x0000..0x001c):
    //   s4 = tB, s5 = tA, s6 = gid.x, s7 = gid.y, v0 = gtid.x, v1 = gtid.y
    a.s_mov_b32(92, s(5));
    a.s_mov_b32(93, K_0);
    a.s_mov_b32(5, K_0);

    // Load descriptors: tex_a, tex_b, tex_lut, buf_exp, cb.
    a.smem("s_load_dwordx8", 40, 92, 0x40, NULL); // s[40:47] = tex_a
    a.smem("s_load_dwordx8", 48, 92, 0x20, NULL); // s[48:55] = tex_b
    a.smem("s_load_dwordx8", 56, 92, 0x00, NULL); // s[56:63] = tex_lut
    a.smem("s_load_dwordx4", 72, 4, 0x80, NULL);  // s[72:75] = buf_exp
    a.smem("s_load_dwordx4", 0, 92, 0x80, NULL);  // s[0:3]   = cb

    // Compute tid = (v0 << 3) + v1 and bank-conflict-free LDS base = tid * 132 (33 dwords * 4 B).
    a.vop3("v_lshl_add_u32", 4, v(0), K_3, v(1), false, 0, 0, None);
    a.vop3("v_mul_lo_u32", 4, v(4), LIT, 0, false, 0, 0, Some(132));
    // base_x = (gid.x << 6) + gtid.x -> v5; base_y = (gid.y << 6) + gtid.y -> v6.
    a.vop3("v_lshl_add_u32", 5, s(6), K_6, v(0), false, 0, 0, None);
    a.vop3("v_lshl_add_u32", 6, s(7), K_6, v(1), false, 0, 0, None);

    // Clear this thread's 32 histogram bins at g_lds[tid][0..31] (stride 33 dwords = 132 B).
    // On Wave32/Intel: `OWN_PART_LDS` drops all write-after-write barriers -> plain `ds_write_b32`.
    // On Wave64 (`amd_w64`): `lds_fences` coalesces `ds_and_b32(..., 0)` (commuting) -> 0 loop fences!
    let clear_op = if wave32_host {
        "ds_write_b32"
    } else {
        "ds_and_b32"
    };
    a.v_mov_b32(10, K_0);
    a.v_mov_b32(11, v(4));
    a.s_mov_b32(101, K_0);
    let lbl_clear = a.label();
    a.bind(lbl_clear);
    a.ds(clear_op, 0, 11, 10, 0, 0, 0);
    a.ds(clear_op, 0, 11, 10, 0, 4, 0);
    a.ds(clear_op, 0, 11, 10, 0, 8, 0);
    a.ds(clear_op, 0, 11, 10, 0, 12, 0);
    a.vop2("v_add_nc_u32", 11, K_16, 11, None);
    a.sop2("s_add_i32", 101, s(101), K_1, None);
    a.sopc("s_cmp_lt_u32", s(101), K_8, None);
    a.br("s_cbranch_scc1", lbl_clear);

    // On Wave64 (`amd_w64`), place 1 explicit barrier between `ds_and_b32` clear and `ds_add_u32`
    // accumulate so `lds_fences` places ZERO fences inside the 64x pixel loop (2 total barriers).
    if !wave32_host {
        a.s_barrier();
    }

    // Hoist ALL 3 constant tex_lut loads out of the 64x loop.
    a.s_waitcnt_lgkm0();
    a.v_mov_b32(2, K_4);
    a.mimg("image_load", 2, &[2], 56, None, 0x6, DIM_2D, true, true);
    a.v_mov_b32(14, K_2);
    a.mimg("image_load", 14, &[14], 56, None, 0x7, DIM_2D, true, true);
    a.v_mov_b32(17, K_3);
    a.mimg("image_load", 17, &[17], 56, None, 0x7, DIM_2D, true, true);

    // Load all CB fields & hoisted exposure_scale (`buf_exp[0]`).
    a.smem("s_buffer_load_dwordx4", 76, 0, 0xF0, NULL);
    a.smem("s_buffer_load_dwordx16", 8, 0, 0x70, NULL);
    a.smem("s_buffer_load_dwordx2", 4, 0, 0x00, NULL);
    a.smem("s_buffer_load_dwordx4", 80, 0, 0x10, NULL);
    a.smem("s_buffer_load_dword", 98, 0, 0x2C, NULL);
    a.smem("s_buffer_load_dwordx16", 24, 0, 0x30, NULL);
    a.s_waitcnt_lgkm0();
    a.smem("s_buffer_load_dword", 29, 0, 0xE0, NULL);
    a.smem("s_buffer_load_dword", 30, 72, 0x00, NULL);
    a.smem("s_buffer_load_dwordx4", 84, 0, 0xD0, NULL);
    a.smem("s_buffer_load_dwordx8", 64, 0, 0xB0, NULL);

    // Static sampler s0 words (loaded once outside the loop).
    a.s_mov_lit(88, 0x0000_0092);
    a.s_mov_lit(89, 0x00C0_0000);
    a.s_mov_lit(90, 0x1450u32 << 16);
    a.s_mov_b32(91, K_0);

    a.s_waitcnt_lgkm0();
    a.s_waitcnt_vm0();

    // Hoist log2 range & reciprocal out of the 64x loop.
    const EPS: u32 = 0x322B_CC77;
    a.vop2("v_add_f32", 7, LIT, 2, Some(EPS));
    a.vop2("v_add_f32", 8, LIT, 3, Some(EPS));
    a.vop1("v_log_f32", 7, v(7), None);
    a.vop1("v_log_f32", 8, v(8), None);
    a.vop2("v_sub_f32", 8, v(8), 7, None);
    a.vop2("v_max_f32", 8, LIT, 8, Some(EPS));
    a.vop1("v_rcp_f32", 9, v(8), None);

    // Precompute vertical & horizontal spline endpoints ONCE (hoisted out of 64x loop).
    for i in 0..6u8 {
        a.v_mov_b32(40 + i, v(14 + i));
    }
    for c in 0..3u8 {
        a.v_fma_f32(10 + c, s(14), v(40), s(32 + c), false, 0);
        a.vop2("v_max_f32", 10 + c, s(29), 10 + c, None);
    }
    for c in 0..3u8 {
        a.v_fma_f32(13 + c, s(15), v(41), s(36 + c), false, 0);
        a.vop2("v_max_f32", 13 + c, s(29), 13 + c, None);
    }
    for c in 0..3u8 {
        a.v_fma_f32(19 + c, s(16), v(42), s(8 + c), false, 0);
        a.vop2("v_max_f32", 19 + c, s(29), 19 + c, None);
    }
    for c in 0..3u8 {
        a.vop2("v_add_f32", 46, v(19 + c), 10 + c, None);
        a.v_fma_f32(46, v(46), F_HALF, v(13 + c), false, NEG2);
        a.v_fma_f32(13 + c, s(86), v(46), v(13 + c), false, 0);
        a.vop2("v_sub_f32", 16 + c, v(13 + c), 10 + c, None);
        a.vop2("v_sub_f32", 19 + c, v(19 + c), 13 + c, None);
    }

    for c in 0..3u8 {
        a.v_fma_f32(22 + c, s(71), v(43), s(17 + c), false, 0);
        a.vop2("v_max_f32", 22 + c, s(29), 22 + c, None);
    }
    for c in 0..3u8 {
        a.v_fma_f32(25 + c, s(84), v(44), s(21 + c), false, 0);
        a.vop2("v_max_f32", 25 + c, s(29), 25 + c, None);
    }
    for c in 0..3u8 {
        a.v_fma_f32(31 + c, s(85), v(45), s(65 + c), false, 0);
        a.vop2("v_max_f32", 31 + c, s(29), 31 + c, None);
    }
    for c in 0..3u8 {
        a.vop2("v_add_f32", 46, v(31 + c), 22 + c, None);
        a.v_fma_f32(46, v(46), F_HALF, v(25 + c), false, NEG2);
        a.v_fma_f32(25 + c, s(87), v(46), v(25 + c), false, 0);
        a.vop2("v_sub_f32", 28 + c, v(25 + c), 22 + c, None);
        a.vop2("v_sub_f32", 31 + c, v(31 + c), 25 + c, None);
    }

    // Outer Y loop: dy = 0, 8, ..., 56
    a.s_mov_b32(99, K_0);
    let lbl_y_loop = a.label();
    let lbl_y_next = a.label();
    a.bind(lbl_y_loop);

    a.vop2("v_add_nc_u32", 46, s(99), 6, None);
    a.vopc("v_cmp_gt_u32", s(79), 46, None);
    a.s_and_saveexec_b64(96, s(VCC_LO));
    a.br("s_cbranch_execz", lbl_y_next);

    a.vop1("v_cvt_f32_u32", 46, v(46), None);
    a.vop2("v_add_f32", 46, F_HALF, 46, None);
    a.vop2("v_mul_legacy_f32", 34, s(77), 46, None);
    a.v_fma_f32(35, s(77), v(46), s(81), false, NEG2);

    // Vertical color grade (hoisted out of inner x-loop).
    a.v_fma_f32(47, s(77), v(46), s(39), true, NEG2);
    a.v_mul_f32_sat(47, s(12), v(47));
    a.v_sub_f32_sat(47, v(47), s(11));
    a.v_mul_f32_sat(48, s(13), v(34));
    a.v_add_f32_sat(48, s(35), v(48));
    for c in 0..3u8 {
        a.v_fma_f32(36 + c, v(16 + c), v(48), v(10 + c), false, 0);
        a.v_fma_f32(49, v(19 + c), v(47), v(13 + c), false, 0);
        a.vop2("v_sub_f32", 49, v(49), 36 + c, None);
        a.v_fma_f32(36 + c, v(49), v(34), v(36 + c), false, 0);
    }

    // Inner X loop: dx = 0, 8, ..., 56
    a.s_mov_b32(100, K_0);
    let lbl_x_loop = a.label();
    let lbl_x_next = a.label();
    a.bind(lbl_x_loop);

    a.vop2("v_add_nc_u32", 46, s(100), 5, None);
    a.vopc("v_cmp_gt_u32", s(78), 46, None);
    a.s_and_saveexec_b64(94, s(VCC_LO));
    a.br("s_cbranch_execz", lbl_x_next);

    a.vop1("v_cvt_f32_u32", 46, v(46), None);
    a.vop2("v_add_f32", 46, F_HALF, 46, None);
    a.vop2("v_mul_legacy_f32", 39, s(76), 46, None);

    a.mimg("image_sample_lz", 41, &[39, 34], 48, Some(88), 0x7, DIM_2D, false, false);

    a.v_fma_f32(47, s(76), v(46), s(64), true, NEG2);
    a.v_mul_f32_sat(47, s(69), v(47));
    a.v_sub_f32_sat(47, v(47), s(68));
    a.v_mul_f32_sat(48, s(70), v(39));
    a.v_add_f32_sat(48, s(20), v(48));
    for c in 0..3u8 {
        a.v_fma_f32(49 + c, v(28 + c), v(48), v(22 + c), false, 0);
        a.v_fma_f32(52, v(31 + c), v(47), v(25 + c), false, 0);
        a.vop2("v_sub_f32", 52, v(52), 49 + c, None);
        a.v_fma_f32(49 + c, v(52), v(39), v(49 + c), false, 0);
    }

    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 41 + c, v(36 + c), 41 + c, None);
        a.vop2("v_mul_legacy_f32", 41 + c, v(41 + c), 49 + c, None);
    }

    let lbl_no_blend = a.label();
    a.sopc("s_cmp_eq_u32", s(4), K_0, None);
    a.br("s_cbranch_scc1", lbl_no_blend);

    a.v_mov_b32(47, K_0);
    let lbl_no_vign = a.label();
    a.sopc("s_cmp_eq_u32", s(98), K_0, None);
    a.br("s_cbranch_scc1", lbl_no_vign);

    a.vop2("v_subrev_f32", 47, s(80), 39, None);
    a.vop2("v_mul_legacy_f32", 48, s(26), 47, None);
    a.v_fma_f32(48, s(27), v(35), v(48), false, 0);
    a.vop2("v_mul_legacy_f32", 48, s(83), 48, None);
    a.vop2("v_mul_legacy_f32", 47, s(24), 47, None);
    a.v_fma_f32(47, s(25), v(35), v(47), false, 0);
    a.vop2("v_mul_legacy_f32", 47, s(82), 47, None);
    a.v_fma_f32(48, v(48), v(48), s(28), false, NEG2);
    a.v_fma_f32(48, v(47), v(47), v(48), false, 0);
    a.vop2("v_mul_legacy_f32", 47, s(31), 48, None);
    a.vop2("v_max_f32", 47, K_0, 47, None);

    a.s_mov_b64(72, s(EXEC_LO));
    a.vopc("v_cmpx_gt_f32", F_1, 47, None);
    a.vop2("v_mul_legacy_f32", 47, LIT, 47, Some(0xC120_0000));
    a.vop1("v_exp_f32", 47, v(47), None);
    a.vop2("v_sub_f32", 47, F_1, 47, None);
    a.sop2("s_andn2_b64", EXEC_LO, s(72), s(EXEC_LO), None);
    a.vop2("v_add_f32", 48, F_NEG_2, 47, None);
    a.vop2("v_add_f32", 47, F_NEG_1, 47, None);
    a.vop2("v_mul_legacy_f32", 48, LIT, 48, Some(0x4120_0000));
    a.vopc("v_cmp_lt_f32", K_0, 47, None);
    a.vop1("v_exp_f32", 48, v(48), None);
    a.vop2("v_cndmask_b32", 47, K_0, 48, None);
    a.vop2("v_add_f32", 47, LIT, 47, Some(0x3F7F_8034));
    a.s_mov_b64(EXEC_LO, s(72));
    a.v_mul_f32_sat(47, s(98), v(47));

    a.bind(lbl_no_vign);
    a.mimg("image_sample_lz", 49, &[39, 34], 40, Some(88), 0x7, DIM_2D, false, false);
    a.v_fma_f32(47, v(47), s(5), s(4), true, 0);
    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        a.vop2("v_sub_f32", 49 + c, v(49 + c), 41 + c, None);
        a.v_fma_f32(41 + c, v(49 + c), v(47), v(41 + c), false, 0);
    }

    a.bind(lbl_no_blend);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 41 + c, s(30), 41 + c, None);
    }
    a.vop2("v_mul_legacy_f32", 46, LIT, 42, Some(0x3F37_2474));
    a.v_fma_lit(46, LIT, v(41), v(46), false, 0, 0x3E59_999A);
    a.v_fma_lit(46, LIT, v(43), v(46), false, 0, 0x3D93_A92A);

    a.vop2("v_max_f32", 46, v(2), 46, None);
    a.vop2("v_min_f32", 46, v(3), 46, None);
    a.vop2("v_add_f32", 46, LIT, 46, Some(EPS));
    a.vop1("v_log_f32", 46, v(46), None);
    a.vop2("v_sub_f32", 46, v(46), 7, None);
    a.v_mul_f32_sat(46, v(9), v(46));

    a.vop2("v_mul_legacy_f32", 47, LIT, 46, Some(0x41F8_0000));
    a.vop2("v_mul_legacy_f32", 46, LIT, 46, Some(0x4400_0000));
    a.vop1("v_fract_f32", 50, v(47), None);
    a.vop1("v_cvt_u32_f32", 48, v(47), None);
    a.vop2("v_sub_f32", 51, F_1, 50, None);
    a.vop2("v_min_u32", 48, K_31, 48, None);
    a.vop2("v_add_nc_u32", 49, K_1, 48, None);
    a.vop2("v_min_u32", 49, K_31, 49, None);

    a.vop2("v_mul_legacy_f32", 52, LIT, 51, Some(0x4400_0000));
    a.vop2("v_mul_legacy_f32", 53, v(46), 51, None);
    a.vop1("v_cvt_u32_f32", 52, v(52), None);
    a.vop1("v_cvt_u32_f32", 53, v(53), None);
    a.vop2("v_and_b32", 52, LIT, 52, Some(0x0000_FFFF));
    a.vop3("v_lshl_or_b32", 52, v(53), K_16, v(52), false, 0, 0, None);

    a.vop2("v_mul_legacy_f32", 54, LIT, 50, Some(0x4400_0000));
    a.vop2("v_mul_legacy_f32", 55, v(46), 50, None);
    a.vop1("v_cvt_u32_f32", 54, v(54), None);
    a.vop1("v_cvt_u32_f32", 55, v(55), None);
    a.vop2("v_and_b32", 54, LIT, 54, Some(0x0000_FFFF));
    a.vop3("v_lshl_or_b32", 54, v(55), K_16, v(54), false, 0, 0, None);

    a.vop3("v_lshl_add_u32", 48, v(48), K_2, v(4), false, 0, 0, None);
    a.vop3("v_lshl_add_u32", 49, v(49), K_2, v(4), false, 0, 0, None);
    a.ds("ds_add_u32", 0, 48, 52, 0, 0, 0);
    a.ds("ds_add_u32", 0, 49, 54, 0, 0, 0);

    a.bind(lbl_x_next);
    a.s_mov_b64(EXEC_LO, s(94));
    a.sop2("s_add_i32", 100, s(100), K_8, None);
    a.sopc("s_cmp_lt_u32", s(100), K_64, None);
    a.br("s_cbranch_scc1", lbl_x_loop);

    a.bind(lbl_y_next);
    a.s_mov_b64(EXEC_LO, s(96));
    a.sop2("s_add_i32", 99, s(99), K_8, None);
    a.sopc("s_cmp_lt_u32", s(99), K_64, None);
    a.br("s_cbranch_scc1", lbl_y_loop);

    // Single Group Barrier + Exact Integer Reduction (bins 0..31)
    a.s_barrier();

    a.vop3("v_lshl_add_u32", 32, v(1), K_3, v(0), false, 0, 0, None);
    let lbl_end = a.label();
    a.vopc("v_cmpx_gt_u32", K_32, 32, None);
    a.br("s_cbranch_execz", lbl_end);

    a.v_mov_b32(10, K_0);
    a.v_mov_b32(11, K_0);
    a.vop2("v_lshlrev_b32", 12, K_2, 32, None);
    a.s_mov_b32(101, K_0);
    let lbl_red = a.label();
    a.bind(lbl_red);
    a.vop2("v_add_nc_u32", 13, LIT, 12, Some(264));
    a.ds("ds_read_b32", 14, 12, 0, 0, 0, 0);
    a.ds("ds_read_b32", 15, 12, 0, 0, 132, 0);
    a.ds("ds_read_b32", 16, 13, 0, 0, 0, 0);
    a.ds("ds_read_b32", 17, 13, 0, 0, 132, 0);
    a.s_waitcnt_lgkm0();
    for reg in 14..18u8 {
        a.vop2("v_and_b32", 18, LIT, reg, Some(0x0000_FFFF));
        a.vop2("v_lshrrev_b32", 19, K_16, reg, None);
        a.vop2("v_add_nc_u32", 10, v(10), 18, None);
        a.vop2("v_add_nc_u32", 11, v(11), 19, None);
    }
    a.vop2("v_add_nc_u32", 12, LIT, 12, Some(528));
    a.sop2("s_add_i32", 101, s(101), K_1, None);
    a.sopc("s_cmp_lt_u32", s(101), K_16, None);
    a.br("s_cbranch_scc1", lbl_red);

    a.vop1("v_cvt_f32_u32", 10, v(10), None);
    a.vop1("v_cvt_f32_u32", 11, v(11), None);
    a.vop2("v_mul_legacy_f32", 2, LIT, 10, Some(0x3B00_0000));
    a.vop2("v_mul_legacy_f32", 11, LIT, 11, Some(0x3B00_0000));
    a.vop2("v_mul_legacy_f32", 1, v(2), 7, None);
    a.v_fma_f32(1, v(11), v(8), v(1), false, 0);
    a.v_mov_b32(3, v(1));
    a.v_mov_b32(4, v(1));
    a.v_mov_b32(30, s(6));
    a.v_mov_b32(31, s(7));

    a.smem("s_load_dwordx8", 8, 92, 0x60, NULL);
    a.s_waitcnt_lgkm0();
    a.mimg("image_store", 1, &[30], 8, None, 0xF, DIM_3D, true, false);

    a.bind(lbl_end);
    a.s_endpgm();

    let words = a.finish();
    assert!(
        words.len() * 4 <= 0x0a7c - 0x001c,
        "fd465200 replacement too large: {} B > {} B",
        words.len() * 4,
        0x0a7c - 0x001c
    );
    words
}

// ============================================================================
// Shaders 2 & 3: `89a622617919c92a` (Skinned) & `adc5c689b0552cc2` (Rigid)
// ============================================================================

struct FoliageCfg {
    wind_start: usize,
    wind_end: usize,
    lut_base: usize,
    jitter_off: u32,
    wind_curve_off: u32,
    cam_cb_off: u32,
    // Live-in VGPRs (all <= v67, NEVER modified during wind body!)
    cur_inst_pos: [u8; 3],
    prev_inst_pos: [u8; 3],
    cur_r0: [u8; 3],
    cur_r1: [u8; 3],
    cur_r2: [u8; 3],
    prev_r0: [u8; 3],
    prev_r1: [u8; 3],
    prev_r2: [u8; 3],
    raw_local_pos: [u8; 3],
    cur_local_pos_in: [u8; 3],
    cur_local_n: [u8; 3],
    cur_local_t: [u8; 3],
    local_b: [u8; 3],
    branch_idx: u8,
    vtx_col_y: u8,
    vtx_col_z: u8,
    inst_seed_in: u8,
    wind_fade_dist_in: u8,
    // Live-out VGPRs (written ONLY at wind exit!)
    cur_pos_out: [u8; 3],
    prev_delta_out: [u8; 3],
}

const SKIN_CFG: FoliageCfg = FoliageCfg {
    wind_start: 0x1024,
    wind_end: 0x79d4,
    lut_base: 0x7e04,
    jitter_off: 0x00e0,
    wind_curve_off: 0x0160,
    cam_cb_off: 0x0180,
    cur_inst_pos: [41, 36, 23],
    prev_inst_pos: [45, 40, 31],
    cur_r0: [32, 33, 34],
    cur_r1: [24, 25, 26],
    cur_r2: [18, 19, 20],
    prev_r0: [42, 43, 44],
    prev_r1: [37, 38, 39],
    prev_r2: [28, 29, 30],
    raw_local_pos: [47, 48, 46],
    cur_local_pos_in: [62, 63, 64],
    cur_local_n: [53, 51, 49],
    cur_local_t: [54, 52, 50],
    local_b: [21, 27, 35],
    branch_idx: 55,
    vtx_col_y: 10,
    vtx_col_z: 11,
    inst_seed_in: 61,
    wind_fade_dist_in: 65,
    cur_pos_out: [66, 63, 62],
    prev_delta_out: [67, 65, 61],
};

const RIGID_CFG: FoliageCfg = FoliageCfg {
    wind_start: 0x0be0,
    wind_end: 0x7590,
    lut_base: 0x79b0,
    jitter_off: 0x00c0,
    wind_curve_off: 0x0120,
    cam_cb_off: 0x0140,
    cur_inst_pos: [50, 38, 46],
    prev_inst_pos: [10, 39, 52],
    cur_r0: [34, 35, 36],
    cur_r1: [30, 31, 32],
    cur_r2: [25, 26, 27],
    prev_r0: [47, 48, 49],
    prev_r1: [40, 41, 42],
    prev_r2: [43, 44, 45],
    raw_local_pos: [9, 8, 7],
    cur_local_pos_in: [9, 8, 7],
    cur_local_n: [11, 16, 15],
    cur_local_t: [23, 22, 21],
    local_b: [33, 37, 28],
    branch_idx: 58,
    vtx_col_y: 53,
    vtx_col_z: 54,
    inst_seed_in: 59,
    wind_fade_dist_in: 60,
    cur_pos_out: [63, 62, 61],
    prev_delta_out: [65, 60, 59],
};

/// Emit 24-bit 2D PCG hash `pcg2d_24(seed)` -> `(a_dst, b_dst)`.
/// Uses `v_mad_u32_u24` (matches console hardware 24-bit masking bit-for-bit).
fn emit_pcg2d_24(a: &mut Asm, seed: u8, dst_a: u8, dst_b: u8, tmp: u8, s_k: u8, s_c: u8) {
    a.vop3("v_mad_u32_u24", dst_a, v(seed), s(s_k), s(s_c), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", dst_b, v(dst_a), s(s_k), s(s_c), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", dst_a, v(dst_b), s(s_k), v(dst_a), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", dst_b, v(dst_a), s(s_k), v(dst_b), false, 0, 0, None);
    a.vop2("v_lshrrev_b32", tmp, K_12, dst_a, None);
    a.vop2("v_xor_b32", dst_a, v(tmp), dst_a, None);
    a.vop2("v_lshrrev_b32", tmp, K_12, dst_b, None);
    a.vop2("v_xor_b32", dst_b, v(tmp), dst_b, None);
    a.vop3("v_mad_u32_u24", dst_a, v(dst_b), s(s_k), v(dst_a), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", dst_b, v(dst_a), s(s_k), v(dst_b), false, 0, 0, None);
    a.vop2("v_lshrrev_b32", tmp, K_12, dst_a, None);
    a.vop2("v_xor_b32", dst_a, v(tmp), dst_a, None);
    a.vop2("v_lshrrev_b32", tmp, K_12, dst_b, None);
    a.vop2("v_xor_b32", dst_b, v(tmp), dst_b, None);
    a.vop2("v_and_b32", dst_a, LIT, dst_a, Some(0x00FF_FFFF));
    a.vop2("v_and_b32", dst_b, LIT, dst_b, Some(0x00FF_FFFF));
}

/// Emit 24-bit 3D Feistel mix in-place on `(vx, vy, vz)` using `tmp`.
fn emit_pcg3d_feistel(a: &mut Asm, vx: u8, vy: u8, vz: u8, tmp: u8) {
    a.vop3("v_mad_u32_u24", vx, v(vy), v(vz), v(vx), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", vy, v(vx), v(vz), v(vy), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", vz, v(vx), v(vy), v(vz), false, 0, 0, None);
    for r in [vx, vy, vz] {
        a.vop2("v_lshrrev_b32", tmp, K_12, r, None);
        a.vop2("v_xor_b32", r, v(tmp), r, None);
    }
    a.vop3("v_mad_u32_u24", vx, v(vy), v(vz), v(vx), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", vy, v(vx), v(vz), v(vy), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", vz, v(vx), v(vy), v(vz), false, 0, 0, None);
    for r in [vx, vy, vz] {
        a.vop2("v_and_b32", r, LIT, r, Some(0x00FF_FFFF));
    }
}

/// Safe normalize 2D in-place `(vx, vy)` using scratch `t0`.
fn emit_safe_norm2(a: &mut Asm, vx: u8, vy: u8, t0: u8) {
    a.vop2("v_mul_legacy_f32", t0, v(vx), vx, None);
    a.v_fma_f32(t0, v(vy), v(vy), v(t0), false, 0);
    a.vopc("v_cmp_lt_f32", K_0, t0, None); // 0 < d
    a.vop1("v_rsq_f32", t0, v(t0), None);
    a.vop2("v_cndmask_b32", t0, K_0, t0, None);
    a.vop2("v_mul_legacy_f32", vx, v(vx), t0, None);
    a.vop2("v_mul_legacy_f32", vy, v(vy), t0, None);
}

/// Safe normalize 3D in-place `(vx, vy, vz)` using scratch `t0`.
fn emit_safe_norm3(a: &mut Asm, vx: u8, vy: u8, vz: u8, t0: u8) {
    a.vop2("v_mul_legacy_f32", t0, v(vx), vx, None);
    a.v_fma_f32(t0, v(vy), v(vy), v(t0), false, 0);
    a.v_fma_f32(t0, v(vz), v(vz), v(t0), false, 0);
    a.vopc("v_cmp_lt_f32", K_0, t0, None);
    a.vop1("v_rsq_f32", t0, v(t0), None);
    a.vop2("v_cndmask_b32", t0, K_0, t0, None);
    a.vop2("v_mul_legacy_f32", vx, v(vx), t0, None);
    a.vop2("v_mul_legacy_f32", vy, v(vy), t0, None);
    a.vop2("v_mul_legacy_f32", vz, v(vz), t0, None);
}

/// Exact NaN-safe cantilever displacement writing `out_d[0..3]` and `(sl_u, sl_v)`.
/// Uses `t0..t5` (6 scratch VGPRs) and `s[0:5]` (3 scratch masks).
#[allow(clippy::too_many_arguments)]
fn emit_cantilever_disp(
    a: &mut Asm,
    u: [u8; 3],
    bv: [u8; 3],
    ax: [u8; 3],
    s_val: u8,
    c2: u8,
    c4: u8,
    d1: u8,
    d3: u8,
    branch_len: u8,
    fu: u8,
    fv: u8,
    sl_u: u8,
    sl_v: u8,
    out_d: [u8; 3],
    t0: u8,
    t1: u8,
    t2: u8,
    t3: u8,
    t4: u8,
    t5: u8,
) {
    // s2 = s*s -> t0; s4 = s2*s2 -> t1
    a.vop2("v_mul_legacy_f32", t0, v(s_val), s_val, None);
    a.vop2("v_mul_legacy_f32", t1, v(t0), t0, None);
    // dispPoly = fma(c4, s4, c2 * s2) -> t1
    a.vop2("v_mul_legacy_f32", t2, v(c2), t0, None);
    a.v_fma_f32(t1, v(c4), v(t1), v(t2), false, 0);
    // slopePoly = fma(d3, s2, d1) * (s * rcp(max(1e-4, branchLen))) -> t2
    a.vop2("v_max_f32", t3, LIT, branch_len, Some(0x38D1_B717));
    a.vop1("v_rcp_f32", t3, v(t3), None);
    a.vop2("v_mul_legacy_f32", t3, v(s_val), t3, None);
    a.v_fma_f32(t2, v(d3), v(t0), v(d1), false, 0);
    a.vop2("v_mul_legacy_f32", t2, v(t2), t3, None);

    // slU = slopePoly * fU; slV = slopePoly * fV
    a.vop2("v_mul_legacy_f32", sl_u, v(t2), fu, None);
    a.vop2("v_mul_legacy_f32", sl_v, v(t2), fv, None);
    // invLenU -> t3; invLenV -> t4
    a.v_fma_f32(t3, v(sl_u), v(sl_u), F_1, false, 0);
    a.vop1("v_rsq_f32", t3, v(t3), None);
    a.v_fma_f32(t4, v(sl_v), v(sl_v), F_1, false, 0);
    a.vop1("v_rsq_f32", t4, v(t4), None);

    // doU -> s[0:1]; doV -> s[2:3]; any -> s[4:5]
    a.v_cmp3("v_cmp_lt_f32", 0, LIT, v(sl_u), ABS1, Some(0x3A83_126F));
    a.v_cmp3("v_cmp_lt_f32", 2, LIT, v(sl_v), ABS1, Some(0x3A83_126F));
    a.sop2("s_or_b64", 4, s(0), s(2), None);
    // dispOverSlope -> t0
    a.vop1("v_rcp_f32", t0, v(t2), None);
    a.vop2("v_mul_legacy_f32", t0, v(t1), t0, None);
    a.v_cndmask(t0, K_0, v(t0), 4, None);

    // shU_s -> t2; shV_s -> t5; shTotal = shU_s + shV_s -> t2
    a.vop2("v_sub_f32", t2, F_1, t3, None);
    a.vop2("v_mul_legacy_f32", t2, v(t0), t2, None);
    a.v_cndmask(t2, K_0, v(t2), 0, None);
    a.vop2("v_sub_f32", t5, F_1, t4, None);
    a.vop2("v_mul_legacy_f32", t5, v(t0), t5, None);
    a.v_cndmask(t5, K_0, v(t5), 2, None);
    a.vop2("v_add_f32", t2, v(t2), t5, None);

    // kU = dispPoly * fU * invLenU -> t3; kV = dispPoly * fV * invLenV -> t4
    a.vop2("v_mul_legacy_f32", t0, v(t1), fu, None);
    a.vop2("v_mul_legacy_f32", t3, v(t0), t3, None);
    a.vop2("v_mul_legacy_f32", t0, v(t1), fv, None);
    a.vop2("v_mul_legacy_f32", t4, v(t0), t4, None);

    // out_d[c] = kU * u[c] + kV * bv[c] - shTotal * ax[c]
    for c in 0..3 {
        a.vop2("v_mul_legacy_f32", out_d[c], v(t3), u[c], None);
        a.v_fma_f32(out_d[c], v(t4), v(bv[c]), v(out_d[c]), false, 0);
        a.v_fma_f32(out_d[c], v(t2), v(ax[c]), v(out_d[c]), false, NEG0);
    }
}

/// Emit the complete rolled wind simulation replacing `[cfg.wind_start .. cfg.wind_end)`.
/// Strictly preserves all VGPRs `<= v67` (writing only `cur_pos_out` and `prev_delta_out`
/// at exit) and preserves `s[56:59]` and `s[78:80]`, restoring original `exec` via `s[60:61]`.
fn build_foliage_wind(cfg: &FoliageCfg) -> Vec<u32> {
    let mut a = Asm::new(cfg.wind_start);

    // ========================================================================
    // 0. Save entry exec, copy overlapping live-ins to v68+, check ptFlag ONCE
    // ========================================================================
    // At entry:
    //   exec      = all active vertex lanes
    //   s[60:61]  = !skipWind_early
    //   s[16:17]  = tabA, s[18:19] = propWindNonZero, s[20:23] = cbC
    //   s[24:25]  = sampTable, s[26:27] = bindlessHeap, s[56:57] = tabB
    //   s81 = cbC_64_z, s82 = propFadeInvRange, s83 = ptBase
    // Copy overlapping live-ins to v68+ and initialize zero defaults for skipped lanes.
    a.v_mov_b32(68, v(cfg.wind_fade_dist_in)); // v68 = windFadeDist
    a.v_mov_b32(104, v(cfg.inst_seed_in));     // v104 = instSeed (temp until treeHash computed)
    // Default outputs (curDelta = 0, prevDelta = 0) for lanes that skip wind.
    for r in 84..90u8 {
        a.v_mov_b32(r, K_0);
    }

    // Check ptFlag = propTypeBuf[ptBase + 72] & 1 ONLY for lanes in s[60:61].
    // Combine into s[60:61] = lanes that actually run wind!
    let lbl_skip_all_wind = a.label();
    a.s_and_saveexec_b64(88, s(60));
    a.br("s_cbranch_execz", lbl_skip_all_wind);

    a.smem("s_load_dwordx4", 0, 16, 0x320, NULL); // propTypeBuf
    a.sop2("s_add_i32", 4, s(83), LIT, Some(72));
    a.s_waitcnt_lgkm0();
    a.smem("s_buffer_load_dword", 0, 0, 0, 4);
    a.s_waitcnt_lgkm0();
    a.sop2("s_and_b32", 0, s(0), K_1, None);
    a.sopc("s_cmp_eq_u32", s(0), K_1, None);
    a.br("s_cbranch_scc1", lbl_skip_all_wind);

    // ========================================================================
    // 1. Hoist frame-invariant tree, branch, PRNG, camera, canopy & time data
    // ========================================================================
    // Compute @code cantilever LUT base -> s[62:63]
    a.s_getpc_addr(62, cfg.lut_base);

    // Load hoisted descriptors & constants:
    //   camCb -> camWorldOff (s[66:68])
    //   canopyBuf -> canopyOrig (s[64:65])
    //   jitterBuf -> camDistOrig (s[69:71])
    //   timeBuf -> frameTimesO2Pi (s72 = cur, s73 = prev)
    //   propTreeBuf -> lastNodeIdx (s74), lastNodeOff (s75), trunkHdr (s76), trunkLen (v69)
    //   propBuf -> propModeBit (s77), forceOv (s[96:97])
    a.smem("s_load_dwordx4", 0, 56, cfg.cam_cb_off, NULL);  // camCb
    a.smem("s_load_dwordx4", 4, 16, 0x940, NULL);           // canopyBuf
    a.smem("s_load_dwordx4", 8, 56, cfg.jitter_off, NULL);  // jitterBuf
    a.smem("s_load_dwordx4", 12, 16, 0x6E0, NULL);          // timeBuf
    a.smem("s_load_dwordx4", 28, 56, 0x00, NULL);           // propTreeBuf
    a.smem("s_load_dwordx4", 32, 56, 0x60, NULL);           // propBuf
    a.s_waitcnt_lgkm0();

    a.smem("s_buffer_load_dwordx4", 36, 0, 0xC0, NULL);     // camWorldOff.xyz -> s[36:38]
    a.smem("s_buffer_load_dwordx2", 64, 4, 0x00, NULL);     // canopyOrig.xy -> s[64:65]
    a.smem("s_buffer_load_dwordx4", 40, 8, 0x54, NULL);     // camDistOrig.xyz -> s[40:42]
    a.smem("s_buffer_load_dwordx2", 44, 12, 0x608, NULL);   // curTime, prevTime -> s[44:45]
    a.smem("s_buffer_load_dword", 77, 32, 0x28, NULL);      // propBuf[40] -> s77

    // lastNodeIdx = (nodeCount > 0) ? (nodeCount - 1) : 0 -> s74; lastNodeOff = s74 * 80 -> s75
    a.sop2("s_max_u32", 74, s(30), K_1, None);
    a.sop2("s_add_i32", 74, s(74), K_NEG_1, None);
    a.sop2("s_mul_i32", 75, s(74), LIT, Some(80));
    a.smem("s_buffer_load_dword", 76, 28, 0, 75);           // trunkHdr -> s76

    // Load own branch bHdr, bOrig, bAxW via propTreeBuf (s[28:31]) -> compute hoisted ownS (v77) & bHdr (v78)
    a.mubuf("buffer_load_dword", 78, cfg.branch_idx, 28, K_0, 0, false, true);
    a.mubuf("buffer_load_dwordx3", 105, cfg.branch_idx, 28, K_0, 56, false, true); // bOrig
    a.mubuf("buffer_load_dwordx3", 108, cfg.branch_idx, 28, K_0, 68, false, true); // bAxW

    a.s_waitcnt_lgkm0();
    for i in 0..3u8 {
        a.s_mov_b32(66 + i, s(36 + i)); // camWorldOff -> s[66:68]
        a.s_mov_b32(69 + i, s(40 + i)); // camDistOrig -> s[69:71]
    }
    // propModeBit = s77 & 1; forceOv = (propModeBit == 1) && propWindNonZero -> s[96:97]
    a.sop2("s_and_b32", 77, s(77), K_1, None);
    a.sopc("s_cmp_eq_u32", s(77), K_1, None);
    a.sop2("s_cselect_b64", 96, s(EXEC_LO), K_0, None);
    a.sop2("s_and_b64", 96, s(96), s(18), None);

    // trunkLen = f16tof32(trunkHdr >> 16) -> v69
    a.sop2("s_lshr_b32", 0, s(76), K_16, None);
    a.vop1("v_cvt_f32_f16", 69, s(0), None);

    // curTimeO2Pi -> s72, prevTimeO2Pi -> s73
    const INV_2PI: u32 = 0x3E22_F983;
    a.v_mov_b32(111, s(44));
    a.vop2("v_mul_legacy_f32", 111, LIT, 111, Some(INV_2PI));
    a.vop1("v_readfirstlane_b32", 72, v(111), None);
    a.v_mov_b32(111, s(45));
    a.vop2("v_mul_legacy_f32", 111, LIT, 111, Some(INV_2PI));
    a.vop1("v_readfirstlane_b32", 73, v(111), None);

    // treeV = pcg3d_tree_seed(instSeed in v104):
    //   a0 = (seed & M)*K + C  -> v111
    //   a1 = (a0 & M)*K + C2   -> v112
    //   v.x = a0, v.y = (a0&M)*K + C -> v113, v.z = (a1&M)*K + C -> v112
    const PCG_K: u32 = 0x00C0_83C5;
    const PCG_C: u32 = 0x3C6E_F35F;
    const PCG_C2: u32 = 0x4CDF_5A75;
    const INV_2_24: u32 = 0x3380_0000;
    const INV_2_23: u32 = 0x3400_0000;
    a.s_mov_lit(0, PCG_K);
    a.s_mov_lit(1, PCG_C);
    a.s_mov_lit(2, PCG_C2);
    a.vop3("v_mad_u32_u24", 111, v(104), s(0), s(1), false, 0, 0, None); // a0
    a.vop3("v_mad_u32_u24", 113, v(111), s(0), s(1), false, 0, 0, None); // v.y
    a.vop3("v_mad_u32_u24", 112, v(111), s(0), s(2), false, 0, 0, None); // a1
    a.vop3("v_mad_u32_u24", 112, v(112), s(0), s(1), false, 0, 0, None); // v.z
    emit_pcg3d_feistel(&mut a, 111, 113, 112, 114);
    // treeVf = float2(treeV.xy) -> v71, v72; treeHash = float3(treeV) * INV_2_24 -> v111, v113, v70
    a.vop1("v_cvt_f32_u32", 71, v(111), None);
    a.vop1("v_cvt_f32_u32", 72, v(113), None);
    a.vop1("v_cvt_f32_u32", 70, v(112), None);
    a.vop2("v_mul_legacy_f32", 111, LIT, 71, Some(INV_2_24)); // treeHash.x (as f32 bits)
    a.vop2("v_mul_legacy_f32", 113, LIT, 72, Some(INV_2_24)); // treeHash.y (as f32 bits)
    a.vop2("v_mul_legacy_f32", 70, LIT, 70, Some(INV_2_24));  // treeHash.z (as f32 bits = runSeed!)

    // Hoisted leaf flutter PRNG:
    //   lfH1 = pcg3d_24(uint3(asuint(treeHash.x), asuint(treeHash.y), asuint(vtxCol.y)))
    //   lfH2 = pcg3d_24(lfH1)
    a.vop3("v_mad_u32_u24", 111, v(111), s(0), s(1), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", 113, v(113), s(0), s(1), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", 112, v(cfg.vtx_col_y), s(0), s(1), false, 0, 0, None);
    emit_pcg3d_feistel(&mut a, 111, 113, 112, 114);
    // lfUvBase = float2(lfH1.xy) * INV_2_24 -> v73, v74
    a.vop1("v_cvt_f32_u32", 73, v(111), None);
    a.vop1("v_cvt_f32_u32", 74, v(113), None);
    a.vop2("v_mul_legacy_f32", 73, LIT, 73, Some(INV_2_24));
    a.vop2("v_mul_legacy_f32", 74, LIT, 74, Some(INV_2_24));
    // lfH2 = pcg3d_24(lfH1)
    a.vop3("v_mad_u32_u24", 111, v(111), s(0), s(1), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", 113, v(113), s(0), s(1), false, 0, 0, None);
    a.vop3("v_mad_u32_u24", 112, v(112), s(0), s(1), false, 0, 0, None);
    emit_pcg3d_feistel(&mut a, 111, 113, 112, 114);
    // lfDir = safe_normalize2(fma(float2(lfH2.xy), INV_2_23, -1.0)) -> v75, v76
    a.vop1("v_cvt_f32_u32", 75, v(111), None);
    a.vop1("v_cvt_f32_u32", 76, v(113), None);
    a.v_fma_lit(75, v(75), LIT, F_NEG_1, false, 0, INV_2_23);
    a.v_fma_lit(76, v(76), LIT, F_NEG_1, false, 0, INV_2_23);
    emit_safe_norm2(&mut a, 75, 76, 114);

    // Finish hoisted ownS = sat(dot(rawLocalPos - bOrig, bAxW)) -> v77
    a.s_waitcnt_vm0();
    a.vop2("v_sub_f32", 105, v(cfg.raw_local_pos[0]), 105, None);
    a.vop2("v_sub_f32", 106, v(cfg.raw_local_pos[1]), 106, None);
    a.vop2("v_sub_f32", 107, v(cfg.raw_local_pos[2]), 107, None);
    a.vop2("v_mul_legacy_f32", 77, v(105), 108, None);
    a.v_fma_f32(77, v(106), v(109), v(77), false, 0);
    a.v_fma_f32(77, v(107), v(110), v(77), true, 0);

    // Compute sameInstPos (bit 0) and sameTrunkPose (bit 1) -> v90
    a.v_cmp3("v_cmp_eq_f32", 0, v(cfg.prev_inst_pos[0]), v(cfg.cur_inst_pos[0]), 0, None);
    a.v_cmp3("v_cmp_eq_f32", 2, v(cfg.prev_inst_pos[1]), v(cfg.cur_inst_pos[1]), 0, None);
    a.sop2("s_and_b64", 0, s(0), s(2), None);
    a.v_cmp3("v_cmp_eq_f32", 2, v(cfg.prev_inst_pos[2]), v(cfg.cur_inst_pos[2]), 0, None);
    a.sop2("s_and_b64", 0, s(0), s(2), None); // s[0:1] = sameInstPos
    a.v_cmp3("v_cmp_eq_f32", 2, v(cfg.prev_r2[0]), v(cfg.cur_r2[0]), 0, None);
    a.sop2("s_and_b64", 2, s(0), s(2), None);
    a.v_cmp3("v_cmp_eq_f32", 4, v(cfg.prev_r2[1]), v(cfg.cur_r2[1]), 0, None);
    a.sop2("s_and_b64", 2, s(2), s(4), None);
    a.v_cmp3("v_cmp_eq_f32", 4, v(cfg.prev_r2[2]), v(cfg.cur_r2[2]), 0, None);
    a.sop2("s_and_b64", 2, s(2), s(4), None); // s[2:3] = sameTrunkPose
    a.v_cndmask(90, K_0, K_1, 0, None);
    a.v_cndmask(104, K_0, K_2, 2, None);
    a.vop2("v_or_b32", 90, v(90), 104, None);

    // Initialize savedShelter (v79)=1.0, savedWindFade (v80)=1.0, savedWorldW2 (v81..83)=0.0
    a.v_mov_b32(79, F_1);
    a.v_mov_b32(80, F_1);
    for r in 81..84u8 {
        a.v_mov_b32(r, K_0);
    }

    // ========================================================================
    // 2. Main 2-Frame Wind Loop (`s83 = frame = 0, 1`)
    // ========================================================================
    a.s_mov_b32(83, K_0);
    let lbl_frame_loop = a.label();
    a.bind(lbl_frame_loop);

    // Select per-frame fPos (v105..107), fR2 (v108..110), fTime (v97).
    // (fR0/fR1 are selected later when transforming worldW -> localW.)
    a.sopc("s_cmp_lg_u32", s(83), K_0, None); // scc = isPrev
    a.sop2("s_cselect_b64", 0, s(EXEC_LO), K_0, None); // s[0:1] = isPrev mask
    for c in 0..3 {
        a.v_cndmask(105 + c as u8, v(cfg.cur_inst_pos[c]), v(cfg.prev_inst_pos[c]), 0, None);
        a.v_cndmask(108 + c as u8, v(cfg.cur_r2[c]), v(cfg.prev_r2[c]), 0, None);
    }
    a.sop2("s_cselect_b32", 4, s(73), s(72), None);
    a.v_mov_b32(97, s(4)); // v97 = fTime

    // ---- 2a. Canopy shelter + distance windFade (skipped on frame==1 && sameInstPos!) ----
    let lbl_skip_canopy_fade = a.label();
    // Run only lanes where !isPrev || (v90 & 1) == 0
    a.vop2("v_and_b32", 111, K_1, 90, None);
    a.v_cmp3("v_cmp_eq_u32", 2, v(111), K_0, 0, None); // !sameInstPos
    a.sop2("s_orn2_b64", 2, s(2), s(0), None);         // !sameInstPos | !isPrev
    a.s_and_saveexec_b64(90, s(2));
    a.br("s_cbranch_execz", lbl_skip_canopy_fade);

    // canopyTile = (fPos.xy - camWorldOff.xy - canopyOrig.xy) * 1.953125e-3 -> v111, v112
    a.vop2("v_subrev_f32", 111, s(66), 105, None);
    a.vop2("v_subrev_f32", 112, s(67), 106, None);
    a.vop2("v_subrev_f32", 111, s(64), 111, None);
    a.vop2("v_subrev_f32", 112, s(65), 112, None);
    a.vop2("v_mul_legacy_f32", 111, LIT, 111, Some(0x3B00_0000));
    a.vop2("v_mul_legacy_f32", 112, LIT, 112, Some(0x3B00_0000));
    a.v_mov_b32(113, K_0); // canopyMask = 0.0

    // if 0 <= x < 2 && 0 <= y < 2: sample bindless canopy tile via waterfall
    a.v_cmp3("v_cmp_le_f32", 0, K_0, v(111), 0, None);
    a.v_cmp3("v_cmp_le_f32", 2, K_0, v(112), 0, None);
    a.sop2("s_and_b64", 0, s(0), s(2), None);
    a.v_cmp3("v_cmp_gt_f32", 2, F_2, v(111), 0, None);
    a.sop2("s_and_b64", 0, s(0), s(2), None);
    a.v_cmp3("v_cmp_gt_f32", 2, F_2, v(112), 0, None);
    a.sop2("s_and_b64", 0, s(0), s(2), None);
    let lbl_canopy_done = a.label();
    a.s_and_saveexec_b64(92, s(0));
    a.br("s_cbranch_execz", lbl_canopy_done);

    a.smem("s_load_dwordx4", 0, 16, 0x940, NULL); // canopyBuf
    a.vop1("v_cvt_u32_f32", 114, v(112), None);   // ty
    a.vop1("v_cvt_u32_f32", 115, v(111), None);   // tx
    a.vop1("v_fract_f32", 111, v(111), None);     // tuv.x
    a.vop1("v_fract_f32", 112, v(112), None);
    a.vop2("v_sub_f32", 112, F_1, 112, None);     // tuv.y = 1 - frac(y)
    a.vop2("v_lshlrev_b32", 114, K_1, 114, None);
    a.vop3("v_add_lshl_u32", 114, v(114), v(115), K_2, false, 0, 0, None);
    a.s_waitcnt_lgkm0();
    a.mubuf("buffer_load_dword", 114, 114, 0, K_0, 8, true, false);
    a.s_waitcnt_vm0();
    a.vop2("v_lshlrev_b32", 114, K_5, 114, None);
    // Bindless waterfall loop (matches original 0x1150..0x1188)
    a.s_mov_b64(94, s(EXEC_LO));
    a.s_mov_b64(98, s(EXEC_LO));
    let lbl_canopy_wf = a.label();
    a.bind(lbl_canopy_wf);
    a.vop1("v_readfirstlane_b32", 0, v(114), None);
    a.vopc("v_cmpx_eq_u32", s(0), 114, None);
    a.smem("s_load_dwordx4", 8, 24, 0x410, NULL); // samp65
    a.smem("s_load_dwordx8", 0, 26, 0, 0);        // bindlessHeap[s0]
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 113, &[111, 112], 0, Some(8), 0x2, DIM_2D, false, false);
    a.s_waitcnt_vm0();
    a.sop1("s_andn2_wrexec_b64", 98, s(98), None);
    a.br("s_cbranch_execnz", lbl_canopy_wf);
    a.s_mov_b64(EXEC_LO, s(94));

    a.bind(lbl_canopy_done);
    a.s_mov_b64(EXEC_LO, s(92));
    a.vop2("v_sub_f32", 79, F_1, 113, None); // savedShelter = 1.0 - canopyMask

    // windFade = 1.0; if (windFadeDist > 0.0) { ... }
    a.v_mov_b32(80, F_1);
    a.v_cmp3("v_cmp_lt_f32", 0, K_0, v(68), 0, None);
    let lbl_fade_done = a.label();
    a.s_and_saveexec_b64(92, s(0));
    a.br("s_cbranch_execz", lbl_fade_done);

    a.smem("s_load_dwordx4", 8, 24, 0x410, NULL);           // samp65
    a.smem("s_load_dwordx8", 0, 56, cfg.wind_curve_off, NULL); // windCurve1D
    a.vop2("v_subrev_f32", 111, s(69), 105, None);
    a.vop2("v_subrev_f32", 112, s(70), 106, None);
    a.vop2("v_subrev_f32", 113, s(71), 107, None);
    a.vop2("v_mul_legacy_f32", 111, v(111), 111, None);
    a.v_fma_f32(111, v(112), v(112), v(111), false, 0);
    a.v_fma_f32(111, v(113), v(113), v(111), false, 0);
    a.vop1("v_sqrt_f32", 111, v(111), None);
    a.vop2("v_sub_f32", 111, v(111), 68, None);
    a.v_fma_f32(111, v(111), s(82), F_1, true, NEG0);
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 111, &[111], 0, Some(8), 0x4, DIM_1D, false, false);
    a.s_waitcnt_vm0();
    a.vop2("v_sub_f32", 80, F_1, 111, None); // savedWindFade = 1.0 - curve.z

    a.bind(lbl_fade_done);
    a.s_mov_b64(EXEC_LO, s(92));

    a.bind(lbl_skip_canopy_fade);
    a.s_mov_b64(EXEC_LO, s(90));

    // ========================================================================
    // 2b. Unified 2-Pass World Wind Field Loop (`s84 = wp = 0, 1`)
    //     ONE static copy of eval_wind_field (9 sampleLevel + 1 gather4)!
    // ========================================================================
    // Copy savedWorldW2 -> worldW2 (v94..96) before wp loop (used if wp==1 skipped on prevFrame).
    for c in 0..3u8 {
        a.v_mov_b32(94 + c, v(81 + c));
    }

    a.s_mov_b32(84, K_0); // wp = 0
    let lbl_wp_loop = a.label();
    let lbl_wp_next = a.label();
    a.bind(lbl_wp_loop);

    // Save exec for wp pass (on wp==1, mask by needPass2 = (windFade < 1.0) && !(isPrev && sameTrunkPose)).
    a.s_mov_b64(90, s(EXEC_LO));
    let lbl_wp_run = a.label();
    a.sopc("s_cmp_eq_u32", s(84), K_0, None);
    a.br("s_cbranch_scc1", lbl_wp_run);

    // wp == 1: mask exec by (v80 < 1.0) && !(frame==1 && (v90 & 2)!=0)
    a.v_cmp3("v_cmp_gt_f32", 0, F_1, v(80), 0, None); // 1.0 > windFade
    let lbl_wp1_mask_ready = a.label();
    a.sopc("s_cmp_eq_u32", s(83), K_0, None);
    a.br("s_cbranch_scc1", lbl_wp1_mask_ready);
    a.vop2("v_and_b32", 111, K_2, 90, None);
    a.v_cmp3("v_cmp_eq_u32", 2, v(111), K_0, 0, None); // !sameTrunkPose
    a.sop2("s_and_b64", 0, s(0), s(2), None);
    a.bind(lbl_wp1_mask_ready);
    a.s_and_saveexec_b64(90, s(0));
    a.br("s_cbranch_execz", lbl_wp_next);

    a.bind(lbl_wp_run);
    // usePrevWind (s85) = (wp == 0) && (frame == 1); wbOff (s86) = usePrevWind ? 680 : 0
    a.sopc("s_cmp_eq_u32", s(84), K_0, None);
    a.sop2("s_cselect_b32", 85, s(83), K_0, None);
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 86, LIT, K_0, Some(680));

    // samplePos = fma(scale * trunkLen, fR2, fPos) - camWorldOff -> v[101:103]
    // (scale = 0.8 on wp == 0, 1.0 on wp == 1)
    a.sopc("s_cmp_eq_u32", s(84), K_0, None);
    a.sop2("s_cselect_b32", 0, LIT, F_1, Some(0x3F4C_CCCD)); // 0.8 or 1.0
    a.vop2("v_mul_legacy_f32", 111, s(0), 69, None); // L = scale * trunkLen
    for c in 0..3u8 {
        a.v_fma_f32(101 + c, v(111), v(108 + c), v(105 + c), false, 0);
        a.vop2("v_subrev_f32", 101 + c, s(66 + c), 101 + c, None);
    }

    // ---- eval_wind_field(samplePos=v[101:103], usePrev=s85, wbOff=s86) -> w=v[112:114] ----
    // v112..114 = w.xyz (init 0); v115 = ovBlend (init 0); v116 = coverage (init 0)
    // s[28:31]  = windBuf (loaded once per eval_wind_field)
    // s32       = windFlags; s33 = useAltGrid (0/1); s34 = useTurb (0/1); v117 = wbScale
    a.smem("s_load_dwordx4", 28, 16, 0x380, NULL); // windBuf
    for r in 112..117u8 {
        a.v_mov_b32(r, K_0);
    }
    a.s_waitcnt_lgkm0();
    a.smem("s_buffer_load_dword", 0, 28, 92, 86);  // wbScale raw
    a.smem("s_buffer_load_dword", 32, 28, 140, 86); // windFlags
    a.s_waitcnt_lgkm0();
    a.v_mov_b32(117, s(0));
    a.vop2("v_mul_legacy_f32", 117, s(81), 117, None); // wbScale = buf[92] * cbC_64_z
    a.sop2("s_lshr_b32", 33, s(32), K_2, None);
    a.sop2("s_and_b32", 33, s(33), K_1, None); // useAltGrid
    a.sop2("s_lshr_b32", 34, s(32), K_1, None);
    a.sop2("s_and_b32", 34, s(34), K_1, None); // useTurb

    // Stage 1: Primary or Alt local 3D wind grid (if !forceOv)
    let lbl_s1_done = a.label();
    a.sop2("s_andn2_b64", 0, s(EXEC_LO), s(96), None); // !forceOv
    a.s_and_saveexec_b64(92, s(0));
    a.br("s_cbranch_execz", lbl_s1_done);

    let lbl_s1_alt = a.label();
    a.sopc("s_cmp_lg_u32", s(33), K_0, None);
    a.br("s_cbranch_scc1", lbl_s1_alt);

    // Stage 1a: Primary grid (!useAltGrid)
    a.smem("s_buffer_load_dwordx4", 36, 28, 296, 86); // gOrig (s36..38)
    a.smem("s_buffer_load_dwordx4", 40, 28, 332, 86); // gInv  (s40..42)
    a.smem("s_buffer_load_dword", 43, 28, 348, 86);   // gS
    a.s_waitcnt_lgkm0();
    for c in 0..3u8 {
        a.vop2("v_subrev_f32", 118 + c, s(36 + c), 101 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(40 + c), 118 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(43), 118 + c, None);
        a.vop2("v_add_f32", 121 + c, F_NEG_HALF, 118 + c, None);
    }
    // Check max(|d.x|, |d.y|, |d.z|) <= 0.5 -> v124
    a.vop3("v_max_f32", 124, v(121), v(122), 0, false, ABS0 | ABS1, 0, None);
    a.vop3("v_max_f32", 124, v(124), v(123), 0, false, ABS1, 0, None);
    a.v_cmp3("v_cmp_ge_f32", 0, F_HALF, v(124), 0, None); // 0.5 >= max_d
    let lbl_s1a_miss = a.label();
    a.s_and_saveexec_b64(94, s(0));
    a.br("s_cbranch_execz", lbl_s1a_miss);

    // coverage = sat(-5.0 * (max_d - 0.5))
    a.vop2("v_add_f32", 124, F_NEG_HALF, 124, None);
    a.vop3("v_mul_legacy_f32", 116, LIT, v(124), 0, true, 0, 0, Some(0xC0A0_0000)); // -5.0
    // Sample gridTex (usePrev ? 0x10E0 : 0x0F60) ONCE!
    a.s_mov_lit(12, 0x10E0);
    a.s_mov_lit(13, 0x0F60);
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 12, s(12), s(13), None);
    a.smem("s_load_dwordx4", 8, 24, 0x400, NULL); // samp64
    a.smem("s_load_dwordx8", 0, 16, 0, 12);       // gridTex
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 112, &[118, 119, 120], 0, Some(8), 0x7, DIM_3D, false, false);
    a.s_waitcnt_vm0();

    // if (useTurb && wbScale > 0.0)
    let lbl_s1a_noturb = a.label();
    let lbl_s1a_noturb_restore = a.label();
    a.sopc("s_cmp_eq_u32", s(34), K_0, None);
    a.br("s_cbranch_scc1", lbl_s1a_noturb);
    a.v_cmp3("v_cmp_lt_f32", 0, K_0, v(117), 0, None);
    a.s_and_saveexec_b64(98, s(0));
    a.br("s_cbranch_execz", lbl_s1a_noturb_restore);

    a.smem("s_load_dwordx8", 0, 16, 0xD80, NULL); // turbTex
    a.smem("s_buffer_load_dword", 36, 28, 96, 86);  // p96
    a.smem("s_buffer_load_dword", 37, 28, 372, 86); // p372
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 121, &[118, 119, 120], 0, Some(8), 0x1, DIM_3D, false, false);
    // length(w) -> v122
    a.vop2("v_mul_legacy_f32", 122, v(112), 112, None);
    a.v_fma_f32(122, v(113), v(113), v(122), false, 0);
    a.v_fma_f32(122, v(114), v(114), v(122), false, 0);
    a.vop1("v_sqrt_f32", 122, v(122), None);
    a.v_mov_b32(123, s(37));
    a.vop1("v_rcp_f32", 123, v(123), None);
    a.vop2("v_mul_legacy_f32", 122, v(122), 123, None); // len(w)/p372
    a.v_mov_b32(123, s(36));
    a.vop2("v_sub_f32", 123, F_2, 123, None); // 2.0 - p96
    a.vop2("v_sub_f32", 122, v(123), 122, None);
    a.vop2("v_max_f32", 122, LIT, 122, Some(0x3A83_126F)); // max(0.001, ...)
    a.vop2("v_min_f32", 122, F_1, 122, None);              // k in [0.001, 1.0]
    a.vop1("v_rcp_f32", 122, v(122), None);                // 1/k
    a.s_waitcnt_vm0();
    // ovBlend = (dens >= 1.0) ? sat(wbScale) : sat((1 - exp2(log2(max(1e-7, 1 - dens)) / k)) * wbScale)
    a.v_cmp3("v_cmp_le_f32", 0, F_1, v(121), 0, None);     // 1.0 <= dens
    a.vop2("v_sub_f32", 123, F_1, 121, None);
    a.vop2("v_max_f32", 123, LIT, 123, Some(0x33D6_BF95)); // 1e-7
    a.vop1("v_log_f32", 123, v(123), None);
    a.vop2("v_mul_legacy_f32", 123, v(123), 122, None);
    a.vop1("v_exp_f32", 123, v(123), None);
    a.vop2("v_sub_f32", 123, F_1, 123, None);
    a.v_mul_f32_sat(123, v(123), v(117));
    a.vop3("v_max_f32", 124, v(117), v(117), 0, true, 0, 0, None); // sat(wbScale)
    a.v_cndmask(115, v(123), v(124), 0, None);

    a.bind(lbl_s1a_noturb_restore);
    a.s_mov_b64(EXEC_LO, s(98));
    a.bind(lbl_s1a_noturb);
    a.bind(lbl_s1a_miss);
    a.s_mov_b64(EXEC_LO, s(94));
    a.br("s_branch", lbl_s1_done);

    // Stage 1b: Alt grid (useAltGrid != 0)
    a.bind(lbl_s1_alt);
    a.smem("s_buffer_load_dwordx4", 36, 28, 488, 86); // gOrig
    a.smem("s_buffer_load_dwordx4", 40, 28, 524, 86); // gInv
    a.smem("s_buffer_load_dword", 43, 28, 540, 86);   // gS
    a.s_waitcnt_lgkm0();
    for c in 0..3u8 {
        a.vop2("v_subrev_f32", 118 + c, s(36 + c), 101 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(40 + c), 118 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(43), 118 + c, None);
        a.vop2("v_add_f32", 121 + c, F_NEG_HALF, 118 + c, None);
    }
    a.vop3("v_max_f32", 124, v(121), v(122), 0, false, ABS0 | ABS1, 0, None);
    a.vop3("v_max_f32", 124, v(124), v(123), 0, false, ABS1, 0, None);
    a.v_cmp3("v_cmp_ge_f32", 0, F_HALF, v(124), 0, None);
    let lbl_s1b_miss = a.label();
    a.s_and_saveexec_b64(94, s(0));
    a.br("s_cbranch_execz", lbl_s1b_miss);

    a.vop2("v_add_f32", 124, F_NEG_HALF, 124, None);
    a.vop3("v_mul_legacy_f32", 116, LIT, v(124), 0, true, 0, 0, Some(0xC120_0000)); // -10.0
    a.s_mov_lit(12, 0x0FA0); // prevAlt
    a.s_mov_lit(13, 0x1700); // curAlt
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 12, s(12), s(13), None);
    a.smem("s_load_dwordx4", 8, 24, 0x400, NULL); // samp64
    a.smem("s_load_dwordx8", 0, 16, 0, 12);       // altTex
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 118, &[118, 119, 120], 0, Some(8), 0xF, DIM_3D, false, false);
    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        a.v_mov_b32(112 + c, v(118 + c));
    }
    a.v_mul_f32_sat(115, v(121), v(117)); // ovBlend = sat(s.w * wbScale)

    a.bind(lbl_s1b_miss);
    a.s_mov_b64(EXEC_LO, s(94));

    a.bind(lbl_s1_done);
    a.s_mov_b64(EXEC_LO, s(92));

    // Stage 2: High-detail overlay 3D wind grid (`(ovBlend > 0.0) || forceOv`)
    a.v_cmp3("v_cmp_lt_f32", 0, K_0, v(115), 0, None);
    a.sop2("s_or_b64", 0, s(0), s(96), None);
    let lbl_s2_done = a.label();
    a.s_and_saveexec_b64(92, s(0));
    a.br("s_cbranch_execz", lbl_s2_done);

    a.smem("s_buffer_load_dword", 35, 28, 292, 86);   // ovScale
    a.smem("s_buffer_load_dwordx4", 36, 28, 584, 86); // ovOrig
    a.smem("s_buffer_load_dwordx4", 40, 28, 620, 86); // ovInv
    a.smem("s_buffer_load_dword", 43, 28, 636, 86);   // ovS
    a.s_mov_lit(12, 0x1600); // prevOv
    a.s_mov_lit(13, 0x14C0); // curOv
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 12, s(12), s(13), None);
    a.smem("s_load_dwordx4", 8, 24, 0x400, NULL);
    a.smem("s_load_dwordx8", 0, 16, 0, 12);
    a.s_waitcnt_lgkm0();
    for c in 0..3u8 {
        a.vop2("v_subrev_f32", 118 + c, s(36 + c), 101 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(40 + c), 118 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(43), 118 + c, None);
    }
    a.mimg("image_sample_lz", 118, &[118, 119, 120], 0, Some(8), 0x7, DIM_3D, false, false);
    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 118 + c, s(35), 118 + c, None); // wOv
        a.vop2("v_sub_f32", 121, v(118 + c), 112 + c, None);
        a.v_fma_f32(121, v(121), v(115), v(112 + c), false, 0);   // lerp(w, wOv, ovBlend)
        a.v_cndmask(112 + c, v(121), v(118 + c), 96, None);       // forceOv ? wOv : lerp
    }
    a.v_mov_b32(116, F_1); // coverage = 1.0

    a.bind(lbl_s2_done);
    a.s_mov_b64(EXEC_LO, s(92));

    // Stage 3: Medium-range 3D wind fallback (`(coverage < 1.0) && !forceOv`)
    a.v_cmp3("v_cmp_gt_f32", 0, F_1, v(116), 0, None);
    a.sop2("s_andn2_b64", 0, s(0), s(96), None);
    let lbl_s3_done = a.label();
    a.s_and_saveexec_b64(92, s(0));
    a.br("s_cbranch_execz", lbl_s3_done);

    a.smem("s_buffer_load_dwordx4", 36, 28, 392, 86); // mOrig
    a.smem("s_buffer_load_dwordx4", 40, 28, 428, 86); // mInv
    a.smem("s_buffer_load_dword", 43, 28, 444, 86);   // mS
    a.s_waitcnt_lgkm0();
    for c in 0..3u8 {
        a.vop2("v_subrev_f32", 118 + c, s(36 + c), 101 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(43), 118 + c, None);
        a.vop2("v_mul_legacy_f32", 118 + c, s(40 + c), 118 + c, None);
        a.vop2("v_add_f32", 121 + c, F_NEG_HALF, 118 + c, None);
    }
    a.vop3("v_max_f32", 124, v(121), v(122), 0, false, ABS0 | ABS1, 0, None);
    a.vop3("v_max_f32", 124, v(124), v(123), 0, false, ABS1, 0, None);
    a.v_cmp3("v_cmp_ge_f32", 0, F_HALF, v(124), 0, None);
    let lbl_s3_miss = a.label();
    a.s_and_saveexec_b64(94, s(0));
    a.br("s_cbranch_execz", lbl_s3_miss);

    a.s_mov_lit(12, 0x0C20); // prevMed
    a.s_mov_lit(13, 0x1360); // curMed
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 12, s(12), s(13), None);
    a.smem("s_load_dwordx4", 8, 24, 0x400, NULL);
    a.smem("s_load_dwordx8", 0, 16, 0, 12);
    a.smem("s_buffer_load_dwordx4", 36, 28, 160, 86); // baseWind (s36..39)
    a.smem("s_buffer_load_dwordx2", 40, 28, 176, 86); // hMinMax  (s40..41)
    a.smem("s_buffer_load_dword", 42, 28, 288, 86);   // medMix   (s42)
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 118, &[118, 119, 120], 0, Some(8), 0x7, DIM_3D, false, false);
    // baseScale = lerp(hMin, hMax, sat(baseWind.w * samplePos.z)) -> v121
    a.v_mul_f32_sat(121, s(39), v(103));
    a.v_mov_b32(122, s(40));
    a.vop2("v_sub_f32", 122, s(41), 122, None); // hMax - hMin
    a.v_fma_f32(121, v(122), v(121), s(40), false, 0);
    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        // baseVec = baseWind[c] * baseScale -> v122
        a.vop2("v_mul_legacy_f32", 122, s(36 + c), 121, None);
        // wMedAdj = baseVec + medMix * (wMed - baseVec) -> v122
        a.vop2("v_sub_f32", 123, v(118 + c), 122, None);
        a.v_fma_f32(122, s(42), v(123), v(122), false, 0);
        // w = lerp(wMedAdj, w, coverage)
        a.vop2("v_sub_f32", 123, v(112 + c), 122, None);
        a.v_fma_f32(112 + c, v(123), v(116), v(122), false, 0);
    }
    a.vop2("v_add_f32", 124, F_NEG_HALF, 124, None);
    a.vop3("v_mul_legacy_f32", 116, LIT, v(124), 0, true, 0, 0, Some(0xC120_0000)); // -10.0

    a.bind(lbl_s3_miss);
    a.s_mov_b64(EXEC_LO, s(94));

    a.bind(lbl_s3_done);
    a.s_mov_b64(EXEC_LO, s(92));

    // Stages 4 & 5: Global 2D gusts, terrain deflection, and local wind volumes
    // Guard: `(ovBlend == 0.0) && !forceOv`
    a.v_cmp3("v_cmp_eq_f32", 0, v(115), K_0, 0, None);
    a.sop2("s_andn2_b64", 0, s(0), s(96), None);
    let lbl_s45_done = a.label();
    a.s_and_saveexec_b64(92, s(0));
    a.br("s_cbranch_execz", lbl_s45_done);

    // ---- Stage 4: Global 2D gust emitters (`coverage < 1.0 || !useAltGrid`) ----
    a.v_cmp3("v_cmp_gt_f32", 0, F_1, v(116), 0, None);
    a.sopc("s_cmp_eq_u32", s(33), K_0, None);
    a.sop2("s_cselect_b64", 2, s(EXEC_LO), K_0, None);
    a.sop2("s_or_b64", 0, s(0), s(2), None);
    let lbl_s4_done = a.label();
    a.s_and_saveexec_b64(94, s(0));
    a.br("s_cbranch_execz", lbl_s4_done);

    a.smem("s_buffer_load_dwordx4", 36, 28, 184, 86); // g0 (s36..39)
    a.smem("s_buffer_load_dwordx4", 40, 28, 200, 86); // g1 (s40..43)
    a.smem("s_buffer_load_dwordx2", 44, 28, 216, 86); // ampYZ (s44..45)
    a.smem("s_buffer_load_dword", 101, 28, 284, 86);  // numEmitters (s101)
    a.smem("s_load_dwordx4", 8, 24, 0x420, NULL);     // samp66
    a.smem("s_load_dwordx8", 0, 16, 0x16E0, NULL);    // globTexB
    a.s_waitcnt_lgkm0();

    // Only need globTexB + globTexA if numEmitters != 0! (Even cleaner: matches hlsl exact semantics!)
    // Sample globTexB unconditionally (1 sample) when entering Stage 4, then branch on numEmitters == 0:
    a.vop2("v_subrev_f32", 118, s(40), 101, None);
    a.vop2("v_subrev_f32", 119, s(41), 102, None);
    a.vop2("v_mul_legacy_f32", 118, s(42), 118, None);
    a.vop2("v_mul_legacy_f32", 119, s(42), 119, None);
    a.mimg("image_sample_lz", 118, &[118, 119], 0, Some(8), 0x7, DIM_2D, false, false);
    a.s_waitcnt_vm0();

    a.sopc("s_cmp_eq_u32", s(101), K_0, None);
    a.br("s_cbranch_scc1", lbl_s4_done);

    // gustAmp = globTexB * float3(g1.w, ampYZ.x, ampYZ.y) -> v118..120
    a.vop2("v_mul_legacy_f32", 118, s(43), 118, None);
    a.vop2("v_mul_legacy_f32", 119, s(44), 119, None);
    a.vop2("v_mul_legacy_f32", 120, s(45), 120, None);

    // globTexA
    a.smem("s_load_dwordx8", 0, 16, 0x1320, NULL); // globTexA
    a.vop2("v_subrev_f32", 121, s(36), 101, None);
    a.vop2("v_subrev_f32", 122, s(37), 102, None);
    a.vop2("v_mul_legacy_f32", 121, s(38), 121, None);
    a.vop2("v_mul_legacy_f32", 122, s(38), 122, None);
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_lz", 121, &[121, 122], 0, Some(8), 0x7, DIM_2D, false, false);
    a.s_waitcnt_vm0();

    // dispOff = (disp.xy * 2 - 1) * g0.w -> v124, v125
    a.v_fma_f32(124, v(121), F_2, F_NEG_1, false, 0);
    a.v_fma_f32(125, v(122), F_2, F_NEG_1, false, 0);
    a.vop2("v_mul_legacy_f32", 124, s(39), 124, None);
    a.vop2("v_mul_legacy_f32", 125, s(39), 125, None);
    // scaledDisp = (dot(disp,disp) > 0.001) ? gustAmp * disp * rsqrt(d2) : 0 -> v118..120
    a.vop2("v_mul_legacy_f32", 126, v(121), 121, None);
    a.v_fma_f32(126, v(122), v(122), v(126), false, 0);
    a.v_fma_f32(126, v(123), v(123), v(126), false, 0);
    a.v_cmp3("v_cmp_lt_f32", 0, LIT, v(126), 0, Some(0x3A83_126F));
    a.vop1("v_rsq_f32", 126, v(126), None);
    a.v_cndmask(126, K_0, v(126), 0, None);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 121 + c, v(121 + c), 126, None);
        a.vop2("v_mul_legacy_f32", 118 + c, v(118 + c), 121 + c, None);
    }

    // Emitter loop: emBuf (usePrev ? 0x7C0 : 0x400) -> s[12:15], emTex (0x16A0) -> s[0:7]
    a.s_mov_lit(46, 0x07C0);
    a.s_mov_lit(47, 0x0400);
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 46, s(46), s(47), None);
    a.smem("s_load_dwordx4", 12, 16, 0, 46);       // emBuf
    a.smem("s_load_dwordx8", 0, 16, 0x16A0, NULL); // emTex
    a.sop2("s_min_u32", 101, s(101), LIT, Some(256));
    a.s_mov_b32(100, K_0); // i = 0
    a.s_mov_b32(102, K_0); // eOff = 0
    // maxGust -> v126..128; maxAbsDir -> v129..131
    for r in 126..132u8 {
        a.v_mov_b32(r, K_0);
    }
    a.s_waitcnt_lgkm0();

    let lbl_em_loop = a.label();
    a.bind(lbl_em_loop);
    a.smem("s_buffer_load_dwordx4", 36, 12, 0, 102);  // e0 (s36..39)
    a.smem("s_buffer_load_dwordx4", 40, 12, 16, 102); // e1 (s40..43)
    a.smem("s_buffer_load_dwordx4", 44, 12, 32, 102); // e2 (s44..47)
    a.smem("s_buffer_load_dwordx2", 48, 12, 52, 102); // e3 (s48..49)
    a.s_waitcnt_lgkm0();
    // rel = (samplePos.xy - e0.xy + dispOff, samplePos.z - e0.z) -> v121..123
    a.vop2("v_subrev_f32", 121, s(36), 101, None);
    a.vop2("v_add_f32", 121, v(121), 124, None);
    a.vop2("v_subrev_f32", 122, s(37), 102, None);
    a.vop2("v_add_f32", 122, v(122), 125, None);
    a.vop2("v_subrev_f32", 123, s(38), 103, None);
    // u_u = dot(e2.yzw, rel) * e3.x -> v132; u_v = -dot((e0.w, e1.x, e1.y), rel) * e3.x -> v133
    a.vop2("v_mul_legacy_f32", 132, s(45), 121, None);
    a.v_fma_f32(132, s(46), v(122), v(132), false, 0);
    a.v_fma_f32(132, s(47), v(123), v(132), false, 0);
    a.vop2("v_mul_legacy_f32", 132, s(48), 132, None);
    a.vop2("v_mul_legacy_f32", 133, s(39), 121, None);
    a.v_fma_f32(133, s(40), v(122), v(133), false, 0);
    a.v_fma_f32(133, s(41), v(123), v(133), false, 0);
    a.vop3("v_mul_legacy_f32", 133, s(48), v(133), 0, false, 0, NEG1, None);
    a.mimg("image_sample_lz", 132, &[132, 133], 0, Some(8), 0x7, DIM_2D, false, false);
    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 132 + c, s(49), 132 + c, None);
        a.vop2("v_mul_legacy_f32", 132 + c, v(118 + c), 132 + c, None);
        a.vop2("v_max_f32", 126 + c, v(126 + c), 132 + c, None);
    }
    // maxAbsDir = select(|emDir| > |maxAbsDir|, emDir, maxAbsDir) (emDir = s42, s43, s44)
    for c in 0..3u8 {
        a.v_cmp3("v_cmp_gt_f32", 50, s(42 + c), v(129 + c), ABS0 | ABS1, None);
        a.v_cndmask(129 + c, v(129 + c), s(42 + c), 50, None);
    }
    a.sop2("s_add_i32", 102, s(102), K_60, None);
    a.sop2("s_add_i32", 100, s(100), K_1, None);
    a.sopc("s_cmp_lt_u32", s(100), s(101), None);
    a.br("s_cbranch_scc1", lbl_em_loop);

    // w += (maxGust.x + maxGust.y + maxGust.z) * maxAbsDir
    a.vop2("v_add_f32", 126, v(126), 127, None);
    a.vop2("v_add_f32", 126, v(126), 128, None);
    for c in 0..3u8 {
        a.v_fma_f32(112 + c, v(126), v(129 + c), v(112 + c), false, 0);
    }

    a.bind(lbl_s4_done);
    a.s_mov_b64(EXEC_LO, s(94));

    // ---- Stage 5: Terrain normal deflection + local wind volumes (`coverage < 1.0`) ----
    a.v_cmp3("v_cmp_gt_f32", 0, F_1, v(116), 0, None);
    let lbl_s5_done = a.label();
    a.s_and_saveexec_b64(94, s(0));
    a.br("s_cbranch_execz", lbl_s5_done);

    a.smem("s_load_dwordx8", 0, 16, 0x1260, NULL);    // terrainTex (s0..7)
    a.smem("s_buffer_load_dwordx4", 36, 28, 236, 86); // tOrig (s36..38)
    a.smem("s_buffer_load_dwordx4", 40, 28, 256, 86); // tScale (s40..43)
    a.smem("s_buffer_load_dwordx2", 44, 28, 272, 86); // tCell (s44..45)
    // Static sampler s_static -> s[8:11]
    a.s_mov_lit(8, 0x0000_0092);
    a.s_mov_lit(9, 0x00C0_0000);
    a.s_mov_lit(10, 0x1400u32 << 16);
    a.s_mov_b32(11, K_0);
    a.s_waitcnt_lgkm0();

    // Extract terrainTex (tw, th) using exact console idiom (recognized by lower.rs -> getDimensions!)
    a.sop2("s_lshr_b32", 46, s(1), LIT, Some(30));
    a.sop2("s_lshl_b32", 47, s(2), K_2, None);
    a.sop2("s_bfe_u32", 48, s(3), LIT, Some(0x0004_000C));
    a.sop2("s_or_b32", 49, s(46), s(47), None);
    a.sop2("s_bfe_u32", 47, s(2), LIT, Some(0x0010_000E));
    a.sop2("s_and_b32", 49, s(49), LIT, Some(0x0000_FFFF));
    a.sop2("s_add_i32", 47, s(47), K_1, None);
    a.sop2("s_add_i32", 49, s(49), K_1, None);
    a.sop2("s_lshr_b32", 47, s(47), s(48), None); // th
    a.sop2("s_lshr_b32", 49, s(49), s(48), None); // tw
    a.vop1("v_cvt_f32_i32", 118, s(49), None);    // float(tw)
    a.vop1("v_cvt_f32_i32", 119, s(47), None);    // float(th)

    // uvT = ((samplePos.x - tOrig.x) * tScale.y, fma(-(samplePos.y - tOrig.y), tScale.z, 1.0)) -> v120, v121
    a.vop2("v_subrev_f32", 120, s(36), 101, None);
    a.vop2("v_mul_legacy_f32", 120, s(41), 120, None);
    a.vop2("v_subrev_f32", 121, s(37), 102, None);
    a.v_fma_f32(121, v(121), s(42), F_1, false, NEG0);
    // f = frac(fma((tw, th), uvT, -0.5)) -> v118, v119
    a.v_fma_f32(118, v(118), v(120), F_NEG_HALF, false, 0);
    a.v_fma_f32(119, v(119), v(121), F_NEG_HALF, false, 0);
    a.vop1("v_fract_f32", 118, v(118), None);
    a.vop1("v_fract_f32", 119, v(119), None);
    // g = terrainTex.GatherRed(s_static, uvT) -> v[120:123] (g.x=120, g.y=121, g.z=122, g.w=123)
    a.mimg("image_gather4_lz", 120, &[120, 121], 0, Some(8), 0x1, DIM_2D, false, false);
    a.s_waitcnt_vm0();

    // hTop = lerp(g.w, g.z, f.x) -> v124; hBot = lerp(g.x, g.y, f.x) -> v125
    // terrZ = fma(tScale.x, lerp(hTop, hBot, f.y), tOrig.z) -> v124
    a.vop2("v_sub_f32", 126, v(122), 123, None); // g.z - g.w
    a.v_fma_f32(124, v(126), v(118), v(123), false, 0);
    a.vop2("v_sub_f32", 127, v(121), 120, None); // g.y - g.x
    a.v_fma_f32(125, v(127), v(118), v(120), false, 0);
    a.vop2("v_sub_f32", 125, v(125), 124, None);
    a.v_fma_f32(124, v(125), v(119), v(124), false, 0);
    a.v_fma_f32(124, s(40), v(124), s(38), false, 0); // v124 = terrZ

    // dHdX = lerp(g.z - g.w, g.y - g.x, f.y) * tCell.y -> v125
    a.vop2("v_sub_f32", 127, v(127), 126, None);
    a.v_fma_f32(125, v(127), v(119), v(126), false, 0);
    a.vop2("v_mul_legacy_f32", 125, s(45), 125, None);
    // dHdY = lerp(g.x - g.w, g.y - g.z, f.x) * tCell.y -> v126
    a.vop2("v_sub_f32", 126, v(120), 123, None); // g.x - g.w
    a.vop2("v_sub_f32", 127, v(121), 122, None); // g.y - g.z
    a.vop2("v_sub_f32", 127, v(127), 126, None);
    a.v_fma_f32(126, v(127), v(118), v(126), false, 0);
    a.vop2("v_mul_legacy_f32", 126, s(45), 126, None);
    // cY2 = 2 * tCell.x -> v127; cX2 = 2 * tScale.w -> v128
    // terrN = normalize(cY2 * dHdX, -cX2 * dHdY, -(cY2 * cX2)) -> v125..127
    a.v_mov_b32(127, s(44));
    a.vop2("v_add_f32", 127, v(127), 127, None);
    a.v_mov_b32(128, s(43));
    a.vop2("v_add_f32", 128, v(128), 128, None);
    a.vop2("v_mul_legacy_f32", 125, v(127), 125, None);
    a.vop3("v_mul_legacy_f32", 126, v(128), v(126), 0, false, 0, NEG0, None);
    a.vop3("v_mul_legacy_f32", 127, v(127), v(128), 0, false, 0, NEG0, None);
    emit_safe_norm3(&mut a, 125, 126, 127, 128);

    // ambWind -> v118..120; volWind -> v121..123 (init 0)
    a.smem("s_buffer_load_dwordx4", 36, 28, 160, 86); // bw
    a.smem("s_buffer_load_dwordx2", 40, 28, 176, 86); // hMM
    a.smem("s_buffer_load_dword", 101, 28, 0, 86);    // numVols
    a.s_waitcnt_lgkm0();
    a.v_mul_f32_sat(128, s(39), v(103));
    a.v_mov_b32(129, s(40));
    a.vop2("v_sub_f32", 129, s(41), 129, None);
    a.v_fma_f32(128, v(129), v(128), s(40), false, 0);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 118 + c, s(36 + c), 128, None);
        a.v_mov_b32(121 + c, K_0);
    }

    // Local wind volumes loop (if numVols != 0)
    let lbl_vol_done = a.label();
    a.sopc("s_cmp_eq_u32", s(101), K_0, None);
    a.br("s_cbranch_scc1", lbl_vol_done);

    // volStart = usePrev ? numVols : 0 -> s102; volSteps = min(numVols, 256) -> s101
    a.sopc("s_cmp_lg_u32", s(85), K_0, None);
    a.sop2("s_cselect_b32", 102, s(101), K_0, None);
    a.sop2("s_mul_i32", 102, s(102), LIT, Some(144)); // vOff = volStart * 144
    a.sop2("s_min_u32", 101, s(101), LIT, Some(256));
    a.s_mov_b32(100, K_0);
    a.smem("s_load_dwordx4", 12, 16, 0xA60, NULL); // volBuf
    a.smem("s_load_dwordx4", 8, 24, 0x400, NULL);  // samp64
    a.vop2("v_sub_f32", 128, v(103), 124, None);   // hAbove = samplePos.z - terrZ -> v128
    a.s_waitcnt_lgkm0();

    let lbl_vol_loop = a.label();
    a.bind(lbl_vol_loop);
    a.smem("s_buffer_load_dwordx4", 36, 12, 0, 102);   // vOrig (s36..38)
    a.smem("s_buffer_load_dwordx2", 40, 12, 24, 102);  // vInvXY (s40..41)
    a.smem("s_buffer_load_dwordx4", 44, 12, 128, 102); // vHdr (s44=weight, s45=mipScl, s46=normMode, s47=texSlot)
    a.s_waitcnt_lgkm0();
    // Bindless volTex = heap[vHdr.w << 5] -> s[0:7]
    a.sop2("s_lshl_b32", 48, s(47), K_5, None);
    a.smem("s_load_dwordx8", 0, 26, 0, 48);
    // rel = samplePos - vOrig; vUV = (rel.x * vInvXY.x, fma(-rel.y, vInvXY.y, 1.0)); lod = rel.z * vMipScl
    a.vop2("v_subrev_f32", 129, s(36), 101, None);
    a.vop2("v_mul_legacy_f32", 129, s(40), 129, None);
    a.vop2("v_subrev_f32", 130, s(37), 102, None);
    a.v_fma_f32(130, v(130), s(41), F_1, false, NEG0);
    a.vop2("v_subrev_f32", 131, s(38), 103, None);
    a.vop2("v_mul_legacy_f32", 131, s(45), 131, None);
    a.s_waitcnt_lgkm0();
    a.mimg("image_sample_l", 129, &[129, 130, 131], 0, Some(8), 0x7, DIM_2D, false, false);

    // Load vTexMin(64), vTexInv(80), vOutMin(96), vOutRng(112)
    a.smem("s_buffer_load_dwordx4", 36, 12, 64, 102);  // vTexMin
    a.smem("s_buffer_load_dwordx4", 48, 12, 80, 102);  // vTexInv
    a.smem("s_buffer_load_dwordx4", 52, 12, 96, 102);  // vOutMin (s52..54)
    a.s_waitcnt_lgkm0();
    a.s_waitcnt_vm0();
    for c in 0..3u8 {
        a.vop2("v_subrev_f32", 129 + c, s(36 + c), 129 + c, None);
        a.v_mul_f32_sat(129 + c, s(48 + c), v(129 + c));
    }
    a.smem("s_buffer_load_dwordx4", 36, 12, 112, 102); // vOutRng
    a.smem("s_buffer_load_dwordx4", 48, 12, 36, 102);  // vScl (s48..51)
    a.s_waitcnt_lgkm0();
    for c in 0..3u8 {
        a.v_fma_f32(129 + c, v(129 + c), s(36 + c), s(52 + c), false, 0); // vDir
    }
    // normMode == 1 (2D) or == 2 (3D)
    let lbl_nm_chk2 = a.label();
    let lbl_nm_done = a.label();
    a.sopc("s_cmp_eq_u32", s(46), K_1, None);
    a.br("s_cbranch_scc0", lbl_nm_chk2);
    a.vop2("v_mul_legacy_f32", 132, v(129), 129, None);
    a.v_fma_f32(132, v(130), v(130), v(132), false, 0);
    a.v_cmp3("v_cmp_lt_f32", 0, LIT, v(132), 0, Some(0x38D1_B717));
    a.vop1("v_rsq_f32", 132, v(132), None);
    a.v_cndmask(132, K_0, v(132), 0, None);
    a.vop2("v_mul_legacy_f32", 129, v(129), 132, None);
    a.vop2("v_mul_legacy_f32", 130, v(130), 132, None);
    a.br("s_branch", lbl_nm_done);

    a.bind(lbl_nm_chk2);
    a.sopc("s_cmp_eq_u32", s(46), K_2, None);
    a.br("s_cbranch_scc0", lbl_nm_done);
    a.vop2("v_mul_legacy_f32", 132, v(129), 129, None);
    a.v_fma_f32(132, v(130), v(130), v(132), false, 0);
    a.v_fma_f32(132, v(131), v(131), v(132), false, 0);
    a.v_cmp3("v_cmp_lt_f32", 0, LIT, v(132), 0, Some(0x38D1_B717));
    a.vop1("v_rsq_f32", 132, v(132), None);
    a.v_cndmask(132, K_0, v(132), 0, None);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 129 + c, v(129 + c), 132, None);
    }
    a.bind(lbl_nm_done);

    // Load vRange(52): s36=vRange.x, s37=vRange.y, s38=vRange.z; s48..51=vScl; s44=vWeight
    a.smem("s_buffer_load_dwordx4", 36, 12, 52, 102);
    a.s_waitcnt_lgkm0();
    // tTop = sat((hAbove - vRange.y) * vRange.z) -> v132
    a.vop2("v_subrev_f32", 132, s(37), 128, None);
    a.v_mul_f32_sat(132, s(38), v(132));
    // tBot = sat((vScl.w - hAbove) * vRange.x) -> v133
    a.vop2("v_sub_f32", 133, s(51), 128, None);
    a.v_mul_f32_sat(133, s(36), v(133));
    // wAct = (tTop < 1.0) ? vWeight : 0.0 -> v134
    a.v_cmp3("v_cmp_gt_f32", 0, F_1, v(132), 0, None);
    a.v_cndmask(134, K_0, s(44), 0, None);
    // xyS = (tTop > 0.0) ? (vScl.y * tTop) : (vScl.x * tBot) -> v135
    // zV  = (vScl.z * vDir.z) * (1.0 - max(tTop, tBot)) -> v131
    a.v_cmp3("v_cmp_lt_f32", 0, K_0, v(132), 0, None);
    a.vop2("v_mul_legacy_f32", 135, s(49), 132, None); // vScl.y * tTop
    a.vop2("v_mul_legacy_f32", 131, s(50), 131, None); // vScl.z * vDir.z
    a.vop2("v_max_f32", 132, v(132), 133, None);       // max(tTop, tBot)
    a.vop2("v_sub_f32", 132, F_1, 132, None);          // 1.0 - max(tTop, tBot)
    a.vop2("v_mul_legacy_f32", 131, v(131), 132, None);// zV
    a.vop2("v_mul_legacy_f32", 133, s(48), 133, None); // vScl.x * tBot
    a.v_cndmask(135, v(133), v(135), 0, None);         // xyS
    a.vop2("v_mul_legacy_f32", 129, v(135), 129, None);// xyS * vDir.x
    a.vop2("v_mul_legacy_f32", 130, v(135), 130, None);// xyS * vDir.y
    for c in 0..3u8 {
        a.v_fma_f32(121 + c, v(134), v(129 + c), v(121 + c), false, 0);
    }

    a.sop2("s_add_i32", 102, s(102), LIT, Some(144));
    a.sop2("s_add_i32", 100, s(100), K_1, None);
    a.sopc("s_cmp_lt_u32", s(100), s(101), None);
    a.br("s_cbranch_scc1", lbl_vol_loop);

    a.bind(lbl_vol_done);
    // rawW = ambWind + volWind -> v118..120
    for c in 0..3u8 {
        a.vop2("v_add_f32", 118 + c, v(118 + c), 121 + c, None);
    }
    // proj = rawW - dot(rawW, terrN) * terrN -> v121..123
    a.vop2("v_mul_legacy_f32", 128, v(118), 125, None);
    a.v_fma_f32(128, v(119), v(126), v(128), false, 0);
    a.v_fma_f32(128, v(120), v(127), v(128), false, 0);
    for c in 0..3u8 {
        a.v_fma_f32(121 + c, v(128), v(125 + c), v(118 + c), false, NEG0);
    }
    // p2 = dot(proj, proj) -> v128; lenRaw = length(rawW) -> v129
    a.vop2("v_mul_legacy_f32", 128, v(121), 121, None);
    a.v_fma_f32(128, v(122), v(122), v(128), false, 0);
    a.v_fma_f32(128, v(123), v(123), v(128), false, 0);
    a.vop2("v_mul_legacy_f32", 129, v(118), 118, None);
    a.v_fma_f32(129, v(119), v(119), v(129), false, 0);
    a.v_fma_f32(129, v(120), v(120), v(129), false, 0);
    a.vop1("v_sqrt_f32", 129, v(129), None);
    a.v_cmp3("v_cmp_lt_f32", 0, LIT, v(128), 0, Some(0x3A83_126F)); // p2 > 0.001
    a.vop1("v_rsq_f32", 128, v(128), None);
    a.vop2("v_mul_legacy_f32", 128, v(128), 129, None);
    a.v_cndmask(128, K_0, v(128), 0, None);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 121 + c, v(121 + c), 128, None); // defl
    }

    // tBlend = windBuf[wbOff + 224] -> s[36:38]; tFactor = tBlend.z * sat((tBlend.x + (terrZ - samplePos.z)) * tBlend.y)
    a.smem("s_buffer_load_dwordx4", 36, 28, 224, 86);
    a.s_waitcnt_lgkm0();
    a.vop2("v_sub_f32", 128, v(124), 103, None);
    a.vop2("v_add_f32", 128, s(36), 128, None);
    a.v_mul_f32_sat(128, s(37), v(128));
    a.vop2("v_mul_legacy_f32", 128, s(38), 128, None);
    for c in 0..3u8 {
        // terrWind = lerp(rawW, defl, tFactor) -> v121
        a.vop2("v_sub_f32", 121 + c, v(121 + c), 118 + c, None);
        a.v_fma_f32(121 + c, v(121 + c), v(128), v(118 + c), false, 0);
        // w = lerp(terrWind, w, coverage)
        a.vop2("v_sub_f32", 112 + c, v(112 + c), 121 + c, None);
        a.v_fma_f32(112 + c, v(112 + c), v(116), v(121 + c), false, 0);
    }

    a.bind(lbl_s5_done);
    a.s_mov_b64(EXEC_LO, s(94));

    a.bind(lbl_s45_done);
    a.s_mov_b64(EXEC_LO, s(92));

    // Store w (v112..114) into worldW1 (v91..93) if wp==0, else worldW2 (v94..96) & savedWorldW2 (v81..83) if frame==0.
    let lbl_wp_store1 = a.label();
    a.sopc("s_cmp_lg_u32", s(84), K_0, None);
    a.br("s_cbranch_scc1", lbl_wp_store1);
    for c in 0..3u8 {
        a.v_mov_b32(91 + c, v(112 + c));
    }
    a.br("s_branch", lbl_wp_next);

    a.bind(lbl_wp_store1);
    for c in 0..3u8 {
        a.v_mov_b32(94 + c, v(112 + c));
    }
    a.sopc("s_cmp_lg_u32", s(83), K_0, None);
    a.br("s_cbranch_scc1", lbl_wp_next);
    for c in 0..3u8 {
        a.v_mov_b32(81 + c, v(112 + c));
    }

    a.bind(lbl_wp_next);
    a.s_mov_b64(EXEC_LO, s(90));
    a.sop2("s_add_i32", 84, s(84), K_1, None);
    a.sopc("s_cmp_lt_u32", s(84), K_2, None);
    a.br("s_cbranch_scc1", lbl_wp_loop);

    // ========================================================================
    // 2c. Transform worldW1 -> localW (wLen=v113, wDir=v101..103) + ws1Len (v91)
    // ========================================================================
    a.smem("s_load_dwordx4", 28, 16, 0x380, NULL); // windBuf
    a.sopc("s_cmp_lg_u32", s(83), K_0, None);
    a.sop2("s_cselect_b32", 86, LIT, K_0, Some(680));
    a.sop2("s_cselect_b64", 0, s(EXEC_LO), K_0, None); // s[0:1] = isPrev
    a.s_waitcnt_lgkm0();
    a.smem("s_buffer_load_dword", 32, 28, 280, 86); // windStr
    a.s_waitcnt_lgkm0();
    // ws1 = worldW1 * windStr -> v114..116; keep ws1Len = length(ws1) in v91 for leaf flutter!
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 114 + c, s(32), 91 + c, None);
    }
    a.vop2("v_mul_legacy_f32", 91, v(114), 114, None);
    a.v_fma_f32(91, v(115), v(115), v(91), false, 0);
    a.v_fma_f32(91, v(116), v(116), v(91), false, 0);
    a.vop1("v_sqrt_f32", 91, v(91), None); // v91 = length(ws1) (preserved for leaf flutter!)

    // Project ws1 onto (fR0, fR1, fR2) with invRS:
    for (axis, (cr, pr)) in [
        (cfg.cur_r0, cfg.prev_r0),
        (cfg.cur_r1, cfg.prev_r1),
        (cfg.cur_r2, cfg.prev_r2),
    ]
    .iter()
    .enumerate()
    {
        for c in 0..3 {
            a.v_cndmask(117 + c as u8, v(cr[c]), v(pr[c]), 0, None);
        }
        a.vop2("v_mul_legacy_f32", 120, v(117), 117, None);
        a.v_fma_f32(120, v(118), v(118), v(120), false, 0);
        a.v_fma_f32(120, v(119), v(119), v(120), false, 0);
        a.v_cmp3("v_cmp_lt_f32", 2, K_0, v(120), 0, None);
        a.vop1("v_rsq_f32", 120, v(120), None);
        a.v_cndmask(120, K_0, v(120), 2, None); // invRS[axis]
        a.vop2("v_mul_legacy_f32", 101 + axis as u8, v(117), 114, None);
        a.v_fma_f32(101 + axis as u8, v(118), v(115), v(101 + axis as u8), false, 0);
        a.v_fma_f32(101 + axis as u8, v(119), v(116), v(101 + axis as u8), false, 0);
        a.vop2("v_mul_legacy_f32", 101 + axis as u8, v(101 + axis as u8), 120, None);
    }
    // wLenSq -> v113; wLen = sqrt(wLenSq) -> v113; wDir = (wLen > 1e-4) ? localW * rsqrt(wLenSq) : 0 -> v101..103
    a.vop2("v_mul_legacy_f32", 114, v(101), 101, None);
    a.v_fma_f32(114, v(102), v(102), v(114), false, 0);
    a.v_fma_f32(114, v(103), v(103), v(114), false, 0);
    a.vop1("v_sqrt_f32", 113, v(114), None);
    a.v_cmp3("v_cmp_lt_f32", 2, LIT, v(113), 0, Some(0x38D1_B717));
    a.vop1("v_rsq_f32", 114, v(114), None);
    a.v_cndmask(114, K_0, v(114), 2, None);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 101 + c, v(101 + c), 114, None);
    }

    // ========================================================================
    // 2d. Unified Ancestor + Own Branch Loop (`step = 0 ..= depth`, depth <= 8)
    //     ONE static copy of branch windCurve1D + 2 noiseTex + cantilever!
    // ========================================================================
    // delta = 0 -> v[98:100]
    for r in 98..101u8 {
        a.v_mov_b32(r, K_0);
    }
    // frameU = (1,0,0) -> v104..106; frameV = (0,1,0) -> v107..109; frameA = (0,0,1) -> v110..112
    for r in 104..113u8 {
        a.v_mov_b32(r, K_0);
    }
    a.v_mov_b32(104, F_1);
    a.v_mov_b32(108, F_1);
    a.v_mov_b32(112, F_1);

    // Load ancPack (v92, v93) + ownAttach (v115) from propTreeBuf[branchIdx] (s[28:31]).
    a.smem("s_load_dwordx4", 28, 56, 0x00, NULL); // propTreeBuf
    a.s_waitcnt_lgkm0();
    a.mubuf("buffer_load_dwordx2", 92, cfg.branch_idx, 28, K_0, 4, false, true);
    a.mubuf("buffer_load_dword", 115, cfg.branch_idx, 28, K_0, 12, false, true);
    a.vop2("v_and_b32", 116, LIT, 78, Some(0xFF)); // depth = bHdr & 255 -> v116
    a.v_mov_b32(114, v(70));                       // runSeed = asuint(treeHash.z) -> v114
    a.s_waitcnt_vm0();
    a.vop2("v_and_b32", 115, LIT, 115, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 115, v(115), None);    // ownAttach -> v115

    // Load descriptors kept across branch loop:
    //   s[28:31] = propTreeBuf, s[32:39] = windCurve1D, s[40:47] = noiseTex,
    //   s[48:51] = samp65, s[52:55] = samp67
    a.smem("s_load_dwordx8", 32, 56, cfg.wind_curve_off, NULL);
    a.smem("s_load_dwordx8", 40, 16, 0xF00, NULL);
    a.smem("s_load_dwordx4", 48, 24, 0x410, NULL);
    a.smem("s_load_dwordx4", 52, 24, 0x430, NULL);
    a.s_waitcnt_lgkm0();

    a.s_mov_b64(90, s(EXEC_LO));
    a.s_mov_b32(100, K_0); // step = 0
    let lbl_br_loop = a.label();
    let lbl_br_done = a.label();
    a.bind(lbl_br_loop);

    // Keep lanes with step <= depth
    a.v_cmp3("v_cmp_le_u32", 0, s(100), v(116), 0, None);
    a.sop2("s_and_b64", EXEC_LO, s(EXEC_LO), s(0), None);
    a.br("s_cbranch_execz", lbl_br_done);

    // curIdx (v117) and s_val (v118):
    //   if step == depth: curIdx = branchIdx, s_val = ownS (v77)
    //   else: curIdx = ancByte(step); if step+1 == depth { s_val = ownAttach } else { load nextIdx's w12 }
    a.v_cmp3("v_cmp_eq_u32", 0, s(100), v(116), 0, None); // isOwn (s[0:1])
    // Extract byte `step` from (v92, v93) -> v117:
    a.sop2("s_and_b32", 6, s(100), K_3, None);
    a.sop2("s_lshl_b32", 6, s(6), K_3, None); // shift = (step & 3) * 8
    a.sopc("s_cmp_lt_u32", s(100), K_4, None);
    a.sop2("s_cselect_b64", 2, s(EXEC_LO), K_0, None);
    a.v_cndmask(117, v(93), v(92), 2, None);
    a.vop2("v_lshrrev_b32", 117, s(6), 117, None);
    a.vop2("v_and_b32", 117, LIT, 117, Some(0xFF));
    a.v_cndmask(117, v(117), v(cfg.branch_idx), 0, None); // curIdx -> v117

    // Compute attachS (v118): default = ownAttach (v115), override with ownS (v77) if isOwn,
    // or load nextIdx's w12 if (step + 1) < depth!
    a.v_cndmask(118, v(115), v(77), 0, None);
    a.sop2("s_add_i32", 7, s(100), K_1, None); // nextStep = step + 1
    a.v_cmp3("v_cmp_lt_u32", 2, s(7), v(116), 0, None); // nextStep < depth
    let lbl_br_no_next = a.label();
    a.s_and_saveexec_b64(92, s(2));
    a.br("s_cbranch_execz", lbl_br_no_next);
    a.sop2("s_and_b32", 6, s(7), K_3, None);
    a.sop2("s_lshl_b32", 6, s(6), K_3, None);
    a.sopc("s_cmp_lt_u32", s(7), K_4, None);
    a.sop2("s_cselect_b64", 4, s(EXEC_LO), K_0, None);
    a.v_cndmask(119, v(93), v(92), 4, None);
    a.vop2("v_lshrrev_b32", 119, s(6), 119, None);
    a.vop2("v_and_b32", 119, LIT, 119, Some(0xFF));
    a.mubuf("buffer_load_dword", 118, 119, 28, K_0, 12, false, true);
    a.s_waitcnt_vm0();
    a.vop2("v_and_b32", 118, LIT, 118, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 118, v(118), None);
    a.bind(lbl_br_no_next);
    a.s_mov_b64(EXEC_LO, s(92));

    // Load node `curIdx` (v117) fields from propTreeBuf (s[28:31]):
    //   hdr(0)->v119, p12(12..24)->v120..123, p28.x(28)->v124
    a.mubuf("buffer_load_dword", 119, 117, 28, K_0, 0, false, true);
    a.mubuf("buffer_load_dwordx4", 120, 117, 28, K_0, 12, false, true);
    a.mubuf("buffer_load_dword", 124, 117, 28, K_0, 28, false, true);
    a.s_waitcnt_vm0();

    // Unpack wMin/wMax -> curveT = sat((wLen - wMin) / (wMax - wMin)) -> sample windCurve1D -> wStr (v125)
    a.vop2("v_and_b32", 125, LIT, 121, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 125, v(125), None); // wMin
    a.vop2("v_lshrrev_b32", 126, K_16, 121, None);
    a.vop1("v_cvt_f32_f16", 126, v(126), None); // wMax
    a.vop2("v_sub_f32", 126, v(126), 125, None);
    a.vop1("v_rcp_f32", 126, v(126), None);
    a.vop2("v_sub_f32", 125, v(113), 125, None);
    a.v_mul_f32_sat(125, v(125), v(126));
    a.mimg("image_sample_lz", 125, &[125], 32, Some(48), 0x1, DIM_1D, false, false);
    // aAmp = f16tof32(p12.x >> 16) * windFade (v80) -> v126
    a.vop2("v_lshrrev_b32", 126, K_16, 120, None);
    a.vop1("v_cvt_f32_f16", 126, v(126), None);
    a.vop2("v_mul_legacy_f32", 126, v(126), 80, None);
    a.s_waitcnt_vm0();
    a.vop2("v_mul_legacy_f32", 125, v(126), 125, None); // wStr -> v125

    // oscAmp = lerp(oMin, oMax, wStr) -> v126; gain = wStr * p28.x -> v124
    a.vop2("v_mul_legacy_f32", 124, v(125), 124, None);
    a.vop2("v_and_b32", 126, LIT, 123, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 126, v(126), None); // oMin
    a.vop2("v_lshrrev_b32", 127, K_16, 123, None);
    a.vop1("v_cvt_f32_f16", 127, v(127), None); // oMax
    a.vop2("v_sub_f32", 127, v(127), 126, None);
    a.v_fma_f32(126, v(127), v(125), v(126), false, 0); // oscAmp -> v126

    // freq0 = f16(p12.z & 0xFFFF) * 0.01 * fTime -> v120; freq1 = f16(p12.z >> 16) * 0.01 * fTime -> v121
    a.vop2("v_and_b32", 120, LIT, 122, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 120, v(120), None);
    a.vop2("v_mul_legacy_f32", 120, LIT, 120, Some(0x3C23_D70A)); // * 0.01
    a.vop2("v_mul_legacy_f32", 120, v(120), 97, None);
    a.vop2("v_lshrrev_b32", 121, K_16, 122, None);
    a.vop1("v_cvt_f32_f16", 121, v(121), None);
    a.vop2("v_mul_legacy_f32", 121, LIT, 121, Some(0x3C23_D70A));
    a.vop2("v_mul_legacy_f32", 121, v(121), 97, None);

    // PCG2D: h1 = pcg2d_24(runSeed + curIdx) -> (v127, v128); h2 = pcg2d_24(h1.x) -> (v114=new runSeed, v129)
    a.s_mov_lit(10, PCG_K);
    a.s_mov_lit(11, PCG_C);
    a.vop2("v_add_nc_u32", 127, v(114), 117, None);
    emit_pcg2d_24(&mut a, 127, 127, 128, 130, 10, 11);
    emit_pcg2d_24(&mut a, 127, 114, 129, 130, 10, 11); // runSeed updated to h2.x!
    // uvBase = (float2(h1) + treeVf) * INV_2_24 -> v127, v128
    a.vop1("v_cvt_f32_u32", 127, v(127), None);
    a.vop1("v_cvt_f32_u32", 128, v(128), None);
    a.vop2("v_add_f32", 127, v(127), 71, None);
    a.vop2("v_add_f32", 128, v(128), 72, None);
    a.vop2("v_mul_legacy_f32", 127, LIT, 127, Some(INV_2_24));
    a.vop2("v_mul_legacy_f32", 128, LIT, 128, Some(INV_2_24));
    // dir = safe_normalize2(fma(float2(h2), INV_2_23, -1.0)) -> v130, v129
    a.vop1("v_cvt_f32_u32", 130, v(114), None);
    a.vop1("v_cvt_f32_u32", 129, v(129), None);
    a.v_fma_lit(130, v(130), LIT, F_NEG_1, false, 0, INV_2_23);
    a.v_fma_lit(129, v(129), LIT, F_NEG_1, false, 0, INV_2_23);
    emit_safe_norm2(&mut a, 130, 129, 131);

    // Sample noiseTex x2 -> nOsc.xy -> v122, v123
    a.v_fma_f32(131, v(130), v(120), v(127), false, 0);
    a.v_fma_f32(132, v(129), v(120), v(128), false, 0);
    a.mimg("image_sample_lz", 122, &[131, 132], 40, Some(52), 0x3, DIM_2D, false, false);
    a.v_fma_f32(133, v(130), v(121), v(127), false, 0);
    a.v_fma_f32(134, v(129), v(121), v(128), false, 0);
    a.mimg("image_sample_lz", 131, &[133, 134], 40, Some(52), 0x3, DIM_2D, false, false);
    a.s_waitcnt_vm0();
    for c in 0..2u8 {
        a.v_fma_f32(122 + c, v(122 + c), F_2, F_NEG_1, false, 0);
        a.v_fma_f32(131 + c, v(131 + c), F_2, F_NEG_1, false, 0);
        a.vop2("v_sub_f32", 131 + c, v(131 + c), 122 + c, None);
        a.v_fma_f32(122 + c, v(131 + c), v(125), v(122 + c), false, 0);
        a.vop2("v_mul_legacy_f32", 122 + c, v(122 + c), 126, None); // nOsc.x=v122, nOsc.y=v123
    }

    // Load aAxU (32..43) -> v125..127 and aAxV (44..55) -> v128..130 from propTreeBuf[curIdx].
    a.mubuf("buffer_load_dwordx3", 125, 117, 28, K_0, 32, false, true);
    a.mubuf("buffer_load_dwordx3", 128, 117, 28, K_0, 44, false, true);
    a.s_waitcnt_vm0();
    // Transform into current frame: u -> v131..133, v_vec -> v125..127 (overwrite aAxU after u done!)
    // First compute u = frameU * aAxU.x + frameV * aAxU.y + frameA * aAxU.z -> v131..133:
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 131 + c, v(104 + c), 125, None);
        a.v_fma_f32(131 + c, v(107 + c), v(126), v(131 + c), false, 0);
        a.v_fma_f32(131 + c, v(110 + c), v(127), v(131 + c), false, 0);
    }
    // Compute bv = frameU * aAxV.x + frameV * aAxV.y + frameA * aAxV.z -> v125..127:
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 125 + c, v(104 + c), 128, None);
        a.v_fma_f32(125 + c, v(107 + c), v(129), v(125 + c), false, 0);
        a.v_fma_f32(125 + c, v(110 + c), v(130), v(125 + c), false, 0);
    }
    // Now we can overwrite frameU/frameV/frameA (v104..112) with (u, bv, ax = cross(u, bv))!
    // Because frameU/frameV/frameA are ONLY updated from (u, bv, ax) at the end of this iteration!
    for c in 0..3u8 {
        a.v_mov_b32(104 + c, v(131 + c)); // v104..106 = u
        a.v_mov_b32(107 + c, v(125 + c)); // v107..109 = bv
    }
    // ax = cross(u, bv) -> v110..112
    a.vop2("v_mul_legacy_f32", 110, v(106), 108, None);
    a.v_fma_f32(110, v(105), v(109), v(110), false, NEG2);
    a.vop2("v_mul_legacy_f32", 111, v(104), 109, None);
    a.v_fma_f32(111, v(106), v(107), v(111), false, NEG2);
    a.vop2("v_mul_legacy_f32", 112, v(105), 107, None);
    a.v_fma_f32(112, v(104), v(108), v(112), false, NEG2);

    // fU = fma(dot(u, wDir), gain, nOsc.x) -> v122; fV = fma(dot(bv, wDir), gain, nOsc.y) -> v123
    a.vop2("v_mul_legacy_f32", 125, v(104), 101, None);
    a.v_fma_f32(125, v(105), v(102), v(125), false, 0);
    a.v_fma_f32(125, v(106), v(103), v(125), false, 0);
    a.v_fma_f32(122, v(125), v(124), v(122), false, 0);
    a.vop2("v_mul_legacy_f32", 125, v(107), 101, None);
    a.v_fma_f32(125, v(108), v(102), v(125), false, 0);
    a.v_fma_f32(125, v(109), v(103), v(125), false, 0);
    a.v_fma_f32(123, v(125), v(124), v(123), false, 0);

    // Unpack aLen = f16(hdr >> 16) -> v120; prof_x4 = ((hdr >> 6) & 28) -> v121; load c2/c4/d1/d3 -> v124..127
    a.vop2("v_lshrrev_b32", 120, K_16, 119, None);
    a.vop1("v_cvt_f32_f16", 120, v(120), None);
    a.vop2("v_lshrrev_b32", 121, K_6, 119, None);
    a.vop2("v_and_b32", 121, K_28, 121, None);
    a.global_load_dword(124, 121, 62, 0);  // c2
    a.global_load_dword(125, 121, 62, 32); // c4
    a.global_load_dword(126, 121, 62, 64); // d1
    a.global_load_dword(127, 121, 62, 96); // d3
    a.s_waitcnt_vm0();

    // Cantilever disp -> v130..132, slU -> v128, slV -> v129 (temps: v117, v119, v121, v133, v134, v135)
    emit_cantilever_disp(
        &mut a,
        [104, 105, 106],
        [107, 108, 109],
        [110, 111, 112],
        118,
        124,
        125,
        126,
        127,
        120,
        122,
        123,
        128,
        129,
        [130, 131, 132],
        117,
        119,
        121,
        133,
        134,
        135,
    );

    // delta += stepD * ((step == 0) ? shelter : 1.0)
    a.sopc("s_cmp_eq_u32", s(100), K_0, None);
    a.sop2("s_cselect_b64", 0, s(EXEC_LO), K_0, None);
    a.v_cndmask(133, F_1, v(79), 0, None);
    for c in 0..3u8 {
        a.v_fma_f32(98 + c, v(130 + c), v(133), v(98 + c), false, 0);
    }

    // Update frameU/V/A for next iteration (harmless on final iteration since lane exits next):
    //   newU = safe_norm3(u - slU * ax) -> v130..132
    //   newV = safe_norm3(bv - slV * ax) -> v133..135
    //   newA = safe_norm3(ax + slU * u + slV * bv) -> v110..112
    for c in 0..3u8 {
        a.v_fma_f32(130 + c, v(128), v(110 + c), v(104 + c), false, NEG0);
        a.v_fma_f32(133 + c, v(129), v(110 + c), v(107 + c), false, NEG0);
        a.v_fma_f32(110 + c, v(128), v(104 + c), v(110 + c), false, 0);
        a.v_fma_f32(110 + c, v(129), v(107 + c), v(110 + c), false, 0);
    }
    emit_safe_norm3(&mut a, 130, 131, 132, 117);
    emit_safe_norm3(&mut a, 133, 134, 135, 117);
    emit_safe_norm3(&mut a, 110, 111, 112, 117);
    for c in 0..3u8 {
        a.v_mov_b32(104 + c, v(130 + c));
        a.v_mov_b32(107 + c, v(133 + c));
    }

    a.sop2("s_add_i32", 100, s(100), K_1, None);
    a.sopc("s_cmp_le_u32", s(100), K_8, None);
    a.br("s_cbranch_scc1", lbl_br_loop);

    a.bind(lbl_br_done);
    a.s_mov_b64(EXEC_LO, s(90));

    // ========================================================================
    // 2e. Distance-LOD Trunk-Only Blend (if windFade < 1.0; 2 noise samples)
    // ========================================================================
    a.v_cmp3("v_cmp_gt_f32", 0, F_1, v(80), 0, None);
    let lbl_trunk_done = a.label();
    a.s_and_saveexec_b64(90, s(0));
    a.br("s_cbranch_execz", lbl_trunk_done);

    // Load windStr2 = windBuf[280] (always frame 0!) and trunk node fields from propTreeBuf[lastNodeOff].
    a.smem("s_load_dwordx4", 12, 16, 0x380, NULL);  // windBuf
    a.smem("s_load_dwordx4", 28, 56, 0x00, NULL);   // propTreeBuf
    a.smem("s_load_dwordx8", 40, 16, 0xF00, NULL);  // noiseTex
    a.smem("s_load_dwordx4", 52, 24, 0x430, NULL);  // samp67
    a.s_waitcnt_lgkm0();
    a.smem("s_buffer_load_dword", 32, 12, 280, NULL); // windStr2
    a.s_waitcnt_lgkm0();

    // ws2 = worldW2 (v94..96) * windStr2 -> v114..116 -> project onto (fR0, fR1, fR2) -> w2Dir (v101..103), w2Len (v113)
    a.sopc("s_cmp_lg_u32", s(83), K_0, None);
    a.sop2("s_cselect_b64", 0, s(EXEC_LO), K_0, None);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 114 + c, s(32), 94 + c, None);
    }
    for (axis, (cr, pr)) in [
        (cfg.cur_r0, cfg.prev_r0),
        (cfg.cur_r1, cfg.prev_r1),
        (cfg.cur_r2, cfg.prev_r2),
    ]
    .iter()
    .enumerate()
    {
        for c in 0..3 {
            a.v_cndmask(117 + c as u8, v(cr[c]), v(pr[c]), 0, None);
        }
        a.vop2("v_mul_legacy_f32", 120, v(117), 117, None);
        a.v_fma_f32(120, v(118), v(118), v(120), false, 0);
        a.v_fma_f32(120, v(119), v(119), v(120), false, 0);
        a.v_cmp3("v_cmp_lt_f32", 2, K_0, v(120), 0, None);
        a.vop1("v_rsq_f32", 120, v(120), None);
        a.v_cndmask(120, K_0, v(120), 2, None);
        a.vop2("v_mul_legacy_f32", 101 + axis as u8, v(117), 114, None);
        a.v_fma_f32(101 + axis as u8, v(118), v(115), v(101 + axis as u8), false, 0);
        a.v_fma_f32(101 + axis as u8, v(119), v(116), v(101 + axis as u8), false, 0);
        a.vop2("v_mul_legacy_f32", 101 + axis as u8, v(101 + axis as u8), 120, None);
    }
    a.vop2("v_mul_legacy_f32", 114, v(101), 101, None);
    a.v_fma_f32(114, v(102), v(102), v(114), false, 0);
    a.v_fma_f32(114, v(103), v(103), v(114), false, 0);
    a.vop1("v_sqrt_f32", 113, v(114), None); // w2Len
    a.v_cmp3("v_cmp_lt_f32", 2, LIT, v(113), 0, Some(0x38D1_B717));
    a.vop1("v_rsq_f32", 114, v(114), None);
    a.v_cndmask(114, K_0, v(114), 2, None);
    for c in 0..3u8 {
        a.vop2("v_mul_legacy_f32", 101 + c, v(101 + c), 114, None); // w2Dir
    }

    // Scalar loads of trunk node (lastNodeOff = s75); keep tAxW strictly inside 80 B record!
    a.smem("s_buffer_load_dwordx4", 32, 28, 12, 75); // tP12 (s32..35)
    a.smem("s_buffer_load_dwordx4", 36, 28, 28, 75); // tP28 (s36=gain, s37..39=tU)
    a.smem("s_buffer_load_dwordx4", 48, 28, 44, 75); // tAxV (s48..50=tV)
    a.smem("s_buffer_load_dwordx4", 0, 28, 56, 75);  // tOrig (s0..2)
    a.smem("s_buffer_load_dwordx2", 4, 28, 68, 75);  // tAxW.xy (s4..5)
    a.smem("s_buffer_load_dword", 6, 28, 76, 75);    // tAxW.z  (s6)
    a.s_waitcnt_lgkm0();

    // tS = sat(dot(rawLocalPos - tOrig, tAxW)) -> v118
    a.vop2("v_subrev_f32", 114, s(0), cfg.raw_local_pos[0], None);
    a.vop2("v_subrev_f32", 115, s(1), cfg.raw_local_pos[1], None);
    a.vop2("v_subrev_f32", 116, s(2), cfg.raw_local_pos[2], None);
    a.vop2("v_mul_legacy_f32", 118, s(4), 114, None);
    a.v_fma_f32(118, s(5), v(115), v(118), false, 0);
    a.v_fma_f32(118, s(6), v(116), v(118), true, 0);

    // tStr = tAmp * sat((w2Len - tWMin) / (tWMax - tWMin)) -> v125
    a.sop2("s_lshr_b32", 0, s(32), K_16, None);
    a.vop1("v_cvt_f32_f16", 126, s(0), None); // tAmp
    a.sop2("s_and_b32", 0, s(33), LIT, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 125, s(0), None); // tWMin
    a.sop2("s_lshr_b32", 0, s(33), K_16, None);
    a.vop1("v_cvt_f32_f16", 127, s(0), None); // tWMax
    a.vop2("v_sub_f32", 127, v(127), 125, None);
    a.vop1("v_rcp_f32", 127, v(127), None);
    a.vop2("v_sub_f32", 125, v(113), 125, None);
    a.v_mul_f32_sat(125, v(125), v(127));
    a.vop2("v_mul_legacy_f32", 125, v(126), 125, None); // tStr -> v125

    // tOscAmp -> v126; tGain = tStr * tP28.x -> v124
    a.vop2("v_mul_legacy_f32", 124, s(36), 125, None);
    a.sop2("s_and_b32", 0, s(35), LIT, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 126, s(0), None);
    a.sop2("s_lshr_b32", 0, s(35), K_16, None);
    a.vop1("v_cvt_f32_f16", 127, s(0), None);
    a.vop2("v_sub_f32", 127, v(127), 126, None);
    a.v_fma_f32(126, v(127), v(125), v(126), false, 0);

    // tFreq0/1 * curTimeO2Pi (s72!) -> v120, v121
    a.sop2("s_and_b32", 0, s(34), LIT, Some(0xFFFF));
    a.vop1("v_cvt_f32_f16", 120, s(0), None);
    a.vop2("v_mul_legacy_f32", 120, LIT, 120, Some(0x3C23_D70A));
    a.vop2("v_mul_legacy_f32", 120, s(72), 120, None);
    a.sop2("s_lshr_b32", 0, s(34), K_16, None);
    a.vop1("v_cvt_f32_f16", 121, s(0), None);
    a.vop2("v_mul_legacy_f32", 121, LIT, 121, Some(0x3C23_D70A));
    a.vop2("v_mul_legacy_f32", 121, s(72), 121, None);

    // th1 = pcg2d_24(asuint(treeHash.z) + lastNodeIdx); th2 = pcg2d_24(th1.x)
    a.s_mov_lit(10, PCG_K);
    a.s_mov_lit(11, PCG_C);
    a.vop2("v_add_nc_u32", 127, s(74), 70, None);
    emit_pcg2d_24(&mut a, 127, 127, 128, 130, 10, 11);
    emit_pcg2d_24(&mut a, 127, 129, 130, 131, 10, 11);
    a.vop1("v_cvt_f32_u32", 127, v(127), None);
    a.vop1("v_cvt_f32_u32", 128, v(128), None);
    a.vop2("v_add_f32", 127, v(127), 71, None);
    a.vop2("v_add_f32", 128, v(128), 72, None);
    a.vop2("v_mul_legacy_f32", 127, LIT, 127, Some(INV_2_24));
    a.vop2("v_mul_legacy_f32", 128, LIT, 128, Some(INV_2_24));
    a.vop1("v_cvt_f32_u32", 129, v(129), None);
    a.vop1("v_cvt_f32_u32", 130, v(130), None);
    a.v_fma_lit(129, v(129), LIT, F_NEG_1, false, 0, INV_2_23);
    a.v_fma_lit(130, v(130), LIT, F_NEG_1, false, 0, INV_2_23);
    emit_safe_norm2(&mut a, 129, 130, 131);

    // Sample noiseTex x2 -> tNOsc -> v122, v123
    a.v_fma_f32(131, v(129), v(120), v(127), false, 0);
    a.v_fma_f32(132, v(130), v(120), v(128), false, 0);
    a.mimg("image_sample_lz", 122, &[131, 132], 40, Some(52), 0x3, DIM_2D, false, false);
    a.v_fma_f32(133, v(129), v(121), v(127), false, 0);
    a.v_fma_f32(134, v(130), v(121), v(128), false, 0);
    a.mimg("image_sample_lz", 131, &[133, 134], 40, Some(52), 0x3, DIM_2D, false, false);
    a.s_waitcnt_vm0();
    for c in 0..2u8 {
        a.v_fma_f32(122 + c, v(122 + c), F_2, F_NEG_1, false, 0);
        a.v_fma_f32(131 + c, v(131 + c), F_2, F_NEG_1, false, 0);
        a.vop2("v_sub_f32", 131 + c, v(131 + c), 122 + c, None);
        a.v_fma_f32(122 + c, v(131 + c), v(125), v(122 + c), false, 0);
        a.vop2("v_mul_legacy_f32", 122 + c, v(122 + c), 126, None);
    }

    // tU -> v104..106, tV -> v107..109, tAx = cross(tU, tV) -> v110..112
    for c in 0..3u8 {
        a.v_mov_b32(104 + c, s(37 + c));
        a.v_mov_b32(107 + c, s(48 + c));
    }
    a.vop2("v_mul_legacy_f32", 110, v(106), 108, None);
    a.v_fma_f32(110, v(105), v(109), v(110), false, NEG2);
    a.vop2("v_mul_legacy_f32", 111, v(104), 109, None);
    a.v_fma_f32(111, v(106), v(107), v(111), false, NEG2);
    a.vop2("v_mul_legacy_f32", 112, v(105), 107, None);
    a.v_fma_f32(112, v(104), v(108), v(112), false, NEG2);

    // tfU -> v122, tfV -> v123
    a.vop2("v_mul_legacy_f32", 125, v(104), 101, None);
    a.v_fma_f32(125, v(105), v(102), v(125), false, 0);
    a.v_fma_f32(125, v(106), v(103), v(125), false, 0);
    a.v_fma_f32(122, v(125), v(124), v(122), false, 0);
    a.vop2("v_mul_legacy_f32", 125, v(107), 101, None);
    a.v_fma_f32(125, v(108), v(102), v(125), false, 0);
    a.v_fma_f32(125, v(109), v(103), v(125), false, 0);
    a.v_fma_f32(123, v(125), v(124), v(123), false, 0);

    // Load trunk LUT coefficients via scalar s_load_dword from s[62:63] + tProf_x4
    a.sop2("s_lshr_b32", 6, s(76), K_6, None);
    a.sop2("s_and_b32", 6, s(6), K_28, None);
    a.smem("s_load_dword", 0, 62, 0, 6);  // c2
    a.smem("s_load_dword", 1, 62, 32, 6); // c4
    a.smem("s_load_dword", 2, 62, 64, 6); // d1
    a.smem("s_load_dword", 3, 62, 96, 6); // d3
    a.s_waitcnt_lgkm0();
    for i in 0..4u8 {
        a.v_mov_b32(124 + i, s(i));
    }
    emit_cantilever_disp(
        &mut a,
        [104, 105, 106],
        [107, 108, 109],
        [110, 111, 112],
        118,
        124,
        125,
        126,
        127,
        69, // trunkLen
        122,
        123,
        128,
        129,
        [130, 131, 132],
        117,
        119,
        121,
        133,
        134,
        135,
    );
    // delta = lerp(trunkD (v130..132), delta (v98..100), windFade (v80))
    for c in 0..3u8 {
        a.vop2("v_sub_f32", 98 + c, v(98 + c), 130 + c, None);
        a.v_fma_f32(98 + c, v(98 + c), v(80), v(130 + c), false, 0);
    }

    a.bind(lbl_trunk_done);
    a.s_mov_b64(EXEC_LO, s(90));

    // ========================================================================
    // 2f. High-Frequency Leaf Flutter (2 noiseTex + 1 windCurve1D samples)
    // ========================================================================
    // Load cbC_80 (s0..3), cbC_96 (s4..7), cbC_112 (s36..38), noiseTex (s40..47), windCurve1D (s28..35), samp65 (s48..51), samp67 (s52..55)
    a.smem("s_buffer_load_dwordx8", 0, 20, 0x50, NULL);
    a.smem("s_buffer_load_dwordx4", 36, 20, 0x70, NULL);
    a.smem("s_load_dwordx8", 28, 56, cfg.wind_curve_off, NULL);
    a.smem("s_load_dwordx8", 40, 16, 0xF00, NULL);
    a.smem("s_load_dwordx4", 48, 24, 0x410, NULL);
    a.smem("s_load_dwordx4", 52, 24, 0x430, NULL);
    a.s_waitcnt_lgkm0();

    // lfTime = fma(cbC_112.z (s38), vtxCol.z, fTime (v97)) -> v104
    a.v_fma_f32(104, s(38), v(cfg.vtx_col_z), v(97), false, 0);
    // uv0 = fma(lfDir, 0.01 * cbC_80.z * lfTime, lfUvBase); uv1 = fma(lfDir, 0.01 * cbC_80.w * lfTime, lfUvBase)
    a.v_mov_b32(105, s(2));
    a.vop2("v_mul_legacy_f32", 105, LIT, 105, Some(0x3C23_D70A));
    a.vop2("v_mul_legacy_f32", 105, v(105), 104, None);
    a.v_mov_b32(106, s(3));
    a.vop2("v_mul_legacy_f32", 106, LIT, 106, Some(0x3C23_D70A));
    a.vop2("v_mul_legacy_f32", 106, v(106), 104, None);
    a.v_fma_f32(107, v(75), v(105), v(73), false, 0);
    a.v_fma_f32(108, v(76), v(105), v(74), false, 0);
    a.mimg("image_sample_lz", 109, &[107, 108], 40, Some(52), 0x7, DIM_2D, false, false);
    a.v_fma_f32(112, v(75), v(106), v(73), false, 0);
    a.v_fma_f32(113, v(76), v(106), v(74), false, 0);
    a.mimg("image_sample_lz", 114, &[112, 113], 40, Some(52), 0x7, DIM_2D, false, false);

    // lfCurveT = sat((length(ws1) (v91) - cbC_80.x) / (cbC_80.y - cbC_80.x)) -> sample windCurve1D.y -> flutterW (v117)
    a.v_mov_b32(117, s(0));
    a.vop2("v_sub_f32", 117, s(1), 117, None);
    a.vop1("v_rcp_f32", 117, v(117), None);
    a.vop2("v_subrev_f32", 118, s(0), 91, None);
    a.v_mul_f32_sat(117, v(118), v(117));
    a.mimg("image_sample_lz", 117, &[117], 28, Some(48), 0x2, DIM_1D, false, false);
    a.s_waitcnt_vm0();
    a.v_mul_f32_sat(117, v(117), v(80)); // flutterW -> v117

    // lnMix = lerp(ln0*2-1, ln1*2-1, flutterW) * (0.01 * vtxCol.z) -> v109..111
    a.vop2("v_mul_legacy_f32", 118, LIT, cfg.vtx_col_z, Some(0x3C23_D70A));
    for c in 0..3u8 {
        a.v_fma_f32(109 + c, v(109 + c), F_2, F_NEG_1, false, 0);
        a.v_fma_f32(114 + c, v(114 + c), F_2, F_NEG_1, false, 0);
        a.vop2("v_sub_f32", 114 + c, v(114 + c), 109 + c, None);
        a.v_fma_f32(109 + c, v(114 + c), v(117), v(109 + c), false, 0);
        a.vop2("v_mul_legacy_f32", 109 + c, v(109 + c), 118, None);
    }
    // fT = lnMix.x * lerp(cbC_96.x (s4), cbC_96.y (s5), flutterW) -> v109
    // fB = lnMix.y * lerp(cbC_96.z (s6), cbC_96.w (s7), flutterW) -> v110
    // fN = lnMix.z * lerp(cbC_112.x (s36), cbC_112.y (s37), flutterW) -> v111
    for (c, (lo_s, hi_s)) in [(4u8, 5u8), (6, 7), (36, 37)].into_iter().enumerate() {
        a.v_mov_b32(119, s(lo_s));
        a.vop2("v_sub_f32", 119, s(hi_s), 119, None);
        a.v_fma_f32(119, v(119), v(117), s(lo_s), false, 0);
        a.vop2("v_mul_legacy_f32", 109 + c as u8, v(109 + c as u8), 119, None);
    }
    // delta += fB * localB + fT * localT + fN * localN
    for c in 0..3 {
        a.v_fma_f32(98 + c as u8, v(110), v(cfg.local_b[c]), v(98 + c as u8), false, 0);
        a.v_fma_f32(98 + c as u8, v(109), v(cfg.cur_local_t[c]), v(98 + c as u8), false, 0);
        a.v_fma_f32(98 + c as u8, v(111), v(cfg.cur_local_n[c]), v(98 + c as u8), false, 0);
    }

    // Store frame delta into curDelta (v84..86) or prevDelta (v87..89)
    let lbl_store_prev = a.label();
    let lbl_frame_next = a.label();
    a.sopc("s_cmp_lg_u32", s(83), K_0, None);
    a.br("s_cbranch_scc1", lbl_store_prev);
    for c in 0..3u8 {
        a.v_mov_b32(84 + c, v(98 + c));
    }
    a.br("s_branch", lbl_frame_next);

    a.bind(lbl_store_prev);
    for c in 0..3u8 {
        a.v_mov_b32(87 + c, v(98 + c));
    }

    a.bind(lbl_frame_next);
    a.sop2("s_add_i32", 83, s(83), K_1, None);
    a.sopc("s_cmp_lt_u32", s(83), K_2, None);
    a.br("s_cbranch_scc1", lbl_frame_loop);

    // ========================================================================
    // 3. Restore active vertex exec -> s[60:61], write exact live-outs, jump!
    // ========================================================================
    a.bind(lbl_skip_all_wind);
    a.s_mov_b64(EXEC_LO, s(88));
    a.s_mov_b64(60, s(88)); // epilogue at cfg.wind_end begins with `s_mov_b64 exec, s[60:61]`!

    // Compute curPosOut = curLocalPos_in + curDelta (into scratch first to avoid aliasing!)
    for c in 0..3 {
        a.vop2("v_add_f32", 104 + c as u8, v(cfg.cur_local_pos_in[c]), 84 + c as u8, None);
    }
    for c in 0..3 {
        a.v_mov_b32(cfg.cur_pos_out[c], v(104 + c as u8));
        a.v_mov_b32(cfg.prev_delta_out[c], v(87 + c as u8));
    }

    // Jump straight to cfg.wind_end (skipping trailing s_nop fill completely!)
    a.branch_abs_byte(cfg.wind_end);

    let words = a.finish();
    assert!(
        words.len() * 4 <= cfg.wind_end - cfg.wind_start,
        "foliage wind replacement too large: {} B > {} B",
        words.len() * 4,
        cfg.wind_end - cfg.wind_start
    );
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hist_and_foliage_words_decode_cleanly() {
        for w32 in [true, false] {
            let words = build_hist_words(w32);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let decoded = crate::gfx10::decode(&bytes).expect("decode hist GFX10");
            let bars = decoded.iter().filter(|i| i.name() == Some("s_barrier")).count();
            let samps = decoded
                .iter()
                .filter(|i| i.name() == Some("image_sample_lz"))
                .count();
            assert_eq!(samps, 2, "hist w32={w32}");
            assert_eq!(bars, if w32 { 1 } else { 2 }, "hist w32={w32}");
            assert_eq!(decoded.last().and_then(|i| i.name()), Some("s_endpgm"));
        }

        for (name, cfg) in [("skin", &SKIN_CFG), ("rigid", &RIGID_CFG)] {
            let words = build_foliage_wind(cfg);
            // Build a minimal synthetic code slice of size `wind_end - wind_start + 4` with `s_endpgm` at the branch target
            let mut bytes = vec![0u8; (cfg.wind_end - cfg.wind_start) + 4];
            for (i, w) in words.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            let end_off = cfg.wind_end - cfg.wind_start;
            bytes[end_off..end_off + 4].copy_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
            let decoded = crate::gfx10::decode(&bytes).expect("decode foliage wind GFX10");
            let samps = decoded
                .iter()
                .filter(|i| {
                    i.name()
                        .is_some_and(|n| n.starts_with("image_sample") || n.starts_with("image_gather"))
                })
                .count();
            assert!(
                samps <= 22,
                "{name} expected <= 22 image ops in rolled wind, got {samps}"
            );
            assert_eq!(decoded.last().and_then(|i| i.name()), Some("s_endpgm"));
        }
    }

    #[test]
    fn kill_switch_and_table_keys_are_consistent() {
        with_enabled(false, || {
            assert!(!enabled());
            assert_eq!(rule_override(HIST_HASH), None);
            assert_eq!(rule_override(FOLIAGE_SKIN_HASH), None);
            assert_eq!(rule_override(FOLIAGE_RIGID_HASH), None);
            assert_eq!(lds_bytes(HIST_LEN, HIST_FNV), None);
            assert!(code_rules().is_empty());
        });
        with_enabled(true, || {
            assert!(enabled());
            assert_eq!(rule_override(HIST_HASH), Some(None));
            assert_eq!(rule_override(FOLIAGE_SKIN_HASH), None);
            assert_eq!(rule_override(FOLIAGE_RIGID_HASH), None);
            assert_eq!(lds_bytes(HIST_LEN, HIST_FNV), Some(HIST_LDS_BYTES));
            assert_eq!(code_rules().len(), 3);
            let (r_hits, c_hits) = stage0_hits();
            assert!(r_hits >= 1 && c_hits >= 1);
        });
    }
}
