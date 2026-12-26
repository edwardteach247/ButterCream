//! Automatic Legacy / NoMesh GPU shader compatibility wall (`V7-L1`, `NM-0..NM-3`).
//!
//! When [`mask`] is `0` (all RTX 20–50, RDNA 2–4, and Intel Arc GPUs), every helper
//! returns immediately and `larp-shader` emits byte-for-byte identical native DXIL.
//!
//! Clean-room architectural credits (`GPL-3.0-or-later`):
//! - `DanShag/deVIant`: single-pass `MeshCorner` `vs_6_6` (`e55e973`), zero-GS `NoGs`
//!   barycentrics (`f1c6092`), and passthrough triangle-inputs GS.
//! - `cicicitroen/pascal-gtx10` & `CheatoOfficial/pascalvodka`: `HOST_NO_RT` miss-mode
//!   and `-D LARP_RT_MISS` shadow-ray miss forms.
//! - `gabztoo/LumeGX-RDNA1`: SoA coalesced `mesh_records` Tier-B fallback and corner
//!   barycentric synthesis.
//! - `BluTiger/larp-amd-rdna1` & `bymsec/victory-rx580`: Tier-B indirect meta layout.
//! - `balci3/Vice-Pascal` (`[CLEAN-ROOM ONLY]`): finite off-screen `(-2,-2,-2,1)` cull
//!   vertex (never QNAN, avoiding RDNA 1 rasterizer hangs).

pub mod bary;
pub mod mesh_corner;
pub mod mesh_expand;

use std::sync::atomic::{AtomicU8, Ordering};

use super::bitcode::Term;
use super::shader::Shader;

pub use bary::{
    BARY_NAME, BaryMode, VERTEX_PREFIX, bary_mode, needs_barycentrics_gs,
    synthesize_triangle_inputs_gs, vertex_copy_name,
};
pub use mesh_corner::{
    CornerMesh, CornerOutputFilter, corner_filter_for_ps, is_corner_eligible,
    is_corner_eligible_container, translate_corner_mesh, translate_corner_mesh_filtered,
};
pub use mesh_expand::{
    ExpandedMesh, ExpandedMeshLayout, LEGACY_MESH_SPACE, SLOT_MESH_META, SLOT_MESH_RECORDS,
    SLOT_MESH_SRV, is_expand_eligible, translate_expanded_mesh,
};

/// `SFI0` bit for `SHADER_FEATURE_BARYCENTRICS`.
pub const SFI0_BARYCENTRICS: u64 = 0x2_0000;
/// `SFI0` bit for `SHADER_FEATURE_NATIVE_16BIT_OPS_PRESENT` (`UseNativeLowPrecision`).
pub const SFI0_NATIVE_16BIT: u64 = 0x4_0000;
/// `SFI0` bit for `SHADER_FEATURE_RAYTRACING_TIER_1_1`.
pub const SFI0_RAYTRACING_1_1: u64 = 0x10_0000;
/// Combined `SFI0` mask forbidden in legacy compatibility shaders.
pub const SFI0_FORBIDDEN_LEGACY: u64 =
    SFI0_BARYCENTRICS | SFI0_RAYTRACING_1_1 | SFI0_NATIVE_16BIT;

/// Bit positions packed into [`mask`].
pub const BIT_MESH_EMUL: u8 = 1 << 0;
pub const BIT_BARY_COMPAT: u8 = 1 << 1;
pub const BIT_NO_RT_MISS: u8 = 1 << 2;
pub const BIT_NO_NATIVE_16BIT: u8 = 1 << 3;
pub const BIT_BARY_EXACT: u8 = 1 << 4;
pub const BIT_NAN_SCRUB: u8 = 1 << 5;

/// Finite off-screen clip position for culled/degenerate vertices (never QNAN,
/// avoiding RDNA 1 QNAN rasterizer hangs; clean-room after `balci3/Vice-Pascal`).
pub(crate) const CULL_POS_BITS: [u32; 4] = [
    (-2.0_f32).to_bits(),
    (-2.0_f32).to_bits(),
    (-2.0_f32).to_bits(),
    1.0_f32.to_bits(),
];

/// Packed primitive sentinel indicating a culled or out-of-bounds primitive.
pub(crate) const CULLED_PRIM: u32 = 0x8000_0000;

/// Immutable legacy shader compatibility flags pushed once at device init.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LegacyShaderConfig {
    /// Emulate `HwStage::Ms` mesh shaders via `MeshCorner` `vs_6_6` / Tier-B `MeshExpand`.
    pub mesh_emul: bool,
    /// Avoid `SV_Barycentrics`, `attributeAtVertex`, and `SFI0_BARYCENTRICS`.
    pub bary_compat: bool,
    /// Lower substituted RT sites as clean misses (`0` `RayQuery`, `0` `SFI0_RAYTRACING_1_1`).
    pub no_rt_miss: bool,
    /// Keep SM 6.2 native `half`/`i16` (`SFI0_NATIVE_16BIT`) and `LARP_INTERP_HIGH_HALF` off.
    pub no_native_16bit: bool,
    /// Opt-in accurate barycentrics (`LARPBARY` / `LARPV1_*` / `LARPV2_*` + GS for VS+PS).
    /// Only takes effect when `bary_compat` is true; default is `false` (fast zero-GS mode).
    pub bary_exact: bool,
    /// Opt-in Pascal NaN/Inf output scrub (`LARP_NAN_SCRUB=1`). Only takes effect when
    /// another legacy compat bit is active; default is `false` (zero extra instructions).
    pub nan_scrub: bool,
}

impl LegacyShaderConfig {
    /// Packs the configuration into the compact `u8` bitmask used in cache keys.
    pub const fn to_mask(self) -> u8 {
        let mut m = 0u8;
        if self.mesh_emul {
            m |= BIT_MESH_EMUL;
        }
        if self.bary_compat {
            m |= BIT_BARY_COMPAT;
        }
        if self.no_rt_miss {
            m |= BIT_NO_RT_MISS;
        }
        if self.no_native_16bit {
            m |= BIT_NO_NATIVE_16BIT;
        }
        if self.bary_exact {
            m |= BIT_BARY_EXACT;
        }
        if self.nan_scrub && m != 0 {
            m |= BIT_NAN_SCRUB;
        }
        m
    }

    /// Unpacks a bitmask produced by [`Self::to_mask`].
    pub const fn from_mask(m: u8) -> Self {
        Self {
            mesh_emul: (m & BIT_MESH_EMUL) != 0,
            bary_compat: (m & BIT_BARY_COMPAT) != 0,
            no_rt_miss: (m & BIT_NO_RT_MISS) != 0,
            no_native_16bit: (m & BIT_NO_NATIVE_16BIT) != 0,
            bary_exact: (m & BIT_BARY_EXACT) != 0,
            nan_scrub: (m & BIT_NAN_SCRUB) != 0,
        }
    }
}

static MASK: AtomicU8 = AtomicU8::new(0);

#[cfg(test)]
thread_local! {
    pub(super) static TEST_MASK: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Sets the process-wide legacy shader compatibility configuration before translation.
/// Also mirrors `cfg.no_rt_miss` into [`super::sites::set_host_no_rt`].
pub fn configure(cfg: LegacyShaderConfig) {
    MASK.store(cfg.to_mask(), Ordering::Relaxed);
    super::sites::set_host_no_rt(cfg.no_rt_miss);
}

/// Returns the current active bitmask (`0` on modern GPUs).
#[inline]
pub fn mask() -> u8 {
    #[cfg(test)]
    if let Some(m) = TEST_MASK.get() {
        return m;
    }
    MASK.load(Ordering::Relaxed)
}

/// Returns the current legacy shader compatibility configuration.
#[inline]
pub fn config() -> LegacyShaderConfig {
    LegacyShaderConfig::from_mask(mask())
}

/// Returns `true` when any legacy compatibility layer is active (`mask() != 0`).
#[inline]
pub fn is_active() -> bool {
    mask() != 0
}

#[inline]
pub fn mesh_emul() -> bool {
    (mask() & BIT_MESH_EMUL) != 0
}

#[inline]
pub fn bary_compat() -> bool {
    (mask() & BIT_BARY_COMPAT) != 0
}

#[inline]
pub fn no_rt_miss() -> bool {
    (mask() & BIT_NO_RT_MISS) != 0
}

#[inline]
pub fn no_native_16bit() -> bool {
    (mask() & BIT_NO_NATIVE_16BIT) != 0
}

#[inline]
pub fn bary_exact() -> bool {
    (mask() & BIT_BARY_EXACT) != 0
}

#[inline]
pub fn nan_scrub() -> bool {
    (mask() & BIT_NAN_SCRUB) != 0
}

/// Replaces NaN and ±Inf with `replacement_bits` using pure bitwise IEEE-754 exponent
/// masking (`(bitcast i32 f & 0x7F80_0000) != 0x7F80_0000`) — never SM6 `isfinite()` and
/// zero `fcmp` ops (immune to `nnan`/`ninf` fast-math, FTZ, and `strict_fp_insts`).
pub(crate) fn scrub_non_finite_f32(
    s: &mut Shader,
    block: usize,
    f: super::bitcode::V,
    replacement_bits: u32,
) -> super::bitcode::V {
    use super::bitcode::{Bin, Cast, pred};
    let bits = s.m.cast(block, Cast::Bitcast, f, s.t.i32);
    let exp_mask = s.m.i32(0x7F80_0000);
    let exp = s.m.bin(block, Bin::And, bits, exp_mask);
    let finite = s.m.cmp(block, pred::NE, exp, exp_mask);
    let rep = s.m.f32(replacement_bits);
    s.m.select(block, finite, f, rep)
}

/// Runs `f` with a thread-local legacy config override (for isolated parallel unit tests).
#[cfg(test)]
pub fn with_config<R>(cfg: LegacyShaderConfig, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<u8>, Option<bool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_MASK.set(self.0);
            super::sites::TEST_HOST_NO_RT.set(self.1);
        }
    }
    let _g = Guard(
        TEST_MASK.replace(Some(cfg.to_mask())),
        super::sites::TEST_HOST_NO_RT.replace(Some(cfg.no_rt_miss)),
    );
    f()
}

/// Writes finite off-screen `(-2.0, -2.0, -2.0, 1.0)` for `SV_Position` and zeros
/// for all other output elements/columns into `block` (does not terminate `block`).
/// Never emits QNAN.
///
/// Also closes `SkipExports` UB (`c8de6dc0`): any `(id, col)` declared in `s.outputs`
/// that has zero live `storeOutput` writes anywhere in the module (e.g. generic `OSG1`
/// elements retained for strict `VS.OSG1 ⊇ PS.ISG1` linkage while Pass-B computation
/// was pruned) gets a constant-zero `storeOutput` emitted into every live `Term::Ret`
/// block (`b != block`) so no declared `OSG1` output is left unwritten on live vertices.
pub(crate) fn emit_culled_outputs(s: &mut Shader, block: usize) {
    let f_zero = s.m.f32(0);
    let i_zero = s.m.i32(0);
    let cull_pos = CULL_POS_BITS.map(|bits| s.m.f32(bits));

    // Close `SkipExports` UB on live vertices before writing `block` (`emit_degenerate`):
    // emit constant zero `storeOutput` in every live `Term::Ret` block for any declared
    // `(id, col)` that currently has zero `storeOutput` writes in `s.m`.
    let live_ret_blocks: Vec<usize> = (0..s.m.block_count())
        .filter(|&b| b != block && matches!(s.m.term(b), Some(Term::Ret)))
        .collect();
    if !live_ret_blocks.is_empty() {
        let written = s.m.stored_output_cols();
        let count = s.outputs.len();
        for id in 0..count {
            let (comp, cols) = (s.outputs[id].comp, s.outputs[id].cols);
            let is_float = comp == 9;
            let name = if is_float {
                "storeOutput.f32"
            } else {
                "storeOutput.i32"
            };
            let val = if is_float { f_zero } else { i_zero };
            let id_v = s.m.i32(id as u32);
            let row0 = s.m.i32(0);
            for col in 0..cols {
                if written.contains(&(id as u32, col)) {
                    continue;
                }
                s.outputs[id].usage |= 1u8 << col;
                let col_v = s.m.i8(col);
                for &ret_blk in &live_ret_blocks {
                    s.op(
                        ret_blk,
                        name,
                        super::bitcode::Attr::NoUnwind,
                        s.t.void,
                        5,
                        &[id_v, row0, col_v, val],
                    );
                }
            }
        }
    }

    let count = s.outputs.len();
    for id in 0..count {
        let (kind, comp, cols) = {
            let e = &mut s.outputs[id];
            let cols = e.cols;
            e.usage |= (1u8 << cols).wrapping_sub(1);
            (e.kind, e.comp, cols)
        };
        let is_float = comp == 9;
        let name = if is_float {
            "storeOutput.f32"
        } else {
            "storeOutput.i32"
        };
        let id_v = s.m.i32(id as u32);
        let row0 = s.m.i32(0);
        for col in 0..cols {
            let val = if kind == 3 && is_float && col < 4 {
                cull_pos[usize::from(col)]
            } else if is_float {
                f_zero
            } else {
                i_zero
            };
            let col_v = s.m.i8(col);
            s.op(
                block,
                name,
                super::bitcode::Attr::NoUnwind,
                s.t.void,
                5,
                &[id_v, row0, col_v, val],
            );
        }
    }
}

/// Writes finite off-screen `(-2.0, -2.0, -2.0, 1.0)` for `SV_Position` and zeros
/// for all other outputs, then terminates `block` with `ret`.
#[allow(dead_code)]
pub(crate) fn emit_culled_and_ret(s: &mut Shader, block: usize) {
    emit_culled_outputs(s, block);
    s.m.terminate(block, Term::Ret);
}

/// Reads the `SFI0` feature flags from a DXIL container (`0` if absent).
#[cfg(test)]
pub(crate) fn read_sfi0(dxil: &[u8]) -> u64 {
    let Ok(c) = crate::dxbc::Container::parse(dxil) else {
        return 0;
    };
    let Some(part) = c.part(crate::dxbc::FourCC::SFI0) else {
        return 0;
    };
    let mut bytes = [0u8; 8];
    let n = part.data.len().min(8);
    bytes[..n].copy_from_slice(&part.data[..n]);
    u64::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_and_default_zero() {
        assert_eq!(LegacyShaderConfig::default().to_mask(), 0);
        assert!(!is_active());
        assert_eq!(bary_mode(), BaryMode::Native);

        let cfg = LegacyShaderConfig {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_exact: true,
            nan_scrub: false,
        };
        let m = cfg.to_mask();
        assert_eq!(m, 0x1F);
        assert_eq!(LegacyShaderConfig::from_mask(m), cfg);

        with_config(cfg, || {
            assert!(is_active());
            assert!(mesh_emul());
            assert!(bary_compat());
            assert!(no_rt_miss());
            assert!(no_native_16bit());
            assert!(bary_exact());
            assert!(super::super::sites::host_no_rt());
            assert_eq!(bary_mode(), BaryMode::Exact);
        });
        assert_eq!(mask(), 0);
        assert!(!super::super::sites::host_no_rt());
    }

    #[test]
    fn cull_pos_is_finite_and_never_qnan() {
        for bits in CULL_POS_BITS {
            let f = f32::from_bits(bits);
            assert!(f.is_finite(), "cull position component must be finite");
        }
        assert_eq!(CULL_POS_BITS.map(f32::from_bits), [-2.0, -2.0, -2.0, 1.0]);
    }

    #[test]
    fn no_native_16bit_suppresses_host_16bit_flags() {
        let prev_16 = super::super::lower::TEST_NATIVE_16BIT.replace(Some(true));
        let prev_16b = super::super::lower::host_native_16bit();
        assert!(prev_16b);
        with_config(
            LegacyShaderConfig {
                no_native_16bit: true,
                ..Default::default()
            },
            || {
                assert!(!super::super::lower::host_native_16bit());
                assert!(!super::super::lower::host_native16());
            },
        );
        assert!(super::super::lower::host_native_16bit());
        super::super::lower::TEST_NATIVE_16BIT.set(prev_16);
    }

    #[test]
    fn host_no_rt_miss_shader_has_zero_rayquery_and_clean_sfi0() {
        let cfg = LegacyShaderConfig {
            no_rt_miss: true,
            ..Default::default()
        };
        with_config(cfg, || {
            assert!(super::super::sites::host_no_rt());
            assert!(!super::super::sites::counted());
            // Confirm a miss-mode compute shader with no RT ops has clean SFI0 & validates.
            let mut s = Shader::new(false);
            s.threads = Some([8, 8, 1]);
            let b = s.entry;
            let zero = s.m.i32(0);
            let h = s.raw_uav_handle_in_space(LEGACY_MESH_SPACE, 0);
            let undef = s.m.undef(s.t.i32);
            let mask1 = s.m.i8(1);
            let align4 = s.m.i32(4);
            s.op(
                b,
                "rawBufferStore.i32",
                super::super::bitcode::Attr::NoUnwind,
                s.t.void,
                140,
                &[h, zero, undef, zero, undef, undef, undef, mask1, align4],
            );
            s.m.terminate(b, Term::Ret);
            let mut dxil = s.finish();
            assert_eq!(read_sfi0(&dxil) & SFI0_FORBIDDEN_LEGACY, 0);
            let text = String::from_utf8_lossy(&dxil);
            assert!(!text.contains("rayQuery"));
            assert!(!text.contains("allocateRayQuery"));
            if let Some(p) = super::super::validator::Validator::default_path() {
                let mut v = super::super::validator::Validator::load(Some(&p)).unwrap();
                v.validate(&mut dxil).expect("validate miss CS");
            }
        });
    }

    #[test]
    fn mask_zero_native_dxil_is_byte_identical() {
        let build_ps = || {
            let mut s = Shader::new(true);
            s.inputs = vec![super::super::container::SigElement {
                name: "SV_Position".into(),
                index: 0,
                kind: 3,
                comp: 9,
                interp: 4,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            s.outputs = vec![super::super::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 0xF,
                half: false,
            }];
            let b = s.entry;
            let undef = s.m.undef(s.t.i32);
            let id0 = s.m.i32(0);
            let row0 = s.m.i32(0);
            let c0 = s.m.i8(0);
            let px = s.op(
                b,
                "loadInput.f32",
                super::super::bitcode::Attr::ReadNone,
                s.t.f32,
                4,
                &[id0, row0, c0, undef],
            );
            for col in 0..4u8 {
                let col_v = s.m.i8(col);
                s.op(
                    b,
                    "storeOutput.f32",
                    super::super::bitcode::Attr::NoUnwind,
                    s.t.void,
                    5,
                    &[id0, row0, col_v, px],
                );
            }
            s.m.terminate(b, Term::Ret);
            s.finish()
        };
        assert_eq!(mask(), 0);
        let baseline = build_ps();
        let again = with_config(LegacyShaderConfig::default(), build_ps);
        assert_eq!(baseline, again, "mask == 0 must emit byte-for-byte identical DXIL");
    }

    #[test]
    fn nan_scrub_validates_dxil_and_respects_bit_mask() {
        let off = LegacyShaderConfig {
            nan_scrub: true,
            ..Default::default()
        };
        assert_eq!(off.to_mask(), 0, "nan_scrub alone must not activate legacy mode");
        let on = LegacyShaderConfig {
            mesh_emul: true,
            nan_scrub: true,
            ..Default::default()
        };
        assert_eq!(on.to_mask(), BIT_MESH_EMUL | BIT_NAN_SCRUB);
        assert_eq!(LegacyShaderConfig::from_mask(on.to_mask()), on);

        let mut s = Shader::new(true);
        s.inputs = vec![super::super::container::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        s.outputs = vec![super::super::container::SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0xF,
            half: false,
        }];
        let b = s.entry;
        let undef = s.m.undef(s.t.i32);
        let id0 = s.m.i32(0);
        let row0 = s.m.i32(0);
        let c0 = s.m.i8(0);
        let px = s.op(
            b,
            "loadInput.f32",
            super::super::bitcode::Attr::ReadNone,
            s.t.f32,
            4,
            &[id0, row0, c0, undef],
        );
        let clean = scrub_non_finite_f32(&mut s, b, px, CULL_POS_BITS[0]);
        for col in 0..4u8 {
            let col_v = s.m.i8(col);
            s.op(
                b,
                "storeOutput.f32",
                super::super::bitcode::Attr::NoUnwind,
                s.t.void,
                5,
                &[id0, row0, col_v, clean],
            );
        }
        s.m.terminate(b, Term::Ret);
        // Confirm bitwise IEEE-754 mask (Cast(Bitcast) + Bin(And, 0x7F80_0000) + Cmp(33/NE)),
        // zero fcmp (pred 0..=15) and zero SM6 isfinite.
        let ir = s.m.print_ir();
        assert!(ir.contains("Cast(Bitcast,"), "expected Cast(Bitcast) in IR:\n{ir}");
        assert!(
            ir.contains("Int(2139095040)"),
            "expected 0x7F80_0000 exponent mask constant in IR:\n{ir}"
        );
        assert!(ir.contains("Bin(And,"), "expected Bin(And) in IR:\n{ir}");
        assert!(
            ir.contains(&format!("Cmp({},", super::super::bitcode::pred::NE)),
            "expected integer icmp ne (pred::NE=33) in IR:\n{ir}"
        );
        assert!(
            !ir.contains("fcmp")
                && !(1..=15u8).any(|p| ir.contains(&format!("Cmp({p},"))),
            "scrub_non_finite_f32 must never emit fcmp:\n{ir}"
        );
        assert!(
            !ir.to_ascii_lowercase().contains("isfinite"),
            "scrub_non_finite_f32 must never emit SM6 isfinite:\n{ir}"
        );
        let mut dxil = s.finish();
        if let Some(p) = super::super::validator::Validator::default_path() {
            let mut v = super::super::validator::Validator::load(Some(&p)).unwrap();
            v.validate(&mut dxil).expect("validate nan_scrub PS DXIL");
        } else {
            panic!("dxil.dll validator not found");
        }
    }
}
