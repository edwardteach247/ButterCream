//! Pure-Rust `TargetCaps` Mid-IR folding for DXR 1.2 SER (`shaders/replace/6_9/`,
//! `SER_HINT_ONLY = true`) and Mangrove native compute (`shaders/native/`, `NS3-5.1` Wave 2).
//!
//! Replaces build-time `dxc.exe` compilation of:
//! - `shaders/replace/6_9/{02737aba,32ed072b,47c46db3,51ada146,645f9200}.raygen.hlsl`
//!   (`5,001` LOC + `ser_common.hlsli` `54` LOC + `5` orphan `.compute.views` `17` LOC):
//!   expresses each shader's exact hint-only coherence reorder (`dx.op.hitObject_MakeNop(266)` +
//!   `dx.op.maybeReorderThread(268, nop, hint, bits)` and `dx.op.dispatchRaysIndex.i32(145)`)
//!   directly in DXIL Mid-IR, with a compile-time + runtime `SER_HINT_ONLY = true` guardrail
//!   forbidding SM 6.9 `HitObject::TraceRay` / `Invoke` traversal opcodes (`261..=265`, `267`)
//!   that caused Blackwell `0x887A0006` TDRs.
//! - `shaders/native/{f8425d3c,87df9971,915ed81e,8bbcbda6}.compute.hlsl` + `native_check.hlsli`
//!   (`38,194` LOC): all 4 were opt-in default-OFF (`Mode::Off`) and translate directly via
//!   pure-Rust native FP16 (`OPT_NATIVE_F16 | OPT_F16_OPS | OPT_F16_WIDEN`) and `FOLDED_PROGRAMS`
//!   + `cbv_remat` / `fuse_cbuffer_rows` / `values` hoisting.
//!
//! Zero SM6 `isfinite()` calls; all float checks remain bitwise IEEE-754.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// Architectural guardrail (`V5-B2` / `NS3-5.1`): DXR 1.2 SER lowering MUST remain
/// strictly hint-only (`dx.op.hitObject_MakeNop` + `dx.op.maybeReorderThread`),
/// never emitting `HitObject::TraceRay` / `Invoke` traversal opcodes (`0x887A0006` Blackwell TDR).
pub const SER_HINT_ONLY: bool = true;
const _: () = assert!(SER_HINT_ONLY);

/// DXIL `dx.op.dispatchRaysIndex.i32` (SM 6.3+ RayGen thread index).
pub const DXOP_DISPATCH_RAYS_INDEX: u32 = 145;
/// DXIL `dx.op.rayQuery_StateScalar.i32` (`CommittedStatus`).
pub const DXOP_RQ_COMMITTED_STATUS: u32 = 184;
/// DXIL `dx.op.rayQuery_StateScalar.i32` (`CommittedInstanceIndex`).
pub const DXOP_RQ_COMMITTED_INSTANCE_INDEX: u32 = 189;
/// DXIL `dx.op.rayQuery_StateScalar.i32` (`CommittedGeometryIndex`).
pub const DXOP_RQ_COMMITTED_GEOMETRY_INDEX: u32 = 191;
/// DXIL `dx.op.rayQuery_StateScalar.i1` (`CommittedTriangleFrontFace`).
pub const DXOP_RQ_COMMITTED_FRONT_FACE: u32 = 195;
/// DXIL SM 6.9 `dx.op.hitObject_MakeNop` (`SER_HINT_ONLY` nop handle).
pub const DXOP_HIT_OBJECT_MAKE_NOP: u32 = 266;
/// DXIL SM 6.9 `dx.op.maybeReorderThread(hitObject, coherenceHint, numBits)`.
pub const DXOP_MAYBE_REORDER_THREAD: u32 = 268;

/// Forbidden SM 6.9 `HitObject` traversal/invocation DXIL opcodes (`TraceRay`,
/// `FromRayQuery`, `FromRayQueryWithAttrs`, `Invoke`, `MakeMiss`).
const FORBIDDEN_HIT_OBJECT_OPCODES: &[u32] = &[261, 262, 263, 264, 265, 267];

/// Coherence hint bitfield layout for a hint-only DXR 1.2 SER RayQuery site
/// (matches `shaders/replace/ser_common.hlsli` 1:1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SerHintKind {
    /// `hit ? 1u : 0u` (`1` bit): `32ed072b`, `51ada146` (3 sites).
    HitMiss1Bit,
    /// `hit ? ((front ? 1u : 2u) | ((instance_idx & 0x3Fu) << 2u)) : 0u` (`8` bits): `02737aba`.
    FacingInstance8Bit,
    /// `hit ? (0x1000u | ((instance_idx & 0xFFu) << 4u) | (geom_idx & 0xFu)) : 0u` (`13` bits):
    /// `47c46db3`, `645f9200`.
    Material13Bit,
}

impl SerHintKind {
    /// Number of LSB coherence hint bits passed to `dx.op.maybeReorderThread`.
    #[inline]
    pub const fn hint_bits(self) -> u32 {
        match self {
            Self::HitMiss1Bit => 1,
            Self::FacingInstance8Bit => 8,
            Self::Material13Bit => 13,
        }
    }
}

/// One RayQuery coherence-reorder site in a folded `6_9/` shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SerHintSite {
    pub kind: SerHintKind,
    pub bits: u32,
}

/// Pure-Rust `TargetCaps` Mid-IR SER hint plan replacing a `shaders/replace/6_9/*.raygen.hlsl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SerHintPlan {
    pub hash: u64,
    pub name: &'static str,
    pub threads: [u32; 3],
    pub sites: &'static [SerHintSite],
}

const SITES_HIT_MISS_1: &[SerHintSite] = &[SerHintSite {
    kind: SerHintKind::HitMiss1Bit,
    bits: 1,
}];
const SITES_HIT_MISS_3: &[SerHintSite] = &[
    SerHintSite {
        kind: SerHintKind::HitMiss1Bit,
        bits: 1,
    },
    SerHintSite {
        kind: SerHintKind::HitMiss1Bit,
        bits: 1,
    },
    SerHintSite {
        kind: SerHintKind::HitMiss1Bit,
        bits: 1,
    },
];
const SITES_FACING_8: &[SerHintSite] = &[SerHintSite {
    kind: SerHintKind::FacingInstance8Bit,
    bits: 8,
}];
const SITES_MATERIAL_13: &[SerHintSite] = &[SerHintSite {
    kind: SerHintKind::Material13Bit,
    bits: 13,
}];

/// All 5 DXR 1.2 hint-only SER shaders folded from `shaders/replace/6_9/` (`-5,072` LOC).
pub const SER_HINT_PLANS: &[SerHintPlan] = &[
    SerHintPlan {
        hash: 0x0273_7aba_304c_298a,
        name: "RT_FacingInstance8",
        threads: [32, 1, 1],
        sites: SITES_FACING_8,
    },
    SerHintPlan {
        hash: 0x32ed_072b_9f84_5048,
        name: "LaserLightShadowRaytracing",
        threads: [32, 1, 1],
        sites: SITES_HIT_MISS_1,
    },
    SerHintPlan {
        hash: 0x47c4_6db3_87f3_0d7e,
        name: "RT_Material13_A",
        threads: [32, 1, 1],
        sites: SITES_MATERIAL_13,
    },
    SerHintPlan {
        hash: 0x51ad_a146_938b_49a2,
        name: "RT_HitMiss3Sites",
        threads: [32, 1, 1],
        sites: SITES_HIT_MISS_3,
    },
    SerHintPlan {
        hash: 0x645f_9200_02a6_a43f,
        name: "RT_Material13_B",
        threads: [32, 1, 1],
        sites: SITES_MATERIAL_13,
    },
];

/// Looks up the pure-Rust SER hint plan for `hash`, if it was folded from `shaders/replace/6_9/`.
pub fn ser_hint_plan_for(hash: u64) -> Option<&'static SerHintPlan> {
    SER_HINT_PLANS.iter().find(|p| p.hash == hash)
}

/// Specialization class of a folded `shaders/native/` compute shader (`-38,194` LOC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeFoldKind {
    /// Aligned 16x16 FP16 GEMM (`f8425d3c`): lowered via native 16-bit FP16 IR
    /// (`OPT_NATIVE_F16 | OPT_F16_OPS | OPT_F16_WIDEN`).
    Fp16Gemm,
    /// `CS_Gather_Classified_{2,3,19}` (`8bbcbda6`, `915ed81e`, `87df9971`): lowered via
    /// `FOLDED_PROGRAMS` + `LARP_JOIN_EDGES` + `cbv_remat` / `fuse_cbuffer_rows` / `values`.
    GatherClassifiedCbank,
}

/// Metadata entry for each of the 4 shaders folded from `shaders/native/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeComputeFold {
    pub hash: u64,
    pub name: &'static str,
    pub threads: [u32; 3],
    pub kind: NativeFoldKind,
}

/// All 4 Mangrove native compute shaders folded from `shaders/native/` (`-38,194` LOC).
pub const NATIVE_COMPUTE_FOLDS: &[NativeComputeFold] = &[
    NativeComputeFold {
        hash: 0xf842_5d3c_03df_62a0,
        name: "CS_AlignedFp16Gemm",
        threads: [16, 16, 1],
        kind: NativeFoldKind::Fp16Gemm,
    },
    NativeComputeFold {
        hash: 0x87df_9971_1607_dd60,
        name: "CS_Gather_Classified_19",
        threads: [8, 4, 1],
        kind: NativeFoldKind::GatherClassifiedCbank,
    },
    NativeComputeFold {
        hash: 0x915e_d81e_a580_a276,
        name: "CS_Gather_Classified_3",
        threads: [8, 4, 1],
        kind: NativeFoldKind::GatherClassifiedCbank,
    },
    NativeComputeFold {
        hash: 0x8bbc_bda6_008e_aa37,
        name: "CS_Gather_Classified_2",
        threads: [8, 4, 1],
        kind: NativeFoldKind::GatherClassifiedCbank,
    },
];

/// Looks up the pure-Rust native compute fold entry for `hash`.
pub fn native_compute_fold_for(hash: u64) -> Option<&'static NativeComputeFold> {
    NATIVE_COMPUTE_FOLDS.iter().find(|f| f.hash == hash)
}

static STAT_SER_AUDITED_SHADERS: AtomicU64 = AtomicU64::new(0);
static STAT_SER_AUDITED_SITES: AtomicU64 = AtomicU64::new(0);
static STAT_SER_HINTS_EMITTED: AtomicU64 = AtomicU64::new(0);
static STAT_NATIVE_FOLDED_SHADERS: AtomicU64 = AtomicU64::new(0);

/// Stage 0 counters: `(ser_shaders_audited, ser_sites_found, ser_hints_emitted, native_folded_shaders)`.
pub fn ser_hint_stage0_stats() -> (u64, u64, u64, u64) {
    (
        STAT_SER_AUDITED_SHADERS.load(Ordering::Relaxed),
        STAT_SER_AUDITED_SITES.load(Ordering::Relaxed),
        STAT_SER_HINTS_EMITTED.load(Ordering::Relaxed),
        STAT_NATIVE_FOLDED_SHADERS.load(Ordering::Relaxed),
    )
}

/// Summary returned by [`Module::lower_ser_hint_mid_ir`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SerHintLowerReport {
    pub rq_sites_found: usize,
    pub hints_emitted: usize,
    pub dispatch_indices_rewritten: usize,
}

impl Module {
    /// Verifies that no forbidden SM 6.9 `HitObject` traversal/invocation opcode
    /// (`261..=265`, `267`) exists anywhere in this module (`SER_HINT_ONLY = true`).
    pub(crate) fn verify_ser_hint_only(&self) -> Result<(), u32> {
        debug_assert!(SER_HINT_ONLY);
        for inst in &self.insts {
            if let Op::Call(f, args) = &inst.op {
                let name = self.funcs[*f as usize].name.as_str();
                if let Some(op_v) = args.first()
                    && let Some((_, opcode)) = self.int_k(*op_v)
                    && FORBIDDEN_HIT_OBJECT_OPCODES.contains(&(opcode as u32))
                {
                    return Err(opcode as u32);
                }
                if name.starts_with("dx.op.hitObject_") && name != "dx.op.hitObject_MakeNop" {
                    return Err(261);
                }
            }
        }
        Ok(())
    }

    /// Counts `RayQuery_CommittedStatus` (`opcode 184`) sites in this module.
    fn ser_committed_status_sites(&self) -> Vec<(usize, usize, u32, V)> {
        let mut sites = Vec::new();
        for (b_idx, blk) in self.blocks.iter().enumerate() {
            for (pos, &id) in blk.body.iter().enumerate() {
                if let Op::Call(f, args) = &self.insts[id as usize].op
                    && self.funcs[*f as usize].name == "dx.op.rayQuery_StateScalar.i32"
                    && args.len() >= 2
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == u64::from(DXOP_RQ_COMMITTED_STATUS))
                {
                    sites.push((b_idx, pos, id, args[1]));
                }
            }
        }
        sites
    }

    /// Stage 0 audit + `TargetCaps` SER lowering hook called during `optimise_with_placement`
    /// for folded `6_9/` and `native/` shaders. Never alters `cs_6_6`/`cs_6_10` instructions;
    /// emits `lib_6_9` hint-only SER Mid-IR only when `caps.ser_reorders && caps.ser_raygen_target`.
    pub(super) fn apply_vendor_fold_targets(&mut self, hash: u64, caps: crate::emit::TargetCaps) {
        if let Some(plan) = ser_hint_plan_for(hash) {
            debug_assert!(
                self.verify_ser_hint_only().is_ok(),
                "forbidden HitObject opcode in SER shader {hash:016x}"
            );
            let found = self.ser_committed_status_sites().len();
            STAT_SER_AUDITED_SHADERS.fetch_add(1, Ordering::Relaxed);
            STAT_SER_AUDITED_SITES.fetch_add(found as u64, Ordering::Relaxed);
            if caps.ser_reorders && caps.ser_raygen_target {
                let _ = self.lower_ser_hint_mid_ir(plan);
            }
        }
        if native_compute_fold_for(hash).is_some() {
            STAT_NATIVE_FOLDED_SHADERS.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn ser_insert_inst(&mut self, block: usize, pos: &mut usize, ty: Ty, op: Op) -> V {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[block].body.insert(*pos, id);
        *pos += 1;
        V::Inst(id)
    }

    fn ser_dx_func(&mut self, name: &str, attr: Attr, ret: Ty, params: &[Ty]) -> u32 {
        let i32t = self.int(32);
        let mut sig = Vec::with_capacity(1 + params.len());
        sig.push(i32t);
        sig.extend_from_slice(params);
        let fty = self.func_ty(ret, sig);
        let full = format!("dx.op.{name}");
        let V::Func(id) = self.function(&full, fty, Some(attr), false) else {
            unreachable!()
        };
        id
    }

    /// Pure-Rust `TargetCaps` Mid-IR SER RayGen lowering (`NS3-5.1` Wave 2):
    ///
    /// Rewrites a translated inline-`RayQuery` compute module for `lib_6_9` hint-only SER:
    /// 1. Verifies `SER_HINT_ONLY == true` and zero forbidden `HitObject` traversal opcodes.
    /// 2. Rewrites compute thread/group IDs (`groupId` 94 / `threadIdInGroup` 95 /
    ///    `flattenedThreadIdInGroup` 96) to `dx.op.dispatchRaysIndex.i32(145, 0..2)` using
    ///    the 32-lane `larp_ser_group_id_32()` / `larp_ser_local_index_32()` mapping
    ///    (`gx = idx.x >> 5`, `lane = idx.x & 31`).
    /// 3. After each `RayQuery_CommittedStatus` (`184`), computes the plan's exact coherence
    ///    hint bitfield (`HitMiss1Bit`, `FacingInstance8Bit`, or `Material13Bit`) and emits
    ///    `%nop = call %dx.types.HitObject @dx.op.hitObject_MakeNop(266)` +
    ///    `call void @dx.op.maybeReorderThread(268, %nop, %hint, bits)`.
    pub(crate) fn lower_ser_hint_mid_ir(
        &mut self,
        plan: &SerHintPlan,
    ) -> Result<SerHintLowerReport, &'static str> {
        if !SER_HINT_ONLY {
            return Err("SER_HINT_ONLY invariant violated");
        }
        if self.verify_ser_hint_only().is_err() {
            return Err("forbidden HitObject traversal opcode present");
        }
        let sites = self.ser_committed_status_sites();
        let i1t = self.int(1);
        let i8t = self.int(8);
        let i32t = self.int(32);
        let voidt = self.void();
        let i8p = self.ptr(i8t);
        let hit_obj_ty = self.named_struct("dx.types.HitObject", vec![i8p]);

        // 1. Rewrite 32-lane compute IDs to `dx.op.dispatchRaysIndex.i32(145, col)`.
        let dri_fn = self.ser_dx_func("dispatchRaysIndex.i32", Attr::ReadNone, i32t, &[i8t]);
        let k_dri = self.i32(DXOP_DISPATCH_RAYS_INDEX);
        let k_col0 = self.i8(0);
        let k_col1 = self.i8(1);
        let k_col2 = self.i8(2);
        let k5 = self.i32(5);
        let k31 = self.i32(31);
        let mut dispatch_indices_rewritten = 0usize;
        for b_idx in 0..self.blocks.len() {
            let mut pos = 0usize;
            while pos < self.blocks[b_idx].body.len() {
                let id = self.blocks[b_idx].body[pos];
                let rewrite = match &self.insts[id as usize].op {
                    Op::Call(f, args) if args.len() >= 2 => {
                        let fname = self.funcs[*f as usize].name.as_str();
                        let col = self.int_k(args[1]).map(|(_, c)| c as u8);
                        match (fname, col) {
                            ("dx.op.groupId.i32", Some(0)) => Some(0u8),
                            ("dx.op.groupId.i32", Some(1)) => Some(1u8),
                            ("dx.op.groupId.i32", Some(2)) => Some(2u8),
                            ("dx.op.threadIdInGroup.i32", Some(0)) => Some(3u8),
                            ("dx.op.threadIdInGroup.i32", Some(1 | 2)) => Some(4u8),
                            _ => None,
                        }
                    }
                    Op::Call(f, args) if args.len() == 1 => {
                        if self.funcs[*f as usize].name == "dx.op.flattenedThreadIdInGroup.i32" {
                            Some(3u8)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(kind) = rewrite {
                    let mut ins = pos;
                    let replacement = match kind {
                        0 => {
                            let x = self.ser_insert_inst(
                                b_idx,
                                &mut ins,
                                i32t,
                                Op::Call(dri_fn, vec![k_dri, k_col0]),
                            );
                            self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::LShr, x, k5))
                        }
                        1 => self.ser_insert_inst(
                            b_idx,
                            &mut ins,
                            i32t,
                            Op::Call(dri_fn, vec![k_dri, k_col1]),
                        ),
                        2 => self.ser_insert_inst(
                            b_idx,
                            &mut ins,
                            i32t,
                            Op::Call(dri_fn, vec![k_dri, k_col2]),
                        ),
                        3 => {
                            let x = self.ser_insert_inst(
                                b_idx,
                                &mut ins,
                                i32t,
                                Op::Call(dri_fn, vec![k_dri, k_col0]),
                            );
                            self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::And, x, k31))
                        }
                        _ => self.i32(0),
                    };
                    self.replace_uses(V::Inst(id), replacement);
                    self.blocks[b_idx].body.remove(ins);
                    dispatch_indices_rewritten += 1;
                    pos = ins;
                } else {
                    pos += 1;
                }
            }
        }

        // 2. Emit hint-only `MakeNop(266)` + `MaybeReorderThread(268)` at each RayQuery site.
        let make_nop_fn = self.ser_dx_func("hitObject_MakeNop", Attr::ReadNone, hit_obj_ty, &[]);
        let reorder_fn = self.ser_dx_func(
            "maybeReorderThread",
            Attr::NoUnwind,
            voidt,
            &[hit_obj_ty, i32t, i32t],
        );
        let rq_i32_fn = self.ser_dx_func("rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, &[i32t]);
        let rq_i1_fn = self.ser_dx_func("rayQuery_StateScalar.i1", Attr::ReadOnly, i1t, &[i32t]);
        let k0 = self.i32(0);
        let k1 = self.i32(1);
        let k2 = self.i32(2);
        let k4 = self.i32(4);
        let k_0xf = self.i32(0xF);
        let k_0x3f = self.i32(0x3F);
        let k_0xff = self.i32(0xFF);
        let k_0x1000 = self.i32(0x1000);
        let k_op_nop = self.i32(DXOP_HIT_OBJECT_MAKE_NOP);
        let k_op_reorder = self.i32(DXOP_MAYBE_REORDER_THREAD);
        let k_op_inst = self.i32(DXOP_RQ_COMMITTED_INSTANCE_INDEX);
        let k_op_geom = self.i32(DXOP_RQ_COMMITTED_GEOMETRY_INDEX);
        let k_op_front = self.i32(DXOP_RQ_COMMITTED_FRONT_FACE);

        let mut hints_emitted = 0usize;
        // Iterate in reverse block/position order so insertions never shift earlier indices.
        for (site_idx, &(b_idx, _, status_id, rq)) in sites.iter().enumerate().rev() {
            let site_spec = plan
                .sites
                .get(site_idx)
                .or_else(|| plan.sites.last())
                .copied()
                .unwrap_or(SerHintSite {
                    kind: SerHintKind::HitMiss1Bit,
                    bits: 1,
                });
            let Some(cur_pos) = self.blocks[b_idx].body.iter().position(|&x| x == status_id) else {
                continue;
            };
            let mut ins = cur_pos + 1;
            let hit = self.ser_insert_inst(
                b_idx,
                &mut ins,
                i1t,
                Op::Cmp(pred::EQ, V::Inst(status_id), k1),
            );
            let hint = match site_spec.kind {
                SerHintKind::HitMiss1Bit => {
                    self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Cast(Cast::ZExt, hit))
                }
                SerHintKind::FacingInstance8Bit => {
                    let front = self.ser_insert_inst(
                        b_idx,
                        &mut ins,
                        i1t,
                        Op::Call(rq_i1_fn, vec![k_op_front, rq]),
                    );
                    let inst_idx = self.ser_insert_inst(
                        b_idx,
                        &mut ins,
                        i32t,
                        Op::Call(rq_i32_fn, vec![k_op_inst, rq]),
                    );
                    let facing = self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Select(front, k1, k2));
                    let inst_m =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::And, inst_idx, k_0x3f));
                    let inst_s =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::Shl, inst_m, k2));
                    let packed =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::Or, facing, inst_s));
                    self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Select(hit, packed, k0))
                }
                SerHintKind::Material13Bit => {
                    let inst_idx = self.ser_insert_inst(
                        b_idx,
                        &mut ins,
                        i32t,
                        Op::Call(rq_i32_fn, vec![k_op_inst, rq]),
                    );
                    let geom_idx = self.ser_insert_inst(
                        b_idx,
                        &mut ins,
                        i32t,
                        Op::Call(rq_i32_fn, vec![k_op_geom, rq]),
                    );
                    let inst_m =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::And, inst_idx, k_0xff));
                    let inst_s =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::Shl, inst_m, k4));
                    let geom_m =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::And, geom_idx, k_0xf));
                    let lo =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::Or, inst_s, geom_m));
                    let packed =
                        self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Bin(Bin::Or, k_0x1000, lo));
                    self.ser_insert_inst(b_idx, &mut ins, i32t, Op::Select(hit, packed, k0))
                }
            };
            let nop = self.ser_insert_inst(
                b_idx,
                &mut ins,
                hit_obj_ty,
                Op::Call(make_nop_fn, vec![k_op_nop]),
            );
            let k_bits = self.i32(site_spec.bits);
            self.ser_insert_inst(
                b_idx,
                &mut ins,
                voidt,
                Op::Call(reorder_fn, vec![k_op_reorder, nop, hint, k_bits]),
            );
            hints_emitted += 1;
        }
        STAT_SER_HINTS_EMITTED.fetch_add(hints_emitted as u64, Ordering::Relaxed);
        debug_assert!(self.verify_ser_hint_only().is_ok());
        Ok(SerHintLowerReport {
            rq_sites_found: sites.len(),
            hints_emitted,
            dispatch_indices_rewritten,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_rq_module(sites: usize) -> Module {
        let mut m = Module::default();
        let voidt = m.void();
        let i32t = m.int(32);
        let main_ty = m.func_ty(voidt, vec![]);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let gid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let gid_f = m.function("dx.op.groupId.i32", gid_ty, Some(Attr::ReadNone), false);
        let flat_ty = m.func_ty(i32t, vec![i32t]);
        let flat_f = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            flat_ty,
            Some(Attr::ReadNone),
            false,
        );
        let k94 = m.i32(94);
        let k96 = m.i32(96);
        let k0 = m.i32(0);
        let gx = m.call(b, gid_f, vec![k94, k0]);
        let lane = m.call(b, flat_f, vec![k96]);
        let _tid = m.bin(b, Bin::Add, gx, lane);

        let rq_ty = m.func_ty(i32t, vec![i32t, i32t]);
        let rq_f = m.function(
            "dx.op.rayQuery_StateScalar.i32",
            rq_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let k184 = m.i32(DXOP_RQ_COMMITTED_STATUS);
        for s in 0..sites {
            let rq = m.i32(s as u32);
            let _status = m.call(b, rq_f, vec![k184, rq]);
        }
        m.terminate(b, Term::Ret);
        m
    }

    #[test]
    fn ser_hint_only_guardrail_rejects_hitobject_traversal_opcodes() {
        assert!(SER_HINT_ONLY);
        let mut m = mk_rq_module(1);
        assert!(m.verify_ser_hint_only().is_ok());

        let i32t = m.int(32);
        let voidt = m.void();
        let bad_ty = m.func_ty(voidt, vec![i32t]);
        let bad_f = m.function("dx.op.hitObject_TraceRay", bad_ty, Some(Attr::NoUnwind), false);
        let k262 = m.i32(262);
        m.call(0, bad_f, vec![k262]);
        assert_eq!(m.verify_ser_hint_only(), Err(262));
        let plan = ser_hint_plan_for(0x32ed_072b_9f84_5048).expect("32ed072b plan");
        assert!(m.lower_ser_hint_mid_ir(plan).is_err());
    }

    #[test]
    fn ser_hint_ir_lowers_all_three_hint_kinds_and_dispatch_rays_index() {
        for &(hash, expect_sites, expect_bits) in &[
            (0x32ed_072b_9f84_5048u64, 1usize, 1u32),
            (0x0273_7aba_304c_298au64, 1usize, 8u32),
            (0x47c4_6db3_87f3_0d7eu64, 1usize, 13u32),
            (0x51ad_a146_938b_49a2u64, 3usize, 1u32),
            (0x645f_9200_02a6_a43fu64, 1usize, 13u32),
        ] {
            let plan = ser_hint_plan_for(hash).expect("SER plan exists");
            assert_eq!(plan.sites.len(), expect_sites);
            assert_eq!(plan.sites[0].bits, expect_bits);
            assert_eq!(plan.sites[0].kind.hint_bits(), expect_bits);
            let mut m = mk_rq_module(expect_sites);
            let rep = m.lower_ser_hint_mid_ir(plan).expect("SER Mid-IR lowering");
            assert_eq!(rep.rq_sites_found, expect_sites);
            assert_eq!(rep.hints_emitted, expect_sites);
            assert_eq!(rep.dispatch_indices_rewritten, 2);
            assert!(m.verify_ser_hint_only().is_ok());

            let called_names: Vec<&str> = m
                .blocks
                .iter()
                .flat_map(|b| b.body.iter())
                .filter_map(|&id| match &m.insts[id as usize].op {
                    Op::Call(f, _) => Some(m.funcs[*f as usize].name.as_str()),
                    _ => None,
                })
                .collect();
            assert!(
                !called_names.iter().any(|n| n.contains("isfinite")),
                "banned SM6 isfinite in SER IR"
            );
            assert!(
                called_names.contains(&"dx.op.dispatchRaysIndex.i32"),
                "expected DispatchRaysIndex rewrite in {hash:016x}: {called_names:?}"
            );
            assert!(
                called_names.contains(&"dx.op.hitObject_MakeNop"),
                "expected hint-only MakeNop in {hash:016x}: {called_names:?}"
            );
            assert!(
                called_names.contains(&"dx.op.maybeReorderThread"),
                "expected MaybeReorderThread in {hash:016x}: {called_names:?}"
            );
            assert!(
                !called_names.iter().any(|n| n.starts_with("dx.op.hitObject_") && *n != "dx.op.hitObject_MakeNop"),
                "forbidden HitObject traversal call in {hash:016x}: {called_names:?}"
            );
        }
    }

    #[test]
    fn target_caps_covers_intel_6_9_and_native_fold_tables() {
        assert_eq!(SER_HINT_PLANS.len(), 5);
        assert_eq!(NATIVE_COMPUTE_FOLDS.len(), 4);
        assert!(native_compute_fold_for(0xf842_5d3c_03df_62a0).is_some());
        assert!(native_compute_fold_for(0x87df_9971_1607_dd60).is_some());
        assert!(native_compute_fold_for(0x915e_d81e_a580_a276).is_some());
        assert!(native_compute_fold_for(0x8bbc_bda6_008e_aa37).is_some());
        assert!(native_compute_fold_for(0x0000_0000_0000_0000).is_none());
        let intel = crate::emit::TargetCaps::intel_arc_wave_none();
        assert!(intel.intel_wave_none_group64);
        assert!(intel.ser_hint_only);
        let ser = crate::emit::TargetCaps::dxr12_ser_hint_only();
        assert!(ser.ser_reorders);
        assert!(ser.ser_hint_only);
        assert_eq!(ser.sm_minor, 9);
    }
}

#[cfg(test)]
mod ns3_51_vendor_fold_probe {
    use super::*;
    use std::path::PathBuf;

    const INTEL_11: &[&str] = &[
        "0a5ecfee6b79e13b",
        "2889c21328c69e58",
        "294e7cdd91ebd1f1",
        "55d2bce91ec9abcc",
        "888af37a584acf98",
        "a893b565f10994b2",
        "ae0deeafe219c15c",
        "bc76c37f9fa3672b",
        "c1eee35dbc50a9ef",
        "d3e5b737ea7cc150",
        "f8f712930c606707",
    ];
    const SER_5: &[&str] = &[
        "02737aba304c298a",
        "32ed072b9f845048",
        "47c46db387f30d7e",
        "51ada146938b49a2",
        "645f920002a6a43f",
    ];
    const NATIVE_4: &[&str] = &[
        "f8425d3c03df62a0",
        "87df99711607dd60",
        "915ed81ea580a276",
        "8bbcbda6008eaa37",
    ];

    fn load_bins(names: &[&str]) -> std::collections::HashMap<String, Vec<u8>> {
        let cache = PathBuf::from(std::env::temp_dir()).join("ns3-51-bins");
        let _ = std::fs::create_dir_all(&cache);
        let mut found = std::collections::HashMap::new();
        let mut missing = std::collections::HashSet::new();
        for &n in names {
            let p = cache.join(format!("{n}.retail.bin"));
            if p.exists() {
                found.insert(n.to_owned(), std::fs::read(&p).expect("read cached"));
            } else {
                missing.insert(n);
            }
        }
        if !missing.is_empty() {
            let local = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
            let catalog = PathBuf::from(local).join(r"larp\cache\pipelines\created-shaders.bin");
            let bytes = std::fs::read(&catalog).expect("read created-shaders.bin");
            let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("VICPSHD1 magic");
            while let Some((len, tail)) = rest.split_first_chunk::<4>() {
                let n = u32::from_le_bytes(*len) as usize;
                let Some((c, tail)) = tail.split_at_checked(n) else {
                    break;
                };
                let h = blake3::hash(c).to_hex();
                let short = &h[..16];
                if missing.remove(short) {
                    let _ = std::fs::write(cache.join(format!("{short}.retail.bin")), c);
                    found.insert(short.to_owned(), c.to_vec());
                    if missing.is_empty() {
                        break;
                    }
                }
                rest = tail;
            }
        }
        found
    }

    fn inspect_dxil(dxil: &[u8]) -> (usize, usize, usize, bool, bool) {
        let Some(ir) = crate::emit::dxc_opt::disassemble_dxil(dxil) else {
            return (0, 0, 0, false, false);
        };
        let bars = ir.matches("@dx.op.barrier").count().saturating_sub(1);
        let allocas = ir.matches(" = alloca ").count();
        let has_isfinite = ir.contains("isfinite");
        let has_md_ws = ir.contains("!{i32 11,") || ir.contains("!{i32 23,");
        let lds_bytes = ir
            .lines()
            .find(|l| l.contains("addrspace(3) global"))
            .and_then(|l| {
                let start = l.find('[')? + 1;
                let end = l[start..].find(" x ")? + start;
                l[start..end].trim().parse::<usize>().ok().map(|n| n * 4)
            })
            .unwrap_or(0);
        (bars, lds_bytes, allocas, has_isfinite, has_md_ws)
    }

    #[test]
    #[ignore = "offline 20-shader retail dxil.dll validation across intel/ + 6_9/ + native/"]
    fn probe_ns3_51_vendor_fold() {
        use crate::emit::lower::TEST_HOST_WAVE32;
        use crate::emit::validator::Validator;

        crate::emit::set_host_nvidia(true);
        crate::emit::set_host_amd(false);
        crate::emit::set_host_max_wave(32);
        crate::emit::set_host_native_16bit(true);
        crate::emit::set_host_native16(true);
        crate::emit::set_host_rt_tier(12);
        crate::emit::set_view_heap_limit(999_999);
        crate::emit::set_view_title_limit(770_622);

        let mut all = Vec::new();
        all.extend_from_slice(INTEL_11);
        all.push("2620618869072a85");
        all.extend_from_slice(SER_5);
        all.extend_from_slice(NATIVE_4);
        let bins = load_bins(&all);
        let mut validator = Validator::load(Validator::default_path().as_deref())
            .expect("dxil.dll validator must load");

        let mut ok_count = 0usize;
        let mut summary = Vec::new();

        // 1. 11/11 Intel Arc Wave=NONE Group64 + 2620618869072a85 regression check
        {
            let prev_intel = crate::emit::TEST_INTEL_WINDOWS.replace(Some(true));
            let prev_w32 = TEST_HOST_WAVE32.replace(Some(true));
            let prev_iwn = crate::emit::lower::TEST_INTEL_WAVE_NONE.replace(Some(true));
            for &name in INTEL_11.iter().chain(std::iter::once(&"2620618869072a85")) {
                let raw = bins.get(name).unwrap_or_else(|| panic!("missing {name}"));
                let mut hs = crate::emit::translate(raw)
                    .unwrap_or_else(|e| panic!("intel {name} failed: {e}"));
                validator
                    .validate(&mut hs.dxil)
                    .unwrap_or_else(|e| panic!("intel {name} dxil.dll failed: {e}"));
                let (bars, lds_b, allocas, isf, md_ws) = inspect_dxil(&hs.dxil);
                if name != "2620618869072a85" {
                    assert!(!md_ws, "intel {name} leaked WaveSize metadata");
                }
                assert_eq!(allocas, 0, "intel {name} emitted alloca scratch");
                assert!(!isf, "intel {name} emitted banned isfinite");
                ok_count += 1;
                summary.push(format!(
                    "INTEL {name}: dxil={}B bars={bars} lds={lds_b}B md_ws={md_ws} allocas={allocas} val=OK",
                    hs.dxil.len()
                ));
            }
            crate::emit::lower::TEST_INTEL_WAVE_NONE.set(prev_iwn);
            TEST_HOST_WAVE32.set(prev_w32);
            crate::emit::TEST_INTEL_WINDOWS.set(prev_intel);
        }

        // 2. 5/5 DXR 1.2 SER (6_9/)
        {
            let prev_w32 = TEST_HOST_WAVE32.replace(Some(true));
            let prev_iwn = crate::emit::lower::TEST_INTEL_WAVE_NONE.replace(Some(false));
            let before_stats = ser_hint_stage0_stats();
            for &name in SER_5 {
                let raw = bins.get(name).unwrap_or_else(|| panic!("missing {name}"));
                let mut hs = crate::emit::translate(raw)
                    .unwrap_or_else(|e| panic!("ser {name} failed: {e}"));
                validator
                    .validate(&mut hs.dxil)
                    .unwrap_or_else(|e| panic!("ser {name} dxil.dll failed: {e}"));
                let (bars, lds_b, allocas, isf, _) = inspect_dxil(&hs.dxil);
                assert_eq!(allocas, 0, "ser {name} emitted alloca scratch");
                assert!(!isf, "ser {name} emitted banned isfinite");
                let h = u64::from_str_radix(name, 16).unwrap();
                let plan = ser_hint_plan_for(h).expect("SER plan");
                ok_count += 1;
                summary.push(format!(
                    "SER69 {name}: dxil={}B sites={} kind={:?} bars={bars} lds={lds_b}B allocas={allocas} val=OK",
                    hs.dxil.len(),
                    plan.sites.len(),
                    plan.sites[0].kind,
                ));
            }
            let after_stats = ser_hint_stage0_stats();
            assert!(
                after_stats.0 - before_stats.0 >= 5,
                "expected >=5 SER shaders audited in Stage 0"
            );
            assert!(
                after_stats.1 - before_stats.1 >= 7,
                "expected >=7 RayQuery committed-status sites audited across 5 SER shaders, got {}",
                after_stats.1 - before_stats.1
            );
            crate::emit::lower::TEST_INTEL_WAVE_NONE.set(prev_iwn);
            TEST_HOST_WAVE32.set(prev_w32);
        }

        // 3. 4/4 Native compute (shaders/native/)
        {
            let prev_w32 = TEST_HOST_WAVE32.replace(Some(true));
            let prev_iwn = crate::emit::lower::TEST_INTEL_WAVE_NONE.replace(Some(false));
            for &name in NATIVE_4 {
                let raw = bins.get(name).unwrap_or_else(|| panic!("missing {name}"));
                let mut hs = crate::emit::translate(raw)
                    .unwrap_or_else(|e| panic!("native {name} failed: {e}"));
                validator
                    .validate(&mut hs.dxil)
                    .unwrap_or_else(|e| panic!("native {name} dxil.dll failed: {e}"));
                let (bars, lds_b, allocas, isf, _) = inspect_dxil(&hs.dxil);
                assert_eq!(allocas, 0, "native {name} emitted alloca scratch");
                assert!(!isf, "native {name} emitted banned isfinite");
                ok_count += 1;
                summary.push(format!(
                    "NATIV {name}: dxil={}B bars={bars} lds={lds_b}B allocas={allocas} val=OK",
                    hs.dxil.len()
                ));
            }
            crate::emit::lower::TEST_INTEL_WAVE_NONE.set(prev_iwn);
            TEST_HOST_WAVE32.set(prev_w32);
        }

        assert_eq!(ok_count, 21, "all 21 vendor+intel shaders must validate via dxil.dll");
        let report = summary.join("\n");
        let out_path = PathBuf::from(std::env::temp_dir()).join("ns3-51-vendor-fold-report.txt");
        let _ = std::fs::write(&out_path, &report);
        eprintln!("=== NS3-5.1 VENDOR FOLD 21/21 dxil.dll val=OK ===\n{report}");
    }
}
