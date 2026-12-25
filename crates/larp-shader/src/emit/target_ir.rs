//! Pure Structured Mid-IR and backend [`TargetEmitter`] trait boundary (`FN2-SHD.4`, `V5-E2`).
//!
//! Keeps target-independent descriptor, root-CBV, wave-scan, and numeric-bias operations
//! cleanly separated from DXIL bitcode emission so a future `SpirvEmitter` (native Linux/SteamOS
//! Vulkan 1.4, MIT `gantry` ref) plugs straight in without `dxil-spirv`.
//!
//! Note: any float classification added here must remain bitwise IEEE-754
//! `(asuint(x) & 0x7F800000u) != 0x7F800000u`.

#[cfg(test)]
use crate::native::HwStage;

/// Target-independent SSA value identifier inside a [`MidIrProgram`] lowering step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MidIrVal(pub u32);

/// Descriptor heap class for direct SM 6.6 bindless indexing (`FN2-SHD.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorClass {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

impl DescriptorClass {
    /// Whether this descriptor class indexes `SamplerDescriptorHeap` rather than
    /// `ResourceDescriptorHeap`.
    #[inline]
    pub(crate) const fn is_sampler(self) -> bool {
        matches!(self, Self::Sampler)
    }

    /// Infers the descriptor class from `sampler` and DXIL resource annotation `props.0`.
    #[inline]
    pub(crate) const fn from_props(sampler: bool, props0: u32) -> Self {
        if sampler {
            Self::Sampler
        } else if props0 & 0x1000 != 0 {
            Self::Uav
        } else if (props0 & 0xFF) == 13 {
            Self::Cbv
        } else {
            Self::Srv
        }
    }
}

/// Direct 1:1 SM 6.6 `ResourceDescriptorHeap[idx]` / `SamplerDescriptorHeap[idx]` access,
/// bypassing `SLOT_TABLES` (`t252`) and `IndirectionTable` indirection loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DirectHeapAccess {
    pub class: DescriptorClass,
    pub index: MidIrVal,
    pub non_uniform: bool,
    pub props: (u32, u32),
}

/// Promoted root constant-buffer descriptor access (`b<slot>`), bypassing descriptor tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromotedRootCbv {
    pub slot: u8,
    pub row: u32,
    pub dynamic_offset: bool,
}

/// Target-independent wave reduction / prefix-scan operator (`WL2-D3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaveScanOp {
    AddU,
    AddF,
    MinU,
    MinI,
    MinF,
    MaxU,
    MaxI,
    MaxF,
    And,
    Or,
    Xor,
}

/// Pure backend-agnostic Mid-IR operation lowered through [`TargetEmitter`].
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MidIrOp {
    DirectHeapHandle(DirectHeapAccess),
    PromotedCbvLoad(PromotedRootCbv),
    WavePrefixScan {
        op: WaveScanOp,
        src: MidIrVal,
        inclusive: bool,
    },
    WaveActiveReduce {
        op: WaveScanOp,
        src: MidIrVal,
    },
    StepBias {
        value: MidIrVal,
        bias_bits: u32,
    },
}

/// Single basic block of target-independent Mid-IR operations.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MidIrBlock {
    pub id: usize,
    pub ops: Vec<MidIrOp>,
}

/// Minimal target-independent Structured Mid-IR container passed to [`emit_mid_ir`].
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MidIrProgram {
    pub stage: HwStage,
    pub blocks: Vec<MidIrBlock>,
}

/// Pure `MidIr -> TargetEmitter` trait boundary.
///
/// Implementations emit target handles/instructions (DXIL via [`dxil_adapter::DxilDirectEmitter`],
/// or a future `SpirvEmitter` targeting Vulkan 1.4 `OpTypeRuntimeArray` / subgroup ops) without
/// leaking backend IR types into `MidIrProgram`.
pub(crate) trait TargetEmitter {
    type Handle: Copy;
    type Error;

    fn emit_direct_heap_handle(
        &mut self,
        access: &DirectHeapAccess,
    ) -> Result<Self::Handle, Self::Error>;

    fn emit_promoted_cbv_load(
        &mut self,
        cbv: &PromotedRootCbv,
    ) -> Result<Self::Handle, Self::Error>;

    fn emit_wave_scan(
        &mut self,
        op: WaveScanOp,
        src: MidIrVal,
        inclusive: bool,
    ) -> Result<Self::Handle, Self::Error>;

    fn emit_wave_reduce(
        &mut self,
        op: WaveScanOp,
        src: MidIrVal,
    ) -> Result<Self::Handle, Self::Error>;

    fn emit_step_bias(
        &mut self,
        value: MidIrVal,
        bias_bits: u32,
    ) -> Result<Self::Handle, Self::Error>;
}

/// Drives every operation in `program` through `emitter` in block order.
#[cfg(test)]
pub(crate) fn emit_mid_ir<E: TargetEmitter>(
    program: &MidIrProgram,
    emitter: &mut E,
) -> Result<Vec<E::Handle>, E::Error> {
    let mut out = Vec::new();
    for block in &program.blocks {
        for op in &block.ops {
            let h = match *op {
                MidIrOp::DirectHeapHandle(ref access) => emitter.emit_direct_heap_handle(access)?,
                MidIrOp::PromotedCbvLoad(ref cbv) => emitter.emit_promoted_cbv_load(cbv)?,
                MidIrOp::WavePrefixScan { op, src, inclusive } => {
                    emitter.emit_wave_scan(op, src, inclusive)?
                }
                MidIrOp::WaveActiveReduce { op, src } => emitter.emit_wave_reduce(op, src)?,
                MidIrOp::StepBias { value, bias_bits } => {
                    emitter.emit_step_bias(value, bias_bits)?
                }
            };
            out.push(h);
        }
    }
    Ok(out)
}

/// Concrete DXIL adapter implementing [`TargetEmitter`] directly over `emit::shader::Shader`.
pub(crate) mod dxil_adapter {
    use super::{
        DirectHeapAccess, MidIrVal, PromotedRootCbv, TargetEmitter, WaveScanOp,
    };
    use crate::emit::bitcode::{Attr, Bin, V};
    use crate::emit::shader::{Shader, flags};

    /// Emits SM 6.6 `dx.op.createHandleFromHeap`, promoted root CBVs, Wave32 intrinsic
    /// prefix/reduction ops, and `STEP_BIAS` additions into a DXIL [`Shader`].
    pub(crate) struct DxilDirectEmitter<'a> {
        shader: &'a mut Shader,
        block: usize,
        values: &'a [V],
    }

    impl<'a> DxilDirectEmitter<'a> {
        #[inline]
        pub(crate) fn new(shader: &'a mut Shader, block: usize, values: &'a [V]) -> Self {
            Self {
                shader,
                block,
                values,
            }
        }

        #[inline]
        fn resolve(&self, v: MidIrVal) -> Result<V, &'static str> {
            self.values
                .get(v.0 as usize)
                .copied()
                .ok_or("MidIrVal out of bounds in DxilDirectEmitter")
        }
    }

    impl TargetEmitter for DxilDirectEmitter<'_> {
        type Handle = V;
        type Error = &'static str;

        fn emit_direct_heap_handle(
            &mut self,
            access: &DirectHeapAccess,
        ) -> Result<Self::Handle, Self::Error> {
            let index = self.resolve(access.index)?;
            let h = self.shader.heap_handle(
                self.block,
                index,
                access.class.is_sampler(),
                access.non_uniform,
                access.props,
            );
            super::super::lower::note_sm66_direct_heap_op();
            Ok(h)
        }

        fn emit_promoted_cbv_load(
            &mut self,
            cbv: &PromotedRootCbv,
        ) -> Result<Self::Handle, Self::Error> {
            let h = self.shader.root_cbv_handle(cbv.slot);
            super::super::lower::note_sm66_direct_heap_op();
            Ok(h)
        }

        fn emit_wave_scan(
            &mut self,
            op: WaveScanOp,
            src: MidIrVal,
            inclusive: bool,
        ) -> Result<Self::Handle, Self::Error> {
            let arg = self.resolve(src)?;
            let float = matches!(op, WaveScanOp::AddF);
            if !matches!(op, WaveScanOp::AddU | WaveScanOp::AddF) {
                return Err("a wave prefix of an operation other than a sum");
            }
            self.shader.flags |= flags::WAVE_OPS;
            let ty = if float {
                self.shader.t.f32
            } else {
                self.shader.t.i32
            };
            let sfx = if float { "f32" } else { "i32" };
            let (k0, k1) = (self.shader.m.i8(0), self.shader.m.i8(1));
            let r = self.shader.op(
                self.block,
                &format!("wavePrefixOp.{sfx}"),
                Attr::NoUnwind,
                ty,
                121,
                &[arg, k0, k1],
            );
            Ok(if inclusive {
                self.shader.m.bin(self.block, Bin::Add, r, arg)
            } else {
                r
            })
        }

        fn emit_wave_reduce(
            &mut self,
            op: WaveScanOp,
            src: MidIrVal,
        ) -> Result<Self::Handle, Self::Error> {
            let arg = self.resolve(src)?;
            self.shader.flags |= flags::WAVE_OPS;
            let i32t = self.shader.t.i32;
            match op {
                WaveScanOp::And | WaveScanOp::Or | WaveScanOp::Xor => {
                    let k = self.shader.m.i8(match op {
                        WaveScanOp::And => 0,
                        WaveScanOp::Or => 1,
                        _ => 2,
                    });
                    Ok(self.shader.op(
                        self.block,
                        "waveActiveBit.i32",
                        Attr::NoUnwind,
                        i32t,
                        120,
                        &[arg, k],
                    ))
                }
                _ => {
                    let float = matches!(op, WaveScanOp::AddF | WaveScanOp::MinF | WaveScanOp::MaxF);
                    let ty = if float { self.shader.t.f32 } else { i32t };
                    let sfx = if float { "f32" } else { "i32" };
                    let (code, unsigned) = match op {
                        WaveScanOp::AddU => (0, 1),
                        WaveScanOp::AddF => (0, 0),
                        WaveScanOp::MinU => (2, 1),
                        WaveScanOp::MaxU => (3, 1),
                        WaveScanOp::MinI | WaveScanOp::MinF => (2, 0),
                        _ => (3, 0),
                    };
                    let (k, u) = (self.shader.m.i8(code), self.shader.m.i8(unsigned));
                    Ok(self.shader.op(
                        self.block,
                        &format!("waveActiveOp.{sfx}"),
                        Attr::NoUnwind,
                        ty,
                        119,
                        &[arg, k, u],
                    ))
                }
            }
        }

        fn emit_step_bias(
            &mut self,
            value: MidIrVal,
            bias_bits: u32,
        ) -> Result<Self::Handle, Self::Error> {
            let v = self.resolve(value)?;
            let bias = self.shader.m.f32(bias_bits);
            Ok(self.shader.m.bin(self.block, Bin::Add, v, bias))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockSpirvEmitter {
        next_id: u32,
        log: Vec<String>,
    }

    impl TargetEmitter for MockSpirvEmitter {
        type Handle = u32;
        type Error = &'static str;

        fn emit_direct_heap_handle(
            &mut self,
            access: &DirectHeapAccess,
        ) -> Result<Self::Handle, Self::Error> {
            let id = self.next_id;
            self.next_id += 1;
            self.log.push(format!(
                "heap:{:?}:idx={}:nu={}",
                access.class, access.index.0, access.non_uniform
            ));
            Ok(id)
        }

        fn emit_promoted_cbv_load(
            &mut self,
            cbv: &PromotedRootCbv,
        ) -> Result<Self::Handle, Self::Error> {
            let id = self.next_id;
            self.next_id += 1;
            self.log.push(format!(
                "cbv:slot={}:row={}:dyn={}",
                cbv.slot, cbv.row, cbv.dynamic_offset
            ));
            Ok(id)
        }

        fn emit_wave_scan(
            &mut self,
            op: WaveScanOp,
            src: MidIrVal,
            inclusive: bool,
        ) -> Result<Self::Handle, Self::Error> {
            let id = self.next_id;
            self.next_id += 1;
            self.log
                .push(format!("scan:{op:?}:src={}:inc={inclusive}", src.0));
            Ok(id)
        }

        fn emit_wave_reduce(
            &mut self,
            op: WaveScanOp,
            src: MidIrVal,
        ) -> Result<Self::Handle, Self::Error> {
            let id = self.next_id;
            self.next_id += 1;
            self.log.push(format!("reduce:{op:?}:src={}", src.0));
            Ok(id)
        }

        fn emit_step_bias(
            &mut self,
            value: MidIrVal,
            bias_bits: u32,
        ) -> Result<Self::Handle, Self::Error> {
            let id = self.next_id;
            self.next_id += 1;
            self.log
                .push(format!("bias:val={}:bits=0x{bias_bits:08x}", value.0));
            Ok(id)
        }
    }

    #[test]
    fn mock_target_emitter_consumes_pure_mid_ir_without_dxil() {
        let program = MidIrProgram {
            stage: HwStage::Cs,
            blocks: vec![MidIrBlock {
                id: 0,
                ops: vec![
                    MidIrOp::DirectHeapHandle(DirectHeapAccess {
                        class: DescriptorClass::Srv,
                        index: MidIrVal(3),
                        non_uniform: false,
                        props: (11, 0),
                    }),
                    MidIrOp::DirectHeapHandle(DirectHeapAccess {
                        class: DescriptorClass::Sampler,
                        index: MidIrVal(7),
                        non_uniform: true,
                        props: (0, 0),
                    }),
                    MidIrOp::PromotedCbvLoad(PromotedRootCbv {
                        slot: 128,
                        row: 2,
                        dynamic_offset: false,
                    }),
                    MidIrOp::WavePrefixScan {
                        op: WaveScanOp::AddU,
                        src: MidIrVal(1),
                        inclusive: true,
                    },
                    MidIrOp::WaveActiveReduce {
                        op: WaveScanOp::Or,
                        src: MidIrVal(2),
                    },
                    MidIrOp::StepBias {
                        value: MidIrVal(4),
                        bias_bits: (1.0f32 / 64.0f32).to_bits(),
                    },
                ],
            }],
        };

        let mut mock = MockSpirvEmitter::default();
        let handles = emit_mid_ir(&program, &mut mock).expect("mock emitter");
        assert_eq!(handles, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(
            mock.log,
            vec![
                "heap:Srv:idx=3:nu=false",
                "heap:Sampler:idx=7:nu=true",
                "cbv:slot=128:row=2:dyn=false",
                "scan:AddU:src=1:inc=true",
                "reduce:Or:src=2",
                "bias:val=4:bits=0x3c800000",
            ]
        );
    }

    #[test]
    fn descriptor_class_from_props_maps_all_four_kinds() {
        assert_eq!(DescriptorClass::from_props(true, 0), DescriptorClass::Sampler);
        assert_eq!(DescriptorClass::from_props(false, 13), DescriptorClass::Cbv);
        assert_eq!(
            DescriptorClass::from_props(false, 11 | 0x1000),
            DescriptorClass::Uav
        );
        assert_eq!(DescriptorClass::from_props(false, 11), DescriptorClass::Srv);
    }
}
