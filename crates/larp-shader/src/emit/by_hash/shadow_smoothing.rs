//! Audit record for opt-in linear-atlas 49-tap `shadow_smoothing`
//! (`b1eb5db361c10621`, `CS_DenoiseShadowMaskPoissonDisc_e4fc30f2_Wrapped`,
//! `len = 9536`, `fnv = 0xb4e6_f7a4_f66f_a67a`; idea ref `124-vodka-continued` `83340ca`).
//!
//! Zero `.dxil` binary blobs imported. Verified against `created-shaders.bin` and
//! `emit/atlas.rs`:
//! - Reference `83340ca` is a 406-line full shader rewrite replacing the retail 8-tap
//!   3-pixel-rotated Poisson disc filter with a dynamic 49-tap (`7x7`) plane-depth
//!   slope Gaussian bilateral loop (`>= 2 px` radius, 4 extra neighbor depth loads,
//!   `exp(-2 * d^2)`, flat-tile fast path) and still writes non-linear `sqrt(v)`.
//! - Expressing that entire loop in raw appended GFX10 bytecode is ~180+ fragile
//!   hand-assembled instructions and would break `emit/atlas.rs::find()`, which
//!   strictly validates the retail shader's exact `Part::{Sqrt,Byte,Value,Class,Square}`
//!   pattern for ButterCream's linear shadow-mask atlas (`round(63 * v) << 2 | class`).
//!
//! Verdict: `INFEASIBLE_WITHOUT_HLSL` (requires a clean-room IR pass or opt-in
//! linear-atlas shader source in a future wave, never a `.dxil` binary).

#[allow(dead_code)]
pub(crate) const HASH: u64 = 0xb1eb_5db3_61c1_0621;
#[allow(dead_code)]
pub(crate) const CODE_LEN: usize = 9536;
#[allow(dead_code)]
pub(crate) const CODE_FNV: u64 = 0xb4e6_f7a4_f66f_a67a;
#[allow(dead_code)]
pub(crate) const STATUS: &str = "INFEASIBLE_WITHOUT_HLSL";
