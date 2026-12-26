//! Audit record for reduced-shadow mip 4-7 fusion (`52a86f2c41d1882b`,
//! `CS_MinMaxGenerateMipMaps_fd2d4348_Wrapped`, `len = 1408`, `fnv = 0xce21_19d5_12f8_9d48`).
//!
//! Verified directly against `created-shaders.bin`:
//! - The retail GFX10 shader ALREADY fuses all four reduced-shadow mip levels into
//!   a single dispatch (8 `image_store`s: `0x40`/`0x80` mip 4, `0x120`/`0xc0` mip 5,
//!   `0x100`/`0xa0` mip 6, `0x60`/`0xe0` mip 7).
//! - The corner-rounding off-by-one bug on the 8 level-3 `image_sample_l` reads
//!   (`0x0d8..0x12c`) is ALREADY covered across all hosts by
//!   `by_hash::ROUNDED_POINT_SAMPLES` (`by_hash/rounded_point_samples.rs:6` ->
//!   `emit/lower.rs:27077`, adding `+1/512` texel nudge).
//!
//! Verdict: `ALREADY_COVERED` (zero duplicate rule needed).

#[allow(dead_code)]
pub(crate) const HASH: u64 = 0x52a8_6f2c_41d1_882b;
#[allow(dead_code)]
pub(crate) const CODE_LEN: usize = 1408;
#[allow(dead_code)]
pub(crate) const CODE_FNV: u64 = 0xce21_19d5_12f8_9d48;
#[allow(dead_code)]
pub(crate) const STATUS: &str = "ALREADY_COVERED";
