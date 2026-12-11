//! Opt-in ISA exactness translation levers (`S5`, adapted from DILIH / larpcity
//! `#2095` & `#2096`), each off by default unless its `LARP_*` switch is `1`.
//! Registered in [`crate::SWITCHES`] so the shader cache keys on them.
//!
//! - `LARP_W32_DST_READS=1` (#2096): on wave32 hosts, instructions reading their
//!   own destination (`v_fmac`/`v_mac`/`v_swap`/`v_dot*`), multi-dword scalar
//!   operands, `VCCZ`/`EXECZ`/`SCC`/`LDS_DIRECT`, or interp attributes do not
//!   produce wave-uniform values unless inputs are uniform, and DPP row/bank
//!   write masks test the console lane `0..63`.
//! - `LARP_ISA_EXACT=1` (#2095): `abs`/`neg` on `v_mov_b32` and `v_cndmask_b32`
//!   operate on sign bits directly (preserving denormals & NaN payloads), and
//!   `v_cvt_rpi_i32_f32` floors the exact `x + 0.5`.

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `LARP_ISA_EXACT=1` (larpcity/larp `#2095`).
pub(super) fn isa_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("LARP_ISA_EXACT"))
}

/// `LARP_W32_DST_READS=1` (larpcity/larp `#2096`).
pub(super) fn w32_dst_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("LARP_W32_DST_READS"))
}
