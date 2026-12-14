//! ISA exactness & precision translation levers (`#2095`, `05-larp-dilih` `LARP_FMA_SPLIT`).
//! Registered in [`crate::SWITCHES`] so the shader cache keys on them.
//!
//! - `LARP_ISA_EXACT` (default ON, `=0` disables; `larpcity/larp` `#2095` / `01-vodka`):
//!   `abs`/`neg` on `v_mov_b32` and `v_cndmask_b32` operate on sign bits directly
//!   (preserving denormals & NaN payloads), and `v_cvt_rpi_i32_f32` rounds exact `x + 0.5`.
//! - `LARP_FMA_SPLIT` (default ON, `=0` disables; `05-larp-dilih` / bandaid):
//!   lowers console fused f32 multiply-adds (`v_fma_f32`, `v_fmaak_f32`, `v_fmamk_f32`,
//!   `v_fmac_f32`) as separate `fmul` + `fadd` instead of DXIL `FMad`, preventing 16x16
//!   shadow blocks on sunlit skin (`0xab5455fc6abb804f`) caused by driver FMA re-fusion.

fn on_unless_zero(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
    })
}

/// `LARP_ISA_EXACT` (default ON; `=0` disables; `larpcity/larp` `#2095`).
pub(super) fn isa_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_zero("LARP_ISA_EXACT"))
}

/// `LARP_FMA_SPLIT` (default ON; `=0` disables; `05-larp-dilih` / bandaid).
pub(super) fn fma_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_zero("LARP_FMA_SPLIT"))
}
