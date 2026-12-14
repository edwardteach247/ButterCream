//! ISA exactness & precision translation levers (`#2095`, `05-larp-dilih` `LARP_FMA_SPLIT`).
//! Registered in [`crate::SWITCHES`] so the shader cache keys on them.
//!
//! - `LARP_ISA_EXACT` (default ON, `=0` disables; `larpcity/larp` `#2095` / `01-vodka`):
//!   `abs`/`neg` on `v_mov_b32` and `v_cndmask_b32` operate on sign bits directly
//!   (preserving denormals & NaN payloads), and `v_cvt_rpi_i32_f32` rounds exact `x + 0.5`.
//! - `LARP_FMA_SPLIT` (default `scoped`; `=1`/`all` splits globally, `=0`/`off` disables;
//!   `05-larp-dilih` / bandaid): lowers console fused f32 multiply-adds (`v_fma_f32`,
//!   `v_fmaak_f32`, `v_fmamk_f32`, `v_fmac_f32`) as separate strict `fmul` + `fadd`
//!   instead of DXIL `FMad`, preventing 16x16 shadow blocks on sunlit skin
//!   (`0xab5455fc6abb804f` and its tiled shadow cascade siblings) caused by driver FMA
//!   re-fusion while keeping single-op hardware `FMad` on all other shaders.

/// Mode for `LARP_FMA_SPLIT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FmaSplitMode {
    /// Never split `v_fma*_f32`; emit DXIL `FMad` everywhere (`=0`, `off`, `false`, `none`).
    Off,
    /// Split `v_fma*_f32` only on tiled-shadow cascade shaders (`cascade_tiles::Kind::Cascade`,
    /// including `0xab5455fc6abb804f`), emitting single-op `FMad` everywhere else (default).
    Scoped,
    /// Split `v_fma*_f32` globally across every shader (`=1`, `on`, `true`, `all`, `global`).
    All,
}

fn on_unless_zero(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
    })
}

fn parse_fma_split_mode(raw: Option<&str>) -> FmaSplitMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "none") => FmaSplitMode::Off,
        Some("1" | "on" | "true" | "all" | "global") => FmaSplitMode::All,
        _ => FmaSplitMode::Scoped,
    }
}

/// `LARP_ISA_EXACT` (default ON; `=0` disables; `larpcity/larp` `#2095`).
pub(super) fn isa_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on_unless_zero("LARP_ISA_EXACT"))
}

/// `LARP_FMA_SPLIT` mode (default `Scoped`; `=1`/`all` global, `=0`/`off` disabled).
pub(super) fn fma_split_mode() -> FmaSplitMode {
    static MODE: std::sync::OnceLock<FmaSplitMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_fma_split_mode(std::env::var("LARP_FMA_SPLIT").ok().as_deref()))
}

/// Whether the shader currently being lowered should split `v_fma*_f32` into strict
/// `fmul` + `fadd` instead of DXIL `FMad`.
pub(super) fn fma_split_for_current() -> bool {
    match fma_split_mode() {
        FmaSplitMode::Off => false,
        FmaSplitMode::All => true,
        FmaSplitMode::Scoped => super::by_hash::current_lowering().fma_split,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fma_split_mode_parsing() {
        assert_eq!(parse_fma_split_mode(None), FmaSplitMode::Scoped);
        assert_eq!(parse_fma_split_mode(Some("")), FmaSplitMode::Scoped);
        assert_eq!(parse_fma_split_mode(Some("scoped")), FmaSplitMode::Scoped);
        assert_eq!(parse_fma_split_mode(Some("SCOPED")), FmaSplitMode::Scoped);
        assert_eq!(parse_fma_split_mode(Some("shadow")), FmaSplitMode::Scoped);
        assert_eq!(parse_fma_split_mode(Some("1")), FmaSplitMode::All);
        assert_eq!(parse_fma_split_mode(Some("all")), FmaSplitMode::All);
        assert_eq!(parse_fma_split_mode(Some("TRUE")), FmaSplitMode::All);
        assert_eq!(parse_fma_split_mode(Some("global")), FmaSplitMode::All);
        assert_eq!(parse_fma_split_mode(Some("0")), FmaSplitMode::Off);
        assert_eq!(parse_fma_split_mode(Some("off")), FmaSplitMode::Off);
        assert_eq!(parse_fma_split_mode(Some("false")), FmaSplitMode::Off);
        assert_eq!(parse_fma_split_mode(Some("none")), FmaSplitMode::Off);
    }
}
