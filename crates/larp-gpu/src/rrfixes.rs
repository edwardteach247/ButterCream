//! PR #248 (sov87) DLSS Ray Reconstruction fixes (`LARP_RR_FIXES=reset,fallback,exposure|all`,
//! ported from `DropItLikeItsHot`, GPL-3.0-or-later).

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fix {
    Reset = 1,
    Fallback = 2,
    Exposure = 4,
}

fn parse(text: &str) -> u8 {
    text.split([',', ' ', ';'])
        .map(|w| w.trim().to_ascii_lowercase())
        .fold(0, |bits, w| {
            bits | match w.as_str() {
                "all" | "1" | "on" => 7,
                "reset" => Fix::Reset as u8,
                "fallback" => Fix::Fallback as u8,
                "exposure" => Fix::Exposure as u8,
                _ => 0,
            }
        })
}

fn bits() -> u8 {
    static BITS: OnceLock<u8> = OnceLock::new();
    *BITS.get_or_init(|| {
        let bits = std::env::var("LARP_RR_FIXES").map_or(0, |t| parse(&t));
        if bits != 0 {
            let names: Vec<_> = [(Fix::Reset, "reset"), (Fix::Fallback, "fallback"), (Fix::Exposure, "exposure")]
                .into_iter()
                .filter(|(f, _)| bits & *f as u8 != 0)
                .map(|(_, n)| n)
                .collect();
            tracing::info!("DLSS Ray Reconstruction: fixes enabled: {} (LARP_RR_FIXES)", names.join(", "));
        }
        bits
    })
}

pub(crate) fn on(fix: Fix) -> bool {
    bits() & fix as u8 != 0
}

pub(crate) fn exposure_fits(made: bool, asked: bool, exact: bool) -> bool {
    if exact { made == asked } else { made || !asked }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_and_exposure_fit_parse() {
        assert_eq!(parse(""), 0);
        assert_eq!(parse("all"), 7);
        assert_eq!(parse("reset, exposure"), 5);
        assert_eq!(parse("Fallback"), 2);
        assert!(exposure_fits(true, false, false));
        assert!(!exposure_fits(true, false, true));
        assert!(exposure_fits(false, false, true));
    }
}
