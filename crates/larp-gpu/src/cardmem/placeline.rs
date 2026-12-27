//! Opt-in `LARP_PLACE_LINE=<50..=99>` (default OFF): overrides the
//! card-placement cap (50–99% of budget).

use std::sync::OnceLock;

/// Explicit `LARP_PLACE_LINE` percentage (50..=99), if set.
pub(crate) fn percent() -> Option<u64> {
    static SET: OnceLock<Option<u64>> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("LARP_PLACE_LINE").unwrap_or_default().trim().to_ascii_lowercase();
        if v.is_empty() || v == "0" || v == "off" {
            return None;
        }
        match v.trim_end_matches('%').parse::<u64>() {
            Ok(p) if (50..=99).contains(&p) => {
                tracing::info!("LARP_PLACE_LINE={p}%: overriding copy card-placement ceiling");
                Some(p)
            }
            _ => {
                tracing::warn!("LARP_PLACE_LINE={v:?} is not a percent in 50..=99; ignored");
                None
            }
        }
    })
}
