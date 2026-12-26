//! `[CLEAN-ROOM]` Low-GI 4-probe + normal-history stabilization for non-RT GPUs
//! (GTX 10/16, RDNA 1, Polaris; `NM-4c` / `NS3-1.3`, `LARP_GI_LOW_TITLE=1` opts out).
//!
//! Strictly when `!rt_active`, resolves `low_probes` from `larp_titledb::TitleDb::retail_1_0_2_1()`
//! (no raw image VAs or unregistered `base + 0x...` arithmetic) and stabilizes the
//! Low-GI preset slot (`+4` bytes): `[0]: 2 -> 4` probes/tile and `[12]: 0 -> 1`
//! normal history so shade flicker stops on LegacyCompat / no-RT hardware.

const SYMBOL_NAME: &str = "low_probes";
const LOW_PROBES_OFFSET: usize = 4;
const LOW_PROBES_MIN_LEN: usize = 13;
const STOCK_PROBES_PER_TILE: u8 = 2;
const STABLE_PROBES_PER_TILE: u8 = 4;
const STOCK_NORMAL_HISTORY: u8 = 0;
const STABLE_NORMAL_HISTORY: u8 = 1;

/// Returns `true` when the player explicitly opts back into the stock title
/// 2-probe Low-GI setting (`LARP_GI_LOW_TITLE=1|on|true|yes`).
pub(crate) fn keep_title_from_env(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Looks up the `low_probes` table RVA from `TitleDb` when registered by `NS3-1.1`.
fn lookup_rva() -> Option<u32> {
    larp_loader::larp_titledb::TitleDb::retail_1_0_2_1()
        .entries()
        .iter()
        .find(|entry| entry.name == SYMBOL_NAME)
        .map(|entry| entry.rva)
}

/// Pure byte patcher for the 13-byte `LOW_PROBES` prefix inside the Low-GI preset slot.
/// Leaves the slice untouched unless `!rt_active && !keep_title` and the stock bytes
/// match `[0] == 2` and `[12] == 0`.
pub(crate) fn patch_low_probes(slot: &mut [u8], rt_active: bool, keep_title: bool) -> bool {
    if rt_active || keep_title || slot.len() < LOW_PROBES_MIN_LEN {
        return false;
    }
    if slot[0] != STOCK_PROBES_PER_TILE || slot[12] != STOCK_NORMAL_HISTORY {
        return false;
    }
    slot[0] = STABLE_PROBES_PER_TILE;
    slot[12] = STABLE_NORMAL_HISTORY;
    true
}

/// Installs the Low-GI 4-probe stabilization patch on the mapped retail `1.0.2.1` image.
///
/// # Safety
/// `base` must point to a mapped retail title image of at least `img_size` bytes, and
/// no title thread may concurrently mutate the preset table during startup.
pub(crate) unsafe fn install(hash: &str, base: usize, img_size: usize, rt_active: bool) -> bool {
    let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
    if !hash.eq_ignore_ascii_case(db.build().blake3_hex) {
        return false;
    }
    let keep_title = keep_title_from_env(std::env::var("LARP_GI_LOW_TITLE").ok().as_deref());
    if rt_active || keep_title {
        return false;
    }
    let Some(rva) = lookup_rva() else {
        tracing::debug!(
            symbol = SYMBOL_NAME,
            "low_probes: symbol not yet registered in TitleDb; skipping until NS3-1.1 merges"
        );
        return false;
    };
    let Some(offset) = (rva as usize).checked_add(LOW_PROBES_OFFSET) else {
        return false;
    };
    let Some(end) = offset.checked_add(LOW_PROBES_MIN_LEN) else {
        return false;
    };
    if base == 0 || end > img_size {
        tracing::warn!(rva = format_args!("{rva:#x}"), img_size, "low_probes: target outside mapped image");
        return false;
    }
    let Some(target) = base.checked_add(offset) else {
        return false;
    };
    // SAFETY: caller guarantees `base..base + img_size` is mapped writable startup memory
    // and bounds checks guarantee `offset + LOW_PROBES_MIN_LEN <= img_size`.
    let slot = unsafe { std::slice::from_raw_parts_mut(target as *mut u8, LOW_PROBES_MIN_LEN) };
    let patched = patch_low_probes(slot, rt_active, keep_title);
    if patched {
        tracing::info!(
            rva = format_args!("{rva:#x}"),
            "low_probes: stabilized non-RT Low-GI preset ([0]: 2->4, [12]: 0->1; LARP_GI_LOW_TITLE=1 opts out)"
        );
    } else {
        tracing::warn!(
            rva = format_args!("{rva:#x}"),
            b0 = slot[0],
            b12 = slot[12],
            "low_probes: unexpected stock bytes, leaving Low-GI preset unchanged"
        );
    }
    patched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_only_stock_bytes_when_no_rt_and_not_opted_out() {
        let mut stock = [0u8; 16];
        stock[0] = 2;
        stock[12] = 0;

        assert!(!patch_low_probes(&mut stock, true, false));
        assert_eq!((stock[0], stock[12]), (2, 0));

        assert!(!patch_low_probes(&mut stock, false, true));
        assert_eq!((stock[0], stock[12]), (2, 0));

        assert!(patch_low_probes(&mut stock, false, false));
        assert_eq!((stock[0], stock[12]), (4, 1));

        // Second application is a no-op because stock bytes no longer match.
        assert!(!patch_low_probes(&mut stock, false, false));
    }

    #[test]
    fn rejects_short_slices_and_unexpected_bytes() {
        let mut short = [2u8; 12];
        assert!(!patch_low_probes(&mut short, false, false));

        let mut wrong_history = [0u8; 13];
        wrong_history[0] = 2;
        wrong_history[12] = 3;
        assert!(!patch_low_probes(&mut wrong_history, false, false));
        assert_eq!((wrong_history[0], wrong_history[12]), (2, 3));

        let mut wrong_probes = [0u8; 13];
        wrong_probes[0] = 8;
        wrong_probes[12] = 0;
        assert!(!patch_low_probes(&mut wrong_probes, false, false));
        assert_eq!((wrong_probes[0], wrong_probes[12]), (8, 0));
    }

    #[test]
    fn opt_out_env_parses_truthy_values_only() {
        assert!(!keep_title_from_env(None));
        assert!(!keep_title_from_env(Some("")));
        assert!(!keep_title_from_env(Some("0")));
        assert!(!keep_title_from_env(Some("false")));
        assert!(keep_title_from_env(Some("1")));
        assert!(keep_title_from_env(Some(" true ")));
        assert!(keep_title_from_env(Some("ON")));
        assert!(keep_title_from_env(Some("yes")));
    }
}
