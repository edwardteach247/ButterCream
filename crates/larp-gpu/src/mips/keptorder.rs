//! `LARP_KEPT_ORDER` (default ON, `=0` disables): evicts kept mip textures in
//! the title's own priority order (`FAR < UNKNOWN < NEAR < REQUESTED`) by
//! reading the title's live `g_tex_mip_slots` array, rather than blind FIFO.
//!
//! Stripped of Gimzzy's 10-model replay background thread and 5 s log thread:
//! zero background work, zero per-event queue mutex, only the fast tier scan
//! inside `Store::drop_for` when memory actually needs to be freed.

use std::sync::OnceLock;

use super::TitleSlot;

/// Eviction tiers, lowest evicted first.
pub(super) const FAR: u8 = 0;
pub(super) const UNKNOWN: u8 = 1;
pub(super) const NEAR: u8 = 2;
pub(super) const REQUESTED: u8 = 3;

/// Scan at least this many oldest kept textures and at most this many per decision.
const SCAN_MIN: usize = 64;
const SCAN_MAX: usize = 1024;

/// Whether `LARP_KEPT_ORDER` is active (default ON; `0`/`off`/`false` disables).
#[inline]
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("LARP_KEPT_ORDER").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Ok("0" | "off" | "false" | "no") => false,
            _ => true,
        };
        if on {
            tracing::info!("LARP_KEPT_ORDER=1: kept mip eviction prioritizes FAR < UNKNOWN < NEAR < REQUESTED");
        }
        on
    })
}

/// Absolute address of `g_tex_mip_slots` (a pointer to the 16-byte mip slots).
static SLOTS_PTR: OnceLock<usize> = OnceLock::new();

/// Installs the title's `g_tex_mip_slots` pointer once both `larp_game::mips`
/// and `larp_game::hooks` agree on the exact RVA for this image hash.
pub fn order_signals(base: usize, slots_rva: usize, hooks_slots_rva: Option<usize>) {
    if !enabled() {
        return;
    }
    match hooks_slots_rva {
        Some(s) if s == slots_rva => {
            let _ = SLOTS_PTR.set(base + slots_rva);
            tracing::debug!(
                rva = format_args!("{slots_rva:#x}"),
                "LARP_KEPT_ORDER: verified g_tex_mip_slots across mip and hook tables"
            );
        }
        Some(s) => {
            tracing::warn!(
                mip_rva = format_args!("{slots_rva:#x}"),
                hook_rva = format_args!("{s:#x}"),
                "LARP_KEPT_ORDER: mip and hook tables disagree on g_tex_mip_slots; keeping FIFO order"
            );
        }
        None => {
            tracing::debug!("LARP_KEPT_ORDER: hook table has no mip_counts for this build; keeping FIFO order");
        }
    }
}

/// Returns the live slot array base address if `LARP_KEPT_ORDER` is enabled and
/// the title has initialized its mip slot array.
pub(super) fn use_base() -> Option<usize> {
    if !enabled() {
        return None;
    }
    let ptr = *SLOTS_PTR.get()?;
    // SAFETY: verified title global pointer (`g_tex_mip_slots`).
    let base = unsafe { std::ptr::read_volatile(ptr as *const usize) };
    (base != 0).then_some(base)
}

/// Reads the live 16-byte mip slot as a hint to classify a kept texture into
/// `FAR`, `UNKNOWN`, `NEAR`, or `REQUESTED`.
fn tier(base: usize, slot: Option<TitleSlot>, first: u32) -> u8 {
    let Some(s) = slot else { return UNKNOWN };
    if base == 0 || s.entries <= first {
        return UNKNOWN;
    }
    let k = (s.entries - first).min(255) as u8;
    let at = base + 16 * usize::from(s.index);
    // SAFETY: live title mip-slot array indexed by u16 from live texinfo+6;
    // torn reads are benign because this is strictly an eviction priority hint.
    let (texture, pending, requested, resident) = unsafe {
        (
            std::ptr::read_volatile(at as *const u64),
            std::ptr::read_volatile((at + 11) as *const u8),
            std::ptr::read_volatile((at + 12) as *const u8),
            std::ptr::read_volatile((at + 14) as *const u8),
        )
    };
    if texture == 0 || requested == 0 {
        return FAR;
    }
    if requested == k && (resident != k || pending > 0) {
        return REQUESTED;
    }
    if requested.abs_diff(k) <= 1 || resident == k {
        return NEAR;
    }
    FAR
}

/// Orders oldest kept textures `(since, bytes, slot, first_level)` into
/// `(tier, fine_rank, since)` eviction order inside reusable `v` until `need`
/// bytes of non-`REQUESTED` textures are covered (scanning between `SCAN_MIN`
/// and `SCAN_MAX` entries). Within `FAR`/`UNKNOWN` tiers, fine mips (`first <= 1`)
/// sort before tiny shared coarse mips (`first >= 2`) so each eviction reclaims
/// 4–16x more VRAM (Atlas Package).
pub(super) fn victims_into(
    base: usize,
    kept: impl Iterator<Item = (u64, u64, Option<TitleSlot>, u32)>,
    need: u64,
    v: &mut Vec<(u8, u8, u64)>,
) {
    v.clear();
    let mut covered = 0u64;
    for (since, bytes, slot, first) in kept {
        if v.len() >= SCAN_MAX {
            break;
        }
        let t = tier(base, slot, first);
        let fine_rank = if t <= UNKNOWN && first <= 1 { 0u8 } else { 1u8 };
        if t < REQUESTED {
            covered = covered.saturating_add(bytes);
        }
        v.push((t, fine_rank, since));
        if v.len() >= SCAN_MIN && covered >= need {
            break;
        }
    }
    v.sort_unstable();
}
