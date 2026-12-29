//! The lean key (`Shift`) leaves a police car's siren alone.
//!
//! Ported from `jfmmm/jf-pc-native-controls` `023f540` (`GPL-3.0-or-later`);
//! retail `1.0.2.1` call-site RVAs live in `larp_titledb::rvadb::native_sync::lean_siren`.
//!
//! In a vehicle with a siren the game's horn button handler also reads the lean
//! (`INPUT_VEH_MOVE_UD`, a controller's left stick): pushed forward past 0.65 it
//! sounds the siren by hand, a slow wail that fades as the stick is let go. The
//! lean key pushes it all the way. Only that single 5-byte call site is replaced
//! via `.pdata`-safe `larp_loader::call_site`, so the key leans a police bike
//! still and a controller's stick sounds the siren as before.

use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use larp_titledb::rvadb::{native_sync::lean_siren as rva, resolve_rva};

use crate::nitrous::{image_size, now_ms};

/// The game may see the lean for a moment after its key is let go.
const LINGERS_MS: u64 = 150;

static READ: AtomicUsize = AtomicUsize::new(0);
/// The forward lean is ours, not a controller's, until then.
static OURS_UNTIL: AtomicU64 = AtomicU64::new(0);

type ActionValue = unsafe extern "win64" fn(*const u8, u32) -> f32;

/// Before the title runs: redirect the horn handler's lean query through
/// [`lean_for_siren`] via `.pdata`-safe 5-byte `larp_loader::call_site`.
/// Fails closed if image bounds or retail bytes do not match.
pub fn install(base: usize) {
    if base == 0 {
        tracing::warn!("native input: null image base; lean siren guard disabled");
        return;
    }
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if !crate::claim_install_once(&INSTALLED) {
        return;
    }
    let size = image_size(base);
    let site = resolve_rva(base, rva::HANDLER_READS_LEAN_RVA);
    let target = resolve_rva(base, rva::ACTION_VALUE_RVA);
    if rva::HANDLER_READS_LEAN_RVA.saturating_add(rva::HANDLER_READS_LEAN_ORIG.len()) > size
        || rva::ACTION_VALUE_RVA.saturating_add(rva::ACTION_VALUE_ENTRY.len()) > size
        || crate::native_input::copy(site as u64, rva::HANDLER_READS_LEAN_ORIG.len()).as_deref()
            != Some(&rva::HANDLER_READS_LEAN_ORIG[..])
        || crate::native_input::copy(target as u64, rva::ACTION_VALUE_ENTRY.len()).as_deref()
            != Some(&rva::ACTION_VALUE_ENTRY[..])
    {
        tracing::warn!(
            "native input: the title's siren lean read is not the expected one; the lean key sounds it"
        );
        return;
    }
    READ.store(target, Release);
    // SAFETY: retail call site and callee bytes verified above before title threads start;
    // `lean_for_siren` matches `ACTION_VALUE`'s Win64 ABI verbatim.
    match unsafe {
        larp_loader::call_site(
            site,
            &rva::HANDLER_READS_LEAN_ORIG,
            lean_for_siren as *const () as usize,
        )
    } {
        Ok(()) => tracing::info!("native input: the lean key does not sound a siren"),
        Err(e) => {
            READ.store(0, Release);
            tracing::warn!(
                error = %e,
                "native input: the title's siren call hook failed; the lean key sounds it"
            );
        }
    }
}

/// Each frame: the lean our keys or the mouse give, forward negative.
pub fn leaned(value: f32) {
    if value < 0.0 {
        OURS_UNTIL.store(now_ms().saturating_add(LINGERS_MS), Relaxed);
    }
}

/// The lean the siren gets: a forward one of ours is suppressed.
fn passed(value: f32, now: u64, ours_until: u64) -> f32 {
    if value < 0.0 && now < ours_until {
        0.0
    } else {
        value
    }
}

/// In `ACTION_VALUE`'s place at `HANDLER_READS_LEAN_RVA`.
unsafe extern "win64" fn lean_for_siren(action: *const u8, flags: u32) -> f32 {
    let orig_addr = READ.load(Acquire);
    // SAFETY: `READ` stores verified retail `ACTION_VALUE_RVA` before the call site is patched.
    let value = unsafe { std::mem::transmute::<usize, ActionValue>(orig_addr)(action, flags) };
    passed(value, now_ms(), OURS_UNTIL.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::passed;

    #[test]
    fn only_our_forward_lean_is_kept_from_the_siren() {
        assert_eq!(passed(-1.0, 100, 250), 0.0, "the key held, or just let go");
        assert_eq!(passed(-0.7, 249, 250), 0.0, "just before linger expiry");
        assert_eq!(passed(-1.0, 250, 250), -1.0, "a controller's stick");
        assert_eq!(passed(1.0, 100, 250), 1.0, "leaning back");
        assert_eq!(passed(0.0, 100, 250), 0.0, "neutral");
    }
}
