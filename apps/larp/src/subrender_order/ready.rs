// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! Recording-thread phase priority boost (`LARP_RECORD_BOOST`) and zero-cost
//! inline stubs retained for `subrender_order.rs` after sunsetting the
//! unpromoted `LARP_RECORD_READY` and `LARP_RECORD_WAITS_APART` hooks (`NS3-4.4`).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::read;

/// Always `false` after `LARP_RECORD_READY` sunset (`LF_RING` owns ready-aware pops).
#[inline(always)]
pub(crate) const fn owns_take_call() -> bool {
    false
}

/// Always `false` after `LARP_RECORD_READY` sunset.
#[inline(always)]
pub(super) const fn checking() -> bool {
    false
}

/// No-op after `LARP_RECORD_READY` sunset.
#[inline(always)]
pub(super) fn row() {}

/// No-op after `LARP_RECORD_READY` sunset.
#[inline(always)]
pub(super) fn made() {}

/// No-op after `LARP_RECORD_READY` sunset.
#[inline(always)]
pub(super) fn awaited(_number: usize) {}

/// No-op after `LARP_RECORD_READY` sunset.
///
/// # Safety
/// No-op stub; retains caller contract.
#[inline(always)]
pub(super) unsafe fn begins(_task: u64, _number: usize) {}

/// No-op after `LARP_RECORD_READY` sunset.
#[inline(always)]
pub(super) fn ended(_number: usize) {}

/// No-op after `LARP_RECORD_READY` sunset.
#[inline(always)]
pub(super) fn at_exit() {}

/// Always `true` after `LARP_RECORD_WAITS_APART` sunset.
///
/// # Safety
/// No-op stub; retains caller contract.
#[inline(always)]
pub(super) unsafe fn phase90_ready(_base: usize, _task: u64) -> bool {
    true
}

/// Always `0` after `LARP_RECORD_WAITS_APART` sunset.
#[inline(always)]
pub(super) const fn waited() -> u32 {
    0
}

// ------------------------------------------------------------- the boost

/// `LARP_RECORD_BOOST=78` (off by default): the thread that runs a task of a
/// phase given by number has the highest priority of its class meanwhile.
static BOOST: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
static BOOSTING: AtomicBool = AtomicBool::new(false);

fn phases(text: &str) -> Option<Vec<u32>> {
    match text.trim() {
        "" | "0" | "off" => Some(Vec::new()),
        text => text.split(',').map(|p| p.trim().parse().ok()).collect(),
    }
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut core::ffi::c_void;
    fn GetThreadPriority(thread: *mut core::ffi::c_void) -> i32;
    fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
}
const TIME_CRITICAL: i32 = 15;
const ERROR: i32 = i32::MAX;

/// Raises this thread's priority if it is about to run a task of a phase
/// asked for; returns the previous priority for [`lower`].
///
/// # Safety
/// `task` is a task of the title's whose list lives.
pub(super) unsafe fn raise(task: u64) -> Option<i32> {
    if !BOOSTING.load(Relaxed) {
        return None;
    }
    // SAFETY: the caller's promise; a list's phase is at +1Ch.
    let phase = unsafe { read::<u32>(read::<u64>(task as usize) as usize + 0x1c) };
    if !BOOST.get().is_some_and(|b| b.contains(&phase)) {
        return None;
    }
    // SAFETY: this thread's pseudo handle.
    unsafe {
        let was = GetThreadPriority(GetCurrentThread());
        (was != ERROR && SetThreadPriority(GetCurrentThread(), TIME_CRITICAL) != 0).then_some(was)
    }
}

pub(super) fn lower(was: Option<i32>) {
    if let Some(was) = was {
        // SAFETY: as above.
        unsafe { SetThreadPriority(GetCurrentThread(), was) };
    }
}

/// Installs `LARP_RECORD_BOOST` on top of the order's hooks.
///
/// # Safety
/// `base` is the title's mapped image as `super::check` found it, and no title code runs yet.
pub(super) unsafe fn install(_base: usize, _lf_active: bool) {
    let asked = std::env::var("LARP_RECORD_BOOST").unwrap_or_default();
    match phases(&asked) {
        Some(phases) if phases.is_empty() => {}
        Some(phases) => {
            tracing::info!(
                ?phases,
                "LARP_RECORD_BOOST: these phases are recorded at the highest priority of the process's class"
            );
            let _ = BOOST.set(phases);
            BOOSTING.store(true, Relaxed);
        }
        None => tracing::warn!("LARP_RECORD_BOOST={asked}: no phase numbers with commas between; off"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boost_phase_parser_handles_off_and_comma_lists() {
        assert_eq!(phases(""), Some(vec![]));
        assert_eq!(phases("0"), Some(vec![]));
        assert_eq!(phases("off"), Some(vec![]));
        assert_eq!(phases("78, 1"), Some(vec![78, 1]));
        assert_eq!(phases("rt"), None);
    }
}
