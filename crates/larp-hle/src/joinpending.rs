// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! Zero-cost inline no-op stubs retained for `joinwake.rs` after sunsetting
//! the unpromoted Bucket-4 `Job_PoolSignalPending` hook (`NS3-4.4`, zero
//! Stage 1 proof).

pub(crate) const KINDS: usize = 0;

/// Always `false` after Bucket-4 sunset.
#[inline(always)]
pub(crate) const fn requested() -> bool {
    false
}

/// Always `false` after Bucket-4 sunset.
#[inline(always)]
pub(crate) const fn active() -> bool {
    false
}

/// No-op after Bucket-4 sunset.
#[inline(always)]
pub(crate) const fn join_open() {}

/// No-op after Bucket-4 sunset.
#[inline(always)]
pub(crate) const fn join_closed() {}

/// Always `false` after Bucket-4 sunset (unreachable when [`requested`] is `false`).
///
/// # Safety
/// No-op stub; retains caller contract.
#[inline(always)]
pub(crate) unsafe fn setup(_base: usize) -> bool {
    let _ = (crate::joinwake::pools_ok, crate::joinwake::active);
    false
}

/// Always `None` after Bucket-4 sunset.
#[inline(always)]
pub(crate) const fn counts() -> Option<[u64; KINDS]> {
    None
}

/// No-op after Bucket-4 sunset.
#[inline(always)]
pub(crate) fn line(_now: &[u64; KINDS], _before: &[u64; KINDS], _joins: u64, _when: &str) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retired_join_pending_is_always_off() {
        assert!(!requested());
        assert!(!active());
        assert!(counts().is_none());
        let _: fn(usize) = crate::joinwake::set_for_test;
    }
}
