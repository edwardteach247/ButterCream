//! Shared plumbing for every larp crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod commit;
pub mod config;
pub mod flight;
pub mod i18n;
pub mod logging;
pub mod out;
pub mod pad;
pub mod pgo;
pub mod phase;
pub mod policy;
pub mod sense;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};

/// Native ultrawide output selected and verified by the runner before GPU startup.
pub static NATIVE_OUTPUT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();

/// Relaxed count of frame-critical translator/encoder threads currently waiting
/// on work (`W15C-7`, adapted from `L10-univied` `f69eb33`, GPL-3.0-or-later).
/// Tier-2 background workers (`dstorage`, inflate, detile) consult this to back
/// off briefly instead of starving frame-critical recording threads.
static TRANSLATORS_AWAITED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Current count of frame-critical translator/encoder threads awaiting work.
#[inline]
pub fn translators_awaited() -> u32 {
    TRANSLATORS_AWAITED.load(std::sync::atomic::Ordering::Relaxed)
}

/// RAII guard marking the current thread as a waiting frame-critical translator.
pub struct TranslatorWaitGuard;

impl TranslatorWaitGuard {
    #[inline]
    pub fn enter() -> Self {
        TRANSLATORS_AWAITED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

impl Drop for TranslatorWaitGuard {
    #[inline]
    fn drop(&mut self) {
        TRANSLATORS_AWAITED.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Bounded backoff (`<= 250 us`) for Tier-2 background work while any
/// frame-critical translator/encoder is waiting (`W15C-7`).
#[inline]
pub fn backoff_if_translators_awaited() -> bool {
    if translators_awaited() == 0 {
        return false;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_micros(250);
    while translators_awaited() != 0 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translator_wait_guard_tracks_and_restores_count() {
        let base = translators_awaited();
        {
            let _g1 = TranslatorWaitGuard::enter();
            assert_eq!(translators_awaited(), base + 1);
            {
                let _g2 = TranslatorWaitGuard::enter();
                assert_eq!(translators_awaited(), base + 2);
            }
            assert_eq!(translators_awaited(), base + 1);
        }
        assert_eq!(translators_awaited(), base);
        assert!(!backoff_if_translators_awaited());
    }
}
