//! `LARP_FEED_ON_STALL` (default ON; `=0`/`off` disables, `=report` logs only):
//! feeds the title's 30 s watchdog once per second when no frame has begun for
//! [`AFTER_S`] (10 s) AND a wait of our graphics layer is currently open
//! (`larp_gpu::our_wait_open()`), up to [`FEED_MOST_S`] (300 s) per stall.
//! Never feeds if the title itself is deadlocked with no layer wait open.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub const AFTER_S: u64 = 10;
pub const FEED_MOST_S: u64 = 300;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Report,
    Act,
}

pub(crate) fn parse(v: Option<&str>) -> Option<Mode> {
    match v.map(str::trim).unwrap_or("1") {
        "0" | "off" | "false" => None,
        "report" => Some(Mode::Report),
        _ => Some(Mode::Act),
    }
}

static PROBE: OnceLock<fn() -> bool> = OnceLock::new();
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);
static STARTED: AtomicU64 = AtomicU64::new(0);

pub fn layer_waits() -> bool {
    larp_gpu::our_wait_open() || crate::modules::dstorage::disk_io_wait_open()
}

/// Returns `true` for a D3D12 fence value indicating device removal (`u64::MAX`).
#[inline]
pub const fn is_device_removed_fence(fence: u64) -> bool {
    fence == u64::MAX
}

/// Returns `true` when the stall watchdog should stop feeding immediately so a
/// dead/removed GPU is never masked for [`FEED_MOST_S`] seconds (`V6-A8`).
#[inline]
pub const fn should_fast_fail(device_removed: bool, fence: u64) -> bool {
    device_removed || is_device_removed_fence(fence)
}

fn device_lost_now() -> bool {
    should_fast_fail(larp_gpu::ffx::device_removed(), 0)
}

pub fn our_waits_from(f: fn() -> bool) {
    let _ = PROBE.set(f);
}

/// Cross-crate bridge (`W11C-10c`) returning `(on_alloc, on_free, active_mode)`
/// for `apps/larp/src/ramhooks.rs` Heap 0/2 alloc/free detours.
pub fn recomp_mem_bridge() -> (
    extern "system" fn(u64, u64, u8, u8),
    extern "system" fn(u64),
    u8,
) {
    (
        larp_gpu::list::recomp_mem_on_alloc,
        larp_gpu::list::recomp_mem_on_free,
        larp_gpu::list::recomp_mem_mode(),
    )
}

pub fn start(heartbeat: usize) {
    let Some(mode) = parse(std::env::var("LARP_FEED_ON_STALL").ok().as_deref()) else {
        return;
    };
    if heartbeat == 0 || STARTED.swap(1, Relaxed) != 0 {
        return;
    }
    HEARTBEAT.store(heartbeat, Relaxed);
    tracing::info!(
        mode = if mode == Mode::Act { "1" } else { "report" },
        after_s = AFTER_S,
        max_feed_s = FEED_MOST_S,
        "stall feed: watchdog protection active during layer waits (LARP_FEED_ON_STALL=0 disables)"
    );
    let _ = std::thread::Builder::new().name("larp-stall-feed".into()).spawn(move || watch(mode));
}

fn watch(mode: Mode) {
    let mut frame = larp_gpu::frame::current();
    let mut since = Instant::now();
    let mut fed_this = 0u64;
    let mut said = false;
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let now = larp_gpu::frame::current();
        if now != frame {
            if said {
                tracing::info!(
                    "stall feed: frames resumed after {} s (frame {frame}); fed {fed_this} s",
                    since.elapsed().as_secs()
                );
            }
            frame = now;
            since = Instant::now();
            fed_this = 0;
            said = false;
            continue;
        }
        let s = since.elapsed().as_secs();
        if s < AFTER_S {
            continue;
        }
        if device_lost_now() {
            tracing::error!(
                frame,
                stalled_s = s,
                fed_s = fed_this,
                "stall feed: host GPU device removed (fence == u64::MAX / GetDeviceRemovedReason); fast-failing watchdog feed immediately"
            );
            return;
        }
        let ours = PROBE.get().is_some_and(|f| f());
        if mode == Mode::Act && ours {
            if fed_this < FEED_MOST_S {
                let at = HEARTBEAT.load(Relaxed);
                // SAFETY: aligned 8-byte title watchdog heartbeat address.
                unsafe { (*(at as *const AtomicU64)).fetch_add(1, Relaxed) };
                fed_this += 1;
                if !said {
                    tracing::warn!("stall feed: no frame for {s} s (frame {frame}) during layer wait; feeding watchdog");
                }
            } else if fed_this == FEED_MOST_S {
                fed_this += 1;
                tracing::warn!("stall feed: reached {FEED_MOST_S} s cap; stopping watchdog feeds");
            }
        } else if !said {
            tracing::info!(
                "stall feed: no frame for {s} s (frame {frame}); layer wait open: {ours} (not feeding)"
            );
        }
        said = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse(None), Some(Mode::Act));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("report")), Some(Mode::Report));
        assert_eq!(parse(Some("1")), Some(Mode::Act));
    }

    #[test]
    fn fast_fails_on_removed_device_or_max_fence() {
        assert!(!should_fast_fail(false, 0));
        assert!(!should_fast_fail(false, 42));
        assert!(is_device_removed_fence(u64::MAX));
        assert!(should_fast_fail(false, u64::MAX));
        assert!(should_fast_fail(true, 10));
    }

    #[test]
    fn bnt099_layer_waits_tracks_active_dstorage_disk_io() {
        let during = crate::modules::dstorage::with_test_disk_read(|| {
            assert!(crate::modules::dstorage::disk_io_wait_open());
            layer_waits()
        });
        assert!(during, "stallfeed::layer_waits() must be true during blocking dstorage disk I/O");
    }
}
