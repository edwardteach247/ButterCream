//! HID devices coming and going, for PlayStation pad and DualSense haptics
//! scans: one shared cached enumeration of HID device paths (never two at
//! once), Windows PnP notifications (`CM_Register_Notification`), and a 30 s
//! idle backoff so disconnected pads never cause periodic SetupDi/WASAPI
//! frame hitches.
//! Ported from `05-larp-dilih` (GPL-3.0-or-later).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// After a scan's start or a device change: its own pace this long.
pub(super) const BUSY: Duration = Duration::from_secs(30);
/// Then, with nothing changing: this.
pub(super) const IDLE: Duration = Duration::from_secs(30);

/// How long a scan waits before it looks again, `base` its own pace and
/// `quiet` the time since it started or a device last came or went (a
/// notification ends the wait sooner).
pub(super) fn pace(base: Duration, quiet: Duration) -> Duration {
    if quiet < BUSY {
        base
    } else {
        IDLE.max(base)
    }
}

/// HID devices that came or went (a notification each).
static CHANGES: AtomicU64 = AtomicU64::new(0);
static WAKE_LOCK: Mutex<()> = Mutex::new(());
static WAKE: Condvar = Condvar::new();
/// Windows tells us of HID devices coming and going.
static NOTIFIED: AtomicBool = AtomicBool::new(false);

/// The device changes seen so far: a scan notes this before it looks, then
/// [`wait`]s on it. The first call asks Windows for the notifications.
pub(super) fn changes() -> u64 {
    #[cfg(windows)]
    register();
    CHANGES.load(Ordering::Acquire)
}

#[cfg(test)]
fn notified() -> bool {
    NOTIFIED.load(Ordering::Acquire)
}

/// A HID device came or went: the scans wake, and the next [`paths`] lists them again.
fn note_change() {
    let _guard = WAKE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    CHANGES.fetch_add(1, Ordering::AcqRel);
    WAKE.notify_all();
}

/// Waits until a device came or went after `seen` (from [`changes`]) or `most`
/// passed; returns whether a change occurred.
pub(super) fn wait(seen: u64, most: Duration) -> bool {
    let deadline = Instant::now() + most;
    let mut guard = WAKE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if CHANGES.load(Ordering::Acquire) != seen {
            return true;
        }
        let now = Instant::now();
        if now >= deadline {
            return false;
        }
        guard = WAKE
            .wait_timeout(guard, deadline - now)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
}

/// The last enumeration: when, at which change count, and what it found.
struct Listed {
    at: Instant,
    changes: u64,
    paths: Arc<Vec<Vec<u16>>>,
}

static LISTED: Mutex<Option<Listed>> = Mutex::new(None);

/// Whether a list made at `at` with `then` changes seen is too old at `now`
/// with `changes` seen.
fn stale(listed: Option<(Instant, u64)>, now: Instant, changes: u64, fresh: Duration) -> bool {
    listed.is_none_or(|(at, then)| then != changes || now.duration_since(at) >= fresh)
}

/// The HID device paths: the last list while no device came or went since and
/// it is younger than `fresh`, else a new one. One enumeration at a time: a
/// scan asking meanwhile waits for it and shares it.
#[cfg(windows)]
pub(super) fn paths(fresh: Duration) -> Arc<Vec<Vec<u16>>> {
    let changes = changes();
    let mut listed = LISTED.lock().unwrap_or_else(PoisonError::into_inner);
    let now = Instant::now();
    if let Some(l) = listed.as_ref()
        && !stale(Some((l.at, l.changes)), now, changes, fresh)
    {
        return Arc::clone(&l.paths);
    }
    let paths = Arc::new(super::playstation::hid_paths());
    *listed = Some(Listed {
        at: now,
        changes,
        paths: Arc::clone(&paths),
    });
    paths
}

/// Asks Windows, once, to say when a HID device interface arrives or goes.
#[cfg(windows)]
fn register() {
    use std::sync::Once;
    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        CM_NOTIFY_ACTION, CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL,
        CM_NOTIFY_ACTION_DEVICEINTERFACEREMOVAL, CM_NOTIFY_EVENT_DATA, CM_NOTIFY_FILTER,
        CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE, CM_Register_Notification, CR_SUCCESS,
        HCMNOTIFICATION,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::HidD_GetHidGuid;

    unsafe extern "system" fn on_change(
        _: HCMNOTIFICATION,
        _: *const core::ffi::c_void,
        action: CM_NOTIFY_ACTION,
        _: *const CM_NOTIFY_EVENT_DATA,
        _: u32,
    ) -> u32 {
        if action == CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL
            || action == CM_NOTIFY_ACTION_DEVICEINTERFACEREMOVAL
        {
            note_change();
        }
        0
    }

    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let mut filter = CM_NOTIFY_FILTER {
            cbSize: size_of::<CM_NOTIFY_FILTER>() as u32,
            FilterType: CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE,
            ..Default::default()
        };
        let mut handle: HCMNOTIFICATION = std::ptr::null_mut();
        // SAFETY: a filter of ours for the HID interface class; the callback is a plain function
        // that lives as long as the process, and the registration is kept for as long.
        let result = unsafe {
            HidD_GetHidGuid(&mut filter.u.DeviceInterface.ClassGuid);
            CM_Register_Notification(&filter, std::ptr::null(), Some(on_change), &mut handle)
        };
        if result == CR_SUCCESS {
            NOTIFIED.store(true, Ordering::Release);
            tracing::info!(
                "HID devices: Windows says when one comes or goes; the pad scans wait for that"
            );
        } else {
            tracing::warn!(
                result,
                "HID devices: no device notifications; the pad scans look every few seconds, then every 30 s"
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pace_slows_once_nothing_changes() {
        let base = Duration::from_secs(2);
        assert_eq!(pace(base, Duration::ZERO), base);
        assert_eq!(pace(base, BUSY - Duration::from_millis(1)), base);
        assert_eq!(pace(base, BUSY), IDLE);
        assert_eq!(pace(Duration::from_secs(3), Duration::from_secs(600)), IDLE);
    }

    #[test]
    fn a_list_is_made_again_after_a_change_or_when_old() {
        let t = Instant::now();
        let fresh = Duration::from_secs(1);
        assert!(stale(None, t, 0, fresh), "no list yet");
        assert!(!stale(Some((t, 4)), t + Duration::from_millis(500), 4, fresh));
        assert!(
            stale(Some((t, 4)), t + Duration::from_millis(500), 5, fresh),
            "a device came or went"
        );
        assert!(stale(Some((t, 4)), t + fresh, 4, fresh), "too old");
    }

    #[test]
    fn a_change_wakes_a_waiting_scan() {
        let seen = CHANGES.load(Ordering::Acquire);
        assert!(!wait(seen, Duration::from_millis(1)), "nothing changed");
        let waker = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            note_change();
        });
        let began = Instant::now();
        assert!(wait(seen, Duration::from_secs(10)));
        assert!(began.elapsed() < Duration::from_secs(5), "woken, not timed out");
        waker.join().unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn windows_says_when_hid_devices_come_and_go() {
        let _ = changes();
        assert!(notified());
        let a = paths(Duration::from_secs(60));
        let b = paths(Duration::from_secs(60));
        assert!(Arc::ptr_eq(&a, &b) || CHANGES.load(Ordering::Acquire) > 0);
    }
}
