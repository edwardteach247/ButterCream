//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use std::sync::OnceLock;
use crate::{HleModule, hle_export, runtime};

fn hires_sleep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_HIRES_SLEEP")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

struct HiResTimer(windows_sys::Win32::Foundation::HANDLE);

impl Drop for HiResTimer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: thread-owned waitable timer handle.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
        }
    }
}

/// High-resolution 0.5 ms wait for `Sleep(1)` polling loops (Wave B.1 / Wall V2-6):
/// avoids 1.5–1.8 ms OS-tick overshoot on RAGE's hot `Sleep(1)` spin-waiters
/// (`+0x4b06`, `+0x3a1a214`, `+0x31ce8`) without busy-spinning.
fn sleep_half_ms() -> bool {
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    thread_local! {
        static TIMER: Option<HiResTimer> = {
            // SAFETY: anonymous high-resolution waitable timer owned by this thread.
            let h = unsafe {
                windows_sys::Win32::System::Threading::CreateWaitableTimerExW(
                    std::ptr::null(),
                    std::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if h.is_null() { None } else { Some(HiResTimer(h)) }
        };
    }
    TIMER.with(|t| {
        let Some(timer) = t.as_ref() else {
            return false;
        };
        // -5000 * 100ns = 500 us relative wait.
        let due: i64 = -5000;
        // SAFETY: live thread-local timer handle.
        unsafe {
            if windows_sys::Win32::System::Threading::SetWaitableTimerEx(
                timer.0,
                &due,
                0,
                None,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ) == 0
            {
                return false;
            }
            windows_sys::Win32::System::Threading::WaitForSingleObject(
                timer.0,
                windows_sys::Win32::System::Threading::INFINITE,
            );
        }
        true
    })
}

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if place == 0x1e9_51bb {
            super::audio::scheduling::mixer_pacer();
        }
        if ms == 1 && hires_sleep_enabled() && sleep_half_ms() {
            return;
        }
        unsafe { windows_sys::Win32::System::Threading::Sleep(ms) }
    });
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![hle_export!(Sleep)],
    }
}
