// SPDX-License-Identifier: GPL-3.0-or-later
//! Ordered spin-queue backoff for retail `1.0.2.1` (`W37-B04`,
//! `02-larpcity 4c57e10b3` `#1696`, adapted from Clancy & Hustler AMD).
//!
//! Replaces the tight 10-byte `lock cmpxchg [rsi+14h], dx; jne -10` spin loop
//! at `spec::WAIT_AT` with a `.pdata`-safe `larp_loader::call_stub` trampoline
//! performing `64` CPU pauses -> `16` yields -> `2 ms` `WaitOnAddress` backoff,
//! while waking sleepers via `WakeByAddressAll` on every turn advance.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use larp_loader::larp_titledb::BuildId;
use larp_loader::larp_titledb::rvadb::apps::queue_turn as spec;
use larp_loader::larp_titledb::rvadb::resolve_rva;
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};

#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const c_void,
        compare_address: *const c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const c_void);
}

const PAUSES: u32 = 64;
const YIELDS: u32 = 16;
const SLEEP_MS: u32 = 2;

static SLEEPERS: AtomicU32 = AtomicU32::new(0);
static SLEPT: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);

struct LastErrorGuard(u32);

impl Drop for LastErrorGuard {
    fn drop(&mut self) {
        // SAFETY: restores the calling thread's saved Win32 last-error value.
        unsafe { SetLastError(self.0) };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rest {
    Pause,
    Yield,
    Sleep,
}

fn rest_after(tries: u32) -> Rest {
    if tries < PAUSES {
        Rest::Pause
    } else if tries < PAUSES + YIELDS {
        Rest::Yield
    } else {
        Rest::Sleep
    }
}

fn step(counter: &AtomicU16, own: u16, next: u16) -> Result<(), u16> {
    counter
        .compare_exchange(own, next, Ordering::SeqCst, Ordering::SeqCst)
        .map(|_| ())
}

fn sleep(counter: &AtomicU16, own: u16, most_ms: u32, after_look: impl FnOnce()) {
    SLEEPERS.fetch_add(1, Ordering::SeqCst);
    let seen = counter.load(Ordering::SeqCst);
    after_look();
    if seen != own {
        // SAFETY: both pointers refer to live 2-byte values for the duration of WaitOnAddress.
        unsafe {
            let _ = WaitOnAddress(
                counter.as_ptr().cast(),
                (&raw const seen).cast(),
                std::mem::size_of::<u16>(),
                most_ms,
            );
        }
    }
    SLEEPERS.fetch_sub(1, Ordering::SeqCst);
}

fn wake(counter: &AtomicU16) {
    if SLEEPERS.load(Ordering::SeqCst) != 0 {
        // SAFETY: WakeByAddressAll only uses the pointer as a wait key.
        unsafe { WakeByAddressAll(counter.as_ptr().cast()) };
    }
}

unsafe extern "system" fn take_turn(counter: *const AtomicU16, own: u32, next: u32) {
    // SAFETY: valid live queue ticket counter passed from the verified put site.
    let counter = unsafe { &*counter };
    let (own, next) = (own as u16, next as u16);
    if step(counter, own, next).is_err() {
        wait_and_step(counter, own, next);
    }
    wake(counter);
}

#[cold]
fn wait_and_step(counter: &AtomicU16, own: u16, next: u16) {
    // SAFETY: plain read of calling thread's Win32 last-error code.
    let _last_error = LastErrorGuard(unsafe { GetLastError() });
    let mut tries = 0u32;
    let mut asleep: Option<Instant> = None;
    loop {
        match rest_after(tries) {
            Rest::Pause => std::hint::spin_loop(),
            Rest::Yield => std::thread::yield_now(),
            Rest::Sleep => {
                asleep.get_or_insert_with(Instant::now);
                sleep(counter, own, SLEEP_MS, || {});
            }
        }
        tries = tries.saturating_add(1);
        if counter.load(Ordering::Relaxed) == own && step(counter, own, next).is_ok() {
            break;
        }
    }
    if let Some(since) = asleep {
        let us = u64::try_from(since.elapsed().as_micros()).unwrap_or(u64::MAX);
        let longest = LONGEST_US.fetch_max(us, Ordering::Relaxed).max(us);
        let n = SLEPT.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                slept_count = n,
                longest_ms = format_args!("{:.2}", longest as f64 / 1000.0),
                "queue_turn: backed off waiting for ordered title queue ticket (W37-B04)"
            );
        }
    }
}

/// Trampoline called via `.pdata`-safe `larp_loader::call_stub` in place of `spec::WAIT`.
/// On entry `rsp % 16 == 8` (after the call_stub `call rel32`); `sub rsp, 28h` restores
/// 16-byte alignment and reserves Win64 shadow space before invoking `take_turn`.
fn stub() -> Vec<u8> {
    let mut code = vec![
        0x44, 0x0f, 0xb7, 0xc2, // movzx r8d, dx
        0x0f, 0xb7, 0xd7, // movzx edx, di
        0x48, 0x8d, 0x4e, 0x14, // lea rcx, [rsi+14h]
        0x48, 0x83, 0xec, 0x28, // sub rsp, 28h
        0x48, 0xb8, // mov rax, take_turn
    ];
    code.extend((take_turn as *const () as u64).to_le_bytes());
    code.extend([
        0xff, 0xd0, // call rax
        0x48, 0x83, 0xc4, 0x28, // add rsp, 28h
        0x89, 0xf8, // mov eax, edi
        0xc3, // ret
    ]);
    code
}

/// Verifies surrounding retail `1.0.2.1` bytes and installs the `.pdata`-safe
/// queue-turn backoff stub.
///
/// # Safety
/// `base` is the mapped, copy-on-write title image with no title threads running yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !BuildId::RETAIL_1_0_2_1.matches_hex(blake3_hex) || base == 0 {
        return;
    }
    // SAFETY: verified retail image base with no title threads running.
    match unsafe { place(base) } {
        Ok(()) => tracing::info!(
            "hook: installed ordered spin-queue backoff (64 pauses -> 16 yields -> 2 ms WaitOnAddress, W37-B04)"
        ),
        Err(why) => tracing::warn!(reason = %why, "queue_turn: left title queue spin untouched"),
    }
}

unsafe fn place(base: usize) -> Result<(), String> {
    let checks: [(usize, &[u8]); 3] = [
        (spec::PUT_AT, &spec::PUT),
        (spec::FULL_AT, &spec::FULL),
        (spec::END_AT, &spec::END),
    ];
    for (rva, expected) in checks {
        let addr = resolve_rva(base, rva);
        // SAFETY: mapped verified retail image bytes.
        let actual = unsafe { std::slice::from_raw_parts(addr as *const u8, expected.len()) };
        if actual != expected {
            return Err(format!("unexpected code bytes at rva {rva:#x}"));
        }
    }
    let wait_addr = resolve_rva(base, spec::WAIT_AT);
    // SAFETY: verified 10-byte spin loop replaced with balanced call_stub trampoline.
    unsafe { larp_loader::call_stub(wait_addr, &spec::WAIT, &stub()) }
        .map_err(|e| format!("call_stub failed at rva {:#x}: {e}", spec::WAIT_AT))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };

    #[repr(C, align(16))]
    struct Queue {
        places: usize,
        pad: u64,
        read: AtomicU16,
        taken: AtomicU16,
        open: AtomicU16,
        len: u16,
    }

    fn synthetic_image() -> usize {
        let filled = spec::PUT_AT + spec::PUT.len();
        let mut jump_over = vec![0xe9];
        jump_over.extend(((spec::FULL_AT - filled - 5) as i32).to_le_bytes());
        // SAFETY: dedicated test allocation never freed.
        unsafe {
            let base = VirtualAlloc(
                std::ptr::null(),
                spec::PUT_AT + 0x1000,
                MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            );
            assert!(!base.is_null());
            assert!(
                !VirtualAlloc(
                    base.byte_add(spec::PUT_AT & !0xfff),
                    0x1000,
                    MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                )
                .is_null()
            );
            for (rva, code) in [
                (spec::PUT_AT, spec::PUT.as_slice()),
                (filled, jump_over.as_slice()),
                (spec::FULL_AT, spec::FULL.as_slice()),
                (spec::WAIT_AT, spec::WAIT.as_slice()),
                (spec::END_AT, spec::END.as_slice()),
            ] {
                std::ptr::copy_nonoverlapping(code.as_ptr(), base.byte_add(rva).cast(), code.len());
            }
            base as usize
        }
    }

    #[test]
    fn queue_turn_backoff_stages_follow_64_pauses_16_yields_then_sleep() {
        assert_eq!(rest_after(0), Rest::Pause);
        assert_eq!(rest_after(63), Rest::Pause);
        assert_eq!(rest_after(64), Rest::Yield);
        assert_eq!(rest_after(79), Rest::Yield);
        assert_eq!(rest_after(80), Rest::Sleep);
        assert_eq!(rest_after(u32::MAX), Rest::Sleep);
    }

    #[test]
    fn queue_turn_sleeper_wakes_on_advance_and_preserves_last_error() {
        let counter = AtomicU16::new(0);
        let began = Instant::now();
        std::thread::scope(|s| {
            let sleeper = s.spawn(|| {
                while counter.load(Ordering::SeqCst) != 1 {
                    sleep(&counter, 1, 20_000, || {});
                }
            });
            std::thread::sleep(Duration::from_millis(30));
            assert!(!sleeper.is_finished());
            // SAFETY: live test counter.
            unsafe { take_turn(&counter, 0, 1) };
        });
        assert!(began.elapsed() < Duration::from_secs(5));

        let err_counter = AtomicU16::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                // SAFETY: live test counter.
                unsafe { take_turn(&err_counter, 0, 1) };
            });
            // SAFETY: calling thread last error and live test counter.
            unsafe {
                SetLastError(1234);
                take_turn(&err_counter, 1, 2);
                assert_eq!(GetLastError(), 1234);
            }
        });
        assert_eq!(err_counter.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn queue_turn_patched_put_preserves_ticket_ordering_under_contention() {
        const LEN: usize = 1000;
        let base = synthetic_image();
        // SAFETY: dedicated synthetic test buffer.
        unsafe { place(base) }.expect("place queue_turn stub");
        let put: extern "system" fn(*const Queue, *const u64) =
            unsafe { std::mem::transmute(resolve_rva(base, spec::PUT_AT)) };
        let q = Queue {
            places: 0,
            pad: 0,
            read: AtomicU16::new(LEN as u16 - 1),
            taken: AtomicU16::new(0),
            open: AtomicU16::new(0),
            len: LEN as u16,
        };
        let q_addr = &raw const q as usize;
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(move || {
                    let entry = [0u64; 4];
                    for _ in 0..100 {
                        put(q_addr as *const Queue, entry.as_ptr());
                    }
                });
            }
        });
        assert_eq!((q.taken.load(Ordering::SeqCst), q.open.load(Ordering::SeqCst)), (800, 800));
    }
}
