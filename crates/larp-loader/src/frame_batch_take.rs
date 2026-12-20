//! Guards the title's take of a frame batch context from breaking on an empty
//! pool (`02-larpcity #146`, `bfed0eb95`, issue #2989).
//!
//! Each parallel batch of the title's job graph takes a context from a fixed
//! pool in `+0x8F65B0`, popping the lock-free free list at `pool+0x20`. When
//! the list reads the empty index `0x1FFFE`, the title jumps to an `int3` at
//! `+0x8F67E7` (`0x80000003`). Under hitches the held contexts return within a
//! few milliseconds, so waiting up to [`WAIT_MOST`] and resuming at the head
//! test (`+0x8F6607`) lets the title's own `lock cmpxchg` race safely for the
//! returning context without crashing.
//!
//! Adapted from `gamingwithhomie/larp` `bfed0eb95` (GPL-3.0-or-later).

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::Mutex;
#[cfg(not(test))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, GetLastError, NTSTATUS, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS, PVECTORED_EXCEPTION_HANDLER,
};

/// Longest wait for a frame batch context to return before letting the
/// breakpoint propagate as before.
pub const WAIT_MOST: Duration = Duration::from_secs(5);

/// Addresses and constants for the empty-pool break in the mapped title image.
#[derive(Debug, Clone, Copy)]
pub struct EmptyTake {
    /// Address in the mapped image of the pointer to the pool object.
    pub pool: usize,
    /// Offset within the pool object of its lock-free free-list head (`u64`).
    pub free_head: usize,
    /// Mask selecting the free-context index bits in the head word.
    pub free_index: u64,
    /// Sentinel value inside `free_index` indicating no context is free.
    pub free_none: u64,
    /// Address of the `int3` reached when the pool reads empty.
    pub breaks: usize,
    /// Address of the head test where execution resumes once a context returns.
    pub retest: usize,
    /// Value held in `rsi` on the empty-pool path (distinguishes it from the
    /// take's other jump to the same `int3` where `rsi == 0`).
    pub empty_rsi: u64,
}

impl EmptyTake {
    fn is_empty_take(&self, at: usize, rax: u64, rsi: u64) -> bool {
        (at == self.breaks || at == self.breaks + 1)
            && rax & self.free_index == self.free_none
            && rsi == self.empty_rsi
    }

    /// Checks whether the pool's lock-free free list currently holds a context.
    ///
    /// # Safety
    /// `pool` is an 8-byte-aligned readable pointer slot holding the pool
    /// pointer or null, and any non-null pool stays committed and readable at
    /// `free_head` (an 8-byte-aligned `u64`).
    unsafe fn free(&self) -> bool {
        // SAFETY: as documented above; Acquire pairs with pool publication and
        // the title's `lock cmpxchg` on the free-list head.
        unsafe {
            let pool = (*(self.pool as *const AtomicUsize)).load(Ordering::Acquire);
            if pool == 0 {
                return false;
            }
            let Some(head) = pool.checked_add(self.free_head) else {
                return false;
            };
            (*(head as *const AtomicU64)).load(Ordering::Acquire) & self.free_index
                != self.free_none
        }
    }
}

fn wait_for_free(free: impl Fn() -> bool, most: Duration) -> (Duration, bool) {
    let start = Instant::now();
    loop {
        if free() {
            return (start.elapsed(), true);
        }
        let waited = start.elapsed();
        if waited >= most {
            return (waited, false);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

static TAKE: AtomicPtr<EmptyTake> = AtomicPtr::new(null_mut());
static CAUGHT: AtomicU64 = AtomicU64::new(0);
static TIMED_OUT: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
#[cfg(not(test))]
static REPORTER_STARTED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Default, PartialEq, Eq)]
struct Report {
    caught: u64,
    timed_out: u64,
    longest_us: u64,
}

fn take_report_from(
    caught: &AtomicU64,
    timed_out: &AtomicU64,
    longest_us: &AtomicU64,
) -> Option<Report> {
    let report = Report {
        caught: caught.swap(0, Ordering::AcqRel),
        timed_out: timed_out.swap(0, Ordering::Relaxed),
        longest_us: longest_us.load(Ordering::Relaxed),
    };
    (report.caught != 0 || report.timed_out != 0).then_some(report)
}

#[cfg(not(test))]
fn report_pending() {
    let Some(report) = take_report_from(&CAUGHT, &TIMED_OUT, &LONGEST_US) else {
        return;
    };
    if report.caught != 0 {
        tracing::info!(
            "frame batch pool: {} empty takes recovered since the last report, longest recovered wait since start {} ms",
            report.caught,
            report.longest_us / 1000
        );
    }
    if report.timed_out != 0 {
        tracing::error!(
            "frame batch pool: {} empty takes timed out after {} ms; propagating breakpoint",
            report.timed_out,
            WAIT_MOST.as_millis()
        );
    }
}

#[cfg(not(test))]
fn start_reporter() {
    if REPORTER_STARTED
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    if let Err(error) = std::thread::Builder::new()
        .name("frame-batch-pool-report".to_owned())
        .spawn(|| loop {
            report_pending();
            std::thread::sleep(Duration::from_millis(100));
        })
    {
        REPORTER_STARTED.store(false, Ordering::Relaxed);
        tracing::warn!(
            "frame batch pool: reporting thread not started: {error}; recovery continues without periodic summaries"
        );
    }
}

#[cfg(test)]
fn start_reporter() {}

struct LastErrorOnExit(u32);

impl Drop for LastErrorOnExit {
    fn drop(&mut self) {
        // SAFETY: restores the calling thread's own LastError before exit.
        unsafe { SetLastError(self.0) };
    }
}

unsafe extern "system" fn on_break(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: forwarded directly from the OS exception dispatcher.
    unsafe { on_break_within(info, WAIT_MOST) }
}

unsafe fn on_break_within(info: *mut EXCEPTION_POINTERS, most: Duration) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: OS dispatcher supplies live ExceptionRecord and ContextRecord.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT as NTSTATUS {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let take = TAKE.load(Ordering::Acquire);
    if take.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: published `EmptyTake` is never freed once registered.
    let take = unsafe { &*take };
    // SAFETY: OS dispatcher supplies writable thread context.
    let context = unsafe { &mut *(*info).ContextRecord };
    if !take.is_empty_take(record.ExceptionAddress as usize, context.Rax, context.Rsi) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // Preserve `TEB->LastErrorValue` across the sleep. No logging inside VEH.
    let _last_error = unsafe { LastErrorOnExit(GetLastError()) };
    let (waited, came_back) = wait_for_free(|| unsafe { take.free() }, most);
    if !came_back {
        TIMED_OUT.fetch_add(1, Ordering::Relaxed);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let waited_us = waited.as_micros().min(u128::from(u64::MAX)) as u64;
    let _ = LONGEST_US.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |prev| {
        (waited_us > prev).then_some(waited_us)
    });
    CAUGHT.fetch_add(1, Ordering::Release);
    context.Rip = take.retest as u64;
    EXCEPTION_CONTINUE_EXECUTION
}

/// Outcome of [`install`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Install {
    Done,
    AlreadyInstalled,
    RegistrationFailed,
}

/// Installs the empty frame-batch pool vectored exception handler once.
///
/// # Safety
/// `take` must describe the mapped title image whose pool pointer and head
/// satisfy [`EmptyTake::free`], and resuming at `retest` from `breaks` must
/// only touch registers recomputed by the test (`rcx`, `rax`).
pub unsafe fn install(take: EmptyTake) -> Install {
    let result = install_with(take, |handler| {
        // SAFETY: first-chance handler ahead of crash reporting.
        unsafe { AddVectoredExceptionHandler(1, handler) }
    });
    if matches!(result, Install::Done | Install::AlreadyInstalled) {
        start_reporter();
    }
    result
}

static INSTALL_LOCK: Mutex<()> = Mutex::new(());

fn install_with(
    take: EmptyTake,
    register: impl FnOnce(PVECTORED_EXCEPTION_HANDLER) -> *mut c_void,
) -> Install {
    let _guard = INSTALL_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let fresh = Box::into_raw(Box::new(take));
    if TAKE
        .compare_exchange(null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        // SAFETY: never published.
        unsafe { drop(Box::from_raw(fresh)) };
        return Install::AlreadyInstalled;
    }
    if register(Some(on_break)).is_null() {
        TAKE.store(null_mut(), Ordering::Release);
        // SAFETY: registration failed, so no handler can observe `fresh`.
        unsafe { drop(Box::from_raw(fresh)) };
        return Install::RegistrationFailed;
    }
    Install::Done
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};

    static TEST_TAKE_LOCK: Mutex<()> = Mutex::new(());

    fn serial_take() -> std::sync::MutexGuard<'static, ()> {
        let guard = TEST_TAKE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        TAKE.store(null_mut(), Ordering::Release);
        guard
    }

    const AT: usize = 0x1_408F_67E7;
    const RETEST: usize = 0x1_408F_6607;
    const EMPTY_RSI: u64 = 0xFFFF_FFFF_0000_0000;

    fn sample_take(pool: usize) -> EmptyTake {
        EmptyTake {
            pool,
            free_head: 0x20,
            free_index: 0x1_FFFF,
            free_none: 0x1_FFFE,
            breaks: AT,
            retest: RETEST,
            empty_rsi: EMPTY_RSI,
        }
    }

    #[test]
    fn only_empty_pool_breakpoint_matches() {
        let t = sample_take(0);
        let rax = 0x513B_0000_0000 | 0x1_FFFE;
        assert!(t.is_empty_take(AT, rax, EMPTY_RSI));
        assert!(t.is_empty_take(AT + 1, rax, EMPTY_RSI));
        assert!(!t.is_empty_take(AT, 0x513B_0000_0002, EMPTY_RSI));
        assert!(!t.is_empty_take(AT, rax, 0));
        assert!(!t.is_empty_take(AT + 2, rax, EMPTY_RSI));
        assert!(!t.is_empty_take(0x1_4000_1000, rax, EMPTY_RSI));
    }

    #[test]
    fn install_retry_and_handler_resume_and_timeout() {
        let _guard = serial_take();
        let mut pool = [0u64; 8];
        pool[4] = 0x7_0000_0000 | 0x1_FFFE;
        let ptr = pool.as_mut_ptr() as usize;
        let t = sample_take(std::ptr::addr_of!(ptr) as usize);

        assert_eq!(install_with(t, |_| null_mut()), Install::RegistrationFailed);
        assert!(TAKE.load(Ordering::Acquire).is_null());
        assert_eq!(install_with(t, |_| 1usize as *mut c_void), Install::Done);
        assert_eq!(
            install_with(t, |_| panic!("must not re-register")),
            Install::AlreadyInstalled
        );

        let mut rec = EXCEPTION_RECORD::default();
        rec.ExceptionCode = EXCEPTION_BREAKPOINT as NTSTATUS;
        rec.ExceptionAddress = AT as *mut c_void;
        let mut ctx = CONTEXT::default();
        ctx.Rax = 0x1234_0000_0000 | 0x1_FFFE;
        ctx.Rsi = EMPTY_RSI;
        ctx.Rip = AT as u64;
        let mut ep = EXCEPTION_POINTERS {
            ExceptionRecord: &mut rec,
            ContextRecord: &mut ctx,
        };

        // Timeout when nothing returns within 10 ms.
        unsafe { SetLastError(0x1234) };
        let res = unsafe { on_break_within(&mut ep, Duration::from_millis(10)) };
        assert_eq!(res, EXCEPTION_CONTINUE_SEARCH);
        assert_eq!(unsafe { GetLastError() }, 0x1234);
        assert_eq!(ctx.Rip, AT as u64);

        // Wrong rsi continues search untouched.
        ctx.Rsi = 0;
        assert_eq!(
            unsafe { on_break_within(&mut ep, Duration::from_millis(10)) },
            EXCEPTION_CONTINUE_SEARCH
        );
        ctx.Rsi = EMPTY_RSI;

        // Free context resumes at retest and preserves LastError.
        unsafe { (&*pool.as_mut_ptr().add(4).cast::<AtomicU64>()).store(0x7_0000_0000 | 0x2, Ordering::Release) };
        unsafe { SetLastError(0x5678) };
        let res = unsafe { on_break_within(&mut ep, Duration::from_millis(50)) };
        assert_eq!(res, EXCEPTION_CONTINUE_EXECUTION);
        assert_eq!(unsafe { GetLastError() }, 0x5678);
        assert_eq!(ctx.Rip, RETEST as u64);

        // High-water mark stays non-zero after draining counts.
        let r = take_report_from(&CAUGHT, &TIMED_OUT, &LONGEST_US).expect("report expected");
        assert!(r.caught >= 1 && r.timed_out >= 1);
    }
}
