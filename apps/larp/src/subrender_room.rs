// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from 02-larpcity (commit 3a4f5ef43, #1636), GPL-3.0-or-later.
// Fault found by Edynu (vodka-rdna2-21x9); wait-before-test shown by OreoFR (Mandy).
// Rewritten with a .pdata-safe SEH global_asm! thunk (zero naked functions).

//! Waits for free room in the retail `1.0.2.1` 128-slot subrender recording-job
//! ring instead of silently dropping an entry and hitting the 30 s watchdog.
//!
//! When `subrender_order::install_lf_ring` replaces both push blocks with the
//! 256-slot lock-free ring (`lf_ring_active == true`), [`install`] leaves the
//! rewritten blocks untouched. Otherwise (e.g. `LARP_LF_RING=0` or
//! `LARP_RECORD_ORDER=0`), both `mov eax, [COUNT]` reads at
//! `subrender_room::PUSHES` (`+0x43c_3b46`, `+0x43c_3c7c`) call
//! `larp_subrender_room_thunk` (`.seh_proc` / `.seh_endproc`):
//! - If the ring count is below the next unreported mark (`96/112/120/128`), it
//!   returns `eax` immediately.
//! - Otherwise [`look`] logs each high-water mark once, and on a full ring
//!   releases the queue lock, yields/sleeps up to [`MOST`] (10 s), and
//!   re-acquires the lock so recording workers drain an entry.
//! - On timeout it returns with the queue lock held so the title's own path
//!   stays lock-balanced.
//! - If patching site 2 fails, site 1 is rolled back cleanly.
//!
//! Default-ON, single-path, zero new environment flags. All retail RVAs and
//! byte masks live in `larp_titledb::rvadb::w26::subrender_room`.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use larp_loader::larp_titledb::rvadb::w26::{RETAIL_1_0_2_1_BLAKE3, subrender_room as spec};

/// Maximum wait window per full-ring stall before yielding back to the title.
const MOST: Duration = Duration::from_secs(10);
/// High-water marks logged once each when first reached; last is a full ring.
const MARKS: [u32; 4] = [96, 112, 120, spec::RING_PLACES];

/// Resolved runtime addresses populated before patching title code.
static COUNT_AT: AtomicUsize = AtomicUsize::new(0);
static LOCK_AT: AtomicUsize = AtomicUsize::new(0);
static UNLOCK_AT: AtomicUsize = AtomicUsize::new(0);
/// Highest count that skips calling [`look`] (always `< RING_PLACES`).
static QUIET: AtomicU32 = AtomicU32::new(MARKS[0] - 1);
/// Highest entry in [`MARKS`] already logged.
static TOLD: AtomicU32 = AtomicU32::new(0);

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "C" {
    fn larp_subrender_room_thunk();
}

// .pdata-safe Win64 thunk called via `larp_loader::call_stub` in place of the
// 6-byte `mov eax, [COUNT]` instruction (queue lock held in `rbx`).
// On entry `RSP % 16 == 8`; `sub rsp, 0x28` aligns to 16 bytes with 32-byte
// shadow space for `call {look}` and declares exact unwind metadata.
#[cfg(all(windows, target_arch = "x86_64"))]
std::arch::global_asm!(
    "
    .globl larp_subrender_room_thunk
    .def larp_subrender_room_thunk; .scl 2; .type 32; .endef
    .seh_proc larp_subrender_room_thunk
larp_subrender_room_thunk:
    sub rsp, 0x28
    .seh_stackalloc 0x28
    .seh_endprologue
    mov rax, [rip + {count}]
    mov eax, [rax]
    cmp eax, [rip + {quiet}]
    ja 2f
    add rsp, 0x28
    ret
2:
    mov rcx, rbx
    call {look}
    add rsp, 0x28
    ret
    .seh_endproc
    ",
    count = sym COUNT_AT,
    quiet = sym QUIET,
    look = sym look,
);

/// Slow path entered with the ring's lock held when `count > QUIET`.
#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
extern "system" fn look(lock: usize) -> u32 {
    // SAFETY: title ring count word, read while the ring lock is held.
    let read_count = || unsafe { &*(COUNT_AT.load(Ordering::Relaxed) as *const AtomicU32) }.load(Ordering::Relaxed);
    let now = read_count();
    if first_time(now, &TOLD) {
        tracing::info!(
            waiting = now,
            places = spec::RING_PLACES,
            "subrender_room: recording jobs high-water mark reached ({now}/{})",
            spec::RING_PLACES
        );
        QUIET.store(quiet_from(now), Ordering::Relaxed);
    }
    if now < spec::RING_PLACES {
        return now;
    }
    let call = |function: &AtomicUsize| {
        // SAFETY: title lock/unlock function `fn(lock) -> usize`.
        let function: extern "system" fn(usize) -> usize =
            unsafe { std::mem::transmute(function.load(Ordering::Relaxed)) };
        let _ = function(lock);
    };
    let began = Instant::now();
    let after = wait_for_room(read_count, || call(&UNLOCK_AT), || call(&LOCK_AT), MOST);
    let waited = began.elapsed();

    static LEFT: AtomicU64 = AtomicU64::new(0);
    static WAITS: AtomicU64 = AtomicU64::new(0);
    if after >= spec::RING_PLACES {
        if let Some(n) = to_tell(&LEFT) {
            tracing::error!(
                waited_secs = waited.as_secs(),
                timeouts = n,
                "subrender_room: ring stayed full; title drops an entry (power-of-two log)"
            );
        }
        return after;
    }
    if let Some(n) = to_tell(&WAITS) {
        tracing::warn!(
            waited_us = waited.as_micros() as u64,
            waits = n,
            "subrender_room: ring was full; waited for room (power-of-two log)"
        );
    }
    after
}

/// Increments `count` and returns the new value on powers of two.
fn to_tell(count: &AtomicU64) -> Option<u64> {
    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
    n.is_power_of_two().then_some(n)
}

/// Returns `true` when `now` crosses a higher mark in [`MARKS`] than `told`,
/// updating `told`. Called under the ring lock.
fn first_time(now: u32, told: &AtomicU32) -> bool {
    let reached = MARKS.into_iter().rfind(|&mark| mark <= now).unwrap_or(0);
    let first = reached > told.load(Ordering::Relaxed);
    if first {
        told.store(reached, Ordering::Relaxed);
    }
    first
}

/// Highest ring count that can stay on the fast path once `now` was logged
/// (always `< RING_PLACES` so a full ring is always inspected).
fn quiet_from(now: u32) -> u32 {
    MARKS.into_iter().find(|&mark| mark > now).unwrap_or(spec::RING_PLACES) - 1
}

/// Releases the lock while the ring stays full, yielding then sleeping 1 ms,
/// and returns the count observed with the lock held.
fn wait_for_room(
    count: impl Fn() -> u32,
    unlock: impl Fn(),
    lock: impl Fn(),
    most: Duration,
) -> u32 {
    let began = Instant::now();
    let mut turn = 0u32;
    loop {
        let now = count();
        if now < spec::RING_PLACES || began.elapsed() >= most {
            return now;
        }
        unlock();
        if turn < 64 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        lock();
        turn = turn.saturating_add(1);
    }
}

/// Applies `change` to every entry in `places`, rolling back earlier entries
/// with `back` if a later entry fails.
fn all_or_none<T>(
    places: &[T],
    mut change: impl FnMut(&T) -> Result<(), String>,
    mut back: impl FnMut(&T) -> Result<(), String>,
) -> Result<(), String> {
    for (done, item) in places.iter().enumerate() {
        if let Err(mut why) = change(item) {
            for prev in places[..done].iter().rev() {
                if let Err(stays) = back(prev) {
                    why = format!("{why}; {stays}");
                }
            }
            return Err(why);
        }
    }
    Ok(())
}

#[inline]
fn bounds_ok(image_size: usize) -> bool {
    if image_size == 0 {
        return false;
    }
    let covers = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|end| end <= image_size);
    covers(spec::COUNT_RVA, size_of::<u32>())
        && covers(spec::LOCK_RVA, 1)
        && covers(spec::UNLOCK_RVA, 1)
        && spec::PUSHES.iter().all(|p| {
            p.read_rva >= spec::LOCKED_LEN
                && covers(
                    p.read_rva - spec::LOCKED_LEN,
                    spec::LOCKED_LEN + p.code.len() + spec::FULL_TEST.len(),
                )
        })
}

/// Installs the default-ON 128-slot ring-full wait hooks after
/// `subrender_order::install`. Skips cleanly when `lf_ring_active` is `true`
/// because `subrender_order`'s 256-slot lock-free ring supersedes both sites.
///
/// # Safety
/// `base` is the mapped title image of size `image_size`, and no title thread
/// runs yet.
pub unsafe fn install(hash: &str, base: usize, image_size: usize, lf_ring_active: bool) {
    const WITHOUT: &str = "a full 128-slot recording ring may stall and hit the 30 s watchdog";
    if !hash.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3) {
        tracing::debug!("subrender_room: unsupported build; {WITHOUT}");
        return;
    }
    if lf_ring_active {
        tracing::info!(
            "subrender_room: 128-slot ring wait skipped (superseded by 256-slot LF_RING)"
        );
        return;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        if base == 0 || !bounds_ok(image_size) {
            tracing::warn!(
                image_size,
                "subrender_room: image bounds check failed; {WITHOUT}"
            );
            return;
        }
        // SAFETY: verified retail 1.0.2.1 image bounds; no title thread runs yet.
        match unsafe { place(base) } {
            Ok(()) => tracing::info!(
                places = spec::RING_PLACES,
                sites = spec::PUSHES.len(),
                "subrender_room: waiting for room in retail 128-slot recording ring (2/2 .pdata-safe hooks)"
            ),
            Err(why) => tracing::warn!(why, "subrender_room: install failed; {WITHOUT}"),
        }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = (base, image_size);
        tracing::debug!("subrender_room: platform unsupported; {WITHOUT}");
    }
}

/// # Safety
/// Verified retail code exists at the offsets from `base`, and no thread runs it.
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe fn place(base: usize) -> Result<(), String> {
    for push in &spec::PUSHES {
        let start = base.wrapping_add(push.read_rva - spec::LOCKED_LEN);
        let len = spec::LOCKED_LEN + push.code.len() + spec::FULL_TEST.len();
        // SAFETY: caller checked `bounds_ok(image_size)` for this window.
        let found = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        let (locked, rest) = found.split_at(spec::LOCKED_LEN);
        let (read, test) = rest.split_at(push.code.len());
        if !locked.starts_with(&spec::LOCKED_PREFIX) || read != push.code || test != spec::FULL_TEST
        {
            return Err(format!(
                "code at title+{:#x} does not match expected push sequence",
                push.read_rva
            ));
        }
    }
    COUNT_AT.store(base.wrapping_add(spec::COUNT_RVA), Ordering::Relaxed);
    LOCK_AT.store(base.wrapping_add(spec::LOCK_RVA), Ordering::Relaxed);
    UNLOCK_AT.store(base.wrapping_add(spec::UNLOCK_RVA), Ordering::Relaxed);

    // `jmp qword ptr [rip + 0]; <larp_subrender_room_thunk>`
    let mut stub = [0u8; 14];
    stub[..6].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    stub[6..14].copy_from_slice(&(larp_subrender_room_thunk as *const () as u64).to_le_bytes());

    let change = |push: &spec::PushSite| {
        let at = base.wrapping_add(push.read_rva);
        // SAFETY: single whole 6-byte `mov eax, [rip+disp32]` instruction verified above.
        unsafe { larp_loader::call_stub(at, &push.code, &stub) }
            .map_err(|e| format!("title+{:#x} not changed: {e}", push.read_rva))
    };
    let rollback = |push: &spec::PushSite| {
        let at = base.wrapping_add(push.read_rva);
        // SAFETY: restores the original 6-byte instruction bytes after a partial install.
        unsafe {
            let now = std::slice::from_raw_parts(at as *const u8, push.code.len()).to_vec();
            larp_loader::patch(at, &now, &push.code)
        }
        .map_err(|e| format!("title+{:#x} rollback failed: {e}", push.read_rva))
    };
    all_or_none(&spec::PUSHES, change, rollback)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_water_marks_log_once_and_full_ring_always_checks() {
        assert_eq!(quiet_from(96), 111);
        assert_eq!(quiet_from(111), 111);
        assert_eq!(quiet_from(112), 119);
        for now in 120..=spec::RING_PLACES {
            assert_eq!(quiet_from(now), spec::RING_PLACES - 1);
        }

        let told = AtomicU32::new(0);
        let seen = [95, 96, 100, 111, 96, 119, 112, 120, 127, 128, 128, 100, 128];
        let first: Vec<_> = seen.into_iter().filter(|&n| first_time(n, &told)).collect();
        assert_eq!(first, [96, 119, 120, 128]);

        let told_full = AtomicU32::new(0);
        assert!(first_time(spec::RING_PLACES, &told_full));
        assert!((0..=spec::RING_PLACES).all(|n| !first_time(n, &told_full)));

        let count = AtomicU64::new(0);
        let lines: Vec<_> = (0..260).filter_map(|_| to_tell(&count)).collect();
        assert_eq!(lines, [1, 2, 4, 8, 16, 32, 64, 128, 256]);
    }

    #[test]
    fn all_or_none_rolls_back_site_one_when_site_two_fails() {
        for (fails, rollback_fails, left) in [
            (None, None, 2),
            (Some(0), None, 0),
            (Some(1), None, 0),
            (Some(1), Some(0), 1),
        ] {
            let changed = std::cell::RefCell::new(Vec::new());
            let res = all_or_none(
                &[0, 1],
                |&site| {
                    if Some(site) == fails {
                        return Err(format!("site {site} failed"));
                    }
                    changed.borrow_mut().push(site);
                    Ok(())
                },
                |&site| {
                    if Some(site) == rollback_fails {
                        return Err(format!("site {site} stuck"));
                    }
                    changed.borrow_mut().retain(|&s| s != site);
                    Ok(())
                },
            );
            assert_eq!(changed.borrow().len(), left);
            assert_eq!(res.is_ok(), fails.is_none());
            let err = res.err().unwrap_or_default();
            assert_eq!(err.contains("stuck"), rollback_fails.is_some(), "{err}");
        }
    }

    #[test]
    fn full_ring_timeout_returns_with_lock_held() {
        let held = std::cell::Cell::new(true);
        let polls = std::cell::Cell::new(0u32);
        let out = wait_for_room(
            || {
                assert!(held.get());
                polls.set(polls.get() + 1);
                spec::RING_PLACES
            },
            || assert!(held.replace(false)),
            || assert!(!held.replace(true)),
            Duration::from_millis(5),
        );
        assert_eq!(out, spec::RING_PLACES);
        assert!(held.get() && polls.get() > 1);
    }

    #[test]
    fn bounds_and_build_gate_fail_closed() {
        assert!(!bounds_ok(0));
        assert!(!bounds_ok(spec::COUNT_RVA));
        assert!(bounds_ok(spec::COUNT_RVA + size_of::<u32>()));
        // SAFETY: mismatched build / lf_ring_active short-circuit without touching memory.
        unsafe {
            install("0000", 0, 0, false);
            install(RETAIL_1_0_2_1_BLAKE3, 0, 0, true);
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn entry_waits_via_seh_thunk_until_worker_drains_one_slot() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        static HELD: AtomicBool = AtomicBool::new(false);
        extern "system" fn lock(_: usize) -> usize {
            while HELD.swap(true, Ordering::Acquire) {
                std::thread::yield_now();
            }
            0
        }
        extern "system" fn unlock(_: usize) -> usize {
            assert!(HELD.swap(false, Ordering::Release));
            0
        }

        // SAFETY: test-local synthetic layout mirroring only the 3 touched pages.
        let base_ptr = unsafe {
            VirtualAlloc(std::ptr::null(), 0x09C3_C000, MEM_RESERVE, PAGE_EXECUTE_READWRITE)
        };
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        for page in [0x043C_3000usize, 0x04E9_B000usize, 0x09C3_B000usize] {
            let committed = unsafe {
                VirtualAlloc(base_ptr.byte_add(page), 0x1000, MEM_COMMIT, PAGE_EXECUTE_READWRITE)
            };
            assert!(!committed.is_null());
        }
        let write = |at: usize, code: &[u8]| unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), base.wrapping_add(at) as *mut u8, code.len());
        };
        let jump = |to: extern "system" fn(usize) -> usize| {
            let mut code = [0u8; 14];
            code[..6].copy_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
            code[6..14].copy_from_slice(&(to as *const () as u64).to_le_bytes());
            code
        };
        write(spec::UNLOCK_RVA, &jump(unlock));
        write(spec::LOCK_RVA, &jump(lock));
        for push in &spec::PUSHES {
            let at = push.read_rva - spec::LOCKED_LEN;
            // push rbx; sub rsp, 20h; mov rbx, rcx
            write(at - 8, &[0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCB]);
            write(at, &spec::LOCKED_PREFIX);
            let rel = i32::try_from(spec::LOCK_RVA as i64 - push.read_rva as i64).unwrap();
            write(at + spec::LOCKED_PREFIX.len(), &rel.to_le_bytes());
            write(push.read_rva, &push.code);
            write(push.read_rva + push.code.len(), &spec::FULL_TEST);
            let test_end = push.read_rva + push.code.len() + spec::FULL_TEST.len();
            write(test_end, &8i32.to_le_bytes());
            // xor eax, eax; add rsp, 20h; pop rbx; ret
            write(test_end + 4, &[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3]);
            // mov eax, 1; add rsp, 20h; pop rbx; ret
            write(
                test_end + 12,
                &[0xB8, 1, 0, 0, 0, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0xC3],
            );
        }

        // SAFETY: synthetic image matches `spec::PUSHES` and no thread executes it yet.
        unsafe { place(base) }.unwrap();
        let count = unsafe { &*(base.wrapping_add(spec::COUNT_RVA) as *const AtomicU32) };
        for push in &spec::PUSHES {
            let full: extern "system" fn(usize) -> u32 =
                unsafe { std::mem::transmute(base.wrapping_add(push.read_rva - spec::LOCKED_LEN - 8)) };
            for some in [0, 95, 100, spec::RING_PLACES - 1] {
                count.store(some, Ordering::Relaxed);
                assert_eq!(full(7), 0);
                assert_eq!(count.load(Ordering::Relaxed), some);
                unlock(7);
            }
            count.store(spec::RING_PLACES, Ordering::Relaxed);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(20));
                    lock(7);
                    count.store(spec::RING_PLACES - 1, Ordering::Relaxed);
                    unlock(7);
                });
                assert_eq!(full(7), 0);
            });
            assert_eq!(count.load(Ordering::Relaxed), spec::RING_PLACES - 1);
            assert!(HELD.load(Ordering::Relaxed));
            unlock(7);
        }
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
        }
    }
}
