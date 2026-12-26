// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `47-clancy-larp` (`032c9cd1`, `apps/clancy/src/queue_put.rs`,
// GPL-3.0-or-later).
//! Selectable RAGE job-wait mode (`LARP_JOB_WAIT_MODE=waitonaddress|futex`,
//! default `waitonaddress` promoted after `NS3-4.3` Phase B-v3 2x3 interleaved
//! `ETW infgpu` on `highfps @ 67741ba2`):
//!
//! - `waitonaddress` (default): verifies all four retail `1.0.2.1` RAGE queue-put
//!   symbols (`[rsi+14h]` turn counter) and all five spinlock symbols in
//!   `larp-titledb` before installing a `call_stub` at `RageQueuePutWait`
//!   (`spin -> yield -> WaitOnAddress`/`WakeByAddressAll` via striped `Beds`).
//!   Completely disjoint from `hooks::install_sysdep_futex` (`0x0221_C3B9` /
//!   `0x04DA_4240`).
//! - `futex` (1-release burn-in kill-switch): leaves `hooks::install_sysdep_futex`
//!   active with zero extra queue-put hooks.
// Tombstone (NS3-4.3, highfps @ 67741ba2 B2 ETW): spinlook / LARP_PC_JOB_LOOK deleted as Bucket 4 (199.7M CPU weight, +30% vs waitonaddress, 38.8% Host spin waste); reconsider only if a lock-free work-stealing pool replaces RAGE worker pools.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::_mm_pause;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::ffi::c_void;
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use std::sync::atomic::AtomicU16;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
use larp_loader::larp_titledb::{PrologueByte, SymbolEntry, SymbolId, TitleDb};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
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

const QUEUE_PUT_SPINS: u32 = 64;
const QUEUE_PUT_YIELDS: u32 = 16;
const QUEUE_PUT_BED_MS: u32 = 2;

/// Selectable job wait mode (`LARP_JOB_WAIT_MODE=waitonaddress|futex`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobWaitMode {
    Futex = 0,
    WaitOnAddress = 2,
}

impl JobWaitMode {
    /// Canonical lowercase label emitted in Stage 0 `jobpool_wait_mode=` logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Futex => "futex",
            Self::WaitOnAddress => "waitonaddress",
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Futex,
            _ => Self::WaitOnAddress,
        }
    }
}

fn is_deprecated_spinlook(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "spinlook" | "spin_look" | "spin-look" | "look"
    )
}

fn is_truthy_look_override(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|s| {
        !matches!(
            s.to_ascii_lowercase().as_str(),
            "" | "0" | "off" | "false" | "no"
        )
    })
}

/// Parses `LARP_JOB_WAIT_MODE` (default `waitonaddress`; `futex` kill-switch).
/// Deprecated `spinlook` values map cleanly to `WaitOnAddress`.
pub fn parse_wait_mode(
    wait_mode_raw: Option<&str>,
    _job_look_raw: Option<&str>,
) -> Result<JobWaitMode, String> {
    if let Some(raw) = wait_mode_raw.map(str::trim).filter(|s| !s.is_empty()) {
        return match raw.to_ascii_lowercase().as_str() {
            "futex" => Ok(JobWaitMode::Futex),
            "waitonaddress" | "wait_on_address" | "wait-on-address" | "woa" | "queue_put" => {
                Ok(JobWaitMode::WaitOnAddress)
            }
            other if is_deprecated_spinlook(other) => Ok(JobWaitMode::WaitOnAddress),
            other => Err(format!(
                "LARP_JOB_WAIT_MODE={other}: expected waitonaddress|futex"
            )),
        };
    }
    Ok(JobWaitMode::WaitOnAddress)
}

static WAIT_MODE_ACTIVE: AtomicU8 = AtomicU8::new(JobWaitMode::WaitOnAddress as u8);
static WOA_WAKES: AtomicU64 = AtomicU64::new(0);

/// Returns the active [`JobWaitMode`] resolved during [`install`].
pub fn active_wait_mode() -> JobWaitMode {
    JobWaitMode::from_u8(WAIT_MODE_ACTIVE.load(Relaxed))
}

/// Returns total `WakeByAddressAll` calls issued by the queue-put `WaitOnAddress` hook.
pub fn waitonaddress_wakes() -> u64 {
    WOA_WAKES.load(Relaxed)
}

/// Retained stub for callers in `jobpool.rs` after Bucket 4 removal of `spinlook`.
pub fn spinlook_refused_low_lp() -> u64 {
    0
}

/// Snapshot of Stage 0 `jobpool_*` wait-mode counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobLookStats {
    pub wait_mode: &'static str,
    pub waitonaddress_wakes: u64,
    pub spinlook_refused_low_lp: u64,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline]
fn pause_hint() {
    #[cfg(target_arch = "x86_64")]
    _mm_pause();
    #[cfg(not(target_arch = "x86_64"))]
    std::hint::spin_loop();
}

/// Returns a snapshot of Stage 0 `jobpool_*` wait-mode counters.
pub fn stage0_stats() -> JobLookStats {
    JobLookStats {
        wait_mode: active_wait_mode().as_str(),
        waitonaddress_wakes: waitonaddress_wakes(),
        spinlook_refused_low_lp: spinlook_refused_low_lp(),
    }
}

/// Emits the Stage 0 telemetry line for `LARP_JOB_WAIT_MODE`.
pub fn log_stage0_stats(context: &str) {
    let s = stage0_stats();
    tracing::info!(
        context,
        jobpool_wait_mode = s.wait_mode,
        jobpool_waitonaddress_wakes = s.waitonaddress_wakes,
        jobpool_spinlook_refused_low_lp = s.spinlook_refused_low_lp,
        "job_wait stage0"
    );
}

#[repr(align(64))]
struct Bed {
    #[cfg_attr(not(all(target_os = "windows", target_arch = "x86_64")), allow(dead_code))]
    call: AtomicU32,
    #[cfg_attr(not(all(target_os = "windows", target_arch = "x86_64")), allow(dead_code))]
    in_it: AtomicU32,
}

struct Beds([Bed; 256]);

static BEDS: Beds =
    Beds([const { Bed { call: AtomicU32::new(0), in_it: AtomicU32::new(0) } }; 256]);

impl Beds {
    #[cfg_attr(
        not(any(test, all(target_os = "windows", target_arch = "x86_64"))),
        allow(dead_code)
    )]
    #[inline]
    fn slot_index(&self, counter: usize, place: u16) -> usize {
        let queue = (counter >> 4) ^ (counter >> 12);
        queue.wrapping_add(usize::from(place)) % self.0.len()
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    fn sleep(&self, counter: &AtomicU16, mine: u16, most_ms: u32) {
        let bed = &self.0[self.slot_index(counter.as_ptr() as usize, mine)];
        bed.in_it.fetch_add(1, SeqCst);
        let call = bed.call.load(SeqCst);
        if counter.load(SeqCst) != mine {
            // SAFETY: `bed.call` is a static aligned `AtomicU32`; `call` is live on stack.
            unsafe {
                let _ = WaitOnAddress(
                    bed.call.as_ptr().cast(),
                    (&raw const call).cast(),
                    size_of::<u32>(),
                    most_ms,
                );
            }
        }
        bed.in_it.fetch_sub(1, SeqCst);
    }

    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    fn wake(&self, counter: &AtomicU16, place: u16) {
        let bed = &self.0[self.slot_index(counter.as_ptr() as usize, place)];
        if bed.in_it.load(SeqCst) != 0 {
            bed.call.fetch_add(1, SeqCst);
            // SAFETY: `bed.call` lives in the static `BEDS` table for the whole process.
            unsafe { WakeByAddressAll(bed.call.as_ptr().cast()) };
            WOA_WAKES.fetch_add(1, Relaxed);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueuePutPause {
    Spin,
    Yield,
    Sleep,
}

#[inline]
const fn queue_put_pause_for(turn: u32) -> QueuePutPause {
    if turn < QUEUE_PUT_SPINS {
        QueuePutPause::Spin
    } else if turn < QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS {
        QueuePutPause::Yield
    } else {
        QueuePutPause::Sleep
    }
}

#[cfg_attr(
    not(any(test, all(target_os = "windows", target_arch = "x86_64"))),
    allow(dead_code)
)]
fn queue_put_in_turn(mut open: impl FnMut() -> bool, mut pause: impl FnMut(QueuePutPause)) -> u32 {
    let mut turn = 0u32;
    while !open() {
        pause(queue_put_pause_for(turn));
        turn = turn.saturating_add(1);
    }
    turn
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
extern "system" fn queue_put_open_in_turn(counter: usize, mine: u32, next: u32) {
    // SAFETY: title queue's aligned 16-bit sequence counter at `[rsi + 0x14]`.
    let counter = unsafe { &*(counter as *const AtomicU16) };
    let (mine, next) = (mine as u16, next as u16);
    let _turns = queue_put_in_turn(
        || counter.compare_exchange(mine, next, SeqCst, SeqCst).is_ok(),
        |p| match p {
            QueuePutPause::Spin => pause_hint(),
            QueuePutPause::Yield => std::thread::yield_now(),
            QueuePutPause::Sleep => BEDS.sleep(counter, mine, QUEUE_PUT_BED_MS),
        },
    );
    BEDS.wake(counter, next);
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn queue_put_wait_stub(entry: usize) -> Vec<u8> {
    let mut s = Vec::with_capacity(34);
    s.extend_from_slice(&[
        0x44, 0x0F, 0xB7, 0xC2, // movzx r8d, dx
        0x0F, 0xB7, 0xD7, // movzx edx, di
        0x48, 0x8D, 0x4E, 0x14, // lea rcx, [rsi+14h]
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h (32B shadow + 16B align)
        0x48, 0xB8, // mov rax, imm64
    ]);
    s.extend_from_slice(&(entry as u64).to_le_bytes());
    s.extend_from_slice(&[
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x28, // add rsp, 28h
        0x89, 0xF8, // mov eax, edi
        0xC3, // ret
    ]);
    s
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn extract_exact_bytes(mask: &[PrologueByte]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(mask.len());
    for &item in mask {
        match item {
            PrologueByte::Exact(b) => out.push(b),
            PrologueByte::Wildcard | PrologueByte::TlsMovGs => return None,
        }
    }
    Some(out)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn pe_image_size(base: usize) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` is the mapped title PE image header verified before title threads start.
    unsafe {
        let dos = base as *const u8;
        if dos.cast::<u16>().read_unaligned() != 0x5A4D {
            return None;
        }
        let e_lfanew = dos.add(0x3C).cast::<u32>().read_unaligned() as usize;
        if e_lfanew == 0 || e_lfanew > 0x1000 {
            return None;
        }
        let nt = dos.add(e_lfanew);
        if nt.cast::<u32>().read_unaligned() != 0x0000_4550 {
            return None;
        }
        let size = nt.add(0x50).cast::<u32>().read_unaligned() as usize;
        (size > 0x1000).then_some(size)
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn verify_titledb_entry(
    db: &TitleDb,
    base: usize,
    image_size: usize,
    id: SymbolId,
) -> Result<&'static SymbolEntry, String> {
    let entry = db
        .get(id)
        .ok_or_else(|| format!("TitleDb missing {id:?}"))?;
    let end = (entry.rva as usize).saturating_add(entry.mask_byte_len());
    if end > image_size {
        return Err(format!(
            "{} (title+{:#x}) exceeds mapped image ({image_size:#x})",
            entry.name, entry.rva
        ));
    }
    // SAFETY: bounds checked against mapped PE `SizeOfImage` before title threads start.
    unsafe { db.verify_prologue(base, entry) }.map_err(|e| format!("{}: {e}", entry.name))?;
    Ok(entry)
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn install_queue_put_waitonaddress(blake3_hex: &str, base: usize) -> Result<(), String> {
    let db = TitleDb::retail_1_0_2_1();
    if !db.build().matches_hex(blake3_hex) {
        return Err("unsupported build (retail 1.0.2.1 only)".to_owned());
    }
    let image_size =
        pe_image_size(base).ok_or_else(|| "could not read mapped PE SizeOfImage".to_owned())?;
    let _entry = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutEntry)?;
    let _full = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutFullTest)?;
    let wait = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutWait)?;
    let _epil = verify_titledb_entry(db, base, image_size, SymbolId::RageQueuePutEpilogue)?;

    let mut spinlock_verified = true;
    for id in [
        SymbolId::RageSpinLockEntry,
        SymbolId::RageSpinLockLoop,
        SymbolId::RageSpinLockSlow,
        SymbolId::RageSpinLockAcquired,
        SymbolId::RagePauseLeaf,
    ] {
        if let Err(err) = verify_titledb_entry(db, base, image_size, id) {
            tracing::warn!(%err, "job_wait: spinlock symbol verification failed");
            spinlock_verified = false;
        }
    }

    let wait_bytes = extract_exact_bytes(wait.prologue_mask)
        .ok_or_else(|| "rage_queue_put_wait mask contains non-exact bytes".to_owned())?;
    let wait_addr = base
        .checked_add(wait.rva as usize)
        .ok_or_else(|| "address overflow for rage_queue_put_wait".to_owned())?;
    let stub = queue_put_wait_stub(queue_put_open_in_turn as *const () as usize);
    // SAFETY: all 4 queue-put retail `1.0.2.1` sites verified via `larp-titledb`;
    // `wait_addr` is a 10-byte self-loop immediately preceding `epilogue`.
    unsafe { larp_loader::call_stub(wait_addr, &wait_bytes, &stub) }
        .map_err(|e| format!("call_stub at title+{:#x} failed: {e}", wait.rva))?;
    tracing::info!(
        jobpool_wait_mode = JobWaitMode::WaitOnAddress.as_str(),
        queue_put_wait_rva = format_args!("{:#x}", wait.rva),
        spinlock_verified,
        "job_wait: WaitOnAddress/WakeByAddressAll queue_put hook installed (disjoint from LARP_JOB_FUTEX)"
    );
    Ok(())
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn install_queue_put_waitonaddress(_blake3_hex: &str, _base: usize) -> Result<(), String> {
    Err("WaitOnAddress queue_put hook is Windows x86-64 only".to_owned())
}

/// Installs the selected `LARP_JOB_WAIT_MODE` (`waitonaddress` default, `futex`
/// 1-release burn-in kill-switch). Deprecated `spinlook` / `LARP_PC_JOB_LOOK`
/// requests log a warning and fall back cleanly to `waitonaddress`.
pub fn install(blake3_hex: &str, base: usize, usable_lps: usize) {
    let wait_mode_raw = std::env::var("LARP_JOB_WAIT_MODE").ok();
    let look_raw = std::env::var("LARP_PC_JOB_LOOK").ok();
    if wait_mode_raw
        .as_deref()
        .is_some_and(is_deprecated_spinlook)
    {
        tracing::warn!(
            usable_lps,
            "job_wait: LARP_JOB_WAIT_MODE=spinlook removed (Bucket 4: +30% CPU / 38.8% Host spin waste); falling back to waitonaddress"
        );
    } else if is_truthy_look_override(look_raw.as_deref()) {
        tracing::warn!(
            usable_lps,
            "job_wait: LARP_PC_JOB_LOOK removed (Bucket 4: +30% CPU / 38.8% Host spin waste); falling back to waitonaddress"
        );
    }

    let effective = match parse_wait_mode(wait_mode_raw.as_deref(), look_raw.as_deref()) {
        Ok(mode) => mode,
        Err(why) => {
            tracing::warn!(
                jobpool_wait_mode = JobWaitMode::WaitOnAddress.as_str(),
                jobpool_waitonaddress_wakes = 0u64,
                jobpool_spinlook_refused_low_lp = 0u64,
                "job_wait: {why}; falling back to waitonaddress"
            );
            JobWaitMode::WaitOnAddress
        }
    };

    match effective {
        JobWaitMode::Futex => {
            WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
            tracing::info!(
                jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                jobpool_waitonaddress_wakes = 0u64,
                jobpool_spinlook_refused_low_lp = 0u64,
                usable_lps,
                "job_wait: using futex mode (LARP_JOB_WAIT_MODE=futex kill-switch)"
            );
        }
        JobWaitMode::WaitOnAddress => {
            match install_queue_put_waitonaddress(blake3_hex, base) {
                Ok(()) => {
                    WAIT_MODE_ACTIVE.store(JobWaitMode::WaitOnAddress as u8, Relaxed);
                    log_stage0_stats("install-waitonaddress");
                }
                Err(why) => {
                    WAIT_MODE_ACTIVE.store(JobWaitMode::Futex as u8, Relaxed);
                    tracing::warn!(
                        jobpool_wait_mode = JobWaitMode::Futex.as_str(),
                        jobpool_waitonaddress_wakes = 0u64,
                        jobpool_spinlook_refused_low_lp = 0u64,
                        usable_lps,
                        "job_wait: WaitOnAddress unavailable ({why}); falling back to futex"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_wait_mode_defaults_to_waitonaddress_with_futex_killswitch() {
        assert_eq!(parse_wait_mode(None, None), Ok(JobWaitMode::WaitOnAddress));
        assert_eq!(parse_wait_mode(Some(""), None), Ok(JobWaitMode::WaitOnAddress));
        assert_eq!(
            parse_wait_mode(Some("waitonaddress"), None),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert_eq!(
            parse_wait_mode(Some("woa"), None),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert_eq!(
            parse_wait_mode(Some("futex"), Some("30x4")),
            Ok(JobWaitMode::Futex)
        );
        assert_eq!(
            parse_wait_mode(Some("FUTEX"), None),
            Ok(JobWaitMode::Futex)
        );
        // Deprecated Bucket 4 spinlook / LARP_PC_JOB_LOOK fall back cleanly to WaitOnAddress.
        assert_eq!(
            parse_wait_mode(Some("spinlook"), None),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert_eq!(
            parse_wait_mode(Some("SPIN-LOOK"), None),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert_eq!(
            parse_wait_mode(None, Some("30x4")),
            Ok(JobWaitMode::WaitOnAddress)
        );
        assert!(parse_wait_mode(Some("bogus"), None).is_err());
        assert_eq!(JobWaitMode::Futex.as_str(), "futex");
        assert_eq!(JobWaitMode::WaitOnAddress.as_str(), "waitonaddress");
        assert_eq!(spinlook_refused_low_lp(), 0);
    }

    #[test]
    fn queue_put_backoff_and_bed_striping() {
        let mut seen = Vec::new();
        let mut attempts = 0u32;
        let total = queue_put_in_turn(
            || {
                attempts += 1;
                attempts > QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS + 2
            },
            |p| seen.push(p),
        );
        assert_eq!(total, QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS + 2);
        assert!(seen[..QUEUE_PUT_SPINS as usize].iter().all(|&p| p == QueuePutPause::Spin));
        assert!(
            seen[QUEUE_PUT_SPINS as usize..(QUEUE_PUT_SPINS + QUEUE_PUT_YIELDS) as usize]
                .iter()
                .all(|&p| p == QueuePutPause::Yield)
        );
        assert_eq!(seen.last().copied(), Some(QueuePutPause::Sleep));
        assert_ne!(BEDS.slot_index(0x1000, 1), BEDS.slot_index(0x1000, 2));
    }
}
