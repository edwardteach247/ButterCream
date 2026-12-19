//! OS / D3D12 commit-refusal & `E_OUTOFMEMORY` emergency reclaim + single retry
//! (`LARP_COMMIT_GIVE_BACK`, default ON).
//!
//! Adapted from `57-larp-more-better` (`862f596`, GPL-3.0-or-later).
//!
//! When D3D12 refuses a heap or committed resource allocation due to VRAM or
//! Windows process commit exhaustion (`E_OUTOFMEMORY` / `ERROR_NOT_ENOUGH_MEMORY`
//! / `ERROR_COMMITMENT_LIMIT`), this module runs a single re-entrancy-safe
//! synchronous reclaim pass via [`super::trim::trim_urgent`] and retries the
//! allocation strictly **once**.

use std::cell::Cell;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::HRESULT;

/// `E_OUTOFMEMORY` (`0x8007000E`).
const HR_E_OUTOFMEMORY: i32 = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_NOT_ENOUGH_MEMORY = 8)` (`0x80070008`).
const HR_NOT_ENOUGH_MEMORY: i32 = 0x8007_0008_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_COMMITMENT_LIMIT = 1455)` (`0x800705AF`).
const HR_COMMITMENT_LIMIT: i32 = 0x8007_05AF_u32 as i32;

pub(crate) fn parse_give_back_enabled(value: Option<&OsStr>) -> bool {
    !matches!(
        value
            .and_then(OsStr::to_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether D3D12/OS commit-refusal trim + single retry is enabled
/// (`LARP_COMMIT_GIVE_BACK`, default ON; `0|off|false|no` disables).
pub(crate) fn give_back_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_give_back_enabled(std::env::var_os("LARP_COMMIT_GIVE_BACK").as_deref());
        tracing::info!(
            on,
            "card memory: OS/D3D12 commit-refusal reclaim + single retry {} (LARP_COMMIT_GIVE_BACK)",
            if on { "on" } else { "off" }
        );
        on
    })
}

/// Returns whether `hr` indicates an OS/D3D12 out-of-memory or commit-limit
/// refusal (never true for `DXGI_ERROR_DEVICE_REMOVED`, `E_INVALIDARG`, etc.).
#[inline]
pub(crate) fn is_oom_hresult(hr: HRESULT) -> bool {
    matches!(
        hr.0,
        HR_E_OUTOFMEMORY | HR_NOT_ENOUGH_MEMORY | HR_COMMITMENT_LIMIT
    )
}

thread_local! {
    static GIVING: Cell<bool> = const { Cell::new(false) };
}

struct GivingGuard;

impl GivingGuard {
    fn try_enter() -> Option<Self> {
        GIVING.with(|g| {
            if g.get() {
                None
            } else {
                g.set(true);
                Some(Self)
            }
        })
    }
}

impl Drop for GivingGuard {
    fn drop(&mut self) {
        GIVING.with(|g| g.set(false));
    }
}

static COMMIT_REFUSED: AtomicU64 = AtomicU64::new(0);
static COMMIT_RECOVERED: AtomicU64 = AtomicU64::new(0);
static COMMIT_REFUSED_AGAIN: AtomicU64 = AtomicU64::new(0);
static COMMIT_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of commit-refusal recovery counters for diagnostics & tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CommitStats {
    pub(crate) refused: u64,
    pub(crate) recovered: u64,
    pub(crate) refused_again: u64,
    pub(crate) reclaimed_bytes: u64,
}

pub(crate) fn stats() -> CommitStats {
    CommitStats {
        refused: COMMIT_REFUSED.load(Ordering::Relaxed),
        recovered: COMMIT_RECOVERED.load(Ordering::Relaxed),
        refused_again: COMMIT_REFUSED_AGAIN.load(Ordering::Relaxed),
        reclaimed_bytes: COMMIT_RECLAIMED_BYTES.load(Ordering::Relaxed),
    }
}

fn log_allowed() -> bool {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if last.is_some_and(|at| at.elapsed() < Duration::from_secs(5)) {
        return false;
    }
    *last = Some(Instant::now());
    true
}

/// Runs one synchronous, lock-safe emergency reclaim pass across idle texture
/// spares, empty pooled buffer heaps, RT pools, kept mip textures (`try_lock`),
/// idle upload pools, and owned slabs.
///
/// Every subsystem hook called here uses either `try_lock` or leaf locks and
/// never acquires `poolheap::STATE`, `heaps::CREATING`, or `shadow::BUFFERS`,
/// so calling from any owned D3D12 allocation site is deadlock-free.
pub(crate) fn reclaim_emergency() -> u64 {
    let Some(_guard) = GivingGuard::try_enter() else {
        return 0;
    };
    super::trim::trim_urgent()
}

/// Runs `attempt` and, on an OOM/commit refusal when `enabled` is true, runs
/// `reclaim` once and retries `attempt` strictly **once**.
///
/// Exported as a pure generic seam so unit tests can verify exact single-retry
/// semantics, counter increments, and `LARP_COMMIT_GIVE_BACK=0` bypass
/// deterministically.
pub(crate) fn retry_once_with<T, E>(
    enabled: bool,
    what: &str,
    bytes: u64,
    is_oom: impl Fn(&E) -> bool,
    reclaim: impl FnOnce() -> u64,
    mut attempt: impl FnMut() -> Result<T, E>,
) -> Result<T, E> {
    let err = match attempt() {
        Ok(v) => return Ok(v),
        Err(e) => e,
    };
    if !is_oom(&err) {
        return Err(err);
    }
    COMMIT_REFUSED.fetch_add(1, Ordering::Relaxed);
    if !enabled || GIVING.with(Cell::get) {
        return Err(err);
    }
    super::trim::wake();
    let reclaimed = reclaim();
    match attempt() {
        Ok(v) => {
            COMMIT_RECOVERED.fetch_add(1, Ordering::Relaxed);
            COMMIT_RECLAIMED_BYTES.fetch_add(reclaimed, Ordering::Relaxed);
            if log_allowed() {
                tracing::warn!(
                    what,
                    requested_mb = bytes >> 20,
                    reclaimed_mb = reclaimed >> 20,
                    recovered_total = COMMIT_RECOVERED.load(Ordering::Relaxed),
                    "card memory: D3D12 allocation recovered on single retry after emergency reclaim"
                );
            }
            Ok(v)
        }
        Err(err2) => {
            COMMIT_REFUSED_AGAIN.fetch_add(1, Ordering::Relaxed);
            if log_allowed() {
                tracing::warn!(
                    what,
                    requested_mb = bytes >> 20,
                    reclaimed_mb = reclaimed >> 20,
                    refused_again_total = COMMIT_REFUSED_AGAIN.load(Ordering::Relaxed),
                    "card memory: D3D12 allocation still refused after emergency reclaim and single retry"
                );
            }
            Err(err2)
        }
    }
}

/// Production convenience wrapper around [`retry_once_with`] for D3D12
/// `windows::core::Result<T>` allocations.
pub(crate) fn retry_d3d12_oom<T>(
    what: &str,
    bytes: u64,
    attempt: impl FnMut() -> windows::core::Result<T>,
) -> windows::core::Result<T> {
    retry_once_with(
        give_back_on(),
        what,
        bytes,
        |e: &windows::core::Error| is_oom_hresult(e.code()),
        reclaim_emergency,
        attempt,
    )
}

/// Compact summary appended to `cardmem::line()`.
pub(crate) fn summary_line() -> String {
    let s = stats();
    format!(
        "; commit give-back (LARP_COMMIT_GIVE_BACK={}): {} refused, {} recovered ({} MB reclaimed), {} refused again",
        if give_back_on() { "on" } else { "off" },
        s.refused,
        s.recovered,
        s.reclaimed_bytes >> 20,
        s.refused_again,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;

    #[test]
    fn parse_give_back_enabled_defaults_on_and_respects_disable_words() {
        assert!(parse_give_back_enabled(None));
        assert!(parse_give_back_enabled(Some(OsStr::new("1"))));
        assert!(parse_give_back_enabled(Some(OsStr::new("true"))));
        assert!(parse_give_back_enabled(Some(OsStr::new("bogus"))));
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!parse_give_back_enabled(Some(OsStr::new(off))), "{off}");
        }
    }

    #[test]
    fn is_oom_hresult_matches_only_oom_and_commit_codes() {
        assert!(is_oom_hresult(E_OUTOFMEMORY));
        assert!(is_oom_hresult(HRESULT(HR_NOT_ENOUGH_MEMORY)));
        assert!(is_oom_hresult(HRESULT(HR_COMMITMENT_LIMIT)));
        assert!(!is_oom_hresult(DXGI_ERROR_DEVICE_REMOVED));
        assert!(!is_oom_hresult(E_INVALIDARG));
        assert!(!is_oom_hresult(E_FAIL));
    }

    #[test]
    fn retry_once_with_recovers_once_and_skips_non_oom_or_disabled() {
        // 1. OOM -> reclaim -> succeeds on second attempt.
        let mut tries = 0u32;
        let mut reclaimed = 0u32;
        let before = stats();
        let res: Result<u32, HRESULT> = retry_once_with(
            true,
            "test-recover",
            64 << 20,
            |&hr| is_oom_hresult(hr),
            || {
                reclaimed += 1;
                32 << 20
            },
            || {
                tries += 1;
                if tries == 1 { Err(E_OUTOFMEMORY) } else { Ok(42) }
            },
        );
        assert_eq!(res, Ok(42));
        assert_eq!(tries, 2);
        assert_eq!(reclaimed, 1);
        let after = stats();
        assert_eq!(after.refused, before.refused + 1);
        assert_eq!(after.recovered, before.recovered + 1);
        assert_eq!(after.reclaimed_bytes, before.reclaimed_bytes + (32 << 20));

        // 2. Persistent OOM retries strictly once, never loops.
        let mut tries2 = 0u32;
        let res2: Result<(), HRESULT> = retry_once_with(
            true,
            "test-fail-twice",
            64 << 20,
            |&hr| is_oom_hresult(hr),
            || 0,
            || {
                tries2 += 1;
                Err(HRESULT(HR_COMMITMENT_LIMIT))
            },
        );
        assert_eq!(res2, Err(HRESULT(HR_COMMITMENT_LIMIT)));
        assert_eq!(tries2, 2);

        // 3. Non-OOM fails immediately without reclaim or retry.
        let mut tries3 = 0u32;
        let res3: Result<(), HRESULT> = retry_once_with(
            true,
            "test-device-removed",
            64 << 20,
            |&hr| is_oom_hresult(hr),
            || panic!("non-OOM must not reclaim"),
            || {
                tries3 += 1;
                Err(DXGI_ERROR_DEVICE_REMOVED)
            },
        );
        assert_eq!(res3, Err(DXGI_ERROR_DEVICE_REMOVED));
        assert_eq!(tries3, 1);

        // 4. Disabled (`LARP_COMMIT_GIVE_BACK=0`) skips reclaim & retry.
        let mut tries4 = 0u32;
        let res4: Result<(), HRESULT> = retry_once_with(
            false,
            "test-disabled",
            64 << 20,
            |&hr| is_oom_hresult(hr),
            || panic!("disabled must not reclaim"),
            || {
                tries4 += 1;
                Err(E_OUTOFMEMORY)
            },
        );
        assert_eq!(res4, Err(E_OUTOFMEMORY));
        assert_eq!(tries4, 1);

        // 5. Re-entrancy guard prevents recursive reclaim/retry on the same thread.
        let _guard = GivingGuard::try_enter().expect("outer guard");
        assert!(GivingGuard::try_enter().is_none());
        let mut tries5 = 0u32;
        let res5: Result<(), HRESULT> = retry_once_with(
            true,
            "test-reentrant",
            64 << 20,
            |&hr| is_oom_hresult(hr),
            || panic!("reentrant call must not reclaim"),
            || {
                tries5 += 1;
                Err(E_OUTOFMEMORY)
            },
        );
        assert_eq!(res5, Err(E_OUTOFMEMORY));
        assert_eq!(tries5, 1);
    }
}
