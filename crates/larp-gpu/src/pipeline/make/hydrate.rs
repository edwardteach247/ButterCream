//! One bounded idle pass on an existing low-priority gameplay worker to hydrate
//! persisted graphics PSO blobs (`larp-more-better af6892c`, GPL-3.0-or-later,
//! W11C+-3). Idle claims stay outside `WAITING` so phase drains never wait for them.

use super::super::blobs;
use super::*;

const MAX_ATTEMPTS: usize = 2048;
const BLOB_BYTES: usize = 384 << 20;
pub(super) const GAP: Duration = Duration::from_millis(8);
const RETRY: Duration = Duration::from_millis(500);
const IN_PLAY_AFTER_PRESENTS: u64 = 60;
const MIN_AVAIL_PHYS: u64 = 4 << 30;
const MIN_AVAIL_VRAM: u64 = 1 << 30;

fn enabled(ram_gib: Option<u64>, setting: Option<&str>) -> bool {
    let not_disabled = !setting.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    });
    ram_gib.is_some_and(|gib| gib >= 30) && not_disabled
}

pub(super) fn idle() -> bool {
    WORLD_ENTERED.load(Ordering::Acquire)
        && crate::queue::presented() >= IN_PLAY_AFTER_PRESENTS
        && !AT_PHASES.load(Ordering::Acquire)
        && WAITING.load(Ordering::Relaxed) == 0
        && IN_USE_WAITERS.load(Ordering::Acquire) == 0
        && making_now() == 0
}

/// The idle worker itself occupies one `BUSY` slot while hydrating; yield before
/// disk or driver work if any draw, phase drain, or normal compile appears.
fn can_read() -> bool {
    !bulk_building()
        && !AT_PHASES.load(Ordering::Acquire)
        && WAITING.load(Ordering::Relaxed) == 0
        && IN_USE_WAITERS.load(Ordering::Acquire) == 0
        && making_now() == 1
}

fn enough_room(
    headroom: Option<(u64, u64)>,
    pressure: crate::commit_pressure::CommitPressure,
    video: Option<u64>,
) -> bool {
    let Some((avail_commit, avail_phys)) = headroom else {
        return false;
    };
    pressure == crate::commit_pressure::CommitPressure::Normal
        && avail_commit >= LOW_COMMIT
        && avail_phys >= MIN_AVAIL_PHYS
        && video.is_some_and(|spare| spare >= MIN_AVAIL_VRAM)
}

fn eligible(p: &Pending) -> bool {
    p.base.is_none()
        && p.state_of.is_none()
        && !p.computes()
        && p.warmed.load(Ordering::Relaxed)
        && p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.made.get().is_none()
        && !p.deferred.load(Ordering::Relaxed)
        && !is_bad_key(p.key())
}

pub(super) struct Pass {
    pending: Option<Vec<Arc<Pending>>>,
    next: Instant,
    remaining: usize,
    kept: usize,
}

impl Pass {
    pub(super) fn new() -> Option<Self> {
        let ram_gib = crate::host::total_physical_ram().map(|b| b >> 30);
        let setting = std::env::var("LARP_PSO_IDLE_HYDRATE").ok();
        if !enabled(ram_gib, setting.as_deref())
            || OFFLINE_PRECOMPILE.load(Ordering::Relaxed)
            || warm::mode() == warm::WarmMode::Off
            || prebind_mode() == PrebindMode::All
        {
            return None;
        }
        Some(Self {
            pending: None,
            next: Instant::now() + RETRY,
            remaining: BLOB_BYTES,
            kept: 0,
        })
    }

    pub(super) fn exhausted(&self) -> bool {
        self.remaining == 0 || self.pending.as_ref().is_some_and(Vec::is_empty)
    }

    pub(super) fn delay(&self) -> Duration {
        self.next.saturating_duration_since(Instant::now())
    }

    pub(super) fn postpone(&mut self) {
        self.next = Instant::now() + RETRY;
    }

    pub(super) fn prepare(&mut self) -> bool {
        self.postpone();
        if !enough_room(
            memory_headroom(),
            crate::commit_pressure::current(),
            crate::cardmem::room().1,
        ) {
            return false;
        }
        if self.pending.is_some() {
            return true;
        }
        let mut pending: Vec<Arc<Pending>> = {
            let Ok(shared) = SHARED.try_lock() else {
                return false;
            };
            let Some(map) = shared.as_ref() else {
                return false;
            };
            map.values()
                .filter(|p| eligible(p))
                .take(MAX_ATTEMPTS * 2)
                .cloned()
                .collect()
        };
        // Put highest-priority candidates (blocking non-async geometry, then mesh)
        // at the end so `pop()` visits them first.
        pending.sort_unstable_by(|a, b| {
            let priority = |p: &Pending| (!p.is_async_geometry(), p.shaders.iter().any(|s| s.stage == "mesh"));
            priority(a).cmp(&priority(b)).then_with(|| a.key().cmp(b.key()))
        });
        if pending.len() > MAX_ATTEMPTS {
            pending.drain(..pending.len() - MAX_ATTEMPTS);
        }
        tracing::info!(
            candidates = pending.len(),
            "pipelines: idle cached graphics pass (LARP_PSO_IDLE_HYDRATE)"
        );
        self.pending = Some(pending);
        false // Recheck demand and memory after taking the snapshot.
    }

    /// Claims one eligible candidate under the caller's `QUEUE` lock without
    /// incrementing `WAITING`.
    pub(super) fn claim(&mut self, _queue: &mut Queue) -> Option<Arc<Pending>> {
        let pending = self.pending.as_mut()?;
        while let Some(p) = pending.pop() {
            if p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED && eligible(&p) {
                p.queue_state.store(MAKING, Ordering::Relaxed);
                return Some(p);
            }
        }
        None
    }

    fn make(&mut self, p: &Pending) {
        let made = blobs::cached_only(&mut self.remaining, can_read, || {
            HostPipeline::new(&p.shaders, p.graphics.as_deref(), false)
        });
        if let Some(made) = made {
            KEPT_FOR_DRAWS.fetch_add(1, Ordering::Relaxed);
            let _ = p.made.set(Some(made));
            p.maker_tid.store(0, Ordering::Release);
            p.completion.notify();
            self.kept += 1;
            if self.kept.is_power_of_two() {
                tracing::info!(
                    kept = self.kept,
                    blob_bytes = BLOB_BYTES - self.remaining,
                    "pipelines: hydrated cached graphics"
                );
            }
        } else {
            {
                let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                if p.asked.load(Ordering::Relaxed) == u64::MAX {
                    p.maker_tid.store(0, Ordering::Release);
                    p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
                    self.next = Instant::now() + GAP;
                    return;
                }
            }
            // A foreground draw won the race before release; complete the claimed
            // pipeline normally so it cannot wait on an abandoned `MAKING` state.
            p.make();
            p.maker_tid.store(0, Ordering::Release);
        }
        self.next = Instant::now() + GAP;
    }
}

/// Runs one idle hydration step under `BUSY` and `maker_tid` with panic safety.
/// Never calls `finished(p)` because [`Pass::claim`] never increments `WAITING`.
pub(super) fn run_hydrate(pass: &mut Pass, p: &Pending) {
    struct Scope<'a>(&'a Pending);
    impl Drop for Scope<'_> {
        fn drop(&mut self) {
            self.0.maker_tid.store(0, Ordering::Release);
            BUSY.fetch_sub(1, Ordering::Relaxed);
        }
    }
    // SAFETY: plain Win32 query of current thread ID.
    let tid = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
    p.maker_tid.store(tid, Ordering::Release);
    BUSY.fetch_add(1, Ordering::Relaxed);
    let _scope = Scope(p);
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pass.make(p))) {
        let msg = panic_message(payload);
        tracing::error!("pipeline: idle hydration panicked and was skipped: {msg}");
        {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if p.made.get().is_none() {
                p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            }
        }
        p.completion.notify();
        pass.postpone();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit_pressure::CommitPressure;

    #[test]
    fn idle_hydration_respects_switch_ram_and_memory_floor() {
        assert!(!enabled(Some(16), None));
        assert!(!enabled(Some(29), None));
        assert!(!enabled(Some(29), Some("1")));
        assert!(enabled(Some(30), None));
        assert!(enabled(Some(31), None));
        assert!(enabled(Some(32), None));
        assert!(enabled(Some(32), Some("1")));
        assert!(enabled(Some(64), None));
        assert!(enabled(Some(33), Some("1")));
        assert!(!enabled(Some(32), Some("0")));
        assert!(!enabled(Some(64), Some("0")));
        assert!(!enabled(Some(64), Some(" OFF ")));
        assert!(!enabled(Some(64), Some("false")));
        assert!(!enabled(Some(64), Some("no")));
        assert!(!enabled(None, Some("1")));

        assert!(enough_room(Some((LOW_COMMIT, MIN_AVAIL_PHYS)), CommitPressure::Normal, Some(MIN_AVAIL_VRAM)));
        assert!(!enough_room(Some((LOW_COMMIT - 1, MIN_AVAIL_PHYS)), CommitPressure::Normal, Some(MIN_AVAIL_VRAM)));
        assert!(!enough_room(Some((LOW_COMMIT, MIN_AVAIL_PHYS - 1)), CommitPressure::Normal, Some(MIN_AVAIL_VRAM)));
        assert!(!enough_room(Some((LOW_COMMIT, MIN_AVAIL_PHYS)), CommitPressure::Tight, Some(MIN_AVAIL_VRAM)));
        assert!(!enough_room(Some((LOW_COMMIT, MIN_AVAIL_PHYS)), CommitPressure::Normal, Some(MIN_AVAIL_VRAM - 1)));
        assert!(!enough_room(Some((LOW_COMMIT, MIN_AVAIL_PHYS)), CommitPressure::Normal, None));
        assert!(!enough_room(None, CommitPressure::Normal, Some(MIN_AVAIL_VRAM)));
    }
}
