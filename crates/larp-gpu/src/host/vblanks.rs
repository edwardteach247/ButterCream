//! Whole-refresh native `SyncInterval` (`2..=4`) VSync divisor pacing and
//! bounded flip-queue draining (`MOST_AHEAD = 1`), ported from
//! `57-larp-more-better af6892c`.
//!
//! Only engages when VSync is active (`base_sync != 0`), tearing is NOT
//! requested, no frame generator (XeFG, DLSS-G/Streamline, FSR-FG, Skodar) is
//! active, and a bounded FPS cap cleanly divides the exact display refresh
//! rate by `2..=4` (within 0.5% tolerance).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::pacing::Refresh;

const NS_PER_S: u128 = 1_000_000_000;
const MOST_VBLANKS: u128 = 4;
const TOLERANCE_ONE_IN: u128 = 200;
#[cfg_attr(not(test), allow(dead_code))]
const HOLD_LEAD_PER_MILLE: u128 = 1;
const MOST_AHEAD: u32 = 1;
const MOST_QUEUED: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Presenting {
    pub vsync: bool,
    pub tearing: bool,
    pub generating: bool,
    pub warping: bool,
    pub cap_pacing: bool,
}

impl Presenting {
    fn engaged(self) -> bool {
        self.vsync && !self.tearing && !self.generating && !self.warping && self.cap_pacing
    }
}

fn per_frame(refresh: Refresh, interval: Duration) -> u32 {
    if refresh.den == 0 || refresh.num <= refresh.den {
        return 1;
    }
    let frame = u128::from(refresh.num) * interval.as_nanos();
    let vblank = u128::from(refresh.den) * NS_PER_S;
    let vblanks = (frame + vblank / 2) / vblank;
    if !(2..=MOST_VBLANKS).contains(&vblanks)
        || frame.abs_diff(vblanks * vblank) * TOLERANCE_ONE_IN > vblanks * vblank
    {
        return 1;
    }
    vblanks as u32
}

/// Target clock period leading `vblanks` refreshes by 0.1% (for follow-up
/// wiring into `frame::hold_to_vblanks`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn hold_period(refresh: Refresh, vblanks: u32) -> Duration {
    let ns =
        u128::from(vblanks) * u128::from(refresh.den) * NS_PER_S * (1000 - HOLD_LEAD_PER_MILLE)
            / (u128::from(refresh.num.max(1)) * 1000);
    Duration::from_nanos(u64::try_from(ns).unwrap_or(u64::MAX))
}

pub(super) fn held(
    presenting: Presenting,
    refresh: impl FnOnce() -> Option<Refresh>,
    interval: impl FnOnce() -> Duration,
) -> Option<(u32, Refresh)> {
    if !presenting.engaged() {
        return None;
    }
    let refresh = refresh()?;
    let vblanks = per_frame(refresh, interval());
    (vblanks > 1).then_some((vblanks, refresh))
}

#[inline]
pub(super) fn effective_sync(base: u32, vblanks: u32) -> u32 {
    base.saturating_mul(vblanks)
}

pub(super) fn drain_flips(
    vblanks: u32,
    mut queued: impl FnMut() -> Option<u32>,
    mut wait_vblank: impl FnMut() -> bool,
) -> u32 {
    let mut waited = 0;
    while vblanks > 1
        && waited < vblanks
        && queued().is_some_and(|flips| (MOST_AHEAD + 1..=MOST_QUEUED).contains(&flips))
        && wait_vblank()
    {
        waited += 1;
    }
    waited
}

pub(super) fn say(vblanks: u32, refresh: Option<Refresh>, interval: Duration) {
    static SAID: AtomicU32 = AtomicU32::new(1);
    if SAID.swap(vblanks, Relaxed) != vblanks {
        tracing::info!(
            sync_interval = vblanks,
            refresh_num = refresh.map_or(0, |r| r.num),
            refresh_den = refresh.map_or(0, |r| r.den),
            frame_interval_us = interval.as_micros() as u64,
            "presents: vsync holds each frame for {vblanks} refreshes"
        );
    }
}

// ---------------------------------------------------------------------------
// V6-E5: Closed-Loop JIT GPU-Tail Frame-Start Pacer (opt-in `LARP_JIT_PACER=1`)
// ---------------------------------------------------------------------------

const JIT_NS_PER_US: u64 = 1_000;
const JIT_NS_PER_MS: u64 = 1_000_000;
/// Default safety margin ahead of GPU frame N-1 completion (`1.5 ms`).
const JIT_DEFAULT_MARGIN_US: u64 = 1_500;
/// Strict hard cap on any single frame-start hold (`25 ms`): never deadlock or
/// stall longer than one heavy frame.
const JIT_HARD_MAX_HOLD_NS: u64 = 25 * JIT_NS_PER_MS;
/// Upper bound on total effective margin (`base + adaptive`, `15 ms`).
const JIT_MAX_TOTAL_MARGIN_NS: u64 = 15 * JIT_NS_PER_MS;
/// Upper bound on adaptive GPU variance/late-arrival backoff (`10 ms`).
const JIT_MAX_VAR_MARGIN_NS: u64 = 10 * JIT_NS_PER_MS;
/// Upper bound on upward CPU build deviation (`10 ms`).
const JIT_MAX_CPU_DEV_NS: u64 = 10 * JIT_NS_PER_MS;
/// Reject samples longer than `200 ms` (paused game, loading, alt-tab, TDR).
const JIT_MAX_SAMPLE_NS: u64 = 200 * JIT_NS_PER_MS;
/// Ignore coalesced multi-flight batch completion deltas shorter than `500 us`.
const JIT_MIN_FLIGHT_DT_NS: u64 = 500 * JIT_NS_PER_US;
/// Deadband (`100 us`) so sub-millisecond clock/poll noise does not count as a GPU bubble.
const JIT_LATE_DEADBAND_NS: u64 = 100 * JIT_NS_PER_US;
/// Bounded FIFO of submitted frames awaiting `presents_landed` completion.
const JIT_MAX_IN_FLIGHT: usize = 8;

/// Configuration for [`JitTailPacer`], read from `LARP_JIT_PACER` (default `0`)
/// and `LARP_JIT_PACER_MARGIN_US` (default `1500`, clamped `0..=15000`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JitPacerConfig {
    pub enabled: bool,
    pub base_margin_ns: u64,
    pub hard_cap_ns: u64,
}

impl Default for JitPacerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_margin_ns: JIT_DEFAULT_MARGIN_US * JIT_NS_PER_US,
            hard_cap_ns: JIT_HARD_MAX_HOLD_NS,
        }
    }
}

/// Read-only snapshot of [`JitTailPacer`] state for telemetry and A/B logging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct JitPacerSnapshot {
    pub enabled: bool,
    pub cpu_build_ns: u64,
    pub cpu_dev_ns: u64,
    pub gpu_frame_ns: u64,
    pub gpu_dev_ns: u64,
    pub variance_margin_ns: u64,
    pub effective_margin_ns: u64,
    pub last_hold_ns: u64,
    pub holds_issued: u64,
    pub total_hold_ns: u64,
    pub late_arrivals: u64,
}

/// Closed-loop JIT GPU-tail frame-start pacer.
///
/// Tracks:
/// - `T_cpu_build` asymmetric EWMA + p95-ish upward deviation (`fast attack, slow decay`)
/// - `T_gpu_frame(N-1)` asymmetric EWMA + upward variance margin + completion-anchored
///   GPU-free timestamp (`F_n = land_now_ns`, eliminating queue-lead positive feedback!)
/// - Closed-loop late-arrival detection whenever a held frame starts or submits after
///   the prior frame's GPU completion (causing a GPU bubble), widening `variance_margin_ns`
///   immediately (clamped) and decaying smoothly during steady frames.
///
/// Computes:
/// `hold_ns = max(0, T_gpu_remaining - (T_cpu_build + cpu_dev_ns + effective_margin_ns))`
/// clamped strictly to `min(gpu_frame_ns, hard_cap_ns, 25 ms)`.
#[derive(Clone, Debug)]
pub(crate) struct JitTailPacer {
    cfg: JitPacerConfig,
    cpu_build_ns: u64,
    cpu_dev_ns: u64,
    gpu_frame_ns: u64,
    gpu_dev_ns: u64,
    variance_margin_ns: u64,
    cpu_primed: bool,
    gpu_primed: bool,
    last_submit_ns: Option<u64>,
    last_clock_ns: u64,
    in_flight_submits: VecDeque<(u64, bool, bool)>,
    est_gpu_free_ns: Option<u64>,
    last_gpu_finish_ns: Option<u64>,
    current_frame_held: bool,
    late_reported_this_frame: bool,
    late_arrivals: u64,
    holds_issued: u64,
    total_hold_ns: u64,
    last_hold_ns: u64,
}

impl JitTailPacer {
    pub(crate) fn new(cfg: JitPacerConfig) -> Self {
        Self {
            cfg: JitPacerConfig {
                enabled: cfg.enabled,
                base_margin_ns: cfg.base_margin_ns.min(JIT_MAX_TOTAL_MARGIN_NS),
                hard_cap_ns: cfg.hard_cap_ns.min(JIT_HARD_MAX_HOLD_NS),
            },
            cpu_build_ns: 0,
            cpu_dev_ns: 0,
            gpu_frame_ns: 0,
            gpu_dev_ns: 0,
            variance_margin_ns: 0,
            cpu_primed: false,
            gpu_primed: false,
            last_submit_ns: None,
            last_clock_ns: 0,
            in_flight_submits: VecDeque::with_capacity(JIT_MAX_IN_FLIGHT),
            est_gpu_free_ns: None,
            last_gpu_finish_ns: None,
            current_frame_held: false,
            late_reported_this_frame: false,
            late_arrivals: 0,
            holds_issued: 0,
            total_hold_ns: 0,
            last_hold_ns: 0,
        }
    }

    #[inline]
    pub(crate) fn effective_margin_ns(&self) -> u64 {
        let adaptive = self.gpu_dev_ns.max(self.variance_margin_ns);
        self.cfg
            .base_margin_ns
            .saturating_add(adaptive)
            .min(JIT_MAX_TOTAL_MARGIN_NS)
    }

    /// Records the CPU build duration (frame start -> submit) in nanoseconds.
    /// Zero and `> 200 ms` samples (paused/loading/alt-tab) are ignored.
    pub(crate) fn observe_cpu_build(&mut self, sample_ns: u64) {
        if sample_ns == 0 || sample_ns > JIT_MAX_SAMPLE_NS {
            return;
        }
        if !self.cpu_primed {
            self.cpu_build_ns = sample_ns;
            self.cpu_dev_ns = 0;
            self.cpu_primed = true;
            return;
        }
        if sample_ns > self.cpu_build_ns {
            let diff = sample_ns - self.cpu_build_ns;
            // Fast attack on baseline CPU build time (alpha = 1/2).
            self.cpu_build_ns = self.cpu_build_ns.saturating_add(diff / 2);
            let target_dev = diff.min(JIT_MAX_CPU_DEV_NS);
            if target_dev > self.cpu_dev_ns {
                // Fast upward attack on p95-ish deviation (alpha = 3/4).
                let rise = target_dev - self.cpu_dev_ns;
                self.cpu_dev_ns = self
                    .cpu_dev_ns
                    .saturating_add(rise.saturating_mul(3).div_ceil(4))
                    .min(JIT_MAX_CPU_DEV_NS);
            } else {
                self.cpu_dev_ns = self
                    .cpu_dev_ns
                    .saturating_sub(self.cpu_dev_ns.saturating_sub(target_dev).div_ceil(32));
            }
        } else {
            let diff = self.cpu_build_ns - sample_ns;
            // Slow decay on both CPU baseline (1/16) and upward deviation (1/32).
            self.cpu_build_ns = self.cpu_build_ns.saturating_sub(diff.div_ceil(16));
            self.cpu_dev_ns = self.cpu_dev_ns.saturating_sub(self.cpu_dev_ns.div_ceil(32));
        }
    }

    /// Records the observed GPU execution duration of frame `N-1` in nanoseconds.
    /// Zero and `> 200 ms` samples (paused/loading/TDR) are ignored.
    pub(crate) fn observe_gpu_frame(&mut self, sample_ns: u64) {
        if sample_ns == 0 || sample_ns > JIT_MAX_SAMPLE_NS {
            return;
        }
        if !self.gpu_primed {
            self.gpu_frame_ns = sample_ns;
            self.gpu_dev_ns = 0;
            self.gpu_primed = true;
            return;
        }
        if sample_ns > self.gpu_frame_ns {
            let diff = sample_ns - self.gpu_frame_ns;
            // Moderate attack on GPU frame baseline (alpha = 1/4) so single-frame
            // spikes widen the safety margin without overshooting hold duration.
            self.gpu_frame_ns = self.gpu_frame_ns.saturating_add(diff / 4);
            let target_dev = diff.min(JIT_MAX_VAR_MARGIN_NS);
            if target_dev > self.gpu_dev_ns {
                // Fast upward attack on GPU variance margin (alpha = 3/4).
                let rise = target_dev - self.gpu_dev_ns;
                self.gpu_dev_ns = self
                    .gpu_dev_ns
                    .saturating_add(rise.saturating_mul(3).div_ceil(4))
                    .min(JIT_MAX_VAR_MARGIN_NS);
            } else {
                self.gpu_dev_ns = self
                    .gpu_dev_ns
                    .saturating_sub(self.gpu_dev_ns.saturating_sub(target_dev).div_ceil(32));
            }
        } else {
            let diff = self.gpu_frame_ns - sample_ns;
            // Gentle decay on baseline (1/8) and slow decay on variance margin (1/32).
            self.gpu_frame_ns = self.gpu_frame_ns.saturating_sub(diff.div_ceil(8));
            self.gpu_dev_ns = self.gpu_dev_ns.saturating_sub(self.gpu_dev_ns.div_ceil(32));
        }
        // Slow recovery of explicit late-arrival backoff (1/64 per valid frame).
        self.variance_margin_ns = self
            .variance_margin_ns
            .saturating_sub(self.variance_margin_ns.div_ceil(64));
    }

    /// Processes a queue-inclusive flight completion (`flight_ns = land_now_ns - submit_ns`)
    /// from `presents_landed`, recovering pure GPU duration via consecutive completion deltas
    /// (`F_n - F_{n-1}`) when queued and re-anchoring `est_gpu_free_ns` to eliminate drift.
    ///
    /// Returns `Some(lateness_ns)` when a held frame submitted after the prior frame's GPU
    /// completion (and was not already reported for that frame), so callers invoke
    /// `jit_pacer_observe_late_arrival` cleanly outside the mutex.
    pub(crate) fn observe_gpu_flight_at_returning_late(
        &mut self,
        land_now_ns: u64,
        flight_ns: u64,
    ) -> Option<u64> {
        if flight_ns == 0 || flight_ns > JIT_MAX_SAMPLE_NS {
            return None;
        }
        // Drop stale entries older than the sample rejection horizon so `in_flight_submits`
        // cannot drift if a landing callback was skipped across a pause or reset.
        while self
            .in_flight_submits
            .front()
            .is_some_and(|&(s_ns, _, _)| land_now_ns.saturating_sub(s_ns) > JIT_MAX_SAMPLE_NS)
        {
            self.in_flight_submits.pop_front();
        }
        let matched = self.in_flight_submits.pop_front();
        let fallback_submit_ns = land_now_ns.saturating_sub(flight_ns);
        let (submit_ns, was_held, already_reported) = match matched {
            Some((s_ns, held, reported)) if s_ns <= land_now_ns => (s_ns, held, reported),
            _ => (fallback_submit_ns, false, false),
        };
        let mut late_ns = None;
        match self.last_gpu_finish_ns {
            Some(prev_land_ns) if land_now_ns < prev_land_ns => {
                // Backward clock jump: drop anchor without corrupting EWMAs.
                self.last_gpu_finish_ns = None;
                self.est_gpu_free_ns = None;
                return None;
            }
            Some(prev_land_ns) => {
                let complete_dt = land_now_ns - prev_land_ns;
                if complete_dt < JIT_MIN_FLIGHT_DT_NS {
                    // Coalesced multi-flight drain in one `presents_landed` poll.
                    let in_flight = self.in_flight_submits.len() as u64;
                    self.est_gpu_free_ns =
                        Some(land_now_ns.saturating_add(in_flight.saturating_mul(self.gpu_frame_ns)));
                    return None;
                }
                if complete_dt > JIT_MAX_SAMPLE_NS {
                    self.last_gpu_finish_ns = Some(land_now_ns);
                    self.est_gpu_free_ns = None;
                    return None;
                }
                if submit_ns <= prev_land_ns {
                    // Frame arrived before prior GPU work finished: exact pure GPU duration.
                    self.observe_gpu_frame(complete_dt);
                } else {
                    // Real GPU bubble: frame arrived after prior GPU completion.
                    let gap = submit_ns - prev_land_ns;
                    if was_held && !already_reported && gap > JIT_LATE_DEADBAND_NS {
                        late_ns = Some(gap);
                    }
                    self.observe_gpu_frame(flight_ns);
                }
            }
            None => {
                self.observe_gpu_frame(flight_ns);
            }
        }
        self.last_gpu_finish_ns = Some(land_now_ns);
        let in_flight = self.in_flight_submits.len() as u64;
        self.est_gpu_free_ns =
            Some(land_now_ns.saturating_add(in_flight.saturating_mul(self.gpu_frame_ns)));
        late_ns
    }

    #[cfg(test)]
    pub(crate) fn observe_gpu_flight_at(&mut self, land_now_ns: u64, flight_ns: u64) {
        if let Some(late_ns) = self.observe_gpu_flight_at_returning_late(land_now_ns, flight_ns) {
            self.observe_late_arrival(late_ns);
        }
    }

    /// Backs off the safety margin upward when frame `N` arrives after GPU `N-1`
    /// already went idle (prevents `frame_ahead=0` starvation/hitch blowup).
    pub(crate) fn observe_late_arrival(&mut self, lateness_ns: u64) {
        self.late_arrivals = self.late_arrivals.saturating_add(1);
        let bump = lateness_ns.clamp(250 * JIT_NS_PER_US, 4 * JIT_NS_PER_MS);
        self.variance_margin_ns = self
            .variance_margin_ns
            .saturating_add(bump)
            .min(JIT_MAX_VAR_MARGIN_NS);
    }

    /// Records the monotonic submit timestamp (ns) of the just-submitted frame `N`.
    /// Clears `last_submit_ns` on backward clock jumps so the next hold is safely `0`.
    ///
    /// Returns `Some(lateness_ns)` when a held frame submitted past the anchored
    /// GPU-free estimate `est_gpu_free_ns` (immediate CPU-hitch bubble detection).
    pub(crate) fn note_submit_returning_late(&mut self, now_ns: u64) -> Option<u64> {
        if now_ns < self.last_clock_ns {
            self.last_submit_ns = None;
            self.est_gpu_free_ns = None;
            self.last_gpu_finish_ns = None;
            self.in_flight_submits.clear();
            self.current_frame_held = false;
            self.late_reported_this_frame = false;
            return None;
        }
        let was_held = self.current_frame_held;
        let mut reported = self.late_reported_this_frame;
        let mut late_ns = None;
        if let Some(prev_free) = self.est_gpu_free_ns {
            if self.gpu_primed && was_held && !reported && now_ns > prev_free {
                let gap = now_ns - prev_free;
                if gap > JIT_LATE_DEADBAND_NS && gap <= JIT_MAX_SAMPLE_NS {
                    late_ns = Some(gap);
                    reported = true;
                }
            }
            if self.last_gpu_finish_ns.is_some() && self.gpu_primed {
                let start_ns = prev_free.max(now_ns);
                self.est_gpu_free_ns = Some(start_ns.saturating_add(self.gpu_frame_ns));
            }
        }
        if self.in_flight_submits.len() >= JIT_MAX_IN_FLIGHT {
            self.in_flight_submits.pop_front();
        }
        self.in_flight_submits.push_back((now_ns, was_held, reported));
        self.last_clock_ns = now_ns;
        self.last_submit_ns = Some(now_ns);
        self.current_frame_held = false;
        self.late_reported_this_frame = false;
        late_ns
    }

    #[cfg(test)]
    pub(crate) fn note_submit(&mut self, now_ns: u64) {
        if let Some(late_ns) = self.note_submit_returning_late(now_ns) {
            self.observe_late_arrival(late_ns);
        }
    }

    /// Clears in-flight submit and completion anchors across pauses/loading while
    /// keeping primed EWMAs warm for smooth resumption.
    pub(crate) fn reset_for_pause(&mut self) {
        self.last_submit_ns = None;
        self.last_hold_ns = 0;
        self.in_flight_submits.clear();
        self.est_gpu_free_ns = None;
        self.last_gpu_finish_ns = None;
        self.current_frame_held = false;
        self.late_reported_this_frame = false;
    }

    /// Pure frame-start hold calculation (ns) without mutating counters.
    ///
    /// `prev_gpu_progress_pm`: optional observed completion fraction of frame `N-1`
    /// in per-mille (`0..=1000`). Values `> 1000` clamp to `1000` (`0` hold).
    pub(crate) fn compute_hold_ns(
        &self,
        now_ns: u64,
        prev_gpu_completed: bool,
        prev_gpu_progress_pm: Option<u32>,
    ) -> u64 {
        if !self.cfg.enabled || prev_gpu_completed || !self.cpu_primed || !self.gpu_primed {
            return 0;
        }
        let Some(submit_ns) = self.last_submit_ns else {
            return 0;
        };
        if now_ns < submit_ns || now_ns < self.last_clock_ns {
            return 0;
        }
        let elapsed_ns = now_ns - submit_ns;
        let frame_cap = self
            .gpu_frame_ns
            .min(self.cfg.hard_cap_ns)
            .min(JIT_HARD_MAX_HOLD_NS);
        if frame_cap == 0 || elapsed_ns >= JIT_MAX_SAMPLE_NS {
            return 0;
        }
        let ewma_rem = match self.est_gpu_free_ns {
            Some(free_ns) if self.last_gpu_finish_ns.is_some() => free_ns.saturating_sub(now_ns),
            _ if elapsed_ns >= frame_cap => return 0,
            _ => self.gpu_frame_ns.saturating_sub(elapsed_ns),
        };
        if ewma_rem == 0 {
            return 0;
        }
        let remaining_ns = match prev_gpu_progress_pm {
            Some(pm) if pm >= 1000 => 0,
            Some(pm) if pm > 0 => {
                let prog_rem = self.gpu_frame_ns.saturating_mul(u64::from(1000 - pm)) / 1000;
                prog_rem.min(ewma_rem)
            }
            _ => ewma_rem,
        };
        let lead_needed_ns = self
            .cpu_build_ns
            .saturating_add(self.cpu_dev_ns)
            .saturating_add(self.effective_margin_ns());
        remaining_ns.saturating_sub(lead_needed_ns).min(frame_cap)
    }

    /// Computes frame-start hold duration (ns), updates clock/telemetry counters,
    /// and returns `Some(lateness_ns)` if a previously held frame let the GPU go idle
    /// before the next frame even began building.
    pub(crate) fn record_and_compute_hold_ns_returning_late(
        &mut self,
        now_ns: u64,
        prev_gpu_completed: bool,
        prev_gpu_progress_pm: Option<u32>,
    ) -> (u64, Option<u64>) {
        if now_ns < self.last_clock_ns {
            self.last_hold_ns = 0;
            self.current_frame_held = false;
            self.late_reported_this_frame = false;
            return (0, None);
        }
        let mut late_ns = None;
        if self.cfg.enabled && prev_gpu_completed && self.gpu_primed {
            // Detect a GPU-idle arrival after the prior frame was actively held.
            if let Some(&(_, true, false)) = self.in_flight_submits.back()
                && let Some(submit_ns) = self.last_submit_ns
                && now_ns >= submit_ns
            {
                let elapsed_ns = now_ns - submit_ns;
                if elapsed_ns <= JIT_MAX_SAMPLE_NS {
                    let lateness = if elapsed_ns > self.gpu_frame_ns {
                        elapsed_ns - self.gpu_frame_ns
                    } else {
                        // GPU finished earlier than EWMA predicted; it stays idle at
                        // least while the new frame builds on CPU.
                        self.cpu_build_ns.max(250 * JIT_NS_PER_US)
                    };
                    if let Some(last) = self.in_flight_submits.back_mut() {
                        last.2 = true;
                    }
                    late_ns = Some(lateness);
                }
            }
        }
        let hold_ns = self.compute_hold_ns(now_ns, prev_gpu_completed, prev_gpu_progress_pm);
        self.last_clock_ns = now_ns;
        self.last_hold_ns = hold_ns;
        self.current_frame_held = hold_ns > 0;
        self.late_reported_this_frame = false;
        if hold_ns > 0 {
            self.holds_issued = self.holds_issued.saturating_add(1);
            self.total_hold_ns = self.total_hold_ns.saturating_add(hold_ns);
        }
        (hold_ns, late_ns)
    }

    #[cfg(test)]
    pub(crate) fn record_and_compute_hold_ns(
        &mut self,
        now_ns: u64,
        prev_gpu_completed: bool,
        prev_gpu_progress_pm: Option<u32>,
    ) -> u64 {
        let (hold_ns, late_ns) = self.record_and_compute_hold_ns_returning_late(
            now_ns,
            prev_gpu_completed,
            prev_gpu_progress_pm,
        );
        if let Some(lateness) = late_ns {
            self.observe_late_arrival(lateness);
        }
        hold_ns
    }

    pub(crate) fn snapshot(&self) -> JitPacerSnapshot {
        JitPacerSnapshot {
            enabled: self.cfg.enabled,
            cpu_build_ns: self.cpu_build_ns,
            cpu_dev_ns: self.cpu_dev_ns,
            gpu_frame_ns: self.gpu_frame_ns,
            gpu_dev_ns: self.gpu_dev_ns,
            variance_margin_ns: self.variance_margin_ns,
            effective_margin_ns: self.effective_margin_ns(),
            last_hold_ns: self.last_hold_ns,
            holds_issued: self.holds_issued,
            total_hold_ns: self.total_hold_ns,
            late_arrivals: self.late_arrivals,
        }
    }
}

fn parse_jit_pacer_config(enabled_raw: Option<&str>, margin_us_raw: Option<&str>) -> JitPacerConfig {
    let enabled = matches!(
        enabled_raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true")
    );
    let max_margin_us = JIT_MAX_TOTAL_MARGIN_NS / JIT_NS_PER_US;
    let margin_us = margin_us_raw
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(JIT_DEFAULT_MARGIN_US, |us| us.min(max_margin_us));
    JitPacerConfig {
        enabled,
        base_margin_ns: margin_us.saturating_mul(JIT_NS_PER_US),
        hard_cap_ns: JIT_HARD_MAX_HOLD_NS,
    }
}

/// Cached `LARP_JIT_PACER` / `LARP_JIT_PACER_MARGIN_US` configuration (default OFF).
pub(crate) fn jit_pacer_config() -> JitPacerConfig {
    static CFG: OnceLock<JitPacerConfig> = OnceLock::new();
    *CFG.get_or_init(|| {
        let cfg = parse_jit_pacer_config(
            std::env::var("LARP_JIT_PACER").ok().as_deref(),
            std::env::var("LARP_JIT_PACER_MARGIN_US").ok().as_deref(),
        );
        if cfg.enabled {
            tracing::info!(
                margin_us = cfg.base_margin_ns / JIT_NS_PER_US,
                hard_cap_us = cfg.hard_cap_ns / JIT_NS_PER_US,
                "jit tail pacer (LARP_JIT_PACER=1): enabled"
            );
        }
        cfg
    })
}

#[inline]
pub(crate) fn jit_pacer_enabled() -> bool {
    jit_pacer_config().enabled
}

fn jit_pacer_state() -> &'static Mutex<JitTailPacer> {
    static STATE: OnceLock<Mutex<JitTailPacer>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(JitTailPacer::new(jit_pacer_config())))
}

/// Monotonic timestamp (ns) relative to first query for [`JitTailPacer`] callers.
pub(crate) fn jit_pacer_monotonic_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    u64::try_from(Instant::now().saturating_duration_since(epoch).as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn jit_pacer_note_submit(now_ns: u64) {
    if !jit_pacer_enabled() {
        return;
    }
    let late_ns = jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .note_submit_returning_late(now_ns);
    if let Some(lateness) = late_ns {
        jit_pacer_observe_late_arrival(lateness);
    }
}

pub(crate) fn jit_pacer_observe_cpu_build(duration_ns: u64) {
    if !jit_pacer_enabled() {
        return;
    }
    jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe_cpu_build(duration_ns);
}

pub(crate) fn jit_pacer_observe_gpu_frame(duration_ns: u64) {
    if !jit_pacer_enabled() {
        return;
    }
    let land_now_ns = jit_pacer_monotonic_ns();
    let late_ns = jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe_gpu_flight_at_returning_late(land_now_ns, duration_ns);
    if let Some(lateness) = late_ns {
        jit_pacer_observe_late_arrival(lateness);
    }
}

pub(crate) fn jit_pacer_observe_late_arrival(lateness_ns: u64) {
    if !jit_pacer_enabled() {
        return;
    }
    jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe_late_arrival(lateness_ns);
}

pub(crate) fn jit_pacer_hold_ns(
    now_ns: u64,
    prev_gpu_completed: bool,
    prev_gpu_progress_pm: Option<u32>,
) -> u64 {
    if !jit_pacer_enabled()
        || crate::pacing::current_effective_frame_ahead() == 0
        || crate::draw::infinite_gpu_sim() != crate::draw::InfiniteGpuSim::Off
    {
        return 0;
    }
    let (hold_ns, late_ns) = jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record_and_compute_hold_ns_returning_late(
            now_ns,
            prev_gpu_completed,
            prev_gpu_progress_pm,
        );
    if let Some(lateness) = late_ns {
        jit_pacer_observe_late_arrival(lateness);
    }
    hold_ns
}

pub(crate) fn jit_pacer_reset_for_pause() {
    if !jit_pacer_enabled() {
        return;
    }
    jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset_for_pause();
}

pub(crate) fn jit_pacer_snapshot() -> JitPacerSnapshot {
    if !jit_pacer_enabled() {
        return JitPacerSnapshot::default();
    }
    jit_pacer_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NTSC_60: Refresh = Refresh { num: 60_000, den: 1001 };

    fn fps(fps: u64) -> Duration {
        Duration::from_micros((1_000_000 + fps / 2) / fps)
    }

    fn on() -> Presenting {
        Presenting { vsync: true, tearing: false, generating: false, warping: false, cap_pacing: true }
    }

    fn vblanks(presenting: Presenting, refresh: Option<Refresh>, interval: Duration) -> u32 {
        held(presenting, || refresh, || interval).map_or(1, |(k, _)| k)
    }

    #[test]
    fn a_cap_that_divides_the_refresh_is_held_for_that_many_vblanks() {
        assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(30)), 2);
        assert_eq!(vblanks(on(), Some(NTSC_60), fps(30)), 2);
        assert_eq!(vblanks(on(), Some(Refresh::hz(120)), fps(60)), 2);
        assert_eq!(vblanks(on(), Some(Refresh::hz(120)), fps(40)), 3);
        assert_eq!(vblanks(on(), Some(Refresh::hz(120)), fps(30)), 4);
        assert_eq!(vblanks(on(), Some(Refresh { num: 120_000, den: 1001 }), fps(40)), 3);
    }

    #[test]
    fn a_cap_that_does_not_divide_the_refresh_keeps_one_vblank() {
        assert_eq!(vblanks(on(), Some(Refresh::hz(144)), fps(30)), 1);
        assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(45)), 1);
        assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(60)), 1);
        assert_eq!(vblanks(on(), Some(Refresh::hz(240)), fps(30)), 1);
        assert_eq!(vblanks(on(), Some(Refresh::hz(165)), fps(40)), 1);
        assert_eq!(vblanks(on(), Some(Refresh::hz(60)), Duration::from_micros(34_000)), 1);
        assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(1000)), 1);
        assert_eq!(vblanks(on(), None, fps(30)), 1);
        assert_eq!(vblanks(on(), Some(Refresh { num: 60, den: 0 }), fps(30)), 1);
    }

    #[test]
    fn vsync_off_tearing_generation_warp_and_uncapped_never_read_display() {
        let off = [
            Presenting { vsync: false, ..on() },
            Presenting { tearing: true, ..on() },
            Presenting { generating: true, ..on() },
            Presenting { warping: true, ..on() },
            Presenting { cap_pacing: false, ..on() },
        ];
        for presenting in off {
            let read = held(
                presenting,
                || panic!("display read while {presenting:?}"),
                || panic!("clock read while {presenting:?}"),
            );
            assert_eq!(read, None, "{presenting:?}");
        }
    }

    #[test]
    fn the_hold_leads_the_vblanks_by_a_thousandth() {
        assert_eq!(hold_period(Refresh::hz(60), 2), Duration::from_nanos(33_300_000));
        assert_eq!(hold_period(Refresh::hz(120), 3), Duration::from_nanos(24_975_000));
        let ntsc = hold_period(NTSC_60, 2).as_nanos();
        assert!(ntsc < 33_366_667 && ntsc > 33_300_000, "{ntsc}");
    }

    #[test]
    fn draining_waits_a_vblank_at_a_time_and_never_past_its_hold() {
        let drained = |k: u32, counts: &[Option<u32>]| {
            let mut it = counts.iter().copied().chain(std::iter::repeat(Some(2)));
            drain_flips(k, || it.next().flatten(), || true)
        };
        assert_eq!(drained(2, &[Some(2), Some(2), Some(1)]), 2);
        assert_eq!(drained(4, &[Some(3), Some(2), Some(1)]), 2);
        assert_eq!(drained(2, &[Some(1)]), 0);
        assert_eq!(drained(2, &[Some(0)]), 0);
        assert_eq!(drained(2, &[]), 2);
        assert_eq!(drained(3, &[]), 3);
        assert_eq!(drained(2, &[None]), 0);
        assert_eq!(drained(2, &[Some(MOST_QUEUED + 1)]), 0);
        assert_eq!(drained(2, &[Some(u32::MAX)]), 0);
        assert_eq!(drain_flips(2, || Some(2), || false), 0);
        assert_eq!(
            drain_flips(
                1,
                || panic!("statistics read for one vblank"),
                || panic!("waited for one vblank"),
            ),
            0
        );
    }

    #[test]
    fn effective_sync_preserves_zero_and_multiplies_one() {
        assert_eq!(effective_sync(1, 2), 2);
        assert_eq!(effective_sync(1, 4), 4);
        assert_eq!(effective_sync(1, 1), 1);
        assert_eq!(effective_sync(0, 2), 0);
    }

    #[test]
    fn present_vblanks_keeps_fg_and_tearing_at_one() {
        use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING};
        assert_eq!(super::super::present_vblanks(0, 0, DXGI_PRESENT(0), false), 1);
        assert_eq!(super::super::present_vblanks(0, 1, DXGI_PRESENT_ALLOW_TEARING, false), 1);
        assert_eq!(super::super::present_vblanks(0, 1, DXGI_PRESENT(0), true), 1);
    }

    fn primed_pacer(gpu_us: u64, cpu_us: u64, margin_us: u64) -> JitTailPacer {
        let mut p = JitTailPacer::new(JitPacerConfig {
            enabled: true,
            base_margin_ns: margin_us * JIT_NS_PER_US,
            hard_cap_ns: JIT_HARD_MAX_HOLD_NS,
        });
        for _ in 0..32 {
            p.observe_gpu_frame(gpu_us * JIT_NS_PER_US);
            p.observe_cpu_build(cpu_us * JIT_NS_PER_US);
        }
        p
    }

    #[test]
    fn jit_pacer_45fps_gpu_bound_holds_15ms_and_collapses_gpu_latency() {
        let gpu_ns = 21_700 * JIT_NS_PER_US;
        let cpu_ns = 5_000 * JIT_NS_PER_US;
        let mut p = primed_pacer(21_700, 5_000, 1_500);
        let submit_t = 100 * JIT_NS_PER_MS;
        p.note_submit(submit_t);

        let hold = p.record_and_compute_hold_ns(submit_t, false, None);
        assert_eq!(hold, 15_200 * JIT_NS_PER_US);
        let predicted_gpu_latency = gpu_ns.saturating_sub(hold + cpu_ns);
        assert!(predicted_gpu_latency <= 2_000 * JIT_NS_PER_US, "{predicted_gpu_latency}");

        // Mid-frame GPU progress marker shortens remaining time immediately.
        let mid_hold = p.compute_hold_ns(submit_t, false, Some(500));
        assert_eq!(mid_hold, 4_350 * JIT_NS_PER_US);

        // Already-completed GPU frame never holds.
        assert_eq!(p.compute_hold_ns(submit_t, true, None), 0);
        let snap = p.snapshot();
        assert_eq!(snap.holds_issued, 1);
        assert_eq!(snap.total_hold_ns, hold);
    }

    #[test]
    fn jit_pacer_144fps_cpu_bound_holds_zero() {
        let mut p = primed_pacer(5_000, 6_500, 1_500);
        let submit_t = 50 * JIT_NS_PER_MS;
        p.note_submit(submit_t);

        assert_eq!(p.record_and_compute_hold_ns(submit_t, false, None), 0);
        assert_eq!(p.compute_hold_ns(submit_t + 2 * JIT_NS_PER_MS, false, None), 0);
        assert_eq!(p.compute_hold_ns(submit_t, false, Some(250)), 0);
        assert_eq!(p.snapshot().holds_issued, 0);
    }

    #[test]
    fn jit_pacer_45ms_explosion_spike_widens_margin_smoothly_without_oscillation() {
        let mut p = primed_pacer(21_700, 5_000, 1_500);
        let base_margin = p.effective_margin_ns();
        let mut t = 200 * JIT_NS_PER_MS;
        p.note_submit(t);
        let steady_hold = p.compute_hold_ns(t, false, None);
        assert_eq!(steady_hold, 15_200 * JIT_NS_PER_US);

        // Sudden 45 ms explosion spike widens safety margin and pulls hold below
        // 21.7 - 5.0 = 16.7 ms so an immediate drop back to 21.7 ms never starves.
        p.observe_gpu_frame(45 * JIT_NS_PER_MS);
        let spike_margin = p.effective_margin_ns();
        let spike_hold = p.compute_hold_ns(t, false, None);
        assert!(spike_margin > base_margin + 5 * JIT_NS_PER_MS, "{spike_margin}");
        assert!(spike_hold < 16_700 * JIT_NS_PER_US, "{spike_hold}");
        assert!(spike_hold <= JIT_HARD_MAX_HOLD_NS);

        let mut prev_margin = spike_margin;
        let mut prev_hold = spike_hold;
        for _ in 0..64 {
            t += 22 * JIT_NS_PER_MS;
            p.observe_gpu_frame(21_700 * JIT_NS_PER_US);
            p.observe_cpu_build(5_000 * JIT_NS_PER_US);
            p.note_submit(t);
            let margin = p.effective_margin_ns();
            let hold = p.compute_hold_ns(t, false, None);
            assert!(margin <= prev_margin, "margin must decay monotonically: {margin} > {prev_margin}");
            assert!(hold <= steady_hold, "hold must never overshoot steady target: {hold} > {steady_hold}");
            assert!(
                hold.abs_diff(prev_hold) <= 1_500 * JIT_NS_PER_US,
                "hold oscillated: {prev_hold} -> {hold}"
            );
            prev_margin = margin;
            prev_hold = hold;
        }
        assert!(prev_margin < spike_margin / 2, "margin must recover: {prev_margin} vs {spike_margin}");

        // Late arrival backs off margin immediately and stays capped.
        let before_late = p.effective_margin_ns();
        p.observe_late_arrival(2 * JIT_NS_PER_MS);
        assert!(p.effective_margin_ns() > before_late);
        assert_eq!(p.snapshot().late_arrivals, 1);
    }

    #[test]
    fn jit_pacer_clamps_zero_clock_jump_paused_game_and_parses_env() {
        assert_eq!(
            parse_jit_pacer_config(None, None),
            JitPacerConfig { enabled: false, base_margin_ns: 1_500_000, hard_cap_ns: JIT_HARD_MAX_HOLD_NS }
        );
        assert_eq!(
            parse_jit_pacer_config(Some("1"), Some("2000")),
            JitPacerConfig { enabled: true, base_margin_ns: 2_000_000, hard_cap_ns: JIT_HARD_MAX_HOLD_NS }
        );
        assert_eq!(
            parse_jit_pacer_config(Some("true"), Some("999999")),
            JitPacerConfig { enabled: true, base_margin_ns: JIT_MAX_TOTAL_MARGIN_NS, hard_cap_ns: JIT_HARD_MAX_HOLD_NS }
        );
        assert_eq!(
            parse_jit_pacer_config(Some("1"), Some("0")),
            JitPacerConfig { enabled: true, base_margin_ns: 0, hard_cap_ns: JIT_HARD_MAX_HOLD_NS }
        );
        assert_eq!(
            parse_jit_pacer_config(Some("off"), Some("bad")),
            JitPacerConfig { enabled: false, base_margin_ns: 1_500_000, hard_cap_ns: JIT_HARD_MAX_HOLD_NS }
        );

        // Disabled or unprimed never holds.
        let mut off = JitTailPacer::new(JitPacerConfig::default());
        off.observe_gpu_frame(21_700 * JIT_NS_PER_US);
        off.observe_cpu_build(5_000 * JIT_NS_PER_US);
        off.note_submit(1_000);
        assert_eq!(off.record_and_compute_hold_ns(1_000, false, None), 0);

        let mut p = JitTailPacer::new(JitPacerConfig { enabled: true, ..JitPacerConfig::default() });
        p.observe_gpu_frame(0);
        p.observe_cpu_build(0);
        assert_eq!(p.compute_hold_ns(0, false, None), 0);

        // Sustained 45 ms GPU with 1 ms CPU clamps strictly to 25 ms hard cap.
        let mut heavy = primed_pacer(45_000, 1_000, 0);
        let t = 500 * JIT_NS_PER_MS;
        heavy.note_submit(t);
        assert_eq!(heavy.record_and_compute_hold_ns(t, false, None), JIT_HARD_MAX_HOLD_NS);

        // Paused-game / alt-tab 5 s spikes and zero samples leave estimators untouched.
        let before = heavy.snapshot();
        heavy.observe_gpu_frame(0);
        heavy.observe_gpu_frame(5_000 * JIT_NS_PER_MS);
        heavy.observe_cpu_build(0);
        heavy.observe_cpu_build(5_000 * JIT_NS_PER_MS);
        assert_eq!(heavy.snapshot().gpu_frame_ns, before.gpu_frame_ns);
        assert_eq!(heavy.snapshot().cpu_build_ns, before.cpu_build_ns);

        // Backward clock jump and out-of-range progress clamp cleanly to 0.
        assert_eq!(heavy.record_and_compute_hold_ns(t - 1, false, None), 0);
        assert_eq!(heavy.compute_hold_ns(t, false, Some(u32::MAX)), 0);
        assert_eq!(heavy.compute_hold_ns(t + JIT_HARD_MAX_HOLD_NS, false, None), 0);
        heavy.note_submit(t - 10);
        assert_eq!(heavy.compute_hold_ns(t, false, None), 0);

        // Pause reset clears pending submit while preserving warm EWMAs.
        heavy.note_submit(t + 1);
        heavy.reset_for_pause();
        assert_eq!(heavy.compute_hold_ns(t + 1, false, None), 0);
        assert_eq!(heavy.snapshot().gpu_frame_ns, before.gpu_frame_ns);
    }

    struct SimSummary {
        steady_start_to_display_ratio: f64,
        steady_present_to_display_ratio: f64,
        steady_bubbles: u64,
        total_bubbles: u64,
        max_margin_ns: u64,
        end_margin_ns: u64,
        late_arrivals: u64,
    }

    /// Closed-loop discrete-event simulation matching `host.rs`'s exact call sequence:
    /// `wait_waitable_frame_start` (`record_and_compute_hold_ns`), CPU build,
    /// `larp-submit` (`observe_cpu_build` + `note_submit`), and async `presents_landed`
    /// (`observe_gpu_flight_at` with queue-inclusive `F_k - S_k`).
    fn simulate_closed_loop(
        p: &mut JitTailPacer,
        gpu_times_ns: &[u64],
        cpu_times_ns: &[u64],
        steady_start: usize,
    ) -> SimSummary {
        let mut gpu_free_ns: u64 = 0;
        let mut cpu_t_ns: u64 = 0;
        let mut in_flight: VecDeque<(u64, u64)> = VecDeque::new(); // (submit_ns, finish_ns)
        let mut sum_start_disp = 0f64;
        let mut sum_present_disp = 0f64;
        let mut sum_frame_t = 0f64;
        let mut steady_count = 0f64;
        let mut steady_bubbles = 0u64;
        let mut total_bubbles = 0u64;
        let mut max_margin_ns = 0u64;

        for i in 0..gpu_times_ns.len() {
            // Drain GPU flights that completed at or before frame start.
            while let Some(&(sub_ns, fin_ns)) = in_flight.front() {
                if fin_ns <= cpu_t_ns {
                    in_flight.pop_front();
                    p.observe_gpu_flight_at(fin_ns, fin_ns - sub_ns);
                } else {
                    break;
                }
            }
            let prev_gpu_completed = in_flight.is_empty();
            let hold_ns = p.record_and_compute_hold_ns(cpu_t_ns, prev_gpu_completed, None);
            let wake_ns = cpu_t_ns + hold_ns;

            // Drain any GPU flights that completed while the CPU slept during `hold_ns`.
            while let Some(&(sub_ns, fin_ns)) = in_flight.front() {
                if fin_ns <= wake_ns {
                    in_flight.pop_front();
                    p.observe_gpu_flight_at(fin_ns, fin_ns - sub_ns);
                } else {
                    break;
                }
            }

            let cpu_ns = cpu_times_ns[i];
            let submit_ns = wake_ns + cpu_ns;

            // Drain any GPU flights that completed during CPU recording.
            while let Some(&(sub_ns, fin_ns)) = in_flight.front() {
                if fin_ns <= submit_ns {
                    in_flight.pop_front();
                    p.observe_gpu_flight_at(fin_ns, fin_ns - sub_ns);
                } else {
                    break;
                }
            }

            p.observe_cpu_build(cpu_ns);
            p.note_submit(submit_ns);

            let gpu_ns = gpu_times_ns[i];
            let had_bubble = i > 0 && submit_ns > gpu_free_ns;
            if had_bubble {
                total_bubbles += 1;
            }
            let gpu_start_ns = gpu_free_ns.max(submit_ns);
            let gpu_finish_ns = gpu_start_ns + gpu_ns;
            gpu_free_ns = gpu_finish_ns;
            in_flight.push_back((submit_ns, gpu_finish_ns));

            // Keep `frame_ahead = 1` invariant (at most 2 frames on CPU+GPU; if 2 in flight,
            // next frame waits only after oldest finishes — waitable/backpressure bound).
            if in_flight.len() > 2 {
                let (sub_ns, fin_ns) = in_flight.pop_front().unwrap();
                p.observe_gpu_flight_at(fin_ns, fin_ns - sub_ns);
                cpu_t_ns = submit_ns.max(fin_ns);
            } else {
                cpu_t_ns = submit_ns;
            }

            let margin = p.effective_margin_ns();
            max_margin_ns = max_margin_ns.max(margin);
            if i >= steady_start {
                sum_start_disp += (gpu_finish_ns - wake_ns) as f64;
                sum_present_disp += (gpu_finish_ns - submit_ns) as f64;
                sum_frame_t += gpu_ns as f64;
                steady_count += 1.0;
                if had_bubble {
                    steady_bubbles += 1;
                }
            }
        }
        while let Some((sub_ns, fin_ns)) = in_flight.pop_front() {
            p.observe_gpu_flight_at(fin_ns, fin_ns - sub_ns);
        }
        let _ = steady_count;
        SimSummary {
            steady_start_to_display_ratio: sum_start_disp / sum_frame_t,
            steady_present_to_display_ratio: sum_present_disp / sum_frame_t,
            steady_bubbles,
            total_bubbles,
            max_margin_ns,
            end_margin_ns: p.effective_margin_ns(),
            late_arrivals: p.snapshot().late_arrivals,
        }
    }

    #[test]
    fn jit_pacer_sim_1440p_steady_low_latency_zero_bubbles() {
        let mut p = JitTailPacer::new(JitPacerConfig {
            enabled: true,
            base_margin_ns: 1_500 * JIT_NS_PER_US,
            hard_cap_ns: JIT_HARD_MAX_HOLD_NS,
        });
        let gpu = vec![24 * JIT_NS_PER_MS; 200];
        let cpu = vec![2_500 * JIT_NS_PER_US; 200];
        let s = simulate_closed_loop(&mut p, &gpu, &cpu, 40);
        // Steady 1440p: (24 + 2.5 + 1.5) / 24 = 1.167x start-to-display (< 1.25x!),
        // (24 + 1.5) / 24 = 1.063x present-to-display, 0 GPU bubbles, 0 late arrivals.
        assert!(
            s.steady_start_to_display_ratio < 1.25,
            "1440p start_to_display ratio too high: {:.3}",
            s.steady_start_to_display_ratio
        );
        assert!(
            s.steady_present_to_display_ratio < 1.15,
            "1440p present_to_display ratio too high: {:.3}",
            s.steady_present_to_display_ratio
        );
        assert_eq!(s.total_bubbles, 0, "unexpected GPU bubbles in steady 1440p");
        assert_eq!(s.steady_bubbles, 0);
        assert_eq!(s.late_arrivals, 0);
        assert_eq!(s.end_margin_ns, 1_500 * JIT_NS_PER_US);
    }

    #[test]
    fn jit_pacer_sim_maxfps_steady_low_latency_zero_drops() {
        let mut p = JitTailPacer::new(JitPacerConfig {
            enabled: true,
            base_margin_ns: 1_500 * JIT_NS_PER_US,
            hard_cap_ns: JIT_HARD_MAX_HOLD_NS,
        });
        let gpu = vec![10 * JIT_NS_PER_MS; 200];
        let cpu = vec![4 * JIT_NS_PER_MS; 200];
        let s = simulate_closed_loop(&mut p, &gpu, &cpu, 40);
        // Steady maxfps: present-to-display (queue wait + GPU exec) = (10 + 1.5)/10 = 1.15x (< 1.20x!),
        // 0 GPU bubbles / 0 drops. (Causal start-to-display floor is (10 + 4)/10 = 1.40x, so ~1.55x.)
        assert!(
            s.steady_present_to_display_ratio < 1.20,
            "maxfps present_to_display ratio too high: {:.3}",
            s.steady_present_to_display_ratio
        );
        assert!(
            s.steady_start_to_display_ratio < 1.65,
            "maxfps start_to_display ratio regressed above causal target: {:.3}",
            s.steady_start_to_display_ratio
        );
        assert_eq!(s.total_bubbles, 0, "unexpected GPU bubbles/drops in steady maxfps");
        assert_eq!(s.late_arrivals, 0);
    }

    #[test]
    fn jit_pacer_sim_cpu_explosion_hitches_widen_absorb_and_decay() {
        let mut p = JitTailPacer::new(JitPacerConfig {
            enabled: true,
            base_margin_ns: 1_500 * JIT_NS_PER_US,
            hard_cap_ns: JIT_HARD_MAX_HOLD_NS,
        });
        let gpu = vec![24 * JIT_NS_PER_MS; 260];
        let mut cpu = vec![2_500 * JIT_NS_PER_US; 260];
        // Inject a sudden +14 ms CPU explosion hitch burst (frames 60..=62).
        cpu[60] = 16_500 * JIT_NS_PER_US;
        cpu[61] = 16_500 * JIT_NS_PER_US;
        cpu[62] = 16_500 * JIT_NS_PER_US;

        let s = simulate_closed_loop(&mut p, &gpu, &cpu, 210);
        // The first hitch triggers immediate late-arrival backoff, widening margin strongly;
        // subsequent spikes in the burst are absorbed cleanly (only 1 bubble, never 3);
        // after ~150 steady frames the margin smoothly decays back down near base 1.5 ms.
        assert!(s.late_arrivals >= 1, "late arrival detector did not fire on +14 ms hitch");
        assert!(
            s.max_margin_ns >= 5 * JIT_NS_PER_MS,
            "margin did not widen on hitch: {}",
            s.max_margin_ns
        );
        assert_eq!(
            s.total_bubbles, 1,
            "follow-up +14 ms explosion spikes should have been absorbed (bubbles={})",
            s.total_bubbles
        );
        assert_eq!(s.steady_bubbles, 0);
        assert!(
            s.end_margin_ns < 2_500 * JIT_NS_PER_US,
            "margin failed to decay after steady recovery: {}",
            s.end_margin_ns
        );
        assert!(
            s.steady_start_to_display_ratio < 1.25,
            "DisplayLatency failed to recover: {:.3}",
            s.steady_start_to_display_ratio
        );
    }
}
