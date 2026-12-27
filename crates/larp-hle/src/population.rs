//! Live crowd/traffic population scaling (`larp_game::hooks::Population`,
//! `larpcity` #2563 / `skuza-oss/vodka`, GPL-3.0-or-later) for reducing
//! dense-scene CPU and draw overhead.
//!
//! Population density getters in the title return a `f32` multiplier in `xmm0`.
//! Multiplying those return values live scales ambient pedestrian counts,
//! scenario peds, active traffic vehicles, and parked vehicles without waiting
//! for a restart or modifying assets. Locked to `1.0` during `LARP_BENCH`
//! tours unless explicitly overridden via env so saved `settings.ini` values
//! never skew deterministic benchmarks.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const MAX_DENSITY_SCALE: f32 = 1.5;

fn bench_locked(env_key: &str) -> bool {
    std::env::var_os("LARP_BENCH").is_some_and(|v| !v.is_empty())
        && std::env::var_os(env_key).is_none_or(|v| v.is_empty())
}

struct HookTargets {
    crowd_cap: &'static AtomicU32,
    crowd: &'static AtomicU32,
    traffic: &'static AtomicU32,
}

struct PopulationState {
    crowd_scale_bits: AtomicU32,
    crowd_cap_scale_bits: AtomicU32,
    traffic_scale_bits: AtomicU32,
    crowd_hooked: AtomicBool,
    traffic_hooked: AtomicBool,
    targets: OnceLock<HookTargets>,
}

static STATE: PopulationState = PopulationState::new();

fn clamp_scale(scale: Option<f32>) -> f32 {
    match scale {
        Some(v) if v.is_finite() => v.clamp(0.0, MAX_DENSITY_SCALE),
        _ => 1.0,
    }
}

impl PopulationState {
    const fn new() -> Self {
        Self {
            crowd_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            crowd_cap_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            traffic_scale_bits: AtomicU32::new(1.0_f32.to_bits()),
            crowd_hooked: AtomicBool::new(false),
            traffic_hooked: AtomicBool::new(false),
            targets: OnceLock::new(),
        }
    }

    fn set_hook_targets(
        &self,
        crowd_cap: &'static AtomicU32,
        crowd: &'static AtomicU32,
        traffic: &'static AtomicU32,
    ) {
        let _ = self.targets.set(HookTargets { crowd_cap, crowd, traffic });
        self.sync_targets();
    }

    fn mark_hooked(&self, crowd: bool, traffic: bool) {
        self.crowd_hooked.store(crowd, Ordering::Release);
        self.traffic_hooked.store(traffic, Ordering::Release);
        self.sync_targets();
    }

    /// Splits a combined `< 1.0` crowd ratio across the title's two multiplicative
    /// getters (`crowd_cap * crowd_density`) so requesting `0.5` yields ~50%
    /// effective pedestrians instead of `0.5 * 0.5 = 25%`. Values `>= 1.0` pass
    /// through unchanged (`crowd_cap` is already capped at `1.0`).
    ///
    /// Ported from `48-amer dd1af49` (`GPL-3.0-or-later`).
    /// Copyright (C) 2026 Moriz Brasco (AMER) — GPL-3.0 §7(b) notice preserved.
    #[inline]
    fn split_crowd_factor(combined: f32) -> f32 {
        if combined < 1.0 {
            combined.max(0.0).sqrt()
        } else {
            combined
        }
    }

    fn sync_targets(&self) {
        if let Some(t) = self.targets.get() {
            t.crowd_cap
                .store(Self::split_crowd_factor(self.effective_crowd_cap()).to_bits(), Ordering::Release);
            t.crowd
                .store(Self::split_crowd_factor(self.effective_crowd()).to_bits(), Ordering::Release);
            t.traffic.store(self.effective_traffic().to_bits(), Ordering::Release);
        }
    }

    fn set_crowd(&self, scale: Option<f32>) {
        let s = if bench_locked("LARP_CROWD_DENSITY") { 1.0 } else { clamp_scale(scale) };
        let cap = s.min(1.0).to_bits();
        let dens = s.to_bits();
        self.crowd_cap_scale_bits.store(cap, Ordering::Release);
        self.crowd_scale_bits.store(dens, Ordering::Release);
        self.sync_targets();
    }

    fn crowd(&self) -> f32 {
        f32::from_bits(self.crowd_scale_bits.load(Ordering::Acquire))
    }

    fn crowd_cap(&self) -> f32 {
        f32::from_bits(self.crowd_cap_scale_bits.load(Ordering::Acquire))
    }

    fn is_crowd_hooked(&self) -> bool {
        self.crowd_hooked.load(Ordering::Acquire)
    }

    fn effective_crowd(&self) -> f32 {
        if self.is_crowd_hooked() { self.crowd() } else { 1.0 }
    }

    fn effective_crowd_cap(&self) -> f32 {
        if self.is_crowd_hooked() { self.crowd_cap() } else { 1.0 }
    }

    fn set_traffic(&self, scale: Option<f32>) {
        let s = if bench_locked("LARP_TRAFFIC_DENSITY") { 1.0 } else { clamp_scale(scale) };
        self.traffic_scale_bits.store(s.to_bits(), Ordering::Release);
        self.sync_targets();
    }

    fn traffic(&self) -> f32 {
        f32::from_bits(self.traffic_scale_bits.load(Ordering::Acquire))
    }

    fn is_traffic_hooked(&self) -> bool {
        self.traffic_hooked.load(Ordering::Acquire)
    }

    fn effective_traffic(&self) -> f32 {
        if self.is_traffic_hooked() { self.traffic() } else { 1.0 }
    }

    fn crowd_status(&self) -> String {
        if self.is_crowd_hooked() {
            String::new()
        } else {
            "Crowd density hooks are unavailable for this build.".to_owned()
        }
    }

    fn traffic_status(&self) -> String {
        if self.is_traffic_hooked() {
            String::new()
        } else {
            "Traffic density hooks are unavailable for this build.".to_owned()
        }
    }
}

pub fn set_hook_targets(
    crowd_cap: &'static AtomicU32,
    crowd: &'static AtomicU32,
    traffic: &'static AtomicU32,
) {
    STATE.set_hook_targets(crowd_cap, crowd, traffic);
}

pub fn mark_hooked(crowd: bool, traffic: bool) {
    STATE.mark_hooked(crowd, traffic);
}

pub fn set_crowd(scale: Option<f32>) {
    STATE.set_crowd(scale);
}

pub fn crowd() -> f32 {
    STATE.crowd()
}

pub fn crowd_cap() -> f32 {
    STATE.crowd_cap()
}

pub fn set_traffic(scale: Option<f32>) {
    STATE.set_traffic(scale);
}

pub fn traffic() -> f32 {
    STATE.traffic()
}

pub fn crowd_status() -> String {
    STATE.crowd_status()
}

pub fn traffic_status() -> String {
    STATE.traffic_status()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowd_and_traffic_scales_clamp_safely() {
        set_crowd(None);
        assert_eq!(crowd(), 1.0);
        assert_eq!(crowd_cap(), 1.0);
        set_crowd(Some(-0.5));
        assert_eq!(crowd(), 0.0);
        assert_eq!(crowd_cap(), 0.0);
        set_crowd(Some(2.5));
        assert_eq!(crowd(), 1.5);
        assert_eq!(crowd_cap(), 1.0);
        set_crowd(Some(f32::NAN));
        assert_eq!(crowd(), 1.0);

        set_traffic(None);
        assert_eq!(traffic(), 1.0);
        set_traffic(Some(-1.0));
        assert_eq!(traffic(), 0.0);
        set_traffic(Some(3.0));
        assert_eq!(traffic(), 1.5);
        set_traffic(Some(f32::INFINITY));
        assert_eq!(traffic(), 1.0);

        set_crowd(None);
        set_traffic(None);
    }

    #[test]
    fn partial_hook_readiness_locks_failed_group_scales() {
        static TEST_CROWD_CAP: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
        static TEST_CROWD: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
        static TEST_TRAFFIC: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());

        let state = PopulationState::new();
        let bits = |a: &AtomicU32| f32::from_bits(a.load(Ordering::Acquire));

        state.set_crowd(Some(0.4));
        state.set_traffic(Some(0.6));
        state.set_hook_targets(&TEST_CROWD_CAP, &TEST_CROWD, &TEST_TRAFFIC);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert_eq!(bits(&TEST_TRAFFIC), 1.0);

        state.mark_hooked(false, true);
        assert_eq!(bits(&TEST_CROWD_CAP), 1.0);
        assert_eq!(bits(&TEST_CROWD), 1.0);
        assert!((bits(&TEST_TRAFFIC) - 0.6).abs() < 1e-6);

        state.mark_hooked(true, true);
        let root_04 = 0.4_f32.sqrt();
        assert!((bits(&TEST_CROWD_CAP) - root_04).abs() < 1e-6);
        assert!((bits(&TEST_CROWD) - root_04).abs() < 1e-6);
        assert!((bits(&TEST_CROWD_CAP) * bits(&TEST_CROWD) - 0.4).abs() < 1e-5);
        assert!((bits(&TEST_TRAFFIC) - 0.6).abs() < 1e-6);

        // Scales >= 1.0 leave crowd_cap at 1.0 and pass crowd through linearly.
        state.set_crowd(Some(1.5));
        assert!((bits(&TEST_CROWD_CAP) - 1.0).abs() < 1e-6);
        assert!((bits(&TEST_CROWD) - 1.5).abs() < 1e-6);
    }
}
