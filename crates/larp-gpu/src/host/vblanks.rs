//! Whole-refresh native `SyncInterval` (`2..=4`) VSync divisor pacing and
//! bounded flip-queue draining (`MOST_AHEAD = 1`), ported from
//! `57-larp-more-better af6892c`.
//!
//! Only engages when VSync is active (`base_sync != 0`), tearing is NOT
//! requested, no frame generator (XeFG, DLSS-G/Streamline, FSR-FG, Skodar) is
//! active, and a bounded FPS cap cleanly divides the exact display refresh
//! rate by `2..=4` (within 0.5% tolerance).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Duration;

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
}
