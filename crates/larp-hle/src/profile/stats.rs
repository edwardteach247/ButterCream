//! A run of frame times summed up for a profile capture: the average rate,
//! the lows and the percentiles.
//!
//! - The average rate is the frames over their time (1000 over the mean
//!   frame time), not the mean of each frame's rate, which slow frames
//!   would weigh too little.
//! - A low is the mean time of the slowest hundredth (1% low) or
//!   thousandth (0.1% low) of the frames, at least one frame, given as the
//!   rate it makes: as the F9 panel computes its lows
//!   (`larp_gpu::overlay::perf`), so that the two agree.
//! - A percentile is by nearest rank: the time that `p`% of the frames
//!   are no longer than.

/// A run of frame times summed up ([`frame_stats`]). Times in
/// milliseconds; rates in frames a second.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct FrameStats {
    pub frames: usize,
    pub mean_ms: f64,
    pub fps: f64,
    pub low_1_ms: f64,
    pub low_01_ms: f64,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub p999_ms: f64,
    pub longest_ms: f64,
}

/// The rate a frame time makes (0 for none).
pub(crate) fn rate(ms: f64) -> f64 {
    if ms > 0.0 { 1000.0 / ms } else { 0.0 }
}

/// The `p`th percentile (0 to 100) of `sorted` (ascending), by nearest
/// rank; 0 for none.
pub(crate) fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    // (Less a hair: 99.9% of 1000 is rank 999, not the 1000 its rounding gives.)
    let rank = (p * sorted.len() as f64 / 100.0 - 1e-9).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// The mean of the slowest `share` of `sorted` (ascending), at least one
/// value; 0 for none.
pub(crate) fn low(sorted: &[f64], share: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let k = ((sorted.len() as f64 * share).ceil() as usize).clamp(1, sorted.len());
    sorted[sorted.len() - k..].iter().sum::<f64>() / k as f64
}

/// `times` (milliseconds, in any order) summed up.
pub(crate) fn frame_stats(times: &[f64]) -> FrameStats {
    let mut sorted: Vec<f64> = times.iter().copied().filter(|t| t.is_finite() && *t >= 0.0).collect();
    if sorted.is_empty() {
        return FrameStats::default();
    }
    sorted.sort_by(f64::total_cmp);
    let mean_ms = sorted.iter().sum::<f64>() / sorted.len() as f64;
    FrameStats {
        frames: sorted.len(),
        mean_ms,
        fps: rate(mean_ms),
        low_1_ms: low(&sorted, 0.01),
        low_01_ms: low(&sorted, 0.001),
        p50_ms: percentile(&sorted, 50.0),
        p90_ms: percentile(&sorted, 90.0),
        p95_ms: percentile(&sorted, 95.0),
        p99_ms: percentile(&sorted, 99.0),
        p999_ms: percentile(&sorted, 99.9),
        longest_ms: sorted[sorted.len() - 1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn percentiles_by_nearest_rank() {
        let sorted: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(percentile(&sorted, 50.0), 50.0);
        assert_eq!(percentile(&sorted, 90.0), 90.0);
        assert_eq!(percentile(&sorted, 99.0), 99.0);
        assert_eq!(percentile(&sorted, 99.9), 100.0);
        assert_eq!(percentile(&sorted, 100.0), 100.0);
        assert_eq!(percentile(&sorted, 0.0), 1.0);
        assert_eq!(percentile(&[7.0], 50.0), 7.0);
        assert_eq!(percentile(&[], 50.0), 0.0);
        // Rank 3 of 4: the third.
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 75.0), 3.0);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 76.0), 4.0);
    }

    #[test]
    fn lows_are_the_mean_of_the_slowest_frames() {
        // 1000 frames of 10 ms but the slowest ten: 20 to 29 ms.
        let mut times = vec![10.0; 990];
        times.extend((20..30).map(f64::from));
        let s = frame_stats(&times);
        assert_eq!(s.frames, 1000);
        // The slowest hundredth: the ten slow ones, 24.5 ms on average.
        assert!(close(s.low_1_ms, 24.5));
        // The slowest thousandth: one frame, the slowest.
        assert!(close(s.low_01_ms, 29.0));
        assert!(close(s.longest_ms, 29.0));
        assert!(close(s.p50_ms, 10.0));
        assert!(close(s.p99_ms, 10.0));
        // Rank 999 of 1000: the second slowest.
        assert!(close(s.p999_ms, 28.0));
        // A share of fewer than one frame takes one.
        assert!(close(low(&[1.0, 2.0, 3.0], 0.01), 3.0));
        assert_eq!(low(&[], 0.01), 0.0);
    }

    #[test]
    fn the_rate_is_frames_over_their_time() {
        // Three frames of 10 ms and one of 40: 4 frames in 70 ms.
        let s = frame_stats(&[10.0, 40.0, 10.0, 10.0]);
        assert!(close(s.mean_ms, 17.5));
        assert!(close(s.fps, 1000.0 / 17.5));
        assert!(close(rate(s.low_01_ms), 25.0));
        assert_eq!(frame_stats(&[]), FrameStats::default());
        assert_eq!(rate(0.0), 0.0);
        // What is not a time is left out.
        assert_eq!(frame_stats(&[f64::NAN, -1.0, 5.0]).frames, 1);
    }
}
