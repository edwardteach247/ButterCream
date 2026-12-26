//! Clean-room deterministic route recorder and playback harness (`NS3-6.1`,
//! behavior matching `L14-leotux` `9f15edd..aad12d20` spec without touching
//! `larp-game` or title memory in offline tests).
//!
//! Pure rules implemented and unit-tested here:
//! - Jump-wait sites: any consecutive recorded step whose 3D ped displacement
//!   exceeds [`WAIT_JUMP_M`] (`50 m`, vehicle transitions included) yields to
//!   the title's own transition (adopt within `30 m` / `30 s`, `10 s` timeout).
//! - Regime-aware re-sync thresholds: [`VEHICLE_RESYNC_ERROR_M`] (`100 m`) in a
//!   vehicle (one bounded re-sync per divergence episode, re-armed below the
//!   threshold) and [`FOOT_RESYNC_ERROR_M`] (`15 m`) on foot.
//! - Dead/missing vehicles transition cleanly to [`Seat::Unresolved`] without
//!   panicking or looping indefinitely.
//! - Traffic clearing mode (`LARP_SCRIPT_ROUTE_TRAFFIC`: `off` / `density` /
//!   default `moving`) keeps moving-only lane deferral bounded to [`LANE_AHEAD_M`]
//!   (`20 m`) and clamps scout indices to the truncated corridor length.

#![allow(dead_code)]

/// Consecutive recorded displacement above this (m) triggers a jump-wait site.
pub const WAIT_JUMP_M: f32 = 50.0;
/// Radius (m) within which an actual pose adopts a recorded post-jump pose.
pub const WAIT_MATCH_RADIUS_M: f32 = 30.0;
/// Recorded lookahead window (s) searched while waiting after a jump.
pub const WAIT_WINDOW_S: f64 = 30.0;
/// Wall-clock timeout (s) before falling back from waiting to a recorded teleport.
pub const WAIT_TIMEOUT_S: f64 = 10.0;
/// In-vehicle divergence threshold (m) before a bounded re-sync fires.
pub const VEHICLE_RESYNC_ERROR_M: f32 = 100.0;
/// On-foot divergence threshold (m) before a bounded re-sync fires.
pub const FOOT_RESYNC_ERROR_M: f32 = 15.0;
/// Maximum re-sync corrections permitted per playback run.
pub const RESYNC_LIMIT: u32 = 50;
/// Minimum speed (m/s) for an ambient vehicle to count as moving.
pub const MOVING_MPS: f32 = 1.0;
/// Small corridor ahead (m) cleared in `Traffic::Moving` mode while in a vehicle.
pub const LANE_AHEAD_M: f32 = 20.0;
/// Default max retries before marking a missing/dead vehicle seat unresolved.
pub const SEAT_RETRY_LIMIT: u32 = 60;

/// CSV schema written and read by the deterministic route harness.
pub const CSV_HEADER: &str = "seconds,x,y,z,heading_deg,speed_mps,in_vehicle,buttons";

/// Traffic-clearing mode controlled by `LARP_SCRIPT_ROUTE_TRAFFIC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Traffic {
    Off,
    Density,
    #[default]
    Moving,
}

impl Traffic {
    pub fn from_word(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" => Some(Self::Off),
            "density" => Some(Self::Density),
            "moving" => Some(Self::Moving),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("LARP_SCRIPT_ROUTE_TRAFFIC")
            .ok()
            .and_then(|v| Self::from_word(&v))
            .unwrap_or_default()
    }

    pub const fn clears_density(self) -> bool {
        matches!(self, Self::Density | Self::Moving)
    }

    pub const fn clears_lane(self) -> bool {
        matches!(self, Self::Moving)
    }
}

/// Vehicle occupancy resolution for playback ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seat {
    OnFoot,
    Seated(u64),
    /// Assigned when a recorded/spawned vehicle is dead, destroyed, or unreachable
    /// past [`SEAT_RETRY_LIMIT`].
    Unresolved,
}

/// Resolves seat state without looping endlessly on dead/missing cars.
pub fn resolve_seat(
    want_vehicle: bool,
    vehicle_alive: bool,
    vehicle_handle: Option<u64>,
    retries: u32,
) -> Seat {
    if !want_vehicle {
        return Seat::OnFoot;
    }
    if let Some(handle) = vehicle_handle.filter(|_| vehicle_alive) {
        return Seat::Seated(handle);
    }
    if retries >= SEAT_RETRY_LIMIT || !vehicle_alive {
        Seat::Unresolved
    } else {
        Seat::OnFoot
    }
}

/// One recorded waypoint row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    pub seconds: f64,
    pub pos: [f32; 3],
    pub heading_deg: f32,
    pub speed_mps: f32,
    pub in_vehicle: bool,
    pub buttons: u32,
}

impl Sample {
    pub fn distance_to(self, other: [f32; 3]) -> f32 {
        distance_3d(self.pos, other)
    }
}

/// Corridor point projected along the upcoming route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorridorPoint {
    pub pos: [f32; 3],
}

/// Straight-line 3D Euclidean distance (meters).
#[inline]
pub fn distance_3d(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Returns true if an ambient vehicle velocity magnitude exceeds [`MOVING_MPS`].
#[inline]
pub fn is_moving(velocity: [f32; 3]) -> bool {
    let v2 = velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2];
    v2.sqrt() > MOVING_MPS
}

/// Whether `mode` may defer an ambient vehicle candidate at `gap_m` ahead.
pub fn lane_may_defer(mode: Traffic, in_vehicle: bool, velocity: [f32; 3], gap_m: f32) -> bool {
    mode.clears_lane() && in_vehicle && is_moving(velocity) && gap_m <= LANE_AHEAD_M
}

/// Truncates a corridor to points within [`LANE_AHEAD_M`] of its first point (keeping index 0).
pub fn corridor_ahead(points: &[CorridorPoint]) -> Vec<CorridorPoint> {
    let Some(first) = points.first().copied() else {
        return Vec::new();
    };
    points
        .iter()
        .copied()
        .filter(|p| distance_3d(first.pos, p.pos) <= LANE_AHEAD_M)
        .collect()
}

/// Clamped lane scout index so truncated `20 m` corridors never index out of bounds.
pub fn scout_goal(corridor_len: usize, desired_index: usize) -> Option<usize> {
    (corridor_len > 0).then(|| desired_index.min(corridor_len - 1))
}

/// Recorded jump site where displacement exceeds [`WAIT_JUMP_M`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpSite {
    pub index: usize,
    pub from_seconds: f64,
    pub to_seconds: f64,
    pub jump_m: f32,
}

/// Finds the first recorded jump strictly exceeding [`WAIT_JUMP_M`] at or after `from_index`.
pub fn next_wait_jump(samples: &[Sample], from_index: usize) -> Option<JumpSite> {
    let start = from_index.min(samples.len());
    for idx in start.saturating_add(1)..samples.len() {
        let prev = samples[idx - 1];
        let next = samples[idx];
        let jump_m = prev.distance_to(next.pos);
        if jump_m > WAIT_JUMP_M {
            return Some(JumpSite {
                index: idx,
                from_seconds: prev.seconds,
                to_seconds: next.seconds,
                jump_m,
            });
        }
    }
    None
}

/// Outcome of one jump-wait evaluation tick.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WaitStep {
    StillWaiting,
    Adopt { index: usize },
    TimeoutTeleport { index: usize },
}

/// Active jump-wait state machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Waiting {
    pub jump_index: usize,
    pub jump_seconds: f64,
    pub started_wall_s: f64,
}

impl Waiting {
    pub fn step(self, samples: &[Sample], actual_pos: [f32; 3], now_wall_s: f64) -> WaitStep {
        // Match wins over timeout so a frame landing right at 10 s still adopts smoothly.
        for (idx, s) in samples.iter().enumerate().skip(self.jump_index) {
            if s.seconds - self.jump_seconds > WAIT_WINDOW_S {
                break;
            }
            if s.distance_to(actual_pos) <= WAIT_MATCH_RADIUS_M {
                return WaitStep::Adopt { index: idx };
            }
        }
        if now_wall_s - self.started_wall_s >= WAIT_TIMEOUT_S {
            WaitStep::TimeoutTeleport {
                index: self.jump_index,
            }
        } else {
            WaitStep::StillWaiting
        }
    }
}

/// Regime-aware re-sync error threshold (`100 m` car, `15 m` foot).
#[inline]
pub const fn resync_threshold(in_vehicle: bool) -> f32 {
    if in_vehicle {
        VEHICLE_RESYNC_ERROR_M
    } else {
        FOOT_RESYNC_ERROR_M
    }
}

/// Bounded divergence tracker emitting at most one re-sync per vehicle divergence episode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resync {
    pub count: u32,
    episode_fired: bool,
}

impl Resync {
    pub const fn new() -> Self {
        Self {
            count: 0,
            episode_fired: false,
        }
    }

    /// Returns `true` when playback should snap to the recorded pose.
    pub fn update(&mut self, in_vehicle: bool, error_m: f32) -> bool {
        let limit = resync_threshold(in_vehicle);
        if error_m < limit {
            self.episode_fired = false;
            return false;
        }
        if self.count >= RESYNC_LIMIT {
            return false;
        }
        if in_vehicle && self.episode_fired {
            return false;
        }
        self.count += 1;
        if in_vehicle {
            self.episode_fired = true;
        }
        true
    }
}

/// Deterministic recorded route track with CSV parsing and interpolation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Track {
    pub samples: Vec<Sample>,
}

impl Track {
    pub fn from_csv(csv: &str) -> Result<Self, String> {
        let mut samples = Vec::new();
        for (line_no, raw) in csv.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') || line.eq_ignore_ascii_case(CSV_HEADER) {
                continue;
            }
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            if cols.len() < 8 {
                return Err(format!("route CSV line {}: expected 8 columns", line_no + 1));
            }
            let pf = |i: usize| -> Result<f32, String> {
                cols[i]
                    .parse::<f32>()
                    .map_err(|_| format!("route CSV line {}: bad float col {i}", line_no + 1))
            };
            let seconds = cols[0]
                .parse::<f64>()
                .map_err(|_| format!("route CSV line {}: bad timestamp", line_no + 1))?;
            let in_vehicle = matches!(cols[6], "1" | "true" | "yes");
            let buttons = cols[7]
                .strip_prefix("0x")
                .map_or_else(|| cols[7].parse::<u32>(), |h| u32::from_str_radix(h, 16))
                .map_err(|_| format!("route CSV line {}: bad buttons mask", line_no + 1))?;
            samples.push(Sample {
                seconds,
                pos: [pf(1)?, pf(2)?, pf(3)?],
                heading_deg: pf(4)?,
                speed_mps: pf(5)?,
                in_vehicle,
                buttons,
            });
        }
        Ok(Self { samples })
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(CSV_HEADER);
        out.push('\n');
        for s in &self.samples {
            out.push_str(&format!(
                "{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{},{:#x}\n",
                s.seconds,
                s.pos[0],
                s.pos[1],
                s.pos[2],
                s.heading_deg,
                s.speed_mps,
                u8::from(s.in_vehicle),
                s.buttons
            ));
        }
        out
    }

    /// Interpolates linearly between neighboring samples, using shortest-angle heading lerp.
    pub fn sample_at(&self, seconds: f64) -> Option<Sample> {
        let first = *self.samples.first()?;
        if seconds <= first.seconds {
            return Some(first);
        }
        let last = *self.samples.last()?;
        if seconds >= last.seconds {
            return Some(last);
        }
        let idx = self.samples.partition_point(|s| s.seconds <= seconds);
        let a = self.samples[idx - 1];
        let b = self.samples[idx];
        let span = (b.seconds - a.seconds).max(1e-6);
        let t = ((seconds - a.seconds) / span).clamp(0.0, 1.0) as f32;
        let lerp = |x: f32, y: f32| x + (y - x) * t;
        let dh = (b.heading_deg - a.heading_deg + 540.0).rem_euclid(360.0) - 180.0;
        Some(Sample {
            seconds,
            pos: [
                lerp(a.pos[0], b.pos[0]),
                lerp(a.pos[1], b.pos[1]),
                lerp(a.pos[2], b.pos[2]),
            ],
            heading_deg: (a.heading_deg + dh * t).rem_euclid(360.0),
            speed_mps: lerp(a.speed_mps, b.speed_mps),
            in_vehicle: if t < 1.0 { a.in_vehicle } else { b.in_vehicle },
            buttons: if t < 0.5 { a.buttons } else { b.buttons },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wp(seconds: f64, x: f32, y: f32, in_vehicle: bool) -> Sample {
        Sample {
            seconds,
            pos: [x, y, 0.0],
            heading_deg: 0.0,
            speed_mps: 10.0,
            in_vehicle,
            buttons: 0,
        }
    }

    #[test]
    fn jump_wait_triggers_only_above_50m_and_match_beats_timeout() {
        let samples = [wp(0.0, 0.0, 0.0, true), wp(1.0, 50.0, 0.0, true), wp(2.0, 130.0, 0.0, false)];
        let jump = next_wait_jump(&samples, 0).expect("80 m transition jump detected");
        assert_eq!(jump.index, 2);
        assert!((jump.jump_m - 80.0).abs() < 1e-4);

        let w = Waiting {
            jump_index: 2,
            jump_seconds: 2.0,
            started_wall_s: 10.0,
        };
        assert_eq!(w.step(&samples, [0.0, 0.0, 0.0], 15.0), WaitStep::StillWaiting);
        assert_eq!(
            w.step(&samples, [120.0, 0.0, 0.0], 99.0),
            WaitStep::Adopt { index: 2 }
        );
        assert_eq!(
            w.step(&samples, [0.0, 0.0, 0.0], 20.0),
            WaitStep::TimeoutTeleport { index: 2 }
        );
    }

    #[test]
    fn resync_uses_100m_car_episode_and_15m_foot() {
        assert_eq!(resync_threshold(true), 100.0);
        assert_eq!(resync_threshold(false), 15.0);
        let mut r = Resync::new();
        assert!(!r.update(true, 99.0));
        assert!(r.update(true, 105.0));
        assert!(!r.update(true, 120.0), "one vehicle re-sync per episode");
        assert!(!r.update(true, 40.0), "re-arms under threshold");
        assert!(r.update(true, 110.0));
        assert!(r.update(false, 20.0));
        assert_eq!(r.count, 3);
    }

    #[test]
    fn dead_car_resolves_to_unresolved_and_20m_corridor_clamps() {
        assert_eq!(resolve_seat(false, false, None, 0), Seat::OnFoot);
        assert_eq!(resolve_seat(true, true, Some(42), 0), Seat::Seated(42));
        assert_eq!(resolve_seat(true, false, Some(42), 0), Seat::Unresolved);
        assert_eq!(resolve_seat(true, true, None, SEAT_RETRY_LIMIT), Seat::Unresolved);

        assert_eq!(Traffic::from_word("moving"), Some(Traffic::Moving));
        assert!(lane_may_defer(Traffic::Moving, true, [2.0, 0.0, 0.0], 18.0));
        assert!(!lane_may_defer(Traffic::Moving, true, [0.5, 0.0, 0.0], 10.0));
        assert!(!lane_may_defer(Traffic::Moving, true, [5.0, 0.0, 0.0], 25.0));
        assert!(!lane_may_defer(Traffic::Density, true, [5.0, 0.0, 0.0], 5.0));

        let pts = [
            CorridorPoint { pos: [0.0, 0.0, 0.0] },
            CorridorPoint { pos: [12.0, 0.0, 0.0] },
            CorridorPoint { pos: [28.0, 0.0, 0.0] },
        ];
        let kept = corridor_ahead(&pts);
        assert_eq!(kept.len(), 2);
        assert_eq!(scout_goal(kept.len(), 25), Some(1));
        assert_eq!(scout_goal(0, 0), None);
    }

    #[test]
    fn csv_roundtrip_and_interpolation_work() {
        let mut t = Track::default();
        t.samples.push(Sample {
            seconds: 1.0,
            pos: [0.0, 0.0, 0.0],
            heading_deg: 350.0,
            speed_mps: 0.0,
            in_vehicle: true,
            buttons: 0x10,
        });
        t.samples.push(Sample {
            seconds: 3.0,
            pos: [20.0, 0.0, 0.0],
            heading_deg: 10.0,
            speed_mps: 10.0,
            in_vehicle: true,
            buttons: 0x20,
        });
        let csv = t.to_csv();
        let parsed = Track::from_csv(&csv).expect("valid csv");
        assert_eq!(parsed.samples.len(), 2);
        let mid = parsed.sample_at(2.0).expect("midpoint");
        assert!((mid.pos[0] - 10.0).abs() < 1e-4);
        assert!(mid.heading_deg.abs() < 1e-3 || (mid.heading_deg - 360.0).abs() < 1e-3);
    }
}
