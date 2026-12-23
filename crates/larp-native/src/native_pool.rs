//! Pool (the billiards minigame) with the mouse and keyboard.
//!
//! The title reads the pool through these actions (found live, see `native_mouse_axes.tsv`):
//!
//! | action | pad source | used for |
//! |---|---|---|
//! | `INPUT_MINIGAME_POOL_ADJUST_AIM_LR` | right stick X | aim: a RATE (a held stick keeps turning the aim) |
//! | `INPUT_MINIGAME_POOL_SHOOT_UD` | left stick Y | the cue's stroke: the power meter follows the stick's pull (a position), a push forward through the centre is the shot |
//! | `INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR` / `_UD` | left stick X / Y | the cue ball's placement; the cue tip while Y is held |
//! | `INPUT_MINIGAME_POOL_SET_POWER` | RT | hold: the power meter swings up and down on its own; let go: the shot (not used, see below) |
//! | `INPUT_MINIGAME_POOL_SET_CUE_BALL_POSITION` | A | place the ball |
//! | `INPUT_MINIGAME_POOL_RESET_SPIN` | Y | hold with the stick to put the tip somewhere |
//!
//! This is the mouse's part while the aim button (right mouse) is held in pool; [`Pool::step`]
//! turns one frame of mouse counts and buttons into what the sources are fed.
//!
//! RT is never fed: it is a hold (the meter swings by itself, the stick is ignored meanwhile), any let go of it is
//! the shot, and its only cancel leaves the aim for about 2 s. The stick's Y sets the meter as a position instead
//! (pulled back +1: full; back to the centre: no shot; back then forward: the shot). So the left mouse swings the
//! stick's Y up and down itself (the auto swing, the meter follows it), letting go pushes the stick full forward
//! (the shot at the meter's power), and a mouse move up / down takes the stick over from where the swing had it
//! (the manual stroke), with nothing for the title to cancel.

use std::time::{Duration, Instant};

/// The aim is a RATE (a held right stick keeps turning it), and the title ignores a stick near its
/// centre, up to about this much: a frame's few mouse counts as the stick never got past that.
///
/// So the mouse's counts are a turn still to make ([`AIM_PER_COUNT`]), and the stick is held past the dead zone
/// until it is made: how far the mouse goes is how far the aim turns. (A least push held for a fixed time after
/// every count turned the aim as far for one count as for ten: each small correction went past the ball.)
pub const AIM_DEAD: f32 = 0.24;
/// The turn one count of a slow mouse is, in seconds of a full stick (the fine aim).
pub const AIM_PER_COUNT: f32 = 0.00036;
/// Up to the first speed (counts a second) a count is just that; from there it grows to [`AIM_FAST_GAIN`] times as
/// much at the second, so a quick move still gets across the table.
pub const AIM_FAST_FROM: f32 = 400.0;
pub const AIM_FAST_FULL: f32 = 1200.0;
pub const AIM_FAST_GAIN: f32 = 2.0;
/// How much of a frame's own speed enters the smoothed one.
pub const AIM_SMOOTH: f32 = 0.5;
/// The slowest and the fastest the aim is turned, as parts of a full stick past the dead zone. The slowest is
/// clear of the dead zone (a stick of 0.3); less than a frame of it is kept until there is more.
pub const AIM_MIN: f32 = 0.08;
pub const AIM_MAX: f32 = 0.75;
/// The turn still to make is spread over about this many seconds (evens out the mouse's uneven frames).
pub const AIM_SPREAD: f32 = 0.025;
/// At most this many seconds of the fastest turn are kept: the aim stops soon after a fast mouse does.
pub const AIM_LAG: f32 = 0.06;
/// Net mouse counts up or down (to and fro cancel out, sideways never counts) with the fire button held before the
/// automatic charge gives way to the manual stroke.
pub const MANUAL_BACK: f32 = 40.0;
/// Seconds the auto swing takes from no power to full (and as long back down).
pub const SWING_SECS: f32 = 1.0;
/// Mouse counts a full stick Y travel takes pulling back.
pub const STROKE_RANGE: f32 = 160.0;
/// Pushing forward moves the stick this many times as far as pulling back does per count: a push
/// that starts at a part pull still gets through the centre within a short, fast move.
pub const STROKE_FORWARD_GAIN: f32 = 1.6;
/// Pulled back this far, a fast push forward through the centre is the shot; before that it only unwinds the pull.
pub const STROKE_ARM: f32 = 0.1;
/// A push forward through the centre is only the shot when it is fast: counts a second (smoothed over
/// the last frames, see [`STROKE_RATE_SMOOTH`]). A slower push stops at the centre (no shot, like a stick let go).
pub const STROKE_SHOT_RATE: f32 = 600.0;
/// How much of a frame's own forward speed enters the smoothed one.
pub const STROKE_RATE_SMOOTH: f32 = 0.5;
/// The stick is held full forward this long at the shot, then back at the centre.
pub const SHOT_HOLD: Duration = Duration::from_millis(120);
/// The cue tip (live: the title eases its tip to the left stick as a POSITION, at a limited pace, while the
/// spin button is held, back to the centre when the stick is 0, and freezes it where it is the moment the
/// button goes up: a quick let go latched it short of where the mouse had put it, and feeding the stick on
/// after the let go moves nothing). So the mouse sets a position in the unit disc (counts / [`TIP_RANGE`])
/// that is fed as the stick, and the button is kept down for the title ([`Out::tip_hold`]) after the real
/// let go until the tip has got there (the pace modelled as [`TIP_EASE`], at most [`TIP_HOLD_MAX_MS`]).
///
/// Mouse counts a full tip travel (the unit disc) takes.
pub const TIP_RANGE: f32 = 120.0;
/// Disc units a second the title's tip moves towards the stick (measured: 0.5 units in about 1.5 s to settle; the model is deliberately slow so the hold outlasts it).
pub const TIP_EASE: f32 = 0.3;
/// The longest the let go is held back for, milliseconds.
pub const TIP_HOLD_MAX_MS: f32 = 1800.0;
/// A new press of the spin button puts the tip back in the centre (as the pad's Y does): the stick is held there
/// this long first, so the title takes the press as a reset and never reads an old tip as the stroke.
pub const TIP_PRESS_CENTRE: Duration = Duration::from_millis(120);

/// The auto swing's stick Y `secs` after the press: 0 up to 1 in `swing` seconds, back down, and so on.
fn swing_at(secs: f32, swing: f32) -> f32 {
    let phase = (secs / swing) % 2.0;
    if phase < 1.0 { phase } else { 2.0 - phase }
}

/// One frame of input.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    /// Mouse counts since the last frame (x right, y down).
    pub dx: i32,
    pub dy: i32,
    /// The fire button (left mouse) is held.
    pub fire: bool,
    /// The spin button (Space or F, the pad's Y) is held: the mouse sets the cue tip.
    pub tip: bool,
}

/// What this frame feeds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Out {
    /// The right stick's X (the aim's rate).
    pub aim_x: f32,
    /// The left stick as the mouse sets it, if it does: the tip's position, or the manual stroke's Y (+ back).
    pub left: Option<[f32; 2]>,
    /// The spin button was let go but the title is to see it still down: the tip has not arrived yet.
    pub tip_hold: bool,
}

#[derive(Debug, Default)]
pub struct Pool {
    /// When the fire button went down.
    fired_at: Option<Instant>,
    /// Net counts down the screen since the fire button went down, before the switch.
    net: f32,
    /// The manual stroke is on (since this time).
    manual: Option<Instant>,
    /// The auto swing's stick Y this frame, and when the fire button was let go in it (the shot: the stick full forward a moment).
    swing: f32,
    release_shot: Option<Instant>,
    /// The stroke's left stick Y (+ back, 0 the centre), whether it has been pulled back far enough that a fast
    /// push is a shot, the smoothed forward speed (counts a second), and when the shot was made.
    stroke: f32,
    armed: bool,
    fwd_rate: f32,
    shot_at: Option<Instant>,
    /// The cue tip the mouse wants, and where the title's tip is taken to be (both in the unit disc),
    /// kept while the aim lasts.
    tip: [f32; 2],
    tip_at: [f32; 2],
    tip_was: bool,
    tip_released: Option<Instant>,
    tip_pressed: Option<Instant>,
    /// The turn the aim has still to make (seconds of a full stick, signed), the part of a full stick the
    /// last frame fed for it, and that frame's time.
    aim_owed: f32,
    aim_fed: f32,
    /// The mouse's smoothed sideways speed (counts a second), from 0 at each change of direction.
    aim_speed: f32,
    last_step: Option<Instant>,
}

impl Pool {
    pub const fn new() -> Self {
        Pool { fired_at: None, net: 0.0, manual: None, swing: 0.0, release_shot: None, stroke: 0.0, armed: false, fwd_rate: 0.0, shot_at: None, tip: [0.0; 2], tip_at: [0.0; 2], tip_was: false, tip_released: None, tip_pressed: None, aim_owed: 0.0, aim_fed: 0.0, aim_speed: 0.0, last_step: None }
    }

    /// The aim button was let go: the tip returns to the centre.
    pub fn reset(&mut self) {
        *self = Pool::default();
    }

    /// The title's tip (as modelled) moves `step` disc units towards the position the mouse set.
    fn ease_tip(&mut self, step: f32) {
        let d = [self.tip[0] - self.tip_at[0], self.tip[1] - self.tip_at[1]];
        let dist = d[0].hypot(d[1]);
        if dist <= step {
            self.tip_at = self.tip;
        } else {
            self.tip_at = [self.tip_at[0] + d[0] / dist * step, self.tip_at[1] + d[1] / dist * step];
        }
    }

    /// The right stick's X for this frame's sideways counts.
    fn aim(&mut self, dx: i32, now: Instant) -> f32 {
        let dt = self.last_step.map_or(0.016, |t| now.saturating_duration_since(t).as_secs_f32()).min(0.1);
        // What the last frame's stick has turned since.
        self.aim_owed = self.aim_owed.signum() * (self.aim_owed.abs() - self.aim_fed * dt).max(0.0);
        // The other way drops what is left of the turn: the aim follows the mouse at once.
        if dx as f32 * self.aim_owed < 0.0 {
            (self.aim_owed, self.aim_speed) = (0.0, 0.0);
        }
        self.aim_speed += (dx.unsigned_abs() as f32 / dt.max(0.004) - self.aim_speed) * AIM_SMOOTH;
        let fast = ((self.aim_speed - AIM_FAST_FROM) / (AIM_FAST_FULL - AIM_FAST_FROM)).clamp(0.0, 1.0);
        let turn = dx as f32 * AIM_PER_COUNT * (1.0 + (AIM_FAST_GAIN - 1.0) * fast);
        self.aim_owed = (self.aim_owed + turn).clamp(-AIM_MAX * AIM_LAG, AIM_MAX * AIM_LAG);
        let owed = self.aim_owed.abs();
        if owed == 0.0 || owed < AIM_MIN * dt {
            self.aim_fed = 0.0;
            return 0.0;
        }
        self.aim_fed = (owed / AIM_SPREAD.max(dt)).clamp(AIM_MIN, AIM_MAX);
        self.aim_owed.signum() * (AIM_DEAD + (1.0 - AIM_DEAD) * self.aim_fed)
    }

    /// The manual stroke for this frame's vertical counts: the stick follows the mouse (a held position, pulled back
    /// towards +1); pushed forward it unwinds to the centre, and a fast push from a real pull goes through it (the shot).
    fn stroke(&mut self, dy: i32, now: Instant, dt: f32) {
        let inst = (-dy).max(0) as f32 / dt;
        self.fwd_rate += (inst - self.fwd_rate) * STROKE_RATE_SMOOTH;
        if dy > 0 {
            self.stroke = (self.stroke + dy as f32 / STROKE_RANGE).min(1.0);
        } else if dy < 0 {
            let next = self.stroke + dy as f32 * STROKE_FORWARD_GAIN / STROKE_RANGE;
            if next <= 0.0 && self.armed && self.fwd_rate >= STROKE_SHOT_RATE {
                self.shot_at = Some(now);
            }
            self.stroke = next.max(0.0);
        }
        if self.stroke >= STROKE_ARM {
            self.armed = true;
        } else if self.stroke == 0.0 && self.shot_at.is_none() {
            self.armed = false;
        }
    }

    pub fn step(&mut self, f: Frame, now: Instant) -> Out {
        let mut out = Out::default();
        let dt = self.last_step.map_or(0.016, |t| now.saturating_duration_since(t).as_secs_f32()).clamp(0.004, 0.1);
        // The fire button: a new swing starts, or ends (and the manual stroke with it). Let go in the auto swing
        // (not the manual stroke, not while the mouse is the tip's): the shot.
        if f.fire {
            if self.fired_at.is_none() {
                (self.release_shot, self.swing) = (None, 0.0);
            }
            let at = *self.fired_at.get_or_insert(now);
            if self.manual.is_none() && !f.tip && !self.tip_was {
                self.swing = swing_at(now.saturating_duration_since(at).as_secs_f32(), SWING_SECS);
            }
        } else {
            if self.fired_at.is_some() && self.manual.is_none() && !self.tip_was {
                self.release_shot = Some(now);
            }
            self.fired_at = None;
            (self.manual, self.net, self.shot_at, self.swing) = (None, 0.0, None, 0.0);
            (self.stroke, self.armed, self.fwd_rate) = (0.0, false, 0.0);
        }
        if f.tip && !self.tip_was {
            // A new press: back to the centre, as on the pad.
            (self.tip, self.tip_at, self.tip_released, self.tip_pressed) = ([0.0; 2], [0.0; 2], None, Some(now));
        }
        if f.tip && self.manual.is_none() {
            // The mouse sets the tip: a position in the unit disc, fed as the stick while the button is held.
            (self.aim_owed, self.aim_fed, self.aim_speed) = (0.0, 0.0, 0.0);
            self.tip[0] += f.dx as f32 / TIP_RANGE;
            self.tip[1] += f.dy as f32 / TIP_RANGE;
            let len = self.tip[0].hypot(self.tip[1]);
            if len > 1.0 {
                self.tip = [self.tip[0] / len, self.tip[1] / len];
            }
            self.ease_tip(TIP_EASE * dt);
            self.tip_released = None;
            let settling = self.tip_pressed.is_some_and(|t| now.saturating_duration_since(t) < TIP_PRESS_CENTRE);
            if settling {
                self.tip_at = [0.0; 2];
            }
            out.left = Some(if settling { [0.0; 2] } else { self.tip });
        } else if !f.tip && (self.tip_was || self.tip_released.is_some()) {
            // Just let go: the title freezes its tip where it is, so the button stays down for it until it has
            // got to the mouse's position (and the aim keeps working meanwhile).
            let since = *self.tip_released.get_or_insert(now);
            self.ease_tip(TIP_EASE * dt);
            let arrived = self.tip_at == self.tip;
            if arrived || f.fire || now.saturating_duration_since(since).as_secs_f32() * 1000.0 > TIP_HOLD_MAX_MS {
                self.tip_released = None;
                self.tip_at = self.tip;
            } else {
                out.tip_hold = true;
                out.left = Some(self.tip);
                out.aim_x = self.aim(f.dx, now);
            }
        }
        self.tip_was = f.tip;
        let tipping = (f.tip && self.manual.is_none()) || out.tip_hold;
        if tipping {
            // (the tip handled above; a fire press meanwhile swings as ever, but the mouse is the tip's)
            self.net = 0.0;
        } else if f.fire {
            // The aim is locked while the fire button is held (sideways counts never turn it).
            (self.aim_owed, self.aim_fed, self.aim_speed) = (0.0, 0.0, 0.0);
            match self.manual {
                None => {
                    // Jitter to and fro adds up to nothing: only a net move up or down switches.
                    self.net += f.dy as f32;
                    if self.net.abs() >= MANUAL_BACK {
                        // The stick is the mouse's from where the swing had it (the meter does not jump).
                        self.manual = Some(now);
                        self.stroke = self.swing.clamp(0.0, 1.0);
                        (self.armed, self.fwd_rate, self.shot_at) = (self.stroke >= STROKE_ARM, 0.0, None);
                    }
                }
                Some(_) if self.shot_at.is_none() => self.stroke(f.dy, now, dt),
                Some(_) => {}
            }
        } else {
            // Nothing held: the mouse only aims, there is no stroke without the fire button.
            out.aim_x = self.aim(f.dx, now);
        }
        self.last_step = Some(now);
        if self.fired_at.is_some() && !tipping {
            let y = match (self.manual, self.shot_at) {
                // The auto swing: the stick goes up and down by itself (the meter follows it).
                (None, _) => self.swing,
                // The manual stroke: the mouse's Y; full forward a moment at the shot, then the centre.
                (Some(_), None) => self.stroke,
                (Some(_), Some(t)) if now.saturating_duration_since(t) < SHOT_HOLD => -1.0,
                (Some(_), Some(_)) => 0.0,
            };
            out.left = Some([0.0, y]);
        } else if let Some(t) = self.release_shot {
            // Let go in the auto swing: from the swing's pull straight to full forward, the stick's shot.
            if now.saturating_duration_since(t) < SHOT_HOLD {
                out.left = Some([0.0, -1.0]);
            } else {
                self.release_shot = None;
            }
        }
        out
    }
}

/// Mini golf's strike. The title swings the power by itself and the putter does not follow the stick: the stick
/// only says when to strike (a controller's too). So the fire button held swings the stick's Y as pool's auto
/// swing does, and letting go always strikes, whatever the mouse did meanwhile; so does a fast push forward.
/// Pulling back does nothing.
#[derive(Debug, Default)]
pub struct Putt {
    fired_at: Option<Instant>,
    last_step: Option<Instant>,
    /// The smoothed forward speed (counts a second), and the counts made at a push's speed.
    fwd_rate: f32,
    pushed: f32,
    /// When the strike was made, kept until the next press.
    struck: Option<Instant>,
}

impl Putt {
    pub const fn new() -> Self {
        Putt { fired_at: None, last_step: None, fwd_rate: 0.0, pushed: 0.0, struck: None }
    }

    /// The grip was let go.
    pub fn reset(&mut self) {
        *self = Putt::default();
    }

    /// The left stick's Y for this frame's vertical counts, while the swing or the strike has it.
    pub fn step(&mut self, dy: i32, fire: bool, now: Instant) -> Option<f32> {
        let dt = self.last_step.map_or(0.016, |t| now.saturating_duration_since(t).as_secs_f32()).clamp(0.004, 0.1);
        self.last_step = Some(now);
        if fire {
            if self.fired_at.is_none() {
                (self.fwd_rate, self.pushed, self.struck) = (0.0, 0.0, None);
            }
            let held = now.saturating_duration_since(*self.fired_at.get_or_insert(now)).as_secs_f32();
            let inst = dy.min(0).unsigned_abs() as f32 / dt;
            self.fwd_rate += (inst - self.fwd_rate) * STROKE_RATE_SMOOTH;
            self.pushed = if self.fwd_rate >= STROKE_SHOT_RATE { self.pushed - dy.min(0) as f32 } else { 0.0 };
            // (Not in the press's first moment: the click's own jolt is no push.)
            if self.struck.is_none() && self.pushed >= MANUAL_BACK && held >= STROKE_ARM * SWING_SECS {
                self.struck = Some(now);
            }
            if self.struck.is_none() {
                return Some(swing_at(held, SWING_SECS));
            }
        } else if self.fired_at.take().is_some() {
            self.struck.get_or_insert(now);
        }
        let striking = self.struck.is_some_and(|t| now.saturating_duration_since(t) < SHOT_HOLD);
        if striking { Some(-1.0) } else { fire.then_some(0.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of `dy` counts every 16 ms with the fire button held; every Y fed, and the time after.
    fn putt(p: &mut Putt, mut t: Instant, frames: usize, dy: i32) -> (Vec<f32>, Instant) {
        let mut seen = vec![];
        for _ in 0..frames {
            t += Duration::from_millis(16);
            seen.push(p.step(dy, true, t).expect("the swing has the stick"));
        }
        (seen, t)
    }

    #[test]
    fn a_putt_strikes_on_letting_go_whatever_the_mouse_did() {
        // Still, drifting down, pulled back hard, drifting up slowly.
        for dy in [0, 2, 60, -3] {
            let (mut p, t0) = (Putt::default(), Instant::now());
            let (seen, t) = putt(&mut p, t0, 45, dy);
            assert!(seen.iter().all(|y| *y >= 0.0) && seen[44] > 0.6, "{dy}: {seen:?}");
            let t = t + Duration::from_millis(16);
            assert_eq!(p.step(0, false, t), Some(-1.0), "{dy}");
            assert_eq!(p.step(0, false, t + SHOT_HOLD), None, "{dy}");
        }
    }

    #[test]
    fn a_fast_push_strikes_once_and_the_next_press_swings_again() {
        let (mut p, t0) = (Putt::default(), Instant::now());
        let (_, t) = putt(&mut p, t0, 30, 0);
        let (seen, t) = putt(&mut p, t, 10, -30);
        assert!(seen.contains(&-1.0), "{seen:?}");
        // Held on: the stick rests, and letting go does not strike a second time.
        let (seen, t) = putt(&mut p, t, 20, -30);
        assert_eq!(seen[19], 0.0);
        assert_eq!(p.step(0, false, t + Duration::from_millis(16)), None);
        let (seen, _) = putt(&mut p, t + Duration::from_millis(16), 30, 0);
        assert!(seen[29] > 0.4, "{seen:?}");
        // Never pressed: nothing is fed.
        assert_eq!(Putt::default().step(-50, false, t0), None);
    }

    /// Frames of `dx`, `dy` counts every 16 ms from `t` with the fire button held, returning the last output and the time after.
    fn run(p: &mut Pool, t: Instant, frames: usize, dx: i32, dy: i32) -> (Out, Instant) {
        let mut out = Out::default();
        let mut t = t;
        for _ in 0..frames {
            t += Duration::from_millis(16);
            out = p.step(Frame { dx, dy, fire: true, ..Frame::default() }, t);
        }
        (out, t)
    }

    #[test]
    fn holding_fire_swings_the_stick_and_letting_go_pushes_it_forward() {
        let (mut p, t0) = (Pool::default(), Instant::now());
        let (out, t) = run(&mut p, t0, 31, 0, 0);
        let y = out.left.expect("the swing")[1];
        assert!(y > 0.4, "{y}");
        let (out, t) = run(&mut p, t, 60, 0, 0);
        assert!(out.left.unwrap()[1] < y + 0.6);
        let out = p.step(Frame::default(), t + Duration::from_millis(16));
        assert_eq!(out.left, Some([0.0, -1.0]));
        let out = p.step(Frame::default(), t + Duration::from_millis(400));
        assert_eq!(out.left, None);
    }

    #[test]
    fn a_mouse_move_takes_the_stick_over_and_letting_go_then_is_no_shot() {
        let (mut p, t0) = (Pool::default(), Instant::now());
        let (out, t) = run(&mut p, t0, 30, 0, 0);
        let y = out.left.unwrap()[1];
        // Jitter and sideways: still the swing.
        let (_, t) = run(&mut p, t, 2, 6, 3);
        let (_, t) = run(&mut p, t, 2, 6, -3);
        let (out, t) = run(&mut p, t, 5, 0, 10);
        let held = out.left.unwrap()[1];
        assert!((held - y).abs() < 0.4, "{held} {y}");
        // Still: the stick stays (no swing).
        let (out, t) = run(&mut p, t, 60, 0, 0);
        assert_eq!(out.left.unwrap()[1], held);
        let out = p.step(Frame::default(), t + Duration::from_millis(16));
        assert_eq!(out.left, None);
    }

    #[test]
    fn in_the_stroke_a_fast_push_shoots_and_a_slow_one_does_not() {
        let (mut p, t0) = (Pool::default(), Instant::now());
        let (_, t) = run(&mut p, t0, 30, 0, 0);
        let (_, mut t) = run(&mut p, t, 10, 0, 10);
        let mut seen = vec![];
        for _ in 0..20 {
            let (out, t2) = run(&mut p, t, 1, 0, -40);
            t = t2;
            seen.push(out.left.unwrap()[1]);
        }
        assert!(seen.contains(&-1.0), "{seen:?}");
        let (mut p, t0) = (Pool::default(), Instant::now());
        let (_, t) = run(&mut p, t0, 30, 0, 0);
        let (_, mut t) = run(&mut p, t, 10, 0, 10);
        for _ in 0..120 {
            let (out, t2) = run(&mut p, t, 1, 0, -4);
            t = t2;
            assert!(out.left.unwrap()[1] >= 0.0);
        }
    }

    /// The stick's X for each frame's `dx`, `ms` apart from `t`, and the turn it makes in all (seconds of a full stick).
    fn aimed(p: &mut Pool, t: Instant, ms: u64, dx: &[i32]) -> (Vec<f32>, f32) {
        let seen: Vec<f32> = (0u64..).zip(dx).map(|(i, &dx)| p.step(Frame { dx, ..Frame::default() }, t + Duration::from_millis(ms * i)).aim_x).collect();
        let turn = seen.iter().map(|x| x.signum() * (x.abs() - AIM_DEAD).max(0.0) / (1.0 - AIM_DEAD) * ms as f32 / 1000.0).sum();
        (seen, turn)
    }

    #[test]
    fn the_fine_aim_turns_as_far_as_the_mouse_goes_and_stops_with_it() {
        for ms in [8, 16, 33] {
            for (frames, dx) in [(10, 2), (20, 3), (4, -3), (1, 3)] {
                let mut counts = vec![dx; frames];
                counts.resize(frames + 200 / ms as usize, 0);
                let (seen, turn) = aimed(&mut Pool::default(), Instant::now(), ms, &counts);
                let want = (frames as i32 * dx) as f32 * AIM_PER_COUNT;
                // Within a frame of the slowest turn.
                assert!((turn - want).abs() <= AIM_MIN * ms as f32 / 1000.0 + 1e-5, "{ms} {dx}: {turn} {want}");
                // Every push is clear of the dead zone, and it is over soon after the mouse.
                assert!(seen.iter().all(|x| *x == 0.0 || x.abs() >= 0.3), "{seen:?}");
                assert_eq!(seen.last(), Some(&0.0), "{ms} {dx}: {seen:?}");
            }
        }
    }

    #[test]
    fn a_quick_mouse_turns_further_for_the_same_distance() {
        let turn = |dx: i32, frames: usize| {
            let mut counts = vec![dx; frames];
            counts.resize(frames + 20, 0);
            let (seen, turn) = aimed(&mut Pool::default(), Instant::now(), 16, &counts);
            assert_eq!(seen.last(), Some(&0.0), "{seen:?}");
            (seen.into_iter().fold(0.0, f32::max), turn)
        };
        // 400 counts each: slowly, quickly (about 1250 a second).
        let ((_, slow), (top, quick)) = (turn(5, 80), turn(20, 20));
        assert!((slow - 400.0 * AIM_PER_COUNT).abs() < 0.002, "{slow}");
        assert!(quick > slow * 1.6, "{quick} {slow}");
        assert!((top - (AIM_DEAD + (1.0 - AIM_DEAD) * AIM_MAX)).abs() < 1e-5, "{top}");
    }

    #[test]
    fn a_small_correction_back_is_a_small_turn_and_follows_at_once() {
        let (mut p, t0) = (Pool::default(), Instant::now());
        let (seen, _) = aimed(&mut p, t0, 16, &[12; 10]);
        assert!(seen[9] > 0.3);
        // Back 5 counts: never the old way again, and no further than the mouse went.
        let (seen, turn) = aimed(&mut p, t0 + Duration::from_millis(160), 16, &[-5, 0, 0, 0, 0, 0, 0, 0]);
        assert!(seen[0] < 0.0 && seen.iter().all(|x| *x <= 0.0), "{seen:?}");
        assert!(turn.abs() <= 5.0 * AIM_PER_COUNT, "{turn}");
        // A single count to and fro turns nothing.
        let (seen, _) = aimed(&mut Pool::default(), t0, 16, &[1, -1, 1, -1, 1, -1]);
        assert!(seen.iter().all(|x| *x == 0.0), "{seen:?}");
    }

    #[test]
    fn the_mouse_aims_by_rate_and_the_tip_is_held() {
        let (mut p, t0) = (Pool::default(), Instant::now());
        let aim = p.step(Frame { dx: 10, ..Frame::default() }, t0);
        assert!(aim.aim_x >= 0.3, "{}", aim.aim_x);
        assert_eq!(aim.left, None);
        // Far past the limit: clamped.
        assert_eq!(p.step(Frame { dx: 5000, ..Frame::default() }, t0 + Duration::from_millis(16)).aim_x, AIM_DEAD + (1.0 - AIM_DEAD) * AIM_MAX);
        // The tip: a position that stays where the mouse stops, in the unit disc, fed while the button is held.
        let mut p = Pool::default();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        // The press itself: the centre a moment (the reset), the mouse's counts kept.
        let out = p.step(Frame { tip: true, dx: 60, ..Frame::default() }, ms(0));
        assert_eq!((out.aim_x, out.left), (0.0, Some([0.0, 0.0])));
        assert_eq!(p.step(Frame { tip: true, ..Frame::default() }, ms(200)).left, Some([0.5, 0.0]));
        // Far past the limit: clamped to the disc.
        let [x, y] = p.step(Frame { tip: true, dx: 600, dy: 600, ..Frame::default() }, ms(216)).left.unwrap();
        assert!((x.hypot(y) - 1.0).abs() < 1e-5);
        // Let go while the tip has not got there: the title is kept seeing the button (and the position fed)
        // until it has, then the let go goes through; the next press starts from the centre again.
        let out = p.step(Frame::default(), ms(232));
        assert!(out.tip_hold && out.left.is_some());
        let mut t = 232;
        while p.step(Frame::default(), ms(t)).tip_hold && t < 5000 {
            t += 16;
        }
        assert!(t > 500 && t < 2500, "{t}");
        let out = p.step(Frame::default(), ms(t + 16));
        assert!(!out.tip_hold && out.left.is_none());
        assert_eq!(p.step(Frame { tip: true, ..Frame::default() }, ms(t + 32)).left, Some([0.0, 0.0]));
        assert_eq!(p.step(Frame { tip: true, ..Frame::default() }, ms(t + 300)).left, Some([0.0, 0.0]));
        p.step(Frame::default(), ms(t + 316));
        // Cleared when the aim ends.
        p.reset();
        assert_eq!(p.step(Frame { tip: true, ..Frame::default() }, ms(t + 5000)).left, Some([0.0, 0.0]));
    }
}
