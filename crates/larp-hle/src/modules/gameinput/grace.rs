//! A grace period before a host pad that went away is a gone pad for the
//! title (`LARP_PAD_DROP_PAUSE`, `26-mandy`).
//!
//! Controller emulators (DS4Windows, Steam Input, ViGEm virtual pads) tear down
//! and recreate their virtual pad on start, profile swap, or toggle: the host
//! briefly sees no pad, then a pad again in the same or another slot. Keeping
//! the device connected at rest for [`GRACE`] (1.5 s SDL / 2.5 s XInput) lets
//! the reappearing pad reclaim the same device seamlessly without pausing play,
//! while a genuine disconnect still triggers [`super::drop_pause`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::{PADS, PadState};

/// Grace period under SDL3 (1500 ms).
pub(super) const GRACE: Duration = Duration::from_millis(1500);

/// Grace period under XInput fallback (2500 ms, accounting for slow empty-slot
/// rechecks).
pub(super) const GRACE_XINPUT: Duration = Duration::from_millis(2500);

/// Set when the host's pads come from XInput rather than SDL3.
pub(super) static XINPUT_HOST: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seat {
    host: usize,
    missing_since: Option<Instant>,
}

pub(super) struct Grace {
    period: Option<Duration>,
    seats: [Option<Seat>; PADS],
}

impl Grace {
    pub(super) fn new(period: Option<Duration>) -> Grace {
        Grace {
            period,
            seats: [None; PADS],
        }
    }

    pub(super) fn on(&self) -> bool {
        self.period.is_some()
    }

    /// The host slot feeding device `seat`: rumble set on that device goes
    /// there. When unmapped or off, returns `seat`.
    pub(super) fn host(&self, seat: usize) -> usize {
        self.seats
            .get(seat)
            .copied()
            .flatten()
            .map_or(seat, |s| s.host)
    }

    /// One poll: host pads in, virtualized seat pads out.
    pub(super) fn poll(
        &mut self,
        host: [Option<PadState>; PADS],
        now: Instant,
    ) -> [Option<PadState>; PADS] {
        let Some(period) = self.period else {
            return host;
        };
        for slot in 0..PADS {
            if host[slot].is_none() || self.seats.iter().flatten().any(|s| s.host == slot) {
                continue;
            }
            let waiting = (!period.is_zero())
                .then(|| {
                    self.seats
                        .iter()
                        .position(|s| s.is_some_and(|s| host[s.host].is_none()))
                })
                .flatten();
            let seat = match waiting {
                Some(seat) => {
                    tracing::info!(
                        seat,
                        slot,
                        "input: a pad came back in another host slot within the grace period: same device"
                    );
                    seat
                }
                None if self.seats[slot].is_none() => slot,
                None => match self.seats.iter().position(Option::is_none) {
                    Some(seat) => seat,
                    None => continue,
                },
            };
            self.seats[seat] = Some(Seat {
                host: slot,
                missing_since: None,
            });
        }
        let mut out = [None; PADS];
        for (index, seat) in self.seats.iter_mut().enumerate() {
            let Some(s) = seat else {
                continue;
            };
            if let Some(pad) = host[s.host] {
                if s.missing_since.take().is_some() {
                    tracing::info!(
                        seat = index,
                        "input: the pad came back within the grace period"
                    );
                }
                out[index] = Some(pad);
                continue;
            }
            let since = *s.missing_since.get_or_insert(now);
            if now.saturating_duration_since(since) < period {
                out[index] = Some(PadState::default());
            } else {
                if !period.is_zero() {
                    tracing::info!(
                        seat = index,
                        ms = period.as_millis() as u64,
                        "input: the pad stayed away past the grace period: gone"
                    );
                }
                *seat = None;
            }
        }
        out
    }
}

/// `LARP_PAD_DROP_PAUSE`: on unless `0`, `off`, `false`, or `no`.
pub(super) fn enabled_by(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Whether pad-drop handling (grace period, drop pause, stand-in takeover) is enabled.
pub(super) fn switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let asked =
        *ON.get_or_init(|| enabled_by(std::env::var("LARP_PAD_DROP_PAUSE").ok().as_deref()));
    asked && !script_active()
}

fn script_active() -> bool {
    std::env::var_os("LARP_INPUT_SCRIPT").is_some_and(|v| !v.is_empty())
}

pub(super) fn period(asked: bool, scripted: bool, xinput: bool) -> Option<Duration> {
    (asked && !scripted).then_some(if xinput { GRACE_XINPUT } else { GRACE })
}

pub(super) fn from_env() -> Option<Duration> {
    let scripted = script_active();
    let grace = period(
        switch_on() || scripted,
        scripted,
        XINPUT_HOST.load(Ordering::Relaxed),
    );
    tracing::info!(
        on = grace.is_some(),
        scripted,
        grace_ms = grace.map(|g| g.as_millis() as u64),
        "input: pad drop pause (LARP_PAD_DROP_PAUSE; off during scripted replay)"
    );
    grace
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pad(buttons: u32) -> Option<PadState> {
        Some(PadState {
            buttons,
            ..Default::default()
        })
    }

    const REST: Option<PadState> = Some(PadState {
        buttons: 0,
        left_trigger: 0.0,
        right_trigger: 0.0,
        left_x: 0.0,
        left_y: 0.0,
        right_x: 0.0,
        right_y: 0.0,
    });

    fn ms(start: Instant, ms: u64) -> Instant {
        start + Duration::from_millis(ms)
    }

    #[test]
    fn a_pad_back_within_the_grace_period_never_left() {
        let t = Instant::now();
        let mut g = Grace::new(Some(GRACE));
        assert_eq!(
            g.poll([pad(1), None, None, None], t),
            [pad(1), None, None, None]
        );
        for step in [8, 100, 400] {
            assert_eq!(g.poll([None; PADS], ms(t, step)), [REST, None, None, None]);
        }
        assert_eq!(
            g.poll([pad(2), None, None, None], ms(t, 408)),
            [pad(2), None, None, None]
        );
        assert_eq!(g.poll([None; PADS], ms(t, 2000)), [REST, None, None, None]);
        assert_eq!(g.poll([None; PADS], ms(t, 3400)), [REST, None, None, None]);
        assert_eq!(g.poll([None; PADS], ms(t, 3500)), [None; PADS]);
    }

    #[test]
    fn an_emulator_copy_in_another_slot_takes_the_device_of_the_pad_it_replaces() {
        let t = Instant::now();
        let mut g = Grace::new(Some(GRACE));
        g.poll([pad(1), None, None, None], t);
        assert_eq!(
            g.poll([None, pad(1), None, None], ms(t, 8)),
            [pad(1), None, None, None]
        );
        assert_eq!(g.host(0), 1);

        let mut g = Grace::new(Some(GRACE));
        g.poll([pad(1), None, None, None], t);
        assert_eq!(g.poll([None; PADS], ms(t, 8)), [REST, None, None, None]);
        assert_eq!(
            g.poll([None, pad(4), None, None], ms(t, 300)),
            [pad(4), None, None, None]
        );
        assert_eq!(g.host(0), 1);
        assert_eq!(
            g.poll([pad(2), pad(4), None, None], ms(t, 9000)),
            [pad(4), pad(2), None, None]
        );
        assert_eq!(g.host(1), 0);
        assert_eq!(g.host(2), 2);
    }

    #[test]
    fn a_replay_or_the_switch_turns_it_off() {
        assert_eq!(period(true, false, false), Some(GRACE));
        assert_eq!(period(true, false, true), Some(GRACE_XINPUT));
        assert_eq!(period(true, true, false), None);
        assert_eq!(period(false, false, false), None);
        assert!(enabled_by(None));
        assert!(enabled_by(Some("1")));
        for off in ["0", "off", "OFF", " false ", "no"] {
            assert!(!enabled_by(Some(off)), "{off}");
        }
    }
}
