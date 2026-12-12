//! Exposure value target reads (`LARP_EXPOSURE_READ_SYNC=1|hold`, off by default;
//! `LARP_EXPOSURE_READ_LOG=1` counts them without changing reads).
//! Ported from `DropItLikeItsHot` (GPL-3.0-or-later).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(super) const RING: u64 = 8;
pub(super) const WAIT_MOST: Duration = Duration::from_millis(4);
pub(super) const HOLD_MOST: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Wait,
    Hold,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "wait") => Mode::Wait,
        Some("hold") => Mode::Hold,
        _ => Mode::Off,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("LARP_EXPOSURE_READ_SYNC").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Wait => tracing::info!(
                "exposure reads (LARP_EXPOSURE_READ_SYNC=1): waits up to {} ms for newest exposure copy",
                WAIT_MOST.as_millis()
            ),
            Mode::Hold => tracing::info!(
                "exposure reads (LARP_EXPOSURE_READ_SYNC=hold): holds previous exposure up to {HOLD_MOST} reads when newest copy is in flight"
            ),
        }
        mode
    })
}

fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_EXPOSURE_READ_LOG")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
        if asked && mode() == Mode::Off {
            tracing::info!("exposure reads (LARP_EXPOSURE_READ_LOG=1): logging exposure reads every 5 s");
        }
        asked || mode() != Mode::Off
    })
}

pub(super) fn tracked() -> bool {
    log_on()
}

pub(super) fn is_target(format: i32, width: u64, height: u32, slices: u16) -> bool {
    let float = matches!(format, 1 | 2 | 9 | 10 | 15 | 16 | 26 | 33 | 34 | 39 | 41 | 53 | 54);
    float && slices <= 1 && width.saturating_mul(u64::from(height)) <= 16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pick {
    Copy(u64),
    Wait(u64),
    Hold,
    Nothing,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask {
    pub(crate) mode: Mode,
    pub(crate) newest: u64,
    pub(crate) given: Option<u64>,
    pub(crate) held: u32,
    pub(crate) waited: bool,
}

pub(crate) fn choose(ask: Ask, landed: impl Fn(u64) -> bool) -> Pick {
    let newest = ask.newest;
    if newest == 0 {
        return Pick::Nothing;
    }
    let window = if ask.mode == Mode::Off { RING + 1 } else { RING };
    let newest_landed = (newest.saturating_sub(window - 1).max(1)..=newest)
        .rev()
        .find(|&n| landed(n));
    let fallback = || match newest_landed {
        Some(n) if ask.given.is_none_or(|g| n >= g) => Pick::Copy(n),
        _ if ask.given.is_some() => Pick::Hold,
        _ => Pick::Nothing,
    };
    match ask.mode {
        Mode::Off => newest_landed.map_or(Pick::Nothing, Pick::Copy),
        Mode::Wait if landed(newest) => Pick::Copy(newest),
        Mode::Wait if !ask.waited => Pick::Wait(newest),
        Mode::Wait => fallback(),
        Mode::Hold if landed(newest) => Pick::Copy(newest),
        Mode::Hold if ask.given.is_some() && ask.held < HOLD_MOST => Pick::Hold,
        Mode::Hold => fallback(),
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    seq: u64,
    frame: u64,
    submission: u64,
    fence: Option<(usize, u64)>,
    landed: bool,
}

struct State {
    newest: u64,
    slots: [Slot; RING as usize],
    given: Option<u64>,
    held: u32,
    present: Box<[u8]>,
}

impl State {
    fn slot(&self, n: u64) -> Option<&Slot> {
        let s = &self.slots[(n % RING) as usize];
        (n != 0 && s.seq == n).then_some(s)
    }

    fn landed(&self, n: u64) -> bool {
        match self.slot(n) {
            Some(s) => s.landed,
            None => n != 0 && n <= self.newest,
        }
    }

    fn ask(&self, mode: Mode, waited: bool) -> Ask {
        Ask { mode, newest: self.newest, given: self.given, held: self.held, waited }
    }

    fn refresh(&mut self, host: Option<&crate::host::Host>) {
        let Some(host) = host else { return };
        for s in &mut self.slots {
            if s.seq != 0
                && !s.landed
                && let Some((queue, value)) = s.fence
                && host.card_reached(queue, value, Duration::ZERO)
            {
                s.landed = true;
            }
        }
    }
}

pub(super) struct Expo {
    ring: bool,
    stride: u64,
    len: usize,
    state: Mutex<State>,
}

impl Expo {
    pub(super) fn new(ring: bool, stride: u64, len: usize) -> Expo {
        Expo {
            ring,
            stride,
            len,
            state: Mutex::new(State {
                newest: 0,
                slots: [Slot::default(); RING as usize],
                given: None,
                held: 0,
                present: vec![0u8; if ring { len } else { 0 }].into_boxed_slice(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn recorded(&self, number: u64) -> (u64, u64) {
        let mut st = self.lock();
        st.newest += 1;
        let seq = st.newest;
        let at = (seq % RING) as usize;
        st.slots[at] = Slot { seq, frame: crate::frame::current(), submission: number, fence: None, landed: false };
        (seq, if self.ring { at as u64 * self.stride } else { 0 })
    }

    pub(super) fn signalled(&self, number: u64, queue: usize, fence: u64) {
        let mut st = self.lock();
        for s in &mut st.slots {
            if s.seq != 0 && s.submission == number && s.fence.is_none() {
                s.fence = Some((queue, fence));
            }
        }
    }

    pub(super) fn ran(&self, seq: u64) {
        let mut st = self.lock();
        let at = (seq % RING) as usize;
        if seq != 0 && st.slots[at].seq == seq {
            st.slots[at].landed = true;
        }
    }

    pub(super) fn read(&self, data: usize) -> usize {
        let mode = mode();
        let host = crate::host::host();
        let mut st = self.lock();
        st.refresh(host);
        let mut pick = choose(st.ask(mode, false), |n| st.landed(n));
        if let Pick::Wait(n) = pick {
            let fence = st.slot(n).and_then(|s| s.fence);
            drop(st);
            let started = Instant::now();
            let reached = match (fence, host) {
                (Some((queue, value)), Some(host)) => host.card_reached(queue, value, WAIT_MOST),
                _ => {
                    add(NO_FENCE, 1);
                    false
                }
            };
            add(WAITS, 1);
            add(WAIT_US, started.elapsed().as_micros() as u64);
            if !reached && fence.is_some() {
                add(CAPPED, 1);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        ms = WAIT_MOST.as_millis() as u64,
                        "exposure reads: newest write copy did not complete within wait budget (said once)"
                    );
                });
            }
            st = self.lock();
            if reached && let Some(at) = st.slot(n).map(|s| (s.seq % RING) as usize) {
                st.slots[at].landed = true;
            }
            st.refresh(host);
            pick = choose(st.ask(mode, true), |n| st.landed(n));
        }
        let got = match pick {
            Pick::Copy(n) => {
                if self.ring {
                    let from = data + (n % RING) as usize * self.stride as usize;
                    // SAFETY: buffer is mapped for its lifetime and holds RING slots of `len` bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(from as *const u8, self.len) };
                    st.present.copy_from_slice(bytes);
                }
                st.given = Some(n);
                st.held = 0;
                Some(n)
            }
            Pick::Hold => {
                st.held += 1;
                add(HELD, 1);
                st.given
            }
            Pick::Wait(_) | Pick::Nothing => None,
        };
        count(&st, got);
        let answer = if self.ring { st.present.as_ptr() as usize } else { data };
        drop(st);
        report();
        answer
    }
}

const READS: usize = 0;
const MATCHING: usize = 1;
const OLDER_1: usize = 2;
const OLDER_2: usize = 3;
const NEVER: usize = 4;
const HELD: usize = 5;
const WAITS: usize = 6;
const WAIT_US: usize = 7;
const CAPPED: usize = 8;
const NO_FENCE: usize = 9;
const QUEUED: usize = 10;
const FRAMES: usize = 11;
const N: usize = FRAMES + 5;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

fn count(st: &State, got: Option<u64>) {
    add(READS, 1);
    if crate::queue::submit_lane_busy() {
        add(QUEUED, 1);
    }
    let Some(n) = got else {
        add(NEVER, 1);
        return;
    };
    add(
        match st.newest.saturating_sub(n) {
            0 => MATCHING,
            1 => OLDER_1,
            _ => OLDER_2,
        },
        1,
    );
    let frames = st
        .slot(n)
        .map_or(4, |s| crate::frame::current().saturating_sub(s.frame).min(4));
    add(FRAMES + frames as usize, 1);
}

fn report() {
    static LAST: Mutex<Option<(Instant, [u64; N])>> = Mutex::new(None);
    let now = Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let Some((since, before)) = last.as_ref() else {
        *last = Some((now, [0; N]));
        return;
    };
    if now.duration_since(*since) < Duration::from_secs(5) {
        return;
    }
    let d: [u64; N] = std::array::from_fn(|i| ever[i] - before[i]);
    *last = Some((now, ever));
    drop(last);
    let mode = match mode() {
        Mode::Off => "off",
        Mode::Wait => "1 (wait)",
        Mode::Hold => "hold",
    };
    tracing::info!(
        "exposure reads (LARP_EXPOSURE_READ_SYNC={mode}), last 5 s: {} reads; newest {}, 1 older {}, 2+ older {}, \
         zeros {}; held {}; waits {} ({:.1} ms, capped {}, no fence {}); frames 0/1/2/3/4+: {}/{}/{}/{}/{}; submit queued {}",
        d[READS],
        d[MATCHING],
        d[OLDER_1],
        d[OLDER_2],
        d[NEVER],
        d[HELD],
        d[WAITS],
        d[WAIT_US] as f64 / 1000.0,
        d[CAPPED],
        d[NO_FENCE],
        d[FRAMES],
        d[FRAMES + 1],
        d[FRAMES + 2],
        d[FRAMES + 3],
        d[FRAMES + 4],
        d[QUEUED],
    );
}

#[cfg(test)]
mod tests {
    use super::{Ask, HOLD_MOST, Mode, Pick, RING, choose, is_target, parse};

    fn ask(mode: Mode, newest: u64, given: Option<u64>) -> Ask {
        Ask { mode, newest, given, held: 0, waited: false }
    }

    fn upto(upto: u64) -> impl Fn(u64) -> bool {
        move |n| n <= upto
    }

    #[test]
    fn modes_targets_and_choose_behave_as_specified() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::Wait);
        assert_eq!(parse(Some("hold")), Mode::Hold);
        assert!(is_target(10, 1, 1, 1));
        assert!(is_target(41, 4, 4, 1));
        assert!(!is_target(28, 1, 1, 1));
        assert!(!is_target(10, 32, 32, 1));
        assert_eq!(choose(ask(Mode::Off, 5, None), upto(4)), Pick::Copy(4));
        assert_eq!(choose(ask(Mode::Wait, 5, Some(4)), upto(4)), Pick::Wait(5));
        assert_eq!(choose(ask(Mode::Hold, 5, Some(3)), upto(4)), Pick::Hold);
        assert_eq!(choose(Ask { held: HOLD_MOST, ..ask(Mode::Hold, 7, Some(4)) }, upto(6)), Pick::Copy(6));
        let overwritten = Ask { waited: true, ..ask(Mode::Wait, 3 + RING, Some(3)) };
        assert_eq!(choose(overwritten, |n| n == 3), Pick::Hold);
    }
}
