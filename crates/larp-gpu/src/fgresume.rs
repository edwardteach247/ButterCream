//! Whether DLSS frame generation through Streamline shows generated frames,
//! present by present: says when it stops and starts again and why, and warns
//! when it stays off while the title draws its world (a present with an
//! upscaler dispatch of its own).
//! Ported from `05-larp-dilih` (GPL-3.0-or-later).

use std::time::{Duration, Instant};

/// Presents in a row without generated frames before they are said to have
/// stopped: one long frame (Streamline's frame timer) or one present
/// between two cuts is not a pause.
const OFF_AFTER: u32 = 10;

/// World frames drawn without generated frames this long: warned.
const WARN_AFTER: Duration = Duration::from_secs(10);

/// `sl::Result::eWarnOutOfVRAM`.
pub(crate) const OUT_OF_VRAM: i32 = 39;

/// `LARP_FG_RESUME` (on unless `0`): DLSS-G's state taken where Streamline
/// warns of memory, and its stuck retries counted anew after each map or
/// pause; `0` opts out. The log lines this module emits come either way.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_FG_RESUME").map_or(true, |v| v.trim() != "0");
        if !on {
            tracing::info!("DLSS frame generation: resume fixes off (LARP_FG_RESUME=0)");
        }
        on
    })
}

/// Why a present of the title was shown without generated frames.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(crate) enum Why {
    /// No upscaler dispatch was submitted for it: the map, the pause menu,
    /// a loading screen or a skipped cutscene.
    NoWorld,
    /// The title's viewport record is not the camera of its dispatch.
    NoCamera,
    /// Read back at once (a screenshot, a capture).
    ReadBack,
    /// No Reflex frame, or Streamline refused its camera, tags or our list.
    Failed,
    /// `slDLSSGSetOptions` (on) did not succeed: its result.
    Refused(i32),
    /// `slDLSSGGetState` did not answer: its result.
    NoState(i32),
    /// DLSS-G on and given all of the frame, yet one frame a present.
    OneFrame,
}

impl Why {
    pub(crate) const COUNT: usize = 7;

    fn index(self) -> usize {
        match self {
            Why::NoWorld => 0,
            Why::NoCamera => 1,
            Why::ReadBack => 2,
            Why::Failed => 3,
            Why::Refused(_) => 4,
            Why::NoState(_) => 5,
            Why::OneFrame => 6,
        }
    }

    pub(crate) fn says(self) -> String {
        let memory = |r: i32| {
            if r == OUT_OF_VRAM {
                " (the card's memory is over Streamline's budget)"
            } else {
                ""
            }
        };
        match self {
            Why::NoWorld => "map/pause: no world frame".to_owned(),
            Why::NoCamera => {
                "no camera: the title's viewport record does not fit its upscaler dispatch"
                    .to_owned()
            }
            Why::ReadBack => "a frame read back at once".to_owned(),
            Why::Failed => "Streamline took no camera or inputs for the frame".to_owned(),
            Why::Refused(r) => {
                format!("Streamline did not switch DLSS-G on, result {r}{}", memory(r))
            }
            Why::NoState(r) => {
                format!("Streamline gave no DLSS-G state, result {r}{}", memory(r))
            }
            Why::OneFrame => "Streamline shows one frame a present".to_owned(),
        }
    }
}

/// What a present changed, to be said.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Said {
    Nothing,
    /// Stopped, mostly for this.
    Paused(Why),
    /// Generated frames again after this long and this many presents without.
    Resumed { after: Duration, presents: u64 },
    /// Off this long while the world is drawn, mostly for this.
    StillOff { why: Why, world: Duration },
}

struct Off {
    since: Instant,
    presents: u64,
    /// Presents by [`Why::index`], and the last of each kind.
    by: [u64; Why::COUNT],
    last: [Option<Why>; Why::COUNT],
    world_since: Option<Instant>,
    warned: bool,
}

impl Off {
    fn most(&self) -> Why {
        let at = (0..Why::COUNT).max_by_key(|&i| (self.by[i], i)).unwrap_or(0);
        self.last[at].unwrap_or(Why::OneFrame)
    }
}

/// Presents seen since frame generation was last seen generating.
#[derive(Default)]
pub(crate) struct Watch {
    off: Option<Off>,
    /// Said paused (the run reached [`OFF_AFTER`]).
    paused: bool,
}

impl Watch {
    pub(crate) const fn new() -> Self {
        Watch {
            off: None,
            paused: false,
        }
    }

    /// A present at `now`: `None` if it was shown with generated frames,
    /// else why not; `world` where the title drew its world for it.
    pub(crate) fn see(&mut self, now: Instant, why: Option<Why>, world: bool) -> Said {
        let Some(why) = why else {
            let off = self.off.take();
            let was = std::mem::take(&mut self.paused);
            return match off {
                Some(off) if was => Said::Resumed {
                    after: now.duration_since(off.since),
                    presents: off.presents,
                },
                _ => Said::Nothing,
            };
        };
        let off = self.off.get_or_insert(Off {
            since: now,
            presents: 0,
            by: [0; Why::COUNT],
            last: [None; Why::COUNT],
            world_since: None,
            warned: false,
        });
        off.presents += 1;
        off.by[why.index()] += 1;
        off.last[why.index()] = Some(why);
        if world {
            off.world_since.get_or_insert(now);
        } else {
            off.world_since = None;
            off.warned = false;
        }
        if !self.paused && off.presents >= u64::from(OFF_AFTER) {
            self.paused = true;
            return Said::Paused(off.most());
        }
        if let Some(at) = off.world_since
            && self.paused
            && !off.warned
            && now.duration_since(at) >= WARN_AFTER
        {
            off.warned = true;
            return Said::StillOff {
                why: off.most(),
                world: now.duration_since(at),
            };
        }
        Said::Nothing
    }

    /// Presents without generated frames since the last that had them, by
    /// kind: for the warning.
    pub(crate) fn counts(&self) -> [u64; Why::COUNT] {
        self.off.as_ref().map_or([0; Why::COUNT], |off| off.by)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Duration = Duration::from_millis(40);

    fn run(watch: &mut Watch, at: &mut Instant, n: u32, why: Option<Why>, world: bool) -> Vec<Said> {
        (0..n)
            .map(|_| {
                *at += FRAME;
                watch.see(*at, why, world)
            })
            .filter(|s| *s != Said::Nothing)
            .collect()
    }

    #[test]
    fn a_pause_is_said_once_and_the_return_once() {
        let (mut w, mut t) = (Watch::default(), Instant::now());
        assert!(run(&mut w, &mut t, 50, None, true).is_empty());
        assert_eq!(
            run(&mut w, &mut t, 500, Some(Why::NoWorld), false),
            vec![Said::Paused(Why::NoWorld)]
        );
        let back = run(&mut w, &mut t, 5, None, true);
        assert!(
            matches!(back[..], [Said::Resumed { presents: 500, .. }]),
            "{back:?}"
        );
    }

    #[test]
    fn a_few_presents_without_are_not_a_pause() {
        let (mut w, mut t) = (Watch::default(), Instant::now());
        for _ in 0..20 {
            assert!(run(&mut w, &mut t, OFF_AFTER - 1, Some(Why::NoWorld), false).is_empty());
            assert!(run(&mut w, &mut t, 1, None, true).is_empty());
        }
    }

    #[test]
    fn world_drawn_without_generated_frames_is_warned_once() {
        let (mut w, mut t) = (Watch::default(), Instant::now());
        run(&mut w, &mut t, 100, Some(Why::NoWorld), false);
        let said = run(&mut w, &mut t, 500, Some(Why::OneFrame), true);
        assert!(
            matches!(said[..], [Said::StillOff { why: Why::OneFrame, .. }]),
            "{said:?}"
        );
        assert_eq!(w.counts()[Why::OneFrame.index()], 500);
        run(&mut w, &mut t, 10, Some(Why::NoWorld), false);
        let again = run(&mut w, &mut t, 300, Some(Why::NoState(OUT_OF_VRAM)), true);
        assert!(
            matches!(again[..], [Said::StillOff { why: Why::OneFrame, .. }]),
            "{again:?}"
        );
    }

    #[test]
    fn the_map_is_not_warned() {
        let (mut w, mut t) = (Watch::default(), Instant::now());
        let said = run(&mut w, &mut t, 2000, Some(Why::NoWorld), false);
        assert_eq!(said, vec![Said::Paused(Why::NoWorld)]);
    }

    #[test]
    fn reasons_name_their_cause() {
        assert_eq!(Why::NoWorld.says(), "map/pause: no world frame");
        assert!(Why::Refused(OUT_OF_VRAM).says().contains("memory"));
        assert!(!Why::NoState(1).says().contains("memory"));
    }
}
