//! The local lights' ray-traced shadows of the frame before, and when they are of another picture.
//!
//! Ported from `72-kittygasm-mogasmic` (`000e2bd`, `crates/larp-gpu/src/oldshadows.rs`, GPL-3.0-or-later).
//!
//! The title's tracers of them (`TRACERS`) take a pixel's shadow of the frame before where the
//! point it was of, by that frame's camera and depth, is the point it is of now. That holds from
//! frame to frame. It does not where the title drew frames without these passes: behind its black
//! screen after loading the camera and the depth go on, the shadows do not, and at the first frame
//! that has them again every point is its own, and the shadows are the loading picture's. They
//! stood on the walls of the new one for about a second.
//!
//! So where frames went by without the passes, or the camera jumped, the tracers are shown the null
//! view in the place of the shadows before (`HISTORY`, in their lists of views, `crate::draw`
//! `stage_lists`): a shadow gathered over no frames, which the title's program itself passes over for
//! what its rays find now. Nothing of the title's is written.
//!
//! Coordinator wire pending (outside `ns3-1-3` owned paths):
//! - `pipeline/host.rs`: `old_shadows: crate::oldshadows::is_tracer(&shader.hash)`
//! - `draw.rs`: set `self.no_old_shadows = stage.old_shadows && crate::oldshadows::passed_over()`,
//!   and substitute null SRVs for `crate::oldshadows::HISTORY` in `crate::oldshadows::TABLE`.

use std::sync::Mutex;

/// The tracers that read the shadows before, by hash, in sorted order.
#[allow(dead_code)]
const TRACERS: [&str; 5] = [
    "002e93a6cc2aa355", // CS_TraceShadowRays_Half
    "07c93bfb77fecebb", // CS_TraceShadowRays_Full
    "0e64f14fae060d04", // CS_TraceShadowRays_Quarter
    "96ccb14ef981fd85", // CS_TraceShadowRays_Eighth
    "dbdbf36298727135", // CS_TraceShadowRays_FullAdaptive
];

/// The table they read them through (a root parameter), and its entries: +0x140, the shadow of a
/// tile or its place in the atlas; +0x160, the frames a tile's was gathered over.
#[allow(dead_code)]
pub(crate) const TABLE: u8 = 1;
#[allow(dead_code)]
pub(crate) const HISTORY: [u32; 2] = [0x140 / 32, 0x160 / 32];

/// Frames without the passes from which on the shadows before are of another picture. (The count
/// goes on while a frame is recorded, so two in a row may be two apart.)
#[allow(dead_code)]
const GAP: u64 = 4;

/// Whether the program `hash` is one of the tracers.
#[allow(dead_code)]
pub(crate) fn is_tracer(hash: &str) -> bool {
    TRACERS.binary_search(&hash).is_ok()
}

#[derive(Default)]
struct Seen {
    /// The last frame with the passes.
    last: Option<u64>,
    /// The frame up to which the shadows before are passed over.
    until: u64,
}

/// Why the shadows before are passed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    Gap(u64),
    Jump,
}

impl Seen {
    /// At a tracer in frame `frame`: whether the shadows before are passed over, and why where that
    /// begins here. `jumped`: whether the camera did, asked once a frame.
    fn at(&mut self, frame: u64, jumped: impl FnOnce() -> bool) -> (bool, Option<Why>) {
        let last = self.last.replace(frame);
        if last == Some(frame) {
            return (frame <= self.until, None);
        }
        let gap = last.map_or(0, |l| frame.saturating_sub(l));
        let jumped = jumped();
        let why = if gap >= GAP {
            Some(Why::Gap(gap))
        } else if jumped {
            Some(Why::Jump)
        } else {
            None
        };
        if why.is_some() {
            // The frame's other tracers too, though the count goes on among them.
            self.until = frame + 1;
        }
        (frame <= self.until && self.until != 0, why)
    }
}

/// At a tracer's bind: whether it is shown no shadows of the frame before.
#[allow(dead_code)]
pub(crate) fn passed_over() -> bool {
    static SEEN: Mutex<Option<(Seen, crate::dlssfg::CameraCutTracker)>> = Mutex::new(None);
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let frame = crate::frame::current();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, cuts) = seen.get_or_insert_with(Default::default);
    let (over, why) = seen.at(frame, || cuts.check(crate::dlssfg::current_camera()));
    if let Some(why) = why
        && SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32
    {
        match why {
            Why::Gap(frames) => tracing::info!(
                frame,
                frames,
                "lamp shadows: none for some frames, those before are passed over"
            ),
            Why::Jump => {
                tracing::info!(frame, "lamp shadows: the camera jumped, those before are passed over")
            }
        }
    }
    over
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadows_of_another_picture_are_passed_over_once() {
        let still = || false;
        let mut s = Seen::default();
        // From frame to frame they are kept, also where the count goes on within a frame.
        for frame in [10, 10, 11, 12, 14, 14, 15] {
            assert_eq!(s.at(frame, still), (false, None), "{frame}");
        }
        // Behind the black screen: passed over for the first frame with them, all its tracers.
        assert_eq!(s.at(90, still), (true, Some(Why::Gap(75))));
        assert_eq!(s.at(90, still), (true, None));
        assert_eq!(s.at(91, still), (true, None));
        assert_eq!(s.at(92, still), (false, None));
        // The camera jumps from one frame to the next.
        assert_eq!(s.at(93, || true), (true, Some(Why::Jump)));
        assert_eq!(s.at(93, || panic!("asked twice in a frame")), (true, None));
        assert_eq!(s.at(95, still), (false, None));
    }

    #[test]
    fn the_tracers_are_told_and_no_other_program_of_the_passes() {
        assert!(TRACERS.windows(2).all(|w| w[0] < w[1]), "in order");
        assert!(TRACERS.iter().all(|h| is_tracer(h)));
        for other in [
            "b1eb5db361c10621",
            "2620618869072a85",
            "559d9f0184e15fe3",
            "e6ac855a4cddb16d",
        ] {
            assert!(!is_tracer(other), "{other}");
        }
    }

    #[test]
    fn history_slots_match_documented_descriptor_offsets() {
        assert_eq!(TABLE, 1);
        assert_eq!(HISTORY, [10, 11]);
    }
}
