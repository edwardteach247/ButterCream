//! RT-CYCLE (`LARP_PROBE_FRAME_WORD`, ported from `Mangrove origin/vir`, GPL-3.0-or-later):
//! overrides the screen-probe frame word on the GPU without mutating title RAM or touching
//! any shader translation / shader cache.
//!
//! Target compute programs reading their frame word at constant-buffer byte offset `AT = 0x28`
//! from user-data table dword `TABLE_DWORD = 5`:
//! - `b538852f58c99307` (`ActivateProbes`, table entry `0x100 / 32 = 8`)
//! - `39f0e9aeb156a61c` (`ActivateRays`, table entry `0x200 / 32 = 16`)
//! - `cb6adcc6da2613ff` (`EvaluateRayRequests`, table entry `0x200 / 32 = 16`)
//!
//! Supported values for `LARP_PROBE_FRAME_WORD`:
//! - unset / `0` / `off` (default): disabled (1 atomic/OnceLock check on compute binds)
//! - `cycle4` / `cycle8` / `cycle16`: replaces whole frame dword with `frame % N`
//! - `long` / `scramble`: replaces high 2 bytes (keeping bits 0..7 probe grid shift)
//! - `freeze` / `alternate` / `alternate-cycle8`: diagnostic controls

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, Once, OnceLock};

/// Environment variable name (`pipeline/manifest.rs` allowlisted — zero shader cache impact).
pub(crate) const SWITCH: &str = "LARP_PROBE_FRAME_WORD";

/// Console user-data dword naming the descriptor table (`s5` / `t1Base`).
pub(crate) const TABLE_DWORD: u32 = 5;

/// Byte offset of the frame word inside the target constant view.
pub(crate) const AT: u32 = 0x28;

/// Frames per half-spell for diagnostic `alternate` / `alternate-cycle8` modes.
pub(crate) const SPELL: u32 = 128;

/// Presents before warning if the switch did not match/place any target program.
const WAIT: u64 = 600;
const NEVER: u64 = u64::MAX;

struct Target {
    hash: &'static str,
    entry: u32,
}

const TARGETS: [Target; 3] = [
    Target { hash: "b538852f58c99307", entry: 0x100 / 32 }, // ActivateProbes
    Target { hash: "39f0e9aeb156a61c", entry: 0x200 / 32 }, // ActivateRays
    Target { hash: "cb6adcc6da2613ff", entry: 0x200 / 32 }, // EvaluateRayRequests
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Long,
    Scramble,
    Cycle(u32),
    Freeze,
    Alternate,
    AlternateCycle(u32),
}

fn parse(value: Option<&str>) -> Result<Mode, &str> {
    match value.unwrap_or("").trim() {
        "" | "0" | "off" => Ok(Mode::Off),
        "long" => Ok(Mode::Long),
        "scramble" => Ok(Mode::Scramble),
        "cycle4" => Ok(Mode::Cycle(4)),
        "cycle8" => Ok(Mode::Cycle(8)),
        "cycle16" => Ok(Mode::Cycle(16)),
        "alternate-cycle8" => Ok(Mode::AlternateCycle(8)),
        "freeze" => Ok(Mode::Freeze),
        "alternate" => Ok(Mode::Alternate),
        other => Err(other),
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        let m = parse(value.as_deref()).unwrap_or_else(|v| {
            tracing::warn!(
                "{SWITCH}=\"{v}\" is none of long, scramble, cycle4, cycle8, cycle16, freeze, alternate, \
                 alternate-cycle8: keeping title's frame word"
            );
            Mode::Off
        });
        if m != Mode::Off {
            tracing::info!(
                mode = value.as_deref().unwrap_or("").trim(),
                "{SWITCH}: active for ActivateProbes / ActivateRays / EvaluateRayRequests"
            );
        }
        m
    })
}

/// Fast-path check: `false` (1 OnceLock load) when `LARP_PROBE_FRAME_WORD` is off.
#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// Byte patch applied onto a per-bind card constant buffer copy at offset `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    pub(crate) at: u32,
    bytes: [u8; 4],
    len: usize,
}

impl Change {
    #[inline]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    #[inline]
    pub(crate) fn whole(at: u32, v: u32) -> Change {
        Change { at, bytes: v.to_le_bytes(), len: 4 }
    }

    #[cfg(test)]
    fn of(&self, before: u32) -> u32 {
        let mut w = before.to_le_bytes();
        let from = (self.at - (self.at & !3)) as usize;
        w[from..from + self.len].copy_from_slice(self.bytes());
        u32::from_le_bytes(w)
    }
}

fn mixed(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

fn change_of(mode: Mode, n: u32) -> Option<Change> {
    let high = |v: u32| Change { at: AT + 1, bytes: [v as u8, (v >> 8) as u8, 0, 0], len: 2 };
    let whole = |v: u32| Change::whole(AT, v);
    match mode {
        Mode::Off => None,
        Mode::Long => Some(high(n)),
        Mode::Scramble => Some(high(mixed(n.wrapping_add(1)))),
        Mode::Cycle(of) => Some(whole(n % of)),
        Mode::AlternateCycle(_) if (n / SPELL).is_multiple_of(2) => None,
        Mode::AlternateCycle(of) => Some(whole(n % of)),
        Mode::Freeze => Some(whole(0)),
        Mode::Alternate if (n / SPELL).is_multiple_of(2) => Some(whole(0)),
        Mode::Alternate => Some(whole(mixed(n.wrapping_add(1)))),
    }
}

/// Cached `(pipeline_ptr, translated_ptr) -> Option<(target_idx, table_entry)>`.
pub(crate) fn target_of(
    pipeline: usize,
    translated: usize,
    hash: impl FnOnce() -> Option<String>,
) -> Option<(usize, u32)> {
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), Option<(usize, u32)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (pipeline, translated);
    if let Some(&cached) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return cached;
    }
    let found = hash().and_then(|h| {
        TARGETS
            .iter()
            .enumerate()
            .find(|(_, t)| t.hash == h)
            .map(|(idx, t)| (idx, t.entry))
    });
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, found);
    found
}

static FRAMES: AtomicU32 = AtomicU32::new(0);

fn frame(first: bool, present: u64) -> u32 {
    if !first {
        return FRAMES.load(Relaxed);
    }
    let n = FRAMES.fetch_add(1, Relaxed).wrapping_add(1);
    if n.is_multiple_of(SPELL) {
        let odd = !(n / SPELL).is_multiple_of(2);
        let what = match mode() {
            Mode::Alternate => Some(if odd { "random in each frame" } else { "frozen at 0" }),
            Mode::AlternateCycle(_) => Some(if odd { "a cycle of 8" } else { "the title's" }),
            _ => None,
        };
        if let Some(what) = what {
            tracing::info!("{SWITCH}: from frame {n} (present {present}) screen probes' frame word is {what}");
        }
    }
    n
}

/// Returns the byte patch for `target` (`0` = `ActivateProbes` increments the frame counter).
pub(crate) fn next_change(target: usize, present: u64) -> Option<Change> {
    if !on() {
        return None;
    }
    WATCH.bound(present);
    let n = frame(target == 0, present);
    change_of(mode(), n)
}

/// Once-per-present watch tick so a silent miss is logged once after `WAIT` presents.
pub(crate) fn tick_present(present: u64) {
    if !on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(NEVER);
    if LAST.swap(present, Relaxed) != present {
        WATCH.tick(present);
    }
}

pub(crate) static WATCH: Watch = Watch::new();

pub(crate) struct Watch {
    start: AtomicU64,
    bound: AtomicU64,
    placed: AtomicBool,
    said_placed: Once,
    said_missed: Once,
}

impl Watch {
    const fn new() -> Self {
        Self {
            start: AtomicU64::new(NEVER),
            bound: AtomicU64::new(NEVER),
            placed: AtomicBool::new(false),
            said_placed: Once::new(),
            said_missed: Once::new(),
        }
    }

    fn bound(&self, present: u64) {
        let _ = self.bound.compare_exchange(NEVER, present, Relaxed, Relaxed);
    }

    pub(crate) fn placed(&self, done: bool) {
        if done {
            self.placed.store(true, Relaxed);
            self.said_placed.call_once(|| {
                tracing::info!("{SWITCH}: changed constant copy placed for screen-probe compute bind");
            });
        }
    }

    fn tick(&self, present: u64) {
        if self.placed.load(Relaxed) {
            return;
        }
        let _ = self.start.compare_exchange(NEVER, present, Relaxed, Relaxed);
        let start = self.start.load(Relaxed);
        let bound = self.bound.load(Relaxed);
        if bound == NEVER && present.saturating_sub(start) >= WAIT {
            self.said_missed.call_once(|| {
                tracing::warn!("{SWITCH}: no screen-probe target program was bound within {WAIT} presents");
            });
        } else if bound != NEVER && present.saturating_sub(bound) >= WAIT {
            self.said_missed.call_once(|| {
                tracing::warn!("{SWITCH}: target programs bound, but no constant override was placed within {WAIT} presents");
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_modes_and_rejects_unknown() {
        assert_eq!(parse(None), Ok(Mode::Off));
        assert_eq!(parse(Some("")), Ok(Mode::Off));
        assert_eq!(parse(Some("0")), Ok(Mode::Off));
        assert_eq!(parse(Some("off")), Ok(Mode::Off));
        assert_eq!(parse(Some("long")), Ok(Mode::Long));
        assert_eq!(parse(Some("scramble")), Ok(Mode::Scramble));
        assert_eq!(parse(Some("cycle4")), Ok(Mode::Cycle(4)));
        assert_eq!(parse(Some("cycle8")), Ok(Mode::Cycle(8)));
        assert_eq!(parse(Some("cycle16")), Ok(Mode::Cycle(16)));
        assert_eq!(parse(Some("alternate-cycle8")), Ok(Mode::AlternateCycle(8)));
        assert_eq!(parse(Some("freeze")), Ok(Mode::Freeze));
        assert_eq!(parse(Some("alternate")), Ok(Mode::Alternate));
        assert_eq!(parse(Some("cycle5")), Err("cycle5"));
        assert_eq!(parse(Some("1")), Err("1"));
    }

    #[test]
    fn cycle8_repeats_with_exact_period_and_covers_all_grid_shifts() {
        let words: Vec<u32> = (0..64u32)
            .map(|n| change_of(Mode::Cycle(8), n).unwrap().of(n % 32))
            .collect();
        assert!(words.iter().zip(&words[8..]).all(|(a, b)| a == b));
        assert!(!words.iter().zip(&words[4..]).all(|(a, b)| a == b));
        for shift in 0..4 {
            assert_eq!(words[..8].iter().filter(|&&w| w & 3 == shift).count(), 2);
        }
    }

    #[test]
    fn long_preserves_low_byte_grid_shift() {
        let c = change_of(Mode::Long, 0x1234).unwrap();
        assert_eq!((c.at, c.bytes()), (AT + 1, &[0x34, 0x12][..]));
        assert_eq!(c.of(0xaa00_00bb), 0xaa12_34bb);
    }
}
