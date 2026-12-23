//! Coordinated PC-memory relief (`01-vodka 8293e0ca`, `f1a64c91`, `b962f660`,
//! `W17A-4`): one once-a-second order in which memory nothing uses is returned
//! when physical RAM or commit runs short, keeping frame/present threads free of
//! blocking driver destruction or decommits.
//!
//! | Free RAM / commit | Action |
//! | --- | --- |
//! | below 2 GiB | no heap is made ahead of need; opt-in driver cache retrim runs first (only when `LARP_DRIVER_CACHE_RETRIM=1`, `W15A-0` preserved) |
//! | still low [`HEAD_START`] s later (or commit short / critical) | kept streaming pages step down 64 MiB/250 ms off the present thread; idle PC heap spares offered singly |
//! | below 1 GiB | critical relief immediately |
//!
//! Recovery uses 3 GiB hysteresis (`heaps::low_ram` / `COMMIT_SHORT`) and
//! 1.5 GiB for `Level::Critical`. Log lines read only atomics and OS process
//! memory info — never querying DXGI/driver video-memory budgets.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

const GIB: u64 = 1 << 30;
/// Seconds the driver cache's pages have to bring RAM back before anything
/// the layer would have to remake is released.
const HEAD_START: u32 = 2;
/// Commit under which commit itself is short: file pages cannot help commit.
const COMMIT_SHORT: u64 = 3 * GIB;
/// Commit or RAM under this waits for nothing.
const CRITICAL: u64 = GIB;
const CRITICAL_OVER: u64 = 3 * GIB / 2;
/// Minimum interval between level-change log lines.
const LINE_MS: u64 = 10_000;
/// Minimum interval between steady-state relief log lines.
const GIVEN_MS: u64 = 60_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Memory {
    pub(crate) total: u64,
    pub(crate) free: u64,
    pub(crate) commit_limit: u64,
    pub(crate) commit_free: u64,
}

/// The PC's physical memory and commit in bytes, `None` if the query fails.
pub(crate) fn memory() -> Option<Memory> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `dwLength` names the size of the provided output structure.
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(Memory {
        total: m.ullTotalPhys,
        free: m.ullAvailPhys,
        commit_limit: m.ullTotalPageFile,
        commit_free: m.ullAvailPageFile,
    })
}

/// The process's working set and committed private bytes (`0` if unknown).
pub(crate) fn process() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut p = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a writable structure of the declared size.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) };
    (p.WorkingSetSize as u64, p.PagefileUsage as u64)
}

/// Where memory given back under pressure came from.
#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(crate) enum Source {
    KeptPages = 0,
    #[allow(dead_code)] // Wire in unowned `mips.rs` when coordinator integrates.
    ReadBuffers = 1,
    Heaps = 2,
}

static GIVEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Counts `bytes` released only because the PC is short of memory.
pub(crate) fn gave(source: Source, bytes: u64) {
    GIVEN[source as usize].fetch_add(bytes, Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Level {
    #[default]
    Normal,
    Low,
    Critical,
}

/// `low` is the shared low-RAM hysteresis decision (`heaps::low_ram`).
/// A failed sample keeps the previous non-normal level.
fn level(previous: Level, low: bool, headroom: Option<(u64, u64)>) -> Level {
    if !low {
        return Level::Normal;
    }
    let Some((commit, physical)) = headroom else {
        return if previous == Level::Normal {
            Level::Low
        } else {
            previous
        };
    };
    let over = if previous == Level::Critical {
        CRITICAL_OVER
    } else {
        CRITICAL
    };
    if commit.min(physical) < over {
        Level::Critical
    } else {
        Level::Low
    }
}

#[derive(Default)]
struct Relief {
    level: Level,
    /// Seconds short of memory without a break.
    seconds: u32,
    /// The driver cache trimmer was started when this stretch began.
    cache_first: bool,
}

impl Relief {
    /// Returns whether the layer's own reserves should be released this second.
    fn step(
        &mut self,
        low: bool,
        headroom: Option<(u64, u64)>,
        ask_cache: impl FnOnce() -> bool,
    ) -> bool {
        self.level = level(self.level, low, headroom);
        if !low {
            (self.seconds, self.cache_first) = (0, false);
            return false;
        }
        let asked = ask_cache();
        if self.seconds == 0 {
            self.cache_first = asked;
        }
        self.seconds = self.seconds.saturating_add(1);
        // File pages cannot help commit pressure.
        let commit_short = headroom.is_none_or(|(commit, _)| commit < COMMIT_SHORT);
        commit_short || self.level == Level::Critical || !self.cache_first || self.seconds > HEAD_START
    }
}

#[derive(Default)]
struct Said {
    level: Level,
    at: Option<u64>,
}

impl Said {
    /// `given`: something went back since the last line.
    fn due(&mut self, level: Level, given: bool, now: u64) -> bool {
        let wait = if level != self.level {
            LINE_MS
        } else if given {
            GIVEN_MS
        } else {
            return false;
        };
        if self.at.is_some_and(|at| now.saturating_sub(at) < wait) {
            return false;
        }
        (self.level, self.at) = (level, Some(now));
        true
    }
}

static GIVING: AtomicBool = AtomicBool::new(false);

/// Whether the layer is actively returning its own reserves right now.
pub(crate) fn giving() -> bool {
    GIVING.load(Relaxed)
}

/// Public 1 s housekeeping hook for `host.rs`. Evaluates PC memory relief,
/// updates `heaps::low_ram()` and `GIVING`, triggers off-thread kept-page
/// trimming and single-heap idle spare offers when `give` is true, and logs
/// pressure transitions using atomics + OS memory counters only.
pub fn tick(low: bool, headroom: Option<(u64, u64)>) -> bool {
    crate::heaps::set_low_ram(low);
    let give = second(low, headroom);
    if give {
        crate::pager::reclaim_kept();
        crate::heaps::offer_idle_pc_spares();
    }
    give
}

/// Once a second, with the shared low-RAM sample: requests opt-in driver cache
/// relief first (no-op unless `LARP_DRIVER_CACHE_RETRIM=1`), and reports whether
/// the layer's own reserves should be released too.
pub(crate) fn second(low: bool, headroom: Option<(u64, u64)>) -> bool {
    static STATE: Mutex<(Relief, Said)> = Mutex::new((
        Relief {
            level: Level::Normal,
            seconds: 0,
            cache_first: false,
        },
        Said {
            level: Level::Normal,
            at: None,
        },
    ));
    let (own, before, now) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let (relief, said) = &mut *state;
        let own = relief.step(low, headroom, || crate::drivercache::on_low_ram(headroom));
        let before = said.level;
        (
            own,
            before,
            said.due(relief.level, given(), crate::host::now_ms())
                .then_some(relief.level),
        )
    };
    GIVING.store(own, Relaxed);
    if let Some(now) = now {
        line(&if before == now {
            format!("still {now:?}")
        } else {
            format!("{before:?} to {now:?}")
        });
    }
    own
}

/// Once when the gameplay device is initialized.
pub fn start() {
    line("at the start");
}

/// At exit: emits any unlogged relief totals using counters only so a hung
/// driver cannot stall shutdown.
pub fn end() {
    if given() {
        let [pages, reads, heaps] = take_given_mb();
        tracing::info!(
            let_go_pages_mb = pages,
            let_go_reads_mb = reads,
            let_go_heaps_mb = heaps,
            "PC memory: let go for want of it since the last line, at the end (estimates)"
        );
    }
}

fn given() -> bool {
    GIVEN.iter().any(|n| n.load(Relaxed) != 0)
}

fn take_given_mb() -> [u64; 3] {
    GIVEN.each_ref().map(|n| n.swap(0, Relaxed) >> 20)
}

/// PC-side memory only: atomics and OS process counters, never querying DXGI
/// or D3D12 driver video-memory budgets.
fn line(when: &str) {
    let mb = |b: u64| b >> 20;
    let m = memory().unwrap_or_default();
    let (working_set, private) = process();
    let [pages, reads, heaps] = take_given_mb();
    tracing::info!(
        pressure = when,
        ram_mb = mb(m.total),
        ram_free_mb = mb(m.free),
        commit_limit_mb = mb(m.commit_limit),
        commit_free_mb = mb(m.commit_free),
        game_ram_mb = mb(working_set),
        game_commit_mb = mb(private),
        held_pages_mb = ?crate::pager::kept_bytes().map(mb),
        driver_cache_mapped_mb = crate::drivercache::last_mapped_mb(),
        let_go_pages_mb = pages,
        let_go_reads_mb = reads,
        let_go_heaps_mb = heaps,
        "PC memory: free, held by the layer, and let go for want of it since the last line (estimates)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn both(n: u64) -> Option<(u64, u64)> {
        Some((n, n))
    }

    /// Short of RAM alone, with a large page file.
    const fn ram_only(physical: u64) -> Option<(u64, u64)> {
        Some((40 * GIB, physical))
    }

    #[test]
    fn the_driver_cache_goes_first_and_the_rest_only_if_ram_stays_low() {
        let mut relief = Relief::default();
        assert!(!relief.step(false, both(8 * GIB), || panic!("RAM is not low")));
        for _ in 0..HEAD_START {
            assert!(!relief.step(true, ram_only(3 * GIB / 2), || true));
        }
        // The trimmer's cooldown refuses a second pass: no new head start.
        assert!(relief.step(true, ram_only(3 * GIB / 2), || false));
        // Its pages were enough: nothing else is given back.
        assert!(!relief.step(false, both(4 * GIB), || panic!("RAM is not low")));
        assert!(!relief.step(true, ram_only(3 * GIB / 2), || true));
    }

    #[test]
    fn nothing_waits_without_a_driver_cache_or_when_critical() {
        let mut relief = Relief::default();
        assert!(relief.step(true, ram_only(3 * GIB / 2), || false));
        let mut relief = Relief::default();
        assert!(relief.step(true, ram_only(CRITICAL - 1), || true));
        // Commit alone can be critical too.
        let mut relief = Relief::default();
        assert!(relief.step(true, Some((CRITICAL - 1, 8 * GIB)), || true));
    }

    #[test]
    fn short_commit_waits_for_no_file_pages() {
        for commit in [CRITICAL, 2 * GIB - 1, COMMIT_SHORT - 1] {
            assert!(
                Relief::default().step(true, Some((commit, 3 * GIB / 2)), || true),
                "{commit}"
            );
        }
        assert!(Relief::default().step(true, None, || true), "not known to be free");
        // It can run short during the head start as well.
        let mut relief = Relief::default();
        assert!(!relief.step(true, Some((COMMIT_SHORT, 3 * GIB / 2)), || true));
        assert!(relief.step(true, Some((COMMIT_SHORT - 1, 3 * GIB / 2)), || false));
    }

    #[test]
    fn levels_do_not_flap_at_the_critical_threshold() {
        assert_eq!(level(Level::Normal, true, both(CRITICAL)), Level::Low);
        assert_eq!(level(Level::Low, true, both(CRITICAL - 1)), Level::Critical);
        assert_eq!(level(Level::Critical, true, both(CRITICAL_OVER - 1)), Level::Critical);
        assert_eq!(level(Level::Critical, true, both(CRITICAL_OVER)), Level::Low);
        assert_eq!(level(Level::Critical, true, None), Level::Critical);
        assert_eq!(level(Level::Normal, true, None), Level::Low);
        assert_eq!(level(Level::Critical, false, both(0)), Level::Normal);
    }

    #[test]
    fn a_change_is_said_once_and_a_hovering_level_not_every_second() {
        let mut said = Said::default();
        assert!(!said.due(Level::Normal, false, 0));
        assert!(said.due(Level::Low, false, 1_000));
        assert!(!said.due(Level::Low, false, 600_000));
        assert!(said.due(Level::Critical, true, 601_000));
        assert!(!said.due(Level::Low, true, 602_000));
        assert!(!said.due(Level::Critical, false, 611_000), "back at the level last said");
        assert!(said.due(Level::Normal, false, 611_000));
        // What goes while the level stays is said once a minute.
        assert!(!said.due(Level::Normal, true, 670_999));
        assert!(said.due(Level::Normal, true, 671_000));
    }
}
