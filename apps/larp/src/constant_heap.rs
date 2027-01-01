// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `47-clancy-larp` (`8e5eda6`, ka1qux, GPL-3.0-or-later).
//! Read-only watcher for the title's per-instance shader constant heap bitmap.
//!
//! The bitmap allocator (`+0x0F9F00`) hands out 16-byte units and fails without
//! returning null when exhausted. This thread samples the bitmap four times a
//! second via `ReadProcessMemory` (zero writes, zero faults on teardown), logs
//! a once-a-minute free/fragmentation summary, and emits edge-triggered
//! warnings when free units fall below 10%, hit 0, or lose any 64 KiB run.
//!
//! `LARP_CONSTANT_HEAP_WATCH=0|off|false|no` disables (default ON).

use std::time::{Duration, Instant};

use larp_game::hooks::ConstantHeap;

const SWITCH: &str = "LARP_CONSTANT_HEAP_WATCH";
const SAMPLE_EVERY: Duration = Duration::from_millis(250);
const LINE_EVERY: Duration = Duration::from_secs(60);
const UNIT: u64 = 16;
const MOST_WORDS: u32 = 1 << 20;
const LOW_PERMILLE: u64 = 100;
const REARM_PERMILLE: u64 = 150;
const SHORT_RUN: u32 = 4096;
const REARM_RUN: u32 = 2 * SHORT_RUN;
const REFUSED_COUNTS: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Tally {
    pub free: u32,
    pub longest: u32,
}

fn longest_in(mut word: u32) -> u32 {
    let mut n = 0;
    while word != 0 {
        word &= word << 1;
        n += 1;
    }
    n
}

pub(crate) fn tally(words: &[u32], units: u32) -> Tally {
    let whole = (units / 32) as usize;
    let rest = units % 32;
    let mut free = 0u32;
    let mut longest = 0u32;
    let mut run = 0u32;
    for (i, &word) in words.iter().enumerate().take(whole + usize::from(rest != 0)) {
        let word = if i == whole { word & ((1u32 << rest) - 1) } else { word };
        free += word.count_ones();
        match word {
            u32::MAX => run += 32,
            0 => {
                longest = longest.max(run);
                run = 0;
            }
            _ => {
                longest = longest.max(run + word.trailing_ones());
                if longest < 31 {
                    longest = longest.max(longest_in(word));
                }
                run = word.leading_ones();
            }
        }
    }
    Tally { free, longest: longest.max(run) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Change {
    Low,
    Empty,
    Recovered,
    Short,
    Long,
}

#[derive(Debug)]
pub(crate) struct Alarm {
    low_armed: bool,
    empty_armed: bool,
    short_armed: bool,
}

impl Default for Alarm {
    fn default() -> Self {
        Self { low_armed: true, empty_armed: true, short_armed: true }
    }
}

impl Alarm {
    pub(crate) fn sample(&mut self, t: Tally, units: u32) -> [Option<Change>; 2] {
        [self.free(t.free, units), self.run(t.longest)]
    }

    fn free(&mut self, free: u32, units: u32) -> Option<Change> {
        if units == 0 {
            return None;
        }
        let permille = u64::from(free) * 1000 / u64::from(units);
        if free == 0 && self.empty_armed {
            self.empty_armed = false;
            self.low_armed = false;
            return Some(Change::Empty);
        }
        if permille < LOW_PERMILLE && self.low_armed {
            self.low_armed = false;
            return Some(Change::Low);
        }
        if permille >= REARM_PERMILLE && !self.low_armed {
            self.low_armed = true;
            self.empty_armed = true;
            return Some(Change::Recovered);
        }
        None
    }

    fn run(&mut self, longest: u32) -> Option<Change> {
        if longest < SHORT_RUN && self.short_armed {
            self.short_armed = false;
            return Some(Change::Short);
        }
        if longest >= REARM_RUN && !self.short_armed {
            self.short_armed = true;
            return Some(Change::Long);
        }
        None
    }
}

fn percent(free: u32, units: u32) -> f64 {
    if units == 0 { 0.0 } else { f64::from(free) * 100.0 / f64::from(units) }
}

fn kib(units: u32) -> u64 {
    u64::from(units) * UNIT >> 10
}

#[cfg(windows)]
fn copy(addr: usize, out: &mut [u32]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let len = size_of_val(out);
    if addr == 0 || len == 0 || addr.checked_add(len).is_none() {
        return false;
    }
    let mut done = 0;
    // SAFETY: `out` owns `len` writable bytes; the kernel validates `addr`.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), addr as _, out.as_mut_ptr().cast(), len, &mut done)
    };
    ok != 0 && done == len
}

#[cfg(not(windows))]
fn copy(_addr: usize, _out: &mut [u32]) -> bool {
    false
}

#[cfg(windows)]
fn lower_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
    };
    // SAFETY: pseudo handle for the calling watcher thread.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
}

#[cfg(not(windows))]
fn lower_priority() {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Globals {
    made: bool,
    heap_bytes: u64,
    words_at: usize,
    words: u32,
    units: u32,
}

/// # Safety
/// `base` is the mapped image of the build `table` describes.
unsafe fn read_globals(base: usize, table: &ConstantHeap) -> Globals {
    // SAFETY: verified retail globals inside the mapped image.
    unsafe {
        Globals {
            made: ((base + table.made) as *const u8).read_volatile() != 0,
            heap_bytes: ((base + table.heap + 8) as *const u64).read_volatile(),
            words_at: ((base + table.bitmap) as *const usize).read_volatile(),
            words: ((base + table.bitmap + 8) as *const u32).read_volatile(),
            units: ((base + table.bitmap + 0xC) as *const u32).read_volatile(),
        }
    }
}

fn plausible(g: &Globals) -> bool {
    g.made
        && g.words_at != 0
        && g.words_at.is_multiple_of(4)
        && g.units != 0
        && u64::from(g.units) * UNIT <= g.heap_bytes
        && g.words == g.units.div_ceil(32)
        && g.words <= MOST_WORDS
}

fn say(change: Change, t: Tally, units: u32) {
    match change {
        Change::Empty => tracing::warn!(
            "constant heap: 0 free units of {units}: title allocator may hand out memory outside heap"
        ),
        Change::Low => tracing::warn!(
            "constant heap: below 10% free: {} / {units} units ({:.1}%, {} KiB), longest run {} units",
            t.free,
            percent(t.free, units),
            kib(t.free),
            t.longest
        ),
        Change::Recovered => tracing::info!(
            "constant heap: recovered: {} / {units} units ({:.1}%)",
            t.free,
            percent(t.free, units)
        ),
        Change::Short => tracing::warn!(
            "constant heap: no {SHORT_RUN}-unit ({} KiB) run left: longest {} units, {} / {units} free ({:.1}%)",
            kib(SHORT_RUN),
            t.longest,
            t.free,
            percent(t.free, units)
        ),
        Change::Long => tracing::info!(
            "constant heap: {SHORT_RUN}+ unit run available again (longest {})",
            t.longest
        ),
    }
}

unsafe fn run(base: usize, table: ConstantHeap) {
    let mut words: Vec<u32> = Vec::new();
    let mut alarm = Alarm::default();
    let mut said_made: Option<(usize, u32)> = None;
    let mut since = Instant::now();
    let mut lowest: Option<(Tally, u32)> = None;
    let mut samples = 0u32;
    let mut slowest = Duration::ZERO;
    let mut refused_in_a_row = 0u32;
    let mut refused = false;
    let mut held: Option<(Tally, Globals)> = None;
    loop {
        std::thread::sleep(SAMPLE_EVERY);
        // SAFETY: `base` stays mapped for process lifetime.
        let g = unsafe { read_globals(base, &table) };
        if !plausible(&g) {
            held = None;
            if g.made && g.words_at != 0 {
                refused_in_a_row += 1;
                if refused_in_a_row >= REFUSED_COUNTS && !refused {
                    refused = true;
                    tracing::warn!(
                        "constant heap: bitmap globals implausible (at {:#x}, {} words, {} units, heap {} B); skipping",
                        g.words_at,
                        g.words,
                        g.units,
                        g.heap_bytes
                    );
                }
            } else {
                refused_in_a_row = 0;
            }
            continue;
        }
        refused_in_a_row = 0;
        if refused {
            refused = false;
            tracing::info!("constant heap: bitmap globals readable again");
        }
        let began = Instant::now();
        words.resize(g.words as usize, 0);
        if !copy(g.words_at, &mut words) {
            held = None;
            continue;
        }
        // SAFETY: verify globals unchanged across `ReadProcessMemory`.
        if unsafe { read_globals(base, &table) } != g {
            held = None;
            continue;
        }
        let now = tally(&words, g.units);
        slowest = slowest.max(began.elapsed());
        samples += 1;
        if said_made != Some((g.words_at, g.units)) {
            said_made = Some((g.words_at, g.units));
            let expected_mib =
                crate::record_room::constant_room_expected_mib(crate::poolfix::material_pool_grown());
            tracing::info!(
                "constant heap: watching {} units ({} KiB; heap {} KiB, expected ~{expected_mib} MiB), {} bitmap words ({SWITCH}=0 disables)",
                g.units,
                kib(g.units),
                g.heap_bytes >> 10,
                g.words
            );
        }
        let Some((t, _)) = held.replace((now, g)).filter(|(_, then)| *then == g) else {
            continue;
        };
        if lowest.is_none_or(|(low, _)| t.free < low.free) {
            lowest = Some((t, g.units));
        }
        for change in alarm.sample(t, g.units).into_iter().flatten() {
            say(change, t, g.units);
        }
        if since.elapsed() >= LINE_EVERY {
            since = Instant::now();
            if let Some((low, units)) = lowest.take() {
                tracing::info!(
                    "constant heap: free {} / {units} units ({:.1}%, {} KiB), min last min {} ({:.1}%, run {}); longest run {}; {samples} samples, max {} us",
                    t.free,
                    percent(t.free, units),
                    kib(t.free),
                    low.free,
                    percent(low.free, units),
                    low.longest,
                    t.longest,
                    slowest.as_micros()
                );
            }
            samples = 0;
            slowest = Duration::ZERO;
        }
    }
}

/// Starts the read-only constant-heap watcher unless `LARP_CONSTANT_HEAP_WATCH=0`.
pub fn watch(blake3_hex: &str, base: usize) {
    if !super::env_on_unless_zero(SWITCH) {
        tracing::info!("constant heap: disabled ({SWITCH}=0)");
        return;
    }
    let Some(table) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.constant_heap) else {
        tracing::debug!("constant heap: no table for this build");
        return;
    };
    let f = &table.allocator;
    // SAFETY: mapped image of `blake3_hex` verified before title threads run.
    let found = unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) };
    if found != f.entry {
        tracing::warn!(
            "constant heap: allocator at title+{:#x} differs ({found:02x?}); watcher skipped",
            f.rva
        );
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-constant-heap".into())
        .spawn(move || {
            lower_priority();
            // SAFETY: title image remains mapped for process lifetime.
            unsafe { run(base, table) };
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tally_counts_free_units_and_longest_cross_word_runs() {
        assert_eq!(tally(&[u32::MAX, 0, 0x8000_0001], 96), Tally { free: 34, longest: 32 });
        assert_eq!(tally(&[u32::MAX, u32::MAX, u32::MAX], 70), Tally { free: 70, longest: 70 });
        assert_eq!(tally(&[0, 0, 0xFFFF_FFC0], 70), Tally { free: 0, longest: 0 });
        assert_eq!(tally(&[0xF000_0000, 0x0000_000F], 64).longest, 8);
        assert_eq!(tally(&[0b0111_1110_0110], 32).longest, 6);
        assert_eq!(tally(&[0x8000_0000, u32::MAX, 0x1], 96).longest, 34);
    }

    #[test]
    fn alarm_is_edge_triggered_with_hysteresis() {
        let mut alarm = Alarm::default();
        assert_eq!(alarm.sample(Tally { free: 500, longest: REARM_RUN }, 1000), [None, None]);
        assert_eq!(alarm.sample(Tally { free: 99, longest: REARM_RUN }, 1000), [Some(Change::Low), None]);
        assert_eq!(alarm.sample(Tally { free: 50, longest: REARM_RUN }, 1000), [None, None]);
        assert_eq!(alarm.sample(Tally { free: 120, longest: REARM_RUN }, 1000), [None, None]);
        assert_eq!(alarm.sample(Tally { free: 0, longest: REARM_RUN }, 1000), [Some(Change::Empty), None]);
        assert_eq!(alarm.sample(Tally { free: 0, longest: REARM_RUN }, 1000), [None, None]);
        assert_eq!(alarm.sample(Tally { free: 150, longest: REARM_RUN }, 1000), [Some(Change::Recovered), None]);
        assert_eq!(alarm.sample(Tally { free: 500, longest: SHORT_RUN - 1 }, 1000), [None, Some(Change::Short)]);
        assert_eq!(alarm.sample(Tally { free: 500, longest: REARM_RUN - 1 }, 1000), [None, None]);
        assert_eq!(alarm.sample(Tally { free: 500, longest: REARM_RUN }, 1000), [None, Some(Change::Long)]);
    }

    #[test]
    fn plausible_rejects_bad_globals() {
        let good = Globals {
            made: true,
            heap_bytes: 18 << 20,
            words_at: 0x1000,
            words: 36_864,
            units: 1_179_648,
        };
        assert!(plausible(&good));
        assert!(!plausible(&Globals { made: false, ..good }));
        assert!(!plausible(&Globals { words_at: 0x1002, ..good }));
        assert!(!plausible(&Globals { words: 36_865, ..good }));
        assert!(!plausible(&Globals { heap_bytes: (18 << 20) - 16, ..good }));
        let expanded_64m = Globals {
            made: true,
            heap_bytes: 64 << 20,
            words_at: 0x1000,
            words: 131_072,
            units: 4_194_304,
        };
        assert!(plausible(&expanded_64m));
        let expanded_27m = Globals {
            made: true,
            heap_bytes: 27 << 20,
            words_at: 0x1000,
            words: 55_296,
            units: 1_769_472,
        };
        assert!(plausible(&expanded_27m));
    }
}
