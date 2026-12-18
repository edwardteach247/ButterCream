//! `LARP_VIEW_FINISH_GUARD=1|report` (opt-in, **OFF by default**; read at start):
//! bounds the title's per-item view-finish instance-map probe (`title+0x50EB750`),
//! preventing infinite loops and 30 s watchdog kills when a key is absent from
//! the frame's SwissTable map (`57-larp-more-better af6892c`, W11C+-4).
//!
//! Only build 1.0.2.1 is supported; any other build or byte mismatch leaves the
//! title untouched.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const KNOWN_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const ENV_VAR: &str = "LARP_VIEW_FINISH_GUARD";

/// Per-item view-finish fill (`push r15; push r14; push r13`).
const FILL: usize = 0x50E_B750;
const FILL_ENTRY: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

/// Frame instance map globals (group count, entry count, groups pointer).
const MAP_COUNT: usize = 0x876_FC48;
const MAP_ENTRIES: usize = 0x876_FC4C;
const MAP_GROUPS: usize = 0x876_FC50;
const GROUP: usize = 0x90;
const MAP_MOST: u32 = 1 << 20;

/// Pool descriptor table and object/descriptor offsets.
const POOLS: usize = 0xABB_E7C0;
const POOL_COUNT: u8 = 32;
const POOL_AT: usize = 0x30;
const STRIDE_AT: usize = 8;
const GENERATIONS_AT: usize = 0x28;
const NO_OBJECT: u32 = 0x1FFFF;

const OFF: usize = 0;
const REPORT: usize = 1;
const ACT: usize = 2;
static MODE: AtomicUsize = AtomicUsize::new(OFF);
static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TSC_PER_US: AtomicU64 = AtomicU64::new(1);

static FRAMES: AtomicU64 = AtomicU64::new(0);
static LOOKUPS: AtomicU64 = AtomicU64::new(0);
static TICKS: AtomicU64 = AtomicU64::new(0);
static ABSENT: AtomicU64 = AtomicU64::new(0);
static SECOND_LOOK: AtomicU64 = AtomicU64::new(0);
static UNCHECKED: AtomicU64 = AtomicU64::new(0);
static FOUND_AFTER_ABSENT: AtomicU64 = AtomicU64::new(0);

const FLUSH: u64 = 64;
thread_local! {
    static PENDING: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

struct Window {
    at: Instant,
    frames: u64,
    lookups: u64,
    ticks: u64,
    absent: u64,
}
static WINDOW: Mutex<Option<Window>> = Mutex::new(None);
const LINE_EVERY: Duration = Duration::from_secs(5);

fn parse_mode(value: Option<&str>) -> Result<usize, String> {
    let Some(raw) = value else {
        return Ok(OFF);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(OFF);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Ok(OFF),
        "1" | "on" | "true" | "yes" => Ok(ACT),
        "report" => Ok(REPORT),
        _ => Err(trimmed.to_owned()),
    }
}

fn tsc() -> u64 {
    // SAFETY: `rdtsc` has no preconditions on x86_64.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// # Safety
/// `address` is readable for a `T`.
unsafe fn load<T: Copy>(address: usize) -> T {
    // SAFETY: by caller contract.
    unsafe { (address as *const T).read_unaligned() }
}

/// # Safety
/// `address` is a title global aligned for a `T`.
unsafe fn global<T: Copy>(address: usize) -> T {
    // SAFETY: by caller contract.
    unsafe { (address as *const T).read_volatile() }
}

/// # Safety
/// `object` is 0 or a live object passed to the title's fill in the image at `base`.
unsafe fn key_of(base: usize, object: usize) -> Option<(u32, u8, u32, u32)> {
    if object == 0 {
        return Some((NO_OBJECT, 0, 0, 0));
    }
    // SAFETY: by caller contract; bounds and non-null checks precede each dereference.
    unsafe {
        let pool: u8 = load(object + POOL_AT);
        if pool >= POOL_COUNT {
            return None;
        }
        let descriptor: usize = global(base + POOLS + size_of::<u64>() * pool as usize);
        if descriptor == 0 {
            return None;
        }
        let first: usize = load(descriptor);
        let stride = load::<u32>(descriptor + STRIDE_AT) as u64;
        let generations: usize = load(descriptor + GENERATIONS_AT);
        if stride == 0 || generations == 0 || object < first {
            return None;
        }
        let index = ((object - first) as u64 / stride) as u32 & 0x1FFFF;
        let word: u32 = load(generations + size_of::<u32>() * index as usize);
        Some((index | (u32::from(pool) & 0x1F) << 17 | (word & 0x7FE_0000) << 5, pool, index, word))
    }
}

fn hash(key: u32) -> u32 {
    let mut h = (key ^ key >> 16).wrapping_mul(0x85EB_CA6B);
    h = (h ^ h >> 13).wrapping_mul(0xC2B2_AE35);
    h ^ h >> 16
}

/// # Safety
/// `base` is the mapped title image containing the frame instance map globals.
unsafe fn held(base: usize, key: u32) -> Option<bool> {
    use core::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8};
    // SAFETY: by caller contract; `count` is validated power-of-two and `<= MAP_MOST`.
    unsafe {
        let count: u32 = global(base + MAP_COUNT);
        let groups: usize = global(base + MAP_GROUPS);
        if count == 0 || count > MAP_MOST || !count.is_power_of_two() || groups == 0 {
            return None;
        }
        let mask = count - 1;
        let h = hash(key);
        let tag = _mm_set1_epi8((h & 0x7F) as i8);
        let mut group = h >> 7;
        for _ in 0..count {
            group &= mask;
            let at = groups + GROUP * group as usize;
            let mut hits = _mm_movemask_epi8(_mm_cmpeq_epi8(tag, _mm_loadu_si128(at as *const _))) as u32;
            while hits != 0 {
                let i = hits.trailing_zeros() as usize;
                if load::<u32>(at + 0x10 + 8 * i) == key {
                    return Some(true);
                }
                hits &= hits - 1;
            }
            group = group.wrapping_add(1);
        }
        Some(false)
    }
}

/// # Safety
/// As [`held`].
unsafe fn same_slot_generation(base: usize, key: u32) -> Option<u32> {
    // SAFETY: as in `held`.
    unsafe {
        let count: u32 = global(base + MAP_COUNT);
        let groups: usize = global(base + MAP_GROUPS);
        if count == 0 || count > MAP_MOST || !count.is_power_of_two() || groups == 0 {
            return None;
        }
        for group in 0..count as usize {
            let at = groups + GROUP * group;
            for i in 0..16 {
                if load::<u8>(at + i) & 0x80 == 0 {
                    let other: u32 = load(at + 0x10 + 8 * i);
                    if other & 0x3F_FFFF == key & 0x3F_FFFF && other != key {
                        return Some(other >> 22);
                    }
                }
            }
        }
        None
    }
}

fn count(ticks: u64) {
    let _ = PENDING.try_with(|p| {
        let (n, t) = p.get();
        let (n, t) = (n + 1, t + ticks);
        if n >= FLUSH {
            LOOKUPS.fetch_add(n, Ordering::Relaxed);
            TICKS.fetch_add(t, Ordering::Relaxed);
            p.set((0, 0));
        } else {
            p.set((n, t));
        }
    });
}

extern "system" fn fill(entity: u32, object: usize, item: usize, mask: u16, shade: i16, on: u8, bins: u8) {
    let at = ORIGINAL.load(Ordering::Acquire);
    // SAFETY: trampoline stored by `detour` before patching `FILL`.
    let original: extern "system" fn(u32, usize, usize, u16, i16, u8, u8) = unsafe { std::mem::transmute_copy(&at) };
    let base = BASE.load(Ordering::Relaxed);
    let t0 = tsc();
    // SAFETY: `object` is the title's live object for this fill call.
    let first = unsafe { key_of(base, object).map(|k| (k, held(base, k.0))) };
    count(tsc().wrapping_sub(t0));
    let (key, pool, index, word) = match first {
        Some((k, Some(false))) => k,
        Some((_, Some(true))) => return original(entity, object, item, mask, shade, on, bins),
        Some((_, None)) | None => {
            UNCHECKED.fetch_add(1, Ordering::Relaxed);
            return original(entity, object, item, mask, shade, on, bins);
        }
    };
    // Re-check once with a fresh read in case a key was published concurrently.
    // SAFETY: as above.
    if unsafe { held(base, key) } != Some(false) {
        SECOND_LOOK.fetch_add(1, Ordering::Relaxed);
        return original(entity, object, item, mask, shade, on, bins);
    }
    let act = MODE.load(Ordering::Relaxed) == ACT;
    let n = ABSENT.fetch_add(1, Ordering::Relaxed);
    if n < 32 || n.is_power_of_two() {
        let generation = (word >> 17) & 0x3FF;
        let with = |g: u32| (key & 0x3F_FFFF) | ((g & 0x3FF) << 22);
        // SAFETY: as above.
        let (lower, higher, other, groups, entries) = unsafe {
            (
                held(base, with(generation.wrapping_sub(1))) == Some(true),
                held(base, with(generation + 1)) == Some(true),
                same_slot_generation(base, key),
                global::<u32>(base + MAP_COUNT),
                global::<u32>(base + MAP_ENTRIES),
            )
        };
        let verdict = match other {
            Some(g) => format!("generation differs: slot held under generation {g}"),
            None => "not held at all: no slot holds this pool and index".to_owned(),
        };
        tracing::warn!(
            "view finish guard: frame {}: absent key {key:#010x} (object {object:#x}, pool {pool}, index {index}, \
             gen word {word:#010x} = gen {generation}, entity {entity:#x}, item {item:#x}); {verdict}; \
             gen-1={lower}, gen+1={higher}; map {groups} groups, {entries} entries; {} (case {})",
            FRAMES.load(Ordering::Relaxed),
            if act { "skipped fill" } else { "report only: entering title fill" },
            n + 1,
        );
    }
    if act {
        return;
    }
    original(entity, object, item, mask, shade, on, bins);
    let m = FOUND_AFTER_ABSENT.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::error!(
        "view finish guard: title fill returned for key {key:#010x} marked absent (must be 0; now {m})"
    );
}

/// Called once per frame flip on the update thread; single relaxed load when off.
pub(super) fn flipped() {
    let mode = MODE.load(Ordering::Relaxed);
    if mode == OFF {
        return;
    }
    let frames = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let Ok(mut window) = WINDOW.lock() else {
        return;
    };
    let now = Instant::now();
    let (lookups, ticks, absent) = (
        LOOKUPS.load(Ordering::Relaxed),
        TICKS.load(Ordering::Relaxed),
        ABSENT.load(Ordering::Relaxed),
    );
    let Some(w) = window.as_mut() else {
        *window = Some(Window { at: now, frames, lookups, ticks, absent });
        return;
    };
    if now.duration_since(w.at) < LINE_EVERY {
        return;
    }
    if mode == REPORT || absent > w.absent {
        let n = (frames - w.frames).max(1);
        let us = (ticks - w.ticks) as f64 / TSC_PER_US.load(Ordering::Relaxed) as f64;
        tracing::info!(
            "view finish guard ({}): {n} frames, {:.0} lookups/frame, {:.1} us/frame, absent {} (total {}), \
             second_look={}, unchecked={}, found_after_absent={}",
            if mode == ACT { "1" } else { "report" },
            (lookups - w.lookups) as f64 / n as f64,
            us / n as f64,
            absent - w.absent,
            absent,
            SECOND_LOOK.load(Ordering::Relaxed),
            UNCHECKED.load(Ordering::Relaxed),
            FOUND_AFTER_ABSENT.load(Ordering::Relaxed),
        );
    }
    *w = Window { at: now, frames, lookups, ticks, absent };
}

/// Installs the opt-in guard when `LARP_VIEW_FINISH_GUARD=1|on|true|yes|report`.
/// Returns immediately before calibrating TSC when unset or disabled.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub(super) unsafe fn install(blake3_hex: &str, base: usize) {
    let raw = std::env::var(ENV_VAR).ok();
    let mode = match parse_mode(raw.as_deref()) {
        Ok(OFF) => return,
        Ok(m) => m,
        Err(other) => {
            tracing::warn!("view finish guard ({ENV_VAR}={other}): expected 0, 1, or report; nothing placed");
            return;
        }
    };
    let name = if mode == ACT { "1" } else { "report" };
    if !blake3_hex.eq_ignore_ascii_case(KNOWN_BLAKE3) {
        tracing::warn!("view finish guard ({ENV_VAR}={name}): unknown build {blake3_hex}; nothing placed");
        return;
    }
    let (t0, i0) = (tsc(), Instant::now());
    std::thread::sleep(Duration::from_millis(20));
    TSC_PER_US.store(
        (tsc().wrapping_sub(t0) / (i0.elapsed().as_micros() as u64).max(1)).max(1),
        Ordering::Relaxed,
    );
    BASE.store(base, Ordering::Relaxed);
    // SAFETY: verified retail image at `base`, single-threaded before title entry.
    match unsafe { larp_loader::detour(base + FILL, &FILL_ENTRY, &[], fill as *const () as usize, &ORIGINAL) } {
        Ok(()) => {
            MODE.store(mode, Ordering::Release);
            tracing::info!("view finish guard ({ENV_VAR}={name}): installed at title+{FILL:#x}");
        }
        Err(e) => {
            tracing::warn!("view finish guard ({ENV_VAR}={name}): detour at title+{FILL:#x} failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_is_strictly_opt_in_off_by_default() {
        for off in [None, Some(""), Some(" "), Some("0"), Some("off"), Some("FALSE"), Some("no")] {
            assert_eq!(parse_mode(off), Ok(OFF), "{off:?}");
        }
        for on in ["1", "on", "TRUE", " yes "] {
            assert_eq!(parse_mode(Some(on)), Ok(ACT), "{on:?}");
        }
        for rep in ["report", "REPORT", " Report "] {
            assert_eq!(parse_mode(Some(rep)), Ok(REPORT), "{rep:?}");
        }
        assert!(parse_mode(Some("2")).is_err());
        assert!(parse_mode(Some("bogus")).is_err());
    }
}
