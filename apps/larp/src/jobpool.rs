//! The frame task graph's pool of parallel-for batch contexts
//! (`larp_game::hooks::JobPool`, `45-larp-frontier d4631b0` / `Lumice/warp-linux`
//! / `oneroa/larp-zen3`): scales the pool 4x by default so heavy frames never
//! exhaust batch contexts and hit `int3` at `title+0x8F67E7`.
//!
//! - `LARP_JOBPOOL_SCALE=<n>` (`2..=64`; default `4`; `0`/`1`/`off`/`false`/`no`
//!   leaves the title's count untouched).
//! - `LARP_JOBPOOL_LOG=1` (opt-in; off by default for zero background thread cost).

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const ELEMENT_BYTES: u64 = 0x9660;
const MAX_COUNT: u32 = 4096;
const MAX_SCALE: u32 = 64;
const DEFAULT_SCALE: u32 = 4;
const SAMPLE_EVERY: Duration = Duration::from_millis(2);
const LINE_EVERY: Duration = Duration::from_secs(5);

static LOOKUP: AtomicUsize = AtomicUsize::new(0);
static HASH: AtomicU32 = AtomicU32::new(0);
static SCALE: AtomicU32 = AtomicU32::new(1);

fn log_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn parse_scale(value: Option<&str>) -> Result<Option<u32>, String> {
    let Some(v) = value.map(str::trim) else {
        return Ok(Some(DEFAULT_SCALE));
    };
    if matches!(v.to_ascii_lowercase().as_str(), "" | "off" | "false" | "no") {
        return Ok(None);
    }
    match v.parse::<u32>() {
        Err(_) => Err(format!(
            "LARP_JOBPOOL_SCALE={v} is not a whole number from 0 to {MAX_SCALE}"
        )),
        Ok(0 | 1) => Ok(None),
        Ok(n) => Ok(Some(n.min(MAX_SCALE))),
    }
}

fn scaled(count: u32, scale: u32) -> u32 {
    count.saturating_mul(scale).min(MAX_COUNT).max(count)
}

fn mib(count: u32) -> f64 {
    (u64::from(count) * ELEMENT_BYTES) as f64 / f64::from(1u32 << 20)
}

#[repr(C)]
struct Node {
    hash: u32,
    value: u32,
    next: *const Node,
}

unsafe fn config_entry(table: *const *const Node, buckets: u32, hash: u32) -> Option<u32> {
    if buckets == 0 || table.is_null() {
        return None;
    }
    // SAFETY: by contract, `table` has `buckets` null-terminated node chains.
    let mut node = unsafe { table.add((hash % buckets) as usize).read() };
    while !node.is_null() {
        // SAFETY: node belongs to the chain.
        let n = unsafe { &*node };
        if n.hash == hash {
            return Some(n.value);
        }
        node = n.next;
    }
    None
}

extern "system" fn size_looked_up(table: usize, buckets: u32, hash: u32, default: u32) -> u32 {
    // SAFETY: the title's lookup, with its own arguments.
    let lookup: extern "system" fn(usize, u32, u32, u32) -> u32 =
        unsafe { std::mem::transmute(LOOKUP.load(Ordering::Acquire)) };
    let count = lookup(table, buckets, hash, default);
    if hash != HASH.load(Ordering::Relaxed) {
        return count;
    }
    // SAFETY: the table the lookup just walked.
    let entry = unsafe { config_entry(table as *const *const Node, buckets, hash) };
    let entry = match entry {
        None => "no entry: the default".to_owned(),
        Some(u32::MAX) => "an entry of -1: the default".to_owned(),
        Some(v) => format!("an entry of {v}"),
    };
    let scale = SCALE.load(Ordering::Relaxed);
    let made = if scale > 1 { scaled(count, scale) } else { count };
    tracing::info!(
        "job pool: the title's config gives the frame task graph's batch contexts (pool {hash:#010x}, title+0x99aad38) \
         {count} ({entry}, default {default}; {:.1} MiB); made with {made} ({:.1} MiB){}",
        mib(count),
        mib(made),
        if scale > 1 {
            format!(", LARP_JOBPOOL_SCALE={scale}")
        } else {
            String::new()
        },
    );
    made
}

#[derive(Debug, Clone, Copy)]
struct Places {
    global: usize,
    element_size_at: usize,
    count_at: usize,
    in_use_at: usize,
}

fn read_pool(at: Places) -> Option<[u32; 3]> {
    // SAFETY: the title's global pool pointer.
    let pool = unsafe { (at.global as *const usize).read_volatile() };
    if pool == 0 {
        return None;
    }
    let read = |offset: usize| unsafe { ((pool + offset) as *const u32).read_volatile() };
    Some([read(at.element_size_at), read(at.count_at), read(at.in_use_at)])
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Window {
    count: u32,
    now: u32,
    peak: u32,
    full: u32,
}

impl Window {
    fn sample(&mut self, count: u32, in_use: u32) {
        self.count = count;
        self.now = in_use;
        self.peak = self.peak.max(in_use);
        if count != 0 && in_use >= count {
            self.full += 1;
        }
    }

    fn text(&self) -> String {
        let full = if self.full > 0 {
            format!(
                "; every context taken in {} samples (the title asserts at title+0x8f67e7 when one more is asked for)",
                self.full
            )
        } else {
            String::new()
        };
        format!(
            "job pool: {} of {} batch contexts in use, peak {} in the last 5 s (sampled every 2 ms) (LARP_JOBPOOL_LOG){full}",
            self.now, self.count, self.peak
        )
    }
}

fn sample(at: Places, element_size: u32) {
    let mut window = Window::default();
    let mut seen = false;
    let mut last = Instant::now();
    loop {
        match read_pool(at) {
            Some([size, ..]) if size != element_size => {
                tracing::warn!(
                    "job pool: the pool's element size is {size:#x}, not {element_size:#x}: not the pool the table names; no more lines"
                );
                return;
            }
            Some([_, count, in_use]) => {
                seen = true;
                window.sample(count, in_use);
            }
            None if !seen => std::thread::sleep(Duration::from_millis(50)),
            None => {}
        }
        if last.elapsed() >= LINE_EVERY {
            if seen {
                tracing::info!("{}", window.text());
            }
            window = Window {
                count: window.count,
                ..Window::default()
            };
            last = Instant::now();
        }
        std::thread::sleep(SAMPLE_EVERY);
    }
}

/// Retargets the pool maker's size lookup (default 4x via `LARP_JOBPOOL_SCALE`)
/// and optionally starts the 5 s logger (`LARP_JOBPOOL_LOG=1`). Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    let log = log_on(std::env::var("LARP_JOBPOOL_LOG").ok().as_deref());
    let scale = match parse_scale(std::env::var("LARP_JOBPOOL_SCALE").ok().as_deref()) {
        Ok(scale) => scale,
        Err(e) => {
            tracing::warn!("job pool: {e}; the pool is made as the title has it");
            None
        }
    };
    if !log && scale.is_none() {
        return;
    }
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.job_pool) else {
        tracing::warn!("hook: none for this build (job pool): no LARP_JOBPOOL_LOG / LARP_JOBPOOL_SCALE");
        return;
    };
    LOOKUP.store(base + p.lookup, Ordering::Release);
    HASH.store(p.hash, Ordering::Relaxed);
    SCALE.store(scale.unwrap_or(1), Ordering::Relaxed);
    // SAFETY: exact 5-byte `call rel32` site verified by `call_site` before title runs.
    match unsafe {
        larp_loader::call_site(
            base + p.size_lookup.rva,
            &p.size_lookup.bytes,
            size_looked_up as *const () as usize,
        )
    } {
        Ok(()) => tracing::debug!(
            "hook: the job pool's size lookup at title+{:#x} (scale {})",
            p.size_lookup.rva,
            scale.unwrap_or(1)
        ),
        Err(e) => tracing::warn!(
            "hook: the job pool's size lookup at title+{:#x} not placed: {e}; the pool is made as the title has it",
            p.size_lookup.rva
        ),
    }
    if log {
        let at = Places {
            global: base + p.pool,
            element_size_at: p.element_size_at,
            count_at: p.count_at,
            in_use_at: p.in_use_at,
        };
        let element_size = p.element_size;
        if let Err(e) = std::thread::Builder::new()
            .name("larp jobpool".into())
            .spawn(move || sample(at, element_size))
        {
            tracing::warn!("job pool: no 5 s lines: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_is_opt_in_only_for_one() {
        assert!(!log_on(None));
        assert!(log_on(Some("1")));
        assert!(log_on(Some(" 1 ")));
        assert!(!log_on(Some("0")));
        assert!(!log_on(Some("")));
        assert!(!log_on(Some("yes")));
    }

    #[test]
    fn scale_parses() {
        assert_eq!(parse_scale(None), Ok(Some(DEFAULT_SCALE)));
        assert_eq!(DEFAULT_SCALE, 4);
        assert_eq!(parse_scale(Some("")), Ok(None));
        assert_eq!(parse_scale(Some("0")), Ok(None));
        assert_eq!(parse_scale(Some("0 ")), Ok(None));
        assert_eq!(parse_scale(Some("1")), Ok(None));
        assert_eq!(parse_scale(Some("off")), Ok(None));
        assert_eq!(parse_scale(Some("4")), Ok(Some(4)));
        assert_eq!(parse_scale(Some(" 8 ")), Ok(Some(8)));
        assert_eq!(parse_scale(Some("1000")), Ok(Some(MAX_SCALE)));
        assert!(parse_scale(Some("on")).is_err());
        assert!(parse_scale(Some("-2")).is_err());
        assert!(parse_scale(Some("2.5")).is_err());
    }

    #[test]
    fn scaled_is_capped_and_never_fewer() {
        assert_eq!(scaled(1, 4), 4);
        assert_eq!(scaled(64, 4), 256);
        assert_eq!(scaled(2000, 4), MAX_COUNT);
        assert_eq!(scaled(u32::MAX, 64), u32::MAX);
        assert_eq!(scaled(5000, 2), 5000);
        assert!(u64::from(MAX_COUNT) * ELEMENT_BYTES <= u64::from(u32::MAX));
        assert!(MAX_COUNT < 0x1_FFFE);
    }

    #[test]
    fn config_entry_walks_the_chain() {
        let c = Node { hash: 0x2B86_8553, value: 48, next: std::ptr::null() };
        let b = Node { hash: 0x1234_5678, value: u32::MAX, next: &c };
        let a = Node { hash: 7, value: 3, next: &b };
        let mut table = [std::ptr::null::<Node>(); 4];
        table[(0x2B86_8553u32 % 4) as usize] = &a;
        unsafe {
            assert_eq!(config_entry(table.as_ptr(), 4, 0x2B86_8553), Some(48));
            assert_eq!(config_entry(table.as_ptr(), 0, 0x2B86_8553), None);
            assert_eq!(config_entry(table.as_ptr(), 4, 0x2B86_8557), None);
            assert_eq!(config_entry(table.as_ptr(), 4, 99), None);
        }
    }

    #[test]
    fn window_keeps_the_peak_and_full_samples() {
        let mut w = Window::default();
        w.sample(8, 3);
        w.sample(8, 8);
        w.sample(8, 2);
        assert_eq!(w, Window { count: 8, now: 2, peak: 8, full: 1 });
        assert!(w.text().contains("every context taken in 1 samples"));
    }

    #[test]
    fn read_pool_reads_the_title_object() {
        let mut pool = [0u32; 8];
        pool[2] = 0x9660;
        pool[3] = 64;
        pool[4] = 17;
        let object: usize = pool.as_mut_ptr() as usize;
        let none: usize = 0;
        let at = |global: &usize| Places {
            global: global as *const usize as usize,
            element_size_at: 8,
            count_at: 0xC,
            in_use_at: 0x10,
        };
        assert_eq!(read_pool(at(&object)), Some([0x9660, 64, 17]));
        assert_eq!(read_pool(at(&none)), None);
    }
}
