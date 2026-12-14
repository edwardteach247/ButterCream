//! Opt-in `LARP_MEM=1|verify|report` (default OFF): background host RAM
//! manager for tight 16 GB RAM PCs.
//!
//! When unset, nothing runs and `Spillable` holds a plain `Vec<u8>` with zero
//! overhead. When enabled, a below-normal background thread watches free
//! physical RAM (`LARP_MEM_LINES=enter:leave:red`, default `3000:4500:1500` MiB)
//! and releases reclaimable host RAM in priority order:
//! 1. Driver shader-cache working-set views (`drivercache::trim_now`)
//! 2. `HeapOptimizeResources` on process heaps (auto-disabled if slow > 30 ms)
//! 3. Extra empty placed-buffer PC heaps (`heaps::ram_release_spare_pc`)
//! 4. Snapshot pool & spare command allocators (`shadow::ram_trim_pool`, `allocators::ram_trim_free`)
//! 5. Cold shader containers unread >= 60 s spilled to pack file (`memman::spill`)
//! 6. Red-only: cold DXIL translations unread >= 60 s spilled to pack file

mod spill;
pub(crate) use spill::{Code, Kind, Slot, Spillable};

use std::sync::OnceLock;
use std::time::{Duration, Instant};

const MB: u64 = 1 << 20;
const MIN_GAP: Duration = Duration::from_secs(10);
const CAP: u64 = 128 * MB;
const PASS_MS: Duration = Duration::from_millis(250);
const SHADER_CAP: u64 = 32 * MB;
const SHADER_ITEMS: u64 = 1024;
const SHADER_MS: Duration = Duration::from_millis(100);
const COLD_S: u32 = 60;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Report,
    Verify,
    Live,
}

/// `LARP_MEM`, read once. Default ON (`Mode::Live` gentle mode — only trims
/// reclaimable buffers/caches when free physical RAM drops below `LARP_MEM_LINES`;
/// set `0`/`off`/`false` to disable).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_MEM").as_deref().map(str::trim) {
        Ok("0" | "off" | "false" | "no") => Mode::Off,
        Ok("report") => Mode::Report,
        Ok("verify") => Mode::Verify,
        Ok("1" | "on" | "true") | Err(_) | Ok("") => Mode::Live,
        _ => Mode::Live,
    })
}

#[inline]
pub(crate) fn tracks() -> bool {
    mode() != Mode::Off
}

pub(crate) fn now_s() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs() as u32 + 1
}

fn lines() -> [u64; 3] {
    const DEFAULT: [u64; 3] = [3000, 4500, 1500];
    let Ok(v) = std::env::var("LARP_MEM_LINES") else { return DEFAULT };
    let n: Vec<u64> = v.trim().split(':').filter_map(|s| s.trim().parse().ok()).collect();
    match n[..] {
        [enter, leave, red] if red < enter && enter < leave => [enter, leave, red],
        _ => DEFAULT,
    }
}

/// Starts the RAM manager worker once if `LARP_MEM` is set.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let m = mode();
    if m == Mode::Off {
        return;
    }
    STARTED.call_once(|| {
        let [enter, leave, red] = lines();
        let spill_dir = if m == Mode::Report { None } else { spill::prepare() };
        tracing::info!(
            ?m,
            enter_mb = enter,
            leave_mb = leave,
            red_mb = red,
            spill = spill_dir.as_deref().unwrap_or("none"),
            "LARP_MEM: host RAM manager active"
        );
        let _ = std::thread::Builder::new()
            .name("larp-mem".into())
            .spawn(move || run(m, [enter * MB, leave * MB, red * MB]));
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Band {
    Normal,
    Pressure,
    Red,
}

fn background_io(on: bool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END,
    };
    // SAFETY: calling thread's own background I/O mode.
    unsafe {
        SetThreadPriority(
            GetCurrentThread(),
            if on { THREAD_MODE_BACKGROUND_BEGIN } else { THREAD_MODE_BACKGROUND_END },
        );
    }
}

fn give_back_heaps() -> u64 {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HeapOptimizeResources, HeapSetInformation};
    #[repr(C)]
    struct Optimize {
        version: u32,
        flags: u32,
    }
    let info = Optimize { version: 1, flags: 0 };
    let mut heaps = vec![std::ptr::null_mut(); 256];
    // SAFETY: valid buffer for process heap handles.
    let n = (unsafe { GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) } as usize).min(heaps.len());
    let mut longest = 0u64;
    for &heap in &heaps[..n] {
        let t0 = Instant::now();
        // SAFETY: valid process heap handle and sized struct.
        unsafe { HeapSetInformation(heap, HeapOptimizeResources, (&raw const info).cast(), size_of::<Optimize>()) };
        longest = longest.max(t0.elapsed().as_micros() as u64);
    }
    longest
}

fn spill_cold(kind: Kind, want: u64, verify: bool) -> u64 {
    let Some(shaders) = crate::pipeline::mem_shaders() else { return 0 };
    let now = now_s();
    let mut cands = Vec::new();
    for s in shaders {
        for (i, part) in s.mem_parts().iter().enumerate() {
            if let Some((k, slot)) = part
                && *k == kind
                && slot.resident()
                && now.saturating_sub(slot.last_s()) >= COLD_S
            {
                cands.push((slot.last_s(), s.clone(), i));
            }
        }
    }
    cands.sort_by_key(|c| c.0);
    let mut bytes = 0u64;
    let mut items = 0u64;
    let t0 = Instant::now();
    let want = want.min(SHADER_CAP);
    background_io(true);
    for (_, s, i) in cands {
        if bytes >= want || items >= SHADER_ITEMS || t0.elapsed() >= SHADER_MS {
            break;
        }
        if let Some((_, slot)) = s.mem_parts()[i]
            && let Ok(n) = slot.release(kind, verify)
        {
            bytes += n;
            items += 1;
        }
        if items > 0 && items % 32 == 0 {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    background_io(false);
    bytes
}

fn run(mode: Mode, [enter, leave, red]: [u64; 3]) {
    use windows_sys::Win32::System::Memory::{CreateMemoryResourceNotification, LowMemoryResourceNotification};
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, WaitForSingleObject,
    };
    // SAFETY: calling thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    crate::host::bulk_thread("mem");
    // SAFETY: plain notification handle creation.
    let low = unsafe { CreateMemoryResourceNotification(LowMemoryResourceNotification) };
    let target = (enter + leave) / 2;
    let mut band = Band::Normal;
    let mut last_pass: Option<Instant> = None;
    let mut slow_give_back = 0u32;
    let mut give_back_off = false;

    loop {
        if band == Band::Normal && !low.is_null() {
            // SAFETY: valid handle created above.
            if unsafe { WaitForSingleObject(low, 1000) } == 0 {
                std::thread::sleep(Duration::from_secs(1));
            }
        } else {
            std::thread::sleep(Duration::from_secs(1));
        }

        let free = crate::host::available_physical_ram().unwrap_or(u64::MAX);
        let was = band;
        band = match band {
            Band::Normal if free < red => Band::Red,
            Band::Normal if free < enter => Band::Pressure,
            Band::Pressure if free > leave => Band::Normal,
            Band::Pressure if free < red => Band::Red,
            Band::Red if free > leave => Band::Normal,
            Band::Red if free > enter => Band::Pressure,
            b => b,
        };
        if band != was {
            tracing::info!(?was, now = ?band, free_mb = free / MB, "LARP_MEM: memory band changed");
        }
        if band == Band::Normal || mode == Mode::Report {
            continue;
        }
        if last_pass.is_some_and(|p| p.elapsed() < MIN_GAP) {
            continue;
        }
        last_pass = Some(Instant::now());
        let verify = mode == Mode::Verify;
        let t0 = Instant::now();
        let mut released = 0u64;

        // 1. Driver shader-cache working set (strictly time-budgeted in 4 MiB slices
        //    so `WorkingSetMutex` never stalls mid-gameplay; re-sweeps trimmed views only in Red).
        if free < target && t0.elapsed() < PASS_MS {
            let rem = PASS_MS.saturating_sub(t0.elapsed());
            released += crate::drivercache::trim_now(rem, band == Band::Red);
        }
        // 2. Process heap optimization
        if !give_back_off && released < CAP && t0.elapsed() < PASS_MS {
            let longest_us = give_back_heaps();
            slow_give_back = if longest_us > 30_000 { slow_give_back + 1 } else { 0 };
            if slow_give_back >= 2 {
                give_back_off = true;
            }
        }
        // 3. Extra empty PC placed-buffer heaps + kept freed write-combined pages
        if released < CAP && t0.elapsed() < PASS_MS {
            let (bytes, _) = crate::heaps::ram_release_spare_pc();
            released += bytes;
        }
        if released < CAP && t0.elapsed() < PASS_MS {
            let keep_target = if band == Band::Red { 0 } else { (64 * MB) as usize };
            released += crate::wcdemand::ram_trim_keep(keep_target);
        }
        // 4. Snapshot pool + spare command allocators
        if released < CAP && t0.elapsed() < PASS_MS {
            released += crate::shadow::ram_trim_pool();
            let _ = crate::allocators::ram_trim_free(2);
        }
        // 5. Cold shader containers
        if released < CAP && t0.elapsed() < PASS_MS {
            released += spill_cold(Kind::Container, CAP - released, verify);
        }
        // 6. Red only: cold DXIL translations
        if band == Band::Red && released < CAP && t0.elapsed() < PASS_MS {
            released += spill_cold(Kind::Dxil, CAP - released, verify);
        }
        if released > 0 {
            tracing::info!(
                released_mb = released / MB,
                ms = t0.elapsed().as_millis(),
                ?band,
                "LARP_MEM: reclaimed host RAM"
            );
        }
    }
}
