//! Scales RAGE's `AudioOutput` 256-sample mixing ring from 4 blocks (21 ms) to
//! 8 blocks (43 ms) on retail build `1.0.2.1` (`WL2-A3`), and optionally logs
//! underruns/late passes when `LARP_AUDIO_TIMING=1`.
//!
//! Adapted from `Zxldrok/Vodka-AMD` (`112-vodka-amd`, commits `306dbba` and
//! `dd4e7b8`, `GPL-3.0-or-later`).
//!
//! - `LARP_AUDIO_BLOCKS=4..16` (default `8`; `4`, `0`, or `off` keeps stock `4`).
//! - `LARP_AUDIO_TIMING=1` detours `aud_spatial_pass` to report starved/late passes.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

const RETAIL_1_0_2_1_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `mov dword ptr [rcx+0xE10], 4` in the spatial audio output initializer.
const DEPTH_STORE_RVA: usize = 0x1E7_F5BD;
const DEPTH_STORE_BYTES: [u8; 10] = [0xC7, 0x81, 0x10, 0x0E, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00];

/// `aud_spatial_pass(manager, *lost)`: `push r15..rbx`.
const PASS_RVA: usize = 0x43A_E310;
const PASS_ENTRY: [u8; 12] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
];

/// Millisecond clock word updated each time Windows requests spatial output.
#[allow(dead_code)]
const SERVED_AT_RVA: usize = 0x9AE_A538;

const TITLE_BLOCKS: u32 = 4;
const DEFAULT_BLOCKS: u32 = 8;
const MAX_BLOCKS: u32 = 16;

/// Windows requests 480 samples every 10 ms; >= 15 ms gap means at least one missed pull.
const LATE_US: u64 = 15_000;

/// Offsets inside the spatial audio output manager for the first ring's waiting bytes.
const CHANNELS: usize = 0x530 + 0x34;
const CHANNEL_ARRAY: usize = 0x530 + 0x38;
const WAITING: usize = 8;

type Pass = unsafe extern "system" fn(*mut c_void, *mut u8);

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);
static STARVED: AtomicU64 = AtomicU64::new(0);
static LEAST: AtomicU32 = AtomicU32::new(u32::MAX);
static LAST_US: AtomicU64 = AtomicU64::new(0);
static GAP_US: AtomicU64 = AtomicU64::new(0);
static LATE: AtomicU64 = AtomicU64::new(0);

/// Parses and clamps `LARP_AUDIO_BLOCKS` into `4..=16` (`4`/`0`/`off` keeps stock `4`).
pub fn parse_blocks(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        Some("0") => TITLE_BLOCKS,
        Some(v) if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => TITLE_BLOCKS,
        Some(v) => v
            .parse::<u32>()
            .map_or(DEFAULT_BLOCKS, |n| n.clamp(TITLE_BLOCKS, MAX_BLOCKS)),
        None => DEFAULT_BLOCKS,
    }
}

/// Replaces the trailing `u32` immediate `4` in `store` with `blocks`.
pub fn deeper_store(store: &[u8], blocks: u32) -> Option<Vec<u8>> {
    let at = store.len().checked_sub(4)?;
    (store[at..] == TITLE_BLOCKS.to_le_bytes())
        .then(|| [&store[..at], &blocks.to_le_bytes()].concat())
}

fn timing_enabled() -> bool {
    std::env::var("LARP_AUDIO_TIMING")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Byte-verified patch scaling the title's `AudioOutput` mixing ring (`4 -> LARP_AUDIO_BLOCKS`)
/// and optionally detouring `aud_spatial_pass` for underrun logging (`LARP_AUDIO_TIMING=1`).
///
/// Must be called once before title code starts running.
pub fn install(blake3_hex: &str, base: usize) {
    if blake3_hex != RETAIL_1_0_2_1_BLAKE3 {
        tracing::debug!("audio ring: no offsets for this build; keeping stock 4 blocks");
        return;
    }
    let blocks = parse_blocks(std::env::var("LARP_AUDIO_BLOCKS").ok().as_deref());
    if blocks != TITLE_BLOCKS
        && let Some(new_bytes) = deeper_store(&DEPTH_STORE_BYTES, blocks)
    {
        // SAFETY: idle retail 1.0.2.1 image; `larp_loader::patch` verifies exact bytes before patching.
        match unsafe { larp_loader::patch(base + DEPTH_STORE_RVA, &DEPTH_STORE_BYTES, &new_bytes) } {
            Ok(()) => tracing::info!(
                blocks,
                ms = blocks * 256 / 48,
                "audio ring: scaled AudioOutput mixing ring (LARP_AUDIO_BLOCKS=4 restores stock)"
            ),
            Err(error) => tracing::warn!(%error, "audio ring: keeping stock 4 blocks"),
        }
    } else {
        tracing::info!(
            blocks = TITLE_BLOCKS,
            ms = TITLE_BLOCKS * 256 / 48,
            "audio ring: stock 4 blocks (LARP_AUDIO_BLOCKS=4)"
        );
    }

    if timing_enabled() {
        // SAFETY: idle retail 1.0.2.1 image; `larp_loader::detour` verifies exact prologue bytes.
        let hooked = unsafe {
            larp_loader::detour(
                base + PASS_RVA,
                &PASS_ENTRY,
                &[],
                pass as *const () as usize,
                &ORIGINAL,
            )
        };
        match hooked {
            Ok(()) => start_reporter(),
            Err(error) => tracing::warn!(%error, "audio ring: timing detour unavailable"),
        }
    }
}

/// Waiting bytes in the first channel of the first ring inside `manager`.
///
/// # Safety
/// `manager` must be the live spatial audio output manager on the mixer thread.
unsafe fn waiting_bytes(manager: *const c_void) -> Option<u32> {
    let manager = manager.cast::<u8>();
    // SAFETY: offsets match `aud_spatial_pass` layout on retail 1.0.2.1.
    unsafe {
        let channels = manager.add(CHANNELS).cast::<u32>().read_unaligned();
        let array = manager.add(CHANNEL_ARRAY).cast::<*const u8>().read_unaligned();
        (channels != 0 && !array.is_null())
            .then(|| array.add(WAITING).cast::<u32>().read_unaligned())
    }
}

unsafe extern "system" fn pass(manager: *mut c_void, lost: *mut u8) {
    // SAFETY: populated by `larp_loader::detour` before enabling the hook.
    let original: Pass = unsafe { std::mem::transmute(ORIGINAL.load(Relaxed)) };
    // SAFETY: live title arguments forwarded untouched.
    unsafe {
        let before = waiting_bytes(manager);
        original(manager, lost);
        if let (Some(before), Some(after)) = (before, waiting_bytes(manager)) {
            record_pass(before, after, now_us());
        }
    }
}

fn now_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

fn record_pass(before: u32, after: u32, now: u64) {
    PASSES.fetch_add(1, Relaxed);
    STARVED.fetch_add(u64::from(after == before), Relaxed);
    LEAST.fetch_min(before, Relaxed);
    let last = LAST_US.swap(now, Relaxed);
    if last != 0 {
        let gap = now.saturating_sub(last);
        GAP_US.fetch_max(gap, Relaxed);
        LATE.fetch_add(u64::from(gap >= LATE_US), Relaxed);
    }
}

fn start_reporter() {
    if let Err(error) = std::thread::Builder::new()
        .name("larp-audio-output".into())
        .spawn(|| {
            for _ in 0..240 {
                std::thread::sleep(Duration::from_secs(5));
                let passes = PASSES.swap(0, Relaxed);
                if passes != 0 {
                    tracing::info!(
                        passes,
                        audio_underruns = STARVED.swap(0, Relaxed),
                        late = LATE.swap(0, Relaxed),
                        max_gap_us = GAP_US.swap(0, Relaxed),
                        least_samples = LEAST.swap(u32::MAX, Relaxed) / 4,
                        "audio ring: output timing since last report (480 samples pulled every 10 ms)"
                    );
                }
            }
        })
    {
        tracing::warn!(%error, "audio ring: timing reporter thread failed to start");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_clamp_and_stock_restore() {
        for (input, expected) in [
            (None, 8),
            (Some("4"), 4),
            (Some("0"), 4),
            (Some("off"), 4),
            (Some(" 12 "), 12),
            (Some("1"), 4),
            (Some("99"), 16),
            (Some("invalid"), 8),
        ] {
            assert_eq!(parse_blocks(input), expected, "{input:?}");
        }
    }

    #[test]
    fn depth_store_pattern_patches_only_immediate() {
        assert_eq!(
            deeper_store(&DEPTH_STORE_BYTES, 8).unwrap(),
            [0xC7, 0x81, 0x10, 0x0E, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00]
        );
        assert_eq!(
            deeper_store(&DEPTH_STORE_BYTES, 16).unwrap(),
            [0xC7, 0x81, 0x10, 0x0E, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00]
        );
        assert!(deeper_store(&DEPTH_STORE_BYTES[..8], 8).is_none());
        assert!(deeper_store(&[], 8).is_none());
    }

    #[test]
    fn waiting_bytes_and_underrun_counters_track_starved_and_late_passes() {
        let channel = [0u32, 1024, 3072, 0];
        let mut manager = vec![0u8; 0x600];
        // SAFETY: synthetic manager sized past `CHANNEL_ARRAY + 8`.
        unsafe {
            assert_eq!(waiting_bytes(manager.as_ptr().cast()), None);
            manager[CHANNELS] = 1;
            assert_eq!(waiting_bytes(manager.as_ptr().cast()), None);
            manager[CHANNEL_ARRAY..CHANNEL_ARRAY + 8]
                .copy_from_slice(&(channel.as_ptr() as usize).to_le_bytes());
            assert_eq!(waiting_bytes(manager.as_ptr().cast()), Some(3072));
        }
        record_pass(3072, 1152, 1_000);
        record_pass(1152, 1152, 11_000);
        record_pass(2176, 256, 31_000);
        assert_eq!(PASSES.load(Relaxed), 3);
        assert_eq!(STARVED.load(Relaxed), 1);
        assert_eq!(LATE.load(Relaxed), 1);
        assert_eq!(GAP_US.load(Relaxed), 20_000);
        assert_eq!(LEAST.load(Relaxed), 1152);
    }
}
