//! Windows commit-limit (`os error 1455`) probe, VEH-safe failure recorder, and
//! runtime memory-trim pressure controller (`LARP_COMMIT_PRESSURE`).
//!
//! Ported from `02-larpcity` (`9704be8d` `#6784`, `76a835b5` `#6925`, `fe2c716a` `#123`,
//! `1182b9a9` `#112`, `Dr.Jumbled`, GPL-3.0-or-later) and `46-ravana` (`8103b7e2`/`58de8aa9`,
//! `Sandakelum Senevirathna`, GPL-3.0-or-later).
//!
//! - [`CommitPressure::Normal`]: no runtime trimming.
//! - [`CommitPressure::Tight`] (`< 3 GiB` usable headroom; leaves at `>= 5 GiB`):
//!   halves kept-mip cap (`crate::mips`) and trims empty texture heaps to their floor (`crate::texheap`).
//! - [`CommitPressure::Critical`] (`< 1.5 GiB` usable headroom; leaves at `>= 2.5 GiB`):
//!   zeroes kept-mip cap and holds empty texture heaps at their floor.
//! - Play-warm stop (`< 4 GiB` usable headroom, `46-ravana 8103b7e2`): permanently tears down
//!   background play-warm builders for the rest of the session and logs section-backed physical pages.
//!
//! Opt-in QA simulation switches (default: unset, zero overhead):
//! - `LARP_SIM_COMMIT_MB`: clamps reported usable commit headroom (in MiB) in [`sample_and_note`]
//!   so low-commit pressure paths can be exercised safely.
//! - `LARP_SIM_NO_REBAR`: exposed via [`sim_no_rebar`] for gating ReBAR capability probes.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

pub use larp_core::commit::{
    ERROR_COMMITMENT_LIMIT, Failure, PAGE_FILE_DRIVE_RESERVE, PageFile, Subsystem, SystemCommit, drive_free,
    format_limit_message, last_failure, page_files, system_commit, system_commit_mib, usable_growth,
};

/// Usable commit headroom below which [`CommitPressure::Tight`] engages: `3 GiB`.
pub(crate) const TIGHT_BELOW: u64 = 3 << 30;
/// Usable commit headroom at or above which pressure returns to [`CommitPressure::Normal`]: `5 GiB`.
pub(crate) const NORMAL_FROM: u64 = 5 << 30;
/// Usable commit headroom below which [`CommitPressure::Critical`] engages: `1.5 GiB`.
pub(crate) const CRITICAL_BELOW: u64 = 3 << 29;
/// Usable commit headroom at or above which [`CommitPressure::Critical`] relaxes to `Tight`: `2.5 GiB`.
pub(crate) const TIGHT_FROM: u64 = 5 << 29;
/// Usable commit headroom below which play-warm builders are permanently torn down: `4 GiB` (`46-ravana 8103b7e2`).
pub(crate) const PLAY_WARM_STOP_BELOW: u64 = 4 << 30;

fn site_subsystem(site: &str) -> Subsystem {
    match site {
        "pager" => Subsystem::Pager,
        "wcdemand" => Subsystem::WriteCombinedHeap,
        "wcdemand-fault" => Subsystem::WriteCombinedFault,
        "alias-pool-fault" => Subsystem::AliasPoolFault,
        "xmem" | "physical-pages" => Subsystem::PhysicalPages,
        "tls-near" => Subsystem::TlsNear,
        _ => Subsystem::None,
    }
}

/// Records a commit failure through `larp_core::commit::record_failure` (VEH-safe, lock-free).
pub fn record_failure(site: &str, address: usize, bytes: usize, code: i32) {
    let _ = larp_core::commit::record_failure(site_subsystem(site), address, bytes, code);
}

/// Tracks section-backed physical pages committed by `xmem` outside private process bytes
/// so commit-pressure logs surface hidden section commit (`46-ravana 8103b7e2`).
static SECTION_BACKED_BYTES: AtomicU64 = AtomicU64::new(0);

pub fn set_section_backed_bytes(bytes: u64) {
    SECTION_BACKED_BYTES.store(bytes, Ordering::Relaxed);
}

pub fn section_backed_bytes() -> u64 {
    SECTION_BACKED_BYTES.load(Ordering::Relaxed)
}

/// How short the PC is of commit headroom.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CommitPressure {
    Normal = 0,
    Tight = 1,
    Critical = 2,
}

impl CommitPressure {
    fn from_stored(value: u8) -> Self {
        match value {
            1 => Self::Tight,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }

    pub(crate) fn after(was: Self, headroom: u64) -> Self {
        if headroom >= NORMAL_FROM {
            return Self::Normal;
        }
        if headroom < CRITICAL_BELOW {
            return Self::Critical;
        }
        match was {
            Self::Normal if headroom < TIGHT_BELOW => Self::Tight,
            Self::Normal => Self::Normal,
            Self::Tight => Self::Tight,
            Self::Critical if headroom >= TIGHT_FROM => Self::Tight,
            Self::Critical => Self::Critical,
        }
    }

    fn action(self) -> &'static str {
        match self {
            Self::Normal => "kept mip textures and kept empty texture heaps back to their usual ceilings",
            Self::Tight => "kept mip textures held to half their ceiling, kept empty texture heaps to their floor",
            Self::Critical => "no mip textures kept, kept empty texture heaps to their floor",
        }
    }
}

/// One sampled commit-headroom reading, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    pub used: u64,
    pub limit: u64,
    pub growth: u64,
    pub headroom: u64,
}

impl Reading {
    pub fn from_parts(commit: SystemCommit, growth: u64) -> Self {
        let headroom = commit.limit.saturating_add(growth).saturating_sub(commit.used);
        Self { used: commit.used, limit: commit.limit, growth, headroom }
    }
}

fn enabled_for(env: Option<&str>, on_wine: bool) -> bool {
    match env.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => !on_wine,
    }
}

/// Controlled by `LARP_COMMIT_PRESSURE`: default ON on native Windows, OFF under Wine/Proton.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_for(std::env::var("LARP_COMMIT_PRESSURE").ok().as_deref(), crate::host::on_wine()))
}

fn parse_sim_commit_bytes(env: Option<&str>) -> Option<u64> {
    let trimmed = env?.trim();
    if trimmed.is_empty()
        || matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    {
        return None;
    }
    trimmed
        .parse::<u64>()
        .ok()
        .filter(|&mb| mb > 0)
        .map(|mb| mb.saturating_mul(1 << 20))
}

fn apply_sim_commit_clamp(reading: Reading, cap_bytes: Option<u64>) -> Reading {
    let Some(cap) = cap_bytes else {
        return reading;
    };
    if reading.headroom <= cap {
        return reading;
    }
    Reading {
        used: reading.used,
        limit: reading.used.saturating_add(cap),
        growth: 0,
        headroom: cap,
    }
}

/// Optional QA commit-headroom clamp (`LARP_SIM_COMMIT_MB`, default unset = zero overhead).
#[inline]
pub(crate) fn sim_commit_cap_bytes() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_sim_commit_bytes(std::env::var("LARP_SIM_COMMIT_MB").ok().as_deref());
        if let Some(bytes) = cap {
            tracing::info!(
                cap_mib = bytes >> 20,
                "commit pressure: QA simulation clamping reported commit headroom (LARP_SIM_COMMIT_MB)"
            );
        }
        cap
    })
}

fn parse_bool_flag(env: Option<&str>) -> bool {
    matches!(
        env.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Optional QA switch forcing ReBAR unavailable (`LARP_SIM_NO_REBAR`, default unset = zero overhead).
#[allow(dead_code)]
#[inline]
pub(crate) fn sim_no_rebar() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_bool_flag(std::env::var("LARP_SIM_NO_REBAR").ok().as_deref());
        if on {
            tracing::info!("commit pressure: QA simulation forcing ReBAR unavailable (LARP_SIM_NO_REBAR)");
        }
        on
    })
}

static LEVEL: AtomicU8 = AtomicU8::new(CommitPressure::Normal as u8);
static WARNED: AtomicU8 = AtomicU8::new(0);
static PLAY_WARM_STOPPED: AtomicBool = AtomicBool::new(false);
static LAST_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_GROWTH: AtomicU64 = AtomicU64::new(0);

/// Current commit-pressure level: one relaxed atomic load.
#[inline]
pub(crate) fn current() -> CommitPressure {
    CommitPressure::from_stored(LEVEL.load(Ordering::Relaxed))
}

/// Most recently observed usable commit headroom in bytes (`None` before first probe).
#[inline]
pub fn last_headroom_bytes() -> Option<u64> {
    let v = LAST_HEADROOM.load(Ordering::Relaxed);
    (v != u64::MAX).then_some(v)
}

#[inline]
fn usable_headroom_for(
    raw_headroom: Option<u64>,
    last_headroom: Option<u64>,
    last_growth: u64,
    sim_cap: Option<u64>,
) -> Option<u64> {
    if let Some(cap) = sim_cap {
        return last_headroom.or(raw_headroom).map(|h| h.min(cap));
    }
    match raw_headroom {
        Some(raw) => Some(raw.saturating_add(last_growth)),
        None => last_headroom,
    }
}

/// Live commit headroom including last-sampled auto-expanding pagefile growth
/// (respecting `LARP_SIM_COMMIT_MB` if set). Reacts immediately to rapid drops
/// on fixed pagefiles (`growth == 0`) while avoiding false critical-commit spare
/// flushes on Windows hosts with system-managed pagefiles.
#[inline]
pub fn usable_headroom_bytes(raw_commit_headroom: Option<u64>) -> Option<u64> {
    usable_headroom_for(
        raw_commit_headroom,
        last_headroom_bytes(),
        LAST_GROWTH.load(Ordering::Relaxed),
        sim_commit_cap_bytes(),
    )
}

/// True once usable commit headroom dropped below `4 GiB` (`PLAY_WARM_STOP_BELOW`),
/// permanently disabling background play-warm builders (`46-ravana 8103b7e2`).
#[inline]
pub(crate) fn play_warm_stopped() -> bool {
    PLAY_WARM_STOPPED.load(Ordering::Relaxed)
}

/// Samples Windows commit + usable pagefile growth and updates pressure levels.
/// Intended to be called every ~5 s from `pipeline::make`'s progress thread (never under hot locks).
pub(crate) fn sample_and_note() -> Option<Reading> {
    if !enabled() {
        return None;
    }
    let commit = system_commit()?;
    let growth = page_files()
        .map(|files| usable_growth(&files, drive_free, PAGE_FILE_DRIVE_RESERVE))
        .unwrap_or(0);
    let reading = apply_sim_commit_clamp(Reading::from_parts(commit, growth), sim_commit_cap_bytes());
    note(reading);
    Some(reading)
}

/// Applies `reading` to the commit-pressure state machine, permanently stopping play-warm
/// below `4 GiB` and triggering immediate mip + empty-heap trimming on pressure rise.
pub(crate) fn note(reading: Reading) {
    LAST_HEADROOM.store(reading.headroom, Ordering::Relaxed);
    LAST_GROWTH.store(reading.growth, Ordering::Relaxed);
    if !enabled() {
        return;
    }
    let section_mib = section_backed_bytes() >> 20;
    if reading.headroom < PLAY_WARM_STOP_BELOW && !PLAY_WARM_STOPPED.swap(true, Ordering::AcqRel) {
        tracing::warn!(
            used_mib = reading.used >> 20,
            limit_mib = reading.limit >> 20,
            growth_mib = reading.growth >> 20,
            headroom_mib = reading.headroom >> 20,
            section_backed_mib = section_mib,
            "commit pressure: usable commit headroom below 4 GiB; permanently tearing down background play-warm builders"
        );
    }

    let moved = LEVEL.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |stored| {
        let was = CommitPressure::from_stored(stored);
        let now = CommitPressure::after(was, reading.headroom) as u8;
        (now != stored).then_some(now)
    });
    let Ok(stored) = moved else {
        return;
    };
    let was = CommitPressure::from_stored(stored);
    let now = CommitPressure::after(was, reading.headroom);
    let bit = 1u8 << (now as u8);
    let first = now > was && (WARNED.fetch_or(bit, Ordering::Relaxed) & bit) == 0;
    if first {
        tracing::warn!(
            used_mib = reading.used >> 20,
            limit_mib = reading.limit >> 20,
            growth_mib = reading.growth >> 20,
            headroom_mib = reading.headroom >> 20,
            section_backed_mib = section_mib,
            "commit pressure: {was:?} -> {now:?}: Windows commit headroom is low; {}. Close other apps or let \
             Windows grow the page file (said once per level)",
            now.action()
        );
    } else {
        tracing::info!(
            used_mib = reading.used >> 20,
            limit_mib = reading.limit >> 20,
            growth_mib = reading.growth >> 20,
            headroom_mib = reading.headroom >> 20,
            section_backed_mib = section_mib,
            "commit pressure: {was:?} -> {now:?}; {}",
            now.action()
        );
    }
    if now > was {
        crate::mips::trim_kept(now);
        crate::texheap::trim_empty_for_commit_pressure();
    } else if now < was {
        crate::pipeline::make::wake_workers();
    }
}

#[cfg(test)]
mod tests {
    use super::CommitPressure::{self, Critical, Normal, Tight};
    use super::{
        CRITICAL_BELOW, NORMAL_FROM, PAGE_FILE_DRIVE_RESERVE, PageFile, Reading, SystemCommit,
        TIGHT_BELOW, TIGHT_FROM, apply_sim_commit_clamp, enabled_for, parse_bool_flag,
        parse_sim_commit_bytes, usable_growth,
    };

    const GIB: u64 = 1 << 30;

    #[test]
    fn commit_pressure_hysteresis_matches_thresholds() {
        assert_eq!(CommitPressure::after(Normal, TIGHT_BELOW), Normal);
        assert_eq!(CommitPressure::after(Normal, TIGHT_BELOW - 1), Tight);
        assert_eq!(CommitPressure::after(Tight, NORMAL_FROM - 1), Tight);
        assert_eq!(CommitPressure::after(Tight, NORMAL_FROM), Normal);
        assert_eq!(CommitPressure::after(Tight, CRITICAL_BELOW), Tight);
        assert_eq!(CommitPressure::after(Tight, CRITICAL_BELOW - 1), Critical);
        assert_eq!(CommitPressure::after(Critical, TIGHT_FROM - 1), Critical);
        assert_eq!(CommitPressure::after(Critical, TIGHT_FROM), Tight);
        assert_eq!(CommitPressure::after(Critical, NORMAL_FROM), Normal);
    }

    #[test]
    fn enabled_defaults_on_native_windows_and_off_on_wine() {
        assert!(enabled_for(None, false));
        assert!(!enabled_for(None, true));
        assert!(!enabled_for(Some("0"), false));
        assert!(enabled_for(Some("1"), true));
    }

    #[test]
    fn usable_growth_respects_per_drive_reserve_and_fixed_files() {
        let files = [
            PageFile { drive: Some(b'C'), size: 4 * GIB, most: 16 * GIB },
            PageFile { drive: Some(b'D'), size: 8 * GIB, most: 8 * GIB },
            PageFile { drive: None, size: 2 * GIB, most: 10 * GIB },
        ];
        assert_eq!(
            usable_growth(&files, |d| (d == b'C').then_some(5 * GIB), PAGE_FILE_DRIVE_RESERVE),
            3 * GIB
        );
        assert_eq!(
            usable_growth(&files, |d| (d == b'C').then_some(3 << 29), PAGE_FILE_DRIVE_RESERVE),
            0
        );
    }

    #[test]
    fn sim_commit_mb_parses_and_clamps_headroom_consistently() {
        for off in [None, Some(""), Some("  "), Some("0"), Some("off"), Some("false"), Some("no"), Some("abc")] {
            assert_eq!(parse_sim_commit_bytes(off), None, "{off:?}");
        }
        assert_eq!(parse_sim_commit_bytes(Some("2048")), Some(2048 << 20));
        assert_eq!(parse_sim_commit_bytes(Some(" 512 ")), Some(512 << 20));

        let raw = Reading::from_parts(SystemCommit { used: 10 * GIB, limit: 20 * GIB }, 4 * GIB);
        assert_eq!(raw.headroom, 14 * GIB);
        assert_eq!(apply_sim_commit_clamp(raw, None), raw);
        assert_eq!(apply_sim_commit_clamp(raw, Some(16 * GIB)), raw);

        let clamped = apply_sim_commit_clamp(raw, Some(2 * GIB));
        assert_eq!(
            clamped,
            Reading {
                used: 10 * GIB,
                limit: 12 * GIB,
                growth: 0,
                headroom: 2 * GIB,
            }
        );
    }

    #[test]
    fn sim_no_rebar_defaults_off_and_parses_on_values() {
        for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no"), Some("maybe")] {
            assert!(!parse_bool_flag(off), "{off:?}");
        }
        for on in [Some("1"), Some("on"), Some("ON"), Some("true"), Some(" yes ")] {
            assert!(parse_bool_flag(on), "{on:?}");
        }
    }

    #[test]
    fn usable_headroom_adds_pagefile_growth_and_respects_sim_cap_and_fixed_files() {
        use super::usable_headroom_for;
        // Auto-expanding pagefile: raw commit_free=945 MiB + 93 GiB growth -> healthy headroom.
        assert_eq!(
            usable_headroom_for(Some(945 << 20), Some(94 * GIB), 93 * GIB, None),
            Some((945 << 20) + 93 * GIB)
        );
        // Fixed pagefile (growth=0): live raw drop takes effect immediately without 5 s staleness.
        assert_eq!(
            usable_headroom_for(Some(900 << 20), Some(8 * GIB), 0, None),
            Some(900 << 20)
        );
        // Before first sample (last_headroom=None, growth=0): returns raw unchanged.
        assert_eq!(
            usable_headroom_for(Some(2 * GIB), None, 0, None),
            Some(2 * GIB)
        );
        // Missing live sample falls back to last_headroom.
        assert_eq!(usable_headroom_for(None, Some(6 * GIB), 4 * GIB, None), Some(6 * GIB));
        // QA simulation cap clamps reported headroom even when growth/raw are large.
        assert_eq!(
            usable_headroom_for(Some(10 * GIB), Some(12 * GIB), 93 * GIB, Some(2 * GIB)),
            Some(2 * GIB)
        );
        assert_eq!(
            usable_headroom_for(Some(10 * GIB), Some(1 << 30), 93 * GIB, Some(2 * GIB)),
            Some(1 * GIB)
        );
    }
}
