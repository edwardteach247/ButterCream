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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU64, Ordering, fence};

/// Windows `ERROR_COMMITMENT_LIMIT` ("The paging file is too small for this operation to complete").
pub const ERROR_COMMITMENT_LIMIT: i32 = 1455;

/// Keep-free reserve left on every pagefile volume before counting pagefile growth (`2 GiB`).
pub const PAGE_FILE_DRIVE_RESERVE: u64 = 2 << 30;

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

/// One lock-free, allocation-free record of the most recent commit-limit failure
/// (safe to call inside a Vectored Exception Handler).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Failure {
    pub site: &'static str,
    pub address: u64,
    pub bytes: u64,
    pub code: i32,
    pub count: u64,
}

const SITE_UNKNOWN: u8 = 0;
const SITE_PAGER: u8 = 1;
const SITE_WCDEMAND: u8 = 2;
const SITE_WCDEMAND_FAULT: u8 = 3;
const SITE_XMEM: u8 = 4;
const SITE_OTHER: u8 = 5;

fn site_code(site: &str) -> u8 {
    match site {
        "pager" => SITE_PAGER,
        "wcdemand" => SITE_WCDEMAND,
        "wcdemand-fault" => SITE_WCDEMAND_FAULT,
        "xmem" => SITE_XMEM,
        _ => SITE_OTHER,
    }
}

fn site_name(code: u8) -> &'static str {
    match code {
        SITE_PAGER => "pager",
        SITE_WCDEMAND => "wcdemand",
        SITE_WCDEMAND_FAULT => "wcdemand-fault",
        SITE_XMEM => "xmem",
        SITE_OTHER => "other",
        _ => "unknown",
    }
}

static LAST_SITE: AtomicU8 = AtomicU8::new(SITE_UNKNOWN);
static LAST_ADDR: AtomicU64 = AtomicU64::new(0);
static LAST_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_CODE: AtomicI32 = AtomicI32::new(0);
static FAILURE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Records a commit failure without locking or allocating (safe in VEH handlers).
pub fn record_failure(site: &str, address: usize, bytes: usize, code: i32) {
    LAST_ADDR.store(address as u64, Ordering::Relaxed);
    LAST_BYTES.store(bytes as u64, Ordering::Relaxed);
    LAST_CODE.store(code, Ordering::Relaxed);
    LAST_SITE.store(site_code(site), Ordering::Relaxed);
    fence(Ordering::Release);
    FAILURE_COUNT.fetch_add(1, Ordering::Release);
}

/// Returns the most recent recorded commit failure, if any.
pub fn last_failure() -> Option<Failure> {
    let count = FAILURE_COUNT.load(Ordering::Acquire);
    if count == 0 {
        return None;
    }
    Some(Failure {
        site: site_name(LAST_SITE.load(Ordering::Relaxed)),
        address: LAST_ADDR.load(Ordering::Relaxed),
        bytes: LAST_BYTES.load(Ordering::Relaxed),
        code: LAST_CODE.load(Ordering::Relaxed),
        count,
    })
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

/// System-wide commit total and limit, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemCommit {
    pub used: u64,
    pub limit: u64,
}

impl SystemCommit {
    fn from_pagefile_bytes(total: u64, avail: u64) -> Option<Self> {
        if total == 0 {
            return None;
        }
        Some(Self { used: total.saturating_sub(avail), limit: total })
    }
}

/// Queries Windows system-wide commit via `GlobalMemoryStatusEx` (single syscall,
/// lock-free, allocation-free, VEH-safe).
#[cfg(windows)]
pub fn system_commit() -> Option<SystemCommit> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: POD struct with `dwLength` initialized.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    SystemCommit::from_pagefile_bytes(m.ullTotalPageFile, m.ullAvailPageFile)
}

#[cfg(not(windows))]
pub fn system_commit() -> Option<SystemCommit> {
    None
}

/// One Windows page file parsed from `SystemPageFileInformationEx` (class 144).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageFile {
    /// Uppercase ASCII drive letter (`b'A'..=b'Z'`), if determinable.
    pub drive: Option<u8>,
    /// Current allocated size in bytes.
    pub size: u64,
    /// Maximum allowed size in bytes (`== size` for fixed page files).
    pub most: u64,
}

impl PageFile {
    pub fn growth_cap(self) -> u64 {
        self.most.saturating_sub(self.size)
    }

    pub fn is_growing(self) -> bool {
        self.most > self.size
    }
}

/// Extracts an uppercase ASCII drive letter from a Windows NT path (`\??\C:\pagefile.sys`
/// or `C:\pagefile.sys`).
fn drive_of_utf16(chars: &[u16]) -> Option<u8> {
    let mut i = 0;
    if chars.len() >= 4
        && chars[0] == b'\\' as u16
        && chars[1] == b'?' as u16
        && chars[2] == b'?' as u16
        && chars[3] == b'\\' as u16
    {
        i = 4;
    }
    if i + 1 < chars.len() && chars[i + 1] == b':' as u16 {
        let ch = u8::try_from(chars[i]).ok()?.to_ascii_uppercase();
        if ch.is_ascii_alphabetic() {
            return Some(ch);
        }
    }
    None
}

/// Hardened unaligned parser for `SYSTEM_PAGEFILE_INFORMATION_EX` (`NtQuerySystemInformation`
/// class 144) records inside `buf`, validating buffer bounds and UTF-16 string pointer ranges.
fn parse_pagefile_ex_buffer(buf: &[u8], page_size: u64) -> Vec<PageFile> {
    // Layout of SYSTEM_PAGEFILE_INFORMATION_EX on x86_64:
    //  0: NextEntryOffset (u32)
    //  4: TotalSize (u32, pages)
    //  8: TotalInUse (u32, pages)
    // 12: PeakUsage (u32, pages)
    // 16: PageFileName.Length (u16, bytes)
    // 18: PageFileName.MaximumLength (u16, bytes)
    // 20: pad (4 bytes)
    // 24: PageFileName.Buffer (usize / *const u16)
    // 32: MinimumSize (u32, pages)
    // 36: MaximumSize (u32, pages)
    const ENTRY_SIZE: usize = 40;
    let mut out = Vec::new();
    let mut offset = 0usize;
    let buf_start = buf.as_ptr() as usize;
    let buf_end = buf_start.saturating_add(buf.len());
    while offset.saturating_add(ENTRY_SIZE) <= buf.len() {
        let slice = &buf[offset..offset + ENTRY_SIZE];
        let next_off = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]) as usize;
        let total_pages = u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]) as u64;
        let name_len = u16::from_le_bytes([slice[16], slice[17]]) as usize;
        let name_ptr = usize::from_le_bytes([
            slice[24], slice[25], slice[26], slice[27], slice[28], slice[29], slice[30], slice[31],
        ]);
        let max_pages = u32::from_le_bytes([slice[36], slice[37], slice[38], slice[39]]) as u64;

        let drive = if name_ptr != 0
            && (name_ptr & 1) == 0
            && (name_len & 1) == 0
            && name_ptr >= buf_start
            && name_ptr.saturating_add(name_len) <= buf_end
        {
            let rel = name_ptr - buf_start;
            let raw = &buf[rel..rel + name_len];
            let units: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            drive_of_utf16(&units)
        } else {
            None
        };

        let size = total_pages.saturating_mul(page_size);
        let most = max_pages.saturating_mul(page_size).max(size);
        out.push(PageFile { drive, size, most });

        if next_off == 0 {
            break;
        }
        let Some(next) = offset.checked_add(next_off) else { break };
        if next <= offset {
            break;
        }
        offset = next;
    }
    out
}

/// Queries Windows page files via `NtQuerySystemInformation(144)` (`SystemPageFileInformationEx`).
#[cfg(windows)]
pub fn page_files() -> Option<Vec<PageFile>> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    const SYSTEM_PAGEFILE_INFORMATION_EX: u32 = 144;
    const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
    type NtQuerySystemInformation = unsafe extern "system" fn(u32, *mut u8, u32, *mut u32) -> i32;

    static FN: OnceLock<Option<NtQuerySystemInformation>> = OnceLock::new();
    let query = (*FN.get_or_init(|| {
        let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
        // SAFETY: ntdll is always loaded; symbol name is NUL-terminated.
        unsafe {
            let m = GetModuleHandleW(ntdll.as_ptr());
            if m.is_null() {
                return None;
            }
            let p = GetProcAddress(m, b"NtQuerySystemInformation\0".as_ptr())?;
            Some(std::mem::transmute::<_, NtQuerySystemInformation>(p))
        }
    }))?;

    let mut len = 4096u32;
    for _ in 0..4 {
        let mut buf = vec![0u8; len as usize];
        let mut needed = 0u32;
        // SAFETY: valid writable buffer of `len` bytes.
        let status = unsafe { query(SYSTEM_PAGEFILE_INFORMATION_EX, buf.as_mut_ptr(), len, &mut needed) };
        if status == 0 {
            let written = (needed as usize).min(buf.len());
            return Some(parse_pagefile_ex_buffer(&buf[..written], 4096));
        }
        if status == STATUS_INFO_LENGTH_MISMATCH {
            len = needed.max(len.saturating_mul(2)).min(1 << 20);
            continue;
        }
        return None;
    }
    None
}

#[cfg(not(windows))]
pub fn page_files() -> Option<Vec<PageFile>> {
    None
}

/// Free disk bytes available on `drive` (`b'A'..=b'Z'`).
#[cfg(windows)]
pub fn drive_free(drive: u8) -> Option<u64> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    if !drive.is_ascii_alphabetic() {
        return None;
    }
    let root = [u16::from(drive.to_ascii_uppercase()), b':' as u16, b'\\' as u16, 0];
    let mut avail = 0u64;
    let mut total = 0u64;
    let mut free = 0u64;
    // SAFETY: NUL-terminated UTF-16 root path and valid out pointers.
    if unsafe { GetDiskFreeSpaceExW(root.as_ptr(), &mut avail, &mut total, &mut free) } == 0 {
        return None;
    }
    Some(avail)
}

#[cfg(not(windows))]
pub fn drive_free(_drive: u8) -> Option<u64> {
    None
}

/// Computes total usable pagefile growth across `files`, reserving `reserve` bytes on
/// each drive so a nearly full volume is never over-counted as available commit headroom.
pub fn usable_growth(files: &[PageFile], mut free_on_drive: impl FnMut(u8) -> Option<u64>, reserve: u64) -> u64 {
    let mut per_drive: [(u8, u64); 26] = [(0, 0); 26];
    let mut drive_count = 0usize;
    for &pf in files {
        let cap = pf.growth_cap();
        if cap == 0 {
            continue;
        }
        let Some(drive) = pf.drive else { continue };
        let d = drive.to_ascii_uppercase();
        if let Some(entry) = per_drive[..drive_count].iter_mut().find(|e| e.0 == d) {
            entry.1 = entry.1.saturating_add(cap);
        } else if drive_count < per_drive.len() {
            per_drive[drive_count] = (d, cap);
            drive_count += 1;
        }
    }
    let mut total = 0u64;
    for &(drive, wanted) in &per_drive[..drive_count] {
        if let Some(free) = free_on_drive(drive) {
            let usable = free.saturating_sub(reserve);
            total = total.saturating_add(wanted.min(usable));
        }
    }
    total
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

static LEVEL: AtomicU8 = AtomicU8::new(CommitPressure::Normal as u8);
static WARNED: AtomicU8 = AtomicU8::new(0);
static PLAY_WARM_STOPPED: AtomicBool = AtomicBool::new(false);
static LAST_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

/// Current commit-pressure level: one relaxed atomic load.
#[inline]
pub(crate) fn current() -> CommitPressure {
    CommitPressure::from_stored(LEVEL.load(Ordering::Relaxed))
}

/// Most recently observed usable commit headroom in bytes (`None` before first probe).
#[inline]
pub(crate) fn last_headroom_bytes() -> Option<u64> {
    let v = LAST_HEADROOM.load(Ordering::Relaxed);
    (v != u64::MAX).then_some(v)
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
    let reading = Reading::from_parts(commit, growth);
    note(reading);
    Some(reading)
}

/// Applies `reading` to the commit-pressure state machine, permanently stopping play-warm
/// below `4 GiB` and triggering immediate mip + empty-heap trimming on pressure rise.
pub(crate) fn note(reading: Reading) {
    LAST_HEADROOM.store(reading.headroom, Ordering::Relaxed);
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
    }
}

#[cfg(test)]
mod tests {
    use super::CommitPressure::{self, Critical, Normal, Tight};
    use super::{
        CRITICAL_BELOW, NORMAL_FROM, PAGE_FILE_DRIVE_RESERVE, PageFile, TIGHT_BELOW, TIGHT_FROM,
        drive_of_utf16, enabled_for, parse_pagefile_ex_buffer, usable_growth,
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
            PageFile { drive: Some(b'C'), size: 4 * GIB, most: 16 * GIB }, // wants 12 GiB
            PageFile { drive: Some(b'D'), size: 8 * GIB, most: 8 * GIB },  // fixed -> 0
            PageFile { drive: None, size: 2 * GIB, most: 10 * GIB },       // unknown drive -> ignored
        ];
        // C: has 5 GiB free -> 3 GiB usable after 2 GiB reserve.
        assert_eq!(
            usable_growth(&files, |d| (d == b'C').then_some(5 * GIB), PAGE_FILE_DRIVE_RESERVE),
            3 * GIB
        );
        // C: has 1.5 GiB free -> 0 usable (< 2 GiB reserve).
        assert_eq!(
            usable_growth(&files, |d| (d == b'C').then_some(3 << 29), PAGE_FILE_DRIVE_RESERVE),
            0
        );
    }

    #[test]
    fn pagefile_ex_parser_reads_unaligned_entries_and_drive_letter() {
        let utf16: Vec<u16> = "\\??\\C:\\pagefile.sys".encode_utf16().collect();
        assert_eq!(drive_of_utf16(&utf16), Some(b'C'));

        let mut buf = vec![0u8; 40 + utf16.len() * 2];
        let name_ptr = buf.as_ptr() as usize + 40;
        buf[4..8].copy_from_slice(&1024u32.to_le_bytes()); // TotalSize = 1024 pages (4 MiB)
        buf[16..18].copy_from_slice(&((utf16.len() * 2) as u16).to_le_bytes());
        buf[24..32].copy_from_slice(&name_ptr.to_le_bytes());
        buf[36..40].copy_from_slice(&4096u32.to_le_bytes()); // MaximumSize = 4096 pages (16 MiB)
        for (i, ch) in utf16.iter().enumerate() {
            buf[40 + i * 2..40 + i * 2 + 2].copy_from_slice(&ch.to_le_bytes());
        }
        let parsed = parse_pagefile_ex_buffer(&buf, 4096);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0], PageFile { drive: Some(b'C'), size: 4 << 20, most: 16 << 20 });
    }
}
