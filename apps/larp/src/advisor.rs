//! Startup hardware & driver health advisor for `larp`.
//!
//! Checks (read-only, sub-millisecond, no admin required):
//! 1. Whether an NVIDIA GPU still has the default 512 MiB shader heap (`0x001ABC0F`),
//!    which can cause `0x887A0005` Device Lost crashes.
//! 2. Whether desktop RAM is running below its SMBIOS rated speed (XMP/EXPO off).
//! 3. Whether a drive holding a growable page file has less than [`DISK_RESERVE_MIB`]
//!    (2 GiB) free, so Windows may not be able to grow it.
//! 4. Whether system commit headroom (including usable page-file growth) is below
//!    [`RUN_COMMIT_MIB`] (24 GiB), risking `os error 1455` crashes.
//! 5. Whether a manually configured page file has `InitialSize < MaximumSize`
//!    (`46-ravana 58de8aa9`), where Windows can refuse commits while growing it.
//!
//! Set `LARP_NO_ADVISOR=1` (or `on` / `true` / `yes`) to silence.

#[cfg(windows)]
fn advisor_silenced() -> bool {
    std::env::var("LARP_NO_ADVISOR").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

#[cfg(windows)]
fn format_or(key: &str, args: &[&dyn std::fmt::Display], fallback: impl FnOnce() -> String) -> String {
    if larp_core::i18n::lookup(key).is_some() {
        larp_core::i18n::format(key, args)
    } else {
        fallback()
    }
}

#[cfg(windows)]
pub fn check(own_exe: Option<&std::path::Path>) {
    if advisor_silenced() {
        return;
    }

    // 1. NVIDIA shader heap check (use pre-masking full exe path so NVIDIA App
    //    full-path profiles and LARP_HOST_NAME masking are resolved accurately).
    let fallback = std::env::current_exe().ok();
    let exe = own_exe.or(fallback.as_deref());
    let own = exe
        .and_then(|p| p.to_str().map(str::to_owned))
        .unwrap_or_else(|| "larp.exe".to_owned());
    if let Some(heap_mb) = crate::nvprofile::query_heap_mb(&own) {
        if heap_mb.is_none_or(|mb| mb < 1024) {
            eprintln!("{}", larp_core::i18n::text("advisor.nv_heap_warn"));
            eprintln!("{}", larp_core::i18n::text("advisor.nv_heap_fix"));
        }
    }

    // 2. SMBIOS Type 17 RAM speed vs rated speed check (XMP/EXPO off detection)
    if let Some((configured, rated)) = check_ram_below_rated() {
        eprintln!(
            "{}",
            larp_core::i18n::format("advisor.ram_below_rated", &[&configured, &rated])
        );
    }

    // 3. and 4. Page-file drive reserve (<2 GiB) & commit headroom (<24 GiB).
    let system_drive = std::env::var("SystemDrive")
        .ok()
        .and_then(|d| larp_core::commit::drive_of(&d));
    let advice = page_file_advice(
        larp_core::commit::system_commit(),
        larp_core::commit::page_files().as_deref(),
        system_drive,
        larp_core::commit::drive_free,
    );
    if let Some(low) = advice.low_disk {
        let drive_ch = char::from(low.drive);
        let reserve_gib = DISK_RESERVE_MIB >> 10;
        eprintln!(
            "{}",
            format_or(
                "advisor.page_file_disk_low",
                &[&drive_ch, &low.free_mib, &reserve_gib],
                || format!(
                    "advisor        WARNING: Drive {drive_ch}: holds a growable page file with only {} MiB free (under {reserve_gib} GiB); Windows may be unable to grow the page file.",
                    low.free_mib
                ),
            )
        );
    }
    if let Some(tight) = advice.tight {
        let run_gib = RUN_COMMIT_MIB >> 10;
        eprintln!(
            "{}",
            format_or(
                "advisor.commit_low",
                &[&tight.used_mib, &tight.limit_mib, &tight.free_mib, &run_gib],
                || format!(
                    "advisor        WARNING: Tight Windows commit headroom: {} MiB of {} MiB used ({} MiB free including usable page-file growth, under {run_gib} GiB recommended).",
                    tight.used_mib, tight.limit_mib, tight.free_mib
                ),
            )
        );
        let fix = match advice.disk_fix {
            Some(drive) => {
                let drive_ch = char::from(drive);
                format_or("advisor.commit_low_fix_disk", &[&drive_ch], || {
                    format!(
                        "advisor        FIX: Free disk space on drive {drive_ch}: so Windows can grow the page file, or close other applications."
                    )
                })
            }
            None => format_or("advisor.commit_low_fix", &[&tight.short_gib], || {
                format!(
                    "advisor        FIX: Set a system-managed page file or raise its maximum by at least {} GiB (and close other applications) to avoid os error 1455 crashes.",
                    tight.short_gib
                )
            }),
        };
        eprintln!("{fix}");
    }

    // 5. Manually configured growing page file (`InitialSize < MaximumSize`, 46-ravana 58de8aa9).
    let configured = larp_core::commit::configured_page_files();
    if let Some(growing) = growing_page_file(&configured) {
        let drive_ch = char::from(growing.drive);
        let init_gib = growing.initial_bytes as f64 / (1u64 << 30) as f64;
        let max_gib = growing.max_bytes as f64 / (1u64 << 30) as f64;
        eprintln!(
            "advisor        WARNING: Page file on {drive_ch}: is set manually to {init_gib:.1} GiB initial, growing to {max_gib:.1} GiB maximum. Windows can refuse commits (os error 1455) while expanding it; set Initial size equal to Maximum ({max_gib:.1} GiB) or use System managed."
        );
    }
}

#[cfg(not(windows))]
pub fn check(_own_exe: Option<&std::path::Path>) {}

/// Reads SMBIOS Type 17 (Memory Device) tables via `GetSystemFirmwareTable('RSMB', 0)`.
/// Returns `Some((configured_mts, rated_mts))` if any populated DIMM is running
/// meaningfully below its rated speed (e.g., 2133 vs 3200 MT/s).
#[cfg(windows)]
fn check_ram_below_rated() -> Option<(u16, u16)> {
    const RSMB: u32 = u32::from_be_bytes(*b"RSMB");
    unsafe extern "system" {
        fn GetSystemFirmwareTable(
            provider: u32,
            id: u32,
            buf: *mut u8,
            size: u32,
        ) -> u32;
    }
    let size = unsafe { GetSystemFirmwareTable(RSMB, 0, std::ptr::null_mut(), 0) };
    if size < 16 || size > 4 * 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; size as usize];
    let got = unsafe { GetSystemFirmwareTable(RSMB, 0, buf.as_mut_ptr(), size) };
    if got < 16 {
        return None;
    }
    parse_smbios_ram_below_rated(&buf[8..got as usize])
}

#[cfg(any(windows, test))]
fn parse_smbios_ram_below_rated(data: &[u8]) -> Option<(u16, u16)> {
    let mut i = 0usize;
    let mut worst: Option<(u16, u16)> = None;
    while i + 4 <= data.len() {
        let kind = data[i];
        let len = data[i + 1] as usize;
        if len < 4 || i + len > data.len() {
            break;
        }
        // SMBIOS Type 17: Memory Device
        // Offset 0x0C: Size (u16, 0 = empty slot)
        // Offset 0x15: Speed (rated MT/s, u16)
        // Offset 0x20: Configured Memory Speed (MT/s, u16, SMBIOS 2.7+)
        if kind == 17 && len >= 0x22 {
            let mem_size = u16::from_le_bytes([data[i + 0x0C], data[i + 0x0D]]);
            let rated = u16::from_le_bytes([data[i + 0x15], data[i + 0x16]]);
            let configured = u16::from_le_bytes([data[i + 0x20], data[i + 0x21]]);
            if mem_size != 0
                && rated >= 2400
                && rated < 20000
                && configured >= 1600
                && configured + 200 < rated
            {
                worst = Some(match worst {
                    Some((c, r)) if c <= configured => (c, r),
                    _ => (configured, rated),
                });
            }
        }
        // Advance past formatted area + double-NUL string section
        let mut j = i + len;
        while j + 1 < data.len() {
            if data[j] == 0 && data[j + 1] == 0 {
                j += 2;
                break;
            }
            j += 1;
        }
        i = j;
    }
    worst
}

/// Recommended startup commit headroom (24 GiB) including usable page-file growth.
#[cfg(any(windows, test))]
const RUN_COMMIT_MIB: u64 = 24 << 10;

/// Minimum free space kept on a growable page-file drive (2 GiB).
#[cfg(any(windows, test))]
const DISK_RESERVE_MIB: u64 = larp_core::commit::PAGE_FILE_DRIVE_RESERVE >> 20;

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LowDisk {
    drive: u8,
    free_mib: u64,
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommitTight {
    used_mib: u64,
    limit_mib: u64,
    free_mib: u64,
    short_gib: u64,
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PageFileAdvice {
    low_disk: Option<LowDisk>,
    tight: Option<CommitTight>,
    disk_fix: Option<u8>,
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GrowingPageFile {
    drive: u8,
    initial_bytes: u64,
    max_bytes: u64,
}

#[cfg(any(windows, test))]
fn growing_page_file(files: &[larp_core::commit::ConfiguredPageFile]) -> Option<GrowingPageFile> {
    files.iter().find_map(|f| {
        let (initial, most) = f.initial.zip(f.most)?;
        (initial < most).then_some(GrowingPageFile {
            drive: f.drive,
            initial_bytes: initial,
            max_bytes: most,
        })
    })
}

#[cfg(any(windows, test))]
fn disk_capped_drive(
    files: &[larp_core::commit::PageFile],
    free_for: &mut impl FnMut(u8) -> Option<u64>,
) -> Option<u8> {
    let mut per_drive: Vec<(u8, u64)> = Vec::new();
    for file in files {
        let Some(drive) = file.drive else { continue };
        let grows = file.most.saturating_sub(file.size);
        match per_drive.iter_mut().find(|d| d.0 == drive) {
            Some(d) => d.1 = d.1.saturating_add(grows),
            None => per_drive.push((drive, grows)),
        }
    }
    for (drive, grows) in per_drive {
        if grows == 0 {
            continue;
        }
        if free_for(drive).is_some_and(|free| {
            free.saturating_sub(larp_core::commit::PAGE_FILE_DRIVE_RESERVE) < grows
        }) {
            return Some(drive);
        }
    }
    None
}

#[cfg(any(windows, test))]
fn page_file_advice(
    commit: Option<larp_core::commit::SystemCommit>,
    files: Option<&[larp_core::commit::PageFile]>,
    system_drive: Option<u8>,
    mut free_for: impl FnMut(u8) -> Option<u64>,
) -> PageFileAdvice {
    let mut low_disk_on = |drive: u8| {
        let free_mib = free_for(drive)? >> 20;
        (free_mib < DISK_RESERVE_MIB).then_some(LowDisk { drive, free_mib })
    };
    let low_disk = match files {
        Some(files) => files
            .iter()
            .filter(|f| f.most > f.size)
            .find_map(|f| low_disk_on(f.drive?)),
        None => system_drive.and_then(low_disk_on),
    };
    let tight = match (commit, files) {
        (Some(commit), Some(files)) => {
            let growth = larp_core::commit::usable_growth(
                files,
                &mut free_for,
                larp_core::commit::PAGE_FILE_DRIVE_RESERVE,
            );
            commit_headroom_warning(commit, growth)
        }
        _ => None,
    };
    let disk_fix = if tight.is_some() {
        low_disk
            .map(|low| low.drive)
            .or_else(|| files.and_then(|files| disk_capped_drive(files, &mut free_for)))
    } else {
        None
    };
    PageFileAdvice { low_disk, tight, disk_fix }
}

#[cfg(any(windows, test))]
fn commit_headroom_warning(
    commit: larp_core::commit::SystemCommit,
    growth: u64,
) -> Option<CommitTight> {
    let free_mib = commit
        .limit
        .saturating_add(growth)
        .saturating_sub(commit.used)
        >> 20;
    (free_mib < RUN_COMMIT_MIB).then(|| CommitTight {
        used_mib: commit.used >> 20,
        limit_mib: commit.limit >> 20,
        free_mib,
        short_gib: (RUN_COMMIT_MIB - free_mib).div_ceil(1 << 10),
    })
}

#[cfg(test)]
mod tests {
    use super::{
        CommitTight, GrowingPageFile, LowDisk, PageFileAdvice, commit_headroom_warning,
        growing_page_file, page_file_advice,
    };
    use larp_core::commit::{ConfiguredPageFile, PageFile, SystemCommit};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn commit(used_mib: u64, limit_mib: u64) -> SystemCommit {
        SystemCommit {
            used: used_mib * MIB,
            limit: limit_mib * MIB,
        }
    }

    fn file(drive: u8, size: u64, most: u64) -> PageFile {
        PageFile {
            drive: Some(drive),
            size,
            most,
        }
    }

    fn advice(
        commit: Option<SystemCommit>,
        files: Option<&[PageFile]>,
        system_drive: Option<u8>,
        free: &[(u8, u64)],
    ) -> PageFileAdvice {
        page_file_advice(commit, files, system_drive, |drive| {
            free.iter().find(|f| f.0 == drive).map(|f| f.1)
        })
    }

    #[test]
    fn full_system_drive_and_tight_limit_both_warn() {
        let files = [file(b'C', 16 * GIB, 48 * GIB)];
        let got = advice(
            Some(commit(9_200, 31_656)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 0)],
        );
        assert_eq!(got.low_disk, Some(LowDisk { drive: b'C', free_mib: 0 }));
        assert_eq!(
            got.tight,
            Some(CommitTight {
                used_mib: 9_200,
                limit_mib: 31_656,
                free_mib: 22_456,
                short_gib: 3,
            })
        );
        assert_eq!(got.disk_fix, Some(b'C'));
    }

    #[test]
    fn system_managed_page_file_with_room_is_not_warned() {
        let files = [file(b'C', 4 * GIB, 32 * GIB)];
        let got = advice(
            Some(commit(6 << 10, 20 << 10)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 100 * GIB)],
        );
        assert_eq!(got, PageFileAdvice::default());
    }

    #[test]
    fn disk_limited_growth_above_reserve_points_to_disk_fix() {
        let files = [file(b'C', 4 * GIB, 32 * GIB)];
        let got = advice(
            Some(commit(8 << 10, 20 << 10)),
            Some(&files),
            Some(b'C'),
            &[(b'C', 4 * GIB)],
        );
        assert_eq!(got.low_disk, None);
        assert_eq!(got.disk_fix, Some(b'C'));
        assert_eq!(got.tight.map(|t| (t.free_mib, t.short_gib)), Some((14 << 10, 10)));
    }

    #[test]
    fn commit_warning_starts_one_mib_below_24_gib() {
        assert_eq!(commit_headroom_warning(commit(0, 24 << 10), 0), None);
        assert_eq!(
            commit_headroom_warning(commit(1, 24 << 10), 0).map(|t| (t.free_mib, t.short_gib)),
            Some(((24 << 10) - 1, 1))
        );
        assert_eq!(commit_headroom_warning(commit(1, 24 << 10), MIB), None);
    }

    #[test]
    fn growing_manual_page_file_warns_while_fixed_and_managed_do_not() {
        let managed = [ConfiguredPageFile {
            drive: b'C',
            initial: None,
            most: None,
        }];
        assert_eq!(growing_page_file(&managed), None);

        let fixed = [ConfiguredPageFile {
            drive: b'C',
            initial: Some(32 * GIB),
            most: Some(32 * GIB),
        }];
        assert_eq!(growing_page_file(&fixed), None);

        let growing = [ConfiguredPageFile {
            drive: b'C',
            initial: Some(32 * GIB),
            most: Some(48 * GIB),
        }];
        assert_eq!(
            growing_page_file(&growing),
            Some(GrowingPageFile {
                drive: b'C',
                initial_bytes: 32 * GIB,
                max_bytes: 48 * GIB,
            })
        );
    }
}
