//! Startup hardware & driver health advisor for `larp`.
//!
//! Checks (read-only, sub-millisecond, no admin required):
//! 1. Whether an NVIDIA GPU still has the default 512 MiB shader heap (`0x001ABC0F`),
//!    which can cause `0x887A0005` Device Lost crashes.
//! 2. Whether desktop RAM is running below its SMBIOS rated speed (XMP/EXPO off).
//!
//! Set `LARP_NO_ADVISOR=1` to silence.

#[cfg(windows)]
pub fn check(own_exe: Option<&std::path::Path>) {
    if std::env::var("LARP_NO_ADVISOR").is_ok_and(|v| v.trim() == "1") {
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
        eprintln!("{}", larp_core::i18n::format("advisor.ram_below_rated", &[&configured, &rated]));
    }

    // 3. Windows commit limit / 32 GB pagefile health check (prevents 0x8007000E OOM crashes)
    if let Some((total_commit_gb, avail_commit_gb)) = check_low_commit_limit() {
        eprintln!(
            "advisor        WARNING: Windows commit limit is {total_commit_gb:.1} GB ({avail_commit_gb:.1} GB free). \
             Set a system-managed or >=32 GB pagefile to prevent 0x8007000E out-of-memory crashes."
        );
    }
}

#[cfg(windows)]
fn check_low_commit_limit() -> Option<(f64, f64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: properly sized `MEMORYSTATUSEX`.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return None;
    }
    let gb = 1024.0 * 1024.0 * 1024.0;
    let total_commit = status.ullTotalPageFile as f64 / gb;
    let avail_commit = status.ullAvailPageFile as f64 / gb;
    (total_commit < 30.0 || avail_commit < 8.0).then_some((total_commit, avail_commit))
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
    // RawSMBIOSData header is 8 bytes; table data starts at offset 8.
    let data = &buf[8..got as usize];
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
