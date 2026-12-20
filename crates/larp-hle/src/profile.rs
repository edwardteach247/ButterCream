//! The profile capture, F11 in any build: about ten seconds of play
//! measured on the card, the processor and the frames, then a report of
//! what limits the frame rate and why (`profile-<date>_<time>.md`) with its
//! figures as a table (`.csv`), next to larp's log. F11 again ends a
//! capture early. `docs/profiling.md` says what it measures and how to read
//! it.
//!
//! The key only starts a thread of the capture's own ([`key`]); that
//! thread reads every thread's times at the start and the end
//! ([`threads`]), turns on the layer's sums for the window
//! (`larp_gpu::profile`), waits, and writes the files ([`report`]), with
//! the verdict ([`verdict`]) and the frame statistics ([`stats`]). Nothing
//! of it runs on a title thread, and while no capture runs the layer only
//! reads a flag at each frame, present and list.

mod report;
mod stats;
mod threads;
mod verdict;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long a capture runs unless F11 ends it first.
const LENGTH: Duration = Duration::from_secs(10);

/// A running capture: F11 again sets `stop`.
#[derive(Default)]
struct Running {
    stop: Mutex<bool>,
    wake: Condvar,
}

static RUNNING: Mutex<Option<Arc<Running>>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// F11 was pressed: a capture starts on a thread of its own, or the
/// running one ends early.
pub fn key() {
    let mut running = lock(&RUNNING);
    if let Some(r) = running.as_ref() {
        *lock(&r.stop) = true;
        r.wake.notify_all();
        return;
    }
    let r = Arc::new(Running::default());
    let theirs = Arc::clone(&r);
    *running = Some(r);
    let spawned = std::thread::Builder::new().name("larp-profile".to_owned()).spawn(move || {
        capture(&theirs);
        let mut running = lock(&RUNNING);
        if running.as_ref().is_some_and(|r| Arc::ptr_eq(r, &theirs)) {
            *running = None;
        }
    });
    if let Err(e) = spawned {
        *running = None;
        tracing::warn!("profile capture: not started, no thread for it ({e})");
    }
}

/// A capture, from start to written files.
fn capture(r: &Running) {
    let began = local_time();
    let start = threads::snapshot(false);
    larp_gpu::profile::begin();
    tracing::info!("profile capture: started, {} s (Shift+F11 or F11 again ends it early)", LENGTH.as_secs());
    let until = Instant::now() + LENGTH;
    let mut stop = lock(&r.stop);
    while !*stop {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        stop = r.wake.wait_timeout(stop, left).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(stop);
    let window = larp_gpu::profile::end();
    let end = threads::snapshot(true);
    let cpu = threads::compare(&start, &end, &window.roles);
    let profile = report::Profile {
        began: format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            began.wYear, began.wMonth, began.wDay, began.wHour, began.wMinute, began.wSecond
        ),
        window,
        cpu,
        processor: processor(),
        processors: std::thread::available_parallelism().map_or(0, |n| n.get()),
    };
    let verdict = report::judge(&profile);
    let name = format!(
        "profile-{:04}-{:02}-{:02}_{:02}-{:02}-{:02}",
        began.wYear, began.wMonth, began.wDay, began.wHour, began.wMinute, began.wSecond
    );
    let folder = folder();
    let tdr_warning = report::tdr_delay_warning(larp_gpu::tdr::read_values()[1]);
    if let Some(msg) = &tdr_warning {
        tracing::warn!("{msg}");
    }
    let md = report::with_tdr_warning(report::markdown(&profile, &verdict), tdr_warning.as_deref());
    match write(&folder, &name, &md, &report::csv(&profile, &verdict)) {
        Ok(path) => tracing::info!(
            "profile capture: {:.1} s, {}; written to {} (and its .csv)",
            profile.window.ms / 1e3,
            verdict.bound.name(),
            path.display()
        ),
        Err(e) => tracing::warn!("profile capture: not written to {} ({e})", folder.display()),
    }
}

/// Writes the two files into `folder` as `<name>.md` and `<name>.csv`
/// (`<name>-2` and on if those are there): the report's path.
fn write(folder: &Path, name: &str, markdown: &str, csv: &str) -> std::io::Result<PathBuf> {
    use std::io::Write as _;
    std::fs::create_dir_all(folder)?;
    for n in 1..100 {
        let stem = if n == 1 { name.to_owned() } else { format!("{name}-{n}") };
        let md = folder.join(format!("{stem}.md"));
        let table = folder.join(format!("{stem}.csv"));
        if table.exists() {
            continue;
        }
        let mut file = match std::fs::OpenOptions::new().write(true).create_new(true).open(&md) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        };
        file.write_all(markdown.as_bytes())?;
        std::fs::write(&table, csv)?;
        return Ok(md);
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, format!("{name}.md and 98 more are there")))
}

/// Where the files go: the folder of the file larp's log is written to
/// (its standard error, else its standard output, when that is a file),
/// else larp's data folder.
fn folder() -> PathBuf {
    use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE};
    [STD_ERROR_HANDLE, STD_OUTPUT_HANDLE]
        .into_iter()
        // SAFETY: a plain query; the handle is the process's and is not
        // closed here.
        .filter_map(|which| file_of(unsafe { GetStdHandle(which) }))
        .find_map(|file| file.parent().map(Path::to_path_buf))
        .unwrap_or_else(data_folder)
}

/// The file `handle` writes to, if it is a file on a disk.
fn file_of(handle: windows_sys::Win32::Foundation::HANDLE) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{FILE_NAME_NORMALIZED, FILE_TYPE_DISK, GetFileType, GetFinalPathNameByHandleW};
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return None;
    }
    // SAFETY: a plain query of a handle of the process's.
    if unsafe { GetFileType(handle) } != FILE_TYPE_DISK {
        return None;
    }
    let mut path = vec![0u16; 1024];
    loop {
        // SAFETY: `path` holds `path.len()` characters.
        let n = unsafe { GetFinalPathNameByHandleW(handle, path.as_mut_ptr(), path.len() as u32, FILE_NAME_NORMALIZED) } as usize;
        match n {
            0 => return None,
            n if n < path.len() => {
                path.truncate(n);
                break;
            }
            // Too short: `n` is the length it needs.
            n if path.len() < 32 * 1024 => path.resize(n + 1, 0),
            _ => return None,
        }
    }
    let path = String::from_utf16_lossy(&path);
    // `\\?\C:\...` to `C:\...`, `\\?\UNC\server\...` to `\\server\...`.
    let plain = match path.strip_prefix(r"\\?\") {
        Some(rest) => rest.strip_prefix(r"UNC\").map_or_else(|| rest.to_owned(), |unc| format!(r"\\{unc}")),
        None => path,
    };
    Some(PathBuf::from(std::ffi::OsString::from_wide(&plain.encode_utf16().collect::<Vec<_>>())))
}

/// larp's data folder: the one the title's storage is in
/// (`<data>/<title id>/storage`), else `LARP_DATA_DIR`, else the default.
fn data_folder() -> PathBuf {
    let storage = crate::runtime::title().storage;
    if let Some(data) = storage.parent().and_then(Path::parent).filter(|p| !p.as_os_str().is_empty()) {
        return data.to_path_buf();
    }
    if let Some(dir) = std::env::var_os("LARP_DATA_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    std::env::var_os("LOCALAPPDATA").map_or_else(|| PathBuf::from("."), |base| PathBuf::from(base).join("larp").join("data"))
}

/// The local time now.
fn local_time() -> windows_sys::Win32::Foundation::SYSTEMTIME {
    let mut t = windows_sys::Win32::Foundation::SYSTEMTIME::default();
    // SAFETY: a plain query into a structure of ours.
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
    t
}

/// The processor's name, as it gives it (empty where it does not).
fn processor() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::__cpuid;
        if __cpuid(0x8000_0000).eax < 0x8000_0004 {
            return String::new();
        }
        let bytes: Vec<u8> = (0x8000_0002..=0x8000_0004u32)
            .flat_map(|leaf| {
                let r = __cpuid(leaf);
                [r.eax, r.ebx, r.ecx, r.edx]
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        String::from_utf8_lossy(&bytes).trim_matches(|c: char| c == '\0' || c.is_whitespace()).to_owned()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_capture_in_the_same_second_gets_its_own_files() {
        let folder = std::env::temp_dir().join(format!("larp-profile-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let first = write(&folder, "profile-x", "a", "b").ok();
        let second = write(&folder, "profile-x", "c", "d").ok();
        let read = |name: &str| std::fs::read_to_string(folder.join(name)).unwrap_or_default();
        let written = [read("profile-x.md"), read("profile-x.csv"), read("profile-x-2.md"), read("profile-x-2.csv")];
        let _ = std::fs::remove_dir_all(&folder);
        assert_eq!(first.as_deref().and_then(Path::file_name), Some("profile-x.md".as_ref()));
        assert_eq!(second.as_deref().and_then(Path::file_name), Some("profile-x-2.md".as_ref()));
        assert_eq!(written, ["a", "b", "c", "d"]);
    }
}
