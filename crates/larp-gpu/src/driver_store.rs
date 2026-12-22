//! Prevents Windows' `D3DSCache.dll` from NTFS-compressing this process's
//! compiled pipeline store (`W15A-1`, ported from `95-butucas-build` `f053dc1`,
//! GPL-3.0-or-later).
//!
//! `D3DSCache.dll` calls `DeviceIoControl(..., FSCTL_SET_COMPRESSION, ...)` on
//! `%LOCALAPPDATA%\D3DSCache\<hash>\*.dxcache`, which barely shrinks compiled
//! shaders (e.g. `11.12 GB -> 11.09 GB`) while throttling cold NVMe reads to
//! `~30 MB/s` (`59.5 ms -> 1.5 ms`/pipeline). Only this process's IAT slot in
//! `D3DSCache.dll` is patched; zero OS/filesystem settings are mutated.
//!
//! - [`keep_plain`]: disables `FSCTL_SET_COMPRESSION` for this process (default
//!   ON; `LARP_DXCACHE_KEEP_PLAIN=0` disables).
//! - [`make_plain`]: clears `FILE_ATTRIBUTE_COMPRESSED` on existing `.dxcache`
//!   and `-wal` files in this process's store (opt-in via
//!   `LARP_DXCACHE_MAKE_PLAIN=1` or offline preload; never runs during gameplay).

use std::ffi::c_void;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

#[repr(C)]
struct Region {
    base: usize,
    allocation: usize,
    allocation_protect: u32,
    partition: u16,
    size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}
const _: () = assert!(std::mem::size_of::<Region>() == 48);

const MEM_MAPPED: u32 = 0x4_0000;
const FILE_ATTRIBUTE_COMPRESSED: u32 = 0x800;
const FSCTL_SET_COMPRESSION: u32 = 0x9_C040;
/// Others may read, write, and delete it meanwhile: the runtime has it open.
const SHARE_ALL: u32 = 7;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualQuery(at: *const c_void, region: *mut Region, size: usize) -> usize;
    fn GetCurrentProcess() -> *mut c_void;
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn VirtualProtect(at: *const c_void, size: usize, protect: u32, before: *mut u32) -> i32;
    fn K32GetMappedFileNameW(process: *mut c_void, at: *const c_void, name: *mut u16, size: u32) -> u32;
    fn DeviceIoControl(
        file: *mut c_void,
        code: u32,
        input: *const c_void,
        input_size: u32,
        output: *mut c_void,
        output_size: u32,
        returned: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
}

type IoControl = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *const c_void,
    u32,
    *mut c_void,
    u32,
    *mut u32,
    *mut c_void,
) -> i32;

fn keep_plain_enabled_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub fn make_plain_requested() -> bool {
    std::env::var("LARP_DXCACHE_MAKE_PLAIN").is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// What `D3DSCache.dll` calls in place of `DeviceIoControl`: silently grants
/// `FSCTL_SET_COMPRESSION` requests without compressing the file, forwarding
/// all other IOCTLs untouched.
unsafe extern "system" fn io_control(
    file: *mut c_void,
    code: u32,
    input: *const c_void,
    input_size: u32,
    output: *mut c_void,
    output_size: u32,
    returned: *mut u32,
    overlapped: *mut c_void,
) -> i32 {
    if code == FSCTL_SET_COMPRESSION {
        if !returned.is_null() {
            // SAFETY: caller passed a valid out pointer for `lpBytesReturned`.
            unsafe { returned.write(0) };
        }
        return 1;
    }
    // SAFETY: forwards caller arguments unchanged.
    unsafe { DeviceIoControl(file, code, input, input_size, output, output_size, returned, overlapped) }
}

/// Patches this process's `D3DSCache.dll` IAT entry for `DeviceIoControl` so
/// newly written pipeline store files are left uncompressed. Call once at
/// startup before D3D12 creates a device. Returns `true` if patched.
pub fn keep_plain() -> bool {
    static DONE: AtomicBool = AtomicBool::new(false);
    static RESULT: AtomicBool = AtomicBool::new(false);
    if !keep_plain_enabled_from(std::env::var("LARP_DXCACHE_KEEP_PLAIN").ok().as_deref()) {
        tracing::info!("driver_store: LARP_DXCACHE_KEEP_PLAIN=0; leaving D3DSCache compression unchanged");
        return false;
    }
    if DONE.swap(true, Ordering::AcqRel) {
        return RESULT.load(Ordering::Acquire);
    }
    if crate::host::on_wine() {
        return false;
    }
    const SYSTEM32: u32 = 0x800;
    const PAGE_READWRITE: u32 = 4;
    let name: Vec<u16> = "D3DSCache.dll\0".encode_utf16().collect();
    // SAFETY: NUL-terminated DLL name searched only in System32.
    let base = unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), SYSTEM32) }.cast::<u8>();
    if base.is_null() {
        tracing::debug!("driver_store: D3DSCache.dll not loaded from System32");
        return false;
    }
    // SAFETY: `base` is a pinned PE32+ image mapped by the Windows loader.
    let patched = unsafe {
        let word = |at: usize| base.add(at).cast::<u32>().read_unaligned() as usize;
        let text = |at: usize| std::ffi::CStr::from_ptr(base.add(at).cast());
        let mut library = word(word(0x3C) + 24 + 112 + 8);
        let mut ok = false;
        while library != 0 && word(library + 12) != 0 && !ok {
            let (names, calls) = (word(library), word(library + 16));
            let mut i = 0;
            while names != 0 && base.add(names).cast::<usize>().add(i).read_unaligned() != 0 {
                let entry = base.add(names).cast::<usize>().add(i).read_unaligned();
                if entry >> 63 == 0 && text(entry + 2) == c"DeviceIoControl" {
                    let place = base.add(calls).cast::<usize>().add(i);
                    let mut before = 0;
                    if VirtualProtect(place.cast(), 8, PAGE_READWRITE, &mut before) == 0 {
                        break;
                    }
                    let ours: IoControl = io_control;
                    place.write(ours as usize);
                    VirtualProtect(place.cast(), 8, before, &mut before);
                    ok = true;
                    break;
                }
                i += 1;
            }
            library += 20;
        }
        ok
    };
    RESULT.store(patched, Ordering::Release);
    if patched {
        tracing::info!("driver_store: hooked D3DSCache.dll DeviceIoControl to skip FSCTL_SET_COMPRESSION (W15A-1)");
    } else {
        tracing::warn!("driver_store: D3DSCache.dll DeviceIoControl IAT slot not found; store remains default");
    }
    patched
}

/// The folder of the store this process has open (whose `*.dxcache-shm` is mapped).
fn folder() -> Option<PathBuf> {
    let mut at = 0x1_0000usize;
    let mut name = [0u16; 1024];
    loop {
        // SAFETY: plain integers; zero is valid.
        let mut region: Region = unsafe { std::mem::zeroed() };
        // SAFETY: valid region buffer; VirtualQuery accepts any probe address.
        if unsafe { VirtualQuery(at as *const c_void, &mut region, std::mem::size_of::<Region>()) } == 0 {
            return None;
        }
        if region.kind == MEM_MAPPED {
            // SAFETY: valid buffer and pseudo-handle.
            let n = unsafe {
                K32GetMappedFileNameW(GetCurrentProcess(), at as *const c_void, name.as_mut_ptr(), name.len() as u32)
            } as usize;
            if let Some(found) = store_of(&String::from_utf16_lossy(&name[..n])) {
                return Some(PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("D3DSCache").join(found));
            }
        }
        at = region.base.checked_add(region.size)?;
    }
}

/// Extracts the store folder name from a mapped `*.dxcache-shm` NT path.
fn store_of(path: &str) -> Option<&str> {
    let (folder, file) = path.rsplit_once('\\')?;
    let (parent, name) = folder.rsplit_once('\\')?;
    (file.ends_with(".dxcache-shm") && parent.ends_with("\\D3DSCache")).then_some(name)
}

/// Decompresses existing `.dxcache` and `-wal` files in this process's
/// `%LOCALAPPDATA%\D3DSCache\<hash>` folder. Only invoke offline / during
/// preload or when explicitly requested (`LARP_DXCACHE_MAKE_PLAIN=1`).
pub fn make_plain() -> usize {
    let Some(folder) = folder() else { return 0 };
    let Ok(files) = std::fs::read_dir(&folder) else { return 0 };
    let mut uncompressed = 0usize;
    for file in files.flatten() {
        let name = file.file_name();
        let kept = name.to_string_lossy();
        let Ok(about) = file.metadata() else { continue };
        if about.file_attributes() & FILE_ATTRIBUTE_COMPRESSED == 0
            || !(kept.ends_with(".dxcache") || kept.ends_with("-wal"))
        {
            continue;
        }
        let mb = about.len() >> 20;
        if mb > 100 {
            tracing::info!(file = %kept, mb, "driver_store: decompressing NTFS-compressed D3DSCache file (one-time)");
        }
        let began = std::time::Instant::now();
        let done = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(SHARE_ALL)
            .open(file.path())
            .and_then(|open| {
                let (none, mut returned) = (0u16, 0u32);
                // SAFETY: open rw handle, 2-byte COMPRESSION_FORMAT_NONE input, no output.
                let ok = unsafe {
                    DeviceIoControl(
                        open.as_raw_handle(),
                        FSCTL_SET_COMPRESSION,
                        (&raw const none).cast(),
                        2,
                        std::ptr::null_mut(),
                        0,
                        &mut returned,
                        std::ptr::null_mut(),
                    )
                };
                if ok == 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
            });
        match done {
            Ok(()) => {
                uncompressed += 1;
                if mb > 100 {
                    tracing::info!(
                        file = %kept,
                        mb,
                        elapsed_s = format_args!("{:.1}", began.elapsed().as_secs_f64()),
                        "driver_store: D3DSCache file uncompressed"
                    );
                }
            }
            Err(why) => tracing::warn!(file = %kept, error = %why, "driver_store: failed to uncompress D3DSCache file"),
        }
    }
    uncompressed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_store_name_and_kill_switch() {
        assert_eq!(
            store_of(r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef4567\abc.dxcache-shm"),
            Some("31ef4567")
        );
        assert_eq!(store_of(r"\Device\HarddiskVolume3\Other\31ef4567\abc.dxcache-shm"), None);
        assert_eq!(store_of(r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef\abc.dxcache"), None);
        assert!(keep_plain_enabled_from(None));
        assert!(keep_plain_enabled_from(Some("1")));
        assert!(!keep_plain_enabled_from(Some("0")));
        assert!(!keep_plain_enabled_from(Some("off")));
    }
}
