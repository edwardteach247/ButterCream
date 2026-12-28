//! Microsoft's Agility SDK runtime for the host device.
//!
//! The D3D12 loader reads two data exports of the program,
//! `D3D12SDKVersion` and `D3D12SDKPath`, and loads that version's
//! `D3D12Core.dll` (and `d3d12SDKLayers.dll`, the debug layer of the same
//! version) from the path, relative to the program, in place of the
//! system's. `build.rs` exports them. The layer needs it for buffer views
//! by byte offset (`larp_gpu` `byteviews`): the system's runtime of
//! Windows 11 24H2 has no `ID3D12Device15`.
//!
//! With the exports and no such folder the loader makes no device, so the
//! two files (the package `Microsoft.Direct3D.D3D12` on nuget.org, its
//! `build/native/bin/x64`; both redistributable) go into `D3D12\` beside
//! `larp.exe`. vkd3d-proton reads neither export.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

/// Runtime selection recorded during [`choose`] before logging is initialized,
/// emitted once via [`log_choice`] after `larp_core::logging::init()`.
static CHOSEN: OnceLock<String> = OnceLock::new();

fn describe_choice(version: u32, why: &str) -> String {
    format!("SDK version {version} ({why})")
}

/// Logs the D3D12 runtime selected earlier by [`choose`] into `play.log`.
pub fn log_choice() {
    if let Some(choice) = CHOSEN.get() {
        tracing::info!(runtime = %choice, "D3D12 runtime selected");
    }
}

/// Pure gate deciding whether to call `D3D12EnableExperimentalFeatures` for
/// `D3D12GPUUploadHeapsOnUnsupportedOS` (`W16A-2`, `09-darner` `b54488bf` `#1169`).
#[cfg(any(windows, test))]
fn should_ask_for_upload_heaps(agility_off: bool, wine: bool, build: Option<u32>) -> bool {
    !agility_off && !wine && build.is_some_and(|b| b < 26100)
}

/// Enables `D3D12GPUUploadHeapsOnUnsupportedOS` before the first D3D12 device
/// on Windows 10 / Windows 11 pre-24H2 (`build < 26100`, non-Wine, Agility ON).
///
/// Agility SDK 1.615+ requires this opt-in on pre-24H2 builds even when Developer
/// Mode and Resizable BAR are enabled (`09-darner` `b54488bf`, issue `#1169`).
/// Without Developer Mode the call returns `E_NOINTERFACE` and leaves behavior unchanged.
#[cfg(windows)]
pub fn ask_for_upload_heaps() {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

    #[repr(C)]
    struct Guid(u32, u16, u16, [u8; 8]);
    const ON_UNSUPPORTED_OS: Guid = Guid(
        0x45dc_51f3,
        0x767f,
        0x4588,
        [0xb2, 0x06, 0x0b, 0xaa, 0x2b, 0x16, 0xfb, 0xae],
    );
    #[repr(C)]
    struct OsVersion {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform: u32,
        service_pack: [u16; 128],
    }
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(info: *mut OsVersion) -> i32;
    }
    #[link(name = "d3d12")]
    unsafe extern "system" {
        fn D3D12EnableExperimentalFeatures(
            count: u32,
            ids: *const Guid,
            configs: *const std::ffi::c_void,
            sizes: *const u32,
        ) -> i32;
    }

    let agility_off = std::env::var("LARP_AGILITY")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "system"));
    // SAFETY: `ntdll.dll` is always mapped; export is probed only, never called.
    let wine = unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
    };
    let mut version = OsVersion {
        size: size_of::<OsVersion>() as u32,
        major: 0,
        minor: 0,
        build: 0,
        platform: 0,
        service_pack: [0; 128],
    };
    // SAFETY: populates `OsVersion` whose `size` field is set above.
    let build = (unsafe { RtlGetVersion(&mut version) } >= 0).then_some(version.build);
    if !should_ask_for_upload_heaps(agility_off, wine, build) {
        return;
    }
    // SAFETY: one feature GUID and null config/size pointers (feature takes no config).
    let hr = unsafe {
        D3D12EnableExperimentalFeatures(1, &ON_UNSUPPORTED_OS, std::ptr::null(), std::ptr::null())
    };
    let os_build = build.unwrap_or(0);
    if hr >= 0 {
        tracing::info!(
            build = os_build,
            "D3D12 runtime: enabled GPUUploadHeapsOnUnsupportedOS for pre-24H2 Windows"
        );
        eprintln!("D3D12 runtime: GPU upload heaps asked for (Windows build {os_build})");
    } else {
        tracing::info!(
            build = os_build,
            hr = format_args!("{hr:#010x}"),
            "D3D12 runtime: GPUUploadHeapsOnUnsupportedOS refused (Developer Mode off or SDK < 1.615)"
        );
        eprintln!(
            "D3D12 runtime: GPU upload heaps not asked for ({hr:#010x}): Windows developer mode is off, or the runtime is older than 1.615"
        );
    }
}

/// Default Agility SDK version (`Microsoft.Direct3D.D3D12 1.621.0`).
const DEFAULT_SDK_VERSION: u32 = 621;

/// The version of the runtime in `D3D12\` (`D3D12_SDK_VERSION` of package
/// 1.621.0), or what [`choose`] puts in its place before Direct3D 12 is
/// loaded (including existing 1.620.2 installs). (An atomic: the same bytes
/// as a `u32`, in memory that can be written.)
#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKVersion: AtomicU32 = AtomicU32::new(DEFAULT_SDK_VERSION);

/// Pure selection helper shared by [`choose`] and unit tests.
/// Returns `(version, reason, keep_default)` where `keep_default == true`
/// avoids storing into [`D3D12SDKVersion`] on the bundled 621 fast path.
fn select_sdk_version(
    off: bool,
    core_version: Option<Option<u32>>,
    os_version: impl FnOnce() -> u32,
) -> (u32, &'static str, bool) {
    match (off, core_version) {
        (true, _) => (os_version(), "LARP_AGILITY=0", false),
        (false, None) => (os_version(), "no D3D12\\D3D12Core.dll beside larp.exe", false),
        (false, Some(None)) => (os_version(), "D3D12\\D3D12Core.dll is no Agility SDK runtime", false),
        (false, Some(Some(DEFAULT_SDK_VERSION))) => {
            (DEFAULT_SDK_VERSION, "bundled D3D12\\D3D12Core.dll", true)
        }
        (false, Some(Some(v))) => (v, "the version of D3D12\\D3D12Core.dll", false),
    }
}

/// Windows reads [`D3D12SDKVersion`] when `d3d12.dll` is loaded; `build.rs`
/// has that load wait for its first use, so this, first thing in `main`,
/// sets the version Windows reads:
///
/// - `LARP_AGILITY=0`: Windows' own runtime (System32's `D3D12Core.dll`,
///   by the version it exports), so a device removal that goes with the
///   Agility SDK's runtime can be told from one that does not. Buffer views
///   are then made by element (that runtime has no `ID3D12Device15`).
/// - no `D3D12\D3D12Core.dll` beside the program: Windows' own, in place
///   of a loader that makes no device.
/// - a `D3D12Core.dll` there of another version than 621 (e.g. existing
///   1.620.2 / 620, 1.618, or 1.614 installs): that version (asking for 621
///   of an older file makes Windows refuse Direct3D 12 altogether, 0x887E0003).
pub fn choose() {
    let off = std::env::var("LARP_AGILITY").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "system"));
    let core = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("D3D12").join("D3D12Core.dll")));
    let bytes = core.as_ref().and_then(|c| std::fs::read(c).ok());
    let (version, why, keep_default) =
        select_sdk_version(off, bytes.as_deref().map(agility_version), os_runtime);
    let _ = CHOSEN.set(describe_choice(version, why));
    if keep_default {
        return;
    }
    D3D12SDKVersion.store(version, Ordering::Relaxed);
    eprintln!("D3D12 runtime: asking Windows for SDK version {version} ({why})");
}

/// The Agility SDK version of a `D3D12Core.dll` (its file version is
/// `1.<sdk>.<patch>.0`, e.g. 1.620.2.0): from its `VS_FIXEDFILEINFO`.
fn agility_version(dll: &[u8]) -> Option<u32> {
    let signature = 0xFEEF_04BD_u32.to_le_bytes();
    let at = dll.windows(4).position(|w| w == signature)?;
    let most = u32::from_le_bytes(dll.get(at + 8..at + 12)?.try_into().ok()?);
    let (major, minor) = (most >> 16, most & 0xffff);
    (major == 1 && minor >= 600).then_some(minor)
}

/// The version Windows' own runtime exports (System32's `D3D12Core.dll`);
/// asking for it, or less, keeps that runtime. 4 (the first Agility SDK's)
/// where the file is missing or unreadable.
fn os_runtime() -> u32 {
    let system = std::env::var_os("SystemRoot").map(std::path::PathBuf::from).unwrap_or_else(|| r"C:\Windows".into());
    std::fs::read(system.join("System32").join("D3D12Core.dll"))
        .ok()
        .and_then(|dll| exported_sdk_version(&dll))
        // Wine's own exports the name as code, not as the version.
        .filter(|v| (4..10_000).contains(v))
        .unwrap_or(4)
}

/// The `D3D12SDKVersion` a `D3D12Core.dll` exports (a PE32+ data export).
fn exported_sdk_version(dll: &[u8]) -> Option<u32> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(dll.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(dll.get(at..at + 4)?.try_into().ok()?));
    let pe = u32_at(0x3c)? as usize;
    (dll.get(pe..pe.checked_add(4)?)? == b"PE\0\0").then_some(())?;
    let sections = usize::from(u16_at(pe.checked_add(6)?)?);
    let optional = pe.checked_add(24)?;
    let table = optional.checked_add(usize::from(u16_at(pe.checked_add(20)?)?))?;
    // PE32+ only: the export directory is the first data directory, at 112.
    (u16_at(optional)? == 0x20b).then_some(())?;
    let offset = |rva: u32| -> Option<usize> {
        (0..sections).find_map(|i| {
            let s = table.checked_add(i.checked_mul(40)?)?;
            let (size, va, raw_size, raw) = (
                u32_at(s.checked_add(8)?)?,
                u32_at(s.checked_add(12)?)?,
                u32_at(s.checked_add(16)?)?,
                u32_at(s.checked_add(20)?)?,
            );
            let span_end = va.checked_add(size.max(raw_size))?;
            (va <= rva && rva < span_end).then(|| rva.checked_sub(va)?.checked_add(raw).map(|o| o as usize))?
        })
    };
    let exports = offset(u32_at(optional.checked_add(112)?)?)?;
    // NumberOfNames, AddressOfFunctions, AddressOfNames, AddressOfNameOrdinals.
    let count = u32_at(exports.checked_add(24)?)? as usize;
    let functions_at = offset(u32_at(exports.checked_add(28)?)?)?;
    let names_at = offset(u32_at(exports.checked_add(32)?)?)?;
    let ordinals_at = offset(u32_at(exports.checked_add(36)?)?)?;
    (0..count).find_map(|i| {
        let name = offset(u32_at(names_at.checked_add(4usize.checked_mul(i)?)?)?)?;
        if dll.get(name..name.checked_add(16)?)? != b"D3D12SDKVersion\0" {
            return None;
        }
        let ordinal = usize::from(u16_at(ordinals_at.checked_add(2usize.checked_mul(i)?)?)?);
        u32_at(offset(u32_at(functions_at.checked_add(4usize.checked_mul(ordinal)?)?)?)?)
    })
}

/// A pointer to a constant string, as the export is declared in C
/// (`const char*`).
#[repr(transparent)]
pub struct Path(*const u8);
// SAFETY: it points to a constant.
unsafe impl Sync for Path {}

#[unsafe(no_mangle)]
#[used]
pub static D3D12SDKPath: Path = Path(c".\\D3D12\\".as_ptr().cast());

#[cfg(test)]
mod tests {
    use super::*;

    /// A file version `1.<sdk>.2.0` as `VS_FIXEDFILEINFO` holds it.
    fn fixed(major: u32, minor: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; 32];
        bytes.extend_from_slice(&0xFEEF_04BD_u32.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0000_u32.to_le_bytes());
        bytes.extend_from_slice(&((major << 16) | minor).to_le_bytes());
        bytes.extend_from_slice(&0x0002_0000_u32.to_le_bytes());
        bytes
    }

    #[test]
    fn agility_runtimes_are_read_by_their_file_version() {
        assert_eq!(agility_version(&fixed(1, 621)), Some(621));
        assert_eq!(agility_version(&fixed(1, 620)), Some(620));
        assert_eq!(agility_version(&fixed(1, 614)), Some(614));
    }

    #[test]
    fn default_sdk_version_is_621_with_620_auto_detect_fallback() {
        assert_eq!(DEFAULT_SDK_VERSION, 621);
        assert_eq!(D3D12SDKVersion.load(Ordering::Relaxed), 621);
        assert_eq!(
            select_sdk_version(false, Some(Some(621)), || panic!("should not probe OS")),
            (621, "bundled D3D12\\D3D12Core.dll", true)
        );
        assert_eq!(
            select_sdk_version(false, Some(Some(620)), || panic!("should not probe OS")),
            (620, "the version of D3D12\\D3D12Core.dll", false)
        );
        assert_eq!(
            select_sdk_version(false, Some(Some(614)), || panic!("should not probe OS")),
            (614, "the version of D3D12\\D3D12Core.dll", false)
        );
    }

    #[test]
    fn select_sdk_version_honors_larp_agility_zero_and_missing_core() {
        assert_eq!(
            select_sdk_version(true, Some(Some(621)), || 4),
            (4, "LARP_AGILITY=0", false)
        );
        assert_eq!(
            select_sdk_version(true, Some(Some(620)), || 4),
            (4, "LARP_AGILITY=0", false)
        );
        assert_eq!(
            select_sdk_version(false, None, || 4),
            (4, "no D3D12\\D3D12Core.dll beside larp.exe", false)
        );
        assert_eq!(
            select_sdk_version(false, Some(None), || 4),
            (4, "D3D12\\D3D12Core.dll is no Agility SDK runtime", false)
        );
    }

    #[test]
    fn a_system_file_version_is_no_agility_runtime() {
        assert_eq!(agility_version(&fixed(10, 0)), None);
        assert_eq!(agility_version(b"no version here"), None);
    }

    #[test]
    fn a_file_that_is_no_pe_exports_no_version() {
        assert_eq!(exported_sdk_version(&[0u8; 256]), None);
        assert_eq!(exported_sdk_version(b"MZ"), None);
    }

    #[test]
    fn describe_choice_formats_version_and_reason() {
        assert_eq!(
            describe_choice(620, "bundled D3D12\\D3D12Core.dll"),
            "SDK version 620 (bundled D3D12\\D3D12Core.dll)"
        );
    }

    #[test]
    fn upload_heap_experimental_opt_in_targets_only_pre_24h2_native_agility() {
        assert!(should_ask_for_upload_heaps(false, false, Some(19045)));
        assert!(should_ask_for_upload_heaps(false, false, Some(22631)));
        assert!(should_ask_for_upload_heaps(false, false, Some(26099)));
        assert!(!should_ask_for_upload_heaps(false, false, Some(26100)));
        assert!(!should_ask_for_upload_heaps(false, false, Some(26200)));
        assert!(!should_ask_for_upload_heaps(true, false, Some(19045)));
        assert!(!should_ask_for_upload_heaps(false, true, Some(19045)));
        assert!(!should_ask_for_upload_heaps(false, false, None));
    }
}
