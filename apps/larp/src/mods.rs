//! Native mod DLL/ASI loader and MFG Unlocker loader for `larp`.
//!
//! - `LARP_MFG_UNLOCKER=1` or `LARP_MFG_UNLOCKER_DLL=<path>`: loads MFG Unlocker (`winmm.dll`)
//!   before the D3D12 device or Streamline initializes, unlocking DLSS Frame Generation / MFG
//!   on RTX 30-series GPUs.
//! - Built-in `mods\` loader (`20-tequila 50adb84..b5fd652` hardened):
//!   - Searches `LARP_MODS_DIR` (when set), `<larp-root>\mods`, `<exe-dir>\mods`, and
//!     `%LOCALAPPDATA%\larp\mods` (deduplicated by filename).
//!   - Honours `load-order.txt` (one filename per line, `#` comments, UTF-8 BOM safe),
//!     reports mods in `disabled\` without loading them, and disables all mods if
//!     `all-off.txt` exists in any mod folder (`LARP_NO_MODS=1` also disables).
//!   - Symlink / Windows reserved device name hardening (`CON`/`NUL`/`COM1`/`LPT1` etc.).
//!   - Leaves `.asi` files beside a plugin host (`ViceHook.dll`) to that host unless the
//!     host fails to load, in which case falls back to loading them directly.
//! - A `winmm.dll` proxy beside `larp.exe`: `winmm.dll` is delay-loaded (`build.rs`), so it is
//!   loaded here, first, by its full path.
//! - `LARP_HOST_NAME=<file name>` (`host_name`): main module goes by that name while mods load.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

const DISABLED_DIR: &str = "disabled";
const ORDER_FILE: &str = "load-order.txt";
const OFF_MARKER: &str = "all-off.txt";
/// Plugin hosts that load the `.asi` files beside them themselves.
const ASI_HOSTS: &[&str] = &["vicehook.dll"];
const NVIDIA_VENDOR_ID: u32 = 0x10DE;

static MFG_LOADED: AtomicBool = AtomicBool::new(false);
static DLSS_UNLOCKED_LOADED: AtomicBool = AtomicBool::new(false);
static NTREADFILE_HOOKED: AtomicBool = AtomicBool::new(false);
static WINMM_PROXY: OnceLock<PathBuf> = OnceLock::new();

/// Returns `true` when an `.asi`/`.dll` mod hooked `NtReadFile` (`FN2-IO.4`).
#[allow(dead_code)]
pub fn ntreadfile_hooked() -> bool {
    NTREADFILE_HOOKED.load(Ordering::Acquire)
}

/// Detects common x86-64 inline JMP/CALL/push-ret/int3 detour prologues on
/// `ntdll!NtReadFile` (or `kernelbase!ReadFile`) without false-positiving on
/// legitimate unhooked syscall stubs across Windows builds.
fn looks_like_inline_hook(prologue: &[u8]) -> bool {
    match prologue {
        [0xE9, ..] | [0xEB, ..] | [0xCC, ..] => true,
        [0xFF, 0x25, ..] | [0xFF, 0x15, ..] => true,
        [0x48, 0xB8, _, _, _, _, _, _, _, _, 0xFF, 0xE0, ..] => true,
        [0x49, 0xBB, _, _, _, _, _, _, _, _, 0x41, 0xFF, 0xE3, ..] => true,
        [0x49, 0xBA, _, _, _, _, _, _, _, _, 0x41, 0xFF, 0xE2, ..] => true,
        [0x68, _, _, _, _, 0xC3, ..] => true,
        _ => false,
    }
}

/// Pure evaluation of IAT redirections and inline detours for `NtReadFile`.
fn evaluate_ntreadfile_hook(
    kernelbase_iat: Option<usize>,
    exe_iat: Option<usize>,
    ntdll_ntreadfile: Option<usize>,
    ntdll_prologue: &[u8],
    kernelbase_readfile_prologue: &[u8],
) -> Option<&'static str> {
    if let Some(expected) = ntdll_ntreadfile {
        if kernelbase_iat.is_some_and(|slot| slot != expected) {
            return Some("kernelbase_iat");
        }
        if exe_iat.is_some_and(|slot| slot != expected) {
            return Some("exe_iat");
        }
    }
    if looks_like_inline_hook(ntdll_prologue) {
        return Some("ntdll_inline");
    }
    if looks_like_inline_hook(kernelbase_readfile_prologue) {
        return Some("kernelbase_readfile_inline");
    }
    None
}

/// Bounds-checked PE32+ import-address-table slot lookup within a mapped image slice.
/// Returns the RVA of the IAT slot for `(dll_name, func_name)` if present.
fn pe_iat_slot_rva(image: &[u8], dll_name: &[u8], func_name: &[u8]) -> Option<usize> {
    let read_u16 = |off: usize| -> Option<u16> {
        let s = image.get(off..off.checked_add(2)?)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let s = image.get(off..off.checked_add(4)?)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let read_u64 = |off: usize| -> Option<u64> {
        let s = image.get(off..off.checked_add(8)?)?;
        Some(u64::from_le_bytes(s.try_into().ok()?))
    };
    let read_cstr = |off: usize| -> Option<&[u8]> {
        let tail = image.get(off..image.len().min(off.saturating_add(128)))?;
        let end = tail.iter().position(|&b| b == 0)?;
        Some(&tail[..end])
    };
    if image.get(0..2) != Some(b"MZ") {
        return None;
    }
    let pe_off = read_u32(0x3C)? as usize;
    if image.get(pe_off..pe_off.checked_add(4)?) != Some(b"PE\0\0") {
        return None;
    }
    let opt_size = read_u16(pe_off.checked_add(20)?)? as usize;
    let opt_off = pe_off.checked_add(24)?;
    if opt_size < 0x80 || read_u16(opt_off)? != 0x20B {
        return None;
    }
    let import_rva = read_u32(opt_off + 0x78)? as usize;
    let import_size = read_u32(opt_off + 0x7C)? as usize;
    if import_rva == 0 || import_size < 20 {
        return None;
    }
    let mut entry = import_rva;
    let end = import_rva.checked_add(import_size)?.min(image.len());
    while entry.checked_add(20)? <= end {
        let int_rva = read_u32(entry)? as usize;
        let name_rva = read_u32(entry + 12)? as usize;
        let iat_rva = read_u32(entry + 16)? as usize;
        if int_rva == 0 && name_rva == 0 && iat_rva == 0 {
            break;
        }
        if int_rva != 0
            && name_rva != 0
            && iat_rva != 0
            && read_cstr(name_rva).is_some_and(|n| n.eq_ignore_ascii_case(dll_name))
        {
            for i in 0..4096usize {
                let thunk = read_u64(int_rva.checked_add(i.checked_mul(8)?)?)?;
                if thunk == 0 {
                    break;
                }
                if thunk >> 63 == 0 {
                    let hint_name = usize::try_from(thunk).ok()?;
                    if read_cstr(hint_name.checked_add(2)?) == Some(func_name) {
                        return iat_rva.checked_add(i.checked_mul(8)?);
                    }
                }
            }
        }
        entry += 20;
    }
    None
}

#[cfg(windows)]
unsafe fn pe_iat_entry_value(base: usize, dll_name: &[u8], func_name: &[u8]) -> Option<usize> {
    if base == 0 {
        return None;
    }
    // SAFETY: `base` is a loaded PE32+ module handle whose `SizeOfImage` bounds its mapping.
    unsafe {
        let dos = std::slice::from_raw_parts(base as *const u8, 0x40);
        if &dos[0..2] != b"MZ" {
            return None;
        }
        let pe_off = u32::from_le_bytes(dos[0x3C..0x40].try_into().ok()?) as usize;
        if pe_off > 0x10_0000 {
            return None;
        }
        let hdr = std::slice::from_raw_parts((base + pe_off) as *const u8, 0x90);
        if &hdr[0..4] != b"PE\0\0" || u16::from_le_bytes(hdr[24..26].try_into().ok()?) != 0x20B {
            return None;
        }
        let size_of_image = u32::from_le_bytes(hdr[24 + 0x38..24 + 0x3C].try_into().ok()?) as usize;
        if size_of_image < pe_off + 0x90 {
            return None;
        }
        let image = std::slice::from_raw_parts(base as *const u8, size_of_image);
        let slot_rva = pe_iat_slot_rva(image, dll_name, func_name)?;
        if slot_rva.checked_add(std::mem::size_of::<usize>())? > size_of_image {
            return None;
        }
        Some(((base + slot_rva) as *const usize).read_unaligned())
    }
}

/// Inspects `kernelbase.dll` IAT, host EXE IAT, `ntdll!NtReadFile`, and `kernelbase!ReadFile`
/// once after mod loading finishes (including clean zero-mod startups) so `IoRing` falls back
/// automatically when an `.asi`/`.dll` mod intercepts file reads (`FN2-IO.4`, `09-darner`).
fn detect_ntreadfile_hook() {
    #[cfg(windows)]
    let reason = {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        use windows_sys::core::w;

        // SAFETY: inspecting permanent OS modules (`ntdll.dll`, `kernelbase.dll`, host EXE).
        unsafe {
            let ntdll = GetModuleHandleW(w!("ntdll.dll"));
            let kernelbase = GetModuleHandleW(w!("kernelbase.dll"));
            let exe = GetModuleHandleW(std::ptr::null());
            let ntdll_ntreadfile = if !ntdll.is_null() {
                GetProcAddress(ntdll, c"NtReadFile".as_ptr().cast()).map(|f| f as usize)
            } else {
                None
            };
            let kernelbase_readfile = if !kernelbase.is_null() {
                GetProcAddress(kernelbase, c"ReadFile".as_ptr().cast()).map(|f| f as usize)
            } else {
                None
            };
            let mut ntdll_bytes = [0u8; 16];
            let ntdll_prologue = match ntdll_ntreadfile {
                Some(addr) if addr != 0 => {
                    std::ptr::copy_nonoverlapping(addr as *const u8, ntdll_bytes.as_mut_ptr(), 16);
                    &ntdll_bytes[..]
                }
                _ => &[],
            };
            let mut rf_bytes = [0u8; 16];
            let rf_prologue = match kernelbase_readfile {
                Some(addr) if addr != 0 => {
                    std::ptr::copy_nonoverlapping(addr as *const u8, rf_bytes.as_mut_ptr(), 16);
                    &rf_bytes[..]
                }
                _ => &[],
            };
            let kernelbase_iat = pe_iat_entry_value(kernelbase as usize, b"ntdll.dll", b"NtReadFile");
            let exe_iat = pe_iat_entry_value(exe as usize, b"ntdll.dll", b"NtReadFile");
            evaluate_ntreadfile_hook(kernelbase_iat, exe_iat, ntdll_ntreadfile, ntdll_prologue, rf_prologue)
        }
    };
    #[cfg(not(windows))]
    let reason: Option<&'static str> = None;

    let hooked = reason.is_some();
    NTREADFILE_HOOKED.store(hooked, Ordering::Release);
    larp_hle::modules::dstorage::set_ntreadfile_hooked(hooked);
    if let Some(reason) = reason {
        tracing::info!(
            ntreadfile_hooked = true,
            reason,
            "dstorage_io: ntreadfile_hooked=true — falling back off IoRing to synchronous Win32 ReadFile handles for mod compatibility"
        );
    } else {
        tracing::info!(ntreadfile_hooked = false, "dstorage_io: ntreadfile_hooked=false");
    }
}

#[allow(dead_code)]
pub fn mfg_loaded() -> bool {
    MFG_LOADED.load(Ordering::Acquire)
}

#[allow(dead_code)]
pub fn dlss_unlocked_loaded() -> bool {
    DLSS_UNLOCKED_LOADED.load(Ordering::Acquire)
}

/// Identifies a `DLSS Unlocked` mod by filename stem (`51-larp-battlemage 5953452`).
fn is_dlss_unlocked_path(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let norm: String = stem
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    norm.contains("dlssunlocked")
}

/// Returns whether a DXGI adapter is NVIDIA Blackwell (RTX 50), excluding
/// Ada/workstation `RTX 5000` / `RTX 5000 Ada` / `Quadro RTX 5000`
/// (`51-larp-battlemage 5953452`, `12-funk-larp 4b04d63`).
fn is_blackwell_adapter(vendor_id: u32, device_id: u32, description: &str) -> bool {
    if vendor_id != NVIDIA_VENDOR_ID {
        return false;
    }
    match device_id {
        0x2B80..=0x2DFF | 0x2F00..=0x2F7F => return true,
        0x1E00..=0x25FF | 0x2680..=0x28FF => return false,
        _ => {}
    }
    let upper = description.to_ascii_uppercase();
    if upper.contains("BLACKWELL") {
        return true;
    }
    let has_ada = upper.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "ADA");
    upper.contains("RTX 50") && !upper.contains("QUADRO") && !upper.contains("RTX 5000") && !has_ada
}

#[cfg(windows)]
fn is_primary_gpu_blackwell() -> bool {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};

    // SAFETY: `CreateDXGIFactory1` is a standard COM factory entrypoint with no preconditions.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return false;
    };
    let wanted = std::env::var("LARP_ADAPTER")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let wanted_index = wanted.as_deref().and_then(|s| s.parse::<u32>().ok());
    let wanted_sub = wanted
        .as_deref()
        .filter(|s| s.parse::<u32>().is_err())
        .map(str::to_ascii_lowercase);
    let mut best: Option<(u64, bool)> = None;
    for index in 0..32u32 {
        // SAFETY: `factory` is a valid `IDXGIFactory1`.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: `adapter` is a valid `IDXGIAdapter1`.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..end]);
        let blackwell = is_blackwell_adapter(desc.VendorId, desc.DeviceId, &name);
        if wanted_index == Some(index) {
            return blackwell;
        }
        if wanted_sub.as_deref().is_some_and(|sub| name.to_ascii_lowercase().contains(sub)) {
            return blackwell;
        }
        let vram = desc.DedicatedVideoMemory as u64;
        if best.is_none_or(|(best_vram, _)| vram > best_vram) {
            best = Some((vram, blackwell));
        }
    }
    best.is_some_and(|(_, blackwell)| blackwell)
}

#[cfg(not(windows))]
fn is_primary_gpu_blackwell() -> bool {
    false
}

#[derive(Debug, PartialEq, Eq)]
enum ModEvent {
    Loaded(PathBuf),
    Failed(PathBuf, u32),
    LeftToHost { asi: PathBuf, host: PathBuf },
    Disabled(PathBuf),
    SkippedUnsafe(PathBuf, &'static str),
    SkippedWrongLoader(PathBuf, &'static str),
    Off(PathBuf),
    Summary { loaded: usize, failed: usize, disabled: usize },
}

/// Windows found no file for the DLL or for one it needs.
#[cfg(windows)]
const ERROR_MOD_NOT_FOUND: u32 = 126;

#[cfg(windows)]
fn load_with(path: &Path, mut load: impl FnMut(&Path, u32) -> Result<(), u32>) -> Result<(), u32> {
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };

    // Windows honors `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR` only for absolute paths.
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    match load(&abs, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) {
        Err(ERROR_MOD_NOT_FOUND) => load(&abs, 0),
        done => done,
    }
}

#[cfg(windows)]
fn load_flagged(path: &Path, flags: u32) -> Result<*mut std::ffi::c_void, u32> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryExW;

    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: NUL-terminated UTF-16 path.
    let handle = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
    if handle.is_null() {
        // SAFETY: calling thread's last Win32 error.
        Err(unsafe { GetLastError() })
    } else {
        Ok(handle)
    }
}

#[cfg(windows)]
fn load_library(path: &Path) -> Result<(), u32> {
    // W15A-6 #4 (`37-legend 9d4645d6`): resolve sibling DLLs via `DLL_LOAD_DIR`
    // first (required under `SetDefaultDllDirectories(SYSTEM32)`), falling back
    // to plain `LoadLibraryExW(..., 0)` only for `ERROR_MOD_NOT_FOUND`.
    load_with(path, |p, flags| load_flagged(p, flags).map(drop))
}

#[cfg(not(windows))]
fn load_library(_path: &Path) -> Result<(), u32> {
    Err(0)
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn is_mod_ext(path: &Path) -> bool {
    has_ext(path, "dll") || has_ext(path, "asi")
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Rejects Windows reserved device names (`CON`, `NUL`, `PRN`, `AUX`, `COM0..9`, `LPT0..9`,
/// superscripts `¹²³`, or trailing dot/space) and path separators.
fn windows_reserved(name: &str) -> bool {
    if name.is_empty() || name.ends_with(['.', ' ']) || name.contains(['/', '\\', ':']) {
        return true;
    }
    let stem = name
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end_matches(' ')
        .to_ascii_uppercase();
    let numbered = |prefix: &str| {
        stem.strip_prefix(prefix).is_some_and(|digit| {
            let mut chars = digit.chars();
            matches!(
                (chars.next(), chars.next()),
                (Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'), None)
            )
        })
    };
    matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || numbered("COM")
        || numbered("LPT")
}

fn check_safe_mod_path(path: &Path) -> Result<(), &'static str> {
    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return Err("invalid filename");
    };
    if windows_reserved(name) {
        return Err("Windows reserved device name");
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err("symlink or reparse point");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WrongLoaderKind {
    Viper,
    Zrox,
}

impl WrongLoaderKind {
    fn message(self) -> &'static str {
        match self {
            Self::Viper => "VIper mod DLL — place in viper\\mods\\, not native mods\\",
            Self::Zrox => "Legacy Z-ROX mod DLL (ZROX_LINK) — switch to VIper Framework + VIper Trainer (F4)",
        }
    }
}

/// Fast zero-dependency PE header + export-table inspector (`G1.1`).
///
/// Rejects `#![no_std]` VIper (`VIPER_LINK`) and Z-ROX (`ZROX_LINK`) linked mod DLLs
/// (`AddressOfEntryPoint == 0`) if accidentally dropped into native `mods\`.
/// Normal native DLLs (including `viper_asi.dll`, which has a real `DllMain`) exit
/// immediately after inspecting the PE optional header (`AddressOfEntryPoint != 0`).
fn classify_wrong_loader_pe_bytes(bytes: &[u8]) -> Option<WrongLoaderKind> {
    let read_u16 = |off: usize| -> Option<u16> {
        let s = bytes.get(off..off.checked_add(2)?)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let s = bytes.get(off..off.checked_add(4)?)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };

    if bytes.get(0..2) != Some(b"MZ") {
        return None;
    }
    let pe_off = read_u32(0x3c)? as usize;
    if bytes.get(pe_off..pe_off.checked_add(4)?) != Some(b"PE\0\0") {
        return None;
    }
    let num_sections = read_u16(pe_off.checked_add(6)?)? as usize;
    let opt_size = read_u16(pe_off.checked_add(20)?)? as usize;
    let opt_off = pe_off.checked_add(24)?;
    if opt_size < 0x68 || opt_off.checked_add(opt_size)? > bytes.len() {
        return None;
    }

    let magic = read_u16(opt_off)?;
    // AddressOfEntryPoint is at optional header offset 0x10 for both PE32 and PE32+.
    let entry_point = read_u32(opt_off.checked_add(0x10)?)?;
    if entry_point != 0 {
        return None;
    }

    // DataDirectory[0] (Export Table): offset 0x70 in PE32+ (0x20B), 0x60 in PE32 (0x10B).
    let (num_rvas_off, dir_off) = match magic {
        0x20B => (0x6cusize, 0x70usize),
        0x10B => (0x5cusize, 0x60usize),
        _ => return None,
    };
    if opt_size < dir_off + 8 {
        return None;
    }
    let num_rvas = read_u32(opt_off + num_rvas_off)?;
    if num_rvas == 0 {
        return None;
    }
    let export_rva = read_u32(opt_off + dir_off)?;
    let export_size = read_u32(opt_off + dir_off + 4)?;
    if export_rva == 0 || export_size < 40 {
        return None;
    }

    let sec_off = opt_off.checked_add(opt_size)?;
    let rva_to_off = |rva: u32| -> Option<usize> {
        let rva_u64 = u64::from(rva);
        for i in 0..num_sections.min(128) {
            let s = sec_off.checked_add(i.checked_mul(40)?)?;
            let virt_size = u64::from(read_u32(s + 8)?);
            let virt_addr = u64::from(read_u32(s + 12)?);
            let raw_size = u64::from(read_u32(s + 16)?);
            let raw_ptr = u64::from(read_u32(s + 20)?);
            let span = virt_size.max(raw_size);
            if rva_u64 >= virt_addr && rva_u64 < virt_addr.saturating_add(span) {
                let delta = rva_u64 - virt_addr;
                if delta < raw_size {
                    return usize::try_from(raw_ptr.checked_add(delta)?).ok();
                }
            }
        }
        None
    };

    let exp_off = rva_to_off(export_rva)?;
    let num_names = read_u32(exp_off.checked_add(24)?)?.min(4096) as usize;
    let names_rva = read_u32(exp_off.checked_add(32)?)?;
    if num_names == 0 || names_rva == 0 {
        return None;
    }
    let names_off = rva_to_off(names_rva)?;
    let mut found_zrox = false;
    for i in 0..num_names {
        let name_rva = read_u32(names_off.checked_add(i.checked_mul(4)?)?)?;
        let Some(name_off) = rva_to_off(name_rva) else {
            continue;
        };
        let tail = bytes.get(name_off..bytes.len().min(name_off.saturating_add(64)))?;
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        match &tail[..end] {
            b"VIPER_LINK" => return Some(WrongLoaderKind::Viper),
            b"ZROX_LINK" => found_zrox = true,
            _ => {}
        }
    }
    found_zrox.then_some(WrongLoaderKind::Zrox)
}

fn check_wrong_loader_pe(path: &Path) -> Option<WrongLoaderKind> {
    use std::io::Read;
    let mut f = fs::File::open(path).ok()?;
    let mut hdr = [0u8; 4096];
    let n = f.read(&mut hdr).ok()?;
    let head = &hdr[..n];
    // Fast path: non-PE or normal native DLL with non-zero AddressOfEntryPoint.
    if head.get(0..2) != Some(b"MZ") {
        return None;
    }
    let pe_off = u32::from_le_bytes(head.get(0x3c..0x40)?.try_into().ok()?) as usize;
    if pe_off + 24 + 0x14 <= head.len() {
        if head.get(pe_off..pe_off + 4) != Some(b"PE\0\0") {
            return None;
        }
        let ep = u32::from_le_bytes(head.get(pe_off + 24 + 0x10..pe_off + 24 + 0x14)?.try_into().ok()?);
        if ep != 0 {
            return None;
        }
    }
    // Entry point is 0 (or headers extend beyond 4 KiB): read file (capped at 32 MiB) to inspect exports.
    let len = f.metadata().ok()?.len();
    if len == 0 || len > 32 * 1024 * 1024 {
        return None;
    }
    let mut full = Vec::with_capacity(len as usize);
    full.extend_from_slice(head);
    f.read_to_end(&mut full).ok()?;
    classify_wrong_loader_pe_bytes(&full)
}

fn env_truthy(key: &str) -> bool {
    std::env::var(key).ok().is_some_and(|v| {
        let s = v.trim();
        s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("yes")
    })
}

fn is_viper_asi_name(name_lower: &str) -> bool {
    name_lower == "viper_asi.dll"
}

fn parse_order(text: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    text.trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter(|line| seen.insert(line.to_ascii_lowercase()))
        .map(str::to_owned)
        .collect()
}

fn read_order(dir: &Path) -> Vec<String> {
    let path = dir.join(ORDER_FILE);
    if fs::symlink_metadata(&path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Vec::new();
    }
    fs::read(&path)
        .map(|bytes| parse_order(&String::from_utf8_lossy(&bytes)))
        .unwrap_or_default()
}

fn default_load_rank(path: &Path) -> u8 {
    let name = file_name(path).to_ascii_lowercase();
    if ASI_HOSTS.contains(&name.as_str()) {
        0
    } else if has_ext(path, "dll") {
        1
    } else if has_ext(path, "asi") {
        2
    } else {
        3
    }
}

fn apply_order(order: &[String], files: &mut [PathBuf]) {
    // Host-first default order (`116-ryuki 401ee99`, GPL-3.0-or-later):
    // plugin hosts (e.g. `ViceHook.dll`) load before other `.dll`s, which load
    // before `.asi` plugins (e.g. `Kerosene.asi`). Explicit `load-order.txt`
    // entries always take precedence verbatim.
    files.sort_by(|a, b| default_load_rank(a).cmp(&default_load_rank(b)).then_with(|| a.cmp(b)));
    if order.is_empty() {
        return;
    }
    files.sort_by_key(|path| {
        let name = file_name(path);
        order
            .iter()
            .position(|listed| listed.eq_ignore_ascii_case(&name))
            .unwrap_or(usize::MAX)
    });
}

fn is_appledouble(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.as_encoded_bytes().starts_with(b"._"))
}

fn mod_files(folder: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(folder) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| !is_appledouble(path) && path.is_file() && is_mod_ext(path))
        .collect()
}

fn is_all_off(dir: &Path) -> bool {
    dir.join(OFF_MARKER).exists()
}

fn error_meaning(code: u32) -> Option<&'static str> {
    match code {
        126 => Some("a DLL it depends on was not found"),
        127 => Some("a function it needs is missing from a DLL it depends on"),
        193 => Some("not a valid 64-bit Windows DLL"),
        _ => None,
    }
}

fn load_folders(
    folders: Vec<(Vec<String>, Vec<PathBuf>)>,
    mut load: impl FnMut(&Path) -> Result<(), u32>,
    mut event: impl FnMut(ModEvent),
) {
    let lower = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase());
    let mut seen: HashSet<String> = HashSet::new();
    let mut load_one = |path: PathBuf, event: &mut dyn FnMut(ModEvent)| -> bool {
        if let Err(reason) = check_safe_mod_path(&path) {
            event(ModEvent::SkippedUnsafe(path, reason));
            return false;
        }
        if let Some(kind) = check_wrong_loader_pe(&path) {
            event(ModEvent::SkippedWrongLoader(path, kind.message()));
            return false;
        }
        match load(&path) {
            Ok(()) => {
                event(ModEvent::Loaded(path));
                true
            }
            Err(code) => {
                event(ModEvent::Failed(path, code));
                false
            }
        }
    };
    for (order, mut files) in folders {
        apply_order(&order, &mut files);
        let host = files
            .iter()
            .find(|p| lower(p).is_some_and(|n| ASI_HOSTS.contains(&n.as_str()) && !seen.contains(&n)))
            .cloned();
        let mut waiting: Vec<PathBuf> = Vec::new();
        let mut host_loaded = false;
        for path in files {
            let Some(name) = lower(&path) else {
                continue;
            };
            if !seen.insert(name) {
                continue;
            }
            if host.is_some() && has_ext(&path, "asi") {
                waiting.push(path);
            } else if host.as_ref() == Some(&path) {
                host_loaded = load_one(path, &mut event);
            } else {
                load_one(path, &mut event);
            }
        }
        for asi in waiting {
            match &host {
                Some(host) if host_loaded => event(ModEvent::LeftToHost {
                    asi,
                    host: host.clone(),
                }),
                _ => {
                    load_one(asi, &mut event);
                }
            }
        }
    }
}

fn load_dlss_unlocked_from(
    dirs: &[PathBuf],
    flag: &AtomicBool,
    mut load: impl FnMut(&Path) -> Result<(), u32>,
    mut event: impl FnMut(ModEvent),
) -> (HashSet<String>, usize, usize) {
    if dirs.iter().any(|dir| is_all_off(dir)) {
        return (HashSet::new(), 0, 0);
    }
    let lower = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase());
    let mut attempted = HashSet::new();
    let mut seen_hosts = HashSet::new();
    let (mut loaded, mut failed) = (0usize, 0usize);
    for dir in dirs {
        let mut files = mod_files(dir);
        apply_order(&read_order(dir), &mut files);
        let has_host = files
            .iter()
            .any(|p| lower(p).is_some_and(|n| ASI_HOSTS.contains(&n.as_str()) && !seen_hosts.contains(&n)));
        for path in &files {
            if let Some(name) = lower(path)
                && ASI_HOSTS.contains(&name.as_str())
            {
                seen_hosts.insert(name);
            }
        }
        for path in files {
            if !is_dlss_unlocked_path(&path) || (has_host && has_ext(&path, "asi")) {
                continue;
            }
            let Some(name) = lower(&path) else {
                continue;
            };
            if !attempted.insert(name) {
                continue;
            }
            if let Err(reason) = check_safe_mod_path(&path) {
                event(ModEvent::SkippedUnsafe(path, reason));
                continue;
            }
            match load(&path) {
                Ok(()) => {
                    flag.store(true, Ordering::Release);
                    loaded += 1;
                    event(ModEvent::Loaded(path));
                }
                Err(code) => {
                    failed += 1;
                    event(ModEvent::Failed(path, code));
                }
            }
        }
    }
    (attempted, loaded, failed)
}

#[cfg(test)]
fn load_from(
    dirs: &[PathBuf],
    load: impl FnMut(&Path) -> Result<(), u32>,
    event: impl FnMut(ModEvent),
) {
    load_from_skipping(dirs, &HashSet::new(), (0, 0), load, event);
}

fn load_from_skipping(
    dirs: &[PathBuf],
    skip: &HashSet<String>,
    (pre_loaded, pre_failed): (usize, usize),
    load: impl FnMut(&Path) -> Result<(), u32>,
    mut event: impl FnMut(ModEvent),
) {
    if let Some(dir) = dirs.iter().find(|dir| is_all_off(dir)) {
        event(ModEvent::Off(dir.join(OFF_MARKER)));
        return;
    }
    let folders = dirs
        .iter()
        .map(|dir| {
            let mut files = mod_files(dir);
            if !skip.is_empty() {
                files.retain(|p| {
                    p.file_name()
                        .map(|n| n.to_string_lossy().to_ascii_lowercase())
                        .is_none_or(|n| !skip.contains(&n))
                });
            }
            (read_order(dir), files)
        })
        .collect();
    let (mut loaded, mut failed, mut left, mut disabled) = (pre_loaded, pre_failed, 0, 0);
    load_folders(folders, load, |e| {
        match e {
            ModEvent::Loaded(_) => loaded += 1,
            ModEvent::Failed(..) => failed += 1,
            ModEvent::LeftToHost { .. } => left += 1,
            _ => {}
        }
        event(e);
    });
    for dir in dirs {
        let mut files = mod_files(&dir.join(DISABLED_DIR));
        files.sort();
        for path in files {
            disabled += 1;
            event(ModEvent::Disabled(path));
        }
    }
    if loaded + failed + left + disabled > 0 {
        event(ModEvent::Summary {
            loaded,
            failed,
            disabled,
        });
    }
}

fn mod_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |dir: PathBuf| {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    };
    if let Some(dir) = std::env::var_os("LARP_MODS_DIR").filter(|v| !v.is_empty()) {
        push_unique(PathBuf::from(dir));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        if let Some(root) = bin_dir.parent() {
            push_unique(root.join("mods"));
        }
        push_unique(bin_dir.join("mods"));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        push_unique(local.join("larp").join("mods"));
    }
    dirs
}

fn find_mfg_dll() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("LARP_MFG_UNLOCKER_DLL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
    {
        return Some(explicit);
    }
    let enabled = std::env::var("LARP_MFG_UNLOCKER").is_ok_and(|v| v.trim() == "1");
    if !enabled {
        return None;
    }
    let mut candidates = Vec::new();
    let names = ["MFGUnlocker.dll", "winmm.dll"];
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin_dir) = exe.parent()
    {
        for name in names {
            candidates.push(bin_dir.join("mfg").join(name));
            if let Some(root) = bin_dir.parent() {
                candidates.push(root.join("mfg").join(name));
            }
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
        for name in names {
            candidates.push(local.join("larp").join("mfg").join(name));
            candidates.push(local.join("darner").join("mfg").join(name));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MfgRefusal {
    DlssUnlocked,
    Blackwell,
}

fn external_mfg_refusal(dlss_unlocked: bool, blackwell: bool) -> Option<MfgRefusal> {
    if dlss_unlocked {
        Some(MfgRefusal::DlssUnlocked)
    } else if blackwell {
        Some(MfgRefusal::Blackwell)
    } else {
        None
    }
}

/// Loads MFG Unlocker before D3D12 / Streamline initialization when requested.
pub fn load_mfg() {
    let dll = find_mfg_dll();
    let proxy = WINMM_PROXY.get();
    if dll.is_none() && proxy.is_none() {
        if std::env::var("LARP_MFG_UNLOCKER").is_ok_and(|v| v.trim() == "1") {
            tracing::warn!(
                "LARP_MFG_UNLOCKER=1 set, but MFGUnlocker.dll / winmm.dll was not found in mfg\\, %LOCALAPPDATA%\\larp\\mfg\\, or %LOCALAPPDATA%\\darner\\mfg\\"
            );
        }
        return;
    }
    let blackwell = is_primary_gpu_blackwell();
    if blackwell
        && let Some(proxy_path) = proxy
    {
        tracing::warn!(
            path = %proxy_path.display(),
            "MFG Unlocker: a winmm.dll proxy is loaded beside larp.exe on an RTX 50 (Blackwell) GPU, \
             which already has native MFG; remove it if device removal occurs"
        );
    }
    let Some(dll) = dll else {
        return;
    };
    match external_mfg_refusal(dlss_unlocked_loaded(), blackwell) {
        Some(MfgRefusal::DlssUnlocked) => {
            tracing::warn!(
                path = %dll.display(),
                "MFG Unlocker (external) not loaded: DLSS Unlocked is already active (avoids 0xC0000005 crash in nvngx_dlss.dll)"
            );
            eprintln!(
                "MFG Unlocker (external) skipped: DLSS Unlocked is already active (loading both crashes nvngx_dlss.dll)."
            );
            return;
        }
        Some(MfgRefusal::Blackwell) => {
            tracing::warn!(
                path = %dll.display(),
                "MFG Unlocker (external) not loaded: Blackwell (RTX 50) already has native MFG; built-in unlocker remains available"
            );
            eprintln!("MFG Unlocker (external) skipped: RTX 50 GPUs already have native multi frame generation.");
            return;
        }
        None => {}
    }
    match load_library(&dll) {
        Ok(()) => {
            MFG_LOADED.store(true, Ordering::Release);
            tracing::info!(path = %dll.display(), "MFG Unlocker loaded (F7 opens its menu)");
            eprintln!("MFG Unlocker loaded ({}). F7 opens its menu.", dll.display());
        }
        Err(code) => {
            tracing::warn!(path = %dll.display(), error = code, "MFG Unlocker failed to load");
            eprintln!("MFG Unlocker did not load (Windows error {code}): running without it.");
        }
    }
}

fn report(event: ModEvent) {
    match event {
        ModEvent::Loaded(dll) => {
            if is_dlss_unlocked_path(&dll) {
                DLSS_UNLOCKED_LOADED.store(true, Ordering::Release);
            }
            if dll
                .file_name()
                .is_some_and(|n| is_viper_asi_name(&n.to_string_lossy().to_ascii_lowercase()))
            {
                larp_loader::set_viper_compat(true);
                if larp_loader::viper_compat_active() {
                    tracing::info!(
                        "mods: VIper (viper_asi.dll) loaded — surgical compatibility active (6 recomp detours + VIper TLS signature sites thunked; set VIPER_OFF=1 or LARP_VIPER_COMPAT=0 to disable)"
                    );
                }
            }
            let name = file_stem(&dll);
            tracing::info!(mod_name = %name, path = %dll.display(), "mod loaded");
            eprintln!("Mod {name} loaded ({}).", dll.display());
        }
        ModEvent::Failed(dll, code) => {
            let name = file_stem(&dll);
            let meaning = error_meaning(code).map(|m| format!(": {m}")).unwrap_or_default();
            tracing::warn!(mod_name = %name, path = %dll.display(), error = code, "mod failed to load");
            eprintln!("Mod {name} did not load (Windows error {code}{meaning}): running without it.");
        }
        ModEvent::LeftToHost { asi, host } => {
            let name = file_stem(&asi);
            let host_file = file_name(&host);
            tracing::info!(mod_name = %name, path = %asi.display(), host = %host.display(), "mod left to its plugin host");
            eprintln!("Mod {name}: left to {host_file}, which loads the .asi files beside it.");
        }
        ModEvent::Disabled(dll) => {
            let name = file_stem(&dll);
            tracing::info!(mod_name = %name, path = %dll.display(), "mod skipped (disabled)");
            eprintln!("Mod {name}: skipped (disabled).");
        }
        ModEvent::SkippedUnsafe(dll, reason) => {
            let name = file_stem(&dll);
            tracing::warn!(mod_name = %name, path = %dll.display(), reason, "mod skipped (unsafe path)");
            eprintln!("Mod {name}: skipped ({reason}).");
        }
        ModEvent::SkippedWrongLoader(dll, reason) => {
            let name = file_stem(&dll);
            tracing::warn!(mod_name = %name, path = %dll.display(), reason, "mod skipped (wrong loader)");
            eprintln!("Mod {name}: skipped ({reason}); running without it.");
        }
        ModEvent::Off(marker) => {
            tracing::info!(marker = %marker.display(), "mods: off");
            eprintln!("mods: off ({} exists)", marker.display());
        }
        ModEvent::Summary {
            loaded,
            failed,
            disabled,
        } => {
            tracing::info!(loaded, failed, disabled, "mods summary");
            eprintln!("mods: {loaded} loaded, {failed} failed, {disabled} disabled");
        }
    }
}

/// Loads `.dll` and `.asi` mods (honouring `load-order.txt`, `disabled\`, and `all-off.txt`),
/// unless `LARP_NO_MODS=1`.
#[allow(dead_code)]
pub fn load_mods() {
    if std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1") {
        tracing::info!("mods: off (LARP_NO_MODS=1)");
        return;
    }
    load_from_skipping(&mod_dirs(), &HashSet::new(), (0, 0), load_library, report);
}

/// Returns whether `VISE_STATUS_TOGGLE_VK` should be defaulted to `"0"` so
/// VISE's bundled `vise-menu.asi` starts its diagnostic status overlay hidden
/// without stealing a hotkey (`08-victory-xmem` `f89a5870`, GPL-3.0-or-later).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn should_default_vise_status_vk(existing: Option<&OsStr>) -> bool {
    existing.is_none()
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn is_vise_mod_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == "vicehook.dll"
        || (lower.starts_with("vise") && (lower.ends_with(".dll") || lower.ends_with(".asi")))
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn has_vise_payload(dirs: &[PathBuf], exe_dir: Option<&Path>) -> bool {
    if exe_dir.is_some_and(|d| {
        d.join("vise_core.dll").is_file() || d.join("vise").join("vise_core.dll").is_file()
    }) {
        return true;
    }
    if dirs.iter().any(|d| is_all_off(d)) {
        return false;
    }
    dirs.iter().any(|dir| {
        dir.join("vise").join("vise_core.dll").is_file()
            || mod_files(dir).iter().any(|p| is_vise_mod_name(&file_name(p)))
    })
}

/// Defaults `VISE_STATUS_TOGGLE_VK=0` (when unset by the user) if a VISE or
/// `ViceHook` payload is present, before loading any DLL so `set_var` runs
/// while startup is still single-threaded.
#[cfg(windows)]
fn ensure_vise_status_default() {
    if !should_default_vise_status_vk(std::env::var_os("VISE_STATUS_TOGGLE_VK").as_deref()) {
        return;
    }
    let mods_disabled = std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1");
    let dirs = if mods_disabled { Vec::new() } else { mod_dirs() };
    let exe = std::env::current_exe().ok();
    let exe_dir = exe.as_deref().and_then(Path::parent);
    if has_vise_payload(&dirs, exe_dir) {
        // SAFETY: called from `load_all` during single-threaded startup before
        // `load_winmm` / `load_mfg` / `load_mods` can spawn DLL threads.
        unsafe { std::env::set_var("VISE_STATUS_TOGGLE_VK", "0") };
        tracing::info!("mods: defaulted VISE_STATUS_TOGGLE_VK=0 (set explicitly to override)");
    }
}

/// Loads `winmm.dll` (a proxy beside `larp.exe`, else Windows' own), any
/// `DLSS Unlocked` mod (so `load_mfg` can refuse conflicting external
/// `MFGUnlocker`), MFG Unlocker, and the remaining `mods\`, in that order.
pub fn load_all(host: crate::host_name::Guard) {
    let mods_disabled = std::env::var("LARP_NO_MODS").is_ok_and(|v| v.trim() == "1");
    #[cfg(windows)]
    if !mods_disabled {
        ensure_vise_status_default();
    }
    load_winmm(host.shown_as(), mods_disabled);
    let dirs = if mods_disabled { Vec::new() } else { mod_dirs() };
    let (mut preloaded, pre_loaded, pre_failed) = if mods_disabled {
        (HashSet::new(), 0, 0)
    } else {
        load_dlss_unlocked_from(&dirs, &DLSS_UNLOCKED_LOADED, load_library, report)
    };
    if !mods_disabled {
        let bench_owns_hook = crate::viper_load::requested();
        let viper_off = env_truthy("VIPER_OFF");
        if bench_owns_hook || viper_off {
            let has_viper_asi = dirs
                .iter()
                .flat_map(|d| mod_files(d))
                .any(|p| p.file_name().is_some_and(|n| is_viper_asi_name(&n.to_string_lossy().to_ascii_lowercase())));
            if has_viper_asi {
                if bench_owns_hook {
                    tracing::info!(
                        "mods: skipping VIper (viper_asi.dll) because LARP_BENCH owns 0x01BA_E8B0"
                    );
                } else {
                    tracing::info!("mods: skipping VIper (viper_asi.dll) (VIPER_OFF=1)");
                }
            }
            preloaded.insert("viper_asi.dll".to_owned());
        }
    }
    load_mfg();
    if mods_disabled {
        tracing::info!("mods: off (LARP_NO_MODS=1)");
    } else {
        load_from_skipping(&dirs, &preloaded, (pre_loaded, pre_failed), load_library, report);
    }
    detect_ntreadfile_hook();
    drop(host);
}

#[cfg(windows)]
fn load_winmm(host_name: Option<&str>, skip_proxy: bool) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW, LoadLibraryW};
    use windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW;

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(Some(0)).collect()
    }
    let mut system_buf = [0u16; 260];
    // SAFETY: our own buffer and its length.
    let sys_n = unsafe { GetSystemDirectoryW(system_buf.as_mut_ptr(), system_buf.len() as u32) };
    let system_dir = String::from_utf16_lossy(&system_buf[..sys_n as usize]);
    let system_lower = system_dir.to_ascii_lowercase();

    let beside = if skip_proxy {
        None
    } else {
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|d| d.join("winmm.dll")))
            .filter(|p| p.is_file())
    };
    let name = wide("winmm.dll".as_ref());
    // SAFETY: NUL-terminated name.
    let mut module = unsafe { GetModuleHandleW(name.as_ptr()) };
    let already = !module.is_null();
    if module.is_null() {
        if let Some(proxy_path) = beside.as_ref().filter(|_| !skip_proxy) {
            let mut loaded = std::ptr::null_mut();
            let _ = load_with(proxy_path, |p, flags| {
                load_flagged(p, flags).map(|h| {
                    loaded = h;
                })
            });
            module = loaded;
        } else {
            let target = if !system_dir.is_empty() {
                wide(Path::new(&system_dir).join("winmm.dll").as_os_str())
            } else {
                name.clone()
            };
            // SAFETY: NUL-terminated path or System32 name.
            module = unsafe { LoadLibraryW(target.as_ptr()) };
        }
    }
    if module.is_null() {
        tracing::warn!("winmm.dll did not load");
        eprintln!("mods: winmm.dll did not load.");
        return;
    }
    let mut path = [0u16; 520];
    // SAFETY: our own buffer and its length.
    let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..n as usize]);
    let is_system = path.to_ascii_lowercase().starts_with(&system_lower);
    if !is_system {
        let _ = WINMM_PROXY.set(PathBuf::from(&path));
    }
    let kind = if is_system && skip_proxy {
        "Windows' own (proxy skipped: LARP_NO_MODS=1)"
    } else if is_system {
        "Windows' own"
    } else {
        "proxy beside larp"
    };
    let when = if already { "already loaded at startup" } else { "loaded now" };
    let host = host_name.map_or("real name".to_owned(), |n| format!("shown as {n}"));
    tracing::info!(path = %path, kind, when, host = %host, "winmm.dll");
    println!("mods           winmm.dll: {path} ({kind}, {when}); program {host} while it loaded");
    if is_system && beside.is_some() {
        tracing::warn!("a winmm.dll beside larp.exe exists, but Windows' own is the one loaded");
        println!("mods           winmm.dll beside larp.exe NOT in use: Windows' own was loaded first");
    }
}

#[cfg(not(windows))]
fn load_winmm(_host_name: Option<&str>, _skip_proxy: bool) {}

#[cfg(all(test, windows))]
mod load_library_tests {
    use super::{ERROR_MOD_NOT_FOUND, load_with};
    use std::path::Path;

    #[test]
    fn plain_search_fallback_runs_only_for_missing_file_with_absolute_path() {
        for (first, searches) in [
            (Ok(()), 1),
            (Err(ERROR_MOD_NOT_FOUND), 2),
            (Err(193), 1),
            (Err(1114), 1),
        ] {
            let mut flags = Vec::new();
            let done = load_with(Path::new("a.dll"), |path, f| {
                assert!(path.is_absolute());
                flags.push(f);
                if flags.len() == 1 { first } else { Ok(()) }
            });
            assert_eq!(flags.len(), searches, "{first:?}");
            assert_ne!(flags[0], 0);
            assert!(flags[1..].iter().all(|&f| f == 0));
            assert_eq!(done, if searches == 2 { Ok(()) } else { first });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ModEvent, apply_order, error_meaning, file_name, has_vise_payload, load_folders, load_from,
        parse_order, should_default_vise_status_vk, windows_reserved,
    };
    use std::path::{Path, PathBuf};

    fn run(folders: Vec<Vec<&str>>, fail: &[&str]) -> Vec<ModEvent> {
        let folders = folders
            .into_iter()
            .map(|f| (Vec::new(), f.into_iter().map(PathBuf::from).collect()))
            .collect();
        let mut events = Vec::new();
        load_folders(
            folders,
            |p| if fail.iter().any(|f| p.ends_with(f)) { Err(126) } else { Ok(()) },
            |e| events.push(e),
        );
        events
    }

    #[test]
    fn loads_dlls_and_asis_and_skips_duplicate_names() {
        let events = run(vec![vec!["a/menu.dll", "a/trainer.asi"], vec!["b/MENU.dll", "b/other.dll"]], &[]);
        assert_eq!(
            events,
            vec![
                ModEvent::Loaded("a/menu.dll".into()),
                ModEvent::Loaded("a/trainer.asi".into()),
                ModEvent::Loaded("b/other.dll".into()),
            ]
        );
    }

    #[test]
    fn asis_beside_vicehook_are_left_to_it_unless_it_fails() {
        let events = run(vec![vec!["m/x.asi", "m/ViceHook.dll"]], &[]);
        assert_eq!(
            events,
            vec![
                ModEvent::Loaded("m/ViceHook.dll".into()),
                ModEvent::LeftToHost {
                    asi: "m/x.asi".into(),
                    host: "m/ViceHook.dll".into()
                },
            ]
        );
        let events = run(vec![vec!["m/x.asi", "m/ViceHook.dll"]], &["ViceHook.dll"]);
        assert_eq!(
            events,
            vec![
                ModEvent::Failed("m/ViceHook.dll".into(), 126),
                ModEvent::Loaded("m/x.asi".into())
            ]
        );
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new(test: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("larp-mods-{test}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Temp(dir)
        }

        fn write(&self, name: &str, text: &str) -> PathBuf {
            let path = self.0.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, text).unwrap();
            path
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn from(dirs: &[&Path], fail: &[&str]) -> Vec<ModEvent> {
        let dirs: Vec<PathBuf> = dirs.iter().map(|d| d.to_path_buf()).collect();
        let mut events = Vec::new();
        load_from(
            &dirs,
            |p| if fail.iter().any(|f| p.ends_with(f)) { Err(193) } else { Ok(()) },
            |e| events.push(e),
        );
        events
    }

    #[test]
    fn follows_load_order_skips_disabled_and_honors_all_off() {
        let temp = Temp::new("order");
        let a = temp.write("mods/a.dll", "");
        let b = temp.write("mods/b.asi", "");
        let c = temp.write("mods/c.dll", "");
        let off = temp.write("mods/disabled/d.dll", "");
        temp.write("mods/load-order.txt", "\u{feff}# first\r\nC.DLL\r\nunknown.dll\r\n");
        assert_eq!(
            from(&[&temp.0.join("mods")], &["a.dll"]),
            vec![
                ModEvent::Loaded(c),
                ModEvent::Failed(a, 193),
                ModEvent::Loaded(b),
                ModEvent::Disabled(off),
                ModEvent::Summary {
                    loaded: 2,
                    failed: 1,
                    disabled: 1
                },
            ]
        );
        let marker = temp.write("mods/all-off.txt", "");
        assert_eq!(from(&[&temp.0.join("mods")], &[]), vec![ModEvent::Off(marker)]);
    }

    #[test]
    fn rejects_windows_reserved_device_names() {
        for bad in ["CON.dll", "nul.asi", "COM1.dll", "lpt9.asi", "bad.", "bad "] {
            assert!(windows_reserved(bad), "{bad}");
        }
        for ok in ["ViceHook.dll", "menu.asi", "combat.dll"] {
            assert!(!windows_reserved(ok), "{ok}");
        }
        assert!(error_meaning(126).is_some());
        assert!(error_meaning(127).is_some());
        assert!(error_meaning(193).is_some());
        assert_eq!(error_meaning(5), None);
    }

    #[test]
    fn vise_status_vk_defaults_only_when_unset_and_payload_detected() {
        use std::ffi::OsStr;

        assert!(should_default_vise_status_vk(None));
        assert!(!should_default_vise_status_vk(Some(OsStr::new("HOME"))));
        assert!(!should_default_vise_status_vk(Some(OsStr::new("0"))));
        assert!(!should_default_vise_status_vk(Some(OsStr::new(""))));

        let temp = Temp::new("vise");
        let mods = temp.0.join("mods");
        let exe = temp.0.join("bin");
        assert!(!has_vise_payload(&[mods.clone()], Some(&exe)));

        temp.write("mods/other.dll", "");
        assert!(!has_vise_payload(&[mods.clone()], Some(&exe)));

        let hook = temp.write("mods/ViceHook.dll", "");
        assert!(has_vise_payload(&[mods.clone()], Some(&exe)));

        let marker = temp.write("mods/all-off.txt", "");
        assert!(!has_vise_payload(&[mods.clone()], Some(&exe)));
        std::fs::remove_file(marker).unwrap();
        std::fs::remove_file(hook).unwrap();

        let nested = temp.write("mods/vise/vise_core.dll", "");
        assert!(has_vise_payload(&[mods.clone()], Some(&exe)));
        std::fs::remove_file(nested).unwrap();

        temp.write("bin/vise_core.dll", "");
        assert!(has_vise_payload(&[mods], Some(&exe)));
    }

    #[test]
    fn skips_macos_appledouble_sidecars() {
        let temp = Temp::new("appledouble");
        let real = temp.write("mods/real.dll", "");
        temp.write("mods/._real.dll", "");
        temp.write("mods/._ghost.asi", "");
        let off = temp.write("mods/disabled/off.dll", "");
        temp.write("mods/disabled/._off.dll", "");
        assert_eq!(
            from(&[&temp.0.join("mods")], &[]),
            vec![
                ModEvent::Loaded(real),
                ModEvent::Disabled(off),
                ModEvent::Summary { loaded: 1, failed: 0, disabled: 1 },
            ]
        );
    }

    #[test]
    fn blackwell_detection_excludes_rtx_5000_ada_and_workstation() {
        use super::{MfgRefusal, NVIDIA_VENDOR_ID, external_mfg_refusal, is_blackwell_adapter};
        assert!(!is_blackwell_adapter(0x1002, 0x2B85, "AMD Radeon"));
        assert!(is_blackwell_adapter(NVIDIA_VENDOR_ID, 0x2B85, "NVIDIA GeForce RTX 5090"));
        assert!(!is_blackwell_adapter(NVIDIA_VENDOR_ID, 0x2684, "NVIDIA GeForce RTX 4090"));
        assert!(!is_blackwell_adapter(NVIDIA_VENDOR_ID, 0x26B2, "NVIDIA RTX 5000 Ada Generation"));
        assert!(!is_blackwell_adapter(NVIDIA_VENDOR_ID, 0, "NVIDIA RTX 5000 Ada Generation"));
        assert!(!is_blackwell_adapter(NVIDIA_VENDOR_ID, 0, "NVIDIA RTX 5000"));
        assert!(!is_blackwell_adapter(NVIDIA_VENDOR_ID, 0, "Quadro RTX 5000"));
        assert!(is_blackwell_adapter(NVIDIA_VENDOR_ID, 0, "NVIDIA GeForce RTX 5070"));
        assert!(is_blackwell_adapter(NVIDIA_VENDOR_ID, 0, "NVIDIA RTX PRO 5000 Blackwell"));

        assert_eq!(external_mfg_refusal(false, false), None);
        assert_eq!(external_mfg_refusal(false, true), Some(MfgRefusal::Blackwell));
        assert_eq!(external_mfg_refusal(true, false), Some(MfgRefusal::DlssUnlocked));
        assert_eq!(external_mfg_refusal(true, true), Some(MfgRefusal::DlssUnlocked));
    }

    #[test]
    fn dlss_unlocked_preload_sets_flag_only_on_success_and_skips_duplicates() {
        use super::{AtomicBool, Ordering, is_dlss_unlocked_path, load_dlss_unlocked_from, load_from_skipping};
        assert!(is_dlss_unlocked_path(Path::new(r"C:\mods\DLSSUnlocked.dll")));
        assert!(is_dlss_unlocked_path(Path::new(r"C:\mods\dlss-unlocked.asi")));
        assert!(!is_dlss_unlocked_path(Path::new(r"C:\mods\ViceHook.dll")));

        let temp = Temp::new("dlssu");
        let mods = temp.0.join("mods");
        temp.write("mods/ViceHook.dll", "");
        temp.write("mods/DLSSUnlocked.asi", "");
        temp.write("mods/dlss_unlocked.dll", "");
        temp.write("mods/other.dll", "");

        let fail_flag = AtomicBool::new(false);
        let (attempted, loaded, failed) = load_dlss_unlocked_from(&[mods.clone()], &fail_flag, |_| Err(126), |_| {});
        assert!(!fail_flag.load(Ordering::Acquire));
        assert_eq!((loaded, failed), (0, 1));
        assert!(attempted.contains("dlss_unlocked.dll"));
        assert!(!attempted.contains("dlssunlocked.asi"));

        let ok_flag = AtomicBool::new(false);
        let mut seen = Vec::new();
        let (attempted, loaded, failed) = load_dlss_unlocked_from(
            &[mods.clone()],
            &ok_flag,
            |p| {
                seen.push(p.file_name().unwrap().to_string_lossy().into_owned());
                Ok(())
            },
            |_| {},
        );
        assert!(ok_flag.load(Ordering::Acquire));
        assert_eq!((loaded, failed), (1, 0));
        assert_eq!(seen, vec!["dlss_unlocked.dll"]);

        let mut events = Vec::new();
        load_from_skipping(&[mods], &attempted, (loaded, failed), |_| Ok(()), |e| events.push(e));
        assert!(!events.iter().any(|e| matches!(e, ModEvent::Loaded(p) if p.ends_with("dlss_unlocked.dll"))));
        assert!(events.iter().any(|e| matches!(e, ModEvent::LeftToHost { asi, .. } if asi.ends_with("DLSSUnlocked.asi"))));
        assert_eq!(events.last(), Some(&ModEvent::Summary { loaded: 3, failed: 0, disabled: 0 }));
    }

    fn build_minimal_pe64(entry_point: u32, exports: &[&str]) -> Vec<u8> {
        let pe_off = 0x80usize;
        let opt_size = 0xF0usize;
        let sec_off = pe_off + 24 + opt_size;
        let raw_ptr = 0x400usize;
        let sec_rva = 0x1000u32;

        // Build export directory + name pointers + NUL-terminated names in `.rdata`.
        let mut rdata = vec![0u8; 40];
        let names_rva = sec_rva + rdata.len() as u32;
        let name_ptrs_off = rdata.len();
        rdata.resize(name_ptrs_off + exports.len() * 4, 0);
        for (i, &name) in exports.iter().enumerate() {
            let str_rva = sec_rva + rdata.len() as u32;
            rdata[name_ptrs_off + i * 4..name_ptrs_off + (i + 1) * 4]
                .copy_from_slice(&str_rva.to_le_bytes());
            rdata.extend_from_slice(name.as_bytes());
            rdata.push(0);
        }
        rdata[24..28].copy_from_slice(&(exports.len() as u32).to_le_bytes());
        rdata[32..36].copy_from_slice(&names_rva.to_le_bytes());

        let total_len = raw_ptr + rdata.len().max(0x200);
        let mut buf = vec![0u8; total_len];
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
        buf[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        buf[pe_off + 6..pe_off + 8].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        buf[pe_off + 20..pe_off + 22].copy_from_slice(&(opt_size as u16).to_le_bytes());

        let opt = pe_off + 24;
        buf[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes()); // PE32+
        buf[opt + 0x10..opt + 0x14].copy_from_slice(&entry_point.to_le_bytes());
        buf[opt + 0x6c..opt + 0x70].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        if !exports.is_empty() {
            buf[opt + 0x70..opt + 0x74].copy_from_slice(&sec_rva.to_le_bytes());
            buf[opt + 0x74..opt + 0x78].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        }

        buf[sec_off..sec_off + 6].copy_from_slice(b".rdata");
        buf[sec_off + 8..sec_off + 12].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        buf[sec_off + 12..sec_off + 16].copy_from_slice(&sec_rva.to_le_bytes());
        buf[sec_off + 16..sec_off + 20].copy_from_slice(&(rdata.len() as u32).to_le_bytes());
        buf[sec_off + 20..sec_off + 24].copy_from_slice(&(raw_ptr as u32).to_le_bytes());
        buf[raw_ptr..raw_ptr + rdata.len()].copy_from_slice(&rdata);
        buf
    }

    #[test]
    fn wrong_loader_pe_guard_rejects_viper_and_zrox_no_std_dlls_only() {
        use super::{WrongLoaderKind, classify_wrong_loader_pe_bytes};

        let native_dll = build_minimal_pe64(0x1000, &["DllMain"]);
        let viper_asi = build_minimal_pe64(0x1234, &["VIPER_LINK"]);
        let viper_mod = build_minimal_pe64(0, &["VIPER_LINK"]);
        let zrox_mod = build_minimal_pe64(0, &["ZROX_LINK"]);
        let no_ep_other = build_minimal_pe64(0, &["SomeResourceOnlyExport"]);

        assert_eq!(classify_wrong_loader_pe_bytes(&native_dll), None);
        assert_eq!(classify_wrong_loader_pe_bytes(&viper_asi), None);
        assert_eq!(classify_wrong_loader_pe_bytes(&viper_mod), Some(WrongLoaderKind::Viper));
        assert_eq!(classify_wrong_loader_pe_bytes(&zrox_mod), Some(WrongLoaderKind::Zrox));
        assert_eq!(classify_wrong_loader_pe_bytes(&no_ep_other), None);
        assert_eq!(classify_wrong_loader_pe_bytes(b""), None);
        assert_eq!(classify_wrong_loader_pe_bytes(b"MZtruncated"), None);

        let temp = Temp::new("wrong-loader-pe");
        let mods = temp.0.join("mods");
        std::fs::create_dir_all(&mods).unwrap();
        let p_native = mods.join("viper_asi.dll");
        let p_viper = mods.join("viper_trainer.dll");
        let p_zrox = mods.join("zrox_trainer.dll");
        std::fs::write(&p_native, &native_dll).unwrap();
        std::fs::write(&p_viper, &viper_mod).unwrap();
        std::fs::write(&p_zrox, &zrox_mod).unwrap();

        let events = from(&[&mods], &[]);
        assert!(events.contains(&ModEvent::Loaded(p_native)));
        assert!(events.contains(&ModEvent::SkippedWrongLoader(p_viper, WrongLoaderKind::Viper.message())));
        assert!(events.contains(&ModEvent::SkippedWrongLoader(p_zrox, WrongLoaderKind::Zrox.message())));
    }

    #[test]
    fn ntreadfile_inline_hook_and_iat_detection() {
        use super::{evaluate_ntreadfile_hook, looks_like_inline_hook, pe_iat_slot_rva};

        // Typical unhooked Win11 x64 ntdll!NtReadFile syscall stub.
        let clean_syscall = [0x4C, 0x8B, 0xD1, 0xB8, 0x06, 0x00, 0x00, 0x00, 0xF6, 0x04, 0x25, 0x08, 0x03, 0xFE, 0x7F, 0x01];
        assert!(!looks_like_inline_hook(&clean_syscall));
        assert!(!looks_like_inline_hook(&[]));

        // Common inline hook / detour encodings.
        assert!(looks_like_inline_hook(&[0xE9, 0x10, 0x20, 0x30, 0x40]));
        assert!(looks_like_inline_hook(&[0xEB, 0x05]));
        assert!(looks_like_inline_hook(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]));
        assert!(looks_like_inline_hook(&[0xFF, 0x15, 0x00, 0x00, 0x00, 0x00]));
        assert!(looks_like_inline_hook(&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8, 0xFF, 0xE0]));
        assert!(looks_like_inline_hook(&[0x49, 0xBB, 1, 2, 3, 4, 5, 6, 7, 8, 0x41, 0xFF, 0xE3]));
        assert!(looks_like_inline_hook(&[0x68, 0x11, 0x22, 0x33, 0x44, 0xC3]));
        assert!(looks_like_inline_hook(&[0xCC, 0x90, 0x90]));

        // Evaluation matrix: unhooked vs IAT redirection vs inline detour.
        assert_eq!(evaluate_ntreadfile_hook(Some(0x1000), Some(0x1000), Some(0x1000), &clean_syscall, &clean_syscall), None);
        assert_eq!(evaluate_ntreadfile_hook(None, None, Some(0x1000), &clean_syscall, &[]), None);
        assert_eq!(evaluate_ntreadfile_hook(Some(0x2000), Some(0x1000), Some(0x1000), &clean_syscall, &[]), Some("kernelbase_iat"));
        assert_eq!(evaluate_ntreadfile_hook(Some(0x1000), Some(0x3000), Some(0x1000), &clean_syscall, &[]), Some("exe_iat"));
        assert_eq!(evaluate_ntreadfile_hook(Some(0x1000), Some(0x1000), Some(0x1000), &[0xE9, 0, 0, 0, 0], &[]), Some("ntdll_inline"));
        assert_eq!(evaluate_ntreadfile_hook(Some(0x1000), Some(0x1000), Some(0x1000), &clean_syscall, &[0xFF, 0x25, 0, 0, 0, 0]), Some("kernelbase_readfile_inline"));

        // Synthetic PE32+ image with mapped RVAs == file offsets for bounds-checked IAT lookup.
        let mut img = vec![0u8; 0x600];
        img[0..2].copy_from_slice(b"MZ");
        img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        img[0x80..0x84].copy_from_slice(b"PE\0\0");
        img[0x80 + 20..0x80 + 22].copy_from_slice(&0xF0u16.to_le_bytes());
        let opt = 0x80 + 24;
        img[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
        img[opt + 0x78..opt + 0x7C].copy_from_slice(&0x200u32.to_le_bytes()); // Import dir RVA
        img[opt + 0x7C..opt + 0x80].copy_from_slice(&40u32.to_le_bytes()); // Import dir size
        // IMAGE_IMPORT_DESCRIPTOR at 0x200 -> INT at 0x240, DLL name at 0x260, IAT at 0x280.
        img[0x200..0x204].copy_from_slice(&0x240u32.to_le_bytes());
        img[0x20C..0x210].copy_from_slice(&0x260u32.to_le_bytes());
        img[0x210..0x214].copy_from_slice(&0x280u32.to_le_bytes());
        img[0x240..0x248].copy_from_slice(&0x2A0u64.to_le_bytes()); // Hint/Name at 0x2A0
        img[0x260..0x26A].copy_from_slice(b"NTDLL.DLL\0");
        img[0x2A2..0x2AD].copy_from_slice(b"NtReadFile\0");
        assert_eq!(pe_iat_slot_rva(&img, b"ntdll.dll", b"NtReadFile"), Some(0x280));
        assert_eq!(pe_iat_slot_rva(&img, b"ntdll.dll", b"OtherFunc"), None);
        assert_eq!(pe_iat_slot_rva(&img[..32], b"ntdll.dll", b"NtReadFile"), None);
    }

    #[test]
    fn default_load_order_places_vicehook_before_dlls_and_kerosene_asi() {
        let mut files = vec![
            PathBuf::from("mods/Kerosene.asi"),
            PathBuf::from("mods/alpha.dll"),
            PathBuf::from("mods/zeta.dll"),
            PathBuf::from("mods/a_first.asi"),
            PathBuf::from("mods/ViceHook.dll"),
        ];
        apply_order(&[], &mut files);
        let names: Vec<String> = files.iter().map(|p| file_name(p)).collect();
        assert_eq!(
            names,
            vec!["ViceHook.dll", "alpha.dll", "zeta.dll", "Kerosene.asi", "a_first.asi"]
        );
    }

    #[test]
    fn explicit_load_order_overrides_default_host_first_order() {
        let mut files = vec![
            PathBuf::from("mods/ViceHook.dll"),
            PathBuf::from("mods/alpha.dll"),
            PathBuf::from("mods/Kerosene.asi"),
        ];
        let order = parse_order("Kerosene.asi\nViceHook.dll\n");
        apply_order(&order, &mut files);
        let names: Vec<String> = files.iter().map(|p| file_name(p)).collect();
        assert_eq!(names, vec!["Kerosene.asi", "ViceHook.dll", "alpha.dll"]);
    }
}
