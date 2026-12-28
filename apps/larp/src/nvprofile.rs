//! `larp nv-profile`: NVIDIA's shader heap and isolated DXCache for the game,
//! through the driver's own profiles.
//!
//! Combines `09-darner` (`870b08c6`: full-path `own_path()` DRS update) and
//! `02-larpcity` (`#5925` `fc99aee`: isolated DXCache `0x00199FFF`, cap
//! `0x00AC8497`, global profile read, and foreign-profile refusal guard),
//! `45-larp-frontier` (`d087873` / LMB v0.5.1: `-182` ambiguous-name fallback
//! and base-profile shader-heap lookup), and `57-larp-more-better` (`af6892c`:
//! skip DXCache edits & guard `--remove` when `LARP_CACHE_DIR` is set).
//! GPL-3.0-or-later.

use std::ffi::{OsStr, c_void};

use anyhow::{Context, Result, bail};

/// The driver setting: the size of the shader heap, in bytes (a DWORD).
pub const SHADER_HEAP_SETTING: u32 = 0x001A_BC0F;
/// The driver setting: per-profile NVIDIA shader disk-cache directory (`WSTRING`).
pub const SHADER_DISK_CACHE_PATH_SETTING: u32 = 0x0019_9FFF;
/// The driver setting: NVIDIA `PS_SHADERDISKCACHE_MAX_SIZE` in MiB (`DWORD`).
pub const SHADER_DISK_CACHE_MAX_SIZE_SETTING: u32 = 0x00AC_8497;
/// NVIDIA DRS Resizable BAR profile settings (`rBAR - Feature`, `rBAR - Options`, `rBAR - Size Limit`)
/// enabled best-effort alongside `0x001A_BC0F` (`50-larp-nerr 0bc68f8`).
pub const RBAR_FEATURE_SETTING: u32 = 0x000F_00BA;
pub const RBAR_OPTIONS_SETTING: u32 = 0x000F_00BB;
pub const RBAR_SIZE_LIMIT_SETTING: u32 = 0x000F_00FF;
/// Minimum profile ReBAR size limit (1 GiB, encoded as binary `u64`).
pub const RBAR_MIN_SIZE_LIMIT: u64 = 1 << 30;
/// `PS_SHADERDISKCACHE_MAX_SIZE` value for an unlimited shader disk cache.
pub const SHADER_DISK_CACHE_UNLIMITED: u32 = u32::MAX;
/// Minimum finite shader disk-cache cap accepted when configuring a profile (MiB).
pub const MIN_DXCACHE_MB: u32 = 4096;
/// Maximum finite shader disk-cache cap accepted when configuring a profile (MiB).
pub const MAX_DXCACHE_MB: u32 = 1_048_576;
/// Our profile's name.
pub const PROFILE: &str = "Larp (shader heap)";
/// The sizes offered, MiB.
pub const SIZES_MB: [u32; 2] = [1024, 2048];

/// Fits inside `NvMemMapStoragex.dll`'s 256-unit buffer with room for `\<16-hex-id>.nvph` + NUL.
const MAX_DXCACHE_DIR_UTF16: usize = 230;
const NVDRS_DWORD_TYPE: u32 = 0;
const NVDRS_BINARY_TYPE: u32 = 1;
const NVDRS_WSTRING_TYPE: u32 = 3;
const DRIVE_FIXED: u32 = 3;
const DRIVE_RAMDISK: u32 = 6;

const UNICODE_LEN: usize = 2048;
type Unicode = [u16; UNICODE_LEN];

const OK: i32 = 0;
const SETTING_NOT_FOUND: i32 = -160;
const PROFILE_NOT_FOUND: i32 = -163;
const EXECUTABLE_NOT_FOUND: i32 = -166;
/// `NVAPI_EXECUTABLE_PATH_IS_AMBIGUOUS`: bare executable name is registered in
/// more than one DRS profile; retry by full executable path (`45-larp-frontier d087873`).
const EXECUTABLE_PATH_IS_AMBIGUOUS: i32 = -182;
const INVALID_USER_PRIVILEGE: i32 = -137;
const ACCESS_DENIED: i32 = -175;

fn write_failed(call: &str, status: i32) -> anyhow::Error {
    if matches!(status, INVALID_USER_PRIVILEGE | ACCESS_DENIED) {
        anyhow::anyhow!(
            "{call}: the driver refused the change ({status}): run this from an administrator prompt (right-click Terminal or PowerShell, Run as administrator)"
        )
    } else {
        anyhow::anyhow!("{call} failed ({status})")
    }
}

const fn version<T>(v: u32) -> u32 {
    size_of::<T>() as u32 | (v << 16)
}

#[repr(C)]
struct Profile {
    version: u32,
    name: Unicode,
    gpu_support: u32,
    is_predefined: u32,
    num_apps: u32,
    num_settings: u32,
}

#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    app_name: Unicode,
    friendly_name: Unicode,
    launcher: Unicode,
}

#[repr(C)]
struct Setting {
    version: u32,
    name: Unicode,
    id: u32,
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: [u8; 4100],
    current: [u8; 4100],
}

const _: () = assert!(size_of::<Profile>() == 4116);
const _: () = assert!(size_of::<Application>() == 12296);
const _: () = assert!(size_of::<Setting>() == 12320);

fn unicode(s: &str) -> Box<Unicode> {
    let mut out = Box::new([0u16; UNICODE_LEN]);
    for (slot, unit) in out.iter_mut().take(UNICODE_LEN - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
    out
}

fn from_unicode(s: &Unicode) -> String {
    let end = s.iter().position(|&c| c == 0).unwrap_or(s.len());
    String::from_utf16_lossy(&s[..end])
}

fn zeroed<T>() -> Box<T> {
    // SAFETY: every structure here is plain integers and arrays of them; all zero is valid.
    unsafe { Box::new(std::mem::zeroed()) }
}

fn encode_wstring(s: &str, dst: &mut [u8; 4100]) -> Result<()> {
    if s.contains('\0') {
        bail!("string setting contains an interior NUL");
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    if units.len() >= UNICODE_LEN {
        bail!("string setting exceeds {UNICODE_LEN}-unit NUL-terminated buffer");
    }
    dst.fill(0);
    for (idx, unit) in units.into_iter().enumerate() {
        dst[idx * 2..idx * 2 + 2].copy_from_slice(&unit.to_le_bytes());
    }
    Ok(())
}

fn decode_wstring(src: &[u8; 4100]) -> Option<String> {
    let units: Vec<u16> = src[..UNICODE_LEN * 2]
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .take_while(|&u| u != 0)
        .collect();
    (!units.is_empty()).then(|| String::from_utf16_lossy(&units))
}

/// Encodes a `u64` into an `NVDRS_BINARY_SETTING` union slot (`u32` byte length + LE payload).
fn encode_binary_u64(value: u64, dst: &mut [u8; 4100]) {
    dst.fill(0);
    dst[..4].copy_from_slice(&8u32.to_le_bytes());
    dst[4..12].copy_from_slice(&value.to_le_bytes());
}

/// Decodes a `u64` from an `NVDRS_BINARY_SETTING` union slot when `length >= 8`.
fn decode_binary_u64(src: &[u8; 4100]) -> Option<u64> {
    let len = u32::from_le_bytes(src[..4].try_into().ok()?);
    (len >= 8).then(|| u64::from_le_bytes(src[4..12].try_into().expect("8 bytes")))
}

/// Parses `--dxcache-mb`: finite `4096..=1048576` MiB or `unlimited`.
pub fn parse_dxcache_mb(raw: &str) -> std::result::Result<u32, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("unlimited") {
        return Ok(SHADER_DISK_CACHE_UNLIMITED);
    }
    let mb = trimmed.parse::<u32>().map_err(|_| {
        format!(
            "DXCache cap must be {MIN_DXCACHE_MB}..={MAX_DXCACHE_MB} MiB or `unlimited`"
        )
    })?;
    if (MIN_DXCACHE_MB..=MAX_DXCACHE_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "DXCache cap must be {MIN_DXCACHE_MB}..={MAX_DXCACHE_MB} MiB or `unlimited`"
        ))
    }
}

/// Normalizes a DXCache override path to `X:\...\subdir` without `\\?\` or trailing `\`.
fn normalize_dxcache_dir(raw: &str) -> Result<(String, char)> {
    use std::path::{Component, Path, Prefix};

    if raw.is_empty() {
        bail!("DXCache directory path cannot be empty");
    }
    if raw.contains('\0') {
        bail!("DXCache directory path cannot contain NUL");
    }
    if raw.starts_with('%') {
        bail!(
            "NVIDIA's NvMemMapStoragex.dll requires a literal local drive path, not an unexpanded %ENVVAR%"
        );
    }
    let s = raw.replace('/', "\\");
    if s.starts_with(r"\\?\") && s.split('\\').any(|part| part.ends_with(['.', ' '])) {
        bail!("stripping the verbatim path prefix would change the directory path");
    }
    let path = Path::new(&s);
    let mut components = path.components();
    let drive = match (components.next(), components.next()) {
        (Some(Component::Prefix(p)), Some(Component::RootDir)) => match p.kind() {
            Prefix::Disk(b) | Prefix::VerbatimDisk(b) => char::from(b).to_ascii_uppercase(),
            Prefix::UNC(_, _) | Prefix::VerbatimUNC(_, _) => {
                bail!("NVIDIA DXCache directory must be on a local fixed drive, not a UNC share");
            }
            _ => bail!(
                "NVIDIA DXCache directory must be a local DOS drive path (e.g. C:\\path\\to\\dir)"
            ),
        },
        _ => bail!(
            "NVIDIA DXCache directory must be an absolute local drive path (e.g. C:\\path\\to\\dir)"
        ),
    };
    let mut segments = Vec::new();
    for comp in components {
        match comp {
            Component::Normal(seg) => {
                let seg = seg
                    .to_str()
                    .context("DXCache directory path is not valid Unicode")?;
                segments.push(seg);
            }
            Component::CurDir | Component::ParentDir => {
                bail!("NVIDIA DXCache directory path cannot contain '.' or '..' components");
            }
            Component::Prefix(_) | Component::RootDir => {
                bail!("unexpected path component in DXCache directory");
            }
        }
    }
    if segments.is_empty() {
        bail!(
            "refusing to place NVIDIA DXCache directly at drive root {drive}:\\; use a dedicated subdirectory"
        );
    }
    let normalized = format!("{drive}:\\{}", segments.join("\\"));
    let utf16_len = normalized.encode_utf16().count();
    if utf16_len > MAX_DXCACHE_DIR_UTF16 {
        bail!(
            "NVIDIA DXCache directory path is {utf16_len} UTF-16 units (max {MAX_DXCACHE_DIR_UTF16})"
        );
    }
    Ok((normalized, drive))
}

fn check_fixed_drive(drive: char) -> Result<()> {
    unsafe extern "system" {
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
    }
    let root = [drive as u16, u16::from(b':'), u16::from(b'\\'), 0];
    // SAFETY: `root` is a NUL-terminated 4-unit UTF-16 drive root (`X:\`).
    let kind = unsafe { GetDriveTypeW(root.as_ptr()) };
    if kind != DRIVE_FIXED && kind != DRIVE_RAMDISK {
        bail!(
            "drive {drive}:\\ is not a fixed local or RAM disk (GetDriveTypeW={kind}); NVIDIA DXCache refuses removable/network drives"
        );
    }
    Ok(())
}

/// Default isolated NVIDIA DXCache directory under `<cache_dir>/nv-dxcache`.
pub fn default_dxcache_dir() -> Result<std::path::PathBuf> {
    Ok(larp_core::Config::load()?.cache_dir.join("nv-dxcache"))
}

/// Validates, checks drive type, ensures outside repo, creates on disk, and returns normalized `0x00199FFF` path.
pub fn prepare_dxcache_dir(path: &std::path::Path) -> Result<String> {
    let raw = path
        .to_str()
        .context("DXCache directory path is not valid Unicode")?;
    if raw.starts_with('%') {
        bail!(
            "NVIDIA's NvMemMapStoragex.dll requires a literal local drive path, not an unexpanded %ENVVAR%"
        );
    }
    let abs = std::path::absolute(path)
        .with_context(|| format!("resolving DXCache directory {}", path.display()))?;
    let abs_str = abs
        .to_str()
        .context("resolved DXCache directory path is not valid Unicode")?;
    let (normalized, drive) = normalize_dxcache_dir(abs_str)?;
    larp_core::ensure_outside_repo(std::path::Path::new(&normalized))?;
    check_fixed_drive(drive)?;
    std::fs::create_dir_all(&normalized)
        .with_context(|| format!("creating NVIDIA DXCache directory {normalized}"))?;
    Ok(normalized)
}

pub fn bytes_of(mb: u32) -> u32 {
    mb << 20
}

pub fn exe_names(own: Option<&str>, extra: &[String]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let candidates = ["ButterCream.exe", "larp.exe"]
        .into_iter()
        .chain(own)
        .chain(extra.iter().map(String::as_str));
    for name in candidates {
        let name = name.rsplit(['\\', '/']).next().unwrap_or(name).trim();
        if name.is_empty() {
            continue;
        }
        let name = if name.to_ascii_lowercase().ends_with(".exe") {
            name.to_owned()
        } else {
            format!("{name}.exe")
        };
        if !names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            names.push(name);
        }
    }
    names
}

/// NvAPI only promises the profile used at launch for a fully qualified path.
fn lookup_name(exe: &str) -> Result<String> {
    use std::path::{Component, Path, Prefix};

    let mut name = exe.replace('/', "\\");
    if name.starts_with(r"\\?\") && name.split('\\').any(|part| part.ends_with(['.', ' '])) {
        bail!("stripping the verbatim path prefix would change the executable name");
    }
    let path = Path::new(&name);
    match path.components().next() {
        Some(Component::Prefix(p)) if path.is_absolute() => match p.kind() {
            Prefix::VerbatimDisk(_) => name.replace_range(..4, ""),
            Prefix::VerbatimUNC(_, _) => name.replace_range(..8, r"\\"),
            Prefix::Disk(_) | Prefix::UNC(_, _) => (),
            _ => bail!("not a DOS or UNC executable path"),
        },
        Some(Component::Normal(_)) if !name.contains(['\\', ':']) => {
            if !name.to_ascii_lowercase().ends_with(".exe") {
                name.push_str(".exe");
            }
        }
        _ => bail!("use a full executable path or a bare executable name"),
    }
    if name.contains('\0') || name.encode_utf16().count() >= UNICODE_LEN {
        bail!("executable name does not fit the driver's {UNICODE_LEN}-unit NUL-terminated string");
    }
    Ok(name)
}

pub fn own_path() -> Result<String> {
    let path = std::env::current_exe()?;
    lookup_name(path.to_str().context("executable path is not valid Unicode")?)
}

/// Resolves a bare executable name to the matching full path beside the running
/// binary (or the binary itself) when NvAPI reports `-182` ambiguity.
fn exe_beside_path(exe: &str, own_full: Option<&str>) -> Option<String> {
    if exe.contains(['\\', '/']) {
        return None;
    }
    if let Some(full) = own_full
        && let Some((_, bare)) = full.rsplit_once(['\\', '/'])
        && bare.eq_ignore_ascii_case(exe)
    {
        return lookup_name(full).ok();
    }
    let running = std::env::current_exe().ok()?;
    let candidate = if running.file_name()?.to_str()?.eq_ignore_ascii_case(exe) {
        running
    } else {
        running.with_file_name(exe)
    };
    lookup_name(candidate.to_str()?).ok()
}

fn status_names(own: &str, extra: &[String]) -> Result<Vec<String>> {
    let mut names = vec![lookup_name(own)?];
    for exe in extra {
        let name = lookup_name(exe)?;
        if !names.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
            names.push(name);
        }
    }
    Ok(names)
}

type Session = *mut c_void;
type Handle = *mut c_void;

struct MatchedApp<H> {
    profile: H,
    name: String,
}

fn effective_application<H: Copy + PartialEq>(
    exe: &str,
    mut find: impl FnMut(&str) -> Result<Option<MatchedApp<H>>>,
) -> Result<(Option<MatchedApp<H>>, bool)> {
    let effective = find(exe)?;
    let same_profile = exe.rsplit_once('\\').is_none_or(|(_, bare)| {
        find(bare)
            .is_ok_and(|other| other.map(|a| a.profile) == effective.as_ref().map(|a| a.profile))
    });
    Ok((effective, same_profile))
}

struct Api {
    create_session: unsafe extern "C" fn(*mut Session) -> i32,
    destroy_session: unsafe extern "C" fn(Session) -> i32,
    load_settings: unsafe extern "C" fn(Session) -> i32,
    save_settings: unsafe extern "C" fn(Session) -> i32,
    find_profile: unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32,
    get_current_global_profile: unsafe extern "C" fn(Session, *mut Handle) -> i32,
    get_base_profile: unsafe extern "C" fn(Session, *mut Handle) -> i32,
    create_profile: unsafe extern "C" fn(Session, *mut Profile, *mut Handle) -> i32,
    delete_profile: unsafe extern "C" fn(Session, Handle) -> i32,
    create_application: unsafe extern "C" fn(Session, Handle, *mut Application) -> i32,
    find_application: unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut Application) -> i32,
    set_setting: unsafe extern "C" fn(Session, Handle, *mut Setting) -> i32,
    get_setting: unsafe extern "C" fn(Session, Handle, u32, *mut Setting) -> i32,
    get_profile_info: unsafe extern "C" fn(Session, Handle, *mut Profile) -> i32,
}

impl Api {
    fn load() -> Result<Self> {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        // SAFETY: loading system nvapi64.dll.
        let module = unsafe {
            LoadLibraryExW(
                name.as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            bail!("nvapi64.dll is not on this PC: no NVIDIA driver, nothing to do");
        }
        // SAFETY: `module` is a live handle to `nvapi64.dll`.
        let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
            .context("nvapi64.dll has no nvapi_QueryInterface")?;
        // SAFETY: `nvapi_QueryInterface` has this ABI signature.
        let query: unsafe extern "C" fn(u32) -> *mut c_void = unsafe { std::mem::transmute(query) };
        let get = |id: u32, what: &str| -> Result<*mut c_void> {
            // SAFETY: querying well-known NvAPI interface IDs.
            let f = unsafe { query(id) };
            if f.is_null() {
                bail!("this NVIDIA driver does not give {what}")
            } else {
                Ok(f)
            }
        };
        let initialize = get(0x0150_E828, "NvAPI_Initialize")?;
        // SAFETY: `NvAPI_Initialize` takes no arguments and returns NvAPI_Status.
        let status = unsafe {
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(initialize)()
        };
        if status != OK {
            bail!("NvAPI_Initialize failed ({status}): no NVIDIA card in use?");
        }
        Self::bind(get)
    }

    fn bind(get: impl Fn(u32, &str) -> Result<*mut c_void>) -> Result<Self> {
        // SAFETY: each NvAPI DRS function pointer matches the official NvAPI C ABI.
        unsafe {
            Ok(Self {
                create_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut Session) -> i32>(get(0x0694_D52E, "NvAPI_DRS_CreateSession")?),
                destroy_session: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(get(0xDAD9_CFF8, "NvAPI_DRS_DestroySession")?),
                load_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(get(0x375D_BD6B, "NvAPI_DRS_LoadSettings")?),
                save_settings: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session) -> i32>(get(0xFCBC_7E14, "NvAPI_DRS_SaveSettings")?),
                find_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *const u16, *mut Handle) -> i32>(get(0x7E4A_9A0B, "NvAPI_DRS_FindProfileByName")?),
                get_current_global_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *mut Handle) -> i32>(get(0x617B_FF9F, "NvAPI_DRS_GetCurrentGlobalProfile")?),
                get_base_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *mut Handle) -> i32>(get(0xDA84_66A0, "NvAPI_DRS_GetBaseProfile")?),
                create_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *mut Profile, *mut Handle) -> i32>(get(0xCC17_6068, "NvAPI_DRS_CreateProfile")?),
                delete_profile: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle) -> i32>(get(0x1709_3206, "NvAPI_DRS_DeleteProfile")?),
                create_application: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Application) -> i32>(get(0x4347_A9DE, "NvAPI_DRS_CreateApplication")?),
                find_application: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, *const u16, *mut Handle, *mut Application) -> i32>(get(0xEEE5_66B2, "NvAPI_DRS_FindApplicationByName")?),
                set_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Setting) -> i32>(get(0x577D_D202, "NvAPI_DRS_SetSetting")?),
                get_setting: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, u32, *mut Setting) -> i32>(get(0x73BF_8338, "NvAPI_DRS_GetSetting")?),
                get_profile_info: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Session, Handle, *mut Profile) -> i32>(get(0x61CD_6FD6, "NvAPI_DRS_GetProfileInfo")?),
            })
        }
    }
}

/// Process-wide serialization for NvAPI DRS sessions. Each [`Drs::open`]
/// initializes NVAPI and opens a DRS session; holding this lock until after
/// `NvAPI_DRS_DestroySession` keeps concurrent callers (e.g. startup advisor
/// checks vs CLI/UI actions) from overlapping inside the driver.
static ONE_SESSION: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn acquire_session_lock() -> std::sync::MutexGuard<'static, ()> {
    // Guards no Rust state: recover cleanly after a panic so later queries keep working.
    ONE_SESSION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

struct Drs {
    api: Api,
    session: Session,
    // Declared last so `Drs::drop` destroys the session before releasing `ONE_SESSION`.
    _session_guard: std::sync::MutexGuard<'static, ()>,
}

impl Drs {
    fn open() -> Result<Self> {
        let session_guard = acquire_session_lock();
        let api = Api::load()?;
        let mut session: Session = std::ptr::null_mut();
        // SAFETY: valid out-pointer to NvDRSSessionHandle.
        let status = unsafe { (api.create_session)(&mut session) };
        if status != OK {
            bail!("NvAPI_DRS_CreateSession failed ({status})");
        }
        let drs = Self {
            api,
            session,
            _session_guard: session_guard,
        };
        // SAFETY: `drs.session` is live.
        let status = unsafe { (drs.api.load_settings)(drs.session) };
        if status != OK {
            bail!("NvAPI_DRS_LoadSettings failed ({status})");
        }
        Ok(drs)
    }

    fn find_profile(&self, name: &str) -> Result<Option<Handle>> {
        let name = unicode(name);
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: live session and NUL-terminated UTF-16 profile name.
        match unsafe { (self.api.find_profile)(self.session, name.as_ptr(), &mut handle) } {
            OK => Ok(Some(handle)),
            PROFILE_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_FindProfileByName failed ({status})"),
        }
    }

    fn global_profile(&self) -> Result<Handle> {
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: live session and valid out-pointer.
        match unsafe { (self.api.get_current_global_profile)(self.session, &mut handle) } {
            OK => Ok(handle),
            status => bail!("NvAPI_DRS_GetCurrentGlobalProfile failed ({status})"),
        }
    }

    fn base_profile(&self) -> Result<Handle> {
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: live session and valid out-pointer.
        match unsafe { (self.api.get_base_profile)(self.session, &mut handle) } {
            OK => Ok(handle),
            status => bail!("NvAPI_DRS_GetBaseProfile failed ({status})"),
        }
    }

    /// Reads the shader heap from the current global profile, falling back to
    /// the driver's base profile (`45-larp-frontier d087873` / LMB v0.5.1).
    fn global_or_base_heap(&self) -> Result<Option<u32>> {
        if let Ok(global) = self.global_profile()
            && let Some(bytes) = self.heap(global)?
        {
            return Ok(Some(bytes));
        }
        self.heap(self.base_profile()?)
    }

    fn application(&self, exe: &str) -> Result<Option<MatchedApp<Handle>>> {
        let name = unicode(exe);
        let mut handle: Handle = std::ptr::null_mut();
        let mut app = zeroed::<Application>();
        app.version = version::<Application>(1);
        // SAFETY: live session, UTF-16 exe name, versioned `Application` struct.
        match unsafe {
            (self.api.find_application)(self.session, name.as_ptr(), &mut handle, &mut *app)
        } {
            OK => Ok(Some(MatchedApp {
                profile: handle,
                name: from_unicode(&app.app_name),
            })),
            EXECUTABLE_NOT_FOUND | EXECUTABLE_PATH_IS_AMBIGUOUS => Ok(None),
            status => bail!("NvAPI_DRS_FindApplicationByName({exe}) failed ({status})"),
        }
    }

    fn profile_name(&self, handle: Handle) -> Result<String> {
        let mut info = zeroed::<Profile>();
        info.version = version::<Profile>(1);
        // SAFETY: live session and valid profile handle.
        let status = unsafe { (self.api.get_profile_info)(self.session, handle, &mut *info) };
        if status != OK {
            bail!("NvAPI_DRS_GetProfileInfo failed ({status})");
        }
        Ok(from_unicode(&info.name))
    }

    fn get_setting(
        &self,
        profile: Handle,
        id: u32,
        expected_kind: u32,
        what: &str,
    ) -> Result<Option<Box<Setting>>> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        // SAFETY: live session, valid profile handle, versioned `Setting`.
        match unsafe { (self.api.get_setting)(self.session, profile, id, &mut *setting) } {
            OK => {
                if setting.kind != expected_kind {
                    bail!(
                        "NVIDIA setting {what} (0x{id:08X}) has unexpected type {} (expected {expected_kind})",
                        setting.kind
                    );
                }
                Ok(Some(setting))
            }
            SETTING_NOT_FOUND => Ok(None),
            status => bail!("NvAPI_DRS_GetSetting({what}) failed ({status})"),
        }
    }

    fn get_dword(&self, profile: Handle, id: u32, what: &str) -> Result<Option<u32>> {
        Ok(self
            .get_setting(profile, id, NVDRS_DWORD_TYPE, what)?
            .map(|s| u32::from_le_bytes(s.current[..4].try_into().expect("4 bytes"))))
    }

    fn set_dword(&self, profile: Handle, id: u32, value: u32) -> Result<()> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        setting.id = id;
        setting.kind = NVDRS_DWORD_TYPE;
        setting.current[..4].copy_from_slice(&value.to_le_bytes());
        // SAFETY: live session, valid profile handle, versioned DWORD setting.
        let status = unsafe { (self.api.set_setting)(self.session, profile, &mut *setting) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_SetSetting", status));
        }
        Ok(())
    }

    fn get_wstring(&self, profile: Handle, id: u32, what: &str) -> Result<Option<String>> {
        Ok(self
            .get_setting(profile, id, NVDRS_WSTRING_TYPE, what)?
            .and_then(|s| decode_wstring(&s.current)))
    }

    fn set_wstring(&self, profile: Handle, id: u32, value: &str) -> Result<()> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        setting.id = id;
        setting.kind = NVDRS_WSTRING_TYPE;
        encode_wstring(value, &mut setting.current)?;
        // SAFETY: live session, valid profile handle, versioned WSTRING setting.
        let status = unsafe { (self.api.set_setting)(self.session, profile, &mut *setting) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_SetSetting", status));
        }
        Ok(())
    }

    fn get_binary_u64(&self, profile: Handle, id: u32, what: &str) -> Result<Option<u64>> {
        Ok(self
            .get_setting(profile, id, NVDRS_BINARY_TYPE, what)?
            .and_then(|s| decode_binary_u64(&s.current)))
    }

    fn set_binary_u64(&self, profile: Handle, id: u32, value: u64) -> Result<()> {
        let mut setting = zeroed::<Setting>();
        setting.version = version::<Setting>(1);
        setting.id = id;
        setting.kind = NVDRS_BINARY_TYPE;
        encode_binary_u64(value, &mut setting.current);
        // SAFETY: live session, valid profile handle, versioned BINARY setting.
        let status = unsafe { (self.api.set_setting)(self.session, profile, &mut *setting) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_SetSetting", status));
        }
        Ok(())
    }

    /// Best-effort Resizable BAR profile enablement (`50-larp-nerr 0bc68f8`).
    /// Never fails shader-heap setup on drivers that reject rBAR DRS IDs.
    fn ensure_rbar(&self, profile: Handle) -> bool {
        let mut changed = false;
        for (id, want, what) in [
            (RBAR_FEATURE_SETTING, 1u32, "rBAR feature"),
            (RBAR_OPTIONS_SETTING, 1u32, "rBAR options"),
        ] {
            let needs_write = match self.get_dword(profile, id, what) {
                Ok(cur) => cur != Some(want),
                Err(_) => continue,
            };
            if needs_write && self.set_dword(profile, id, want).is_ok() {
                changed = true;
            }
        }
        if let Ok(cur_limit) = self.get_binary_u64(profile, RBAR_SIZE_LIMIT_SETTING, "rBAR size limit") {
            let want_limit = cur_limit.unwrap_or(0).max(RBAR_MIN_SIZE_LIMIT);
            if cur_limit != Some(want_limit)
                && self.set_binary_u64(profile, RBAR_SIZE_LIMIT_SETTING, want_limit).is_ok()
            {
                changed = true;
            }
        }
        changed
    }

    fn heap(&self, profile: Handle) -> Result<Option<u32>> {
        self.get_dword(profile, SHADER_HEAP_SETTING, "shader heap")
    }

    fn set_heap(&self, profile: Handle, bytes: u32) -> Result<()> {
        self.set_dword(profile, SHADER_HEAP_SETTING, bytes)
    }

    fn dxcache_dir(&self, profile: Handle) -> Result<Option<String>> {
        self.get_wstring(
            profile,
            SHADER_DISK_CACHE_PATH_SETTING,
            "shader disk cache directory",
        )
    }

    fn set_dxcache_dir(&self, profile: Handle, dir: &str) -> Result<()> {
        self.set_wstring(profile, SHADER_DISK_CACHE_PATH_SETTING, dir)
    }

    fn dxcache_cap(&self, profile: Handle) -> Result<Option<u32>> {
        self.get_dword(
            profile,
            SHADER_DISK_CACHE_MAX_SIZE_SETTING,
            "shader disk cache cap",
        )
    }

    fn set_dxcache_cap(&self, profile: Handle, mb: u32) -> Result<()> {
        self.set_dword(profile, SHADER_DISK_CACHE_MAX_SIZE_SETTING, mb)
    }

    fn create_profile(&self, name: &str) -> Result<Handle> {
        let mut profile = zeroed::<Profile>();
        profile.version = version::<Profile>(1);
        profile.name = *unicode(name);
        let mut handle: Handle = std::ptr::null_mut();
        // SAFETY: live session and versioned `Profile`.
        let status = unsafe { (self.api.create_profile)(self.session, &mut *profile, &mut handle) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_CreateProfile", status));
        }
        Ok(handle)
    }

    fn add_app(&self, profile: Handle, exe: &str) -> Result<()> {
        let mut app = zeroed::<Application>();
        app.version = version::<Application>(1);
        app.app_name = *unicode(exe);
        app.friendly_name = *unicode(exe);
        // SAFETY: live session, valid profile handle, versioned `Application`.
        let status = unsafe { (self.api.create_application)(self.session, profile, &mut *app) };
        if status != OK {
            let call = format!("NvAPI_DRS_CreateApplication({exe})");
            return Err(write_failed(&call, status));
        }
        Ok(())
    }

    fn delete_profile(&self, profile: Handle) -> Result<()> {
        // SAFETY: live session and valid profile handle.
        let status = unsafe { (self.api.delete_profile)(self.session, profile) };
        if status != OK {
            return Err(write_failed("NvAPI_DRS_DeleteProfile", status));
        }
        Ok(())
    }

    fn save(&self) -> Result<()> {
        // SAFETY: live session.
        match unsafe { (self.api.save_settings)(self.session) } {
            OK => Ok(()),
            status => Err(write_failed("NvAPI_DRS_SaveSettings", status)),
        }
    }
}

impl Drop for Drs {
    fn drop(&mut self) {
        // SAFETY: destroys the session created by `Drs::open`.
        unsafe { (self.api.destroy_session)(self.session) };
    }
}

trait DrsBackend {
    type ProfileHandle: Copy + PartialEq;

    fn find_profile(&self, name: &str) -> Result<Option<Self::ProfileHandle>>;
    fn create_profile(&mut self, name: &str) -> Result<Self::ProfileHandle>;
    fn application(&self, exe: &str) -> Result<Option<MatchedApp<Self::ProfileHandle>>>;
    fn profile_name(&self, profile: Self::ProfileHandle) -> Result<String>;
    fn heap(&self, profile: Self::ProfileHandle) -> Result<Option<u32>>;
    fn dxcache_dir(&self, profile: Self::ProfileHandle) -> Result<Option<String>>;
    fn profile_of(&self, exe: &str) -> Result<Option<(Self::ProfileHandle, String)>> {
        self.application(exe)?
            .map(|app| Ok((app.profile, self.profile_name(app.profile)?)))
            .transpose()
    }
    fn add_app(&mut self, profile: Self::ProfileHandle, exe: &str) -> Result<()>;
    fn set_heap(&mut self, profile: Self::ProfileHandle, bytes: u32) -> Result<()>;
    fn set_dxcache_dir(&mut self, profile: Self::ProfileHandle, dir: &str) -> Result<()>;
    fn set_dxcache_cap(&mut self, profile: Self::ProfileHandle, mb: u32) -> Result<()>;
    fn dxcache_cap(&self, profile: Self::ProfileHandle) -> Result<Option<u32>>;
    fn global_dxcache_cap(&self) -> Result<Option<u32>>;
    fn global_or_base_heap(&self) -> Result<Option<u32>>;
    fn ensure_rbar(&mut self, _profile: Self::ProfileHandle) -> bool {
        false
    }
    fn save(&mut self) -> Result<()>;
}

impl DrsBackend for Drs {
    type ProfileHandle = Handle;

    fn find_profile(&self, name: &str) -> Result<Option<Handle>> {
        Drs::find_profile(self, name)
    }

    fn create_profile(&mut self, name: &str) -> Result<Handle> {
        Drs::create_profile(self, name)
    }

    fn application(&self, exe: &str) -> Result<Option<MatchedApp<Handle>>> {
        Drs::application(self, exe)
    }

    fn profile_name(&self, profile: Handle) -> Result<String> {
        Drs::profile_name(self, profile)
    }

    fn heap(&self, profile: Handle) -> Result<Option<u32>> {
        Drs::heap(self, profile)
    }

    fn dxcache_dir(&self, profile: Handle) -> Result<Option<String>> {
        Drs::dxcache_dir(self, profile)
    }

    fn add_app(&mut self, profile: Handle, exe: &str) -> Result<()> {
        Drs::add_app(self, profile, exe)
    }

    fn set_heap(&mut self, profile: Handle, bytes: u32) -> Result<()> {
        Drs::set_heap(self, profile, bytes)
    }

    fn set_dxcache_dir(&mut self, profile: Handle, dir: &str) -> Result<()> {
        Drs::set_dxcache_dir(self, profile, dir)
    }

    fn set_dxcache_cap(&mut self, profile: Handle, mb: u32) -> Result<()> {
        Drs::set_dxcache_cap(self, profile, mb)
    }

    fn dxcache_cap(&self, profile: Handle) -> Result<Option<u32>> {
        Drs::dxcache_cap(self, profile)
    }

    fn global_dxcache_cap(&self) -> Result<Option<u32>> {
        Drs::dxcache_cap(self, Drs::global_profile(self)?)
    }

    fn global_or_base_heap(&self) -> Result<Option<u32>> {
        Drs::global_or_base_heap(self)
    }

    fn ensure_rbar(&mut self, profile: Handle) -> bool {
        Drs::ensure_rbar(self, profile)
    }

    fn save(&mut self) -> Result<()> {
        Drs::save(self)
    }
}

fn apply_rbar_to<B: DrsBackend>(drs: &mut B, profile: B::ProfileHandle) -> bool {
    drs.ensure_rbar(profile)
}

fn apply_options<B: DrsBackend>(
    drs: &mut B,
    profile: B::ProfileHandle,
    opts: &InstallOptions,
) -> Result<()> {
    if let Some(mb) = opts.heap_mb {
        drs.set_heap(profile, bytes_of(mb))?;
        let rbar_changed = apply_rbar_to(drs, profile);
        if rbar_changed {
            tracing::info!(
                rbar_min_gib = RBAR_MIN_SIZE_LIMIT >> 30,
                "NVIDIA DRS: enabled Resizable BAR profile settings alongside shader heap"
            );
        }
    }
    if let Some(ref dir) = opts.dxcache_dir {
        drs.set_dxcache_dir(profile, dir)?;
    }
    if let Some(mb) = opts.dxcache_mb {
        drs.set_dxcache_cap(profile, mb)?;
    }
    Ok(())
}

fn heap_mib(bytes: u32) -> u32 {
    (((bytes as u64) + (1 << 19)) >> 20) as u32
}

fn describe(value: Option<u32>) -> String {
    match value {
        Some(bytes) if bytes % (1 << 20) == 0 => {
            format!("{} MiB (0x{bytes:08X})", bytes >> 20)
        }
        Some(bytes) => {
            let mib = bytes as f64 / (1u64 << 20) as f64;
            let text = format!("{mib:.2}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_owned();
            format!("{text} MiB (0x{bytes:08X})")
        }
        None => "not set (the driver's 512 MiB)".to_owned(),
    }
}

fn describe_dxcache_dir(value: Option<&str>) -> String {
    match value {
        Some(dir) => format!("\"{dir}\""),
        None => "not set (driver default)".to_owned(),
    }
}

fn describe_dxcache_cap(value: Option<u32>, is_global: bool) -> String {
    match value {
        None if is_global => "not set (driver default)".to_owned(),
        None => "not set (inherits global/driver default)".to_owned(),
        Some(SHADER_DISK_CACHE_UNLIMITED) => "Unlimited (0xFFFFFFFF)".to_owned(),
        Some(0) => "Disabled (0 MiB)".to_owned(),
        Some(mb) => format!("{mb} MiB (0x{mb:08X})"),
    }
}

/// NVIDIA driver shader-heap profile classification read once at startup
/// (`W9E-1` / `02-larpcity 390b460b` `#130`), matching `larp_gpu::host::NvHeapTarget`.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeapTarget {
    /// Executable is unassigned or in our own `"Larp (shader heap)"` profile;
    /// carries the shell-quoted invocation path to display in removal advice.
    Ours(Option<String>),
    /// Executable belongs to another program's NVIDIA profile.
    Existing(String),
    /// Driver matched the executable via a full-path rule that differs from its basename.
    ByPath,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartupHeap {
    pub mb: Option<u32>,
    pub target: HeapTarget,
}

/// Formats `exe` for a PowerShell `nv-profile` command (quoted when it contains whitespace).
#[allow(dead_code)]
pub fn format_exe_command(exe: &std::path::Path) -> String {
    let raw = exe.to_string_lossy();
    if raw.chars().any(char::is_whitespace) {
        format!("& \"{raw}\"")
    } else {
        raw.into_owned()
    }
}

fn find_application_or_full<H>(
    exe: &str,
    own_full: Option<&str>,
    mut find: impl FnMut(&str) -> Result<Option<MatchedApp<H>>>,
) -> Result<Option<MatchedApp<H>>> {
    if let Some(app) = find(exe)? {
        return Ok(Some(app));
    }
    if let Some(full) = exe_beside_path(exe, own_full) {
        if let Some(app) = find(&full)? {
            return Ok(Some(app));
        }
        let slash = full.replace('\\', "/");
        if slash != full {
            return find(&slash);
        }
    }
    Ok(None)
}

fn effective_heap_bytes<B: DrsBackend>(
    drs: &B,
    app_profile: Option<B::ProfileHandle>,
) -> Option<u32> {
    if let Some(profile) = app_profile
        && let Ok(Some(bytes)) = drs.heap(profile)
    {
        return Some(bytes);
    }
    drs.global_or_base_heap().ok().flatten()
}

/// Silent read-only startup classification of the running executable's NVIDIA shader heap
/// and profile ownership (`02-larpcity 390b460b` `#130`). Returns `None` on non-NVIDIA hosts
/// or when NvAPI DRS cannot be opened.
#[allow(dead_code)]
pub fn startup_heap(own_exe: Option<&std::path::Path>) -> Option<StartupHeap> {
    let exe_str = own_exe
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| own_path().ok())?;
    let drs = Drs::open().ok()?;
    let (app, same_profile) = effective_application(&exe_str, |key| drs.application(key)).ok()?;
    let (mb, target) = match app {
        Some(app) => {
            let mb = effective_heap_bytes(&drs, Some(app.profile)).map(heap_mib);
            let name = drs.profile_name(app.profile).ok()?;
            let target = if !same_profile {
                HeapTarget::ByPath
            } else if name == PROFILE {
                HeapTarget::Ours(own_exe.map(format_exe_command))
            } else {
                HeapTarget::Existing(name)
            };
            (mb, target)
        }
        None => (
            effective_heap_bytes(&drs, None).map(heap_mib),
            HeapTarget::Ours(own_exe.map(format_exe_command)),
        ),
    };
    Some(StartupHeap { mb, target })
}

/// Silent read-only check for startup advisor / F10 menu: returns
/// `None` if no NVIDIA driver is present (or lookup failed),
/// `Some(None)` if `exe` has no shader heap override (driver default 512 MiB),
/// or `Some(Some(mb))` for the effective MiB size. Accepts full paths (`own_path()`)
/// as well as bare names, retries bare names by full path on `-182` ambiguity,
/// and falls back to the global/base profile when the executable profile has no
/// override (`45-larp-frontier d087873` / LMB v0.5.1).
pub fn query_heap_mb(exe: &str) -> Option<Option<u32>> {
    let key = lookup_name(exe).ok()?;
    let drs = Drs::open().ok()?;
    let own = own_path().ok();
    let app = find_application_or_full(&key, own.as_deref(), |k| drs.application(k)).ok()?;
    let bytes = effective_heap_bytes(&drs, app.map(|a| a.profile));
    Some(bytes.map(heap_mib))
}

fn report_heap(drs: &impl DrsBackend, exe: &str) -> Result<(Option<u32>, bool)> {
    let own = own_path().ok();
    let (app, same_profile) = effective_application(exe, |key| {
        find_application_or_full(key, own.as_deref(), |k| drs.application(k))
    })?;
    let label = if same_profile {
        exe.rsplit('\\').next().unwrap_or(exe)
    } else {
        exe
    };
    let inherited = drs.global_or_base_heap().ok().flatten();
    let bytes = if let Some(app) = app {
        let name = drs.profile_name(app.profile)?;
        let own_bytes = drs.heap(app.profile)?;
        let dir = drs.dxcache_dir(app.profile)?;
        let cap = drs.dxcache_cap(app.profile)?;
        let heap_desc = match (own_bytes, inherited) {
            (Some(b), _) => describe(Some(b)),
            (None, Some(b)) => format!("{} (inherited from global/base profile)", describe(Some(b))),
            (None, None) => describe(None),
        };
        println!(
            "{label}: profile \"{name}\", matched application \"{}\" (lookup \"{exe}\"), shader heap {heap_desc}, dxcache dir {}, dxcache cap {}",
            app.name,
            describe_dxcache_dir(dir.as_deref()),
            describe_dxcache_cap(cap, false),
        );
        own_bytes.or(inherited)
    } else {
        let heap_desc = match inherited {
            Some(b) => format!("{} (inherited from global/base profile)", describe(Some(b))),
            None => describe(None),
        };
        println!(
            "{label}: in no profile, shader heap {heap_desc}, dxcache dir not set (driver default); lookup \"{exe}\""
        );
        inherited
    };
    if !same_profile {
        eprintln!(
            "{label}: full-path profile differs from basename lookup (e.g. NVIDIA App profile). Use `--allow-existing-profile` with `larp nv-profile` to update that path's profile too."
        );
    }
    Ok((bytes.map(heap_mib), same_profile))
}

pub fn status(extra: &[String]) -> Result<()> {
    let names = status_names(&own_path()?, extra)?;
    let drs = Drs::open()?;
    let global = report_global_dxcache(&drs);
    if let Err(error) = &global {
        println!("global NVIDIA shader disk cache: could not be read ({error})");
    }
    let applications = report_each(
        &names,
        |exe| report_heap(&drs, exe).map(drop),
        |row| println!("{row}"),
    );
    global.and(applications)
}

fn report_global_dxcache(drs: &Drs) -> Result<()> {
    let global = drs.global_profile()?;
    let cap = drs.dxcache_cap(global)?;
    let dir = drs.dxcache_dir(global)?;
    if let Some(dir) = dir {
        println!(
            "global NVIDIA shader disk cache: cap {}, dir \"{dir}\"",
            describe_dxcache_cap(cap, true)
        );
    } else {
        println!(
            "global NVIDIA shader disk cache: cap {}",
            describe_dxcache_cap(cap, true)
        );
    }
    Ok(())
}

fn report_each(
    exes: &[String],
    mut report: impl FnMut(&str) -> Result<()>,
    mut emit: impl FnMut(&str),
) -> Result<()> {
    let mut failed = 0usize;
    for exe in exes {
        if let Err(problem) = report(exe) {
            failed += 1;
            emit(&format!("{exe}: could not be read ({problem})"));
        }
    }
    if failed > 0 {
        bail!("{failed} of {} profile queries failed", exes.len());
    }
    Ok(())
}

/// Settings to apply to `PROFILE` and its associated executables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallOptions {
    pub heap_mb: Option<u32>,
    pub dxcache_dir: Option<String>,
    pub dxcache_mb: Option<u32>,
    pub allow_existing_profile: bool,
}

fn validate_install_options(opts: &InstallOptions) -> Result<()> {
    if opts.heap_mb.is_none() && opts.dxcache_dir.is_none() && opts.dxcache_mb.is_none() {
        bail!("nothing to configure: specify at least one of --mb, --isolate-dxcache, --dxcache-dir, or --dxcache-mb");
    }
    if let Some(mb) = opts.heap_mb
        && !SIZES_MB.contains(&mb)
    {
        bail!("--mb {mb}: use 1024 or 2048");
    }
    if let Some(ref dir) = opts.dxcache_dir {
        normalize_dxcache_dir(dir)?;
    }
    if let Some(mb) = opts.dxcache_mb
        && mb != SHADER_DISK_CACHE_UNLIMITED
        && !(MIN_DXCACHE_MB..=MAX_DXCACHE_MB).contains(&mb)
    {
        bail!("--dxcache-mb {mb}: use {MIN_DXCACHE_MB}..={MAX_DXCACHE_MB} or `unlimited`");
    }
    Ok(())
}

fn install_with<B: DrsBackend>(
    drs: &mut B,
    opts: &InstallOptions,
    exes: &[String],
    own_full_path: Option<&str>,
) -> Result<()> {
    validate_install_options(opts)?;

    enum TargetAction<H> {
        AlreadyInOurs,
        Foreign { handle: H, name: String },
        Unassigned,
    }

    // Pre-flight inspect every executable before creating or mutating any profile.
    let mut targets = Vec::with_capacity(exes.len());
    for exe in exes {
        let matched = find_application_or_full(exe, own_full_path, |k| drs.application(k))?
            .map(|app| Ok::<_, anyhow::Error>((app.profile, drs.profile_name(app.profile)?)))
            .transpose()?;
        let action = match matched {
            Some((_, name)) if name == PROFILE => TargetAction::AlreadyInOurs,
            Some((handle, name)) => {
                if !opts.allow_existing_profile {
                    bail!(
                        "{exe} already belongs to existing NVIDIA profile \"{name}\"; refusing to modify a non-LARP profile because changes can affect other applications sharing it and `larp nv-profile --remove` will not undo them. Pass `--allow-existing-profile` to opt in, or reassign the executable in NVIDIA Profile Inspector."
                    );
                }
                TargetAction::Foreign { handle, name }
            }
            None => TargetAction::Unassigned,
        };
        targets.push((exe.as_str(), action));
    }

    // Also pre-flight inspect our own full executable path (`09-darner` `870b08c6`):
    // NVIDIA App creates full-path entries that override basename entries at launch.
    let full_path_foreign = if let Some(path) = own_full_path {
        match drs.profile_of(path)? {
            Some((_, name)) if name == PROFILE => None,
            Some((handle, name)) => {
                if !opts.allow_existing_profile {
                    bail!(
                        "{path} already belongs to existing NVIDIA profile \"{name}\" (which overrides basename entries at launch); pass `--allow-existing-profile` to apply settings there too, or remove the override in NVIDIA Profile Inspector."
                    );
                }
                Some((path, handle, name))
            }
            None => None,
        }
    } else {
        None
    };

    let ours = match drs.find_profile(PROFILE)? {
        Some(handle) => handle,
        None => drs.create_profile(PROFILE)?,
    };
    apply_options(drs, ours, opts)?;
    let mut applied = vec![ours];
    for (exe, action) in targets {
        match action {
            TargetAction::AlreadyInOurs => println!("{exe}: already in \"{PROFILE}\""),
            TargetAction::Foreign { handle, name } => {
                if !applied.contains(&handle) {
                    apply_options(drs, handle, opts)?;
                    applied.push(handle);
                }
                println!(
                    "warning: {exe}: applied settings to existing non-LARP profile \"{name}\" because `--allow-existing-profile` was set (`larp nv-profile --remove` will not undo changes to \"{name}\")"
                );
            }
            TargetAction::Unassigned => {
                drs.add_app(ours, exe)?;
                println!("{exe}: added to \"{PROFILE}\"");
            }
        }
    }
    if let Some((path, handle, name)) = full_path_foreign
        && !applied.contains(&handle)
    {
        apply_options(drs, handle, opts)?;
        println!(
            "warning: {path}: applied settings to full-path profile \"{name}\" (used by the driver over basenames; `larp nv-profile --remove` will not undo changes to \"{name}\")"
        );
    }
    drs.save()?;
    let mut parts = Vec::new();
    if let Some(mb) = opts.heap_mb {
        parts.push(format!("shader heap {mb} MiB"));
    }
    if let Some(ref dir) = opts.dxcache_dir {
        parts.push(format!("DXCache dir \"{dir}\""));
    }
    if let Some(mb) = opts.dxcache_mb {
        parts.push(format!("DXCache cap {}", describe_dxcache_cap(Some(mb), false)));
    }
    println!(
        "{} set. Start the game again for changes to apply; `larp nv-profile --remove` takes \"{PROFILE}\" away.",
        parts.join(", ")
    );
    if opts.dxcache_dir.is_some() && opts.dxcache_mb.is_none() {
        let effective_cap = drs
            .dxcache_cap(ours)
            .context("LARP profile cap")
            .and_then(|cap| match cap {
                Some(_) => Ok(cap),
                None => drs.global_dxcache_cap().context("global cap"),
            });
        match effective_cap {
            Ok(Some(mb)) if mb < 10240 => println!(
                "tip: effective DXCache cap is {mb} MiB (< 10240 MiB); consider adding `--dxcache-mb 16384` or `--dxcache-mb unlimited` to prevent eviction"
            ),
            Err(error) => eprintln!(
                "warning: could not read the effective DXCache cap after saving NVIDIA profile settings ({error:#})"
            ),
            _ => {}
        }
    }
    Ok(())
}

fn strip_dxcache_for_preset(opts: &InstallOptions, preset_cache_set: bool) -> (InstallOptions, bool) {
    if !preset_cache_set {
        return (opts.clone(), false);
    }
    let stripped = opts.dxcache_dir.is_some() || opts.dxcache_mb.is_some();
    let mut effective = opts.clone();
    effective.dxcache_dir = None;
    effective.dxcache_mb = None;
    (effective, stripped)
}

fn remove_refusal(cache_dir: Option<&OsStr>, force: bool) -> Option<String> {
    let preset = cache_dir.filter(|v| !v.is_empty())?;
    (!force).then(|| {
        format!(
            "LARP_CACHE_DIR is set ({}), so this run belongs to a preset cache; removing the profile \"{PROFILE}\" \
             would change the driver settings every run of this executable uses. Pass --force to remove it anyway",
            preset.to_string_lossy()
        )
    })
}

pub fn install(opts: &InstallOptions, exes: &[String]) -> Result<()> {
    validate_install_options(opts)?;
    let preset_set = std::env::var_os("LARP_CACHE_DIR").is_some_and(|v| !v.is_empty());
    let (effective, stripped) = strip_dxcache_for_preset(opts, preset_set);
    if stripped {
        println!("NVIDIA DXCache: left as it is (LARP_CACHE_DIR is set)");
    }
    if effective.heap_mb.is_none() && effective.dxcache_dir.is_none() && effective.dxcache_mb.is_none() {
        return Ok(());
    }
    let mut drs = Drs::open()?;
    let own = own_path().ok();
    install_with(&mut drs, &effective, exes, own.as_deref())
}

#[allow(dead_code)]
pub fn remove() -> Result<()> {
    remove_with_force(false)
}

pub fn remove_with_force(force: bool) -> Result<()> {
    if let Some(refusal) = remove_refusal(std::env::var_os("LARP_CACHE_DIR").as_deref(), force) {
        bail!(refusal);
    }
    let drs = Drs::open()?;
    match drs.find_profile(PROFILE)? {
        Some(handle) => {
            drs.delete_profile(handle)?;
            drs.save()?;
            println!(
                "removed the profile \"{PROFILE}\"; the driver's own settings apply again"
            );
        }
        None => println!("there is no profile \"{PROFILE}\": nothing to remove"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permission_errors_suggest_elevation() {
        for status in [INVALID_USER_PRIVILEGE, ACCESS_DENIED] {
            let error = write_failed("NvAPI_DRS_SaveSettings", status).to_string();
            assert!(error.contains("administrator prompt"));
            assert!(error.contains(&status.to_string()));
        }
    }

    #[test]
    fn status_distinguishes_full_paths_and_bare_names() {
        let own = r"C:\Games\larp.exe";
        let extra = [r"D:\Games\larp.exe".to_owned(), "larp.exe".to_owned()];
        assert_eq!(
            status_names(own, &extra).unwrap(),
            [own, r"D:\Games\larp.exe", "larp.exe"]
        );
        assert_eq!(exe_names(Some(own), &extra), ["ButterCream.exe", "larp.exe"]);
    }

    #[test]
    fn driver_keys_strip_verbatim_prefixes_and_validate() {
        for (input, expected) in [
            (r"\\?\C:\Games ü\larp.exe", r"C:\Games ü\larp.exe"),
            ("C:/Games ü/larp.exe", r"C:\Games ü\larp.exe"),
            (r"\\?\UNC\server\share\larp.exe", r"\\server\share\larp.exe"),
            ("runner", "runner.exe"),
        ] {
            assert_eq!(lookup_name(input).unwrap(), expected);
        }
        for invalid in [
            r"C:larp.exe",
            r"\Games\larp.exe",
            r"\\.\pipe\larp",
            r"\\?\C:\Games.\larp.exe",
            "foo\0bar.exe",
        ] {
            assert!(lookup_name(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn dxcache_dir_and_cap_validation() {
        assert_eq!(
            normalize_dxcache_dir(r"C:\larp-cache\nv-dxcache\").unwrap(),
            (r"C:\larp-cache\nv-dxcache".to_owned(), 'C')
        );
        for bad in ["", r"%LOCALAPPDATA%\nv", r"\\server\share\nv", r"C:\", r"C:\a\..\b"] {
            assert!(normalize_dxcache_dir(bad).is_err(), "{bad:?}");
        }
        assert_eq!(parse_dxcache_mb("unlimited"), Ok(SHADER_DISK_CACHE_UNLIMITED));
        assert_eq!(parse_dxcache_mb("16384"), Ok(16384));
        assert!(parse_dxcache_mb("0").is_err());
        assert!(parse_dxcache_mb("1024").is_err());
    }

    #[test]
    fn wstring_round_trip() {
        let mut buf = [0xAAu8; 4100];
        let sample = r"C:\Cache\nv-dxcache";
        encode_wstring(sample, &mut buf).unwrap();
        assert_eq!(decode_wstring(&buf).as_deref(), Some(sample));
        assert!(encode_wstring("a\0b", &mut buf).is_err());
    }

    #[test]
    fn startup_heap_command_quotes_paths_with_spaces() {
        assert_eq!(format_exe_command(std::path::Path::new(r"C:\larp\larp.exe")), r"C:\larp\larp.exe");
        assert_eq!(
            format_exe_command(std::path::Path::new(r"C:\My Games\ButterCream\larp.exe")),
            r#"& "C:\My Games\ButterCream\larp.exe""#
        );
    }

    #[test]
    fn preset_cache_strips_dxcache_edits_and_guards_remove() {
        let opts = InstallOptions {
            heap_mb: Some(2048),
            dxcache_dir: Some(r"C:\Cache\nv".to_owned()),
            dxcache_mb: Some(16384),
            allow_existing_profile: false,
        };
        let (unchanged, stripped) = strip_dxcache_for_preset(&opts, false);
        assert!(!stripped);
        assert_eq!(unchanged, opts);

        let (kept, stripped) = strip_dxcache_for_preset(&opts, true);
        assert!(stripped);
        assert_eq!(kept.heap_mb, Some(2048));
        assert_eq!(kept.dxcache_dir, None);
        assert_eq!(kept.dxcache_mb, None);

        assert!(remove_refusal(None, false).is_none());
        assert!(remove_refusal(Some(OsStr::new("")), false).is_none());
        assert!(remove_refusal(Some(OsStr::new(r"D:\bench\cache")), true).is_none());
        let msg = remove_refusal(Some(OsStr::new(r"D:\bench\cache")), false).unwrap();
        assert!(msg.contains("LARP_CACHE_DIR"));
        assert!(msg.contains("--force"));
    }

    #[test]
    fn ambiguous_bare_name_falls_back_to_full_path_and_base_heap() {
        let found = find_application_or_full("larp.exe", Some(r"C:\Games\larp.exe"), |key| {
            if key == r"C:\Games\larp.exe" {
                Ok(Some(MatchedApp { profile: 7u32, name: key.to_owned() }))
            } else {
                Ok(None)
            }
        })
        .unwrap()
        .unwrap();
        assert_eq!(found.profile, 7);

        let slash = find_application_or_full("larp.exe", Some(r"C:\Games\larp.exe"), |key| {
            if key == "C:/Games/larp.exe" {
                Ok(Some(MatchedApp { profile: 9u32, name: key.to_owned() }))
            } else {
                Ok(None)
            }
        })
        .unwrap()
        .unwrap();
        assert_eq!(slash.profile, 9);
    }

    #[test]
    fn binary_u64_round_trip_and_short_length_rejected() {
        let mut buf = [0xAAu8; 4100];
        encode_binary_u64(RBAR_MIN_SIZE_LIMIT, &mut buf);
        assert_eq!(u32::from_le_bytes(buf[..4].try_into().unwrap()), 8);
        assert_eq!(decode_binary_u64(&buf), Some(RBAR_MIN_SIZE_LIMIT));
        buf[..4].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(decode_binary_u64(&buf), None);
        let large = 4u64 << 30;
        encode_binary_u64(large, &mut buf);
        assert_eq!(decode_binary_u64(&buf), Some(large));
    }

    #[test]
    fn apply_options_enables_rbar_only_when_configuring_shader_heap() {
        #[derive(Default)]
        struct FakeDrs {
            heap: Option<u32>,
            rbar_calls: u32,
        }
        impl DrsBackend for FakeDrs {
            type ProfileHandle = u32;
            fn find_profile(&self, _: &str) -> Result<Option<u32>> { Ok(Some(1)) }
            fn create_profile(&mut self, _: &str) -> Result<u32> { Ok(1) }
            fn application(&self, _: &str) -> Result<Option<MatchedApp<u32>>> { Ok(None) }
            fn profile_name(&self, _: u32) -> Result<String> { Ok(PROFILE.into()) }
            fn heap(&self, _: u32) -> Result<Option<u32>> { Ok(self.heap) }
            fn dxcache_dir(&self, _: u32) -> Result<Option<String>> { Ok(None) }
            fn add_app(&mut self, _: u32, _: &str) -> Result<()> { Ok(()) }
            fn set_heap(&mut self, _: u32, bytes: u32) -> Result<()> { self.heap = Some(bytes); Ok(()) }
            fn set_dxcache_dir(&mut self, _: u32, _: &str) -> Result<()> { Ok(()) }
            fn set_dxcache_cap(&mut self, _: u32, _: u32) -> Result<()> { Ok(()) }
            fn dxcache_cap(&self, _: u32) -> Result<Option<u32>> { Ok(None) }
            fn global_dxcache_cap(&self) -> Result<Option<u32>> { Ok(None) }
            fn global_or_base_heap(&self) -> Result<Option<u32>> { Ok(None) }
            fn ensure_rbar(&mut self, _: u32) -> bool { self.rbar_calls += 1; true }
            fn save(&mut self) -> Result<()> { Ok(()) }
        }
        let mut fake = FakeDrs::default();
        let cache_only = InstallOptions {
            heap_mb: None,
            dxcache_dir: Some(r"C:\Cache\nv".to_owned()),
            dxcache_mb: None,
            allow_existing_profile: false,
        };
        apply_options(&mut fake, 1, &cache_only).unwrap();
        assert_eq!(fake.rbar_calls, 0);

        let with_heap = InstallOptions {
            heap_mb: Some(1024),
            dxcache_dir: None,
            dxcache_mb: None,
            allow_existing_profile: false,
        };
        apply_options(&mut fake, 1, &with_heap).unwrap();
        assert_eq!(fake.heap, Some(bytes_of(1024)));
        assert_eq!(fake.rbar_calls, 1);
    }

    #[test]
    fn drs_session_lock_serializes_threads_and_recovers_from_poison() {
        use std::sync::mpsc;
        use std::time::Duration;

        let guard = acquire_session_lock();
        let (entered_tx, entered_rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let _g = acquire_session_lock();
            entered_tx.send(()).unwrap();
        });
        assert!(
            entered_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "second thread must wait while ONE_SESSION is held"
        );
        drop(guard);
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        waiter.join().unwrap();

        let _ = std::panic::catch_unwind(|| {
            let _poison = acquire_session_lock();
            panic!("intentional poison check");
        });
        let recovered = acquire_session_lock();
        drop(recovered);
    }
}
