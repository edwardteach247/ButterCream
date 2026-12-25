//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
}

/// The `SizeOfImage` of the image mapped at `base`.
pub(crate) fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// Resolves an export by name or ordinal (`< 0x10000`) directly from a mapped
/// PE32+ image's `IMAGE_EXPORT_DIRECTORY` in memory, without requiring the image
/// to be registered in `PEB->Ldr` (essential for `V3-2.4` `2 MiB MEM_LARGE_PAGES`
/// manually mapped title images where Win32 `GetProcAddress` returns `NULL`).
///
/// # Safety
/// `base` must point to a readable mapped PE32+ image header + export directory,
/// and if `symbol as usize >= 0x10000`, `symbol` must point to a NUL-terminated
/// ASCII export name.
pub unsafe fn resolve_image_export(base: usize, symbol: *const u8) -> Option<usize> {
    if base == 0 || symbol.is_null() {
        return None;
    }
    let img = base as *const u8;
    // SAFETY: caller guarantees `base` is a readable mapped PE image.
    unsafe {
        if *img != b'M' || *img.add(1) != b'Z' {
            return None;
        }
        let e_lfanew = (img.add(0x3C) as *const u32).read_unaligned() as usize;
        let nt = img.add(e_lfanew);
        if (nt as *const u32).read_unaligned() != 0x0000_4550 {
            return None;
        }
        let opt = nt.add(24);
        if (opt as *const u16).read_unaligned() != 0x20B {
            return None;
        }
        let img_size = (opt.add(56) as *const u32).read_unaligned() as usize;
        let num_dirs = (opt.add(108) as *const u32).read_unaligned();
        if num_dirs == 0 || img_size < 0x1000 {
            return None;
        }
        let exp_rva = (opt.add(112) as *const u32).read_unaligned() as usize;
        let exp_size = (opt.add(116) as *const u32).read_unaligned() as usize;
        if exp_rva == 0 || exp_size < 40 || exp_rva.saturating_add(40) > img_size {
            return None;
        }
        let exp = img.add(exp_rva);
        let ordinal_base = (exp.add(0x10) as *const u32).read_unaligned();
        let num_funcs = (exp.add(0x14) as *const u32).read_unaligned() as usize;
        let num_names = (exp.add(0x18) as *const u32).read_unaligned() as usize;
        let funcs_rva = (exp.add(0x1C) as *const u32).read_unaligned() as usize;
        let names_rva = (exp.add(0x20) as *const u32).read_unaligned() as usize;
        let ords_rva = (exp.add(0x24) as *const u32).read_unaligned() as usize;

        if num_funcs == 0 || funcs_rva.saturating_add(num_funcs.saturating_mul(4)) > img_size {
            return None;
        }
        let funcs = img.add(funcs_rva) as *const u32;
        let func_idx = if (symbol as usize) < 0x1_0000 {
            let ord = symbol as u32;
            ord.checked_sub(ordinal_base)? as usize
        } else {
            if num_names == 0
                || names_rva.saturating_add(num_names.saturating_mul(4)) > img_size
                || ords_rva.saturating_add(num_names.saturating_mul(2)) > img_size
            {
                return None;
            }
            let target = std::ffi::CStr::from_ptr(symbol.cast()).to_bytes();
            let names = img.add(names_rva) as *const u32;
            let ords = img.add(ords_rva) as *const u16;
            let mut found = None;
            for i in 0..num_names {
                let name_rva = names.add(i).read_unaligned() as usize;
                if name_rva == 0 || name_rva >= img_size {
                    continue;
                }
                let cand = std::ffi::CStr::from_ptr(img.add(name_rva).cast()).to_bytes();
                if cand == target {
                    found = Some(usize::from(ords.add(i).read_unaligned()));
                    break;
                }
            }
            found?
        };
        if func_idx >= num_funcs {
            return None;
        }
        let fn_rva = funcs.add(func_idx).read_unaligned() as usize;
        if fn_rva == 0 || fn_rva >= img_size {
            return None;
        }
        // Forwarded export string inside the export directory: let Win32 handle it.
        if fn_rva >= exp_rva && fn_rva < exp_rva.saturating_add(exp_size) {
            return None;
        }
        Some(base + fn_rva)
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
}

impl Title {
    /// Id, store id and storage quota from the manifest (zero or empty
    /// where it has none); the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        let elements = elements(text);
        let get = |path: &str| {
            elements
                .iter()
                .find(|(p, _)| p == path)
                .map(|(_, text)| text.as_str())
        };
        // The manifest may spell the id with a `0x` prefix or with spaces
        // inside it (`0x0000 1234`); both used to fail the parse and the
        // title silently became id 0.
        let id = get("Game/TitleId").and_then(|v| {
            let digits: String = v.chars().filter(|c| !c.is_whitespace()).collect();
            let digits = digits
                .strip_prefix("0x")
                .or_else(|| digits.strip_prefix("0X"))
                .unwrap_or(&digits);
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            u32::from_str_radix(digits, 16).ok()
        });
        let storage_mb = get("Game/PersistentLocalStorage/SizeMB").and_then(|v| v.parse().ok());
        Title {
            id: id.unwrap_or(0),
            store_id: get("Game/StoreId").unwrap_or_default().to_owned(),
            storage: PathBuf::new(),
            // Saturating: `SizeMB * 1 MiB` wraps in u64 once SizeMB >= 2^44
            // (for example 2^44 wraps to 0). Clamp overflowing manifests to
            // the largest MiB-aligned value below u64::MAX.
            storage_bytes: storage_mb
                .unwrap_or(0_u64)
                .checked_mul(1_u64 << 20)
                .unwrap_or(u64::MAX & !((1_u64 << 20) - 1)),
        }
    }

    /// Where game saves live: `LARP_SAVES_DIR` when set (for sharing saves
    /// across multiple builds), otherwise `saves` next to persistent local
    /// storage under the data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        let env_dir = std::env::var("LARP_SAVES_DIR").ok();
        saves_path(&self.storage, env_dir.as_deref())
    }

    /// The layer's settings file for the title (`crate::settings`): beside
    /// the saves.
    pub fn settings_file(&self) -> PathBuf {
        self.storage.with_file_name("settings.ini")
    }

    /// Offline achievement progress file (`crate::achievements`): beside `settings.ini`.
    pub fn achievements_file(&self) -> PathBuf {
        self.storage.with_file_name(crate::achievements::FILE)
    }
}

/// Each element of an XML text as its path from the root (`Game/TitleId`)
/// and its trimmed text up to the first child, the predefined entities
/// decoded; comments, CDATA sections, declarations and attributes are
/// skipped.
fn elements(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut path: Vec<&str> = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('<') {
        rest = &rest[open..];
        let end = if rest.starts_with("<!--") {
            rest.find("-->").map(|e| e + 3)
        } else if rest.starts_with("<![CDATA[") {
            rest.find("]]>").map(|e| e + 3)
        } else {
            rest.find('>').map(|e| e + 1)
        };
        let Some(end) = end else { break };
        let tag = &rest[1..end - 1];
        rest = &rest[end..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            if let Some(at) = path.iter().rposition(|n| *n == name.trim()) {
                path.truncate(at);
            }
            continue;
        }
        let closed = tag.ends_with('/');
        let name = tag
            .trim_end_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("");
        path.push(name);
        let body = rest[..rest.find('<').unwrap_or(rest.len())].trim();
        let body = [("&lt;", "<"), ("&gt;", ">"), ("&quot;", "\""), ("&apos;", "'"), ("&amp;", "&")]
            .iter()
            .fold(body.to_owned(), |b, (entity, c)| b.replace(entity, c));
        out.push((path.join("/"), body));
        if closed {
            path.pop();
        }
    }
    out
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

pub fn set_title(title: Title) {
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

/// Gives the process the console's millisecond timers and opts it out of
/// Windows background power throttling (EcoQoS). Titles pace themselves with
/// short waits (the title's audio mixer sleeps about 4 ms per 5.3 ms block)
/// and cannot tune the timer on the console; a desktop process waits in
/// 15.6 ms ticks unless it asks for finer ones, and Windows 11 drops both the
/// timer resolution and CPU execution speed (EcoQoS) while the window is
/// unfocused or occluded (e.g. Alt-Tabbed behind a browser during pipeline
/// compilation) unless the process explicitly opts out. Process-wide, for the
/// Opts this process out of Windows 11 EcoQoS execution-speed throttling and
/// timer-resolution throttling in a single `SetProcessInformation` call so a
/// second call cannot clobber `EXECUTION_SPEED` back to Windows default, with a
/// Win10 fallback to `EXECUTION_SPEED` alone (`FN2-P0.6`, `121-cointosser` /
/// `09-darner`). Respects `LARP_ECOQOS=1` to keep EcoQoS.
///
/// Returns `(applied_control_mask, queried_control_and_state)` for Stage 0
/// logging and unit tests.
pub fn disable_power_throttling() -> (u32, Option<(u32, u32)>) {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };

    static LOGGED: OnceLock<()> = OnceLock::new();
    let keep_ecoqos = std::env::var("LARP_ECOQOS").ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    });
    if keep_ecoqos {
        LOGGED.get_or_init(|| {
            tracing::info!(
                power_throttling_mask = "0x0",
                kept_ecoqos = true,
                "process power throttling: kept default (LARP_ECOQOS=1)"
            );
        });
        return (0, None);
    }

    const SPEED: u32 = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    const BOTH: u32 = SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
    let mut applied = 0u32;
    // Both flags MUST be passed together: each `SetProcessInformation` call
    // replaces the full `ControlMask`, reverting any omitted bit to Windows
    // default. Win10 rejects `IGNORE_TIMER_RESOLUTION`, so fall back to `SPEED`.
    for mask in [BOTH, SPEED] {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: mask,
            StateMask: 0,
        };
        // SAFETY: plain process setting; `state` outlives the call.
        let ok = unsafe {
            SetProcessInformation(
                GetCurrentProcess(),
                ProcessPowerThrottling,
                (&raw const state).cast(),
                size_of_val(&state) as u32,
            )
        };
        if ok != 0 {
            applied = mask;
            break;
        }
    }

    let mut queried = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: 0,
        StateMask: 0,
    };
    // SAFETY: queries this process's power throttling state into a sized buffer.
    let got = unsafe {
        GetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw mut queried).cast(),
            size_of_val(&queried) as u32,
        )
    };
    let readback = (got != 0).then_some((queried.ControlMask, queried.StateMask));
    LOGGED.get_or_init(|| {
        tracing::info!(
            power_throttling_mask = format_args!("{applied:#x}"),
            queried_control = format_args!("{:#x}", readback.map_or(0, |r| r.0)),
            queried_state = format_args!("{:#x}", readback.map_or(0, |r| r.1)),
            queried_ok = readback.is_some(),
            "process power throttling: EcoQoS disabled (LARP_ECOQOS=1 keeps EcoQoS)"
        );
    });
    (applied, readback)
}

/// whole run.
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{
        ABOVE_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass,
    };
    // Raise process priority to ABOVE_NORMAL so background desktop apps cannot
    // preempt frame-pacing / recording threads (`LARP_PROCESS_PRIORITY=normal|0` opts out).
    let keep_normal = std::env::var("LARP_PROCESS_PRIORITY").ok().is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "normal" | "off" | "false")
    });
    if !keep_normal {
        // SAFETY: raises the current process's base priority class.
        unsafe {
            SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
        }
    }
    let _ = disable_power_throttling();
    // SAFETY: process-wide timer resolution request (Wave B.1 / Wall V2-6: request
    // 0.5 ms `NtSetTimerResolution(5000)` alongside `timeBeginPeriod(1)` so hot RAGE
    // `Sleep(1)` polling loops don't overshoot to 1.5–1.8 ms).
    unsafe {
        timeBeginPeriod(1);
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        let ntdll = GetModuleHandleW(windows_sys::core::w!("ntdll.dll"));
        if !ntdll.is_null()
            && let Some(proc) = GetProcAddress(ntdll, c"NtSetTimerResolution".as_ptr().cast::<u8>())
        {
            type NtSetTimerResolution = unsafe extern "system" fn(u32, u8, *mut u32) -> i32;
            let set_res: NtSetTimerResolution = std::mem::transmute(proc);
            let mut actual: u32 = 0;
            let status = set_res(5000, 1, &mut actual);
            if status == 0 {
                tracing::info!(
                    requested_100ns = 5000,
                    actual_100ns = actual,
                    "timer resolution: 0.5 ms NtSetTimerResolution active"
                );
            }
        }
    }
}

fn saves_path(storage: &std::path::Path, env_override: Option<&str>) -> PathBuf {
    if let Some(dir) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        PathBuf::from(dir)
    } else {
        storage.with_file_name("saves")
    }
}

#[cfg(test)]
mod saves_path_tests {
    use super::saves_path;
    use std::path::{Path, PathBuf};

    #[test]
    fn saves_path_honors_override_or_falls_back_beside_storage() {
        let storage = Path::new(r"C:\data\7952987A\storage");
        assert_eq!(saves_path(storage, None), PathBuf::from(r"C:\data\7952987A\saves"));
        assert_eq!(saves_path(storage, Some("   ")), PathBuf::from(r"C:\data\7952987A\saves"));
        assert_eq!(
            saves_path(storage, Some(r"D:\shared-saves")),
            PathBuf::from(r"D:\shared-saves")
        );
    }
}

#[cfg(test)]
mod title_manifest_tests {
    use super::*;

    #[test]
    fn a_prefixed_or_spaced_title_id_is_the_id_it_names() {
        let prefixed = Title::from_manifest("<Game><TitleId>0x00001234</TitleId></Game>");
        assert_eq!(prefixed.id, 0x1234);
        assert_eq!(format!("{:08X}", prefixed.id), "00001234");
        assert_eq!(Title::from_manifest("<Game><TitleId>0x0000 1234</TitleId></Game>").id, 0x1234);
        assert_eq!(Title::from_manifest("<Game><TitleId>0X00001234</TitleId></Game>").id, 0x1234);
        assert_eq!(Title::from_manifest("<Game><TitleId>00001234</TitleId></Game>").id, 0x1234);
        assert_eq!(Title::from_manifest("<Game><TitleId>not hex</TitleId></Game>").id, 0);
        // `from_str_radix` accepts a leading sign; a title id has none (#2078).
        assert_eq!(Title::from_manifest("<Game><TitleId>+1F</TitleId></Game>").id, 0);
        assert_eq!(Title::from_manifest("<Game><TitleId>0x+1F</TitleId></Game>").id, 0);
        assert_eq!(Title::from_manifest("<Game><TitleId>+</TitleId></Game>").id, 0);
    }

    #[test]
    fn from_manifest_storage_mb_overflow_saturates() {
        const MAX_ALIGNED: u64 = 18_446_744_073_708_503_040;
        assert_eq!(
            Title::from_manifest("<Game><PersistentLocalStorage><SizeMB>2048</SizeMB></PersistentLocalStorage></Game>").storage_bytes,
            2048 * (1_u64 << 20)
        );
        assert_eq!(Title::from_manifest("<Game></Game>").storage_bytes, 0);
        for mb in [17_592_186_044_415_u64, 17_592_186_044_416, 17_592_186_044_417, u64::MAX] {
            let xml = format!("<Game><PersistentLocalStorage><SizeMB>{mb}</SizeMB></PersistentLocalStorage></Game>");
            assert_eq!(Title::from_manifest(&xml).storage_bytes, MAX_ALIGNED);
        }
    }

    #[test]
    fn power_throttling_disables_execution_speed_without_self_clobber() {
        use windows_sys::Win32::System::Threading::PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        if std::env::var("LARP_ECOQOS").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        }) {
            return;
        }
        let (applied, readback) = disable_power_throttling();
        if let Some((control, state)) = readback {
            assert_ne!(
                control & PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
                0,
                "EXECUTION_SPEED was clobbered back to Windows default (applied={applied:#x}, control={control:#x}, state={state:#x})"
            );
            assert_eq!(state, 0, "process must not be EcoQoS-throttled");
        }
    }
}
