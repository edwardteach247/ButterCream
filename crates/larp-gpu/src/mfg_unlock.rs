//! Built-in Multi-Frame Generation (MFG) unlocker for RTX 40 (`Ada`) cards
//! (`LARP_DLSSG_UNLOCK`, **off by default**).
//!
//! Combines `dashdogy/MFG-Unlocker` (MIT) with `57-larp-more-better` (`af6892c`,
//! #101, GPL-3.0-or-later) hardening:
//! - Detects NVIDIA GPU architecture via DXGI (`VendorId == 0x10DE`), overridable
//!   with the actual host device LUID via [`set_device_adapter`].
//! - **Ada-only guard:** strictly refuses to patch on `Blackwell` (RTX 50 supports
//!   up to 6× natively), `AmpereTuring`, or non-NVIDIA GPUs, and stands aside when
//!   external `MFGUnlocker.dll` is loaded ([`crate::mfg_unlocker::loaded`]).
//! - Scans all loaded `nvngx_dlssg*.dll` and NVIDIA OTA
//!   `\models\{dlssg,dlss_g}\*.bin` modules using bounds-checked PE64 headers and
//!   `VirtualQuery` readability checks.
//! - Matches the 13-byte `ngx_mfg_gate` (`test dl, dl; jz +disp32; mov esi, 3|5`)
//!   with flexible forward `disp32` (`0x10..=0x400`), enforcing uniqueness, branch
//!   target `cmp r8d, 1`, valid `RtlLookupFunctionEntry` SEH entries for both the
//!   gate and target end byte in the same image, and `PAGE_EXECUTE_READ` protection.
//! - Patches strictly with `PAGE_EXECUTE_WRITECOPY` (never `PAGE_EXECUTE_READWRITE`)
//!   via an aligned `AtomicU16` `SeqCst` store (or `write_unaligned` when odd) and
//!   `FlushInstructionCache`, restoring the original `[0x0f, 0x84]` if toggled off.
//! - Holds the safe maximum at `1` generated frame (`2×`) if the newest loaded
//!   310+ provider lacks the gate or fails validation so NGX cannot freeze.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, Ordering};

use windows_sys::Win32::Foundation::HMODULE;

/// NVIDIA GPU architecture class used for MFG unlocker policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Blackwell,
    Ada,
    AmpereTuring,
    Other,
}

impl Arch {
    const fn to_u8(self) -> u8 {
        match self {
            Arch::Blackwell => 0,
            Arch::Ada => 1,
            Arch::AmpereTuring => 2,
            Arch::Other => 3,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Arch::Blackwell),
            1 => Some(Arch::Ada),
            2 => Some(Arch::AmpereTuring),
            3 => Some(Arch::Other),
            _ => None,
        }
    }
}

const ARCH_UNSET: u8 = u8::MAX;
const IMAGE_DOS_SIGNATURE: u16 = 0x5A4D;
const IMAGE_NT_SIGNATURE: u32 = 0x0000_4550;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_NT_OPTIONAL_HDR64_MAGIC: u16 = 0x020B;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;

/// 13-byte `ngx_mfg_gate` signature in `nvngx_dlssg*.dll` / OTA `.bin` (310.1+):
/// `test dl, dl; jz +disp32; mov esi, <3|5>`.
const GATE_SIG_HEAD: [u8; 2] = [0x84, 0xd2];
const GATE_ORIG_JCC: [u8; 2] = [0x0f, 0x84];
const GATE_PATCHED_JMP: [u8; 2] = [0xeb, 0x04];
const GATE_TARGET_CMP_R8D_1: [u8; 4] = [0x41, 0x83, 0xf8, 0x01];
const GATE_DISP32_MIN: i32 = 0x10;
const GATE_DISP32_MAX: i32 = 0x400;
const MFG_FAMILY_MAJOR: u16 = 310;

/// 0 not read yet, 1 off, 2 on. Strictly **off by default** unless `LARP_DLSSG_UNLOCK`
/// is truthy or F10 calls [`set(true)`].
static ASKED: AtomicU8 = AtomicU8::new(0);
static ARCH: AtomicU8 = AtomicU8::new(ARCH_UNSET);
static GATE_PATCHED: AtomicBool = AtomicBool::new(false);
static GATE_MISSING: AtomicBool = AtomicBool::new(false);
static GATE_REJECTED: AtomicBool = AtomicBool::new(false);
static GATE_MAX_GENERATED: AtomicU32 = AtomicU32::new(5);

const CLAMP_UNTRIED: u8 = 0;
const CLAMP_LIFTED: u8 = 1;
const CLAMP_REFUSED: u8 = 2;
static CLAMP: AtomicU8 = AtomicU8::new(CLAMP_UNTRIED);

/// `mov edx, imm32` (1, 3 or 5), `cmp ecx, edx`, `cmovb edx, ecx`.
const CLAMP_PATTERN_SIZE: usize = 10;
const CLAMP_AT: usize = 7;
const CLAMP_ORIGINAL: [u8; 3] = [0x0f, 0x42, 0xd1];
const CLAMP_NOPS: [u8; 3] = [0x90, 0x90, 0x90];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PatchedSite {
    base: usize,
    at: usize,
}

#[derive(Default)]
struct State {
    /// Already-inspected provider modules: `(base, version, verdict)`.
    inspected: Vec<(usize, Option<[u16; 4]>, ProviderVerdict)>,
    /// Sites patched by this process (for safe restoration when toggled off).
    patched_sites: Vec<PatchedSite>,
}

static STATE: Mutex<State> = Mutex::new(State {
    inspected: Vec::new(),
    patched_sites: Vec::new(),
});

/// Whether the unlock is asked for: `LARP_DLSSG_UNLOCK` (`1|on|true|yes`, default OFF)
/// at start, or F10's option ([`set`]).
pub fn on() -> bool {
    match ASKED.load(Ordering::Acquire) {
        0 => {
            let on = std::env::var("LARP_DLSSG_UNLOCK")
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"));
            let _ = ASKED.compare_exchange(0, if on { 2 } else { 1 }, Ordering::AcqRel, Ordering::Acquire);
            ASKED.load(Ordering::Acquire) == 2
        }
        n => n == 2,
    }
}

/// F10's option: the unlock on or off while the title runs. Off puts the
/// model's own bytes back on any still-loaded patched module.
pub fn set(enabled: bool) {
    let tag = if enabled { 2 } else { 1 };
    if ASKED.swap(tag, Ordering::AcqRel) == tag {
        return;
    }
    tracing::info!(on = enabled, "DLSS frame generation: multi frame generation unlock (RTX 40 Ada only)");
    if !enabled {
        restore();
    }
}

/// Whether the Ada `ngx_mfg_gate` is currently patched on all newest loaded DLSS-G providers.
pub fn gate_patched() -> bool {
    GATE_PATCHED.load(Ordering::Acquire)
}

pub(crate) fn classify_adapter_description(description: &str) -> Arch {
    let upper = description.to_ascii_uppercase();
    let has_ada = upper
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == "ADA");
    if has_ada || upper.contains("L40") || (upper.contains("RTX 40") && !upper.contains("QUADRO")) {
        Arch::Ada
    } else if (upper.contains("RTX 50") && !upper.contains("QUADRO")) || upper.contains("BLACKWELL") {
        Arch::Blackwell
    } else if upper.contains("RTX 30")
        || upper.contains("RTX 20")
        || upper.contains("RTX A")
        || upper.contains("QUADRO RTX")
        || upper.contains("TITAN RTX")
    {
        Arch::AmpereTuring
    } else {
        Arch::Other
    }
}

fn arch_from_desc(
    desc: &windows::Win32::Graphics::Dxgi::DXGI_ADAPTER_DESC1,
    skip_flags: u32,
) -> Option<Arch> {
    if (desc.Flags & skip_flags) != 0 || desc.VendorId != 0x10DE {
        return None;
    }
    let len = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..len]);
    Some(classify_adapter_description(&name))
}

fn detect_arch_dxgi() -> Arch {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, CreateDXGIFactory2, DXGI_ADAPTER_FLAG_REMOTE,
        DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIFactory1, IDXGIFactory6,
    };

    let skip_flags = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
    let mut fallback: Option<Arch> = None;

    // SAFETY: standard DXGI factory creation and high-performance GPU enumeration.
    if let Ok(factory6) = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        for index in 0..32 {
            // SAFETY: sequential adapter index on a live factory.
            let Ok(adapter) = (unsafe {
                factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            }) else {
                break;
            };
            // SAFETY: querying the descriptor of a live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if let Some(detected) = arch_from_desc(&desc, skip_flags) {
                if detected != Arch::Other {
                    return detected;
                }
                fallback.get_or_insert(detected);
            }
        }
        if let Some(arch) = fallback {
            return arch;
        }
    }

    // SAFETY: standard DXGI factory creation and adapter enumeration.
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Arch::Other;
    };
    for index in 0..32 {
        // SAFETY: sequential adapter index on a live factory.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        // SAFETY: querying the descriptor of a live adapter.
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if let Some(detected) = arch_from_desc(&desc, skip_flags) {
            if detected != Arch::Other {
                return detected;
            }
            fallback.get_or_insert(detected);
        }
    }
    fallback.unwrap_or(Arch::Other)
}

/// Records the host D3D12 device adapter's architecture, overriding earlier DXGI enumeration.
pub fn set_device_adapter(luid: windows::Win32::Foundation::LUID) {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1,
        IDXGIFactory1, IDXGIFactory4,
    };

    // SAFETY: looking up the DXGI adapter matching `luid`.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid))
            .ok()
    }
    .or_else(|| {
        // SAFETY: fallback enumeration comparing LUID.
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }.ok()?;
        for index in 0..32 {
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { adapter.GetDesc1() }
                && desc.AdapterLuid.LowPart == luid.LowPart
                && desc.AdapterLuid.HighPart == luid.HighPart
            {
                return Some(adapter);
            }
        }
        None
    });
    let Some(adapter) = adapter else {
        return;
    };
    // SAFETY: querying the descriptor of a live adapter.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return;
    };
    let detected = if desc.VendorId == 0x10DE {
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len]);
        classify_adapter_description(&name)
    } else {
        Arch::Other
    };
    ARCH.store(detected.to_u8(), Ordering::Release);
}

/// Detected NVIDIA GPU architecture, cached in an overridable atomic via DXGI enumeration.
pub fn arch() -> Arch {
    if let Some(cached) = Arch::from_u8(ARCH.load(Ordering::Acquire)) {
        return cached;
    }
    let detected = detect_arch_dxgi();
    let _ = ARCH.compare_exchange(ARCH_UNSET, detected.to_u8(), Ordering::AcqRel, Ordering::Acquire);
    Arch::from_u8(ARCH.load(Ordering::Acquire)).unwrap_or(detected)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn status_note_with(
    gpu_arch: Arch,
    enabled: bool,
    external: bool,
    clamp: u8,
    patched: bool,
    missing: bool,
    rejected: bool,
    gate_max: u32,
) -> Option<String> {
    if external {
        return enabled.then(|| "Not used: MFG Unlocker is loaded and unlocks frame generation itself.".to_owned());
    }
    if !enabled {
        return (clamp == CLAMP_LIFTED)
            .then(|| "Off: frame generation held at 2x for the rest of this run.".to_owned());
    }
    match gpu_arch {
        Arch::Blackwell => Some("Not needed on RTX 50 (Blackwell): native multi frame generation stays untouched.".to_owned()),
        Arch::AmpereTuring => Some("Not used: built-in MFG unlock is RTX 40 (Ada) only; RTX 30/20 needs external MFGUnlocker.dll.".to_owned()),
        Arch::Other => Some("Not used: built-in MFG unlock is RTX 40 (Ada) only.".to_owned()),
        Arch::Ada => {
            if clamp == CLAMP_UNTRIED {
                Some("Takes effect at the next start (Streamline's maximum is read at its start).".to_owned())
            } else if clamp == CLAMP_REFUSED {
                Some("Not unlocked: this sl.dlss_g.dll does not match (see play.log); 2x stays.".to_owned())
            } else if patched {
                let max_x = gate_max.clamp(1, 5) + 1;
                Some(format!("Unlocked: Ada DLSS-G gate patched (up to {max_x}x)."))
            } else if rejected {
                Some("Not unlocked: Ada gate validation rejected patch (see play.log); held at 2x.".to_owned())
            } else if missing {
                Some("Not unlocked: nvngx_dlssg lacks multi-frame gate (update to 310.1+); held at 2x.".to_owned())
            } else {
                Some("Unlocked when DLSS frame generation starts.".to_owned())
            }
        }
    }
}

/// Optional status note explaining Ada hold, rejection, or active unlocker state.
pub fn status_note() -> Option<String> {
    status_note_with(
        arch(),
        on(),
        crate::mfg_unlocker::loaded(),
        CLAMP.load(Ordering::Acquire),
        GATE_PATCHED.load(Ordering::Acquire),
        GATE_MISSING.load(Ordering::Acquire),
        GATE_REJECTED.load(Ordering::Acquire),
        GATE_MAX_GENERATED.load(Ordering::Acquire),
    )
}

/// A line for the menu.
pub fn status() -> String {
    status_note().unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn effective_max_generated_with(
    native_most: u32,
    gpu_arch: Arch,
    enabled: bool,
    external: bool,
    patched: bool,
    missing: bool,
    rejected: bool,
    gate_max: u32,
) -> u32 {
    if !enabled && !external {
        return native_most.clamp(1, 5);
    }
    match gpu_arch {
        Arch::Ada => {
            if external {
                5
            } else if patched {
                gate_max.clamp(1, 5)
            } else if missing || rejected {
                1
            } else {
                native_most.clamp(1, 5)
            }
        }
        Arch::Blackwell => native_most.clamp(1, 5),
        Arch::AmpereTuring | Arch::Other => {
            if external {
                5
            } else {
                native_most.clamp(1, 5)
            }
        }
    }
}

/// Effective maximum generated frames per title frame (`1` = 2×, `5` = 6×).
pub fn effective_max_generated(native_most: u32) -> u32 {
    effective_max_generated_with(
        native_most,
        arch(),
        on(),
        crate::mfg_unlocker::loaded(),
        GATE_PATCHED.load(Ordering::Acquire),
        GATE_MISSING.load(Ordering::Acquire),
        GATE_REJECTED.load(Ordering::Acquire),
        GATE_MAX_GENERATED.load(Ordering::Acquire),
    )
}

/// `count` frames to generate, or 1 while the Ada unlock is active and the model
/// is not patched yet (clamped to the discovered `mov esi, 3|5` gate maximum once patched).
/// Never caps `Blackwell` native multi-frame generation.
pub(crate) fn allowed(count: u32) -> u32 {
    if count <= 1 || crate::mfg_unlocker::loaded() {
        return count;
    }
    if arch() != Arch::Ada {
        return count;
    }
    if !on() {
        return if CLAMP.load(Ordering::Acquire) == CLAMP_LIFTED { 1 } else { count };
    }
    if CLAMP.load(Ordering::Acquire) == CLAMP_LIFTED && ensure() {
        count.min(GATE_MAX_GENERATED.load(Ordering::Acquire).clamp(1, 5))
    } else {
        1
    }
}

/// Whether DLSS can be asked for more than one frame through the built-in Ada unlock:
/// on, running on Ada, and Streamline's maximum lifted at its start.
pub(crate) fn unlocked_now() -> bool {
    on() && arch() == Arch::Ada && CLAMP.load(Ordering::Acquire) == CLAMP_LIFTED
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExecSection {
    rva: u32,
    size: u32,
}

#[derive(Debug, PartialEq, Eq)]
struct PeLayout {
    size_of_image: u32,
    exec_sections: Vec<ExecSection>,
    resources: Option<ExecSection>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn resource_directory(headers: &[u8], opt_header: usize, opt_size: usize, size_of_image: u32) -> Option<ExecSection> {
    const DIRECTORY_COUNT: usize = 108;
    const RESOURCE_ENTRY: usize = 112 + 2 * 8;
    if opt_size < RESOURCE_ENTRY + 8 || read_u32_le(headers, opt_header + DIRECTORY_COUNT)? < 3 {
        return None;
    }
    let rva = read_u32_le(headers, opt_header + RESOURCE_ENTRY)?;
    let size = read_u32_le(headers, opt_header + RESOURCE_ENTRY + 4)?;
    (rva != 0 && size != 0 && rva < size_of_image).then(|| ExecSection {
        rva,
        size: size.min(size_of_image - rva),
    })
}

fn parse_pe_layout(headers: &[u8]) -> Option<PeLayout> {
    if read_u16_le(headers, 0)? != IMAGE_DOS_SIGNATURE {
        return None;
    }
    let e_lfanew = read_i32_le(headers, 0x3C)?;
    if !(0x40..=0x10_000).contains(&e_lfanew) {
        return None;
    }
    let nt = e_lfanew as usize;
    if read_u32_le(headers, nt)? != IMAGE_NT_SIGNATURE {
        return None;
    }
    let file_header = nt.checked_add(4)?;
    if read_u16_le(headers, file_header)? != IMAGE_FILE_MACHINE_AMD64 {
        return None;
    }
    let num_sections = usize::from(read_u16_le(headers, file_header + 2)?);
    let opt_size = usize::from(read_u16_le(headers, file_header + 16)?);
    if opt_size < 112 {
        return None;
    }
    let opt_header = file_header.checked_add(20)?;
    if read_u16_le(headers, opt_header)? != IMAGE_NT_OPTIONAL_HDR64_MAGIC {
        return None;
    }
    let size_of_image = read_u32_le(headers, opt_header + 56)?;
    let sec_table = opt_header.checked_add(opt_size)?;
    let table_bytes = num_sections.checked_mul(40)?;
    let _ = headers.get(sec_table..sec_table.checked_add(table_bytes)?)?;

    let mut exec_sections = Vec::new();
    for idx in 0..num_sections {
        let sec = sec_table + idx * 40;
        let virtual_size = read_u32_le(headers, sec + 8)?;
        let virtual_address = read_u32_le(headers, sec + 12)?;
        let raw_size = read_u32_le(headers, sec + 16)?;
        let characteristics = read_u32_le(headers, sec + 36)?;
        if (characteristics & IMAGE_SCN_MEM_EXECUTE) == 0 {
            continue;
        }
        let span = if virtual_size != 0 { virtual_size } else { raw_size };
        if virtual_address < size_of_image && span > 0 {
            exec_sections.push(ExecSection {
                rva: virtual_address,
                size: span.min(size_of_image - virtual_address),
            });
        }
    }
    Some(PeLayout {
        size_of_image,
        exec_sections,
        resources: resource_directory(headers, opt_header, opt_size, size_of_image),
    })
}

fn is_readable_protect(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOCACHE, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOMBINE, PAGE_WRITECOPY,
    };

    if (protect & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE)) != 0 {
        return false;
    }
    matches!(
        protect & 0xFF,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    )
}

fn range_is_readable(start: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    if len == 0 {
        return true;
    }
    let mut cursor = start as usize;
    let Some(end) = cursor.checked_add(len) else {
        return false;
    };
    while cursor < end {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: valid stack buffer for `VirtualQuery`.
        let queried = unsafe { VirtualQuery(cursor as *const _, &mut mbi, size_of_val(&mbi)) };
        if queried == 0 || mbi.State != MEM_COMMIT || !is_readable_protect(mbi.Protect) {
            return false;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if region_end <= cursor {
            return false;
        }
        cursor = region_end;
    }
    true
}

fn loaded_layout(base: *const u8) -> Result<PeLayout, &'static str> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

    if base.is_null() {
        return Err("null module handle");
    }
    let mut hdr_mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: valid stack buffer for `VirtualQuery`.
    if unsafe { VirtualQuery(base.cast(), &mut hdr_mbi, size_of_val(&hdr_mbi)) } == 0
        || hdr_mbi.State != MEM_COMMIT
        || !is_readable_protect(hdr_mbi.Protect)
    {
        return Err("module header is not readable");
    }
    let hdr_avail = (hdr_mbi.BaseAddress as usize)
        .saturating_add(hdr_mbi.RegionSize)
        .saturating_sub(base as usize)
        .min(0x10_000);
    if hdr_avail < 0x100 {
        return Err("module header region too small");
    }
    // SAFETY: `VirtualQuery` verified `hdr_avail` committed readable bytes starting at `base`.
    let header_bytes = unsafe { std::slice::from_raw_parts(base, hdr_avail) };
    parse_pe_layout(header_bytes).ok_or("invalid PE64 header")
}

fn module_version(base: *const u8, layout: &PeLayout) -> Option<[u16; 4]> {
    let resources = layout.resources?;
    // SAFETY: bounded by `size_of_image`, verified by `range_is_readable`.
    let ptr = unsafe { base.add(resources.rva as usize) };
    if !range_is_readable(ptr, resources.size as usize) {
        return None;
    }
    // SAFETY: committed readable resource directory.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, resources.size as usize) };
    crate::dlssfg::file_version(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateKind {
    Unpatched,
    AlreadyPatched,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
struct GateCandidate {
    rva: u32,
    patch_rva: u32,
    disp32: i32,
    target_rva: u32,
    kind: GateKind,
    max_gen: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateScanResult {
    Found(GateCandidate),
    NotFound,
    Ambiguous(usize),
    Invalid(&'static str),
}

struct ExecSlice<'a> {
    rva: u32,
    bytes: &'a [u8],
}

fn match_gate_window(win: &[u8]) -> Option<(GateKind, i32, u32)> {
    if win.len() < 13 || win[0..2] != GATE_SIG_HEAD {
        return None;
    }
    let kind = if win[2..4] == GATE_ORIG_JCC {
        GateKind::Unpatched
    } else if win[2..4] == GATE_PATCHED_JMP {
        GateKind::AlreadyPatched
    } else {
        return None;
    };
    let disp32 = i32::from_le_bytes([win[4], win[5], win[6], win[7]]);
    if !(GATE_DISP32_MIN..=GATE_DISP32_MAX).contains(&disp32) {
        return None;
    }
    if win[8] != 0xbe || !matches!(win[9], 3 | 5) || win[10..13] != [0x00, 0x00, 0x00] {
        return None;
    }
    Some((kind, disp32, u32::from(win[9])))
}

fn scan_and_validate_gate(
    sections: &[ExecSlice<'_>],
    size_of_image: u32,
    read_target_4: impl Fn(u32) -> Option<[u8; 4]>,
    verify_seh: impl Fn(u32, u32) -> bool,
) -> GateScanResult {
    let mut matches: Vec<(u32, GateKind, i32, u32)> = Vec::new();
    for sec in sections {
        for (offset, win) in sec.bytes.windows(13).enumerate() {
            if let Some((kind, disp32, max_gen)) = match_gate_window(win)
                && let Some(rva) = u32::try_from(offset).ok().and_then(|o| sec.rva.checked_add(o))
            {
                matches.push((rva, kind, disp32, max_gen));
            }
        }
    }
    if matches.is_empty() {
        return GateScanResult::NotFound;
    }
    if matches.len() != 1 {
        return GateScanResult::Ambiguous(matches.len());
    }

    let (rva, kind, disp32, max_gen) = matches[0];
    let Some(patch_rva) = rva.checked_add(2) else {
        return GateScanResult::Invalid("patch RVA overflow");
    };
    let target = i64::from(rva) + 8 + i64::from(disp32);
    if target < 0 || target + 4 > i64::from(size_of_image) {
        return GateScanResult::Invalid("gate branch target is outside module bounds");
    }
    let target_rva = target as u32;
    if read_target_4(target_rva) != Some(GATE_TARGET_CMP_R8D_1) {
        return GateScanResult::Invalid("gate branch target does not start with cmp r8d, 1");
    }
    let Some(seh_end_rva) = target_rva.checked_add(3) else {
        return GateScanResult::Invalid("SEH target RVA overflow");
    };
    if !verify_seh(rva, seh_end_rva) {
        return GateScanResult::Invalid("gate site and branch target do not share valid SEH entries in this image");
    }
    GateScanResult::Found(GateCandidate {
        rva,
        patch_rva,
        disp32,
        target_rva,
        kind,
        max_gen,
    })
}

fn clamp_matches(w: &[u8]) -> bool {
    w.len() >= CLAMP_PATTERN_SIZE
        && w[0] == 0xba
        && matches!(u32::from_le_bytes([w[1], w[2], w[3], w[4]]), 1 | 3 | 5)
        && w[5] == 0x3b
        && w[6] == 0xca
        && w[CLAMP_AT..CLAMP_PATTERN_SIZE] == CLAMP_ORIGINAL
}

/// Writes `bytes` over `at` using `PAGE_EXECUTE_WRITECOPY` after verifying
/// committed state, region fit, protection, and optional `expected` bytes.
///
/// # Safety
/// `at` must refer to code inside a module that stays loaded for the duration of this call.
unsafe fn write_cow(
    at: usize,
    expected: Option<&[u8]>,
    bytes: &[u8],
    require_rx_only: bool,
) -> Result<(), &'static str> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, VirtualProtect, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: valid stack buffer for `VirtualQuery`.
    if unsafe { VirtualQuery(at as *const _, &mut mbi, size_of_val(&mbi)) } == 0 || mbi.State != MEM_COMMIT {
        return Err("patch page is not committed");
    }
    let remaining = (mbi.BaseAddress as usize)
        .saturating_add(mbi.RegionSize)
        .saturating_sub(at);
    if remaining < bytes.len() {
        return Err("patch crosses memory region");
    }
    if (mbi.Protect & PAGE_GUARD) != 0 {
        return Err("patch page is guarded");
    }
    let base_prot = mbi.Protect & 0xFF;
    let prot_ok = if require_rx_only {
        base_prot == PAGE_EXECUTE_READ
    } else {
        matches!(base_prot, PAGE_EXECUTE_READ | PAGE_EXECUTE_WRITECOPY | PAGE_EXECUTE_READWRITE)
    };
    if !prot_ok {
        return Err("gate page is not PAGE_EXECUTE_READ");
    }
    if let Some(exp) = expected {
        // SAFETY: region is committed and readable for `bytes.len()`.
        let cur = unsafe { std::slice::from_raw_parts(at as *const u8, bytes.len()) };
        if cur != exp {
            return Err("unexpected bytes at patch site");
        }
    }
    let mut old_protect = 0u32;
    // SAFETY: committed code range verified above.
    if unsafe { VirtualProtect(at as *const _, bytes.len(), PAGE_EXECUTE_WRITECOPY, &mut old_protect) } == 0 {
        return Err("VirtualProtect(PAGE_EXECUTE_WRITECOPY) failed");
    }
    // SAFETY: writable under `PAGE_EXECUTE_WRITECOPY` for `bytes.len()` bytes.
    unsafe {
        if bytes.len() == 2 {
            let val = u16::from_le_bytes([bytes[0], bytes[1]]);
            if at % 2 == 0 {
                (*(at as *const AtomicU16)).store(val, Ordering::SeqCst);
            } else {
                std::ptr::write_unaligned(at as *mut u16, val);
            }
        } else {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        }
        FlushInstructionCache(GetCurrentProcess(), at as *const _, bytes.len());
        let mut restored = 0u32;
        VirtualProtect(at as *const _, bytes.len(), old_protect, &mut restored);
    }
    Ok(())
}

/// Between `slInit` (which loads the plug-ins) and `slSetD3DDevice` (whose
/// plug-in start caches the maximum), lifts `sl.dlss_g.dll`'s `cmovb` clamp on
/// Ada when opted in, using `PAGE_EXECUTE_WRITECOPY`.
pub(crate) fn before_streamline_start() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;

    if !on() || crate::mfg_unlocker::loaded() {
        return;
    }
    let gpu_arch = arch();
    if gpu_arch != Arch::Ada {
        tracing::info!(
            arch = ?gpu_arch,
            "DLSS frame generation: built-in MFG unlock skipped (RTX 40 Ada only)"
        );
        return;
    }
    let name: Vec<u16> = "sl.dlss_g.dll\0".encode_utf16().collect();
    // SAFETY: plain lookup of a loaded module.
    let base = unsafe { GetModuleHandleW(name.as_ptr()) } as usize;
    if base == 0 {
        tracing::warn!("DLSS frame generation: sl.dlss_g.dll is not loaded at Streamline's start; 2x stays");
        CLAMP.store(CLAMP_REFUSED, Ordering::Release);
        return;
    }
    let Ok(layout) = loaded_layout(base as *const u8) else {
        tracing::warn!("DLSS frame generation: sl.dlss_g.dll PE64 header unreadable; 2x stays");
        CLAMP.store(CLAMP_REFUSED, Ordering::Release);
        return;
    };
    let mut found = Vec::new();
    for sec in &layout.exec_sections {
        // SAFETY: bounded by `size_of_image`, guarded by `range_is_readable`.
        let ptr = unsafe { (base as *const u8).add(sec.rva as usize) };
        if !range_is_readable(ptr, sec.size as usize) {
            continue;
        }
        // SAFETY: committed readable section.
        let code = unsafe { std::slice::from_raw_parts(ptr, sec.size as usize) };
        for (at, window) in code.windows(CLAMP_PATTERN_SIZE).enumerate() {
            if clamp_matches(window) {
                found.push(base + sec.rva as usize + at);
            }
        }
    }
    let [at] = found[..] else {
        tracing::warn!(
            matches = found.len(),
            "DLSS frame generation: Streamline's maximum is not lifted (another sl.dlss_g.dll version); 2x stays"
        );
        CLAMP.store(CLAMP_REFUSED, Ordering::Release);
        return;
    };
    // SAFETY: `sl.dlss_g.dll` is loaded and single-threaded during Streamline init.
    match unsafe { write_cow(at + CLAMP_AT, Some(&CLAMP_ORIGINAL), &CLAMP_NOPS, false) } {
        Ok(()) => {
            tracing::info!(
                offset = format_args!("{:#x}", at + CLAMP_AT - base),
                "DLSS frame generation: Streamline's 2x maximum is lifted (PAGE_EXECUTE_WRITECOPY)"
            );
            CLAMP.store(CLAMP_LIFTED, Ordering::Release);
        }
        Err(why) => {
            tracing::warn!(why, "DLSS frame generation: could not lift Streamline's 2x maximum; 2x stays");
            CLAMP.store(CLAMP_REFUSED, Ordering::Release);
        }
    }
}

/// After `slSetD3DDevice`: inspect and patch any loaded DLSS-G providers on Ada.
pub(crate) fn after_streamline_start() {
    if CLAMP.load(Ordering::Acquire) == CLAMP_LIFTED && on() && arch() == Arch::Ada {
        ensure();
    }
}

#[derive(Debug, PartialEq, Eq)]
enum PatchOutcome {
    Patched { rva: u32, patch_rva: u32, max_gen: u32 },
    AlreadyPatched { max_gen: u32 },
    GateMissing,
    Rejected(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProviderVerdict {
    Unlocked { max_gen: u32 },
    PreMultiFrame,
    GateMissing,
    Rejected,
}

impl ProviderVerdict {
    fn of(outcome: &PatchOutcome, version: Option<[u16; 4]>) -> Self {
        match (outcome, version) {
            (PatchOutcome::Patched { max_gen, .. } | PatchOutcome::AlreadyPatched { max_gen }, _) => {
                ProviderVerdict::Unlocked { max_gen: *max_gen }
            }
            (PatchOutcome::GateMissing, Some([major, ..])) if major < MFG_FAMILY_MAJOR => ProviderVerdict::PreMultiFrame,
            (PatchOutcome::GateMissing, _) => ProviderVerdict::GateMissing,
            (PatchOutcome::Rejected(_), _) => ProviderVerdict::Rejected,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GateSummary {
    patched: bool,
    missing: bool,
    rejected: bool,
    max_gen: u32,
}

fn summarize_providers(providers: &[(Option<[u16; 4]>, ProviderVerdict)]) -> Option<GateSummary> {
    let newest = providers.iter().filter_map(|(version, _)| *version).max();
    let verdicts: Vec<ProviderVerdict> = providers
        .iter()
        .filter(|(version, _)| version.is_none() || *version == newest)
        .map(|(_, verdict)| *verdict)
        .collect();
    if verdicts.is_empty() {
        return None;
    }
    let unlocked_max = verdicts
        .iter()
        .filter_map(|v| match v {
            ProviderVerdict::Unlocked { max_gen } => Some(*max_gen),
            _ => None,
        })
        .min();
    let rejected = verdicts.contains(&ProviderVerdict::Rejected);
    let modern_missing = verdicts.contains(&ProviderVerdict::GateMissing);
    let missing = modern_missing || (unlocked_max.is_none() && verdicts.contains(&ProviderVerdict::PreMultiFrame));
    let patched = unlocked_max.is_some() && !rejected && !modern_missing;
    Some(GateSummary {
        patched,
        missing,
        rejected,
        max_gen: unlocked_max.unwrap_or(1).clamp(1, 5),
    })
}

fn inspect_and_patch_module(module: HMODULE) -> (PatchOutcome, Option<[u16; 4]>) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, VirtualQuery,
    };

    let base = module as *const u8;
    let layout = match loaded_layout(base) {
        Ok(layout) => layout,
        Err(why) => return (PatchOutcome::Rejected(why), None),
    };
    let version = module_version(base, &layout);

    let mut sections = Vec::with_capacity(layout.exec_sections.len());
    for sec in &layout.exec_sections {
        // SAFETY: bounded by `size_of_image`, guarded by `range_is_readable`.
        let sec_ptr = unsafe { base.add(sec.rva as usize) };
        if !range_is_readable(sec_ptr, sec.size as usize) {
            continue;
        }
        // SAFETY: committed readable section.
        let bytes = unsafe { std::slice::from_raw_parts(sec_ptr, sec.size as usize) };
        sections.push(ExecSlice { rva: sec.rva, bytes });
    }

    let scan = scan_and_validate_gate(
        &sections,
        layout.size_of_image,
        |target_rva| {
            let end = target_rva.checked_add(4)?;
            if end > layout.size_of_image {
                return None;
            }
            // SAFETY: bounded by `size_of_image`, guarded by `range_is_readable`.
            let ptr = unsafe { base.add(target_rva as usize) };
            if !range_is_readable(ptr, 4) {
                return None;
            }
            // SAFETY: 4 readable bytes verified above.
            Some(unsafe { ptr.cast::<[u8; 4]>().read_unaligned() })
        },
        |rva, seh_end_rva| {
            let base_u64 = base as u64;
            let mut img_a = 0u64;
            let mut img_b = 0u64;
            // SAFETY: querying SEH unwind metadata inside the loaded module.
            let fn_a = unsafe { RtlLookupFunctionEntry(base_u64 + u64::from(rva), &mut img_a, std::ptr::null_mut()) };
            // SAFETY: querying SEH unwind metadata inside the loaded module.
            let fn_b = unsafe { RtlLookupFunctionEntry(base_u64 + u64::from(seh_end_rva), &mut img_b, std::ptr::null_mut()) };
            !fn_a.is_null() && !fn_b.is_null() && img_a == base_u64 && img_b == base_u64
        },
    );

    let cand = match scan {
        GateScanResult::Found(cand) => cand,
        GateScanResult::NotFound => return (PatchOutcome::GateMissing, version),
        GateScanResult::Ambiguous(_) => return (PatchOutcome::Rejected("multiple gate signature matches"), version),
        GateScanResult::Invalid(why) => return (PatchOutcome::Rejected(why), version),
    };

    let patch_at = (base as usize) + cand.patch_rva as usize;
    if cand.kind == GateKind::AlreadyPatched {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: valid stack buffer for `VirtualQuery`.
        let ok = unsafe { VirtualQuery(patch_at as *const _, &mut mbi, size_of_val(&mbi)) } != 0
            && mbi.State == MEM_COMMIT
            && (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).saturating_sub(patch_at) >= 2
            && (mbi.Protect & PAGE_GUARD) == 0
            && matches!(mbi.Protect & 0xFF, PAGE_EXECUTE_READ | PAGE_EXECUTE_WRITECOPY | PAGE_EXECUTE_READWRITE);
        return if ok {
            (PatchOutcome::AlreadyPatched { max_gen: cand.max_gen }, version)
        } else {
            (PatchOutcome::Rejected("unexpected page protection on already-patched gate"), version)
        };
    }

    // SAFETY: `patch_at` lies in a validated executable section of a loaded module.
    match unsafe { write_cow(patch_at, Some(&GATE_ORIG_JCC), &GATE_PATCHED_JMP, true) } {
        Ok(()) => (PatchOutcome::Patched { rva: cand.rva, patch_rva: cand.patch_rva, max_gen: cand.max_gen }, version),
        Err(why) => (PatchOutcome::Rejected(why), version),
    }
}

/// Matches loaded `nvngx_dlssg*.dll` and NVIDIA OTA `\models\{dlssg,dlss_g}\*.bin` providers.
pub(crate) fn is_dlssg_provider_path(full_path: &str, file_name: &str) -> bool {
    let file_name_lower = file_name.to_ascii_lowercase();
    if file_name_lower.contains("nvngx_dlssg") {
        return true;
    }
    if !file_name_lower.ends_with(".bin") {
        return false;
    }
    let full_path_lower = full_path.to_ascii_lowercase();
    full_path_lower.contains("\\models\\dlssg\\")
        || full_path_lower.contains("/models/dlssg/")
        || full_path_lower.contains("\\models\\dlss_g\\")
        || full_path_lower.contains("/models/dlss_g/")
}

fn enum_process_modules() -> Option<Vec<HMODULE>> {
    use windows_sys::Win32::System::ProcessStatus::EnumProcessModules;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle requiring no close.
    let process = unsafe { GetCurrentProcess() };
    let mut modules: Vec<HMODULE> = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    loop {
        let cap_bytes = (modules.len() * size_of::<HMODULE>()) as u32;
        // SAFETY: `modules` is writable for `cap_bytes` bytes.
        if unsafe { EnumProcessModules(process, modules.as_mut_ptr(), cap_bytes, &mut needed) } == 0 {
            return None;
        }
        let count = (needed as usize) / size_of::<HMODULE>();
        if count <= modules.len() {
            modules.truncate(count);
            return Some(modules);
        }
        modules.resize(count, std::ptr::null_mut());
    }
}

fn should_unlock_loaded_providers(
    enabled: bool,
    external_loaded: bool,
    arch: Arch,
    is_discrete_nvidia: Option<bool>,
) -> bool {
    enabled && !external_loaded && arch == Arch::Ada && is_discrete_nvidia == Some(true)
}

/// Inspects loaded `nvngx_dlssg*.dll` and NVIDIA OTA `\models\{dlssg,dlss_g}\*.bin`
/// modules and patches the Ada `ngx_mfg_gate` only on an initialized proprietary
/// discrete NVIDIA adapter (never patches on NVK, unknown hosts, `Blackwell`, or
/// when an external unlocker DLL is loaded; `02-larpcity #429`).
pub fn try_unlock_loaded_providers() {
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;

    let enabled = on();
    let external_loaded = crate::mfg_unlocker::loaded();
    let gpu_arch = arch();
    if !enabled || external_loaded || gpu_arch != Arch::Ada {
        return;
    }
    // Fail closed until the D3D12 host identifies the proprietary NVIDIA driver.
    let is_discrete_nvidia =
        crate::host::host_if_initialized().map(|host| host.is_discrete_nvidia());
    if !should_unlock_loaded_providers(enabled, external_loaded, gpu_arch, is_discrete_nvidia) {
        return;
    }
    let Some(modules) = enum_process_modules() else {
        return;
    };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut path_buf = [0u16; 1024];
    let mut verdicts = Vec::new();
    let mut live_bases = Vec::new();

    for module in modules {
        if module.is_null() {
            continue;
        }
        let base = module as usize;
        if let Some(&(_, version, verdict)) = state.inspected.iter().find(|&&(b, _, _)| b == base) {
            live_bases.push(base);
            verdicts.push((version, verdict));
            continue;
        }
        // SAFETY: `module` was returned by `EnumProcessModules`; `path_buf` is valid UTF-16 storage.
        let len = unsafe { GetModuleFileNameW(module, path_buf.as_mut_ptr(), path_buf.len() as u32) };
        if len == 0 {
            continue;
        }
        let full_path = String::from_utf16_lossy(&path_buf[..len as usize]);
        let file_name = full_path.rsplit(['\\', '/']).next().unwrap_or(full_path.as_str());
        if !is_dlssg_provider_path(&full_path, file_name) {
            continue;
        }
        let (outcome, version) = inspect_and_patch_module(module);
        let verdict = ProviderVerdict::of(&outcome, version);
        match outcome {
            PatchOutcome::Patched { rva, patch_rva, max_gen } => {
                tracing::info!(
                    module = %file_name,
                    rva = format_args!("{rva:#x}"),
                    max_x = max_gen + 1,
                    "DLSS frame generation: Ada ngx_mfg_gate patched (PAGE_EXECUTE_WRITECOPY)"
                );
                state.patched_sites.push(PatchedSite { base, at: base + patch_rva as usize });
            }
            PatchOutcome::AlreadyPatched { max_gen } => {
                tracing::debug!(
                    module = %file_name,
                    max_x = max_gen + 1,
                    "DLSS frame generation: Ada ngx_mfg_gate already patched"
                );
            }
            PatchOutcome::GateMissing => {
                tracing::warn!(
                    module = %file_name,
                    version = ?version,
                    "DLSS frame generation: provider lacks the known multi-frame gate"
                );
            }
            PatchOutcome::Rejected(why) => {
                tracing::warn!(
                    module = %file_name,
                    reason = why,
                    "DLSS frame generation: Ada ngx_mfg_gate validation rejected patch; holding 2x"
                );
            }
        }
        state.inspected.push((base, version, verdict));
        live_bases.push(base);
        verdicts.push((version, verdict));
    }
    state.inspected.retain(|(b, _, _)| live_bases.contains(b));

    if let Some(summary) = summarize_providers(&verdicts) {
        GATE_MAX_GENERATED.store(summary.max_gen, Ordering::Release);
        GATE_MISSING.store(summary.missing, Ordering::Release);
        GATE_REJECTED.store(summary.rejected, Ordering::Release);
        GATE_PATCHED.store(summary.patched, Ordering::Release);
    }
}

/// Restores `[0x0f, 0x84]` on every still-loaded module patched by this process.
fn restore() {
    let loaded = enum_process_modules().unwrap_or_default();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut restored_any = false;
    for site in state.patched_sites.drain(..) {
        if !loaded.iter().any(|&m| m as usize == site.base) {
            continue;
        }
        // SAFETY: `site.base` is still loaded and `site.at` was patched by us.
        if unsafe { write_cow(site.at, Some(&GATE_PATCHED_JMP), &GATE_ORIG_JCC, false) }.is_ok() {
            restored_any = true;
        }
    }
    state.inspected.clear();
    GATE_PATCHED.store(false, Ordering::Release);
    GATE_MISSING.store(false, Ordering::Release);
    GATE_REJECTED.store(false, Ordering::Release);
    if restored_any {
        tracing::info!("DLSS frame generation: restored original 2x limit on patched provider(s)");
    }
}

/// Ensures loaded DLSS-G providers are patched on Ada; returns whether patching succeeded.
pub(crate) fn ensure() -> bool {
    if crate::mfg_unlocker::loaded() {
        return true;
    }
    try_unlock_loaded_providers();
    GATE_PATCHED.load(Ordering::Acquire)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_pe(sections: &[(u32, u32, &[u8])], size_of_image: u32) -> Vec<u8> {
        let mut img = vec![0u8; size_of_image as usize];
        img[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
        let nt: usize = 0x80;
        img[0x3C..0x40].copy_from_slice(&(nt as u32).to_le_bytes());
        img[nt..nt + 4].copy_from_slice(&IMAGE_NT_SIGNATURE.to_le_bytes());
        img[nt + 4..nt + 6].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        img[nt + 6..nt + 8].copy_from_slice(&(sections.len() as u16).to_le_bytes());
        let opt_size: u16 = 0xF0;
        img[nt + 20..nt + 22].copy_from_slice(&opt_size.to_le_bytes());
        let opt = nt + 24;
        img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        let sec_table = opt + usize::from(opt_size);
        for (i, &(rva, chars, bytes)) in sections.iter().enumerate() {
            let s = sec_table + i * 40;
            let vsize = bytes.len() as u32;
            img[s + 8..s + 12].copy_from_slice(&vsize.to_le_bytes());
            img[s + 12..s + 16].copy_from_slice(&rva.to_le_bytes());
            img[s + 16..s + 20].copy_from_slice(&vsize.to_le_bytes());
            img[s + 36..s + 40].copy_from_slice(&chars.to_le_bytes());
            img[rva as usize..rva as usize + bytes.len()].copy_from_slice(bytes);
        }
        img
    }

    fn scan_pe_bytes(image: &[u8], seh_ok: bool) -> GateScanResult {
        let layout = parse_pe_layout(image).expect("valid test PE");
        let slices: Vec<ExecSlice<'_>> = layout
            .exec_sections
            .iter()
            .map(|sec| ExecSlice {
                rva: sec.rva,
                bytes: &image[sec.rva as usize..sec.rva as usize + sec.size as usize],
            })
            .collect();
        scan_and_validate_gate(
            &slices,
            layout.size_of_image,
            |target_rva| {
                let s = image.get(target_rva as usize..target_rva as usize + 4)?;
                Some([s[0], s[1], s[2], s[3]])
            },
            |_, _| seh_ok,
        )
    }

    fn gate_bytes_with(patched: bool, disp32: i32, max_gen: u8) -> [u8; 13] {
        let jcc = if patched { GATE_PATCHED_JMP } else { GATE_ORIG_JCC };
        let d = disp32.to_le_bytes();
        [0x84, 0xd2, jcc[0], jcc[1], d[0], d[1], d[2], d[3], 0xbe, max_gen, 0x00, 0x00, 0x00]
    }

    #[test]
    fn clamp_pattern_matches_streamline_2_14_16() {
        assert!(clamp_matches(&[0xba, 5, 0, 0, 0, 0x3b, 0xca, 0x0f, 0x42, 0xd1]));
        assert!(clamp_matches(&[0xba, 3, 0, 0, 0, 0x3b, 0xca, 0x0f, 0x42, 0xd1]));
        assert!(!clamp_matches(&[0xba, 4, 0, 0, 0, 0x3b, 0xca, 0x0f, 0x42, 0xd1]));
        assert!(!clamp_matches(&[0xba, 5, 0, 0, 0, 0x3b, 0xca, 0x90, 0x90, 0x90]));
        assert!(!clamp_matches(&[0xba, 5, 0, 0, 0, 0x3b, 0xc8, 0x0f, 0x42, 0xd1]));
    }

    #[test]
    fn pe_gate_finder_validates_disp32_max_gen_uniqueness_target_and_seh() {
        let mut text = vec![0x90u8; 0x500];
        let gate_off = 0x41usize; // odd RVA
        let disp32 = 0x0240i32;
        text[gate_off..gate_off + 13].copy_from_slice(&gate_bytes_with(false, disp32, 3));
        text[gate_off + 8 + disp32 as usize..gate_off + 12 + disp32 as usize]
            .copy_from_slice(&GATE_TARGET_CMP_R8D_1);
        let pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text)], 0x2000);
        assert_eq!(
            scan_pe_bytes(&pe, true),
            GateScanResult::Found(GateCandidate {
                rva: 0x1041,
                patch_rva: 0x1043,
                disp32,
                target_rva: 0x1041 + 8 + disp32 as u32,
                kind: GateKind::Unpatched,
                max_gen: 3,
            })
        );
        assert!(matches!(scan_pe_bytes(&pe, false), GateScanResult::Invalid(_)));

        let mut text_patched = text.clone();
        text_patched[gate_off..gate_off + 13].copy_from_slice(&gate_bytes_with(true, disp32, 5));
        let pe_patched = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text_patched)], 0x2000);
        assert!(matches!(
            scan_pe_bytes(&pe_patched, true),
            GateScanResult::Found(GateCandidate { kind: GateKind::AlreadyPatched, max_gen: 5, .. })
        ));

        // Out-of-range disp32 or bad mov esi immediate -> NotFound.
        let mut bad = vec![0x90u8; 0x600];
        bad[0x40..0x4d].copy_from_slice(&gate_bytes_with(false, 0x0401, 5));
        bad[0x100..0x10d].copy_from_slice(&gate_bytes_with(false, 0x000f, 5));
        bad[0x200..0x20d].copy_from_slice(&gate_bytes_with(false, 0x0103, 7));
        assert_eq!(scan_pe_bytes(&build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &bad)], 0x2000), true), GateScanResult::NotFound);

        // Duplicate -> Ambiguous(2).
        let mut dup = vec![0x90u8; 0x600];
        dup[0x20..0x2d].copy_from_slice(&gate_bytes_with(false, 0x103, 5));
        dup[0x200..0x20d].copy_from_slice(&gate_bytes_with(false, 0x103, 5));
        assert_eq!(scan_pe_bytes(&build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &dup)], 0x2000), true), GateScanResult::Ambiguous(2));
    }

    #[test]
    fn dlssg_provider_path_matches_dll_and_ota_dlssg_and_dlss_g_bins() {
        assert!(is_dlssg_provider_path(r"C:\Larp\bin\dlss\nvngx_dlssg.dll", "nvngx_dlssg.dll"));
        assert!(is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlssg\versions\190_E658703.bin",
            "190_E658703.bin"
        ));
        assert!(is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlss_g\versions\190_E658703.bin",
            "190_E658703.bin"
        ));
        assert!(!is_dlssg_provider_path(
            r"C:\ProgramData\NVIDIA\NGX\models\dlss\versions\190_E658703.bin",
            "190_E658703.bin"
        ));
        assert!(!is_dlssg_provider_path(r"C:\Larp\bin\dlss\nvngx_dlss.dll", "nvngx_dlss.dll"));
    }

    #[test]
    fn mfg_unlocker_requires_proprietary_nvidia_ada_host() {
        let eligible = |enabled, external_loaded, arch, host| {
            should_unlock_loaded_providers(enabled, external_loaded, arch, host)
        };
        assert!(eligible(true, false, Arch::Ada, Some(true)));
        assert!(!eligible(true, false, Arch::Ada, Some(false)));
        assert!(!eligible(true, false, Arch::Ada, None));
        assert!(!eligible(false, false, Arch::Ada, Some(true)));
        assert!(!eligible(true, true, Arch::Ada, Some(true)));
        assert!(!eligible(true, false, Arch::Blackwell, Some(true)));
        assert!(!eligible(true, false, Arch::AmpereTuring, Some(true)));
        assert!(!eligible(true, false, Arch::Other, Some(true)));
    }

    #[test]
    fn gpu_architecture_and_newest_provider_summary() {
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 5090"), Arch::Blackwell);
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 4090"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA RTX 5000 Ada Generation"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA L40S"), Arch::Ada);
        assert_eq!(classify_adapter_description("NVIDIA GeForce RTX 3080"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("Quadro RTX 4000"), Arch::AmpereTuring);
        assert_eq!(classify_adapter_description("AMD Radeon RX 9070 XT"), Arch::Other);

        let cur = Some([310, 9, 16, 0]);
        let old = Some([310, 2, 1, 0]);
        assert_eq!(
            summarize_providers(&[(cur, ProviderVerdict::Unlocked { max_gen: 5 }), (old, ProviderVerdict::Rejected)]),
            Some(GateSummary { patched: true, missing: false, rejected: false, max_gen: 5 })
        );
        assert_eq!(
            summarize_providers(&[(cur, ProviderVerdict::Unlocked { max_gen: 5 }), (cur, ProviderVerdict::Unlocked { max_gen: 3 })]),
            Some(GateSummary { patched: true, missing: false, rejected: false, max_gen: 3 })
        );
        assert_eq!(
            summarize_providers(&[(cur, ProviderVerdict::GateMissing), (old, ProviderVerdict::Unlocked { max_gen: 5 })]),
            Some(GateSummary { patched: false, missing: true, rejected: false, max_gen: 1 })
        );
    }

    #[test]
    fn effective_max_and_status_respect_ada_only_and_blackwell_native() {
        assert_eq!(effective_max_generated_with(5, Arch::Blackwell, false, false, false, false, false, 5), 5);
        assert_eq!(effective_max_generated_with(5, Arch::Blackwell, true, false, false, true, true, 1), 5);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, false, true, false, false, 3), 3);
        assert_eq!(effective_max_generated_with(1, Arch::Ada, true, false, false, true, false, 5), 1);
        assert_eq!(status_note_with(Arch::Ada, false, false, CLAMP_UNTRIED, false, false, false, 5), None);
        assert!(status_note_with(Arch::Blackwell, true, false, CLAMP_UNTRIED, false, false, false, 5)
            .is_some_and(|s| s.contains("Blackwell")));
        assert!(status_note_with(Arch::Ada, true, false, CLAMP_LIFTED, true, false, false, 3)
            .is_some_and(|s| s.contains("4x")));
    }

    #[test]
    fn resource_directory_yields_provider_version() {
        let mut pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100])], 0x3000);
        let opt = 0x80 + 24;
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        pe[opt + 128..opt + 132].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[opt + 132..opt + 136].copy_from_slice(&0x200u32.to_le_bytes());
        let fixed: Vec<u8> = [0xFEEF_04BDu32, 0x0001_0000, (310 << 16) | 9, 16 << 16]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        pe[0x2040..0x2040 + fixed.len()].copy_from_slice(&fixed);
        let layout = parse_pe_layout(&pe).expect("valid test PE");
        assert_eq!(module_version(pe.as_ptr(), &layout), Some([310, 9, 16, 0]));
    }
}
