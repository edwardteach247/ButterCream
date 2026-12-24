//! Off-thread 1 Hz NVIDIA NVML GPU telemetry for the F9 Full overlay
//! (util%, °C, fan%, W / % power limit, core/mem MHz). Loads `nvml.dll`
//! from System32 only, matches the DXGI adapter PCI ID, and parks after
//! 2 s when the overlay is hidden (zero runtime cost when hidden).
//!
//! Ported from `06-cnf` (`gpustats.rs`, GPL-3.0-or-later).

use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

const EVERY: Duration = Duration::from_secs(1);
const IDLE: Duration = Duration::from_secs(2);
const STALE: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Reading {
    busy: Option<u32>,
    temperature: Option<u32>,
    fan: Option<u32>,
    power_mw: Option<u32>,
    limit_mw: Option<u32>,
    graphics_mhz: Option<u32>,
    memory_mhz: Option<u32>,
}

fn figure(value: Option<u32>, unit: &str, width: usize) -> String {
    match value {
        Some(v) => format!("{:>width$}", format!("{v}{unit}")),
        None => format!("{:>width$}", "-"),
    }
}

fn share(power: Option<u32>, limit: Option<u32>) -> Option<u32> {
    let (power, limit) = (u64::from(power?), u64::from(limit?));
    (limit > 0).then(|| u32::try_from((power * 100 + limit / 2) / limit).unwrap_or(u32::MAX))
}

fn text(reading: Option<&Reading>) -> [(&'static str, String); 3] {
    let r = reading.copied().unwrap_or_default();
    let watts = r.power_mw.map(|mw| mw.saturating_add(500) / 1000);
    [
        (
            "card",
            format!(
                "{}  {}  fan {}",
                figure(r.busy, "%", 4),
                figure(r.temperature, " C", 5),
                figure(r.fan, "%", 4)
            ),
        ),
        (
            "power",
            format!(
                "{}  {} of limit",
                figure(watts, " W", 5),
                figure(share(r.power_mw, r.limit_mw), "%", 4)
            ),
        ),
        (
            "core, mem",
            format!(
                "{} / {} MHz",
                figure(r.graphics_mhz, "", 4),
                figure(r.memory_mhz, "", 5)
            ),
        ),
    ]
}

enum Card {
    Looking,
    Absent,
    Read(Option<(Instant, Reading)>),
}

struct Shared {
    card: Card,
    asked: Option<Instant>,
}

static SHARED: Mutex<Shared> = Mutex::new(Shared {
    card: Card::Looking,
    asked: None,
});

fn shared() -> MutexGuard<'static, Shared> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

static THREAD: OnceLock<Option<Thread>> = OnceLock::new();

/// Keeps the 1 Hz GPU temperature/stats thread awake when the sleek F9 bar is showing.
pub(crate) fn poll_temps() {
    {
        let mut s = shared();
        s.asked = Some(Instant::now());
    }
    if let Some(thread) = THREAD.get_or_init(start) {
        thread.unpark();
    }
}

/// Structured snapshot of cached NVML GPU telemetry for the modernized F9 Full dashboard.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct GpuSnapshot {
    pub(crate) busy_pct: Option<u32>,
    pub(crate) temp_c: Option<u32>,
    pub(crate) fan_pct: Option<u32>,
    pub(crate) power_w: Option<u32>,
    pub(crate) power_limit_pct: Option<u32>,
    pub(crate) graphics_mhz: Option<u32>,
    pub(crate) memory_mhz: Option<u32>,
}

/// Returns the latest fresh cached NVML telemetry snapshot (and keeps the 1 Hz sampler awake).
pub(crate) fn snapshot() -> Option<GpuSnapshot> {
    let now = Instant::now();
    let reading = {
        let mut s = shared();
        s.asked = Some(now);
        match s.card {
            Card::Looking | Card::Absent => None,
            Card::Read(last) => recent(last, now),
        }
    };
    if let Some(thread) = THREAD.get_or_init(start) {
        thread.unpark();
    }
    reading.map(|r| GpuSnapshot {
        busy_pct: r.busy,
        temp_c: r.temperature,
        fan_pct: r.fan,
        power_w: r.power_mw.map(|mw| mw.saturating_add(500) / 1000),
        power_limit_pct: share(r.power_mw, r.limit_mw),
        graphics_mhz: r.graphics_mhz,
        memory_mhz: r.memory_mhz,
    })
}

/// Returns the latest cached NVML GPU utilization percent without spawning or waking if already idle.
pub(crate) fn cached_busy_pct() -> Option<u32> {
    let now = Instant::now();
    let s = shared();
    match s.card {
        Card::Read(last) => recent(last, now)?.busy,
        Card::Looking | Card::Absent => None,
    }
}

pub(crate) fn lines() -> Vec<(&'static str, String)> {
    let now = Instant::now();
    let reading = {
        let mut s = shared();
        s.asked = Some(now);
        match s.card {
            Card::Looking | Card::Absent => None,
            Card::Read(last) => Some(recent(last, now)),
        }
    };
    if let Some(thread) = THREAD.get_or_init(start) {
        thread.unpark();
    }
    match reading {
        Some(reading) => text(reading.as_ref()).into(),
        None => Vec::new(),
    }
}

fn recent(last: Option<(Instant, Reading)>, now: Instant) -> Option<Reading> {
    last.filter(|&(at, _)| now.saturating_duration_since(at) < STALE)
        .map(|(_, r)| r)
}

fn start() -> Option<Thread> {
    match std::thread::Builder::new()
        .name("larp-gpu-stats".into())
        .spawn(run)
    {
        Ok(handle) => Some(handle.thread().clone()),
        Err(error) => {
            tracing::info!(%error, "card stats: failed to spawn telemetry thread");
            shared().card = Card::Absent;
            None
        }
    }
}

enum Backend {
    Nvml(Nvml, Device),
    Adl(AdlTemps),
}

fn run() {
    let mut backend = match Nvml::open(adapter()) {
        Ok((nvml, device)) => Backend::Nvml(nvml, device),
        Err(why) => {
            if let Some(adl) = AdlTemps::open() {
                tracing::info!("card stats: F9 overlay reading AMD GPU edge/hotspot temps via ADL2");
                Backend::Adl(adl)
            } else {
                tracing::info!("card stats: {why}; NVML/ADL2 telemetry disabled");
                shared().card = Card::Absent;
                return;
            }
        }
    };
    if matches!(backend, Backend::Nvml(..)) {
        shared().card = Card::Read(None);
    } else {
        shared().card = Card::Absent;
    }
    loop {
        let asked = shared().asked;
        if asked.is_none_or(|at| at.elapsed() >= IDLE) {
            std::thread::park();
            continue;
        }
        match &mut backend {
            Backend::Nvml(nvml, device) => {
                let reading = nvml.read(*device);
                crate::overlay::perf::set_gpu_temps(
                    reading.temperature.map(|t| t as i32),
                    None,
                );
                if let Card::Read(last) = &mut shared().card {
                    *last = Some((Instant::now(), reading));
                }
            }
            Backend::Adl(adl) => {
                if let Some((edge, hotspot)) = adl.read() {
                    crate::overlay::perf::set_gpu_temps(edge, hotspot);
                }
            }
        }
        std::thread::sleep(EVERY);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pci {
    ids: u32,
    subsystem: u32,
}

const NVIDIA: u32 = 0x10DE;

fn adapter() -> Option<Pci> {
    let host = crate::host::host()?;
    // SAFETY: live host device and standard DXGI factory query by adapter LUID.
    unsafe {
        let luid = host.device.GetAdapterLuid();
        let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(luid).ok()?;
        let d = adapter.GetDesc1().ok()?;
        Some(Pci {
            ids: (d.DeviceId & 0xFFFF) << 16 | (d.VendorId & 0xFFFF),
            subsystem: d.SubSysId,
        })
    }
}

fn pick(adapter: Option<Pci>, cards: &[Pci]) -> Option<usize> {
    let Some(a) = adapter else {
        return (cards.len() == 1).then_some(0);
    };
    let alike: Vec<usize> = (0..cards.len()).filter(|&i| cards[i].ids == a.ids).collect();
    let same: Vec<usize> = alike
        .iter()
        .copied()
        .filter(|&i| cards[i].subsystem == a.subsystem)
        .collect();
    match (alike.as_slice(), same.as_slice()) {
        ([one], _) | (_, [one]) => Some(*one),
        _ => None,
    }
}

type Device = *mut c_void;
type Status = i32;
const SUCCESS: Status = 0;
const TEMPERATURE_GPU: u32 = 0;
const CLOCK_GRAPHICS: u32 = 0;
const CLOCK_MEM: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct PciInfo {
    _bus_id_legacy: [u8; 16],
    _domain: u32,
    bus: u32,
    _device: u32,
    pci_device_id: u32,
    pci_sub_system_id: u32,
    _bus_id: [u8; 32],
}
const _: () = assert!(size_of::<PciInfo>() == 68);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Utilization {
    gpu: u32,
    _memory: u32,
}
const _: () = assert!(size_of::<Utilization>() == 8);

type Query = unsafe extern "C" fn(Device, *mut u32) -> Status;
type QueryOf = unsafe extern "C" fn(Device, u32, *mut u32) -> Status;

struct Nvml {
    temperature: QueryOf,
    power: Query,
    limit: Query,
    clock: QueryOf,
    fan: Query,
    utilization: unsafe extern "C" fn(Device, *mut Utilization) -> Status,
}

impl Nvml {
    fn open(adapter: Option<Pci>) -> Result<(Nvml, Device), String> {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let name: Vec<u16> = "nvml.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated DLL name searched in System32 only.
        let module =
            unsafe { LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            return Err("no nvml.dll in System32".into());
        }
        macro_rules! export {
            ($name:literal as $ty:ty) => {{
                // SAFETY: loaded NVML module and NUL-terminated export name.
                let f = unsafe { GetProcAddress(module, concat!($name, "\0").as_ptr()) }
                    .ok_or(concat!("nvml.dll has no ", $name))?;
                // SAFETY: documented NVML C ABI signature.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, $ty>(f) }
            }};
        }
        let init = export!("nvmlInit_v2" as unsafe extern "C" fn() -> Status);
        let shutdown = export!("nvmlShutdown" as unsafe extern "C" fn() -> Status);
        let count = export!("nvmlDeviceGetCount_v2" as unsafe extern "C" fn(*mut u32) -> Status);
        let handle =
            export!("nvmlDeviceGetHandleByIndex_v2" as unsafe extern "C" fn(u32, *mut Device) -> Status);
        let pci_info =
            export!("nvmlDeviceGetPciInfo_v3" as unsafe extern "C" fn(Device, *mut PciInfo) -> Status);
        let nvml = Nvml {
            temperature: export!("nvmlDeviceGetTemperature" as QueryOf),
            power: export!("nvmlDeviceGetPowerUsage" as Query),
            limit: export!("nvmlDeviceGetEnforcedPowerLimit" as Query),
            clock: export!("nvmlDeviceGetClockInfo" as QueryOf),
            fan: export!("nvmlDeviceGetFanSpeed" as Query),
            utilization: export!(
                "nvmlDeviceGetUtilizationRates" as unsafe extern "C" fn(Device, *mut Utilization) -> Status
            ),
        };
        // SAFETY: NVML initialization.
        let status = unsafe { init() };
        if status != SUCCESS {
            return Err(format!("nvmlInit_v2 failed ({status})"));
        }
        let mut n = 0u32;
        // SAFETY: NVML initialized.
        if unsafe { count(&mut n) } != SUCCESS {
            n = 0;
        }
        let mut cards: Vec<(Device, PciInfo)> = Vec::new();
        for index in 0..n {
            let mut device: Device = std::ptr::null_mut();
            // SAFETY: valid device index.
            if unsafe { handle(index, &mut device) } != SUCCESS {
                continue;
            }
            // SAFETY: plain C struct.
            let mut info: PciInfo = unsafe { std::mem::zeroed() };
            // SAFETY: valid device handle.
            if unsafe { pci_info(device, &mut info) } == SUCCESS {
                cards.push((device, info));
            }
        }
        let ids: Vec<Pci> = cards
            .iter()
            .map(|(_, info)| Pci {
                ids: info.pci_device_id,
                subsystem: info.pci_sub_system_id,
            })
            .collect();
        if let Some(i) = pick(adapter, &ids) {
            let (device, info) = cards[i];
            tracing::info!(
                ids = format_args!("{:#010x}", info.pci_device_id),
                bus = info.bus,
                "card stats: F9 overlay reading GPU via NVML"
            );
            return Ok((nvml, device));
        }
        let why = match adapter {
            _ if ids.is_empty() => "NVML found no NVIDIA card".to_owned(),
            Some(a) if (a.ids & 0xFFFF) != NVIDIA => {
                format!("GPU is not NVIDIA (vendor {:#06x})", a.ids & 0xFFFF)
            }
            _ => "could not match DXGI adapter to NVML device".to_owned(),
        };
        // SAFETY: matching shutdown.
        unsafe { shutdown() };
        Err(why)
    }

    fn read(&self, device: Device) -> Reading {
        let one = |query: Query| {
            let mut v = 0;
            // SAFETY: live NVML device handle.
            (unsafe { query(device, &mut v) } == SUCCESS).then_some(v)
        };
        let of = |query: QueryOf, which: u32| {
            let mut v = 0;
            // SAFETY: live NVML device handle.
            (unsafe { query(device, which, &mut v) } == SUCCESS).then_some(v)
        };
        let mut rates = Utilization::default();
        // SAFETY: live NVML device handle.
        let busy = (unsafe { (self.utilization)(device, &mut rates) } == SUCCESS).then_some(rates.gpu);
        Reading {
            busy,
            temperature: of(self.temperature, TEMPERATURE_GPU),
            fan: one(self.fan),
            power_mw: one(self.power),
            limit_mw: one(self.limit),
            graphics_mhz: of(self.clock, CLOCK_GRAPHICS),
            memory_mhz: of(self.clock, CLOCK_MEM),
        }
    }
}

/// Optional AMD ADL2 GPU temperature reader (`atiadlxx.dll`, System32-only).
/// Dynamically loaded so non-AMD systems omit AMD temperature sensors cleanly.
struct AdlTemps {
    ctx: *mut c_void,
    adapter: i32,
    query_pm_log: unsafe extern "C" fn(*mut c_void, i32, *mut AdlPmLogOutput) -> i32,
}

// SAFETY: `ctx` is an opaque ADL2 handle owned solely by the dedicated `larp-gpu-stats` thread.
unsafe impl Send for AdlTemps {}

#[repr(C)]
#[derive(Clone, Copy)]
struct AdlSingleSensor {
    supported: i32,
    value: i32,
}

#[repr(C)]
struct AdlPmLogOutput {
    size: i32,
    sensors: [AdlSingleSensor; 256],
}

unsafe extern "C" fn adl_malloc(size: i32) -> *mut c_void {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapAlloc};
    // SAFETY: allocates from the process heap with a positive byte size.
    unsafe { HeapAlloc(GetProcessHeap(), 0, size.max(1) as usize) }
}

impl AdlTemps {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let name: Vec<u16> = "atiadlxx.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated DLL name searched in System32 only.
        unsafe {
            let dll = LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if dll.is_null() {
                return None;
            }
            type CreateFn = unsafe extern "C" fn(
                unsafe extern "C" fn(i32) -> *mut c_void,
                i32,
                *mut *mut c_void,
            ) -> i32;
            type NumAdaptersFn = unsafe extern "C" fn(*mut c_void, *mut i32) -> i32;
            type ActiveFn = unsafe extern "C" fn(*mut c_void, i32, *mut i32) -> i32;
            type QueryPmFn = unsafe extern "C" fn(*mut c_void, i32, *mut AdlPmLogOutput) -> i32;

            let create: CreateFn = std::mem::transmute(GetProcAddress(dll, c"ADL2_Main_Control_Create".as_ptr().cast())?);
            let num_fn: NumAdaptersFn =
                std::mem::transmute(GetProcAddress(dll, c"ADL2_Adapter_NumberOfAdapters_Get".as_ptr().cast())?);
            let active_fn: ActiveFn =
                std::mem::transmute(GetProcAddress(dll, c"ADL2_Adapter_Active_Get".as_ptr().cast())?);
            let query_pm_log: QueryPmFn =
                std::mem::transmute(GetProcAddress(dll, c"ADL2_New_QueryPMLogData_Get".as_ptr().cast())?);

            let mut ctx: *mut c_void = std::ptr::null_mut();
            if create(adl_malloc, 1, &mut ctx) != 0 || ctx.is_null() {
                return None;
            }
            let mut count = 0i32;
            if num_fn(ctx, &mut count) != 0 || count <= 0 {
                return None;
            }
            for idx in 0..count {
                let mut active = 0i32;
                if active_fn(ctx, idx, &mut active) == 0 && active != 0 {
                    return Some(Self { ctx, adapter: idx, query_pm_log });
                }
            }
            None
        }
    }

    fn read(&mut self) -> Option<(Option<i32>, Option<i32>)> {
        const EDGE_IDX: usize = 8;
        const HOTSPOT_IDX: usize = 9;
        let mut out = AdlPmLogOutput {
            size: size_of::<AdlPmLogOutput>() as i32,
            sensors: [AdlSingleSensor { supported: 0, value: 0 }; 256],
        };
        // SAFETY: `ctx` and `adapter` validated in `open()`; `out.size` matches struct size.
        if unsafe { (self.query_pm_log)(self.ctx, self.adapter, &mut out) } != 0 {
            return None;
        }
        let valid = |s: AdlSingleSensor| (s.supported != 0 && (1..=150).contains(&s.value)).then_some(s.value);
        let edge = valid(out.sensors[EDGE_IDX]);
        let hotspot = valid(out.sensors[HOTSPOT_IDX]);
        (edge.is_some() || hotspot.is_some()).then_some((edge, hotspot))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_nvml_rows_and_matches_pci() {
        let r = Reading {
            busy: Some(97),
            temperature: Some(67),
            fan: Some(38),
            power_mw: Some(285_400),
            limit_mw: Some(320_000),
            graphics_mhz: Some(2715),
            memory_mhz: Some(11501),
        };
        let rows = text(Some(&r));
        assert_eq!(rows[0].1, " 97%   67 C  fan  38%");
        assert_eq!(rows[1].1, "285 W   89% of limit");
        assert_eq!(rows[2].1, "2715 / 11501 MHz");
        let a = Pci { ids: 0x2208_10DE, subsystem: 0x1234_10DE };
        assert_eq!(pick(Some(a), &[a]), Some(0));
    }
}
