//! The title's WASAPI stream, hooked in-process for opt-in `LARP_AUDIO_LOCK`
//! and `LARP_AUDIO_DEVICE_MS` (nothing here runs unless one of them is set).
//!
//! A background probe thread creates one temporary shared-mode render client,
//! pins the DLL holding the COM vtables, and patches `IAudioClient`
//! (`Release`, `Initialize`, `GetService`) and `IAudioRenderClient`
//! (`GetBuffer`) so:
//! - `LARP_AUDIO_DEVICE_MS=<ms>` raises shared-mode buffer durations shorter
//!   than `<ms>` (with clean fallback to the title's requested duration if
//!   WASAPI refuses);
//! - `LARP_AUDIO_LOCK` locks the WASAPI render staging buffer pages and the
//!   feeding thread's stack into the working set.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid {
    d1: 0xBCDE_0395,
    d2: 0xE52F,
    d3: 0x467C,
    d4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
};
const IID_MM_DEVICE_ENUMERATOR: Guid = Guid {
    d1: 0xA956_64D2,
    d2: 0x9614,
    d3: 0x4F35,
    d4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
};
const IID_AUDIO_CLIENT: Guid = Guid {
    d1: 0x1CB9_AD4C,
    d2: 0xDBFA,
    d3: 0x4C32,
    d4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
};
const IID_AUDIO_RENDER_CLIENT: Guid = Guid {
    d1: 0xF294_ACFC,
    d2: 0x3146,
    d3: 0x4483,
    d4: [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
};

type Obj = *mut c_void;
type ReleaseFn = unsafe extern "system" fn(Obj) -> u32;
type GetDefaultFn = unsafe extern "system" fn(Obj, u32, u32, *mut Obj) -> i32;
type ActivateFn = unsafe extern "system" fn(Obj, *const Guid, u32, *const c_void, *mut Obj) -> i32;
type InitFn = unsafe extern "system" fn(Obj, u32, u32, i64, i64, *const c_void, *const Guid) -> i32;
type U32OutFn = unsafe extern "system" fn(Obj, *mut u32) -> i32;
type MixFormatFn = unsafe extern "system" fn(Obj, *mut *mut c_void) -> i32;
type PeriodFn = unsafe extern "system" fn(Obj, *mut i64, *mut i64) -> i32;
type ServiceFn = unsafe extern "system" fn(Obj, *const Guid, *mut Obj) -> i32;
type GetBufferFn = unsafe extern "system" fn(Obj, u32, *mut *mut u8) -> i32;

const RELEASE: usize = 2;
const INITIALIZE: usize = 3;
const GET_BUFFER_SIZE: usize = 4;
const GET_MIX_FORMAT: usize = 8;
const GET_DEVICE_PERIOD: usize = 9;
const GET_SERVICE: usize = 14;
const GET_BUFFER: usize = 3;

static ORIGINAL: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

#[derive(Clone, Copy)]
enum Hook {
    Release,
    Initialize,
    Service,
    GetBuffer,
}

fn original(h: Hook) -> usize {
    ORIGINAL[h as usize].load(Relaxed)
}

fn method(obj: Obj, slot: usize) -> usize {
    // SAFETY: a live COM object: its first word is its vtable pointer.
    unsafe { *(*(obj as *const *const usize)).add(slot) }
}

static WATCHED_PTR: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Default)]
struct Client {
    ptr: usize,
    rate: u32,
    block_align: u32,
    given_us: u64,
}

static CLIENTS: Mutex<Vec<Client>> = Mutex::new(Vec::new());
static WATCHED: Mutex<Option<Client>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn frames_to_us(frames: u64, rate: u32) -> u64 {
    if rate == 0 {
        0
    } else {
        frames * 1_000_000 / u64::from(rate)
    }
}

unsafe extern "system" fn h_release(this: Obj) -> u32 {
    let f = original(Hook::Release);
    // SAFETY: the original method of this object.
    let call = || unsafe { std::mem::transmute::<usize, ReleaseFn>(f)(this) };
    if this as usize != WATCHED_PTR.load(Relaxed) {
        let left = call();
        if left == 0 {
            lock(&CLIENTS).retain(|c| c.ptr != this as usize);
        }
        return left;
    }
    let mut watched = lock(&WATCHED);
    let left = call();
    if left == 0 {
        *watched = None;
        WATCHED_PTR.store(0, Relaxed);
        lock(&CLIENTS).retain(|c| c.ptr != this as usize);
    }
    left
}

unsafe extern "system" fn h_initialize(
    this: Obj,
    mode: u32,
    flags: u32,
    duration: i64,
    period: i64,
    format: *const c_void,
    session: *const Guid,
) -> i32 {
    // SAFETY: the original method of this object.
    let f = unsafe { std::mem::transmute::<usize, InitFn>(original(Hook::Initialize)) };
    let raise_to = i64::from(super::tuning().device_ms) * 10_000;
    let shared = mode == 0;
    let asked = if shared && raise_to > duration {
        raise_to
    } else {
        duration
    };
    // SAFETY: the title's arguments, the buffer duration perhaps longer.
    let mut hr = unsafe { f(this, mode, flags, asked, period, format, session) };
    let mut refused = false;
    if hr < 0 && asked != duration {
        // SAFETY: fallback to the title's original requested duration.
        hr = unsafe { f(this, mode, flags, duration, period, format, session) };
        refused = true;
    }
    if hr < 0 {
        tracing::info!(hr = format_args!("{hr:#x}"), mode, "audio device: Initialize failed");
        return hr;
    }
    let (rate, block_align, channels) = if format.is_null() {
        (0, 0, 0)
    } else {
        // SAFETY: WAVEFORMATEX: channels at 2, rate at 4, block align at 12.
        unsafe {
            let b = format.cast::<u8>();
            (
                b.add(4).cast::<u32>().read_unaligned(),
                u32::from(b.add(12).cast::<u16>().read_unaligned()),
                b.add(2).cast::<u16>().read_unaligned(),
            )
        }
    };
    let mut frames = 0u32;
    let (mut default_period, mut min_period) = (0i64, 0i64);
    // SAFETY: unhooked methods of the now-initialized client.
    unsafe {
        std::mem::transmute::<usize, U32OutFn>(method(this, GET_BUFFER_SIZE))(this, &mut frames);
        std::mem::transmute::<usize, PeriodFn>(method(this, GET_DEVICE_PERIOD))(
            this,
            &mut default_period,
            &mut min_period,
        );
    }
    let given_us = frames_to_us(u64::from(frames), rate);
    let client = Client {
        ptr: this as usize,
        rate,
        block_align,
        given_us,
    };
    {
        let mut clients = lock(&CLIENTS);
        clients.retain(|c| c.ptr != this as usize);
        if clients.len() < 32 {
            clients.push(client);
        }
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Relaxed) < 8 {
        tracing::info!(
            "audio device: client initialized: {} mode, flags {flags:#x}, asked {:.1} ms (period {:.1} ms), \
             {} ({} Hz, {channels} ch, {block_align} B/frame); buffer given {:.1} ms; device period {:.1} ms (min {:.1} ms)",
            if shared { "shared" } else { "exclusive" },
            duration as f64 / 1e4,
            period as f64 / 1e4,
            match (asked != duration, refused) {
                (false, _) => "as asked".to_string(),
                (true, false) => format!("raised to {:.1} ms (LARP_AUDIO_DEVICE_MS)", asked as f64 / 1e4),
                (true, true) => "longer buffer (LARP_AUDIO_DEVICE_MS) refused: as asked".to_string(),
            },
            rate,
            given_us as f64 / 1e3,
            default_period as f64 / 1e4,
            min_period as f64 / 1e4,
        );
    }
    hr
}

unsafe extern "system" fn h_service(this: Obj, iid: *const Guid, out: *mut Obj) -> i32 {
    // SAFETY: the original method of this object.
    let hr = unsafe { std::mem::transmute::<usize, ServiceFn>(original(Hook::Service))(this, iid, out) };
    // SAFETY: the title's interface id.
    if hr >= 0 && !iid.is_null() && unsafe { *iid } == IID_AUDIO_RENDER_CLIENT {
        let client = lock(&CLIENTS)
            .iter()
            .find(|c| c.ptr == this as usize)
            .copied()
            .unwrap_or(Client {
                ptr: this as usize,
                ..Client::default()
            });
        *lock(&WATCHED) = Some(client);
        WATCHED_PTR.store(this as usize, Relaxed);
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 8 {
            tracing::info!(
                rate = client.rate,
                buffer_ms = format_args!("{:.1}", client.given_us as f64 / 1e3),
                "audio device: render stream attached"
            );
        }
    }
    hr
}

unsafe extern "system" fn h_get_buffer(this: Obj, frames: u32, out: *mut *mut u8) -> i32 {
    // SAFETY: the original method of this object.
    let hr = unsafe { std::mem::transmute::<usize, GetBufferFn>(original(Hook::GetBuffer))(this, frames, out) };
    if hr >= 0 && !out.is_null() && frames > 0 && super::lock::mode() != super::lock::Mode::Off {
        super::lock::this_thread_stack("the WASAPI feeding thread");
        let align = (*lock(&WATCHED)).map_or(8, |c| c.block_align.max(1));
        // SAFETY: written by the call.
        let at = unsafe { *out } as usize;
        if at != 0 {
            super::lock::region(super::lock::STAGING, at, frames as usize * align as usize);
        }
    }
    hr
}

#[cfg(windows)]
fn patch(table: *mut usize, slot: usize, ours: usize, hook: Hook) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualProtect};
    // SAFETY: a vtable entry in a pinned system COM DLL.
    unsafe {
        let entry = table.add(slot);
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        if VirtualProtect(entry.cast(), size_of::<usize>(), PAGE_READWRITE, &mut old) == 0 {
            return false;
        }
        ORIGINAL[hook as usize].store(entry.read_volatile(), Relaxed);
        entry.write_volatile(ours);
        let mut back: PAGE_PROTECTION_FLAGS = 0;
        VirtualProtect(entry.cast(), size_of::<usize>(), old, &mut back);
    }
    true
}

#[cfg(windows)]
fn pin(address: usize) -> bool {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_PIN, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: an address inside a loaded module.
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            address as *const u16,
            &mut module,
        ) != 0
    }
}

#[cfg(windows)]
fn ole(name: &[u8]) -> usize {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let dll: Vec<u16> = "ole32.dll".encode_utf16().chain([0]).collect();
    // SAFETY: system DLL from System32; NUL-terminated names.
    unsafe {
        let module = LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
        if module.is_null() {
            return 0;
        }
        GetProcAddress(module, name.as_ptr()).map_or(0, |f| f as usize)
    }
}

/// Installs the opt-in WASAPI hooks on a dedicated COM apartment thread (once).
pub(super) fn install() {
    #[cfg(windows)]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let spawned = std::thread::Builder::new()
                .name("larp audio device hooks".into())
                .spawn(|| match probe() {
                    Ok(()) => tracing::info!(
                        "audio device: WASAPI hooks installed (Initialize, GetService, GetBuffer, Release)"
                    ),
                    Err(why) => tracing::warn!("audio device: WASAPI hooks not installed: {why}"),
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "audio device: WASAPI hooks not installed: no thread");
            }
        });
    }
}

#[cfg(windows)]
fn probe() -> Result<(), String> {
    type CoInit = unsafe extern "system" fn(*const c_void, u32) -> i32;
    type CoCreate = unsafe extern "system" fn(*const Guid, Obj, u32, *const Guid, *mut Obj) -> i32;
    type CoFree = unsafe extern "system" fn(*const c_void);
    type CoUninit = unsafe extern "system" fn();
    const CLSCTX_ALL: u32 = 0x17;
    let (init, create, free, uninit) = (
        ole(b"CoInitializeEx\0"),
        ole(b"CoCreateInstance\0"),
        ole(b"CoTaskMemFree\0"),
        ole(b"CoUninitialize\0"),
    );
    if init == 0 || create == 0 || free == 0 || uninit == 0 {
        return Err("ole32 COM entry points not found".into());
    }
    // SAFETY: standard COM probe objects released before patching vtables.
    unsafe {
        let init: CoInit = std::mem::transmute(init);
        let create: CoCreate = std::mem::transmute(create);
        let free: CoFree = std::mem::transmute(free);
        let uninit: CoUninit = std::mem::transmute(uninit);
        let com = init(std::ptr::null(), 0);
        let release = |o: Obj| {
            if !o.is_null() {
                std::mem::transmute::<usize, ReleaseFn>(method(o, RELEASE))(o);
            }
        };
        let mut enumerator: Obj = std::ptr::null_mut();
        let mut device: Obj = std::ptr::null_mut();
        let mut client: Obj = std::ptr::null_mut();
        let mut render: Obj = std::ptr::null_mut();
        let mut format: *mut c_void = std::ptr::null_mut();
        let result = (|| {
            let hr = create(
                &CLSID_MM_DEVICE_ENUMERATOR,
                std::ptr::null_mut(),
                CLSCTX_ALL,
                &IID_MM_DEVICE_ENUMERATOR,
                &mut enumerator,
            );
            if hr < 0 {
                return Err(format!("no device enumerator ({hr:#x})"));
            }
            let hr = std::mem::transmute::<usize, GetDefaultFn>(method(enumerator, 4))(
                enumerator,
                0,
                0,
                &mut device,
            );
            if hr < 0 {
                return Err(format!("no default render device ({hr:#x})"));
            }
            let hr = std::mem::transmute::<usize, ActivateFn>(method(device, 3))(
                device,
                &IID_AUDIO_CLIENT,
                CLSCTX_ALL,
                std::ptr::null(),
                &mut client,
            );
            if hr < 0 {
                return Err(format!("no audio client ({hr:#x})"));
            }
            let hr = std::mem::transmute::<usize, MixFormatFn>(method(client, GET_MIX_FORMAT))(
                client,
                &mut format,
            );
            if hr < 0 || format.is_null() {
                return Err(format!("no mix format ({hr:#x})"));
            }
            let hr = std::mem::transmute::<usize, InitFn>(method(client, INITIALIZE))(
                client,
                0,
                0,
                1_000_000,
                0,
                format,
                std::ptr::null(),
            );
            if hr < 0 {
                return Err(format!("probe client Initialize failed ({hr:#x})"));
            }
            let hr = std::mem::transmute::<usize, ServiceFn>(method(client, GET_SERVICE))(
                client,
                &IID_AUDIO_RENDER_CLIENT,
                &mut render,
            );
            if hr < 0 {
                return Err(format!("no render client ({hr:#x})"));
            }
            let client_table = *(client as *const *mut usize);
            let render_table = *(render as *const *mut usize);
            if client_table == render_table {
                return Err("audio client and render client share one vtable".into());
            }
            Ok((client_table, render_table))
        })();
        release(render);
        release(client);
        release(device);
        release(enumerator);
        if !format.is_null() {
            free(format);
        }
        if com >= 0 {
            uninit();
        }
        let (client_table, render_table) = result?;
        if !pin(client_table as usize) || !pin(render_table as usize) {
            return Err("COM module could not be pinned".into());
        }
        let hooks: [(*mut usize, usize, usize, Hook); 4] = [
            (client_table, RELEASE, h_release as ReleaseFn as usize, Hook::Release),
            (client_table, INITIALIZE, h_initialize as InitFn as usize, Hook::Initialize),
            (client_table, GET_SERVICE, h_service as ServiceFn as usize, Hook::Service),
            (render_table, GET_BUFFER, h_get_buffer as GetBufferFn as usize, Hook::GetBuffer),
        ];
        for (table, slot, ours, hook) in hooks {
            if !patch(table, slot, ours, hook) {
                return Err(format!("vtable slot {slot} could not be made writable"));
            }
        }
    }
    Ok(())
}
