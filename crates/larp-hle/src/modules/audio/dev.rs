//! The title's WASAPI stream, hooked in-process (default ON for automatic WASAPI
//! recovery via `LARP_AUDIO_WASAPI_HOOK=0` opt-out, plus opt-in `LARP_AUDIO_LOCK`
//! and `LARP_AUDIO_DEVICE_MS`).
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
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering, Ordering::Relaxed};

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
const IID_SPATIAL_AUDIO_CLIENT: Guid = Guid {
    d1: 0xBBF8_E066,
    d2: 0xAAAA,
    d3: 0x49BE,
    d4: [0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F],
};

// WASAPI error codes & stream flags for COM auto-recovery (WP-BC11).
const AUDCLNT_E_UNSUPPORTED_FORMAT: i32 = 0x8889_0008_u32 as i32;
const AUDCLNT_E_DEVICE_IN_USE: i32 = 0x8889_000A_u32 as i32;
const AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED: i32 = 0x8889_000E_u32 as i32;
const AUDCLNT_E_ENDPOINT_CREATE_FAILED: i32 = 0x8889_000F_u32 as i32;
const AUDCLNT_E_SERVICE_NOT_RUNNING: i32 = 0x8889_0010_u32 as i32;
const E_ABORT: i32 = 0x8000_4004_u32 as i32;
const E_FAIL: i32 = 0x8000_4005_u32 as i32;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;

// `WL-B08` (`[CLEAN-ROOM]`): Windows 5.1 rear channel mask remap (`ksmedia.h`).
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const SPEAKER_BACK_LEFT: u32 = 0x0010;
const SPEAKER_BACK_RIGHT: u32 = 0x0020;
const SPEAKER_BACK_PAIR: u32 = SPEAKER_BACK_LEFT | SPEAKER_BACK_RIGHT;
const SPEAKER_SIDE_LEFT: u32 = 0x0200;
const SPEAKER_SIDE_RIGHT: u32 = 0x0400;
const SPEAKER_SIDE_PAIR: u32 = SPEAKER_SIDE_LEFT | SPEAKER_SIDE_RIGHT;

/// Remaps 5.1 `SPEAKER_SIDE_*` (`0x600`) -> `SPEAKER_BACK_*` (`0x30`) when a
/// 6-channel shared-mode Windows endpoint advertises a back-speaker 5.1 mix
/// format (`0x3F`), preventing WASAPI's matrix mixer from folding rear audio
/// into the front speakers (`WL-B08`, `[CLEAN-ROOM]`).
fn remap_51_side_to_back(
    req_channels: u16,
    req_mask: u32,
    mix_channels: u16,
    mix_mask: u32,
) -> Option<u32> {
    if req_channels != 6 || mix_channels != 6 {
        return None;
    }
    let req_has_side_only = (req_mask & SPEAKER_SIDE_PAIR) == SPEAKER_SIDE_PAIR
        && (req_mask & SPEAKER_BACK_PAIR) == 0;
    let mix_has_back_only = (mix_mask & SPEAKER_BACK_PAIR) == SPEAKER_BACK_PAIR
        && (mix_mask & SPEAKER_SIDE_PAIR) == 0;
    (req_has_side_only && mix_has_back_only)
        .then_some((req_mask & !SPEAKER_SIDE_PAIR) | SPEAKER_BACK_PAIR)
}

/// Reads `(channels, channel_mask, total_bytes)` from a `WAVEFORMATEXTENSIBLE`
/// pointer (`wFormatTag == 0xFFFE` and `cbSize >= 22`), if valid.
///
/// # Safety
/// `ptr` must point to a readable `WAVEFORMATEX` header (and `18 + cbSize` bytes
/// when `wFormatTag == 0xFFFE`).
unsafe fn read_extensible_header(ptr: *const c_void) -> Option<(u16, u32, usize)> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller guarantees valid `WAVEFORMATEX` header (`>= 18` bytes).
    unsafe {
        let b = ptr.cast::<u8>();
        let tag = b.cast::<u16>().read_unaligned();
        let channels = b.add(2).cast::<u16>().read_unaligned();
        let cb_size = b.add(16).cast::<u16>().read_unaligned();
        if tag != WAVE_FORMAT_EXTENSIBLE || cb_size < 22 {
            return None;
        }
        let mask = b.add(20).cast::<u32>().read_unaligned();
        Some((channels, mask, 18usize.saturating_add(usize::from(cb_size))))
    }
}

fn patch_extensible_mask(src: &[u8], new_mask: u32) -> Option<Vec<u8>> {
    if src.len() < 40 {
        return None;
    }
    let tag = u16::from_le_bytes([src[0], src[1]]);
    let cb_size = u16::from_le_bytes([src[16], src[17]]);
    if tag != WAVE_FORMAT_EXTENSIBLE || cb_size < 22 {
        return None;
    }
    let mut copy = src.to_vec();
    copy[20..24].copy_from_slice(&new_mask.to_le_bytes());
    Some(copy)
}

#[cfg(windows)]
fn co_task_mem_free(ptr: *const c_void) {
    if ptr.is_null() {
        return;
    }
    type CoFree = unsafe extern "system" fn(*const c_void);
    static FREE: OnceLock<usize> = OnceLock::new();
    let f = *FREE.get_or_init(|| ole(b"CoTaskMemFree\0"));
    if f != 0 {
        // SAFETY: valid `ole32!CoTaskMemFree` pointer freeing COM task memory.
        unsafe { std::mem::transmute::<usize, CoFree>(f)(ptr) };
    }
}

#[cfg(not(windows))]
fn co_task_mem_free(_ptr: *const c_void) {}

/// Opt-out switch `LARP_AUDIO_WASAPI_HOOK=0` (default ON for automatic WASAPI recovery).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_AUDIO_WASAPI_HOOK").map_or(true, |v| {
            !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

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

const ACTIVATE: usize = 3;
const RELEASE: usize = 2;
const INITIALIZE: usize = 3;
const GET_BUFFER_SIZE: usize = 4;
const GET_MIX_FORMAT: usize = 8;
const GET_DEVICE_PERIOD: usize = 9;
const GET_SERVICE: usize = 14;
const GET_BUFFER: usize = 3;

/// Per-vtable original method pointers, published via `OnceLock` before the
/// vtable slot is atomically swapped with `Release` ordering. Only installation
/// acquires `PATCH`; distinct COM implementations retain their own originals.
struct HookSlot([OnceLock<(usize, usize)>; 4]);

impl HookSlot {
    const fn new() -> Self {
        Self([const { OnceLock::new() }; 4])
    }

    fn original_for(&self, table: *mut usize) -> Option<usize> {
        let mut originals = self.0.iter().filter_map(OnceLock::get);
        if let Some(&(_, original)) = originals.clone().find(|(key, _)| *key == table as usize) {
            return Some(original);
        }
        // A copied vtable retains the hook; forward only when unambiguous.
        let &(_, original) = originals.next()?;
        originals.all(|&(_, other)| other == original).then_some(original)
    }

    #[cfg(windows)]
    fn install(&self, table: *mut usize, slot: usize, ours: usize) -> bool {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualProtect};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        static PATCH: Mutex<()> = Mutex::new(());
        let _guard = lock(&PATCH);
        if self.0.iter().filter_map(OnceLock::get).any(|(key, _)| *key == table as usize) {
            return true;
        }
        // SAFETY: callers supply a live, aligned COM vtable; PATCH serializes our writes.
        let (entry, original) = unsafe {
            let entry = table.add(slot);
            (entry, entry.read())
        };
        if original == ours {
            return self.original_for(table).is_some();
        }
        let Some(record) = self.0.iter().find(|record| record.get().is_none()) else {
            return false;
        };
        if !pin(table as usize) {
            return false;
        }
        // SAFETY: known COM slot in a pinned table, pointer-sized and naturally aligned.
        unsafe {
            let mut old: PAGE_PROTECTION_FLAGS = 0;
            if VirtualProtect(entry.cast(), size_of::<usize>(), PAGE_READWRITE, &mut old) == 0 {
                return false;
            }
            let _ = record.set((table as usize, original));
            AtomicUsize::from_ptr(entry).store(ours, Ordering::Release);
            let mut back: PAGE_PROTECTION_FLAGS = 0;
            VirtualProtect(entry.cast(), size_of::<usize>(), old, &mut back);
            FlushInstructionCache(GetCurrentProcess(), entry.cast(), size_of::<usize>());
        }
        true
    }
}

static HOOKS: [HookSlot; 5] = [const { HookSlot::new() }; 5];

#[derive(Clone, Copy)]
enum Hook {
    Release,
    Initialize,
    Service,
    GetBuffer,
    Activate,
}

fn original(h: Hook, this: Obj) -> Option<usize> {
    if this.is_null() {
        return None;
    }
    // SAFETY: a live COM object stores its vtable pointer in its first word.
    let table = unsafe { this.cast::<*mut usize>().read() };
    HOOKS[h as usize].original_for(table)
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
    let Some(f) = original(Hook::Release, this) else {
        return 0;
    };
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

unsafe extern "system" fn h_activate(
    this: Obj,
    iid: *const Guid,
    clsctx: u32,
    params: *const c_void,
    out: *mut Obj,
) -> i32 {
    let Some(orig) = original(Hook::Activate, this) else {
        return E_FAIL;
    };
    // SAFETY: the original `IMMDevice::Activate` method of this object.
    let f = unsafe { std::mem::transmute::<usize, ActivateFn>(orig) };
    let mut hr = unsafe { f(this, iid, clsctx, params, out) };
    const BACKOFF_MS: [u64; 3] = [50, 75, 100];
    for &delay in &BACKOFF_MS {
        if !matches!(
            hr,
            AUDCLNT_E_DEVICE_IN_USE
                | AUDCLNT_E_ENDPOINT_CREATE_FAILED
                | AUDCLNT_E_SERVICE_NOT_RUNNING
                | E_ABORT
        ) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(delay));
        // SAFETY: retrying the caller's activation arguments after transient failure.
        hr = unsafe { f(this, iid, clsctx, params, out) };
    }
    if hr < 0 {
        let iface = if iid.is_null() {
            "null"
        } else {
            // SAFETY: checked non-null.
            let g = unsafe { *iid };
            if g == IID_AUDIO_CLIENT {
                "IAudioClient"
            } else if g == IID_SPATIAL_AUDIO_CLIENT {
                "ISpatialAudioClient"
            } else {
                "other"
            }
        };
        tracing::warn!(
            hr = format_args!("{hr:#x}"),
            interface = iface,
            "audio device: IMMDevice::Activate failed"
        );
    }
    hr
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
    let Some(orig) = original(Hook::Initialize, this) else {
        return E_FAIL;
    };
    // SAFETY: the original method of this object.
    let f = unsafe { std::mem::transmute::<usize, InitFn>(orig) };
    let raise_to = i64::from(super::tuning().device_ms) * 10_000;
    let mut eff_mode = mode;
    let mut eff_flags = flags;
    let shared = eff_mode == 0;
    let asked = if shared && raise_to > duration {
        raise_to
    } else {
        duration
    };
    // `WL-B08` (`[CLEAN-ROOM]`): remap 5.1 `SPEAKER_SIDE_*` -> `SPEAKER_BACK_*` on a
    // local format copy when the shared-mode endpoint exposes a 5.1 back-speaker mask.
    let mut patched_format: Option<(Vec<u8>, u32, u32)> = None;
    if shared
        && let Some((req_ch, req_mask, total_bytes)) = unsafe { read_extensible_header(format) }
        && req_ch == 6
        && (req_mask & SPEAKER_SIDE_PAIR) == SPEAKER_SIDE_PAIR
        && (req_mask & SPEAKER_BACK_PAIR) == 0
    {
        let mut mix: *mut c_void = std::ptr::null_mut();
        // SAFETY: unhooked `IAudioClient::GetMixFormat` on live COM object.
        let mix_hr = unsafe {
            std::mem::transmute::<usize, MixFormatFn>(method(this, GET_MIX_FORMAT))(this, &mut mix)
        };
        if mix_hr >= 0 && !mix.is_null() {
            if let Some((mix_ch, mix_mask, _)) = unsafe { read_extensible_header(mix) }
                && let Some(new_mask) = remap_51_side_to_back(req_ch, req_mask, mix_ch, mix_mask)
            {
                // SAFETY: `read_extensible_header` verified `format` holds `total_bytes` bytes.
                let src = unsafe { std::slice::from_raw_parts(format.cast::<u8>(), total_bytes) };
                if let Some(copy) = patch_extensible_mask(src, new_mask) {
                    patched_format = Some((copy, req_mask, new_mask));
                }
            }
            co_task_mem_free(mix);
        }
    }
    let eff_format = patched_format
        .as_ref()
        .map_or(format, |(buf, _, _)| buf.as_ptr().cast::<c_void>());
    // SAFETY: the title's arguments (or local remapped 5.1 copy), duration perhaps longer.
    let mut hr = unsafe { f(this, eff_mode, eff_flags, asked, period, eff_format, session) };
    let mut refused = false;
    if hr < 0 && asked != duration {
        // SAFETY: fallback to the title's original requested duration.
        hr = unsafe { f(this, eff_mode, eff_flags, duration, period, eff_format, session) };
        refused = true;
    }
    if hr < 0 && patched_format.is_some() {
        // SAFETY: fallback to the title's unmodified format if WASAPI refused the remapped mask.
        hr = unsafe { f(this, eff_mode, eff_flags, duration, period, format, session) };
        patched_format = None;
    }
    if hr >= 0
        && let Some((_, old_mask, new_mask)) = patched_format.as_ref()
    {
        static SAID_51: AtomicU32 = AtomicU32::new(0);
        if SAID_51.fetch_add(1, Relaxed) < 4 {
            tracing::info!(
                old_mask = format_args!("{old_mask:#x}"),
                new_mask = format_args!("{new_mask:#x}"),
                "audio device: remapped 5.1 SPEAKER_SIDE_* -> SPEAKER_BACK_* to match Windows 5.1 back-speaker endpoint (WL-B08)"
            );
        }
    }
    // Auto-recover shared-mode unsupported format via WASAPI AUTOCONVERTPCM.
    if hr == AUDCLNT_E_UNSUPPORTED_FORMAT
        && eff_mode == 0
        && eff_flags & AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM == 0
    {
        let retry_flags = eff_flags | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // SAFETY: retrying in shared mode with Windows PCM format conversion enabled.
        let retry_hr = unsafe { f(this, 0, retry_flags, duration, period, format, session) };
        if retry_hr >= 0 {
            tracing::info!(
                orig_hr = format_args!("{hr:#x}"),
                "audio device: Initialize recovered via AUTOCONVERTPCM"
            );
            eff_flags = retry_flags;
            hr = retry_hr;
        }
    }
    // Auto-recover refused exclusive mode by falling back to shared mode + AUTOCONVERTPCM.
    if eff_mode == 1 && matches!(hr, AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED | AUDCLNT_E_DEVICE_IN_USE) {
        let retry_flags = eff_flags | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // SAFETY: retrying exclusive failure in shared mode with period 0.
        let retry_hr = unsafe { f(this, 0, retry_flags, duration, 0, format, session) };
        if retry_hr >= 0 {
            tracing::info!(
                orig_hr = format_args!("{hr:#x}"),
                "audio device: exclusive Initialize recovered via shared-mode fallback"
            );
            eff_mode = 0;
            eff_flags = retry_flags;
            hr = retry_hr;
        }
    }
    let (format_tag, channels, rate, block_align, bits) = if format.is_null() {
        (0u16, 0u16, 0u32, 0u32, 0u16)
    } else {
        // SAFETY: WAVEFORMATEX: wFormatTag@0, nChannels@2, nSamplesPerSec@4, nBlockAlign@12, wBitsPerSample@14.
        unsafe {
            let b = format.cast::<u8>();
            (
                b.cast::<u16>().read_unaligned(),
                b.add(2).cast::<u16>().read_unaligned(),
                b.add(4).cast::<u32>().read_unaligned(),
                u32::from(b.add(12).cast::<u16>().read_unaligned()),
                b.add(14).cast::<u16>().read_unaligned(),
            )
        }
    };
    if hr < 0 {
        tracing::warn!(
            hr = format_args!("{hr:#x}"),
            share_mode = eff_mode,
            stream_flags = format_args!("{eff_flags:#x}"),
            format_tag,
            channels,
            rate,
            bits,
            "audio device: IAudioClient::Initialize failed"
        );
        return hr;
    }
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
            "audio device: client initialized: {} mode, flags {eff_flags:#x}, asked {:.1} ms (period {:.1} ms), \
             {} ({} Hz, {channels} ch, {block_align} B/frame); buffer given {:.1} ms; device period {:.1} ms (min {:.1} ms)",
            if eff_mode == 0 { "shared" } else { "exclusive" },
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
    let Some(orig) = original(Hook::Service, this) else {
        return E_FAIL;
    };
    // SAFETY: the original method of this object.
    let hr = unsafe { std::mem::transmute::<usize, ServiceFn>(orig)(this, iid, out) };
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
    let Some(orig) = original(Hook::GetBuffer, this) else {
        return E_FAIL;
    };
    // SAFETY: the original method of this object.
    let hr = unsafe { std::mem::transmute::<usize, GetBufferFn>(orig)(this, frames, out) };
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
    HOOKS[hook as usize].install(table, slot, ours)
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
                    Ok(true) => tracing::info!(
                        "audio device: WASAPI hooks installed (Activate, Initialize, GetService, GetBuffer, Release)"
                    ),
                    Ok(false) => tracing::debug!("audio device: no render endpoint present; WASAPI hooks skipped"),
                    Err(why) => tracing::warn!("audio device: WASAPI hooks not installed: {why}"),
                });
            if let Err(e) = spawned {
                tracing::warn!(%e, "audio device: WASAPI hooks not installed: no thread");
            }
        });
    }
}

#[cfg(windows)]
fn probe() -> Result<bool, String> {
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
                // Headless / CI systems without an audio output endpoint: clean no-op.
                return Ok(None);
            }
            let device_table = *(device as *const *mut usize);
            let hr = std::mem::transmute::<usize, ActivateFn>(method(device, ACTIVATE))(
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
            if client_table == render_table
                || device_table == client_table
                || device_table == render_table
            {
                return Err("WASAPI device, audio client, and render client share a vtable".into());
            }
            Ok(Some((device_table, client_table, render_table)))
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
        let Some((device_table, client_table, render_table)) = result? else {
            return Ok(false);
        };
        if !pin(device_table as usize) || !pin(client_table as usize) || !pin(render_table as usize) {
            return Err("COM module could not be pinned".into());
        }
        let hooks: [(*mut usize, usize, usize, Hook); 5] = [
            (device_table, ACTIVATE, h_activate as ActivateFn as usize, Hook::Activate),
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
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wlb08_remaps_51_side_speakers_to_back_speakers_without_mutating_source() {
        const SIDE_51: u32 = 0x060F; // FL|FR|FC|LFE|SIDE_L|SIDE_R
        const BACK_51: u32 = 0x003F; // FL|FR|FC|LFE|BACK_L|BACK_R
        const SURROUND_71: u32 = 0x063F;

        assert_eq!(remap_51_side_to_back(6, SIDE_51, 6, BACK_51), Some(BACK_51));
        assert_eq!(remap_51_side_to_back(6, SIDE_51, 6, SIDE_51), None);
        assert_eq!(remap_51_side_to_back(6, BACK_51, 6, BACK_51), None);
        assert_eq!(remap_51_side_to_back(8, SURROUND_71, 8, SURROUND_71), None);
        assert_eq!(remap_51_side_to_back(2, 0x3, 6, BACK_51), None);
        assert_eq!(remap_51_side_to_back(6, SIDE_51, 2, 0x3), None);

        let mut wf = [0u8; 40];
        wf[0..2].copy_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        wf[2..4].copy_from_slice(&6u16.to_le_bytes());
        wf[16..18].copy_from_slice(&22u16.to_le_bytes());
        wf[20..24].copy_from_slice(&SIDE_51.to_le_bytes());
        let patched = patch_extensible_mask(&wf, BACK_51).expect("valid extensible format");
        assert_eq!(u32::from_le_bytes(wf[20..24].try_into().unwrap()), SIDE_51, "source untouched");
        assert_eq!(u32::from_le_bytes(patched[20..24].try_into().unwrap()), BACK_51);
        assert_eq!(patch_extensible_mask(&wf[..18], BACK_51), None);
    }
}
