//! AMD Radeon Anti-Lag 2 (`LARP_ANTILAG2=1`, or the F10 menu's
//! "Anti-Lag 2" row; off by default). The AMD driver delays the start of
//! each game tick just enough that the input it reads is as fresh as
//! possible when the frame reaches the screen, instead of the CPU running
//! ahead of a GPU-bound frame queue.
//!
//! Ported from ReVIctory (`10-revictory`) / larp-amd / jaxe (GPL-3.0-or-later),
//! following AMD's Anti-Lag 2 SDK (`ffx_antilag2_dx12.h`):
//! - `Initialize`: `AmdExtD3DCreateInterface(device, IID_IAmdExtAntiLagApi)`
//!   from already-loaded `amdxc64.dll`, then one `APIData_v1` with mode 2 (off).
//! - `Update(enable, maxFPS)` once per frame at `frame_game_state_ingame_tick_q`
//!   (`tick_start()`), before input is read.
//! - With FSR frame generation (`before_fg_present`): `MarkEndOfFrameRendering`
//!   (`APIData_v2`) + swap-chain private data `IID_IFfxAntiLag2Data` so FFX's
//!   swap chain paces real frames cleanly (`LARP_ANTILAG2_FG=0` pauses while
//!   frames are generated instead).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::{GUID, HRESULT, Interface};

/// `IAmdExtAntiLagApi` (`44085fbe-e839-40c5-bf38-0ebc5ab4d0a6`).
const IID_ANTI_LAG: GUID = GUID::from_u128(0x44085fbe_e839_40c5_bf38_0ebc5ab4d0a6);

/// The SDK's `APIData_v1` (32 bytes).
#[repr(C)]
struct ApiDataV1 {
    size: u32,
    version: u32,
    mode: u32,
    control: *const u8,
    control_len: u32,
    max_fps: u32,
}
const _: () = {
    assert!(size_of::<ApiDataV1>() == 32);
    assert!(std::mem::offset_of!(ApiDataV1, size) == 0);
    assert!(std::mem::offset_of!(ApiDataV1, version) == 4);
    assert!(std::mem::offset_of!(ApiDataV1, mode) == 8);
    assert!(std::mem::offset_of!(ApiDataV1, control) == 16);
    assert!(std::mem::offset_of!(ApiDataV1, control_len) == 24);
    assert!(std::mem::offset_of!(ApiDataV1, max_fps) == 28);
};

const MODE_ON: u32 = 1;
const MODE_OFF: u32 = 2;

impl ApiDataV1 {
    fn mode(mode: u32) -> ApiDataV1 {
        ApiDataV1 {
            size: size_of::<ApiDataV1>() as u32,
            version: 1,
            mode,
            control: std::ptr::null(),
            control_len: 0,
            max_fps: 0,
        }
    }
}

/// The SDK's `APIData_v2` (176 bytes): frame generation signals.
#[repr(C)]
struct ApiDataV2 {
    size: u32,
    version: u32,
    flags: u32,
    frame_idx: u64,
    reserved: [u64; 19],
}
const _: () = assert!(size_of::<ApiDataV2>() == 176);

#[cfg(test)]
const SIGNAL_FG_FRAME_TYPE: u32 = 1 << 2;
const SIGNAL_END_OF_FRAME: u32 = 1 << 5;

impl ApiDataV2 {
    fn flags(flags: u32) -> ApiDataV2 {
        ApiDataV2 {
            size: size_of::<ApiDataV2>() as u32,
            version: 2,
            flags,
            frame_idx: 0,
            reserved: [0; 19],
        }
    }
}

/// `IID_IFfxAntiLag2Data` (`5083ae5b-8070-4fca-8ee5-3582dd367d13`).
const IID_FFX_ANTI_LAG2_DATA: GUID = GUID::from_u128(0x5083ae5b_8070_4fca_8ee5_3582dd367d13);

#[repr(C)]
struct FfxAntiLag2Data {
    context: *const Api,
    enabled: bool,
}
const _: () = assert!(size_of::<FfxAntiLag2Data>() == 16);

#[repr(C)]
struct Vtbl {
    _query_interface: usize,
    _add_ref: usize,
    release: unsafe extern "system" fn(this: *mut c_void) -> u32,
    update_anti_lag_state:
        unsafe extern "system" fn(this: *mut c_void, data: *mut c_void) -> HRESULT,
}

#[repr(C)]
struct Api {
    raw: *mut c_void,
    enabled: AtomicBool,
    _max_fps: AtomicU32,
}
const _: () = assert!(size_of::<Api>() == 16);

// SAFETY: driver COM object called from game/render/present threads as documented by SDK;
// mode transitions are serialized under `GIVING`.
unsafe impl Send for Api {}
// SAFETY: as above.
unsafe impl Sync for Api {}

impl Api {
    fn call(&self, data: *mut c_void) -> HRESULT {
        // SAFETY: live interface from `AmdExtD3DCreateInterface`.
        unsafe {
            let vtbl = *self.raw.cast::<*const Vtbl>();
            ((*vtbl).update_anti_lag_state)(self.raw, data)
        }
    }

    fn update(&self, data: Option<&mut ApiDataV1>) -> HRESULT {
        self.call(data.map_or(std::ptr::null_mut(), |d| {
            std::ptr::from_mut(d).cast::<c_void>()
        }))
    }

    fn end_of_frame(&self) -> HRESULT {
        let mut data = ApiDataV2::flags(SIGNAL_END_OF_FRAME);
        self.call(std::ptr::from_mut(&mut data).cast::<c_void>())
    }
}

impl Drop for Api {
    fn drop(&mut self) {
        // SAFETY: single reference handed out by `AmdExtD3DCreateInterface`.
        unsafe {
            let vtbl = *self.raw.cast::<*const Vtbl>();
            ((*vtbl).release)(self.raw);
        }
    }
}

static WANTED: AtomicBool = AtomicBool::new(false);
static API: OnceLock<Result<Api, String>> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(false);
static PACED: AtomicU64 = AtomicU64::new(0);
static GIVING: Mutex<()> = Mutex::new(());
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Enables or disables AMD Anti-Lag 2 (from settings / F10 menu).
pub fn set(on: bool) {
    WANTED.store(on, Relaxed);
}

pub fn wanted() -> bool {
    WANTED.load(Relaxed)
}

fn should_run(wanted: bool, generating: bool, with_fg: bool) -> bool {
    wanted && (with_fg || !generating)
}

fn with_fg() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_ANTILAG2_FG")
            .or_else(|| std::env::var_os("VICTORY_ANTILAG2_FG"))
            .is_none_or(|v| v != "0")
    })
}

fn generating_fg() -> bool {
    crate::dlssfg::running().is_some() || crate::slfg::live() || crate::xefg::presents()
}

fn create(device: &ID3D12Device) -> Result<Api, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type Create = unsafe extern "system" fn(
        outer: *mut c_void,
        riid: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT;
    // SAFETY: checks already-loaded module; no reference taken.
    let module = unsafe { GetModuleHandleA(c"amdxc64.dll".as_ptr().cast()) };
    if module.is_null() {
        return Err(
            "amdxc64.dll is not loaded (not an AMD card, or not its D3D12 driver)".to_owned(),
        );
    }
    // SAFETY: loaded module and NUL-terminated name.
    let proc = unsafe { GetProcAddress(module, c"AmdExtD3DCreateInterface".as_ptr().cast()) }
        .ok_or_else(|| "the driver does not export AmdExtD3DCreateInterface".to_owned())?;
    // SAFETY: SDK export signature.
    let create: Create = unsafe { std::mem::transmute(proc) };
    let mut out = std::ptr::null_mut();
    // SAFETY: live device, IID, and local out slot.
    let hr = unsafe { create(device.as_raw(), &IID_ANTI_LAG, &mut out) };
    if hr.is_err() || out.is_null() {
        return Err(format!("the driver gave no IAmdExtAntiLagApi ({hr:?})"));
    }
    let api = Api {
        raw: out,
        enabled: AtomicBool::new(false),
        _max_fps: AtomicU32::new(0),
    };
    let hr = api.update(Some(&mut ApiDataV1::mode(MODE_OFF)));
    if hr.is_err() {
        return Err(format!(
            "the driver refused Anti-Lag 2's initialization ({hr:?})"
        ));
    }
    Ok(api)
}

fn api(make: bool) -> Option<&'static Api> {
    let made = if make {
        API.get_or_init(|| {
            let made = crate::host::host()
                .ok_or_else(|| "no host D3D12 device yet".to_owned())
                .and_then(|h| create(&h.device));
            match &made {
                Ok(_) => tracing::info!("Anti-Lag 2: AMD driver interface ready"),
                Err(why) => tracing::warn!("Anti-Lag 2 was asked for but is unavailable: {why}"),
            }
            made
        })
    } else {
        API.get()?
    };
    made.as_ref().ok()
}

/// Start of one game tick on the title's update thread, before pad input.
/// Costs one relaxed atomic load when disabled.
pub fn tick_start() {
    let wanted = WANTED.load(Relaxed);
    if !wanted && !ENABLED.load(Relaxed) {
        return;
    }
    let run = should_run(wanted, generating_fg(), with_fg());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    let was = ENABLED.load(Relaxed);
    if !run && !was {
        return;
    }
    let Some(api) = api(run) else {
        return;
    };
    if run != was {
        let hr = api.update(Some(&mut ApiDataV1::mode(if run {
            MODE_ON
        } else {
            MODE_OFF
        })));
        if hr.is_err() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    ?hr,
                    run,
                    "Anti-Lag 2: the driver refused a mode change (said once)"
                )
            });
            return;
        }
        ENABLED.store(run, Relaxed);
        api.enabled.store(run, Relaxed);
        if wanted {
            tracing::info!(
                "Anti-Lag 2 {}",
                if run {
                    "on"
                } else {
                    "paused while frames are generated"
                }
            );
        } else {
            tracing::info!("Anti-Lag 2 off");
        }
        if !run {
            return;
        }
    }
    let hr = api.update(None);
    if hr.is_err() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                ?hr,
                "Anti-Lag 2: the driver refused a frame's update (said once)"
            )
        });
    } else {
        PACED.fetch_add(1, Relaxed);
    }
}

/// Called right before presenting through a swap chain while FSR FG is active.
/// Marks end-of-frame rendering and attaches `IID_IFfxAntiLag2Data` private data.
pub(crate) fn before_fg_present(swap_chain: &IDXGISwapChain3) {
    let Some(Ok(api)) = API.get() else {
        return;
    };
    let on = ENABLED.load(Relaxed);
    if on {
        let hr = api.end_of_frame();
        if hr.is_err() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    ?hr,
                    "Anti-Lag 2: the driver refused a frame's end of rendering (said once)"
                )
            });
        }
    }
    let data = FfxAntiLag2Data {
        context: std::ptr::from_ref(api),
        enabled: on,
    };
    // SAFETY: swap chain copies the 16 bytes; `api` lives in static `API`.
    let set = unsafe {
        swap_chain.SetPrivateData(
            &IID_FFX_ANTI_LAG2_DATA,
            size_of::<FfxAntiLag2Data>() as u32,
            std::ptr::from_ref(&data).cast::<c_void>(),
        )
    };
    if let Err(e) = set {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = %e,
                "Anti-Lag 2: the swap chain took no Anti-Lag 2 data (said once)"
            )
        });
    }
    static TOLD: std::sync::Once = std::sync::Once::new();
    if on {
        TOLD.call_once(|| {
            tracing::info!(
                "Anti-Lag 2 with frame generation: frames' ends of rendering marked, swap chain given context"
            )
        });
    }
}

pub fn tick_hooked() {
    HOOKED.store(true, Relaxed);
}

pub fn amd_card() -> bool {
    crate::vendor::vendor() == crate::vendor::AMD
}

/// Honest runtime state for the F9 perf overlay (`39-larp-amd` `cf78829`, W8C-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    On,
    Paused,
    Unavailable,
    Waiting,
}

/// Structured status for the F9 perf overlay (`None` when Anti-Lag 2 is off).
pub fn panel_status() -> Option<(State, u64)> {
    if !WANTED.load(Relaxed) {
        return None;
    }
    if !HOOKED.load(Relaxed) || matches!(API.get(), Some(Err(_))) {
        return Some((State::Unavailable, 0));
    }
    if ENABLED.load(Relaxed) {
        Some((State::On, PACED.load(Relaxed)))
    } else if generating_fg() && !with_fg() {
        Some((State::Paused, PACED.load(Relaxed)))
    } else {
        Some((State::Waiting, PACED.load(Relaxed)))
    }
}

/// Status string for the F10 settings menu.
pub fn status() -> String {
    if !HOOKED.load(Relaxed) {
        return "Not available: the game tick hook is not in place for this executable.".to_owned();
    }
    if let Some(Err(why)) = API.get() {
        return format!("Unavailable: {why}.");
    }
    if !WANTED.load(Relaxed) {
        return if amd_card() {
            "Off. Applies at the next game tick.".to_owned()
        } else {
            "Off (AMD Radeon GPUs only).".to_owned()
        };
    }
    if ENABLED.load(Relaxed) {
        let with = if generating_fg() {
            " with frame generation"
        } else {
            ""
        };
        format!("On{with}: {} frames paced.", PACED.load(Relaxed))
    } else if generating_fg() && !with_fg() {
        "Paused while frame generation runs (LARP_ANTILAG2_FG=0).".to_owned()
    } else {
        "On from the next game tick (not in menus or loading screens).".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_runs_only_when_asked_and_steps_aside_for_generation_only_without_fg() {
        for with_fg in [false, true] {
            assert!(!should_run(false, false, with_fg));
            assert!(!should_run(false, true, with_fg));
            assert!(should_run(true, false, with_fg));
        }
        assert!(!should_run(true, true, false));
        assert!(should_run(true, true, true));
    }

    #[test]
    fn the_frame_generation_structs_are_as_the_sdk_has_them() {
        let d = ApiDataV2::flags(SIGNAL_END_OF_FRAME);
        assert_eq!(
            (d.size, d.version, d.flags, d.frame_idx),
            (176, 2, 0b10_0000, 0)
        );
        assert_eq!(std::mem::offset_of!(ApiDataV2, flags), 8);
        assert_eq!(std::mem::offset_of!(ApiDataV2, frame_idx), 16);
        assert_eq!(std::mem::offset_of!(ApiDataV2, reserved), 24);
        assert_eq!(SIGNAL_FG_FRAME_TYPE, 0b100);
        assert_eq!(std::mem::offset_of!(Api, raw), 0);
        assert_eq!(std::mem::offset_of!(Api, enabled), 8);
        assert_eq!(std::mem::offset_of!(Api, _max_fps), 12);
        assert_eq!(std::mem::offset_of!(FfxAntiLag2Data, enabled), 8);
        assert_eq!(
            IID_FFX_ANTI_LAG2_DATA,
            GUID::from_values(
                0x5083ae5b,
                0x8070,
                0x4fca,
                [0x8e, 0xe5, 0x35, 0x82, 0xdd, 0x36, 0x7d, 0x13]
            )
        );
    }

    #[test]
    fn the_sdk_struct_is_as_the_header_has_it() {
        let d = ApiDataV1::mode(MODE_ON);
        assert_eq!((d.size, d.version, d.mode, d.max_fps), (32, 1, 1, 0));
        assert_eq!(std::mem::offset_of!(ApiDataV1, control), 16);
        assert_eq!(std::mem::offset_of!(ApiDataV1, control_len), 24);
        assert_eq!(std::mem::offset_of!(ApiDataV1, max_fps), 28);
        assert_eq!(MODE_OFF, 2);
    }
}
