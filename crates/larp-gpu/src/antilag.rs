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

use windows::Win32::Foundation::{S_FALSE, S_OK};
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
static GIVEN: AtomicU32 = AtomicU32::new(NONE);
static ASKED: AtomicBool = AtomicBool::new(false);
static PACED: AtomicU64 = AtomicU64::new(0);
static GIVING: Mutex<()> = Mutex::new(());
static HOOKED: AtomicBool = AtomicBool::new(false);

const NONE: u32 = u32::MAX;
/// Consecutive `MODE_ON` refusals tolerated before stopping retries until
/// Anti-Lag 2 is toggled off and back on (`02-larpcity 29b2e61cd`, `#237`).
const MAX_ENABLE_REFUSALS: u32 = 3;
/// Consecutive driver `Update()` stalls exceeding [`SLOW_UPDATE_MS`] before
/// backing off Anti-Lag 2 for the current enable cycle.
const SLOW_UPDATE_LIMIT: u32 = 3;
const SLOW_UPDATE_MS: u64 = 100;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RefusalState {
    epoch: u64,
    count: u32,
    slow_streak: u32,
    slow_tripped: bool,
    last_hr: Option<HRESULT>,
}

impl RefusalState {
    fn reset(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.count = 0;
        self.slow_streak = 0;
        self.slow_tripped = false;
        self.last_hr = None;
    }

    fn clear_refusals(&mut self) {
        self.count = 0;
        self.last_hr = None;
    }

    fn record_latency(&mut self, elapsed: std::time::Duration) -> bool {
        if elapsed >= std::time::Duration::from_millis(SLOW_UPDATE_MS) {
            self.slow_streak = self.slow_streak.saturating_add(1).min(SLOW_UPDATE_LIMIT);
            if self.slow_streak >= SLOW_UPDATE_LIMIT && !self.slow_tripped {
                self.slow_tripped = true;
                return true;
            }
        } else {
            self.slow_streak = 0;
        }
        false
    }

    fn record(&mut self, hr: HRESULT) -> bool {
        let was_capped = self.is_capped();
        self.count = self.count.saturating_add(1).min(MAX_ENABLE_REFUSALS);
        self.last_hr = Some(hr);
        !was_capped && self.is_capped()
    }

    fn is_capped(&self) -> bool {
        self.count >= MAX_ENABLE_REFUSALS || self.slow_tripped
    }

    fn capped_hr(&self) -> Option<HRESULT> {
        self.is_capped().then_some(self.last_hr).flatten()
    }
}

/// Tracks consecutive refused enable attempts and the last refusal `HRESULT`.
/// Lock order: `GIVING` then `REFUSAL`. Never hold `REFUSAL` across driver calls.
static REFUSAL: Mutex<RefusalState> = Mutex::new(RefusalState {
    epoch: 0,
    count: 0,
    slow_streak: 0,
    slow_tripped: false,
    last_hr: None,
});

fn set_wanted(on: bool, wanted: &AtomicBool, refusal: &Mutex<RefusalState>) {
    let mut state = refusal.lock().unwrap_or_else(PoisonError::into_inner);
    if wanted.swap(on, Relaxed) != on {
        state.reset();
    }
}

fn enable_refusal_reason(hr: HRESULT) -> String {
    format!("driver refused Anti-Lag 2 initialization ({hr:?})")
}

/// Enables or disables AMD Anti-Lag 2 (from settings / F10 menu).
/// Toggling resets any accumulated enable refusal cap for a fresh 3-attempt window.
pub fn set(on: bool) {
    set_wanted(on, &WANTED, &REFUSAL);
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
    if hr != S_OK || out.is_null() {
        return Err(format!("the driver gave no IAmdExtAntiLagApi ({hr:?})"));
    }
    // Keep the initial mode update out of `API`'s `OnceLock` so transient
    // refusals retry up to `MAX_ENABLE_REFUSALS` times in `tick_start()`
    // (`02-larpcity 29b2e61cd`).
    Ok(Api {
        raw: out,
        enabled: AtomicBool::new(false),
        _max_fps: AtomicU32::new(0),
    })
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
    if !wanted && GIVEN.load(Relaxed) != MODE_ON {
        return;
    }
    let run = should_run(wanted, generating_fg(), with_fg());
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(api) = api(run) else {
        return;
    };
    let hr = update_tick(
        wanted,
        run,
        &GIVEN,
        &ASKED,
        &ENABLED,
        Some(&api.enabled),
        &PACED,
        &REFUSAL,
        |data| api.update(data),
    );
    if hr != S_OK {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                ?hr,
                run,
                "Anti-Lag 2: the driver refused a tick's update (said once)"
            )
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn update_tick(
    wanted: bool,
    run: bool,
    given: &AtomicU32,
    asked: &AtomicBool,
    enabled: &AtomicBool,
    api_enabled: Option<&AtomicBool>,
    paced: &AtomicU64,
    refusal: &Mutex<RefusalState>,
    mut update: impl FnMut(Option<&mut ApiDataV1>) -> HRESULT,
) -> HRESULT {
    if !wanted {
        let mut state = refusal.lock().unwrap_or_else(PoisonError::into_inner);
        if state.count != 0 || state.last_hr.is_some() || state.slow_streak != 0 || state.slow_tripped {
            state.reset();
        }
    }
    let previous = given.load(Relaxed);
    if !run && previous != MODE_ON {
        return S_OK;
    }
    let mode = if run { MODE_ON } else { MODE_OFF };
    // Require exact `S_OK` (not `!hr.is_err()`, avoiding `S_FALSE` misread per
    // `ffx_antilag2_dx12.h`) on mode changes, capping consecutive `MODE_ON`
    // refusals at `MAX_ENABLE_REFUSALS` (`02-larpcity 29b2e61cd`, `#237`).
    if previous != mode {
        let seen_epoch = if mode == MODE_ON {
            let state = refusal.lock().unwrap_or_else(PoisonError::into_inner);
            if state.is_capped() {
                return S_OK;
            }
            Some(state.epoch)
        } else {
            None
        };
        let hr = update(Some(&mut ApiDataV1::mode(mode)));
        if hr != S_OK {
            if let Some(epoch) = seen_epoch {
                let newly_capped = {
                    let mut state = refusal.lock().unwrap_or_else(PoisonError::into_inner);
                    state.epoch == epoch && state.record(hr)
                };
                if newly_capped {
                    tracing::info!(
                        "Anti-Lag 2: stopping enable retries after {MAX_ENABLE_REFUSALS} consecutive refused attempts ({hr:?}); toggle off and on to retry"
                    );
                }
            }
            return hr;
        }
        if let Some(epoch) = seen_epoch {
            let mut state = refusal.lock().unwrap_or_else(PoisonError::into_inner);
            if state.epoch == epoch {
                state.clear_refusals();
            }
        }
        if previous == NONE {
            tracing::info!("Anti-Lag 2 active");
        } else if wanted != asked.load(Relaxed) {
            tracing::info!("Anti-Lag 2 {}", if run { "on" } else { "off" });
        } else {
            tracing::info!(
                "Anti-Lag 2: frame generation {}",
                if run { "stopped, on again" } else { "started, off" }
            );
        }
        asked.store(wanted, Relaxed);
        given.store(mode, Relaxed);
        enabled.store(run, Relaxed);
        if let Some(flag) = api_enabled {
            flag.store(run, Relaxed);
        }
        if !run {
            return S_OK;
        }
    }
    // Null pacing update accepts both `S_OK` and `S_FALSE` per AMD SDK.
    // Repro-gated 3x >100 ms backoff stops driver stalls from freezing game ticks.
    if refusal.lock().unwrap_or_else(PoisonError::into_inner).slow_tripped {
        return S_OK;
    }
    let started = std::time::Instant::now();
    let hr = update(None);
    let elapsed = started.elapsed();
    let tripped = refusal.lock().unwrap_or_else(PoisonError::into_inner).record_latency(elapsed);
    if tripped {
        tracing::warn!(
            elapsed_ms = elapsed.as_millis() as u64,
            "Anti-Lag 2: pausing updates after {SLOW_UPDATE_LIMIT} consecutive >{SLOW_UPDATE_MS}ms stalls; toggle off/on to retry"
        );
    }
    if hr == S_OK || hr == S_FALSE {
        paced.fetch_add(1, Relaxed);
        S_OK
    } else {
        hr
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
    if !HOOKED.load(Relaxed)
        || matches!(API.get(), Some(Err(_)))
        || REFUSAL.lock().unwrap_or_else(PoisonError::into_inner).capped_hr().is_some()
    {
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

/// True when AMD Anti-Lag 2 is initialized and actively pacing or armed.
pub fn ready() -> bool {
    matches!(panel_status(), Some((State::On | State::Waiting, _)))
}

fn no_waitable_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_ANTILAG_NO_WAITABLE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

#[inline]
const fn suppresses_waitable_for(al_ready: bool, env_no_waitable: bool) -> bool {
    al_ready && env_no_waitable
}

/// True when `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` should be omitted
/// because AMD Anti-Lag 2 owns latency pacing (`HA-PF8 #2`, `66-native 49bf62b3`).
/// Opt out via `LARP_ANTILAG_NO_WAITABLE=0`.
pub fn suppresses_waitable_object() -> bool {
    let omit = suppresses_waitable_for(ready(), no_waitable_env_on());
    if omit {
        crate::frame::cadence_engine::note_al2_waitable_omitted();
    }
    omit
}

fn status_for(
    hooked: bool,
    wanted: bool,
    amd: bool,
    api_state: Option<Result<(), &str>>,
    enabled: bool,
    generating: bool,
    allow_fg: bool,
    paced: u64,
    refusal: &Mutex<RefusalState>,
) -> String {
    if !hooked {
        return "Not available: the game tick hook is not in place for this executable.".to_owned();
    }
    if let Some(Err(why)) = api_state {
        return format!("Unavailable: {why}.");
    }
    if !wanted {
        return if amd {
            "Off. Applies at the next game tick.".to_owned()
        } else {
            "Off (AMD Radeon GPUs only).".to_owned()
        };
    }
    if let Some(hr) = refusal.lock().unwrap_or_else(PoisonError::into_inner).capped_hr() {
        return format!("Unavailable: {}.", enable_refusal_reason(hr));
    }
    if enabled {
        let with = if generating { " with frame generation" } else { "" };
        format!("On{with}: {paced} frames paced.")
    } else if generating && !allow_fg {
        "Paused while frame generation runs (LARP_ANTILAG2_FG=0).".to_owned()
    } else {
        "On from the next game tick (not in menus or loading screens).".to_owned()
    }
}

/// Status string for the F10 settings menu.
pub fn status() -> String {
    let api_state = API.get().map(|res| res.as_ref().map(|_| ()).map_err(String::as_str));
    status_for(
        HOOKED.load(Relaxed),
        WANTED.load(Relaxed),
        amd_card(),
        api_state,
        ENABLED.load(Relaxed),
        generating_fg(),
        with_fg(),
        PACED.load(Relaxed),
        &REFUSAL,
    )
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

    #[test]
    fn settings_require_s_ok_pacing_accepts_s_false_and_refusals_cap_at_three() {
        use windows::Win32::Foundation::{E_FAIL, E_NOTIMPL};

        let wanted = AtomicBool::new(false);
        let given = AtomicU32::new(NONE);
        let asked = AtomicBool::new(false);
        let enabled = AtomicBool::new(false);
        let paced = AtomicU64::new(0);
        let refusal = Mutex::new(RefusalState::default());

        // `S_FALSE` on `MODE_ON` is treated as a refusal (not accepted), while `S_FALSE` on pacing succeeds.
        set_wanted(true, &wanted, &refusal);
        let mut calls = Vec::new();
        let hr = update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |d| {
            calls.push(d.map(|v| v.mode));
            S_FALSE
        });
        assert_eq!(hr, S_FALSE);
        assert_eq!(calls, [Some(MODE_ON)]);
        assert_eq!(given.load(Relaxed), NONE);
        assert!(!enabled.load(Relaxed));

        // Succeeding before the 3-refusal cap clears refusal count and paces with S_FALSE.
        calls.clear();
        let hr = update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |d| {
            calls.push(d.as_ref().map(|v| v.mode));
            if d.is_some() { S_OK } else { S_FALSE }
        });
        assert_eq!(hr, S_OK);
        assert_eq!(calls, [Some(MODE_ON), None]);
        assert_eq!(given.load(Relaxed), MODE_ON);
        assert!(enabled.load(Relaxed));
        assert_eq!(paced.load(Relaxed), 1);

        // Turn off, then refuse MODE_ON 3 times to hit the cap and surface HRESULT in status().
        let hr = update_tick(false, false, &given, &asked, &enabled, None, &paced, &refusal, |d| {
            assert_eq!(d.map(|v| v.mode), Some(MODE_OFF));
            S_OK
        });
        assert_eq!(hr, S_OK);
        assert_eq!(given.load(Relaxed), MODE_OFF);
        assert!(!enabled.load(Relaxed));
        set_wanted(false, &wanted, &refusal);
        set_wanted(true, &wanted, &refusal);
        for _ in 0..MAX_ENABLE_REFUSALS {
            let hr = update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |d| {
                assert_eq!(d.map(|v| v.mode), Some(MODE_ON));
                E_NOTIMPL
            });
            assert_eq!(hr, E_NOTIMPL);
        }
        // Further ticks do not call the driver; redundant set(true) preserves the cap.
        set_wanted(true, &wanted, &refusal);
        calls.clear();
        let hr = update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |d| {
            calls.push(d.map(|v| v.mode));
            S_OK
        });
        assert_eq!(hr, S_OK);
        assert!(calls.is_empty());
        let st = status_for(true, true, true, Some(Ok(())), false, false, true, 0, &refusal);
        assert!(st.contains(&format!("{E_NOTIMPL:?}")), "status must surface refusal HRESULT: {st}");
        assert!(st.contains("driver refused Anti-Lag 2 initialization"), "{st}");

        // Toggling off and back on resets the cap for a fresh retry window.
        set_wanted(false, &wanted, &refusal);
        set_wanted(true, &wanted, &refusal);
        let hr = update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |_| E_FAIL);
        assert_eq!(hr, E_FAIL);
        let hr = update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |_| S_OK);
        assert_eq!(hr, S_OK);
        assert!(enabled.load(Relaxed));
        assert_eq!(refusal.lock().unwrap().count, 0);
    }

    #[test]
    fn suppresses_waitable_object_only_when_ready_and_not_opted_out() {
        assert!(!suppresses_waitable_for(false, false));
        assert!(!suppresses_waitable_for(false, true));
        assert!(!suppresses_waitable_for(true, false));
        assert!(suppresses_waitable_for(true, true));
    }

    #[test]
    fn antilag_backoff_trips_after_three_consecutive_100ms_stalls() {
        let mut st = RefusalState::default();
        assert!(!st.record_latency(std::time::Duration::from_millis(120)));
        assert!(!st.record_latency(std::time::Duration::from_millis(105)));
        // Fast call clears streak.
        assert!(!st.record_latency(std::time::Duration::from_millis(2)));
        assert_eq!(st.slow_streak, 0);
        assert!(!st.is_capped());
        // Three consecutive >100 ms stalls trip backoff.
        assert!(!st.record_latency(std::time::Duration::from_millis(100)));
        assert!(!st.record_latency(std::time::Duration::from_millis(101)));
        assert!(st.record_latency(std::time::Duration::from_millis(250)));
        assert!(st.is_capped());
        st.reset();
        assert!(!st.is_capped());
        assert_eq!(st.slow_streak, 0);

        // End-to-end `update_tick`: toggling Anti-Lag 2 off (!wanted) and back on
        // must clear `slow_tripped` so updates resume cleanly.
        let given = AtomicU32::new(MODE_ON);
        let asked = AtomicBool::new(true);
        let enabled = AtomicBool::new(true);
        let paced = AtomicU64::new(0);
        let refusal = Mutex::new(RefusalState {
            epoch: 1,
            count: 0,
            slow_streak: SLOW_UPDATE_LIMIT,
            slow_tripped: true,
            last_hr: None,
        });
        let mut calls = 0usize;
        // While tripped, null pacing updates are skipped.
        assert_eq!(
            update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |_| {
                calls += 1;
                S_OK
            }),
            S_OK
        );
        assert_eq!(calls, 0);
        // Toggling off clears slow_tripped and transitions to MODE_OFF.
        assert_eq!(
            update_tick(false, false, &given, &asked, &enabled, None, &paced, &refusal, |_| {
                calls += 1;
                S_OK
            }),
            S_OK
        );
        assert!(!refusal.lock().unwrap().slow_tripped);
        assert_eq!(given.load(Relaxed), MODE_OFF);
        // Toggling back on re-enables and paces normally.
        assert_eq!(
            update_tick(true, true, &given, &asked, &enabled, None, &paced, &refusal, |_| {
                calls += 1;
                S_OK
            }),
            S_OK
        );
        assert_eq!(given.load(Relaxed), MODE_ON);
        assert_eq!(paced.load(Relaxed), 1);
        assert_eq!(calls, 3);
    }
}
