//! Single-pad wireless XInput vibration routed through `Windows.Gaming.Input`
//! (`[CLEAN-ROOM]` implementation referencing `16-darlinglucia 1816b42`,
//! `W22A-16`). Uses raw WinRT COM ABI via `combase.dll` so zero new crate
//! features or `Cargo.toml` edits are required.
//!
//! Some wireless XInput pads ignore stop commands sent via `XInputSetState`
//! while stopping reliably via `IGamepad::put_Vibration`. Because
//! `Windows.Gaming.Input` does not expose XInput slot indices, this path owns
//! rumble only when exactly one XInput pad is present; otherwise [`takes`]
//! returns `false` and SDL sends vibration as before.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::thread::Thread;
use std::time::{Duration, Instant};

/// Minimum interval between consecutive `put_Vibration` calls; newest speed
/// wins and a stop (`0`) is never dropped.
const GAP: Duration = Duration::from_millis(50);
const LOOK: Duration = Duration::from_secs(5);
const LOOK_AGAIN: Duration = Duration::from_millis(100);
const REPORT: Duration = Duration::from_secs(10);
const EXIT_WAIT: Duration = Duration::from_millis(250);

static PHASE: AtomicU8 = AtomicU8::new(NONE);
const NONE: u8 = 0;
const LOOKING: u8 = 1;
const FOUND: u8 = 2;
const REFUSED: u8 = 3;
const ENDING: u8 = 4;
const ENDED: u8 = 5;

/// Latest requested speeds: `(low << 16) | high`.
static ASKED: AtomicU32 = AtomicU32::new(0);
static THREAD: OnceLock<Option<Thread>> = OnceLock::new();

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

#[cfg(windows)]
#[repr(C)]
struct HStringHeader {
    _reserved: [u8; 24],
}

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct GamepadVibration {
    left_motor: f64,
    right_motor: f64,
    left_trigger: f64,
    right_trigger: f64,
}

#[cfg(windows)]
const RO_INIT_MULTITHREADED: u32 = 1;
#[cfg(windows)]
const IID_IGAMEPAD_STATICS: Guid = Guid {
    data1: 0x8bbc_e529,
    data2: 0xd49c,
    data3: 0x39e9,
    data4: [0x95, 0x60, 0xe4, 0x7d, 0xde, 0x96, 0xb7, 0xc8],
};

#[cfg(windows)]
struct CombaseApi {
    ro_initialize: unsafe extern "system" fn(u32) -> i32,
    create_string_ref: unsafe extern "system" fn(*const u16, u32, *mut HStringHeader, *mut *mut c_void) -> i32,
    get_activation_factory: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
}

#[cfg(windows)]
impl CombaseApi {
    fn load() -> Result<Self, String> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let dll: Vec<u16> = "combase.dll".encode_utf16().chain([0]).collect();
        // SAFETY: loads system DLL for process lifetime; never unloaded.
        let module = unsafe { LoadLibraryW(dll.as_ptr()) };
        if module.is_null() {
            return Err("combase.dll not available".into());
        }
        let get = |name: &std::ffi::CStr| -> Result<unsafe extern "system" fn() -> isize, String> {
            // SAFETY: valid loaded module and NUL-terminated ASCII export name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .ok_or_else(|| format!("combase.dll missing {}", name.to_string_lossy()))
        };
        // SAFETY: exact WinRT `combase.dll` signatures.
        unsafe {
            Ok(Self {
                ro_initialize: std::mem::transmute(get(c"RoInitialize")?),
                create_string_ref: std::mem::transmute(get(c"WindowsCreateStringReference")?),
                get_activation_factory: std::mem::transmute(get(c"RoGetActivationFactory")?),
            })
        }
    }
}

/// Minimal owning handle for a raw COM/WinRT interface pointer (releases via slot 2).
#[cfg(windows)]
struct ComPtr(*mut c_void);

#[cfg(windows)]
impl ComPtr {
    unsafe fn vtable_entry<T: Copy>(&self, slot: usize) -> T {
        // SAFETY: valid COM object whose first pointer is its vtable.
        unsafe {
            let vtbl = *(self.0 as *const *const usize);
            std::mem::transmute_copy(&*vtbl.add(slot))
        }
    }
}

#[cfg(windows)]
impl Drop for ComPtr {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: slot 2 of every IUnknown/IInspectable vtable is `Release`.
            unsafe {
                let release: unsafe extern "system" fn(*mut c_void) -> u32 = self.vtable_entry(2);
                let _ = release(self.0);
            }
        }
    }
}

/// Signals that exactly one XInput pad is connected and should be driven here.
pub(super) fn connected() {
    #[cfg(not(windows))]
    {
        return;
    }
    #[cfg(windows)]
    {
        if std::env::var_os("LARP_WGI_RUMBLE").is_some_and(|v| v == "0") {
            return;
        }
        let thread = THREAD.get_or_init(|| {
            std::thread::Builder::new()
                .name("gameinput: motors".into())
                .spawn(|| {
                    larp_tracy::thread_name("gameinput: motors");
                    run();
                })
                .inspect_err(|e| tracing::warn!(error = %e, "host pads: motors thread not started"))
                .ok()
                .map(|handle| handle.thread().clone())
        });
        if thread.is_some() {
            ASKED.store(0, Ordering::Release);
            turn(LOOKING);
        }
    }
}

/// Signals that zero or multiple XInput pads are connected.
pub(super) fn gone() {
    turn(NONE);
}

/// Returns whether this module currently owns rumble for the single XInput pad.
pub(super) fn takes() -> bool {
    !matches!(PHASE.load(Ordering::Acquire), NONE | REFUSED)
}

/// Stores the latest requested motor speeds `(low, high)` (newest wins; stop never dropped).
pub(super) fn set(low: u16, high: u16) {
    let speeds = (u32::from(low) << 16) | u32::from(high);
    if ASKED.swap(speeds, Ordering::AcqRel) != speeds {
        wake();
    }
}

/// Stops vibration cleanly on shutdown, waiting at most [`EXIT_WAIT`].
pub(super) fn stop() {
    if !takes() {
        return;
    }
    turn(ENDING);
    let start = Instant::now();
    while PHASE.load(Ordering::Acquire) != ENDED && start.elapsed() < EXIT_WAIT {
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn turn(phase: u8) {
    let _ = PHASE.fetch_update(Ordering::AcqRel, Ordering::Acquire, |now| {
        (!matches!(now, ENDING | ENDED)).then_some(phase)
    });
    wake();
}

fn wake() {
    if let Some(Some(thread)) = THREAD.get() {
        thread.unpark();
    }
}

#[derive(Debug, Eq, PartialEq)]
enum Next {
    Rest,
    Wait(Duration),
    Send,
}

fn next(asked: u32, sent: u32, since: Duration) -> Next {
    if asked == sent {
        Next::Rest
    } else if since < GAP {
        Next::Wait(GAP - since)
    } else {
        Next::Send
    }
}

#[cfg(windows)]
fn single_wgi_gamepad(statics: &ComPtr) -> Result<ComPtr, String> {
    // IGamepadStatics vtable slot 10 = get_Gamepads(this, out IVectorView<Gamepad>**).
    let mut list_ptr: *mut c_void = null_mut();
    // SAFETY: verified against windows-0.62.2 `IGamepadStatics_Vtbl` (IInspectable 0..=5, events 6..=9, Gamepads 10).
    let hr = unsafe {
        let get_gamepads: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            statics.vtable_entry(10);
        get_gamepads(statics.0, &mut list_ptr)
    };
    if hr < 0 || list_ptr.is_null() {
        return Err(format!("IGamepadStatics::get_Gamepads failed ({hr:#010x})"));
    }
    let list = ComPtr(list_ptr);

    // IVectorView<Gamepad> vtable: slot 6 = GetAt, slot 7 = get_Size.
    let mut size: u32 = 0;
    // SAFETY: verified against windows-collections-0.3.2 `IVectorView_Vtbl`.
    let hr_size = unsafe {
        let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
            list.vtable_entry(7);
        get_size(list.0, &mut size)
    };
    if hr_size < 0 {
        return Err(format!("IVectorView::get_Size failed ({hr_size:#010x})"));
    }
    if size != 1 {
        return Err(format!("Windows.Gaming.Input lists {size} pads"));
    }
    let mut pad_ptr: *mut c_void = null_mut();
    // SAFETY: `size == 1`, index `0` is valid.
    let hr_at = unsafe {
        let get_at: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
            list.vtable_entry(6);
        get_at(list.0, 0, &mut pad_ptr)
    };
    if hr_at < 0 || pad_ptr.is_null() {
        return Err(format!("IVectorView::GetAt(0) failed ({hr_at:#010x})"));
    }
    Ok(ComPtr(pad_ptr))
}

#[cfg(windows)]
fn get_gamepad_statics(api: &CombaseApi) -> Result<ComPtr, String> {
    const CLASS: &str = "Windows.Gaming.Input.Gamepad";
    let wide: Vec<u16> = CLASS.encode_utf16().chain([0]).collect();
    let mut header = HStringHeader { _reserved: [0u8; 24] };
    let mut hstr: *mut c_void = null_mut();
    // SAFETY: NUL-terminated UTF-16 buffer outlives `hstr` within this function call.
    let hr_str = unsafe {
        (api.create_string_ref)(wide.as_ptr(), CLASS.len() as u32, &mut header, &mut hstr)
    };
    if hr_str < 0 || hstr.is_null() {
        return Err(format!("WindowsCreateStringReference failed ({hr_str:#010x})"));
    }
    let mut factory: *mut c_void = null_mut();
    // SAFETY: valid HSTRING reference and `IGamepadStatics` IID.
    let hr = unsafe { (api.get_activation_factory)(hstr, &IID_IGAMEPAD_STATICS, &mut factory) };
    if hr < 0 || factory.is_null() {
        return Err(format!("RoGetActivationFactory(Gamepad) failed ({hr:#010x})"));
    }
    Ok(ComPtr(factory))
}

#[cfg(windows)]
fn look(statics: &ComPtr) -> Result<ComPtr, String> {
    let start = Instant::now();
    loop {
        match single_wgi_gamepad(statics) {
            Err(_) if start.elapsed() < LOOK && PHASE.load(Ordering::Acquire) == LOOKING => {
                std::thread::sleep(LOOK_AGAIN);
            }
            found => return found,
        }
    }
}

#[cfg(windows)]
struct Motors {
    statics: ComPtr,
    pad: Option<ComPtr>,
    sent: u32,
    at: Instant,
    speeds: u32,
    stops: u32,
    told: Instant,
}

#[cfg(windows)]
impl Motors {
    fn send(&mut self, speeds: u32) -> Result<(), i32> {
        if self.sent == 0
            && let Ok(pad) = single_wgi_gamepad(&self.statics)
        {
            self.pad = Some(pad);
        }
        let Some(pad) = &self.pad else {
            return Ok(());
        };
        let level = |speed: u32| f64::from(speed) / f64::from(u16::MAX);
        let vib = GamepadVibration {
            left_motor: level(speeds >> 16),
            right_motor: level(speeds & 0xFFFF),
            left_trigger: 0.0,
            right_trigger: 0.0,
        };
        // IGamepad vtable: slot 6 = get_Vibration, slot 7 = put_Vibration.
        // SAFETY: verified against windows-0.62.2 `IGamepad_Vtbl`.
        let hr = unsafe {
            let put_vibration: unsafe extern "system" fn(*mut c_void, GamepadVibration) -> i32 =
                pad.vtable_entry(7);
            put_vibration(pad.0, vib)
        };
        self.sent = speeds;
        self.at = Instant::now();
        if speeds == 0 {
            self.stops += 1;
        } else {
            self.speeds += 1;
        }
        if self.told.elapsed() >= REPORT {
            tracing::info!(
                speeds = self.speeds,
                stops = self.stops,
                low = speeds >> 24,
                high = (speeds >> 8) & 0xFF,
                "host pads: vibration sent through Windows.Gaming.Input"
            );
            self.speeds = 0;
            self.stops = 0;
            self.told = self.at;
        }
        if hr < 0 { Err(hr) } else { Ok(()) }
    }

    fn release(&mut self) {
        if self.sent != 0 {
            std::thread::sleep(GAP.saturating_sub(self.at.elapsed()));
            let _ = self.send(0);
        }
        self.pad = None;
        self.sent = 0;
    }
}

#[cfg(windows)]
fn run() {
    let api = match CombaseApi::load() {
        Ok(a) => a,
        Err(why) => {
            tracing::warn!("host pads: combase.dll unavailable ({why}); using SDL");
            PHASE.store(REFUSED, Ordering::Release);
            return;
        }
    };
    // SAFETY: once on a dedicated background thread using WinRT objects.
    let hr_init = unsafe { (api.ro_initialize)(RO_INIT_MULTITHREADED) };
    // RPC_E_CHANGED_MODE (0x80010106) means already initialized as STA; log and continue if so.
    if hr_init < 0 && hr_init as u32 != 0x8001_0106 {
        tracing::warn!(hr = format_args!("{hr_init:#010x}"), "host pads: WinRT RoInitialize failed");
        PHASE.store(REFUSED, Ordering::Release);
        return;
    }
    let statics = match get_gamepad_statics(&api) {
        Ok(s) => s,
        Err(why) => {
            tracing::warn!("host pads: Windows.Gaming.Input unavailable ({why}); using SDL");
            PHASE.store(REFUSED, Ordering::Release);
            return;
        }
    };
    let start = Instant::now();
    let mut motors = Motors {
        statics,
        pad: None,
        sent: 0,
        at: start,
        speeds: 0,
        stops: 0,
        told: start,
    };
    loop {
        match PHASE.load(Ordering::Acquire) {
            LOOKING => {
                motors.release();
                let found = look(&motors.statics);
                let phase = if found.is_ok() { FOUND } else { REFUSED };
                if PHASE
                    .compare_exchange(LOOKING, phase, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    continue;
                }
                match found {
                    Ok(pad) => {
                        motors.pad = Some(pad);
                        tracing::info!("host pads: vibration goes through Windows.Gaming.Input");
                    }
                    Err(why) => {
                        tracing::warn!("host pads: vibration goes through SDL: {why}");
                    }
                }
            }
            FOUND => {
                let asked = ASKED.load(Ordering::Acquire);
                match next(asked, motors.sent, motors.at.elapsed()) {
                    Next::Rest => std::thread::park(),
                    Next::Wait(time) => std::thread::park_timeout(time),
                    Next::Send => {
                        if let Err(hr) = motors.send(asked) {
                            tracing::warn!(
                                hr = format_args!("{hr:#010x}"),
                                "host pads: Windows.Gaming.Input refused vibration; using SDL"
                            );
                            let _ = PHASE.compare_exchange(
                                FOUND,
                                REFUSED,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            );
                        }
                    }
                }
            }
            ENDING => {
                motors.release();
                PHASE.store(ENDED, Ordering::Release);
                return;
            }
            _ => {
                motors.release();
                std::thread::park();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speeds_go_out_at_most_once_per_gap_and_a_stop_is_never_left_out() {
        let (speed, stop) = (0x8000_4000, 0);
        assert_eq!(next(speed, speed, Duration::ZERO), Next::Rest);
        assert_eq!(next(speed, stop, GAP), Next::Send);
        assert_eq!(
            next(stop, speed, Duration::from_millis(20)),
            Next::Wait(Duration::from_millis(30))
        );
        assert_eq!(next(stop, speed, GAP), Next::Send);
        assert_eq!(next(speed, 0x1000_0000, Duration::from_millis(10)), Next::Wait(Duration::from_millis(40)));
    }
}
