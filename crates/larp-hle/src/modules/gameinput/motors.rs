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

use std::cell::RefCell;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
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

/// Latest requested speeds: `low | (high << 16) | (left_trigger << 32) | (right_trigger << 48)`
/// (`WL-A18`: wires real Xbox impulse trigger motors alongside main low/high motors).
static ASKED: AtomicU64 = AtomicU64::new(0);
static THREAD: OnceLock<Option<Thread>> = OnceLock::new();
static XINPUT_TRIGGER_ACTIVE: AtomicBool = AtomicBool::new(false);

fn pack_speeds(low: u16, high: u16, left_trigger: u16, right_trigger: u16) -> u64 {
    u64::from(low)
        | (u64::from(high) << 16)
        | (u64::from(left_trigger) << 32)
        | (u64::from(right_trigger) << 48)
}

fn unpack_speeds(packed: u64) -> (u16, u16, u16, u16) {
    (
        packed as u16,
        (packed >> 16) as u16,
        (packed >> 32) as u16,
        (packed >> 48) as u16,
    )
}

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

#[cfg(any(windows, test))]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct GamepadVibration {
    left_motor: f64,
    right_motor: f64,
    left_trigger: f64,
    right_trigger: f64,
}

#[cfg(any(windows, test))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GamepadReading {
    timestamp: u64,
    buttons: u32,
    _pad: u32,
    left_trigger: f64,
    right_trigger: f64,
    left_thumbstick_x: f64,
    left_thumbstick_y: f64,
    right_thumbstick_x: f64,
    right_thumbstick_y: f64,
}

#[cfg(any(windows, test))]
const _: () = {
    assert!(size_of::<GamepadVibration>() == 32);
    assert!(size_of::<GamepadReading>() == 64);
};

#[cfg(any(windows, test))]
fn vibration_from_speeds(packed: u64) -> GamepadVibration {
    let (low, high, left_trigger, right_trigger) = unpack_speeds(packed);
    let level = |speed: u16| f64::from(speed) / f64::from(u16::MAX);
    GamepadVibration {
        left_motor: level(low),
        right_motor: level(high),
        left_trigger: level(left_trigger),
        right_trigger: level(right_trigger),
    }
}

/// A pad's triggers and sticks, used to match an XInput slot to its WGI pad (`WL-A18`, `65-sixmoon 844ac94`, `GPL-3.0-or-later`).
type Pose = [f64; 6];

#[cfg(any(windows, test))]
fn pose_from_reading(r: &GamepadReading) -> Pose {
    [
        r.left_trigger,
        r.right_trigger,
        r.left_thumbstick_x,
        r.left_thumbstick_y,
        r.right_thumbstick_x,
        r.right_thumbstick_y,
    ]
}

#[cfg(windows)]
fn pose_from_xinput(state: &windows_sys::Win32::UI::Input::XboxController::XINPUT_STATE) -> Pose {
    let g = &state.Gamepad;
    let stick = |v: i16| (f64::from(v) / 32767.0).max(-1.0);
    let trigger = |v: u8| f64::from(v) / 255.0;
    [
        trigger(g.bLeftTrigger),
        trigger(g.bRightTrigger),
        stick(g.sThumbLX),
        stick(g.sThumbLY),
        stick(g.sThumbRX),
        stick(g.sThumbRY),
    ]
}

/// Identifies which WGI pad corresponds to `slot` (`WL-A18`, `65-sixmoon 844ac94`):
/// trivial when one pad exists, or the unique pad matching within `0.06` across all 6 axes.
fn match_pose_slot(slot: &Pose, there: &[Pose]) -> Option<usize> {
    const NEAR: f64 = 0.06;
    if there.len() == 1 {
        return Some(0);
    }
    let mut alike = there
        .iter()
        .enumerate()
        .filter(|(_, p)| p.iter().zip(slot).all(|(a, b)| (a - b).abs() < NEAR))
        .map(|(i, _)| i);
    alike.next().filter(|_| alike.next().is_none())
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

/// Stores the latest requested main motor speeds `(low, high)` while preserving
/// active Xbox impulse trigger levels (`WL-A18`, newest wins; stop never dropped).
pub(super) fn set(low: u16, high: u16) {
    let main = u64::from(low) | (u64::from(high) << 16);
    let mut changed = false;
    let _ = ASKED.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        let next = (cur & 0xFFFF_FFFF_0000_0000) | main;
        changed = next != cur;
        Some(next)
    });
    if changed {
        wake();
    }
}

/// Holdback window for the `Menu+View` F10 settings-menu gamepad chord
/// (`WL-A18`, `65-sixmoon`, `GPL-3.0-or-later`).
#[allow(dead_code)]
pub(super) const MENU_VIEW_HOLDBACK: Duration = Duration::from_millis(120);

/// Pure state machine for the `Menu+View` (`120 ms` holdback) F10 chord
/// (`WL-A18`, `65-sixmoon`, `GPL-3.0-or-later`). Standalone `Menu`/`View` presses
/// are held back for [`MENU_VIEW_HOLDBACK`]; pressing both together toggles F10
/// once and suppresses both bits until both are released.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MenuViewF10Chord {
    since: Option<Instant>,
    chord: bool,
    fired: bool,
}

#[allow(dead_code)]
impl MenuViewF10Chord {
    /// Returns `(pass_menu, pass_view, toggle_f10)`.
    pub(super) fn step(&mut self, menu: bool, view: bool, now: Instant) -> (bool, bool, bool) {
        if !menu && !view {
            self.since = None;
            self.chord = false;
            self.fired = false;
            return (false, false, false);
        }
        if self.chord {
            return (false, false, false);
        }
        if menu && view {
            self.since = None;
            self.chord = true;
            self.fired = true;
            return (false, false, true);
        }
        let start = *self.since.get_or_insert(now);
        if now.saturating_duration_since(start) >= MENU_VIEW_HOLDBACK {
            (menu, view, false)
        } else {
            (false, false, false)
        }
    }
}

/// Stores the latest requested Xbox impulse trigger speeds `(left, right)`
/// while preserving main motor levels (`WL-A18`).
#[allow(dead_code)]
pub(super) fn set_triggers(left: u16, right: u16) {
    let trig = (u64::from(left) << 32) | (u64::from(right) << 48);
    let mut changed = false;
    let _ = ASKED.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
        let next = (cur & 0x0000_0000_FFFF_FFFF) | trig;
        changed = next != cur;
        Some(next)
    });
    if changed && takes() {
        wake();
    }
}

/// Stops vibration (both main motors and Xbox impulse triggers) cleanly on
/// shutdown, waiting at most [`EXIT_WAIT`].
pub(super) fn stop() {
    if takes() {
        ASKED.store(0, Ordering::Release);
        turn(ENDING);
        let start = Instant::now();
        while PHASE.load(Ordering::Acquire) != ENDED && start.elapsed() < EXIT_WAIT {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    stop_xinput_triggers();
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

fn next(asked: u64, sent: u64, since: Duration) -> Next {
    if asked == sent {
        Next::Rest
    } else if since < GAP {
        Next::Wait(GAP - since)
    } else {
        Next::Send
    }
}

#[cfg(windows)]
fn list_wgi_gamepads(statics: &ComPtr) -> Vec<ComPtr> {
    let mut list_ptr: *mut c_void = null_mut();
    // SAFETY: verified against windows-0.62.2 `IGamepadStatics_Vtbl` (slot 10 = get_Gamepads).
    let hr = unsafe {
        let get_gamepads: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
            statics.vtable_entry(10);
        get_gamepads(statics.0, &mut list_ptr)
    };
    if hr < 0 || list_ptr.is_null() {
        return Vec::new();
    }
    let list = ComPtr(list_ptr);
    let mut size: u32 = 0;
    // SAFETY: verified against windows-collections-0.3.2 `IVectorView_Vtbl` (slot 7 = get_Size).
    let hr_size = unsafe {
        let get_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
            list.vtable_entry(7);
        get_size(list.0, &mut size)
    };
    if hr_size < 0 || size == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(size.min(8) as usize);
    for i in 0..size.min(8) {
        let mut pad_ptr: *mut c_void = null_mut();
        // SAFETY: `i < size`, slot 6 = `IVectorView::GetAt`.
        let hr_at = unsafe {
            let get_at: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                list.vtable_entry(6);
            get_at(list.0, i, &mut pad_ptr)
        };
        if hr_at >= 0 && !pad_ptr.is_null() {
            out.push(ComPtr(pad_ptr));
        }
    }
    out
}

#[cfg(windows)]
fn read_wgi_pose(pad: &ComPtr) -> Option<Pose> {
    let mut reading = GamepadReading::default();
    // SAFETY: verified against windows-0.62.2 `IGamepad_Vtbl` (slot 8 = GetCurrentReading).
    let hr = unsafe {
        let get_reading: unsafe extern "system" fn(*mut c_void, *mut GamepadReading) -> i32 =
            pad.vtable_entry(8);
        get_reading(pad.0, &mut reading)
    };
    (hr >= 0).then(|| pose_from_reading(&reading))
}

#[cfg(windows)]
fn put_wgi_vibration(pad: &ComPtr, vib: GamepadVibration) -> i32 {
    // SAFETY: verified against windows-0.62.2 `IGamepad_Vtbl` (slot 7 = SetVibration).
    unsafe {
        let put_vibration: unsafe extern "system" fn(*mut c_void, GamepadVibration) -> i32 =
            pad.vtable_entry(7);
        put_vibration(pad.0, vib)
    }
}

/// Drives Xbox impulse trigger motors via zero-dep WinRT `Windows.Gaming.Input`
/// on the pure-XInput host rumble path (`WL-A18`, `65-sixmoon 844ac94`, `GPL-3.0-or-later`).
/// Zero COM work until the title sends non-zero trigger levels.
#[cfg(windows)]
#[allow(dead_code)]
pub(super) fn drive_xinput_triggers(slot: usize, low: u16, high: u16, lt: u16, rt: u16) {
    use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};
    if slot >= super::PADS || !super::trigger_rumble_enabled() {
        return;
    }
    thread_local! {
        static WGI: RefCell<Option<Option<ComPtr>>> = const { RefCell::new(None) };
        static MOVING: RefCell<[Option<ComPtr>; super::PADS]> =
            const { RefCell::new([const { None }; super::PADS]) };
    }
    MOVING.with_borrow_mut(|moving| {
        if lt == 0 && rt == 0 && moving[slot].is_none() {
            return;
        }
        let statics_ok = WGI.with_borrow_mut(|cache| {
            let slot_cache = cache.get_or_insert_with(|| {
                let api = CombaseApi::load().ok()?;
                // SAFETY: initializes COM/WinRT once on the rumble thread.
                let hr_init = unsafe { (api.ro_initialize)(RO_INIT_MULTITHREADED) };
                if hr_init < 0 && hr_init as u32 != 0x8001_0106 {
                    return None;
                }
                get_gamepad_statics(&api).ok()
            });
            if moving[slot].is_none()
                && let Some(statics) = slot_cache.as_ref()
            {
                let mut pads = list_wgi_gamepads(statics);
                let mut state = XINPUT_STATE::default();
                // SAFETY: valid stack `XINPUT_STATE`.
                if !pads.is_empty() && unsafe { XInputGetState(slot as u32, &mut state) } == 0 {
                    let poses: Vec<Pose> = pads
                        .iter()
                        .map(|p| read_wgi_pose(p).unwrap_or([f64::MAX; 6]))
                        .collect();
                    if let Some(idx) = match_pose_slot(&pose_from_xinput(&state), &poses) {
                        moving[slot] = Some(pads.swap_remove(idx));
                    }
                }
            }
            slot_cache.is_some()
        });
        if !statics_ok {
            return;
        }
        let Some(pad) = moving[slot].as_ref() else {
            return;
        };
        let vib = vibration_from_speeds(pack_speeds(low, high, lt, rt));
        let hr = put_wgi_vibration(pad, vib);
        if hr >= 0 {
            XINPUT_TRIGGER_ACTIVE.store(true, Ordering::Release);
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                slot,
                left_trigger = vib.left_trigger,
                right_trigger = vib.right_trigger,
                ok = hr >= 0,
                "host pads: Xbox impulse trigger motors active via Windows.Gaming.Input (WL-A18)"
            );
        });
        if hr < 0 || (lt == 0 && rt == 0) {
            moving[slot] = None;
        }
    });
}

#[cfg(not(windows))]
#[allow(dead_code)]
pub(super) fn drive_xinput_triggers(_slot: usize, _low: u16, _high: u16, _lt: u16, _rt: u16) {}

#[cfg(windows)]
fn stop_xinput_triggers() {
    if !XINPUT_TRIGGER_ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    let Ok(api) = CombaseApi::load() else { return };
    // SAFETY: safe on shutdown thread; RPC_E_CHANGED_MODE is ignored.
    let hr_init = unsafe { (api.ro_initialize)(RO_INIT_MULTITHREADED) };
    if hr_init < 0 && hr_init as u32 != 0x8001_0106 {
        return;
    }
    let Ok(statics) = get_gamepad_statics(&api) else { return };
    let zero = GamepadVibration {
        left_motor: 0.0,
        right_motor: 0.0,
        left_trigger: 0.0,
        right_trigger: 0.0,
    };
    for pad in list_wgi_gamepads(&statics) {
        let _ = put_wgi_vibration(&pad, zero);
    }
}

#[cfg(not(windows))]
fn stop_xinput_triggers() {}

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
    sent: u64,
    at: Instant,
    speeds: u32,
    stops: u32,
    told: Instant,
}

#[cfg(windows)]
impl Motors {
    fn send(&mut self, speeds: u64) -> Result<(), i32> {
        if self.sent == 0
            && let Ok(pad) = single_wgi_gamepad(&self.statics)
        {
            self.pad = Some(pad);
        }
        let Some(pad) = &self.pad else {
            return Ok(());
        };
        let vib = vibration_from_speeds(speeds);
        let hr = put_wgi_vibration(pad, vib);
        self.sent = speeds;
        self.at = Instant::now();
        if speeds == 0 {
            self.stops += 1;
        } else {
            self.speeds += 1;
        }
        if self.told.elapsed() >= REPORT {
            let (low, high, lt, rt) = unpack_speeds(speeds);
            tracing::info!(
                speeds = self.speeds,
                stops = self.stops,
                low = low >> 8,
                high = high >> 8,
                left_trigger = lt >> 8,
                right_trigger = rt >> 8,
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
        let (speed, stop) = (pack_speeds(0x8000, 0x4000, 0xC000, 0x2000), 0u64);
        assert_eq!(next(speed, speed, Duration::ZERO), Next::Rest);
        assert_eq!(next(speed, stop, GAP), Next::Send);
        assert_eq!(
            next(stop, speed, Duration::from_millis(20)),
            Next::Wait(Duration::from_millis(30))
        );
        assert_eq!(next(stop, speed, GAP), Next::Send);
        assert_eq!(
            next(speed, pack_speeds(0x1000, 0, 0, 0), Duration::from_millis(10)),
            Next::Wait(Duration::from_millis(40))
        );
    }

    #[test]
    fn wla18_impulse_trigger_motors_pack_unpack_and_match_wgi_pose() {
        let packed = pack_speeds(u16::MAX, 0, u16::MAX, 32_768);
        assert_eq!(unpack_speeds(packed), (u16::MAX, 0, u16::MAX, 32_768));
        let vib = vibration_from_speeds(packed);
        assert!((vib.left_motor - 1.0).abs() < 1e-6);
        assert_eq!(vib.right_motor, 0.0);
        assert!((vib.left_trigger - 1.0).abs() < 1e-6);
        assert!((vib.right_trigger - (32_768.0 / 65_535.0)).abs() < 1e-6);

        let reading = GamepadReading {
            left_trigger: 0.25,
            right_trigger: 0.75,
            left_thumbstick_x: -0.5,
            left_thumbstick_y: 0.5,
            right_thumbstick_x: 0.1,
            right_thumbstick_y: -0.2,
            ..GamepadReading::default()
        };
        assert_eq!(pose_from_reading(&reading), [0.25, 0.75, -0.5, 0.5, 0.1, -0.2]);

        let rest = [0.0; 6];
        let held = [0.0, 1.0, 0.4, -0.2, 0.0, 0.0];
        assert_eq!(match_pose_slot(&held, &[rest]), Some(0));
        assert_eq!(match_pose_slot(&held, &[rest, held]), Some(1));
        assert_eq!(match_pose_slot(&rest, &[rest, rest]), None);
        assert_eq!(match_pose_slot(&held, &[]), None);
    }

    #[test]
    fn wla18_menu_view_chord_holds_120ms_and_fires_f10_once() {
        let mut chord = MenuViewF10Chord::default();
        let t0 = Instant::now();
        let ms = Duration::from_millis;

        // Single button held back for 120 ms, then passed through to the title.
        assert_eq!(chord.step(true, false, t0), (false, false, false));
        assert_eq!(chord.step(true, false, t0 + ms(119)), (false, false, false));
        assert_eq!(chord.step(true, false, t0 + ms(120)), (true, false, false));
        assert_eq!(chord.step(false, false, t0 + ms(130)), (false, false, false));

        // Second button arriving inside 120 ms triggers F10 once and suppresses both.
        assert_eq!(chord.step(false, true, t0 + ms(200)), (false, false, false));
        assert_eq!(chord.step(true, true, t0 + ms(250)), (false, false, true));
        assert_eq!(chord.step(true, true, t0 + ms(280)), (false, false, false));
        assert_eq!(chord.step(true, false, t0 + ms(320)), (false, false, false));
        assert_eq!(chord.step(false, false, t0 + ms(350)), (false, false, false));
        // Fresh press after release works again.
        assert_eq!(chord.step(true, true, t0 + ms(400)), (false, false, true));
    }
}
