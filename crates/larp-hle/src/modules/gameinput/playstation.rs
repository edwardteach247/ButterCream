//! PlayStation pads read straight from HID: the PS4's DualShock 4 (both
//! revisions and Sony's wireless adapter) and the PS5's DualSense and
//! DualSense Edge. They are not XInput devices, so without a remapper (Steam
//! Input, DS4Windows) XInput never lists them. Reports can be USB or
//! Bluetooth. A scan thread looks for new pads every [`SCAN`]; each pad has a
//! reader thread that keeps its latest state until the pad goes away, and
//! sends the pad the motor speeds the title last asked for. By default XInput
//! has priority over HID, since a remapper can present the same pad twice.
//!
//! Unset, `LARP_DS_TRIGGERS` defaults to on when a PlayStation controller is
//! detected (forwarding the title's PS5 adaptive-trigger effects, light bar, R2
//! vehicle notch and PS5 rumble curve); set `0` to turn them off.
//!
//! The DualShock 4 reading and the rumble reports (both pads, with the CRC
//! that Bluetooth output reports carry) are ported from
//! FrancescoGelosoEterea/VIscosity, commit d8db7a0 (`gameinput/hid.rs`, by
//! marquezini), GPL-3.0 like this crate. Its report layouts are the ones
//! Linux's `hid-playstation` and `hid-sony` drivers read and write. This
//! reader opens Sony's pads only; other HID pads are [`super::generic`]'s.

use super::{
    A, B, DOWN, EDGE_FN_L, EDGE_FN_R, EDGE_LEFT_PADDLE, EDGE_RIGHT_PADDLE, GUIDE, LEFT,
    LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP, VIEW, X, Y,
};
#[cfg(any(windows, test))]
use super::EDGE_BUTTONS_MASK;

const SONY: u16 = 0x054C;
/// DualSense Edge product ID (`0x0DF2`).
pub(super) const DUALSENSE_EDGE_PID: u16 = 0x0DF2;
/// The DualShock 4 wireless adapter: a USB device that sends the USB
/// reports of the pad paired with it, and reports while no pad is.
const DONGLE: u16 = 0x0BA0;

/// The pads we read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sony {
    DualShock4,
    DualSense,
}

impl Sony {
    /// The pad with this vendor and product id, `None` for anything else.
    pub(super) fn of(vendor: u16, product: u16) -> Option<Sony> {
        match (vendor, product) {
            // Both revisions, and the wireless adapter.
            (SONY, 0x05C4 | 0x09CC | DONGLE) => Some(Sony::DualShock4),
            // DualSense and DualSense Edge.
            (SONY, 0x0CE6 | 0x0DF2) => Some(Sony::DualSense),
            _ => None,
        }
    }

    /// The calibration feature report: asking for it switches a pad on
    /// Bluetooth from its short reports to the full ones.
    #[cfg(windows)]
    fn full_reports_feature(self) -> u8 {
        match self {
            Sony::DualShock4 => 0x02,
            Sony::DualSense => 0x05,
        }
    }

    /// The feature report with the pad's Bluetooth address at 1..7: the
    /// DualSense's on both transports, the DualShock 4's over USB only.
    #[cfg(windows)]
    fn pairing_feature(self) -> u8 {
        match self {
            Sony::DualShock4 => 0x12,
            Sony::DualSense => 0x09,
        }
    }

    #[cfg(windows)]
    fn name(self) -> &'static str {
        match self {
            Sony::DualShock4 => "DualShock 4",
            Sony::DualSense => "DualSense",
        }
    }
}

/// One DualSense adaptive-trigger effect: the eleven bytes Sony's output
/// report carries (mode, then ten parameters).
pub(super) type Trigger = [u8; 11];

/// The latest effect on each trigger. Zero mode means no active effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Triggers {
    pub left: Trigger,
    pub right: Trigger,
}

/// Real adaptive-trigger & lightbar presets as the title's PlayStation version sets them
/// (its control settings), for the 1.0.2.1 build.
pub(super) mod title_presets {
    use super::{Trigger, encode_multi_position};

    /// 10-zone `Strength` curves (`0` = disabled, `1..=8` = resistance level).
    pub const RIFLE_SHOTGUN_SNIPER: [u8; 10] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 1];
    pub const VEH_BRAKE_HEAVY: [u8; 10] = [0, 0, 0, 2, 3, 5, 5, 3, 2, 2];

    /// Lightbar RGB colors from `<Category>lightEffects</Category>`.
    pub const LIGHTBAR_MAGENTA: [u8; 3] = [0xF3, 0x30, 0xD9];
    pub const LIGHTBAR_RED: [u8; 3] = [0xFF, 0x00, 0x00];
    pub const LIGHTBAR_AMBER: [u8; 3] = [0x94, 0x4F, 0x00];
    pub const LIGHTBAR_WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];

    pub fn resistance(strengths: [u8; 10]) -> Trigger {
        encode_multi_position(0x21, strengths, 0)
    }
}

/// `LARP_DS_TRIGGERS=0`: disable adaptive triggers, title light bar, R2 notch and PS5 rumble curve.
/// `LARP_DS_TRIGGERS=1`: forward the title's DualSense effects & trigger rumble (default when a PlayStation controller is detected).
/// `LARP_DS_TRIGGERS=2`: fixed strong feedback test on both triggers.
/// `LARP_DS_TRIGGERS=3`: the title's PlayStation preset demo (left = brake curve, right = rifle break).
pub(super) fn enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("LARP_DS_TRIGGERS").as_deref() {
            Ok("0") => false,
            Ok("1" | "2" | "3") => true,
            _ => {
                #[cfg(windows)]
                {
                    present()
                }
                #[cfg(not(windows))]
                {
                    false
                }
            }
        }
    });
    *ENABLED
}

fn trigger_mode_override() -> Option<&'static str> {
    static MODE: std::sync::LazyLock<Option<&'static str>> = std::sync::LazyLock::new(|| {
        match std::env::var("LARP_DS_TRIGGERS").as_deref() {
            Ok("2") => Some("2"),
            Ok("3") => Some("3"),
            _ => None,
        }
    });
    *MODE
}

/// Optional DualSense lightbar override via `LARP_DS_LIGHTBAR`
/// (`#RRGGBB`, `RRGGBB`, `red`, `amber`, `magenta`, `white`, `off`).
pub(super) fn configured_lightbar() -> Option<[u8; 3]> {
    static LIGHTBAR: std::sync::LazyLock<Option<[u8; 3]>> = std::sync::LazyLock::new(|| {
        let raw = std::env::var("LARP_DS_LIGHTBAR").ok()?;
        parse_lightbar_color(&raw)
    });
    *LIGHTBAR
}

fn parse_lightbar_color(raw: &str) -> Option<[u8; 3]> {
    let s = raw.trim();
    // `off` is a black light bar, which the pad shows as unlit.
    if s.eq_ignore_ascii_case("off") {
        return Some([0, 0, 0]);
    }
    if s.eq_ignore_ascii_case("red") {
        return Some(title_presets::LIGHTBAR_RED);
    }
    if s.eq_ignore_ascii_case("amber") || s.eq_ignore_ascii_case("orange") {
        return Some(title_presets::LIGHTBAR_AMBER);
    }
    if s.eq_ignore_ascii_case("magenta") || s.eq_ignore_ascii_case("pink") {
        return Some(title_presets::LIGHTBAR_MAGENTA);
    }
    if s.eq_ignore_ascii_case("white") {
        return Some(title_presets::LIGHTBAR_WHITE);
    }
    let hex = s.strip_prefix('#').unwrap_or(s);
    // Validate ASCII hex before slicing by byte so a 6-byte UTF-8 string cannot
    // panic on a char boundary and `from_str_radix` cannot accept a leading `+` (#2074).
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

/// A strong vibration on both triggers: full force on every zone. It stays
/// until the process ends, so a pad that takes it is easy to tell from one
/// that does not.
fn test_effect() -> Triggers {
    Triggers {
        left: zone_effect(0x21, 7, 0),
        right: zone_effect(0x21, 7, 0),
    }
}

/// Sends real the title's own PlayStation presets (left = heavy brake curve, right = rifle break).
fn title_demo_effect() -> Triggers {
    Triggers {
        left: title_presets::resistance(title_presets::VEH_BRAKE_HEAVY),
        right: title_presets::resistance(title_presets::RIFLE_SHOTGUN_SNIPER),
    }
}

/// Cleanly disables an adaptive trigger motor (DualSense mode `0x05`).
pub(super) const fn effect_off() -> Trigger {
    [0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Encodes a 10-zone `Strength` array (`0` = zone inactive, `1..=8` = force)
/// into DualSense's 11-byte multi-position payload (`0x21` Feedback,
/// `0x25` Weapon, or `0x26` Vibration with `frequency_hz` at byte 9).
pub(super) fn encode_multi_position(mode: u8, strengths: [u8; 10], frequency_hz: u8) -> Trigger {
    let mut effect = [0u8; 11];
    let mut mask = 0u16;
    let mut packed = 0u32;
    for (zone, &strength) in strengths.iter().enumerate() {
        if strength == 0 {
            continue;
        }
        mask |= 1u16 << zone;
        let force = u32::from(strength.min(8) - 1);
        packed |= force << (3 * zone);
    }
    if mask == 0 {
        return effect_off();
    }
    effect[0] = mode;
    effect[1] = (mask & 0xFF) as u8;
    effect[2] = ((mask >> 8) & 0x03) as u8;
    effect[3..7].copy_from_slice(&packed.to_le_bytes());
    effect[9] = frequency_hz;
    effect
}

/// Sony's uniform zone-bitmask form across all 10 zones (`force` in `0..=7`).
fn zone_effect(mode: u8, force: u8, frequency: u8) -> Trigger {
    let mut effect = [0u8; 11];
    effect[0] = mode;
    effect[1] = 0xFF; // zones 0..7
    effect[2] = 0x03; // zones 8..9
    let force = u32::from(force.min(7));
    let mut bits = 0u32;
    for zone in 0..10 {
        bits |= force << (3 * zone);
    }
    effect[3..7].copy_from_slice(&bits.to_le_bytes());
    effect[9] = frequency;
    effect
}

static HOOKED: std::sync::Mutex<Triggers> = std::sync::Mutex::new(Triggers {
    left: [0; 11],
    right: [0; 11],
});
static LEVELS: std::sync::Mutex<Triggers> = std::sync::Mutex::new(Triggers {
    left: [0; 11],
    right: [0; 11],
});

fn lock_triggers(slot: &'static std::sync::Mutex<Triggers>) -> Triggers {
    *slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(super) fn clear_triggers() {
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers::default();
    *LEVELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers::default();
}

/// The effects to send: the title's own effects (from the hook) when it
/// built any this frame, otherwise the trigger levels GameInput's
/// `SetRumble` carries. When `LARP_DS_TRIGGER_VIBRATION=0` (`W12E-5c`,
/// `03-gimzzy 64931d6`), vibration (`0x26`) and `SetRumble` trigger buzz are
/// stripped while keeping adaptive trigger resistance (`0x21`/`0x25`).
pub(super) fn triggers() -> Triggers {
    if !enabled() || !super::Feedback::current().enabled() {
        return Triggers::default();
    }
    match trigger_mode_override() {
        Some("2") => return test_effect(),
        Some("3") => return title_demo_effect(),
        _ => {}
    }
    let built = lock_triggers(&HOOKED);
    if buzz_on() {
        if built != Triggers::default() {
            return built;
        }
        lock_triggers(&LEVELS)
    } else {
        without_buzz(built)
    }
}

/// DualSense trigger vibration buzz toggle (`LARP_DS_TRIGGER_VIBRATION`, default
/// ON; `0`/`off`/`false`/`no` drops `0x26` vibration and `SetRumble` trigger buzz
/// while keeping `0x21`/`0x25` adaptive resistance; `W12E-5c`, `03-gimzzy 64931d6`).
fn buzz_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        parse_buzz(std::env::var("LARP_DS_TRIGGER_VIBRATION").ok().as_deref())
    });
    *ON
}

fn parse_buzz(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|w| v.eq_ignore_ascii_case(w))
    })
}

/// Returns `effects` with `0x26` vibration buzz stripped while keeping
/// `0x21`/`0x25` resistance effects intact.
fn without_buzz(effects: Triggers) -> Triggers {
    let keep = |e: Trigger| if e[0] == 0x26 { [0u8; 11] } else { e };
    Triggers {
        left: keep(effects.left),
        right: keep(effects.right),
    }
}

/// Resolves the hardware report triggers from the previous sent state and the
/// newly desired state: if a previously active trigger (`mode != 0 && mode != 0x05`)
/// drops to zero, emit `effect_off()` (`0x05`) so the hardware releases it.
pub(super) fn resolve_trigger_transition(sent: Triggers, wanted: Triggers) -> Triggers {
    let transition = |prev: Trigger, next: Trigger| -> Trigger {
        if next[0] != 0 {
            next
        } else if prev[0] != 0 && prev[0] != 0x05 {
            effect_off()
        } else {
            [0u8; 11]
        }
    };
    Triggers {
        left: transition(sent.left, wanted.left),
        right: transition(sent.right, wanted.right),
    }
}

/// A failed DualSense trigger release needs one retry even if the title stays
/// idle. Per pad and per side; only fresh transitions can arm a retry (#4703).
#[cfg(any(windows, test))]
#[derive(Default)]
struct ReleaseRetry {
    left: bool,
    right: bool,
}

#[cfg(any(windows, test))]
impl ReleaseRetry {
    fn pending(&self) -> bool {
        self.left || self.right
    }

    fn needs_write(&self, output_changed: bool) -> bool {
        output_changed || self.pending()
    }

    fn prepare(&mut self, fresh: Triggers) -> Triggers {
        let pending = std::mem::take(self);
        let merge = |effect: Trigger, retry| {
            if retry && effect[0] == 0 { effect_off() } else { effect }
        };
        Triggers {
            left: merge(fresh.left, pending.left),
            right: merge(fresh.right, pending.right),
        }
    }

    fn failed(&mut self, previous: Triggers, fresh: Triggers) {
        let released =
            |prev: Trigger, next: Trigger| prev[0] != 0 && prev[0] != 0x05 && next[0] == 0x05;
        self.left = released(previous.left, fresh.left);
        self.right = released(previous.right, fresh.right);
    }
}

/// The title's trigger levels from `SetRumble` (`params[2]`, `params[3]`).
pub(super) fn set_levels(feedback: super::Feedback, left: f32, right: f32) {
    let mut levels = LEVELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !feedback.allows() {
        return;
    }
    *levels = Triggers {
        left: vibration(left),
        right: vibration(right),
    };
}

fn vibration_for_mode(level: f32, wall: bool) -> Trigger {
    if level <= 0.0 {
        return [0u8; 11];
    }
    let clamped = level.clamp(0.0, 1.0);
    let force = (clamped * 7.0).round() as u8;
    if wall {
        zone_effect(0x21, force, 0)
    } else {
        let freq = (28.0 + clamped * 52.0).round() as u8;
        zone_effect(0x26, force, freq)
    }
}

/// Maps a scalar trigger rumble level (`0.0..=1.0`) to DualSense adaptive-trigger
/// vibration (`0x26`) with dynamic frequency (`28..=80` Hz), or `0x21` rigid wall
/// when `LARP_DS_TRIGGER_RUMBLE=wall`.
fn vibration(level: f32) -> Trigger {
    vibration_for_mode(
        level,
        std::env::var("LARP_DS_TRIGGER_RUMBLE").as_deref() == Ok("wall"),
    )
}

/// Where the title's `pad` class apply lives in the 1.0.2.1 image, and the
/// vtable slot that holds it (also the base vtable's slot 22).
#[cfg(windows)]
const APPLY_RVA: usize = 0xc16250;
#[cfg(windows)]
const APPLY_SLOT_RVA: usize = 0x65f1cf0;
/// Upper bound on the mapped image, for validating pointers the title passes.
#[cfg(windows)]
const IMAGE_MAX: usize = 0xb06c200;

/// The light bar colour the title's own effects asked for last (target 4 of
/// its effect objects: type 1 sets the colour from the bytes at +0x10, type 2
/// puts the default back), as the PS5 build shows it (police lights and the
/// like). From lobomfz/VIctory-xmem#273 (`pad_effects.rs`). `None`: the pad's
/// own colour, or `LARP_DS_LIGHTBAR`'s.
static TITLE_LIGHTBAR: std::sync::Mutex<Option<[u8; 3]>> = std::sync::Mutex::new(None);

/// The light bar to show: `LARP_DS_LIGHTBAR` when set, else the title's.
pub(super) fn lightbar() -> Option<[u8; 3]> {
    configured_lightbar().or_else(|| {
        *TITLE_LIGHTBAR
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    })
}

/// The colour the PS5 build puts back with a type 2 effect on the light bar.
const LIGHTBAR_DEFAULT: [u8; 3] = [0, 0, 0x40];

/// Points the title's pad apply at [`apply_hook`], which forwards the effects
/// it builds and then runs the original, and installs the PS5 R2 vehicle notch
/// and rumble curve. Enabled when a PlayStation controller is detected unless
/// `LARP_DS_TRIGGERS=0`, and only when the slot still holds the expected function.
#[cfg(windows)]
pub(super) fn install_hook() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    if !enabled() {
        return;
    }
    let Some(base) = crate::runtime::main_image() else {
        return;
    };
    let size = crate::runtime::image_size(base);
    if APPLY_SLOT_RVA + std::mem::size_of::<usize>() > size {
        return;
    }
    let slot = (base + APPLY_SLOT_RVA) as *mut usize;
    let original = base + APPLY_RVA;
    // SAFETY: the slot is in the mapped image's read-only data.
    if unsafe { std::ptr::read_volatile(slot) } != original {
        tracing::debug!("adaptive triggers: the pad apply slot is not this build's");
        return;
    }
    let mut old = 0;
    // SAFETY: the slot is inside the mapped image.
    if unsafe {
        VirtualProtect(
            slot.cast(),
            std::mem::size_of::<usize>(),
            PAGE_READWRITE,
            &mut old,
        )
    } == 0
    {
        tracing::warn!("adaptive triggers: could not make the pad apply slot writable");
        return;
    }
    // SAFETY: writable now, and the original is called before it is replaced.
    unsafe { std::ptr::write_volatile(slot, apply_hook as *const () as usize) };
    // SAFETY: restore the page's protection.
    unsafe {
        VirtualProtect(
            slot.cast(),
            std::mem::size_of::<usize>(),
            old,
            &mut old,
        )
    };
    ORIGINAL.store(original, std::sync::atomic::Ordering::Release);
    tracing::info!("adaptive triggers: forwarding the title's DualSense effects");
    let log = std::env::var_os("LARP_PAD_EFFECTS_LOG").is_some_and(|v| v == "1");
    // SAFETY: `base` is the mapped title image (`size` bytes) and title
    // code is not running yet.
    unsafe {
        larp_loader::vehicle_notch::install(base, size, log);
        larp_loader::ps5_rumble::install(base, size);
    }
}

#[cfg(windows)]
static ORIGINAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
unsafe extern "system" fn apply_hook(
    pad: *mut std::ffi::c_void,
    list: *const std::ffi::c_void,
) -> u8 {
    use std::sync::atomic::Ordering;
    larp_loader::vehicle_notch::set_pad(pad as usize);
    let original = ORIGINAL.load(Ordering::Acquire);
    if original == 0 {
        return 0;
    }
    // SAFETY: the slot held this function until [`install_hook`] replaced it.
    let original: unsafe extern "system" fn(*mut std::ffi::c_void, *const std::ffi::c_void) -> u8 =
        unsafe { std::mem::transmute(original) };
    // SAFETY: forwarded from the title's call.
    let result = unsafe { original(pad, list) };
    if let Some(base) = crate::runtime::main_image() {
        let feedback = super::Feedback::current();
        // SAFETY: the list is the title's, and `capture` checks every pointer.
        unsafe { capture(base, list, feedback) };
    }
    result
}

/// Logs each effect kind and target the first time the title sends it.
#[cfg(windows)]
fn note_target(ty: i32, target: u32) {
    static SEEN: std::sync::Mutex<Vec<(i32, u32)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if seen.len() < 64 && !seen.contains(&(ty, target)) {
        seen.push((ty, target));
        tracing::info!(kind = ty, target, "adaptive triggers: first effect of this kind for this target (0/1 motors, 2 L2, 3 R2, 4 light bar)");
    }
}

/// Reads the effect objects the title built and keeps the last one of each
/// trigger. The list is `{ pointer, count }` at `list`.
#[cfg(windows)]
unsafe fn capture(base: usize, list: *const std::ffi::c_void, feedback: super::Feedback) {
    // The title sends an effect when it changes, not every frame: a trigger
    // keeps its effect until the title sends another or releases it.
    if list.is_null() {
        return;
    }
    // SAFETY: the title passes this layout.
    let objects =
        unsafe { std::ptr::read_unaligned(list.cast::<*const *const std::ffi::c_void>()) };
    let count = unsafe { std::ptr::read_unaligned((list as *const u8).add(8).cast::<u32>()) };
    if objects.is_null() || count == 0 || count > 64 {
        return;
    }
    let in_image = |address: usize, size: usize| {
        address >= base && address.saturating_add(size) <= base.saturating_add(IMAGE_MAX)
    };
    let mut found = lock_triggers(&HOOKED);
    for index in 0..count as usize {
        // SAFETY: checked pointer array.
        let object = unsafe { std::ptr::read_unaligned(objects.add(index)) };
        // The objects are heap allocations; only their vtable and getter
        // have to be in the title image.
        if object.is_null() {
            continue;
        }
        // SAFETY: the object starts with its vtable.
        let vtable = unsafe { std::ptr::read_unaligned(object.cast::<usize>()) };
        if !in_image(vtable, 16) {
            continue;
        }
        // SAFETY: the type getter is the object's second vtable method.
        let getter = unsafe { std::ptr::read_unaligned((vtable as *const usize).add(1)) };
        if !in_image(getter, 1) {
            continue;
        }
        let getter: unsafe extern "system" fn(*const std::ffi::c_void) -> i32 =
            unsafe { std::mem::transmute(getter) };
        // SAFETY: a method of this object's vtable.
        let ty = unsafe { getter(object) };
        // SAFETY: the object has its target at +8 and its values from +0x10.
        let target = unsafe { std::ptr::read_unaligned((object as *const u8).add(8).cast::<u32>()) };
        let values = unsafe { std::ptr::read_unaligned((object as *const u8).add(0x10).cast::<[u8; 16]>()) };
        note_target(ty, target);
        // Targets: 0 and 1 the rumble motors (they reach the pad as rumble
        // already), 2 L2, 3 R2, 4 the light bar (lobomfz/VIctory-xmem#273).
        if target == 4 {
            let colour = match ty {
                1 => Some([values[0], values[1], values[2]]),
                2 => Some(LIGHTBAR_DEFAULT),
                _ => None,
            };
            if let Some(colour) = colour {
                *TITLE_LIGHTBAR
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(colour);
            }
            continue;
        }
        if !feedback.enabled() {
            continue;
        }
        let slot = match target {
            2 => &mut found.left,
            3 => &mut found.right,
            _ => continue,
        };
        let Some(effect) = super::ps5_trigger::decode(ty, &values) else {
            continue;
        };
        // A release is no effect: the pad loop sends the pad its release.
        let scaled = super::ps5_trigger::scaled(
            effect,
            TRIGGER_STRENGTH.load(std::sync::atomic::Ordering::Relaxed),
        );
        let bytes = super::ps5_trigger::encode(scaled);
        *slot = if bytes[0] == 0x05 { [0; 11] } else { bytes };
    }
    if feedback.enabled() {
        let mut hooked = HOOKED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if feedback.allows() {
            *hooked = found;
        }
    }
}

/// Adaptive trigger resistance strength percentage (`25..=100`, default `100`).
static TRIGGER_STRENGTH: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(100);

pub fn set_trigger_strength(percent: u8) {
    TRIGGER_STRENGTH.store(percent.clamp(25, 100), std::sync::atomic::Ordering::Relaxed);
}

/// The D-pad hat (low nibble of the first button byte): 0 up, clockwise in
/// eighths, 8 and above centred.
fn hat(value: u8) -> u32 {
    match value & 0xF {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => RIGHT | DOWN,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        7 => LEFT | UP,
        _ => 0,
    }
}

/// Face buttons in the first button byte, the rest in the second and third
/// (the PS button and the mute button have no console pad button). Both pads
/// lay the three bytes out alike; the DualShock 4's Share is the
/// DualSense's Create.
const BUTTONS: [(usize, u8, u32); 12] = [
    (0, 0x10, X), // square
    (0, 0x20, A), // cross
    (0, 0x40, B), // circle
    (0, 0x80, Y), // triangle
    (1, 0x01, LEFT_SHOULDER),
    (1, 0x02, RIGHT_SHOULDER),
    (1, 0x10, VIEW), // create
    (1, 0x20, MENU), // options
    (1, 0x40, LEFT_STICK),
    (1, 0x80, RIGHT_STICK),
    (2, 0x01, GUIDE), // PS button (host-only F10 toggle)
    (2, 0x02, VIEW), // touchpad click
];

/// Raw `(create_or_share_held, touchpad_click_held)` bits for split-click touchpad mode.
fn raw_clicks(pad: Sony, report: &[u8], bluetooth: bool) -> (bool, bool) {
    let buttons = match (pad, report.first(), bluetooth) {
        (Sony::DualSense, Some(0x01), false) => 8,
        (Sony::DualSense, Some(0x31), true) => 9,
        (Sony::DualSense, Some(0x01), true) => 5,
        (Sony::DualShock4, Some(0x01), _) => 5,
        (Sony::DualShock4, Some(0x11), _) => 7,
        _ => return (false, false),
    };
    let Some(bytes) = report.get(buttons..buttons + 3) else {
        return (false, false);
    };
    (bytes[1] & 0x10 != 0, bytes[2] & 0x02 != 0)
}

fn apply_split_click(state: &mut PadState, create_held: bool) {
    if !create_held {
        state.buttons &= !VIEW;
    }
    state.buttons |= MENU;
}

/// Maps a stick byte (`0..=255`, hardware centre `128`) onto `-1.0..=1.0` with
/// the centre reading **exactly** `0.0`: 128 steps below, 127 above. Dividing
/// by `127.5` instead left a centred stick reading `+1/255` on every axis.
/// Adapted from `60-vodka-rdna` `3f0ab43` / `recompdev/tequila` v0.3.0 (`49973e7`, GPL-3.0).
fn stick_axis(v: u8) -> f32 {
    let from_centre = f32::from(v) - 128.0;
    (from_centre / if v < 128 { 128.0 } else { 127.0 }).clamp(-1.0, 1.0)
}

/// Decodes DualSense Edge (`PID 0x0DF2`) extended bits from `buttons[2]`
/// per Linux `hid-playstation.c`:
/// - bit 4 (`0x10`): FnL (`DS_EDGE_BUTTONS_FN1`)
/// - bit 5 (`0x20`): FnR (`DS_EDGE_BUTTONS_FN2`)
/// - bit 6 (`0x40`): Left back paddle (`L4` / `DS_EDGE_BUTTONS_LEFT_PADDLE`)
/// - bit 7 (`0x80`): Right back paddle (`R4` / `DS_EDGE_BUTTONS_RIGHT_PADDLE`)
fn parse_edge_buttons(byte2: u8) -> u32 {
    let mut out = 0u32;
    if byte2 & 0x10 != 0 {
        out |= EDGE_FN_L;
    }
    if byte2 & 0x20 != 0 {
        out |= EDGE_FN_R;
    }
    if byte2 & 0x40 != 0 {
        out |= EDGE_LEFT_PADDLE;
    }
    if byte2 & 0x80 != 0 {
        out |= EDGE_RIGHT_PADDLE;
    }
    out
}

/// The pad in one input report, `None` for a report of another kind.
/// `bluetooth`: the pad is connected over Bluetooth, where the DualSense's
/// full report is 0x31 (one byte further in) and 0x01 is the short report
/// the pad sends before it was asked for the full one. The DualShock 4's
/// 0x01 is the same report over USB and Bluetooth (buttons before the
/// triggers, as in the DualSense's short one), and its full Bluetooth report
/// 0x11 is that two bytes further in; 0x11 is never a USB report, so it
/// needs no transport.
#[cfg(test)]
pub(super) fn parse(pad: Sony, report: &[u8], bluetooth: bool) -> Option<PadState> {
    parse_with_edge(pad, report, bluetooth, false)
}

/// Same as [`parse`], additionally decoding DualSense Edge (`PID 0x0DF2`)
/// back-paddle and Fn buttons from full USB (`0x01`) / BT (`0x31`) reports
/// when `is_edge` is true.
pub(super) fn parse_with_edge(
    pad: Sony,
    report: &[u8],
    bluetooth: bool,
    is_edge: bool,
) -> Option<PadState> {
    // Offsets of the sticks (LX LY RX RY), the triggers (L2 R2) and the
    // three button bytes.
    let first = *report.first()?;
    let (sticks, triggers, buttons, full_ds) = match (pad, first, bluetooth) {
        (Sony::DualSense, 0x01, false) => (1, 5, 8, true),
        (Sony::DualSense, 0x31, true) => (2, 6, 9, true),
        (Sony::DualSense, 0x01, true) => (1, 8, 5, false),
        (Sony::DualShock4, 0x01, _) => (1, 8, 5, false),
        (Sony::DualShock4, 0x11, _) => (3, 10, 7, false),
        _ => return None,
    };
    if report.len() < sticks + 4 || report.len() < triggers + 2 || report.len() < buttons + 3 {
        return None;
    }
    let bytes = &report[buttons..buttons + 3];
    // 0 to 255 with 128 centred; down is positive on the pad, up here.
    let axis = stick_axis;
    let mut btn_bits = BUTTONS
        .iter()
        .filter(|&&(byte, mask, _)| bytes[byte] & mask != 0)
        .fold(hat(bytes[0]), |all, &(_, _, bit)| all | bit);
    if is_edge && full_ds {
        btn_bits |= parse_edge_buttons(bytes[2]);
    }
    Some(PadState {
        buttons: btn_bits,
        left_trigger: f32::from(report[triggers]) / 255.0,
        right_trigger: f32::from(report[triggers + 1]) / 255.0,
        left_x: axis(report[sticks]),
        left_y: -axis(report[sticks + 1]),
        right_x: axis(report[sticks + 2]),
        right_y: -axis(report[sticks + 3]),
    })
}

/// How far a DualSense trigger has to travel to read as fully pressed: 95%.
///
/// The Xbox build's input checks ask for a press of very nearly 1.0 in places,
/// and DualSense triggers often peak at 243-249/255 under adaptive-trigger
/// resistance or normal wear (`larpcity/larp`).
#[cfg(any(windows, test))]
const FULL_PRESS: f32 = 0.95;

/// Rescales both triggers so that [`FULL_PRESS`] of their travel reads as 1.0,
/// keeping lighter pulls proportional below it.
#[cfg(any(windows, test))]
fn full_press_short_of_end(state: &mut PadState) {
    let stretch = |value: f32| (value / FULL_PRESS).min(1.0);
    state.left_trigger = stretch(state.left_trigger);
    state.right_trigger = stretch(state.right_trigger);
}

/// The Bluetooth address in a pairing feature report (0x09, the address at
/// 1..7 on both transports), `None` when it is too short or all zeros.
fn mac(pairing: &[u8]) -> Option<[u8; 6]> {
    let mac: [u8; 6] = pairing.get(1..7)?.try_into().ok()?;
    (mac != [0; 6]).then_some(mac)
}

/// The Bluetooth address in the serial number Windows gives a Bluetooth HID
/// device (twelve hex digits, the first byte first as the address is
/// written; separators allowed), in the pairing report's order (last byte
/// first), `None` for anything else. A DualShock 4 on Bluetooth has no
/// pairing report to ask, and without the address its USB twin is not
/// recognised: only that is lost when this reads nothing.
fn serial_mac(serial: &str) -> Option<[u8; 6]> {
    let digits: Vec<u8> = serial
        .bytes()
        .filter(|c| !matches!(c, b':' | b'-'))
        .map(|c| char::from(c).to_digit(16).map(|d| d as u8))
        .collect::<Option<_>>()?;
    if digits.len() != 12 {
        return None;
    }
    let mut mac = [0u8; 6];
    // Last byte first.
    for (byte, pair) in mac.iter_mut().rev().zip(digits.chunks(2)) {
        *byte = pair[0] << 4 | pair[1];
    }
    (mac != [0; 6]).then_some(mac)
}

/// The DualShock 4 adapter's report while no pad is paired with it: bit 2
/// of byte 31 of its 64-byte USB report, which a pad (wired or through the
/// adapter) leaves clear (as Linux's `hid-sony` reads it).
fn dongle_empty(report: &[u8]) -> bool {
    report.len() >= 64 && report[0] == 0x01 && report[31] & 0x04 != 0
}

/// CRC-32 (IEEE) as Sony's Bluetooth output reports carry it.
pub(super) fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for byte in parts.iter().flat_map(|p| p.iter()) {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// The output report that sets the motors (`low` the left, heavy one;
/// `high` the right, light one) and, on a DualSense, the adaptive-trigger
/// effects in `triggers`. Over Bluetooth the report is 78 bytes ending in
/// its CRC (seeded with 0xA2, the HID output header). Windows takes a write
/// as long as the device's longest output report (`length`, 547 bytes for
/// these pads over Bluetooth), so the report is padded with zeros to that
/// after the CRC, which stays at 74.
/// `LARP_DS_RUMBLE_V1=1` opts back into legacy `COMPATIBLE_VIBRATION` (bit 0)
/// instead of DualSense fw >= 2.24 `COMPATIBLE_VIBRATION2` (`valid_flag2` bit 2).
fn rumble_v1() -> bool {
    static V1: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("LARP_DS_RUMBLE_V1").ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        })
    });
    *V1
}

#[cfg(test)]
pub(super) fn rumble_report(
    pad: Sony,
    bluetooth: bool,
    length: usize,
    low: u16,
    high: u16,
    triggers: Triggers,
) -> Vec<u8> {
    rumble_report_with_lightbar(pad, bluetooth, length, low, high, triggers, None, false)
}

pub(super) fn rumble_report_with_lightbar(
    pad: Sony,
    bluetooth: bool,
    length: usize,
    low: u16,
    high: u16,
    triggers: Triggers,
    lightbar: Option<[u8; 3]>,
    audio_haptics_active: bool,
) -> Vec<u8> {
    let (low, high) = ((low >> 8) as u8, (high >> 8) as u8);
    // DualSense USB reports always need >= 48 bytes so `valid_flag2` at
    // `r[common + 38]` (byte 39) is in bounds for `COMPATIBLE_VIBRATION2`.
    let min_usb = if pad == Sony::DualSense { 48 } else { 32 };
    let mut r = vec![0u8; if bluetooth { 78 } else { length.max(min_usb) }];
    // Where the part both transports share (flags, then the motors) starts.
    let common = match (pad, bluetooth) {
        (Sony::DualSense, false) => {
            r[0] = 0x02;
            1
        }
        (Sony::DualSense, true) => {
            r[0] = 0x31;
            r[1] = 0x00; // sequence 0
            r[2] = 0x10; // the tag Sony's driver sends
            3
        }
        (Sony::DualShock4, false) => {
            r[0] = 0x05;
            1
        }
        (Sony::DualShock4, true) => {
            r[0] = 0x11;
            r[1] = 0xC0; // a HID report, with a CRC
            3
        }
    };
    // DualSense: when USB audio haptics are streaming on channels 3 & 4, leave
    // `COMPATIBLE_VIBRATION` / `HAPTICS_SELECT` clear so HID reports (trigger
    // effects, lightbar) never mute the VCM audio path (`10-revictory` fa82be4).
    // When audio haptics are NOT streaming, always send the motor mode bits
    // (even on 0,0) so Bluetooth/non-audio rumble stops cleanly.
    match pad {
        Sony::DualSense => {
            if !audio_haptics_active {
                r[common] |= 0x02; // HAPTICS_SELECT
                if rumble_v1() {
                    r[common] |= 0x01; // COMPATIBLE_VIBRATION (legacy)
                } else if common + 38 < r.len() {
                    r[common + 38] |= 0x04; // COMPATIBLE_VIBRATION2 (fw >= 2.24)
                }
                r[common + 2] = high;
                r[common + 3] = low;
            }
        }
        Sony::DualShock4 => {
            r[common] = 0x01;
            r[common + 3] = high;
            r[common + 4] = low;
        }
    }
    if pad == Sony::DualSense {
        if triggers.right[0] != 0 && r.len() >= common + 21 {
            r[common] |= 0x04;
            r[common + 10..common + 21].copy_from_slice(&triggers.right);
        }
        if triggers.left[0] != 0 && r.len() >= common + 32 {
            r[common] |= 0x08;
            r[common + 21..common + 32].copy_from_slice(&triggers.left);
        }
        if let Some([red, green, blue]) = lightbar
            && r.len() > common + 46
        {
            // DS_OUTPUT_VALID_FLAG1_LIGHTBAR_CONTROL_ENABLE (0x04)
            r[common + 1] |= 0x04;
            r[common + 38] |= 0x02; // lightbar setup enable
            r[common + 41] = 0x02; // enable LEDs immediately
            r[common + 44] = red;
            r[common + 45] = green;
            r[common + 46] = blue;
        }
    }
    if bluetooth {
        let crc = crc32(&[&[0xA2], &r[..74]]);
        r[74..].copy_from_slice(&crc.to_le_bytes());
        r.resize(length.max(78), 0);
    }
    r
}

#[cfg(windows)]
pub(super) use host::{hid_paths, pads_into, rumble, stop_rumble};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Auto,
    Both,
}

/// `LARP_DUALSENSE` / `LARP_DS_HID`: 0 reads no PlayStation pad via native HID
/// (delegating to SDL3 when present), 1 reads them beside XInput's pads, else Auto.
#[cfg(windows)]
pub(super) fn mode() -> Mode {
    static MODE: std::sync::LazyLock<Mode> = std::sync::LazyLock::new(|| {
        if let Ok(v) = std::env::var("LARP_DS_HID")
            && matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        {
            return Mode::Off;
        }
        match std::env::var("LARP_DUALSENSE").as_deref() {
            Ok("0") => Mode::Off,
            Ok("1") => Mode::Both,
            _ => Mode::Auto,
        }
    });
    *MODE
}

/// Whether PlayStation capacitive touchpad map pan/pinch-zoom should keep `mapmouse` hooked.
pub(crate) fn touchpad_map_enabled() -> bool {
    #[cfg(windows)]
    {
        mode() != Mode::Off && super::touchpad::mode().map_enabled()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Whether a PlayStation pad (DualSense, DualSense Edge or DualShock 4) is
/// connected, read from the HID device paths alone, without opening one:
/// the runner draws PlayStation prompts at the start when it is (unless
/// `LARP_PROMPTS=xbox`).
/// None with `LARP_DUALSENSE=0`, which reads no PlayStation pad.
#[cfg(windows)]
pub(super) fn present() -> bool {
    mode() != Mode::Off
        && super::hidwatch::paths(std::time::Duration::from_secs(1))
            .iter()
            .any(|path| in_path(&String::from_utf16_lossy(path)).is_some())
}

fn vid_pid_in_path(path: &str) -> Option<(u16, u16)> {
    let path = path.to_ascii_lowercase();
    let hex = |key: &str| -> Option<u16> {
        let at = path.find(key)? + key.len();
        let digits = path.get(at..at + 4)?;
        digits
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
            .then(|| u16::from_str_radix(digits, 16).ok())
            .flatten()
    };
    let vendor = hex("vid_").or_else(|| hex("vid&0002"))?;
    let product = hex("pid_").or_else(|| hex("pid&"))?;
    Some((vendor, product))
}

/// The PlayStation pad a HID device path names by its vendor and product
/// id: `vid_054c&pid_0ce6` on USB, `vid&0002054c_pid&0ce6` on Bluetooth.
pub(super) fn in_path(path: &str) -> Option<Sony> {
    let (vendor, product) = vid_pid_in_path(path)?;
    Sony::of(vendor, product)
}

/// Returns true when a HID device path identifies a DualSense Edge (`PID 0x0DF2`).
pub(super) fn is_dualsense_edge_path(path: &str) -> bool {
    vid_pid_in_path(path) == Some((SONY, DUALSENSE_EDGE_PID))
}

/// Transport deduplication action for the same controller MAC (`USB > BT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TwinAction {
    Open,
    SkipTwin,
    PreemptId(u64),
}

/// Decides whether a newly discovered PlayStation transport should open, be
/// recorded as a redundant twin, or preempt an existing Bluetooth twin because
/// USB always takes priority over Bluetooth for the same controller MAC.
fn decide_twin_action(
    existing: &[(u64, Option<[u8; 6]>, bool)],
    mac: Option<[u8; 6]>,
    bluetooth: bool,
) -> TwinAction {
    let Some(mac) = mac else {
        return TwinAction::Open;
    };
    let Some(&(existing_id, _, existing_bt)) = existing.iter().find(|&&(_, m, _)| m == Some(mac))
    else {
        return TwinAction::Open;
    };
    if !bluetooth && existing_bt {
        TwinAction::PreemptId(existing_id)
    } else {
        TwinAction::SkipTwin
    }
}

fn is_bt_path_lower(lower: &str) -> bool {
    lower.contains("{00001124-")
}

#[cfg(any(windows, test))]
fn order_usb_before_bluetooth(paths: &[Vec<u16>]) -> Vec<&Vec<u16>> {
    let mut ordered: Vec<&Vec<u16>> = paths.iter().collect();
    ordered.sort_by_key(|path| is_bt_path_lower(&String::from_utf16_lossy(path).to_ascii_lowercase()));
    ordered
}

/// XInput does not identify the corresponding physical HID device. Prefer
/// it in automatic mode. If both sources are requested, retain the slot of
/// every connected HID pad unless that slot has been claimed by XInput.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn slots(
    mode: Mode,
    mut xinput: [Option<PadState>; super::PADS],
    assigned: &mut [Option<u64>; super::PADS],
    hid: impl FnOnce() -> Vec<(u64, PadState)>,
) -> [Option<PadState>; super::PADS] {
    if mode == Mode::Off || mode == Mode::Auto && xinput.iter().any(Option::is_some) {
        assigned.fill(None);
        return xinput;
    }
    let pads = hid();
    for (slot, owner) in xinput.iter_mut().zip(assigned.iter_mut()) {
        if slot.is_none()
            && let Some((_, state)) = pads.iter().find(|(id, _)| Some(*id) == *owner)
        {
            *slot = Some(*state);
        } else {
            *owner = None;
        }
    }
    for (id, state) in pads {
        if assigned.contains(&Some(id)) {
            continue;
        }
        let Some(slot) = xinput.iter().position(Option::is_none) else {
            break;
        };
        xinput[slot] = Some(state);
        assigned[slot] = Some(id);
    }
    xinput
}

/// State transition on a `QUIET_MS` overlapped read timeout (before `full_reports` probe):
/// - Dongle adapters report continuously even when unpaired, so silence clears to `None`.
/// - Non-dongle pads stay connected with neutral `PadState::default()` once connected so
///   brief read stalls during heavy compile bursts never trigger a false disconnect pause;
///   a genuinely gone pad is still removed immediately when `full_reports` fails or reads error.
fn quiet_timeout_state(dongle: bool, current: Option<PadState>) -> Option<PadState> {
    if dongle {
        None
    } else {
        current.map(|_| PadState::default())
    }
}

#[cfg(windows)]
mod host {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{LazyLock, Mutex, PoisonError};
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA,
        SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList,
        SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW, SetupDiGetDeviceInterfaceDetailW,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{
        HIDD_ATTRIBUTES, HIDP_CAPS, HIDP_STATUS_SUCCESS, HidD_FreePreparsedData,
        HidD_GetAttributes, HidD_GetFeature, HidD_GetHidGuid, HidD_GetPreparsedData,
        HidD_GetSerialNumberString, HidP_GetCaps,
    };
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_IO_INCOMPLETE, ERROR_IO_PENDING, GENERIC_READ, GENERIC_WRITE,
        GetLastError, HANDLE, INVALID_HANDLE_VALUE, WAIT_TIMEOUT,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        ReadFile, WriteFile,
    };
    use windows_sys::Win32::System::IO::{
        CancelIoEx, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
    };
    use windows_sys::Win32::System::Threading::CreateEventW;

    use super::{
        DONGLE, EDGE_BUTTONS_MASK, PadState, SONY, Sony, Triggers, apply_split_click,
        dongle_empty, lightbar, mac, parse_with_edge, raw_clicks, resolve_trigger_transition,
        rumble_report_with_lightbar, serial_mac, triggers,
    };

    /// How often to look for newly connected pads.
    const SCAN: Duration = Duration::from_secs(2);

    /// A pad in full-report mode sends reports all the time (hundreds a
    /// second); this long without one and we ask it whether it is still
    /// there. Over Bluetooth Windows can keep the device after the pad is
    /// switched off or out of range, and a read then waits for ever.
    const QUIET_MS: u32 = 500;

    /// The longest a reader waits for a rumble report to go out before it
    /// gives up on it and reads on.
    const WRITE_MS: u32 = 100;

    struct Pad {
        /// This connection's: a pad that reconnects gets a new one.
        id: u64,
        kind: Sony,
        path: Vec<u16>,
        /// The pad's Bluetooth address, the same over USB and Bluetooth:
        /// one pad seen through both is opened once, preferring USB.
        mac: Option<[u8; 6]>,
        /// Whether this open reader uses Bluetooth (USB preempts BT for same MAC).
        bluetooth: bool,
        /// Set when a USB twin connects for the same MAC so this BT reader exits cleanly.
        preempted: Arc<AtomicBool>,
        /// `None` until the first report, and while the pad is silent.
        state: Option<PadState>,
        /// The motor speeds (low, high) the title asked for last; the
        /// reader sends them when they change.
        rumble: (u16, u16),
        /// Active virtual D-pad button pulse emitted by a capacitive touchpad swipe.
        pulse: Option<(u32, Instant)>,
    }

    /// The open pads, in the order they were found.
    static PADS: Mutex<Vec<Pad>> = Mutex::new(Vec::new());

    fn lock() -> std::sync::MutexGuard<'static, Vec<Pad>> {
        PADS.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Paths found to be a pad already open over its other transport, with
    /// its address: not opened again on every scan (two feature reports
    /// and a log line each time) while that pad stays open.
    static TWINS: Mutex<Vec<(Vec<u16>, [u8; 6])>> = Mutex::new(Vec::new());

    /// Fills `out` with the open pads' latest states (merging active touchpad swipe pulses).
    pub(in super::super) fn pads_into(out: &mut Vec<(u64, PadState)>) {
        static STARTED: LazyLock<()> = LazyLock::new(|| {
            std::thread::spawn(|| {
                let mut since = std::time::Instant::now();
                loop {
                    let seen = super::super::hidwatch::changes();
                    scan();
                    if super::super::hidwatch::wait(
                        seen,
                        super::super::hidwatch::pace(SCAN, since.elapsed()),
                    ) {
                        since = std::time::Instant::now();
                    }
                }
            });
        });
        LazyLock::force(&STARTED);
        static PREFER_DUALSENSE: LazyLock<bool> = LazyLock::new(|| {
            std::env::var("LARP_PREFER_DUALSENSE").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
            })
        });
        static PREFER_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let now = Instant::now();
        out.clear();
        let pads = lock();
        let prefer = *PREFER_DUALSENSE
            && pads.len() > 1
            && pads.iter().any(|p| p.state.is_some() && p.kind == Sony::DualSense);
        if PREFER_ACTIVE.swap(prefer, Ordering::Relaxed) != prefer {
            tracing::info!(prefer, "DualSense priority for duplicate PlayStation inputs (LARP_PREFER_DUALSENSE)");
        }
        for pad in pads.iter().filter(|p| !prefer || p.kind == Sony::DualSense) {
            if let Some(mut state) = pad.state {
                if let Some((bits, until)) = pad.pulse
                    && now < until
                {
                    state.buttons |= bits;
                }
                out.push((pad.id, state));
            }
        }
    }

    #[allow(dead_code)]
    pub(in super::super) fn pads() -> Vec<(u64, PadState)> {
        let mut out = Vec::new();
        pads_into(&mut out);
        out
    }

    /// Asks pad `id` (a connection id from [`pads`]) to run its motors at
    /// these speeds; its reader sends them with the next report. A pad that
    /// went away is ignored.
    pub(in super::super) fn rumble(id: u64, low: u16, high: u16) {
        if let Some(pad) = lock().iter_mut().find(|pad| pad.id == id) {
            pad.rumble = (low, high);
        }
    }

    /// Asks every open pad to stop its motors (the game is ending: a pad
    /// left rumbling would run on until it is switched off). Their readers
    /// send it with their next report, within a few milliseconds.
    #[allow(dead_code)]
    pub(in super::super) fn stop_rumble() -> bool {
        let mut pads = lock();
        let any = pads.iter().any(|pad| pad.rumble != (0, 0));
        for pad in pads.iter_mut() {
            pad.rumble = (0, 0);
        }
        any
    }

    /// Windows sizes each report buffer for its top-level HID collection.
    /// The calibration and pairing reports use the same feature buffer; an
    /// output report is written as long as `output`, 0 when the pad
    /// declares none (then it does not rumble).
    struct Reports {
        input: Vec<u8>,
        feature: Vec<u8>,
        output: usize,
    }

    impl Reports {
        fn for_device(handle: HANDLE) -> Option<Self> {
            let mut data = 0;
            // SAFETY: the device is open and the output is writable.
            if !unsafe { HidD_GetPreparsedData(handle, &mut data) } {
                return None;
            }
            let mut caps = HIDP_CAPS::default();
            // SAFETY: `data` was obtained above and is released after its last use.
            let status = unsafe { HidP_GetCaps(data, &mut caps) };
            unsafe { HidD_FreePreparsedData(data) };
            if status != HIDP_STATUS_SUCCESS
                || caps.InputReportByteLength == 0
                || caps.FeatureReportByteLength == 0
            {
                return None;
            }
            Some(Self {
                input: vec![0; usize::from(caps.InputReportByteLength)],
                feature: vec![0; usize::from(caps.FeatureReportByteLength)],
                output: usize::from(caps.OutputReportByteLength),
            })
        }
    }

    /// Feature report `id` into `buffer` (its first byte), `false` when the
    /// pad did not answer. A round trip to the pad, so over Bluetooth it also
    /// tells whether the pad is still there.
    fn feature(handle: HANDLE, id: u8, buffer: &mut [u8]) -> bool {
        buffer.fill(0);
        buffer[0] = id;
        // SAFETY: the buffer is as long as we say.
        unsafe { HidD_GetFeature(handle, buffer.as_mut_ptr().cast(), buffer.len() as u32) }
    }

    /// Asks for the calibration report: it switches a pad on Bluetooth to
    /// full reports (DualSense 0x31, DualShock 4 0x11), again after it
    /// reconnected; over USB it changes nothing. `false` when the pad did
    /// not answer.
    fn full_reports(handle: HANDLE, pad: Sony, buffer: &mut [u8]) -> bool {
        feature(handle, pad.full_reports_feature(), buffer)
    }

    /// The pad's Bluetooth address, `None` when it does not tell: from its
    /// pairing report, or for a DualShock 4 on Bluetooth (no pairing report
    /// there) from the serial number Windows gives the device.
    fn address(handle: HANDLE, pad: Sony, bluetooth: bool, buffer: &mut [u8]) -> Option<[u8; 6]> {
        if pad == Sony::DualShock4 && bluetooth {
            let mut serial = [0u16; 128];
            // SAFETY: the buffer is as long as we say, in bytes.
            let ok = unsafe {
                HidD_GetSerialNumberString(
                    handle,
                    serial.as_mut_ptr().cast(),
                    size_of_val(&serial) as u32,
                )
            };
            let end = serial.iter().position(|&c| c == 0).unwrap_or(serial.len());
            return ok
                .then(|| serial_mac(&String::from_utf16_lossy(&serial[..end])))
                .flatten();
        }
        feature(handle, pad.pairing_feature(), buffer)
            .then(|| mac(buffer))
            .flatten()
    }

    /// Metadata belonging to the output report currently in flight.
    #[derive(Clone, Copy)]
    struct PendingWrite {
        speeds: (u16, u16),
        triggers: Triggers,
        lightbar: Option<[u8; 3]>,
        streaming: bool,
        fresh: Triggers,
    }

    /// One overlapped output report in flight while the reader thread keeps
    /// polling input (`02-larpcity @ e6e33d990`, `#1619`). Eliminates up to
    /// `WRITE_MS` (100 ms) input stalls during combat rumble/trigger updates.
    struct Sending {
        handle: HANDLE,
        event: HANDLE,
        /// Boxed so `OVERLAPPED` never moves while Windows holds its address.
        overlapped: Box<OVERLAPPED>,
        report: Vec<u8>,
        since: Option<Instant>,
        pending: Option<PendingWrite>,
        limit: Duration,
    }

    impl Sending {
        fn new(handle: HANDLE, event: HANDLE) -> Self {
            Self {
                handle,
                event,
                // SAFETY: plain zero-initializable Win32 struct.
                overlapped: Box::new(unsafe { std::mem::zeroed() }),
                report: Vec::new(),
                since: None,
                pending: None,
                limit: Duration::from_millis(u64::from(WRITE_MS)),
            }
        }

        fn in_flight(&self) -> bool {
            self.since.is_some()
        }

        /// Starts sending `report` asynchronously; returns `false` on immediate failure.
        fn start(&mut self, report: Vec<u8>, pending: Option<PendingWrite>) -> bool {
            assert!(self.since.is_none(), "one output report at a time");
            self.report = report;
            // SAFETY: plain zero-initializable Win32 struct.
            *self.overlapped = unsafe { std::mem::zeroed() };
            self.overlapped.hEvent = self.event;
            // SAFETY: `self.report` and boxed `self.overlapped` stay valid and unmoved
            // until `wait`/`give_up` observes completion (enforced by `Drop`).
            let started = unsafe {
                WriteFile(
                    self.handle,
                    self.report.as_ptr(),
                    self.report.len() as u32,
                    std::ptr::null_mut(),
                    &mut *self.overlapped,
                )
            };
            // SAFETY: plain Win32 query.
            if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
                self.pending = None;
                return false;
            }
            self.since = Some(Instant::now());
            self.pending = pending;
            true
        }

        /// Polls completion, waiting at most `ms` ms; `None` while still pending.
        fn wait(&mut self, ms: u32) -> Option<(bool, Option<PendingWrite>)> {
            let mut put = 0;
            // SAFETY: overlapped write was started in `start`.
            let ended =
                unsafe { GetOverlappedResultEx(self.handle, &*self.overlapped, &mut put, ms, 0) }
                    != 0;
            // SAFETY: plain Win32 query.
            if !ended && matches!(unsafe { GetLastError() }, WAIT_TIMEOUT | ERROR_IO_INCOMPLETE) {
                return None;
            }
            self.since = None;
            let pending = self.pending.take();
            Some((ended, pending))
        }

        /// Cancels an in-flight write and waits for it to finish so Windows
        /// stops referencing `report` and `overlapped`.
        fn give_up(&mut self) -> (bool, Option<PendingWrite>) {
            let mut put = 0;
            // SAFETY: overlapped write was started in `start`.
            let ended = unsafe {
                CancelIoEx(self.handle, &*self.overlapped);
                GetOverlappedResult(self.handle, &*self.overlapped, &mut put, 1) != 0
            };
            self.since = None;
            let pending = self.pending.take();
            (ended, pending)
        }

        /// Non-blocking completion check; cancels if past `limit`.
        fn look(&mut self) -> Option<(bool, Option<PendingWrite>)> {
            let since = self.since?;
            match self.wait(0) {
                None if since.elapsed() >= self.limit => Some(self.give_up()),
                done => done,
            }
        }
    }

    impl Drop for Sending {
        fn drop(&mut self) {
            if self.since.is_some() {
                let _ = self.give_up();
            }
        }
    }

    /// Writes one output report synchronously, waiting at most [`WRITE_MS`];
    /// used only during teardown/preemption after any in-flight write ends.
    fn write(handle: HANDLE, event: HANDLE, report: &[u8]) -> bool {
        let mut sending = Sending::new(handle, event);
        sending.start(report.to_vec(), None)
            && sending
                .wait(WRITE_MS)
                .map_or_else(|| sending.give_up().0, |(ok, _)| ok)
    }

    #[cfg(test)]
    #[test]
    fn async_sending_does_not_block_input_and_cancels_past_limit() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateNamedPipeW(
                name: *const u16,
                open_mode: u32,
                pipe_mode: u32,
                max_instances: u32,
                out_buf: u32,
                in_buf: u32,
                default_timeout: u32,
                security: *const core::ffi::c_void,
            ) -> HANDLE;
            fn ConnectNamedPipe(pipe: HANDLE, overlapped: *mut OVERLAPPED) -> i32;
        }
        const PIPE_ACCESS_DUPLEX: u32 = 3;
        const PIPE_TYPE_MESSAGE: u32 = 4;
        const PIPE_READMODE_MESSAGE: u32 = 2;
        const LENGTH: usize = 32;
        let name: Vec<u16> = format!(r"\\.\pipe\larp-ps-async-{}", std::process::id())
            .encode_utf16()
            .chain([0])
            .collect();
        // SAFETY: unique named pipe per test process with overlapped handles on both ends.
        let (pad, far, event, wrote) = unsafe {
            let pad = CreateNamedPipeW(
                name.as_ptr(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED,
                PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE,
                1,
                0,
                0,
                0,
                std::ptr::null(),
            );
            assert_ne!(pad, INVALID_HANDLE_VALUE);
            let mut ov: OVERLAPPED = std::mem::zeroed();
            let conn = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            ov.hEvent = conn;
            let _ = ConnectNamedPipe(pad, &mut ov);
            let far = CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                std::ptr::null_mut(),
            );
            assert_ne!(far, INVALID_HANDLE_VALUE);
            let mut n = 0;
            assert_ne!(GetOverlappedResult(pad, &ov, &mut n, 1), 0);
            CloseHandle(conn);
            let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            let wrote = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            (pad, far, event, wrote)
        };
        let mut sending = Sending::new(pad, wrote);
        let p1 = PendingWrite {
            speeds: (100, 200),
            triggers: Triggers::default(),
            lightbar: None,
            streaming: false,
            fresh: Triggers::default(),
        };
        assert!(sending.start(vec![1u8; LENGTH], Some(p1)));
        assert!(sending.in_flight());
        // An input read succeeds while the output report is still in flight.
        // SAFETY: buffers and `OVERLAPPED` outlive the awaited read.
        unsafe {
            let (mut ov, mut input): (OVERLAPPED, [u8; 8]) = (std::mem::zeroed(), [0u8; 8]);
            ov.hEvent = event;
            let mut count = 0;
            let started = ReadFile(pad, input.as_mut_ptr(), 8, std::ptr::null_mut(), &mut ov);
            assert!(started != 0 || GetLastError() == ERROR_IO_PENDING);
            assert_ne!(WriteFile(far, [7u8; 8].as_ptr(), 8, &mut count, std::ptr::null_mut()), 0);
            assert_ne!(GetOverlappedResult(pad, &ov, &mut count, 1), 0);
            assert_eq!((count, input), (8, [7; 8]));
        }
        // Past `limit`, `look()` cancels cleanly and reports completion without hanging.
        sending.limit = Duration::ZERO;
        let res = sending.look();
        assert!(res.is_some());
        assert!(!sending.in_flight());
        drop(sending);
        // SAFETY: handles created above; no I/O remains in flight.
        unsafe {
            for h in [event, wrote, far, pad] {
                CloseHandle(h);
            }
        }
    }

    /// Opens the pads not open yet, each with a reader thread.
    fn scan() {
        let paths = super::super::hidwatch::paths(Duration::from_secs(1));
        {
            let pads = lock();
            // A twin whose pad went away is opened again: over USB, say,
            // after the Bluetooth link dropped with the cable still in (or
            // back over Bluetooth after the USB cable is unplugged).
            TWINS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|(path, mac)| {
                    paths.contains(path) && pads.iter().any(|pad| pad.mac == Some(*mac))
                });
        }
        for path in super::order_usb_before_bluetooth(&paths) {
            // Cheap filter before opening anything: Sony's vendor id is in
            // the path, as `vid_054c` (USB) or `vid&0002054c` (Bluetooth).
            let lower = String::from_utf16_lossy(path).to_ascii_lowercase();
            if !lower.contains("054c") {
                continue;
            }
            if lock().iter().any(|pad| pad.path == *path)
                || TWINS
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .iter()
                    .any(|(twin, _)| twin == path)
            {
                continue;
            }
            let Some((handle, mut reports, pad, dongle)) = open(path) else {
                continue;
            };
            // The Bluetooth HID service in the path; reports longer than USB's
            // 64 bytes are Bluetooth's too.
            let bluetooth = super::is_bt_path_lower(&lower) || reports.input.len() > 64;
            let is_edge = super::is_dualsense_edge_path(&lower);
            let preempted = Arc::new(AtomicBool::new(false));
            let link = Link {
                pad,
                dongle,
                bluetooth,
                is_edge,
                preempted: preempted.clone(),
            };
            let name = pad.name();
            // A paired pad that is switched off can still be listed over
            // Bluetooth, and the DualShock 4 adapter without a pad: it does
            // not answer.
            if !full_reports(handle, pad, &mut reports.feature) {
                tracing::debug!(path = %lower, pad = name, "PlayStation pad listed but not answering");
                // SAFETY: just opened, nothing else has it.
                unsafe { CloseHandle(handle) };
                continue;
            }
            let mac = address(handle, pad, bluetooth, &mut reports.feature);
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let (id, preempted_bt) = {
                let mut pads = lock();
                let summary: Vec<(u64, Option<[u8; 6]>, bool)> = pads
                    .iter()
                    .map(|p| (p.id, p.mac, p.bluetooth))
                    .collect();
                match super::decide_twin_action(&summary, mac, bluetooth) {
                    super::TwinAction::Open => {
                        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                        pads.push(Pad {
                            id,
                            kind: pad,
                            path: path.clone(),
                            mac,
                            bluetooth,
                            preempted,
                            state: None,
                            rumble: (0, 0),
                            pulse: None,
                        });
                        (Some(id), None)
                    }
                    super::TwinAction::SkipTwin => (None, None),
                    super::TwinAction::PreemptId(bt_id) => {
                        let bt_info = pads
                            .iter()
                            .position(|p| p.id == bt_id)
                            .map(|idx| {
                                let mut bt = pads.remove(idx);
                                bt.rumble = (0, 0);
                                bt.preempted.store(true, Ordering::Release);
                                (bt.path, bt.mac)
                            });
                        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                        pads.push(Pad {
                            id,
                            kind: pad,
                            path: path.clone(),
                            mac,
                            bluetooth,
                            preempted,
                            state: None,
                            rumble: (0, 0),
                            pulse: None,
                        });
                        (Some(id), bt_info)
                    }
                }
            };
            if let Some((bt_path, Some(bt_mac))) = preempted_bt {
                super::super::note_usb_over_bt_preempt();
                TWINS
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((bt_path, bt_mac));
                tracing::info!(
                    path = %lower,
                    pad = name,
                    "PlayStation USB preempted Bluetooth twin for same controller MAC"
                );
            }
            let Some(id) = id else {
                tracing::info!(path = %lower, pad = name, bluetooth, "PlayStation pad already open over the other transport");
                if let Some(mac) = mac {
                    TWINS
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push((path.clone(), mac));
                }
                // SAFETY: just opened, nothing else has it.
                unsafe { CloseHandle(handle) };
                continue;
            };
            tracing::info!(path = %lower, pad = name, bluetooth, is_edge, "PlayStation pad connected");
            let raw = handle as usize;
            if let Err(error) = std::thread::Builder::new()
                .name("PlayStation pad reader".into())
                .spawn(move || read(raw as HANDLE, id, link, reports))
            {
                lock().retain(|pad| pad.id != id);
                // SAFETY: just opened, and no reader has it.
                unsafe { CloseHandle(handle) };
                tracing::warn!(%error, "could not start a PlayStation pad reader");
            }
        }
    }

    /// What a reader needs to know about its pad.
    #[derive(Clone)]
    struct Link {
        pad: Sony,
        /// The DualShock 4 adapter, which reports while no pad is paired.
        dongle: bool,
        bluetooth: bool,
        /// DualSense Edge (`PID 0x0DF2`) exposes back-paddle and Fn bits.
        is_edge: bool,
        /// Signaled when USB preempts this Bluetooth reader for the same MAC.
        preempted: Arc<AtomicBool>,
    }

    /// Reads reports until the pad goes away, then forgets it. Between
    /// reports it sends the pad the motor speeds the title asked for, when
    /// they changed: here rather than on the title's thread, which a write
    /// to a pad that went quiet would hold up.
    fn read(handle: HANDLE, id: u64, link: Link, mut reports: Reports) {
        let Link {
            pad: kind,
            dongle,
            bluetooth,
            is_edge,
            preempted,
        } = link;
        // Sets the state + optional touchpad pulse update, and tells the motor speeds.
        let set = |state: Option<PadState>, pulse: Option<Option<(u32, Instant)>>| {
            lock().iter_mut().find(|pad| pad.id == id).map(|pad| {
                pad.state = state;
                if let Some(p) = pulse {
                    pad.pulse = p;
                }
                pad.rumble
            })
        };
        let clear_quiet = || {
            if let Some(pad) = lock().iter_mut().find(|pad| pad.id == id) {
                pad.state = super::quiet_timeout_state(dongle, pad.state);
                pad.pulse = None;
            }
        };
        let touchpad_mode = super::super::touchpad::mode();
        let mut touchpad = super::super::touchpad::TouchpadTracker::new();
        // SAFETY: unnamed manual-reset events; no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        let wrote = if event.is_null() {
            std::ptr::null_mut()
        } else {
            // SAFETY: unnamed manual-reset event; no security attributes.
            unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) }
        };
        if event.is_null() || wrote.is_null() {
            // SAFETY: close whichever event handle succeeded, plus the device handle.
            unsafe {
                if !event.is_null() {
                    CloseHandle(event);
                }
                if !wrote.is_null() {
                    CloseHandle(wrote);
                }
                CloseHandle(handle);
            }
            lock().retain(|pad| pad.id != id);
            tracing::warn!(
                pad = kind.name(),
                bluetooth,
                event_ok = !event.is_null(),
                wrote_ok = !wrote.is_null(),
                "PlayStation pad reader: CreateEventW failed"
            );
            return;
        }
        // The speeds and effects the pad was sent last (a new connection's
        // motors are still) and the ones the title wants.
        let (mut sent, mut wanted) = ((0, 0), (0, 0));
        // A pad keeps the last trigger effect it was sent (a run that ended,
        // or crashed, with one set leaves it stiff); as if one were set, so
        // the first report releases both triggers.
        let mut sent_triggers = Triggers {
            left: [0xFF; 11],
            right: [0xFF; 11],
        };
        let mut sent_lightbar: Option<[u8; 3]> = None;
        let mut sent_streaming = false;
        let mut write_failed = false;
        let mut prev_edge_bits = 0u32;
        let mut retry = super::ReleaseRetry::default();
        let silence_on_preempt = |wrote: HANDLE, sent: (u16, u16)| {
            if sent != (0, 0) && reports.output > 0 && !wrote.is_null() {
                let stop = rumble_report_with_lightbar(
                    kind,
                    bluetooth,
                    reports.output,
                    0,
                    0,
                    Triggers::default(),
                    None,
                    false,
                );
                let _ = write(handle, wrote, &stop);
            }
        };
        let mut sending = Sending::new(handle, wrote);
        let apply_outcome =
            |ok: bool,
             pending: PendingWrite,
             sent: &mut (u16, u16),
             sent_triggers: &mut Triggers,
             sent_lightbar: &mut Option<[u8; 3]>,
             sent_streaming: &mut bool,
             retry: &mut super::ReleaseRetry,
             write_failed: &mut bool| {
                if ok {
                    *sent = pending.speeds;
                    *sent_triggers = pending.triggers;
                    *sent_lightbar = pending.lightbar;
                    *sent_streaming = pending.streaming;
                } else {
                    if kind == Sony::DualSense {
                        retry.failed(*sent_triggers, pending.fresh);
                    }
                    *sent_triggers = pending.triggers;
                    if !*write_failed {
                        *write_failed = true;
                        tracing::info!(
                            pad = kind.name(),
                            bluetooth,
                            "a PlayStation pad rumble report did not go out"
                        );
                    }
                }
            };
        let why = 'pad: loop {
            if event.is_null() {
                break 'pad "no event";
            }
            if preempted.load(Ordering::Acquire) {
                if sending.in_flight() {
                    let _ = sending.give_up();
                }
                silence_on_preempt(wrote, sent);
                break 'pad "preempted by USB";
            }
            if let Some((ok, Some(pending))) = sending.look() {
                apply_outcome(
                    ok,
                    pending,
                    &mut sent,
                    &mut sent_triggers,
                    &mut sent_lightbar,
                    &mut sent_streaming,
                    &mut retry,
                    &mut write_failed,
                );
            }
            let wanted_triggers = triggers();
            let lightbar = lightbar();
            let audio_haptics =
                kind == Sony::DualSense && !bluetooth && super::super::haptics::is_streaming();
            let need_lightbar = lightbar.is_some() && lightbar != sent_lightbar;
            let changed = wanted != sent
                || wanted_triggers != sent_triggers
                || need_lightbar
                || audio_haptics != sent_streaming;
            if !sending.in_flight()
                && retry.needs_write(changed)
                && reports.output > 0
                && !wrote.is_null()
            {
                let fresh = resolve_trigger_transition(sent_triggers, wanted_triggers);
                let outgoing_triggers = retry.prepare(fresh);
                let report = rumble_report_with_lightbar(
                    kind,
                    bluetooth,
                    reports.output,
                    wanted.0,
                    wanted.1,
                    outgoing_triggers,
                    lightbar,
                    audio_haptics,
                );
                let pending = PendingWrite {
                    speeds: wanted,
                    triggers: wanted_triggers,
                    lightbar,
                    streaming: audio_haptics,
                    fresh,
                };
                if !sending.start(report, Some(pending)) {
                    apply_outcome(
                        false,
                        pending,
                        &mut sent,
                        &mut sent_triggers,
                        &mut sent_lightbar,
                        &mut sent_streaming,
                        &mut retry,
                        &mut write_failed,
                    );
                }
            }
            // SAFETY: plain data; only the event is set.
            let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
            overlapped.hEvent = event;
            let mut got = 0;
            // SAFETY: the buffer and `overlapped` outlive the read: every way
            // out below waits for it to end first.
            let started = unsafe {
                ReadFile(
                    handle,
                    reports.input.as_mut_ptr(),
                    reports.input.len() as u32,
                    std::ptr::null_mut(),
                    &mut overlapped,
                )
            };
            // SAFETY: plain query.
            if started == 0 && unsafe { GetLastError() } != ERROR_IO_PENDING {
                break 'pad "read failed";
            }
            loop {
                // SAFETY: the read started above.
                let done =
                    unsafe { GetOverlappedResultEx(handle, &overlapped, &mut got, QUIET_MS, 0) };
                if done != 0 {
                    if got == 0 {
                        break 'pad "read nothing";
                    }
                    break;
                }
                // SAFETY: plain query.
                if unsafe { GetLastError() } != WAIT_TIMEOUT {
                    break 'pad "read failed";
                }
                if preempted.load(Ordering::Acquire) {
                    // SAFETY: cancel pending read and wait before returning.
                    unsafe {
                        CancelIoEx(handle, &overlapped);
                        GetOverlappedResult(handle, &overlapped, &mut got, 1);
                    }
                    if sending.in_flight() {
                        let _ = sending.give_up();
                    }
                    silence_on_preempt(wrote, sent);
                    break 'pad "preempted by USB";
                }
                // Complete/cancel any expired rumble write before issuing a feature report.
                if let Some((ok, Some(pending))) = sending.look() {
                    apply_outcome(
                        ok,
                        pending,
                        &mut sent,
                        &mut sent_triggers,
                        &mut sent_lightbar,
                        &mut sent_streaming,
                        &mut retry,
                        &mut write_failed,
                    );
                }
                // Silent: whatever was held is not held any more, and the
                // pad may be gone without the read failing. Keep non-dongle
                // pads connected with neutral state until `full_reports` fails
                // or an actual HID read error occurs.
                touchpad.reset();
                clear_quiet();
                if !full_reports(handle, kind, &mut reports.feature) {
                    // SAFETY: cancel the read and wait for it to end, so
                    // nothing writes into the input buffer once we return.
                    unsafe {
                        CancelIoEx(handle, &overlapped);
                        GetOverlappedResult(handle, &overlapped, &mut got, 1);
                    }
                    break 'pad "not answering";
                }
            }
            let report = &reports.input[..got as usize];
            super::super::padcfg::ps_report(kind == Sony::DualSense, report, bluetooth);
            // The adapter without a pad: nothing held, and no pad listed.
            let mut pulse_update: Option<Option<(u32, Instant)>> = None;
            let state = if dongle && dongle_empty(report) {
                touchpad.reset();
                pulse_update = Some(None);
                Some(None)
            } else {
                parse_with_edge(kind, report, bluetooth, is_edge).map(|mut state| {
                    if is_edge {
                        let edge = state.buttons & EDGE_BUTTONS_MASK;
                        let rising = edge & !prev_edge_bits;
                        prev_edge_bits = edge;
                        if rising != 0 {
                            super::super::note_edge_paddle_event();
                        }
                    }
                    if kind == Sony::DualSense {
                        super::full_press_short_of_end(&mut state);
                    }
                    if touchpad_mode != super::super::touchpad::TouchpadMode::Off {
                        let packets =
                            super::super::touchpad::parse_report(kind, report, bluetooth);
                        let (create_held, click_held) = raw_clicks(kind, report, bluetooth);
                        let now = Instant::now();
                        let map_generation = crate::mapmouse::active_input_generation();
                        let out = touchpad.update(
                            touchpad_mode,
                            &packets,
                            click_held,
                            map_generation.is_some(),
                            crate::settings::is_open(),
                            now,
                        );
                        if out.click_as_menu {
                            apply_split_click(&mut state, create_held);
                        }
                        if let Some(generation) = map_generation {
                            if out.map_pan != [0.0, 0.0] {
                                crate::mapmouse::on_touchpad_drag(generation, out.map_pan[0], out.map_pan[1]);
                            }
                            if out.map_zoom != 0 {
                                crate::mapmouse::on_touchpad_zoom(generation, out.map_zoom);
                            }
                        }
                        if out.clear_pulse {
                            pulse_update = Some(None);
                        }
                        if out.pulse_buttons != 0 {
                            pulse_update = Some(Some((
                                out.pulse_buttons,
                                now + super::super::touchpad::PULSE_DURATION,
                            )));
                        }
                    }
                    Some(state)
                })
            };
            if let Some(state) = state
                && let Some(asked) = set(state, pulse_update)
            {
                wanted = asked;
            }
        };
        // Cancel any in-flight write before closing its handle and event.
        if sending.in_flight() {
            let _ = sending.give_up();
        }
        drop(sending);
        tracing::info!(
            why,
            pad = kind.name(),
            bluetooth,
            "PlayStation pad disconnected"
        );
        lock().retain(|pad| pad.id != id);
        // SAFETY: ours, and nothing uses them any more.
        unsafe {
            for event in [event, wrote] {
                if !event.is_null() {
                    CloseHandle(event);
                }
            }
            CloseHandle(handle);
        }
    }

    /// The pad at `path` opened for reading and writing, which pad it is and
    /// whether it is the DualShock 4 adapter; `None` when it is something
    /// else or cannot be opened.
    fn open(path: &[u16]) -> Option<(HANDLE, Reports, Sony, bool)> {
        let mut name = path.to_vec();
        name.push(0);
        // SAFETY: a terminated path; no security attributes or template.
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                std::ptr::null_mut(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut attributes = HIDD_ATTRIBUTES {
            Size: size_of::<HIDD_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        // SAFETY: an open device and room for its attributes.
        let ours = unsafe { HidD_GetAttributes(handle, &mut attributes) }
            .then(|| Sony::of(attributes.VendorID, attributes.ProductID))
            .flatten();
        if let Some(pad) = ours
            && let Some(reports) = Reports::for_device(handle)
        {
            let dongle = attributes.VendorID == SONY && attributes.ProductID == DONGLE;
            return Some((handle, reports, pad, dongle));
        }
        // SAFETY: just opened.
        unsafe { CloseHandle(handle) };
        None
    }

    /// The device paths of the HID devices present, without terminators
    /// (also [`super::super::generic`]'s scan).
    pub(in super::super) fn hid_paths() -> Vec<Vec<u16>> {
        let mut paths = Vec::new();
        // SAFETY: plain queries into buffers we own; the list is destroyed
        // before returning.
        unsafe {
            let mut guid = std::mem::zeroed();
            HidD_GetHidGuid(&mut guid);
            let set = SetupDiGetClassDevsW(
                &guid,
                std::ptr::null(),
                std::ptr::null_mut(),
                DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
            );
            if set == INVALID_HANDLE_VALUE as isize {
                return paths;
            }
            for index in 0.. {
                let mut interface = SP_DEVICE_INTERFACE_DATA {
                    cbSize: size_of::<SP_DEVICE_INTERFACE_DATA>() as u32,
                    ..std::mem::zeroed()
                };
                if SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &guid, index, &mut interface)
                    == 0
                {
                    break;
                }
                let mut size = 0;
                SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &interface,
                    std::ptr::null_mut(),
                    0,
                    &mut size,
                    std::ptr::null_mut(),
                );
                if size == 0 {
                    continue;
                }
                // u64s keep the detail's alignment.
                let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
                let detail = buffer
                    .as_mut_ptr()
                    .cast::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>();
                (*detail).cbSize = size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
                if SetupDiGetDeviceInterfaceDetailW(
                    set,
                    &interface,
                    detail,
                    size,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ) == 0
                {
                    continue;
                }
                let start = std::ptr::addr_of!((*detail).DevicePath).cast::<u16>();
                let room = (size as usize
                    - std::mem::offset_of!(SP_DEVICE_INTERFACE_DETAIL_DATA_W, DevicePath))
                    / 2;
                let wide = std::slice::from_raw_parts(start, room);
                let end = wide.iter().position(|&c| c == 0).unwrap_or(room);
                paths.push(wide[..end].to_vec());
            }
            SetupDiDestroyDeviceInfoList(set);
        }
        paths
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_playstation_pad_is_found_by_its_device_path() {
        use super::{Sony, in_path};
        let usb = r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let bluetooth = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&2b3c4d&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let edge = r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let ds4 = r"\\?\HID#VID_054C&PID_09CC#7&bb&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let xbox = r"\\?\HID#VID_045E&PID_0B13&IG_00#7&cc&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let sony_other = r"\\?\HID#VID_054C&PID_1234#7&dd&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert_eq!(in_path(usb), Some(Sony::DualSense));
        assert_eq!(in_path(bluetooth), Some(Sony::DualSense));
        assert_eq!(in_path(edge), Some(Sony::DualSense));
        assert_eq!(in_path(ds4), Some(Sony::DualShock4));
        assert_eq!(in_path(xbox), None);
        assert_eq!(in_path(sony_other), None);
        // Sony headphones share the vendor id: not a pad.
        let headphones = r"\\?\hid#{0000111e-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0d58#a&2&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert_eq!(in_path(headphones), None);
        assert_eq!(in_path("no ids here"), None);
    }

    use super::*;

    #[test]
    fn automatic_input_prefers_the_remapper_in_any_slot_and_falls_back_to_hid() {
        let physical = PadState {
            buttons: A,
            ..PadState::default()
        };
        let remapped = PadState {
            buttons: Y,
            ..PadState::default()
        };
        let mut assigned = [None; super::super::PADS];
        let none = [None; super::super::PADS];
        let xinput = [None, None, Some(remapped), None];

        assert_eq!(
            slots(Mode::Auto, none, &mut assigned, || vec![(1, physical)])[0],
            Some(physical)
        );
        assert_eq!(
            slots(Mode::Auto, xinput, &mut assigned, || panic!(
                "HID not needed"
            )),
            xinput
        );
        assert_eq!(
            slots(Mode::Off, none, &mut assigned, || panic!("HID disabled")),
            none
        );
        assert_eq!(
            slots(Mode::Auto, none, &mut assigned, || vec![(2, physical)])[0],
            Some(physical)
        );
    }

    #[test]
    fn a_surviving_hid_pad_keeps_its_slot_through_disconnect_and_reconnect() {
        let a = PadState {
            buttons: A,
            ..PadState::default()
        };
        let b = PadState {
            buttons: B,
            ..PadState::default()
        };
        let x = PadState {
            buttons: X,
            ..PadState::default()
        };
        let xinput = [None, Some(x), None, None];
        let mut assigned = [None; super::super::PADS];
        assert_eq!(
            slots(Mode::Both, xinput, &mut assigned, || vec![(7, a), (8, b)]),
            [Some(a), Some(x), Some(b), None]
        );
        assert_eq!(
            slots(Mode::Both, xinput, &mut assigned, || vec![(8, b)]),
            [None, Some(x), Some(b), None]
        );
        assert_eq!(
            slots(Mode::Both, xinput, &mut assigned, || vec![(8, b), (9, a)]),
            [Some(a), Some(x), Some(b), None]
        );
    }

    #[test]
    fn the_pairing_report_holds_the_address() {
        let mut pairing = [0u8; 20];
        pairing[0] = 0x09;
        pairing[1..7].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(mac(&pairing), Some([1, 2, 3, 4, 5, 6]));
        // a pad that answered with nothing cannot be told apart
        assert_eq!(mac(&[0x09; 1]), None);
        assert_eq!(mac(&[0x09, 0, 0, 0, 0, 0, 0]), None);
    }

    #[test]
    fn a_usb_report_reads_as_a_pad() {
        let mut report = [0u8; 64];
        report[0] = 0x01;
        report[1..5].copy_from_slice(&[0, 255, 128, 128]); // left stick: left, down
        report[5] = 255; // L2
        report[8] = 0x20 | 2; // cross, D-pad right
        report[9] = 0x20 | 0x01; // options, L1
        let pad = parse(Sony::DualSense, &report, false).unwrap();
        assert_eq!(pad.buttons, A | RIGHT | MENU | LEFT_SHOULDER);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.left_trigger),
            (-1.0, -1.0, 1.0)
        );
        assert!(pad.right_x.abs() < 0.01 && pad.right_y.abs() < 0.01);
    }

    #[test]
    fn bluetooth_reports_read_one_byte_further_in() {
        let mut report = [0u8; 78];
        report[0] = 0x31;
        report[2..6].copy_from_slice(&[128, 0, 255, 128]); // left up, right right
        report[7] = 255; // R2
        report[9] = 0x80 | 8; // triangle, D-pad centred
        let pad = parse(Sony::DualSense, &report, true).unwrap();
        assert_eq!(pad.buttons, Y);
        assert_eq!(
            (pad.left_y, pad.right_x, pad.right_trigger),
            (1.0, 1.0, 1.0)
        );
        // the same bytes over USB are not a pad report
        assert_eq!(parse(Sony::DualSense, &report, false), None);
    }

    #[test]
    fn the_short_bluetooth_report_reads_too() {
        let mut report = [0u8; 78];
        report[0] = 0x01;
        report[1..5].copy_from_slice(&[128; 4]);
        report[5] = 0x40 | 4; // circle, D-pad down
        report[7] = 0x02; // touchpad click
        report[8] = 128; // L2 halfway
        let pad = parse(Sony::DualSense, &report, true).unwrap();
        assert_eq!(pad.buttons, B | DOWN | VIEW);
        assert!((pad.left_trigger - 0.5).abs() < 0.01);
    }

    // Ported from VIscosity's hid.rs tests (commit d8db7a0), adapted to
    // this reader: sticks centre at 127.5 here, so 128 reads as nearly 0.

    /// A DualSense USB report: sticks, triggers, counter, three button
    /// bytes, the rest zero.
    fn dualsense_usb(sticks: [u8; 4], triggers: [u8; 2], buttons: [u8; 3]) -> Vec<u8> {
        let mut r = vec![0u8; 64];
        r[0] = 0x01;
        r[1..5].copy_from_slice(&sticks);
        r[5..7].copy_from_slice(&triggers);
        r[8..11].copy_from_slice(&buttons);
        r
    }

    fn at_rest(v: f32) -> bool {
        v.abs() < 0.01
    }

    #[test]
    fn a_dualsense_on_usb_reads_as_a_console_pad() {
        // Cross, R1, Options, D-pad down-left; left stick fully up and
        // left, right stick at rest, L2 full.
        let r = dualsense_usb([0, 0, 128, 128], [255, 0], [0x20 | 5, 0x02 | 0x20, 0]);
        let pad = parse(Sony::DualSense, &r, false).unwrap();
        assert_eq!(pad.buttons, A | RIGHT_SHOULDER | MENU | DOWN | LEFT);
        assert_eq!((pad.left_x, pad.left_y), (-1.0, 1.0));
        assert!(at_rest(pad.right_x) && at_rest(pad.right_y));
        assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 0.0));
    }

    #[test]
    fn a_dualsense_on_bluetooth_reads_in_both_report_forms() {
        // The full report: the USB layout one byte later.
        let usb = dualsense_usb([255, 255, 0, 255], [0, 128], [0x80 | 8, 0x40, 0x02]);
        let mut full = vec![0x31, 0x00];
        full.extend(&usb[1..]);
        full.resize(78, 0);
        let pad = parse(Sony::DualSense, &full, true).unwrap();
        assert_eq!(pad, parse(Sony::DualSense, &usb, false).unwrap());
        assert_eq!(pad.buttons, Y | LEFT_STICK | VIEW);
        assert_eq!(
            (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
            (1.0, -1.0, -1.0, -1.0)
        );
        // The short report before the full ones are asked for: buttons
        // before triggers.
        let short = [0x01, 128, 128, 128, 128, 0x10, 0x01, 0, 0, 255];
        let pad = parse(Sony::DualSense, &short, true).unwrap();
        assert_eq!(pad.buttons, X | UP | LEFT_SHOULDER);
        assert_eq!(pad.right_trigger, 1.0);
    }

    #[test]
    fn a_dualshock_4_reads_on_usb_and_bluetooth() {
        let mut usb = vec![0u8; 64];
        usb[0] = 0x01;
        usb[1..5].copy_from_slice(&[128, 128, 255, 0]);
        usb[5] = 0x40 | 2; // circle, D-pad right
        usb[6] = 0x10 | 0x80; // share, R3
        usb[7] = 0x02; // touchpad click
        usb[8] = 0;
        usb[9] = 255;
        let pad = parse(Sony::DualShock4, &usb, false).unwrap();
        assert_eq!(pad.buttons, B | RIGHT | VIEW | RIGHT_STICK);
        assert_eq!(
            (pad.right_x, pad.right_y, pad.right_trigger),
            (1.0, 1.0, 1.0)
        );
        assert!(at_rest(pad.left_x) && at_rest(pad.left_y) && pad.left_trigger == 0.0);
        // The same 0x01 report on Bluetooth, before the full ones: the 10
        // bytes the pad sends then.
        assert_eq!(parse(Sony::DualShock4, &usb[..10], true), Some(pad));
        // The full Bluetooth report: two bytes further in.
        let mut bt = vec![0x11, 0xC0, 0x00];
        bt.extend(&usb[1..]);
        bt.resize(547, 0);
        assert_eq!(parse(Sony::DualShock4, &bt, true), Some(pad));
        // Reports that are not input state, or too short.
        assert_eq!(parse(Sony::DualShock4, &[0x05, 0, 0], false), None);
        assert_eq!(parse(Sony::DualShock4, &usb[..9], false), None);
        assert_eq!(parse(Sony::DualSense, &[], false), None);
        // A DualShock 4 report is not a DualSense's, nor the other way.
        assert_eq!(parse(Sony::DualSense, &bt, true), None);
        assert_eq!(parse(Sony::DualShock4, &[0x31; 78], true), None);
    }

    #[test]
    fn dualsense_triggers_reach_full_press_at_ninety_five_percent() {
        let mut state = PadState {
            left_trigger: 243.0 / 255.0,
            right_trigger: 127.5 / 255.0,
            ..PadState::default()
        };
        full_press_short_of_end(&mut state);
        assert_eq!(state.left_trigger, 1.0);
        assert!((state.right_trigger - (0.5 / FULL_PRESS)).abs() < 1e-5);
        let mut zero = PadState::default();
        full_press_short_of_end(&mut zero);
        assert_eq!((zero.left_trigger, zero.right_trigger), (0.0, 0.0));
    }

    #[test]
    fn the_adapter_without_a_pad_reads_as_no_pad() {
        let mut report = [0u8; 64];
        report[0] = 0x01;
        assert!(!dongle_empty(&report));
        report[31] = 0x04;
        assert!(dongle_empty(&report));
        // only the 64-byte USB report says so
        assert!(!dongle_empty(&report[..32]));
    }

    #[test]
    fn a_bluetooth_serial_number_holds_the_address_last_byte_first() {
        let pairing = Some([0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB]);
        assert_eq!(serial_mac("abcdef123456"), pairing);
        assert_eq!(serial_mac("AB:CD:EF:12:34:56"), pairing);
        assert_eq!(serial_mac("ab-cd-ef-12-34-56"), pairing);
        assert_eq!(serial_mac("000000000000"), None);
        assert_eq!(serial_mac("abcdef12345"), None);
        assert_eq!(serial_mac("abcdef1234567"), None);
        assert_eq!(serial_mac("Wireless Controller"), None);
        assert_eq!(serial_mac(""), None);
    }

    #[test]
    fn the_crc_is_ieee_crc_32() {
        assert_eq!(crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
    }

    #[test]
    fn rumble_reports_put_the_motors_where_sony_reads_them() {
        let r = rumble_report(Sony::DualSense, false, 48, 0xFF00, 0x8000, Triggers::default());
        assert_eq!(r.len(), 48);
        assert_eq!(&r[..5], &[0x02, 0x02, 0x00, 0x80, 0xFF]);
        assert_eq!(r[39] & 0x04, 0x04);
        let r = rumble_report(Sony::DualShock4, false, 32, 0x1000, 0x2000, Triggers::default());
        assert_eq!(r.len(), 32);
        assert_eq!(&r[..6], &[0x05, 0x01, 0x00, 0x00, 0x20, 0x10]);
        // Over Bluetooth the CRC ends the 78-byte report however long the
        // write is.
        for pad in [Sony::DualSense, Sony::DualShock4] {
            for length in [78, 547] {
                let r = rumble_report(pad, true, length, 0xFFFF, 0, Triggers::default());
                assert_eq!(r.len(), length);
                let crc = crc32(&[&[0xA2], &r[..74]]);
                assert_eq!(&r[74..78], &crc.to_le_bytes());
                assert!(r[78..].iter().all(|&b| b == 0));
            }
        }
        let r = rumble_report(Sony::DualSense, true, 547, 0xFFFF, 0, Triggers::default());
        assert_eq!(&r[..7], &[0x31, 0x00, 0x10, 0x02, 0x00, 0x00, 0xFF]);
        assert_eq!(r[41] & 0x04, 0x04);
        let r = rumble_report(Sony::DualShock4, true, 547, 0xFFFF, 0, Triggers::default());
        assert_eq!(&r[..8], &[0x11, 0xC0, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn dualsense_audio_haptics_unmutes_usb_and_bt_stops_on_zero() {
        // Streaming USB audio haptics: leave HID vibration mode bits clear so
        // trigger/lightbar reports never mute USB audio channels 3 & 4.
        let r = rumble_report_with_lightbar(
            Sony::DualSense,
            false,
            32,
            0x8000,
            0x4000,
            Triggers::default(),
            Some([0x10, 0x20, 0x30]),
            true,
        );
        assert_eq!(r.len(), 48);
        assert_eq!(r[1] & 0x03, 0);
        assert_eq!(r[39] & 0x04, 0);
        assert_eq!(r[39] & 0x02, 0x02); // lightbar setup still set
        assert_eq!(&r[3..5], &[0, 0]);

        // Not streaming: (0, 0) MUST still set HAPTICS_SELECT + COMPATIBLE_VIBRATION2
        // so Bluetooth stops running HID rumble cleanly.
        let stop = rumble_report_with_lightbar(
            Sony::DualSense,
            false,
            32,
            0,
            0,
            Triggers::default(),
            None,
            false,
        );
        assert_eq!(stop.len(), 48);
        assert_eq!(stop[1] & 0x03, 0x02);
        assert_eq!(stop[39] & 0x04, 0x04);
    }

    #[test]
    fn dualsense_reports_carry_trigger_effects() {
        let triggers = Triggers {
            right: [0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            left: [0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        };
        let r = rumble_report(Sony::DualSense, false, 48, 0, 0, triggers);
        assert_eq!(r[1], 0x02 | 0x04 | 0x08);
        assert_eq!(r[39] & 0x04, 0x04);
        assert_eq!(&r[11..22], &triggers.right);
        assert_eq!(&r[22..33], &triggers.left);

        // Bluetooth moves the shared part three bytes in, so the effects do
        // too.
        let r = rumble_report(Sony::DualSense, true, 547, 0, 0, triggers);
        assert_eq!(r[3], 0x02 | 0x04 | 0x08);
        assert_eq!(r[41] & 0x04, 0x04);
        assert_eq!(&r[13..24], &triggers.right);
        assert_eq!(&r[24..35], &triggers.left);

        // The DualShock 4 has no adaptive triggers; only the motors.
        let r = rumble_report(Sony::DualShock4, false, 32, 0, 0, triggers);
        assert_eq!(r[1], 0x01);
        assert!(r[2..].iter().all(|&b| b == 0));
    }

    #[test]
    fn trigger_levels_use_the_vibration_form_and_release_cleanly() {
        let eff = vibration(1.0);
        assert_eq!(eff[0], 0x26);
        assert_eq!(&eff[1..3], &[0xFF, 0x03]);
        assert_eq!(&eff[3..7], &[0xFF, 0xFF, 0xFF, 0x3F]);
        assert_eq!(eff[9], 80);
        assert_eq!(vibration(0.0), [0u8; 11]);

        let active = Triggers {
            left: eff,
            right: [0u8; 11],
        };
        let released = resolve_trigger_transition(active, Triggers::default());
        assert_eq!(released.left, effect_off());
        assert_eq!(released.right, [0u8; 11]);
    }

    #[test]
    fn title_presets_encode_multi_position_and_lightbar() {
        let pistol = title_presets::resistance([1, 1, 1, 1, 1, 1, 1, 1, 2, 1]);
        assert_eq!(pistol[0], 0x21);
        assert_eq!(&pistol[1..3], &[0xFF, 0x03]);
        // Zone 8 has strength 2 (encoded 1), others have strength 1 (encoded 0).
        let packed = u32::from_le_bytes(pistol[3..7].try_into().unwrap());
        assert_eq!((packed >> (3 * 8)) & 0x7, 1);
        assert_eq!((packed >> (3 * 7)) & 0x7, 0);

        let brake = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
        assert_eq!(brake[0], 0x21);
        // Zones 0..=2 disabled (0), zones 3..=9 enabled -> 0b11_1111_1000 = 0x03F8.
        assert_eq!(&brake[1..3], &[0xF8, 0x03]);

        let usb = rumble_report_with_lightbar(
            Sony::DualSense,
            false,
            48,
            0,
            0,
            Triggers::default(),
            Some(title_presets::LIGHTBAR_MAGENTA),
            false,
        );
        assert_eq!(usb[2] & 0x04, 0x04);
        assert_eq!(&usb[45..48], &[0xF3, 0x30, 0xD9]);

        let bt = rumble_report_with_lightbar(
            Sony::DualSense,
            true,
            547,
            0,
            0,
            Triggers::default(),
            Some(title_presets::LIGHTBAR_RED),
            false,
        );
        assert_eq!(bt[4] & 0x04, 0x04);
        assert_eq!(&bt[47..50], &[0xFF, 0x00, 0x00]);
    }

    #[test]
    fn lightbar_off_sends_a_dark_lightbar() {
        // `LARP_DS_LIGHTBAR=off` is documented; it must turn the light bar
        // off, not fall back to leaving it as the pad shows it.
        assert_eq!(parse_lightbar_color("off"), Some([0, 0, 0]));
        assert_eq!(parse_lightbar_color(" OFF "), Some([0, 0, 0]));
        assert_eq!(parse_lightbar_color("FF0080"), Some([0xFF, 0x00, 0x80]));
        assert_eq!(parse_lightbar_color("#00ff00"), Some([0x00, 0xFF, 0x00]));
        assert_eq!(parse_lightbar_color("nope"), None);

        let usb = rumble_report_with_lightbar(
            Sony::DualSense,
            false,
            48,
            0,
            0,
            Triggers::default(),
            parse_lightbar_color("off"),
            false,
        );
        assert_eq!(usb[2] & 0x04, 0x04);
        assert_eq!(&usb[45..48], &[0, 0, 0]);
    }

    #[test]
    fn dualsense_usb_report_short_lengths_do_not_panic_and_encode_triggers() {
        let triggers = Triggers {
            left: [0x01; 11],
            right: [0x02; 11],
        };
        for len in [0usize, 16, 32] {
            let report = rumble_report_with_lightbar(
                Sony::DualSense,
                false,
                len,
                0x1234,
                0x5678,
                triggers,
                Some([10, 20, 30]),
                false,
            );
            assert!(report.len() >= 48);
            assert_ne!(report[1] & 0x04, 0);
            assert_ne!(report[1] & 0x08, 0);
        }
        let report = rumble_report(Sony::DualSense, false, 32, 0x1234, 0x5678, triggers);
        assert!(report.len() >= 48);
        assert_eq!(&report[11..22], &triggers.right);
        assert_eq!(&report[22..33], &triggers.left);
    }

    #[test]
    fn sony_pads_are_known_by_vendor_and_product() {
        assert_eq!(Sony::of(0x054C, 0x0CE6), Some(Sony::DualSense));
        assert_eq!(Sony::of(0x054C, 0x0DF2), Some(Sony::DualSense));
        assert_eq!(Sony::of(0x054C, 0x05C4), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x09CC), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x0BA0), Some(Sony::DualShock4));
        assert_eq!(Sony::of(0x054C, 0x0268), None); // DualShock 3
        assert_eq!(Sony::of(0x045E, 0x0B12), None);
    }

    /// With a pad connected: sends the fixed test effect (feedback on the
    /// right trigger, a weapon stop on the left) for a few seconds. A pad that
    /// takes it is easy to tell from one that does not.
    #[cfg(windows)]
    #[test]
    #[ignore = "needs a pad: cargo test -p larp-hle connected_playstation_triggers -- --ignored --nocapture"]
    fn connected_playstation_triggers() {
        use std::time::{Duration, Instant};
        // `test_mode` is read once, and nothing else has asked yet.
        // SAFETY: this test runs by itself; no other thread reads the environment.
        unsafe { std::env::set_var("LARP_DS_TRIGGERS", "2") };
        let found = Instant::now();
        while host::pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(100));
        }
        eprintln!("sending the fixed trigger effect for 8 seconds");
        std::thread::sleep(Duration::from_secs(8));
    }

    /// With a pad connected: rumbles each PlayStation pad for a second, then
    /// prints every change of state for `LARP_PAD_SECONDS` (default 20).
    #[cfg(windows)]
    #[test]
    #[ignore = "needs a pad: cargo test -p larp-hle connected_playstation_pads -- --ignored --nocapture"]
    fn connected_playstation_pads() {
        use std::time::{Duration, Instant};
        let found = Instant::now();
        while host::pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(100));
        }
        let ids: Vec<u64> = host::pads().iter().map(|&(id, _)| id).collect();
        eprintln!("PlayStation pads: {ids:?}");
        for &id in &ids {
            rumble(id, 0xFFFF, 0x8000);
        }
        std::thread::sleep(Duration::from_secs(1));
        for &id in &ids {
            rumble(id, 0, 0);
        }
        let seconds = std::env::var("LARP_PAD_SECONDS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let end = Instant::now() + Duration::from_secs(seconds);
        let mut last = Vec::new();
        while Instant::now() < end {
            let now = host::pads();
            if now != last {
                for (id, pad) in &now {
                    eprintln!(
                        "pad {id}: buttons {:#06x} lt {:.2} rt {:.2} left ({:.2}, {:.2}) right ({:.2}, {:.2})",
                        pad.buttons,
                        pad.left_trigger,
                        pad.right_trigger,
                        pad.left_x,
                        pad.left_y,
                        pad.right_x,
                        pad.right_y
                    );
                }
                last = now;
            }
            std::thread::sleep(Duration::from_millis(8));
        }
    }

    #[test]
    fn trigger_buzz_off_keeps_resistance_only() {
        assert!(parse_buzz(None) && parse_buzz(Some("1")) && parse_buzz(Some("on")));
        assert!(!parse_buzz(Some(" 0 ")) && !parse_buzz(Some("OFF")) && !parse_buzz(Some("false")) && !parse_buzz(Some("no")));
        let feedback = vibration_for_mode(1.0, true);
        let buzz = vibration_for_mode(1.0, false);
        let weapon = encode_multi_position(0x25, [0, 0, 5, 5, 5, 0, 0, 0, 0, 0], 0);
        assert_eq!((feedback[0], buzz[0], weapon[0]), (0x21, 0x26, 0x25));
        let kept = without_buzz(Triggers { left: feedback, right: buzz });
        assert_eq!(kept.left, feedback);
        assert_eq!(kept.right, [0u8; 11]);
        let kept_weapon = without_buzz(Triggers { left: buzz, right: weapon });
        assert_eq!(kept_weapon.left, [0u8; 11]);
        assert_eq!(kept_weapon.right, weapon);
    }

    #[test]
    fn a_centred_stick_reads_exactly_zero_and_the_ends_reach_one() {
        assert_eq!(stick_axis(128), 0.0);
        assert_eq!((stick_axis(0), stick_axis(255)), (-1.0, 1.0));
        assert_eq!((stick_axis(64), stick_axis(192)), (-0.5, 64.0 / 127.0));
        assert_eq!(
            (stick_axis(127), stick_axis(129)),
            (-1.0 / 128.0, 1.0 / 127.0)
        );
        for v in 0..=255u8 {
            let a = stick_axis(v);
            assert!((-1.0..=1.0).contains(&a), "{v}");
            let expected = (f32::from(v) - 128.0) / if v < 128 { 128.0 } else { 127.0 };
            assert_eq!(a, expected, "{v}");
            assert_eq!(a < 0.0, v < 128, "{v}");
            assert_eq!(a > 0.0, v > 128, "{v}");
            if v < 255 {
                assert!(a < stick_axis(v + 1), "{v}");
            }
        }
    }

    #[test]
    fn every_stick_byte_reads_the_same_on_both_sticks_and_transports() {
        for v in 0..=255u8 {
            let a = stick_axis(v);
            let mut usb = vec![0u8; 64];
            usb[0] = 0x01;
            usb[1..5].copy_from_slice(&[v, v, v, v]);
            let mut bt_full = vec![0u8; 78];
            bt_full[0] = 0x31;
            bt_full[2..6].copy_from_slice(&[v, v, v, v]);
            let mut bt_short = vec![0u8; 10];
            bt_short[0] = 0x01;
            bt_short[1..5].copy_from_slice(&[v, v, v, v]);
            let mut ds4_bt = vec![0u8; 547];
            ds4_bt[0] = 0x11;
            ds4_bt[3..7].copy_from_slice(&[v, v, v, v]);
            let pads = [
                parse(Sony::DualSense, &usb, false),
                parse(Sony::DualSense, &bt_full, true),
                parse(Sony::DualSense, &bt_short, true),
                parse(Sony::DualShock4, &usb, false),
                parse(Sony::DualShock4, &bt_short, true),
                parse(Sony::DualShock4, &ds4_bt, true),
            ];
            for pad in pads {
                let pad = pad.expect("valid report");
                assert_eq!(
                    (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
                    (a, -a, a, -a),
                    "byte={v}"
                );
            }
        }
    }

    #[test]
    fn lightbar_color_parser_rejects_malformed_utf8_and_signed_hex() {
        for raw in [
            "a\u{20ac}bc", "#ab\u{20ac}d", "\u{e9}\u{e9}\u{e9}", "#+f+f+f", "ff00+1",
            "#ff00zz", "", "#", "abcde", "abcdef0", "##123456",
        ] {
            assert_eq!(parse_lightbar_color(raw), None, "{raw:?}");
        }
        assert_eq!(parse_lightbar_color(" 0afF01 "), Some([0x0A, 0xFF, 0x01]));
    }

    #[test]
    fn failed_trigger_release_retries_once_and_preserves_other_side() {
        let mut retry = super::ReleaseRetry::default();
        let active = Triggers { left: [0x21; 11], right: [0x26; 11] };
        let wanted = Triggers { left: [0; 11], ..active };
        let fresh = resolve_trigger_transition(active, wanted);
        assert_eq!(retry.prepare(fresh).left, effect_off());
        assert!(!retry.pending());
        retry.failed(active, fresh);
        assert!(retry.needs_write(false));
        let unchanged = resolve_trigger_transition(wanted, wanted);
        let resent = retry.prepare(unchanged);
        assert_eq!(resent.left, effect_off());
        assert_eq!(resent.right, active.right);
        retry.failed(wanted, unchanged);
        assert!(!retry.needs_write(false));
        // Explicit new effect beats a pending release retry.
        retry.failed(active, resolve_trigger_transition(active, Triggers::default()));
        assert_eq!(retry.prepare(active), active);
        assert!(!retry.pending());
    }

    #[test]
    fn usb_preempts_bluetooth_twin_on_same_mac() {
        let mac = [0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
        let other = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66];
        // No open pad with this MAC -> open.
        assert_eq!(decide_twin_action(&[], Some(mac), true), TwinAction::Open);
        assert_eq!(decide_twin_action(&[], Some(mac), false), TwinAction::Open);
        // BT is open (id 7); USB arrives for same MAC -> preempt BT id 7!
        assert_eq!(
            decide_twin_action(&[(7, Some(mac), true)], Some(mac), false),
            TwinAction::PreemptId(7)
        );
        // BT is open (id 7); another BT arrives for same MAC -> skip twin.
        assert_eq!(
            decide_twin_action(&[(7, Some(mac), true)], Some(mac), true),
            TwinAction::SkipTwin
        );
        // USB is open (id 9); BT arrives for same MAC -> skip twin (USB stays).
        assert_eq!(
            decide_twin_action(&[(9, Some(mac), false)], Some(mac), true),
            TwinAction::SkipTwin
        );
        // Different MAC -> open independently.
        assert_eq!(
            decide_twin_action(&[(9, Some(other), true)], Some(mac), false),
            TwinAction::Open
        );
        // None MAC -> open independently.
        assert_eq!(
            decide_twin_action(&[(9, Some(mac), true)], None, false),
            TwinAction::Open
        );
        // Initial scan orders USB paths before Bluetooth paths.
        let bt: Vec<u16> =
            r"\\?\HID#{00001124-0000-1000-8000-00805f9b34fb}_VID&0002054C_PID&0CE6#8"
                .encode_utf16()
                .collect();
        let usb: Vec<u16> =
            r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}"
                .encode_utf16()
                .collect();
        let paths = vec![bt.clone(), usb.clone()];
        let ordered = order_usb_before_bluetooth(&paths);
        assert_eq!(ordered, vec![&usb, &bt]);
    }

    #[test]
    fn dualsense_edge_back_paddles_and_fn_buttons_decode_usb_and_bt() {
        let edge_usb =
            r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        let edge_bt =
            r"\\?\HID#{00001124-0000-1000-8000-00805f9b34fb}_VID&0002054C_PID&0DF2#8";
        let ds_usb =
            r"\\?\HID#VID_054C&PID_0CE6#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
        assert!(is_dualsense_edge_path(edge_usb));
        assert!(is_dualsense_edge_path(edge_bt));
        assert!(!is_dualsense_edge_path(ds_usb));

        // USB full report 0x01: buttons[2] is byte 10.
        let mut usb = [0u8; 64];
        usb[0] = 0x01;
        usb[1..5].fill(128);
        usb[8] = 0x08; // neutral hat
        usb[10] = 0x10 | 0x40; // FnL + Left Paddle (L4)
        let st = parse_with_edge(Sony::DualSense, &usb, false, true).expect("usb edge");
        assert_eq!(st.buttons & EDGE_BUTTONS_MASK, EDGE_FN_L | EDGE_LEFT_PADDLE);
        // Non-Edge DualSense ignores bits 4..=7.
        let non_edge = parse_with_edge(Sony::DualSense, &usb, false, false).expect("usb regular");
        assert_eq!(non_edge.buttons & EDGE_BUTTONS_MASK, 0);

        // BT full report 0x31: buttons[2] is byte 11.
        let mut bt = [0u8; 78];
        bt[0] = 0x31;
        bt[2..6].fill(128);
        bt[9] = 0x08; // neutral hat
        bt[11] = 0x20 | 0x80; // FnR + Right Paddle (R4)
        let st_bt = parse_with_edge(Sony::DualSense, &bt, true, true).expect("bt edge");
        assert_eq!(st_bt.buttons & EDGE_BUTTONS_MASK, EDGE_FN_R | EDGE_RIGHT_PADDLE);

        // Short BT report 0x01 must NOT decode Edge paddles.
        let mut bt_short = [0u8; 16];
        bt_short[0] = 0x01;
        bt_short[1..5].fill(128);
        bt_short[5] = 0x08;
        bt_short[7] = 0xF0;
        let st_short = parse_with_edge(Sony::DualSense, &bt_short, true, true).expect("bt short");
        assert_eq!(st_short.buttons & EDGE_BUTTONS_MASK, 0);
    }

    #[test]
    fn quiet_timeout_keeps_connected_non_dongle_pad_neutral() {
        let held = PadState {
            buttons: A,
            left_trigger: 0.75,
            left_x: 0.5,
            ..PadState::default()
        };
        assert_eq!(quiet_timeout_state(true, Some(held)), None);
        assert_eq!(quiet_timeout_state(true, None), None);
        assert_eq!(quiet_timeout_state(false, None), None);
        assert_eq!(quiet_timeout_state(false, Some(held)), Some(PadState::default()));
    }
}
