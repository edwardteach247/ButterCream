//! Opt-in native pause-menu tab click (`LARP_MENU_TABS=1`) and see-through
//! backdrop/blur toggle (`LARP_MENU_SEE_THROUGH=1`), adapted from
//! `121-cointosser` (`Hustler v2.1`, `crates/hustler-input/src/{menutabs.rs,seethrough.rs}`,
//! GPL-3.0-or-later).
//!
//! Both features are OFF by default: when neither env var is set to `1`,
//! [`install`] returns immediately with zero hooks installed.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use larp_loader::callhook::{self, Regs};

/// GameInput button bits matching `larp-hle::modules::gameinput`.
pub const LEFT_SHOULDER: u32 = 0x400;
pub const RIGHT_SHOULDER: u32 = 0x800;
pub const RIGHT_STICK: u32 = 0x2000;
/// Virtual key `'C'` fallback for toggling the see-through backdrop.
pub const KEY_SEE_THROUGH_C: u8 = b'C';

/// Pause-menu tab bar offsets and entry signatures (`121-cointosser` `menutabs.rs`).
pub const TAB_VTABLE: u64 = 0x631_4590;
pub const BAR_VTABLE: u64 = 0x631_49a0;
pub const BAR_INPUT_VTABLE: u64 = 0x631_4d58;
pub const GO_TO: usize = 0x2a2_eb70;
const GO_TO_ENTRY: [u8; 20] = [
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x89, 0xce, 0x48, 0x8b, 0x89,
    0x30, 0x03, 0x00, 0x00, 0x44,
];
const END_FADE: usize = 0x230_7480;
const END_FADE_ENTRY: [u8; 15] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x4c, 0x89, 0xc6, 0x48, 0x89, 0xd3, 0x89, 0xcf,
];
const SHOW: usize = 0x2a2_e920;
const SHOW_ENTRY: [u8; 19] = [
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xce, 0x48, 0x8b,
    0x89, 0x30, 0x03, 0x00,
];
const FADE_ENDED: usize = 0x2a2_e9e0;
const FADE_ENDED_ENTRY: [u8; 13] = [
    0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x80, 0xb9, 0xa9, 0x00, 0x00, 0x00, 0x01,
];
const FADES_OUT: u8 = 2;
const HALF_STEP: Duration = Duration::from_millis(50);

/// Backdrop widget opacity & ANIMPOSTFX offsets (`121-cointosser` `seethrough.rs`).
pub const SET_OPACITY: usize = 0x194_f690;
const SET_OPACITY_ENTRY: [u8; 12] = [
    0x56, 0x48, 0x83, 0xec, 0x20, 0x38, 0x91, 0x57, 0x01, 0x00, 0x00, 0x75,
];
pub const AREA_VTABLE: u64 = 0x61a_0f90;
pub const PICTURE_VTABLE: u64 = 0x619_dba0;
pub const EFFECT_START: usize = 0xb2_cb00;
const EFFECT_START_ENTRY: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec,
    0x78,
];
const EFFECT_STOP: usize = 0xb2_c820;
const EFFECT_STOP_ENTRY: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec,
    0x38,
];
const EFFECT_PLAYS: usize = 0x31_3300;
const EFFECT_PLAYS_ENTRY: [u8; 8] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x66, 0x83, 0x3d];

static TAB_CLICKS: AtomicU64 = AtomicU64::new(0);
static SEETHROUGH_TOGGLES: AtomicU64 = AtomicU64::new(0);
static CAN_HIDE: AtomicBool = AtomicBool::new(false);
static SEETHROUGH_ON: AtomicBool = AtomicBool::new(false);
static EFFECT_HOOKED: AtomicBool = AtomicBool::new(false);
static OURS: AtomicBool = AtomicBool::new(false);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Stage-0 counter snapshot for opt-in native pause-menu helpers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PauseUiSnapshot {
    pub menu_tabs_enabled: bool,
    pub seethrough_enabled: bool,
    pub effect_hook_installed: bool,
    pub tab_clicks: u64,
    pub seethrough_toggles: u64,
}

pub fn snapshot() -> PauseUiSnapshot {
    PauseUiSnapshot {
        menu_tabs_enabled: tabs_enabled(),
        seethrough_enabled: seethrough_enabled(),
        effect_hook_installed: EFFECT_HOOKED.load(Ordering::Relaxed),
        tab_clicks: TAB_CLICKS.load(Ordering::Relaxed),
        seethrough_toggles: SEETHROUGH_TOGGLES.load(Ordering::Relaxed),
    }
}

/// Whether opt-in pause-menu tab clicking (`LARP_MENU_TABS=1`) is enabled.
pub fn tabs_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MENU_TABS").is_some_and(|v| v == "1"))
}

/// Whether opt-in see-through backdrop/blur toggling (`LARP_MENU_SEE_THROUGH=1`) is enabled.
pub fn seethrough_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MENU_SEE_THROUGH").is_some_and(|v| v == "1"))
}

/// Safe process-memory readers backed by `native_input::copy` (`ReadProcessMemory`).
fn u8_at(at: u64) -> u8 {
    crate::native_input::copy(at, 1).map_or(0, |b| b[0])
}

fn u32_at(at: u64) -> u32 {
    crate::native_input::copy(at, 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn u64_at(at: u64) -> u64 {
    crate::native_input::copy(at, 8)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u64::from_le_bytes)
}

fn same(base: usize, rva: usize, expected: &[u8]) -> bool {
    crate::native_input::copy((base + rva) as u64, expected.len())
        .is_some_and(|got| got.as_slice() == expected)
}

/// Result of a mouse click query over a native pause-menu tab bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClickOn {
    Row,
    Tab,
    TabsAway(i32),
    Nothing,
}

static CLICK: AtomicI32 = AtomicI32::new(CLICK_NONE);
const CLICK_NONE: i32 = i32::MIN;
const CLICK_ASKED: i32 = i32::MIN + 1;
const CLICK_ROW: i32 = i32::MIN + 2;
const CLICK_TAB: i32 = i32::MIN + 3;
const CLICK_NOTHING: i32 = i32::MIN + 4;

/// Queues a pause-menu tab hit-test when `LARP_MENU_TABS=1`.
pub fn ask_tab_click() -> bool {
    let answered = tabs_enabled();
    CLICK.store(if answered { CLICK_ASKED } else { CLICK_NONE }, Ordering::Release);
    answered
}

/// Records the outcome of a pause-menu tab hit-test.
pub fn say_tab_click(on: ClickOn) {
    let code = match on {
        ClickOn::Row => CLICK_ROW,
        ClickOn::Tab => {
            TAB_CLICKS.fetch_add(1, Ordering::Relaxed);
            CLICK_TAB
        }
        ClickOn::TabsAway(delta) => {
            TAB_CLICKS.fetch_add(1, Ordering::Relaxed);
            delta
        }
        ClickOn::Nothing => CLICK_NOTHING,
    };
    CLICK.store(code, Ordering::Release);
}

/// Consumes a completed tab hit-test result once.
pub fn take_tab_click() -> Option<ClickOn> {
    let on = match CLICK.load(Ordering::Acquire) {
        CLICK_NONE | CLICK_ASKED => return None,
        CLICK_ROW => ClickOn::Row,
        CLICK_TAB => ClickOn::Tab,
        CLICK_NOTHING => ClickOn::Nothing,
        away => ClickOn::TabsAway(away),
    };
    CLICK.store(CLICK_NONE, Ordering::Release);
    Some(on)
}

/// Fallback bumper-press sequence when direct `GO_TO` cannot be invoked safely.
#[derive(Clone, Copy, Debug)]
pub struct Presses {
    steps: i32,
    since: Instant,
}

impl Presses {
    pub fn new(steps: i32, since: Instant) -> Self {
        Self { steps, since }
    }

    /// Returns bumper button bits down at `at`, or `None` once finished.
    pub fn buttons(self, at: Instant) -> Option<u32> {
        let half = at.saturating_duration_since(self.since).as_millis() / HALF_STEP.as_millis();
        if half >= u128::from(self.steps.unsigned_abs()) * 2 {
            return None;
        }
        Some(match (half % 2, self.steps < 0) {
            (0, true) => LEFT_SHOULDER,
            (0, false) => RIGHT_SHOULDER,
            _ => 0,
        })
    }
}

/// Reads child widget pointers of a tab row (`u64` array ptr at `+0x08`, count at `+0x10`).
fn tab_row_children(row: u64) -> Vec<u64> {
    let count = u32_at(row + 0x10) as usize;
    let ptr = u64_at(row + 0x08);
    if ptr == 0 || count == 0 || count > 64 {
        return Vec::new();
    }
    let Some(bytes) = crate::native_input::copy(ptr, count * 8) else {
        return Vec::new();
    };
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap_or([0; 8])))
        .collect()
}

/// Directly jumps the pause-menu tab bar from selected tab `from` to `to`
/// via `GO_TO` (`0x2a2_eb70`). Returns `false` safely when unmapped or mismatched.
pub fn go_to_tab(base: u64, from: u64, to: u64) -> bool {
    let base_usize = base as usize;
    let bar = u64_at(to + 0x1c8);
    let row = u64_at(to + 0x70);
    if bar == 0 || row == 0 {
        return false;
    }
    let known = u64_at(from + 0x1c8) == bar
        && u64_at(from + 0x70) == row
        && u64_at(bar) == base + BAR_VTABLE
        && u64_at(bar + 0x1c8) == base + BAR_INPUT_VTABLE
        && same(base_usize, GO_TO, &GO_TO_ENTRY)
        && same(base_usize, END_FADE, &END_FADE_ENTRY)
        && same(base_usize, SHOW, &SHOW_ENTRY)
        && same(base_usize, FADE_ENDED, &FADE_ENDED_ENTRY);
    if !known {
        return false;
    }
    let all = tab_row_children(row);
    let place = |tab: u64| all.iter().position(|&t| t == tab).map(|i| i as u32);
    let (Some(now), Some(wanted)) = (place(from), place(to)) else {
        return false;
    };
    let selectable = u8_at(to + 0x153) == 1 && u8_at(to + 0x155) == 1;
    if !selectable || u32_at(bar + 0x33c) != now {
        return false;
    }
    // SAFETY: live tab bar vtables and all four function entry prologues verified above.
    unsafe {
        if u8_at(bar + 0x34d) == FADES_OUT {
            let end: unsafe extern "C" fn(u32, u64, u64) =
                std::mem::transmute(base_usize + END_FADE);
            let show: unsafe extern "C" fn(u64, u32, u8, u8) =
                std::mem::transmute(base_usize + SHOW);
            let ended: unsafe extern "C" fn(u64) = std::mem::transmute(base_usize + FADE_ENDED);
            end(u32_at(bar + 0x2b0), u64_at(bar + 0x2b8), bar + 0x288);
            show(bar, u32_at(bar + 0x340), u8_at(bar + 0x348), 1);
            ended(bar + 0x1d8);
        }
        let go: unsafe extern "C" fn(u64, u32, u8) = std::mem::transmute(base_usize + GO_TO);
        go(bar, wanted, u8::from(wanted > now));
    }
    TAB_CLICKS.fetch_add(1, Ordering::Relaxed);
    true
}

/// An `ANIMPOSTFX` screen effect started by the title.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EffectRecord {
    at: Instant,
    hash: u32,
    owner: u32,
    flag: u32,
}

#[derive(Default)]
struct EffectRing {
    entries: Vec<EffectRecord>,
}

impl EffectRing {
    const CAP: usize = 64;

    fn note(&mut self, effect: EffectRecord) {
        self.entries
            .retain(|e| e.hash != effect.hash || e.owner != effect.owner);
        self.entries.push(effect);
        if self.entries.len() > Self::CAP {
            self.entries.remove(0);
        }
    }
}

static STARTED: Mutex<EffectRing> = Mutex::new(EffectRing { entries: Vec::new() });
static STOPPED: Mutex<Vec<EffectRecord>> = Mutex::new(Vec::new());
static HIDDEN_WIDGETS: Mutex<Vec<(u64, u64, u8)>> = Mutex::new(Vec::new());

/// Returns `true` for full-screen color backdrops or large menu artwork.
pub fn is_backdrop(class_rva: u64, screen_share: f32) -> bool {
    (class_rva == AREA_VTABLE && screen_share > 0.95)
        || (class_rva == PICTURE_VTABLE && screen_share > 0.2)
}

/// Edge-triggered check for right-stick press or `'C'` key toggling see-through mode.
#[derive(Default)]
pub struct ToggleEdge {
    was_down: bool,
}

impl ToggleEdge {
    pub fn step(&mut self, menu_open: bool, right_stick_down: bool, c_key_down: bool) -> bool {
        let down = menu_open && (right_stick_down || c_key_down);
        let fired = down && !self.was_down;
        self.was_down = down;
        fired
    }
}

unsafe extern "C" fn effect_started(regs: *mut Regs) {
    // SAFETY: hook register frame at `EFFECT_START` entry.
    let r = unsafe { &*regs };
    if !OURS.load(Ordering::Relaxed) {
        lock(&STARTED).note(EffectRecord {
            at: Instant::now(),
            hash: r.rcx as u32,
            owner: r.rdx as u32,
            flag: r.r8 as u32,
        });
    }
}

/// Installs opt-in pause-menu helpers when `LARP_MENU_TABS=1` or `LARP_MENU_SEE_THROUGH=1`.
///
/// # Safety
/// `base` must be the mapped title image base before title threads execute.
pub unsafe fn install(base: usize) {
    if tabs_enabled() {
        let ok = same(base, GO_TO, &GO_TO_ENTRY);
        tracing::info!(ok, "pause_ui: opt-in pause-menu tab click initialized (LARP_MENU_TABS=1)");
    }
    if !seethrough_enabled() {
        return;
    }
    if !same(base, SET_OPACITY, &SET_OPACITY_ENTRY) {
        tracing::warn!("pause_ui: SET_OPACITY prologue mismatch; see-through disabled");
        return;
    }
    CAN_HIDE.store(true, Ordering::Relaxed);
    if !same(base, EFFECT_STOP, &EFFECT_STOP_ENTRY)
        || !same(base, EFFECT_PLAYS, &EFFECT_PLAYS_ENTRY)
    {
        tracing::warn!("pause_ui: ANIMPOSTFX prologue mismatch; backdrop hide active without blur stop");
        return;
    }
    // SAFETY: caller contract; entry prologue verified above.
    match unsafe { callhook::hook_entry(base + EFFECT_START, &EFFECT_START_ENTRY, effect_started) }
    {
        Ok(()) => {
            EFFECT_HOOKED.store(true, Ordering::Release);
            tracing::info!("pause_ui: opt-in see-through backdrop/blur hook installed (LARP_MENU_SEE_THROUGH=1)");
        }
        Err(e) => tracing::warn!(error = %e, "pause_ui: ANIMPOSTFX hook failed"),
    }
}

fn set_opacity(base: u64, widget: u64, opacity: u8) {
    // SAFETY: `SET_OPACITY` signature verified at install; caller guarantees live UI widget.
    unsafe {
        std::mem::transmute::<usize, extern "win64" fn(u64, u8)>(base as usize + SET_OPACITY)(
            widget, opacity,
        );
    }
}

fn toggle_effects(base: u64, stop: bool, since: Option<Instant>) {
    if !EFFECT_HOOKED.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `EFFECT_START`/`STOP`/`PLAYS` signatures verified at install.
    let (start_fn, stop_fn, plays_fn) = unsafe {
        (
            std::mem::transmute::<usize, extern "win64" fn(u32, u32, u32, f32, u8)>(
                base as usize + EFFECT_START,
            ),
            std::mem::transmute::<usize, extern "win64" fn(u32, u32)>(base as usize + EFFECT_STOP),
            std::mem::transmute::<usize, extern "win64" fn(u32) -> u8>(
                base as usize + EFFECT_PLAYS,
            ),
        )
    };
    let started = lock(&STARTED).entries.clone();
    let mut stopped = lock(&STOPPED);
    OURS.store(true, Ordering::Relaxed);
    if stop {
        for e in started {
            let active = plays_fn(e.hash) != 0;
            let recent = since.is_some_and(|s| e.at + Duration::from_secs(1) >= s);
            if active && recent {
                stop_fn(e.hash, e.owner);
                stopped.push(e);
            }
        }
    } else {
        for e in stopped.drain(..) {
            start_fn(e.hash, e.owner, e.flag, 1.0, 0);
        }
    }
    OURS.store(false, Ordering::Relaxed);
}

/// Toggles backdrop widget opacity (`SET_OPACITY = 0x194_f690`) and pause blur
/// (`ANIMPOSTFX = 0xb2_cb00`) for the supplied backdrop widgets.
pub fn toggle_backdrop_and_effects(base: u64, menu_open: bool, since: Option<Instant>, widgets: &[u64]) {
    if !CAN_HIDE.load(Ordering::Relaxed) {
        return;
    }
    if SEETHROUGH_ON.load(Ordering::Relaxed) {
        SEETHROUGH_ON.store(false, Ordering::Relaxed);
        for (w, class, opacity) in std::mem::take(&mut *lock(&HIDDEN_WIDGETS)) {
            if u64_at(w) == class && u8_at(w + 0x155) == 1 {
                set_opacity(base, w, opacity);
            }
        }
        if menu_open {
            toggle_effects(base, false, None);
        } else {
            lock(&STOPPED).clear();
        }
        SEETHROUGH_TOGGLES.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if !menu_open {
        return;
    }
    let saved: Vec<(u64, u64, u8)> = widgets
        .iter()
        .copied()
        .map(|w| (w, u64_at(w), u8_at(w + 0x157)))
        .collect();
    *lock(&HIDDEN_WIDGETS) = saved;
    for &w in widgets {
        set_opacity(base, w, 0);
    }
    toggle_effects(base, true, since);
    SEETHROUGH_ON.store(true, Ordering::Relaxed);
    SEETHROUGH_TOGGLES.fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bumper_press_sequence_steps_at_50ms_half_intervals() {
        let since = Instant::now();
        let left2 = Presses::new(-2, since);
        let at = |ms| left2.buttons(since + Duration::from_millis(ms));
        assert_eq!(
            [at(0), at(49), at(50), at(99), at(100), at(150), at(200)],
            [
                Some(LEFT_SHOULDER),
                Some(LEFT_SHOULDER),
                Some(0),
                Some(0),
                Some(LEFT_SHOULDER),
                Some(0),
                None,
            ]
        );
        assert_eq!(Presses::new(1, since).buttons(since), Some(RIGHT_SHOULDER));
        assert_eq!(Presses::new(0, since).buttons(since), None);
    }

    #[test]
    fn tab_click_mailbox_is_single_consume_and_opt_in() {
        CLICK.store(CLICK_NONE, Ordering::Release);
        let before = TAB_CLICKS.load(Ordering::Relaxed);
        assert!(!ask_tab_click());
        assert_eq!(take_tab_click(), None);
        for val in [ClickOn::Row, ClickOn::Tab, ClickOn::TabsAway(-3), ClickOn::Nothing] {
            say_tab_click(val);
            assert_eq!(take_tab_click(), Some(val));
            assert_eq!(take_tab_click(), None);
        }
        assert_eq!(TAB_CLICKS.load(Ordering::Relaxed), before + 2);
        assert!(!go_to_tab(0x1_4000_0000, 0x10000, 0x10008));
    }

    #[test]
    fn backdrop_classifier_effect_ring_and_toggle_edge() {
        assert!(is_backdrop(AREA_VTABLE, 1.0));
        assert!(!is_backdrop(AREA_VTABLE, 0.5));
        assert!(is_backdrop(PICTURE_VTABLE, 0.25));
        assert!(!is_backdrop(PICTURE_VTABLE, 0.1));
        assert!(!is_backdrop(TAB_VTABLE, 1.0));

        let mut ring = EffectRing::default();
        ring.note(EffectRecord { at: Instant::now(), hash: 1, owner: 7, flag: 0 });
        ring.note(EffectRecord { at: Instant::now(), hash: 1, owner: 7, flag: 5 });
        assert_eq!((ring.entries.len(), ring.entries[0].flag), (1, 5));
        for hash in 0..100 {
            ring.note(EffectRecord { at: Instant::now(), hash, owner: 7, flag: 0 });
        }
        assert_eq!((ring.entries.len(), ring.entries[0].hash), (64, 36));

        let mut edge = ToggleEdge::default();
        assert!(!edge.step(false, true, false));
        assert!(edge.step(true, true, false));
        assert!(!edge.step(true, true, false));
        assert!(!edge.step(true, false, false));
        assert!(edge.step(true, false, true));
        assert!(!edge.step(true, false, true));
    }
}
