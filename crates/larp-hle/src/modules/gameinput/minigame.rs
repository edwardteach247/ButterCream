//! `LARP_NATIVE_MINIGAME_POINTING=1` (off by default): the mouse points the right stick (held
//! position, as `MousePointing` actions do: `super::pointing_active`) while the game has handed
//! the right stick to a minigame, found from the controls themselves, without holding Alt and
//! without the minigame's action named in bindings.ini (#314: the safe's dial).
//!
//! After skuza-oss/vodka 0.5.5 (8c65543, `native_actions.rs`; GPL-3.0-or-later): a control's
//! resolved enabled bit is bit 1 of its byte `+0x158` (set by `0x1401d66b0`, `or byte
//! [rcx+0x158], 2`; cleared by `0x1401d6790`, `and byte [rcx+0x158], 0xfd`, e.g. the scripts'
//! `DISABLE_CONTROL_ACTION`). The right stick is a minigame's when, with the mouse captured in
//! the world:
//! - a mapping of one of the known minigame stick actions ([`MINIGAME`]) under `RIGHT_X` or
//!   `RIGHT_Y` is active (`+0x41 == 1`) and its control enabled; or
//! - a camera look mapping ([`CAMERA_LOOK`]) there is active but its control disabled, none is
//!   active and enabled, and another right-stick mapping is active and enabled (the script turned
//!   the camera off and gave the stick to something else).
//!
//! The vodka version also took a right stick with no camera mapping active at all, and a longer
//! list of minigame names; neither is here (a context whose camera action has another name, a
//! vehicle's, would read as a minigame). Read-only: `super::copy` reads, the mapping list again
//! every 2 s, the states every 100 ms.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";
const CONTROLS_COUNT: usize = 0xab7_7bd4;
const CONTROL_SIZE: usize = 0x160;
const SOURCES_CAP: usize = 0xab7_7e80;
const LEFT_TRIGGER: u32 = 0x3009;
const RIGHT_TRIGGER: u32 = 0x300c;
const LEFT_X: u32 = 0x3010;
const LEFT_Y: u32 = 0x3011;
const RIGHT_X: u32 = 0x3012;
const RIGHT_Y: u32 = 0x3013;

const HASH_SCRIPT_LT: u32 = 0x2b31_4a1e; // joaat("INPUT_SCRIPT_LT")
const HASH_SCRIPT_RT: u32 = 0x26e9_cd17; // joaat("INPUT_SCRIPT_RT")
/// Safe-drilling control signature (`01-vodka 8ee72db` / @Strykus PR #1084):
/// discriminates analog safe-drilling from gym weightlifting workouts, which
/// expose `INPUT_SCRIPT_LT` + `INPUT_SCRIPT_RT` alone.
const DEFAULT_DRILL_SIGNATURE: [u32; 3] = [0x296A_FCEA, 0xB291_5FE0, 0x597C_337F];

/// Trigger minigame classification (`01-vodka 8ee72db`):
/// - `Idle`: normal gameplay.
/// - `Digital`: gym weightlifting workout — immediate digital clicks (no ramp delay).
/// - `Drill`: safe-drilling — analog pressure preserved across transient F10/pause overlays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum TriggerContext {
    Idle = 0,
    Digital = 1,
    Drill = 2,
}

impl TriggerContext {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Digital,
            2 => Self::Drill,
            _ => Self::Idle,
        }
    }
}

/// Resolves trigger minigame context from scan findings, keeping confirmed
/// safe-drilling active across transient F10/pause overlays (`01-vodka 8ee72db`).
pub(super) fn classify_triggers(
    on_foot: bool,
    overlay_paused: bool,
    trigger_pair: bool,
    drill_marker: bool,
    previous: TriggerContext,
) -> TriggerContext {
    if !on_foot {
        TriggerContext::Idle
    } else if overlay_paused {
        previous
    } else if !trigger_pair {
        TriggerContext::Idle
    } else if drill_marker || previous == TriggerContext::Drill {
        TriggerContext::Drill
    } else {
        TriggerContext::Digital
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);

/// Records the mapped title base on build 1.0.2.1 for read-only minigame control-table queries.
pub(crate) fn install(blake3_hex: &str, base: usize) {
    if blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        BASE.store(base, Ordering::Release);
    }
}

fn joaat(name: &str) -> u32 {
    let mut h = 0u32;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

fn action_hash(name: &str) -> u32 {
    let up = name.trim().to_ascii_uppercase();
    up.strip_prefix("INPUT_0X")
        .filter(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .and_then(|h| u32::from_str_radix(h, 16).ok())
        .unwrap_or_else(|| joaat(name.trim()))
}

#[cfg(windows)]
fn copy(at: u64, len: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x1_0000 || (at >> 47) != 0 || len == 0 || len > (64 << 20) {
        return None;
    }
    let mut buf = vec![0u8; len];
    let mut done = 0usize;
    // SAFETY: safe read of our own process address space; unmapped pages return 0.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const _,
            buf.as_mut_ptr().cast(),
            len,
            &mut done,
        )
    };
    (ok != 0 && done == len).then_some(buf)
}

#[cfg(not(windows))]
fn copy(_at: u64, _len: usize) -> Option<Vec<u8>> {
    None
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Extra unnamed minigame control hashes seen in build 1.0.2.1 (`01-vodka` #683 slim-jim van break-in).
const EXTRA_MINIGAME_HASHES: [u32; 2] = [0x8ca2_e22a, 0xbba2_a415];

/// The control's flags byte and its enabled bit.
const FLAGS: u64 = 0x158;
const ENABLED: u8 = 0x02;

/// Minigame actions that read the right stick as a position (vodka's six minigame names, the
/// first two the hot-wiring ring's, seen here: `super::pointing_hashes`' note).
const MINIGAME: [&str; 6] = [
    "INPUT_LOCKPICK_RIGHT_LR",
    "INPUT_LOCKPICK_RIGHT_UD",
    "INPUT_MINIGAME_FISHING_RIGHT_AXIS_X",
    "INPUT_MINIGAME_FISHING_RIGHT_AXIS_Y",
    "INPUT_MINIGAME_ROTATE_RIGHT_STICK_X",
    "INPUT_MINIGAME_ROTATE_RIGHT_STICK_Y",
];

/// The camera's look actions on the right stick (on foot, aimed, in vehicles).
const CAMERA_LOOK: [&str; 16] = [
    "INPUT_LOOK_LR",
    "INPUT_LOOK_UD",
    "INPUT_LOOK_UP_ONLY",
    "INPUT_LOOK_DOWN_ONLY",
    "INPUT_LOOK_LEFT_ONLY",
    "INPUT_LOOK_RIGHT_ONLY",
    "INPUT_VEH_LOOK_LR",
    "INPUT_VEH_LOOK_UD",
    "INPUT_VEH_GUN_LR",
    "INPUT_VEH_GUN_UD",
    "INPUT_VEH_TURRET_LR",
    "INPUT_VEH_TURRET_UD",
    "INPUT_VEH_SUB_TURN_LR",
    "INPUT_VEH_SUB_PITCH_UD",
    "INPUT_AIM_LOOK_LR",
    "INPUT_AIM_LOOK_UD",
];

/// `LARP_NATIVE_MINIGAME_POINTING=1`, read once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_NATIVE_MINIGAME_POINTING").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        if on {
            tracing::info!("native input: the mouse points the right stick while a minigame has it (LARP_NATIVE_MINIGAME_POINTING)");
        }
        on
    })
}

/// What a right-stick or trigger-minigame mapping is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Minigame,
    Camera,
    Other,
    ScriptLt,
    ScriptRt,
    DrillMarker,
}

/// The right stick's mappings: (mapping, control index, its hash, what it is), and the controls'
/// array they index.
#[derive(Default)]
struct Mappings {
    list: Vec<(u64, u16, u32, Kind)>,
    controls: u64,
    count: usize,
}

/// One mapping's state now: (active, its control enabled).
type State = (bool, bool);

/// The right stick is a minigame's by the rule above: `states` each mapping's
/// kind and state, `seated` whether the player is in a vehicle (where a pointer
/// held on the radio wheel would keep changing stations). On foot while no
/// camera look is live, any input reading the right stick gets the mouse so
/// scripts' own minigames work (`46-ravana ba0dc1fb`).
fn minigame_of(states: &[(Kind, State)], seated: bool) -> Option<usize> {
    let live = |s: &State| s.0 && s.1;
    if let Some(i) = states
        .iter()
        .position(|(k, s)| *k == Kind::Minigame && live(s))
    {
        return Some(i);
    }
    let camera_live = states.iter().any(|(k, s)| *k == Kind::Camera && live(s));
    if camera_live || seated {
        return None;
    }
    states
        .iter()
        .position(|(k, s)| *k == Kind::Other && live(s))
}

/// The right stick's mappings as the game lists them now.
fn read_mappings(base: u64) -> Option<Mappings> {
    let h = copy(base + CONTROLS_COUNT as u64, 12)?;
    let (count, controls) = (rd_u32(&h, 0) as usize, rd_u64(&h, 4));
    if count == 0 || count >= 100_000 {
        return None;
    }
    let hashes = |names: &[&str]| names.iter().map(|n| action_hash(n)).collect::<Vec<u32>>();
    let mut minigame = hashes(&MINIGAME);
    minigame.extend_from_slice(&EXTRA_MINIGAME_HASHES);
    let camera = hashes(&CAMERA_LOOK);
    let s = copy(base + SOURCES_CAP as u64, 16)?;
    let (groups, gptr) = (rd_u32(&s, 0) as usize & 0x0fff_ffff, rd_u64(&s, 8));
    let m = (groups > 0 && groups < 4096)
        .then(|| copy(gptr, groups * 0x790))
        .flatten()?;
    let mut list = Vec::new();
    for g in 0..groups {
        let blk = &m[g * 0x790..(g + 1) * 0x790];
        for j in 0..16 {
            let r = &blk[0x10 + j * 0x78..0x10 + (j + 1) * 0x78];
            let key = rd_u32(r, 0);
            if blk[j] >= 0x80
                || !matches!(
                    key,
                    RIGHT_X | RIGHT_Y | LEFT_TRIGGER | RIGHT_TRIGGER | LEFT_X | LEFT_Y
                )
            {
                continue;
            }
            let is_trigger_source = matches!(key, LEFT_TRIGGER | RIGHT_TRIGGER | LEFT_X | LEFT_Y);
            for (n, p) in [
                (rd_u32(r, 0xc) as usize, rd_u64(r, 0x10)),
                (rd_u32(r, 0x1c) as usize, rd_u64(r, 0x20)),
            ] {
                if n == 0 || n > 256 {
                    continue;
                }
                let Some(l) = copy(p, n * 8) else { continue };
                for q in 0..n {
                    let mapping = rd_u64(&l, q * 8);
                    let Some(mb) = copy(mapping + 0x18, 2) else {
                        continue;
                    };
                    let ctl = u16::from_le_bytes([mb[0], mb[1]]);
                    if usize::from(ctl) >= count {
                        continue;
                    }
                    let Some(hb) = copy(
                        controls + (usize::from(ctl) * CONTROL_SIZE) as u64 + 0x128,
                        4,
                    ) else {
                        continue;
                    };
                    let hash = rd_u32(&hb, 0);
                    let kind = if is_trigger_source {
                        if key == LEFT_TRIGGER && hash == HASH_SCRIPT_LT {
                            Kind::ScriptLt
                        } else if key == RIGHT_TRIGGER && hash == HASH_SCRIPT_RT {
                            Kind::ScriptRt
                        } else if DEFAULT_DRILL_SIGNATURE.contains(&hash) {
                            Kind::DrillMarker
                        } else {
                            continue;
                        }
                    } else if minigame.contains(&hash) {
                        Kind::Minigame
                    } else if camera.contains(&hash) {
                        Kind::Camera
                    } else {
                        Kind::Other
                    };
                    if list.iter().any(|x: &(u64, u16, u32, Kind)| x.0 == mapping && x.3 == kind) {
                        continue;
                    }
                    list.push((mapping, ctl, hash, kind));
                }
            }
        }
    }
    Some(Mappings {
        list,
        controls,
        count,
    })
}

/// A mapping's state now, `None` if it no longer reads as that control's.
fn state_of(maps: &Mappings, mapping: u64, ctl: u16) -> Option<State> {
    let b = copy(mapping + 0x18, 0x30)?;
    if u16::from_le_bytes([b[0], b[1]]) != ctl || usize::from(ctl) >= maps.count {
        return None;
    }
    let flags = copy(
        maps.controls + (usize::from(ctl) * CONTROL_SIZE) as u64 + FLAGS,
        1,
    )?;
    Some((b[0x29] == 1, flags[0] & ENABLED != 0))
}

static TRIGGER_CTX: AtomicU8 = AtomicU8::new(TriggerContext::Idle as u8);

/// Latest trigger-minigame classification (`Idle` / `Digital` gym / `Drill` safe).
pub(super) fn trigger_context(on_foot: bool, overlay_paused: bool) -> TriggerContext {
    let prev = TriggerContext::from_u8(TRIGGER_CTX.load(Ordering::Acquire));
    if !on_foot {
        TRIGGER_CTX.store(TriggerContext::Idle as u8, Ordering::Release);
        return TriggerContext::Idle;
    }
    if overlay_paused {
        return prev;
    }
    prev
}

/// Whether the right stick is a minigame's now (looked at every 100 ms, mappings refreshed
/// every 2 s). Always false unless `LARP_NATIVE_MINIGAME_POINTING=1`. Also updates
/// `trigger_context` (gym weightlifting vs safe-drilling) whenever mappings are scanned.
pub(super) fn active() -> bool {
    static MAPS: Mutex<Option<(u64, Mappings)>> = Mutex::new(None);
    static LOOKED: AtomicU64 = AtomicU64::new(0);
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let base = BASE.load(Ordering::Acquire) as u64;
    if !on() || base == 0 {
        return false;
    }
    if !super::mouse::is_captured() {
        ACTIVE.store(false, Ordering::Relaxed);
        return false;
    }
    let now = EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
        + 1;
    let last = LOOKED.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < 100 {
        return ACTIVE.load(Ordering::Relaxed);
    }
    LOOKED.store(now, Ordering::Relaxed);
    let mut maps = MAPS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if maps
        .as_ref()
        .is_none_or(|(at, _)| now.saturating_sub(*at) >= 2000)
    {
        *maps = read_mappings(base).map(|m| (now, m));
    }
    let mut script_lt = false;
    let mut script_rt = false;
    let mut drill_marker = false;
    let on_foot = crate::vehicle::seat() == crate::vehicle::Seat::None;
    let found = maps.as_ref().and_then(|(_, m)| {
        let mut stick_states: Vec<(Kind, State, u32)> = Vec::new();
        for &(mapping, ctl, hash, kind) in &m.list {
            let st = state_of(m, mapping, ctl).unwrap_or((false, false));
            let live = st.0 && st.1;
            match kind {
                Kind::ScriptLt => script_lt |= live,
                Kind::ScriptRt => script_rt |= live,
                Kind::DrillMarker => drill_marker |= live,
                _ => stick_states.push((kind, st, hash)),
            }
        }
        let pairs: Vec<(Kind, State)> = stick_states.iter().map(|&(k, s, _)| (k, s)).collect();
        minigame_of(&pairs, !on_foot).map(|i| stick_states[i].2)
    });
    let paused = crate::settings::is_open() || crate::mousehook::is_paused_or_frontend();
    let prev_ctx = TriggerContext::from_u8(TRIGGER_CTX.load(Ordering::Acquire));
    let next_ctx = classify_triggers(on_foot, paused, script_lt && script_rt, drill_marker, prev_ctx);
    if next_ctx != prev_ctx {
        TRIGGER_CTX.store(next_ctx as u8, Ordering::Release);
        tracing::info!(?next_ctx, "native input: trigger minigame context switched");
    }
    let is = found.is_some();
    if ACTIVE.swap(is, Ordering::Relaxed) != is {
        tracing::info!(
            on = is,
            control = format_args!("{:#010x}", found.unwrap_or(0)),
            "native input: the right stick is a minigame's (LARP_NATIVE_MINIGAME_POINTING): the mouse points it"
        );
    }
    is
}

#[cfg(test)]
mod tests {
    use super::*;

    const ON: State = (true, true);
    const OFF: State = (false, true);
    const DISABLED: State = (true, false);

    #[test]
    fn a_known_minigame_action_live_is_a_minigame() {
        assert_eq!(
            minigame_of(&[(Kind::Camera, ON), (Kind::Minigame, ON)], false),
            Some(1)
        );
        assert_eq!(
            minigame_of(&[(Kind::Minigame, DISABLED), (Kind::Camera, ON)], false),
            None
        );
        assert_eq!(minigame_of(&[(Kind::Minigame, OFF)], false), None);
    }

    #[test]
    fn scripts_own_inputs_take_the_stick_on_foot_without_a_look_not_seated() {
        // Play: the camera's look live.
        assert_eq!(minigame_of(&[(Kind::Camera, ON), (Kind::Other, ON)], false), None);
        // The look disabled, another right-stick action live: the dial.
        assert_eq!(
            minigame_of(&[(Kind::Camera, DISABLED), (Kind::Camera, OFF), (Kind::Other, ON)], false),
            Some(2)
        );
        // The look disabled and nothing else live (a cut-scene).
        assert_eq!(minigame_of(&[(Kind::Camera, DISABLED), (Kind::Other, OFF)], false), None);
        // On foot with no look live, a script's own right-stick reader takes the mouse (`46-ravana ba0dc1fb`).
        assert_eq!(minigame_of(&[(Kind::Camera, OFF), (Kind::Other, ON)], false), Some(1));
        assert_eq!(minigame_of(&[(Kind::Other, ON)], false), Some(0));
        // Seated in a vehicle: never give generic right-stick inputs the mouse.
        assert_eq!(minigame_of(&[(Kind::Other, ON)], true), None);
        assert_eq!(minigame_of(&[(Kind::Camera, OFF), (Kind::Other, ON)], true), None);
        // One look disabled, another live: play.
        assert_eq!(
            minigame_of(&[(Kind::Camera, DISABLED), (Kind::Camera, ON), (Kind::Other, ON)], false),
            None
        );
    }

    #[test]
    fn the_names_hash_as_the_game_names_them() {
        // The hot-wiring ring's right stick (super::pointing_hashes' note).
        assert_eq!(action_hash(MINIGAME[0]), 0xbd20_44f6);
        assert_eq!(action_hash(MINIGAME[1]), 0x1aaa_e62a);
        assert_eq!(action_hash(MINIGAME[4]), 0x39ce_21f8);
        assert_eq!(joaat("INPUT_SCRIPT_LT"), HASH_SCRIPT_LT);
        assert_eq!(joaat("INPUT_SCRIPT_RT"), HASH_SCRIPT_RT);
    }

    #[test]
    fn gym_workouts_stay_digital_while_safe_drilling_persists_across_overlays() {
        use TriggerContext::*;
        // Gym workout: script LT+RT pair without drill signature -> Digital.
        assert_eq!(classify_triggers(true, false, true, false, Idle), Digital);
        // Safe drill: pair + drill signature -> Drill.
        let drill = classify_triggers(true, false, true, true, Digital);
        assert_eq!(drill, Drill);
        // Transient F10/pause overlay preserves confirmed Drill state.
        assert_eq!(classify_triggers(true, true, false, false, drill), Drill);
        assert_eq!(classify_triggers(true, false, true, false, drill), Drill);
        // Ending the pair or entering a vehicle clears Drill cleanly.
        assert_eq!(classify_triggers(true, false, false, false, drill), Idle);
        assert_eq!(classify_triggers(false, true, true, true, drill), Idle);
    }
}
