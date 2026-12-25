//! Native input's keys as `native-bindings.ini` has them now: a change to the
//! file (the F10 menu's, or by hand) takes effect without a restart.
//!
//! The game's mappings are never given a key. Each is given a stand-in source
//! that says whose keys it carries ([`Standin`]), and each frame the source is
//! held while one of those keys is. A rebind changes only what is read here.
//! A stand-in's number never changes once a mapping holds it.
//!
//! Left to a restart (what the game's mappings are built from once): a line
//! for a controller button, an action or an `Axis` that had none at the
//! start, the `@` anchors, and the four `Move*` lines, which must all exist at
//! the start (movement is always analog). The keys of lines that were there
//! at the start, `CameraView`, `SteadyAim`, `MouseSteer`, `MiddleFinger`, `VehicleInteract`, `VehicleCannon`, `Nitrous`, `GymTap`, `ShopList*`, `PhoneMouse`, `VehicleMenu*`, `WeaponSlot*`, `Item*` and `MousePointing` are
//! read live.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, PoisonError, RwLock};
use std::time::SystemTime;

use crate::chords;
use crate::native_input::{action_hash, key_sources, source_vk};

/// An action's own line(s).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Action {
    pub keys: Vec<u32>,
    /// "none": the controller button's keys are not the action's.
    pub blocked: bool,
}

/// Pool's placing of the ball (outside the aim) and its cue tip (inside it): both on Space.
pub const POOL_SPACE_ACTIONS: [&str; 2] = ["INPUT_MINIGAME_POOL_SET_CUE_BALL_POSITION", "INPUT_MINIGAME_POOL_RESET_SPIN"];

/// The lines of the wheel's items.
pub const ITEMS: [&str; 10] = [
    "ItemSmoke", "ItemMask", "ItemArmor", "ItemGlasses", "ItemHat", "ItemBag", "ItemHelmet", "ItemHeadphones", "ItemPills",
    "ItemAdrenaline",
];

/// The file's keys, as virtual keys ([`chords`]: with a modifier).
#[derive(Debug, Default)]
pub struct Live {
    /// By pad source (`0x3006` is A).
    pub buttons: HashMap<u32, Vec<u32>>,
    /// Up, down, left, right.
    pub moves: [Vec<u32>; 4],
    /// By the action's name hash.
    pub actions: HashMap<u32, Action>,
    /// `Axis` lines: (plus keys, minus keys) by the action's name hash.
    pub axes: HashMap<u32, (Vec<u32>, Vec<u32>)>,
    /// `CameraView`.
    pub camera: Vec<u32>,
    /// `SteadyAim`.
    pub steady: Vec<u32>,
    /// `MouseSteer`.
    pub steer: Vec<u32>,
    /// `MiddleFinger`.
    pub middle_finger: Vec<u32>,
    /// `VehicleCannon`.
    pub cannon: Vec<u32>,
    /// `Nitrous` ([`crate::nitrous`]).
    pub nitrous: Vec<u32>,
    /// `GymTap`.
    pub gym_tap: Vec<u32>,
    /// `ShopListUp`, `ShopListDown`.
    pub shop_list: [Vec<u32>; 2],
    /// `PhoneMouse`.
    pub phone_mouse: Vec<u32>,
    /// `PhotoZoomIn`, `PhotoZoomOut`, `PhotoFilterLeft`, `PhotoFilterRight`.
    pub photo: [Vec<u32>; 4],
    /// [`crate::vehicle_menu::LINES`].
    pub vehicle_menu: [Vec<u32>; 5],
    /// `WeaponSlot1` to `WeaponSlot8`, `WeaponSidearms`, `WeaponLongGuns`, `WeaponFlashlight`.
    pub slots: [Vec<u32>; 11],
    /// [`ITEMS`]' lines.
    pub items: [Vec<u32>; ITEMS.len()],
    /// `MousePointing` actions (name hashes): added to the built-in table, in position mode.
    pub pointing: Vec<u32>,
    /// The keys above with a modifier.
    pub chords: Vec<u32>,
}

fn keys_of(value: &str) -> Vec<u32> {
    value
        .split(',')
        .flat_map(|name| chords::parse(name).map_or_else(|| key_sources(name).into_iter().map(source_vk).collect(), |chord| vec![chord]))
        .filter(|vk| *vk != 0)
        .collect()
}

/// One key of a movement, axis or camera view line, 0 for none. Shift, Ctrl and
/// Alt are the generic virtual key (`VK_SHIFT` ...), which is down for either
/// side, as on a button line.
fn one_key(name: &str) -> u32 {
    if let Some(chord) = chords::parse(name) {
        return chord;
    }
    match key_sources(name)[..] {
        [0xa0, 0xa1] => 0x10,
        [0xa2, 0xa3] => 0x11,
        [0xa4, 0xa5] => 0x12,
        [first, ..] => source_vk(first),
        [] => 0,
    }
}

fn each_key(value: &str) -> Vec<u32> {
    value.split(',').map(one_key).filter(|vk| *vk != 0).collect()
}

/// The Menu button's pad source, and the key that always works it.
pub const MENU_SOURCE: u32 = 0x300f;

/// `VehicleInteract`'s action: talk to people from a vehicle.
pub const VEHICLE_TALK: &str = "INPUT_INTERACT_LOCKON_VEH";
pub const VK_ESC: u32 = 0x1b;

/// `text` as keys; `pad` gives a button line's pad source by its name.
pub fn parse(text: &str, pad: impl Fn(&str) -> Option<u32>) -> Live {
    let mut live = Live::default();
    for line in text.lines() {
        let line = line.split(['#', ';']).next().unwrap_or("").trim();
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        live.chords.extend(value.split('@').next().into_iter().flat_map(|keys| keys.split(',')).filter_map(chords::parse));
        let name = name.trim();
        let upper = name.to_ascii_uppercase();
        if let Some(source) = pad(name) {
            live.buttons
                .entry(source)
                .or_default()
                .extend(keys_of(value));
        } else if let Some(n) = ["MOVEUP", "MOVEDOWN", "MOVELEFT", "MOVERIGHT"]
            .iter()
            .position(|m| *m == upper)
        {
            live.moves[n] = each_key(value);
        } else if upper == "CAMERAVIEW" {
            live.camera = each_key(value);
        } else if upper == "STEADYAIM" {
            // As a button line's, to be compared with one ([`crate::native_input`] `steady_masked`).
            live.steady = keys_of(value);
        } else if let Some(n) = ["PHOTOZOOMIN", "PHOTOZOOMOUT", "PHOTOFILTERLEFT", "PHOTOFILTERRIGHT"].iter().position(|m| *m == upper) {
            live.photo[n] = keys_of(value);
        } else if upper == "MOUSESTEER" {
            live.steer = keys_of(value);
        } else if upper == "MIDDLEFINGER" {
            live.middle_finger = keys_of(value);
        } else if upper == "VEHICLECANNON" {
            live.cannon = keys_of(value);
        } else if upper == "NITROUS" {
            live.nitrous = keys_of(value);
        } else if upper == "GYMTAP" {
            live.gym_tap = keys_of(value);
        } else if let Some(n) = ["SHOPLISTUP", "SHOPLISTDOWN"].iter().position(|m| *m == upper) {
            live.shop_list[n] = keys_of(value);
        } else if upper == "VEHICLEINTERACT" {
            // The game's own talk action in a vehicle, a controller's D-pad Up there. With keys of its own it leaves
            // the D-pad Up line, as an action line with `none` does ([`crate::native_input`] takes it off there too).
            let keys = keys_of(value);
            let action = live.actions.entry(action_hash(VEHICLE_TALK)).or_default();
            action.blocked |= !keys.is_empty();
            action.keys.extend(keys);
        } else if upper == "PHONEMOUSE" {
            live.phone_mouse = keys_of(value);
        } else if let Some(n) = crate::vehicle_menu::LINES.iter().position(|line| line.eq_ignore_ascii_case(name)) {
            live.vehicle_menu[n] = keys_of(value);
        } else if let Some(n) = upper.strip_prefix("WEAPONSLOT").and_then(|n| n.parse::<usize>().ok()).filter(|n| (1..=8).contains(n)) {
            live.slots[n - 1] = keys_of(value);
        } else if let Some(n) = ["WEAPONSIDEARMS", "WEAPONLONGGUNS", "WEAPONFLASHLIGHT"].iter().position(|line| *line == upper) {
            live.slots[8 + n] = keys_of(value);
        } else if let Some(n) = ITEMS.iter().position(|item| item.eq_ignore_ascii_case(name)) {
            live.items[n] = keys_of(value);
        } else if upper == "MOUSEPOINTING" {
            live.pointing
                .extend(value.split(',').map(str::trim).filter(|s| !s.is_empty()).map(action_hash));
        } else if let Some(action) = upper.strip_prefix("AXIS ") {
            // Plus, minus, then more of each in turn. By place, so the second stays
            // second when the first has no key.
            let keys: Vec<u32> = value.split(',').map(one_key).collect();
            if keys.len() >= 2 {
                let side = |n| keys.iter().copied().skip(n).step_by(2).filter(|vk| *vk != 0).collect();
                live.axes.insert(action_hash(action.trim()), (side(0), side(1)));
            }
        } else if upper.starts_with("INPUT_") {
            let value = value.split_once('@').map_or(value, |v| v.0);
            let action = live.actions.entry(action_hash(name)).or_default();
            action.blocked |= value
                .split(',')
                .any(|k| k.trim().eq_ignore_ascii_case("none"))
                || crate::native_input::blocks_scope_zoom_pad_keys(action_hash(name));
            action.keys.extend(keys_of(value));
        }
    }
    // Pool's placement of the cue ball (and the tip) follows the movement keys, unless the file has
    // an `Axis` line of its own for the action (the stroke too: S back, W forward).
    let [up, down, left, right] = &live.moves;
    for (name, plus, minus) in [
        ("INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR", right, left),
        ("INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_UD", down, up),
        // The stroke: S pulls the cue back, W pushes it forward (a tap of W is a full shot).
        ("INPUT_MINIGAME_POOL_SHOOT_UD", down, up),
    ] {
        live.axes.entry(action_hash(name)).or_insert_with(|| (plus.clone(), minus.clone()));
    }
    // Pool's Space: placing the ball (the pad's A, outside the aim) and the cue tip (the pad's Y, held
    // with the mouse during the aim) both work on Space as well as their buttons' keys; each action
    // has its own entry so that [`crate::native_input`] can tell them apart and let only one hear
    // a press. The tip's list starts with Space: that is the key its prompt shows.
    let (a_keys, y_keys) = (live.buttons.get(&0x3006).cloned().unwrap_or_default(), live.buttons.get(&0x3004).cloned().unwrap_or_default());
    let [place, tip] = POOL_SPACE_ACTIONS.map(action_hash);
    // The weapon wheel's use of an item: the button's keys as ever, told apart for the vehicle menu's own key.
    live.actions.entry(action_hash(crate::vehicle_menu::USE)).or_insert_with(|| Action { keys: a_keys.clone(), blocked: false });
    live.actions.entry(place).or_insert_with(|| Action { keys: a_keys.clone(), blocked: false });
    live.actions.entry(tip).or_insert_with(|| Action { keys: a_keys.into_iter().chain(y_keys).collect(), blocked: false });
    // Esc always pauses, whatever the Menu line says.
    live.buttons.entry(MENU_SOURCE).or_default().push(VK_ESC);
    live
}

static LIVE: LazyLock<RwLock<Live>> = LazyLock::new(RwLock::default);

pub fn read<T>(f: impl FnOnce(&Live) -> T) -> T {
    f(&LIVE.read().unwrap_or_else(PoisonError::into_inner))
}

/// The input updates between two looks at the file.
const LOOK_EVERY: u64 = 15;

/// Reads the file again if it changed since the last read; `true` if it did.
/// Cheap enough for every input update.
pub fn refresh(pad: impl Fn(&str) -> Option<u32>) -> bool {
    static SEEN: Mutex<(u64, Option<(SystemTime, u64)>)> = Mutex::new((0, None));
    let mut seen = SEEN.lock().unwrap_or_else(PoisonError::into_inner);
    let due = seen.0.is_multiple_of(LOOK_EVERY);
    seen.0 += 1;
    if !due {
        return false;
    }
    let path = larp_hle::native::bindings_file();
    let Ok(stamp) = std::fs::metadata(&path).and_then(|m| Ok((m.modified()?, m.len()))) else {
        return false;
    };
    if seen.1 == Some(stamp) {
        return false;
    }
    // A file caught half written is read at the next look.
    let Some(text) = larp_hle::native::bindings_text() else {
        return false;
    };
    if text.trim().is_empty() {
        return false;
    }
    let again = seen.1.replace(stamp).is_some();
    *LIVE.write().unwrap_or_else(PoisonError::into_inner) = parse(&text, pad);
    if again {
        tracing::info!("native input: bindings file changed; keys read again");
    }
    true
}

/// Whose keys a source of ours carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Standin {
    /// The controller button's keys, unless the action took them off (0: none).
    pub button: u32,
    /// The action with a line of its own (0: an action without one).
    pub action: u32,
    /// Carries that action's own keys too.
    pub own: bool,
}

/// The shoulder buttons, and the actions whose lines name their keys while a
/// menu is up. Every control on the button follows them there, so a menu never
/// hears one key as both tabs, nor the button's play keys.
const MENU_TABS: [(u32, &str); 2] = [(0x3008, "INPUT_FRONTEND_LB"), (0x300b, "INPUT_FRONTEND_RB")];

impl Live {
    /// The keys of a controller button, in play or in a menu.
    fn button_keys(&self, button: u32, menu: bool) -> Option<&Vec<u32>> {
        let tab = MENU_TABS.iter().find(|t| menu && t.0 == button);
        tab.and_then(|t| self.actions.get(&action_hash(t.1)))
            .map(|a| &a.keys)
            .or_else(|| self.buttons.get(&button))
    }
}

/// The most stand-ins of each kind.
pub const STANDINS: usize = 192;

/// The mouse buttons' virtual keys.
fn is_mouse(vk: u32) -> bool {
    matches!(chords::bare(vk), 1 | 2 | 4 | 5 | 6)
}

impl Standin {
    /// Whether it is held. `mouse_buttons`: whether the mouse may work a
    /// controller button now (not in menus, where it clicks). `menu`: whether a
    /// menu is up.
    pub fn held(
        self,
        live: &Live,
        mouse_buttons: bool,
        menu: bool,
        down: impl Fn(u32) -> bool,
    ) -> bool {
        let action = live.actions.get(&self.action);
        let button = || {
            !action.is_some_and(|a| a.blocked)
                && live.button_keys(self.button, menu).is_some_and(|keys| {
                    keys.iter()
                        .any(|&k| (mouse_buttons || !is_mouse(k)) && down(k))
                })
        };
        let own = || self.own && action.is_some_and(|a| a.keys.iter().any(|&k| down(k)));
        button() || own()
    }
}

/// `standin`'s place in `all`, added if new; `None` when full.
pub fn place(all: &Mutex<Vec<Standin>>, standin: Standin) -> Option<usize> {
    let mut all = all.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(at) = all.iter().position(|s| *s == standin) {
        return Some(at);
    }
    if all.len() >= STANDINS {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!("native input: out of stand-in sources; some actions are not bound")
        });
        return None;
    }
    all.push(standin);
    Some(all.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::{Standin, parse};
    use crate::native_input::action_hash;

    const A: u32 = 0x3006;

    fn pad(name: &str) -> Option<u32> {
        (name == "A").then_some(A)
    }

    #[test]
    fn a_standin_follows_the_file_it_is_read_with() {
        let dive = action_hash("INPUT_DIVE");
        let standin = Standin {
            button: A,
            action: dive,
            own: true,
        };
        let down = |key: u8| move |vk: u32| vk == u32::from(key);
        let before = parse("A = Space\nINPUT_DIVE = none, K\n", pad);
        assert!(standin.held(&before, true, false, down(b'K')));
        assert!(!standin.held(&before, true, false, down(b' ')));
        let after = parse("A = Space\nINPUT_DIVE = J\n", pad);
        assert!(!standin.held(&after, true, false, down(b'K')));
        assert!(standin.held(&after, true, false, down(b'J')));
        assert!(standin.held(&after, true, false, down(b' ')));
    }

    #[test]
    fn esc_works_the_menu_button_with_no_line_of_its_own() {
        for text in ["", "Menu =\n", "Menu = P\n"] {
            let live = parse(text, |name| (name == "Menu").then_some(super::MENU_SOURCE));
            let standin = Standin {
                button: super::MENU_SOURCE,
                action: 0,
                own: false,
            };
            assert!(standin.held(&live, true, false, |vk| vk == super::VK_ESC));
        }
    }

    #[test]
    fn the_vehicle_talk_line_adds_keys_to_the_games_action() {
        for text in ["VehicleInteract = Mouse2\nINPUT_INTERACT_LOCKON_VEH = Up\n", "INPUT_INTERACT_LOCKON_VEH = Up\nVehicleInteract = Mouse2\n"] {
            let action = &parse(text, pad).actions[&action_hash(super::VEHICLE_TALK)];
            let mut keys = action.keys.clone();
            keys.sort();
            assert_eq!(keys, [0x02, 0x26], "{text}");
            assert!(action.blocked, "off the D-pad line");
        }
        assert!(!parse("VehicleInteract =\n", pad).actions[&action_hash(super::VEHICLE_TALK)].blocked, "taken off: the D-pad line keeps it");
    }

    #[test]
    fn the_mouse_works_a_button_only_when_it_may() {
        let live = parse("A = Mouse1\n", pad);
        let standin = Standin {
            button: A,
            action: 0,
            own: false,
        };
        assert!(standin.held(&live, true, false, |vk| vk == 1));
        assert!(!standin.held(&live, false, false, |vk| vk == 1));
    }

    #[test]
    fn in_a_menu_the_shoulder_buttons_take_the_tab_keys() {
        let shoulders = |name: &str| match name {
            "LB" => Some(0x3008),
            "RB" => Some(0x300b),
            _ => None,
        };
        let live = parse(
            "LB = Tab
RB = Q
INPUT_FRONTEND_LB = none, Q
INPUT_FRONTEND_RB = none, E
",
            shoulders,
        );
        // Another control on RB, with no line of its own.
        let other = Standin {
            button: 0x300b,
            action: 0,
            own: false,
        };
        let down = |key: u8| move |vk: u32| vk == u32::from(key);
        assert!(other.held(&live, true, false, down(b'Q')));
        assert!(!other.held(&live, true, false, down(b'E')));
        assert!(other.held(&live, false, true, down(b'E')));
        assert!(!other.held(&live, false, true, down(b'Q')));
    }

    #[test]
    fn pools_placement_axes_follow_the_movement_keys_unless_the_file_says_otherwise() {
        let pad = |_: &str| None;
        let live = parse("MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
", pad);
        let (lr, ud) = ("INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR", "INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_UD");
        assert_eq!(live.axes[&action_hash(lr)], (vec![u32::from(b'D')], vec![u32::from(b'A')]));
        assert_eq!(live.axes[&action_hash(ud)], (vec![u32::from(b'S')], vec![u32::from(b'W')]));
        let own = parse("MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
Axis INPUT_MINIGAME_POOL_REPOSITION_CUE_BALL_LR = Right, Left
", pad);
        assert_eq!(own.axes[&action_hash(lr)], (vec![0x27], vec![0x25]));
    }

    #[test]
    fn modifiers_on_single_key_lines_mean_either_side() {
        let live = parse("MoveUp = Shift\nMoveDown = 0xA2\nMoveLeft = Alt\nCameraView = Ctrl\nAxis INPUT_VEH_MOVE_UD = none, Shift\n", pad);
        assert_eq!(live.moves, [vec![0x10], vec![0xa2], vec![0x12], vec![]]);
        assert_eq!(live.camera, [0x11]);
        assert_eq!(live.axes[&action_hash("INPUT_VEH_MOVE_UD")], (vec![], vec![0x10]));
    }

    #[test]
    fn every_line_takes_more_than_one_key() {
        let live = parse("MoveUp = W, Up\nCameraView = V, Mouse4\nAxis INPUT_VEH_MOVE_UD = Ctrl, Shift, none, Numpad8\nA = Space, J\nINPUT_DIVE = none, K, WheelUp\n", pad);
        assert_eq!(live.moves[0], [u32::from(b'W'), 0x26]);
        assert_eq!(live.camera, [u32::from(b'V'), 5]);
        assert_eq!(live.axes[&action_hash("INPUT_VEH_MOVE_UD")], (vec![0x11], vec![0x10, 0x68]));
        assert_eq!(live.buttons[&A], [0x20, u32::from(b'J')]);
        assert_eq!(live.actions[&action_hash("INPUT_DIVE")].keys.len(), 2);
    }

    #[test]
    fn the_wheels_places_have_keys() {
        let live = parse("WeaponSlot1 = 1\nweaponslot8 = 8, Numpad8\nWeaponSlot9 = 9\nWeaponSidearms = Q\nWeaponLongGuns = Mouse4\nWeaponFlashlight = H\nItemSmoke = Mouse5\nitemhat = Shift+2, K\nINPUT_DIVE = none, Ctrl+J @ INPUT_JUMP\nCameraView = Alt+V\n", pad);
        assert_eq!((live.slots[0].as_slice(), live.slots[7].as_slice()), (&[0x31][..], &[0x38, 0x68][..]));
        assert!(live.slots[1].is_empty());
        assert_eq!((live.slots[8].as_slice(), live.slots[9].as_slice()), (&[0x51][..], &[5][..]));
        assert_eq!(live.slots[10], [0x48]);
        assert_eq!((live.items[0].as_slice(), live.items[4].as_slice()), (&[6][..], &[0x132, 0x4b][..]));
        assert_eq!((live.actions[&action_hash("INPUT_DIVE")].keys.as_slice(), live.camera.as_slice()), (&[0x24a][..], &[0x456][..]));
        assert_eq!(live.chords, [0x132, 0x24a, 0x456]);
    }

    #[test]
    fn mouse_pointing_is_read_live() {
        let live = parse("MousePointing = INPUT_0xBD2044F6, INPUT_FOO ; c
mousepointing = INPUT_BAR
", pad);
        assert_eq!(
            live.pointing,
            [action_hash("INPUT_0xBD2044F6"), action_hash("INPUT_FOO"), action_hash("INPUT_BAR")]
        );
        assert_eq!(live.pointing[0], 0xbd2044f6);
    }

    #[test]
    fn lines_are_read_by_their_kind() {
        let live = parse(
            "MoveUp = W\nCameraView = V\nAxis INPUT_VEH_MOVE_UD = Ctrl, Shift\nINPUT_DUCK = Ctrl @ INPUT_JUMP\nA = none\n",
            pad,
        );
        assert_eq!(live.moves, [vec![u32::from(b'W')], vec![], vec![], vec![]]);
        assert_eq!(live.camera, [u32::from(b'V')]);
        // Shift, Ctrl and Alt are the generic keys: either side holds them.
        assert_eq!(live.axes[&action_hash("INPUT_VEH_MOVE_UD")], (vec![0x11], vec![0x10]));
        assert_eq!(live.actions[&action_hash("INPUT_DUCK")].keys, [0xa2, 0xa3]);
        assert!(live.buttons[&A].is_empty());
    }

    #[test]
    fn scope_zoom_actions_keep_the_wheel_key_but_ignore_their_pad_keys() {
        let live = parse(
            "INPUT_SNIPER_ZOOM_IN_SECONDARY = WheelUp\nINPUT_SNIPER_ZOOM_OUT_SECONDARY = WheelDown\n",
            |_| None,
        );
        let zoom_in = &live.actions[&action_hash("INPUT_SNIPER_ZOOM_IN_SECONDARY")];
        let zoom_out = &live.actions[&action_hash("INPUT_SNIPER_ZOOM_OUT_SECONDARY")];
        assert_eq!(zoom_in.keys, [0x0a]);
        assert_eq!(zoom_out.keys, [0x0b]);
        assert!(zoom_in.blocked);
        assert!(zoom_out.blocked);
    }
}
