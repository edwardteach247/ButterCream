//! The game's controller presets (Settings > Controls): Default, Classic and Left handed. A preset moves actions to
//! other pad buttons, each action on its own (Classic puts Jump on X, Sprint on A, Crouch on the left stick click; Left
//! handed swaps the sticks, triggers, bumpers and stick clicks). The bindings file names buttons as on Default, so a
//! key bound to A would sprint on Classic (issue #3). Each mapping's pad buttons are read back to their Default ones
//! ([`to_default`]) before their keys are looked up, so every key keeps its action on any preset.

use std::collections::HashMap;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// The actions the presets move: Default, Classic and Left handed buttons, from the game's own mappings.
const TABLE: &str = include_str!("control_presets.tsv");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Preset {
    Default = 0,
    Classic = 1,
    LeftHanded = 2,
}

static PRESET: AtomicU8 = AtomicU8::new(Preset::Default as u8);

pub fn current() -> Preset {
    match PRESET.load(Ordering::Relaxed) {
        1 => Preset::Classic,
        2 => Preset::LeftHanded,
        _ => Preset::Default,
    }
}

/// Sets the preset the game is on; `true` when it changed.
pub fn set(preset: Preset) -> bool {
    let was = PRESET.swap(preset as u8, Ordering::Relaxed);
    larp_hle::native::set_left_handed(preset == Preset::LeftHanded);
    was != preset as u8
}

/// A cell: the buttons of each of the action's mappings.
type Cell = Vec<Vec<u32>>;

fn button(name: &str) -> Option<u32> {
    Some(match name {
        "DpadUp" => 0x3000,
        "DpadRight" => 0x3001,
        "DpadDown" => 0x3002,
        "DpadLeft" => 0x3003,
        "Y" => 0x3004,
        "B" => 0x3005,
        "A" => 0x3006,
        "X" => 0x3007,
        "LB" => 0x3008,
        "LT" => 0x3009,
        "LS" => 0x300a,
        "RB" => 0x300b,
        "RT" => 0x300c,
        "RS" => 0x300d,
        "View" => 0x300e,
        "Menu" => 0x300f,
        "LeftX" => 0x3010,
        "LeftY" => 0x3011,
        "RightX" => 0x3012,
        "RightY" => 0x3013,
        _ => return None,
    })
}

fn cell(text: &str) -> Option<Cell> {
    text.split(" | ").map(|m| m.split('+').map(button).collect()).collect()
}

/// By action hash: its cells on Default, Classic, Left handed.
static ROWS: LazyLock<HashMap<u32, [Cell; 3]>> = LazyLock::new(|| parse(TABLE));

fn parse(text: &str) -> HashMap<u32, [Cell; 3]> {
    let mut rows = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let mut cols = line.split('\t');
        let (Some(hash), Some(d), Some(c), Some(l)) = (cols.next(), cols.next(), cols.next(), cols.next()) else { continue };
        let (Ok(hash), Some(d), Some(c), Some(l)) = (u32::from_str_radix(hash, 16), cell(d), cell(c), cell(l)) else { continue };
        rows.insert(hash, [d, c, l]);
    }
    rows
}

/// The button `src` of a mapping of action `hash` on `preset`, as it is on Default. Anything the table does not move
/// stays as it is.
pub fn to_default_on(preset: Preset, hash: u32, src: u32) -> u32 {
    if preset == Preset::Default {
        return src;
    }
    let Some(row) = ROWS.get(&hash) else { return src };
    let now = &row[preset as usize];
    for (i, mapping) in now.iter().enumerate() {
        if let Some(j) = mapping.iter().position(|&b| b == src) {
            return row[0].get(i).and_then(|m| m.get(j)).copied().unwrap_or(src);
        }
    }
    src
}

/// [`to_default_on`] for the preset the game is on.
pub fn to_default(hash: u32, src: u32) -> u32 {
    to_default_on(current(), hash, src)
}

/// Actions that tell the presets apart: Jump (A, X on Classic) and Aim (LT, RT when left handed). Buttons, not a stick:
/// native input puts its own sources in place of a mapping's stick, but a button stays in its set.
pub fn jump_hash() -> u32 {
    crate::native_input::action_hash("INPUT_JUMP")
}

pub fn aim_hash() -> u32 {
    crate::native_input::action_hash("INPUT_AIM")
}

/// The preset, from the sources of a Jump and an Aim mapping (`None`: neither seen, or nothing known in them).
pub fn detect(jump: Option<&[u32]>, aim: Option<&[u32]>) -> Option<Preset> {
    let on = |m: Option<&[u32]>, button: u32| m.is_some_and(|m| m.contains(&button));
    if on(aim, 0x300c) {
        return Some(Preset::LeftHanded);
    }
    if on(jump, 0x3007) {
        return Some(Preset::Classic);
    }
    (on(jump, 0x3006) || on(aim, 0x3009)).then_some(Preset::Default)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(name: &str) -> u32 {
        crate::native_input::action_hash(name)
    }

    #[test]
    fn the_table_reads_whole() {
        let rows = parse(TABLE);
        assert!(rows.len() > 300, "{}", rows.len());
        let lines = TABLE.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).count();
        assert_eq!(rows.len(), lines, "a line did not parse");
        for [d, c, l] in rows.values() {
            let shape = |x: &Cell| x.iter().map(Vec::len).collect::<Vec<_>>();
            assert_eq!(shape(d), shape(c));
            assert_eq!(shape(d), shape(l));
        }
    }

    #[test]
    fn classic_buttons_read_back_to_default_ones() {
        use Preset::Classic;
        assert_eq!(to_default_on(Classic, h("INPUT_JUMP"), 0x3007), 0x3006, "Jump on X is A's");
        assert_eq!(to_default_on(Classic, h("INPUT_SPRINT"), 0x3006), 0x300a, "Sprint on A is LS's");
        assert_eq!(to_default_on(Classic, h("INPUT_DUCK"), 0x300a), 0x3005, "Crouch on LS is B's");
        assert_eq!(to_default_on(Classic, h("INPUT_RELOAD"), 0x3005), 0x3007, "Reload on B is X's");
        assert_eq!(to_default_on(Classic, h("INPUT_ATTACK"), 0x300c), 0x300c, "triggers stay");
        assert_eq!(to_default_on(Classic, h("INPUT_FRONTEND_ACCEPT"), 0x3006), 0x3006, "menus stay");
    }

    #[test]
    fn left_handed_mirrors_back() {
        use Preset::LeftHanded;
        assert_eq!(to_default_on(LeftHanded, h("INPUT_MOVE_LR"), 0x3012), 0x3010);
        assert_eq!(to_default_on(LeftHanded, h("INPUT_LOOK_UD"), 0x3011), 0x3013);
        assert_eq!(to_default_on(LeftHanded, h("INPUT_ATTACK"), 0x3009), 0x300c);
        assert_eq!(to_default_on(LeftHanded, h("INPUT_AIM"), 0x300c), 0x3009);
        assert_eq!(to_default_on(LeftHanded, h("INPUT_SPRINT"), 0x300d), 0x300a);
        assert_eq!(to_default_on(LeftHanded, h("INPUT_COVER"), 0x3008), 0x300b);
        assert_eq!(to_default_on(LeftHanded, h("INPUT_JUMP"), 0x3006), 0x3006);
    }

    #[test]
    fn default_changes_nothing() {
        assert_eq!(to_default_on(Preset::Default, h("INPUT_JUMP"), 0x3007), 0x3007);
    }

    #[test]
    fn presets_told_apart_by_jump_and_aim() {
        assert_eq!(detect(Some(&[0x3006, 0x1020]), Some(&[0x3009])), Some(Preset::Default));
        assert_eq!(detect(Some(&[0x3007]), Some(&[0x3009])), Some(Preset::Classic));
        assert_eq!(detect(Some(&[0x3006]), Some(&[0x300c])), Some(Preset::LeftHanded));
        assert_eq!(detect(None, Some(&[0x300c])), Some(Preset::LeftHanded));
        assert_eq!(detect(None, None), None);
        assert_eq!(detect(Some(&[0x1020]), None), None);
    }

    #[test]
    fn the_preset_tells_jump_and_aim_apart() {
        let row = |name: &str| ROWS.get(&h(name)).cloned().unwrap();
        assert_eq!(row("INPUT_JUMP").map(|c| c[0][0]), [0x3006, 0x3007, 0x3006]);
        assert_eq!(row("INPUT_AIM").map(|c| c[0][0]), [0x3009, 0x3009, 0x300c]);
    }
}
