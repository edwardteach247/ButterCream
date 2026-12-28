//! Keyboard key caps or PlayStation symbols in place of the title's Xbox
//! button pictures.
//!
//! The title draws a control's prompt as an icon of one UI movie, picked by
//! an icon number, and has icons for gamepad controls only. [`key_caps`]
//! redraws that movie: each icon becomes the key that the keyboard's stand-in
//! gamepad binds to the icon's control. [`playstation`] redraws the letters
//! of the buttons as a PlayStation pad's symbols. [`hook`] hands the redrawn
//! movie to the title. The movie is recognised by its structure, and nothing
//! of it is kept here. Prompts do not follow rebinding or a device change,
//! and the title's animated prompts keep their own pictures.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, PoisonError, RwLock};

use larp_core::pad::{
    PadControl, VK_BACK, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_RETURN, VK_RIGHT, VK_TAB, VK_UP,
    fallback_key,
};
use larp_formats::gfx::{
    self, Change, Contour, Depth, Edge, Movie, Placement, Point, ShapeBody, Sprite,
};

#[cfg(windows)]
mod added;
mod font;
#[cfg(windows)]
pub mod hook;
mod mouse;
mod nintendo;
mod playstation;

/// Vector mouse button / wheel icons (`jfmmm/jf-pc-native-controls`, `ch3bastian`/`eitchtee` #2).
pub use mouse::{RED as MOUSE_RED, picture as mouse_picture};

/// Number of distinct button prompt styles.
pub const STYLE_COUNT: usize = 4;
/// Number of distinct live prompt contexts (`OnFoot..=Menu`).
pub const CONTEXT_COUNT: usize = 6;

/// Synthetic virtual keys for mouse-axis right-stick prompt icons (`21..=24, 26..=29, 59`).
pub const VK_MOUSE_AXIS_UP: u8 = 0xF0;
pub const VK_MOUSE_AXIS_DOWN: u8 = 0xF1;
pub const VK_MOUSE_AXIS_LEFT: u8 = 0xF2;
pub const VK_MOUSE_AXIS_RIGHT: u8 = 0xF3;
pub const VK_MOUSE_MOVE: u8 = 0xF4;

/// Active gameplay/UI context selecting contextual PC key-cap prompts.
/// Strict priority order: `Menu > Wheel > Aircraft > Vehicle > LockOn > OnFoot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum PromptContext {
    #[default]
    OnFoot = 0,
    LockOn = 1,
    Vehicle = 2,
    Aircraft = 3,
    Wheel = 4,
    Menu = 5,
}

impl PromptContext {
    pub const ALL: [Self; CONTEXT_COUNT] = [
        Self::OnFoot,
        Self::LockOn,
        Self::Vehicle,
        Self::Aircraft,
        Self::Wheel,
        Self::Menu,
    ];

    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::LockOn,
            2 => Self::Vehicle,
            3 => Self::Aircraft,
            4 => Self::Wheel,
            5 => Self::Menu,
            _ => Self::OnFoot,
        }
    }

    /// Resolves the highest-priority active prompt context using strict precedence:
    /// `Menu > Wheel > Aircraft > Vehicle > LockOn > OnFoot`.
    #[must_use]
    pub const fn resolve(
        menu: bool,
        wheel: bool,
        aircraft: bool,
        vehicle: bool,
        lock_on: bool,
    ) -> Self {
        if menu {
            Self::Menu
        } else if wheel {
            Self::Wheel
        } else if aircraft {
            Self::Aircraft
        } else if vehicle {
            Self::Vehicle
        } else if lock_on {
            Self::LockOn
        } else {
            Self::OnFoot
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OnFoot => "OnFoot",
            Self::LockOn => "LockOn",
            Self::Vehicle => "Vehicle",
            Self::Aircraft => "Aircraft",
            Self::Wheel => "Wheel",
            Self::Menu => "Menu",
        }
    }
}

/// Complete per-control binding snapshot for PC key-cap prompt rendering.
pub type BoundKeyMap = Vec<(PadControl, Vec<u8>)>;

/// What the icon movie's button pictures show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Style {
    /// The title's own Xbox button pictures.
    Xbox = 0,
    /// Key caps of the keys the keyboard's stand-in gamepad binds.
    KeyCaps = 1,
    /// A PlayStation pad's symbols, in the title's own button frames.
    PlayStation = 2,
    /// Nintendo Switch Pro / paired Joy-Con physical button labels (`B/A/Y/X/L/R/ZL/ZR/+/-`).
    Nintendo = 3,
}

impl Style {
    pub const ALL: [Self; STYLE_COUNT] = [Self::Xbox, Self::KeyCaps, Self::PlayStation, Self::Nintendo];

    #[must_use]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::KeyCaps,
            2 => Self::PlayStation,
            3 => Self::Nintendo,
            _ => Self::Xbox,
        }
    }

    #[must_use]
    pub const fn bit(self) -> u8 {
        1 << (self as u8)
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Xbox => "Xbox buttons",
            Self::KeyCaps => "Keyboard key caps",
            Self::PlayStation => "PlayStation symbols",
            Self::Nintendo => "Nintendo Switch labels",
        }
    }
}

/// Whether button prompts follow live controller connect/disconnect or stay fixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptMode {
    /// Automatically switch between Xbox, PlayStation, and Keyboard key caps as controllers plug in or disconnect.
    Auto,
    /// Stay locked to one explicit style (`LARP_PROMPTS=xbox|playstation|keys`).
    Fixed(Style),
}

/// An offset from an image's base to an 8-byte pointer.
#[derive(Debug, Clone, Copy)]
pub struct PointerOffset(pub u32);

/// An offset from an image's base to a function's first instruction.
#[derive(Debug, Clone, Copy)]
pub struct CodeOffset(pub u32);

/// Checked offsets enabling zero-detour live Scaleform icon switching on already-visible
/// and newly-created UI nodes when controllers connect or disconnect mid-game.
#[derive(Debug, Clone, Copy)]
pub struct LiveSwapOffsets {
    /// `SWF_TagLoaderTable[32]` (`DefineShape3`) function pointer slot.
    pub define_shape_3_loader: PointerOffset,
    /// `SwfShapeCharacterDef` vtable slot `+0x38` (`GetBoundsLocal`).
    pub swf_shape_get_bounds_local: PointerOffset,
    /// `TreeShape::NodeData` vtable slot `+0x28` (`UpdateCache`).
    pub tree_shape_update_cache: PointerOffset,
    /// `Renderer2DImpl::RenderNotify` vtable `+0x18` (`EntryChanges`) slots.
    pub renderer_entry_changes: [PointerOffset; 3],
    /// `Renderer2DImpl` primary vtable `+0x98` (`GetContextNotify`) slots.
    pub renderer_get_context_notify: [PointerOffset; 3],
    /// `TreeNode::GetReadOnlyData(TreeNode*) -> NodeData*`.
    pub tree_node_get_read_only_data: CodeOffset,
    /// `Renderer2DImpl::EntryDestroy(RenderNotify*, TreeNode*)`.
    pub entry_destroy: CodeOffset,
    /// `TreeCacheRoot::AddToUpdate(TreeCacheRoot*, TreeCacheNode*, u32)`.
    pub tree_cache_root_add_to_update: CodeOffset,
    /// `TreeCacheRoot::SortUpdateList(TreeCacheRoot*)`.
    pub tree_cache_root_sort_updates: CodeOffset,
    /// `TreeCacheRoot::UpdateTreeData(TreeCacheRoot*, Renderer2DImpl*)`.
    pub tree_cache_root_update_tree_data: CodeOffset,
    /// `TreeCacheContainer` vtable RVA.
    pub vtable_tree_cache_container: u32,
    /// `TreeCacheRoot` vtable RVA.
    pub vtable_tree_cache_root: u32,
    /// `TreeCacheShapeLayer` (single-layer) vtable RVA.
    pub vtable_tree_cache_shape_layer: u32,
    /// `TreeCacheShape` (multi-layer) vtable RVA.
    pub vtable_tree_cache_shape: u32,
}

/// Where a build keeps what the hook needs.
#[derive(Debug, Clone, Copy)]
pub struct HookOffsets {
    /// The pointer through which the UI runtime calls the function that
    /// builds a movie's address from a request.
    pub movie_address_builder: PointerOffset,
    /// The function that assigns C text to a UI runtime string.
    pub string_assign: CodeOffset,
    /// Optional offsets for live mid-game Scaleform icon switching.
    pub live: Option<LiveSwapOffsets>,
}

/// The icon numbers and the gamepad controls each one pictures: the
/// numbers in the class names of the icon movie's sprites (Series 1.0.2.1),
/// matched to the pictures the title's own icons show.
const ICONS: &[(u32, &[PadControl])] = {
    use PadControl as C;
    const LEFT: &[PadControl] = &[
        C::LeftStickUp,
        C::LeftStickLeft,
        C::LeftStickDown,
        C::LeftStickRight,
    ];
    const RIGHT: &[PadControl] = &[
        C::RightStickUp,
        C::RightStickLeft,
        C::RightStickDown,
        C::RightStickRight,
    ];
    const PAD: &[PadControl] = &[C::Up, C::Down, C::Left, C::Right];
    &[
        (4, &[C::Up]),
        (5, &[C::Down]),
        (6, &[C::Left]),
        (7, &[C::Right]),
        (8, PAD),
        (9, PAD),
        (10, &[C::Up, C::Down]),
        (11, &[C::Left, C::Right]),
        (12, &[C::LeftStickUp]),
        (13, &[C::LeftStickDown]),
        (14, &[C::LeftStickLeft]),
        (15, &[C::LeftStickRight]),
        (16, &[C::LeftStick]),
        (17, LEFT),
        (18, &[C::LeftStickUp, C::LeftStickDown]),
        (19, &[C::LeftStickLeft, C::LeftStickRight]),
        (20, LEFT),
        (21, &[C::RightStickUp]),
        (22, &[C::RightStickDown]),
        (23, &[C::RightStickLeft]),
        (24, &[C::RightStickRight]),
        (25, &[C::RightStick]),
        (26, RIGHT),
        (27, &[C::RightStickUp, C::RightStickDown]),
        (28, &[C::RightStickLeft, C::RightStickRight]),
        (29, RIGHT),
        (30, &[C::A]),
        (31, &[C::B]),
        (32, &[C::X]),
        (33, &[C::Y]),
        (34, &[C::LeftShoulder]),
        (35, &[C::LeftTrigger]),
        (36, &[C::RightShoulder]),
        (37, &[C::RightTrigger]),
        (38, &[C::Menu]),
        (39, &[C::View]),
        (58, LEFT),
        (59, RIGHT),
    ]
};

/// A movie with fewer icons than this is not the icon movie.
const FEWEST_ICONS: usize = 20;
/// Controls whose icons the icon movie has besides.
const FACE_BUTTONS: [PadControl; 4] = [PadControl::A, PadControl::B, PadControl::X, PadControl::Y];

/// One icon cell: 64 pixels of 20 twips, the size of the title's own icon
/// pictures (Series 1.0.2.1).
pub const CELL_TWIPS: i32 = 1280;
/// The cap's distance from the cell's edge and its corner radius.
const CAP_MARGIN_TWIPS: i32 = 50;
const CAP_RADIUS_TWIPS: i32 = 220;
/// The label's distance from the cell's edge.
const LABEL_MARGIN_TWIPS: i32 = 250;
/// The tallest a row of a label is drawn: half the cell, so that a letter
/// and a sign of one key are drawn the same height.
const TALLEST_ROW_TWIPS: f64 = 640.0;
/// The distance between a label's two rows, in ems.
const ROW_EMS: f64 = 1.05;

const WHITE: [u8; 4] = [0xFF; 4];
const BLACK: [u8; 4] = [0, 0, 0, 0xFF];

/// A position in ems, x right; y up from the baseline in a glyph, down from
/// the first row's baseline once placed in a label.
pub(crate) type EmPoint = [f64; 2];

/// A character's outline, outer contours clockwise, and how far the pen
/// moves after it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Glyph {
    pub(crate) contours: Vec<Contour<EmPoint>>,
    pub(crate) advance_ems: f64,
}

/// Virtual key code used by `jf-pc-native-controls` for moving the mouse.
pub const MOUSE_CAP: u8 = 0x0E;

/// Whether the icon movie gets an added sprite for every key (`0x100 + vk`) for native per-action rebinding.
static EVERY_KEY: AtomicBool = AtomicBool::new(false);
/// Whether the last built movie actually got the added per-key sprites.
static ADDED: AtomicBool = AtomicBool::new(false);
/// Separate "down" key shown in multi-D-pad icons when native input splits minimap from lists.
static PAIRED_DOWN: OnceLock<u8> = OnceLock::new();
/// Number base for added per-key sprites (`0x100 + virtual_key`), above all title icon numbers.
const ADDED_FROM: u32 = 0x100;

/// Requests that the key-cap movie include an icon sprite for every labelled virtual key.
pub fn add_icons_for_every_key() {
    EVERY_KEY.store(true, Ordering::Relaxed);
}

/// Sets the key shown for "down" inside multi-D-pad icons (lists / choices) before hook installation.
pub fn use_paired_down(key: u8) {
    let _ = PAIRED_DOWN.set(key);
}

/// Returns the added sprite number for `virtual_key` (or an existing single-control icon).
pub fn icon_for_key(virtual_key: u8) -> Option<u32> {
    match key_label(virtual_key) {
        Some(_) if ADDED.load(Ordering::Relaxed) => Some(ADDED_FROM + u32::from(virtual_key)),
        _ => icon_showing(virtual_key),
    }
}

/// Returns an existing single-control icon whose cap currently displays `virtual_key`.
pub fn icon_showing(virtual_key: u8) -> Option<u32> {
    let wanted = key_label(virtual_key)?;
    let bound = BOUND_KEYS.read().unwrap_or_else(PoisonError::into_inner).base.clone();
    ICONS
        .iter()
        .filter(|(_, controls)| controls.len() == 1)
        .find(|(_, controls)| labels_for(bound.as_deref(), controls).is_some_and(|l| l == [wanted]))
        .map(|&(number, _)| number)
}

/// Returns the added icon number when a single-control icon's binding moved away from the baked movie.
pub fn moved_icon(number: u32, now: &[(PadControl, Vec<u8>)]) -> Option<u32> {
    if !ADDED.load(Ordering::Relaxed) {
        return None;
    }
    let &[control] = controls(number)? else { return None };
    let first = |keys: &[(PadControl, Vec<u8>)]| {
        keys.iter()
            .filter(|(bound_to, _)| *bound_to == control)
            .flat_map(|(_, keys)| keys)
            .copied()
            .find(|&key| key_label(key).is_some())
    };
    let drawn = BOUND_KEYS.read().unwrap_or_else(PoisonError::into_inner).base.clone()?;
    let key = first(now)?;
    (first(&drawn) != Some(key)).then_some(ADDED_FROM + u32::from(key))
}

fn paired(
    keys: &[(PadControl, Vec<u8>)],
    controls: &[PadControl],
    down: Option<u8>,
) -> Option<Vec<(PadControl, Vec<u8>)>> {
    let down = down.filter(|_| controls.len() > 1 && controls.contains(&PadControl::Down))?;
    let mut keys: Vec<_> = keys.iter().filter(|k| k.0 != PadControl::Down).cloned().collect();
    keys.push((PadControl::Down, vec![down]));
    Some(keys)
}

/// What a key cap shows for a virtual key; `None` for a key without one.
/// Mouse buttons (virtual keys 1, 2, 4, 5 and 6) and the modifiers are there
/// for the mouse and keyboard bindings ([`use_bound_keys`]); the stand-in
/// pad binds none of them.
fn key_label(virtual_key: u8) -> Option<&'static str> {
    if EVERY_KEY.load(Ordering::Relaxed) {
        match virtual_key {
            0x0A => return Some("Wh\u{2191}"),
            0x0B => return Some("Wh\u{2193}"),
            MOUSE_CAP => return Some("Mouse"),
            _ => {}
        }
    }
    const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const DIGITS: &str = "0123456789";
    Some(match virtual_key {
        0x01 => "LMB",
        0x02 => "RMB",
        0x04 => "MMB",
        0x05 => "M4",
        0x06 => "M5",
        0x0E => "MWU",
        0x0F => "MWD",
        VK_BACK => "\u{232B}",
        VK_TAB => "Tab",
        VK_RETURN => "\u{21B5}",
        0x10 | 0xA0 | 0xA1 => "Shift",
        0x11 | 0xA2 | 0xA3 => "Ctrl",
        0x12 | 0xA4 | 0xA5 => "Alt",
        0x14 => "Caps",
        VK_ESCAPE => "Esc",
        0x20 => "Space",
        0x21 => "PgUp",
        0x22 => "PgDn",
        0x23 => "End",
        0x24 => "Home",
        VK_LEFT => "\u{2190}",
        VK_UP => "\u{2191}",
        VK_RIGHT => "\u{2192}",
        VK_DOWN => "\u{2193}",
        0x2D => "Ins",
        0x2E => "Del",
        0x70 => "F1",
        0x71 => "F2",
        0x72 => "F3",
        0x73 => "F4",
        0x74 => "F5",
        0x75 => "F6",
        0x76 => "F7",
        0x77 => "F8",
        0x78 => "F9",
        0x79 => "F10",
        0x7A => "F11",
        0x7B => "F12",
        0x60 => "N0",
        0x61 => "N1",
        0x62 => "N2",
        0x63 => "N3",
        0x64 => "N4",
        0x65 => "N5",
        0x66 => "N6",
        0x67 => "N7",
        0x68 => "N8",
        0x69 => "N9",
        0x6A => "N*",
        0x6B => "N+",
        0x6C => "N,",
        0x6D => "N-",
        0x6E => "N.",
        0x6F => "N/",
        0x90 => "NumLk",
        0x91 => "ScrLk",
        0xBA => ";",
        0xBB => "=",
        0xBC => ",",
        0xBD => "-",
        0xBE => ".",
        0xBF => "/",
        0xC0 => "`",
        0xDB => "[",
        0xDC => "\\",
        0xDD => "]",
        0xDE => "'",
        0xE2 => "<",
        VK_MOUSE_AXIS_UP => "M\u{2191}",
        VK_MOUSE_AXIS_DOWN => "M\u{2193}",
        VK_MOUSE_AXIS_LEFT => "M\u{2190}",
        VK_MOUSE_AXIS_RIGHT => "M\u{2192}",
        VK_MOUSE_MOVE => "Mouse",
        b'0'..=b'9' => {
            let at = usize::from(virtual_key - b'0');
            DIGITS.get(at..=at)?
        }
        b'A'..=b'Z' => {
            // As the player's keyboard prints it ([`use_printed_letters`]).
            let letter = PRINTED.get().map_or(virtual_key, |p| p[usize::from(virtual_key - b'A')]);
            let at = usize::from(letter.wrapping_sub(b'A'));
            LETTERS.get(at..=at)?
        }
        _ => return None,
    })
}

/// The letter the player's keyboard prints where the US layout has each of A to Z, for
/// the letters read by their place (`larp_core::pad::LETTER_POSITIONS`): on AZERTY the
/// prompt for forward shows Z, the key pressed, not W. Unset: the US letters.
static PRINTED: OnceLock<[u8; 26]> = OnceLock::new();

/// Has the prompts name letters as `printed` gives them (`gameinput::printed_letters`).
/// Called before the hook is placed; `false` when given already.
pub fn use_printed_letters(printed: [u8; 26]) -> bool {
    PRINTED.set(printed).is_ok()
}

/// Mutable binding table supporting both legacy one-shot [`use_bound_keys`]
/// and live `F10` rebind `keys_rev` updates across all 6 [`PromptContext`]s.
struct BoundKeyStore {
    locked_once: bool,
    keys_rev: u64,
    base: Option<BoundKeyMap>,
    per_context: [Option<BoundKeyMap>; CONTEXT_COUNT],
}

impl BoundKeyStore {
    const fn new() -> Self {
        Self {
            locked_once: false,
            keys_rev: 0,
            base: None,
            per_context: [const { None }; CONTEXT_COUNT],
        }
    }

    fn set_base(&mut self, keys: BoundKeyMap) -> u64 {
        self.keys_rev = self.keys_rev.wrapping_add(1);
        self.base = Some(keys);
        self.keys_rev
    }

    fn set_context(&mut self, context: PromptContext, keys: BoundKeyMap) -> u64 {
        self.keys_rev = self.keys_rev.wrapping_add(1);
        self.per_context[context as usize] = Some(keys);
        self.keys_rev
    }

    fn snapshot_for(&self, context: PromptContext) -> Option<BoundKeyMap> {
        self.per_context[context as usize]
            .as_ref()
            .or(self.base.as_ref())
            .cloned()
    }
}

/// The keys F10's MOUSE AND KEYBOARD binds to each control (`controls.ini`),
/// refreshed live via [`update_bound_keys`] / [`update_context_bound_keys`].
static BOUND_KEYS: RwLock<BoundKeyStore> = RwLock::new(BoundKeyStore::new());

/// Has the prompts show `keys` (each control's keys, first choice first)
/// instead of the stand-in pad's. Preserves one-shot semantics (`false` when
/// called again); live `F10` rebinds should use [`update_bound_keys`].
pub fn use_bound_keys(keys: BoundKeyMap) -> bool {
    let mut store = BOUND_KEYS.write().unwrap_or_else(PoisonError::into_inner);
    if store.locked_once {
        return false;
    }
    store.locked_once = true;
    store.set_base(keys);
    true
}

/// Replaces the base PC key bindings and bumps `keys_rev` for live `F10` rebind rebuilds.
pub fn update_bound_keys(keys: BoundKeyMap) -> u64 {
    let mut store = BOUND_KEYS.write().unwrap_or_else(PoisonError::into_inner);
    store.set_base(keys)
}

/// Replaces the bindings for one [`PromptContext`] and bumps `keys_rev`.
pub fn update_context_bound_keys(context: PromptContext, keys: BoundKeyMap) -> u64 {
    let mut store = BOUND_KEYS.write().unwrap_or_else(PoisonError::into_inner);
    store.set_context(context, keys)
}

/// Current binding revision incremented on every live `F10` rebind or context binding update.
#[must_use]
pub fn keys_rev() -> u64 {
    BOUND_KEYS
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .keys_rev
}

fn bound_keys_snapshot(context: PromptContext) -> Option<BoundKeyMap> {
    BOUND_KEYS
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .snapshot_for(context)
}

/// Synthetic mouse-axis fallback VK for a right-stick direction control so all
/// 38/38 PC prompt icons (including `21..=24, 26..=29, 59`) receive crisp labels
/// when bound keys leave the mouse-driven right stick unbound.
const fn synthetic_mouse_axis_vk(control: PadControl) -> Option<u8> {
    match control {
        PadControl::RightStickUp => Some(VK_MOUSE_AXIS_UP),
        PadControl::RightStickDown => Some(VK_MOUSE_AXIS_DOWN),
        PadControl::RightStickLeft => Some(VK_MOUSE_AXIS_LEFT),
        PadControl::RightStickRight => Some(VK_MOUSE_AXIS_RIGHT),
        _ => None,
    }
}

/// Returns a PC prompt binding map with synthetic mouse-axis VKs filled in for
/// any unbound right-stick direction (`21..=24, 26..=29, 59`).
#[must_use]
pub fn pc_bound_keys_with_mouse_axes(base: &[(PadControl, Vec<u8>)]) -> BoundKeyMap {
    let mut out = base.to_vec();
    for control in [
        PadControl::RightStickUp,
        PadControl::RightStickDown,
        PadControl::RightStickLeft,
        PadControl::RightStickRight,
    ] {
        let has_label = out
            .iter()
            .filter(|(c, _)| *c == control)
            .flat_map(|(_, keys)| keys)
            .any(|&vk| key_label(vk).is_some());
        if !has_label
            && let Some(vk) = synthetic_mouse_axis_vk(control)
        {
            out.push((control, vec![vk]));
        }
    }
    out
}

#[cfg(test)]
fn input_labels(controls: &[PadControl]) -> Option<Vec<&'static str>> {
    let snap = bound_keys_snapshot(PromptContext::OnFoot);
    labels_for(snap.as_deref(), controls)
}

/// Resolves PC sprite labels for `controls`: when bound keys are supplied,
/// unbound right-stick directions fall back to synthetic mouse-axis VKs
/// (`VK_MOUSE_AXIS_*`) so all 38/38 PC prompt sprites render; when `bound` is
/// `None`, falls back to the stand-in pad's keys.
fn labels_for_pc(
    bound: Option<&[(PadControl, Vec<u8>)]>,
    controls: &[PadControl],
) -> Option<Vec<&'static str>> {
    let Some(bound) = bound else {
        return labels_for(None, controls);
    };
    controls
        .iter()
        .map(|&control| {
            bound
                .iter()
                .filter(|(bound_to, _)| *bound_to == control)
                .flat_map(|(_, keys)| keys)
                .find_map(|&key| key_label(key))
                .or_else(|| synthetic_mouse_axis_vk(control).and_then(key_label))
        })
        .collect()
}

/// [`input_labels`] with the bound keys given: with them, a control shows
/// the first of its keys that has a label; without, the stand-in pad's key.
fn find_shape_tag_locations(movie: &[u8]) -> HashMap<u16, gfx::ShapeTagLocation> {
    let mut map = HashMap::new();
    let Some(&fb) = movie.get(8) else { return map };
    let field_bits = usize::from(fb >> 3);
    let mut at = 8 + (5 + 4 * field_bits).div_ceil(8) + 4;
    while at + 2 <= movie.len() {
        let head = u16::from_le_bytes([movie[at], movie[at + 1]]);
        let code = head >> 6;
        let (data, len) = match head & 0x3F {
            0x3F => {
                if at + 6 > movie.len() {
                    break;
                }
                let l = u32::from_le_bytes([movie[at + 2], movie[at + 3], movie[at + 4], movie[at + 5]]) as usize;
                (at + 6, l)
            }
            s => (at + 2, usize::from(s)),
        };
        if data.saturating_add(len) > movie.len() {
            break;
        }
        if code == 32 && len >= 2 {
            let id = u16::from_le_bytes([movie[data], movie[data + 1]]);
            map.insert(
                id,
                gfx::ShapeTagLocation {
                    id,
                    tag_offset: at as i32,
                    tag_length: len as i32,
                    tag_data_offset: data as i32,
                },
            );
        }
        if code == 0 {
            break;
        }
        at = data + len;
    }
    map
}

fn labels_for(
    bound: Option<&[(PadControl, Vec<u8>)]>,
    controls: &[PadControl],
) -> Option<Vec<&'static str>> {
    let pair = bound.and_then(|b| paired(b, controls, PAIRED_DOWN.get().copied()));
    let bound = pair.as_deref().or(bound);
    controls
        .iter()
        .map(|&control| match bound {
            Some(bound) => bound
                .iter()
                .filter(|(bound_to, _)| *bound_to == control)
                .flat_map(|(_, keys)| keys)
                .find_map(|&key| key_label(key)),
            None => key_label(fallback_key(control)),
        })
        .collect()
}

/// The key cap: a rounded square, clockwise.
fn cap() -> Contour {
    let (low, high) = (CAP_MARGIN_TWIPS, CELL_TWIPS - CAP_MARGIN_TWIPS);
    let (near, far) = (low + CAP_RADIUS_TWIPS, high - CAP_RADIUS_TWIPS);
    let point = |x, y| Point { x, y };
    let corner = |cx, cy, x, y| Edge::Curve {
        control: point(cx, cy),
        to: point(x, y),
    };
    Contour {
        start: point(near, low),
        edges: vec![
            Edge::Line(point(far, low)),
            corner(high, low, high, near),
            Edge::Line(point(high, far)),
            corner(high, high, far, high),
            Edge::Line(point(near, high)),
            corner(low, high, low, far),
            Edge::Line(point(low, near)),
            corner(low, low, near, low),
        ],
    }
}

/// The labels of `keys` placed in the cell, from `glyphs`: in one row, or
/// in two rows of two keys for four. `None` when a character has no glyph.
fn label(keys: &[&str], glyphs: &HashMap<char, Glyph>) -> Option<Vec<Contour>> {
    let rows: Vec<String> = if keys.len() == 4 {
        keys.chunks(2).map(<[&str]>::concat).collect()
    } else {
        vec![keys.concat()]
    };
    // Each row's contours, x from the row's start, y down from the first
    // row's baseline.
    let mut placed: Vec<Vec<Contour<EmPoint>>> = Vec::new();
    let mut down = 0.0;
    for row in rows {
        let mut contours = Vec::new();
        let mut pen = 0.0;
        for character in row.chars() {
            let glyph = glyphs.get(&character)?;
            let place = |[x, y]: EmPoint| [x + pen, down - y];
            contours.extend(glyph.contours.iter().map(|contour| contour.map(place)));
            pen += glyph.advance_ems;
        }
        placed.push(contours);
        down += ROW_EMS;
    }
    let extent = |contours: &[Contour<EmPoint>], axis: usize| {
        contours
            .iter()
            .flat_map(Contour::points)
            .fold((f64::MAX, f64::MIN), |(low, high), point| {
                (low.min(point[axis]), high.max(point[axis]))
            })
    };
    let widths: Vec<(f64, f64)> = placed.iter().map(|row| extent(row, 0)).collect();
    let heights: Vec<(f64, f64)> = placed.iter().map(|row| extent(row, 1)).collect();
    let widest = widths
        .iter()
        .map(|(low, high)| high - low)
        .fold(0.0, f64::max);
    let tallest_row = heights
        .iter()
        .map(|(low, high)| high - low)
        .fold(0.0, f64::max);
    let (top, bottom) = heights
        .iter()
        .fold((f64::MAX, f64::MIN), |(low, high), &(a, b)| {
            (low.min(a), high.max(b))
        });
    if !(widest > 0.0 && tallest_row > 0.0) {
        return None;
    }
    let room = f64::from(CELL_TWIPS - 2 * LABEL_MARGIN_TWIPS);
    let scale = (room / widest)
        .min(room / (bottom - top))
        .min(TALLEST_ROW_TWIPS / tallest_row);
    let middle = f64::from(CELL_TWIPS) / 2.0;
    let mut contours = Vec::new();
    for (row, (low, high)) in placed.iter().zip(&widths) {
        // Inside the cell by construction, so the conversion keeps the value.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a position inside one icon cell"
        )]
        let twips = |[x, y]: EmPoint| Point {
            x: (middle + (x - (low + high) / 2.0) * scale).round() as i32,
            y: (middle + (y - (top + bottom) / 2.0) * scale).round() as i32,
        };
        contours.extend(row.iter().map(|contour| contour.map(twips)));
    }
    Some(contours)
}

/// The icon number a class name ends in, after its last `_`.
fn icon_number(name: &[u8]) -> Option<u32> {
    let digits = name.get(name.iter().rposition(|&byte| byte == b'_')? + 1..)?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// The shapes a sprite places, back to front, when it is one still frame of
/// placements; `None` when it changes over time or masks.
fn still_shapes(sprite: &Sprite) -> Option<Vec<u16>> {
    let mut placed: Vec<(Depth, u16)> = sprite
        .placements
        .iter()
        .map(|placement| match placement.change {
            Change::Place(character) if placement.frame == 0 => Some((placement.depth, character)),
            Change::Place(_)
            | Change::Mask(_)
            | Change::Replace(_)
            | Change::Modify
            | Change::Remove
            | Change::Unread => None,
        })
        .collect::<Option<_>>()?;
    placed.sort_unstable();
    if placed.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return None;
    }
    Some(placed.into_iter().map(|(_, shape)| shape).collect())
}

/// The controls an icon number pictures.
fn controls(number: u32) -> Option<&'static [PadControl]> {
    ICONS
        .iter()
        .find(|(known, _)| *known == number)
        .map(|(_, controls)| *controls)
}

/// How many times each character is placed, anywhere in a movie. `None`
/// when a placement does not say what it places.
fn uses(sprites: &[Sprite], timeline: &[Placement]) -> Option<HashMap<u16, u32>> {
    let mut uses = HashMap::new();
    let placements = sprites
        .iter()
        .flat_map(|sprite| &sprite.placements)
        .chain(timeline);
    for placement in placements {
        match placement.change {
            Change::Place(character) | Change::Mask(character) | Change::Replace(character) => {
                *uses.entry(character).or_insert(0) += 1;
            }
            Change::Modify | Change::Remove => {}
            Change::Unread => return None,
        }
    }
    Some(uses)
}

/// Why a movie was not redrawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// It is not the icon movie.
    NotIconMovie,
    /// It is the icon movie, but it places something this module cannot read.
    Unreadable,
    /// It is the icon movie, but no icon of it could be drawn: a glyph is
    /// missing, or a shape is drawn elsewhere too.
    NothingDrawn,
}

/// The icon movie, read: the movie, and each icon that may be drawn anew,
/// as its number and its shapes back to front. An icon is left out when a
/// shape of it is drawn elsewhere too, or is not one shape this module
/// writes.
struct Icons<'a> {
    movie: Movie<'a>,
    icons: Vec<(u32, Vec<u16>)>,
}

/// Reads `movie` as the icon movie.
fn read_icons(movie: &[u8]) -> Result<Icons<'_>, Refusal> {
    let movie = Movie::parse(movie).ok_or(Refusal::NotIconMovie)?;
    // The class table first: it alone tells most movies apart. The first
    // class of each known number names that icon's sprite.
    let mut numbers = HashSet::new();
    let mut wanted: HashMap<u16, u32> = HashMap::new();
    for (sprite, name) in movie.classes().ok_or(Refusal::NotIconMovie)? {
        let Some(number) = icon_number(name).filter(|&n| controls(n).is_some()) else {
            continue;
        };
        if numbers.insert(number) {
            wanted.entry(sprite).or_insert(number);
        }
    }
    let has_icon = |button: PadControl| {
        ICONS
            .iter()
            .any(|&(number, controls)| controls == [button] && numbers.contains(&number))
    };
    if numbers.len() < FEWEST_ICONS || !FACE_BUTTONS.into_iter().all(has_icon) {
        return Err(Refusal::NotIconMovie);
    }
    if movie.defines_buttons() {
        return Err(Refusal::Unreadable);
    }
    let sprites = movie.sprites().ok_or(Refusal::Unreadable)?;
    let timeline = movie.timeline().ok_or(Refusal::Unreadable)?;
    let uses = uses(&sprites, &timeline).ok_or(Refusal::Unreadable)?;
    let mut icons: Vec<(u32, Vec<u16>)> = sprites
        .iter()
        .filter_map(|sprite| Some((wanted.remove(&sprite.id)?, still_shapes(sprite)?)))
        .collect();
    if icons.iter().filter(|(_, shapes)| shapes.len() >= 2).count() < FEWEST_ICONS {
        return Err(Refusal::NotIconMovie);
    }
    let definitions = movie.shape_counts();
    icons.retain(|(_, shapes)| {
        shapes
            .iter()
            .all(|shape| uses.get(shape) == Some(&1) && definitions.get(shape) == Some(&1))
    });
    Ok(Icons { movie, icons })
}

/// Replacement `DefineShape3` bodies for keyboard key caps using `bound`
/// (or the stand-in pad when `None`). With bound keys active, right-stick
/// icons `21..=24, 26..=29, 59` resolve via synthetic mouse-axis VKs so all
/// 38/38 PC prompt sprites render.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws key caps")
)]
fn drawing(keys: &[&str], glyphs: &HashMap<char, Glyph>) -> Option<([Vec<Contour>; 2], [u8; 4])> {
    if let [key] = keys {
        let alias = match *key {
            "MWU" => "Wh\u{2191}",
            "MWD" => "Wh\u{2193}",
            other => other,
        };
        if let Some(picture) = mouse::picture(alias) {
            return Some((picture, mouse::RED));
        }
    }
    Some(([vec![cap()], label(keys, glyphs)?], BLACK))
}

fn add_key_icons(movie: &[u8], glyphs: &HashMap<char, Glyph>) -> Result<Vec<u8>, &'static str> {
    let icons: Vec<added::NewIcon> = (1..=0xFEu8)
        .filter_map(|key| {
            let number = ADDED_FROM + u32::from(key);
            let ([cap, label], colour) = drawing(&[key_label(key)?], glyphs)?;
            Some(added::NewIcon { number, cap, label, colour })
        })
        .collect();
    added::add_icons(movie, &icons).map(|(movie, _)| movie)
}

fn key_caps_bodies_for(
    icons: &[(u32, Vec<u16>)],
    bound: Option<&[(PadControl, Vec<u8>)]>,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<ShapeBody>, Refusal> {
    // The font is asked for each character once.
    let mut asked = HashSet::new();
    let mut glyphs: HashMap<char, Glyph> = HashMap::new();
    for character in icons
        .iter()
        .filter_map(|&(number, _)| labels_for_pc(bound, controls(number)?))
        .flatten()
        .flat_map(str::chars)
    {
        if asked.insert(character)
            && let Some(found) = glyph(character)
        {
            glyphs.insert(character, found);
        }
    }
    if EVERY_KEY.load(Ordering::Relaxed) {
        for character in (1..=0xFEu8).filter_map(key_label).flat_map(str::chars) {
            if asked.insert(character)
                && let Some(found) = glyph(character)
            {
                glyphs.insert(character, found);
            }
        }
    }
    let mut bodies: Vec<ShapeBody> = Vec::new();
    for (number, shapes) in icons {
        // The back shape becomes the cap, the next one the label, and any
        // further ones nothing.
        let [back, front, rest @ ..] = shapes.as_slice() else {
            continue;
        };
        let Some(keys) = controls(*number).and_then(|c| labels_for_pc(bound, c)) else {
            continue;
        };
        let Some(([cap_contours, label_contours], colour)) = drawing(&keys, &glyphs) else {
            continue;
        };
        let Some(label) = gfx::shape(*front, colour, &label_contours) else {
            continue;
        };
        // Fill style 0, as the title's own shapes have it: with the cap's
        // colour as style 1, the first screen stayed black in one run.
        bodies.push(gfx::shape(*back, WHITE, &cap_contours).ok_or(Refusal::Unreadable)?);
        bodies.push(label);
        for &shape in rest {
            bodies.push(gfx::shape(shape, BLACK, &[]).ok_or(Refusal::Unreadable)?);
        }
    }
    if bodies.is_empty() {
        return Err(Refusal::NothingDrawn);
    }
    Ok(bodies)
}

#[cfg(test)]
fn key_caps_bodies(
    icons: &[(u32, Vec<u16>)],
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<ShapeBody>, Refusal> {
    let snap = bound_keys_snapshot(PromptContext::OnFoot);
    key_caps_bodies_for(icons, snap.as_deref(), glyph)
}

/// `movie` with each known icon drawn as a key cap, labelled with `glyph`'s
/// outlines.
#[cfg(test)]
pub(crate) fn key_caps(
    movie: &[u8],
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<u8>, Refusal> {
    let Icons { movie, icons } = read_icons(movie)?;
    let bodies = key_caps_bodies(&icons, glyph)?;
    movie.replace_shapes(&bodies).ok_or(Refusal::Unreadable)
}

/// `movie` with each known icon drawn as a key cap using explicit `bound` keys
/// (filling synthetic mouse-axis labels for unbound right-stick icons).
#[cfg(test)]
pub(crate) fn key_caps_with_bound(
    movie: &[u8],
    bound: Option<&[(PadControl, Vec<u8>)]>,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<u8>, Refusal> {
    let Icons { movie, icons } = read_icons(movie)?;
    let bodies = key_caps_bodies_for(&icons, bound, glyph)?;
    movie.replace_shapes(&bodies).ok_or(Refusal::Unreadable)
}

/// Metadata identifying one `DefineShape3` tag inside a [`MultiStyleMovie`] so
/// the live hook can capture its Scaleform `SwfShapeCharacterDef` / `ShapeMeshProvider`
/// as Scaleform parses it natively.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook builds multi-style movies")
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LiveTagSpec {
    pub(crate) shape_id: u16,
    pub(crate) tag_offset: i32,
    pub(crate) tag_length: i32,
    pub(crate) tag_data_offset: i32,
    pub(crate) group_idx: u16,
    /// `true` for the icon movie's real live shape id; `false` for auxiliary variant shapes.
    pub(crate) is_live: bool,
    /// Bitmask of [`Style::bit`] values that share this parsed `ShapeMeshProvider`.
    pub(crate) styles_mask: u8,
}

/// A synthesized icon movie carrying the `initial` style on the movie's real
/// shape ids plus auxiliary `DefineShape3` tags for the other styles so
/// Scaleform's own loader builds immutable `ShapeMeshProvider`s for all three
/// styles (`Xbox`, `KeyCaps`, `PlayStation`).
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook builds multi-style movies")
)]
pub(crate) struct MultiStyleMovie {
    pub(crate) bytes: Vec<u8>,
    pub(crate) group_count: usize,
    pub(crate) tags: Vec<LiveTagSpec>,
}

/// Builds a single icon movie containing all four button prompt styles
/// (`Xbox`, `KeyCaps`, `PlayStation`, `Nintendo`) using `context`'s live PC
/// bindings with `initial` active on the real shape ids.
#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook builds multi-style movies")
)]
pub(crate) fn build_multi_style_for_context(
    original: &[u8],
    initial: Style,
    context: PromptContext,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<MultiStyleMovie, Refusal> {
    let Icons { movie, icons } = read_icons(original)?;
    let bound = bound_keys_snapshot(context);
    let kb_map: HashMap<u16, ShapeBody> = match key_caps_bodies_for(&icons, bound.as_deref(), glyph) {
        Ok(bodies) => bodies.into_iter().map(|b| (b.id(), b)).collect(),
        Err(Refusal::NothingDrawn) => HashMap::new(),
        Err(other) => return Err(other),
    };
    let ps_map: HashMap<u16, ShapeBody> = match playstation::bodies(&movie, &icons, glyph) {
        Ok(bodies) => bodies.into_iter().map(|b| (b.id(), b)).collect(),
        Err(Refusal::NothingDrawn) => HashMap::new(),
        Err(other) => return Err(other),
    };
    let nin_map: HashMap<u16, ShapeBody> = match nintendo::bodies(&movie, &icons, glyph) {
        Ok(bodies) => bodies.into_iter().map(|b| (b.id(), b)).collect(),
        Err(Refusal::NothingDrawn) => HashMap::new(),
        Err(other) => return Err(other),
    };
    if kb_map.is_empty() && ps_map.is_empty() && nin_map.is_empty() {
        return Err(Refusal::NothingDrawn);
    }

    let mut shape_ids: Vec<u16> = kb_map
        .keys()
        .chain(ps_map.keys())
        .chain(nin_map.keys())
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    shape_ids.sort_unstable();

    let mut next_aux_id = movie
        .max_character_id()
        .checked_add(1)
        .ok_or(Refusal::Unreadable)?;

    let mut replacements: Vec<ShapeBody> = Vec::with_capacity(shape_ids.len());
    let mut extras: Vec<ShapeBody> = Vec::with_capacity(shape_ids.len() * (STYLE_COUNT - 1));
    // Maps emitted DefineShape3 character id -> (group_idx, is_live, styles_mask).
    let mut emitted_roles: HashMap<u16, (u16, bool, u8)> =
        HashMap::with_capacity(shape_ids.len() * STYLE_COUNT);

    for (idx, &live_id) in shape_ids.iter().enumerate() {
        let group_idx = u16::try_from(idx).map_err(|_| Refusal::Unreadable)?;
        let xbox = movie.shape_body(live_id).ok_or(Refusal::Unreadable)?;
        let key_caps = kb_map.get(&live_id).cloned().unwrap_or_else(|| xbox.clone());
        let playstation = ps_map.get(&live_id).cloned().unwrap_or_else(|| xbox.clone());
        let nintendo = nin_map.get(&live_id).cloned().unwrap_or_else(|| xbox.clone());
        let variants = [xbox, key_caps, playstation, nintendo];

        let live_body = &variants[initial as usize];
        let mut covered = 0u8;
        let mut live_mask = 0u8;
        for style in Style::ALL {
            if variants[style as usize].bytes() == live_body.bytes() {
                live_mask |= style.bit();
            }
        }
        covered |= live_mask;
        replacements.push(live_body.clone());
        emitted_roles.insert(live_id, (group_idx, true, live_mask));

        for style in Style::ALL {
            if covered & style.bit() != 0 {
                continue;
            }
            let body = &variants[style as usize];
            let mut mask = 0u8;
            for other in Style::ALL {
                if covered & other.bit() == 0 && variants[other as usize].bytes() == body.bytes() {
                    mask |= other.bit();
                }
            }
            covered |= mask;
            let aux_id = next_aux_id;
            next_aux_id = next_aux_id.checked_add(1).ok_or(Refusal::Unreadable)?;
            let aux_body = body.with_id(aux_id).ok_or(Refusal::Unreadable)?;
            extras.push(aux_body);
            emitted_roles.insert(aux_id, (group_idx, false, mask));
        }
    }

    let (mut bytes, locations) = movie
        .replace_and_append_shapes(&replacements, &extras)
        .ok_or(Refusal::Unreadable)?;
    let mut final_locations = locations;
    if EVERY_KEY.load(Ordering::Relaxed) {
        let mut asked = HashSet::new();
        let mut glyphs: HashMap<char, Glyph> = HashMap::new();
        for character in (1..=0xFEu8).filter_map(key_label).flat_map(str::chars) {
            if asked.insert(character)
                && let Some(found) = glyph(character)
            {
                glyphs.insert(character, found);
            }
        }
        match add_key_icons(&bytes, &glyphs) {
            Ok(with_keys) => {
                let by_id = find_shape_tag_locations(&with_keys);
                let refreshed: Option<Vec<_>> = final_locations
                    .iter()
                    .map(|loc| by_id.get(&loc.id).copied())
                    .collect();
                if let Some(refreshed) = refreshed {
                    final_locations = refreshed;
                }
                bytes = with_keys;
                ADDED.store(true, Ordering::Relaxed);
                tracing::info!(bytes = bytes.len(), "prompts: an icon of its own added for every key");
            }
            Err(why) => {
                ADDED.store(false, Ordering::Relaxed);
                tracing::info!(why, "prompts: no icons added for single keys");
            }
        }
    }
    let mut tags = Vec::with_capacity(final_locations.len());
    for loc in final_locations {
        let &(group_idx, is_live, styles_mask) =
            emitted_roles.get(&loc.id).ok_or(Refusal::Unreadable)?;
        tags.push(LiveTagSpec {
            shape_id: loc.id,
            tag_offset: loc.tag_offset,
            tag_length: loc.tag_length,
            tag_data_offset: loc.tag_data_offset,
            group_idx,
            is_live,
            styles_mask,
        });
    }
    Ok(MultiStyleMovie {
        bytes,
        group_count: shape_ids.len(),
        tags,
    })
}

/// Builds a multi-style icon movie using the active `OnFoot` bindings.
#[cfg(test)]
pub(crate) fn build_multi_style(
    original: &[u8],
    initial: Style,
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<MultiStyleMovie, Refusal> {
    build_multi_style_for_context(original, initial, PromptContext::OnFoot, glyph)
}

/// Hand-built movies for the tests of this module and of [`hook`].
#[cfg(test)]
pub(crate) mod fixtures {
    use super::ICONS;

    pub(crate) const END: u16 = 0;
    pub(crate) const SHOW_FRAME: u16 = 1;
    pub(crate) const PLACE_OBJECT_2: u16 = 26;
    pub(crate) const DEFINE_SHAPE_3: u16 = 32;
    pub(crate) const DEFINE_SPRITE: u16 = 39;
    pub(crate) const PLACE_OBJECT_3: u16 = 70;
    pub(crate) const SYMBOL_CLASS: u16 = 76;

    /// The first sprite id the fixtures give.
    pub(crate) const FIRST_SPRITE: u16 = 60_000;

    pub(crate) fn tag(code: u16, body: &[u8]) -> Vec<u8> {
        let mut bytes = ((code << 6) | 0x3F).to_le_bytes().to_vec();
        bytes.extend(u32::try_from(body.len()).unwrap().to_le_bytes());
        bytes.extend(body);
        bytes
    }

    /// A placement of `shape` at `depth`, with a matrix.
    pub(crate) fn place(depth: u16, shape: u16) -> Vec<u8> {
        let mut body = vec![0b110];
        body.extend(depth.to_le_bytes());
        body.extend(shape.to_le_bytes());
        tag(PLACE_OBJECT_2, &body)
    }

    /// A placement of `shape` at `depth` as a mask over deeper ones.
    pub(crate) fn mask(depth: u16, shape: u16) -> Vec<u8> {
        let mut body = vec![0x46];
        body.extend(depth.to_le_bytes());
        body.extend(shape.to_le_bytes());
        tag(PLACE_OBJECT_2, &body)
    }

    /// The body a hand-built movie gives the shape `id`.
    pub(crate) fn picture(id: u16) -> Vec<u8> {
        [id.to_le_bytes(), [0xAB, 0xCD]].concat()
    }

    /// A movie of `shapes`, then sprites of their own tags, then a class
    /// table naming characters.
    pub(crate) fn movie(
        shapes: &[u16],
        sprites: &[(u16, Vec<Vec<u8>>)],
        classes: &[(u16, String)],
    ) -> Vec<u8> {
        let mut bytes = b"GFX\x0b\0\0\0\0\0\0\x1e\x01\0".to_vec();
        for &shape in shapes {
            bytes.extend(tag(DEFINE_SHAPE_3, &picture(shape)));
        }
        for (id, own) in sprites {
            let mut body = [id.to_le_bytes(), [0, 0]].concat();
            body.extend(own.concat());
            body.extend(tag(END, &[]));
            bytes.extend(tag(DEFINE_SPRITE, &body));
        }
        let mut table = u16::try_from(classes.len()).unwrap().to_le_bytes().to_vec();
        for (id, name) in classes {
            table.extend(id.to_le_bytes());
            table.extend(name.bytes());
            table.push(0);
        }
        bytes.extend(tag(SYMBOL_CLASS, &table));
        bytes.extend(tag(END, &[]));
        let len = u32::try_from(bytes.len()).unwrap().to_le_bytes();
        bytes[4..8].copy_from_slice(&len);
        bytes
    }

    /// Every known icon with three shapes of its own, placed back to
    /// front: 100 times its number, and the two after it.
    pub(crate) fn known_icons() -> Vec<(u32, Vec<u16>)> {
        ICONS
            .iter()
            .map(|&(number, _)| {
                let first = 100 * u16::try_from(number).unwrap();
                (number, vec![first, first + 1, first + 2])
            })
            .collect()
    }

    /// The parts of a movie, for a test to change before it is built.
    pub(crate) struct Parts {
        pub(crate) shapes: Vec<u16>,
        pub(crate) sprites: Vec<(u16, Vec<Vec<u8>>)>,
        pub(crate) classes: Vec<(u16, String)>,
    }

    impl Parts {
        pub(crate) fn movie(&self) -> Vec<u8> {
            movie(&self.shapes, &self.sprites, &self.classes)
        }
    }

    /// The parts of a movie of `icons`, each a sprite placing its shapes at
    /// depths 1, 2 and so on, with a class named for its number.
    pub(crate) fn parts(icons: &[(u32, Vec<u16>)]) -> Parts {
        let mut shapes: Vec<u16> = icons
            .iter()
            .flat_map(|(_, shapes)| shapes.clone())
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        let sprite = |index: usize| FIRST_SPRITE + u16::try_from(index).unwrap();
        let sprites = icons
            .iter()
            .enumerate()
            .map(|(index, (_, shapes))| {
                let placed = (1..).zip(shapes).map(|(depth, &shape)| place(depth, shape));
                (sprite(index), placed.collect())
            })
            .collect();
        let classes = icons
            .iter()
            .enumerate()
            .map(|(index, (number, _))| (sprite(index), format!("icon_{number}")))
            .collect();
        Parts {
            shapes,
            sprites,
            classes,
        }
    }

    pub(crate) fn icon_movie(icons: &[(u32, Vec<u16>)]) -> Vec<u8> {
        parts(icons).movie()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use larp_core::pad::{PadControl, VK_BACK, VK_RETURN, fallback_key};
    use larp_formats::gfx::{Contour, Edge, Point};

    use super::fixtures::{
        DEFINE_SHAPE_3, PLACE_OBJECT_3, SHOW_FRAME, icon_movie, known_icons, mask, parts, picture,
        place, tag,
    };
    use super::{Glyph, ICONS, Refusal, controls, icon_number, input_labels, key_caps, key_label, label};

    #[test]
    fn look_prompts_match_the_stock_controls() {
        use PadControl as C;
        let move_right_stick = [C::RightStickUp, C::RightStickLeft];
        assert_eq!(input_labels(&move_right_stick), Some(vec!["I", "J"]));
        assert_eq!(input_labels(&[C::RightStick]), Some(vec!["H"]));
    }

    /// A square half an em wide on the baseline, clockwise with y up.
    fn square(_: char) -> Option<Glyph> {
        Some(Glyph {
            contours: vec![Contour {
                start: [0.0, 0.0],
                edges: [[0.0, 0.5], [0.5, 0.5], [0.5, 0.0], [0.0, 0.0]]
                    .map(Edge::Line)
                    .to_vec(),
            }],
            advance_ems: 0.6,
        })
    }

    /// A square glyph for each character of `text`.
    fn squares(text: &str) -> HashMap<char, Glyph> {
        text.chars()
            .filter_map(|character| Some((character, square(character)?)))
            .collect()
    }

    /// `movie` with `tag` as its first tag, after its 13-byte header.
    fn with_first_tag(movie: &[u8], tag: &[u8]) -> Vec<u8> {
        let mut bytes = [&movie[..13], tag, &movie[13..]].concat();
        let len = u32::try_from(bytes.len()).unwrap().to_le_bytes();
        bytes[4..8].copy_from_slice(&len);
        bytes
    }

    /// The tags of a fixture movie (all with long headers) after its
    /// 13-byte header: code and body.
    fn fixture_tags(movie: &[u8]) -> Vec<(u16, &[u8])> {
        let mut found = Vec::new();
        let mut at = 13;
        while at < movie.len() {
            let code = u16::from_le_bytes([movie[at], movie[at + 1]]) >> 6;
            let len = u32::from_le_bytes(movie[at + 2..at + 6].try_into().unwrap());
            let end = at + 6 + usize::try_from(len).unwrap();
            found.push((code, &movie[at + 6..end]));
            at = end;
        }
        found
    }

    /// The body of each shape tag of a fixture movie, by the shape's id.
    fn shape_bodies(movie: &[u8]) -> Vec<(u16, &[u8])> {
        fixture_tags(movie)
            .into_iter()
            .filter(|&(code, _)| code == DEFINE_SHAPE_3)
            .map(|(_, body)| (u16::from_le_bytes([body[0], body[1]]), body))
            .collect()
    }

    /// The fill a written shape has, after its id and 7 bytes of bounds.
    fn fill(body: &[u8]) -> &[u8] {
        &body[9..17]
    }

    const WHITE_FILL: [u8; 8] = [1, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0x10];
    const BLACK_FILL: [u8; 8] = [1, 0, 0, 0, 0, 0xFF, 0, 0x10];

    /// Checks that the shapes `redrawn` names were drawn anew and every
    /// other shape kept the fixtures' picture.
    fn redrawn_only(movie: &[u8], redrawn: impl Fn(u16) -> bool) {
        for (id, body) in shape_bodies(movie) {
            assert_eq!(body != picture(id), redrawn(id), "{id}");
        }
    }

    #[test]
    fn every_known_icon_becomes_a_white_cap_under_a_black_label() {
        let mut icons = known_icons();
        // An icon whose number is not a gamepad control keeps its picture.
        icons.push((3, vec![1, 2]));
        let original = icon_movie(&icons);

        let redrawn = key_caps(&original, &square).unwrap();

        let bodies = shape_bodies(&redrawn);
        assert_eq!(bodies.len(), 3 * ICONS.len() + 2);
        for (id, body) in bodies {
            let empty = [
                &id.to_le_bytes()[..],
                &[0x08, 0x00, 1, 0, 0, 0, 0, 0xFF, 0, 0x10, 0x00],
            ]
            .concat();
            match (id < 100, id % 100) {
                (true, _) => assert_eq!(body, picture(id), "{id}"),
                (false, 0) => assert_eq!(fill(body), WHITE_FILL, "{id}"),
                (false, 1) => assert_eq!(fill(body), BLACK_FILL, "{id}"),
                (false, _) => assert_eq!(body, empty, "{id}"),
            }
        }
        assert_eq!(
            redrawn[4..8],
            u32::try_from(redrawn.len()).unwrap().to_le_bytes()
        );
        // Sprites, classes and the end tag are as they were.
        let others = |movie| {
            fixture_tags(movie)
                .into_iter()
                .filter(|&(code, _)| code != DEFINE_SHAPE_3)
                .map(|(code, body)| (code, body.to_vec()))
                .collect::<Vec<_>>()
        };
        assert_eq!(others(&redrawn), others(&original));
    }

    #[test]
    fn a_movie_with_few_known_icons_is_not_the_icon_movie() {
        // 19 known numbers, the face buttons among them.
        let mut icons = known_icons();
        icons.retain(|&(number, _)| number >= 21);
        icons.truncate(19);
        icons.push((3, vec![1, 2]));

        assert_eq!(
            key_caps(&icon_movie(&icons), &square),
            Err(Refusal::NotIconMovie)
        );
        assert_eq!(key_caps(b"GFX", &square), Err(Refusal::NotIconMovie));
    }

    #[test]
    fn a_movie_with_few_icons_of_two_shapes_is_not_the_icon_movie() {
        // Every number is known, but each icon is a single shape.
        let icons: Vec<(u32, Vec<u16>)> = known_icons()
            .into_iter()
            .map(|(number, shapes)| (number, shapes[..1].to_vec()))
            .collect();

        assert_eq!(
            key_caps(&icon_movie(&icons), &square),
            Err(Refusal::NotIconMovie)
        );
    }

    #[test]
    fn a_movie_with_a_button_leaves_its_icons_alone() {
        // A button's records name characters too.
        let button = tag(34, &[1, 0, 0, 0, 0, 0]);
        let movie = with_first_tag(&icon_movie(&known_icons()), &button);

        assert_eq!(key_caps(&movie, &square), Err(Refusal::Unreadable));
    }

    #[test]
    fn a_movie_without_the_face_buttons_is_not_the_icon_movie() {
        let mut icons = known_icons();
        icons.retain(|&(number, _)| number != 33);

        assert_eq!(
            key_caps(&icon_movie(&icons), &square),
            Err(Refusal::NotIconMovie)
        );
    }

    #[test]
    fn a_movie_where_no_icon_can_be_drawn_is_left_alone() {
        assert_eq!(
            key_caps(&icon_movie(&known_icons()), &|_| None),
            Err(Refusal::NothingDrawn)
        );
    }

    #[test]
    fn many_classes_and_sprites_are_looked_up_once_each() {
        // Classes that each named every sprite would take minutes here.
        let mut parts = parts(&known_icons());
        for id in 1..=59_999u16 {
            parts.classes.push((id, "extra_4".to_owned()));
            parts.sprites.push((id, Vec::new()));
        }

        let movie = parts.movie();

        let started = Instant::now();
        let redrawn = key_caps(&movie, &square);

        assert!(redrawn.is_ok());
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn an_icon_that_shares_a_shape_with_any_sprite_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        // A sprite with no class draws icon 4's back shape too.
        parts.sprites.push((100, vec![place(1, 400)]));

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn an_icon_placing_something_other_than_a_shape_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        // Icon 4's label is no shape of the movie.
        parts.shapes.retain(|&shape| shape != 401);

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn an_icon_whose_shape_is_defined_twice_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        parts.shapes.push(400);

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn an_icon_with_a_mask_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        parts.sprites[0].1[2] = mask(3, 402);

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn the_back_shape_is_found_by_depth_not_by_tag_order_or_id() {
        let icons = known_icons();
        let mut parts = parts(&icons);
        // Every icon places its shapes in id order, at depths 3, 2 and 1.
        for ((_, own), (_, shapes)) in parts.sprites.iter_mut().zip(&icons) {
            *own = (1..=3)
                .rev()
                .zip(shapes)
                .map(|(depth, &shape)| place(depth, shape))
                .collect();
        }

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        for (id, body) in shape_bodies(&redrawn) {
            match id % 100 {
                2 => assert_eq!(fill(body), WHITE_FILL, "{id}"),
                1 => assert_eq!(fill(body), BLACK_FILL, "{id}"),
                _ => assert_eq!(body.len(), 13, "{id}"),
            }
        }
    }

    #[test]
    fn an_icon_that_changes_over_frames_keeps_its_picture() {
        let mut parts = parts(&known_icons());
        // Icon 4 places its last shape in a second frame.
        parts.sprites[0].1.insert(2, tag(SHOW_FRAME, &[]));

        let redrawn = key_caps(&parts.movie(), &square).unwrap();

        redrawn_only(&redrawn, |id| id / 100 != 4);
    }

    #[test]
    fn a_placement_that_cannot_be_read_leaves_the_movie_alone() {
        let mut parts = parts(&known_icons());
        parts
            .sprites
            .push((100, vec![tag(PLACE_OBJECT_3, &[0, 0, 1, 0])]));

        assert_eq!(key_caps(&parts.movie(), &square), Err(Refusal::Unreadable));
    }

    #[test]
    fn a_second_icon_with_a_number_keeps_its_picture() {
        let mut icons = known_icons();
        icons.push((30, vec![1, 2]));

        let redrawn = key_caps(&icon_movie(&icons), &square).unwrap();

        redrawn_only(&redrawn, |id| id >= 100);
    }

    #[test]
    fn an_icon_whose_key_has_no_glyph_keeps_its_picture() {
        let no_arrows = |character: char| {
            if ('\u{2190}'..='\u{2193}').contains(&character) {
                None
            } else {
                square(character)
            }
        };

        let redrawn = key_caps(&icon_movie(&known_icons()), &no_arrows).unwrap();

        // Icons 4 to 11 are the direction pad's, on the arrow keys.
        redrawn_only(&redrawn, |id| !(4..=11).contains(&(id / 100)));
    }

    #[test]
    fn the_enter_key_labels_the_a_button_and_backspace_the_b_button() {
        let only = |wanted: char| {
            move |character: char| {
                if character == wanted {
                    square(character)
                } else {
                    None
                }
            }
        };

        let enter = key_caps(&icon_movie(&known_icons()), &only('\u{21B5}')).unwrap();
        let backspace = key_caps(&icon_movie(&known_icons()), &only('\u{232B}')).unwrap();

        redrawn_only(&enter, |id| id / 100 == 30);
        redrawn_only(&backspace, |id| id / 100 == 31);
        assert_eq!(key_label(VK_RETURN), Some("\u{21B5}"));
        assert_eq!(key_label(VK_BACK), Some("\u{232B}"));
        assert_eq!(controls(30), Some(&[PadControl::A][..]));
        assert_eq!(controls(31), Some(&[PadControl::B][..]));
    }

    #[test]
    fn each_character_is_asked_for_once() {
        let asked = Cell::new(0);
        let counting = |character| {
            asked.set(asked.get() + 1);
            square(character)
        };

        key_caps(&icon_movie(&known_icons()), &counting).unwrap();

        // Arrows 4, letters 16, "Esc" and "Tab" 5 more, Enter and Backspace 2.
        assert_eq!(asked.get(), 27);
    }

    #[test]
    fn every_key_of_the_stand_in_pad_has_a_label() {
        for control in ICONS.iter().flat_map(|(_, controls)| controls.iter()) {
            assert!(key_label(fallback_key(*control)).is_some(), "{control:?}");
        }
        assert_eq!(key_label(0x1B), Some("Esc"));
        assert_eq!(key_label(b'Q'), Some("Q"));
        assert_eq!(key_label(0x70), Some("F1"));
        assert_eq!(key_label(0xFF), None);
    }

    #[test]
    fn bound_keys_name_each_control_by_its_first_key_with_a_label() {
        use super::labels_for;
        let bound = vec![
            (PadControl::A, vec![0xFF, 0x10, 0x0D]),
            (PadControl::RightTrigger, vec![0x01]),
            (PadControl::X, vec![0x20]),
            (PadControl::Y, vec![b'5']),
            (PadControl::Left, vec![0x0E]),
            (PadControl::Right, vec![0x0F]),
        ];
        assert_eq!(labels_for(Some(&bound), &[PadControl::A]), Some(vec!["Shift"]));
        assert_eq!(labels_for(Some(&bound), &[PadControl::Left]), Some(vec!["MWU"]));
        assert_eq!(labels_for(Some(&bound), &[PadControl::Right]), Some(vec!["MWD"]));
        assert_eq!(labels_for(Some(&bound), &[PadControl::RightTrigger]), Some(vec!["LMB"]));
        assert_eq!(labels_for(Some(&bound), &[PadControl::X, PadControl::Y]), Some(vec!["Space", "5"]));
        // Not bound (the right stick is the mouse): the gamepad picture stays.
        assert_eq!(labels_for(Some(&bound), &[PadControl::RightStickUp]), None);
        // Without bindings, the stand-in pad's keys.
        assert_eq!(labels_for(None, &[PadControl::A]), Some(vec!["\u{21B5}"]));
    }

    fn line(x: i32, y: i32) -> Edge {
        Edge::Line(Point { x, y })
    }

    #[test]
    fn one_character_is_centred_at_the_tallest_size() {
        // Half an em drawn 640 twips tall, around the middle of a 1280-twip
        // cell.
        assert_eq!(
            label(&["A"], &squares("A")),
            Some(vec![Contour {
                start: Point { x: 320, y: 960 },
                edges: vec![
                    line(320, 320),
                    line(960, 320),
                    line(960, 960),
                    line(320, 960)
                ],
            }])
        );
    }

    #[test]
    fn four_keys_are_set_in_two_rows_inside_the_margin() {
        let contours = label(&["A", "B", "C", "D"], &squares("ABCD")).unwrap();

        // 1.55 ems of height fill the 780 twips between the margins.
        let starts: Vec<Point> = contours.iter().map(|contour| contour.start).collect();
        assert_eq!(
            starts,
            [
                Point { x: 363, y: 502 },
                Point { x: 665, y: 502 },
                Point { x: 363, y: 1030 },
                Point { x: 665, y: 1030 },
            ]
        );
        assert_eq!(
            contours[0].edges,
            [
                line(363, 250),
                line(615, 250),
                line(615, 502),
                line(363, 502)
            ]
        );
    }

    #[test]
    fn two_keys_of_four_characters_stay_in_one_row() {
        let contours = label(&["Esc", "\u{21B5}"], &squares("Esc\u{21B5}")).unwrap();

        assert_eq!(contours.len(), 4);
        assert!(
            contours
                .iter()
                .all(|contour| contour.start.y == contours[0].start.y)
        );
    }

    #[test]
    fn a_label_with_a_character_without_a_glyph_is_not_drawn() {
        assert_eq!(label(&["A", "B"], &squares("A")), None);
        assert_eq!(label(&[], &squares("A")), None);
    }

    #[test]
    fn a_class_name_gives_the_number_after_its_last_underscore() {
        assert_eq!(icon_number(b"icon_12"), Some(12));
        assert_eq!(icon_number(b"a_b_7"), Some(7));
        assert_eq!(icon_number(b"7"), None);
        assert_eq!(icon_number(b"icon_"), None);
        assert_eq!(icon_number(b"icon_1a"), None);
        assert_eq!(icon_number(b""), None);
        assert_eq!(icon_number(b"icon_99999999999"), None);
    }

    #[test]
    fn multi_style_movie_covers_all_three_styles_with_disjoint_aux_ids() {
        use super::{Movie, Style, build_multi_style, fixtures};
        let icons = fixtures::icon_movie(&fixtures::known_icons());
        let glyph = |_: char| {
            Some(Glyph {
                contours: vec![Contour {
                    start: [0.0, 0.0],
                    edges: vec![
                        Edge::Line([0.0, 0.7]),
                        Edge::Line([0.7, 0.7]),
                        Edge::Line([0.7, 0.0]),
                        Edge::Line([0.0, 0.0]),
                    ],
                }],
                advance_ems: 0.7,
            })
        };
        for initial in Style::ALL {
            let built = build_multi_style(&icons, initial, &glyph).unwrap();
            assert!(built.group_count > 0);
            assert!(Movie::parse(&built.bytes).is_some());
            // Every group must have exactly one live tag and every style bit covered.
            let mut live_counts = vec![0usize; built.group_count];
            let mut masks = vec![0u8; built.group_count];
            for spec in &built.tags {
                let g = usize::from(spec.group_idx);
                if spec.is_live {
                    live_counts[g] += 1;
                    assert_ne!(spec.styles_mask & initial.bit(), 0);
                }
                assert_eq!(masks[g] & spec.styles_mask, 0, "duplicate style coverage in group {g}");
                masks[g] |= spec.styles_mask;
            }
            let all_bits = Style::ALL.iter().fold(0u8, |acc, s| acc | s.bit());
            assert!(live_counts.iter().all(|&c| c == 1));
            assert!(masks.iter().all(|&m| m == all_bits));
        }
    }

    #[test]
    fn prompt_context_enforces_strict_six_level_priority() {
        use super::PromptContext as C;
        assert_eq!(C::resolve(false, false, false, false, false), C::OnFoot);
        assert_eq!(C::resolve(false, false, false, false, true), C::LockOn);
        assert_eq!(C::resolve(false, false, false, true, true), C::Vehicle);
        assert_eq!(C::resolve(false, false, true, true, true), C::Aircraft);
        assert_eq!(C::resolve(false, true, true, true, true), C::Wheel);
        assert_eq!(C::resolve(true, true, true, true, true), C::Menu);
        for raw in 0..=5u8 {
            assert_eq!(C::from_u8(raw) as u8, raw);
        }
        assert_eq!(C::from_u8(99), C::OnFoot);
    }

    #[test]
    fn all_38_pc_prompt_sprites_render_with_bound_keys_numpad_punct_and_mouse_axes() {
        use super::{
            VK_MOUSE_AXIS_DOWN, VK_MOUSE_AXIS_LEFT, VK_MOUSE_AXIS_RIGHT, VK_MOUSE_AXIS_UP,
            VK_MOUSE_MOVE, key_caps_with_bound, labels_for_pc, pc_bound_keys_with_mouse_axes,
        };
        assert_eq!(ICONS.len(), 38);

        // Typical M&K binding map intentionally omitting RightStick directions (driven by mouse).
        let bound = vec![
            (PadControl::Menu, vec![0x1B]),
            (PadControl::View, vec![b'V']),
            (PadControl::A, vec![0x10]),
            (PadControl::B, vec![b'R']),
            (PadControl::X, vec![0x20]),
            (PadControl::Y, vec![b'F']),
            (PadControl::Up, vec![0x26]),
            (PadControl::Down, vec![0x28]),
            (PadControl::Left, vec![0x25]),
            (PadControl::Right, vec![0x27]),
            (PadControl::LeftShoulder, vec![0x09]),
            (PadControl::RightShoulder, vec![b'Q']),
            (PadControl::LeftStick, vec![0x11]),
            (PadControl::RightStick, vec![0x04]),
            (PadControl::LeftTrigger, vec![0x02]),
            (PadControl::RightTrigger, vec![0x01]),
            (PadControl::LeftStickUp, vec![b'W']),
            (PadControl::LeftStickDown, vec![b'S']),
            (PadControl::LeftStickLeft, vec![b'A']),
            (PadControl::LeftStickRight, vec![b'D']),
        ];

        // Synthetic mouse-axis VKs cover all 9 right-stick sprites (21..=24, 26..=29, 59).
        let expanded = pc_bound_keys_with_mouse_axes(&bound);
        for (ctrl, vk) in [
            (PadControl::RightStickUp, VK_MOUSE_AXIS_UP),
            (PadControl::RightStickDown, VK_MOUSE_AXIS_DOWN),
            (PadControl::RightStickLeft, VK_MOUSE_AXIS_LEFT),
            (PadControl::RightStickRight, VK_MOUSE_AXIS_RIGHT),
        ] {
            assert!(expanded.contains(&(ctrl, vec![vk])), "missing {ctrl:?}");
        }
        for icon in [21, 22, 23, 24, 26, 27, 28, 29, 59] {
            let ctrls = controls(icon).unwrap();
            assert!(labels_for_pc(Some(&bound), ctrls).is_some(), "icon {icon} missing PC label");
        }

        // Render movie: all 38/38 sprites must be redrawn (white cap/mouse body + black text or ButterCream Gold mouse highlight).
        const ACCENT_FILL: [u8; 8] = [1, 0, 0xF4, 0xC9, 0x7A, 0xFF, 0, 0x10];
        let original = icon_movie(&known_icons());
        let redrawn = key_caps_with_bound(&original, Some(&bound), &square).unwrap();
        let bodies = shape_bodies(&redrawn);
        assert_eq!(bodies.len(), 3 * 38);
        for (id, body) in bodies {
            let sprite = id / 100;
            let is_mouse_icon = matches!(sprite, 21..=25 | 35 | 37);
            match id % 100 {
                0 => assert_eq!(fill(body), WHITE_FILL, "sprite {sprite} cap"),
                1 => assert_eq!(
                    fill(body),
                    if is_mouse_icon { ACCENT_FILL } else { BLACK_FILL },
                    "sprite {sprite} label"
                ),
                _ => assert_ne!(body, picture(id), "sprite {sprite} tail cleared"),
            }
        }

        // Numpad, lock, OEM punctuation, and synthetic mouse-axis VKs all have labels.
        for vk in (0x60..=0x6F)
            .chain([0x90, 0x91])
            .chain(0xBA..=0xC0)
            .chain([0xDB, 0xDC, 0xDD, 0xDE, 0xE2])
            .chain([
                VK_MOUSE_AXIS_UP,
                VK_MOUSE_AXIS_DOWN,
                VK_MOUSE_AXIS_LEFT,
                VK_MOUSE_AXIS_RIGHT,
                VK_MOUSE_MOVE,
            ])
        {
            assert!(key_label(vk).is_some(), "missing label for vk {vk:#x}");
        }
    }

    #[test]
    fn bound_key_store_bumps_keys_rev_and_resolves_per_context_overrides() {
        use super::{BoundKeyStore, PromptContext};
        let mut store = BoundKeyStore::new();
        assert_eq!(store.keys_rev, 0);
        let r1 = store.set_base(vec![(PadControl::A, vec![0x10])]);
        assert_eq!(r1, 1);
        assert_eq!(
            store.snapshot_for(PromptContext::OnFoot),
            Some(vec![(PadControl::A, vec![0x10])])
        );
        // Unoverridden context inherits base.
        assert_eq!(
            store.snapshot_for(PromptContext::Vehicle),
            Some(vec![(PadControl::A, vec![0x10])])
        );
        let r2 = store.set_context(PromptContext::Aircraft, vec![(PadControl::A, vec![0x20])]);
        assert_eq!(r2, 2);
        assert_eq!(
            store.snapshot_for(PromptContext::Aircraft),
            Some(vec![(PadControl::A, vec![0x20])])
        );
        assert_eq!(
            store.snapshot_for(PromptContext::OnFoot),
            Some(vec![(PadControl::A, vec![0x10])])
        );
    }

    #[test]
    fn find_shape_tag_locations_matches_replace_and_append_shapes_short_and_long() {
        use super::{Movie, find_shape_tag_locations, fixtures, gfx};

        let short_shape = gfx::shape(1, [0xFF; 4], &[]).unwrap();
        let long_edges: Vec<Edge> = (1..=32)
            .map(|i| Edge::Line(Point { x: i * 100, y: if i % 2 == 0 { 0 } else { 200 } }))
            .chain([Edge::Line(Point { x: 0, y: 0 })])
            .collect();
        let long_shape = gfx::shape(
            2,
            [0xF4, 0xC9, 0x7A, 0xFF],
            &[Contour { start: Point { x: 0, y: 0 }, edges: long_edges }],
        )
        .unwrap();
        assert!(short_shape.bytes().len() < 63, "short shape must be < 63 bytes");
        assert!(long_shape.bytes().len() >= 63, "long shape must be >= 63 bytes");

        // Build a mixed SWF movie: short 2-byte header for shape 1, long 6-byte header for shape 2.
        let mut mixed = b"GFX\x0b\0\0\0\0\0\0\x1e\x01\0".to_vec();
        let short_off = mixed.len();
        mixed.extend(((fixtures::DEFINE_SHAPE_3 << 6) | short_shape.bytes().len() as u16).to_le_bytes());
        mixed.extend(short_shape.bytes());
        let long_off = mixed.len();
        mixed.extend(fixtures::tag(fixtures::DEFINE_SHAPE_3, long_shape.bytes()));
        mixed.extend(fixtures::tag(fixtures::SHOW_FRAME, &[]));
        mixed.extend(fixtures::tag(fixtures::END, &[]));
        let total = u32::try_from(mixed.len()).unwrap().to_le_bytes();
        mixed[4..8].copy_from_slice(&total);

        let mixed_locs = find_shape_tag_locations(&mixed);
        let s_loc = mixed_locs[&1];
        assert_eq!(s_loc.tag_offset, short_off as i32);
        assert_eq!(s_loc.tag_data_offset, (short_off + 2) as i32);
        assert_eq!(s_loc.tag_length, short_shape.bytes().len() as i32);
        assert_eq!(
            &mixed[s_loc.tag_data_offset as usize..(s_loc.tag_data_offset + s_loc.tag_length) as usize],
            short_shape.bytes()
        );
        let l_loc = mixed_locs[&2];
        assert_eq!(l_loc.tag_offset, long_off as i32);
        assert_eq!(l_loc.tag_data_offset, (long_off + 6) as i32);
        assert_eq!(l_loc.tag_length, long_shape.bytes().len() as i32);
        assert_eq!(
            &mixed[l_loc.tag_data_offset as usize..(l_loc.tag_data_offset + l_loc.tag_length) as usize],
            long_shape.bytes()
        );

        // Compare directly against Movie::replace_and_append_shapes() for both short & long payloads.
        let parsed = Movie::parse(&mixed).unwrap();
        let (rebuilt, expected_locs) = parsed
            .replace_and_append_shapes(&[short_shape.clone(), long_shape.clone()], &[])
            .unwrap();
        let found = find_shape_tag_locations(&rebuilt);
        assert_eq!(expected_locs.len(), 2);
        for expected in expected_locs {
            let actual = found[&expected.id];
            assert_eq!(actual, expected);
            let data = actual.tag_data_offset as usize;
            let len = actual.tag_length as usize;
            let expected_bytes = if expected.id == 1 {
                short_shape.bytes()
            } else {
                long_shape.bytes()
            };
            assert_eq!(&rebuilt[data..data + len], expected_bytes);
        }
    }
}
