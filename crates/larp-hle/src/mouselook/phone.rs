//! The phone's screen by touch: the mouse is a finger on it.
//!
//! The phone's apps are `fwuiWidget` trees, but not screens of the title's menu loop (`0x1422bf310`): their
//! focus controllers act on events (`0x1418601e0`). Every move of their selection goes through one of two
//! functions, hooked here, so what is selected is always known. The finger ([`set_touch`] turns it off and on) is a
//! dot that starts in the middle and moves with the mouse, a cursor; until the mouse is used it is not there, and
//! a controller works the phone as ever. What it is over is selected ([`point`]), in whichever of the screen's
//! lists. Only on a screen where that finds nothing to select do the arrows lead ([`steer`]). What the title opens
//! over a page (a menu at its foot) hides that page from the finger ([`covered`]). A tap waits until what is under
//! it is selected. Pressed and moved it drags what scrolls there, which glides on when let go ([`roll`]).
//!
//! The finger is in the app's own units (864 x 1536). The phone draws the dot itself ([`before_paint`]), on the
//! topmost of its layers, which has nothing of its own to draw: so it is on the phone's screen wherever that is.

use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use super::*;

/// What the player's mouse counts for one step move the finger by, about a row of the phone's lists.
const STEP_UNITS: f32 = 128.0;
/// A step's press and the gap after it take this long.
const STEP_GAP_US: u64 = 100_000;
/// With no move of the selection after this long, there is nothing that way.
const STEP_WAIT_US: u64 = 280_000;

/// The phone's focus controllers' class.
const CONTROLLER: u64 = 0x061b_9f10;
/// Selects a widget: `rcx` the controller's focus (its `+0x78`), `r8` the widget, `r9d` its slot.
const FOCUS_WIDGET: usize = 0x0230_b6e0;
const FOCUS_WIDGET_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

/// The phone's screen is this scaled: what is in it has its own units.
const SCALER: u64 = 0x0631_2440;
/// The topmost layer over all apps: its class and its name's hash.
const LAYER: (u64, u32) = (0x0631_a9a0, 0x2fd0_8c8f);
/// `(widget, parts)`: marks what of a widget is to be painted again.
const INVALIDATE: usize = 0x0076_c100;
const INVALIDATE_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
const CONTENT: u32 = 0x200;
/// All parts, as a widget just shown has them.
const ALL: u32 = 0xffff_ff7f;
/// All but what has the title lay the page out again.
const LOOKS: u32 = ALL & !6;
/// When an item just selected is painted again, after it was.
const AGAIN_US: [u64; 4] = [0, 60_000, 200_000, 450_000];
/// In a widget's flags (`+0x148`): it has nothing of its own to draw. The title sets it for empty layers, gives
/// them nothing to draw on and drops what [`INVALIDATE`] asks; it clears it like this for those that do draw.
const DRAWS_NOTHING: u32 = 1;
/// `(screens)`, each frame: paints the widgets marked. Their count is at `+0x12e4` and the widgets at `+0x12e8`,
/// each at its own index (`+0x130`).
const PAINT_PASS: usize = 0x0530_d5e0;
/// `(controller, &point)`: selects the item of its list whose centre is nearest to the point (in the phone's
/// units), and makes the list its screen's. The title's own, for the arrows out of one list into another.
const SELECT_NEAREST: usize = 0x0232_ed00;
const SELECT_NEAREST_PROLOGUE: [u8; 12] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];
/// A list in a list: what holds the items of one part of a page.
const SECTION: u64 = 0x0631_ad00;
/// `(list widget, item, &slot, &line, &column, &row)`: where an item is in the widget its parent is.
const ITEM_PLACE: usize = 0x02a2_94d0;
const ITEM_PLACE_PROLOGUE: [u8; 10] = [0x48, 0x8b, 0x01, 0x48, 0x8b, 0x80, 0xd0, 0x02, 0x00, 0x00];
/// `(widget)`: itself if it is one that has items, or 0.
const LIST_WIDGET: usize = 0x0232_8ed0;
const LIST_WIDGET_PROLOGUE: [u8; 9] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0x48, 0x85, 0xc9];
/// `(a controller's +0x30)`: what [`FOCUS_WIDGET`] takes second.
const CONTEXT: usize = 0x0160_1b90;
const CONTEXT_PROLOGUE: [u8; 4] = [0x48, 0x83, 0xec, 0x28];
/// `(controller, column)`, and the row's: where the arrows go on from.
const SET_COLUMN: usize = 0x0232_e8f0;
const SET_COLUMN_PROLOGUE: [u8; 9] = [0x39, 0x91, 0x9c, 0x01, 0x00, 0x00, 0x75, 0x01, 0xc3];
const SET_ROW: usize = 0x0232_e910;
const SET_ROW_PROLOGUE: [u8; 9] = [0x39, 0x91, 0xa0, 0x01, 0x00, 0x00, 0x75, 0x01, 0xc3];
/// `(controller, 1)`: its list is its screen's.
const SET_ACTIVE: usize = 0x0232_e930;
const SET_ACTIVE_PROLOGUE: [u8; 15] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8d, 0x81, 0xb1, 0x01, 0x00, 0x00, 0x88, 0x91, 0xb1];
/// `(controller + 0x160)`: no arrow is held in it any more.
const NO_REPEAT: usize = 0x0230_b090;
const NO_REPEAT_PROLOGUE: [u8; 14] = [0xc5, 0xf9, 0x76, 0xc0, 0x48, 0xc7, 0x01, 0x00, 0x00, 0x00, 0x00, 0xc7, 0x41, 0x08];
/// `(controller's parent, controller)`: of the lists there, this is the one now.
const TAKE_OVER: usize = 0x0232_e720;
const TAKE_OVER_PROLOGUE: [u8; 16] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x48];
/// `(widget, whether another is selected next)`: shows an item as not selected; nothing if it does not show it.
/// [`SELECT_NEAREST`] forgets what was selected without this, for the title did it before.
const UNSELECT: usize = 0x0230_b540;
const UNSELECT_PROLOGUE: [u8; 15] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8d, 0x7c, 0x24, 0x28, 0x48, 0x89, 0xce];
/// `(controller)`: its list is left for another: its item is unselected, it is no longer its screen's (`+0x1b1`).
const LEAVE_LIST: usize = 0x0232_e8a0;
const LEAVE_LIST_PROLOGUE: [u8; 14] = [0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xc8, 0x66, 0x83, 0x78, 0x68, 0x00, 0x74];
/// A screen with nothing to select for this long is one for the arrows; sooner it may still be opening.
const EMPTY_US: u64 = 600_000;
/// `(widget)`: an item that can be selected.
const SELECTABLE: usize = 0x00c8_0b90;
const SELECTABLE_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30];
/// How far beside an item (the phone's units) the finger still is on it: more than half of the gap between the
/// icons, across the corners too.
const NEAR: f32 = 20.0;
/// What scrolls (`0x146311fe0` and its kind): this function is at `+0x398` of their vtable. What they are
/// scrolled to is at `+0x3b0`, in the phone's units.
const SCROLL_BY: usize = 0x02a2_a4e0;
const SCROLL_BY_SLOT: u64 = 0x398;
/// `(scroller, &range)`: how far it scrolls each way; 0 if it does not.
const SCROLL_RANGE: usize = 0x058c_8c50;
const SCROLL_RANGE_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40];
/// `(scroller, &place, &range)`: scrolls it there, no further than the range; 0 if that is where it is.
const SCROLL_TO: usize = 0x02a2_8cd0;
const SCROLL_TO_PROLOGUE: [u8; 12] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00];
/// `(scroller, 0)`: after [`SCROLL_TO`], what is in it is placed and painted again.
const SCROLLED: usize = 0x02a2_a680;
const SCROLLED_PROLOGUE: [u8; 11] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60];
/// What scrolls keeps the item the title last asked it to show until it had to move for it: its path at `+0x1d0`
/// (`+0x1c0` points there, the length at `+0x290` and `+0x1c8`) and whether to glide there (`+0x4ca`). The first
/// item of a list just opened is in view, so it is kept, and the next layout goes back to it (`0x145872080`).
const TO_SHOW: [u64; 5] = [0x1c0, 0x1d0, 0x290, 0x1c8, 0x4ca];
/// `(scroller, &path, glide)`: scrolls it to the item of that path; an empty path is no item, then nothing moves.
const SHOW_ITEM: usize = 0x02a3_f3b0;
const SHOW_ITEM_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57];
/// `(scroller, &part, glide)`: scrolls it to that part (x, y, 0 to 1) of its range.
const SHOW_PART: usize = 0x02a3_f070;
const SHOW_PART_PROLOGUE: [u8; 5] = [0x41, 0x56, 0x56, 0x57, 0x53];
/// A long list: room for all its items (`+0x1e0`), and widgets (its children, in their items' order) for those
/// about the one selected only. The title moves them along with the selection, by [`SHIFT_ROWS`].
const LONG_LIST: u64 = 0x0631_b060;
/// `(a widget's +0xf8)`: which item of its list it shows; -1 for none.
const ITEM_INDEX: usize = 0x02a2_d4f0;
const ITEM_INDEX_PROLOGUE: [u8; 4] = [0x48, 0x83, 0xec, 0x28];
/// The event's vtable. After it the list's name (its `+0x1d0`), how many items its widgets move on by, and
/// whether round its ends (`0x142a3ac90` sends it like this).
const SHIFT_ROWS: usize = 0x0631_71c0;
/// `(the events' queue, &event)`: sends it, from any thread; it is copied. The queue is what [`EVENTS`] holds.
const SEND: usize = 0x01b1_9f00;
const SEND_PROLOGUE: [u8; 14] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60, 0x80, 0xb9, 0x10, 0x2b, 0x08, 0x00, 0x01];
/// `()`: the events' queue.
const EVENTS: usize = 0x0078_7a40;
const EVENTS_PROLOGUE: [u8; 3] = [0x48, 0x8b, 0x05];
/// Widgets asked to move on have, after this, or they are asked again.
const SHIFT_WAIT_US: u64 = 250_000;
/// A notch of the wheel scrolls this far (the phone's units), a row of the lists, most of it in this time.
const NOTCH: f32 = 128.0;
const GLIDE_US: f32 = 70_000.0;
/// Pressed and moved further than this (the app's units), the finger drags and does not tap; where nothing
/// scrolls it still taps up to the second.
const DRAG: f32 = 20.0;
const SLIP: f32 = 96.0;
/// The finger's speed is taken over about this long: held still before it is let go, nothing glides.
const SPEED_US: f32 = 40_000.0;
/// What was dragged slows down like this after, as iOS's lists do (0.998 each ms).
const FLING_US: f32 = 500_000.0;
/// The phone's units in a us: no slower does it glide, no faster.
const FLING: [f32; 2] = [20e-6, 6000e-6];
/// Gliding faster than this it is stopped by the finger, which then does not tap. Slower, and after the wheel, it taps.
const STOPS: f32 = 400e-6;
/// The most widgets looked through for what scrolls.
const MOST_WIDGETS: usize = 4000;
/// `(screens, time, what, ..)`, each frame: their widgets are updated, laid out and painted (bit 0 of `what`).
/// Here nothing is under way in their tree yet.
const SCREENS_UPDATE: usize = 0x0530_d380;
const SCREENS_UPDATE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38];
const PAINT_PASS_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20];
/// `(widget, parts)`, for each widget marked; its painter is at `+0xc8`.
const PAINT: usize = 0x0059_13a0;
const PAINT_PROLOGUE: [u8; 5] = [0x41, 0x56, 0x56, 0x57, 0x53];
/// `(painter)`: whether it can draw.
const PAINTER_READY: usize = 0x0530_d6f0;
const PAINTER_READY_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x38];
/// `(painter)`: draws nothing from now on.
const PAINTER_CLEAR: usize = 0x0059_8d20;
const PAINTER_CLEAR_PROLOGUE: [u8; 3] = [0x31, 0xd2, 0xe9];
/// `(painter, &place, &size, &fill, &border, radius x 4)`.
const DRAW_ROUNDED: usize = 0x01a3_2c90;
const DRAW_ROUNDED_PROLOGUE: [u8; 12] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53];
/// The dot's radius, in the app's units, and its colours (the same read either way round): held, let go.
const DOT: f32 = 34.0;
/// Put down, the dot grows by this share of its size and is back to it: how long each takes.
const PULSE: f32 = 0.2;
const PULSE_UP_US: u64 = 70_000;
const PULSE_DOWN_US: u64 = 180_000;
/// How solid the dot is with nothing held, unless the player picked another (0 to 1).
pub const DEFAULT_OPACITY: f32 = 0.75;
static OPACITY: AtomicU32 = AtomicU32::new(DEFAULT_OPACITY.to_bits());
/// The dot's colour, unless the player picked another (0xRRGGBB).
pub const DEFAULT_COLOUR: u32 = 0x00F0_6E9C; // Berry Rose (ButterCream Brand Palette)
static COLOUR: AtomicU32 = AtomicU32::new(DEFAULT_COLOUR);
/// How far below what scrolls a drag can still begin: the strip at the foot of the screen (the phone's units).
const FOOT: f32 = 100.0;
/// The selection's place is looked at again this often.
const VIEW_US: u64 = 8_000;
/// Steps with no move of the mouse before the finger gives up.
const MOST_STEPS: u32 = 12;
/// And this long after it moved the arrows rest: they are the player's own again.
const STEPS_LAST_US: u64 = 600_000;
/// A view older than this is of a screen no longer there.
const VIEW_LASTS_US: u64 = 500_000;
/// A tap that found nothing to select is forgotten after this.
const TAP_LASTS_US: u64 = 700_000;
/// What was asked to be selected is, after this, or it is asked again; this often at most.
const ASK_WAIT_US: u64 = 150_000;
const MOST_ASKS: u32 = 3;

/// Controllers remembered.
const MOST_CONTROLLERS: usize = 128;
/// How often it is looked at which lists are hidden, how long ago one was that just opened, and how long one behind
/// it was not.
const HIDDEN_US: u64 = 50_000;
const OPENED_US: u64 = 1_000_000;
const BEHIND_US: u64 = 500_000;
/// What was opened is over the others from the start, though it may still be sliding in; and for a moment once it is
/// gone from the lists: it is without the input for a frame after each selection.
const OPENING_US: u64 = 500_000;
const GONE_US: u64 = 200_000;
/// What the title selects this soon after the finger did follows from that.
const FOLLOWS_US: u64 = 400_000;

/// A finger this far sideways swipes; on an item at least this much of the screen's width.
const SWIPE: f32 = 60.0;
const WIDE: f32 = 0.95;

static OUT: AtomicBool = AtomicBool::new(false);
static TOUCH: AtomicBool = AtomicBool::new(true);
/// The layer the dot is drawn on, 0 for none.
static DOT_LAYER: AtomicU64 = AtomicU64::new(0);
/// What the player scrolled, or selected something in with the finger, until the title selects something itself: it
/// stays where it is, and that is where it was left.
static THEIRS: Mutex<Vec<(u64, [f32; 2])>> = Mutex::new(Vec::new());
/// What the player scrolled last, and when: looked after ([`fill`]) this long after.
static SCROLLED_LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
/// The last scroller with somewhere to go, and how far. While the widgets of its list move on, the title says it
/// has no range, or that it is not shown: what moves it waits then ([`moving_on`]).
static RANGE: Mutex<(u64, [f32; 2], u64)> = Mutex::new((0, [0.0; 2], 0));
/// A page with a selection that changed is laid out again, and has no range either for a frame or so.
const RANGE_LASTS_US: u64 = 150_000;
const FILL_US: u64 = 1_000_000;
/// The long list whose widgets were asked to move on, the first one's item then, and when.
static SHIFTED: Mutex<Option<(u64, i32, u64)>> = Mutex::new(None);
/// [`point`] is selecting: not the title.
static SELECTING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
struct Finger {
    /// In the app's units, as it is on the screen.
    at: [f32; 2],
    held: bool,
    /// The selection's count of moves last seen.
    moves: u64,
    /// The last step: when, the selection's count of moves then, which way.
    step: Option<(u64, u64, [i32; 2])>,
    /// Nothing is that way from this selection.
    blocked: Option<(u64, [i32; 2])>,
    /// Steps since the mouse last moved, and when that was.
    steps: u32,
    moved_at: u64,
}

/// Where what is selected is, as the title's own thread last saw it.
#[derive(Clone, Copy)]
struct View {
    widget: u64,
    /// The widget all of the phone's are in.
    root: u64,
    list: u64,
    at: u64,
    /// What the list's scrolling moves its rows by.
    scrolled: [f32; 2],
    centre: [f32; 2],
    /// The app's and the phone's sizes.
    canvas: [f32; 2],
    screen: [f32; 2],
    layer: u64,
}

impl View {
    /// A widget's place is in the phone's units, its size in the app's: the place in the app's too.
    fn in_app(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        [x * self.canvas[0] / self.screen[0], y * self.canvas[1] / self.screen[1]]
    }

    /// Where the finger starts.
    fn middle(&self) -> [f32; 2] {
        self.canvas.map(|v| v / 2.0)
    }

    fn on_screen(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        [x * self.screen[0] / self.canvas[0], y * self.screen[1] / self.canvas[1]]
    }
}

/// The finger put down, until it is let go.
#[derive(Clone, Copy)]
struct Press {
    /// Where, and how far from there it went at most (the app's units).
    from: [f32; 2],
    far: f32,
    /// It stopped what was gliding: no tap.
    stopped: bool,
    drag: Drag,
}

#[derive(Clone, Copy, PartialEq)]
enum Drag {
    /// Not moved far enough yet to know.
    Unknown,
    /// Nothing scrolls there.
    Nothing,
    /// Nothing scrolls sideways, but the finger goes that way on this wide item: for the title's arrows once it is
    /// far enough ([`SWIPE`]). Then it has swiped.
    Swipe(u64),
    Swiped,
    On(Scroll),
}

/// What follows the finger, or glides on after it: which, which way it scrolls, its speed (the phone's units in a
/// us), where the finger was for it (the phone's units) and when.
#[derive(Clone, Copy, PartialEq)]
struct Scroll {
    widget: u64,
    way: [f32; 2],
    speed: [f32; 2],
    finger: [f32; 2],
    at: u64,
}

/// The dot as it is drawn: place and radii in the phone's units, its colour.
type Dot = ([f32; 2], [f32; 2], u32);

struct State {
    /// What each controller has selected, the last one moved last: (controller, widget).
    focus: Vec<(u64, u64)>,
    /// Counts the selection's moves.
    moves: u64,
    finger: Option<Finger>,
    /// The mouse was used since the phone came out: the dot shows.
    used: bool,
    view: Option<View>,
    looked: u64,
    drawn: Option<Dot>,
    /// When the finger was last put down: the dot's [`pulse`].
    pressed_at: Option<u64>,
    /// The finger moved: what is under it is to be selected.
    hover: bool,
    /// Notches of the wheel not yet scrolled, up positive; and those of a screen with nothing that scrolls.
    wheel: i32,
    arrows: i32,
    /// What is being scrolled, how far it still goes (x, y), and when it last went.
    roll: Option<(u64, [f32; 2], u64)>,
    press: Option<Press>,
    fling: Option<Scroll>,
    /// A tap under way: since when, and whether what is under it is selected.
    tap: Option<(u64, bool)>,
    /// When [`point`] last looked.
    pointed: u64,
    /// The item it asked to have selected, when, how often.
    asked: Option<(u64, u64, u32)>,
    /// Since when nothing to select is found on the screen.
    empty: Option<u64>,
    /// It is so for [`EMPTY_US`]: the arrows lead.
    lead: bool,
    /// Items that did not take the selection.
    refused: Vec<u64>,
    /// What the finger selected last, if the title went nowhere on its own since: controller, widget, when; and
    /// the widget it was selected again for, as the title had moved off it.
    picked: Option<(u64, u64, u64)>,
    again: u64,
    /// Once for each swipe: the arrow to press, right positive.
    swipe: i32,
    /// Controllers seen with nothing on the screen, and when last; when that was looked at.
    hidden: Vec<(u64, u64)>,
    hidden_at: u64,
    /// What was opened over what: a menu over a page.
    over: Vec<Over>,
}

static STATE: Mutex<State> = Mutex::new(State {
    focus: Vec::new(),
    moves: 0,
    finger: None,
    used: false,
    view: None,
    looked: 0,
    drawn: None,
    pressed_at: None,
    hover: false,
    wheel: 0,
    arrows: 0,
    roll: None,
    press: None,
    fling: None,
    tap: None,
    pointed: 0,
    asked: None,
    lead: false,
    empty: None,
    refused: Vec::new(),
    picked: None,
    again: 0,
    swipe: 0,
    hidden: Vec::new(),
    hidden_at: 0,
    over: Vec::new(),
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The mouse is a finger on the phone from now on (the player's `PhoneMouseMode`), or its arrows only.
pub fn set_touch(on: bool) {
    // With the phone alone there is nothing else to change to.
    let on = on || crate::native::phone_only();
    if TOUCH.swap(on, Ordering::Relaxed) == on {
        return;
    }
    // It starts in the middle of the screen.
    let mut st = state();
    st.used = false;
    (st.finger, st.tap, st.hover) = (None, None, false);
    (st.press, st.fling) = (None, None);
    drop(st);
    tracing::info!(on, "phone: touch by mouse");
}

/// The mouse is the finger now: something is selected on the phone's screen, and the dot shows there.
pub fn cursor() -> bool {
    touch()
        && OUT.load(Ordering::Relaxed)
        && state().view.is_some_and(|v| v.layer != 0 && now_us().saturating_sub(v.at) < VIEW_LASTS_US)
}

/// The finger is put down: let go where it is, it taps; moved, it drags ([`steer`]).
pub fn press() {
    let mut st = state();
    let Some(finger) = st.finger else { return };
    if !std::mem::replace(&mut st.used, true) {
        // Nobody taps with a dot not seen yet.
        return;
    }
    st.pressed_at = Some(now_us());
    let stopped = st.fling.take().is_some_and(|f| stops(f.speed));
    (st.wheel, st.roll) = (0, None);
    st.press = Some(Press { from: finger.at, far: 0.0, stopped, drag: Drag::Unknown });
}

/// What glides this fast the finger only stops.
fn stops([x, y]: [f32; 2]) -> bool {
    x.hypot(y) > STOPS
}

/// The finger is let go.
fn let_go(st: &mut State, now: u64) {
    let Some(press) = st.press.take() else { return };
    match press.drag {
        Drag::On(scroll) => {
            let [x, y] = scroll.speed.map(|v| v.clamp(-FLING[1], FLING[1]));
            if x.abs().max(y.abs()) > FLING[0] {
                st.fling = Some(Scroll { speed: [x, y], ..scroll });
            }
            st.hover = true;
        }
        Drag::Swiped => st.hover = true,
        _ if !press.stopped && press.far < SLIP => tap(st, now),
        _ => st.hover = true,
    }
}

/// The finger taps: [`tapped`] once what is under it is selected.
fn tap(st: &mut State, now: u64) {
    st.tap = Some((now, false));
    if let Some(f) = &mut st.finger {
        // The arrows may have to lead there.
        (f.moved_at, f.steps) = (now, 0);
    }
}

/// The wheel turned by `notches` (up positive) with the finger on the screen.
pub fn wheel(notches: i32) {
    let mut st = state();
    st.used = true;
    st.wheel = (st.wheel + notches).clamp(-10, 10);
}

/// The notches for the arrows up and down: nothing scrolls where the finger is.
pub fn arrows() -> i32 {
    std::mem::take(&mut state().arrows)
}

/// Once for each tap: press select now.
pub fn tapped() -> bool {
    let mut st = state();
    let Some((since, ready)) = st.tap else { return false };
    if ready {
        // Whatever comes of it is not the finger's selection any more.
        (st.tap, st.picked) = (None, None);
    } else if now_us().saturating_sub(since) > TAP_LASTS_US {
        st.tap = None;
    }
    ready
}

pub fn touch() -> bool {
    TOUCH.load(Ordering::Relaxed)
}

/// A copy of title memory, or `None` (freed, not there): the probe looks at
/// screens it knows nothing about, from another thread than theirs.
fn copy<const N: usize>(at: u64) -> Option<[u8; N]> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if at < 0x1_0000 || at >> 47 != 0 {
        return None;
    }
    let (mut out, mut done) = ([0u8; N], 0usize);
    // SAFETY: a copy of our own process's memory into `out`; a missing page makes the call fail.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, out.as_mut_ptr().cast(), N, &mut done) };
    (ok != 0 && done == N).then_some(out)
}
fn u64_at(at: u64) -> u64 {
    copy(at).map_or(0, u64::from_le_bytes)
}
fn u32_at(at: u64) -> u32 {
    copy(at).map_or(0, u32::from_le_bytes)
}
fn u16_at(at: u64) -> u16 {
    copy(at).map_or(0, u16::from_le_bytes)
}
fn u8_at(at: u64) -> u8 {
    copy(at).map_or(0, |[b]: [u8; 1]| b)
}
fn f32_at(at: u64) -> f32 {
    copy(at).map_or(f32::NAN, f32::from_le_bytes)
}

/// The vtable's place in the title, for an object of its.
fn class(base: usize, at: u64) -> Option<u64> {
    let table = if ptr_ok(at) { u64_at(at) } else { 0 };
    table.checked_sub(base as u64).filter(|rva| (0x1000..0x0b00_0000).contains(rva))
}

/// A widget's own place (x, y, width, height), before its scrolling parents move it.
fn rect(w: u64) -> [f32; 4] {
    [f32_at(w + 0x120), f32_at(w + 0x124), f32_at(w + 0x118), f32_at(w + 0x11c)]
}

fn visible(w: u64) -> bool {
    u32_at(w + 0x148) & 0x400 == 0 && u8_at(w + 0x153) == 1 && u8_at(w + 0x155) == 1
}

fn top(base: usize, mut w: u64) -> u64 {
    for _ in 0..32 {
        let parent = u64_at(w + 0x70);
        if parent == w || class(base, parent).is_none() {
            break;
        }
        w = parent;
    }
    w
}

fn holder_widget(node: u64) -> u64 {
    let holder = u64_at(node + 0x30);
    if ptr_ok(holder) { u64_at(holder + 0x10) } else { 0 }
}

/// Shown, and all it is in too.
fn shown(base: usize, mut w: u64) -> bool {
    for _ in 0..32 {
        if class(base, w).is_none() || !visible(w) {
            return false;
        }
        let parent = u64_at(w + 0x70);
        if parent == w || class(base, parent).is_none() {
            return true;
        }
        w = parent;
    }
    false
}

fn inside(mut w: u64, of: u64) -> bool {
    for _ in 0..32 {
        let parent = u64_at(w + 0x70);
        if !ptr_ok(parent) || parent == w {
            return false;
        }
        if parent == of {
            return true;
        }
        w = parent;
    }
    false
}

/// Not yet freed, and its memory used for something else.
fn alive(base: usize, controller: u64) -> bool {
    class(base, controller) == Some(CONTROLLER)
}

/// What is selected: the last moved to that is still shown, or what is selected in it.
/// Not one in a part that is folded away: the title leaves those shown, with no size.
fn selected(base: usize, focus: &[(u64, u64)]) -> Option<u64> {
    let live: Vec<u64> = focus.iter().rev().filter(|f| alive(base, f.0) && usable(rect(f.1)) && shown(base, f.1)).map(|f| f.1).collect();
    let mut at = *live.first()?;
    for _ in 0..4 {
        match live.iter().find(|&&w| inside(w, at)) {
            Some(&w) => at = w,
            None => break,
        }
    }
    Some(at)
}

/// The list `w` is in and the places of all there is to select there, `w`'s own first (maybe alone).
fn neighbours(base: usize, mut w: u64) -> Option<(u64, Vec<[f32; 4]>)> {
    let own = (u64_at(w + 0x70), vec![rect(w)]);
    for _ in 0..4 {
        let list = u64_at(w + 0x70);
        let (Some(kind), Some(_)) = (class(base, w), class(base, list)) else { break };
        let place = rect(w);
        let (count, children) = (u32_at(list + 0x16c), u64_at(list + 0x170));
        if usable(place) && (2..=512).contains(&count) && ptr_ok(children) {
            let mut all = vec![place];
            all.extend(
                (0..u64::from(count))
                    .map(|i| u64_at(children + i * 8))
                    .filter(|&c| c != w && class(base, c) == Some(kind) && u64_at(c + 0x70) == list && visible(c))
                    .map(rect)
                    .filter(|&r| usable(r)),
            );
            if all.len() > 1 {
                return Some((own.0, all));
            }
        }
        w = list;
    }
    usable(own.1[0]).then_some(own)
}

fn usable(r: [f32; 4]) -> bool {
    r.iter().all(|v| v.is_finite()) && r[2] > 4.0 && r[3] > 4.0
}

fn centre([x, y, w, h]: [f32; 4]) -> [f32; 2] {
    [x + w / 2.0, y + h / 2.0]
}

/// How far past the last row the finger asks for what is beyond it.
const BEYOND: f32 = 40.0;

/// The arrow (x, y) that brings the selection, the first of `places`, nearer to the finger; `beyond`: past the
/// first and the last too.
fn way(at: [f32; 2], places: &[[f32; 4]], beyond: bool) -> [i32; 2] {
    let own = centre(places[0]);
    let far = |c: [f32; 2]| (c[0] - at[0]).hypot(c[1] - at[1]);
    let near = places.iter().map(|&p| centre(p)).fold(own, |best, c| if far(c) < far(best) { c } else { best });
    let [dx, dy] = [near[0] - own[0], near[1] - own[1]];
    if dx.abs().max(dy.abs()) >= 1.0 {
        // Up and down first: sideways from a row's last would go around to the next row.
        return if dy.abs() >= 1.0 { [0, if dy < 0.0 { -1 } else { 1 }] } else { [if dx < 0.0 { -1 } else { 1 }, 0] };
    }
    // Above the first or below the last: more of the list, or what is next to it. Only the phone knows. Not
    // sideways: that goes around.
    let top = places.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let bottom = places.iter().map(|p| p[1] + p[3]).fold(f32::NEG_INFINITY, f32::max);
    if !beyond {
        [0, 0]
    } else if at[1] < top - BEYOND {
        [0, -1]
    } else if at[1] > bottom + BEYOND {
        [0, 1]
    } else {
        [0, 0]
    }
}

/// Each input update with the mouse the phone's: the finger moves by these mouse counts (`per_step` the player's for
/// one step), `pressed` on the screen or not. The arrow to press now (x, y), `[0, 0]` for none; `None`: what is selected is not known.
pub fn steer((dx, dy): (i32, i32), per_step: i32, pressed: bool) -> Option<[i32; 2]> {
    let base = BASE.load(Ordering::Acquire);
    let now = now_us();
    let mut st = state();
    if !pressed {
        let_go(&mut st, now);
    }
    let moves = st.moves;
    let view = st.view.filter(|v| now.saturating_sub(v.at) < VIEW_LASTS_US)?;
    let mut finger = st.finger.unwrap_or(Finger { at: view.middle(), held: true, moves, step: None, blocked: None, steps: 0, moved_at: 0 });
    let scale = STEP_UNITS / per_step.max(1) as f32;
    finger.at = [
        (finger.at[0] + dx as f32 * scale).clamp(0.0, view.canvas[0]),
        (finger.at[1] + dy as f32 * scale).clamp(0.0, view.canvas[1]),
    ];
    (finger.held, finger.moves) = (pressed, moves);
    if (dx, dy) != (0, 0) {
        (finger.steps, finger.moved_at) = (0, now);
        st.used = true;
        if !st.hover {
            st.hover = true;
        }
    }
    if let Some(press) = &mut st.press {
        press.far = press.far.max((finger.at[0] - press.from[0]).hypot(finger.at[1] - press.from[1]));
    }
    let mut press = [0, 0];
    let waits = match finger.step {
        Some((since, before, way)) => {
            let age = now.saturating_sub(since);
            let waits = age < STEP_GAP_US || (moves == before && age < STEP_WAIT_US);
            if !waits {
                finger.step = None;
                if moves == before {
                    finger.blocked = Some((moves, way));
                }
            }
            waits
        }
        None => false,
    };
    // The title's thread has to have seen where the selection is now.
    // What the finger is over is selected outright ([`point`]) if it can be.
    if st.lead
        && !waits
        && finger.steps < MOST_STEPS
        && now.saturating_sub(finger.moved_at) < STEPS_LAST_US
        && selected(base, &st.focus) == Some(view.widget)
        && let Some((list, mut places)) = neighbours(base, view.widget)
        && list == view.list
    {
        for p in &mut places {
            [p[0], p[1]] = view.in_app([p[0] + view.scrolled[0], p[1] + view.scrolled[1]]);
        }
        // Each step of the arrows scrolls the list too: there only a tap leads them, and only onto what it is on.
        let fixed = !in_scroller(base, view.widget);
        let on = fixed || (st.tap.is_some() && places.iter().any(|&p| beside(finger.at, p) == 0.0));
        let way = if on { way(finger.at, &places, fixed) } else { [0, 0] };
        if way != [0, 0] && finger.blocked != Some((moves, way)) {
            press = way;
            finger.step = Some((now, moves, way));
            finger.steps += 1;
        }
    }
    st.finger = Some(finger);
    if st.swipe != 0 {
        press = [std::mem::take(&mut st.swipe), 0];
    }
    Some(press)
}

/// The phone is let go: the dot stays until something else is selected.
pub fn lift() {
    let mut st = state();
    st.press = None;
    if let Some(finger) = &mut st.finger {
        (finger.held, finger.step, finger.steps) = (false, None, 0);
    }
}

/// The screens `rcx` are about to be painted, each frame.
unsafe extern "C" fn before_paint_pass(regs: *mut Regs) {
    if OUT.load(Ordering::Relaxed) {
        // SAFETY: `callhook`'s saved registers.
        look(BASE.load(Ordering::Acquire), unsafe { (*regs).rcx });
    }
}

/// The screens `rcx` are about to be updated (`r8`: what of it), each frame.
unsafe extern "C" fn before_update(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let regs = unsafe { &*regs };
    if OUT.load(Ordering::Relaxed) && regs.r8 & 1 != 0 {
        let base = BASE.load(Ordering::Acquire);
        steady(base, regs.rcx);
        point(base, regs.rcx);
        roll(base, regs.rcx);
        refill(base, regs.rcx);
    }
}

/// `w` is one of the widgets of `screens`.
fn on_screens(screens: u64, w: u64) -> bool {
    let index = u32_at(w + 0x130);
    index < u32_at(screens + 0x12e4) && u64_at(u64_at(screens + 0x12e8) + u64::from(index) * 8) == w
}

/// On the thread that paints `screens`, just before it does: if they are the phone's, looks where the selection
/// is, and has the dot drawn again if it is elsewhere.
fn look(base: usize, screens: u64) {
    let now = now_us();
    let focus = {
        let st = state();
        if now.saturating_sub(st.looked) < VIEW_US {
            return;
        }
        st.focus.clone()
    };
    opened(base, &focus, now);
    let w = selected(base, &focus).filter(|&w| on_screens(screens, w));
    if let Some(w) = w {
        again(base, screens, w, now);
    }
    let Some(view) = w.and_then(|w| view_from(base, w, now)).or_else(|| kept(base, screens, now)) else { return };
    let layer = view.layer;
    let redraw = {
        let mut st = state();
        st.looked = now;
        let moves = st.moves;
        st.view = Some(view);
        match &mut st.finger {
            Some(_) => {}
            none => *none = Some(Finger { at: view.middle(), held: false, moves, step: None, blocked: None, steps: 0, moved_at: 0 }),
        }
        dot(&st, now) != st.drawn || DOT_LAYER.load(Ordering::Relaxed) != layer
    };
    if layer != 0 && redraw {
        let first = DOT_LAYER.swap(layer, Ordering::Relaxed) != layer;
        // SAFETY: as above; the layer is a widget of the same screens, and its flags are changed atomically by
        // the title too.
        unsafe {
            (*((layer + 0x148) as *const AtomicU32)).fetch_and(!DRAWS_NOTHING, Ordering::Relaxed);
            let invalidate: unsafe extern "C" fn(u64, u32) = std::mem::transmute(base + INVALIDATE);
            invalidate(layer, if first { ALL } else { CONTENT });
        }
    }
}

/// The phone's screen, from what is selected on it.
fn view_from(base: usize, w: u64, now: u64) -> Option<View> {
    // SAFETY: a widget still shown, on the thread of its screens; the function's first bytes were compared.
    let bounds = unsafe { widget_bounds(base, w) }?;
    let own = rect(w);
    let root = top(base, w);
    let screen = rect(root);
    if !usable(own) || !usable(screen) {
        return None;
    }
    let mut canvas = screen;
    let mut at = w;
    for _ in 0..32 {
        let parent = u64_at(at + 0x70);
        if parent == at || class(base, parent).is_none() {
            break;
        }
        if class(base, parent) == Some(SCALER) && usable(rect(at)) {
            canvas = rect(at);
        }
        at = parent;
    }
    let layer = layer(base, root);
    let mut view = View {
        widget: w,
        root,
        list: u64_at(w + 0x70),
        at: now,
        scrolled: [bounds[0] - own[0], bounds[1] - own[1]],
        centre: centre(bounds),
        canvas: [canvas[2], canvas[3]],
        screen: [screen[2], screen[3]],
        layer,
    };
    view.centre = view.in_app(view.centre);
    Some(view)
}

/// The same screen as before, with nothing known to be selected on it: the finger still moves, and finds something.
fn kept(base: usize, screens: u64, now: u64) -> Option<View> {
    let last = state().view?;
    let there = last.layer != 0 && on_screens(screens, last.layer) && shown(base, last.layer);
    there.then_some(View { widget: last.layer, list: 0, scrolled: [0.0; 2], at: now, ..last })
}

/// The selection of a controller is on the screen, and it has the input.
fn present(base: usize, (controller, w): (u64, u64)) -> bool {
    let input = u64_at(controller + 0x48);
    ptr_ok(input) && u8_at(input + 0x20) != 0 && usable(rect(w)) && shown(base, w)
}

/// Controller `above` was opened over `below`.
#[derive(Clone, Copy)]
struct Over {
    above: u64,
    below: u64,
    opened: u64,
    /// Last found covering it.
    covered: u64,
}

impl Over {
    /// Whether `below` is out of reach now. `covers`: of `above`, if it is there, whether it is on it.
    fn hides(&mut self, covers: Option<bool>, now: u64) -> bool {
        match covers {
            Some(true) => {
                self.covered = now;
                true
            }
            Some(false) => now.saturating_sub(self.opened) < OPENING_US,
            None => self.covered != 0 && now.saturating_sub(self.covered) < GONE_US,
        }
    }
}

/// Finds out that the title just opened a list over others ([`State::over`]). Its selection may be from long before,
/// when the app was started: the menu to confirm has no event of its own.
fn opened(base: usize, focus: &[(u64, u64)], now: u64) {
    let there: Vec<bool> = focus.iter().map(|&f| present(base, f)).collect();
    let mut st = state();
    let was_hidden = |st: &State, c: u64, us: u64| st.hidden.iter().any(|h| h.0 == c && now.saturating_sub(h.1) < us);
    let picked = st.picked.filter(|p| now.saturating_sub(p.2) < FOLLOWS_US).map(|p| p.0);
    let mut news = Vec::new();
    for (&(controller, _), _) in focus.iter().zip(&there).filter(|t| *t.1) {
        if picked == Some(controller) || !was_hidden(&st, controller, OPENED_US) {
            continue;
        }
        // What was behind one menu is behind the next too, though it was without the input in between.
        let known = |c: u64| st.over.iter().any(|o| o.below == c && o.above != controller);
        let behind: Vec<u64> = focus
            .iter()
            .zip(&there)
            .filter(|&(f, &there)| f.0 != controller && (known(f.0) || there && !was_hidden(&st, f.0, BEHIND_US)))
            .map(|(f, _)| f.0)
            .collect();
        news.push((controller, behind));
    }
    for (controller, behind) in &news {
        st.hidden.retain(|h| h.0 != *controller);
        st.over.retain(|o| o.above != *controller);
        st.over.extend(behind.iter().map(|&below| Over { above: *controller, below, opened: now, covered: 0 }));
    }
    let extra = st.over.len().saturating_sub(32);
    st.over.drain(..extra);
    if now.saturating_sub(st.hidden_at) >= HIDDEN_US {
        st.hidden_at = now;
        st.hidden.retain(|h| focus.iter().any(|f| f.0 == h.0));
        for (&f, _) in focus.iter().zip(&there).filter(|t| !*t.1) {
            st.hidden.retain(|h| h.0 != f.0);
            st.hidden.push((f.0, now));
        }
    }
    drop(st);
}

/// Something of `above` is on an item of `below`.
fn covers(above: &[[f32; 4]], below: &[[f32; 4]]) -> bool {
    above.iter().any(|&a| below.iter().any(|&b| a[2] * a[3] < b[2] * b[3] && beside(centre(a), b) == 0.0))
}

/// Of `lists`, the controllers the finger cannot reach: the title opened another over them, which is still there.
/// The arrows do not go there either, and what was opened no longer works once what is behind it was left: the house
/// to buy is the one selected there.
///
/// # Safety
/// As [`items`], for all of `lists`.
unsafe fn covered(base: usize, lists: &[(u64, u64)]) -> Vec<u64> {
    let now = now_us();
    let mut over = state().over.clone();
    let mut found = Vec::new();
    for o in &mut over {
        let list = |c: u64| lists.iter().find(|l| l.0 == c).map(|l| l.1);
        let Some(b) = list(o.below) else { continue };
        // SAFETY: the caller's.
        let places = |w: u64, not: u64| -> Vec<[f32; 4]> {
            let items = unsafe { items(base, w) }.into_iter().filter(|&i| !inside(i, not));
            items.filter_map(|i| unsafe { widget_bounds(base, i) }).collect()
        };
        let covers = list(o.above).map(|a| covers(&places(a, b), &places(b, 0)));
        if o.hides(covers, now) && !found.contains(&o.below) {
            found.push(o.below);
        }
    }
    for o in &mut state().over {
        if let Some(seen) = over.iter().find(|s| (s.above, s.below) == (o.above, o.below)) {
            o.covered = o.covered.max(seen.covered);
        }
    }
    found
}

/// The item `w` just selected is painted again, a few times: the title shows the highlight in a comment's row each
/// time it is selected, but it is seen only the first time.
fn again(base: usize, screens: u64, w: u64, now: u64) {
    static LAST: Mutex<(u64, u64, usize)> = Mutex::new((0, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if last.0 != w {
        *last = (w, now, 0);
    }
    if AGAIN_US.get(last.2).is_none_or(|&us| now.saturating_sub(last.1) < us) {
        return;
    }
    last.2 += 1;
    drop(last);
    let (mut parts, mut at) = (vec![w], 0);
    while at < parts.len() && parts.len() < 64 {
        parts.extend(children(base, parts[at]).into_iter().filter(|&c| visible(c)));
        at += 1;
    }
    parts.retain(|&c| on_screens(screens, c) && u32_at(c + 0x148) & DRAWS_NOTHING == 0);
    // SAFETY: widgets of these screens, on the thread that paints them; the function's first bytes were compared.
    unsafe {
        let invalidate: unsafe extern "C" fn(u64, u32) = std::mem::transmute(base + INVALIDATE);
        for c in parts {
            invalidate(c, LOOKS);
        }
    }
}

/// How far `at` is from `place`, 0 in it.
fn beside([x, y]: [f32; 2], [px, py, w, h]: [f32; 4]) -> f32 {
    (px - x).max(x - px - w).max(0.0).hypot((py - y).max(y - py - h).max(0.0))
}

/// The children of `w`: only what names `w` as its parent. Many widgets hold other things there.
fn children(base: usize, w: u64) -> Vec<u64> {
    let (count, at) = (u64::from(u32_at(w + 0x16c)), u64_at(w + 0x170));
    if count > 512 || !ptr_ok(at) {
        return Vec::new();
    }
    (0..count).map(|i| u64_at(at + i * 8)).filter(|&c| class(base, c).is_some() && u64_at(c + 0x70) == w).collect()
}

/// The lists that have the input on the screen of `root`: the controllers known, and all that are with them
/// under the same parents (`+0x70`, their children at `+0x60`).
fn lists(base: usize, root: u64, focus: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let active = |n: u64| {
        let input = u64_at(n + 0x48);
        class(base, n).is_some() && ptr_ok(input) && u8_at(input + 0x20) != 0
    };
    let list = |n: u64| {
        let w = holder_widget(n);
        let ours = class(base, n) == Some(CONTROLLER)
            && u32_at(n + 0x1a8) != 0
            && shown(base, w)
            && top(base, w) == root;
        ours.then_some((n, w))
    };
    let (mut nodes, mut found) = (Vec::new(), Vec::new());
    for &(controller, _) in focus {
        if !active(controller) || list(controller).is_none() {
            continue;
        }
        let mut at = controller;
        for _ in 0..8 {
            let parent = u64_at(at + 0x70);
            if parent == at || !active(parent) {
                break;
            }
            at = parent;
        }
        if !nodes.contains(&at) {
            nodes.push(at);
        }
    }
    let mut i = 0;
    while i < nodes.len() && nodes.len() < 128 {
        let node = nodes[i];
        i += 1;
        let (count, at) = (u64::from(u16_at(node + 0x68)), u64_at(node + 0x60));
        if count == 0 {
            found.extend(list(node));
        } else if count <= 64 && ptr_ok(at) {
            for child in (0..count).map(|i| u64_at(at + i * 8)) {
                if active(child) && u64_at(child + 0x70) == node && !nodes.contains(&child) {
                    nodes.push(child);
                }
            }
        }
    }
    found
}

/// What can be selected in the list `w`: of its own children, as the title looks for it. One that scrolls itself
/// has a single child, which holds them. A page in parts (a header, then a section) has them in the lists in that.
///
/// # Safety
/// `w` is a widget shown now, on the thread of its screens, with nothing under way in their tree.
unsafe fn items(base: usize, w: u64) -> Vec<u64> {
    // SAFETY: the caller's; children of a live widget, each with what is asked about (`+0x78`). First bytes compared.
    let selectable = |c: u64| unsafe {
        let selectable: unsafe extern "C" fn(u64) -> u8 = std::mem::transmute(base + SELECTABLE);
        selectable(c) != 0
    };
    let mut all = children(base, w);
    if scrolls(base, w) {
        all = all.into_iter().filter(|&c| visible(c)).flat_map(|c| children(base, c)).collect();
    }
    for _ in 0..3 {
        all.retain(|&c| visible(c));
        let found: Vec<u64> = all.iter().copied().filter(|&c| ptr_ok(u64_at(c + 0x78)) && selectable(c)).collect();
        if !found.is_empty() {
            return found;
        }
        all.retain(|&c| matches!(class(base, c), Some(SECTION | LONG_LIST)));
        all = all.into_iter().flat_map(|c| children(base, c)).collect();
    }
    Vec::new()
}

/// `item` is further down in the list `w` than [`SELECT_NEAREST`] looks.
fn nested(base: usize, w: u64, item: u64) -> bool {
    let parent = u64_at(item + 0x70);
    parent != w && !(scrolls(base, w) && u64_at(parent + 0x70) == w)
}

/// Selects the [`nested`] `item` of the list of `controller`: as [`SELECT_NEAREST`] does once it has found one,
/// but with its place in its own parent, as the title's event for a widget to select (`0x1418605d0`).
///
/// # Safety
/// As [`items`], for a controller with the input and one of its items.
///
/// Not `taking` over: only within its list, as the arrows do. False: not found there.
unsafe fn select(base: usize, controller: u64, item: u64, taking: bool) -> bool {
    // SAFETY: the caller's; first bytes compared.
    unsafe {
        let list_widget: unsafe extern "C" fn(u64) -> u64 = std::mem::transmute(base + LIST_WIDGET);
        let place: unsafe extern "C" fn(u64, u64, *mut i32, *mut i32, *mut i32, *mut i32) = std::mem::transmute(base + ITEM_PLACE);
        let context: unsafe extern "C" fn(u64) -> u64 = std::mem::transmute(base + CONTEXT);
        let focus: unsafe extern "C" fn(u64, u64, u64, i32, i32) = std::mem::transmute(base + FOCUS_WIDGET);
        let set_column: unsafe extern "C" fn(u64, i32) = std::mem::transmute(base + SET_COLUMN);
        let set_row: unsafe extern "C" fn(u64, i32) = std::mem::transmute(base + SET_ROW);
        let set_active: unsafe extern "C" fn(u64, u8) = std::mem::transmute(base + SET_ACTIVE);
        let no_repeat: unsafe extern "C" fn(u64) = std::mem::transmute(base + NO_REPEAT);
        let take_over: unsafe extern "C" fn(u64, u64) = std::mem::transmute(base + TAKE_OVER);
        let list = list_widget(u64_at(item + 0x70));
        if list == 0 {
            return false;
        }
        let (mut slot, mut line, mut column, mut row) = (-1, -1, -1, -1);
        place(list, item, &mut slot, &mut line, &mut column, &mut row);
        if !taking && slot < 0 {
            return false;
        }
        focus(controller + 0x78, context(u64_at(controller + 0x30)), item, slot, line);
        set_column(controller, column);
        set_row(controller, row);
        no_repeat(controller + 0x160);
        if taking {
            set_active(controller, 1);
            let parent = u64_at(controller + 0x70);
            if parent != 0 {
                take_over(parent, controller);
            }
        }
    }
    true
}

/// On the thread of `screens`, before their update: if they are the phone's, what the finger moved onto is
/// selected. Not amid their events: the title walks the widgets then.
fn point(base: usize, screens: u64) {
    let now = now_us();
    let (view, finger, mut focus, refused) = {
        let mut st = state();
        if !touch() || !(st.hover || st.tap.is_some()) || now.saturating_sub(st.pointed) < VIEW_US {
            return;
        }
        let (Some(view), Some(finger)) = (st.view, st.finger) else { return };
        // Not which thread it is: the screens' update is a job, on another one each frame.
        if now.saturating_sub(view.at) > VIEW_LASTS_US || !on_screens(screens, view.widget) {
            return;
        }
        st.pointed = now;
        (view, finger, st.focus.clone(), st.refused.clone())
    };
    // Not only as it is painted: a menu may have opened since.
    opened(base, &focus, now);
    let at = view.on_screen(finger.at);
    let mut lists = lists(base, view.root, &focus);
    // SAFETY: lists shown now, on the thread of their screens, before their update.
    let covered = unsafe { covered(base, &lists) };
    lists.retain(|l| !covered.contains(&l.0));
    // The title may have moved there last; a tap is for what is in front.
    focus.retain(|f| !covered.contains(&f.0));
    let now_selected = selected(base, &focus).filter(|&w| shown(base, w) && top(base, w) == view.root);
    let (mut count, mut best) = (0, None::<(f32, f32, u64, u64, [f32; 4])>);
    // SAFETY: lists shown now, on the thread of their screens, before their update.
    let found: Vec<(u64, bool, Vec<u64>)> = lists
        .into_iter()
        .map(|(n, list)| unsafe { (n, in_view(base, list, at), items(base, list)) })
        .collect();
    for &(controller, in_view, ref items) in &found {
        for &w in items.iter().filter(|w| !refused.contains(w)) {
            // Folded away, it has no size. SAFETY: as above, one of its items.
            let Some(place) = (unsafe { widget_bounds(base, w) }).filter(|p| p[2] > 1.0 && p[3] > 1.0) else { continue };
            count += 1;
            let (far, area) = (beside(at, place), place[2] * place[3]);
            if in_view && far <= NEAR && best.is_none_or(|b| (far, area) < (b.0, b.1)) {
                best = Some((far, area, controller, w, place));
            }
        }
    }
    let Some((.., controller, item, place)) = best else {
        // SAFETY: a widget shown now, on the thread of its screens.
        let over = now_selected.and_then(|w| unsafe { widget_bounds(base, w) }).is_some_and(|b| beside(at, b) == 0.0);
        let mut st = state();
        if count == 0 {
            // Looked at again each frame: it may still be opening.
            let since = *st.empty.get_or_insert(now);
            st.lead = now.saturating_sub(since) >= EMPTY_US;
        } else {
            (st.hover, st.lead, st.empty) = (false, false, None);
        }
        if over && let Some(tap) = &mut st.tap {
            tap.1 = true;
        }
        return;
    };
    {
        let mut st = state();
        (st.lead, st.empty) = (false, None);
        // Or something in it: some have parts that were selected once.
        if now_selected.is_some_and(|w| w == item || inside(w, item)) {
            (st.hover, st.asked) = (false, None);
            if let Some(tap) = &mut st.tap {
                tap.1 = true;
            }
            return;
        }
        let asks = match st.asked {
            Some((i, at, _)) if i == item && now.saturating_sub(at) < ASK_WAIT_US => return,
            Some((i, _, n)) if i == item => n + 1,
            _ => 1,
        };
        if asks > MOST_ASKS {
            st.asked = None;
            st.refused.push(item);
            drop(st);
            tracing::warn!("phone: {item:#x} of {controller:#x} does not take the selection");
            return;
        }
        st.asked = Some((item, now, asks));
    }
    let middle = centre(place);
    let left = now_selected.and_then(|w| focus.iter().rev().find(|f| f.1 == w)).map(|f| f.0);
    // Selected where it is: the title would scroll to it, and the finger be on another then, and so on.
    keep_around(base, item);
    // SAFETY: a list's controller with the input, on the thread of its screens, before their update; the title
    // calls it like this with a place in another list.
    unsafe {
        let unselect: unsafe extern "C" fn(u64, u8) = std::mem::transmute(base + UNSELECT);
        let leave: unsafe extern "C" fn(u64) = std::mem::transmute(base + LEAVE_LIST);
        for (other, _, items) in &found {
            if *other == controller {
                for &w in items.iter().filter(|&&w| w != item) {
                    unselect(w, 1);
                }
            } else if left == Some(*other) || u8_at(other + 0x1b1) != 0 {
                leave(*other);
            }
        }
        let nearest: unsafe extern "C" fn(u64, *const [f32; 2]) -> u8 = std::mem::transmute(base + SELECT_NEAREST);
        SELECTING.store(true, Ordering::Relaxed);
        // Over a page, it has taken over already; again, and the page is left.
        let within = !covered.is_empty() && u8_at(controller + 0x1b1) != 0 && select(base, controller, item, false);
        if within {
        } else if nested(base, holder_widget(controller), item) {
            select(base, controller, item, true);
        } else {
            nearest(controller, &middle);
        }
        SELECTING.store(false, Ordering::Relaxed);
    }
    let mut st = state();
    if st.again != item {
        st.again = 0;
    }
    st.picked = Some((controller, item, now_us()));
}

fn scrolls(base: usize, w: u64) -> bool {
    class(base, w).is_some() && u64_at(u64_at(w) + SCROLL_BY_SLOT) == (base + SCROLL_BY) as u64
}

fn in_scroller(base: usize, mut w: u64) -> bool {
    for _ in 0..32 {
        let parent = u64_at(w + 0x70);
        if parent == w || class(base, parent).is_none() {
            break;
        }
        w = parent;
        if scrolls(base, w) {
            return true;
        }
    }
    false
}

/// The player has `w` where it is now ([`THEIRS`]).
fn keep(w: u64) {
    keep_at(w, scrolled_to(w));
}

fn keep_at(w: u64, at: [f32; 2]) {
    let mut theirs = THEIRS.lock().unwrap_or_else(PoisonError::into_inner);
    theirs.retain(|t| t.0 != w);
    if theirs.len() >= 8 {
        theirs.remove(0);
    }
    theirs.push((w, at));
}

/// [`keep`]s all that `w` scrolls in.
fn keep_around(base: usize, mut w: u64) {
    for _ in 0..32 {
        let parent = u64_at(w + 0x70);
        if parent == w || class(base, parent).is_none() {
            break;
        }
        w = parent;
        if scrolls(base, w) {
            keep(w);
        }
    }
}

fn scrolled_to(w: u64) -> [f32; 2] {
    [f32_at(w + 0x3b0), f32_at(w + 0x3b4)]
}

/// The title made the page anew: it is at its start, not where it was `left`.
fn anew(now: [f32; 2], left: [f32; 2]) -> bool {
    now == [0.0; 2] && left.iter().any(|v| v.abs() >= 1.0)
}

/// The finger is in all that `w` scrolls in: what is scrolled out of there is not under it.
///
/// # Safety
/// As [`items`].
unsafe fn in_view(base: usize, mut w: u64, at: [f32; 2]) -> bool {
    for _ in 0..32 {
        let parent = u64_at(w + 0x70);
        if parent == w || class(base, parent).is_none() {
            break;
        }
        w = parent;
        // SAFETY: the caller's, for what it is in too.
        if scrolls(base, w) && unsafe { widget_bounds(base, w) }.is_some_and(|b| beside(at, b) > 0.0) {
            return false;
        }
    }
    true
}

/// How many items on the widgets of a long list move, for what is in view to be amid them: the items `first` to
/// `last` have widgets, of `total`; `middle` is the item in the middle of the view. 0: they are fine.
fn shift(first: i32, last: i32, total: i32, middle: f32) -> i32 {
    let shown = last - first + 1;
    if first < 0 || shown < 2 || total <= shown || !middle.is_finite() {
        return 0;
    }
    let to = (middle - (shown - 1) as f32 / 2.0).round().clamp(0.0, (total - shown) as f32) as i32;
    let by = to - first;
    // Not for every item passed; but to the very ends.
    if by.abs() >= (shown / 3).max(1) || (by != 0 && (to == 0 || to == total - shown)) { by } else { 0 }
}

/// What is in the scroller `w` has widgets where it is scrolled to: those of a long list are moved there. The title
/// does so only as the selection moves.
///
/// # Safety
/// As [`items`], for a `w` that [`scrolls`].
unsafe fn fill(base: usize, w: u64) {
    #[repr(C)]
    struct ShiftRows {
        table: usize,
        list: u64,
        by: i32,
        round: u8,
    }
    let Some(list) = children(base, w).into_iter().find(|&c| visible(c)) else { return };
    let total = u32_at(list + 0x1e0) as i32;
    if class(base, list) != Some(LONG_LIST) || total <= u32_at(list + 0x16c) as i32 {
        return;
    }
    let all = children(base, list);
    let (Some(&a), Some(&b)) = (all.first(), all.last()) else { return };
    // SAFETY: the caller's; first bytes compared.
    let (first, last, places) = unsafe {
        let index: unsafe extern "C" fn(u64) -> i32 = std::mem::transmute(base + ITEM_INDEX);
        (index(u64_at(a + 0xf8)), index(u64_at(b + 0xf8)), [w, a, b].map(|w| widget_bounds(base, w)))
    };
    let [Some(view), Some(a), Some(b)] = places else { return };
    if last - first + 1 != all.len() as i32 {
        return;
    }
    let [view, a, b] = [view, a, b].map(centre);
    let way = usize::from((b[1] - a[1]).abs() >= (b[0] - a[0]).abs());
    let middle = first as f32 + (view[way] - a[way]) / (b[way] - a[way]) * (last - first) as f32;
    let by = shift(first, last, total, middle);
    let now = now_us();
    let mut shifted = SHIFTED.lock().unwrap_or_else(PoisonError::into_inner);
    let waits = shifted.is_some_and(|(l, f, at)| l == list && f == first && now.saturating_sub(at) < SHIFT_WAIT_US);
    if by == 0 || waits {
        return;
    }
    *shifted = Some((list, first, now));
    drop(shifted);
    let event = ShiftRows { table: base + SHIFT_ROWS, list: u64_at(list + 0x1d0), by, round: 0 };
    // SAFETY: the event as the title makes it, copied before this returns; first bytes compared.
    unsafe {
        let events: unsafe extern "C" fn() -> u64 = std::mem::transmute(base + EVENTS);
        let send: unsafe extern "C" fn(u64, *const ShiftRows) = std::mem::transmute(base + SEND);
        let events = events();
        if ptr_ok(events) {
            send(events, &event);
        }
    }
}

/// The title's own range of `w`.
///
/// # Safety
/// As [`items`].
unsafe fn title_range(base: usize, w: u64) -> Option<[f32; 2]> {
    let mut range = [0.0f32; 2];
    // SAFETY: the caller's; first bytes compared.
    let known = unsafe {
        let get: unsafe extern "C" fn(u64, *mut [f32; 2]) -> u8 = std::mem::transmute(base + SCROLL_RANGE);
        get(w, &mut range) != 0
    };
    (known && range.iter().all(|r| r.is_finite())).then_some(range)
}

/// What scrolls under the finger, and which way (x, y): the topmost that can, first of what `lists` are in.
/// `across`: only sideways, or only up and down. `reach`: if nothing is under it, the nearest with a list in it is
/// taken this far above the finger: the foot of the screen is in nothing that scrolls. A page with a list in it and
/// nowhere to go hides the one behind it.
///
/// # Safety
/// As [`items`], for `root` and the widgets in it.
unsafe fn scroller(base: usize, root: u64, at: [f32; 2], lists: &[(u64, u64)], across: Option<bool>, reach: f32) -> Option<(u64, [f32; 2])> {
    let (mut open, mut seen, mut best) = (vec![root], 0, None::<(bool, u64, [f32; 2])>);
    let mut near = None::<(f32, u64, [f32; 2])>;
    let mut covered = false;
    while let Some(w) = open.pop()
        && seen < MOST_WIDGETS
    {
        seen += 1;
        // In the order they are painted in: the last is on top.
        open.extend(children(base, w).into_iter().filter(|&c| visible(c)).rev());
        // SAFETY: the caller's.
        if scrolls(base, w)
            && let Some(place) = unsafe { widget_bounds(base, w) }
        {
            // SAFETY: the caller's.
            let range = unsafe { title_range(base, w) }.unwrap_or_default();
            let has_list = lists.iter().any(|l| inside(l.1, w));
            let far = beside(at, place);
            let Some(way) = which_way(range, across) else {
                covered |= has_list && far == 0.0;
                continue;
            };
            if far == 0.0 {
                if best.is_none_or(|b| has_list >= b.0) {
                    best = Some((has_list, w, way));
                }
            } else if has_list && way[1] != 0.0 && far <= reach && at[1] > place[1] && near.is_none_or(|n| far <= n.0) {
                near = Some((far, w, way));
            }
        }
    }
    best.filter(|b| b.0 || !covered).map(|b| (b.1, b.2)).or(near.map(|n| (n.1, n.2)))
}

fn which_way([x, y]: [f32; 2], across: Option<bool>) -> Option<[f32; 2]> {
    if y.abs() >= 1.0 && across != Some(true) {
        Some([0.0, 1.0])
    } else {
        (x.abs() >= 1.0 && across != Some(false)).then_some([1.0, 0.0])
    }
}

/// [`scroller`] for the finger: not what is behind something the title opened. With the lists it can reach.
///
/// # Safety
/// As [`scroller`].
unsafe fn scroller_there(base: usize, root: u64, at: [f32; 2], focus: &[(u64, u64)], across: Option<bool>, reach: f32) -> (Vec<(u64, u64)>, Option<(u64, [f32; 2])>) {
    let mut lists = lists(base, root, focus);
    // SAFETY: the caller's.
    let (covered, mut found) = unsafe { (covered(base, &lists), scroller(base, root, at, &lists, across, reach)) };
    if !covered.is_empty() {
        lists.retain(|l| !covered.contains(&l.0));
        found = found.filter(|f| lists.iter().any(|l| inside(l.1, f.0)));
    }
    (lists, found)
}

/// The range of `w`; the last known while its list's widgets move on.
///
/// # Safety
/// As [`items`].
unsafe fn range_kept(base: usize, w: u64) -> Option<[f32; 2]> {
    // SAFETY: the caller's.
    let range = unsafe { title_range(base, w) };
    let kept = *RANGE.lock().unwrap_or_else(PoisonError::into_inner);
    match range {
        Some(r) if r.iter().any(|v| v.abs() >= 1.0) => {
            *RANGE.lock().unwrap_or_else(PoisonError::into_inner) = (w, r, now_us());
            range
        }
        _ if kept.0 == w && moving_on(w) => Some(kept.1),
        _ => range,
    }
}

/// The widgets of the list in the scroller `w` were just asked to move on, or it had a range a moment ago.
fn moving_on(w: u64) -> bool {
    if w == 0 || SCROLLED_LAST.lock().unwrap_or_else(PoisonError::into_inner).0 != w {
        return false;
    }
    let (last, _, at) = *RANGE.lock().unwrap_or_else(PoisonError::into_inner);
    shifting() || (last == w && now_us().saturating_sub(at) < RANGE_LASTS_US)
}

/// Scrolls `w` by `step`; `false` if it is at its end. `None`: it does not scroll now.
///
/// # Safety
/// As [`items`], for a `w` that [`scrolls`].
unsafe fn scroll(base: usize, w: u64, step: [f32; 2]) -> Option<bool> {
    // SAFETY: the caller's. As its own function for this does ([`SCROLL_BY`]), but for the one thing that asks
    // first: whether the pad's stick may.
    unsafe {
        let to: unsafe extern "C" fn(u64, *const [f32; 2], *const [f32; 2]) -> u8 = std::mem::transmute(base + SCROLL_TO);
        let scrolled: unsafe extern "C" fn(u64, u32) = std::mem::transmute(base + SCROLLED);
        let range = range_kept(base, w)?;
        let place = [f32_at(w + 0x3b0) + step[0], f32_at(w + 0x3b4) + step[1]];
        let went = place.iter().all(|p| p.is_finite()) && to(w, &place, &range) != 0;
        if went {
            keep(w);
            forget_shown(w);
            scrolled(w, 0);
            *SCROLLED_LAST.lock().unwrap_or_else(PoisonError::into_inner) = (w, now_us());
            // One of its own under way would go on from where it was.
            if u32_at(w + 0x39c) != 0 {
                *((w + 0x39c) as *mut u32) = 0;
                *((w + 0x3a0) as *mut u8) = 0;
            }
        }
        Some(went)
    }
}

/// What `w` still was to show ([`TO_SHOW`]) is dropped, as the title does once it moved for it: the player scrolls.
///
/// # Safety
/// As [`scroll`].
unsafe fn forget_shown(w: u64) {
    let [path, own, length, count, glides] = TO_SHOW.map(|at| w + at);
    if u64_at(path) != own || u64_at(count) == 0 {
        return;
    }
    // SAFETY: the caller's; its own fields, as `0x142a3f3b0` sets them.
    unsafe {
        *(length as *mut u32) = 0;
        *(count as *mut u64) = 0;
        *(glides as *mut u8) = 0;
    }
}

impl Scroll {
    /// The finger is at `to` now: how far to scroll.
    fn follow(&mut self, to: [f32; 2], now: u64) -> [f32; 2] {
        let us = now.saturating_sub(self.at).max(1) as f32;
        let step = [0, 1].map(|i| (self.finger[i] - to[i]) * self.way[i]);
        let new = 1.0 - (-us / SPEED_US).exp();
        self.speed = [0, 1].map(|i| self.speed[i] + (step[i] / us - self.speed[i]) * new);
        (self.finger, self.at) = (to, now);
        step
    }

    /// Let go: how far it glides now, and whether it still does after.
    fn glide(&mut self, now: u64) -> ([f32; 2], bool) {
        let slower = (-(now.saturating_sub(self.at) as f32) / FLING_US).exp();
        let step = self.speed.map(|v| v * FLING_US * (1.0 - slower));
        self.speed = self.speed.map(|v| v * slower);
        self.at = now;
        (step, self.speed[0].abs().max(self.speed[1].abs()) > FLING[0])
    }
}

/// The item `at` the finger that is about as wide as the screen: a page, a picture.
///
/// # Safety
/// As [`items`], for all of `lists`.
unsafe fn wide(base: usize, view: &View, at: [f32; 2], lists: &[(u64, u64)]) -> Option<u64> {
    // SAFETY: the caller's.
    let place = |w: u64| unsafe { widget_bounds(base, w) };
    let on = |w: &u64| place(*w).is_some_and(|p| beside(at, p) == 0.0);
    // The smallest there, as [`point`] takes.
    let area = |w: u64| place(w).map_or(f32::INFINITY, |p| p[2] * p[3]);
    let items = lists.iter().flat_map(|l| unsafe { items(base, l.1) }).filter(on);
    items.min_by(|&a, &b| area(a).total_cmp(&area(b))).filter(|&w| place(w).is_some_and(|p| p[2] >= WIDE * view.screen[0]))
}

/// [`roll`]'s part for the finger: what it drags follows it, and glides on once let go.
fn drag(base: usize, view: &View, finger: [f32; 2], focus: &[(u64, u64)], press: Option<Press>, fling: Option<Scroll>) {
    let now = now_us();
    let there = |w: u64| scrolls(base, w) && shown(base, w) && top(base, w) == view.root;
    let at = view.on_screen(finger);
    if let Some(press) = press {
        let next = match press.drag {
            Drag::Unknown => {
                let from = view.on_screen(press.from);
                let across = (at[0] - from[0]).abs() > (at[1] - from[1]).abs();
                // SAFETY: the phone's widgets shown now, on the thread of their screens, before their update.
                let (lists, found) = unsafe { scroller_there(base, view.root, from, focus, Some(across), FOOT) };
                // From here on: what it moved so far is not made up for.
                match found {
                    Some((widget, way)) => Drag::On(Scroll { widget, way, speed: [0.0; 2], finger: at, at: now }),
                    // SAFETY: as above.
                    None if across => unsafe { wide(base, view, from, &lists) }.map_or(Drag::Nothing, Drag::Swipe),
                    None => Drag::Nothing,
                }
            }
            Drag::Swipe(item) if (finger[0] - press.from[0]).abs() >= SWIPE => {
                let reach = unsafe { covered(base, &lists(base, view.root, focus)) };
                let focus: Vec<(u64, u64)> = focus.iter().copied().filter(|f| !reach.contains(&f.0)).collect();
                let on = selected(base, &focus).filter(|&w| w == item || inside(w, item));
                let mut st = state();
                if let Some(w) = on {
                    let controller = focus.iter().rev().find(|f| f.1 == w).map_or(0, |f| f.0);
                    // As a page: pulled to the left, the next one comes.
                    st.swipe = if finger[0] < press.from[0] { 1 } else { -1 };
                    st.picked = Some((controller, w, now));
                    st.again = 0;
                    drop(st);
                    // The page itself stays where it is.
                    keep_around(base, item);
                    Drag::Swiped
                } else {
                    // The arrows go to what is selected.
                    st.hover = true;
                    Drag::Swipe(item)
                }
            }
            Drag::Swipe(item) => Drag::Swipe(item),
            Drag::On(mut scroll) if there(scroll.widget) => {
                let step = scroll.follow(at, now);
                // SAFETY: as above, it scrolls and is shown.
                if step != [0.0, 0.0] && unsafe { self::scroll(base, scroll.widget, step) } != Some(true) {
                    // At its end it does not glide.
                    scroll.speed = [0.0; 2];
                }
                Drag::On(scroll)
            }
            // It follows again once it is back.
            Drag::On(scroll) if moving_on(scroll.widget) => Drag::On(scroll),
            _ => Drag::Nothing,
        };
        let mut st = state();
        if let Some(p) = &mut st.press
            && p.from == press.from
        {
            p.drag = next;
        }
    } else if let Some(mut fling) = fling {
        if !there(fling.widget) && moving_on(fling.widget) {
            // It catches up after.
            return;
        }
        let (step, mut on) = fling.glide(now);
        // SAFETY: as above.
        on &= there(fling.widget) && unsafe { scroll(base, fling.widget, step) } == Some(true);
        let mut st = state();
        // Put down meanwhile, the finger stopped it.
        if st.fling.is_some() {
            st.fling = on.then_some(fling);
            // Something else is under the finger.
            st.hover = true;
        }
    }
}

/// How far to scroll now of what is `left`, `us` after the last time.
fn glide(left: f32, us: u64) -> f32 {
    if left.abs() <= 2.0 {
        return left;
    }
    let step = left * (1.0 - (-(us as f32) / GLIDE_US).exp());
    step.abs().max(1.0).copysign(left)
}

/// A long list's widgets were just asked to move on.
fn shifting() -> bool {
    let shifted = *SHIFTED.lock().unwrap_or_else(PoisonError::into_inner);
    shifted.is_some_and(|s| now_us().saturating_sub(s.2) < SHIFT_WAIT_US)
}

/// On the thread of `screens`, before their update: [`fill`]s what the player scrolled, until it has settled.
fn refill(base: usize, screens: u64) {
    let (w, at) = *SCROLLED_LAST.lock().unwrap_or_else(PoisonError::into_inner);
    let now = now_us();
    if w == 0 || now.saturating_sub(at) > FILL_US {
        return;
    }
    let Some(view) = state().view else { return };
    if now.saturating_sub(view.at) > VIEW_LASTS_US || !on_screens(screens, view.widget) {
        return;
    }
    if scrolls(base, w) && shown(base, w) && top(base, w) == view.root {
        // SAFETY: it scrolls and is shown now, on the thread of its screens, before their update.
        unsafe { fill(base, w) };
        if shifting() {
            // Another item may be under the finger.
            state().hover = true;
        }
    }
}

/// On the thread of `screens`, before their update, if they are the phone's: the wheel scrolls what is under the
/// finger and leaves the selection alone. So does the finger itself ([`drag`]).
fn roll(base: usize, screens: u64) {
    let now = now_us();
    let (view, finger, focus, notches, rolling) = {
        let mut st = state();
        let press = st.press.filter(|p| p.far > DRAG && !matches!(p.drag, Drag::Nothing | Drag::Swiped));
        if st.wheel == 0 && st.roll.is_none() && press.is_none() && st.fling.is_none() {
            return;
        }
        let (Some(view), Some(finger)) = (st.view, st.finger) else { return };
        if !touch() || now.saturating_sub(view.at) > VIEW_LASTS_US {
            (st.wheel, st.roll, st.fling) = (0, None, None);
            return;
        }
        if !on_screens(screens, view.widget) {
            return;
        }
        if st.tap.is_some() {
            // A finger put down stops it.
            (st.wheel, st.roll, st.fling, st.hover) = (0, None, None, true);
            return;
        }
        if st.wheel != 0 && press.is_none() {
            st.fling = None;
        }
        if press.is_some() || st.fling.is_some() {
            st.wheel = 0;
            let (focus, fling) = (st.focus.clone(), st.fling);
            drop(st);
            return drag(base, &view, finger.at, &focus, press, fling);
        }
        (view, finger, st.focus.clone(), std::mem::take(&mut st.wheel), st.roll)
    };
    let at = view.on_screen(finger.at);
    let there = |w: u64| scrolls(base, w) && shown(base, w) && top(base, w) == view.root;
    let last = SCROLLED_LAST.lock().unwrap_or_else(PoisonError::into_inner).0;
    if moving_on(last) && !there(last) && rolling.is_none_or(|r| r.0 == last) {
        // It is back in a frame or two, and catches up.
        state().wheel += notches;
        return;
    }
    let mut rolling = rolling.filter(|r| there(r.0));
    if notches != 0 {
        // SAFETY: the phone's widgets shown now, on the thread of their screens, before their update.
        let (lists, found) = unsafe { scroller_there(base, view.root, at, &focus, None, f32::INFINITY) };
        let found = found.or_else(|| {
            let way = RANGE.lock().unwrap_or_else(PoisonError::into_inner).1;
            moving_on(last).then(|| which_way(way, None)).flatten().map(|way| (last, way))
        });
        let Some((w, way)) = found else {
            // SAFETY: as above.
            let places: Vec<[f32; 4]> = unsafe {
                lists.iter().flat_map(|l| items(base, l.1)).filter_map(|w| widget_bounds(base, w)).collect()
            };
            // SAFETY: as above.
            let on = selected(base, &focus).and_then(|w| unsafe { widget_bounds(base, w) });
            let all = !more(&places, on, view.screen[1], notches < 0);
            let mut st = state();
            st.roll = None;
            if !all {
                st.arrows = (st.arrows + notches).clamp(-10, 10);
            }
            return;
        };
        let by = way.map(|v| v * NOTCH * -notches as f32);
        rolling = Some(match rolling {
            // Turned back, the rest of the old way is dropped.
            Some((old, left, when)) if old == w && left[0] * by[0] + left[1] * by[1] > 0.0 => {
                (w, [left[0] + by[0], left[1] + by[1]], when)
            }
            _ => (w, by, now.saturating_sub(16_000)),
        });
    }
    let next = rolling.and_then(|(w, left, when)| {
        let step = left.map(|l| glide(l, now.saturating_sub(when)));
        // SAFETY: it scrolls and is shown now, on the thread of its screens, before their update.
        let went = unsafe { scroll(base, w, step) }?;
        let left = [left[0] - step[0], left[1] - step[1]];
        (went && left != [0.0, 0.0]).then_some((w, left, now))
    });
    let mut st = state();
    st.roll = next;
    // Something else is under the finger.
    st.hover = true;
}

/// There may be more to see that way (`down` or up): not all of `places` is on a screen this `high`, and the
/// selection `on` is not the last of them. From the last, the title's arrows go round to the first.
fn more(places: &[[f32; 4]], on: Option<[f32; 4]>, high: f32, down: bool) -> bool {
    let off = |p: &[f32; 4]| if down { p[1] + p[3] > high } else { p[1] < 0.0 };
    let past = |p: &[f32; 4], on: [f32; 4]| if down { p[1] > on[1] + 1.0 } else { p[1] < on[1] - 1.0 };
    places.is_empty() || (places.iter().any(off) && on.is_none_or(|on| places.iter().any(|p| past(p, on))))
}

/// The topmost layer of the phone's `root`, or 0.
fn layer(base: usize, root: u64) -> u64 {
    let children = |w: u64| {
        let (count, at) = (u64::from(u32_at(w + 0x16c)), u64_at(w + 0x170));
        (0..if count <= 64 && ptr_ok(at) { count } else { 0 }).map(move |i| u64_at(at + i * 8))
    };
    children(root)
        .flat_map(children)
        .find(|&w| class(base, w) == Some(LAYER.0) && u32_at(w + 0x134) == LAYER.1 && visible(w))
        .unwrap_or(0)
}

fn colour(held: bool) -> u32 {
    let rest = f32::from_bits(OPACITY.load(Ordering::Relaxed));
    // Pressed it is more solid. Before its colour, as the title's fills have them (0xAARRGGBB).
    let solid = if held { rest + (1.0 - rest) * 0.6 } else { rest };
    ((solid * 255.0).round() as u32) << 24 | COLOUR.load(Ordering::Relaxed)
}

/// How solid the dot is from now on (0 to 1).
pub fn set_opacity(share: f32) {
    OPACITY.store(share.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
}

/// The dot's colour from now on (0xRRGGBB).
pub fn set_colour(rgb: u32) {
    COLOUR.store(rgb & 0x00ff_ffff, Ordering::Relaxed);
}

/// The dot's size this long after the finger was put down, 1 at rest: quickly up, gently back.
fn pulse(age: u64) -> f32 {
    let up = if age < PULSE_UP_US {
        let left = 1.0 - age as f32 / PULSE_UP_US as f32;
        1.0 - left * left
    } else {
        let left = 1.0 - ((age - PULSE_UP_US) as f32 / PULSE_DOWN_US as f32).min(1.0);
        left * left * (3.0 - 2.0 * left)
    };
    1.0 + PULSE * up
}

/// The dot as it should be drawn now.
fn dot(st: &State, now: u64) -> Option<Dot> {
    let (view, finger) = (st.view?, st.finger?);
    if !st.used || !touch() || !OUT.load(Ordering::Relaxed) {
        return None;
    }
    let scale = [view.screen[0] / view.canvas[0], view.screen[1] / view.canvas[1]];
    let radius = DOT * st.pressed_at.map_or(1.0, |at| pulse(now.saturating_sub(at)));
    Some(([finger.at[0] * scale[0], finger.at[1] * scale[1]], [radius * scale[0], radius * scale[1]], colour(finger.held)))
}

#[repr(C, align(16))]
struct Fill {
    colour: u32,
    texture: *const c_void,
}
#[repr(C, align(16))]
struct Border([u64; 6]);

/// A widget is about to be painted: `rcx` the widget.
unsafe extern "C" fn before_paint(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let widget = unsafe { (*regs).rcx };
    if widget == 0 || widget != DOT_LAYER.load(Ordering::Relaxed) {
        return;
    }
    let base = BASE.load(Ordering::Acquire);
    let dot = {
        let mut st = state();
        st.drawn = dot(&st, now_us());
        st.drawn
    };
    let painter = widget + 0xc8;
    // SAFETY: the widget being painted, on the thread that paints it, as the title's own rectangles are; every
    // function's first bytes were compared.
    unsafe {
        let ready: unsafe extern "C" fn(u64) -> u8 = std::mem::transmute(base + PAINTER_READY);
        let clear: unsafe extern "C" fn(u64) = std::mem::transmute(base + PAINTER_CLEAR);
        type Draw = unsafe extern "C" fn(u64, *const [f32; 2], *const [f32; 2], *const Fill, *const Border, f32, f32, f32, f32);
        let draw: Draw = std::mem::transmute(base + DRAW_ROUNDED);
        if ready(painter) != 0 {
            clear(painter);
            if let Some(([x, y], [rx, ry], colour)) = dot {
                let fill = Fill { colour, texture: std::ptr::null() };
                // Two radii, across and up, for all four corners: each is then an arc in two parts. A radius for
                // each corner has them in one part each, which is no circle.
                draw(painter, &[x - rx, y - ry], &[rx * 2.0, ry * 2.0], &fill, &Border([0; 6]), rx, ry, -1.0, -1.0);
            }
        }
    }
}

/// Each input update: whether the phone is out.
pub fn set_out(out: bool) {
    if OUT.swap(out, Ordering::Relaxed) == out {
        return;
    }
    let mut st = state();
    // Opening it selected something before this was known.
    (st.finger, st.view, st.drawn, st.pressed_at) = (None, None, None, None);
    st.used = false;
    (st.hover, st.tap, st.asked, st.lead, st.empty) = (false, None, None, false, None);
    (st.wheel, st.arrows, st.roll, st.press, st.fling) = (0, 0, None, None, None);
    st.refused.clear();
    (st.picked, st.again, st.swipe, st.hidden_at) = (None, 0, 0, 0);
    st.hidden.clear();
    st.over.clear();
    if !out {
        THEIRS.lock().unwrap_or_else(PoisonError::into_inner).clear();
        // The layer may be gone when the phone next comes out.
        DOT_LAYER.store(0, Ordering::Relaxed);
    }
}

unsafe extern "C" fn on_target(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let regs = unsafe { &*regs };
    focused(regs.rcx, u64_at(regs.rdx));
}
unsafe extern "C" fn on_widget(regs: *mut Regs) {
    // SAFETY: as above.
    let regs = unsafe { &*regs };
    focused(regs.rcx.wrapping_sub(0x78), regs.r8);
}

/// The finger just selected something, and what the title does now may follow from that.
fn following() -> bool {
    state().picked.is_some_and(|p| now_us().saturating_sub(p.2) < FOLLOWS_US)
}

/// On the thread of `screens`, before their update: a list the title made anew because of what the finger selected
/// in it (it moves a long list's widgets, and the list is at its start) is put back where it was.
fn steady(base: usize, screens: u64) {
    let Some(view) = state().view else { return };
    if !touch() || !following() || !on_screens(screens, view.widget) {
        return;
    }
    let theirs = THEIRS.lock().unwrap_or_else(PoisonError::into_inner).clone();
    for (w, left) in theirs {
        let now = if scrolls(base, w) { scrolled_to(w) } else { continue };
        let step = [left[0] - now[0], left[1] - now[1]];
        if step.iter().all(|v| v.abs() < 1.0) || !shown(base, w) || top(base, w) != view.root {
            continue;
        }
        // SAFETY: it scrolls and is shown now, on the thread of its screens, before their update.
        let went = unsafe { scroll(base, w, step) };
        let to = scrolled_to(w);
        // As far as it goes yet; the rest once it has its size again.
        if went.is_some() && to != left {
            keep_at(w, left);
        }
    }
}

/// Whether the title is to leave the scroller `w` where it is.
fn stays(w: u64) -> bool {
    if !touch() || !OUT.load(Ordering::Relaxed) {
        return false;
    }
    let now = scrolled_to(w);
    // Before the lock: [`focused`] takes the two the other way round.
    let follows = following();
    let left = {
        let mut theirs = THEIRS.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(i) = theirs.iter().position(|t| t.0 == w) else { return false };
        // Then it is for the title to find the way back; or for [`steady`], which has to know where to.
        match theirs[i].1 {
            left if !anew(now, left) => now,
            left if follows => left,
            _ => theirs.remove(i).1,
        }
    };
    left == now
}

unsafe extern "C" fn on_show_item(regs: *mut Regs) {
    static NO_PATH: [u64; 2] = [0; 2];
    // SAFETY: `callhook`'s saved registers.
    let regs = unsafe { &mut *regs };
    if u64_at(regs.rdx + 8) != 0 && stays(regs.rcx) {
        regs.rdx = NO_PATH.as_ptr() as u64;
    }
}

unsafe extern "C" fn on_show_part(regs: *mut Regs) {
    thread_local!(static PART: std::cell::Cell<[f32; 2]> = const { std::cell::Cell::new([0.0; 2]) });
    // SAFETY: as above.
    let regs = unsafe { &mut *regs };
    let w = regs.rcx;
    if !stays(w) {
        return;
    }
    // Where it is already. SAFETY: the title is about to ask the same of it.
    let Some(range) = (unsafe { title_range(BASE.load(Ordering::Acquire), w) }) else { return };
    let part = [0, 1].map(|i| {
        let part = f32_at(w + 0x3b0 + 4 * i as u64) / range[i];
        if part.is_finite() { part.clamp(0.0, 1.0) } else { 0.0 }
    });
    // Read before this thread comes here again.
    PART.with(|p| {
        p.set(part);
        regs.rdx = p.as_ptr() as u64;
    });
}

/// A controller selects `widget`, or nothing (0).
fn focused(controller: u64, widget: u64) {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || class(base, controller) != Some(CONTROLLER) {
        return;
    }
    let selecting = SELECTING.load(Ordering::Relaxed);
    let mut st = state();
    let picked = st.picked.filter(|p| !selecting && now_us().saturating_sub(p.2) < FOLLOWS_US);
    let before = st.focus.iter().position(|f| f.0 == controller).map(|i| st.focus.remove(i).1);
    if widget != 0 {
        // The title does not say again what a page that is still there has selected when it is back.
        st.focus.retain(|f| alive(base, f.0));
        if st.focus.len() >= MOST_CONTROLLERS {
            st.focus.remove(0);
        }
        // A list that follows another does not have the selection: the contacts' letters, with the contacts.
        let last = st.focus.iter().position(|f| picked.is_some_and(|p| p.0 == f.0 && p.0 != controller));
        let at = last.unwrap_or(st.focus.len());
        st.focus.insert(at, (controller, widget));
    }
    st.moves += 1;
    if let Some((by, item, _)) = picked {
        if by == controller {
            // Back to the first contact of that letter, say: the finger is still on its item.
            if widget != item && st.again != item {
                (st.again, st.hover) = (item, true);
            }
        } else {
            // Only what it is in may move, to show it.
            THEIRS.lock().unwrap_or_else(PoisonError::into_inner).retain(|t| !inside(widget, t.0));
        }
    } else if !selecting {
        st.picked = None;
        // A long list's widgets moved on: not a selection of its own.
        if before != Some(widget) && !shifting() {
            // A page opened or the arrows: the title shows what it selected.
            THEIRS.lock().unwrap_or_else(PoisonError::into_inner).clear();
        }
    }
}

/// The hooks, on functions whose first bytes are compared.
///
/// # Safety
/// The image before the title runs.
pub(super) unsafe fn install(base: usize) {
    let called: [(usize, &[u8]); 22] = [
        (ITEM_PLACE, &ITEM_PLACE_PROLOGUE),
        (LIST_WIDGET, &LIST_WIDGET_PROLOGUE),
        (CONTEXT, &CONTEXT_PROLOGUE),
        (SET_COLUMN, &SET_COLUMN_PROLOGUE),
        (SET_ROW, &SET_ROW_PROLOGUE),
        (SET_ACTIVE, &SET_ACTIVE_PROLOGUE),
        (NO_REPEAT, &NO_REPEAT_PROLOGUE),
        (TAKE_OVER, &TAKE_OVER_PROLOGUE),
        (ITEM_INDEX, &ITEM_INDEX_PROLOGUE),
        (SEND, &SEND_PROLOGUE),
        (EVENTS, &EVENTS_PROLOGUE),
        (SCROLL_RANGE, &SCROLL_RANGE_PROLOGUE),
        (SCROLL_TO, &SCROLL_TO_PROLOGUE),
        (SCROLLED, &SCROLLED_PROLOGUE),
        (UNSELECT, &UNSELECT_PROLOGUE),
        (LEAVE_LIST, &LEAVE_LIST_PROLOGUE),
        (SELECT_NEAREST, &SELECT_NEAREST_PROLOGUE),
        (SELECTABLE, &SELECTABLE_PROLOGUE),
        (INVALIDATE, &INVALIDATE_PROLOGUE),
        (PAINTER_READY, &PAINTER_READY_PROLOGUE),
        (PAINTER_CLEAR, &PAINTER_CLEAR_PROLOGUE),
        (DRAW_ROUNDED, &DRAW_ROUNDED_PROLOGUE),
    ];
    for (at, prologue) in called {
        // SAFETY: the mapped image.
        if unsafe { std::slice::from_raw_parts((base + at) as *const u8, prologue.len()) } != prologue {
            tracing::warn!("phone: the function at {at:#x} is not the one known");
            return;
        }
    }
    let hooks: [(usize, &[u8], callhook::Before); 7] = [
        // Behind its first pushes: the launchers' own menu mouse compares those and gives up if they are changed.
        (FWUI_CTRL_SET_TARGET + FWUI_CTRL_SET_TARGET_PROLOGUE.len(), &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38], on_target),
        (FOCUS_WIDGET, &FOCUS_WIDGET_PROLOGUE, on_widget),
        (PAINT, &PAINT_PROLOGUE, before_paint),
        (PAINT_PASS, &PAINT_PASS_PROLOGUE, before_paint_pass),
        (SCREENS_UPDATE, &SCREENS_UPDATE_PROLOGUE, before_update),
        (SHOW_ITEM, &SHOW_ITEM_PROLOGUE, on_show_item),
        (SHOW_PART, &SHOW_PART_PROLOGUE, on_show_part),
    ];
    for (at, prologue, before) in hooks {
        // SAFETY: the caller's; whole pushes each.
        if let Err(e) = unsafe { callhook::hook_entry(base + at, prologue, before) } {
            tracing::warn!("phone: no hook at {at:#x} ({e})");
            return;
        }
    }
    tracing::info!("phone: hooks placed");
}

#[cfg(test)]
mod tests {
    use super::{CONTROLLER, FLING, GONE_US, NEAR, NOTCH, OPENING_US, Over, Scroll, View, anew, beside, centre, glide, selected, shift, stops, way, which_way};

    const LIST: [[f32; 4]; 3] = [[24.0, 211.0, 784.0, 176.0], [24.0, 83.0, 784.0, 176.0], [24.0, 339.0, 784.0, 176.0]];

    #[test]
    fn the_finger_pulls_the_selection() {
        let go = |x: f32, y: f32| way([x, y], &LIST, true);
        assert_eq!(go(416.0, 299.0), [0, 0]);
        assert_eq!(go(416.0, 340.0), [0, 0]);
        assert_eq!(go(416.0, 380.0), [0, 1]);
        assert_eq!(go(416.0, 180.0), [0, -1]);
        // Aside in a list is still its row.
        assert_eq!(go(700.0, 299.0), [0, 0]);
    }

    #[test]
    fn past_the_last_asks_the_phone() {
        let last = [LIST[2], LIST[0], LIST[1]];
        assert_eq!(way([416.0, 540.0], &last, true), [0, 0]);
        assert_eq!(way([416.0, 600.0], &last, true), [0, 1]);
        assert_eq!(way([416.0, 600.0], &last, false), [0, 0]);
    }

    /// The home screen, recorded: beside the last column or row the selection went around for ever.
    #[test]
    fn beside_the_icons_the_selection_rests() {
        let icons: Vec<[f32; 4]> =
            (0..14).map(|i| [96.0 + 176.0 * (i % 4) as f32, 489.0 + 176.0 * (i / 4) as f32, 144.0, 144.0]).collect();
        for at in [[0.0, 1054.0], [0.0, 1140.0], [864.0, 867.0], [864.0, 600.0], [10.0, 495.0], [864.0, 1089.0]] {
            for from in 0..icons.len() {
                let mut i = from;
                let steps = (0..20)
                    .take_while(|_| {
                        let mut places = icons.clone();
                        places.swap(0, i);
                        let [x, y] = way(at, &places, true);
                        // As the phone moves: along the order sideways, a row up or down.
                        let next = i as i32 + x + 4 * y;
                        if (x, y) != (0, 0) && (0..14).contains(&next) {
                            i = next as usize;
                            return true;
                        }
                        false
                    })
                    .count();
                assert!(steps < 8, "from {from} to {at:?}");
            }
        }
    }

    #[test]
    fn only_a_fast_glide_takes_the_tap() {
        assert!(stops([0.0, -2000e-6]));
        assert!(!stops([0.0, 100e-6]) && !stops([0.0; 2]));
    }

    #[test]
    fn the_finger_is_on_the_item_or_just_beside_it() {
        let icon = [57.0, 326.0, 85.0, 96.0];
        assert_eq!(beside([100.0, 374.0], icon), 0.0);
        assert!(beside([150.0, 374.0], icon) < NEAR && beside([100.0, 430.0], icon) < NEAR);
        // Amid four of them, as they are on the home screen, it is on one; past the next one's edge not on this.
        assert!(beside([151.5, 432.5], icon) < NEAR);
        assert!(beside([163.0, 374.0], icon) > NEAR && beside([100.0, 443.0], icon) > NEAR);
    }

    #[test]
    fn a_notch_ends_where_it_should() {
        for (way, us) in [(1.0, 28_000), (-1.0, 8_000), (1.0, 100_000)] {
            let (mut left, mut gone, mut times) = (NOTCH * way, 0.0, 0);
            while left != 0.0 {
                let step = glide(left, us);
                assert!(step * way > 0.0 && step.abs() <= left.abs());
                (left, gone, times) = (left - step, gone + step, times + 1);
            }
            assert!((gone - NOTCH * way).abs() < 0.01 && times * us < 600_000, "{gone} in {times}");
        }
    }

    fn dragged(step: f32, frames: u64, us: u64) -> (Scroll, f32) {
        let mut scroll = Scroll { widget: 1, way: [0.0, 1.0], speed: [0.0; 2], finger: [200.0, 900.0], at: 0 };
        let mut gone = 0.0;
        for i in 1..=frames {
            let [x, y] = scroll.follow([200.0 + i as f32, 900.0 - step * i as f32], i * us);
            assert_eq!(x, 0.0);
            gone += y;
        }
        (scroll, gone)
    }

    #[test]
    fn what_is_dragged_follows_the_finger_and_glides_on() {
        // Up with the finger is further down the list.
        let (mut scroll, gone) = dragged(20.0, 12, 25_000);
        assert!((gone - 240.0).abs() < 0.01);
        let (mut now, mut before, mut far) = (scroll.at, f32::INFINITY, 0.0);
        loop {
            now += 25_000;
            let ([_, step], on) = scroll.glide(now);
            assert!(step > 0.0 && step < before, "ever slower");
            (before, far) = (step, far + step);
            if !on {
                break;
            }
        }
        // 800 units a second, half a second's worth; it ends within a few seconds.
        assert!((370.0..=400.0).contains(&far) && now - 300_000 < 2_500_000, "{far} in {now}");
    }

    #[test]
    fn held_still_before_it_is_let_go_nothing_glides() {
        let (mut scroll, _) = dragged(20.0, 12, 25_000);
        for _ in 0..10 {
            scroll.follow(scroll.finger, scroll.at + 25_000);
        }
        assert!(scroll.speed[1].abs() < FLING[0] * 4.0, "{:?}", scroll.speed);
    }

    /// The lists as recorded: 17 widgets for 32 messages, six for a feed of 100 posts.
    #[test]
    fn a_long_list_has_its_widgets_where_it_is_scrolled_to() {
        assert_eq!(shift(0, 16, 32, 2.0), 0);
        assert_eq!(shift(0, 16, 32, 11.0), 0);
        assert_eq!(shift(0, 16, 32, 13.0), 5);
        assert_eq!(shift(4, 20, 32, 31.0), 11);
        assert_eq!(shift(14, 30, 32, 30.0), 1);
        assert_eq!(shift(15, 31, 32, 31.0), 0);
        assert_eq!(shift(15, 31, 32, 0.0), -15);
        assert_eq!(shift(0, 5, 100, 0.0), 0);
        assert_eq!(shift(0, 5, 100, 3.9), 0);
        assert_eq!(shift(0, 5, 100, 4.0), 2);
        assert_eq!(shift(0, 5, 100, 400.0), 94);
        // All have widgets; none has; nothing is placed yet.
        assert_eq!(shift(0, 16, 17, 16.0), 0);
        assert_eq!(shift(-1, -1, 32, 3.0), 0);
        assert_eq!(shift(0, 16, 32, f32::NAN), 0);
    }

    #[test]
    fn a_page_made_anew_is_not_where_it_was_left() {
        assert!(anew([0.0, 0.0], [0.0, 1749.0]));
        assert!(!anew([0.0, 0.0], [0.0, 0.0]), "left at its start");
        assert!(!anew([0.0, 500.0], [0.0, 758.0]), "only shorter now");
    }

    #[test]
    fn a_drag_goes_the_way_it_scrolls() {
        assert_eq!(which_way([0.0, 300.0], Some(false)), Some([0.0, 1.0]));
        assert_eq!(which_way([0.0, 300.0], Some(true)), None);
        assert_eq!(which_way([300.0, 0.0], Some(false)), None);
        assert_eq!(which_way([300.0, 300.0], None), Some([0.0, 1.0]));
        assert_eq!(which_way([300.0, 300.0], Some(true)), Some([1.0, 0.0]));
    }

    /// The first icon as recorded, where the dot was seen two thirds of the way to it.
    #[test]
    fn the_wheel_does_not_go_round_at_either_end() {
        let places = [[0.0, -300.0, 400.0, 500.0], [0.0, 200.0, 400.0, 500.0], [0.0, 700.0, 400.0, 400.0]];
        let more = |on: usize, down| super::more(&places, Some(places[on]), 1024.0, down);
        assert!(more(0, true) && more(1, true) && !more(2, true));
        assert!(!more(0, false) && more(1, false) && more(2, false));
        // All of it is on the screen.
        assert!(!super::more(&places[1..2], Some(places[1]), 1024.0, true));
        // Nothing known of the list: the arrows as they are.
        assert!(super::more(&[], None, 1024.0, true));
    }

    /// As recorded: a house's page in the real estate app, with the menu at its foot (Buy, or Confirm and Cancel).
    #[test]
    fn a_menu_hides_the_page_while_it_slides_in_and_for_a_moment_without_the_input() {
        let mut o = Over { above: 1, below: 2, opened: 1_000_000, covered: 0 };
        assert!(o.hides(Some(false), 1_100_000));
        assert!(o.hides(Some(true), 1_300_000));
        assert!(o.hides(None, 1_320_000));
        assert!(!o.hides(None, 1_300_000 + GONE_US));
        // Beside it, not over it.
        assert!(!o.hides(Some(false), 1_000_000 + OPENING_US));
        assert!(!Over { above: 1, below: 2, opened: 1_000_000, covered: 0 }.hides(None, 1_100_000));
    }

    #[test]
    fn a_menu_over_a_page_hides_it() {
        let page = [[0.0, 318.0, 512.0, 893.0], [0.0, 1211.0, 512.0, 893.0]];
        let menu = [[24.0, 766.0, 465.0, 70.0], [24.0, 846.0, 465.0, 70.0]];
        assert!(super::covers(&menu, &page) && !super::covers(&page, &menu));
        // Not yet there, or away again.
        assert!(!super::covers(&[[280.0, 2790.0, 465.0, 70.0]], &page));
        // Two lists beside each other.
        assert!(!super::covers(&[[24.0, 100.0, 465.0, 70.0]], &menu));
    }

    #[test]
    fn a_part_folded_away_and_a_freed_controller_do_not_hold_the_finger() {
        let table = Box::leak(Box::new(0u64)) as *const u64 as usize;
        let base = table - CONTROLLER as usize;
        let make = |class: usize, size: [f32; 2], parent: Option<u64>| {
            let at = Box::leak(Box::new([0u64; 0x40])).as_mut_ptr() as u64;
            // SAFETY: 0x200 bytes of its own.
            unsafe {
                *(at as *mut u64) = class as u64;
                *((at + 0x70) as *mut u64) = parent.unwrap_or(at);
                *((at + 0x118) as *mut [f32; 4]) = [size[0], size[1], 1.0, 1.0];
                *((at + 0x153) as *mut u8) = 1;
                *((at + 0x155) as *mut u8) = 1;
            }
            at
        };
        let screen = make(table, [512.0, 1024.0], None);
        let (buy, folded) = (make(table, [784.0, 105.0], Some(screen)), make(table, [0.0, 0.0], Some(screen)));
        let (page, menu, freed) = (make(table, [0.0; 2], None), make(table, [0.0; 2], None), make(0, [0.0; 2], None));
        assert_eq!(selected(base, &[(page, buy), (menu, folded)]), Some(buy));
        assert_eq!(selected(base, &[(menu, folded), (page, buy)]), Some(buy));
        assert_eq!(selected(base, &[(page, buy), (freed, screen)]), Some(buy));
        assert_eq!(selected(base, &[(freed, buy), (menu, folded)]), None);
    }

    #[test]
    fn a_press_makes_the_dot_grow_and_settle() {
        use super::{PULSE, PULSE_DOWN_US, PULSE_UP_US, pulse};
        assert_eq!(pulse(0), 1.0);
        assert!((pulse(PULSE_UP_US) - (1.0 + PULSE)).abs() < 0.001);
        // Exactly its size again, or it would be drawn anew forever.
        assert_eq!(pulse(PULSE_UP_US + PULSE_DOWN_US), 1.0);
        assert_eq!(pulse(u64::MAX), 1.0);
    }

    #[test]
    fn the_dot_is_on_what_is_selected() {
        let mut view = View {
            widget: 0,
            root: 0,
            list: 0,
            at: 0,
            scrolled: [0.0; 2],
            centre: centre([57.0, 326.0, 85.3, 96.0]),
            canvas: [864.0, 1536.0],
            screen: [512.0, 1024.0],
            layer: 0,
        };
        view.centre = view.in_app(view.centre);
        let [x, y] = view.in_app([57.0, 326.0]);
        let place = centre([x, y, 144.0, 144.0]);
        assert!((place[0] - view.centre[0]).abs() < 1.0 && (place[1] - view.centre[1]).abs() < 1.0);
        let drawn = view.on_screen(view.centre);
        assert!((drawn[0] - 99.7).abs() < 0.5 && (drawn[1] - 374.0).abs() < 0.5);
    }
}
