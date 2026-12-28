//! Hands the multi-style icon movie to the title and switches live on-screen
//! button prompts when controllers connect or disconnect mid-game.
//!
//! 1. [`movie_address`] intercepts Scaleform's `URLBuilder::BuildURL` pointer.
//!    When the streaming store hands over the icon movie, we synthesize a single
//!    multi-style `.gfx` containing the initial style on the real shape ids plus
//!    auxiliary `DefineShape3` tags (at unused high character ids) for the other
//!    styles (`Xbox`, `KeyCaps`, `PlayStation`).
//! 2. [`define_shape_3_hook`] (in `SWF_TagLoaderTable[32]`) and
//!    [`swf_shape_get_bounds_hook`] (`SwfShapeCharacterDef` vtable `+0x38`) capture
//!    each icon shape's `SwfShapeCharacterDef*` and all three immutable
//!    `ShapeMeshProvider*`s natively parsed by Scaleform, pinning each provider
//!    with an extra `AddRef` so it stays valid for the process lifetime.
//! 3. When [`set_auto_style`], [`set_mode`], or [`set_icons`] changes the active
//!    style, [`entry_changes_hook`] (`Renderer2DImpl::EntryChanges`, running on
//!    Scaleform's render thread) atomically swaps every live `SwfShapeCharacterDef`
//!    and every live `TreeShape::NodeData` in every active `TreeCacheRoot`, destroys
//!    their old `TreeCacheShape`/`TreeCacheShapeLayer` nodes via `EntryDestroy`,
//!    and asks each parent `TreeCacheContainer` to rebuild them cleanly at exact
//!    Z-order. [`tree_shape_update_cache_hook`] catches previously hidden or
//!    detached `TreeShape`s the first time they become visible.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::{CString, c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use larp_formats::gfx;
use larp_loader::{LoadedImage, SlotError};

use super::{
    Glyph, HookOffsets, LiveTagSpec, PromptContext, PromptMode, Refusal, STYLE_COUNT, Style,
    build_multi_style_for_context, font::Fonts, keys_rev,
};

/// The size of the buffer a string's text is read into: text of 511 bytes
/// and its NUL at most.
const TEXT_BUFFER_BYTES: usize = 512;
/// The largest movie copied: the icon movie is 28 KB (Series 1.0.2.1), and
/// a larger one costs a copy and a parse on the loading thread for nothing.
const LARGEST_MOVIE_BYTES: usize = 256 << 10;
/// The most distinct icon movies redrawn in one run; the title has one.
const MOST_DRAWN: usize = 8;
/// The most places in the store remembered at once; the oldest go first.
const MOST_STORED: usize = 64;
/// A UI runtime string is a pointer to a block, with flags in these bits
/// (seen in the strings the title passes, Series 1.0.2.1).
const STRING_FLAG_MASK: usize = 3;
/// Where the text starts in a string's block, after a size and a count
/// (seen there too).
const STRING_TEXT_OFFSET_BYTES: usize = 12;

/// Scaleform `TreeCacheContainer::HandleChanges` flag for child list rebuild (`Change_Child`).
const CHANGE_CHILD: u32 = 0x100;
/// Scaleform `TreeCacheRoot::AddToUpdate` flag to rebuild parent render bundles.
const UPDATE_BUNDLE_REBUILD: u32 = 0x0200_0000;
/// Number of consecutive `EntryChanges` frames swept after a live style change
/// so even animating/fading icons cloned mid-frame in the UI snapshot are caught.
const LIVE_SWEEP_FRAMES: u8 = 3;
/// Number of render frames a superseded font/atlas/provider generation is kept
/// alive before `Release` so in-flight Scaleform snapshots never hit UAF/flicker (`PEG-16`).
pub(crate) const RETIRE_DELAY_FRAMES: u8 = 8;
/// Minimum stable hold time and minimum interval between live Scaleform icon
/// swaps so dual-input tools (e.g. wired DualSense + DS4Windows virtual Xbox)
/// cannot thrash icon rebuilds every frame and crash Scaleform (`12-funk-larp 793f3d41`).
const SWAP_DEBOUNCE_MS: u64 = 200;
const SWAP_COOLDOWN_MS: u64 = 500;
static APPLIED_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
static LAST_SWAP_MS: AtomicU64 = AtomicU64::new(0);
static PENDING_STYLE: AtomicU8 = AtomicU8::new(u8::MAX);
static PENDING_SINCE_MS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_CONTEXT: AtomicU8 = AtomicU8::new(PromptContext::OnFoot as u8);
static APPLIED_CONTEXT: AtomicU8 = AtomicU8::new(PromptContext::OnFoot as u8);
static ACTIVE_KEYS_REV: AtomicU64 = AtomicU64::new(0);
static APPLIED_KEYS_REV: AtomicU64 = AtomicU64::new(0);
static HAS_DELAYED_RELEASES: AtomicBool = AtomicBool::new(false);
static LAST_RETIRE_TICK_MS: AtomicU64 = AtomicU64::new(0);

fn allow_live_swap(applied: u8, want: u8, now_ms: u64) -> bool {
    if applied == want {
        PENDING_STYLE.store(u8::MAX, Ordering::Relaxed);
        return true;
    }
    // First swap at startup applies immediately without delay.
    if applied == u8::MAX {
        LAST_SWAP_MS.store(now_ms, Ordering::Relaxed);
        PENDING_STYLE.store(u8::MAX, Ordering::Relaxed);
        return true;
    }
    if PENDING_STYLE.load(Ordering::Relaxed) != want {
        PENDING_STYLE.store(want, Ordering::Relaxed);
        PENDING_SINCE_MS.store(now_ms, Ordering::Relaxed);
        return false;
    }
    let since = PENDING_SINCE_MS.load(Ordering::Relaxed);
    let last = LAST_SWAP_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(since) < SWAP_DEBOUNCE_MS
        || now_ms.saturating_sub(last) < SWAP_COOLDOWN_MS
    {
        return false;
    }
    LAST_SWAP_MS.store(now_ms, Ordering::Relaxed);
    PENDING_STYLE.store(u8::MAX, Ordering::Relaxed);
    true
}
/// Hard recursion cap when walking Scaleform's `TreeCacheNode` hierarchy.
const MAX_TREE_DEPTH: usize = 128;

/// A UI runtime string: a pointer to a block, with flags in its low bits.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
struct UiString(usize);

/// The start of what the UI runtime passes to describe the movie it wants:
/// the kind of request and the movie's name. The parent's path follows, and
/// is not read.
#[repr(C)]
struct Location {
    kind: u32,
    name: UiString,
}

const _: () = assert!(offset_of!(Location, kind) == 0 && offset_of!(Location, name) == 8);

/// Scaleform `GFx::TagInfo` passed to `SWF_TagLoaderTable` handlers.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TagInfo {
    tag_type: u32,
    tag_offset: i32,
    tag_length: i32,
    tag_data_offset: i32,
}

/// The requests the hook acts on, by the kind the record names (seen in the
/// title's requests while its first screen loads, Series 1.0.2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Request {
    /// Kind 0: the streaming store has just read the movie into memory.
    HandedOver,
    /// Kind 3: a movie loads another movie by name.
    LoadedByAMovie,
}

impl TryFrom<u32> for Request {
    type Error = u32;

    fn try_from(kind: u32) -> Result<Self, u32> {
        match kind {
            0 => Ok(Self::HandedOver),
            3 => Ok(Self::LoadedByAMovie),
            other => Err(other),
        }
    }
}

type BuildAddress = unsafe extern "system" fn(*mut c_void, *mut UiString, *const Location);
type AssignString = unsafe extern "system" fn(*mut UiString, *const c_char);
type DefineShapeLoader = unsafe extern "system" fn(*mut c_void, *const TagInfo);
type SwfShapeGetBounds = unsafe extern "system" fn(*mut c_void, *mut c_void, f32) -> *mut c_void;
type TreeShapeUpdateCache = unsafe extern "system" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u16,
) -> *mut c_void;
type EntryChanges = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, u8);
type GetContextNotify = unsafe extern "system" fn(*mut c_void) -> *mut c_void;
type GetReadOnlyData = unsafe extern "system" fn(*const c_void) -> *mut c_void;
type EntryDestroy = unsafe extern "system" fn(*mut c_void, *mut c_void);
type AddToUpdate = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
type SortUpdates = unsafe extern "system" fn(*mut c_void);
type UpdateTreeData = unsafe extern "system" fn(*mut c_void, *mut c_void);
type HandleChangesMethod = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
type MeshProviderRefFn = unsafe extern "system" fn(*mut c_void);
type FileGetLength = unsafe extern "system" fn(*mut c_void) -> i32;

/// The title's movie-address functions, set once before the pointer is replaced.
struct Title {
    build_address: BuildAddress,
    assign_string: AssignString,
}

/// The title's Scaleform live-swap functions and vtable addresses.
struct LiveRuntime {
    define_shape_3_loader: DefineShapeLoader,
    swf_shape_get_bounds_local: SwfShapeGetBounds,
    tree_shape_update_cache: TreeShapeUpdateCache,
    renderer_entry_changes: EntryChanges,
    renderer_get_context_notify: GetContextNotify,
    tree_node_get_read_only_data: GetReadOnlyData,
    entry_destroy: EntryDestroy,
    tree_cache_root_add_to_update: AddToUpdate,
    tree_cache_root_sort_updates: SortUpdates,
    tree_cache_root_update_tree_data: UpdateTreeData,
    vtable_tree_cache_container: usize,
    vtable_tree_cache_root: usize,
    vtable_tree_cache_shape_layer: usize,
    vtable_tree_cache_shape: usize,
}

static TITLE: OnceLock<Title> = OnceLock::new();
static LIVE_RUNTIME: OnceLock<LiveRuntime> = OnceLock::new();

/// Encoded [`PromptMode`]: `0 = Auto`, `1 = Fixed(Xbox)`, `2 = Fixed(KeyCaps)`, `3 = Fixed(PlayStation)`.
static MODE: AtomicU8 = AtomicU8::new(0);
/// Latest controller-driven style used when [`MODE`] is `Auto`.
static AUTO_STYLE: AtomicU8 = AtomicU8::new(Style::KeyCaps as u8);
/// Whether custom button icons are enabled (`F10 > Keyboard icons`); `false` falls back to Xbox icons.
static ICONS: AtomicBool = AtomicBool::new(true);
/// While `on`, left-stick icons show their mouse look for mouse-driven minigames (`jf-pc-native-controls`).
static STICK_AS_MOUSE: AtomicBool = AtomicBool::new(false);
/// Remaining render-thread `EntryChanges` sweeps needed after a style transition.
static PENDING_SWEEPS: AtomicU8 = AtomicU8::new(0);
/// Set once at least one live icon shape group has been captured from Scaleform.
static LIVE_READY: AtomicBool = AtomicBool::new(false);
/// OS thread id of Scaleform's render thread (recorded on first `EntryChanges`).
static RENDER_THREAD_ID: AtomicUsize = AtomicUsize::new(0);
/// Reentrancy guard for `sweep_live_icons`.
static SWEEPING: AtomicBool = AtomicBool::new(false);
/// Monotonic epoch + last sweep timestamp (ms since epoch, `0` = sweep immediately)
/// so `LIVE_SWEEP_FRAMES` spans distinct frames rather than multiple movies in one frame.
static SWEEP_EPOCH: OnceLock<Instant> = OnceLock::new();
static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);

fn sweep_clock_ms() -> u64 {
    let origin = SWEEP_EPOCH.get_or_init(Instant::now);
    u64::try_from(origin.elapsed().as_millis())
        .unwrap_or(u64::MAX)
        .max(1)
}

#[cfg(windows)]
fn current_os_thread_id() -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
    }
    // SAFETY: always safe to query current thread id.
    unsafe { GetCurrentThreadId() as usize }
}

#[cfg(not(windows))]
fn current_os_thread_id() -> usize {
    1
}

fn encode_mode(mode: PromptMode) -> u8 {
    match mode {
        PromptMode::Auto => 0,
        PromptMode::Fixed(Style::Xbox) => 1,
        PromptMode::Fixed(Style::KeyCaps) => 2,
        PromptMode::Fixed(Style::PlayStation) => 3,
        PromptMode::Fixed(Style::Nintendo) => 4,
    }
}

fn decode_mode(raw: u8) -> PromptMode {
    match raw {
        1 => PromptMode::Fixed(Style::Xbox),
        2 => PromptMode::Fixed(Style::KeyCaps),
        3 => PromptMode::Fixed(Style::PlayStation),
        4 => PromptMode::Fixed(Style::Nintendo),
        _ => PromptMode::Auto,
    }
}

/// The currently effective button prompt style, accounting for [`PromptMode`],
/// live controller state, and the `F10 > Keyboard icons` toggle.
#[must_use]
pub fn active_style() -> Style {
    if !ICONS.load(Ordering::Relaxed) {
        return Style::Xbox;
    }
    match decode_mode(MODE.load(Ordering::Acquire)) {
        PromptMode::Auto => Style::from_u8(AUTO_STYLE.load(Ordering::Acquire)),
        PromptMode::Fixed(style) => style,
    }
}

/// Whether the icon movie currently displays PC keyboard key caps.
pub fn showing_key_caps() -> bool {
    active_style() == Style::KeyCaps
}

/// While `on`, in key caps, minigame left-stick prompts may display their mouse look.
pub fn show_left_stick_as_mouse(on: bool) {
    STICK_AS_MOUSE.store(on, Ordering::Relaxed);
}

/// Whether minigame left-stick prompts should currently display their mouse look.
pub fn left_stick_as_mouse() -> bool {
    STICK_AS_MOUSE.load(Ordering::Relaxed) && showing_key_caps()
}

/// Schedules a live Scaleform refresh when `before != after`.
fn notify_if_changed(before: Style, after: Style, reason: &'static str) {
    if before == after {
        return;
    }
    LAST_SWEEP_MS.store(0, Ordering::Release);
    PENDING_SWEEPS.store(LIVE_SWEEP_FRAMES, Ordering::Release);
    tracing::info!(
        from = before.label(),
        to = after.label(),
        reason,
        "prompts: switching live button icons"
    );
}

/// Updates the controller-driven automatic prompt style (from live controller
/// connect/disconnect). Takes effect immediately on screen when [`PromptMode::Auto`]
/// is active; ignored while a fixed `LARP_PROMPTS` override is active.
pub fn set_auto_style(style: Style) {
    set_auto_style_with_reason(style, "controller hotplug");
}

/// Same as [`set_auto_style`], recording the specific transition `reason`
/// (for example `"kb_mouse"`, `"pad_input"`, or `"hotplug"`).
pub fn set_auto_style_with_reason(style: Style, reason: &'static str) {
    let before = active_style();
    AUTO_STYLE.store(style as u8, Ordering::Release);
    let after = active_style();
    notify_if_changed(before, after, reason);
}

/// Switches the prompt mode (`Auto` or `Fixed(style)`) live at runtime.
pub fn set_mode(mode: PromptMode) {
    let before = active_style();
    MODE.store(encode_mode(mode), Ordering::Release);
    let after = active_style();
    notify_if_changed(before, after, "mode change");
}

/// Turns custom button icons on or off (`F10 > Keyboard icons`), refreshing
/// live on-screen icons immediately.
pub fn set_icons(on: bool) {
    let before = active_style();
    ICONS.store(on, Ordering::Relaxed);
    let after = active_style();
    notify_if_changed(before, after, "key_icons toggle");
}

/// Returns the active [`PromptContext`] (`Menu > Wheel > Aircraft > Vehicle > LockOn > OnFoot`).
#[must_use]
pub fn active_context() -> PromptContext {
    PromptContext::from_u8(ACTIVE_CONTEXT.load(Ordering::Acquire))
}

/// Updates the active 6-context prompt selection and schedules a live sweep if it changed.
pub fn set_context(ctx: PromptContext) {
    let prev = ACTIVE_CONTEXT.swap(ctx as u8, Ordering::AcqRel);
    if prev != ctx as u8 {
        LAST_SWEEP_MS.store(0, Ordering::Release);
        PENDING_SWEEPS.store(LIVE_SWEEP_FRAMES, Ordering::Release);
        tracing::debug!(
            from = PromptContext::from_u8(prev).label(),
            to = ctx.label(),
            "prompts: prompt context changed"
        );
    }
}

/// Notifies the prompt hook that live `F10` bindings were updated to `rev`,
/// queuing a `keys_rev` atlas rebuild with 8-frame delayed `Release` of the old generation.
pub fn notify_keys_rev(rev: u64) {
    let prev = ACTIVE_KEYS_REV.load(Ordering::Acquire);
    if rev > prev {
        ACTIVE_KEYS_REV.store(rev, Ordering::Release);
        LAST_SWEEP_MS.store(0, Ordering::Release);
        PENDING_SWEEPS.store(LIVE_SWEEP_FRAMES, Ordering::Release);
        tracing::info!(
            from_rev = prev,
            to_rev = rev,
            "prompts: live F10 rebind queued keys_rev atlas rebuild"
        );
    }
}

/// Whether a movie has been answered with a copy yet, so that the first
/// answer is logged.
static SERVED: AtomicBool = AtomicBool::new(false);

/// Warnings logged once each, however often their cause comes back.
#[derive(Clone, Copy, Debug)]
enum Warning {
    Unreadable,
    NothingDrawn,
    TooManyMovies,
}

static WARNED: AtomicU8 = AtomicU8::new(0);

fn warn_once(warning: Warning) {
    let bit = 1 << warning as u8;
    if WARNED.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        tracing::warn!(
            ?warning,
            "prompts: the icon movie keeps its gamepad pictures"
        );
    }
}

/// A movie the store handed over and our synthesized multi-style copy of it.
struct Drawn {
    original: Box<[u8]>,
    redrawn: &'static [u8],
}

/// Where the store keeps a movie we have a synthesized copy of.
struct Stored {
    tag: String,
    address: usize,
    len: usize,
    redrawn: &'static [u8],
}

/// The redrawn movies, one per distinct original; icon movies that could
/// not be redrawn; and where the store keeps each original. A redrawn movie
/// is never freed: the title may read it for as long as it runs.
struct Kept {
    drawn: Vec<Drawn>,
    refused: Vec<Box<[u8]>>,
    stored: Vec<Stored>,
}

/// Held only to look up or change an entry: never across a call into the
/// title, a redraw or a log line.
static KEPT: Mutex<Kept> = Mutex::new(Kept {
    drawn: Vec::new(),
    refused: Vec::new(),
    stored: Vec::new(),
});

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Frame-counted retirement entry for a superseded prompt generation
/// (rebuilt key-cap font/atlas/movie bytes or `ShapeMeshProvider*`).
#[derive(Debug)]
pub(crate) struct RetiredEntry<T> {
    pub(crate) value: T,
    pub(crate) keys_rev: u64,
    pub(crate) context: PromptContext,
    pub(crate) frames_remaining: u8,
}

/// Keeps superseded prompt resources alive for [`RETIRE_DELAY_FRAMES`] render
/// ticks before returning them for `Release` / drop, preventing UAF and flicker.
#[derive(Debug)]
pub(crate) struct DelayedReleaseQueue<T> {
    pending: Vec<RetiredEntry<T>>,
}

impl<T> Default for DelayedReleaseQueue<T> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
        }
    }
}

impl<T> DelayedReleaseQueue<T> {
    pub(crate) fn enqueue(&mut self, value: T, keys_rev: u64, context: PromptContext) {
        self.pending.push(RetiredEntry {
            value,
            keys_rev,
            context,
            frames_remaining: RETIRE_DELAY_FRAMES,
        });
    }

    pub(crate) fn tick_frame(&mut self) -> Vec<T> {
        let mut expired = Vec::new();
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].frames_remaining <= 1 {
                let entry = self.pending.swap_remove(i);
                tracing::trace!(
                    keys_rev = entry.keys_rev,
                    context = entry.context.label(),
                    "prompts: delayed-release entry expired after 8 frames"
                );
                expired.push(entry.value);
            } else {
                self.pending[i].frames_remaining -= 1;
                i += 1;
            }
        }
        expired
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Owned prompt atlas & cached glyph outlines built for one `(keys_rev, PromptContext)`.
/// Superseded generations wait in [`DelayedReleaseQueue`] for 8 render frames before drop.
struct RebuiltAtlas {
    keys_rev: u64,
    context: PromptContext,
    bytes: Box<[u8]>,
    group_count: usize,
    tag_count: usize,
    glyphs: HashMap<char, Glyph>,
}

enum RetiredResource {
    Provider(usize),
    Atlas(Box<RebuiltAtlas>),
}

struct PromptGeneration {
    active_atlas: Option<Box<RebuiltAtlas>>,
    retired: DelayedReleaseQueue<RetiredResource>,
}

impl PromptGeneration {
    fn install_atlas(&mut self, next: Box<RebuiltAtlas>) {
        if let Some(prev) = self.active_atlas.replace(next) {
            let (rev, ctx) = (prev.keys_rev, prev.context);
            self.retired.enqueue(RetiredResource::Atlas(prev), rev, ctx);
        }
    }
}

static PROMPT_GEN: LazyLock<Mutex<PromptGeneration>> = LazyLock::new(|| {
    Mutex::new(PromptGeneration {
        active_atlas: None,
        retired: DelayedReleaseQueue::default(),
    })
});

fn prompt_gen() -> MutexGuard<'static, PromptGeneration> {
    PROMPT_GEN.lock().unwrap_or_else(PoisonError::into_inner)
}

fn enqueue_retired(res: RetiredResource, keys_rev: u64, ctx: PromptContext) {
    prompt_gen().retired.enqueue(res, keys_rev, ctx);
    HAS_DELAYED_RELEASES.store(true, Ordering::Release);
}

/// Advances the 8-frame delayed `Release` queue by one render frame and releases
/// expired providers / drops expired atlas generations outside the lock.
///
/// # Safety
/// Must run on Scaleform's render thread when releasing live `ShapeMeshProvider*`s.
unsafe fn tick_delayed_releases(from_frame_hook: bool) {
    if !HAS_DELAYED_RELEASES.load(Ordering::Acquire) {
        return;
    }
    if from_frame_hook {
        let now_ms = sweep_clock_ms();
        let prev_ms = LAST_RETIRE_TICK_MS.load(Ordering::Acquire);
        if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < 16 {
            return;
        }
        LAST_RETIRE_TICK_MS.store(now_ms, Ordering::Release);
    }
    let expired = {
        let mut pgen = prompt_gen();
        let expired = pgen.retired.tick_frame();
        if pgen.retired.is_empty() {
            HAS_DELAYED_RELEASES.store(false, Ordering::Release);
        }
        expired
    };
    for res in expired {
        match res {
            // SAFETY: provider completed the full 8-frame delayed-release window.
            RetiredResource::Provider(ptr) => unsafe { provider_release(ptr) },
            RetiredResource::Atlas(atlas) => {
                tracing::debug!(
                    keys_rev = atlas.keys_rev,
                    context = atlas.context.label(),
                    bytes = atlas.bytes.len(),
                    "prompts: dropped retired prompt atlas after 8-frame delay"
                );
                drop(atlas);
            }
        }
    }
}

/// Rebuilds the owned key-cap atlas whenever `keys_rev` or `PromptContext`
/// advances, retiring the previous font/atlas generation for 8 render frames.
fn rebuild_atlas_if_needed() {
    let want_rev = ACTIVE_KEYS_REV.load(Ordering::Acquire).max(keys_rev());
    let want_ctx = active_context();
    let applied_rev = APPLIED_KEYS_REV.load(Ordering::Acquire);
    let applied_ctx = PromptContext::from_u8(APPLIED_CONTEXT.load(Ordering::Acquire));
    if want_rev == applied_rev && want_ctx == applied_ctx {
        return;
    }
    let original = kept().drawn.first().map(|d| d.original.clone());
    let Some(original) = original else {
        APPLIED_KEYS_REV.store(want_rev, Ordering::Release);
        APPLIED_CONTEXT.store(want_ctx as u8, Ordering::Release);
        return;
    };
    let fonts = OnceCell::new();
    let glyph_cache: RefCell<HashMap<char, Glyph>> = RefCell::new(HashMap::new());
    let glyph = |ch: char| {
        if let Some(cached) = glyph_cache.borrow().get(&ch) {
            return Some(cached.clone());
        }
        let found = fonts.get_or_init(Fonts::open).glyph(ch)?;
        glyph_cache.borrow_mut().insert(ch, found.clone());
        Some(found)
    };
    match build_multi_style_for_context(&original, Style::KeyCaps, want_ctx, &glyph) {
        Ok(multi) => {
            let atlas = Box::new(RebuiltAtlas {
                keys_rev: want_rev,
                context: want_ctx,
                bytes: multi.bytes.into_boxed_slice(),
                group_count: multi.group_count,
                tag_count: multi.tags.len(),
                glyphs: glyph_cache.into_inner(),
            });
            tracing::info!(
                keys_rev = atlas.keys_rev,
                context = atlas.context.label(),
                bytes = atlas.bytes.len(),
                groups = atlas.group_count,
                tags = atlas.tag_count,
                glyphs = atlas.glyphs.len(),
                "prompts: rebuilt prompt atlas for live keys_rev/context update"
            );
            {
                let mut pgen = prompt_gen();
                pgen.install_atlas(atlas);
                if !pgen.retired.is_empty() {
                    HAS_DELAYED_RELEASES.store(true, Ordering::Release);
                }
            }
            APPLIED_KEYS_REV.store(want_rev, Ordering::Release);
            APPLIED_CONTEXT.store(want_ctx as u8, Ordering::Release);
        }
        Err(err) => {
            tracing::debug!(?err, keys_rev = want_rev, context = want_ctx.label(), "prompts: skipped keys_rev atlas rebuild");
            APPLIED_KEYS_REV.store(want_rev, Ordering::Release);
            APPLIED_CONTEXT.store(want_ctx as u8, Ordering::Release);
        }
    }
}

/// Tag layout of one synthesized multi-style `.gfx` buffer in static memory.
struct MovieTagMap {
    len: usize,
    initial_style: Style,
    group_count: usize,
    /// `(tag_offset, tag_length, tag_data_offset) -> LiveTagSpec`.
    tags: HashMap<(i32, i32, i32), LiveTagSpec>,
}

/// One live icon shape and its three pinned immutable `ShapeMeshProvider*` variants.
#[derive(Clone, Copy, Default)]
struct ShapeGroup {
    /// `SwfShapeCharacterDef*` for the live icon shape id (0 until captured).
    shape_def: usize,
    /// `ShapeMeshProvider*` indexed by `Style as usize` (`Xbox`, `KeyCaps`, `PlayStation`).
    providers: [usize; STYLE_COUNT],
}

/// Runtime registry linking Scaleform's loaded icon shapes and providers.
/// Never held across any call into title/Scaleform code.
struct LiveRegistry {
    movies: Vec<MovieTagMap>,
    /// Active `LoadProcess*` -> base index inside `groups`.
    active_loads: HashMap<usize, usize>,
    groups: Vec<ShapeGroup>,
    /// Any icon `ShapeMeshProvider*` -> index inside `groups`.
    provider_to_group: HashMap<usize, usize>,
}

static LIVE_REGISTRY: LazyLock<Mutex<LiveRegistry>> = LazyLock::new(|| {
    Mutex::new(LiveRegistry {
        movies: Vec::new(),
        active_loads: HashMap::new(),
        groups: Vec::new(),
        provider_to_group: HashMap::new(),
    })
});

fn live_registry() -> MutexGuard<'static, LiveRegistry> {
    LIVE_REGISTRY.lock().unwrap_or_else(PoisonError::into_inner)
}

thread_local! {
    /// Set to `Some(0)` while `define_shape_3_hook` calls into Scaleform's
    /// `GFx_DefineShapeLoader` for a tracked icon tag; populated with the
    /// created `SwfShapeCharacterDef*` by `swf_shape_get_bounds_hook`.
    static CAPTURE_SHAPE_DEF: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Why the hook was not placed.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error("the pointer does not lead to code of the image")]
    NotATitlePointer,
    #[error("the hook is already placed")]
    AlreadyPlaced,
    #[error(transparent)]
    Slot(#[from] SlotError),
}

fn validate_title_slot(image: &LoadedImage, slot: u32) -> Result<usize, Refused> {
    // SAFETY: caller guarantees no title thread runs yet.
    let ptr = unsafe { image.read_pointer(slot) }?;
    let offset = ptr
        .checked_sub(image.base())
        .and_then(|offset| u32::try_from(offset).ok())
        .ok_or(Refused::NotATitlePointer)?;
    if image.code_address(offset).is_err() {
        return Err(Refused::NotATitlePointer);
    }
    Ok(ptr)
}

/// Replaces the title's movie address pointer with [`movie_address`] and, when
/// `offsets.live` is present, places the zero-detour Scaleform live-swap
/// pointer hooks so button icons switch immediately on screen when controllers
/// connect or disconnect mid-game.
///
/// # Safety
///
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install(
    image: &LoadedImage,
    offsets: HookOffsets,
    mode: PromptMode,
    initial: Style,
) -> Result<(), Refused> {
    let assign_string = image.code_address(offsets.string_assign.0)?;
    let slot = offsets.movie_address_builder.0;
    let build_address = validate_title_slot(image, slot)?;

    // Validate every live-swap offset BEFORE writing any pointer in the image.
    let live_validated = if let Some(live) = offsets.live {
        let define_shape_3_loader = validate_title_slot(image, live.define_shape_3_loader.0)?;
        let swf_shape_get_bounds_local =
            validate_title_slot(image, live.swf_shape_get_bounds_local.0)?;
        let tree_shape_update_cache = validate_title_slot(image, live.tree_shape_update_cache.0)?;
        let entry0 = validate_title_slot(image, live.renderer_entry_changes[0].0)?;
        let entry1 = validate_title_slot(image, live.renderer_entry_changes[1].0)?;
        let entry2 = validate_title_slot(image, live.renderer_entry_changes[2].0)?;
        if entry0 != entry1 || entry0 != entry2 {
            return Err(Refused::NotATitlePointer);
        }
        let gcn0 = validate_title_slot(image, live.renderer_get_context_notify[0].0)?;
        let gcn1 = validate_title_slot(image, live.renderer_get_context_notify[1].0)?;
        let gcn2 = validate_title_slot(image, live.renderer_get_context_notify[2].0)?;
        if gcn0 != gcn1 || gcn0 != gcn2 {
            return Err(Refused::NotATitlePointer);
        }
        let tree_node_get_read_only_data =
            image.code_address(live.tree_node_get_read_only_data.0)?;
        let entry_destroy = image.code_address(live.entry_destroy.0)?;
        let tree_cache_root_add_to_update =
            image.code_address(live.tree_cache_root_add_to_update.0)?;
        let tree_cache_root_sort_updates =
            image.code_address(live.tree_cache_root_sort_updates.0)?;
        let tree_cache_root_update_tree_data =
            image.code_address(live.tree_cache_root_update_tree_data.0)?;
        let base = image.base();
        // SAFETY: all addresses checked to lie inside the mapped build's code sections.
        let runtime = unsafe {
            LiveRuntime {
                define_shape_3_loader: std::mem::transmute::<usize, DefineShapeLoader>(
                    define_shape_3_loader,
                ),
                swf_shape_get_bounds_local: std::mem::transmute::<usize, SwfShapeGetBounds>(
                    swf_shape_get_bounds_local,
                ),
                tree_shape_update_cache: std::mem::transmute::<usize, TreeShapeUpdateCache>(
                    tree_shape_update_cache,
                ),
                renderer_entry_changes: std::mem::transmute::<usize, EntryChanges>(entry0),
                renderer_get_context_notify: std::mem::transmute::<usize, GetContextNotify>(gcn0),
                tree_node_get_read_only_data: std::mem::transmute::<usize, GetReadOnlyData>(
                    tree_node_get_read_only_data,
                ),
                entry_destroy: std::mem::transmute::<usize, EntryDestroy>(entry_destroy),
                tree_cache_root_add_to_update: std::mem::transmute::<usize, AddToUpdate>(
                    tree_cache_root_add_to_update,
                ),
                tree_cache_root_sort_updates: std::mem::transmute::<usize, SortUpdates>(
                    tree_cache_root_sort_updates,
                ),
                tree_cache_root_update_tree_data: std::mem::transmute::<usize, UpdateTreeData>(
                    tree_cache_root_update_tree_data,
                ),
                vtable_tree_cache_container: base + live.vtable_tree_cache_container as usize,
                vtable_tree_cache_root: base + live.vtable_tree_cache_root as usize,
                vtable_tree_cache_shape_layer: base + live.vtable_tree_cache_shape_layer as usize,
                vtable_tree_cache_shape: base + live.vtable_tree_cache_shape as usize,
            }
        };
        Some((live, runtime))
    } else {
        None
    };

    // SAFETY: both addresses are code of the build the offsets belong to.
    let title = unsafe {
        Title {
            build_address: std::mem::transmute::<usize, BuildAddress>(build_address),
            assign_string: std::mem::transmute::<usize, AssignString>(assign_string),
        }
    };
    TITLE.set(title).map_err(|_| Refused::AlreadyPlaced)?;
    MODE.store(encode_mode(mode), Ordering::Release);
    AUTO_STYLE.store(initial as u8, Ordering::Release);

    if let Some((live, runtime)) = live_validated {
        LIVE_RUNTIME
            .set(runtime)
            .map_err(|_| Refused::AlreadyPlaced)?;
        // SAFETY: no title thread runs yet; every slot was validated above.
        unsafe {
            image.write_pointer(
                live.define_shape_3_loader.0,
                define_shape_3_hook as DefineShapeLoader as usize,
            )?;
            image.write_pointer(
                live.swf_shape_get_bounds_local.0,
                swf_shape_get_bounds_hook as SwfShapeGetBounds as usize,
            )?;
            image.write_pointer(
                live.tree_shape_update_cache.0,
                tree_shape_update_cache_hook as TreeShapeUpdateCache as usize,
            )?;
            for entry_slot in live.renderer_entry_changes {
                image.write_pointer(
                    entry_slot.0,
                    entry_changes_hook as EntryChanges as usize,
                )?;
            }
            for gcn_slot in live.renderer_get_context_notify {
                image.write_pointer(
                    gcn_slot.0,
                    get_context_notify_hook as GetContextNotify as usize,
                )?;
            }
        }
    }

    let hook: BuildAddress = movie_address;
    // SAFETY: no title thread runs, per the caller.
    unsafe { image.write_pointer(slot, hook as usize) }?;
    Ok(())
}

/// A movie in memory, as the title's address text names it:
/// `memory:$<address, hex>,<length>,<number>:<tag>`.
#[derive(Debug, PartialEq, Eq)]
struct InMemory<'a> {
    address: usize,
    len: usize,
    tag: &'a str,
}

impl<'a> InMemory<'a> {
    /// `None` when the text names no movie, or one shorter than a movie's
    /// header or larger than this module copies.
    fn parse(text: &'a str) -> Option<Self> {
        let (fields, tag) = text.strip_prefix("memory:$")?.split_once(':')?;
        let mut fields = fields.split(',');
        let address = usize::from_str_radix(fields.next()?, 16).ok()?;
        let len: usize = fields.next()?.parse().ok()?;
        (address != 0 && (gfx::HEADER_BYTES..=LARGEST_MOVIE_BYTES).contains(&len)).then_some(Self {
            address,
            len,
            tag,
        })
    }
}

/// The address text for one of our movies, tagged with the name the movie
/// was asked for by. With the store's own tag in the text instead, the
/// title's screen stayed black (Series 1.0.2.1, measured).
fn address_text(movie: &[u8], name: &str) -> Option<CString> {
    CString::new(format!(
        "memory:${:016X},{},0:darner:{name}",
        movie.as_ptr().addr(),
        movie.len()
    ))
    .ok()
}

/// The text of a UI runtime string, read into a buffer of our own.
struct UiText {
    bytes: [u8; TEXT_BUFFER_BYTES],
    len: usize,
}

impl UiText {
    fn as_str(&self) -> &str {
        self.bytes
            .get(..self.len)
            .and_then(|text| std::str::from_utf8(text).ok())
            .unwrap_or_default()
    }

    /// The text of `string`. `None` when it is empty, does not fit the
    /// buffer with its NUL, or is not UTF-8.
    ///
    /// # Safety
    ///
    /// `string` is a live UI runtime string that no other thread changes.
    unsafe fn read(string: UiString) -> Option<Self> {
        let block = string.0 & !STRING_FLAG_MASK;
        if block == 0 {
            return None;
        }
        let from = block.checked_add(STRING_TEXT_OFFSET_BYTES)? as *const u8;
        let mut text = Self {
            bytes: [0; TEXT_BUFFER_BYTES],
            len: 0,
        };
        for at in 0..TEXT_BUFFER_BYTES {
            // SAFETY: the text ends in a NUL, and the read stops at it.
            let byte = unsafe { from.add(at).read() };
            if byte == 0 {
                text.len = at;
                let valid = std::str::from_utf8(text.bytes.get(..at)?).is_ok();
                return (valid && at > 0).then_some(text);
            }
            *text.bytes.get_mut(at)? = byte;
        }
        None
    }
}

/// A copy of the movie at `memory`; `None` when its header does not name
/// an uncompressed movie of that length.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn copy_of(memory: &InMemory) -> Option<Box<[u8]>> {
    let from = memory.address as *const u8;
    // SAFETY: the first bytes of the ones the title names; `InMemory`
    // names at least a header's worth.
    let header = unsafe { from.cast::<[u8; gfx::HEADER_BYTES]>().read_unaligned() };
    if !gfx::names_movie(&header, memory.len) {
        return None;
    }
    let mut copy = Vec::with_capacity(memory.len);
    // SAFETY: the title names these bytes, and the copy has room for them;
    // they are copied, since the store reuses its buffer.
    unsafe {
        from.copy_to_nonoverlapping(copy.as_mut_ptr(), memory.len);
        copy.set_len(memory.len);
    }
    Some(copy.into_boxed_slice())
}

/// The multi-style copy of `original`, drawn once for each distinct original.
/// `None` when it is not the icon movie or cannot be drawn; an icon movie
/// that cannot be drawn is remembered, and not tried again.
fn redrawn(original: Box<[u8]>) -> Option<&'static [u8]> {
    let drawn_before = |kept: &Kept| {
        kept.drawn
            .iter()
            .find(|drawn| drawn.original == original)
            .map(|drawn| drawn.redrawn)
    };
    {
        let kept = kept();
        if let Some(redrawn) = drawn_before(&kept) {
            return Some(redrawn);
        }
        if kept.refused.contains(&original) {
            return None;
        }
        if kept.drawn.len() >= MOST_DRAWN {
            drop(kept);
            warn_once(Warning::TooManyMovies);
            return None;
        }
    }
    let fonts = OnceCell::new();
    let glyph = |character| fonts.get_or_init(Fonts::open).glyph(character);
    let initial = active_style();
    let ctx = active_context();
    let rev = ACTIVE_KEYS_REV.load(Ordering::Acquire).max(keys_rev());
    let warning = match build_multi_style_for_context(&original, initial, ctx, &glyph) {
        Ok(multi) => {
            APPLIED_KEYS_REV.store(rev, Ordering::Release);
            APPLIED_CONTEXT.store(ctx as u8, Ordering::Release);
            let drawn = multi.bytes.into_boxed_slice();
            let mut kept = kept();
            if let Some(redrawn) = drawn_before(&kept) {
                return Some(redrawn);
            }
            let redrawn: &'static [u8] = Box::leak(drawn);
            kept.drawn.push(Drawn { original, redrawn });
            drop(kept);

            let tags: HashMap<(i32, i32, i32), LiveTagSpec> = multi
                .tags
                .into_iter()
                .map(|spec| ((spec.tag_offset, spec.tag_length, spec.tag_data_offset), spec))
                .collect();
            let tag_count = tags.len();
            live_registry().movies.push(MovieTagMap {
                len: redrawn.len(),
                initial_style: initial,
                group_count: multi.group_count,
                tags,
            });
            tracing::info!(
                initial = initial.label(),
                bytes = redrawn.len(),
                groups = multi.group_count,
                tags = tag_count,
                "prompts: multi-style icon movie ready (Xbox / PlayStation / Keyboard)"
            );
            return Some(redrawn);
        }
        Err(Refusal::NotIconMovie) => return None,
        Err(Refusal::Unreadable) => Warning::Unreadable,
        Err(Refusal::NothingDrawn) => Warning::NothingDrawn,
    };
    let mut kept = kept();
    if kept.refused.len() < MOST_DRAWN && !kept.refused.contains(&original) {
        kept.refused.push(original);
    }
    drop(kept);
    warn_once(warning);
    None
}

/// Keeps a synthesized multi-style copy of the movie at `memory` when it is
/// the icon movie, and forgets what the store kept under its tag before.
///
/// # Safety
///
/// `memory` names bytes the title holds readable for this call.
unsafe fn keep(memory: &InMemory) {
    // SAFETY: forwarded from the caller.
    let redrawn = unsafe { copy_of(memory) }.and_then(redrawn);
    let mut kept = kept();
    kept.stored.retain(|stored| stored.tag != memory.tag);
    let Some(redrawn) = redrawn else {
        return;
    };
    if kept.stored.len() >= MOST_STORED {
        kept.stored.remove(0);
    }
    kept.stored.push(Stored {
        tag: memory.tag.to_owned(),
        address: memory.address,
        len: memory.len,
        redrawn,
    });
}

/// The synthesized copy of the movie the store keeps at `memory`.
fn served(memory: &InMemory) -> Option<&'static [u8]> {
    kept()
        .stored
        .iter()
        .find(|stored| {
            stored.tag == memory.tag && stored.address == memory.address && stored.len == memory.len
        })
        .map(|stored| stored.redrawn)
}

/// Answers a movie that loads the icon movie by name with our copy.
fn serve(title: &Title, out: *mut UiString, name: UiString, memory: &InMemory) {
    let Some(movie) = served(memory) else {
        return;
    };
    // SAFETY: the name in the caller's record, owned by the caller.
    let Some(text) =
        unsafe { UiText::read(name) }.and_then(|name| address_text(movie, name.as_str()))
    else {
        return;
    };
    // SAFETY: the title's own string assignment on the answer string, the
    // way the title's function has just assigned it; the text is copied.
    unsafe { (title.assign_string)(out, text.as_ptr()) };
    if !SERVED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            style = active_style().label(),
            "prompts: the title loads the multi-style icon movie"
        );
    }
}

/// The title's movie address function, with the icon movie's address
/// replaced by our multi-style copy's.
///
/// The UI runtime calls it from any thread that loads a movie. It takes the
/// [`KEPT`] lock to look up or change an entry, and redraws a movie the
/// store hands over outside it.
extern "system" fn movie_address(this: *mut c_void, out: *mut UiString, location: *const Location) {
    let Some(title) = TITLE.get() else {
        return;
    };
    // SAFETY: the title's own function with the title's own arguments.
    unsafe { (title.build_address)(this, out, location) };
    if out.is_null() || location.is_null() {
        return;
    }
    // SAFETY: the caller's record and its answer string, which the caller
    // owns for this call.
    let (Location { kind, name }, answer) =
        unsafe { (location.read_unaligned(), out.read_unaligned()) };
    let Ok(request) = Request::try_from(kind) else {
        return;
    };
    // SAFETY: the answer the title has just assigned, owned by the caller.
    let Some(answer) = (unsafe { UiText::read(answer) }) else {
        return;
    };
    let Some(memory) = InMemory::parse(answer.as_str()) else {
        return;
    };
    match request {
        // SAFETY: the store has just read the movie into the bytes it names.
        Request::HandedOver => unsafe { keep(&memory) },
        // Always serve the multi-style movie once live hooks are active (even
        // if the initial style is Xbox or key_icons is currently off) so live
        // switching works later without reloading the movie.
        Request::LoadedByAMovie => {
            if LIVE_RUNTIME.get().is_some() || ICONS.load(Ordering::Relaxed) {
                serve(title, out, name, &memory);
            }
        }
    }
}

// =============================================================================
// Live Scaleform Shape Capture & Render-Thread Icon Swapping
// =============================================================================

/// Calls `ShapeMeshProvider`'s `MeshProvider::AddRef` (`[provider + 0x10]->vtable[+0x08]`).
///
/// # Safety
/// `provider` is a live Scaleform `ShapeMeshProvider*`.
unsafe fn provider_add_ref(provider: usize) {
    if provider == 0 {
        return;
    }
    // SAFETY: `ShapeMeshProvider + 0x10` is its `MeshProvider` subobject; vtable slot +0x08 is `AddRef`.
    unsafe {
        let mp = (provider as *mut u8).add(0x10);
        let vtable = *(mp as *const *const usize);
        let add_ref: MeshProviderRefFn = std::mem::transmute(*vtable.add(1));
        add_ref(mp.cast());
    }
}

/// Calls `ShapeMeshProvider`'s `MeshProvider::Release` (`[provider + 0x10]->vtable[+0x10]`).
///
/// # Safety
/// `provider` is a live Scaleform `ShapeMeshProvider*` with refcount >= 1.
unsafe fn provider_release(provider: usize) {
    if provider == 0 {
        return;
    }
    // SAFETY: `ShapeMeshProvider + 0x10` is its `MeshProvider` subobject; vtable slot +0x10 is `Release`.
    unsafe {
        let mp = (provider as *mut u8).add(0x10);
        let vtable = *(mp as *const *const usize);
        let release: MeshProviderRefFn = std::mem::transmute(*vtable.add(2));
        release(mp.cast());
    }
}

/// Atomically swaps a `ShapeMeshProvider*` pointer slot (in `SwfShapeCharacterDef + 0x20`
/// or `TreeShape::NodeData + 0x90`) from its current provider to `target_provider`.
///
/// All icon `ShapeMeshProvider*`s in our registry carry a permanent `+1` pin refcount,
/// so concurrent UI-thread reads of `old` can never observe a freed object.
///
/// # Safety
/// `slot_addr` points to a valid 8-byte aligned `ShapeMeshProvider*` field.
unsafe fn swap_provider_slot(slot_addr: usize, target_provider: usize) -> bool {
    if slot_addr == 0 || target_provider == 0 {
        return false;
    }
    // SAFETY: valid aligned pointer field inside a live Scaleform object.
    let slot = unsafe { &*(slot_addr as *const AtomicUsize) };
    let current = slot.load(Ordering::Acquire);
    if current == target_provider {
        return false;
    }
    // SAFETY: `target_provider` is pinned alive in `LIVE_REGISTRY`.
    unsafe { provider_add_ref(target_provider) };
    let prev = slot.swap(target_provider, Ordering::AcqRel);
    if prev != 0 {
        // Delay `Release` by 8 render frames so in-flight Scaleform snapshots stay valid (`PEG-16`).
        enqueue_retired(
            RetiredResource::Provider(prev),
            ACTIVE_KEYS_REV.load(Ordering::Relaxed),
            active_context(),
        );
    }
    true
}

/// Reads `(file_len, optional peeked u16 shape_id)` from `LoadProcess`'s active `GFx::Stream`.
///
/// The v1.0.2.1 game's custom `SF::File` wrapper (`vtable 0x6568c90`) returns `"unavailable"`
/// from `GetFilePath()`, so we identify our synthesized multi-style movie by
/// exact `File::GetLength()` (vtable `+0x30`), exact `TagInfo` `(tag_offset,
/// tag_length, tag_data_offset)`, and (when buffered) the peeked `u16` character id.
///
/// # Safety
/// `lp` is a live `GFx::LoadProcess*` inside `GFx_DefineShapeLoader`.
unsafe fn load_process_stream_info(lp: *mut c_void) -> Option<(usize, Option<u16>)> {
    if lp.is_null() {
        return None;
    }
    // SAFETY: verified in `GFx_DefineShapeLoader` (`0x45961FC`) & `GFx::Stream` (`0x7D6D05`):
    // `stream = [lp + 0x418] ?? (lp + 0x50)`, `[stream + 0x20] = File* pInput`,
    // `File::GetLength` is vtable slot `+0x30` (`*vtable.add(6)`),
    // `[stream + 0x4C] = Pos`, `[stream + 0x50] = DataSize`, `[stream + 0x60] = Buffer`.
    unsafe {
        let lp_bytes = lp as *const u8;
        let alt_stream = *(lp_bytes.add(0x418) as *const *const u8);
        let stream = if alt_stream.is_null() {
            lp_bytes.add(0x50)
        } else {
            alt_stream
        };
        let file = *(stream.add(0x20) as *const *mut c_void);
        if file.is_null() {
            return None;
        }
        let vtable = *(file as *const *const usize);
        if vtable.is_null() {
            return None;
        }
        let get_len: FileGetLength = std::mem::transmute(*vtable.add(6));
        let raw_len = get_len(file);
        if raw_len <= 0 {
            return None;
        }
        let pos = *(stream.add(0x4C) as *const u32);
        let data_size = *(stream.add(0x50) as *const u32);
        let buf = *(stream.add(0x60) as *const *const u8);
        let peek_id = if !buf.is_null() && data_size >= pos + 2 {
            let lo = *buf.add(pos as usize);
            let hi = *buf.add((pos + 1) as usize);
            Some(u16::from_le_bytes([lo, hi]))
        } else {
            None
        };
        Some((raw_len as usize, peek_id))
    }
}

/// RAII guard clearing the thread-local `CAPTURE_SHAPE_DEF` slot on exit.
struct CaptureGuard;
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURE_SHAPE_DEF.with(|cell| cell.set(None));
    }
}

/// `SWF_TagLoaderTable[32]` (`DefineShape3`) wrapper: delegates to Scaleform's
/// real loader, capturing the created `SwfShapeCharacterDef*` and its
/// `ShapeMeshProvider*` for every tracked tag of our multi-style icon movie.
extern "system" fn define_shape_3_hook(lp: *mut c_void, tag_info: *const TagInfo) {
    let Some(rt) = LIVE_RUNTIME.get() else {
        return;
    };
    let matched = if !tag_info.is_null() {
        // SAFETY: `tag_info` is a live `GFx::TagInfo*` owned by Scaleform's tag loop.
        let info = unsafe { tag_info.read_unaligned() };
        // SAFETY: `lp` is a live `GFx::LoadProcess*`.
        unsafe { load_process_stream_info(lp) }.and_then(|(file_len, peek_id)| {
            let reg = live_registry();
            reg.movies.iter().find_map(|mv| {
                if mv.len != file_len {
                    return None;
                }
                let spec = *mv
                    .tags
                    .get(&(info.tag_offset, info.tag_length, info.tag_data_offset))?;
                if let Some(id) = peek_id
                    && id != spec.shape_id
                {
                    return None;
                }
                Some((mv.group_count, mv.initial_style, spec))
            })
        })
    } else {
        None
    };

    let Some((group_count, initial_style, spec)) = matched else {
        // SAFETY: passthrough to Scaleform's original `GFx_DefineShapeLoader`.
        unsafe { (rt.define_shape_3_loader)(lp, tag_info) };
        return;
    };

    CAPTURE_SHAPE_DEF.with(|cell| cell.set(Some(0)));
    let _guard = CaptureGuard;
    // SAFETY: calls Scaleform's original `GFx_DefineShapeLoader` on the same thread.
    unsafe { (rt.define_shape_3_loader)(lp, tag_info) };
    let captured = CAPTURE_SHAPE_DEF.with(|cell| cell.replace(None)).unwrap_or(0);
    if captured == 0 {
        return;
    }

    // SAFETY: `captured` is the freshly constructed `SwfShapeCharacterDef*`;
    // `[+0x20]` holds its `ShapeMeshProvider*` (verified in ctor `0x7731f1`).
    let provider = unsafe { *((captured as *const u8).add(0x20) as *const usize) };
    if provider == 0 {
        return;
    }
    // Pin this immutable `ShapeMeshProvider*` alive for the process lifetime so
    // it can be swapped in/out of live `SwfShapeCharacterDef` and `TreeShape` nodes
    // with zero risk of UAF.
    // SAFETY: `provider` is a live `ShapeMeshProvider*`.
    unsafe { provider_add_ref(provider) };

    let mut swap_now: Option<(usize, usize)> = None;
    let current_style = active_style();
    {
        let mut reg = live_registry();
        let lp_key = lp as usize;
        let base_idx = match reg.active_loads.get(&lp_key).copied() {
            Some(base) => base,
            None => {
                let base = reg.groups.len();
                reg.groups.resize(base + group_count, ShapeGroup::default());
                reg.active_loads.insert(lp_key, base);
                base
            }
        };
        let group_idx = base_idx + usize::from(spec.group_idx);
        if let Some(group) = reg.groups.get_mut(group_idx) {
            if spec.is_live {
                group.shape_def = captured;
            }
            for style in Style::ALL {
                if spec.styles_mask & style.bit() != 0 {
                    group.providers[style as usize] = provider;
                }
            }
            let target = group.providers[current_style as usize];
            if group.shape_def != 0 && target != 0 && current_style != initial_style {
                swap_now = Some((group.shape_def + 0x20, target));
            }
        }
        reg.provider_to_group.insert(provider, group_idx);
    }
    LIVE_READY.store(true, Ordering::Release);

    if let Some((slot_addr, target_provider)) = swap_now {
        // SAFETY: `shape_def + 0x20` is `SwfShapeCharacterDef::pShapeMeshProvider`.
        unsafe { swap_provider_slot(slot_addr, target_provider) };
        LAST_SWEEP_MS.store(0, Ordering::Release);
        PENDING_SWEEPS.store(LIVE_SWEEP_FRAMES, Ordering::Release);
    }
}

/// `SwfShapeCharacterDef` vtable `+0x38` (`GetBoundsLocal`) wrapper: records
/// `this` during a tracked `define_shape_3_hook` call and forwards immediately.
extern "system" fn swf_shape_get_bounds_hook(
    this: *mut c_void,
    out_rect: *mut c_void,
    stroke_width: f32,
) -> *mut c_void {
    CAPTURE_SHAPE_DEF.with(|cell| {
        if cell.get() == Some(0) {
            cell.set(Some(this as usize));
        }
    });
    let Some(rt) = LIVE_RUNTIME.get() else {
        return out_rect;
    };
    // SAFETY: passthrough to original `SwfShapeCharacterDef::GetBoundsLocal`.
    unsafe { (rt.swf_shape_get_bounds_local)(this, out_rect, stroke_width) }
}

/// Looks up the target `ShapeMeshProvider*` for `cur_provider` under `target` style.
/// Returns `Some(target_provider)` only when `cur_provider` is a tracked icon provider
/// that differs from `target_provider`.
fn lookup_target_provider(cur_provider: usize, target: Style) -> Option<usize> {
    if cur_provider == 0 {
        return None;
    }
    let reg = live_registry();
    let &group_idx = reg.provider_to_group.get(&cur_provider)?;
    let target_provider = reg.groups.get(group_idx)?.providers[target as usize];
    (target_provider != 0 && target_provider != cur_provider).then_some(target_provider)
}

/// `TreeShape::NodeData` vtable `+0x28` (`UpdateCache`) wrapper: ensures any
/// hidden, detached, or newly instantiated icon `TreeShape` gets the active
/// style's `ShapeMeshProvider*` before its `TreeCacheShape`/`TreeCacheShapeLayer`
/// is built.
extern "system" fn tree_shape_update_cache_hook(
    node_data: *mut c_void,
    hal: *mut c_void,
    parent: *mut c_void,
    transform_args: *mut c_void,
    tree_shape: *mut c_void,
    depth: u16,
) -> *mut c_void {
    let Some(rt) = LIVE_RUNTIME.get() else {
        return std::ptr::null_mut();
    };
    if LIVE_READY.load(Ordering::Acquire) && !tree_shape.is_null() {
        let target = active_style();
        // SAFETY: `tree_shape` is a live `Render::TreeShape*`; `GetReadOnlyData`
        // returns the exact `TreeShape::NodeData*` that `0x1829f6` reads `[+0x90]` from.
        let ro_data = unsafe { (rt.tree_node_get_read_only_data)(tree_shape) };
        if !ro_data.is_null() {
            let slot_addr = (ro_data as usize) + 0x90;
            // SAFETY: `[TreeShape::NodeData + 0x90]` is `ShapeMeshProvider*`.
            let cur_provider = unsafe { (*(slot_addr as *const AtomicUsize)).load(Ordering::Acquire) };
            if let Some(target_provider) = lookup_target_provider(cur_provider, target) {
                // SAFETY: `slot_addr` is a live `TreeShape::NodeData + 0x90` slot.
                unsafe { swap_provider_slot(slot_addr, target_provider) };
                if !node_data.is_null() && node_data != ro_data {
                    let alt_slot = (node_data as usize) + 0x90;
                    // SAFETY: `node_data` is the caller-provided `TreeShape::NodeData*`.
                    let alt_cur =
                        unsafe { (*(alt_slot as *const AtomicUsize)).load(Ordering::Acquire) };
                    if alt_cur == cur_provider {
                        unsafe { swap_provider_slot(alt_slot, target_provider) };
                    }
                }
                // If this `TreeShape` already had a cache node (`[tree_shape + 0x28] != null`),
                // schedule an `EntryChanges` sweep to rebuild it cleanly.
                // SAFETY: `[TreeNode + 0x28]` is `pRenderer` (`TreeCacheNode*`).
                let existing_cache =
                    unsafe { *((tree_shape as *const u8).add(0x28) as *const usize) };
                if existing_cache != 0 {
                    LAST_SWEEP_MS.store(0, Ordering::Release);
                    PENDING_SWEEPS.store(LIVE_SWEEP_FRAMES, Ordering::Release);
                }
            }
        }
    }
    // SAFETY: passthrough to original `TreeShape::NodeData::UpdateCache`.
    unsafe { (rt.tree_shape_update_cache)(node_data, hal, parent, transform_args, tree_shape, depth) }
}

/// Recursively collects every live icon `(tree_shape, parent_container)` under
/// `container` whose `ShapeMeshProvider*` does not yet match `target`.
///
/// # Safety
/// Must run on Scaleform's render thread with `container` being a live
/// `TreeCacheContainer*` or `TreeCacheRoot*`.
unsafe fn collect_icon_shapes(
    rt: &LiveRuntime,
    container: *mut c_void,
    groups: &[ShapeGroup],
    provider_to_group: &HashMap<usize, usize>,
    target: Style,
    out: &mut Vec<(*mut c_void, *mut c_void, usize, usize)>,
    depth: usize,
) {
    if container.is_null() || depth >= MAX_TREE_DEPTH {
        return;
    }
    // SAFETY: `TreeCacheContainer`'s intrusive child list sentinel sits at `+0x60`
    // (`pNext` at `+0x78`), and each `TreeCacheNode` links to its next sibling at `+0x18`
    // (verified in `0x182501`, `0x18264b`, `0x185937`).
    let sentinel = (container as usize) + 0x60;
    let mut node = unsafe { *((container as *const u8).add(0x78) as *const usize) };
    let mut visited = 0usize;
    while node != 0 && node != sentinel && visited < 65_536 {
        visited += 1;
        // SAFETY: `node` is a live `TreeCacheNode*` in `container`'s child list.
        let next = unsafe { *((node as *const u8).add(0x18) as *const usize) };
        let vtable = unsafe { *(node as *const usize) };
        if vtable == rt.vtable_tree_cache_container || vtable == rt.vtable_tree_cache_root {
            // SAFETY: verified container vtable.
            unsafe {
                collect_icon_shapes(
                    rt,
                    node as *mut c_void,
                    groups,
                    provider_to_group,
                    target,
                    out,
                    depth + 1,
                );
            }
        } else if vtable == rt.vtable_tree_cache_shape_layer || vtable == rt.vtable_tree_cache_shape
        {
            // SAFETY: `[TreeCacheNode + 0x28]` is `pNode` (`TreeShape*`), `[+0x30]` is `pParent`.
            let tree_shape = unsafe { *((node as *const u8).add(0x28) as *const *mut c_void) };
            let parent = unsafe { *((node as *const u8).add(0x30) as *const *mut c_void) };
            if !tree_shape.is_null() && !parent.is_null() {
                // Skip mask nodes (`[parent + 0x40] == node`).
                // SAFETY: `[TreeCacheNode + 0x40]` is `pMask`.
                let parent_mask = unsafe { *((parent as *const u8).add(0x40) as *const usize) };
                if parent_mask != node {
                    // SAFETY: `tree_shape` is a live `TreeShape*`.
                    let ro_data = unsafe { (rt.tree_node_get_read_only_data)(tree_shape) };
                    if !ro_data.is_null() {
                        let slot_addr = (ro_data as usize) + 0x90;
                        // SAFETY: `[TreeShape::NodeData + 0x90]` is `ShapeMeshProvider*`.
                        let cur_provider =
                            unsafe { (*(slot_addr as *const AtomicUsize)).load(Ordering::Acquire) };
                        if let Some(&group_idx) = provider_to_group.get(&cur_provider) {
                            let target_provider = groups[group_idx].providers[target as usize];
                            if target_provider != 0 && target_provider != cur_provider {
                                out.push((tree_shape, parent, slot_addr, target_provider));
                            }
                        }
                    }
                }
            }
        }
        node = next;
    }
}

/// Sweeps all captured `SwfShapeCharacterDef`s and all live `TreeCacheRoot`s
/// attached to `notify` (`Renderer2DImpl::RenderNotify`), swapping icon
/// `ShapeMeshProvider*`s and rebuilding dirty `TreeCacheShape`/`TreeCacheShapeLayer`
/// nodes in place on Scaleform's render thread.
///
/// # Safety
/// Must run on Scaleform's render thread with `notify` being a live
/// `Renderer2DImpl::RenderNotify*`.
unsafe fn sweep_live_icons(rt: &LiveRuntime, notify: *mut c_void, from_frame_hook: bool) {
    if PENDING_SWEEPS.load(Ordering::Acquire) == 0 || notify.is_null() {
        return;
    }
    if !LIVE_READY.load(Ordering::Acquire) {
        return;
    }
    if from_frame_hook {
        let now_ms = sweep_clock_ms();
        let prev_ms = LAST_SWEEP_MS.load(Ordering::Acquire);
        if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < 16 {
            return;
        }
        LAST_SWEEP_MS.store(now_ms, Ordering::Release);
    }
    if SWEEPING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    struct SweepGuard;
    impl Drop for SweepGuard {
        fn drop(&mut self) {
            SWEEPING.store(false, Ordering::Release);
        }
    }
    let _guard = SweepGuard;

    let target = active_style();
    let applied = APPLIED_STYLE.load(Ordering::Acquire);
    if !allow_live_swap(applied, target as u8, sweep_clock_ms()) {
        // Keep a pending sweep queued so the debounced style applies once stable.
        return;
    }
    APPLIED_STYLE.store(target as u8, Ordering::Release);
    rebuild_atlas_if_needed();

    let _ = PENDING_SWEEPS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
        (n > 0).then_some(n - 1)
    });
    let (groups, provider_to_group) = {
        let reg = live_registry();
        if reg.groups.is_empty() {
            return;
        }
        (reg.groups.clone(), reg.provider_to_group.clone())
    };

    // 1. Update every `SwfShapeCharacterDef + 0x20` so newly spawned prompts use `target`.
    let mut defs_swapped = 0usize;
    for group in &groups {
        let target_provider = group.providers[target as usize];
        if group.shape_def != 0 && target_provider != 0 {
            // SAFETY: `shape_def + 0x20` is `SwfShapeCharacterDef::pShapeMeshProvider`.
            if unsafe { swap_provider_slot(group.shape_def + 0x20, target_provider) } {
                defs_swapped += 1;
            }
        }
    }

    // 2. Walk every live `TreeCacheRoot` attached to `Renderer2DImpl` and rebuild
    //    every on-screen icon whose `ShapeMeshProvider` differs from `target`.
    // SAFETY: verified in `0x503d4d6` / `0x503d62c`:
    // `renderer = notify - 0x10`, root list sentinel = `notify + 0x120`,
    // first root = `[notify + 0x138]`, next root = `[root + 0x18]`.
    let renderer = (notify as usize).wrapping_sub(0x10) as *mut c_void;
    let roots_sentinel = (notify as usize) + 0x120;
    let mut root = unsafe { *((notify as *const u8).add(0x138) as *const usize) };
    let mut total_swapped = 0usize;
    let mut root_count = 0usize;
    let mut to_rebuild: Vec<(*mut c_void, *mut c_void, usize, usize)> = Vec::new();
    let mut touched_parents: Vec<*mut c_void> = Vec::new();
    let mut seen_parents: HashSet<usize> = HashSet::new();

    while root != 0 && root != roots_sentinel && root_count < 1024 {
        root_count += 1;
        // SAFETY: `root` is a live `TreeCacheRoot*`.
        let next_root = unsafe { *((root as *const u8).add(0x18) as *const usize) };
        let root_ptr = root as *mut c_void;

        to_rebuild.clear();
        // SAFETY: on Scaleform's render thread; `root_ptr` is a live `TreeCacheRoot*`.
        unsafe {
            collect_icon_shapes(
                rt,
                root_ptr,
                &groups,
                &provider_to_group,
                target,
                &mut to_rebuild,
                0,
            );
        }

        if !to_rebuild.is_empty() {
            touched_parents.clear();
            seen_parents.clear();
            for &(tree_shape, parent, slot_addr, target_provider) in &to_rebuild {
                // SAFETY: `slot_addr` is `[TreeShape::NodeData + 0x90]`; `target_provider` is pinned.
                unsafe { swap_provider_slot(slot_addr, target_provider) };
                // SAFETY: destroys the old `TreeCacheShape`/`TreeCacheShapeLayer`, unlinks it
                // from `parent`, and clears `[tree_shape + 0x28] = null` (verified at `0x180fb0`).
                unsafe { (rt.entry_destroy)(notify, tree_shape) };
                if seen_parents.insert(parent as usize) {
                    touched_parents.push(parent);
                }
            }
            for &parent in &touched_parents {
                // SAFETY: calls `parent->HandleChanges(renderer, CHANGE_CHILD=0x100)` via vtable `+0x08`
                // (`TreeCacheContainer::HandleChanges` `0x182600` or `TreeCacheRoot::HandleChanges` `0x5a75a50`),
                // recreating every missing child `TreeCacheShape`/`TreeCacheShapeLayer` at exact Z-order.
                unsafe {
                    let vtable = *(parent as *const *const usize);
                    let handle_changes: HandleChangesMethod = std::mem::transmute(*vtable.add(1));
                    handle_changes(parent, renderer, CHANGE_CHILD);
                    (rt.tree_cache_root_add_to_update)(root_ptr, parent, UPDATE_BUNDLE_REBUILD);
                }
            }
            // SAFETY: flushes the rebuilt nodes & bundles into `root_ptr` immediately for this frame.
            unsafe {
                (rt.tree_cache_root_sort_updates)(root_ptr);
                (rt.tree_cache_root_update_tree_data)(root_ptr, renderer);
            }
            total_swapped += to_rebuild.len();
        }

        root = next_root;
    }

    if defs_swapped > 0 || total_swapped > 0 {
        tracing::info!(
            style = target.label(),
            defs_swapped,
            live_nodes_rebuilt = total_swapped,
            root_count,
            "prompts: refreshed live Scaleform button icons"
        );
    }
}

/// `Renderer2DImpl` vtable `+0x98` (`GetContextNotify`) wrapper.
///
/// Called every render frame on Scaleform's render thread right before
/// `DisplayHandle::NextCapture` and `Renderer2DImpl::Display`, ensuring live
/// button prompt swaps apply immediately even on completely static menus/HUDs
/// where Scaleform emits no `EntryChanges`.
extern "system" fn get_context_notify_hook(renderer: *mut c_void) -> *mut c_void {
    let Some(rt) = LIVE_RUNTIME.get() else {
        return std::ptr::null_mut();
    };
    // SAFETY: passthrough to original `Renderer2DImpl::GetContextNotify` (`return renderer + 0x10`).
    let notify = unsafe { (rt.renderer_get_context_notify)(renderer) };
    if PENDING_SWEEPS.load(Ordering::Acquire) > 0 && LIVE_READY.load(Ordering::Acquire) {
        let render_tid = RENDER_THREAD_ID.load(Ordering::Acquire);
        if render_tid != 0 && current_os_thread_id() == render_tid {
            // SAFETY: verified running on Scaleform's render thread with live `RenderNotify*`.
            unsafe { sweep_live_icons(rt, notify, true) };
        }
    }
    if HAS_DELAYED_RELEASES.load(Ordering::Acquire) {
        let render_tid = RENDER_THREAD_ID.load(Ordering::Acquire);
        if render_tid != 0 && current_os_thread_id() == render_tid {
            // SAFETY: running on Scaleform's render thread.
            unsafe { tick_delayed_releases(true) };
        }
    }
    notify
}

/// `Renderer2DImpl::RenderNotify` vtable `+0x18` (`EntryChanges`) wrapper.
extern "system" fn entry_changes_hook(
    notify: *mut c_void,
    ctx: *mut c_void,
    changes: *mut c_void,
    force_update: u8,
) {
    let Some(rt) = LIVE_RUNTIME.get() else {
        return;
    };
    RENDER_THREAD_ID.store(current_os_thread_id(), Ordering::Release);
    // SAFETY: always run Scaleform's real `EntryChanges` first so all pending
    // `TreeCacheRoot` update queues are drained and clean.
    unsafe { (rt.renderer_entry_changes)(notify, ctx, changes, force_update) };

    // SAFETY: running on Scaleform's render thread with live `RenderNotify*`.
    unsafe {
        sweep_live_icons(rt, notify, false);
        tick_delayed_releases(false);
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::Mutex;

    use super::super::fixtures::{icon_movie, known_icons};
    use super::{
        InMemory, LARGEST_MOVIE_BYTES, Location, PromptMode, Request, Style, TEXT_BUFFER_BYTES,
        TITLE, Title, UiString, UiText, active_style, address_text, movie_address, set_auto_style,
        set_icons, set_mode,
    };

    /// A UI runtime string block: twelve bytes of header, then the text and
    /// its NUL, in words so that it is aligned like the title's.
    fn block(text: &[u8]) -> Vec<u64> {
        let mut bytes = vec![0u8; 12];
        bytes.extend(text);
        bytes.push(0);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let (words, _) = bytes.as_chunks::<8>();
        words.iter().map(|word| u64::from_le_bytes(*word)).collect()
    }

    fn string(block: &[u64]) -> UiString {
        UiString(block.as_ptr().addr())
    }

    #[test]
    fn an_address_in_memory_gives_its_address_length_and_tag() {
        assert_eq!(
            InMemory::parse("memory:$00000000DEADBEEF,300,0:tag-one"),
            Some(InMemory {
                address: 0xDEAD_BEEF,
                len: 300,
                tag: "tag-one",
            })
        );
    }

    #[test]
    fn other_addresses_are_not_in_memory() {
        for text in [
            "disk:/our/movie",
            "memory:$0000000000000000,10,0:tag",
            "memory:$00000000DEADBEEF,0,0:tag",
            "memory:$00000000DEADBEEF,7,0:tag",
            "memory:$00000000DEADBEEF,ten,0:tag",
            "memory:$00000000DEADBEEF,10,0",
            "memory:$XYZ,10,0:tag",
        ] {
            assert_eq!(InMemory::parse(text), None, "{text}");
        }
        let too_large = format!("memory:$00000000DEADBEEF,{},0:tag", LARGEST_MOVIE_BYTES + 1);
        assert_eq!(InMemory::parse(&too_large), None);
        assert!(InMemory::parse("memory:$00000000DEADBEEF,8,0:tag").is_some());
    }

    #[test]
    fn our_address_text_parses_back_to_our_movie() {
        let movie = [1u8; 9];

        let text = address_text(&movie, "our.movie").unwrap();

        assert_eq!(
            InMemory::parse(text.to_str().unwrap()),
            Some(InMemory {
                address: movie.as_ptr().addr(),
                len: 9,
                tag: "darner:our.movie",
            })
        );
    }

    #[test]
    fn a_string_gives_its_text_whatever_its_flag_bits() {
        let block = block(b"memory:$1,2,0:tag");

        // SAFETY: the block is ours and ends in a NUL.
        let read = unsafe { UiText::read(UiString(block.as_ptr().addr() | 2)) };

        assert_eq!(read.as_ref().map(UiText::as_str), Some("memory:$1,2,0:tag"));
    }

    #[test]
    fn a_null_an_empty_an_overlong_or_a_wrapping_string_gives_nothing() {
        let empty = block(b"");
        let longest = block(&[b'a'; TEXT_BUFFER_BYTES - 1]);
        let overlong = block(&[b'a'; TEXT_BUFFER_BYTES]);

        // SAFETY: a null string and one whose text would start past the end
        // of the address space are not read; the blocks are ours, end in a
        // NUL and are read no further than it.
        let read = unsafe {
            [
                UiText::read(UiString(1)).is_some(),
                UiText::read(UiString(usize::MAX)).is_some(),
                UiText::read(string(&empty)).is_some(),
                UiText::read(string(&longest)).is_some(),
                UiText::read(string(&overlong)).is_some(),
            ]
        };

        assert_eq!(read, [false, false, false, true, false]);
    }

    #[test]
    fn only_two_kinds_of_request_are_acted_on() {
        assert_eq!(Request::try_from(0), Ok(Request::HandedOver));
        assert_eq!(Request::try_from(3), Ok(Request::LoadedByAMovie));
        for kind in [1, 2, 4, u32::MAX] {
            assert_eq!(Request::try_from(kind), Err(kind));
        }
    }

    /// A stand-in for the title's function: the answer is the string its
    /// first argument names.
    unsafe extern "system" fn build_address(
        this: *mut c_void,
        out: *mut UiString,
        _: *const Location,
    ) {
        // SAFETY: the test passes a live answer slot.
        unsafe { out.write(UiString(this.addr())) };
    }

    static ASSIGNED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// A stand-in for the title's string assignment: it records the text.
    unsafe extern "system" fn assign_string(_: *mut UiString, text: *const c_char) {
        // SAFETY: the hook passes NUL-terminated text.
        let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned();
        ASSIGNED.lock().unwrap().push(text);
    }

    /// Asks the hook as the UI runtime would: `kind` of request, the name
    /// `name` names, and the store's answer `answer` names. Returns the
    /// texts the hook assigned.
    fn ask(kind: u32, name: &[u64], answer: &[u64]) -> Vec<String> {
        let location = Location {
            kind,
            name: string(name),
        };
        let mut out = UiString(0);
        movie_address(
            answer.as_ptr().cast_mut().cast(),
            &raw mut out,
            &raw const location,
        );
        assert_eq!(out.0, answer.as_ptr().addr());
        std::mem::take(&mut *ASSIGNED.lock().unwrap())
    }

    fn in_memory(movie: &[u8], tag: &str) -> Vec<u64> {
        block(
            format!(
                "memory:${:016X},{},0:{tag}",
                movie.as_ptr().addr(),
                movie.len()
            )
            .as_bytes(),
        )
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn a_movie_loaded_by_name_is_answered_with_the_redrawn_copy_of_what_the_store_holds() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = TITLE.set(Title {
            build_address,
            assign_string,
        });
        set_icons(true);
        set_mode(PromptMode::Auto);
        set_auto_style(Style::KeyCaps);

        let name = block(b"our.movie");
        let icons = icon_movie(&known_icons());
        let again = icons.clone();
        let other = [&b"GFX\x0b"[..], &13u32.to_le_bytes(), &[0; 5]].concat();
        let (one, two) = (in_memory(&icons, "tag-one"), in_memory(&again, "tag-two"));

        // Nothing is kept yet: the title's answer stands.
        assert_eq!(ask(3, &name, &one), [""; 0]);

        assert_eq!(ask(0, &name, &one), [""; 0]);
        let served = ask(3, &name, &one);
        assert_eq!(served.len(), 1);
        let ours = InMemory::parse(&served[0]).unwrap();
        assert_eq!(ours.tag, "darner:our.movie");
        assert_ne!(ours.address, icons.as_ptr().addr());
        // Only a movie loaded by a movie is answered with the copy.
        assert_eq!(ask(2, &name, &one), [""; 0]);

        // The same movie under another tag shares the copy.
        assert_eq!(ask(0, &name, &two), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);

        // The tag at another address is not the movie the copy was made of.
        let moved = in_memory(&again, "tag-one");
        assert_eq!(ask(3, &name, &moved), [""; 0]);

        // Another movie handed over under the tag ends the copy's use there.
        let replaced = in_memory(&other, "tag-one");
        assert_eq!(ask(0, &name, &replaced), [""; 0]);
        assert_eq!(ask(3, &name, &one), [""; 0]);
        assert_eq!(ask(3, &name, &two), served);
    }

    #[test]
    fn live_prompt_mode_and_auto_style_transitions() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_icons(true);
        set_mode(PromptMode::Auto);
        set_auto_style(Style::KeyCaps);
        assert_eq!(active_style(), Style::KeyCaps);

        set_auto_style(Style::Xbox);
        assert_eq!(active_style(), Style::Xbox);

        set_auto_style(Style::PlayStation);
        assert_eq!(active_style(), Style::PlayStation);

        set_auto_style(Style::KeyCaps);
        assert_eq!(active_style(), Style::KeyCaps);

        // Fixed mode ignores hotplug updates.
        set_mode(PromptMode::Fixed(Style::PlayStation));
        assert_eq!(active_style(), Style::PlayStation);
        set_auto_style(Style::Xbox);
        assert_eq!(active_style(), Style::PlayStation);

        // Returning to Auto picks up the latest hotplug style immediately.
        set_mode(PromptMode::Auto);
        assert_eq!(active_style(), Style::Xbox);

        // Turning off key_icons falls back to Xbox; turning back on restores active style.
        set_auto_style(Style::KeyCaps);
        set_icons(false);
        assert_eq!(active_style(), Style::Xbox);
        set_icons(true);
        assert_eq!(active_style(), Style::KeyCaps);
    }

    #[test]
    fn delayed_release_queue_retains_resources_for_eight_frames() {
        use super::{DelayedReleaseQueue, PromptContext, RETIRE_DELAY_FRAMES};
        assert_eq!(RETIRE_DELAY_FRAMES, 8);

        let mut q = DelayedReleaseQueue::default();
        q.enqueue("gen-1", 1, PromptContext::OnFoot);
        for frame in 1..8 {
            assert!(
                q.tick_frame().is_empty(),
                "resource released early on frame {frame}"
            );
            assert_eq!(q.len(), 1);
        }
        assert_eq!(q.tick_frame(), vec!["gen-1"]);
        assert!(q.is_empty());

        // Staggered generations expire independently on their own 8th frame.
        q.enqueue("gen-2", 2, PromptContext::Vehicle);
        assert!(q.tick_frame().is_empty());
        assert!(q.tick_frame().is_empty());
        q.enqueue("gen-3", 3, PromptContext::Aircraft);
        for _ in 0..5 {
            assert!(q.tick_frame().is_empty());
        }
        assert_eq!(q.tick_frame(), vec!["gen-2"]);
        assert!(q.tick_frame().is_empty());
        assert_eq!(q.tick_frame(), vec!["gen-3"]);
        assert!(q.is_empty());
    }

    #[test]
    fn keys_rev_atlas_install_retires_previous_generation_for_eight_frames() {
        use super::{PromptContext, PromptGeneration, RebuiltAtlas, RetiredResource};
        use std::collections::HashMap;

        let make_atlas = |rev: u64, ctx: PromptContext| {
            Box::new(RebuiltAtlas {
                keys_rev: rev,
                context: ctx,
                bytes: vec![rev as u8; 16].into_boxed_slice(),
                group_count: 1,
                tag_count: 1,
                glyphs: HashMap::new(),
            })
        };

        let mut pgen = PromptGeneration {
            active_atlas: None,
            retired: super::DelayedReleaseQueue::default(),
        };
        pgen.install_atlas(make_atlas(1, PromptContext::OnFoot));
        assert!(pgen.retired.is_empty());
        pgen.install_atlas(make_atlas(2, PromptContext::Aircraft));
        assert_eq!(pgen.retired.len(), 1);
        for _ in 0..7 {
            assert!(pgen.retired.tick_frame().is_empty());
        }
        let expired = pgen.retired.tick_frame();
        assert_eq!(expired.len(), 1);
        match &expired[0] {
            RetiredResource::Atlas(a) => {
                assert_eq!(a.keys_rev, 1);
                assert_eq!(a.context, PromptContext::OnFoot);
            }
            RetiredResource::Provider(_) => panic!("expected retired atlas"),
        }
        assert_eq!(pgen.active_atlas.as_ref().unwrap().keys_rev, 2);
        assert_eq!(pgen.active_atlas.as_ref().unwrap().context, PromptContext::Aircraft);
    }

    #[test]
    fn live_swap_preserves_200ms_debounce_and_500ms_cooldown() {
        use super::{
            APPLIED_STYLE, LAST_SWAP_MS, PENDING_SINCE_MS, PENDING_STYLE, SWAP_COOLDOWN_MS,
            SWAP_DEBOUNCE_MS, allow_live_swap,
        };
        use std::sync::atomic::Ordering;

        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(SWAP_DEBOUNCE_MS, 200);
        assert_eq!(SWAP_COOLDOWN_MS, 500);
        APPLIED_STYLE.store(u8::MAX, Ordering::Relaxed);
        LAST_SWAP_MS.store(0, Ordering::Relaxed);
        PENDING_STYLE.store(u8::MAX, Ordering::Relaxed);
        PENDING_SINCE_MS.store(0, Ordering::Relaxed);

        // First swap at startup is immediate.
        assert!(allow_live_swap(u8::MAX, 1, 100));
        // Second swap starts 200 ms hold debounce.
        assert!(!allow_live_swap(1, 2, 200));
        assert!(!allow_live_swap(1, 2, 399));
        // Even past 200 ms debounce, 500 ms cooldown since t=100 blocks until t=600.
        assert!(!allow_live_swap(1, 2, 599));
        assert!(allow_live_swap(1, 2, 600));
        // Same style passes immediately without debounce.
        assert!(allow_live_swap(2, 2, 601));
    }
}
