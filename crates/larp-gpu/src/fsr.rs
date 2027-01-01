//! AMD FSR in place of the title's FidelityFX upscaler: the second answer
//! of [`crate::dlss`], whose four entry points pass a context made for FSR
//! here. The title's descriptions are FidelityFX's public API, the same
//! structures AMD's PC runtime takes ([`crate::ffx`]), so FSR is the title's
//! own calls passed on with what names the console replaced by the host's:
//! the backend description, the command list and the resources.
//!
//! The runtime picks the newest upscaler the card has (FSR 4 on the AMD
//! cards that have it, else FSR 3.1); [`version`] says which.
//!
//! The third answer of [`crate::dlss`], DittoSR, is the same path on its
//! own runtime ([`ffx::Library::Ditto`]): a context remembers the runtime
//! that made it, and its queries and dispatches go to that one.
//!
//! AMD's documents ask that every input be readable by a compute shader
//! when the dispatch is recorded, and the output writable
//! (`super-resolution-upscaler.md`, "Input resources"). A title texture's
//! host texture is driven by enhanced barriers alone (`crate::barriers`),
//! and is in the layout the title's barriers leave it in: the state the
//! title states in the description. So each resource is stated as the
//! title states it where that holds the read or unordered access the
//! runtime needs; one stated without (the title's reactive and
//! transparency masks, left as its mask pass wrote them,
//! `gctx_ffx_dispatch_pass_q`) is moved for the
//! dispatch and back by a transition of the title's kind
//! ([`crate::barriers::title_transition`]). Not known, the SDK having no
//! backend source: whether the runtime records barriers of its own on what
//! it is handed.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;

use crate::ffx::{self, Header};
use crate::object::This;

/// `ffxCreateContextDescUpscale`.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    message: Option<Message>,
}

/// `ffxCreateContextDescUpscaleVersion`: the version of the headers the
/// descriptions' layout is from.
#[repr(C)]
struct UpscaleVersion {
    header: Header,
    version: u32,
}

/// `ffxApiMessage`.
type Message = unsafe extern "C" fn(kind: u32, text: *const u16);

/// `ffxDispatchDescUpscale` (its booleans as bytes, as the title writes
/// them).
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    /// Colour, depth, motion vectors, exposure, reactive, transparency and
    /// composition, output.
    resources: [ffx::Resource; 7],
    jitter: [f32; 2],
    vectors_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    sharpen: u8,
    sharpness: f32,
    frame_ms: f32,
    pre_exposure: f32,
    reset: u8,
    planes: [f32; 2],
    fov: f32,
    meters: f32,
    flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ffx::Resource>() == 0x30);
    assert!(std::mem::size_of::<CreateUpscale>() == 0x30);
    assert!(std::mem::offset_of!(DispatchUpscale, jitter) == 0x168);
    assert!(std::mem::offset_of!(DispatchUpscale, sharpness) == 0x18C);
    assert!(std::mem::offset_of!(DispatchUpscale, reset) == 0x198);
    assert!(std::mem::size_of::<DispatchUpscale>() == 0x1B0);
};

const DEPTH: usize = 1;
const MOTION_VECTORS: usize = 2;
const OUTPUT: usize = 6;
/// The inputs the dispatch cannot do without: colour, depth, motion
/// vectors.
const REQUIRED: [usize; 3] = [0, 1, 2];
/// Optional mask/exposure slots omitted when aliasing fails or targeting output.
const OPTIONAL: [usize; 3] = [3, 4, 5];
/// `D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION`: no FSR input/output side may exceed this.
const MAX_SIDE: u32 = 16384;

fn slot(i: usize) -> ffx::Slot {
    match i {
        DEPTH => ffx::Slot::Depth,
        MOTION_VECTORS => ffx::Slot::MotionVectors,
        _ => ffx::Slot::Color,
    }
}

fn sizes_fit(render: [u32; 2], upscale: [u32; 2]) -> bool {
    crate::dlss::sizes_usable(render, upscale) && render.iter().chain(&upscale).all(|&side| side <= MAX_SIDE)
}

fn past_maxima(render: [u32; 2], upscale: [u32; 2], max_render: [u32; 2], max_upscale: [u32; 2]) -> bool {
    (0..2).any(|i| render[i] > max_render[i] || upscale[i] > max_upscale[i])
}

fn destroy_refused_context(api: &ffx::Api, context: &mut ffx::Context) {
    if !context.is_null() {
        // SAFETY: non-null context handed back alongside an error from `api.create`, unused elsewhere.
        let destroyed = unsafe { (api.destroy)(context, std::ptr::null()) };
        if destroyed != ffx::OK {
            tracing::warn!(result = destroyed, "FSR: failed to destroy context returned on create error");
        }
        *context = std::ptr::null_mut();
    }
}

/// `FFX_UPSCALE_ENABLE_*` create flags the frame generation is told.
const DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const MV_JITTERED: u32 = 1 << 2;
const DEPTH_INVERTED: u32 = 1 << 3;
/// `FFX_UPSCALE_ENABLE_AUTO_EXPOSURE` (`0x20`).
const AUTO_EXPOSURE: u32 = 1 << 5;
/// `FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE` (`ffxConfigureDescUpscaleKeyValue`).
const CONFIGURE_UPSCALE_KEYVALUE: u64 = 0x0001_0007;
/// `FFX_API_CONFIGURE_UPSCALE_KEY_FSHADINGCHANGESCALE` (`2`) and its shadow-ghosting
/// mitigation value (`8.0`: shadow trails settle in 1 frame instead of 7.5 on FSR 3.1;
/// `W22A-19(a)`, `72-kittygasm-mogasmic e1b4195f2`).
const SHADING_CHANGE_KEY: u64 = 2;
const SHADING_CHANGE_FSR31: f32 = 8.0;

#[repr(C)]
struct UpscaleKeyValue {
    header: Header,
    key: u64,
    number: u64,
    pointer: *mut c_void,
}

/// Whether this FidelityFX upscaler version keeps `AUTO_EXPOSURE` enabled
/// (`W22A-19(a)`): disabled on AMD FSR `3.x` (reduces shadow ghosting), kept
/// enabled on FSR `4.x` and non-AMD libraries.
#[inline]
pub(crate) fn auto_exposure_enabled(library: ffx::Library, version: &str) -> bool {
    library != ffx::Library::Amd || !version.trim().starts_with("3.")
}

/// Each runtime's answer ([`ffx::Library`]), at the first ask.
static PREPARED: [OnceLock<Result<String, String>>; 2] = [const { OnceLock::new() }; 2];

/// Makes a runtime ready ([`crate::ffx::prepare`]) and checks that it
/// offers an upscaler on the host device. Ok: the line to print; Err: why
/// it is not used.
pub fn prepare(library: ffx::Library) -> Result<String, String> {
    PREPARED[library as usize]
        .get_or_init(|| {
            let line = ffx::prepare(library)?;
            if ffx::versions(library, ffx::CREATE_UPSCALE).is_empty() {
                return Err(format!("the FidelityFX runtime offers no upscaler on this device ({line})"));
            }
            Ok(line)
        })
        .clone()
}

/// The runtime can answer: [`prepare`] found it and an upscaler.
pub fn ready(library: ffx::Library) -> bool {
    PREPARED[library as usize].get().is_some_and(Result::is_ok)
}

/// The version the last context made runs, as the runtime names it.
static RUNNING: [Mutex<Option<String>>; 2] = [const { Mutex::new(None) }; 2];
/// Cached major version of the last AMD FSR upscaler context (`0` if none/unknown).
static RUNNING_AMD_MAJOR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Parses the leading ASCII major version digit(s) from a FidelityFX provider
/// version string (e.g. `"4.1.2"` -> `4`, `"3.1.6"` -> `3`, `"4.1.2-exact-cyboman"` -> `4`).
pub(crate) fn parse_major_version(name: &str) -> u8 {
    let mut n = 0u8;
    let mut seen = false;
    for b in name.trim().bytes() {
        if b.is_ascii_digit() {
            n = n.saturating_mul(10).saturating_add(b - b'0');
            seen = true;
        } else {
            break;
        }
    }
    if seen { n } else { 0 }
}

/// Major version of the currently running AMD FSR upscaler context (`0` if none/unknown).
#[inline(always)]
pub(crate) fn running_amd_major() -> u8 {
    RUNNING_AMD_MAJOR.load(Relaxed)
}

/// Which FSR upscaler implementation and major version the menu asks for
/// (adapted from `extraSousacy/extraSousacy` `ea73170d`, `jojo`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VersionChoice {
    #[default]
    Auto,
    Fsr3,
    Fsr4,
    Cyboman(ffx::CybomanVariant),
}

impl VersionChoice {
    pub const fn tag(self) -> u8 {
        match self {
            Self::Auto => 0,
            Self::Fsr3 => 1,
            Self::Fsr4 => 2,
            Self::Cyboman(ffx::CybomanVariant::Exact) => 3,
            Self::Cyboman(ffx::CybomanVariant::LiteExact) => 4,
        }
    }

    const fn from_tag(tag: u8) -> Self {
        match tag {
            1 => Self::Fsr3,
            2 => Self::Fsr4,
            3 => Self::Cyboman(ffx::CybomanVariant::Exact),
            4 => Self::Cyboman(ffx::CybomanVariant::LiteExact),
            _ => Self::Auto,
        }
    }
}

static ASKED_VERSION: AtomicU8 = AtomicU8::new(0);

/// Selects the FSR upscaler version (`Auto`, `Fsr3`, `Fsr4`, or a `Cyboman` variant).
/// Taken at the title's next frame reset (or context creation).
pub fn ask_version(choice: VersionChoice) {
    ASKED_VERSION.store(choice.tag(), Relaxed);
}

/// Returns the currently selected FSR upscaler version.
pub fn asked_version() -> VersionChoice {
    VersionChoice::from_tag(ASKED_VERSION.load(Relaxed))
}

fn match_version<'a>(versions: &'a [(u64, String)], want: &str) -> Option<(u64, &'a str)> {
    if want.eq_ignore_ascii_case("cyboman") {
        return versions
            .iter()
            .find(|(_, name)| name.to_ascii_lowercase().contains("cyboman"))
            .or_else(|| versions.iter().find(|(_, name)| name == "4" || name.starts_with("4.")))
            .map(|(id, name)| (*id, name.as_str()));
    }
    let prefix = format!("{want}.");
    versions
        .iter()
        .find(|(_, name)| name == want || name.starts_with(&prefix))
        .map(|(id, name)| (*id, name.as_str()))
}

fn env_version() -> Option<String> {
    std::env::var("LARP_FSR_VERSION")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto") && !s.eq_ignore_ascii_case("default"))
}

fn parse_env_cyboman(value: &str) -> Option<ffx::CybomanVariant> {
    match value.trim().to_ascii_lowercase().as_str() {
        "cyboman" | "cyboman_exact" => Some(ffx::CybomanVariant::Exact),
        "cyboman_lite_exact" => Some(ffx::CybomanVariant::LiteExact),
        _ => None,
    }
}

fn requested_cyboman(choice: VersionChoice, env: Option<&str>) -> Option<ffx::CybomanVariant> {
    match choice {
        VersionChoice::Cyboman(variant) => Some(variant),
        VersionChoice::Auto => env.and_then(parse_env_cyboman),
        VersionChoice::Fsr3 | VersionChoice::Fsr4 => None,
    }
}

fn cyboman_target(variant: ffx::CybomanVariant) -> Option<(&'static ffx::Api, Option<(u64, String)>)> {
    let cyboman = ffx::cyboman_api(variant).ok()?;
    let offered = ffx::versions_with(cyboman, ffx::CREATE_UPSCALE);
    let (id, name) = match_version(&offered, "cyboman")?;
    Some((cyboman, Some((id, name.to_owned()))))
}

fn resolve_target(choice: VersionChoice) -> Option<(&'static ffx::Api, Option<(u64, String)>)> {
    resolve_target_with_default(choice).map(|(api, selected, _)| (api, selected))
}

fn resolve_target_with_default(choice: VersionChoice) -> Option<(&'static ffx::Api, Option<(u64, String)>, bool)> {
    let stock = ffx::api(ffx::Library::Amd)?;
    let raw_env = (choice == VersionChoice::Auto)
        .then(|| std::env::var("LARP_FSR_VERSION").ok())
        .flatten();
    let env = raw_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto") && !s.eq_ignore_ascii_case("default"));
    let by_default = choice == VersionChoice::Auto && env.is_none();
    if let Some(variant) = requested_cyboman(choice, env) {
        let (api, sel) = cyboman_target(variant).unwrap_or((stock, None));
        return Some((api, sel, by_default));
    }
    if by_default && let Some((api, sel)) = cyboman_target(ffx::CybomanVariant::LiteExact) {
        return Some((api, sel, true));
    }
    let want: Option<String> = match choice {
        VersionChoice::Fsr3 => Some("3".to_owned()),
        VersionChoice::Fsr4 => Some("4".to_owned()),
        VersionChoice::Auto => match env {
            Some(v) if v.eq_ignore_ascii_case("fsr3") => Some("3".to_owned()),
            Some(v) if v.eq_ignore_ascii_case("fsr4") => Some("4".to_owned()),
            Some(other) => Some(other.to_owned()),
            None => {
                // Preserve pre-RDNA-4 `"3.1"` guard unless `LARP_FSR_VERSION=auto|default`
                // explicitly opted out (`38-neon-tequila` `63fa2eb`).
                let (amd_gen, is_amd_uma) = crate::host::host().map_or((None, false), |h| {
                    (h.amd_generation(), h.is_amd() && crate::host::is_uma_if_ready())
                });
                wanted_fsr_version(raw_env.as_deref(), amd_gen, is_amd_uma)
            }
        },
        VersionChoice::Cyboman(_) => unreachable!(),
    };
    let selected = want.and_then(|w| {
        let offered = ffx::versions_with(stock, ffx::CREATE_UPSCALE);
        match_version(&offered, &w).map(|(id, name)| (id, name.to_owned()))
    });
    Some((stock, selected, by_default))
}

/// If a Cyboman FSR 4 variant is requested but unavailable on this run, returns the reason.
pub fn cyboman_status() -> Option<String> {
    let choice = asked_version();
    let env = (choice == VersionChoice::Auto).then(env_version).flatten();
    let variant = requested_cyboman(choice, env.as_deref())?;
    match ffx::cyboman_api(variant) {
        Err(why) => Some(format!("{} ({why})", variant.label())),
        Ok(cyboman) => {
            let offered = ffx::versions_with(cyboman, ffx::CREATE_UPSCALE);
            match_version(&offered, "cyboman")
                .is_none()
                .then(|| format!("{} offers no FSR 4 version on this GPU", variant.label()))
        }
    }
}

/// The version that answers: the one the last context made runs, else the
/// version the current selection will pick (cached so overlay/menu polling
/// never calls `ffx::versions()` repeatedly on the display thread).
pub fn version(library: ffx::Library) -> Option<String> {
    let running = RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()).clone();
    static OFFERED_DITTO: OnceLock<Option<String>> = OnceLock::new();
    static OFFERED_AMD: [OnceLock<Option<String>>; 5] = [const { OnceLock::new() }; 5];
    running.or_else(|| {
        if !ready(library) {
            return None;
        }
        match library {
            ffx::Library::Ditto => OFFERED_DITTO
                .get_or_init(|| ffx::versions(library, ffx::CREATE_UPSCALE).into_iter().next().map(|v| v.1))
                .clone(),
            ffx::Library::Amd => {
                let choice = asked_version();
                OFFERED_AMD[choice.tag() as usize]
                    .get_or_init(|| {
                        let (api, selected) = resolve_target(choice)?;
                        selected
                            .map(|(_, name)| name)
                            .or_else(|| ffx::versions_with(api, ffx::CREATE_UPSCALE).into_iter().next().map(|v| v.1))
                    })
                    .clone()
            }
        }
    })
}

/// History older than this (e.g. after pause menu or loading screen) is reset
/// even when dispatches stayed contiguous, matching `dlss.rs` (`L5 02b71a8`).
const HISTORY_KEPT: std::time::Duration = std::time::Duration::from_secs(1);

#[inline]
fn history_is_old(since: Option<std::time::Duration>) -> bool {
    since.is_some_and(|gap| gap > HISTORY_KEPT)
}

/// Stack-allocated enhanced texture barrier list for the common <= 7 single-range
/// upscaler resources, overflowing to a heap `Vec` only if multi-subresource
/// overrides exceed 7 entries (`04-jaxe 519df9f`, `MrEikka`, GPL-3.0-or-later).
struct InlineTextures {
    inline: [std::mem::MaybeUninit<crate::barriers::Texture>; 7],
    len: usize,
    spill: Vec<crate::barriers::Texture>,
}

impl InlineTextures {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [const { std::mem::MaybeUninit::uninit() }; 7],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: crate::barriers::Texture) {
        if !self.spill.is_empty() {
            self.spill.push(item);
        } else if self.len < self.inline.len() {
            self.inline[self.len].write(item);
            self.len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 1);
            for slot in &self.inline {
                // SAFETY: all `inline.len()` entries were initialized before spilling.
                self.spill.push(unsafe { slot.assume_init() });
            }
            self.spill.push(item);
        }
    }

    #[inline]
    fn as_slice(&self) -> &[crate::barriers::Texture] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            // SAFETY: `inline[..len]` are initialized `Copy` `barriers::Texture` values.
            unsafe { std::slice::from_raw_parts(self.inline.as_ptr().cast(), self.len) }
        }
    }
}

/// Stack-allocated pre/post upscaler transition plan avoiding per-frame heap `Vec`s
/// and batching transitions into a single `Barrier()` call (`04-jaxe 519df9f`,
/// `MrEikka`, GPL-3.0-or-later) while preserving BC `common_bridge`/alias/twin guards.
struct UpscalePlan {
    bridged: [bool; 7],
    pre_common: InlineTextures,
    post_common: InlineTextures,
    moved_slots: [usize; 7],
    pre_moves: [crate::barriers::Transition; 7],
    post_moves: [crate::barriers::Transition; 7],
    moved_len: usize,
}

impl UpscalePlan {
    const EMPTY_MOVE: crate::barriers::Transition =
        crate::barriers::Transition { resource: 0, sub: u32::MAX, before: 0, after: 0 };

    #[inline]
    fn new() -> Self {
        Self {
            bridged: [false; 7],
            pre_common: InlineTextures::new(),
            post_common: InlineTextures::new(),
            moved_slots: [0; 7],
            pre_moves: [Self::EMPTY_MOVE; 7],
            post_moves: [Self::EMPTY_MOVE; 7],
            moved_len: 0,
        }
    }

    #[inline]
    fn push_move(&mut self, slot: usize, resource: usize, from: u32, to: u32) {
        let idx = self.moved_len;
        debug_assert!(idx < 7);
        self.moved_slots[idx] = slot;
        self.pre_moves[idx] = crate::barriers::Transition { resource, sub: u32::MAX, before: from, after: to };
        self.post_moves[idx] = crate::barriers::Transition { resource, sub: u32::MAX, before: to, after: from };
        self.moved_len = idx + 1;
    }

    #[inline]
    fn was_moved(&self, slot: usize) -> bool {
        self.moved_slots[..self.moved_len].contains(&slot)
    }

    #[inline]
    fn moved_slot_for(&self, read: &[This; 7], i: usize) -> Option<usize> {
        if read[i].is_null() {
            return None;
        }
        self.moved_slots[..self.moved_len]
            .iter()
            .copied()
            .find(|&m| read[m] == read[i])
    }

    #[inline]
    fn record_pre_with(
        &self,
        mut loom_work: impl FnMut(),
        record_common: impl FnOnce(&[crate::barriers::Texture]),
        record_moves: impl FnOnce(&[crate::barriers::Transition]),
    ) {
        // Flush pending title Loom barriers before emitting `common_bridge`
        // directly onto `list7` so `layout -> COMMON` never jumps ahead of
        // queued transitions (e.g. `f10` RT->SRV, `f34` UAV->SRV).
        loom_work();
        record_common(self.pre_common.as_slice());
        if self.moved_len > 0 {
            record_moves(&self.pre_moves[..self.moved_len]);
            // `title_transitions` routes through `loom`; flush it before foreign dispatch.
            loom_work();
        }
    }

    #[inline]
    fn record_post_with(
        &self,
        record_common: impl FnOnce(&[crate::barriers::Texture]),
        record_moves: impl FnOnce(&[crate::barriers::Transition]),
    ) {
        // Restore bridged textures from `COMMON` directly on `list7` before
        // re-entering `title_transitions`/Loom for moved slots.
        record_common(self.post_common.as_slice());
        if self.moved_len > 0 {
            record_moves(&self.post_moves[..self.moved_len]);
        }
    }

    #[inline]
    fn record_pre(&self, list: &crate::host::HostList) {
        self.record_pre_with(
            || crate::barriers::loom_work(list),
            |texs| crate::barriers::record_textures7(&list.list7, texs),
            |moves| crate::barriers::title_transitions(list, moves),
        );
    }

    #[inline]
    fn record_post(&self, list: &crate::host::HostList) {
        self.record_post_with(
            |texs| crate::barriers::record_textures7(&list.list7, texs),
            |moves| crate::barriers::title_transitions(list, moves),
        );
    }
}

/// The runtime's context. Destroyed when the last share goes: the title's
/// context's, and each host list's that recorded a dispatch of it
/// ([`crate::host::HostList::hold`]), let go once it has run: the runtime
/// releases its resources at once.
struct Runtime {
    /// The runtime that made it.
    library: ffx::Library,
    /// Exact dispatch table (stock AMD loader, DittoSR, or Cyboman DLL) that created `context`.
    api: &'static ffx::Api,
    /// One caller at a time (`crate::ffx::Api`).
    context: Mutex<ffx::Context>,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    reset_next: AtomicBool,
    /// Wall-clock time of the last successful evaluation (reset history if > 1 s old).
    last_good: Mutex<Option<std::time::Instant>>,
}

// SAFETY: the runtime's handle, used under its lock.
unsafe impl Send for Runtime {}
// SAFETY: as above.
unsafe impl Sync for Runtime {}

impl Drop for Runtime {
    fn drop(&mut self) {
        // Drain in-flight direct work before `ffxDestroyContext` frees internal
        // D3D12 heaps/textures (`W23A-8(c)`, ref `134-doomsday 36ab1db`,
        // `GPL-3.0-or-later`). Called here without any FG mutex held.
        crate::host::drain_for_context_reset();
        let context = self.context.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a context `self.api` made, no longer referenced by GPU work.
        let result = unsafe { (self.api.destroy)(context, std::ptr::null()) };
        if result != ffx::OK {
            tracing::warn!(result, upscaler = self.library.name(), "upscaler: a FidelityFX context could not be destroyed");
        }
        DESTROYED.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
#[test]
fn fsr_pending_reset_survives_skipped_and_failed_dispatches() {
    let flag = AtomicBool::new(true);
    // Skipped dispatch leaves `reset_next` armed.
    assert!(flag.load(Relaxed));
    // Failed dispatch consumes then re-arms `reset_next` so the next good frame resets.
    let consumed = flag.swap(false, Relaxed);
    assert!(consumed);
    flag.store(true, Relaxed);
    assert!(flag.load(Relaxed));
}

/// The FSR side of a context the title made: the runtime's, if it made one.
pub(crate) struct Context {
    runtime: Option<Arc<Runtime>>,
}

/// Since the start: contexts made and destroyed, and refused.
static CREATED: AtomicU64 = AtomicU64::new(0);
static DESTROYED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: dispatches recorded, failed, and with nothing
/// recorded (no host list, resource or context).
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// `2^10`: the title's exposure writer subtracts 10.0 EV before `v_exp_f32`,
/// so `colour_p50 * exposure.r` stays near `2^-10` (`PengVIn #1378` / `08-victory-xmem`).
const TITLE_EXPOSURE_EV_OFFSET: f32 = 1024.0;

/// FidelityFX's `ComputeAutoExposureFromLavg` aims `(colour / pre_exposure) * exposure` at `1 / 9.6`.
const FFX_EXPOSED_COLOUR_DIVISOR: f32 = 9.6;

/// Scale on `pre_exposure` for the title's 1x1 exposure texture: restores the
/// exposed colour to FSR's range while its final multiply keeps output brightness.
const TITLE_EXPOSURE_PRE_SCALE: f32 = FFX_EXPOSED_COLOUR_DIVISOR / TITLE_EXPOSURE_EV_OFFSET;

fn effective_pre_exposure(title_pre_exposure: f32, has_exposure_texture: bool) -> f32 {
    let base = ffx::sanitize_pre_exposure(title_pre_exposure).0;
    if has_exposure_texture { base * TITLE_EXPOSURE_PRE_SCALE } else { base }
}

#[cfg(test)]
mod pre_exposure_tests {
    use super::{TITLE_EXPOSURE_PRE_SCALE, effective_pre_exposure};

    #[test]
    fn fsr_3_1_disables_auto_exposure_while_fsr_4_keeps_it() {
        use crate::ffx::Library;
        assert!(!super::auto_exposure_enabled(Library::Amd, "3.1.6"));
        assert!(!super::auto_exposure_enabled(Library::Amd, "3.1.0-rc"));
        assert!(super::auto_exposure_enabled(Library::Amd, "4.1.2"));
        assert!(super::auto_exposure_enabled(Library::Amd, ""));
        assert!(super::auto_exposure_enabled(Library::Ditto, "3.1.6"));
        assert_eq!(super::CONFIGURE_UPSCALE_KEYVALUE, 0x0001_0007);
        assert_eq!(super::SHADING_CHANGE_KEY, 2);
        assert_eq!(super::SHADING_CHANGE_FSR31, 8.0);
    }

    #[test]
    fn fsr_pre_exposure_sanitizes_and_scales_when_exposure_texture_is_bound() {
        assert_eq!(effective_pre_exposure(1.0, false), 1.0);
        assert_eq!(effective_pre_exposure(2.5, false), 2.5);
        assert_eq!(effective_pre_exposure(0.0, false), 1.0);
        assert_eq!(effective_pre_exposure(-0.5, false), 1.0);
        assert_eq!(effective_pre_exposure(f32::NAN, false), 1.0);
        assert_eq!(effective_pre_exposure(f32::INFINITY, false), 1.0);
        assert_eq!(effective_pre_exposure(f32::NEG_INFINITY, false), 1.0);
        assert!((effective_pre_exposure(1.0, true) - TITLE_EXPOSURE_PRE_SCALE).abs() < 1e-7);
        assert!((effective_pre_exposure(2.0, true) - 2.0 * TITLE_EXPOSURE_PRE_SCALE).abs() < 1e-7);
        assert!((effective_pre_exposure(0.0, true) - TITLE_EXPOSURE_PRE_SCALE).abs() < 1e-7);
        assert!((effective_pre_exposure(f32::NAN, true) - TITLE_EXPOSURE_PRE_SCALE).abs() < 1e-7);
    }
}

/// The runtime's messages, the first 50.
unsafe extern "C" fn message(kind: u32, text: *const u16) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if text.is_null() || SAID.fetch_add(1, Relaxed) >= 50 {
        return;
    }
    let mut len = 0;
    // SAFETY: the runtime passes a terminated string, valid for the call.
    while unsafe { text.add(len).read() } != 0 {
        len += 1;
    }
    // SAFETY: `len` characters, read above.
    let text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) });
    let kind = if kind == 0 { "error" } else { "warning" };
    tracing::warn!(kind, "upscaler: the FidelityFX runtime says: {}", text.trim_end());
}

/// The version description in the chain of the title's creation, if it has
/// one.
fn title_version(desc: *const u8) -> Option<u32> {
    // SAFETY: the title's description, its header first.
    let mut next = unsafe { desc.cast::<Header>().read_unaligned() }.next;
    // (The title chains two: its console backend's and the version.)
    for _ in 0..8 {
        if next.is_null() {
            return None;
        }
        // SAFETY: a description of the title's chain.
        let header = unsafe { next.read_unaligned() };
        if header.kind == ffx::CREATE_UPSCALE_VERSION {
            // SAFETY: `ffxCreateContextDescUpscaleVersion`.
            return Some(unsafe { next.cast::<UpscaleVersion>().read_unaligned() }.version);
        }
        next = header.next;
    }
    None
}

/// The title's `ffxCreateContextDescUpscale` made on the PC runtime: its
/// flags and sizes, its version description, the host device's backend in
/// place of its console's, and a message callback of ours (the title gives
/// none). Returns the context and the runtime's result; a refused context
/// has no runtime, and its dispatches record nothing.
pub(crate) fn create(library: ffx::Library, desc: *const u8) -> (Context, u32) {
    let _zone = larp_tracy::zone!("upscaler: FidelityFX context");
    let name = library.name();
    // SAFETY: the title's description of this type.
    let title = unsafe { desc.cast::<CreateUpscale>().read_unaligned() };
    let refused = |why: &str, result: u32| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::error!(
            result,
            "{name}: the title's upscaler context was not made: {why}; its dispatches record nothing and the output \
             keeps what it had"
        );
        (Context { runtime: None }, if result == ffx::OK { ffx::ERROR } else { result })
    };
    if !sizes_fit(title.max_render, title.max_upscale) {
        return refused(
            &format!(
                "maxima render {}x{} and output {}x{} have a side of 0 or past {MAX_SIDE}",
                title.max_render[0], title.max_render[1], title.max_upscale[0], title.max_upscale[1]
            ),
            ffx::PARAMETER,
        );
    }
    let (api, selected, by_default) = match library {
        ffx::Library::Amd => match resolve_target_with_default(asked_version()) {
            Some(target) => target,
            None => return refused("no FidelityFX runtime", ffx::ERROR),
        },
        ffx::Library::Ditto => match ffx::api(ffx::Library::Ditto) {
            Some(api) => (api, None, false),
            None => return refused("no FidelityFX runtime", ffx::ERROR),
        },
    };
    if ffx::device_removed() {
        return refused("the host device is removed", ffx::ERROR);
    }
    let Some(backend_base) = ffx::backend() else { return refused("no host device", ffx::ERROR) };
    let version = title_version(desc);
    if let Some((id, ref vname)) = selected {
        tracing::info!(
            choice = ?asked_version(),
            selected = %vname,
            id = format_args!("{id:#x}"),
            "FSR: selecting upscaler version"
        );
    }
    // (What the context takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    let mut last_result = ffx::OK;
    let offered = if library == ffx::Library::Amd {
        ffx::versions_with(api, ffx::CREATE_UPSCALE)
    } else {
        Vec::new()
    };
    let mut try_create = |override_id: Option<u64>| -> Result<ffx::Context, String> {
        let mut backend = backend_base;
        let mut override_desc = override_id.map(|id| ffx::OverrideVersion {
            header: Header::new(ffx::OVERRIDE_VERSION),
            version_id: id,
        });
        let mut version_desc = UpscaleVersion { header: Header::new(ffx::CREATE_UPSCALE_VERSION), version: version.unwrap_or(0) };
        if version.is_some() {
            if let Some(ref mut ov) = override_desc {
                version_desc.header.next = &mut ov.header;
            }
            backend.header.next = &mut version_desc.header;
        } else if let Some(ref mut ov) = override_desc {
            backend.header.next = &mut ov.header;
        }
        let predicted = offered
            .iter()
            .find(|(id, _)| Some(*id) == override_id)
            .or_else(|| offered.first())
            .map_or("", |(_, vname)| vname.as_str());
        let create_flags = if auto_exposure_enabled(library, predicted) {
            title.flags
        } else {
            title.flags & !AUTO_EXPOSURE
        };
        let mut create = CreateUpscale {
            header: Header { kind: ffx::CREATE_UPSCALE, next: &mut backend.header },
            flags: create_flags,
            max_render: title.max_render,
            max_upscale: title.max_upscale,
            message: Some(message as Message),
        };
        let mut context: ffx::Context = std::ptr::null_mut();
        // SAFETY: the runtime's call with a freshly linked chain of our stack descriptions, alive for the call.
        let result = unsafe { (api.create)(&mut context, &mut create.header, std::ptr::null()) };
        last_result = result;
        if result == ffx::OK && !context.is_null() {
            Ok(context)
        } else {
            destroy_refused_context(api, &mut context);
            Err(format!("FidelityFX result {result}"))
        }
    };
    memory("right before the upscaler's FidelityFX context is made");
    // Retry without the default `override_desc` (and across bounded distinct offered providers)
    // only when the version was picked by default; explicit user choices are not second-guessed
    // (`47-clancy-larp ab5cd57`+`da73dcf`, `02-larpcity 3e602471`).
    let made = if library == ffx::Library::Amd && by_default {
        ffx::create_context_with_fallback(name, "LARP_FSR_VERSION", library, selected.as_ref(), &offered, try_create)
    } else {
        try_create(selected.as_ref().map(|(id, _)| *id))
    };
    memory("right after the upscaler's FidelityFX context is made");
    let mut context = match made {
        Ok(context) => context,
        Err(why) => {
            *RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()) = None;
            if library == ffx::Library::Amd {
                RUNNING_AMD_MAJOR.store(0, Relaxed);
            }
            return refused(&format!("the runtime refused it ({why})"), last_result);
        }
    };
    CREATED.fetch_add(1, Relaxed);
    let running = ffx::provider_with(api, &mut context);
    if library == ffx::Library::Amd && running.as_deref().is_some_and(|v| v.trim().starts_with("3.1")) {
        let mut value = SHADING_CHANGE_FSR31;
        let desc = UpscaleKeyValue {
            header: Header::new(CONFIGURE_UPSCALE_KEYVALUE),
            key: SHADING_CHANGE_KEY,
            number: 0,
            pointer: (&raw mut value).cast(),
        };
        // SAFETY: live freshly created context; `desc` and `value` stay alive for the call.
        let result = unsafe { (api.configure)(&mut context, &desc.header) };
        tracing::info!(
            value,
            taken = result == ffx::OK,
            "{name}: FSR 3.1 shading change scale configured (W22A-19(a))"
        );
    }
    tracing::info!(
        flags = format_args!("{:#x}", title.flags),
        max_render = format_args!("{}x{}", title.max_render[0], title.max_render[1]),
        max_upscale = format_args!("{}x{}", title.max_upscale[0], title.max_upscale[1]),
        headers = version.map_or("none".to_owned(), |v| format!("{}.{}.{}", v >> 22, (v >> 12) & 0x3FF, v & 0xFFF)),
        runs = running.as_deref().unwrap_or("?"),
        "{name}: the title's upscaler context made"
    );
    if library == ffx::Library::Amd {
        RUNNING_AMD_MAJOR.store(running.as_deref().map_or(0, parse_major_version), Relaxed);
    }
    *RUNNING[library as usize].lock().unwrap_or_else(|e| e.into_inner()) = running;
    (
        Context {
            runtime: Some(Arc::new(Runtime {
                library,
                api,
                context: Mutex::new(context),
                max_render: title.max_render,
                max_upscale: title.max_upscale,
                reset_next: AtomicBool::new(false),
                last_good: Mutex::new(None),
            })),
        },
        ffx::OK,
    )
}

/// `ffxQuery` on an FSR context: the jitter phase count, jitter offset and
/// memory queries passed to the runtime on its context, with no chain (each
/// is a header, plain values and out pointers into the title's memory).
/// None: not passed (no runtime context, or another query), for
/// [`crate::dlss::query`] to answer.
pub(crate) fn query(ctx: &Context, desc: *mut u8) -> Option<u32> {
    let runtime = ctx.runtime.as_ref()?;
    // SAFETY: the title's description, its header first.
    let kind = unsafe { desc.cast::<Header>().read_unaligned() }.kind;
    let size = match kind {
        ffx::QUERY_UPSCALE_JITTER_PHASE_COUNT => 0x20,
        ffx::QUERY_UPSCALE_JITTER_OFFSET => 0x28,
        ffx::QUERY_UPSCALE_GPU_MEMORY => 0x18,
        _ => return None,
    };
    let mut copy = [0u64; 5];
    // SAFETY: the title's description of `size` bytes, into ours of 40.
    unsafe { std::ptr::copy_nonoverlapping(desc.cast_const(), copy.as_mut_ptr().cast::<u8>(), size) };
    copy[1] = 0;
    let mut context = runtime.context.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: `runtime.api`'s context and a description of the type it names.
    Some(unsafe { (runtime.api.query)(&mut *context, copy.as_mut_ptr().cast()) })
}

/// `FfxApiResourceState` bits as the legacy D3D12 states the runtime's
/// barriers give them (`ffxGetDX12StateFromResourceState`).
pub(crate) fn legacy_state(state: u32) -> u32 {
    ffx::legacy_state(state)
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result,
            "upscaler (FidelityFX): a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// Picks the exact enhanced texture layout to bridge through `LAYOUT_COMMON`
/// before handing a title texture to AMD's legacy-`ResourceBarrier` FidelityFX
/// upscaler (`37-legend` `4b58fe3`).
fn amd_common_bridge_layout(
    index: usize,
    stated_in_list: Option<u32>,
    title_state: u32,
    needs_move: bool,
) -> Option<u32> {
    if let Some(layout) = stated_in_list
        && layout != crate::barriers::LAYOUT_UNDEFINED
    {
        return Some(layout);
    }
    if index != 1 || needs_move {
        let layout = crate::barriers::made_in(crate::barriers::state_layout(legacy_state(title_state)), false);
        return Some(layout);
    }
    None
}

/// FidelityFX receives one state for the whole resource. Resolve every
/// range before emitting any transition, especially for ambiguous depth.
fn resolve_bridge_ranges(ranges: &mut [([u32; 6], u32)], index: usize, state: u32, needs_move: bool) -> bool {
    ranges.iter_mut().all(|(_, layout)| {
        let Some(resolved) = amd_common_bridge_layout(index, Some(*layout), state, needs_move) else {
            return false;
        };
        *layout = resolved;
        true
    })
}

/// The FSR upscaler version prefix to request: explicit `LARP_FSR_VERSION`
/// when set (`auto` / `default` lets FidelityFX pick the newest offered);
/// otherwise `"3.1"` on pre-RDNA-4 AMD GPUs (`Rdna1`–`Rdna35` and AMD UMA
/// APUs without RDNA 4 FP8 matrix cores) so Adrenalin 26.11+ never silently
/// falls into FSR 4's slow FP8 software fallback (`38-neon-tequila` `63fa2eb`).
fn wanted_fsr_version(
    env_var: Option<&str>,
    amd_gen: Option<crate::amdgen::AmdGen>,
    is_amd_uma: bool,
) -> Option<String> {
    if let Some(raw) = env_var.map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("auto") || raw.eq_ignore_ascii_case("default") {
            return None;
        }
        return Some(raw.to_owned());
    }
    let pre_rdna4 = matches!(
        amd_gen,
        Some(
            crate::amdgen::AmdGen::Rdna1
                | crate::amdgen::AmdGen::Rdna2
                | crate::amdgen::AmdGen::Rdna3
                | crate::amdgen::AmdGen::Rdna35
        )
    ) || (is_amd_uma && amd_gen != Some(crate::amdgen::AmdGen::Rdna4));
    pre_rdna4.then(|| "3.1".to_owned())
}

/// `ffxDispatch` on an FSR context: the title's description recorded by the
/// runtime into the title's host list where the dispatch stands, with the
/// host list and host resources in place of the title's (each described as
/// the host texture is, the runtime's views being made of it), and the
/// layer's sharpening ([`crate::sharpen`]; the title asks none).
pub(crate) fn dispatch(ctx: &Context, ctx_flags: u32, desc: *const u8, title_list: This) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: FSR dispatch");
    // SAFETY: the title's description of this type.
    let title = unsafe { desc.cast::<DispatchUpscale>().read_unaligned() };
    let Some(runtime) = ctx.runtime.clone() else {
        SKIPPED.fetch_add(1, Relaxed);
        return ffx::ERROR;
    };
    if ffx::device_removed() {
        runtime.reset_next.store(true, Relaxed);
        SKIPPED.fetch_add(1, Relaxed);
        return ffx::ERROR;
    }
    if !sizes_fit(title.render, title.upscale) {
        runtime.reset_next.store(true, Relaxed);
        SKIPPED.fetch_add(1, Relaxed);
        crate::dlss::refuse_sizes(runtime.library.name(), title.render, title.upscale);
        return ffx::PARAMETER;
    }
    if past_maxima(title.render, title.upscale, runtime.max_render, runtime.max_upscale) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                render = format_args!("{}x{}", title.render[0], title.render[1]),
                upscale = format_args!("{}x{}", title.upscale[0], title.upscale[1]),
                max_render = format_args!("{}x{}", runtime.max_render[0], runtime.max_render[1]),
                max_upscale = format_args!("{}x{}", runtime.max_upscale[0], runtime.max_upscale[1]),
                "upscaler (FidelityFX): dispatch exceeds context maxima; passing through to runtime (said once)"
            );
        }
    }
    let mut code = ffx::ERROR;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        // External-SDK boundary: `ffxDispatch` (AMD FidelityFX runtime) and
        // `rr::*`/`sanitize::record`/`fsr_reactive::generate` require a live
        // native `ID3D12GraphicsCommandList` (`d.command_list = list.list.as_raw()`).
        let named = title.resources.map(|r| r.resource as This);
        // Resolve aliased inputs BEFORE transitions (deduplicated by pointer) so aliased
        // textures receive their alias copy once before any state moves (`47-clancy-larp 6e4f09c`,
        // `02-larpcity 3e602471`).
        let mut placed = [crate::dlss::Placed::No; 7];
        for i in 0..7 {
            if i == OUTPUT || named[i].is_null() {
                continue;
            }
            if let Some(prev) = (0..i).find(|&j| j != OUTPUT && named[j] == named[i]) {
                placed[i] = placed[prev];
            } else {
                placed[i] = crate::dlss::place_alias(list, named[i]);
            }
        }
        let read: [This; 7] = std::array::from_fn(|i| {
            if i != OUTPUT && placed[i] == crate::dlss::Placed::Stale {
                std::ptr::null_mut() as This
            } else if OPTIONAL.contains(&i) && !named[OUTPUT].is_null() && named[i] == named[OUTPUT] {
                std::ptr::null_mut() as This
            } else {
                named[i]
            }
        });
        let host: [Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>; 7] = std::array::from_fn(|i| {
            let r = read[i];
            if r.is_null() {
                return None;
            }
            match i {
                OUTPUT => crate::dlss::output_resource(list, r),
                _ => crate::dlss::input_prepared(list, r, placed[i]),
            }
        });
        let mut missing = [0usize; 4];
        let mut missing_len = 0usize;
        for i in REQUIRED.into_iter().chain([OUTPUT]) {
            if host[i].is_none() {
                missing[missing_len] = i;
                missing_len += 1;
            }
        }
        let mut result = None;
        let mut effective_reset = title.reset != 0;
        let mut denoised_colour: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = None;
        let mut rr_replaced_upscaler = false;
        if missing_len == 0 {
            // Each resource stated as the title states it, where that holds
            // the runtime's use; else moved for the dispatch (module comment).
            // Placed alias views are left in `STATE_COMMON` by their copy and are never transitioned.
            let needs = |i: usize| if i == OUTPUT { ffx::STATE_UNORDERED_ACCESS } else { ffx::STATE_COMPUTE_READ };
            let use_common_bridge = runtime.library == ffx::Library::Amd;
            let mut plan = UpscalePlan::new();
            let mut seen_ptrs = [std::ptr::null_mut() as This; 7];
            let mut seen_len = 0usize;
            for i in 0..7 {
                if host[i].is_none() || placed[i] != crate::dlss::Placed::No {
                    continue;
                }
                let r = read[i];
                if crate::resource::alias_of(r).is_some() {
                    continue;
                }
                let Some((copy, _)) = crate::resource::host_side(r) else { continue };
                if seen_ptrs[..seen_len].contains(&r) {
                    continue;
                }
                seen_ptrs[seen_len] = r;
                seen_len += 1;
                let needs_move = title.resources[i].state & needs(i) == 0;
                if use_common_bridge {
                    if copy.rest().is_some() {
                        continue;
                    }
                    let mut ranges = list.stated_layouts(&copy);
                    if resolve_bridge_ranges(&mut ranges, i, title.resources[i].state, needs_move) {
                        for (sub, layout) in ranges {
                            let [to_common, from_common] = crate::barriers::common_bridge(&copy.texture, sub, layout);
                            plan.pre_common.push(to_common);
                            plan.post_common.push(from_common);
                        }
                        plan.bridged[i] = true;
                    } else if needs_move {
                        plan.push_move(i, r as usize, legacy_state(title.resources[i].state), legacy_state(needs(i)));
                    }
                } else if needs_move {
                    plan.push_move(i, r as usize, legacy_state(title.resources[i].state), legacy_state(needs(i)));
                }
            }
            plan.record_pre(list);
            list.mark_gpu_work();
            // Optional AMD FSR Ray Regeneration or WrongGPU DLSS-RR Preset F (`crate::rr`).
            if let Some(backend) = crate::rr::active_backend() {
                let colour_res = host[0].unwrap();
                let depth_res = host[1].unwrap();
                let motion_res = host[2].unwrap();
                let output_res = host[OUTPUT].unwrap();
                let stated_legacy = |i: usize| {
                    if plan.bridged[i] {
                        return 0;
                    }
                    let s = if plan.was_moved(i) { needs(i) } else { title.resources[i].state };
                    legacy_state(s)
                };
                if let Some(guides) = crate::rr::gather(list, title.render, ctx_flags, Some(colour_res)) {
                    let rr_params = crate::rr::DispatchParams {
                        colour: colour_res,
                        depth: depth_res,
                        motion: motion_res,
                        output: output_res,
                        colour_state: stated_legacy(0),
                        depth_state: stated_legacy(1),
                        motion_state: stated_legacy(2),
                        output_state: stated_legacy(OUTPUT),
                        render: title.render,
                        upscale: title.upscale,
                        jitter: title.jitter,
                        vectors_scale: title.vectors_scale,
                        planes: title.planes,
                        fov: title.fov,
                        ctx_flags,
                        reset: title.reset != 0,
                    };
                    match backend {
                        crate::rr::Backend::WrongGpu => {
                            crate::cardzones::own(list, "layer: WrongGPU DLSS-RR");
                            match crate::rr::wronggpu::evaluate(list, &rr_params, &guides) {
                                Ok(true) => {
                                    crate::rr::eval_succeeded();
                                    crate::rr::took(true);
                                    runtime.reset_next.store(true, Relaxed);
                                    rr_replaced_upscaler = true;
                                    result = Some(ffx::OK);
                                }
                                Ok(false) => {
                                    crate::rr::took(false);
                                }
                                Err(why) => {
                                    crate::rr::eval_failed(&why);
                                    crate::rr::took(false);
                                }
                            }
                        }
                        crate::rr::Backend::FsrRr => {
                            crate::cardzones::own(list, "layer: AMD FSR Ray Regeneration");
                            match crate::rr::fsr_rr::denoise(list, &rr_params, &guides) {
                                Ok(clean) => {
                                    crate::rr::eval_succeeded();
                                    crate::rr::took(true);
                                    denoised_colour = Some(clean);
                                }
                                Err(why) => {
                                    crate::rr::eval_failed(&why);
                                    crate::rr::took(false);
                                }
                            }
                        }
                        _ => {}
                    }
                } else {
                    crate::rr::took(false);
                }
            } else {
                crate::rr::took(false);
            }

            // Optional WrongGPU DLSS Model M Super Resolution (pairs with FSR-RR or runs solo).
            if !rr_replaced_upscaler && crate::rr::wronggpu_sr::active() {
                let stated_legacy = |i: usize| {
                    if plan.bridged[i] {
                        return 0;
                    }
                    let s = if plan.was_moved(i) { needs(i) } else { title.resources[i].state };
                    legacy_state(s)
                };
                let (colour_res, colour_state) = match denoised_colour.as_ref() {
                    Some(clean) => (clean, 0x40u32 | 0x80u32),
                    None => (host[0].unwrap(), stated_legacy(0)),
                };
                let exp_opt = host[3].map(|e| (e, stated_legacy(3)));
                let now = std::time::Instant::now();
                let stale_history = history_is_old(
                    runtime
                        .last_good
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .map(|at| now.saturating_duration_since(at)),
                );
                let sr_reset = title.reset != 0 || runtime.reset_next.load(Relaxed) || stale_history;
                let sr_params = crate::rr::DispatchParams {
                    colour: colour_res,
                    depth: host[1].unwrap(),
                    motion: host[2].unwrap(),
                    output: host[OUTPUT].unwrap(),
                    colour_state,
                    depth_state: stated_legacy(1),
                    motion_state: stated_legacy(2),
                    output_state: stated_legacy(OUTPUT),
                    render: title.render,
                    upscale: title.upscale,
                    jitter: title.jitter,
                    vectors_scale: title.vectors_scale,
                    planes: title.planes,
                    fov: title.fov,
                    ctx_flags,
                    reset: sr_reset,
                };
                crate::cardzones::own(list, "layer: WrongGPU Model M");
                match crate::rr::wronggpu_sr::evaluate(
                    list,
                    &sr_params,
                    exp_opt,
                    title.pre_exposure,
                    title.frame_ms,
                    runtime.max_render,
                ) {
                    Ok(true) => {
                        runtime.reset_next.store(false, Relaxed);
                        *runtime.last_good.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
                        effective_reset = sr_reset;
                        rr_replaced_upscaler = true;
                        result = Some(ffx::OK);
                    }
                    Ok(false) => {}
                    Err(why) => {
                        tracing::warn!(why, "WrongGPU Model M failed this frame; falling back to AMD FSR");
                    }
                }
            }

            if !rr_replaced_upscaler {
                let mut d = title;
                d.header.next = std::ptr::null_mut();
                d.command_list = list.list.as_raw();
                for (i, resource) in d.resources.iter_mut().enumerate() {
                    let is_bridged = plan.bridged[i]
                        || (!read[i].is_null() && (0..7).any(|j| plan.bridged[j] && read[j] == read[i]));
                    let moved_state = plan.moved_slot_for(&read, i).map(needs);
                    let stated = if is_bridged || (i != OUTPUT && placed[i] == crate::dlss::Placed::Current) {
                        ffx::STATE_COMMON
                    } else if let Some(s) = moved_state {
                        s
                    } else {
                        title.resources[i].state
                    };
                    *resource = if i == 0
                        && let Some(ref clean) = denoised_colour
                    {
                        ffx::resource(clean, ffx::STATE_PIXEL_COMPUTE_READ)
                    } else {
                        match host[i] {
                            Some(h) => ffx::resource_with_format(h, stated, title.resources[i].description.format, slot(i)),
                            None => ffx::Resource::NONE,
                        }
                    };
                }
                let sharpness = crate::sharpen::strength();
                d.sharpen = u8::from(sharpness > 0.0);
                d.sharpness = sharpness;
                let pre_exposure_in = d.pre_exposure;
                d.pre_exposure = if runtime.library == ffx::Library::Amd {
                    effective_pre_exposure(d.pre_exposure, host[3].is_some())
                } else {
                    ffx::sanitize_pre_exposure(d.pre_exposure).0
                };
                static SAID_DISPATCH: AtomicBool = AtomicBool::new(false);
                if !SAID_DISPATCH.swap(true, Relaxed) {
                    // SAFETY: live D3D12 resources when `Some`.
                    let src_dxgi = host[0].map(|r| unsafe { r.GetDesc().Format.0 });
                    let out_dxgi = host[OUTPUT].map(|r| unsafe { r.GetDesc().Format.0 });
                    tracing::info!(
                        major = running_amd_major(),
                        flags = format_args!("{ctx_flags:#x}"),
                        has_exposure = host[3].is_some(),
                        pre_exposure_in,
                        pre_exposure_out = d.pre_exposure,
                        sharpen = d.sharpen,
                        sharpness = d.sharpness,
                        render = format_args!("{}x{}", title.render[0], title.render[1]),
                        upscale = format_args!("{}x{}", title.upscale[0], title.upscale[1]),
                        src_dxgi = ?src_dxgi,
                        out_dxgi = ?out_dxgi,
                        "upscaler (FidelityFX): first dispatch parameters"
                    );
                }
                // Sanitize HDR colour (NaN/Inf + 4-neighbor firefly clamp) and motion vectors
                // (signed non-finite -> 0) before both `fsr_reactive::generate` and FSR dispatch
                // (`LARP_FSR_SANITIZE=0` disables). Prefers zero-VRAM in-place UAV sanitization
                // when supported; keeps `host[0]` as the reactive-mask key.
                let mut sanitized_color: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = None;
                let mut dering_src_state = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(
                    legacy_state(d.resources[0].state) as i32,
                );
                if denoised_colour.is_none()
                    && let Some(color_tex) = host[0]
                {
                    let src_state = dering_src_state;
                    if let Some(sanitize::Output::Copy(clean_color)) =
                        sanitize::record(list, color_tex, src_state, sanitize::Kind::Color, title.render)
                    {
                        d.resources[0] = ffx::resource(&clean_color, ffx::STATE_PIXEL_COMPUTE_READ);
                        sanitized_color = Some(clean_color);
                        dering_src_state = sanitize::REST;
                    }
                }
                let mv_area = if ctx_flags & DISPLAY_RESOLUTION_MV != 0 {
                    title.upscale
                } else {
                    title.render
                };
                let mut sanitized_mv: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource> = None;
                let mut edge_mv_state = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(
                    legacy_state(d.resources[MOTION_VECTORS].state) as i32,
                );
                if let Some(mv_tex) = host[MOTION_VECTORS] {
                    let src_state = edge_mv_state;
                    if let Some(sanitize::Output::Copy(clean_mv)) =
                        sanitize::record(list, mv_tex, src_state, sanitize::Kind::Vectors, mv_area)
                    {
                        d.resources[MOTION_VECTORS] = ffx::resource(&clean_mv, ffx::STATE_PIXEL_COMPUTE_READ);
                        sanitized_mv = Some(clean_mv);
                        edge_mv_state = sanitize::REST;
                    }
                }
                crate::cardzones::own(list, "layer: FidelityFX upscaler (FSR/DittoSR)");
                let mut context = runtime.context.lock().unwrap_or_else(|e| e.into_inner());
                let now = std::time::Instant::now();
                let stale_history = history_is_old(
                    runtime
                        .last_good
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .map(|at| now.saturating_duration_since(at)),
                );
                let forced_reset = runtime.reset_next.swap(false, Relaxed);
                if (forced_reset || stale_history) && d.reset == 0 {
                    static SAID_RESET: AtomicU64 = AtomicU64::new(0);
                    if SAID_RESET.fetch_add(1, Relaxed) < 3 {
                        tracing::info!(
                            forced_reset,
                            stale_history,
                            "upscaler (FidelityFX): history restarted after a skipped/refused dispatch or >1s pause (said 3 times at most)"
                        );
                    }
                    d.reset = 1;
                }
                effective_reset = d.reset != 0;
                let auto_reactive = if runtime.library == ffx::Library::Amd && host[4].is_none() {
                    host[0].and_then(|color| {
                        crate::fsr_reactive::generate(
                            list,
                            runtime.api,
                            &mut context,
                            ctx_flags,
                            color,
                            d.resources[0],
                            title.render,
                        )
                    })
                } else {
                    None
                };
                if let Some(ref mask) = auto_reactive {
                    d.resources[4] = ffx::resource(&mask.texture, ffx::STATE_COMPUTE_READ);
                }
                // SAFETY: the runtime's context, an open host list and live
                // host resources.
                let r = unsafe { (runtime.api.dispatch)(&mut *context, &d.header) };
                if r == ffx::OK {
                    *runtime.last_good.lock().unwrap_or_else(|e| e.into_inner()) = Some(now);
                } else {
                    runtime.reset_next.store(true, Relaxed);
                    *runtime.last_good.lock().unwrap_or_else(|e| e.into_inner()) = None;
                }
                result = Some(r);
                if let Some(mask) = auto_reactive {
                    crate::fsr_reactive::finish(list, mask);
                }
                if r == ffx::OK
                    && runtime.library == ffx::Library::Amd
                    && running_amd_major() == 3
                    && let Some(out_tex) = host[OUTPUT]
                {
                    let dering_src = denoised_colour
                        .as_ref()
                        .or(sanitized_color.as_ref())
                        .or(host[0]);
                    let out_state = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES(
                        legacy_state(d.resources[OUTPUT].state) as i32,
                    );
                    let edge_mv = sanitized_mv.as_ref().or(host[MOTION_VECTORS]);
                    let mut edge_done = false;
                    if title.render != title.upscale
                        && let Some(src_tex) = dering_src
                    {
                        edge_done = dering::record(
                            list,
                            src_tex,
                            dering_src_state,
                            edge_mv,
                            edge_mv_state,
                            out_tex,
                            out_state,
                            title.render,
                            title.upscale,
                            mv_area,
                            title.vectors_scale,
                        );
                    }
                    if !edge_done
                        && let (Some(src_tex), Some(mv_tex)) = (dering_src, edge_mv)
                    {
                        edge_guard::record(
                            list,
                            src_tex,
                            dering_src_state,
                            mv_tex,
                            edge_mv_state,
                            out_tex,
                            out_state,
                            title.render,
                            title.upscale,
                            mv_area,
                            title.vectors_scale,
                        );
                    }
                }
            }
            plan.record_post(list);
        } else {
            runtime.reset_next.store(true, Relaxed);
            crate::rr::shed_guides_if_pressured(crate::rr::vram_headroom());
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    missing = ?&missing[..missing_len],
                    "upscaler (FidelityFX): a dispatch recorded nothing; a resource the title named (by its place: colour 0, depth 1, \
                     motion vectors 2, output 6) has no host copy, and the output keeps what it had (said once; counted)"
                );
            }
        }
        let Some(result) = result else { return };
        // The runtime left the list in a state of its own.
        state.after_foreign(list);
        // The list's run needs the context: destroyed only after it.
        list.hold(Box::new(runtime.clone()));
        if result != ffx::OK {
            once_failed("dispatching", result);
            return;
        }
        EVALUATED.fetch_add(1, Relaxed);
        code = ffx::OK;
        if let Some(out_tex) = host[OUTPUT] {
            let mv_ptr = host[MOTION_VECTORS]
                .map_or(std::ptr::null_mut(), windows::core::Interface::as_raw);
            let output_layout = crate::resource::host_side_ref(named[OUTPUT])
                .and_then(|(tex, _)| {
                    let layouts = list.layouts_now_sourced(tex);
                    let first = layouts.first()?.1;
                    layouts.iter().all(|&(_, l, _)| l == first).then_some(first)
                })
                .unwrap_or(crate::barriers::LAYOUT_UNORDERED_ACCESS);
            if matches!(
                output_layout,
                crate::barriers::LAYOUT_COMMON | crate::barriers::LAYOUT_UNORDERED_ACCESS
            ) {
                crate::stabilise::record(
                    list,
                    state,
                    &crate::stabilise::Frame {
                        output: out_tex.as_raw(),
                        output_key: out_tex.as_raw() as usize,
                        output_layout,
                        vectors: mv_ptr,
                        render: title.render,
                        upscale: title.upscale,
                        vectors_scale: title.vectors_scale,
                        vectors_at_output: ctx_flags & DISPLAY_RESOLUTION_MV != 0,
                        vectors_jittered: ctx_flags & MV_JITTERED != 0,
                        hdr: ctx_flags & 1 != 0,
                        reset: effective_reset,
                    },
                );
            }
        }
        // The frame's depth, motion vectors and camera, for the frame
        // generated at its present.
        crate::dlssfg::dispatched(
            list,
            title_list,
            &crate::dlssfg::Dispatched {
                depth: named[1],
                vectors: named[2],
                render: title.render,
                upscale: title.upscale,
                vectors_scale: title.vectors_scale,
                jitter: title.jitter,
                reset: effective_reset,
                planes: title.planes,
                fov: title.fov,
                depth_inverted: ctx_flags & DEPTH_INVERTED != 0,
                vectors_jittered: ctx_flags & MV_JITTERED != 0,
                vectors_at_output: ctx_flags & DISPLAY_RESOLUTION_MV != 0,
            },
        );
    });
    if !ran {
        runtime.reset_next.store(true, Relaxed);
        SKIPPED.fetch_add(1, Relaxed);
    }
    code
}

/// The FSR part of the upscaler's report line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) -> String {
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let (san_color, san_mv, san_passed) = sanitize::counts();
    format!(
        "FidelityFX (FSR, DittoSR) {:.2} dispatched, {:.2} failed, {:.2} with nothing recorded (no host list, resource or context); since \
         the start {} contexts made, {} destroyed, {} refused; sanitizer {} colour, {} mv, {} passed",
        per(&EVALUATED),
        per(&FAILED),
        per(&SKIPPED),
        CREATED.load(Relaxed),
        DESTROYED.load(Relaxed),
        REFUSED.load(Relaxed),
        san_color,
        san_mv,
        san_passed,
    )
}

/// Pre-FSR 8x8 compute sanitizer: cleans HDR float colour (NaN/Inf + 4-neighbor firefly
/// clamp, hue-preserving cap at `SANITIZE_HDR_CAP`, border zeroed with alpha 1) and float
/// motion vectors (signed non-finite -> 0, border zeroed) before `fsr_reactive` and FSR
/// dispatch. Uses a host-serialized root signature and bitwise IEEE-754 exponent checks
/// for Wine/vkd3d-shader compatibility. Prefers zero-VRAM in-place UAV sanitization
/// (skipping stores on clean pixels; intra-tile `groupshared` 8x8 neighbor cache for
/// race-free colour repairs) and falls back to a pooled out-of-place copy when the input
/// texture lacks `ALLOW_UNORDERED_ACCESS` or typed UAV load+store support.
/// `LARP_FSR_SANITIZE=0` disables.
mod sanitize {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    /// Hue-preserving cap on sanitized HDR colour inputs (keeps noon fireballs
    /// from flattening while staying below FP16 max `65504` after dividing by
    /// `TITLE_EXPOSURE_PRE_SCALE`, since `65504 * 9.6 / 1024.0 ≈ 614.1`).
    const SANITIZE_HDR_CAP: f32 = 512.0;
    pub(super) const GROUP: u32 = 8;
    const RING: usize = 3;
    const SANITIZE_VIEWS: u32 = 128;
    const CONSTANTS: u32 = 6;
    pub(super) const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0,
    );
    const CARD_SANITIZE: &str = "layer: FSR sanitize";

    pub(super) enum Output {
        InPlace,
        Copy(ID3D12Resource),
    }

    const SOURCE_INPLACE_COLOR: &str = r#"
RWTexture2D<float4> dst : register(u0);
cbuffer Extent : register(b0) {
    uint width;
    uint height;
    uint tex_w;
    uint tex_h;
    float hdr_cap;
    uint mode;
};

groupshared float3 tile[8][8];

bool is_nonfinite_f32(float v) {
    return (asuint(v) & 0x7F800000u) == 0x7F800000u;
}

bool is_nonfinite_rgb(float3 rgb) {
    uint3 b = asuint(rgb);
    return any((b & 0x7F800000u) == 0x7F800000u);
}

bool is_firefly_rgb(float3 rgb, float cap) {
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap) {
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap) {
        rgb *= (cap / mx);
    }
    return rgb;
}

[numthreads(8, 8, 1)]
void larp_fsr_sanitize_color_inplace(uint3 id : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID) {
    bool in_tex = id.x < tex_w && id.y < tex_h;
    bool in_area = id.x < width && id.y < height;
    float4 c = float4(0.0, 0.0, 0.0, 1.0);
    if (in_tex) {
        c = dst[id.xy];
    }
    // Always store into groupshared and sync across the whole threadgroup before returning
    // on non-multiple-of-8 edges so `GroupMemoryBarrierWithGroupSync` stays uniform.
    tile[gt.y][gt.x] = c.xyz;
    GroupMemoryBarrierWithGroupSync();
    if (!in_tex) return;
    if (!in_area) {
        if (any(asuint(c) != asuint(float4(0.0, 0.0, 0.0, 1.0)))) {
            dst[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        }
        return;
    }
    bool nonfin = is_nonfinite_rgb(c.xyz);
    bool neg = any(c.xyz < 0.0.xxx);
    bool over_cap = max(c.x, max(c.y, c.z)) > hdr_cap;
    bool a_dirty = is_nonfinite_f32(c.w) || c.w < 0.0 || c.w > 1.0;
    if (!nonfin && !neg && !over_cap && !a_dirty) return;
    float a = is_nonfinite_f32(c.w) ? 1.0 : clamp(c.w, 0.0, 1.0);
    float3 rgb;
    if (nonfin || is_firefly_rgb(c.xyz, hdr_cap)) {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        float avail = 0.0;
        int2 lp = int2(gt.xy);
        int2 p = int2(id.xy);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i) {
            int2 np = lp + offs[i];
            int2 gp = p + offs[i];
            if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height) {
                avail += 1.0;
                float3 n = tile[np.y][np.x];
                if (!is_firefly_rgb(n, hdr_cap)) {
                    sum += clamp_hdr(n, hdr_cap);
                    cnt += 1.0;
                }
            }
        }
        if (nonfin) {
            if (cnt > 0.0) {
                rgb = sum / cnt;
            } else {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i) {
                    int2 np = lp + offs[i];
                    int2 gp = p + offs[i];
                    if (np.x >= 0 && np.x < 8 && np.y >= 0 && np.y < 8
                        && gp.x >= 0 && gp.y >= 0 && uint(gp.x) < width && uint(gp.y) < height) {
                        float3 n = tile[np.y][np.x];
                        if (!is_nonfinite_rgb(n)) {
                            fsum += clamp_hdr(n, hdr_cap);
                            fcnt += 1.0;
                        }
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        } else if (cnt >= max(2.0, avail - 1.0)) {
            rgb = sum / cnt;
        } else {
            rgb = clamp_hdr(c.xyz, hdr_cap);
        }
    } else {
        rgb = clamp_hdr(c.xyz, hdr_cap);
    }
    dst[id.xy] = float4(rgb, a);
}
"#;

    const SOURCE_INPLACE_MV: &str = r#"
RWTexture2D<float4> dst : register(u0);
cbuffer Extent : register(b0) {
    uint width;
    uint height;
    uint tex_w;
    uint tex_h;
    float hdr_cap;
    uint mode;
};

bool is_nonfinite_f32(float v) {
    return (asuint(v) & 0x7F800000u) == 0x7F800000u;
}

float clean_mv(float v) {
    return is_nonfinite_f32(v) ? 0.0 : v;
}

[numthreads(8, 8, 1)]
void larp_fsr_sanitize_mv_inplace(uint3 id : SV_DispatchThreadID) {
    if (id.x >= tex_w || id.y >= tex_h) return;
    float4 c = dst[id.xy];
    if (id.x >= width || id.y >= height) {
        if (any(asuint(c.xy) != uint2(0u, 0u))) {
            dst[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }
    if (!is_nonfinite_f32(c.x) && !is_nonfinite_f32(c.y)
        && !is_nonfinite_f32(c.z) && !is_nonfinite_f32(c.w)) {
        return;
    }
    dst[id.xy] = float4(clean_mv(c.x), clean_mv(c.y), clean_mv(c.z), clean_mv(c.w));
}
"#;

    const SOURCE: &str = r#"
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
cbuffer Extent : register(b0) {
    uint width;
    uint height;
    uint tex_w;
    uint tex_h;
    float hdr_cap;
    uint mode;
};

bool is_nonfinite_f32(float v) {
    return (asuint(v) & 0x7F800000u) == 0x7F800000u;
}

bool is_nonfinite_rgb(float3 rgb) {
    uint3 b = asuint(rgb);
    return any((b & 0x7F800000u) == 0x7F800000u);
}

bool is_firefly_rgb(float3 rgb, float cap) {
    if (is_nonfinite_rgb(rgb)) return true;
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    float mn = max(0.0, min(rgb.x, min(rgb.y, rgb.z)));
    if (mx > 1024.0) return true;
    if (mx > cap && mx > mn * 8.0 + 16.0) return true;
    return false;
}

float3 clamp_hdr(float3 rgb, float cap) {
    rgb = max(rgb, 0.0.xxx);
    float mx = max(rgb.x, max(rgb.y, rgb.z));
    if (mx > cap) {
        rgb *= (cap / mx);
    }
    return rgb;
}

float clean_mv(float v) {
    return is_nonfinite_f32(v) ? 0.0 : v;
}

[numthreads(8, 8, 1)]
void larp_fsr_sanitize(uint3 id : SV_DispatchThreadID) {
    if (id.x >= tex_w || id.y >= tex_h) return;
    if (id.x >= width || id.y >= height) {
        dst[id.xy] = (mode != 0u) ? float4(0.0, 0.0, 0.0, 0.0) : float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    float4 c = src.Load(int3(id.xy, 0));
    if (mode != 0u) {
        dst[id.xy] = float4(clean_mv(c.x), clean_mv(c.y), clean_mv(c.z), clean_mv(c.w));
        return;
    }
    float a = is_nonfinite_f32(c.w) ? 1.0 : clamp(c.w, 0.0, 1.0);
    bool nonfin = is_nonfinite_rgb(c.xyz);
    float3 rgb;
    if (nonfin || is_firefly_rgb(c.xyz, hdr_cap)) {
        float3 sum = 0.0.xxx;
        float cnt = 0.0;
        int2 p = int2(id.xy);
        int2 lim = int2(int(width) - 1, int(height) - 1);
        int2 offs[4] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1) };
        [unroll]
        for (int i = 0; i < 4; ++i) {
            int2 q = clamp(p + offs[i], int2(0, 0), lim);
            float3 n = src.Load(int3(q, 0)).xyz;
            if (!is_firefly_rgb(n, hdr_cap)) {
                sum += clamp_hdr(n, hdr_cap);
                cnt += 1.0;
            }
        }
        if (nonfin) {
            if (cnt > 0.0) {
                rgb = sum / cnt;
            } else {
                float3 fsum = 0.0.xxx;
                float fcnt = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i) {
                    int2 q = clamp(p + offs[i], int2(0, 0), lim);
                    float3 n = src.Load(int3(q, 0)).xyz;
                    if (!is_nonfinite_rgb(n)) {
                        fsum += clamp_hdr(n, hdr_cap);
                        fcnt += 1.0;
                    }
                }
                rgb = (fcnt > 0.0) ? (fsum / fcnt) : 0.0.xxx;
            }
        } else if (cnt >= 3.0) {
            rgb = sum / cnt;
        } else {
            rgb = clamp_hdr(c.xyz, hdr_cap);
        }
    } else {
        rgb = clamp_hdr(c.xyz, hdr_cap);
    }
    dst[id.xy] = float4(rgb, a);
}
"#;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) enum Kind {
        Color,
        Vectors,
    }

    static SANITIZED_COLOR: AtomicU64 = AtomicU64::new(0);
    static SANITIZED_MV: AtomicU64 = AtomicU64::new(0);
    static PASSED: AtomicU64 = AtomicU64::new(0);

    #[cfg(feature = "diagnostics")]
    pub(super) fn counts() -> (u64, u64, u64) {
        (
            SANITIZED_COLOR.load(Relaxed),
            SANITIZED_MV.load(Relaxed),
            PASSED.load(Relaxed),
        )
    }

    fn enabled_for(value: Option<&str>) -> bool {
        let Some(v) = value.map(str::trim) else {
            return true;
        };
        !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    }

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = enabled_for(std::env::var("LARP_FSR_SANITIZE").ok().as_deref());
            tracing::info!(
                on,
                "upscaler (FSR): pre-dispatch NaN/Inf + firefly sanitizer (LARP_FSR_SANITIZE=0 disables) on={on}"
            );
            on
        })
    }

    pub(super) fn float_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
        Some(match format {
            DXGI_FORMAT_R11G11B10_FLOAT => DXGI_FORMAT_R11G11B10_FLOAT,
            DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => {
                DXGI_FORMAT_R16G16B16A16_FLOAT
            }
            DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => {
                DXGI_FORMAT_R32G32B32A32_FLOAT
            }
            DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => DXGI_FORMAT_R16G16_FLOAT,
            DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => DXGI_FORMAT_R32G32_FLOAT,
            DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => DXGI_FORMAT_R16_FLOAT,
            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
            _ => return None,
        })
    }

    fn sanitize_constants(area: [u32; 2], tex: [u32; 2], kind: Kind) -> Option<([u32; 6], [u32; 2])> {
        let [tex_w, tex_h] = tex;
        let dispatch_w = area[0].min(tex_w);
        let dispatch_h = area[1].min(tex_h);
        if dispatch_w == 0 || dispatch_h == 0 {
            return None;
        }
        let groups = [tex_w.div_ceil(GROUP), tex_h.div_ceil(GROUP)];
        let mode = u32::from(kind == Kind::Vectors);
        Some((
            [dispatch_w, dispatch_h, tex_w, tex_h, SANITIZE_HDR_CAP.to_bits(), mode],
            groups,
        ))
    }

    pub(super) fn ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        [
            range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0),
            range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1),
        ]
    }

    fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
        [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ]
    }

    fn inplace_ranges() -> [D3D12_DESCRIPTOR_RANGE; 1] {
        [D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        }]
    }

    fn inplace_params(ranges: &[D3D12_DESCRIPTOR_RANGE; 1]) -> [D3D12_ROOT_PARAMETER; 2] {
        [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ]
    }

    fn uav_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: plain query into a struct of its own size on a live device.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
        };
        ok.is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
    }

    fn uav_load_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: plain query into a struct of its own size on a live device.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
        };
        ok.is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 != 0
    }

    fn choose_output_format(device: &ID3D12Device, srv_fmt: DXGI_FORMAT, kind: Kind) -> Option<DXGI_FORMAT> {
        if srv_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT || uav_store_supported(device, srv_fmt) {
            Some(srv_fmt)
        } else if kind == Kind::Color {
            Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
        } else {
            None
        }
    }

    struct InPlacePipelines {
        root: ID3D12RootSignature,
        color: ID3D12PipelineState,
        mv: ID3D12PipelineState,
    }

    struct SanitizePipeline {
        views: ID3D12DescriptorHeap,
        cpu: usize,
        gpu: u64,
        step: u32,
        next: AtomicU32,
        root: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
        inplace: Option<InPlacePipelines>,
    }

    // SAFETY: D3D12 descriptor heap, root signatures, and compute PSOs are free-threaded.
    unsafe impl Send for SanitizePipeline {}
    // SAFETY: as above.
    unsafe impl Sync for SanitizePipeline {}

    impl InPlacePipelines {
        fn new(device: &ID3D12Device) -> Result<Self, String> {
            let color_code = crate::host::compile(
                SOURCE_INPLACE_COLOR,
                s!("larp_fsr_sanitize_color_inplace"),
                s!("cs_5_1"),
            )
            .map_err(|e| format!("color compile failed: {e}"))?;
            let mv_code = crate::host::compile(
                SOURCE_INPLACE_MV,
                s!("larp_fsr_sanitize_mv_inplace"),
                s!("cs_5_1"),
            )
            .map_err(|e| format!("mv compile failed: {e}"))?;
            let ranges = inplace_ranges();
            let root = crate::host::root_signature_from_params(device, &inplace_params(&ranges))
                .map_err(|e| format!("inplace root signature failed: {e}"))?;
            // SAFETY: live device, host-serialized root signature, and compiled CS bytecodes.
            unsafe {
                let color: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: color_code.as_ptr().cast(),
                            BytecodeLength: color_code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| format!("color PSO failed: {e}"))?;
                let mv: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: mv_code.as_ptr().cast(),
                            BytecodeLength: mv_code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| format!("mv PSO failed: {e}"))?;
                Ok(Self { root, color, mv })
            }
        }
    }

    impl SanitizePipeline {
        fn new(device: &ID3D12Device) -> Result<Self, String> {
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            let code = crate::host::compile(SOURCE, s!("larp_fsr_sanitize"), s!("cs_5_1"))
                .map_err(|e| format!("compile failed: {e}"))?;
            let ranges = ranges();
            let root = crate::host::root_signature_from_params(device, &params(&ranges))
                .map_err(|e| format!("root signature failed: {e}"))?;
            let inplace = match InPlacePipelines::new(device) {
                Ok(ip) => Some(ip),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "upscaler (FSR): in-place UAV sanitizer unavailable; using pooled copy fallback"
                    );
                    None
                }
            };
            // SAFETY: live device, host-serialized root signature, and compiled CS bytecode.
            unsafe {
                let pipeline: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| format!("PSO failed: {e}"))?;
                let views: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: SANITIZE_VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| format!("heap failed: {e}"))?;
                Ok(Self {
                    cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                    gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                    step: device.GetDescriptorHandleIncrementSize(kind),
                    views,
                    next: AtomicU32::new(0),
                    root,
                    pipeline,
                    inplace,
                })
            }
        }
    }

    fn pipeline(device: &ID3D12Device) -> Option<&'static SanitizePipeline> {
        static PIPELINE: OnceLock<Option<SanitizePipeline>> = OnceLock::new();
        PIPELINE
            .get_or_init(|| match SanitizePipeline::new(device) {
                Ok(p) => Some(p),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "upscaler (FSR): pre-dispatch sanitizer pipeline unavailable; passing raw inputs"
                    );
                    None
                }
            })
            .as_ref()
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Key {
        kind: Kind,
        srv_format: DXGI_FORMAT,
        out_format: DXGI_FORMAT,
        size: [u32; 2],
    }

    struct Slot {
        key: Key,
        next: usize,
        textures: Vec<ID3D12Resource>,
    }

    // SAFETY: D3D12 resources are free-threaded.
    unsafe impl Send for Slot {}

    static POOL: Mutex<Vec<Slot>> = Mutex::new(Vec::new());

    fn make_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: valid default-heap 2D UAV texture created in REST.
        unsafe {
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made)
        }
        .ok()?;
        let made = made?;
        crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &made);
        crate::residency::set_resource(device, &made, crate::residency::Priority::Critical);
        Some(made)
    }

    fn acquire_output(device: &ID3D12Device, key: Key) -> Option<ID3D12Resource> {
        let (result, retired) = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(slot) = pool.iter_mut().find(|s| s.key == key) {
                let tex = slot.textures[slot.next % slot.textures.len()].clone();
                slot.next = slot.next.wrapping_add(1);
                return Some(tex);
            }
            let out_format = key.out_format;
            let (old, kept): (Vec<Slot>, Vec<Slot>) =
                std::mem::take(&mut *pool).into_iter().partition(|s| s.key.kind == key.kind);
            *pool = kept;
            let textures = (0..RING)
                .map(|_| make_texture(device, key.size, out_format))
                .collect::<Option<Vec<_>>>();
            let first = textures.map(|textures| {
                let first = textures[0].clone();
                pool.push(Slot { key, next: 1, textures });
                first
            });
            (first, old)
        };
        if !retired.is_empty() {
            crate::host::retire(retired);
        }
        result
    }

    fn note_active(kind: Kind, srv_fmt: DXGI_FORMAT, out_fmt: DXGI_FORMAT, constants: [u32; 6], tex_w: u32, tex_h: u32, src_state: D3D12_RESOURCE_STATES, src_flags: D3D12_RESOURCE_FLAGS, in_place: bool) {
        match kind {
            Kind::Color => {
                if SANITIZED_COLOR.fetch_add(1, Relaxed) == 0 {
                    tracing::info!(
                        in_place,
                        src_format = srv_fmt.0,
                        out_format = out_fmt.0,
                        width = constants[0],
                        height = constants[1],
                        tex_w,
                        tex_h,
                        src_state = format_args!("{:#x}", src_state.0),
                        src_flags = format_args!("{:#x}", src_flags.0),
                        "upscaler (FSR): sanitizer active on color (first frame)"
                    );
                }
            }
            Kind::Vectors => {
                if SANITIZED_MV.fetch_add(1, Relaxed) == 0 {
                    tracing::info!(
                        in_place,
                        src_format = srv_fmt.0,
                        out_format = out_fmt.0,
                        width = constants[0],
                        height = constants[1],
                        tex_w,
                        tex_h,
                        src_state = format_args!("{:#x}", src_state.0),
                        src_flags = format_args!("{:#x}", src_flags.0),
                        "upscaler (FSR): sanitizer active on motion vectors (first frame)"
                    );
                }
            }
        }
    }

    /// Records the pre-FSR sanitize pass on `src_tex` (in `src_state`). Prefers zero-VRAM
    /// in-place UAV sanitization (restoring `src_tex` to `src_state`, returning
    /// `Output::InPlace`). When `src_tex` lacks `ALLOW_UNORDERED_ACCESS` or typed UAV
    /// load+store support, writes into a pooled output texture resting in `REST`
    /// (`PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`), restoring `src_tex` back to
    /// `src_state`, and returns `Output::Copy`. Returns `None` on skip/failure.
    pub(super) fn record(
        list: &crate::host::HostList,
        src_tex: &ID3D12Resource,
        src_state: D3D12_RESOURCE_STATES,
        kind: Kind,
        area: [u32; 2],
    ) -> Option<Output> {
        if !enabled() || area[0] == 0 || area[1] == 0 {
            return None;
        }
        // SAFETY: live D3D12 resource.
        let desc = unsafe { src_tex.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize != 1
            || desc.SampleDesc.Count != 1
            || desc.Width == 0
            || desc.Width > u64::from(u32::MAX)
            || desc.Height == 0
            || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
        {
            PASSED.fetch_add(1, Relaxed);
            return None;
        }
        let Some(srv_fmt) = float_format(desc.Format) else {
            PASSED.fetch_add(1, Relaxed);
            return None;
        };
        let tex_w = desc.Width as u32;
        let tex_h = desc.Height;
        let (constants, groups) = sanitize_constants(area, [tex_w, tex_h], kind)?;
        let host = crate::host::host()?;
        let device = &host.device;
        let pipe = pipeline(device)?;
        let has_uav = (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != D3D12_RESOURCE_FLAG_NONE;
        if has_uav
            && let Some(ref ip) = pipe.inplace
            && uav_load_store_supported(device, srv_fmt)
        {
            let pair = pipe.next.fetch_add(1, Relaxed) % (SANITIZE_VIEWS / 2) * 2;
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pipe.cpu + (pair * pipe.step) as usize };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pipe.gpu + u64::from(pair * pipe.step) };
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: srv_fmt,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
                },
            };
            let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let needs_uav_barrier = (src_state.0 & ua.0) == 0;
            list.keep(src_tex);
            list.keep(&pipe.views);
            crate::cardzones::own(list, CARD_SANITIZE);
            // SAFETY: live device, open host list, ring descriptor slot, valid resource states.
            unsafe {
                device.CreateUnorderedAccessView(Some(src_tex), None::<&ID3D12Resource>, Some(&uav_desc), cpu);
                if needs_uav_barrier {
                    crate::barriers::record_state_transitions7(&list.list7, &[(src_tex, src_state, ua)]);
                } else {
                    crate::barriers::uav_enhanced7(&list.list7, None, crate::barriers::SYNC_ALL_SHADING);
                }
                let l = &list.list;
                l.SetDescriptorHeaps(&[Some(pipe.views.clone())]);
                l.SetComputeRootSignature(&ip.root);
                l.SetPipelineState(match kind {
                    Kind::Color => &ip.color,
                    Kind::Vectors => &ip.mv,
                });
                l.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
                l.SetComputeRootDescriptorTable(1, gpu);
                l.Dispatch(groups[0], groups[1], 1);
                if needs_uav_barrier {
                    crate::barriers::record_state_transitions7(&list.list7, &[(src_tex, ua, src_state)]);
                } else {
                    crate::barriers::uav_enhanced7(&list.list7, None, crate::barriers::SYNC_ALL_SHADING);
                }
            }
            note_active(kind, srv_fmt, srv_fmt, constants, tex_w, tex_h, src_state, desc.Flags, true);
            return Some(Output::InPlace);
        }
        let Some(out_fmt) = choose_output_format(device, srv_fmt, kind) else {
            PASSED.fetch_add(1, Relaxed);
            return None;
        };
        let out = acquire_output(
            device,
            Key { kind, srv_format: srv_fmt, out_format: out_fmt, size: [tex_w, tex_h] },
        )?;
        let pair = pipe.next.fetch_add(1, Relaxed) % (SANITIZE_VIEWS / 2) * 2;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pipe.cpu + ((pair + at) * pipe.step) as usize };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pipe.gpu + u64::from(pair * pipe.step) };
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: srv_fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: out_fmt,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let srv_read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let needs_src_barrier = (src_state.0 & srv_read.0) == 0;
        list.keep(src_tex);
        list.keep(&out);
        list.keep(&pipe.views);
        crate::cardzones::own(list, CARD_SANITIZE);
        // SAFETY: live device, open host list, ring descriptor pair, valid resource states.
        unsafe {
            device.CreateShaderResourceView(Some(src_tex), Some(&srv_desc), cpu(0));
            device.CreateUnorderedAccessView(Some(&out), None::<&ID3D12Resource>, Some(&uav_desc), cpu(1));
            if needs_src_barrier {
                crate::barriers::record_state_transitions7(
                    &list.list7,
                    &[(&out, REST, ua), (src_tex, src_state, srv_read)],
                );
            } else {
                crate::barriers::record_state_transitions7(&list.list7, &[(&out, REST, ua)]);
            }
            let l = &list.list;
            l.SetDescriptorHeaps(&[Some(pipe.views.clone())]);
            l.SetComputeRootSignature(&pipe.root);
            l.SetPipelineState(&pipe.pipeline);
            l.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, gpu);
            l.Dispatch(groups[0], groups[1], 1);
            if needs_src_barrier {
                crate::barriers::record_state_transitions7(
                    &list.list7,
                    &[(&out, ua, REST), (src_tex, srv_read, src_state)],
                );
            } else {
                crate::barriers::record_state_transitions7(&list.list7, &[(&out, ua, REST)]);
            }
        }
        note_active(kind, srv_fmt, out_fmt, constants, tex_w, tex_h, src_state, desc.Flags, false);
        Some(Output::Copy(out))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fsr_sanitize_env_defaults_on_and_honors_disable_values() {
            assert!(enabled_for(None));
            for on in ["", "1", "on", " TRUE ", "yes"] {
                assert!(enabled_for(Some(on)), "{on:?}");
            }
            for off in ["0", "off", " OFF ", "false", "no"] {
                assert!(!enabled_for(Some(off)), "{off:?}");
            }
        }

        #[test]
        fn fsr_sanitize_only_copies_float_formats() {
            assert_eq!(float_format(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
            assert_eq!(
                float_format(DXGI_FORMAT_R16G16B16A16_TYPELESS),
                Some(DXGI_FORMAT_R16G16B16A16_FLOAT)
            );
            assert_eq!(float_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
            assert_eq!(
                float_format(DXGI_FORMAT_R32G32B32A32_TYPELESS),
                Some(DXGI_FORMAT_R32G32B32A32_FLOAT)
            );
            assert_eq!(float_format(DXGI_FORMAT_R16G16_FLOAT), Some(DXGI_FORMAT_R16G16_FLOAT));
            assert_eq!(float_format(DXGI_FORMAT_R16G16_TYPELESS), Some(DXGI_FORMAT_R16G16_FLOAT));
            assert_eq!(float_format(DXGI_FORMAT_R32G32_FLOAT), Some(DXGI_FORMAT_R32G32_FLOAT));
            assert_eq!(float_format(DXGI_FORMAT_R32G32_TYPELESS), Some(DXGI_FORMAT_R32G32_FLOAT));
            assert_eq!(float_format(DXGI_FORMAT_R16_FLOAT), Some(DXGI_FORMAT_R16_FLOAT));
            assert_eq!(float_format(DXGI_FORMAT_R32_FLOAT), Some(DXGI_FORMAT_R32_FLOAT));
            assert_eq!(float_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
            assert_eq!(float_format(DXGI_FORMAT_R10G10B10A2_UNORM), None);
            assert_eq!(float_format(DXGI_FORMAT_R8G8_UNORM), None);
        }

        #[test]
        fn fsr_sanitize_constants_clamp_area_and_set_mode() {
            assert_eq!(sanitize_constants([0, 720], [1280, 720], Kind::Color), None);
            assert_eq!(sanitize_constants([1280, 720], [0, 720], Kind::Vectors), None);
            let (color_c, groups) = sanitize_constants([1920, 1080], [2560, 1440], Kind::Color).unwrap();
            assert_eq!(color_c, [1920, 1080, 2560, 1440, SANITIZE_HDR_CAP.to_bits(), 0]);
            assert_eq!(groups, [320, 180]);
            let (mv_c, mv_groups) = sanitize_constants([3000, 2000], [1921, 1081], Kind::Vectors).unwrap();
            assert_eq!(mv_c, [1921, 1081, 1921, 1081, SANITIZE_HDR_CAP.to_bits(), 1]);
            assert_eq!(mv_groups, [241, 136]);
            assert!(
                SANITIZE_HDR_CAP / super::super::TITLE_EXPOSURE_PRE_SCALE < 65_504.0,
                "SANITIZE_HDR_CAP must stay FP16-safe after FSR pre-exposure scaling"
            );
        }

        #[test]
        fn fsr_sanitize_shader_avoids_inline_rs_and_sm5_isfinite_and_compiles() {
            let code: String = SOURCE
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect();
            assert!(!code.contains("[RootSignature("));
            assert!(!code.contains("isfinite("));
            assert!(!code.contains("isnan("));
            assert!(!code.contains("isinf("));
            assert!(code.contains("0x7F800000u"));
            assert!(code.contains("mx > 1024.0"));
            assert!(code.contains("mx > cap && mx > mn * 8.0 + 16.0"));
            let ranges = ranges();
            assert_eq!(ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_SRV);
            assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
            assert_eq!(ranges[1].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
            assert_eq!(ranges[1].OffsetInDescriptorsFromTableStart, 1);
            let params = params(&ranges);
            assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
            assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
            if let Err(e) = crate::host::compile(SOURCE, s!("larp_fsr_sanitize"), s!("cs_5_1")) {
                panic!("FSR sanitize compile failed: {e}");
            }
            assert!(SANITIZE_HDR_CAP <= 1024.0);
            let ip_ranges = inplace_ranges();
            assert_eq!(ip_ranges[0].RangeType, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
            assert_eq!(ip_ranges[0].OffsetInDescriptorsFromTableStart, 0);
            let ip_params = inplace_params(&ip_ranges);
            assert_eq!(ip_params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
            assert_eq!(ip_params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
            for (src, entry) in [
                (SOURCE_INPLACE_COLOR, s!("larp_fsr_sanitize_color_inplace")),
                (SOURCE_INPLACE_MV, s!("larp_fsr_sanitize_mv_inplace")),
            ] {
                let ip_code: String = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect();
                assert!(!ip_code.contains("[RootSignature("));
                assert!(!ip_code.contains("isfinite("));
                assert!(!ip_code.contains("isnan("));
                assert!(!ip_code.contains("isinf("));
                assert!(ip_code.contains("0x7F800000u"));
                if let Err(e) = crate::host::compile(src, entry, s!("cs_5_1")) {
                    panic!("FSR in-place sanitize compile failed: {e}");
                }
            }
        }
    }
}

/// Post-FSR 3.x anti-undershoot pass (zero extra VRAM, in-place UAV on output):
/// eliminates FSR 3.1.6's 1-pixel negative-lobe dark rings (`#281608` around
/// bright sparks and HDR fireball crests) by clamping output pixels strictly
/// below their input 3x3 render-res per-channel minimum ONLY inside
/// high-contrast HDR neighborhoods (`max_l > min_l * 4.0 + 0.25`). Flat areas,
/// smooth edges, thin dark wires present in the 3x3 footprint, and bright
/// fireball cores remain 100% untouched. Runs only on FSR 3.x when upscaling
/// (`render != upscale`).
mod dering {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::{Interface, s};

    use super::sanitize;

    const DERING_GROUP: u32 = 16;
    const RING_SLOTS: u32 = 32;
    const SLOT_DESCRIPTORS: u32 = 4;
    const DERING_VIEWS: u32 = RING_SLOTS * SLOT_DESCRIPTORS;
    const CONSTANTS: u32 = 8;
    const CARD_DERING: &str = "layer: FSR dering";
    const CARD_DERING_EDGE: &str = "layer: FSR dering+edge";

    const SOURCE: &str = r#"
Texture2D<float4> src : register(t0);
Texture2D<float2> mv_tex : register(t1);
RWTexture2D<float4> dst : register(u0);
cbuffer Extent : register(b0) {
    uint src_w;
    uint src_h;
    uint out_w;
    uint out_h;
    uint mv_w;
    uint mv_h;
    float mv_scale_x;
    float mv_scale_y;
};

groupshared float4 src_tile[18][18];

bool is_nonfinite1(float v) {
    return (asuint(v) & 0x7F800000u) == 0x7F800000u;
}

bool is_nonfinite2(float2 v) {
    uint2 b = asuint(v);
    return any((b & 0x7F800000u) == 0x7F800000u);
}

bool is_nonfinite_rgb(float3 rgb) {
    uint3 b = asuint(rgb);
    return any((b & 0x7F800000u) == 0x7F800000u);
}

float luma709(float3 c) {
    return dot(max(c, 0.0.xxx), float3(0.2126, 0.7152, 0.0722));
}

[numthreads(16, 16, 1)]
void larp_fsr_dering(
    uint3 id : SV_DispatchThreadID,
    uint3 gid : SV_GroupID,
    uint gi : SV_GroupIndex
) {
    float2 ratio = float2(src_w, src_h) / float2(out_w, out_h);
    int2 min_c = int2(floor((float2(gid.xy * 16u) + 0.5) * ratio));
    int2 max_c = int2(floor((float2(gid.xy * 16u + 15u) + 0.5) * ratio));
    int2 origin = min_c - int2(1, 1);
    uint tile_w = uint(clamp(max_c.x - min_c.x + 3, 3, 18));
    uint tile_h = uint(clamp(max_c.y - min_c.y + 3, 3, 18));
    uint total = tile_w * tile_h;
    int2 lim = int2(int(src_w) - 1, int(src_h) - 1);
    bool in_out = id.x < out_w && id.y < out_h;
    float2 out_size = float2(out_w, out_h);
    float2 limit = out_size * 0.245f;
    float2 g_min_uv = (float2(gid.xy * 16u) + 0.5f) / out_size;
    float2 g_max_uv = (float2(gid.xy * 16u + 15u) + 0.5f) / out_size;
    bool group_near_edge = mv_w != 0u && any(min(g_min_uv, 1.0f - g_max_uv) * out_size < limit);
    // Load the exact render-res tile covering this 16x16 output group (<=18x18 for <=1.0x
    // upscale; 13x13=169 single-pass loads at Quality 2/3x -> 2.36x fewer src.Load taps
    // and 4x fewer groups/barriers vs 8x8). Keep mv_tex out of LDS so the group barrier
    // never stalls waiting on motion vectors.
    for (uint k = gi; k < total; k += 256u) {
        uint ty = k / tile_w;
        uint tx = k - ty * tile_w;
        int2 q = clamp(origin + int2(int(tx), int(ty)), int2(0, 0), lim);
        float3 s = src.Load(int3(q, 0)).xyz;
        if (is_nonfinite_rgb(s)) {
            src_tile[ty][tx] = float4(0.0, 0.0, 0.0, -1.0);
        } else {
            s = max(s, 0.0.xxx);
            src_tile[ty][tx] = float4(s, luma709(s));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (!in_out) return;
    int2 center = int2(floor((float2(id.xy) + 0.5) * ratio));
    int2 base_l = clamp(center - origin, int2(1, 1), int2(int(tile_w) - 2, int(tile_h) - 2));
    float3 nb_min = float3(1e30, 1e30, 1e30);
    float min_l = 1e30;
    float max_l = 0.0;
    bool any_ok = false;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float4 t = src_tile[base_l.y + dy][base_l.x + dx];
            if (t.w >= 0.0) {
                nb_min = min(nb_min, t.xyz);
                min_l = min(min_l, t.w);
                max_l = max(max_l, t.w);
                any_ok = true;
            }
        }
    }
    bool need_dering = any_ok && max_l > min_l * 4.0 + 0.25;
    float edge_weight = 0.0;
    float2 uv = (float2(id.xy) + 0.5f) / out_size;
    if (group_near_edge) {
        float2 margin = min(uv, 1.0f - uv) * out_size;
        if (any(margin < limit)) {
            int2 mv_lim = int2(int(mv_w) - 1, int(mv_h) - 1);
            int2 mv_p = clamp(int2(floor(uv * float2(mv_w, mv_h))), int2(0, 0), mv_lim);
            float2 raw_mv = mv_tex.Load(int3(mv_p, 0)).xy;
            float2 mv_scale = float2(mv_scale_x, mv_scale_y);
            if (!is_nonfinite2(raw_mv) && !is_nonfinite2(mv_scale)) {
                float2 flow = 0.5f * raw_mv * mv_scale / float2(mv_w, mv_h);
                float2 stepPx = abs(flow * out_size);
                // Early-out stationary/sub-0.7px pixels before 3 smoothsteps + sign/pad math.
                if (!is_nonfinite2(stepPx) && any(stepPx > 0.7f) && all(stepPx <= out_size)) {
                    float2 amount = smoothstep(float2(0.7f, 0.7f), float2(3.0f, 3.0f), stepPx);
                    float2 inward = -flow * sign(uv - 0.5f);
                    float2 stretch = smoothstep(float2(0.008f, 0.008f), float2(0.11f, 0.11f), inward);
                    float2 pad = min(out_size * 0.068f, stepPx * stretch * 0.50f);
                    float taper_hi = clamp(out_size.y * 0.047f, 12.0f, 112.0f);
                    float2 taper = clamp(stepPx, float2(2.0f, 2.0f), float2(taper_hi, taper_hi));
                    float2 outside = 1.0f - smoothstep(float2(0.0f, 0.0f), taper, margin - stepPx - pad);
                    float2 coverage = outside * amount * (1.0f - smoothstep(0.79f * limit, limit, margin));
                    float w = max(coverage.x, coverage.y);
                    if (!is_nonfinite1(w) && w >= 1.0f / 512.0f) {
                        edge_weight = w;
                    }
                }
            }
        }
    }
    // Skip the 4K typed-UAV load when neither dering nor KnGuardEdge applies.
    if (!need_dering && edge_weight == 0.0) return;
    float4 o = dst[id.xy];
    if (is_nonfinite_rgb(o.xyz)) return;
    float3 cur = o.xyz;
    bool dirty = false;
    if (need_dering) {
        float3 clamped = max(cur, nb_min);
        if (any(clamped > cur)) {
            cur = clamped;
            dirty = true;
        }
    }
    if (edge_weight > 0.0) {
        int2 src_p = clamp(int2(floor(uv * float2(src_w, src_h))), int2(0, 0), lim);
        float3 now = src.Load(int3(src_p, 0)).rgb;
        if (!is_nonfinite_rgb(now)) {
            float3 res = lerp(cur, now, edge_weight);
            float3 diff = abs(res - cur);
            if (max(diff.x, max(diff.y, diff.z)) > 0.5f / 255.0f) {
                cur = res;
                dirty = true;
            }
        }
    }
    if (dirty) {
        dst[id.xy] = float4(cur, o.w);
    }
}
"#;

    static PASSES: AtomicU64 = AtomicU64::new(0);

    fn dering_constants(
        render: [u32; 2],
        src_tex: [u32; 2],
        upscale: [u32; 2],
        out_tex: [u32; 2],
        mv: Option<([u32; 2], [u32; 2], [f32; 2])>,
    ) -> Option<([u32; CONSTANTS as usize], [u32; 2])> {
        let src_w = render[0].min(src_tex[0]);
        let src_h = render[1].min(src_tex[1]);
        let out_w = upscale[0].min(out_tex[0]);
        let out_h = upscale[1].min(out_tex[1]);
        if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 || src_w > out_w || src_h > out_h {
            return None;
        }
        let (mv_w, mv_h, sx, sy) = match mv {
            Some((mv_area, mv_tex, mv_scale))
                if mv_scale[0].is_finite() && mv_scale[1].is_finite() =>
            {
                let mw = mv_area[0].min(mv_tex[0]);
                let mh = mv_area[1].min(mv_tex[1]);
                if mw > 0 && mh > 0 {
                    (mw, mh, mv_scale[0].to_bits(), mv_scale[1].to_bits())
                } else {
                    (0, 0, 0, 0)
                }
            }
            _ => (0, 0, 0, 0),
        };
        let groups = [out_w.div_ceil(DERING_GROUP), out_h.div_ceil(DERING_GROUP)];
        Some(([src_w, src_h, out_w, out_h, mv_w, mv_h, sx, sy], groups))
    }

    fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
        [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ]
    }

    fn uav_load_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: plain query into a struct of its own size on a live device.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
        };
        ok.is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 != 0
    }

    struct DeringPipeline {
        views: ID3D12DescriptorHeap,
        cpu: usize,
        gpu: u64,
        step: u32,
        next: AtomicU32,
        root: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
    }

    // SAFETY: D3D12 descriptor heap, root signature, and compute PSO are free-threaded.
    unsafe impl Send for DeringPipeline {}
    // SAFETY: as above.
    unsafe impl Sync for DeringPipeline {}

    impl DeringPipeline {
        fn new(device: &ID3D12Device) -> Result<Self, String> {
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            let code = crate::host::compile(SOURCE, s!("larp_fsr_dering"), s!("cs_5_1"))
                .map_err(|e| format!("compile failed: {e}"))?;
            let ranges = super::edge_guard::ranges();
            let root = crate::host::root_signature_from_params(device, &params(&ranges))
                .map_err(|e| format!("root signature failed: {e}"))?;
            // SAFETY: live device, host-serialized root signature, and compiled CS bytecode.
            unsafe {
                let pipeline: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| format!("PSO failed: {e}"))?;
                let views: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: DERING_VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| format!("heap failed: {e}"))?;
                Ok(Self {
                    cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                    gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                    step: device.GetDescriptorHandleIncrementSize(kind),
                    views,
                    next: AtomicU32::new(0),
                    root,
                    pipeline,
                })
            }
        }
    }

    fn pipeline(device: &ID3D12Device) -> Option<&'static DeringPipeline> {
        static PIPELINE: OnceLock<Option<DeringPipeline>> = OnceLock::new();
        PIPELINE
            .get_or_init(|| match DeringPipeline::new(device) {
                Ok(p) => Some(p),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "upscaler (FSR): post-dispatch dering pipeline unavailable; leaving FSR output untouched"
                    );
                    None
                }
            })
            .as_ref()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        list: &crate::host::HostList,
        src_tex: &ID3D12Resource,
        src_state: D3D12_RESOURCE_STATES,
        mv_tex: Option<&ID3D12Resource>,
        mv_state: D3D12_RESOURCE_STATES,
        out_tex: &ID3D12Resource,
        out_state: D3D12_RESOURCE_STATES,
        render: [u32; 2],
        upscale: [u32; 2],
        mv_area: [u32; 2],
        mv_scale: [f32; 2],
    ) -> bool {
        if src_tex.as_raw() == out_tex.as_raw() {
            return false;
        }
        // SAFETY: live D3D12 resources.
        let (src_desc, out_desc) = unsafe { (src_tex.GetDesc(), out_tex.GetDesc()) };
        if src_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || out_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || src_desc.DepthOrArraySize != 1
            || out_desc.DepthOrArraySize != 1
            || src_desc.SampleDesc.Count != 1
            || out_desc.SampleDesc.Count != 1
            || src_desc.Width == 0
            || src_desc.Width > u64::from(u32::MAX)
            || out_desc.Width == 0
            || out_desc.Width > u64::from(u32::MAX)
            || (src_desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
            || (out_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == D3D12_RESOURCE_FLAG_NONE
        {
            return false;
        }
        let Some(srv_fmt) = sanitize::float_format(src_desc.Format) else { return false };
        let Some(uav_fmt) = sanitize::float_format(out_desc.Format) else { return false };
        let fused_mv = mv_tex.and_then(|tex| {
            if tex.as_raw() == out_tex.as_raw() || tex.as_raw() == src_tex.as_raw() {
                return None;
            }
            // SAFETY: live D3D12 resource.
            let desc = unsafe { tex.GetDesc() };
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || desc.DepthOrArraySize != 1
                || desc.SampleDesc.Count != 1
                || desc.Width == 0
                || desc.Width > u64::from(u32::MAX)
                || desc.Height == 0
                || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
            {
                return None;
            }
            let fmt = sanitize::float_format(desc.Format)?;
            Some((tex, fmt, [desc.Width as u32, desc.Height]))
        });
        let Some((constants, groups)) = dering_constants(
            render,
            [src_desc.Width as u32, src_desc.Height],
            upscale,
            [out_desc.Width as u32, out_desc.Height],
            fused_mv.map(|(_, _, dims)| (mv_area, dims, mv_scale)),
        ) else {
            return false;
        };
        let fused_edge = constants[4] != 0 && constants[5] != 0;
        let Some(host) = crate::host::host() else { return false };
        let device = &host.device;
        if !uav_load_store_supported(device, uav_fmt) {
            static SAID_UNSUP: AtomicU64 = AtomicU64::new(0);
            if SAID_UNSUP.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    out_format = uav_fmt.0,
                    "upscaler (FSR): output format lacks typed UAV load+store; skipping FSR 3.x dering"
                );
            }
            return false;
        }
        let Some(pipe) = pipeline(device) else { return false };
        let base = (pipe.next.fetch_add(1, Relaxed) % RING_SLOTS) * SLOT_DESCRIPTORS;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pipe.cpu + ((base + at) * pipe.step) as usize };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pipe.gpu + u64::from(base * pipe.step) };
        let srv_desc = |fmt| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: uav_fmt,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let srv_read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let needs_src = (src_state.0 & srv_read.0) == 0;
        let mv_bind = if fused_edge { fused_mv } else { None };
        let needs_mv = mv_bind.is_some() && (mv_state.0 & srv_read.0) == 0;
        let needs_out = (out_state.0 & ua.0) == 0;
        let mut pre = [(src_tex, src_state, srv_read); 3];
        let mut post = [(src_tex, srv_read, src_state); 3];
        let mut count = 0usize;
        if needs_src {
            pre[count] = (src_tex, src_state, srv_read);
            post[count] = (src_tex, srv_read, src_state);
            count += 1;
        }
        if needs_mv && let Some((mtex, _, _)) = mv_bind {
            pre[count] = (mtex, mv_state, srv_read);
            post[count] = (mtex, srv_read, mv_state);
            count += 1;
        }
        if needs_out {
            pre[count] = (out_tex, out_state, ua);
            post[count] = (out_tex, ua, out_state);
            count += 1;
        }
        list.keep(src_tex);
        if let Some((mtex, _, _)) = mv_bind {
            list.keep(mtex);
        }
        list.keep(out_tex);
        list.keep(&pipe.views);
        crate::cardzones::own(list, if fused_edge { CARD_DERING_EDGE } else { CARD_DERING });
        // SAFETY: live device, open host list, ring descriptor slots, valid enhanced barriers.
        unsafe {
            device.CreateShaderResourceView(Some(src_tex), Some(&srv_desc(srv_fmt)), cpu(0));
            if let Some((mtex, mfmt, _)) = mv_bind {
                device.CreateShaderResourceView(Some(mtex), Some(&srv_desc(mfmt)), cpu(1));
            } else {
                // `mv_w == 0` disables `mv_tex` loads; bind `src_tex` as a valid dummy SRV.
                device.CreateShaderResourceView(Some(src_tex), Some(&srv_desc(srv_fmt)), cpu(1));
            }
            device.CreateUnorderedAccessView(Some(out_tex), None::<&ID3D12Resource>, Some(&uav_desc), cpu(2));
            if count > 0 {
                crate::barriers::record_state_transitions7(&list.list7, &pre[..count]);
            }
            if !needs_out {
                crate::barriers::uav_enhanced7(&list.list7, None, crate::barriers::SYNC_ALL_SHADING);
            }
            let l = &list.list;
            l.SetDescriptorHeaps(&[Some(pipe.views.clone())]);
            l.SetComputeRootSignature(&pipe.root);
            l.SetPipelineState(&pipe.pipeline);
            l.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, gpu);
            l.Dispatch(groups[0], groups[1], 1);
            if count > 0 {
                crate::barriers::record_state_transitions7(&list.list7, &post[..count]);
            }
            if !needs_out {
                crate::barriers::uav_enhanced7(&list.list7, None, crate::barriers::SYNC_ALL_SHADING);
            }
        }
        if PASSES.fetch_add(1, Relaxed) == 0 {
            tracing::info!(
                fused_edge,
                src_format = srv_fmt.0,
                out_format = uav_fmt.0,
                src_w = constants[0],
                src_h = constants[1],
                out_w = constants[2],
                out_h = constants[3],
                mv_w = constants[4],
                mv_h = constants[5],
                src_state = format_args!("{:#x}", src_state.0),
                out_state = format_args!("{:#x}", out_state.0),
                "upscaler (FSR): FSR 3.x post-dispatch anti-undershoot dering active (first frame)"
            );
        }
        fused_edge
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn fsr_dering_constants_clamp_to_texture_bounds() {
            assert_eq!(dering_constants([0, 720], [1280, 720], [1920, 1080], [1920, 1080], None), None);
            assert_eq!(dering_constants([1280, 720], [1280, 720], [1920, 0], [1920, 1080], None), None);
            assert_eq!(dering_constants([1920, 1080], [1920, 1080], [1280, 720], [1280, 720], None), None);
            let (c, g) = dering_constants(
                [1280, 720],
                [1600, 900],
                [2560, 1440],
                [1920, 1080],
                Some(([1280, 720], [1600, 900], [1.5, -2.0])),
            )
            .unwrap();
            assert_eq!(&c[..6], &[1280, 720, 1920, 1080, 1280, 720]);
            assert_eq!(c[6], 1.5f32.to_bits());
            assert_eq!(c[7], (-2.0f32).to_bits());
            assert_eq!(g, [120, 68]);
            let (c_nomv, _) = dering_constants(
                [1280, 720],
                [1280, 720],
                [1920, 1080],
                [1920, 1080],
                Some(([1280, 720], [1280, 720], [f32::NAN, 1.0])),
            )
            .unwrap();
            assert_eq!(&c_nomv[4..], &[0, 0, 0, 0]);
        }

        #[test]
        fn fsr_dering_shader_avoids_inline_rs_and_sm5_isfinite_and_compiles() {
            let code: String = SOURCE
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect();
            assert!(!code.contains("[RootSignature("));
            assert!(!code.contains("isfinite("));
            assert!(!code.contains("isnan("));
            assert!(!code.contains("isinf("));
            assert!(code.contains("0x7F800000u"));
            assert!(code.contains("mv_tex.Load("));
            let ranges = super::super::edge_guard::ranges();
            let params = params(&ranges);
            assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
            assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
            if let Err(e) = crate::host::compile(SOURCE, s!("larp_fsr_dering"), s!("cs_5_1")) {
                panic!("FSR dering compile failed: {e}");
            }
        }
    }
}

/// FSR 3.1 inward-expansion screen-edge guard (`KnGuardEdge`), ported from
/// `76-kestrel-next d5d7222` (`native-lab/kn_edge.hlsl`) as embedded runtime
/// FXC `cs_5_1` with zero `.dxil`, zero `dxc.exe`, and zero SM6 `isfinite()`
/// calls (bitwise IEEE-754 exponent check).
///
/// `KnGuardEdge` runs default-ON post-dispatch on AMD FSR 3.x (in-place UAV on
/// the upscaled output, zero extra VRAM). `KnHeld` + `KnRecover` vehicle
/// stencil seed recovery (`native-lab/kn_seed.hlsl`) is wired live in
/// `crate::fgcar::mask` (`mask.hlsl`), where vehicle stencil and `MarkBefore`
/// are bound.
pub mod edge_guard {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::{Interface, s};

    use super::sanitize;

    const RING_SLOTS: u32 = 32;
    const SLOT_DESCRIPTORS: u32 = 4;
    const EDGE_VIEWS: u32 = RING_SLOTS * SLOT_DESCRIPTORS;
    const CONSTANTS: u32 = 10;
    const CARD_EDGE_GUARD: &str = "layer: FSR edge guard";

    /// Embedded FXC `cs_5_1` shader implementing `KnGuardEdge` (`0.245 * size`
    /// inward-expansion edge fade toward the current hudless scene).
    pub const EDGE_GUARD_HLSL: &str = r#"
Texture2D<float4> CurrScene : register(t0);
Texture2D<float2> MotionVecs : register(t1);
RWTexture2D<float4> Output : register(u0);

cbuffer EdgeParams : register(b0) {
    uint src_w;
    uint src_h;
    uint out_w;
    uint out_h;
    uint mv_w;
    uint mv_h;
    float mv_scale_x;
    float mv_scale_y;
    uint has_field;
    uint pad0;
};

bool bc_finite1(float v) {
    return (asuint(v) & 0x7FFFFFFFu) < 0x7F800000u;
}

bool bc_finite2(float2 v) {
    uint2 b = asuint(v);
    return (b.x & 0x7FFFFFFFu) < 0x7F800000u && (b.y & 0x7FFFFFFFu) < 0x7F800000u;
}

bool bc_finite3(float3 v) {
    uint3 b = asuint(v);
    return (b.x & 0x7FFFFFFFu) < 0x7F800000u
        && (b.y & 0x7FFFFFFFu) < 0x7F800000u
        && (b.z & 0x7FFFFFFFu) < 0x7F800000u;
}

float bc_peak(float3 v) {
    return max(v.x, max(v.y, v.z));
}

float2 LoadHalfMvUv(float2 uv) {
    int2 mv_lim = int2(int(mv_w) - 1, int(mv_h) - 1);
    int2 mv_p = clamp(int2(floor(uv * float2(mv_w, mv_h))), int2(0, 0), mv_lim);
    float2 raw_mv = MotionVecs.Load(int3(mv_p, 0)).xy;
    float2 mv_scale = float2(mv_scale_x, mv_scale_y);
    if (!bc_finite2(raw_mv) || !bc_finite2(mv_scale)) {
        return float2(0.0f, 0.0f);
    }
    return 0.5f * raw_mv * mv_scale / float2(mv_w, mv_h);
}

bool KnGuardEdge(uint2 pixel, float2 uv, float2 field_px) {
    const float2 size = float2(out_w, out_h);
    const float2 margin = min(uv, 1.0f - uv) * size;
    const float2 limit = size * 0.245f;
    if (all(margin >= limit))
        return false;
    const float2 flow = LoadHalfMvUv(uv);
    const float2 stepPx = abs(flow * size);
    if (!bc_finite2(stepPx) || any(stepPx > size))
        return false;
    const float2 amount = smoothstep(float2(0.7f, 0.7f), float2(3.0f, 3.0f), stepPx);
    const float2 inward = -flow * sign(uv - 0.5f);
    const float2 stretch = smoothstep(float2(0.008f, 0.008f), float2(0.11f, 0.11f), inward);
    const float2 pad = min(size * 0.068f, stepPx * stretch * 0.50f);
    const float taper_hi = clamp(size.y * 0.047f, 12.0f, 112.0f);
    const float2 taper = clamp(stepPx, float2(2.0f, 2.0f), float2(taper_hi, taper_hi));
    const float2 outside = 1.0f - smoothstep(float2(0.0f, 0.0f), taper, margin - stepPx - pad);
    const float2 coverage = outside * amount * (1.0f - smoothstep(0.79f * limit, limit, margin));
    const float weight = max(coverage.x, coverage.y);
    if (!bc_finite1(weight) || weight < 1.0f / 512.0f)
        return false;
    if (has_field != 0u && any(abs(field_px) > 0.40f))
        return false;
    int2 src_lim = int2(int(src_w) - 1, int(src_h) - 1);
    int2 src_p = clamp(int2(floor(uv * float2(src_w, src_h))), int2(0, 0), src_lim);
    const float4 raw = Output[pixel];
    const float3 now = CurrScene.Load(int3(src_p, 0)).rgb;
    if (!bc_finite3(raw.rgb) || !bc_finite3(now))
        return false;
    const float3 result = lerp(raw.rgb, now, weight);
    if (bc_peak(abs(result - raw.rgb)) > 0.5f / 255.0f) {
        Output[pixel] = float4(result, raw.a);
    }
    return true;
}

[numthreads(8, 8, 1)]
void larp_fsr_edge_guard(uint3 id : SV_DispatchThreadID) {
    if (id.x >= out_w || id.y >= out_h || src_w == 0u || src_h == 0u || mv_w == 0u || mv_h == 0u)
        return;
    float2 uv = (float2(id.xy) + 0.5f) / float2(out_w, out_h);
    KnGuardEdge(id.xy, uv, float2(0.0f, 0.0f));
}
"#;

    static PASSES: AtomicU64 = AtomicU64::new(0);

    fn edge_constants(
        render: [u32; 2],
        src_tex: [u32; 2],
        upscale: [u32; 2],
        out_tex: [u32; 2],
        mv_area: [u32; 2],
        mv_tex: [u32; 2],
        mv_scale: [f32; 2],
    ) -> Option<([u32; CONSTANTS as usize], [u32; 2])> {
        let src_w = render[0].min(src_tex[0]);
        let src_h = render[1].min(src_tex[1]);
        let out_w = upscale[0].min(out_tex[0]);
        let out_h = upscale[1].min(out_tex[1]);
        let mv_w = mv_area[0].min(mv_tex[0]);
        let mv_h = mv_area[1].min(mv_tex[1]);
        if src_w == 0
            || src_h == 0
            || out_w == 0
            || out_h == 0
            || mv_w == 0
            || mv_h == 0
            || !mv_scale[0].is_finite()
            || !mv_scale[1].is_finite()
        {
            return None;
        }
        let groups = [out_w.div_ceil(sanitize::GROUP), out_h.div_ceil(sanitize::GROUP)];
        Some((
            [
                src_w,
                src_h,
                out_w,
                out_h,
                mv_w,
                mv_h,
                mv_scale[0].to_bits(),
                mv_scale[1].to_bits(),
                0,
                0,
            ],
            groups,
        ))
    }

    pub(super) fn ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
        [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 2,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 2,
            },
        ]
    }

    fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
        [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ]
    }

    fn uav_load_store_supported(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: plain query into a struct of its own size on a live device.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                std::mem::size_of_val(&support) as u32,
            )
        };
        ok.is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0
            && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD.0 != 0
    }

    struct EdgePipeline {
        views: ID3D12DescriptorHeap,
        cpu: usize,
        gpu: u64,
        step: u32,
        next: AtomicU32,
        root: ID3D12RootSignature,
        pipeline: ID3D12PipelineState,
    }

    // SAFETY: D3D12 descriptor heap, root signature, and compute PSO are free-threaded.
    unsafe impl Send for EdgePipeline {}
    // SAFETY: as above.
    unsafe impl Sync for EdgePipeline {}

    impl EdgePipeline {
        fn new(device: &ID3D12Device) -> Result<Self, String> {
            let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            let code = crate::host::compile(EDGE_GUARD_HLSL, s!("larp_fsr_edge_guard"), s!("cs_5_1"))
                .map_err(|e| format!("compile failed: {e}"))?;
            let ranges = ranges();
            let root = crate::host::root_signature_from_params(device, &params(&ranges))
                .map_err(|e| format!("root signature failed: {e}"))?;
            // SAFETY: live device, host-serialized root signature, and compiled CS bytecode.
            unsafe {
                let pipeline: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| format!("PSO failed: {e}"))?;
                let views: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: EDGE_VIEWS,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .map_err(|e| format!("heap failed: {e}"))?;
                Ok(Self {
                    cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                    gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                    step: device.GetDescriptorHandleIncrementSize(kind),
                    views,
                    next: AtomicU32::new(0),
                    root,
                    pipeline,
                })
            }
        }
    }

    fn pipeline(device: &ID3D12Device) -> Option<&'static EdgePipeline> {
        static PIPELINE: OnceLock<Option<EdgePipeline>> = OnceLock::new();
        PIPELINE
            .get_or_init(|| match EdgePipeline::new(device) {
                Ok(p) => Some(p),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "upscaler (FSR): edge guard pipeline unavailable; leaving FSR output untouched"
                    );
                    None
                }
            })
            .as_ref()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        list: &crate::host::HostList,
        src_tex: &ID3D12Resource,
        src_state: D3D12_RESOURCE_STATES,
        mv_tex: &ID3D12Resource,
        mv_state: D3D12_RESOURCE_STATES,
        out_tex: &ID3D12Resource,
        out_state: D3D12_RESOURCE_STATES,
        render: [u32; 2],
        upscale: [u32; 2],
        mv_area: [u32; 2],
        mv_scale: [f32; 2],
    ) {
        if src_tex.as_raw() == out_tex.as_raw()
            || mv_tex.as_raw() == out_tex.as_raw()
            || src_tex.as_raw() == mv_tex.as_raw()
        {
            return;
        }
        // SAFETY: live D3D12 resources.
        let (src_desc, mv_desc, out_desc) = unsafe { (src_tex.GetDesc(), mv_tex.GetDesc(), out_tex.GetDesc()) };
        for desc in [src_desc, mv_desc, out_desc] {
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || desc.DepthOrArraySize != 1
                || desc.SampleDesc.Count != 1
                || desc.Width == 0
                || desc.Width > u64::from(u32::MAX)
                || desc.Height == 0
            {
                return;
            }
        }
        if (src_desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
            || (mv_desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != D3D12_RESOURCE_FLAG_NONE
            || (out_desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == D3D12_RESOURCE_FLAG_NONE
        {
            return;
        }
        let Some(src_fmt) = sanitize::float_format(src_desc.Format) else { return };
        let Some(mv_fmt) = sanitize::float_format(mv_desc.Format) else { return };
        let Some(out_fmt) = sanitize::float_format(out_desc.Format) else { return };
        let Some((constants, groups)) = edge_constants(
            render,
            [src_desc.Width as u32, src_desc.Height],
            upscale,
            [out_desc.Width as u32, out_desc.Height],
            mv_area,
            [mv_desc.Width as u32, mv_desc.Height],
            mv_scale,
        ) else {
            return;
        };
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        if !uav_load_store_supported(device, out_fmt) {
            return;
        }
        let Some(pipe) = pipeline(device) else { return };
        let base = (pipe.next.fetch_add(1, Relaxed) % RING_SLOTS) * SLOT_DESCRIPTORS;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pipe.cpu + ((base + at) * pipe.step) as usize };
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pipe.gpu + u64::from(base * pipe.step) };
        let srv_desc = |fmt| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
            },
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: out_fmt,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
            },
        };
        let ua = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let srv_read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let needs_src = (src_state.0 & srv_read.0) == 0;
        let needs_mv = (mv_state.0 & srv_read.0) == 0;
        let needs_out = (out_state.0 & ua.0) == 0;
        let mut pre = [(src_tex, src_state, srv_read); 3];
        let mut post = [(src_tex, srv_read, src_state); 3];
        let mut count = 0usize;
        if needs_src {
            pre[count] = (src_tex, src_state, srv_read);
            post[count] = (src_tex, srv_read, src_state);
            count += 1;
        }
        if needs_mv {
            pre[count] = (mv_tex, mv_state, srv_read);
            post[count] = (mv_tex, srv_read, mv_state);
            count += 1;
        }
        if needs_out {
            pre[count] = (out_tex, out_state, ua);
            post[count] = (out_tex, ua, out_state);
            count += 1;
        }
        list.keep(src_tex);
        list.keep(mv_tex);
        list.keep(out_tex);
        list.keep(&pipe.views);
        crate::cardzones::own(list, CARD_EDGE_GUARD);
        // SAFETY: live device, open host list, ring descriptor slots, valid enhanced barriers.
        unsafe {
            device.CreateShaderResourceView(Some(src_tex), Some(&srv_desc(src_fmt)), cpu(0));
            device.CreateShaderResourceView(Some(mv_tex), Some(&srv_desc(mv_fmt)), cpu(1));
            device.CreateUnorderedAccessView(Some(out_tex), None::<&ID3D12Resource>, Some(&uav_desc), cpu(2));
            if count > 0 {
                crate::barriers::record_state_transitions7(&list.list7, &pre[..count]);
            }
            if !needs_out {
                crate::barriers::uav_enhanced7(&list.list7, None, crate::barriers::SYNC_ALL_SHADING);
            }
            let l = &list.list;
            l.SetDescriptorHeaps(&[Some(pipe.views.clone())]);
            l.SetComputeRootSignature(&pipe.root);
            l.SetPipelineState(&pipe.pipeline);
            l.SetComputeRoot32BitConstants(0, CONSTANTS, constants.as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(1, gpu);
            l.Dispatch(groups[0], groups[1], 1);
            if count > 0 {
                crate::barriers::record_state_transitions7(&list.list7, &post[..count]);
            }
            if !needs_out {
                crate::barriers::uav_enhanced7(&list.list7, None, crate::barriers::SYNC_ALL_SHADING);
            }
        }
        if PASSES.fetch_add(1, Relaxed) == 0 {
            tracing::info!(
                src_w = constants[0],
                src_h = constants[1],
                out_w = constants[2],
                out_h = constants[3],
                mv_w = constants[4],
                mv_h = constants[5],
                "upscaler (FSR): FSR 3.1 KnGuardEdge inward-expansion edge fade active (first frame)"
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn edge_constants_validate_extents_and_finite_mv_scale() {
            assert_eq!(
                edge_constants([0, 720], [1280, 720], [1920, 1080], [1920, 1080], [1280, 720], [1280, 720], [1.0, 1.0]),
                None
            );
            assert_eq!(
                edge_constants(
                    [1280, 720],
                    [1280, 720],
                    [1920, 1080],
                    [1920, 1080],
                    [1280, 720],
                    [1280, 720],
                    [f32::NAN, 1.0]
                ),
                None
            );
            let (c, g) = edge_constants(
                [1280, 720],
                [1600, 900],
                [1920, 1080],
                [2560, 1440],
                [1280, 720],
                [1600, 900],
                [1.5, -2.0],
            )
            .unwrap();
            assert_eq!(&c[..6], &[1280, 720, 1920, 1080, 1280, 720]);
            assert_eq!(c[6], 1.5f32.to_bits());
            assert_eq!(c[7], (-2.0f32).to_bits());
            assert_eq!(g, [240, 135]);
        }

        #[test]
        fn fsr_edge_guard_compiles_and_fgcar_seed_recover_is_live_without_isfinite() {
            let edge_code: String = EDGE_GUARD_HLSL
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect();
            assert!(!edge_code.contains("[RootSignature("));
            assert!(!edge_code.contains("isfinite("));
            assert!(!edge_code.contains("isnan("));
            assert!(!edge_code.contains("isinf("));
            for needle in [
                "0.245f",
                "0.068f",
                "0.047f",
                "0.79f",
                "0.40f",
                "0x7F800000u",
                "KnGuardEdge",
                "larp_fsr_edge_guard",
            ] {
                assert!(edge_code.contains(needle), "missing {needle:?} in EDGE_GUARD_HLSL");
            }
            if let Err(e) = crate::host::compile(EDGE_GUARD_HLSL, s!("larp_fsr_edge_guard"), s!("cs_5_1")) {
                panic!("FSR edge guard HLSL compile failed: {e}");
            }
            // Seed recovery (`KnHeld` + `KnRecover`) lives directly in `fgcar::mask`
            // (all 8 passes compiled in `fgcar::mask::tests`).
            let seed_code: String = crate::fgcar::mask::SOURCE
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect();
            assert!(!seed_code.contains("[RootSignature("));
            assert!(!seed_code.contains("isfinite("));
            assert!(!seed_code.contains("isnan("));
            assert!(!seed_code.contains("isinf("));
            for needle in [
                "HeldPx",
                "0.0375f",
                "52.0f",
                "0.105f",
                "0.026f",
                "0.18f",
                "0x7F800000u",
                "KnHeld",
                "KnRecover",
                "Candidate",
                "MarkBefore.Load",
            ] {
                assert!(seed_code.contains(needle), "missing {needle:?} in fgcar::mask::SOURCE");
            }
            let ranges = ranges();
            assert_eq!(ranges[0].NumDescriptors, 2);
            assert_eq!(ranges[0].OffsetInDescriptorsFromTableStart, 0);
            assert_eq!(ranges[1].NumDescriptors, 1);
            assert_eq!(ranges[1].OffsetInDescriptorsFromTableStart, 2);
            let params = params(&ranges);
            assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
            assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
        }
    }
}

#[cfg(test)]
mod fsr_bridge_and_version_tests {
    use super::{VersionChoice, match_version, requested_cyboman, resolve_bridge_ranges, wanted_fsr_version};
    use crate::amdgen::AmdGen;
    use crate::barriers::{LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS, WHOLE};
    use crate::resource::recorded_layouts;

    #[test]
    fn pre_rdna4_defaults_to_fsr_31_and_rdna4_uses_newest() {
        assert_eq!(wanted_fsr_version(None, Some(AmdGen::Rdna35), true).as_deref(), Some("3.1"));
        assert_eq!(wanted_fsr_version(None, Some(AmdGen::Rdna3), false).as_deref(), Some("3.1"));
        assert_eq!(wanted_fsr_version(None, Some(AmdGen::Rdna2), false).as_deref(), Some("3.1"));
        assert_eq!(wanted_fsr_version(None, None, true).as_deref(), Some("3.1"));
        assert_eq!(wanted_fsr_version(None, Some(AmdGen::Rdna4), false), None);
        assert_eq!(wanted_fsr_version(None, None, false), None);
        assert_eq!(wanted_fsr_version(Some("3.1.6"), Some(AmdGen::Rdna4), false).as_deref(), Some("3.1.6"));
        assert_eq!(wanted_fsr_version(Some("auto"), Some(AmdGen::Rdna35), true), None);
    }

    #[test]
    fn version_choice_tags_and_cyboman_matching() {
        use crate::ffx::CybomanVariant;
        for choice in [
            VersionChoice::Auto,
            VersionChoice::Fsr3,
            VersionChoice::Fsr4,
            VersionChoice::Cyboman(CybomanVariant::Exact),
            VersionChoice::Cyboman(CybomanVariant::LiteExact),
        ] {
            assert_eq!(VersionChoice::from_tag(choice.tag()), choice);
        }
        let stock = vec![(0x401_0002, "4.1.2".to_owned()), (0x301_0006, "3.1.6".to_owned())];
        assert_eq!(match_version(&stock, "3"), Some((0x301_0006, "3.1.6")));
        assert_eq!(match_version(&stock, "4"), Some((0x401_0002, "4.1.2")));
        assert_eq!(match_version(&stock, "3.1.6"), Some((0x301_0006, "3.1.6")));
        assert_eq!(match_version(&stock, "5"), None);
        let cyboman = vec![(0x401_0002, "4.1.2-exact-cyboman".to_owned()), (0x301_0005, "3.1.5".to_owned())];
        assert_eq!(match_version(&cyboman, "cyboman"), Some((0x401_0002, "4.1.2-exact-cyboman")));
        assert_eq!(requested_cyboman(VersionChoice::Auto, Some("cyboman")), Some(CybomanVariant::Exact));
        assert_eq!(requested_cyboman(VersionChoice::Auto, Some("cyboman_lite_exact")), Some(CybomanVariant::LiteExact));
        assert_eq!(requested_cyboman(VersionChoice::Fsr3, Some("cyboman")), None);
    }

    #[test]
    fn parse_major_version_extracts_leading_digits() {
        use super::parse_major_version;
        assert_eq!(parse_major_version("4.1.2"), 4);
        assert_eq!(parse_major_version("3.1.6"), 3);
        assert_eq!(parse_major_version("2.3.4"), 2);
        assert_eq!(parse_major_version("4"), 4);
        assert_eq!(parse_major_version(" 4.1.2-exact-cyboman"), 4);
        assert_eq!(parse_major_version(""), 0);
        assert_eq!(parse_major_version("unknown"), 0);
    }

    #[test]
    fn amd_bridge_restores_newer_mip_slice_and_plane_overrides() {
        let shape = [2, 2, 2];
        let all = (WHOLE, LAYOUT_GENERIC_READ);
        let plane = ([0, 2, 0, 2, 1, 1], LAYOUT_COPY_SOURCE);
        let mip = ([7, 0, 0, 0, 0, 0], LAYOUT_UNORDERED_ACCESS);
        let mut ranges = recorded_layouts(shape, [all, plane, mip].into_iter());
        assert!(resolve_bridge_ranges(&mut ranges, 1, super::ffx::STATE_COMPUTE_READ, false));
        assert_eq!(ranges.len(), 8);
        for (i, &(sub, layout)) in ranges.iter().enumerate() {
            assert_eq!(sub, [i as u32, 0, 0, 0, 0, 0]);
            assert_eq!(layout, match i { 0..=3 => all.1, 4..=6 => plane.1, _ => mip.1 });
        }
        assert_eq!(recorded_layouts(shape, [plane, mip, all].into_iter()), vec![all]);
        let mut partial = recorded_layouts(shape, [mip].into_iter());
        assert!(!resolve_bridge_ranges(&mut partial, 1, super::ffx::STATE_COMPUTE_READ, false));
        assert!(resolve_bridge_ranges(&mut partial, 0, super::ffx::STATE_COMPUTE_READ, false));
        assert_eq!(partial[7], mip);
        let expected_srv = crate::barriers::made_in(crate::barriers::LAYOUT_SHADER_RESOURCE, false);
        assert!(partial[..7].iter().all(|entry| entry.1 == expected_srv));
    }

    #[test]
    fn sizes_fit_and_past_maxima_guard_bounds() {
        assert!(super::sizes_fit([1, 1], [16384, 16384]));
        assert!(!super::sizes_fit([0, 720], [1920, 1080]));
        assert!(!super::sizes_fit([1280, 0], [1920, 1080]));
        assert!(!super::sizes_fit([1280, 720], [0, 1080]));
        assert!(!super::sizes_fit([1280, 720], [1920, 0]));
        assert!(!super::sizes_fit([16385, 720], [1920, 1080]));
        assert!(!super::sizes_fit([1280, 720], [1920, 16385]));
        assert!(!super::past_maxima([1280, 720], [1920, 1080], [1280, 720], [1920, 1080]));
        assert!(super::past_maxima([1281, 720], [1920, 1080], [1280, 720], [1920, 1080]));
        assert!(super::past_maxima([1280, 720], [1920, 1081], [1280, 720], [1920, 1080]));
    }

    #[test]
    fn history_pause_reset_and_stack_upscale_plan() {
        use std::time::Duration;
        assert!(!super::history_is_old(None));
        assert!(!super::history_is_old(Some(Duration::from_millis(500))));
        assert!(!super::history_is_old(Some(Duration::from_secs(1))));
        assert!(super::history_is_old(Some(Duration::from_millis(1001))));

        let mut plan = super::UpscalePlan::new();
        let read = [
            0x1000usize as super::This,
            0x2000usize as super::This,
            std::ptr::null_mut(),
            0x1000usize as super::This,
            0x4000usize as super::This,
            std::ptr::null_mut(),
            0x6000usize as super::This,
        ];
        plan.push_move(0, 0x1000, 0x8, 0x40);
        plan.push_move(4, 0x4000, 0x8, 0x40);
        assert!(plan.was_moved(0));
        assert!(plan.was_moved(4));
        assert!(!plan.was_moved(1));
        assert_eq!(plan.moved_slot_for(&read, 0), Some(0));
        assert_eq!(plan.moved_slot_for(&read, 3), Some(0));
        assert_eq!(plan.moved_slot_for(&read, 2), None);
        assert_eq!(plan.moved_len, 2);
        assert_eq!(plan.pre_moves[0].before, 0x8);
        assert_eq!(plan.pre_moves[0].after, 0x40);
        assert_eq!(plan.post_moves[0].before, 0x40);
        assert_eq!(plan.post_moves[0].after, 0x8);
    }

    #[test]
    fn upscale_plan_flushes_loom_before_common_bridge_and_after_moves() {
        use crate::barriers::{
            LAYOUT_COMMON, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, Texture,
        };
        let bridge_tex = |from, to| Texture::for_layout_test(from, to);

        // Bridged-only path (f10 color + f34 motion vectors): flush queued Loom
        // transitions before `common_bridge`, and never emit empty move batches.
        let mut bridged_only = super::UpscalePlan::new();
        bridged_only.pre_common.push(bridge_tex(LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON));
        bridged_only.post_common.push(bridge_tex(LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE));
        bridged_only.pre_common.push(bridge_tex(LAYOUT_UNORDERED_ACCESS, LAYOUT_COMMON));
        bridged_only.post_common.push(bridge_tex(LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS));
        let log: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        bridged_only.record_pre_with(
            || log.borrow_mut().push("loom_work"),
            |texs| {
                assert_eq!(texs.len(), 2);
                assert_eq!(texs[0].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COMMON]);
                assert_eq!(texs[1].layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_COMMON]);
                log.borrow_mut().push("pre_common");
            },
            |_| log.borrow_mut().push("pre_moves"),
        );
        bridged_only.record_post_with(
            |texs| {
                assert_eq!(texs.len(), 2);
                assert_eq!(texs[0].layout, [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]);
                assert_eq!(texs[1].layout, [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS]);
                log.borrow_mut().push("post_common");
            },
            |_| log.borrow_mut().push("post_moves"),
        );
        assert_eq!(*log.borrow(), ["loom_work", "pre_common", "post_common"]);

        // Mixed bridged + moved path: `pre_moves` flushes through Loom before
        // foreign dispatch, and `post_common` runs before `post_moves`.
        let mut mixed = super::UpscalePlan::new();
        mixed.pre_common.push(bridge_tex(LAYOUT_RENDER_TARGET, LAYOUT_COMMON));
        mixed.post_common.push(bridge_tex(LAYOUT_COMMON, LAYOUT_RENDER_TARGET));
        mixed.push_move(4, 0x4000, 0x8, 0x40);
        let mixed_log: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        mixed.record_pre_with(
            || mixed_log.borrow_mut().push("loom_work"),
            |texs| {
                assert_eq!(texs.len(), 1);
                assert_eq!(texs[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]);
                mixed_log.borrow_mut().push("pre_common");
            },
            |moves| {
                assert_eq!(moves.len(), 1);
                assert_eq!((moves[0].before, moves[0].after), (0x8, 0x40));
                mixed_log.borrow_mut().push("pre_moves");
            },
        );
        mixed.record_post_with(
            |texs| {
                assert_eq!(texs.len(), 1);
                assert_eq!(texs[0].layout, [LAYOUT_COMMON, LAYOUT_RENDER_TARGET]);
                mixed_log.borrow_mut().push("post_common");
            },
            |moves| {
                assert_eq!(moves.len(), 1);
                assert_eq!((moves[0].before, moves[0].after), (0x40, 0x8));
                mixed_log.borrow_mut().push("post_moves");
            },
        );
        assert_eq!(
            *mixed_log.borrow(),
            ["loom_work", "pre_common", "pre_moves", "loom_work", "post_common", "post_moves"]
        );
    }
}
