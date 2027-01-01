//! The colour of a presented frame without the title's interface, for
//! frame generation's UI exclusion (DLSS-G's `DLSSG.HUDLess`, FSR's
//! `hudless`): where the interface is drawn into the texture the title
//! presents by one triangle of the interface composite, the texture as it
//! is before that draw is copied into one of our textures in front of it,
//! and the present after the list's submission tags the frame with the
//! copy. Mirrors `victory-gpu`'s `streamline.rs` hudless capture.
//!
//! A copy is recorded by [`before_target_draw`], called from
//! `crate::draw` before a draw into a single colour target with no
//! depth, while frame generation is on ([`wanted`]): the target is one
//! the title presents ([`SHOWN`]) and the draw is the title's interface
//! composite ([`INTERFACE_COMPOSITE`]; `triangle`: one triangle, one
//! instance). One copy a list ([`crate::host::HostList::hudless`]); a
//! list that recorded one has it taken at its submission
//! ([`submitted`], from `crate::host`), and the present of its target
//! ([`presented`], from `crate::dlssfg`) takes the first copy submitted
//! for it since the target's last present attempt. A skipped present
//! discards its target's submitted copies without tagging a frame.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON,
    ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// The title's interface composite where the interface is no plane of the
/// present: one triangle that blends the interface target over the
/// frame's colour, the frame's last draw into the texture it presents.
/// The hashes are the shaders' content hashes (`pipeline.rs` `Shader::hash`,
/// blake3's first 16 hex digits), as `victory-gpu` names the same draw.
pub(crate) const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

#[cold]
#[inline(never)]
fn init_enabled(state: &AtomicU8) -> bool {
    let off = std::env::var("LARP_FG_HUDLESS")
        .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
    state.store(if off { 1 } else { 2 }, Ordering::Relaxed);
    if off {
        tracing::info!("hudless: LARP_FG_HUDLESS=0, interface capture off");
    }
    !off
}

#[inline(always)]
pub(crate) fn two_plane_fg_or_warp_active() -> bool {
    crate::dlssfg::generated_each() != 0
        || ((crate::slfg::live() || (crate::dlssfg::skodar_asked() && crate::skodar::ready()))
            && crate::dlssfg::asked_count() != 0)
        || crate::xefg::presents()
        || crate::framewarp::wants_inputs()
}

/// Whether draws are looked at for the colour without the interface:
/// frame generation is on (`crate::dlssfg`), Reflex 2 Frame Warp wants clean
/// pre-UI inputs in 2-plane mode, or `LARP_CAPTURE_HUDLESS=1` requested pre-UI
/// checkpoint captures, and `LARP_FG_HUDLESS=0` did not disable it.
#[inline(always)]
pub(crate) fn wanted() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    let on = if s != 0 { s == 2 } else { init_enabled(&STATE) };
    on && (two_plane_fg_or_warp_active()
        || (crate::planes::native_2plane_enabled() && TWO_PLANE_ACTIVE.load(Ordering::Relaxed))
        || crate::screenshot::hudless_checkpoint())
}

static TWO_PLANE_ACTIVE: AtomicBool = AtomicBool::new(false);
static TWO_PLANE_FG_FRAMES: AtomicU64 = AtomicU64::new(0);
static FALLBACK_COPIES: AtomicU64 = AtomicU64::new(0);

/// Returns true when native 2-plane mode is enabled and `plane 1` has been observed.
#[inline]
pub(crate) fn two_plane_active() -> bool {
    crate::planes::native_2plane_enabled() && TWO_PLANE_ACTIVE.load(Ordering::Acquire)
}

/// Stage 0 counter: `2` when true 2-plane (`plane 0` 3D + `plane 1` UI) is active, else `1`.
#[inline]
pub(crate) fn planes_active() -> u8 {
    if two_plane_active() { 2 } else { 1 }
}

/// Total legacy 1-plane `INTERFACE_COMPOSITE` fallback copies recorded.
#[inline]
pub(crate) fn fallback_copy_count() -> u64 {
    FALLBACK_COPIES.load(Ordering::Relaxed)
}

/// Records one 2-plane frame where clean pre-UI `plane 0` feeds FG / Reflex 2
/// Frame Warp and un-interpolated `plane 1` composites post-FG (`FN2-DSP.2`).
#[inline]
pub(crate) fn note_two_plane_fg_frame() {
    TWO_PLANE_ACTIVE.store(true, Ordering::Release);
    TWO_PLANE_FG_FRAMES.fetch_add(1, Ordering::Relaxed);
    crate::frame::cadence_engine::note_two_plane_fg_frame();
}

/// Total 2-plane FG/Frame-Warp frames served with clean pre-UI `plane 0`.
#[inline]
pub(crate) fn two_plane_fg_frames() -> u64 {
    TWO_PLANE_FG_FRAMES.load(Ordering::Relaxed)
}

/// Emits a throttled INFO-level Stage 0 status line proving whether true 2-plane
/// (`planes_active=2`, `hudless_fallback_copy=0`) or legacy 1-plane fallback ran.
fn report_stage0_status() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let now = std::time::Instant::now();
    {
        let mut last = lock(&LAST);
        if last.is_some_and(|prev| now.duration_since(prev) < std::time::Duration::from_secs(10)) {
            return;
        }
        *last = Some(now);
    }
    tracing::info!(
        planes_active = planes_active(),
        hudless_two_plane_frames = two_plane_fg_frames(),
        hudless_fallback_copy = fallback_copy_count(),
        "hudless: Stage 0 status (planes_active={} hudless_two_plane_frames={} hudless_fallback_copy={})",
        planes_active(),
        two_plane_fg_frames(),
        fallback_copy_count()
    );
}

/// Pure helper deciding whether 2-plane `plane 0` can directly serve as the
/// clean pre-UI HUD-less buffer (bypassing `INTERFACE_COMPOSITE` copy).
#[inline]
const fn can_expose_plane0(native_2plane: bool, has_ui_plane: bool) -> bool {
    native_2plane && has_ui_plane
}

/// Automatically exposes clean pre-UI `plane 0` to FG / Reflex 2 Frame Warp
/// whenever 2-plane mode is active (`LARP_NATIVE_2PLANE=0` kill-switch).
pub(crate) fn presented_plane0(plane0: &ID3D12Resource, has_ui_plane: bool) -> Option<ID3D12Resource> {
    if !can_expose_plane0(crate::planes::native_2plane_enabled(), has_ui_plane) {
        return presented(plane0);
    }
    let addr = plane0.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()]
            .store(addr, Ordering::Relaxed);
    }
    let was_active = TWO_PLANE_ACTIVE.swap(true, Ordering::AcqRel);
    note_two_plane_fg_frame();
    if !was_active {
        tracing::info!(
            planes_active = 2u8,
            hudless_two_plane_frames = two_plane_fg_frames(),
            hudless_fallback_copy = fallback_copy_count(),
            "hudless: native 2-plane active; serving crisp pre-UI plane 0 directly (planes_active=2, hudless_fallback_copy=0)"
        );
    }
    report_stage0_status();
    Some(plane0.clone())
}

/// The host textures of the last presents (their addresses): the textures
/// the title presents (it has two, in turn).
static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);

/// A copy of a presented texture taken in front of the interface composite.
pub(crate) struct Copied<T = ID3D12Resource> {
    /// The recording's identifier on the command list.
    pub(crate) id: u64,
    /// The host command list identifier that recorded the copy (`B-35`).
    pub(crate) list_id: u64,
    /// The `hudless` frame sequence number active when the copy was recorded (`B-35`).
    pub(crate) frame_id: u64,
    /// The host texture copied (its address).
    pub(crate) target: usize,
    /// The colour captured before the interface draw.
    pub(crate) texture: T,
}

/// The copies recorded in lists not submitted yet, and those submitted and
/// not presented yet, in submission order.
static HUD_PENDING: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());
/// Whether `HUD_SUBMITTED` may hold an entry: lets `presented` skip locks and
/// clock reads while frame generation is off, while still draining any copies
/// left behind when it turns off (`56-mothercore 741cd28`).
static HUD_SUBMITTED_ANY: AtomicBool = AtomicBool::new(false);
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);
static HUD_FRAME_ID: AtomicU64 = AtomicU64::new(1);

/// The textures the copies go to in turn (a present reads one while later
/// lists may already be recorded), with their size and format.
struct HudlessTextures {
    size: [u32; 2],
    format: i32,
    textures: Vec<ID3D12Resource>,
}

static HUD_TEXTURES: Mutex<Option<HudlessTextures>> = Mutex::new(None);
/// True while `HUD_TEXTURES` holds allocated ring textures, allowing `presented`
/// to skip locking when frame generation is off (`FG off` fast path).
static HUD_TEXTURES_ALLOCATED: AtomicBool = AtomicBool::new(false);

fn parse_hudless_ring_override(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok()).map(|n| n.clamp(2, 6))
}

fn hudless_ring_len(swap_buffers: usize, own_mb: u32, override_ring: Option<usize>) -> usize {
    if let Some(n) = override_ring {
        return n.clamp(2, 6);
    }
    if own_mb != 0 && own_mb < crate::dlssfg::SMALL_CARD_MB {
        3
    } else {
        swap_buffers.saturating_add(1).clamp(4, 6)
    }
}

// Since the last line about it (every ten seconds): copies recorded,
// presents tagged with one, presents with frame generation on that had
// none, composite draws, those after a copy in their list, draws of other
// pipelines into a presented texture, copies with no free texture.
static HUD_COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const HUD_COPIES: usize = 0;
const HUD_TAGGED: usize = 1;
const HUD_MISSING: usize = 2;
const HUD_COMPOSITES: usize = 3;
const HUD_AGAIN: usize = 4;
const HUD_OTHERS: usize = 5;
const HUD_BUSY: usize = 6;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Before a draw of `pipeline` into `target` alone (no depth), with frame
/// generation: if `target` is a texture the title presents and the draw is
/// the title's interface composite ([`INTERFACE_COMPOSITE`]; `triangle`:
/// one triangle, one instance), the target as it is now, the frame
/// without the interface, is copied into a texture of ours, recorded into
/// `list` in front of the draw; the present after the list's submission
/// takes it as the colour without the interface. One copy a list. Other
/// pipelines that draw into a presented texture are named in the log once
/// each with their shader hashes: the interface is in the copy if one of
/// them draws it before the composite, and the hashes say whether the
/// composite's are [`INTERFACE_COMPOSITE`]'s.
pub(crate) fn before_target_draw(list: &HostList, target: This, pipeline: &HostPipeline, triangle: bool) {
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown) {
        return;
    }
    let composite =
        triangle && INTERFACE_COMPOSITE.iter().all(|hash| pipeline.stages.iter().any(|s| s.shader.hash == *hash));
    if !composite {
        HUD_COUNTS[HUD_OTHERS].fetch_add(1, Ordering::Relaxed);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                hashes = ?hashes,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into the texture the title presents (the scene's \
                 composite does; an interface drawn here before the interface composite would be in the \
                 colour without the interface)"
            );
        }
        return;
    }
    HUD_COUNTS[HUD_COMPOSITES].fetch_add(1, Ordering::Relaxed);
    if list.hudless() != 0 {
        HUD_COUNTS[HUD_AGAIN].fetch_add(1, Ordering::Relaxed);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    // The target's host copy: keep it alive until the list finishes.
    let Some(host_texture) = crate::resource::host_copy(target) else { return };
    if host_texture.shape() != [1, 1, 1] {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "frame generation: the presented texture has more than one subresource; no colour without \
                 the interface is copied for it (said once)"
            );
        }
        return;
    }
    let Some(copy) = hudless_texture(texture, id) else { return };
    // `target` is bound as RTV0 right before `INTERFACE_COMPOSITE` `DrawInstanced`,
    // so at GPU execution time it is always in `LAYOUT_RENDER_TARGET`. Do NOT query
    // `list.layout_now(&host_texture)`: when the title transitions `target` on a
    // parallel list or `first_uses` prelude not yet submitted at recording time,
    // `layout_now` returns stale `LAYOUT_COMMON`, emitting `COMMON -> COPY_SOURCE -> COMMON`
    // and breaking both `DrawInstanced` and subsequent `RENDER_TARGET` barriers (`BNT-155` `id=1334`;
    // matches `fsr_reactive.rs`). Bracket `copy` explicitly in Enhanced Barriers
    // `REST_LAYOUT (COMMON) -> COPY_DEST -> REST_LAYOUT (COMMON)` so `CopyResource`
    // never leaves `copy` implicitly promoted in legacy `D3D12_RESOURCE_STATE_COPY_DEST`
    // (`BNT-155` `id=1350`). Both pairs fuse into two `Barrier()` calls total.
    let [to_src, back_src] = crate::barriers::around(
        texture,
        crate::barriers::WHOLE,
        COMPOSITE_RT_LAYOUT,
        crate::barriers::ACCESS_COPY_SOURCE,
    );
    let [to_dst, back_dst] = crate::barriers::around(
        &copy,
        crate::barriers::WHOLE,
        REST_LAYOUT,
        crate::barriers::ACCESS_COPY_DEST,
    );
    crate::barriers::loom_work(list);
    list.mark_gpu_work();
    crate::barriers::record_textures(&list.list, &[to_src, to_dst]);
    // SAFETY: an open list; the source is in a copy-source layout in it,
    // ours is explicitly transitioned into a copy-dest layout; same size, one
    // level, formats of one family.
    unsafe { list.list.CopyResource(&copy, texture) };
    crate::barriers::record_textures(&list.list, &[back_src, back_dst]);
    list.keep(&copy);
    // The host copy outlives the title's release of its resource until the
    // list has run.
    list.hold(Box::new(host_texture));
    let mut pending = lock(&HUD_PENDING);
    pending.retain(|c| id.saturating_sub(c.id) < 16);
    pending.push(Copied {
        id,
        list_id: list.id(),
        frame_id: HUD_FRAME_ID.load(Ordering::Acquire),
        target: shown,
        texture: copy,
    });
    drop(pending);
    list.mark_hudless(id);
    HUD_COUNTS[HUD_COPIES].fetch_add(1, Ordering::Relaxed);
    FALLBACK_COPIES.fetch_add(1, Ordering::Relaxed);
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "frame generation: the colour without the interface is copied in front of the title's \
             interface composite (first time)"
        );
    }
}

/// Resting D3D12 state of `hudless` ring textures (`COMMON` so legacy `CopyResource`
/// implicit promotion/decay and Enhanced Barriers interop cleanly with zero `id=1350`).
pub(crate) const REST_STATE: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATE_COMMON;

/// Matching Enhanced Barrier resting layout for `hudless` ring textures.
pub(crate) const REST_LAYOUT: u32 = crate::barriers::LAYOUT_COMMON;

/// Active Enhanced Barrier layout of the presented single-RT target right before
/// `INTERFACE_COMPOSITE` `DrawInstanced` (matches `fsr_reactive.rs`).
const COMPOSITE_RT_LAYOUT: u32 = crate::barriers::LAYOUT_RENDER_TARGET;

/// One of the four textures the colour without the interface is copied to
/// (the first of them, from `id` on, that no pending or submitted copy
/// still names), made like `target` in the swap chain's format; `None` if
/// `target` is no plain 2D texture of a format that is shown, or all four
/// are in use.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let format = crate::host::swap_format(desc.Format).filter(|_| plain);
    let Some(format) = format else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the colour without the \
                 interface; none is tagged (said once)"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&HUD_TEXTURES);
    let override_ring = {
        static OVER: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *OVER.get_or_init(|| parse_hudless_ring_override(std::env::var("LARP_FG_HUDLESS_RING").ok().as_deref()))
    };
    let want_slots = hudless_ring_len(
        crate::host::swap_chain_buffer_count() as usize,
        crate::vendor::own_mb(),
        override_ring,
    );
    if slot
        .as_ref()
        .is_none_or(|t| t.size != size || t.format != format.0 || t.textures.len() < want_slots)
    {
        let mut ours = desc;
        ours.Format = format;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        let textures = (0..want_slots)
            .map(|i| {
                let t = crate::dlssfg::texture(&ours, REST_STATE)?;
                crate::host::name(&t, || format!("layer: hudless ring {i}"));
                Some(t)
            })
            .collect::<Option<Vec<_>>>()?;
        *slot = Some(HudlessTextures { size, format: format.0, textures });
        HUD_TEXTURES_ALLOCATED.store(true, Ordering::Release);
    }
    let textures = &slot.as_ref()?.textures;
    let ring_len = textures.len();
    // A texture a copy still to be presented names is not written over.
    let pending = lock(&HUD_PENDING);
    let submitted = lock(&HUD_SUBMITTED);
    let busy = |t: &ID3D12Resource| {
        let at = t.as_raw() as usize;
        pending.iter().chain(submitted.iter()).any(|c| c.texture.as_raw() as usize == at)
    };
    for i in 0..ring_len {
        let pick = (id as usize + i) % ring_len;
        if !busy(&textures[pick]) {
            return Some(textures[pick].clone());
        }
    }
    drop((pending, submitted));
    HUD_COUNTS[HUD_BUSY].fetch_add(1, Ordering::Relaxed);
    None
}

/// A host list that recorded copy `id` of the colour without the interface
/// is submitted (in submission order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    // Same lock order as hudless_texture: pending, then submitted.
    let mut pending = lock(&HUD_PENDING);
    let mut submitted = lock(&HUD_SUBMITTED);
    submit_copy(&mut pending, &mut submitted, id);
    if !submitted.is_empty() {
        HUD_SUBMITTED_ANY.store(true, Ordering::Release);
    }
}

/// Move a recorded copy to the end of the bounded submission queue (`02-larpcity #103`).
pub(crate) fn submit_copy<T>(pending: &mut Vec<Copied<T>>, submitted: &mut Vec<Copied<T>>, id: u64) {
    if let Some(i) = pending.iter().position(|c| c.id == id) {
        let copied = pending.swap_remove(i);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

/// Remove just this target's copies, in order, for release outside the queue lock.
pub(crate) fn discard_submitted_for_target<T>(submitted: &mut Vec<Copied<T>>, target: usize) -> Vec<Copied<T>> {
    submitted.extract_if(.., |c| c.target == target).collect()
}

/// A skipped frame never reaches `presented`. Retire its submitted colours
/// without registering the target as shown or consuming pending recordings (`02-larpcity #103`).
#[allow(dead_code)]
pub(crate) fn discard_skipped_present(shown: &ID3D12Resource) {
    if !HUD_SUBMITTED_ANY.load(Ordering::Acquire) {
        return;
    }
    let discarded = {
        let mut submitted = lock(&HUD_SUBMITTED);
        let out = discard_submitted_for_target(&mut submitted, shown.as_raw() as usize);
        if submitted.is_empty() {
            HUD_SUBMITTED_ANY.store(false, Ordering::Release);
        }
        out
    };
    drop(discarded);
}

/// Take the first submitted colour and return any same-or-older-frame duplicates
/// for release after unlocking, preserving strictly newer pipelined captures (`B-35`).
pub(crate) fn take_presented_copy<T>(
    submitted: &mut Vec<Copied<T>>,
    target: usize,
) -> (Option<T>, Vec<Copied<T>>) {
    let Some(pos) = submitted.iter().position(|c| c.target == target) else {
        return (None, Vec::new());
    };
    let first = submitted.remove(pos);
    let cutoff_frame = first.frame_id;
    let duplicates = submitted
        .extract_if(.., |c| c.target == target && c.frame_id <= cutoff_frame)
        .collect();
    (Some(first.texture), duplicates)
}

/// At a present of host texture `shown`: it is one the title presents
/// ([`SHOWN`]), and the first copy of it submitted since its last present,
/// if any, is the frame's colour without the interface. Called for every
/// present, frame generation or not: a copy is never left for a later
/// frame's present to take.
pub(crate) fn presented(shown: &ID3D12Resource) -> Option<ID3D12Resource> {
    HUD_FRAME_ID.fetch_add(1, Ordering::AcqRel);
    let shown_addr = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Ordering::Relaxed) == shown_addr) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Ordering::Relaxed) as usize % SHOWN.len()].store(shown_addr, Ordering::Relaxed);
    }
    if !wanted() {
        // Frame generation is off: skip mutexes and clock reads on the fast path,
        // draining any queued copies and releasing the ring once pending copies clear.
        if HUD_TEXTURES_ALLOCATED.load(Ordering::Acquire) || HUD_SUBMITTED_ANY.load(Ordering::Acquire) {
            // Lock order matches `hudless_texture`: HUD_TEXTURES -> HUD_PENDING -> HUD_SUBMITTED.
            // Any already-recorded GPU list still holds `list.keep(&copy)`, so dropping the ring
            // here is GPU-lifetime-safe and immediately reclaims VRAM when FG turns off.
            let (drained_pending, drained_submitted, released) = {
                let mut tex_slot = lock(&HUD_TEXTURES);
                let mut pending = lock(&HUD_PENDING);
                let mut submitted = lock(&HUD_SUBMITTED);
                let dp = std::mem::take(&mut *pending);
                let ds = std::mem::take(&mut *submitted);
                HUD_SUBMITTED_ANY.store(false, Ordering::Release);
                HUD_TEXTURES_ALLOCATED.store(false, Ordering::Release);
                (dp, ds, tex_slot.take())
            };
            drop((drained_pending, drained_submitted, released));
        }
        return None;
    }
    let (first, duplicates) = {
        let mut submitted = lock(&HUD_SUBMITTED);
        let taken = take_presented_copy(&mut submitted, shown_addr);
        if submitted.is_empty() {
            HUD_SUBMITTED_ANY.store(false, Ordering::Release);
        }
        taken
    };
    drop(duplicates);
    if first.is_some() {
        HUD_COUNTS[HUD_TAGGED].fetch_add(1, Ordering::Relaxed);
    } else {
        HUD_COUNTS[HUD_MISSING].fetch_add(1, Ordering::Relaxed);
    }
    report_stage0_status();
    // Every ten seconds (only when DEBUG logging is enabled): where the copies stand.
    if tracing::enabled!(tracing::Level::DEBUG) {
        static REPORT: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let mut report = lock(&REPORT);
        let now = std::time::Instant::now();
        if report.is_none_or(|last| now.duration_since(last) >= std::time::Duration::from_secs(10)) {
            *report = Some(now);
            drop(report);
            let take = |n: usize| HUD_COUNTS[n].swap(0, Ordering::Relaxed);
            tracing::debug!(
                copies = take(HUD_COPIES),
                tagged = take(HUD_TAGGED),
                missing = take(HUD_MISSING),
                composites = take(HUD_COMPOSITES),
                again = take(HUD_AGAIN),
                others = take(HUD_OTHERS),
                busy = take(HUD_BUSY),
                two_plane_fg_frames = TWO_PLANE_FG_FRAMES.load(Ordering::Relaxed),
                "frame generation: hudless copies, last ten seconds"
            );
        }
    }
    first
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submission_order_survives_eviction_presentation_and_discard() {
        let mut pending: Vec<_> = (1..=10)
            .map(|id| Copied { id, list_id: id * 10, frame_id: 1, target: id as usize % 3, texture: id })
            .collect();
        let mut submitted = Vec::new();
        for id in [2, 1, 4, 3, 5, 6, 8, 7, 9, 4, 42] {
            submit_copy(&mut pending, &mut submitted, id);
        }
        assert_eq!(pending.iter().map(|c| c.id).collect::<Vec<_>>(), [10]);
        let ids = |copies: &[Copied<u64>]| copies.iter().map(|c| c.texture).collect::<Vec<_>>();
        assert_eq!(ids(&submitted), [1, 4, 3, 5, 6, 8, 7, 9]);
        let (first, extras) = take_presented_copy(&mut submitted, 1);
        assert_eq!(first, Some(1));
        assert_eq!(ids(&extras), [4, 7]);
        assert_eq!(ids(&submitted), [3, 5, 6, 8, 9]);
        assert_eq!(ids(&discard_submitted_for_target(&mut submitted, 0)), [3, 6, 9]);
        assert_eq!(ids(&submitted), [5, 8]);
        assert_eq!(take_presented_copy(&mut submitted, 0).0, None);
    }

    #[test]
    fn take_presented_copy_preserves_newer_frame_provenance() {
        let mut submitted = vec![
            Copied { id: 1, list_id: 100, frame_id: 7, target: 42, texture: 11 },
            Copied { id: 2, list_id: 101, frame_id: 7, target: 42, texture: 12 },
            Copied { id: 3, list_id: 102, frame_id: 8, target: 42, texture: 13 },
        ];
        let (first, extras) = take_presented_copy(&mut submitted, 42);
        assert_eq!(first, Some(11));
        assert_eq!(extras.iter().map(|c| (c.id, c.list_id, c.frame_id)).collect::<Vec<_>>(), [(2, 101, 7)]);
        assert_eq!(submitted.iter().map(|c| (c.id, c.list_id, c.frame_id)).collect::<Vec<_>>(), [(3, 102, 8)]);
    }

    #[test]
    fn submitted_zero_and_flag_reset_stay_consistent() {
        submitted(0);
        assert_eq!(HUD_SUBMITTED_ANY.load(Ordering::Acquire), !lock(&HUD_SUBMITTED).is_empty());
    }

    #[test]
    fn two_plane_plane0_exposure_respects_kill_switch_and_counts_frames() {
        assert!(!can_expose_plane0(false, false));
        assert!(!can_expose_plane0(false, true));
        assert!(!can_expose_plane0(true, false));
        assert!(can_expose_plane0(true, true));
        let before = two_plane_fg_frames();
        let fb_before = fallback_copy_count();
        note_two_plane_fg_frame();
        assert_eq!(two_plane_fg_frames(), before + 1);
        assert_eq!(planes_active(), 2);
        assert_eq!(fallback_copy_count(), fb_before);
    }

    #[test]
    fn hudless_ring_caps_to_3_on_low_vram_and_honors_override() {
        assert_eq!(hudless_ring_len(3, 7899, None), 3);
        assert_eq!(hudless_ring_len(4, 8151, None), 3);
        assert_eq!(hudless_ring_len(3, 12288, None), 4);
        assert_eq!(hudless_ring_len(4, 0, None), 5);
        assert_eq!(hudless_ring_len(6, 12288, None), 6);
        assert_eq!(hudless_ring_len(3, 7899, Some(5)), 5);
        assert_eq!(parse_hudless_ring_override(Some("1")), Some(2));
        assert_eq!(parse_hudless_ring_override(Some("9")), Some(6));
        assert_eq!(parse_hudless_ring_override(Some("bad")), None);
        assert_eq!(REST_STATE, D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(REST_LAYOUT, crate::barriers::LAYOUT_COMMON);
        assert_ne!(REST_LAYOUT, crate::barriers::LAYOUT_COPY_DEST);
        assert_eq!(COMPOSITE_RT_LAYOUT, crate::barriers::LAYOUT_RENDER_TARGET);
        assert_ne!(COMPOSITE_RT_LAYOUT, crate::barriers::LAYOUT_COMMON);
    }
}
