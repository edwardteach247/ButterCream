//! The textures the card writes and the title's CPU reads: a readback
//! buffer of the layer's per texture, which the title's readers read
//! directly.
//!
//! **By address**: the water's CPU reads go through the texture's memory on
//! the console: the ocean region maps (`tex_rtgt_cpu_view_init_q`, the
//! query setup's fallbacks), the water query targets
//! (`tex_water_query_readback_step_q`, state 3) and the water sets A and B
//! (`tex_water_uav_target_create_cpu_view_q`). Every one of them is one
//! level in the console's plain layout, whose rows are aligned to 256 bytes
//! as a copy's rows into a buffer are, so the title's readers find each
//! texel in a copy of the level into a buffer where they looked for it in
//! the texture's memory. The front end replaces those functions whole and
//! retargets the query step's one call; each asks here for the texture's
//! buffer by its resource object ([`texture_buffer`]).
//!
//! **By a read Map** ([`Case::ReadMap`], `super::mapped`): the textures the
//! title Maps with a read lock and reads on the CPU (the exposure value
//! targets, the trail map's two byte grids, the 1k block).
//! The Map is answered with
//! the texture's buffer in place of its memory. `tex_lock` adds its
//! layout's offset of the subresource to that answer (0 for these: one
//! level, one slice) and its readers read rows in order at a 256-byte
//! pitch, the console's plain layout, as for the reads by address. They
//! read between Map and Unmap, except the trail map's readers, which keep
//! the pointer past the Unmap until the same target is locked again two
//! calls later: the buffer is the texture's for its life, so the Unmap
//! does nothing to it.
//!
//! **The buffer** ([`Kept`]): one per texture, in the readback heap,
//! mapped for its life and zeros until its first copy; its rows whole (a
//! reader of the last row at the row pitch stays inside it). It is filled
//! behind each submission whose lists moved the texture into a write state,
//! and once behind the next submission for a texture whose host copy
//! existed before its buffer was asked for (`super::behind` records the
//! copies in its list behind the runs). Nothing is done when the copy has
//! run: no landing, no tiling, no write of title memory. A read never
//! waits: what keeps a reader off a buffer whose copy has not run is the
//! title's own rule (a ring slot is read two update ticks after its write
//! was recorded, a query target two calls of its step after its dispatch,
//! a Mapped target a frame or more after its write with no fence, as on the
//! console), and the layer lets the title see that its submissions ran
//! only once the whole submission has run, the copies behind it included
//! (`crate::host`: the relay lands a flight at the fence signalled behind
//! its last list, then hands the title its bottom-of-pipe values and fence
//! signals).
//!
//! **An item's block** ([`item_block`]): the readback items the title makes
//! over a texture the card writes (the RGBA8 capture target, the studio
//! shot's target, any other) read the texture in place, two or three
//! frames after their request, through the item's source (+0x18) and
//! getter (+0x38). Such an item gets a buffer of the item's size, rows in
//! order at the item's row pitch (+0x58), as its copy destination (+0x50)
//! and source; its copy of the item's level is recorded in the title's
//! list at the title's `gctx_copy_from_texture_memory_q` ([`item_copy`],
//! `crate::list::copy_into_block`), the texture's content at that place in
//! the list, where the console's read in place found its content at the
//! read.
//!
//! **Released** with its texture (the title's release of the resource
//! object, [`forget`]) or with its item (the title's
//! `tex_readback_item_free_copy_dest_q`, [`item_free`]), once no submission
//! in flight copies into it ([`release`]). Nothing is kept mapped for a
//! pointer the title may have kept: the approach keeps no mapping for old
//! code, and a reader of a released texture's address faults where it
//! reads, which names it.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;
use crate::resource::HostTexture;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Said once for each [`Case`].
macro_rules! once_by {
    ($case:expr, $($arg:tt)*) => {{
        static ONCE: [std::sync::Once; CASES] = [const { std::sync::Once::new() }; CASES];
        ONCE[$case as usize].call_once(|| tracing::warn!($($arg)*));
    }};
}

/// What the title reads a buffer for: counts only, the mechanism is one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Case {
    /// An ocean region map's CPU view (`tex_rtgt_cpu_view_init_q`, the
    /// query setup's fallbacks).
    RegionMap = 0,
    /// A water query target (`tex_water_query_readback_step_q`).
    QueryTarget = 1,
    /// A water set A or B target (`tex_water_uav_target_create_cpu_view_q`).
    WaterTarget = 2,
    /// A readback item's block.
    Item = 3,
    /// A texture the title Maps with a read lock (`super::mapped`).
    ReadMap = 4,
}

const CASES: usize = 5;

/// A readback buffer of the layer's, mapped from its making to its
/// release.
struct Block {
    buffer: ID3D12Resource,
    /// Where it is mapped.
    data: usize,
    size: u64,
}

impl Block {
    /// A buffer of `size` bytes in the readback heap, mapped, zeroed. A
    /// committed buffer of its own, not a piece of a heap of ours
    /// (`crate::host` `read_back_buffer`): a piece's memory outlives the
    /// piece and is handed out again, where a reader of a released buffer
    /// must find no memory ([`release`]).
    fn make(size: u64) -> Option<Block> {
        let host = crate::host::host()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        if let Err(e) = made {
            once!(error = %e, size, "readback buffers: none could be made for a texture the card writes and the CPU reads (said once)");
            return None;
        }
        let buffer = buffer?;
        crate::hostmem::committed(crate::hostmem::Pool::ReadBack, &heap, &buffer);
        let mut data = std::ptr::null_mut();
        // SAFETY: our read-back buffer; mapped for its life, so the whole
        // range may be read at any time.
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                return None;
            }
            std::ptr::write_bytes(data.cast::<u8>(), 0, size as usize);
        }
        add(MADE, 1);
        add(MADE_BYTES, size);
        Some(Block { buffer, data: data as usize, size })
    }
}

/// The one place a buffer goes: released once no submission in flight
/// copies into it (`crate::host::retire`). Its address is no longer
/// memory from then on: a buffer of its own, its mapping goes with it (see
/// the module's comment).
fn release(block: Block) {
    add(RELEASED, 1);
    add(RELEASED_BYTES, block.size);
    crate::host::retire_release(0, block.buffer);
}

/// A texture's buffer.
pub(crate) struct Kept {
    case: Case,
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// The host texture's subresource 0 in the buffer, at offset 0.
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// The frames the copies in the air were sent in, oldest first.
    in_air: Mutex<VecDeque<u64>>,
    /// The frame the last copy that has run was sent in, plus one (0:
    /// none has run).
    ran_sent: AtomicU64,
    /// The frame the check last judged a read of it in, plus one.
    #[cfg(feature = "diagnostics")]
    checked: AtomicU64,
    /// Optional exposure read sync tracker (`LARP_EXPOSURE_READ_SYNC` / `LARP_EXPOSURE_READ_LOG`).
    expo: Option<super::exposure::Expo>,
}

/// An item's block.
struct ItemBlock {
    block: Block,
    resource: usize,
    subresource: u32,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// The footprint's rows (of blocks, for a block format).
    rows: u32,
}

#[derive(Default)]
struct Kepts {
    water: HashMap<usize, Vec<Vec<u8>>>,
    by_resource: HashMap<usize, Arc<Kept>>,
    /// By the buffer's mapped address: what the check finds a reader's
    /// pointer in.
    #[cfg(feature = "diagnostics")]
    by_data: HashMap<usize, Arc<Kept>>,
    /// Asked for with a host copy already made (a write sent before the
    /// ask), or owed a copy that no list could take: copied once behind
    /// the next submission.
    first: Vec<(Arc<Kept>, Arc<HostTexture>)>,
    /// The blocks of live items, by address.
    items: HashMap<usize, ItemBlock>,
}

static KEPT: LazyLock<RwLock<Kepts>> = LazyLock::new(RwLock::default);
static EXPOS: Mutex<Vec<Arc<Kept>>> = Mutex::new(Vec::new());

/// Per-texture CPU-address visibility tracking (`NS3-9.4` / `20-tequila` `asked.rs`).
/// Default (absent entry) treats every texture as address-known so copies are
/// never elided unless [`mark_cpu_address_unknown`] was explicitly recorded by
/// the texture factory hook (`NS3-9.5` call sites `0x34_BFFC` / `0x131_A288`).
const ASKED_WARMUP_COPIES: u64 = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AskedState {
    unknown: bool,
    copies_seen: u64,
    elided_any: bool,
}

impl AskedState {
    fn mark_unknown(&mut self) {
        if !self.unknown {
            *self = Self {
                unknown: true,
                copies_seen: 0,
                elided_any: false,
            };
        }
    }

    /// Clears `unknown` immediately and returns `true` if at least one copy was
    /// previously elided (requiring a catch-up copy on the next frame end).
    fn mark_known(&mut self) -> bool {
        let needs_resync = self.elided_any;
        self.unknown = false;
        self.copies_seen = 0;
        self.elided_any = false;
        needs_resync
    }

    /// Advances the warmup counter and returns `true` once strictly more than
    /// [`ASKED_WARMUP_COPIES`] copies have passed with the CPU address unknown.
    fn should_elide(&mut self) -> bool {
        if !self.unknown {
            return false;
        }
        self.copies_seen = self.copies_seen.saturating_add(1);
        if self.copies_seen > ASKED_WARMUP_COPIES {
            self.elided_any = true;
            true
        } else {
            false
        }
    }
}

static ASKED_STATE: LazyLock<RwLock<HashMap<usize, AskedState>>> = LazyLock::new(RwLock::default);
static ANY_ASKED_UNKNOWN: AtomicBool = AtomicBool::new(false);
static ASKED_ELIDED_COPIES: AtomicU64 = AtomicU64::new(0);
static ASKED_ELIDED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Stage 0 counters: `(asked_elided_copies, asked_elided_bytes)`.
pub(crate) fn asked_elided_totals() -> (u64, u64) {
    (
        ASKED_ELIDED_COPIES.load(Relaxed),
        ASKED_ELIDED_BYTES.load(Relaxed),
    )
}

/// Marks API texture resource `tex_obj` (title texture `+0x20`, matching
/// `by_resource` keys) as having no CPU address handed to the title.
/// Copies continue for [`ASKED_WARMUP_COPIES`] submissions before elision starts.
/// Intended for `NS3-9.5` call-site hooks (`0x34_BFFC`, `0x131_A288`).
pub fn mark_cpu_address_unknown(tex_obj: usize) {
    if tex_obj == 0 {
        return;
    }
    let mut map = ASKED_STATE.write().unwrap_or_else(|e| e.into_inner());
    map.entry(tex_obj).or_default().mark_unknown();
    ANY_ASKED_UNKNOWN.store(true, std::sync::atomic::Ordering::Release);
}

/// Clears `cpu_address_unknown` immediately for `tex_obj` (title asked via
/// `tex_cpu_address_of_q` / `tex_lock` / alias share / caller-supplied memory).
/// If any readback copy was previously elided and `tex_obj` is live, queues it
/// for a catch-up copy at the next submission boundary.
pub fn mark_cpu_address_known(tex_obj: usize) {
    if tex_obj == 0 || !ANY_ASKED_UNKNOWN.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let needs_resync = {
        let mut map = ASKED_STATE.write().unwrap_or_else(|e| e.into_inner());
        let Some(state) = map.get_mut(&tex_obj) else {
            return;
        };
        let resync = state.mark_known();
        if !state.unknown {
            map.remove(&tex_obj);
        }
        if map.is_empty() {
            ANY_ASKED_UNKNOWN.store(false, std::sync::atomic::Ordering::Release);
        }
        resync
    };
    if needs_resync {
        let kept_live = kept().by_resource.get(&tex_obj).cloned();
        if let Some(k) = kept_live
            && let Some(copy) = crate::resource::host_copy_made(tex_obj as crate::object::This)
        {
            let mut kepts = kept_mut();
            if !kepts.first.iter().any(|(f, _)| Arc::ptr_eq(f, &k)) {
                kepts.first.push((k, copy));
            }
        }
    }
}

fn asked_should_elide(tex_obj: usize, size: u64) -> bool {
    if !ANY_ASKED_UNKNOWN.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let mut map = ASKED_STATE.write().unwrap_or_else(|e| e.into_inner());
    let Some(state) = map.get_mut(&tex_obj) else {
        return false;
    };
    if !state.should_elide() {
        return false;
    }
    drop(map);
    let copies = ASKED_ELIDED_COPIES.fetch_add(1, Relaxed) + 1;
    let bytes = ASKED_ELIDED_BYTES.fetch_add(size, Relaxed) + size;
    if copies == 1 {
        tracing::info!(
            tex_obj,
            elided_copies = copies,
            elided_bytes = bytes,
            "copyback: asked readback elision active (first elided copy after 64-copy grace)"
        );
    }
    true
}

fn kept() -> std::sync::RwLockReadGuard<'static, Kepts> {
    KEPT.read().unwrap_or_else(|e| e.into_inner())
}

fn kept_mut() -> std::sync::RwLockWriteGuard<'static, Kepts> {
    KEPT.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Counts -----

const ASKED: usize = 0; // + Case
const AGAIN: usize = ASKED + CASES;
const MADE_BY: usize = AGAIN + 1; // + Case
const MADE_BYTES_BY: usize = MADE_BY + CASES; // + Case
const MADE: usize = MADE_BYTES_BY + CASES;
const MADE_BYTES: usize = MADE + 1;
const RELEASED: usize = MADE + 2;
const RELEASED_BYTES: usize = MADE + 3;
const REFUSED: usize = MADE + 4;
/// Premises, by case: the console's layout of a texture is plain with
/// level 0's rows at the buffer's pitch (the readers find texels at the
/// console's); the host texture is one subresource (only the first is
/// copied). And an item's row pitch below what the host's copy needs (the
/// block's rows are then at the host's pitch).
const PITCH_DIFFERS: usize = MADE + 5; // + Case
const MORE_PARTS: usize = PITCH_DIFFERS + CASES; // + Case
const ITEM_PITCH: usize = MORE_PARTS + CASES;
const COPIES_BY: usize = ITEM_PITCH + 1; // + Case
const COPY_BYTES_BY: usize = COPIES_BY + CASES; // + Case
const FIRST_COPIES: usize = COPY_BYTES_BY + CASES;
const RAN: usize = FIRST_COPIES + 1;
const LATENCY_FRAMES: usize = FIRST_COPIES + 2;
const LATENCY_MOST: usize = FIRST_COPIES + 3;
const NOT_RECORDED: usize = FIRST_COPIES + 4;
const ITEMS: usize = FIRST_COPIES + 5;
const ITEM_COPIES: usize = FIRST_COPIES + 6;
const ITEM_NOT_COPIED: usize = FIRST_COPIES + 7;
const ITEMS_FREED: usize = FIRST_COPIES + 8;
const WATER_FALLBACKS: usize = FIRST_COPIES + 9;
/// Textures written by an earlier part of a split submission, held for its
/// last part (`LARP_READBACKS_WHOLE`), and held textures taken at the last
/// part that its own lists did not write (`17-revive 08db89f` / ravana `f8b8c145`).
const HELD_FOR_LAST: usize = WATER_FALLBACKS + 1;
const TAKEN_AT_LAST: usize = WATER_FALLBACKS + 2;
/// The check's reads (diagnostics): judged (once a frame per buffer), by
/// case; before any copy had run; with a copy sent two frames ago or more
/// not yet run; at an address of no buffer.
#[cfg(feature = "diagnostics")]
const READS_BY: usize = TAKEN_AT_LAST + 1; // + Case
#[cfg(feature = "diagnostics")]
const READ_BEFORE_ANY: usize = READS_BY + CASES; // + Case
#[cfg(feature = "diagnostics")]
const READ_LATE: usize = READ_BEFORE_ANY + CASES; // + Case
#[cfg(feature = "diagnostics")]
const READ_NO_BUFFER: usize = READ_LATE + CASES;
#[cfg(feature = "diagnostics")]
const N: usize = READ_NO_BUFFER + 1;
#[cfg(not(feature = "diagnostics"))]
const N: usize = TAKEN_AT_LAST + 1;

/// `LARP_READBACKS_WHOLE=0` (or `off`/`false`/`no`) copies readback textures
/// behind each split part of a cut submission instead of deferring them to
/// the submission's last part; on by default (`ravana f8b8c145`, GPL-3.0-or-later).
pub(crate) fn whole_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_whole_enabled(std::env::var("LARP_READBACKS_WHOLE").ok().as_deref()))
}

fn parse_whole_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Readback textures written by earlier parts of a title submission split at
/// waits, held until the submission's last part runs so readback targets
/// (such as exposure or water targets) are never copied back half-written.
pub(crate) struct HoldBox<K, T> {
    pending: Mutex<Vec<(Arc<K>, T)>>,
}

impl<K, T> Default for HoldBox<K, T> {
    fn default() -> Self {
        Self { pending: Mutex::new(Vec::new()) }
    }
}

pub(crate) type Held = HoldBox<Kept, Arc<HostTexture>>;

pub(super) fn through(
    runs: &[&HostList],
    vb_meta: &[(usize, &crate::barriers::ResolvedPendingBarriers)],
    work: Vec<super::Back>,
) -> Vec<super::Back> {
    let mut parts: Vec<(Arc<Held>, bool)> = Vec::new();
    let mut push_hold = |held: Arc<Held>, last: bool| {
        match parts.iter_mut().find(|(known, _)| Arc::ptr_eq(known, &held)) {
            Some((_, known_last)) => *known_last |= last,
            None => parts.push((held, last)),
        }
    };
    let mut next_vb = 0usize;
    for (i, run) in runs.iter().enumerate() {
        while next_vb < vb_meta.len() && vb_meta[next_vb].0 == i {
            if let Some((ref held, last)) = vb_meta[next_vb].1.readback_hold {
                push_hold(Arc::clone(held), last);
            }
            next_vb += 1;
        }
        if let Some((held, last)) = run.readbacks_held() {
            push_hold(held, last);
        }
    }
    while next_vb < vb_meta.len() {
        if let Some((ref held, last)) = vb_meta[next_vb].1.readback_hold {
            push_hold(Arc::clone(held), last);
        }
        next_vb += 1;
    }
    if parts.is_empty() {
        return work;
    }
    let mut pairs: Vec<(Arc<Kept>, Arc<HostTexture>)> = work
        .into_iter()
        .map(|super::Back(k, copy, _, _)| (k, copy))
        .collect();
    through_parts(&parts, &mut pairs)
        .into_iter()
        .map(|(k, copy)| super::Back(k, copy, super::UNSENT, 0))
        .collect()
}

fn through_parts<K, T>(parts: &[(Arc<HoldBox<K, T>>, bool)], work: &mut Vec<(Arc<K>, T)>) -> Vec<(Arc<K>, T)> {
    let mut textures = std::mem::take(work);
    for (held, _) in parts.iter().filter(|(_, last)| *last) {
        let taken = std::mem::take(&mut *held.pending.lock().unwrap_or_else(|e| e.into_inner()));
        for item in taken {
            if !textures.iter().any(|(own, _)| Arc::ptr_eq(own, &item.0)) {
                add(TAKEN_AT_LAST, 1);
                textures.push(item);
            }
        }
    }
    let later = parts.iter().find(|(held, last)| {
        !*last && !parts.iter().any(|(other, done)| *done && Arc::ptr_eq(other, held))
    });
    let Some((held, _)) = later else {
        return textures;
    };
    let mut kept = held.pending.lock().unwrap_or_else(|e| e.into_inner());
    for item in textures {
        add(HELD_FOR_LAST, 1);
        match kept.iter().position(|(known, _)| Arc::ptr_eq(known, &item.0)) {
            Some(at) => kept[at] = item,
            None => kept.push(item),
        }
    }
    Vec::new()
}

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

// ----- A texture's buffer -----

/// The texture `resource` (its `ID3D12Resource`, ours) is read by the
/// title's CPU for `case`: the address of its buffer, made at the first
/// ask (the row pitch and rows of the host texture's one level in a copy).
/// `Err` says why there is none: the texture is no resource of ours,
/// depth or multisampled, at a handle, or has no host copy or buffer.
pub fn texture_buffer(resource: usize, case: Case) -> Result<usize, &'static str> {
    mark_cpu_address_known(resource);
    add(ASKED + case as usize, 1);
    if let Some(k) = kept().by_resource.get(&resource) {
        add(AGAIN, 1);
        return Ok(k.data);
    }
    let made = make_kept(resource, case);
    if made.is_err() {
        add(REFUSED, 1);
    }
    made
}

/// Only set A/B water targets may degrade to flat zeroed CPU water on readback
/// OOM (`16-darlinglucia 238fdfa`). Keeps the CPU allocation alive until
/// resource destruction, outside GPU copy and retirement lists.
pub fn water_target(resource: usize, width: u32, height: u32) -> usize {
    let why = match texture_buffer(resource, Case::WaterTarget) {
        Ok(address) => return address,
        Err(why) => why,
    };
    let this = resource as crate::object::This;
    let layout = crate::resource::is_resource(this)
        .then(|| crate::resource::texture_memory(this))
        .flatten()
        .and_then(|(_, desc)| crate::resource::texture_layout(&desc));
    let row = layout.as_ref().and_then(|texture| {
        let plane = &texture.planes.first()?.layout;
        Some((plane.mips.first()?.pitch, plane.desc.element_bytes))
    });
    let (pitch, bytes) = water_size(width, height, row);
    once!(why, width, height, pitch, bytes, "water target readback unavailable, using flat water");
    add(WATER_FALLBACKS, 1);
    let mut state = kept_mut();
    let block = state.water.entry(resource).or_default();
    if let Some(existing) = block.iter_mut().find(|v| v.len() >= bytes) {
        return existing.as_mut_ptr() as usize;
    }
    let mut zeros = vec![0u8; bytes];
    let address = zeros.as_mut_ptr() as usize;
    block.push(zeros);
    address
}

// Set A shallow-water GPU zero-clear (`W9C-8` / `37-legend f097f56`; after larp-dan via
// DelusionFix@1aa6a9f8 and DropItLikeItsHot@3cce948, GPL-3.0-or-later).
/// Resolves exactly the ten stock shallow-water readback target addresses still owned by
/// the water readback registry and queues one shared GPU zero-upload across all ten.
/// Controlled by `LARP_WATER_CLEAR` (default ON; `0`/`off`/`false`/`no` opts out).
pub fn clear_water_set(size: [u32; 2], pointers: [usize; 10]) -> Result<u64, &'static str> {
    if !crate::texevents::water_clear_enabled() {
        return Ok(0);
    }
    let resources = {
        let map = kept();
        let mut resources = [0; 10];
        for (i, &ptr) in pointers.iter().enumerate() {
            if ptr == 0 || pointers[..i].contains(&ptr) {
                return Err("null or duplicate water pointer");
            }
            resources[i] = *map
                .by_resource
                .iter()
                .find(|(_, k)| k.case == Case::WaterTarget && k.data == ptr)
                .ok_or("no matching water target")?
                .0;
        }
        resources
    };
    let mut hosts = Vec::with_capacity(resources.len());
    for r in resources {
        let host = crate::resource::host_copy_made(r as crate::object::This)
            .ok_or("water target has no live texture")?;
        if hosts.iter().any(|other| std::sync::Arc::ptr_eq(other, &host)) {
            return Err("duplicate water texture");
        }
        hosts.push(host);
    }
    crate::texevents::zero_water_set(size, hosts)
}

fn water_size(width: u32, height: u32, row: Option<(u32, u32)>) -> (usize, usize) {
    let (stride, element) = row.unwrap_or((width, 16));
    let align = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT as usize;
    let pitch = (width.max(stride).max(1) as usize * element.max(1) as usize).next_multiple_of(align);
    (pitch, pitch * height.max(1) as usize)
}

fn make_kept(resource: usize, case: Case) -> Result<usize, &'static str> {
    let this = resource as crate::object::This;
    if !crate::resource::is_resource(this) {
        return Err("the texture's resource object is not one of the layer's");
    }
    let Some((_, desc)) = crate::resource::texture_memory(this) else {
        return Err("the resource object is no texture, or one at a handle");
    };
    const DEPTH: u32 = 0x2;
    if desc.flags() & DEPTH != 0 || desc.samples() > 1 {
        return Err("a depth or multisampled texture");
    }
    // A host copy made before the ask may hold a write sent before it.
    let before = crate::resource::host_copy_made(this);
    let Some(copy) = before.clone().or_else(|| crate::resource::host_copy(this)) else {
        return Err("no host copy of the texture");
    };
    copy.mark_copyback_tracked();
    let host = crate::host::host().ok_or("no host")?;
    // SAFETY: a live texture.
    let d = unsafe { copy.texture.GetDesc() };
    let parts = u32::from(d.MipLevels).max(1)
        * if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    if parts > 1 {
        add(MORE_PARTS + case as usize, 1);
        once_by!(
            case,
            ?case,
            ?desc,
            parts,
            "a texture the card writes and the CPU reads has more than one subresource: its first alone is copied"
        );
    }
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut total = 0u64;
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            1,
            0,
            Some(&raw mut footprint),
            Some(&raw mut rows),
            None,
            Some(&raw mut total),
        )
    };
    if total == 0 || total == u64::MAX {
        return Err("no copyable footprint");
    }
    // Every row whole, the last's padding included: a reader may read the
    // last row at the row pitch.
    let total = total.max(
        u64::from(footprint.Footprint.RowPitch) * u64::from(rows) * u64::from(footprint.Footprint.Depth.max(1)),
    );
    // The readers find texels in the console's plain layout, rows at its
    // pitch of level 0: the buffer's rows must be at the same.
    let console = crate::resource::texture_layout(&desc).and_then(|texture| {
        let plane = texture.planes.first()?;
        let mip = plane.layout.mips.first()?;
        Some((plane.layout.desc.swizzle.0 == 0, u64::from(mip.pitch) * u64::from(plane.layout.desc.element_bytes)))
    });
    if console != Some((true, u64::from(footprint.Footprint.RowPitch))) {
        add(PITCH_DIFFERS + case as usize, 1);
        once_by!(
            case,
            ?case,
            ?desc,
            ?console,
            buffer = footprint.Footprint.RowPitch,
            "a texture the card writes and the CPU reads is not in the plain layout with rows at its buffer's pitch \
             (console: plain, row pitch): its readers find texels elsewhere than the console's"
        );
    }
    let expo = (case == Case::ReadMap
        && super::exposure::tracked()
        && super::exposure::is_target(d.Format.0, d.Width, d.Height, d.DepthOrArraySize))
    .then(|| {
        let ring = super::exposure::mode() != super::exposure::Mode::Off;
        let stride = total.next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
        tracing::info!(
            resource,
            format = d.Format.0,
            width = d.Width,
            height = d.Height,
            slots = if ring { super::exposure::RING } else { 1 },
            "exposure reads: read-Mapped texture tracked as exposure value target"
        );
        super::exposure::Expo::new(ring, stride, total as usize)
    });
    let bytes = match &expo {
        Some(_) if super::exposure::mode() != super::exposure::Mode::Off => {
            total.next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) * super::exposure::RING
        }
        _ => total,
    };
    let block = Block::make(bytes).ok_or("no read-back buffer")?;
    let followed = expo.is_some();
    let k = Arc::new(Kept {
        case,
        buffer: block.buffer,
        data: block.data,
        size: block.size,
        footprint,
        in_air: Mutex::default(),
        ran_sent: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        checked: AtomicU64::new(0),
        expo,
    });
    let data = k.data;
    {
        let mut kepts = kept_mut();
        if let Some(other) = kepts.by_resource.get(&resource) {
            // Asked for on two threads at once: the first made stands.
            let data = other.data;
            drop(kepts);
            release(Block { buffer: k.buffer.clone(), data: k.data, size: k.size });
            return Ok(data);
        }
        kepts.by_resource.insert(resource, k.clone());
        #[cfg(feature = "diagnostics")]
        kepts.by_data.insert(data, k.clone());
        if before.is_some() {
            kepts.first.push((k.clone(), copy));
        }
    }
    if followed {
        EXPOS.lock().unwrap_or_else(|e| e.into_inner()).push(k.clone());
    }
    add(MADE_BY + case as usize, 1);
    add(MADE_BYTES_BY + case as usize, total);
    tracing::debug!(
        resource,
        ?case,
        ?desc,
        bytes = total,
        row_pitch = footprint.Footprint.RowPitch,
        "readback buffers: made for a texture the card writes and the CPU reads"
    );
    Ok(data)
}

/// The title released `resource`: its buffer goes ([`release`]).
pub(crate) fn forget(resource: usize) {
    if ANY_ASKED_UNKNOWN.load(std::sync::atomic::Ordering::Acquire) {
        let mut map = ASKED_STATE.write().unwrap_or_else(|e| e.into_inner());
        map.remove(&resource);
        if map.is_empty() {
            ANY_ASKED_UNKNOWN.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    if EVER[WATER_FALLBACKS].load(Relaxed) != 0 && kept().water.contains_key(&resource) {
        kept_mut().water.remove(&resource);
    }
    if !kept().by_resource.contains_key(&resource) {
        return;
    }
    let k = {
        let mut kepts = kept_mut();
        let Some(k) = kepts.by_resource.remove(&resource) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        kepts.by_data.remove(&k.data);
        kepts.first.retain(|(f, _)| !Arc::ptr_eq(f, &k));
        k
    };
    if k.expo.is_some() {
        EXPOS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|live| !Arc::ptr_eq(live, &k));
    }
    release(Block { buffer: k.buffer.clone(), data: k.data, size: k.size });
}

/// Keeps initial `Case::ReadMap` requests for non-UAV render targets off
/// unrelated compute submissions (a compute list cannot transition
/// `RENDER_TARGET` or order the initial CPU read behind the target's next
/// graphics write — D3D12 ID 1334). Requests remain pending until a direct
/// submission or an actual writer of that target (`37-legend 9f29b1f6`,
/// GPL-3.0-or-later).
fn take_first<T>(
    pending: &mut Vec<T>,
    compute: bool,
    mut info: impl FnMut(&T) -> (Case, u32, bool),
) -> Vec<T> {
    if !compute || pending.is_empty() {
        return std::mem::take(pending);
    }
    let target = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
    let mut taken = Vec::new();
    let mut remain = Vec::new();
    for item in std::mem::take(pending) {
        let (case, flags, written) = info(&item);
        if written || case != Case::ReadMap || flags & (target | uav) != target {
            taken.push(item);
        } else {
            remain.push(item);
        }
    }
    *pending = remain;
    taken
}

/// The buffers to copy behind a submission of `runs`: of each texture the
/// runs' lists moved into a write state, and each asked for since the last
/// submission with a host copy already made (subject to [`take_first`]).
pub(super) fn written(
    runs: &[&HostList],
    vb_meta: &[(usize, &crate::barriers::ResolvedPendingBarriers)],
) -> Vec<super::Back> {
    let mut work: Vec<super::Back> = Vec::new();
    let any_first = {
        let kepts = kept();
        if kepts.by_resource.is_empty() {
            return work;
        }
        for run in runs {
            run.visit_wrote(|resource, copy| {
                if let Some(k) = kepts.by_resource.get(&resource)
                    && !asked_should_elide(resource, k.size)
                    && !work.iter().any(|super::Back(w, _, _, _)| Arc::ptr_eq(w, k))
                {
                    work.push(super::Back(k.clone(), copy.clone(), super::UNSENT, 0));
                }
            });
        }
        !kepts.first.is_empty()
    };
    if any_first {
        let compute = runs.last().is_some_and(|run| run.is_compute_list());
        let mut first = take_first(&mut kept_mut().first, compute, |(f, copy)| {
            (
                f.case,
                copy.flags(),
                work.iter().any(|super::Back(w, _, _, _)| Arc::ptr_eq(w, f)),
            )
        });
        first.retain(|(f, _)| !work.iter().any(|super::Back(w, _, _, _)| Arc::ptr_eq(w, f)));
        add(FIRST_COPIES, first.len() as u64);
        work.extend(
            first
                .into_iter()
                .map(|(k, copy)| super::Back(k, copy, super::UNSENT, 0)),
        );
    }
    through(runs, vb_meta, work)
}

/// Records the copies of `work` ([`written`]) into `list`: each host
/// texture's subresource 0 into its buffer. The textures are in the copy
/// source state (`super::behind`'s barriers).
pub(super) fn record(
    list: &ID3D12GraphicsCommandList,
    work: &mut [super::Back],
    number: u64,
) {
    for super::Back(k, copy, _, seq_out) in work {
        let mut footprint = k.footprint;
        let (seq, offset) = k.expo.as_ref().map_or((0, 0), |e| e.recorded(number));
        footprint.Offset += offset;
        *seq_out = seq;
        // SAFETY: an open list; the buffer and the texture are live.
        unsafe {
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&k.buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&copy.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
    }
}

/// The copies of `work` were recorded behind a submission sent in `frame`.
pub(super) fn sent(work: &mut [super::Back], frame: u64) {
    for super::Back(k, _, sent, _) in work {
        *sent = frame;
        add(COPIES_BY + k.case as usize, 1);
        add(COPY_BYTES_BY + k.case as usize, k.size);
        k.in_air.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame);
    }
}

/// The copies of `work` were not recorded (no list behind): each is owed
/// behind the next submission, while its texture lives.
pub(super) fn not_recorded(work: &[super::Back]) {
    add(NOT_RECORDED, work.len() as u64);
    let mut kepts = kept_mut();
    for super::Back(k, copy, _, _) in work {
        if kepts.by_resource.values().any(|live| Arc::ptr_eq(live, k)) && !kepts.first.iter().any(|(f, _)| Arc::ptr_eq(f, k)) {
            kepts.first.push((k.clone(), copy.clone()));
        }
    }
}

/// A copy sent in `frame` has run (its submission's lists have): counted,
/// nothing else to do.
pub(super) fn ran(k: &Kept, frame: u64, seq: u64) {
    if let Some(e) = &k.expo {
        e.ran(seq);
    }
    k.in_air.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
    k.ran_sent.store(frame + 1, Relaxed);
    let waited = crate::frame::current().saturating_sub(frame);
    add(RAN, 1);
    add(LATENCY_FRAMES, waited);
    EVER[LATENCY_MOST].fetch_max(waited, Relaxed);
}

pub(super) fn signalled(number: u64, queue: usize, fence: u64) {
    if !super::exposure::tracked() {
        return;
    }
    for k in EXPOS.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        if let Some(e) = &k.expo {
            e.signalled(number, queue, fence);
        }
    }
}

pub(super) fn read_map(resource: usize) -> Result<(usize, usize), &'static str> {
    let data = texture_buffer(resource, Case::ReadMap)?;
    if !super::exposure::tracked() {
        return Ok((data, data));
    }
    let k = kept().by_resource.get(&resource).cloned();
    match k.as_ref().and_then(|k| k.expo.as_ref().map(|e| (k, e))) {
        Some((k, e)) => Ok((k.data, e.read(k.data))),
        None => Ok((data, data)),
    }
}

// ----- An item's block -----

/// Whether texture `resource` is one the card writes, as an item's block
/// needs it: a resource object of ours with console memory (not at a
/// handle), neither depth nor multisampled, that the host renders to or
/// writes (a target or unordered access flag), or wrote by a copy or
/// resolve, and has a host copy. Any other (the title's loaded and mip
/// textures, at handles, which the layer's replacements of rows 32 and 35
/// give their images; the title's own fallback textures) is the title's.
pub fn card_written(resource: usize) -> bool {
    let this = resource as crate::object::This;
    if !crate::resource::is_resource(this) {
        return false;
    }
    let Some((_, desc)) = crate::resource::texture_memory(this) else {
        return false;
    };
    const DEPTH: u32 = 0x2;
    desc.flags() & DEPTH == 0
        && desc.samples() <= 1
        && (!crate::resource::title_fills(this) || crate::resource::host_wrote(this))
        && crate::resource::host_copy(this).is_some()
}

/// A block for an item over card-written texture `resource`
/// ([`card_written`]) of the title's level `level` and slice `slice`,
/// rows at the item's pitch `pitch`, at least `size` bytes: its address.
/// `Err` says why there is none.
pub fn item_block(resource: usize, level: u32, slice: u32, pitch: u32, size: u32) -> Result<usize, &'static str> {
    let this = resource as crate::object::This;
    let copy = crate::resource::host_copy(this).ok_or("no host copy of the texture")?;
    let host = crate::host::host().ok_or("no host")?;
    // SAFETY: a live texture.
    let d = unsafe { copy.texture.GetDesc() };
    let mips = u32::from(d.MipLevels).max(1);
    let subresource =
        if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { level } else { level + slice * mips };
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(&d, subresource, 1, 0, Some(&raw mut footprint), Some(&raw mut rows), None, None)
    };
    if footprint.Footprint.RowPitch == 0 || rows == 0 {
        return Err("no copyable footprint of the item's level");
    }
    // Rows in order at the item's pitch, which its getter reads with; a
    // pitch the host's copy cannot write is said, and the host's taken.
    if pitch >= footprint.Footprint.RowPitch && pitch.is_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) {
        footprint.Footprint.RowPitch = pitch;
    } else {
        add(ITEM_PITCH, 1);
        once!(pitch, host = footprint.Footprint.RowPitch, "a readback item's row pitch is not one the host's copy can write: its block's rows are at the host's");
    }
    let bytes = u64::from(footprint.Footprint.RowPitch) * u64::from(rows) * u64::from(footprint.Footprint.Depth.max(1));
    let block = Block::make(bytes.max(u64::from(size))).ok_or("no read-back buffer")?;
    let data = block.data;
    add(MADE_BY + Case::Item as usize, 1);
    add(MADE_BYTES_BY + Case::Item as usize, block.size);
    add(ITEMS, 1);
    kept_mut().items.insert(data, ItemBlock { block, resource, subresource, footprint, rows });
    Ok(data)
}

/// The title records its copy of an item's level at the item's
/// destination `block`, in title list `list`: the copy of the texture's
/// level into the block, recorded there (`crate::list::copy_into_block`).
/// False if `block` is no block of ours.
pub fn item_copy(list: usize, block: usize) -> bool {
    let found =
        kept().items.get(&block).map(|b| (b.block.buffer.clone(), b.resource, b.subresource, b.footprint, b.rows));
    let Some((buffer, resource, subresource, footprint, rows)) = found else {
        return false;
    };
    if crate::list::copy_into_block(list as crate::object::This, resource as crate::object::This, subresource, &buffer, footprint) {
        add(ITEM_COPIES, 1);
        add(COPIES_BY + Case::Item as usize, 1);
        add(COPY_BYTES_BY + Case::Item as usize, u64::from(footprint.Footprint.RowPitch) * u64::from(rows));
    } else {
        add(ITEM_NOT_COPIED, 1);
        once!(resource, "a readback item's copy into its block was not recorded");
    }
    true
}

/// The title frees an item's copy destination `block`: the block goes
/// ([`release`]). False if `block` is no block of ours.
pub fn item_free(block: usize) -> bool {
    let Some(b) = kept_mut().items.remove(&block) else {
        return false;
    };
    add(ITEMS_FREED, 1);
    release(b.block);
    true
}

/// Returns `(RowPitch, rows)` if `block` is a live layer-owned `ItemBlock`
/// (`01-vodka 0baee1c`).
pub fn item_pitch_and_rows(block: usize) -> Option<(u32, u32)> {
    if block == 0 {
        return None;
    }
    kept().items.get(&block).map(|b| (b.footprint.Footprint.RowPitch, b.rows))
}

// ----- The check (diagnostics) -----

/// The title reads the buffer at `address` (a reader's pointer: a
/// buffer's start): judged once a frame per buffer, as read before any
/// copy into it had run, or with a copy sent two frames ago or more not
/// yet run (the title's rules read two frames or more after the write).
#[cfg(feature = "diagnostics")]
pub(super) fn judge_read(address: usize) {
    if address == 0 {
        return;
    }
    let Some(k) = kept().by_data.get(&address).cloned() else {
        add(READ_NO_BUFFER, 1);
        return;
    };
    let frame = crate::frame::current();
    if k.checked.swap(frame + 1, Relaxed) == frame + 1 {
        return;
    }
    let case = k.case as usize;
    add(READS_BY + case, 1);
    if k.ran_sent.load(Relaxed) == 0 {
        add(READ_BEFORE_ANY + case, 1);
    }
    let oldest = k.in_air.lock().unwrap_or_else(|e| e.into_inner()).front().copied();
    if oldest.is_some_and(|sent| frame >= sent + 2) {
        add(READ_LATE + case, 1);
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `super::report`).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    let (now, now_bytes, by_case) = {
        let kepts = kept();
        let mut by_case = [0u64; CASES];
        for k in kepts.by_resource.values() {
            by_case[k.case as usize] += 1;
        }
        by_case[Case::Item as usize] = kepts.items.len() as u64;
        let bytes = kepts.by_resource.values().map(|k| k.size).sum::<u64>()
            + kepts.items.values().map(|b| b.block.size).sum::<u64>();
        (by_case.iter().sum::<u64>(), bytes, by_case)
    };
    let sum = |at: usize| (0..CASES).map(|c| ever[at + c]).sum::<u64>();
    tracing::debug!(
        "  readback buffers of textures the card writes and the CPU reads: now {now} ({:.2} MB): region maps {}, query \
         targets {}, water set targets {}, item blocks {}, read-Mapped textures {}; made since the start {} ({:.2} MB): \
         region maps {}, query targets {}, water set targets {}, item blocks {}, read-Mapped textures {}; released {} \
         ({:.2} MB); asked again {}, refused {}; asked by region views {}, the query step {}, water targets {}, read \
         Maps {}; premises: rows at another pitch than the console's {} (of read-Mapped textures {}), more than one \
         subresource {} (of read-Mapped textures {}), an item's pitch the host cannot write {}, flat water fallbacks {}",
        now_bytes as f64 / 1e6,
        by_case[0],
        by_case[1],
        by_case[2],
        by_case[3],
        by_case[4],
        ever[MADE],
        ever[MADE_BYTES] as f64 / 1e6,
        ever[MADE_BY],
        ever[MADE_BY + 1],
        ever[MADE_BY + 2],
        ever[MADE_BY + 3],
        ever[MADE_BY + 4],
        ever[RELEASED],
        ever[RELEASED_BYTES] as f64 / 1e6,
        ever[AGAIN],
        ever[REFUSED],
        ever[ASKED],
        ever[ASKED + 1],
        ever[ASKED + 2],
        ever[ASKED + 4],
        sum(PITCH_DIFFERS),
        ever[PITCH_DIFFERS + Case::ReadMap as usize],
        sum(MORE_PARTS),
        ever[MORE_PARTS + Case::ReadMap as usize],
        ever[ITEM_PITCH],
        ever[WATER_FALLBACKS],
    );
    let ran = d[RAN];
    tracing::debug!(
        "  readback buffers' copies per frame: region maps {:.1} ({:.2} MB), query targets {:.1} ({:.2} MB), water \
         set targets {:.1} ({:.2} MB), read-Mapped textures {:.1} ({:.3} MB), item blocks in the title's lists {:.2} \
         ({:.2} MB); of them first copies at an ask {:.2}; held for last part {:.2}, taken at last part {:.2}; not recorded (no list behind) {:.2}; run {:.1}, frames from \
         send to run mean {:.2} (most since the start {}); items given a block since the start {}, their copies {}, \
         not recorded {}, freed {}",
        per(COPIES_BY),
        mb(COPY_BYTES_BY),
        per(COPIES_BY + 1),
        mb(COPY_BYTES_BY + 1),
        per(COPIES_BY + 2),
        mb(COPY_BYTES_BY + 2),
        per(COPIES_BY + 4),
        mb(COPY_BYTES_BY + 4),
        per(COPIES_BY + 3),
        mb(COPY_BYTES_BY + 3),
        per(FIRST_COPIES),
        per(HELD_FOR_LAST),
        per(TAKEN_AT_LAST),
        per(NOT_RECORDED),
        per(RAN),
        if ran > 0 { d[LATENCY_FRAMES] as f64 / ran as f64 } else { 0.0 },
        ever[LATENCY_MOST],
        ever[ITEMS],
        ever[ITEM_COPIES],
        ever[ITEM_NOT_COPIED],
        ever[ITEMS_FREED],
    );
    tracing::debug!(
        "  readback buffers' reads checked per frame (the water samplers, the query step \
         and the read Maps; once a frame per buffer): region maps {:.1}, water set targets {:.1}, query targets \
         {:.1}, read-Mapped textures {:.1}; of them before any copy had run {:.2} / {:.2} / {:.2} / {:.2}, with a \
         copy sent two frames ago or more not yet run {:.2} / {:.2} / {:.2} / {:.2}; reads at no buffer {:.2}; \
         since the start before any copy {} / {} / {} / {}, with a late copy {} / {} / {} / {}",
        per(READS_BY),
        per(READS_BY + 2),
        per(READS_BY + 1),
        per(READS_BY + 4),
        per(READ_BEFORE_ANY),
        per(READ_BEFORE_ANY + 2),
        per(READ_BEFORE_ANY + 1),
        per(READ_BEFORE_ANY + 4),
        per(READ_LATE),
        per(READ_LATE + 2),
        per(READ_LATE + 1),
        per(READ_LATE + 4),
        per(READ_NO_BUFFER),
        ever[READ_BEFORE_ANY],
        ever[READ_BEFORE_ANY + 2],
        ever[READ_BEFORE_ANY + 1],
        ever[READ_BEFORE_ANY + 4],
        ever[READ_LATE],
        ever[READ_LATE + 2],
        ever[READ_LATE + 1],
        ever[READ_LATE + 4],
    );
    let (elided_copies, elided_bytes) = asked_elided_totals();
    tracing::debug!(
        "  readback buffers asked-elision: elided_copies {elided_copies}, elided_bytes {elided_bytes}"
    );
}

#[cfg(test)]
mod water_fallback_tests {
    use super::water_size;

    #[test]
    fn flat_water_covers_console_pitch_and_full_last_row() {
        assert_eq!(water_size(128, 64, Some((128, 2))), (256, 16384));
        assert_eq!(water_size(129, 3, Some((192, 4))), (768, 2304));
        assert_eq!(water_size(65, 2, Some((65, 4))), (512, 1024));
        assert_eq!(water_size(17, 4, None), (512, 2048));
    }

    #[test]
    fn item_pitch_and_rows_ignores_missing_blocks() {
        assert_eq!(super::item_pitch_and_rows(0), None);
        assert_eq!(super::item_pitch_and_rows(usize::MAX), None);
    }

    #[test]
    fn interleave_hold_parts_matches_submission_order() {
        use std::sync::Arc;
        let g1 = Arc::new(super::HoldBox::<u32, u32>::default());
        let g2 = Arc::new(super::HoldBox::<u32, u32>::default());
        let mut w1 = vec![(Arc::new(1u32), 10u32)];
        // Virtual barrier-only list holds `g1` with `last = false`.
        let out = super::through_parts(&[(Arc::clone(&g1), false)], &mut w1);
        assert!(out.is_empty());
        // Next submission has `g1` (`last = true`) on a barrier-only list followed by `g2` (`last = false`).
        let mut w2 = vec![(Arc::new(2u32), 20u32)];
        let out2 = super::through_parts(&[(Arc::clone(&g1), true), (Arc::clone(&g2), false)], &mut w2);
        assert!(out2.is_empty());
        let mut w3 = Vec::new();
        let out3 = super::through_parts(&[(Arc::clone(&g2), true)], &mut w3);
        let vals: Vec<u32> = out3.into_iter().map(|(_, v)| v).collect();
        assert!(vals.contains(&10) && vals.contains(&20));
    }

    #[test]
    fn unrelated_compute_keeps_first_read_of_render_target_for_direct() {
        use super::{Case, take_first};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };

        let target = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
        let read = (Case::ReadMap, target, false);
        let mut pending = vec![read];
        assert!(take_first(&mut pending, true, |x| *x).is_empty());
        assert_eq!(pending, [read]);
        assert_eq!(take_first(&mut pending, false, |x| *x), [read]);
        assert!(pending.is_empty());

        let mut others = vec![
            (Case::ReadMap, target, true),
            (Case::ReadMap, target | uav, false),
            (Case::ReadMap, uav, false),
            (Case::ReadMap, 0, false),
            (Case::RegionMap, target, false),
            (Case::QueryTarget, target, false),
            (Case::WaterTarget, target, false),
            (Case::Item, target, false),
        ];
        let expected = others.clone();
        others.insert(1, read);
        assert_eq!(take_first(&mut others, true, |x| *x), expected);
        assert_eq!(others, [read]);
        assert_eq!(take_first(&mut others, true, |x| (x.0, x.1, true)), [read]);
        assert!(others.is_empty());
    }

    #[test]
    fn asked_state_waits_64_copies_then_elides_and_resets_immediately_when_known() {
        use super::{ASKED_WARMUP_COPIES, AskedState, mark_cpu_address_known, mark_cpu_address_unknown, asked_should_elide, asked_elided_totals};

        // Default (address known) never elides.
        let mut known = AskedState::default();
        assert!(!known.should_elide());
        assert!(!known.elided_any);

        // Unknown texture keeps copying through copy 64, elides starting at copy 65.
        let mut st = AskedState::default();
        st.mark_unknown();
        for copy in 1..=ASKED_WARMUP_COPIES {
            assert!(!st.should_elide(), "copy {copy} must stay within warmup grace");
            assert!(!st.elided_any);
        }
        assert!(st.should_elide(), "copy 65 must elide");
        assert!(st.elided_any);
        assert!(st.should_elide(), "copy 66 must keep eliding");

        // Re-marking unknown while already unknown must not restart the grace window.
        st.mark_unknown();
        assert!(st.should_elide());

        // Knowing the CPU address clears immediately and requests a catch-up copy.
        assert!(st.mark_known());
        assert!(!st.unknown && !st.elided_any && st.copies_seen == 0);
        assert!(!st.should_elide());
        assert!(!st.mark_known(), "second known call does not re-request resync");

        // End-to-end public hook + Stage 0 counters (unique synthetic object ID).
        let tex_obj = 0xDEAD_BEEF_9401usize;
        mark_cpu_address_unknown(0); // zero ignored
        let (c0, b0) = asked_elided_totals();
        mark_cpu_address_unknown(tex_obj);
        for _ in 0..ASKED_WARMUP_COPIES {
            assert!(!asked_should_elide(tex_obj, 4096));
        }
        assert!(asked_should_elide(tex_obj, 4096));
        let (c1, b1) = asked_elided_totals();
        assert!(c1 >= c0 + 1);
        assert!(b1 >= b0 + 4096);
        mark_cpu_address_known(tex_obj);
        assert!(!asked_should_elide(tex_obj, 4096));
    }
}
