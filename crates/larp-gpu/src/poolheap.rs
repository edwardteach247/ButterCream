//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_HEAP_TIER_2, ID3D12Heap,
    ID3D12Resource,
};

/// Baked-in `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` for alias-pool heaps (`NS3-4.4`),
/// eliminating the recurring 44–123 ms single-frame `create_heap` zeroing stall.
/// Every placed resource in the alias pool is initialized by title writes,
/// clears, or copies before read.
#[inline(always)]
const fn poolheap_not_zeroed_flag() -> D3D12_HEAP_FLAGS {
    D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
}

/// Universal RenderGraph transient alias packing (baked ON;
/// `LARP_RG_TRANSIENT_ALIAS` retired in `NS3-4.4`). Lets `>=13 GiB` VRAM GPUs
/// benefit from alias-pool RT/UAV sharing while preserving `CREATE_NOT_ZEROED`,
/// `audit/a2` boot slabs, and `W18A-6` DLSS-RR `R8G8B8A8` G-buffer exclusion.
/// Respects explicit `LARP_ALIAS_SHARE` overrides when the user sets one.
fn parse_rg_transient_alias(alias_share_env: Option<&str>) -> bool {
    !alias_share_env.is_some_and(|raw| !raw.trim().is_empty())
}

#[inline]
pub(crate) fn rg_transient_alias_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let share = std::env::var("LARP_ALIAS_SHARE").ok();
        let on = parse_rg_transient_alias(share.as_deref());
        tracing::info!(
            on,
            "alias pool: universal RenderGraph transient alias packing (FN2-MEM.5)"
        );
        on
    })
}

/// Stage 0 counter: total alias VRAM bytes saved on the most recent poolheap layout.
static ALIAS_SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns MiB saved by alias-pool / RenderGraph transient-alias packing on the last layout.
#[inline]
pub(crate) fn poolheap_alias_saved_mib() -> u64 {
    ALIAS_SAVED_BYTES.load(Relaxed) >> 20
}

/// Preserves `W18A-6` (clean-room scoped): excludes `R8G8B8A8` G-buffer RT/UAV
/// textures at active render dimensions (`[rw..=rw+16, rh..=rh+16]`) from aliasing
/// whenever DLSS Ray Reconstruction is active and the card is not in `share_pool()`
/// VRAM-constrained mode.
#[inline]
pub(crate) fn is_dlss_rr_gbuffer_excluded_for(
    desc: &D3D12_RESOURCE_DESC,
    rr_active: bool,
    render_size: Option<[u32; 2]>,
    share_pool: bool,
) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
    };
    if !rr_active || share_pool || desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return false;
    }
    if !matches!(
        desc.Format,
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
    ) {
        return false;
    }
    match render_size {
        Some([rw, rh]) if rw > 0 && rh > 0 => {
            let w = desc.Width;
            let h = u64::from(desc.Height);
            let rw = u64::from(rw);
            let rh = u64::from(rh);
            (rw..=rw.saturating_add(16)).contains(&w) && (rh..=rh.saturating_add(16)).contains(&h)
        }
        _ => true,
    }
}

#[inline]
pub(crate) fn is_dlss_rr_gbuffer_excluded(desc: &D3D12_RESOURCE_DESC, rr_active: bool) -> bool {
    if !rr_active {
        return false;
    }
    let render_size = crate::dlss::live_sizes().map(|(r, _)| r);
    let share_pool = crate::cardmem::share_pool();
    is_dlss_rr_gbuffer_excluded_for(desc, rr_active, render_size, share_pool)
}

/// Stage 0 counter: `R8_UINT | R16_UINT` and `<=64 KiB` textures isolated from
/// incompatible shared alias alignments (`W20A-8`).
static UINT_SMALL_ISOLATED: AtomicU64 = AtomicU64::new(0);

/// Isolates `R8_UINT | R16_UINT` textures and `<=64 KiB` textures from incompatible
/// shared alias alignments (`W20A-8`).
#[inline]
pub(crate) fn is_uint_or_small_alias_isolated(desc: &D3D12_RESOURCE_DESC, bytes: u64) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R16_UINT};
    desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && (matches!(desc.Format, DXGI_FORMAT_R8_UINT | DXGI_FORMAT_R16_UINT) || bytes <= PAGE as u64)
}

/// Pure RenderGraph lifetime interval input (re-exported from `larp_vram`).
pub(crate) use larp_vram::{
    TransientAliasPlan as RgTransientAliasPlan, TransientInterval as RgTransientInterval,
};

/// Largest-first greedy interval colorer delegating to `larp_vram::TransientAliasPacker`.
#[allow(dead_code)]
pub(crate) fn pack_rg_transient_intervals(
    items: &[RgTransientInterval],
    rr_active: bool,
) -> RgTransientAliasPlan {
    larp_vram::TransientAliasPacker::new(PAGE as u64).pack(items, rr_active)
}

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// Placement counter under which this member was registered.
    placement: u64,
    /// Identity of the layout that assigned this object a place.
    layout: Option<u64>,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
    /// If this member is a single-plane depth+UAV texture, the host description
    /// of its colour twin (`crate::resource::one_plane_twin_desc`), placed in a
    /// sibling alias heap under the exact same physical-page sharing graph.
    twin: Option<D3D12_RESOURCE_DESC>,
}

impl Member {
    fn fits(&self, placement: u64, end: usize) -> bool {
        self.placement == placement && self.end <= end
    }

    fn is_buffer(&self) -> bool {
        self.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
    }
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    size: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// Per-host-copy liveness token (`47-clancy-larp a05a56c`): held by a placed
/// `HostTexture` AFTER its `ID3D12Resource` field so COM `Release()` runs before
/// decrementing the layout's `live_tokens` counter. While any token is alive,
/// replaced heaps from that layout are never `Evict()`-ed or reused as spares.
pub(crate) struct PlacementToken(Arc<AtomicU32>);

impl PlacementToken {
    fn of(live: &Arc<AtomicU32>) -> Self {
        live.fetch_add(1, Relaxed);
        Self(Arc::clone(live))
    }
}

impl Drop for PlacementToken {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// A reservation's layout.
struct Layout {
    id: u64,
    range: (usize, usize),
    /// Placement alone cannot distinguish layouts replaced after a cut.
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
    /// Separate alias heap for depth+UAV colour twins of pool members, packed
    /// using the exact same `shares` graph (so a twin never aliases its own
    /// depth texture, only twins whose parent depth textures share physical pages).
    /// Deferred until the first twin request under `LARP_LAZY_TWIN_HEAP` (default ON).
    twin_heap: Option<LazyTwin<ID3D12Heap>>,
    twin_places: HashMap<usize, (u64, u64, D3D12_RESOURCE_DESC)>,
    /// Live host copies holding a [`PlacementToken`] for heaps in this layout.
    live_tokens: Arc<AtomicU32>,
}

/// Lifecycle of a replaced layout or non-shared texture placement during slot sweeps.
enum Eviction {
    /// Shared-heap layout (`Evicted` handles zombie COM refs when `live_tokens == 0`).
    Shared,
    /// Non-shared textures whose placement still has live title texture objects.
    Owners(HashSet<usize>),
    /// All title objects for this placement are gone; next look begun now counts.
    Released,
    /// A sweep started while `Released`; retires once it completes.
    Looking,
    /// Final sweep completed.
    Handed,
}

/// A layout the title replaced: it placed the pool again, or freed the
/// reservation. Nothing is placed in its heaps any more (`02-larpcity #6070`).
struct Replaced {
    placement: u64,
    /// Held here so that a resource placed in one is known by it
    /// ([`heap_of`]): no other heap has its address meanwhile.
    heaps: Vec<ID3D12Heap>,
    /// Accumulated bytes of non-shared textures tagged for this placement
    /// ([`on_its_own`]); `None` for a shared-heap layout (`02-larpcity #1340`).
    own: Option<u64>,
    /// Shared per-host-copy token counter from the replaced [`Layout`].
    live_tokens: Arc<AtomicU32>,
    eviction: Eviction,
    /// The view slots that let go of a resource in them, the looks made
    /// for such slots, and when the next is due (`crate::host::now_ms`).
    slots: usize,
    looks: u64,
    fast_looks: u64,
    due: u64,
}

impl Replaced {
    /// Identifiers matched against [`place_of`] / [`heap_of`] during slot sweeps.
    fn names(&self) -> impl Iterator<Item = usize> + '_ {
        self.heaps.iter().map(raw).chain(self.own.map(|_| own_name(self.placement)))
    }
}

/// A replaced layout's end here ([`State::ended`], [`State::looked`]).
struct Ended {
    layout: Replaced,
    /// How many resources are still placed in its heaps.
    left: usize,
    /// Live host-copy tokens still held in the layer (`0` required for safe `Evict`).
    live_tokens: u32,
}

/// The looks made for the slots of a replaced layout, the second this long
/// after the first and each later one that much longer after the one before:
/// the last is 45 seconds after the first.
const LOOKS: u64 = 10;
const LOOK_AGAIN_MS: u64 = 1000;
/// Fast retry cadence when VRAM usage is at or above `cardmem::Figures::target`.
const LOOK_PRESSURE_MS: u64 = 200;
/// Caps fast-cadence polls (~5 s) before reverting to normal backoff so
/// `heap_of` retention stays bounded without burning `LOOKS` prematurely.
const MAX_FAST_LOOKS: u64 = 25;

/// Periodic duplicate-RT / stale-texture residency demotion policy
/// (`09-darner daa6ec58`, `NS3-8.2 #1`). Scans every `STALE_SCAN_EVERY` frames:
/// - Duplicate frame-sized RTs (`>= 8` active siblings at the same wide
///   non-square size touched within `600` frames) untouched for `>= 1200` frames
///   demote to `Priority::Minimum`.
/// - Other textures overlapped by a newer texture at the same guest span and
///   untouched for `>= 3600` frames demote to `Priority::Minimum`.
///
/// Activated live by `resource.rs` calling [`touch`] on pooled title texture
/// uses (throttled to once per [`STALE_TOUCH_STRIDE`] frames or immediately on
/// reuse of a demoted object, via non-blocking `STATE.try_lock()`).
const STALE_SCAN_EVERY: u64 = 600;
pub(crate) const STALE_RT_FRAMES: u64 = 1200;
const STALE_OTHER_FRAMES: u64 = 3600;
const STALE_LATELY_FRAMES: u64 = 600;
const STALE_PICTURES: usize = 8;
const STALE_MIN_WIDTH: u64 = 640;
/// Steady-state throttle for [`touch`] calls from `resource.rs`.
pub(crate) const STALE_TOUCH_STRIDE: u64 = 60;
static STALE_NEXT_SCAN: AtomicU64 = AtomicU64::new(STALE_SCAN_EVERY);
static STALE_DEMOTED_ENTRIES: AtomicU64 = AtomicU64::new(0);
static STALE_DEMOTED_RESIDENCY: AtomicU64 = AtomicU64::new(0);
static STALE_RESTORED: AtomicU64 = AtomicU64::new(0);

/// Outcome of [`touch`] for a pooled title texture object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StaleTouch {
    /// `STATE` was contended (`try_lock` missed); caller retries on next use.
    Busy,
    /// Object is not tracked in `StaleTracker`.
    Untracked,
    /// Object is active; `last_frame` updated when `now` advanced.
    Active,
    /// Object was previously demoted and is active again; caller restores
    /// residency priority (`Some(Critical|Elevated)`, or `None` for normal
    /// read-only textures) outside `poolheap::STATE`.
    Restored(Option<crate::residency::Priority>),
}

#[derive(Clone, Copy, Debug)]
struct StaleEntry {
    addr: usize,
    bytes: u64,
    width: u64,
    height: u32,
    is_rt: bool,
    is_uav: bool,
    last_frame: u64,
    demoted: bool,
}

#[derive(Default)]
struct StaleTracker {
    entries: HashMap<usize, StaleEntry>,
    last_scan: u64,
    touch_active: bool,
}

impl StaleTracker {
    fn record_member(&mut self, object: usize, addr: usize, end: usize, desc: &D3D12_RESOURCE_DESC, now: u64) {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let is_rt = (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0;
        let is_uav = (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).0 != 0;
        self.entries.insert(
            object,
            StaleEntry {
                addr,
                bytes: end.saturating_sub(addr) as u64,
                width: desc.Width,
                height: desc.Height,
                is_rt,
                is_uav,
                last_frame: now,
                demoted: false,
            },
        );
    }

    fn remove(&mut self, object: usize) {
        self.entries.remove(&object);
    }

    fn scan_due(&self, now: u64) -> bool {
        now >= self.last_scan.saturating_add(STALE_SCAN_EVERY)
    }

    /// Scans for stale entries when due (`>= last_scan + 600`), returning
    /// object IDs newly marked `demoted`. Refuses to demote while
    /// `touch_active` is `false` so live boot-created RTs are never downgraded.
    fn scan(&mut self, now: u64) -> Vec<usize> {
        if !self.scan_due(now) {
            return Vec::new();
        }
        self.last_scan = now;
        if !self.touch_active {
            return Vec::new();
        }
        let mut frame_sizes: Vec<((u64, u32), usize)> = Vec::new();
        for e in self.entries.values() {
            if !e.is_rt || e.width < STALE_MIN_WIDTH || e.width == u64::from(e.height) {
                continue;
            }
            if now.saturating_sub(e.last_frame) > STALE_LATELY_FRAMES {
                continue;
            }
            let sz = (e.width, e.height);
            if let Some((_, n)) = frame_sizes.iter_mut().find(|(k, _)| *k == sz) {
                *n += 1;
            } else {
                frame_sizes.push((sz, 1));
            }
        }
        let is_frame_picture = |e: &StaleEntry| {
            e.is_rt
                && e.width >= STALE_MIN_WIDTH
                && e.width != u64::from(e.height)
                && frame_sizes.iter().any(|&(sz, n)| sz == (e.width, e.height) && n >= STALE_PICTURES)
        };
        let snapshot: Vec<(usize, StaleEntry)> = self.entries.iter().map(|(&obj, &e)| (obj, e)).collect();
        let mut demote = Vec::new();
        for (obj, e) in &snapshot {
            if e.demoted {
                continue;
            }
            let age = now.saturating_sub(e.last_frame);
            let dup_rt = age >= STALE_RT_FRAMES && is_frame_picture(e);
            let overlapped_old = age >= STALE_OTHER_FRAMES
                && e.addr != 0
                && e.bytes != 0
                && snapshot.iter().any(|(o_obj, o)| {
                    o_obj != obj
                        && o.last_frame > e.last_frame
                        && o.addr != 0
                        && o.bytes != 0
                        && o.addr < e.addr.saturating_add(e.bytes as usize)
                        && e.addr < o.addr.saturating_add(o.bytes as usize)
                });
            if dup_rt || overlapped_old {
                if let Some(slot) = self.entries.get_mut(obj) {
                    slot.demoted = true;
                    demote.push(*obj);
                }
            }
        }
        demote
    }

    /// Marks `object` used at `now`; if it was demoted, clears the flag and
    /// returns [`StaleTouch::Restored`] with the priority tier to restore on
    /// its backing committed resource (if any). Leaves `touch_active` unchanged
    /// when `object` is not tracked.
    fn touch(&mut self, object: usize, now: u64) -> StaleTouch {
        let Some(entry) = self.entries.get_mut(&object) else {
            return StaleTouch::Untracked;
        };
        self.touch_active = true;
        if now > entry.last_frame {
            entry.last_frame = now;
        }
        if !entry.demoted {
            return StaleTouch::Active;
        }
        entry.demoted = false;
        if entry.is_rt {
            StaleTouch::Restored(Some(crate::residency::Priority::Critical))
        } else if entry.is_uav {
            StaleTouch::Restored(Some(crate::residency::Priority::Elevated))
        } else {
            StaleTouch::Restored(None)
        }
    }
}

/// Non-blocking production touch hook for `StaleTracker` (`09-darner daa6ec58`).
/// Called from `resource.rs` at most once per [`STALE_TOUCH_STRIDE`] frames (or
/// immediately when a demoted texture is reused) using `STATE.try_lock()` so
/// hot barrier/draw threads never block behind layout creation. Never calls
/// D3D12 COM methods while holding `STATE`; callers restore residency priority
/// outside the lock when [`StaleTouch::Restored`] is returned.
pub(crate) fn touch(object: usize, now: u64) -> StaleTouch {
    if object == 0 {
        return StaleTouch::Untracked;
    }
    let mut g = match STATE.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::WouldBlock) => return StaleTouch::Busy,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
    };
    let Some(s) = g.as_mut() else {
        return StaleTouch::Untracked;
    };
    s.stale.touch(object, now)
}

/// Records a restored stale-demoted texture and returns the running total.
pub(crate) fn note_stale_restored() -> u64 {
    STALE_RESTORED.fetch_add(1, Relaxed) + 1
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    /// Live title texture objects registered in the pool (`object -> (address, placement)`),
    /// retained until [`gone`] so late host copies use their object's registration placement
    /// and replaced non-shared placements stay tracked until their last owner dies.
    objects: HashMap<usize, (usize, u64)>,
    layouts: Vec<Layout>,
    /// Placements with non-shared textures holding memory of their own ([`on_its_own`]),
    /// mapped to accumulated bytes.
    own: BTreeMap<u64, u64>,
    replaced: Vec<Replaced>,
    /// Displaced/retired laid-out objects still awaiting `Drop` (`(object, address) -> is_buffer`).
    /// Holds no heap, view, or COM resource references (`01-vodka 658fe2e`).
    late: HashMap<(usize, usize), bool>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
    /// Metadata-only stale-RT / overlapped-texture demotion state (`09-darner daa6ec58`).
    stale: StaleTracker,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

impl State {
    fn add_member(&mut self, address: usize, member: Member) {
        self.add_member_at(address, member, crate::frame::current());
    }

    fn add_member_at(&mut self, address: usize, member: Member, now: u64) {
        if !member.is_buffer() {
            self.objects.insert(member.object, (address, member.placement));
            self.stale.record_member(member.object, address, member.end, &member.desc, now);
        }
        if let Some(old) = self.members.insert(address, member)
            && old.layout.is_some()
        {
            self.late.insert((old.object, address), old.is_buffer());
        }
    }

    fn remove_member(&mut self, object: usize, address: usize) -> bool {
        let mut removed = false;
        let mut wake = false;
        self.stale.remove(object);
        if self.objects.get(&object).is_some_and(|&(a, _)| a == address)
            && let Some((_, placement)) = self.objects.remove(&object)
        {
            removed = true;
            for r in &mut self.replaced {
                if r.placement == placement
                    && let Eviction::Owners(ref mut owners) = r.eviction
                {
                    owners.remove(&object);
                    if owners.is_empty() {
                        r.eviction = Eviction::Released;
                        r.due = 0;
                        wake = true;
                    }
                }
            }
        }
        if self.late.remove(&(object, address)).is_some() {
            removed = true;
        }
        if self.members.get(&address).is_some_and(|m| m.object == object) {
            self.members.remove(&address);
            removed = true;
        }
        if wake {
            self.publish();
        }
        removed
    }

    fn publish_layout(&mut self, layout: Layout) {
        for &address in layout.places.keys().chain(layout.twin_places.keys()) {
            if let Some(member) = self.members.get_mut(&address) {
                member.layout = Some(layout.id);
            }
        }
        self.layouts.push(layout);
        self.publish();
    }

    /// The layouts of placements before `placement`, and of reservations
    /// not in `live`, are replaced. Returns replaced heaps to demote to
    /// `Priority::Minimum` outside `STATE` lock (`03-gimzzy 70206f3`).
    fn replace(&mut self, placement: u64, live: &[(usize, usize)]) -> Vec<ID3D12Heap> {
        let mut demote = Vec::new();
        for l in self.layouts.extract_if(.., |l| l.placement != placement || !live.contains(&l.range)) {
            for &address in l.places.keys().chain(l.twin_places.keys()) {
                if self.members.get(&address).is_some_and(|m| m.layout == Some(l.id))
                    && let Some(old) = self.members.remove(&address)
                {
                    self.late.insert((old.object, address), old.is_buffer());
                }
            }
            let mut heaps = l.heaps;
            if let Some(twin_heap) = l.twin_heap.and_then(LazyTwin::take_ready) {
                heaps.push(twin_heap);
            }
            demote.extend(heaps.iter().cloned());
            self.replaced.push(Replaced {
                placement: l.placement,
                heaps,
                own: None,
                live_tokens: l.live_tokens,
                eviction: Eviction::Shared,
                slots: 0,
                looks: 0,
                fast_looks: 0,
                due: 0,
            });
        }
        let since = self.own.split_off(&placement);
        for (old_placement, bytes) in std::mem::replace(&mut self.own, since) {
            let owners: HashSet<usize> = self
                .objects
                .iter()
                .filter_map(|(&object, &(_, p))| (p == old_placement).then_some(object))
                .collect();
            // Nothing to evict: textures drop once their last descriptor holder clears.
            // Any sweep already in flight began before these textures arrived, so a fresh
            // sweep starting after this call is required.
            let eviction = if owners.is_empty() {
                Eviction::Released
            } else {
                Eviction::Owners(owners)
            };
            if let Some(r) = self
                .replaced
                .iter_mut()
                .find(|r| r.placement == old_placement && r.own.is_some())
            {
                r.own = r.own.map(|before| before.saturating_add(bytes));
                r.looks = 0;
                r.fast_looks = 0;
                r.due = 0;
                r.eviction = eviction;
                continue;
            }
            self.replaced.push(Replaced {
                placement: old_placement,
                heaps: Vec::new(),
                own: Some(bytes),
                live_tokens: Arc::new(AtomicU32::new(0)),
                eviction,
                slots: 0,
                looks: 0,
                fast_looks: 0,
                due: 0,
            });
        }
        self.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        demote
    }

    fn take_due_names(&mut self, now: u64) -> Vec<usize> {
        let mut names = Vec::new();
        for r in &mut self.replaced {
            if r.due <= now {
                if matches!(r.eviction, Eviction::Released) {
                    r.eviction = Eviction::Looking;
                }
                names.extend(r.names());
            }
        }
        names
    }

    /// Takes the replaced layouts with nothing placed in their heaps
    /// (`left`: how many resources are).
    fn ended(&mut self, left: impl Fn(&Replaced) -> usize) -> Vec<Ended> {
        self.replaced
            .extract_if(.., |r| left(r) == 0 && r.live_tokens.load(Ordering::Acquire) == 0)
            .map(|layout| Ended { layout, left: 0, live_tokens: 0 })
            .collect()
    }

    /// The slots of replaced layouts were looked for at time `now`, and
    /// `slots` of them let go of resources in a layout's heaps (`None`: that
    /// layout was not looked for). Takes the ones with nothing placed in
    /// their heaps now, and those looked for [`LOOKS`] times.
    fn looked(
        &mut self,
        now: u64,
        slots: impl Fn(&Replaced) -> Option<usize>,
        left: impl Fn(&Replaced) -> usize,
    ) -> Vec<Ended> {
        let over_target = crate::cardmem::cached_figures()
            .is_some_and(|f| f.budget != 0 && f.used >= f.target());
        self.looked_with_pressure(now, over_target, slots, left)
    }

    fn looked_with_pressure(
        &mut self,
        now: u64,
        over_target: bool,
        slots: impl Fn(&Replaced) -> Option<usize>,
        left: impl Fn(&Replaced) -> usize,
    ) -> Vec<Ended> {
        for r in &mut self.replaced {
            if let Some(slots) = slots(r) {
                r.slots += slots;
                if over_target && r.fast_looks < MAX_FAST_LOOKS {
                    r.fast_looks += 1;
                    r.due = now + LOOK_PRESSURE_MS;
                } else {
                    r.looks += 1;
                    r.due = now + LOOK_AGAIN_MS * r.looks;
                }
                match r.eviction {
                    Eviction::Looking => r.eviction = Eviction::Handed,
                    // Released (or re-tagged) while this sweep was in flight; re-sweep now.
                    Eviction::Released => r.due = 0,
                    Eviction::Shared | Eviction::Owners(_) | Eviction::Handed => {}
                }
            }
        }
        let mut ended = self.ended(&left);
        ended.extend(self.replaced.extract_if(.., |r| r.looks >= LOOKS).map(|layout| {
            let live_tokens = layout.live_tokens.load(Ordering::Acquire);
            Ended { left: left(&layout), live_tokens, layout }
        }));
        ended
    }

    /// Tells [`replaced_due`] what there is to look at.
    fn publish(&self) {
        let oldest = self
            .layouts
            .iter()
            .map(|l| l.placement)
            .chain(self.own.keys().copied())
            .min();
        OLDEST.store(oldest.unwrap_or(u64::MAX), Relaxed);
        DUE.store(self.replaced.iter().map(|r| r.due).min().unwrap_or(u64::MAX), Relaxed);
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The earliest placement a layout stands for, and when the next look for
/// the slots of a replaced one is due (`u64::MAX`: none): what
/// [`replaced_due`] goes by without the lock.
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);
static DUE: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_POOL_GEN: AtomicU64 = AtomicU64::new(0);

/// Frame-reset old alias-pool orphan reclamation (`03-gimzzy 70206f3`, GPL-3.0-or-later):
/// 60 frames after the title gives back an alias-pool reservation, drop host copies
/// still sitting in that dead pool (`LARP_OLD_POOL=0` disables); at 300 frames, log
/// any resources still holding old pool heaps.
const OLD_EMPTY: u64 = 60;
const OLD_LOOK: u64 = 300;
static OLD: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());
static OLD_SINCE: AtomicU64 = AtomicU64::new(0);
static OLD_EMPTIED: AtomicBool = AtomicBool::new(false);
static ALIVE_ID: AtomicU64 = AtomicU64::new(1);
static ALIVE: Mutex<BTreeMap<u64, (u64, String)>> = Mutex::new(BTreeMap::new());

/// Exact `(heap_raw, start, end)` placement spans of live `poolheap`-placed
/// `ID3D12Resource`s for zero-COM-call exact-overlap alias clear batching
/// (`barriers.rs`, GH #7). Keyed by raw COM pointer with `watch_id` for
/// ABA-safe cleanup in [`destroyed`].
#[derive(Default)]
struct SpanTable {
    /// `res_raw -> (watch_id, heap_raw, start, end)`
    by_res: crate::host::FastMap<usize, (u64, usize, u64, u64)>,
    /// `watch_id -> res_raw`
    by_id: crate::host::FastMap<u64, usize>,
}

impl SpanTable {
    fn insert(&mut self, id: u64, res_raw: usize, heap_raw: usize, start: u64, size: u64) {
        if res_raw == 0 || heap_raw == 0 || size == 0 {
            return;
        }
        let end = start.saturating_add(size);
        if let Some((old_id, ..)) = self.by_res.insert(res_raw, (id, heap_raw, start, end))
            && old_id != id
        {
            self.by_id.remove(&old_id);
        }
        self.by_id.insert(id, res_raw);
    }

    fn remove_by_id(&mut self, id: u64) {
        if let Some(res_raw) = self.by_id.remove(&id)
            && self.by_res.get(&res_raw).is_some_and(|e| e.0 == id)
        {
            self.by_res.remove(&res_raw);
        }
    }

    #[inline]
    fn lookup(&self, res_raw: usize) -> Option<(usize, u64, u64)> {
        self.by_res.get(&res_raw).map(|&(_, heap_raw, start, end)| (heap_raw, start, end))
    }
}

static PLACED_SPANS: RwLock<Option<SpanTable>> = RwLock::new(None);

thread_local! {
    /// Pending `(heap_raw, offset, size)` returned by `texture`/`buffer`/`twin`/
    /// `shared_depth::*` on this thread, consumed by the immediately following
    /// `hold(resource, heap)` call when `heap_raw` matches (or cleared by `refused`).
    static LAST_PLACED: Cell<Option<(usize, u64, u64)>> = const { Cell::new(None) };
}

#[inline]
fn record_last_placed(heap: &ID3D12Heap, offset: u64, size: u64) {
    LAST_PLACED.set(Some((raw(heap), offset, size)));
}

#[inline]
fn clear_last_placed() {
    LAST_PLACED.set(None);
}

#[inline]
fn take_last_placed_for(heap_raw: usize) -> Option<(usize, u64, u64)> {
    LAST_PLACED.take().filter(|&(h, _, size)| h == heap_raw && size > 0)
}

/// Returns the exact `(heap_raw, start, end)` byte span of a live
/// `poolheap`-placed resource without issuing any D3D12 COM calls (`GetPrivateData`).
/// Returns `None` for non-pooled or untracked resources (callers fall back conservatively).
pub(crate) fn span_of(resource: &ID3D12Resource) -> Option<(usize, u64, u64)> {
    let res_raw = windows::core::Interface::as_raw(resource) as usize;
    if res_raw == 0 {
        return None;
    }
    let g = PLACED_SPANS.read().unwrap_or_else(|e| e.into_inner());
    g.as_ref()?.lookup(res_raw)
}

/// Batch lookup of exact `(heap_raw, start, end)` placement spans under a single
/// `PLACED_SPANS.read()` lock acquisition (zero D3D12 COM calls).
pub(crate) fn spans_of_raw_into(res_raws: &[usize], out: &mut Vec<Option<(usize, u64, u64)>>) {
    out.clear();
    if res_raws.is_empty() {
        return;
    }
    let g = PLACED_SPANS.read().unwrap_or_else(|e| e.into_inner());
    match g.as_ref() {
        Some(table) => {
            out.reserve(res_raws.len());
            for &r in res_raws {
                out.push(if r == 0 { None } else { table.lookup(r) });
            }
        }
        None => out.resize(res_raws.len(), None),
    }
}

/// V3-1.1.3: 128 MiB alias-heap slab size (`LARP_POOLHEAP_SLAB_MB`, `0` disables slabbing).
/// Splitting the 1.03-1.51 GiB alias heap into connected-component 128 MiB slabs backed by
/// asynchronously boot-preallocated `ID3D12Heap`s eliminates the `83-122 ms` mid-frame
/// `create_heap` stall completely.
const DEFAULT_SLAB_BYTES: u64 = 128 << 20;
const DEFAULT_SLAB_BYTES_ULTRA_LOW_VRAM: u64 = 64 << 20;
const DEFAULT_ALIAS_HEAP_MAX_MB: u64 = 512;
const DEFAULT_ALIAS_HEAP_MAX_MB_10G_OR_LESS: u64 = 64;
const ALIAS_HEAP_10G_BUDGET_BYTES: u64 = 10_240 << 20;
const BOOT_SLAB_ALIGN: u64 = 4 << 20;

fn local_vram_budget() -> u64 {
    crate::cardmem::cached_figures()
        .or_else(crate::cardmem::figures)
        .map_or(0, |f| f.budget)
}

fn is_ultra_low_vram() -> bool {
    crate::texheap::is_ultra_low_vram_budget(local_vram_budget())
}

/// True when DXGI reports a non-zero local budget that should cap the default alias-heap
/// slab max to `64 MiB` (`NS3-8.2` `S-09`, Bucket 3 HW-tier gate):
/// - `<= 4.5 GiB` (`ultra_low_vram`, e.g. `GTX 970M` `3 GB`): always `64 MiB`.
/// - `<= 10 GiB` with native mesh shaders (e.g. `RTX 5060 Ti` / `Laptop-5060` `8 GB`): `64 MiB`
///   (`+5.2%` Avg / `-56.5% >=100ms` / `-253 MiB` drv_max on Blackwell `4K PW`).
/// - Legacy non-mesh `> 4.5 GiB` (e.g. Pascal `GTX 1080` `8 GB`): stays `128 MiB` (`+4.9%`
///   `explosion_chaos`, `0` VRAM savings from `64 MiB` splitting).
#[inline]
const fn is_alias_heap_capped_vram_budget(budget: u64, mesh_shaders: bool) -> bool {
    if budget == 0 {
        return false;
    }
    if crate::texheap::is_ultra_low_vram_budget(budget) {
        return true;
    }
    mesh_shaders && budget <= ALIAS_HEAP_10G_BUDGET_BYTES
}

/// Resolves the maximum placed alias-pool heap size (`LARP_ALIAS_HEAP_MAX_MB`,
/// default `64 MiB` for `ultra_low_vram` and native-mesh `<= 10 GiB` local VRAM budgets
/// and `512 MiB` otherwise, `0` disables the extra cap — `60-vodka-rdna c020da7`, `W16C-3`, `S-09`).
fn alias_heap_max_bytes_for(raw: Option<&str>, budget: u64, mesh_shaders: bool) -> u64 {
    match raw.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(0) => 0,
        Some(mb) => mb.clamp(32, 4096) << 20,
        None if is_alias_heap_capped_vram_budget(budget, mesh_shaders) => {
            DEFAULT_ALIAS_HEAP_MAX_MB_10G_OR_LESS << 20
        }
        None => DEFAULT_ALIAS_HEAP_MAX_MB << 20,
    }
}

fn effective_slab_bytes_for(
    slab_raw: Option<&str>,
    max_raw: Option<&str>,
    ultra_low_vram: bool,
    budget: u64,
    mesh_shaders: bool,
) -> u64 {
    let default_slab = if ultra_low_vram {
        DEFAULT_SLAB_BYTES_ULTRA_LOW_VRAM
    } else {
        DEFAULT_SLAB_BYTES
    };
    let slab = match slab_raw.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(0) => 0,
        Some(mb) => mb.clamp(32, 512) << 20,
        None => default_slab,
    };
    let max_bytes = alias_heap_max_bytes_for(max_raw, budget, mesh_shaders);
    match (slab, max_bytes) {
        (0, 0) => 0,
        (0, m) => m,
        (s, 0) => s,
        (s, m) => s.min(m),
    }
}

fn prewarm_count_for(
    env_raw: Option<&str>,
    low_vram: bool,
    mid_or_low_vram: bool,
    ultra_low_vram: bool,
) -> usize {
    match env_raw.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.min(12),
        None if ultra_low_vram => 0,
        None => effective_prewarm_slab_count(None, low_vram, mid_or_low_vram),
    }
}

fn slab_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&b) = BYTES.get() {
        return b;
    }
    let slab_raw = std::env::var("LARP_POOLHEAP_SLAB_MB").ok();
    let max_raw = std::env::var("LARP_ALIAS_HEAP_MAX_MB").ok();
    let budget = local_vram_budget();
    let ultra_low_vram = crate::texheap::is_ultra_low_vram_budget(budget);
    let mesh_known = crate::hostcaps::mesh_shaders_if_known();
    let mesh_shaders = mesh_known.unwrap_or(false);
    let bytes = effective_slab_bytes_for(
        slab_raw.as_deref(),
        max_raw.as_deref(),
        ultra_low_vram,
        budget,
        mesh_shaders,
    );
    let budget_ready = slab_raw.is_some()
        || max_raw.is_some()
        || (crate::cardmem::tier_budget_ready() && mesh_known.is_some());
    if !budget_ready {
        return bytes;
    }
    *BYTES.get_or_init(|| {
        tracing::info!(
            slab_mb = bytes >> 20,
            budget_mb = budget >> 20,
            ultra_low_vram,
            mesh_shaders,
            "alias pool: max placed heap split size (LARP_POOLHEAP_SLAB_MB / LARP_ALIAS_HEAP_MAX_MB)"
        );
        bytes
    })
}

struct SendHeap(ID3D12Heap);
// SAFETY: `ID3D12Heap` is free-threaded per D3D12 spec.
unsafe impl Send for SendHeap {}

/// Low-priority off-thread `ID3D12Heap` deallocator (`WL-A09`, `09-darner e2781bed`
/// clean-room): serializes cold/normal heap COM releases off foreground/poolheap
/// threads with `<= 2 ms` cooperative pauses so D3D12's kernel memory lock is
/// yielded to frame/allocation threads. Bypasses immediately to synchronous drop
/// whenever VRAM/commit is tight, during OOM reclaim (`trim_recycled_slabs_try`),
/// or at shutdown so `NS3-9.4` retry-flush stays deterministic.
mod heap_dropper {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex, Once};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use windows::Win32::Graphics::Direct3D12::ID3D12Heap;

    use super::SendHeap;

    /// Queue depth beyond which cooperative pauses drop to `0` while VRAM is tight.
    pub(super) const MANY_PENDING: usize = 32;
    /// Upper bound on cooperative pause between sequential heap drops (`2 ms`).
    pub(super) const COOP_PAUSE_MAX: Duration = Duration::from_millis(2);

    /// Cooperative pause after dropping one heap so foreground driver calls can
    /// enter the kernel memory lock between sequential deallocations.
    #[inline]
    pub(super) fn coop_pause(took: Duration, waiting: usize, tight: bool) -> Duration {
        if waiting == 0 || (tight && waiting > MANY_PENDING) {
            Duration::ZERO
        } else {
            took.min(COOP_PAUSE_MAX)
        }
    }

    /// Returns `true` when heap drops must bypass the async worker and execute
    /// synchronously on the caller (tight VRAM/commit, active OOM reclaim,
    /// shutdown, or no live background worker).
    #[inline]
    pub(super) const fn should_drop_synchronously(
        tight_vram: bool,
        oom_reclaiming: bool,
        shutting_down: bool,
        worker_running: bool,
    ) -> bool {
        tight_vram || oom_reclaiming || shutting_down || !worker_running
    }

    struct QueueState<H> {
        pending: VecDeque<H>,
        worker_alive: bool,
        closed: bool,
    }

    impl<H> QueueState<H> {
        const fn new() -> Self {
            Self {
                pending: VecDeque::new(),
                worker_alive: false,
                closed: false,
            }
        }
    }

    pub(super) struct OomBypassGuard<'a>(&'a AtomicUsize);

    impl Drop for OomBypassGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    pub(super) struct Dropper<H: Send + 'static> {
        queue: Mutex<QueueState<H>>,
        cv: Condvar,
        shutting_down: AtomicBool,
        oom_bypass: AtomicUsize,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    impl<H: Send + 'static> Dropper<H> {
        pub(super) const fn new() -> Self {
            Self {
                queue: Mutex::new(QueueState::new()),
                cv: Condvar::new(),
                shutting_down: AtomicBool::new(false),
                oom_bypass: AtomicUsize::new(0),
                worker: Mutex::new(None),
            }
        }

        pub(super) fn enter_oom_bypass_for(&self) -> OomBypassGuard<'_> {
            self.oom_bypass.fetch_add(1, Ordering::AcqRel);
            OomBypassGuard(&self.oom_bypass)
        }

        pub(super) fn work_loop(&self, is_tight: impl Fn() -> bool) {
            let mut q = self
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.worker_alive = true;
            loop {
                while let Some(one) = q.pending.pop_front() {
                    let waiting = q.pending.len();
                    drop(q);
                    let began = Instant::now();
                    drop(one);
                    let pause = coop_pause(
                        began.elapsed(),
                        waiting,
                        is_tight() || self.oom_bypass.load(Ordering::Acquire) > 0,
                    );
                    if !pause.is_zero() && !self.shutting_down.load(Ordering::Acquire) {
                        std::thread::sleep(pause);
                    }
                    q = self
                        .queue
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if q.closed || self.shutting_down.load(Ordering::Acquire) {
                    q.worker_alive = false;
                    return;
                }
                q = self
                    .cv
                    .wait(q)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }

        /// Enqueues `heaps` for off-thread drop, returning `true` if queued or
        /// `false` if dropped synchronously (never holds `queue` across `Drop`).
        pub(super) fn enqueue_or_drop(&self, heaps: Vec<H>, tight_vram: bool) -> bool {
            if heaps.is_empty() {
                return false;
            }
            let oom = self.oom_bypass.load(Ordering::Acquire) > 0;
            let shutting = self.shutting_down.load(Ordering::Acquire);
            if should_drop_synchronously(tight_vram, oom, shutting, true) {
                drop(heaps);
                return false;
            }
            let fallback = {
                let mut q = self
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if should_drop_synchronously(
                    tight_vram,
                    self.oom_bypass.load(Ordering::Acquire) > 0,
                    q.closed || self.shutting_down.load(Ordering::Acquire),
                    q.worker_alive,
                ) {
                    Some(heaps)
                } else {
                    q.pending.extend(heaps);
                    self.cv.notify_one();
                    None
                }
            };
            if let Some(sync_heaps) = fallback {
                drop(sync_heaps);
                false
            } else {
                true
            }
        }

        /// Non-blocking steal of queued heaps for immediate synchronous drop
        /// outside locks during emergency OOM reclaim.
        pub(super) fn drain_pending_try(&self) -> Vec<H> {
            let Ok(mut q) = self.queue.try_lock() else {
                return Vec::new();
            };
            q.pending.drain(..).collect()
        }

        pub(super) fn shutdown(&self) {
            self.shutting_down.store(true, Ordering::Release);
            let leftover: Vec<H> = {
                let mut q = self
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                q.closed = true;
                let drained = q.pending.drain(..).collect();
                self.cv.notify_all();
                drained
            };
            drop(leftover);
            if let Ok(mut w) = self.worker.try_lock()
                && let Some(handle) = w.take()
            {
                let _ = handle.join();
            }
        }

        #[cfg(test)]
        pub(super) fn is_worker_alive(&self) -> bool {
            self.queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .worker_alive
        }
    }

    static HEAP_DROPPER: Dropper<SendHeap> = Dropper::new();

    #[inline]
    fn is_vram_tight() -> bool {
        let vram_tight = crate::cardmem::cached_figures()
            .is_some_and(|f| f.budget != 0 && f.used >= f.target());
        vram_tight
            || crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Tight
    }

    fn ensure_worker_started() -> bool {
        if HEAP_DROPPER.shutting_down.load(Ordering::Acquire) {
            return false;
        }
        static START: Once = Once::new();
        START.call_once(|| {
            {
                let mut q = HEAP_DROPPER
                    .queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if q.closed {
                    return;
                }
                q.worker_alive = true;
            }
            match std::thread::Builder::new()
                .name("larp-poolheap-drop".into())
                .spawn(|| {
                    #[cfg(windows)]
                    // SAFETY: pseudo-handle for current thread; lowest priority yields to render/encode threads.
                    unsafe {
                        use windows::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                    }
                    HEAP_DROPPER.work_loop(is_vram_tight);
                }) {
                Ok(handle) => {
                    *HEAP_DROPPER
                        .worker
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(handle);
                    unsafe extern "C" {
                        fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
                    }
                    extern "C" fn shutdown_heap_dropper_at_exit() {
                        HEAP_DROPPER.shutdown();
                    }
                    // SAFETY: idempotent exit cleanup draining queued heaps and joining worker.
                    unsafe {
                        let _ = atexit(shutdown_heap_dropper_at_exit);
                    }
                }
                Err(e) => {
                    let mut q = HEAP_DROPPER
                        .queue
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.worker_alive = false;
                    tracing::warn!(
                        error = %e,
                        "alias pool: failed to spawn larp-poolheap-drop; dropping heaps synchronously"
                    );
                }
            }
        });
        true
    }

    pub(super) fn enter_oom_bypass() -> OomBypassGuard<'static> {
        HEAP_DROPPER.enter_oom_bypass_for()
    }

    pub(super) fn drain_pending_try() -> Vec<SendHeap> {
        HEAP_DROPPER.drain_pending_try()
    }

    pub(super) fn drop_send_heaps(heaps: Vec<SendHeap>) {
        if heaps.is_empty() {
            return;
        }
        let tight = is_vram_tight();
        let oom = HEAP_DROPPER.oom_bypass.load(Ordering::Acquire) > 0;
        let shutting = HEAP_DROPPER.shutting_down.load(Ordering::Acquire);
        if should_drop_synchronously(tight, oom, shutting, true) {
            drop(heaps);
            return;
        }
        if !ensure_worker_started() {
            drop(heaps);
            return;
        }
        let _ = HEAP_DROPPER.enqueue_or_drop(heaps, tight);
    }

    pub(super) fn drop_heaps(heaps: Vec<ID3D12Heap>) {
        if heaps.is_empty() {
            return;
        }
        drop_send_heaps(heaps.into_iter().map(SendHeap).collect());
    }

    /// Wrapper retired through `host::retire_as` so post-GPU-fence heap drops
    /// serialize through `larp-poolheap-drop` (or bypass synchronously when tight).
    pub(super) struct OffThreadHeaps(pub(super) Vec<ID3D12Heap>);
    // SAFETY: `ID3D12Heap` is free-threaded per D3D12 spec.
    unsafe impl Send for OffThreadHeaps {}

    impl Drop for OffThreadHeaps {
        fn drop(&mut self) {
            drop_heaps(std::mem::take(&mut self.0));
        }
    }
}

static BOOT_SLABS: Mutex<Vec<SendHeap>> = Mutex::new(Vec::new());
static BOOT_SLABS_RELEASED: AtomicBool = AtomicBool::new(false);
/// Bounded cross-reset slab reuse pool (`(heap, stored_at_ms)`): holds retired
/// `128 MiB` alias-pool slabs across a frame reset so `lay_out()` pops them in
/// `<0.1 ms` with zero overlap spike instead of calling `CreateHeap` 14x while
/// superseded heaps drain. Unused slabs expire after [`RECYCLED_SLAB_IDLE_MS`]
/// and are drained immediately on OOM / urgent VRAM pressure.
static RECYCLED_SLABS: Mutex<Vec<(SendHeap, u64)>> = Mutex::new(Vec::new());
const MAX_RECYCLED_SLABS: usize = 20;
const RECYCLED_SLAB_IDLE_MS: u64 = 5_000;
/// World frames after which unused boot-preallocated slabs are released by the
/// prealloc watcher (also released idempotently at frame 600 by `host.rs`).
const BOOT_SLAB_RELEASE_WORLD_FRAMES: u64 = 120;

fn effective_prewarm_slab_count(env: Option<&str>, low_vram: bool, mid_or_low_vram: bool) -> usize {
    match env.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => n.min(12),
        None if low_vram => 2,
        None if mid_or_low_vram => 4,
        None => 5,
    }
}

fn should_release_boot_slabs(world_frames: u64, already_released: bool, unused_len: usize) -> bool {
    !already_released && unused_len > 0 && world_frames >= BOOT_SLAB_RELEASE_WORLD_FRAMES
}

/// Spawns a low-priority background thread at D3D12 device init to pre-allocate
/// `128 MiB` `CREATE_NOT_ZEROED` Tier-2 `ID3D12Heap` slabs asynchronously while the
/// title loads, so the first alias-pool layout pops ready heaps in `< 10 us` (`V3-1.1.3`).
/// Right-sized defaults (`2` low / `4` 12 GB / `5` >12 GB = `256–640 MiB`, vs `3/8/10`)
/// avoid holding `1.0–1.25 GiB` of idle VRAM; `LARP_POOLHEAP_PREALLOC` overrides.
pub(crate) fn prewarm_slabs(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device) {
    if cfg!(test) {
        return;
    }
    let sb = slab_bytes();
    if sb == 0 || crate::draw::is_null_exec() {
        return;
    }
    if crate::hostcaps::of(device).heap_tier < D3D12_RESOURCE_HEAP_TIER_2.0 {
        return;
    }
    let raw_override = std::env::var("LARP_POOLHEAP_PREALLOC").ok();
    let ultra_low_vram = is_ultra_low_vram();
    let low_vram = crate::cardmem::low_vram();
    let mid_or_low_vram = crate::cardmem::mid_or_low_vram();
    let count = prewarm_count_for(
        raw_override.as_deref(),
        low_vram,
        mid_or_low_vram,
        ultra_low_vram,
    );
    tracing::info!(
        prewarm_count = count,
        slab_mb = sb >> 20,
        low_vram,
        ultra_low_vram,
        "alias pool: boot slab prewarm plan (LARP_POOLHEAP_PREALLOC)"
    );
    if count == 0 {
        tracing::info!(
            target_slabs = 0,
            target_mb = 0,
            "alias pool: boot slab pre-allocation disabled (LARP_POOLHEAP_PREALLOC=0)"
        );
        return;
    }
    struct SendDev(windows::Win32::Graphics::Direct3D12::ID3D12Device);
    // SAFETY: `ID3D12Device::CreateHeap` is free-threaded per D3D12 spec.
    unsafe impl Send for SendDev {}
    let dev = SendDev(device.clone());
    let nz = poolheap_not_zeroed_flag();
    let override_active = raw_override
        .as_deref()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .is_some();
    let _ = std::thread::Builder::new().name("larp-poolheap-prealloc".into()).spawn(move || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: sb,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: BOOT_SLAB_ALIGN,
            Flags: nz,
        };
        let mut made = 0usize;
        for _ in 0..count {
            if BOOT_SLABS_RELEASED.load(std::sync::atomic::Ordering::Acquire) {
                break;
            }
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: live device + valid Tier-2 DEFAULT heap desc.
            let res = unsafe { dev.0.CreateHeap(&desc, &mut heap) };
            let Some(h) = res.ok().and(heap) else {
                break;
            };
            crate::residency::set_heap(&dev.0, &h, crate::residency::Priority::Critical);
            if BOOT_SLABS_RELEASED.load(std::sync::atomic::Ordering::Acquire) {
                heap_dropper::drop_heaps(vec![h]);
                break;
            }
            BOOT_SLABS.lock().unwrap_or_else(|e| e.into_inner()).push(SendHeap(h));
            made += 1;
        }
        if made > 0 {
            tracing::info!(
                slabs = made,
                slab_mb = sb >> 20,
                prealloc_mb = (made as u64 * sb) >> 20,
                override_active,
                "alias pool: pre-allocated boot ID3D12Heap slabs asynchronously (V3-1.1.3; LARP_POOLHEAP_PREALLOC overrides)"
            );
            // Release any leftover unused boot slabs once gameplay settles (~120 world frames),
            // exiting immediately once all slabs are consumed or `host.rs` releases them.
            loop {
                if BOOT_SLABS_RELEASED.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                let unused_len = BOOT_SLABS.lock().unwrap_or_else(|e| e.into_inner()).len();
                if unused_len == 0 {
                    break;
                }
                if should_release_boot_slabs(
                    crate::hitch::world_frames_drawn(),
                    false,
                    unused_len,
                ) {
                    release_unused_boot_slabs();
                    break;
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        }
    });
}

fn take_boot_slab() -> Option<ID3D12Heap> {
    BOOT_SLABS.lock().unwrap_or_else(|e| e.into_inner()).pop().map(|s| s.0)
}

fn heap_flags_match_ignoring_not_zeroed(actual: D3D12_HEAP_FLAGS, want: D3D12_HEAP_FLAGS) -> bool {
    // D3D12 strips creation-time `CREATE_NOT_ZEROED` when queried via `GetDesc()`.
    let mask = !D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0;
    (actual.0 & mask) == (want.0 & mask)
}

fn take_recycled_slab(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    need_size: u64,
    need_align: u64,
    want_flags: D3D12_HEAP_FLAGS,
) -> Option<(ID3D12Heap, u64)> {
    let mut g = RECYCLED_SLABS.lock().unwrap_or_else(|e| e.into_inner());
    // Best-fit smallest recycled slab satisfying size, alignment, and flags.
    let (pos, actual_size) = g
        .iter()
        .enumerate()
        .filter_map(|(i, (s, _))| {
            // SAFETY: live heap query on our owned recycled slab.
            let d = unsafe { s.0.GetDesc() };
            (d.SizeInBytes >= need_size
                && d.Alignment >= need_align
                && heap_flags_match_ignoring_not_zeroed(d.Flags, want_flags))
                .then_some((i, d.SizeInBytes))
        })
        .min_by_key(|&(_, sz)| sz)?;
    let (SendHeap(h), _) = g.swap_remove(pos);
    drop(g);
    crate::residency::set_heap(device, &h, crate::residency::Priority::Critical);
    Some((h, actual_size))
}

fn recycled_slab_eligible(desc: &D3D12_HEAP_DESC, min_size: u64, want_flags: D3D12_HEAP_FLAGS) -> bool {
    min_size > 0
        && desc.SizeInBytes >= min_size
        && desc.SizeInBytes <= DEFAULT_SLAB_BYTES * 2
        && heap_flags_match_ignoring_not_zeroed(desc.Flags, want_flags)
}

/// Drops recycled alias-pool slabs older than `min_idle_ms` (`0` drops all).
/// Returns total bytes dropped.
pub(crate) fn trim_recycled_slabs_older_than(min_idle_ms: u64) -> u64 {
    let now = crate::host::now_ms();
    let dropped: Vec<SendHeap> = {
        let mut g = RECYCLED_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_empty() {
            return 0;
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < g.len() {
            if min_idle_ms == 0 || now.saturating_sub(g[i].1) >= min_idle_ms {
                out.push(g.swap_remove(i).0);
            } else {
                i += 1;
            }
        }
        out
    };
    let bytes: u64 = dropped
        .iter()
        // SAFETY: plain desc query on live owned heaps before drop.
        .map(|s| unsafe { s.0.GetDesc() }.SizeInBytes)
        .sum();
    let dropped_slabs = dropped.len();
    if min_idle_ms == 0 {
        drop(dropped);
    } else {
        heap_dropper::drop_send_heaps(dropped);
    }
    if bytes > 0 {
        tracing::info!(
            slabs = dropped_slabs,
            mb = bytes >> 20,
            min_idle_ms,
            "alias pool: released idle recycled reset slabs"
        );
    }
    bytes
}

/// Deadlock-safe urgent drain of all recycled alias-pool slabs and any queued
/// off-thread heap drops (`try_lock` only) so OOM retry-flush stays deterministic.
pub(crate) fn trim_recycled_slabs_try() -> u64 {
    let _oom_guard = heap_dropper::enter_oom_bypass();
    let dropped: Vec<(SendHeap, u64)> = match RECYCLED_SLABS.try_lock() {
        Ok(mut g) => std::mem::take(&mut *g),
        Err(_) => Vec::new(),
    };
    let queued = heap_dropper::drain_pending_try();
    let recycled_bytes: u64 = dropped
        .iter()
        // SAFETY: plain desc query on live owned heaps before drop.
        .map(|(s, _)| unsafe { s.0.GetDesc() }.SizeInBytes)
        .sum();
    let queued_bytes: u64 = queued
        .iter()
        // SAFETY: plain desc query on live owned heaps before drop.
        .map(|s| unsafe { s.0.GetDesc() }.SizeInBytes)
        .sum();
    let bytes = recycled_bytes.saturating_add(queued_bytes);
    let recycled_slabs = dropped.len();
    let queued_slabs = queued.len();
    // Synchronous release strictly outside all locks before OOM allocation retry.
    drop(dropped);
    drop(queued);
    if bytes > 0 {
        tracing::info!(
            slabs = recycled_slabs,
            queued_slabs,
            mb = bytes >> 20,
            "alias pool: urgent trim drained recycled and queued slabs synchronously"
        );
    }
    bytes
}

struct RecycledSlabs {
    heaps: Vec<ID3D12Heap>,
    want_size: u64,
    want_flags: D3D12_HEAP_FLAGS,
}
// SAFETY: `ID3D12Heap` is free-threaded per D3D12 spec.
unsafe impl Send for RecycledSlabs {}

impl Drop for RecycledSlabs {
    fn drop(&mut self) {
        if self.heaps.is_empty() {
            return;
        }
        if self.want_size == 0 {
            heap_dropper::drop_heaps(std::mem::take(&mut self.heaps));
            return;
        }
        let now = crate::host::now_ms();
        let mut stored = 0usize;
        let mut sample_miss: Option<(u64, u64, u32, u32)> = None;
        let mut excess: Vec<ID3D12Heap> = Vec::new();
        {
            let mut g = RECYCLED_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            for h in self.heaps.drain(..) {
                // SAFETY: plain desc query on live retired heap.
                let desc = unsafe { h.GetDesc() };
                if recycled_slab_eligible(&desc, PAGE as u64, self.want_flags)
                    && g.len() < MAX_RECYCLED_SLABS
                {
                    g.push((SendHeap(h), now));
                    stored += 1;
                } else {
                    if sample_miss.is_none() {
                        sample_miss = Some((
                            desc.SizeInBytes,
                            desc.Alignment,
                            desc.Flags.0 as u32,
                            self.want_flags.0 as u32,
                        ));
                    }
                    excess.push(h);
                }
            }
        }
        tracing::debug!(
            stored,
            excess = excess.len(),
            sample_miss = ?sample_miss,
            "alias pool: retired slab recycle outcome"
        );
        heap_dropper::drop_heaps(excess);
    }
}

/// Fast atomic check whether replaced layouts exist or `pool_gen` moved.
pub(crate) fn has_replaced_or_stale() -> bool {
    let placement = crate::regions::pool_placements();
    let pool_gen = crate::regions::pool_generation();
    OLDEST.load(Relaxed) < placement
        || DUE.load(Relaxed) != u64::MAX
        || LAST_POOL_GEN.load(Relaxed) != pool_gen
}

/// Drops any unused boot-preallocated alias-pool slabs once the world is active so
/// zero idle VRAM stays reserved past startup (`V3-1.1.3`).
pub(crate) fn release_unused_boot_slabs() {
    if BOOT_SLABS_RELEASED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let unused = {
        let mut g = BOOT_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *g)
    };
    let released_slabs = unused.len();
    let released_mb = (released_slabs as u64 * slab_bytes()) >> 20;
    heap_dropper::drop_send_heaps(unused);
    if released_slabs > 0 {
        tracing::info!(
            released_slabs,
            released_mb,
            "alias pool: released unused boot pre-allocated slabs"
        );
    } else {
        tracing::debug!(
            released_slabs = 0,
            released_mb = 0,
            "alias pool: all boot pre-allocated slabs were consumed"
        );
    }
}

/// Partitions packed intervals `(start, end, member_idx)` into non-overlapping connected
/// components and bin-packs components into `<= max_slab` slabs while mathematically
/// preserving every member's alignment and every intra-component alias overlap (`V3-1.1.3`).
/// Returns `(slab_size, slab_align, Vec<(new_offset, member_idx)>)` per slab.
fn partition_into_slabs(
    placed: &[(u64, u64, usize)],
    align_of: impl Fn(usize) -> u64,
    max_slab: u64,
) -> Vec<(u64, u64, Vec<(u64, usize)>)> {
    if placed.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(u64, u64, usize)> = placed.to_vec();
    sorted.sort_unstable_by_key(|&(s, e, _)| (s, e));

    struct Comp {
        base_aligned: u64,
        span: u64,
        align: u64,
        members: Vec<(u64, usize)>,
    }
    let mut comps: Vec<Comp> = Vec::new();
    let mut cur_start = sorted[0].0;
    let mut cur_end = sorted[0].1;
    let mut cur_align = align_of(sorted[0].2).max(PAGE as u64);
    let mut cur_members = vec![(sorted[0].0, sorted[0].2)];

    let flush_comp = |comps: &mut Vec<Comp>, start: u64, end: u64, align: u64, members: Vec<(u64, usize)>| {
        let base_aligned = (start / align) * align;
        let span = (end - base_aligned).next_multiple_of(align).max(align);
        comps.push(Comp { base_aligned, span, align, members });
    };

    for &(s, e, idx) in &sorted[1..] {
        if s < cur_end {
            cur_end = cur_end.max(e);
            cur_align = cur_align.max(align_of(idx).max(PAGE as u64));
            cur_members.push((s, idx));
        } else {
            flush_comp(&mut comps, cur_start, cur_end, cur_align, std::mem::take(&mut cur_members));
            cur_start = s;
            cur_end = e;
            cur_align = align_of(idx).max(PAGE as u64);
            cur_members.push((s, idx));
        }
    }
    flush_comp(&mut comps, cur_start, cur_end, cur_align, cur_members);

    if max_slab == 0 {
        let top = placed.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let align = placed.iter().map(|p| align_of(p.2)).max().unwrap_or(PAGE as u64).max(PAGE as u64);
        return vec![(top.next_multiple_of(align), align, placed.iter().map(|&(s, _, i)| (s, i)).collect())];
    }

    // First-fit decreasing bin packing of independent connected components into `max_slab` slabs.
    comps.sort_unstable_by(|a, b| b.span.cmp(&a.span));
    let mut slabs: Vec<(u64, u64, Vec<(u64, usize)>)> = Vec::new();
    for c in comps {
        if c.span > max_slab {
            let shifted = c.members.into_iter().map(|(off, idx)| (off - c.base_aligned, idx)).collect();
            slabs.push((c.span.next_multiple_of(c.align), c.align, shifted));
            continue;
        }
        let mut placed_in: Option<usize> = None;
        for (si, (cursor, slab_align, _)) in slabs.iter().enumerate() {
            let aligned = cursor.next_multiple_of(c.align);
            let next_align = (*slab_align).max(c.align);
            if aligned.saturating_add(c.span).next_multiple_of(next_align) <= max_slab {
                placed_in = Some(si);
                break;
            }
        }
        let si = match placed_in {
            Some(si) => si,
            None => {
                slabs.push((0, PAGE as u64, Vec::new()));
                slabs.len() - 1
            }
        };
        let (cursor, align, members) = &mut slabs[si];
        let base = cursor.next_multiple_of(c.align);
        for (off, idx) in c.members {
            members.push((base + (off - c.base_aligned), idx));
        }
        *cursor = base + c.span;
        *align = (*align).max(c.align);
    }
    for (cursor, align, _) in &mut slabs {
        *cursor = (*cursor).max(PAGE as u64).next_multiple_of(*align);
    }
    slabs
}

#[inline(always)]
const fn old_pool_on() -> bool {
    true
}

fn demote_heaps(heaps: Vec<ID3D12Heap>) {
    if heaps.is_empty() {
        return;
    }
    if let Some(host) = crate::host::host() {
        for heap in &heaps {
            crate::residency::set_heap_stale_minimum(&host.device, heap);
        }
    }
    heap_dropper::drop_heaps(heaps);
}

fn drop_retired_layouts_and_heaps(retired: Vec<Layout>, mut failed_heaps: Vec<ID3D12Heap>) {
    for layout in retired {
        failed_heaps.extend(layout.heaps);
        if let Some(twin) = layout.twin_heap.and_then(LazyTwin::take_ready) {
            failed_heaps.push(twin);
        }
    }
    heap_dropper::drop_heaps(failed_heaps);
}

/// Called by `regions::own` when the title releases an old alias-pool reservation.
pub(crate) fn given_back(ranges: &[(usize, usize)]) {
    if ranges.is_empty() {
        return;
    }
    let items: Vec<(usize, usize, bool)> = {
        let g = state();
        let Some(s) = g.as_ref() else {
            return;
        };
        let mut out = Vec::new();
        for &(from, to) in ranges {
            for (&addr, m) in s.members.range(from..to) {
                out.push((addr, m.object, m.is_buffer()));
            }
            for (&(obj, addr), &is_buf) in &s.late {
                if from <= addr && addr < to {
                    out.push((addr, obj, is_buf));
                }
            }
        }
        out
    };
    let n_items = items.len();
    if !items.is_empty() {
        OLD.lock().unwrap_or_else(|e| e.into_inner()).extend(items);
        OLD_EMPTIED.store(false, Relaxed);
        OLD_SINCE.store(crate::frame::current().max(1), Relaxed);
    }
    let stale = has_replaced_or_stale();
    tracing::debug!(
        n_items,
        stale,
        ranges = ranges.len(),
        "alias pool: given_back triggering pre-layout reclaim"
    );
    // Reclaim the superseded placement right as the title releases it (~800 ms
    // ahead of `lay_out()`), parking its slabs for in-place reuse so peak VRAM
    // never spikes by double-allocating old + new alias pools simultaneously.
    if stale {
        crate::host::reclaim_replaced_pools_now();
    }
}

/// Called from `hostmem::watch` when a pool-placed host resource is destroyed.
pub(crate) fn destroyed(id: u64) {
    ALIVE.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    if let Some(table) = PLACED_SPANS.write().unwrap_or_else(|e| e.into_inner()).as_mut() {
        table.remove_by_id(id);
    }
}

/// Called once per frame from `frame.rs` to reclaim orphaned old alias-pool copies
/// and run the 600-frame stale-RT scan cadence (`09-darner daa6ec58`).
pub(crate) fn old_pool_tick() {
    let _ = trim_recycled_slabs_older_than(RECYCLED_SLAB_IDLE_MS);
    let frame = crate::frame::current();
    let next_scan = STALE_NEXT_SCAN.load(Relaxed);
    if frame >= next_scan
        && STALE_NEXT_SCAN
            .compare_exchange(next_scan, frame.saturating_add(STALE_SCAN_EVERY), Relaxed, Relaxed)
            .is_ok()
    {
        let demoted = {
            let mut g = state();
            g.as_mut().map_or_else(Vec::new, |s| s.stale.scan(frame))
        };
        if !demoted.is_empty() {
            let mut residency_demoted = 0u64;
            for obj in &demoted {
                if crate::resource::apply_stale_demotion(*obj, frame) {
                    residency_demoted += 1;
                }
            }
            let total_demoted =
                STALE_DEMOTED_ENTRIES.fetch_add(demoted.len() as u64, Relaxed) + demoted.len() as u64;
            let total_residency_demoted = if residency_demoted > 0 {
                STALE_DEMOTED_RESIDENCY.fetch_add(residency_demoted, Relaxed) + residency_demoted
            } else {
                STALE_DEMOTED_RESIDENCY.load(Relaxed)
            };
            tracing::info!(
                frame,
                demoted = demoted.len(),
                total_demoted,
                residency_demoted,
                total_residency_demoted,
                "alias pool: 600-frame scan demoted stale textures to Priority::Minimum"
            );
        }
    }
    let since = OLD_SINCE.load(Relaxed);
    if since == 0 {
        return;
    }
    if !OLD_EMPTIED.load(Relaxed) && frame >= since.saturating_add(OLD_EMPTY) {
        OLD_EMPTIED.store(true, Relaxed);
        let candidates = std::mem::take(&mut *OLD.lock().unwrap_or_else(|e| e.into_inner()));
        let left_behind: Vec<(usize, usize, bool)> = {
            let g = state();
            let Some(s) = g.as_ref() else {
                return;
            };
            candidates
                .into_iter()
                .filter(|&(addr, obj, _)| {
                    (s.members.get(&addr).is_some_and(|m| m.object == obj)
                        || s.late.contains_key(&(obj, addr)))
                        && crate::regions::pool_range_of(addr).is_none()
                })
                .collect()
        };
        if !left_behind.is_empty() && old_pool_on() {
            let (mut bufs, mut texs) = (0usize, 0usize);
            for (addr, obj, is_buf) in left_behind {
                if is_buf {
                    if crate::shadow::drop_host_copy(addr as u64, obj) {
                        bufs += 1;
                    }
                } else if crate::resource::drop_host_copy(obj) {
                    texs += 1;
                }
            }
            if bufs > 0 || texs > 0 {
                tracing::info!(
                    buffers = bufs,
                    textures = texs,
                    "alias pool: released orphaned host copies 60 frames after frame reset (LARP_OLD_POOL)"
                );
            }
        }
    }
    if frame >= since.saturating_add(OLD_LOOK) {
        OLD_SINCE.store(0, Relaxed);
        let cur = crate::regions::pool_placements();
        let old_alive: Vec<String> = ALIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|(p, _)| *p != cur)
            .take(8)
            .map(|(_, d)| d.clone())
            .collect();
        if !old_alive.is_empty() {
            let alias_mb = crate::hostmem::now().card_bytes(crate::hostmem::Pool::AliasPool) >> 20;
            let (live_lists, ended_views) = crate::descriptor::stage::held_back();
            tracing::debug!(
                old_resources = old_alive.len(),
                alias_mb,
                live_lists,
                ended_views,
                sample = ?old_alive,
                "alias pool: resources from prior placement still alive 300 frames after reset"
            );
        }
    }
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const PLACED_TWINS: usize = 8;
/// Replaced alias-pool layouts whose heaps were evicted once in-flight lists landed (`03-gimzzy 63dc7d6`, `47-clancy-larp e288abe`).
const EVICTED: usize = 9;
const EVICTED_BYTES: usize = 10;
const NOT_EVICTED: usize = 11;
const COUNTS: usize = 12;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[cfg(test)]
fn parse_alias_evict(larp: Option<&str>, clancy: Option<&str>) -> bool {
    let val = larp.or(clancy);
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether replaced alias-pool heaps with zero live layer tokens are evicted
/// post-retirement (`LARP_ALIAS_EVICT`, falling back to `CLANCY_ALIAS_EVICT`,
/// default ON; `0|off|false|no` leaves them unevicted — `47-clancy-larp e288abe`).
fn evict_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let larp = std::env::var("LARP_ALIAS_EVICT").ok();
        let on = !matches!(
            larp.as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "off" | "false" | "no")
        );
        if !on {
            tracing::info!("alias pool: heaps let go of are not evicted (LARP_ALIAS_EVICT=0)");
        }
        on
    })
}

/// Non-RT/DS single-sample UAV texture check for `LARP_ALIAS_SHARE=uav`
/// (`52-larp-on-arc 1e2b0ed7` + `bcb59421`), excluding `TEXTURE3D` on Intel.
fn is_uav_only_texture(desc: &D3D12_RESOURCE_DESC, is_intel: bool) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
        && !(is_intel && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
        && desc.SampleDesc.Count <= 1
        && (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 == 0
        && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).0 != 0
}

fn texture_eligible(desc: &D3D12_RESOURCE_DESC, is_intel: bool) -> bool {
    if crate::cardmem::share_textures() || rg_transient_alias_on() {
        return true;
    }
    crate::cardmem::share_uav_textures() && is_uav_only_texture(desc, is_intel)
}

#[inline]
fn host_is_intel() -> bool {
    crate::host::host_if_initialized().is_some_and(|h| h.is_intel())
}
/// Deferred state for a depth-twin alias heap (`LARP_LAZY_TWIN_HEAP`, default ON).
/// Transitions once: `Pending(desc)` -> `Ready(heap)` or `Refused`.
enum LazyTwin<H> {
    Pending(D3D12_HEAP_DESC),
    Ready(H),
    Refused,
}

impl<H> LazyTwin<H> {
    fn get_or_create(&mut self, make: impl FnOnce(&D3D12_HEAP_DESC) -> Option<H>) -> Option<(&H, bool)> {
        let created = match self {
            Self::Ready(_) => false,
            Self::Refused => return None,
            Self::Pending(desc) => {
                let desc = *desc;
                match make(&desc) {
                    Some(heap) => {
                        *self = Self::Ready(heap);
                        true
                    }
                    None => {
                        *self = Self::Refused;
                        return None;
                    }
                }
            }
        };
        match self {
            Self::Ready(heap) => Some((heap, created)),
            Self::Pending(_) | Self::Refused => unreachable!(),
        }
    }

    fn is_pending(&self) -> bool {
        matches!(self, Self::Pending(_))
    }

    fn pending_bytes(&self) -> u64 {
        match self {
            Self::Pending(desc) => desc.SizeInBytes,
            Self::Ready(_) | Self::Refused => 0,
        }
    }

    fn take_ready(self) -> Option<H> {
        match self {
            Self::Ready(heap) => Some(heap),
            Self::Pending(_) | Self::Refused => None,
        }
    }
}

fn parse_lazy_twin_heap(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Burn-in kill-switch for lazy depth-twin heap creation
/// (`LARP_LAZY_TWIN_HEAP`, default ON; `0|off|false|no` restores eager `CreateHeap`).
fn lazy_twin_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_lazy_twin_heap(std::env::var("LARP_LAZY_TWIN_HEAP").ok().as_deref());
        if !on {
            tracing::info!("alias pool: eager depth-twin CreateHeap restored (LARP_LAZY_TWIN_HEAP=0)");
        }
        on
    })
}

/// Creates, admits, prioritizes, accounts, and names a depth-twin alias heap.
/// Callers must preserve the lock invariant that `reclaim_emergency` never
/// acquires `poolheap::STATE` or `shared_depth::SHARED`.
fn create_twin_heap(
    host: &crate::host::Host,
    desc: &D3D12_HEAP_DESC,
    oom_label: &'static str,
    name: impl FnOnce() -> String,
    warn_msg: &'static str,
) -> Option<ID3D12Heap> {
    let admission_res = crate::cardmem::admission::begin_unconditional(
        crate::hostmem::Place::Card,
        desc.SizeInBytes,
    );
    let t0 = crate::hitch::enabled().then(std::time::Instant::now);
    // SAFETY: plain heap creation; `reclaim_emergency` never acquires `poolheap::STATE` or `shared_depth::SHARED`.
    let made: windows::core::Result<Option<ID3D12Heap>> =
        crate::cardmem::commit::retry_d3d12_oom(oom_label, desc.SizeInBytes, || {
            let mut heap: Option<ID3D12Heap> = None;
            unsafe { host.device.CreateHeap(desc, &mut heap) }.map(|()| heap)
        });
    if let Some(t0) = t0 {
        crate::hitch::record_extra(
            crate::hitch::Extra::CreateHeap,
            t0.elapsed().as_micros() as u64,
            desc.SizeInBytes,
        );
    }
    match made.as_ref().ok().and_then(Clone::clone) {
        Some(h) => {
            if let Some(r) = admission_res {
                r.commit();
            }
            crate::residency::set_heap(&host.device, &h, crate::residency::Priority::Critical);
            crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &h);
            crate::host::name(&h, name);
            Some(h)
        }
        None => {
            drop(admission_res);
            tracing::warn!(error = ?made.err(), bytes = desc.SizeInBytes, "{warn_msg}");
            None
        }
    }
}

/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes, twin own bytes, twin heap bytes.
static LAST: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static LAST_LAYOUT_ID: AtomicU64 = AtomicU64::new(0);

/// True once the alias pool has completed at least one layout pass (so background
/// `makeahead` never races ahead of `poolheap: layout complete` during boot).
#[inline]
pub(crate) fn has_laid_out() -> bool {
    LAST_LAYOUT_ID.load(Relaxed) > 0
}
static TWIN_DEFERRED_COUNT: AtomicU64 = AtomicU64::new(0);
static TWIN_DEFERRED_BYTES: AtomicU64 = AtomicU64::new(0);
static TWIN_CREATED_COUNT: AtomicU64 = AtomicU64::new(0);
static TWIN_CREATED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
/// `twin`: optional single-plane colour-twin description for depth+UAV textures.
pub(crate) fn member(
    object: usize,
    address: usize,
    end: usize,
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
    twin: Option<D3D12_RESOURCE_DESC>,
) {
    let Some((placement, range)) = crate::regions::pool_at(address) else {
        return;
    };
    let mut g = state();
    if end > range.1 || crate::regions::pool_at(address) != Some((placement, range)) {
        return;
    }
    let m = Member { object, placement, layout: None, end, desc, casts, twin };
    g.get_or_insert_with(State::default).add_member(address, m);
}

#[cfg(test)]
type GoneProbe = fn(usize, usize);

#[cfg(test)]
static GONE_PROBE: Mutex<Option<GoneProbe>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_gone_probe(probe: Option<GoneProbe>) {
    *GONE_PROBE.lock().unwrap_or_else(|e| e.into_inner()) = probe;
}

/// `object` at `address` ended (`02-larpcity #565`: notified after `shadow::unregister`).
pub(crate) fn gone(object: usize, address: usize) {
    #[cfg(test)]
    if let Some(probe) = *GONE_PROBE.lock().unwrap_or_else(|e| e.into_inner()) {
        probe(object, address);
    }
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    s.remove_member(object, address);
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap, the offset, and a [`PlacementToken`] held by
/// the `HostTexture` after its `ID3D12Resource`. `of` is the placement the
/// title object was registered under ([`placement_of`]); `None` means the
/// object predates the pool at `address` and must not take a slot in it.
pub(crate) fn texture_with_token(
    address: usize,
    desc: &D3D12_RESOURCE_DESC,
    of: Option<u64>,
) -> Option<(ID3D12Heap, u64, PlacementToken)> {
    if of.is_none() {
        if crate::regions::pool_range_of(address).is_some() {
            COUNT[LATE].fetch_add(1, Relaxed);
        }
        return None;
    }
    if !texture_eligible(desc, host_is_intel()) {
        return None;
    }
    let found = place_with_token(address, desc, of);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
#[allow(dead_code)]
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC, of: Option<u64>) -> Option<(ID3D12Heap, u64)> {
    texture_with_token(address, desc, of).map(|(h, o, _)| (h, o))
}

/// As [`texture_with_token`], for the host copy of the buffer at `address` of
/// `size` bytes (on 64 KiB), returning a [`PlacementToken`] held by `Shadow`
/// AFTER its `ID3D12Resource` field so replaced heaps are never `Evict()`-ed
/// while a live placed buffer still resides on them.
pub(crate) fn buffer_with_token(
    address: usize,
    size: u64,
) -> Option<(ID3D12Heap, u64, PlacementToken)> {
    if !crate::cardmem::share_buffers() {
        return None;
    }
    // Buffer host copies belong to the memory range, whichever object asked.
    let found = place_with_token(address, &buffer_desc(size), None);
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
#[allow(dead_code)]
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    buffer_with_token(address, size).map(|(h, o, _)| (h, o))
}

/// Where the colour twin of the depth+UAV texture at `address` (description
/// `desc`) is placed in the sibling twin alias heap, with a [`PlacementToken`]
/// held by the twin's `HostTexture`. `None` if not in the alias pool, pool
/// sharing is off, or twin placement was not laid out.
pub(crate) fn twin_with_token(
    address: usize,
    desc: &D3D12_RESOURCE_DESC,
) -> Option<(ID3D12Heap, u64, PlacementToken)> {
    let (placement, range) = crate::regions::pool_at(address)?;
    if !texture_eligible(desc, host_is_intel()) {
        return None;
    }
    let mut retired: Vec<Layout> = Vec::new();
    let mut failed_heaps: Vec<ID3D12Heap> = Vec::new();
    let mut found = None;
    for _ in 0..4 {
        let step = {
            let mut g = state();
            let Some(s) = g.as_mut() else {
                break;
            };
            let Some(object) = s.members.get(&address).map(|m| m.object) else {
                break;
            };
            match ensure_layout(s, address, object, range, placement, &mut retired, &mut failed_heaps) {
                Ensure::Demote(heaps) => EnsureStep::Demote(heaps),
                Ensure::Miss => EnsureStep::Done(None),
                Ensure::Ready(layout_idx) => {
                    let layout_id = s.layouts[layout_idx].id;
                    let layout_range = s.layouts[layout_idx].range;
                    let twin_count = s.layouts[layout_idx].twin_places.len();
                    let (offset, size, laid_ok) = match s.layouts[layout_idx].twin_places.get(&address) {
                        Some(&(offset, size, ref laid)) => (offset, size, same(laid, desc)),
                        None => (0, 0, false),
                    };
                    let member_ok = s
                        .members
                        .get(&address)
                        .is_some_and(|m| m.layout.is_none_or(|id| id == layout_id));
                    let picked = if !laid_ok || !member_ok {
                        None
                    } else if let Some(twin_slot) = s.layouts[layout_idx].twin_heap.as_mut() {
                        if twin_slot.is_pending() && crate::host::host().is_none() {
                            None
                        } else {
                            let pending_bytes = twin_slot.pending_bytes();
                            let got = twin_slot
                                .get_or_create(|tdesc| {
                                    let host = crate::host::host()?;
                                    create_twin_heap(
                                        host,
                                        tdesc,
                                        "poolheap::CreateHeap(twin)",
                                        || {
                                            format!(
                                                "the alias pool {:#x}+{:#x}, depth twins",
                                                layout_range.0,
                                                layout_range.1 - layout_range.0
                                            )
                                        },
                                        "alias pool: no heap for depth twins: each twin gets memory of its own",
                                    )
                                })
                                .map(|(heap, created)| (heap.clone(), created));
                            got.and_then(|(heap, created)| {
                                if created {
                                    let created_heaps = TWIN_CREATED_COUNT.fetch_add(1, Relaxed) + 1;
                                    let total_created = TWIN_CREATED_BYTES.fetch_add(pending_bytes, Relaxed) + pending_bytes;
                                    if LAST_LAYOUT_ID.load(Relaxed) == layout_id {
                                        LAST[4].store(pending_bytes, Relaxed);
                                    }
                                    tracing::info!(
                                        range = ?layout_range,
                                        members = twin_count,
                                        heap_mb = pending_bytes >> 20,
                                        created_heaps,
                                        total_created_mb = total_created >> 20,
                                        "alias pool: materialized lazy depth-twin heap on first twin request"
                                    );
                                }
                                let token = PlacementToken::of(&s.layouts[layout_idx].live_tokens);
                                if let Some(member) = s.members.get_mut(&address) {
                                    member.layout = Some(layout_id);
                                    Some((heap, offset, size, token))
                                } else {
                                    drop(token);
                                    None
                                }
                            })
                        }
                    } else {
                        None
                    };
                    EnsureStep::Done(picked)
                }
            }
        };
        match step {
            EnsureStep::Demote(heaps) => demote_heaps(heaps),
            EnsureStep::Done(picked) => {
                found = picked;
                break;
            }
        }
    }
    drop_retired_layouts_and_heaps(retired, failed_heaps);
    match found {
        Some((heap, offset, size, token)) => {
            record_last_placed(&heap, offset, size);
            COUNT[PLACED_TWINS].fetch_add(1, Relaxed);
            Some((heap, offset, token))
        }
        None => {
            clear_last_placed();
            None
        }
    }
}

/// Preserved non-token twin placement wrapper for callers that do not retain a
/// [`PlacementToken`].
#[allow(dead_code)]
pub(crate) fn twin(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    twin_with_token(address, desc).map(|(h, o, _)| (h, o))
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    clear_last_placed();
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// The private data under which a placed resource holds its heap ([`hold`]).
// {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
const HEAP_PTR_SIZE: u32 = size_of::<*mut std::ffi::c_void>() as u32;

/// Whether host resource `resource` was placed in a pool's heap ([`hold`]).
#[allow(dead_code)]
pub(crate) fn pooled(resource: &ID3D12Resource) -> bool {
    pooled_with(
        |size, data| {
            // SAFETY: a plain query on a live object; `data` is either `None`
            // for a size-only probe or points to a `HEAP_PTR_SIZE`-byte slot.
            unsafe { resource.GetPrivateData(&KEY, size, data) }
        },
        |raw| {
            // SAFETY: `heap_of_with` only invokes `release` when `GetPrivateData`
            // succeeded with `size == HEAP_PTR_SIZE` and a non-null interface pointer.
            drop(unsafe { <ID3D12Heap as windows::core::Interface>::from_raw(raw) });
        },
    )
}

/// Private data GUID storing the pool `placement` on a non-shared pool texture
/// ([`on_its_own`], `02-larpcity #1340`).
// {2B7C9E14-3F58-4A06-8D61-7E90B4C25FA3}
const OWN_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x2b7c9e14_3f58_4a06_8d61_7e90b4c25fa3);

/// Synthetic odd identifier for a placement's non-shared textures
/// ([`on_its_own`]): bit 0 is always `1`, so it never collides with an aligned
/// `ID3D12Heap` pointer.
#[inline]
fn own_name(placement: u64) -> usize {
    (placement as usize) << 1 | 1
}

/// The pool placement that title texture `object` was registered under
/// ([`member`]); `None` if not a pool texture object.
pub(crate) fn placement_of(object: usize) -> Option<u64> {
    state().as_ref()?.objects.get(&object).map(|&(_, placement)| placement)
}

/// Tags non-shared `texture` (of `bytes`) with pool `placement` so stale
/// descriptor-heap view slots release it after the title replaces that
/// placement ([`replaced_due`]).
pub(crate) fn on_its_own(texture: &ID3D12Resource, placement: u64, bytes: u64) {
    // SAFETY: plain call on a live object; D3D12 copies the `u64` bytes.
    if unsafe { texture.SetPrivateData(&OWN_KEY, size_of::<u64>() as u32, Some((&raw const placement).cast())) }.is_err() {
        return;
    }
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    let new = !s.own.contains_key(&placement);
    let entry = s.own.entry(placement).or_default();
    *entry = entry.saturating_add(bytes);
    if new {
        s.publish();
    }
}

/// What `resource` of the pool is known by during stale view-slot sweeps: its
/// held `ID3D12Heap` address, or odd `own_name(placement)` for a non-shared
/// texture tagged via [`on_its_own`].
pub(crate) fn place_of(resource: &ID3D12Resource) -> Option<usize> {
    heap_of_key(resource).or_else(|| {
        let (mut placement, mut size) = (0u64, size_of::<u64>() as u32);
        // SAFETY: plain query on a live object into a `u64`-sized slot.
        unsafe { resource.GetPrivateData(&OWN_KEY, &mut size, Some((&raw mut placement).cast())) }.ok()?;
        (size == size_of::<u64>() as u32).then(|| own_name(placement))
    })
}

/// The address of the heap `resource` was made to hold ([`hold`]), if any.
fn heap_of_key(resource: &ID3D12Resource) -> Option<usize> {
    heap_of_with(
        |size, data| {
            // SAFETY: a plain query on a live object, into a place of the size
            // given for the one pointer `hold` keeps there.
            unsafe { resource.GetPrivateData(&KEY, size, data) }
        },
        |raw| {
            // SAFETY: `heap_of_with` only invokes `release` when `GetPrivateData`
            // succeeded with `size == HEAP_PTR_SIZE` and a non-null interface pointer.
            drop(unsafe { <ID3D12Heap as windows::core::Interface>::from_raw(raw) });
        },
    )
}

/// What `resource` of the pool is known by when compared against
/// [`replaced_due`]: its held `ID3D12Heap` address, or odd `own_name(placement)`
/// for a non-shared pool texture tagged via [`on_its_own`].
///
/// `barriers/discard_zero.rs` calls this only when `host_tex.aliased()` is
/// `true` (so `&KEY` is present and `own_name` is never returned there);
/// `descriptor/host.rs` compares strictly against `replaced_due`'s IDs.
pub(crate) fn heap_of(resource: &ID3D12Resource) -> Option<usize> {
    place_of(resource)
}

#[allow(dead_code)]
fn pooled_with(
    mut query: impl FnMut(&mut u32, Option<*mut std::ffi::c_void>) -> windows::core::Result<()>,
    release: impl FnOnce(*mut std::ffi::c_void),
) -> bool {
    let mut size = 0u32;
    let asked = query(&mut size, None);
    match size_probe(&asked, size) {
        SizeProbe::Found => true,
        SizeProbe::Missing => false,
        SizeProbe::RetryBuffered => heap_of_with(query, release).is_some(),
    }
}

fn heap_of_with(
    mut query: impl FnMut(&mut u32, Option<*mut std::ffi::c_void>) -> windows::core::Result<()>,
    release: impl FnOnce(*mut std::ffi::c_void),
) -> Option<usize> {
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut size = HEAP_PTR_SIZE;
    query(&mut size, Some((&raw mut raw).cast())).ok()?;
    if size != HEAP_PTR_SIZE || raw.is_null() {
        return None;
    }
    release(raw);
    Some(raw as usize)
}

/// The heaps, by address, of the layouts the title has replaced whose slots
/// are to be looked for at time `now` ([`Replaced`]); `None`, at the cost of
/// four atomic loads, while there are none.
pub(crate) fn replaced_due(now: u64) -> Option<Vec<usize>> {
    let placement = crate::regions::pool_placements();
    let pool_gen = crate::regions::pool_generation();
    if OLDEST.load(Relaxed) >= placement && DUE.load(Relaxed) > now && LAST_POOL_GEN.load(Relaxed) == pool_gen {
        return None;
    }
    let (ended, heaps, demote) = {
        let mut g = state();
        let s = g.as_mut()?;
        let (snap_placement, live) = crate::regions::pool_snapshot();
        let snap_gen = crate::regions::pool_generation();
        let demote = s.replace(snap_placement, &live);
        let ended = s.ended(left);
        s.publish();
        LAST_POOL_GEN.store(snap_gen, Relaxed);
        (
            ended,
            s.take_due_names(now),
            demote,
        )
    };
    demote_heaps(demote);
    ended.into_iter().for_each(Ended::say);
    (!heaps.is_empty()).then_some(heaps)
}

/// Retires layouts invalidated by a pool replacement or cut even without
/// another placement request (`01-vodka 658fe2e`). Demotes outside `STATE`.
#[allow(dead_code)]
pub(crate) fn trim_layouts() {
    let pool_gen = crate::regions::pool_generation();
    if LAST_POOL_GEN.load(Relaxed) == pool_gen {
        return;
    }
    let (ended, demote) = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        if s.layouts.is_empty() && s.refused.is_empty() && s.own.is_empty() {
            LAST_POOL_GEN.store(pool_gen, Relaxed);
            return;
        }
        let (snap_placement, live) = crate::regions::pool_snapshot();
        let snap_gen = crate::regions::pool_generation();
        let demote = s.replace(snap_placement, &live);
        let ended = s.ended(left);
        s.publish();
        LAST_POOL_GEN.store(snap_gen, Relaxed);
        (ended, demote)
    };
    demote_heaps(demote);
    ended.into_iter().for_each(Ended::say);
}

/// The slots that showed resources in `heaps` ([`replaced_due`]'s at `now`)
/// were looked for, and as many as `slots` has for each let go of them.
pub(crate) fn replaced_looked(now: u64, heaps: &[usize], slots: &[usize]) {
    let of = |r: &Replaced| {
        let theirs = |heap: usize| r.names().any(|name| name == heap);
        heaps.iter().zip(slots).filter(|&(&heap, _)| theirs(heap)).map(|(_, &n)| n).reduce(|a, b| a + b)
    };
    let ended = {
        let mut g = state();
        let Some(s) = g.as_mut() else { return };
        let ended = s.looked(now, of, left);
        s.publish();
        ended
    };
    ended.into_iter().for_each(Ended::say);
}

fn raw(heap: &ID3D12Heap) -> usize {
    windows::core::Interface::as_raw(heap) as usize
}

/// How many resources are placed in the heaps of `layout`: each holds its
/// heap once ([`hold`]), beside the reference the layout has. Non-shared
/// placements report `1` until a sweep started after their last title owner
/// died finishes (`Eviction::Handed`).
fn left(layout: &Replaced) -> usize {
    if layout.own.is_some() {
        return usize::from(!matches!(layout.eviction, Eviction::Handed));
    }
    layout.heaps.iter().map(|heap| crate::host::references(heap).saturating_sub(1) as usize).sum()
}

/// Heaps of a replaced alias-pool layout evicted from VRAM once in-flight command
/// lists have completed (`03-gimzzy 63dc7d6` / `sh4rron/vcrr 5717eb6`). Prevents
/// zombie command lists that never reset from keeping ~500 MB resident on the card
/// across upscaler / mode switches.
struct Evicted(Vec<ID3D12Heap>);

// SAFETY: D3D12 heaps are free-threaded, and held here by their COM refcount.
unsafe impl Send for Evicted {}

impl Evicted {
    /// Do not evict: a pre-recorded list may still reference resources placed
    /// in these heaps. Release our heap references off-thread so each heap
    /// stays resident until its last resource goes.
    fn stay(mut self, why: &str) {
        let heaps = std::mem::take(&mut self.0);
        if !heaps.is_empty() {
            COUNT[NOT_EVICTED].fetch_add(1, Relaxed);
            tracing::info!(
                "alias pool: the heaps of a replaced layout are not evicted: {why}; they go with their last resource"
            );
            heap_dropper::drop_heaps(heaps);
        }
    }
}

/// Dispatches a deferred eviction outcome from `crate::listgate::after`.
#[inline]
fn route_evicted<T>(
    waited: crate::listgate::Waited,
    item: T,
    on_ready: impl FnOnce(T),
    on_given_up: impl FnOnce(T),
) {
    match waited {
        crate::listgate::Waited::Out => on_ready(item),
        crate::listgate::Waited::GivenUp => on_given_up(item),
    }
}

/// Whether a replaced layout's heaps may be `Evict()`-ed safely after GPU
/// retirement (`47-clancy-larp a05a56c` + `e288abe`): requires `evict_enabled`,
/// `left_refs > 0` (zombie COM references still pin the heap), and
/// `live_tokens == 0` (zero live layer `HostTexture` copies can still submit it).
#[inline]
const fn can_evict_replaced(evict_enabled: bool, left_refs: usize, live_tokens: u32) -> bool {
    evict_enabled && left_refs > 0 && live_tokens == 0
}

impl Drop for Evicted {
    fn drop(&mut self) {
        use windows::core::Interface;
        if self.0.is_empty() {
            return;
        }
        let Some(host) = crate::host::host() else { return };
        let pageables: Vec<Option<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>> =
            self.0.iter().map(|h| h.cast().ok()).collect();
        // SAFETY: heaps are kept alive by `self.0`, retired past all in-flight
        // submissions, and have zero live `PlacementToken`s in the layer.
        match unsafe { host.device.Evict(&pageables) } {
            Ok(()) => {
                // SAFETY: plain queries on live heaps.
                let bytes: u64 = self.0.iter().map(|h| unsafe { h.GetDesc() }.SizeInBytes).sum();
                COUNT[EVICTED].fetch_add(1, Relaxed);
                COUNT[EVICTED_BYTES].fetch_add(bytes, Relaxed);
                tracing::info!(
                    mb = bytes >> 20,
                    "alias pool: evicted freed reservation heaps from VRAM (-{} MB; LARP_ALIAS_EVICT=0 disables)",
                    bytes >> 20
                );
            }
            Err(e) => tracing::warn!(error = %e, "alias pool: could not evict freed reservation heaps"),
        }
        heap_dropper::drop_heaps(std::mem::take(&mut self.0));
    }
}

impl Ended {
    fn say(self) {
        let Replaced { placement, heaps, own, slots, looks, .. } = self.layout;
        if let Some(bytes) = own {
            tracing::info!(
                "alias pool: the title replaced its placement {placement}, {} MB in textures with memory of their own: \
                 {slots} view slots let go of one in {looks} look(s) ({} still active)",
                bytes >> 20,
                self.left,
            );
            return;
        }
        // SAFETY: plain queries of live heaps.
        let bytes: u64 = heaps.iter().map(|heap| unsafe { heap.GetDesc() }.SizeInBytes).sum();
        let status = if self.left == 0 {
            // Retire past in-flight GPU submissions rather than dropping immediately on
            // placement swap (`GH #40`: protects against any pending list referencing
            // the replaced reservation heaps). Park matching slabs for instant reuse on
            // the next frame reset once retired.
            let sb = slab_bytes();
            let nz = poolheap_not_zeroed_flag();
            if sb > 0 && crate::host::host().is_some_and(|h| crate::hostcaps::of(&h.device).heap_tier >= D3D12_RESOURCE_HEAP_TIER_2.0) {
                crate::host::retire_as(
                    crate::host::Retiring::PlacedHeap,
                    bytes,
                    RecycledSlabs { heaps, want_size: sb, want_flags: nz },
                );
            } else {
                crate::host::retire_as(
                    crate::host::Retiring::PlacedHeap,
                    bytes,
                    heap_dropper::OffThreadHeaps(heaps),
                );
            }
            "freed once in-flight lists land"
        } else if can_evict_replaced(evict_on(), self.left, self.live_tokens) {
            // Live zombie COM refs still hold these heaps, but zero layer
            // `PlacementToken`s remain. Wait for every pre-recorded list
            // (including copy/clear-only lists even when `LARP_HOLD_FREED=0`)
            // before scheduling GPU-retired `Evict()`; give up after 10 s so
            // an unsubmitted list never causes `Evict()` under live references.
            let evicted = Evicted(heaps);
            crate::listgate::after(move |waited| {
                route_evicted(
                    waited,
                    evicted,
                    |evicted| crate::host::retire_as(crate::host::Retiring::PlacedHeap, bytes, evicted),
                    |evicted| evicted.stay("a list the title recorded before was neither submitted nor reset"),
                );
            });
            "not freed, evicted once pre-recorded and in-flight lists land"
        } else {
            COUNT[NOT_EVICTED].fetch_add(1, Relaxed);
            heap_dropper::drop_heaps(heaps);
            if self.live_tokens > 0 {
                "not freed, left unevicted (live host copies remain)"
            } else {
                "not freed, left unevicted (LARP_ALIAS_EVICT=0)"
            }
        };
        tracing::info!(
            "alias pool: the title replaced its placement {placement}, {} MB shared: {slots} view slots let go of what they \
             showed there in {looks} look(s), {} resources are still placed in it ({} live tokens): {status}",
            bytes >> 20,
            self.left,
            self.live_tokens,
        );
    }
}

/// Outcome of a null-buffer `GetPrivateData` size query in [`pooled`]
/// (`02-larpcity 9d15af77`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum SizeProbe {
    Found,
    Missing,
    RetryBuffered,
}

#[allow(dead_code)]
fn size_probe(asked: &windows::core::Result<()>, size: u32) -> SizeProbe {
    use windows::Win32::Foundation::E_INVALIDARG;
    use windows::Win32::Graphics::Dxgi::DXGI_ERROR_MORE_DATA;
    match asked {
        Ok(()) if size == HEAP_PTR_SIZE => SizeProbe::Found,
        Ok(()) => SizeProbe::Missing,
        Err(e) if e.code() == DXGI_ERROR_MORE_DATA => {
            if size == HEAP_PTR_SIZE {
                SizeProbe::Found
            } else if size == 0 {
                SizeProbe::RetryBuffered
            } else {
                SizeProbe::Missing
            }
        }
        Err(e) if e.code() == E_INVALIDARG => SizeProbe::RetryBuffered,
        Err(_) => SizeProbe::Missing,
    }
}

#[cfg(test)]
fn held(asked: &windows::core::Result<()>, size: u32) -> bool {
    matches!(size_probe(asked, size), SizeProbe::Found)
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    let pending = take_last_placed_for(raw(heap));
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => {
            use windows::core::Interface;
            if let Ok(obj) = resource.cast::<windows::Win32::Graphics::Direct3D12::ID3D12Object>() {
                let id = ALIVE_ID.fetch_add(1, Relaxed);
                if let Some((heap_raw, start, size)) = pending {
                    let res_raw = resource.as_raw() as usize;
                    let mut g = PLACED_SPANS.write().unwrap_or_else(|e| e.into_inner());
                    g.get_or_insert_with(SpanTable::default).insert(id, res_raw, heap_raw, start, size);
                }
                let desc = unsafe { resource.GetDesc() };
                let label = format!("{:?} {}x{} f{}", desc.Dimension.0, desc.Width, desc.Height, desc.Format.0);
                ALIVE.lock().unwrap_or_else(|e| e.into_inner()).insert(id, (crate::regions::pool_placements(), label));
                crate::hostmem::watch(&obj, id);
            }
            true
        }
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

enum Ensure {
    Ready(usize),
    Demote(Vec<ID3D12Heap>),
    Miss,
}

enum EnsureStep<T> {
    Demote(Vec<ID3D12Heap>),
    Done(Option<T>),
}

fn ensure_layout(
    s: &mut State,
    address: usize,
    object: usize,
    range: (usize, usize),
    placement: u64,
    retired: &mut Vec<Layout>,
    failed_heaps: &mut Vec<ID3D12Heap>,
) -> Ensure {
    let Some(member) = s.members.get(&address) else {
        return Ensure::Miss;
    };
    if member.object != object
        || !member.fits(placement, range.1)
        || crate::regions::pool_at(address) != Some((placement, range))
    {
        return Ensure::Miss;
    }
    if let Some(idx) = s.layouts.iter().position(|l| l.range == range && l.placement == placement) {
        return Ensure::Ready(idx);
    }
    let (now, live) = crate::regions::pool_snapshot();
    if now != placement || !live.contains(&range) {
        return Ensure::Miss;
    }
    let demote = s.replace(placement, &live);
    s.publish();
    if !demote.is_empty() {
        // Release `STATE` and demote superseded heaps to `Priority::Minimum`
        // BEFORE `lay_out` calls `CreateHeap` for the replacement placement.
        return Ensure::Demote(demote);
    }
    if s.refused.contains(&(range.0, range.1, placement)) {
        return Ensure::Miss;
    }
    let result = lay_out(&s.members, range, placement);
    if crate::regions::pool_at(address) != Some((placement, range)) {
        match result {
            Ok(layout) => retired.push(layout),
            Err((_, partial)) => failed_heaps.extend(partial),
        }
        return Ensure::Miss;
    }
    match result {
        Ok(layout) => {
            // Publish strictly while `range` still belongs to `placement` so a
            // concurrent pool replacement waits or rejects the stale layout.
            let mut layout = Some(layout);
            let idx = crate::regions::while_placed(range, placement, || {
                let layout = layout.take().expect("layout taken once");
                let idx = s.layouts.len();
                s.publish_layout(layout);
                idx
            });
            match idx {
                Some(idx) => Ensure::Ready(idx),
                None => {
                    if let Some(layout) = layout {
                        retired.push(layout);
                    }
                    COUNT[LATE].fetch_add(1, Relaxed);
                    Ensure::Miss
                }
            }
        }
        Err((Why::Busy, partial)) => {
            failed_heaps.extend(partial);
            COUNT[BUSY].fetch_add(1, Relaxed);
            Ensure::Miss
        }
        Err((Why::NoHeap, partial)) => {
            failed_heaps.extend(partial);
            COUNT[NO_HEAP].fetch_add(1, Relaxed);
            s.refused.push((range.0, range.1, placement));
            Ensure::Miss
        }
    }
}

fn place_with_token(
    address: usize,
    desc: &D3D12_RESOURCE_DESC,
    of: Option<u64>,
) -> Option<(ID3D12Heap, u64, PlacementToken)> {
    let (placement, range) = crate::regions::pool_at(address)?;
    if of.is_some_and(|of| of != placement) {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    }
    if !crate::cardmem::share_pool()
        && !crate::cardmem::may_share_by_need()
        && !crate::cardmem::may_share_by_commit()
        && !rg_transient_alias_on()
    {
        return None;
    }
    let mut retired: Vec<Layout> = Vec::new();
    let mut failed_heaps: Vec<ID3D12Heap> = Vec::new();
    let mut found = None;
    for _ in 0..4 {
        let step = {
            let mut g = state();
            let Some(s) = g.as_mut() else {
                break;
            };
            let Some(object) = s.members.get(&address).map(|m| m.object) else {
                break;
            };
            match ensure_layout(s, address, object, range, placement, &mut retired, &mut failed_heaps) {
                Ensure::Demote(heaps) => EnsureStep::Demote(heaps),
                Ensure::Miss => EnsureStep::Done(None),
                Ensure::Ready(layout_idx) => {
                    let layout = &s.layouts[layout_idx];
                    let layout_id = layout.id;
                    let picked = match layout.places.get(&address) {
                        None => {
                            COUNT[LATE].fetch_add(1, Relaxed);
                            None
                        }
                        Some(place) if !same(&place.desc, desc) => {
                            COUNT[UNLIKE].fetch_add(1, Relaxed);
                            None
                        }
                        Some(place) => {
                            let heap = layout.heaps[place.heap].clone();
                            let offset = place.offset;
                            let size = place.size;
                            let token = PlacementToken::of(&layout.live_tokens);
                            let member = s.members.get_mut(&address);
                            match member {
                                Some(member) if member.layout.is_none_or(|id| id == layout_id) => {
                                    member.layout = Some(layout_id);
                                    Some((heap, offset, size, token))
                                }
                                _ => {
                                    drop(token);
                                    None
                                }
                            }
                        }
                    };
                    EnsureStep::Done(picked)
                }
            }
        };
        match step {
            EnsureStep::Demote(heaps) => demote_heaps(heaps),
            EnsureStep::Done(picked) => {
                found = picked;
                break;
            }
        }
    }
    drop_retired_layouts_and_heaps(retired, failed_heaps);
    match found {
        Some((heap, offset, size, token)) => {
            record_last_placed(&heap, offset, size);
            Some((heap, offset, token))
        }
        None => {
            clear_last_placed();
            None
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Why {
    Busy,
    NoHeap,
}

/// The three title trace formats read by raw reflections (`R11G11B10_FLOAT`,
/// `R16G16_FLOAT`, `R32_UINT`): colour, distances, and owners.
pub(crate) const RAW_REFLECTIONS: [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 3] = [
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT,
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16_FLOAT,
    windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
];

/// Format-isolation policy coordinating `poolheap` with `rrraw` (`01-vodka` PR #5285).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AliasPolicy {
    pub own: Vec<i32>,
    /// Formats isolated solely for active raw reflections ([`AliasPolicy::for_raw_reflections`]).
    pub raw: Vec<i32>,
    pub automatic: bool,
}

impl AliasPolicy {
    pub(crate) fn new(own: Option<&str>, automatic_default: bool) -> Self {
        let mut parsed = Vec::new();
        if let Some(text) = own {
            for part in text.split(',') {
                if let Ok(fmt) = part.trim().parse::<i32>()
                    && !parsed.contains(&fmt)
                {
                    parsed.push(fmt);
                }
            }
        } else if automatic_default {
            parsed.push(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT.0);
        }
        Self { own: parsed, raw: Vec::new(), automatic: own.is_none() }
    }

    /// Adds [`RAW_REFLECTIONS`] (`[R11G11B10_FLOAT, R16G16_FLOAT, R32_UINT]`) without
    /// mutating the player's own isolation list.
    pub(crate) fn for_raw_reflections(&self) -> Self {
        let raw: Vec<i32> = RAW_REFLECTIONS
            .iter()
            .map(|f| f.0)
            .filter(|f| !self.own.contains(f))
            .collect();
        Self {
            own: self.own.iter().chain(&raw).copied().collect(),
            raw,
            automatic: self.automatic,
        }
    }

    pub(crate) fn sharing_all(&self) -> Self {
        Self { own: Vec::new(), raw: Vec::new(), automatic: false }
    }

    pub(crate) fn optional_bytes(&self, members: impl Iterator<Item = (i32, u64)>) -> u64 {
        let optional = if self.automatic { &self.own } else { &self.raw };
        members.filter_map(|(format, size)| optional.contains(&format).then_some(size)).sum()
    }

    /// Whether `bytes` of extra isolated memory still fit within local VRAM headroom.
    pub(crate) fn fits(memory: Option<crate::cardmem::Figures>, bytes: u64) -> bool {
        bytes == 0 || memory.is_some_and(|f| {
            let cap = if f.system != 0 { f.system } else { f.budget };
            bytes <= cap.saturating_sub(f.used)
        })
    }
}

/// Evaluates `raw` format isolation before falling back to the player's policy.
/// If VRAM cannot keep [`RAW_REFLECTIONS`] isolated, invokes `end_raw` before retrying.
fn by_policy<T>(
    player: &AliasPolicy,
    raw: bool,
    holds: impl Fn(&[i32]) -> bool,
    mut lay: impl FnMut(&AliasPolicy) -> Result<T, Why>,
    end_raw: impl FnOnce(),
) -> Result<T, Why> {
    if raw {
        let policy = player.for_raw_reflections();
        match lay(&policy) {
            Err(Why::NoHeap) if holds(&RAW_REFLECTIONS.map(|f| f.0)) => {
                tracing::warn!("alias pool: no room for raw reflections, whose formats need memory of their own");
                end_raw();
            }
            result => return result,
        }
    }
    match lay(player) {
        Err(Why::NoHeap) if player.automatic && holds(&player.own) => {
            tracing::warn!("alias pool: retrying without automatic isolation");
            lay(&player.sharing_all())
        }
        result => result,
    }
}

/// Lightweight transient slot pool allowing non-overlapping `rrraw` stages to reuse
/// compatible committed buffers/textures instead of allocating new VRAM per stage.
#[derive(Default)]
pub(crate) struct TransientAliasPool {
    slots: Mutex<Vec<TransientSlot>>,
}

struct TransientSlot {
    width: u64,
    height: u32,
    format: i32,
    flags: i32,
    in_use: bool,
    resource: ID3D12Resource,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for TransientSlot {}
// SAFETY: guarded by `Mutex`.
unsafe impl Sync for TransientSlot {}

impl TransientAliasPool {
    pub(crate) const fn new() -> Self {
        Self { slots: Mutex::new(Vec::new()) }
    }

    /// Borrows a compatible idle resource matching `(width, height, format, flags)` or
    /// creates one via `make`, tracking reuse count without aliasing live consumers.
    pub(crate) fn acquire_or_create(
        &self,
        width: u64,
        height: u32,
        format: i32,
        flags: i32,
        make: impl FnOnce() -> Result<ID3D12Resource, &'static str>,
    ) -> Result<(ID3D12Resource, usize), &'static str> {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((idx, slot)) = slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| !s.in_use && s.width == width && s.height == height && s.format == format && s.flags == flags)
        {
            slot.in_use = true;
            return Ok((slot.resource.clone(), idx));
        }
        let resource = make()?;
        let idx = slots.len();
        slots.push(TransientSlot { width, height, format, flags, in_use: true, resource: resource.clone() });
        Ok((resource, idx))
    }

    pub(crate) fn release(&self, idx: usize) {
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = slots.get_mut(idx) {
            slot.in_use = false;
        }
    }

    pub(crate) fn clear(&self) {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// `LARP_POOL_PACKED_APART=0` (or `off`/`false`/`no`) allows packed float
/// (`R11G11B10_FLOAT`) alias-pool textures to share heap memory with other
/// members; on by default when VRAM budget has room (`ravana 74e3ae83`, GPL-3.0-or-later).
#[inline(always)]
const fn packed_apart_on() -> bool {
    true
}

/// Whether `LARP_POOL_PACKED_APART` has physical VRAM headroom to keep
/// `R11G11B10_FLOAT` members isolated from other alias-pool members.
/// Uses `figures.system` (the OS/driver DXGI local budget) when non-zero,
/// matching [`alias_overlap_limit`], so a Safe Mode `--card-budget` cap below
/// current usage cannot silently drop isolation on a 12 GB+ card.
#[cfg(test)]
fn packed_apart_fits(extra: u64, figures: Option<crate::cardmem::Figures>) -> bool {
    packed_apart_fits_for(extra, figures, false)
}

/// Checks `R11G11B10_FLOAT` isolation headroom. When `pack_best` (`LARP_ALIAS_PACK_BEST`)
/// is active:
/// - `<= 8.5 GiB` cards (`8_704 MiB`, matching `heaps::TIGHT_DXR_VRAM_MAX_BYTES`) always fall
///   back to half-size RT+UAV isolation (`is_half_packed_target`, ~29 MiB) plus the shoreline
///   pair rule, saving ~268 MiB of non-evictable alias heap even when boot-time `f.used` is low.
/// - `8.5..9.5 GiB` cards keep `apart_slack(f)` (`3 GiB`).
/// - `>= 9.5 GiB` cards reserve `512 MiB` safety headroom (avoiding the `1.5..3.0 GiB` slack
///   cliff during `When::Reset` on `12 GB` GPUs).
const PACKED_APART_SAFETY_SLACK: u64 = 512 << 20;
const PACKED_APART_FULL_MIN_BUDGET: u64 = 8_704 << 20; // 8.5 GiB
const PACKED_APART_LOW_UNDER: u64 = 9_728 << 20; // 9.5 GiB

fn packed_apart_fits_for(
    extra: u64,
    figures: Option<crate::cardmem::Figures>,
    pack_best: bool,
) -> bool {
    figures
        .map(|f| {
            let cap = if f.system != 0 { f.system } else { f.budget };
            if pack_best && cap <= PACKED_APART_FULL_MIN_BUDGET {
                return false;
            }
            let slack = if !pack_best {
                0
            } else if cap >= PACKED_APART_LOW_UNDER {
                PACKED_APART_SAFETY_SLACK
            } else {
                crate::cardmem::apart_slack(f)
            };
            cap.saturating_sub(f.used).saturating_sub(slack) > extra
        })
        .unwrap_or(false)
}

fn is_packed_float(desc: &D3D12_RESOURCE_DESC) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
    desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && desc.Format == DXGI_FORMAT_R11G11B10_FLOAT
}

fn half_the_size(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    let half = |side: u64, whole: u64| side == whole / 2 || side == whole.div_ceil(2);
    half(a.Width, b.Width) && half(a.Height.into(), b.Height.into())
}

/// Half-resolution `R11G11B10_FLOAT` textures shaders write (`UAV` or `RT+UAV`),
/// including odd sides halved down or up (`26-mandy` `light_of_half_a_size` &
/// `37-legend 89a1762`, GPL-3.0-or-later). The title traces water reflections into
/// a half-res UAV target and reads it before writing elsewhere; aliasing it causes
/// green/red water edges or rainbow canal patches.
fn is_half_packed_target(desc: &D3D12_RESOURCE_DESC, all: &[D3D12_RESOURCE_DESC]) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UAV,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
    let light = |d: &D3D12_RESOURCE_DESC| {
        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.Format == DXGI_FORMAT_R11G11B10_FLOAT
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1
    };
    light(desc)
        && desc.Flags.contains(UAV)
        && all.iter().any(|o| light(o) && half_the_size(desc, o))
}

/// Moves each member in `alone` that overlaps another member to the lowest
/// aligned free offset of its heap `(heap, size, alignment)` without moving any
/// other member.
fn apart_intervals(
    items: &[(usize, u64, u64)],
    alone: &[usize],
    offsets: &mut [u64],
    placed: &mut [Vec<(u64, u64, usize)>],
) -> usize {
    let mut moved = 0;
    for &i in alone {
        let (heap, size, alignment) = items[i];
        let there = &mut placed[heap];
        let free = |there: &[(u64, u64, usize)], at: u64| {
            there.iter().all(|&(from, to, j)| j == i || to <= at || from >= at + size)
        };
        if free(there, offsets[i]) {
            continue;
        }
        let at = std::iter::once(0)
            .chain(there.iter().filter(|p| p.2 != i).map(|p| p.1.next_multiple_of(alignment)))
            .filter(|&at| free(there, at))
            .min()
            .expect("the aligned end of the last interval is free");
        for p in there.iter_mut().filter(|p| p.2 == i) {
            *p = (at, at + size, i);
        }
        offsets[i] = at;
        moved += 1;
    }
    moved
}

fn pool_pack_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        true
    })
}

#[inline(always)]
const fn uhd_pack_on() -> bool {
    true
}

/// Geometry of a placed pool member passed to [`multi_order_pack`] (`20-tequila 53d17a9`, `W9C-8`).
#[derive(Clone, Copy)]
struct Packed {
    size: u64,
    alignment: u64,
    heap: usize,
    address: usize,
}

type Heaps = Vec<Vec<(u64, u64, usize)>>;

fn heaps_bytes<I: IntoIterator<Item = (u64, u64)>>(heaps: impl IntoIterator<Item = I>) -> u64 {
    heaps
        .into_iter()
        .map(|there| {
            let (top, alignment) =
                there.into_iter().fold((0u64, PAGE as u64), |(top, align), (end, a)| (top.max(end), align.max(a)));
            top.max(PAGE as u64).next_multiple_of(PAGE as u64).next_multiple_of(alignment)
        })
        .sum()
}

fn layout_respects(
    ones: &[Packed],
    offsets: &[u64],
    placed: &Heaps,
    shares: &[Vec<bool>],
    allow: impl Fn(usize, usize) -> u64,
) -> bool {
    placed.iter().all(|there| {
        there.iter().enumerate().all(|(k, &(a0, a1, i))| {
            offsets[i] == a0
                && a0 % ones[i].alignment.max(1) == 0
                && there[k + 1..].iter().all(|&(b0, b1, j)| {
                    let overlap = a1.min(b1).saturating_sub(a0.max(b0));
                    overlap == 0 || (shares[i][j] && shares[j][i] && overlap <= allow(i, j).min(allow(j, i)))
                })
        })
    })
}

/// Multi-order alias-pool packer (`20-tequila 53d17a9`, ported from VODKA v0.7.1, `W9C-8`):
/// tries size, physical-hint, and alignment/sharing orders via interval-sweep [`pack_offset`],
/// keeping the strictly smallest layout that passes [`layout_respects`].
#[allow(clippy::too_many_arguments)]
fn multi_order_pack(
    ones: &[Packed],
    heaps_n: usize,
    by_size: &[usize],
    phys_hint: &[u64],
    expanded: &[bool],
    shares: &[Vec<bool>],
    allow: impl Fn(usize, usize) -> u64,
    large: bool,
    fallback: (Vec<u64>, Heaps),
) -> (Vec<u64>, Heaps) {
    let n = ones.len();
    let total = |placed: &Heaps| {
        heaps_bytes(placed.iter().map(|there| there.iter().map(|p| (p.1, ones[p.2].alignment))))
    };
    let mut candidates = Vec::new();
    let mut run = |order: &[usize], hinted: bool| -> (Vec<u64>, Heaps) {
        let mut placed: Heaps = vec![Vec::new(); heaps_n];
        let mut offsets = vec![0u64; n];
        for &i in order {
            let one = &ones[i];
            let there = &mut placed[one.heap];
            let hint = hinted.then(|| phys_hint[i]);
            let at = pack_offset(one.size, one.alignment, hint, there, &mut candidates, |j| shares[i][j], |j| allow(i, j));
            offsets[i] = at;
            there.push((at, at + one.size, i));
        }
        (offsets, placed)
    };
    let mut trials: Vec<((Vec<u64>, Heaps), &'static str)> = Vec::new();
    trials.push((run(by_size, false), "size"));
    let mut by_phys: Vec<usize> = (0..n).collect();
    by_phys.sort_by_key(|&i| (expanded[i], phys_hint[i], std::cmp::Reverse(ones[i].size), ones[i].address));
    trials.push((run(&by_phys, true), "physical"));
    by_phys.sort_by_key(|&i| (expanded[i], std::cmp::Reverse(ones[i].size), phys_hint[i], ones[i].address));
    trials.push((run(&by_phys, true), "physical, largest first"));
    let mut order = by_size.to_vec();
    order.sort_by_key(|&i| std::cmp::Reverse(ones[i].alignment));
    let strategies = if large && n > 256 { 7 } else { 3 };
    for strategy in 0..strategies {
        match strategy {
            1 => order.sort_by_cached_key(|&i| shares[i].iter().filter(|&&b| b).count()),
            2 => order.sort_by_key(|&i| phys_hint[i]),
            3 => order.sort_by_key(|&i| std::cmp::Reverse(phys_hint[i])),
            4 => order.sort_by_key(|&i| ones[i].address),
            5 => order.sort_by_key(|&i| std::cmp::Reverse(ones[i].address)),
            6 => order.sort_by_cached_key(|&i| {
                let others = shares[i].iter().filter(|&&b| b).count() as u64;
                std::cmp::Reverse((ones[i].size / (1 + others), ones[i].size))
            }),
            _ => {}
        }
        trials.push((run(&order, false), "alignment/sharing"));
    }
    let before = total(&fallback.1);
    let mut best = fallback;
    let mut best_total = before;
    let mut kind = "size (greedy)";
    for (trial, name) in trials {
        let bytes = total(&trial.1);
        if bytes < best_total {
            if layout_respects(ones, &trial.0, &trial.1, shares, &allow) {
                best = trial;
                best_total = bytes;
                kind = name;
            } else {
                tracing::warn!(order = name, "alias pool packing: a candidate broke the overlap limits; not used");
            }
        }
    }
    tracing::debug!(members = n, before, best_total, saved = before - best_total, order = kind, "alias pool packing");
    best
}

fn pack_offset(
    size: u64,
    alignment: u64,
    phys_hint: Option<u64>,
    there: &[(u64, u64, usize)],
    candidates: &mut Vec<(u64, u64)>,
    shares: impl Fn(usize) -> bool,
    allow: impl Fn(usize) -> u64,
) -> u64 {
    let align = alignment.max(1);
    let fits = |at: u64| {
        there.iter().all(|&(from, to, j)| {
            to <= at || from >= at + size || (shares(j) && to.min(at + size) - from.max(at) <= allow(j))
        })
    };
    if let Some(hint) = phys_hint {
        let up = hint.next_multiple_of(align);
        if fits(up) {
            return up;
        }
        let down = (hint / align) * align;
        if down != up && fits(down) {
            return down;
        }
    }
    candidates.clear();
    for &(from, to, j) in there {
        let a = if shares(j) { allow(j) } else { 0 };
        if a < size && a < to - from {
            candidates.push(((from + a + 1).saturating_sub(size), to - a));
        }
    }
    candidates.sort_unstable();
    let mut at = 0;
    for &(start, end) in candidates.iter() {
        if at < start {
            break;
        }
        if at < end {
            at = end.next_multiple_of(align);
        }
    }
    debug_assert!(fits(at));
    at
}

/// Formats the pre-allocated/recycled slab layout log line with the active slab
/// size in MiB (`BNT-094`, avoiding hardcoded `"128 MiB slabs"` when `64 MiB`).
fn slab_layout_log_line(sb: u64) -> String {
    format!(
        "alias pool: satisfied layout with pre-allocated/recycled {} MiB slabs (V3-1.1.3)",
        sb >> 20
    )
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(
    members: &BTreeMap<usize, Member>,
    range: (usize, usize),
    placement: u64,
) -> Result<Layout, (Why, Vec<ID3D12Heap>)> {
    let host = crate::host::host().ok_or_else(|| (Why::NoHeap, Vec::new()))?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or_else(|| (Why::Busy, Vec::new()))?;
    // (The pages come in address order: `(vpage_va, physical_page)`.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(move |&(vpage, phys)| {
            let start = from.saturating_sub(vpage);
            let end = to.saturating_sub(vpage).min(PAGE);
            (phys, vpage, start, end)
        })
    };
    struct One {
        address: usize,
        bytes: u64,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
        twin: Option<D3D12_RESOURCE_DESC>,
        spans: Vec<([usize; 2], usize, usize)>,
    }
    let one_heap = crate::hostcaps::of(&host.device).heap_tier >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let is_intel = host.is_intel();
    let share_buffers = crate::cardmem::share_buffers();
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<(usize, usize, usize, usize)>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        if !m.fits(placement, range.1) {
            continue;
        }
        if !share_buffers && m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            continue;
        }
        if m.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && !texture_eligible(&m.desc, is_intel) {
            continue;
        }
        // One the title gave no pages has no memory of the pool's.
        let mut spans = Vec::new();
        for (page, vpage, start, end) in under(address, m.end) {
            if start < end {
                by_page.entry(page).or_default().push((ones.len(), vpage, start, end));
                spans.push((page, start, end));
            }
        }
        if spans.is_empty() {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&(idx, ..)| idx != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        ones.push(One {
            address,
            bytes: (m.end - address) as u64,
            desc: m.desc,
            size,
            alignment,
            heap: if one_heap { 0 } else { kind(&m.desc) },
            twin: m.twin,
            spans,
        });
    }
    let own_total: u64 = ones.iter().map(|o| o.size).sum();
    let budget = crate::cardmem::figures().map(|f| f.budget);
    if !crate::cardmem::share_pool_of(own_total, budget) && !rg_transient_alias_on() {
        tracing::debug!(
            own_mb = own_total >> 20,
            budget_mb = budget.map_or(0, |b| b >> 20),
            "alias pool: pool stays under 25% of budget; keeping private host copies (#6272)"
        );
        return Err((Why::NoHeap, Vec::new()));
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    let mut common: Vec<Vec<u64>> = vec![vec![0; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &(i, va_i, s_i, e_i) in there {
            for &(j, va_j, s_j, e_j) in there {
                if i != j && page_entries_alias(va_i, s_i, e_i, va_j, s_j, e_j) {
                    shares[i][j] = true;
                    let shared = e_i.min(e_j).saturating_sub(s_i.max(s_j)) as u64;
                    common[i][j] = common[i][j].saturating_add(shared);
                }
            }
        }
    }
    // W11A++-12 (`63-sixseven 5d44cdb`, VODKA #443): isolate shoreline
    // `R32G32B32A32_FLOAT` <-> `R11G11B10_FLOAT` pairs whose physical page
    // backing is not byte-for-byte identical, even under tight VRAM (8 GB)
    // where `limit_overlap` and `packed_apart` are skipped.
    let mut isolated_shoreline = 0usize;
    for (i, a) in ones.iter().enumerate() {
        if a.desc.Format != windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT {
            continue;
        }
        let a_end = a.address.saturating_add(a.bytes as usize);
        for (j, b) in ones.iter().enumerate() {
            if shares[i][j]
                && is_shoreline_float_pair(&a.desc, &b.desc)
                && !same_backing(&pages, (a.address, a_end), (b.address, b.address.saturating_add(b.bytes as usize)))
            {
                shares[i][j] = false;
                shares[j][i] = false;
                isolated_shoreline += 1;
            }
        }
    }
    if isolated_shoreline != 0 {
        tracing::info!(
            isolated = isolated_shoreline,
            "alias pool: separated partially overlapping shoreline float texture pairs"
        );
    }
    let limit_overlap = alias_overlap_limit();
    let keep_packed_apart = packed_apart_on();
    let raw_isolating = crate::rrraw::state::isolating();
    let rr_active = crate::dlss::rr_active();
    let raw_formats = RAW_REFLECTIONS.map(|f| f.0);
    let uint_small_flags: Vec<bool> = ones
        .iter()
        .map(|o| is_uint_or_small_alias_isolated(&o.desc, o.bytes))
        .collect();
    let uint_small_count = uint_small_flags.iter().filter(|&&f| f).count() as u64;
    if uint_small_count != 0 {
        UINT_SMALL_ISOLATED.fetch_add(uint_small_count, Relaxed);
        tracing::debug!(
            isolated = uint_small_count,
            "alias pool: isolated R8_UINT/R16_UINT and <=64 KiB textures (W20A-8)"
        );
    }
    let heaps_n = if one_heap { 1 } else { 3 };
    let pack_with = |isolate_packed: bool, isolate_raw: bool| -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>) {
        let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps_n];
        let mut offsets = vec![0u64; ones.len()];
        let isolated = |idx: usize, desc: &D3D12_RESOURCE_DESC| {
            uint_small_flags[idx]
                || (isolate_packed && is_packed_float(desc))
                || (isolate_raw && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && raw_formats.contains(&desc.Format.0))
                || is_dlss_rr_gbuffer_excluded(desc, rr_active)
        };
        if limit_overlap {
            // Overlap-limited packer: checks exact host byte overlap <= allowed_overlap(),
            // with `LARP_POOL_PACK` / `LARP_UHD_PACK` multi-order optimization (`20-tequila 53d17a9`).
            let allow = |i: usize, j: usize| -> u64 {
                if !shares[i][j] {
                    return 0;
                }
                if isolated(i, &ones[i].desc) || isolated(j, &ones[j].desc) {
                    return 0;
                }
                if incompatible_float_alias((&ones[i].desc, ones[i].bytes), (&ones[j].desc, ones[j].bytes), common[i][j]) {
                    return 0;
                }
                allowed_overlap(common[i][j], ones[i].bytes, ones[i].size, ones[j].bytes, ones[j].size)
            };
            let mut order: Vec<usize> = (0..ones.len()).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
            let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps_n];
            for &i in &order {
                let one = &ones[i];
                let there = &mut placed[one.heap];
                let at = ends[one.heap]
                    .iter()
                    .map(|&end| end.next_multiple_of(one.alignment))
                    .find(|&at| {
                        there.iter().all(|&(from, to, j)| {
                            to <= at
                                || from >= at + one.size
                                || (shares[i][j] && to.min(at + one.size) - from.max(at) <= allow(i, j))
                        })
                    })
                    .unwrap_or(0);
                offsets[i] = at;
                there.push((at, at + one.size, i));
                let end = at + one.size;
                let ends = &mut ends[one.heap];
                if let Err(spot) = ends.binary_search(&end) {
                    ends.insert(spot, end);
                }
            }
            let large = ones.len() <= 1024 && uhd_pack_on();
            let multi = (ones.len() <= 256 || large) && pool_pack_on();
            if multi {
                let mut unique: Vec<[usize; 2]> = by_page.keys().copied().collect();
                unique.sort_unstable();
                let page_off: HashMap<[usize; 2], u64> =
                    unique.iter().enumerate().map(|(k, &page)| (page, k as u64 * PAGE as u64)).collect();
                let phys_hint: Vec<u64> = ones
                    .iter()
                    .map(|o| {
                        o.spans
                            .iter()
                            .filter_map(|&(page, lo, _)| page_off.get(&page).map(|&base| base + lo as u64))
                            .min()
                            .unwrap_or(0)
                    })
                    .collect();
                let expanded: Vec<bool> = ones.iter().map(|o| o.size > o.bytes).collect();
                let packed: Vec<Packed> = ones
                    .iter()
                    .map(|o| Packed { size: o.size, alignment: o.alignment, heap: o.heap, address: o.address })
                    .collect();
                return multi_order_pack(
                    &packed,
                    heaps_n,
                    &order,
                    &phys_hint,
                    &expanded,
                    &shares,
                    allow,
                    large,
                    (offsets, placed),
                );
            }
        } else {
            // `18-larpcity-neo` O(n)-per-member BitMatrix packer (`FirstFit` default, or
            // `LARP_POOLHEAP_FIT=smallest` portfolio). Preserves `#443` `incompatible_float_alias`.
            let smallest = poolheap_fit_smallest();
            for heap_idx in 0..heaps_n {
                let of: Vec<usize> = (0..ones.len()).filter(|&i| ones[i].heap == heap_idx).collect();
                let m = of.len();
                if m == 0 {
                    continue;
                }
                let items: Vec<(u64, u64)> = of.iter().map(|&i| (ones[i].size, ones[i].alignment)).collect();
                let mut conflict = BitMatrix::new(m);
                for a in 0..m {
                    let ia = of[a];
                    let a_apart = isolated(ia, &ones[ia].desc);
                    for b in (a + 1)..m {
                        let ib = of[b];
                        let apart = !shares[ia][ib]
                            || a_apart
                            || isolated(ib, &ones[ib].desc)
                            || incompatible_float_alias(
                                (&ones[ia].desc, ones[ia].bytes),
                                (&ones[ib].desc, ones[ib].bytes),
                                common[ia][ib],
                            );
                        if apart {
                            conflict.set(a, b);
                            conflict.set(b, a);
                        }
                    }
                }
                let at = pack_heap_bitmatrix(&items, &conflict, smallest);
                for a in 0..m {
                    let i = of[a];
                    offsets[i] = at[a];
                    placed[heap_idx].push((at[a], at[a] + ones[i].size, i));
                }
            }
        }
        (offsets, placed)
    };
    let placed_bytes = |placed: &[Vec<(u64, u64, usize)>]| -> u64 {
        placed
            .iter()
            .map(|there| {
                let top = there
                    .iter()
                    .map(|p| p.1)
                    .max()
                    .unwrap_or(0)
                    .max(PAGE as u64)
                    .next_multiple_of(PAGE as u64);
                let align = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
                top.next_multiple_of(align)
            })
            .sum()
    };
    let packed_apart_members = if keep_packed_apart {
        ones.iter().filter(|o| is_packed_float(&o.desc)).count()
    } else {
        0
    };
    let pack = |isolate_packed: bool| pack_with(isolate_packed, false);
    let raw_member_bytes = if raw_isolating {
        let player_policy = AliasPolicy::new(None, keep_packed_apart);
        let raw_policy = player_policy.for_raw_reflections();
        raw_policy.optional_bytes(ones.iter().map(|o| (o.desc.Format.0, o.size)))
    } else {
        0
    };
    let (mut offsets, placed) = if raw_isolating {
        let (off_raw, pl_raw) = pack_with(keep_packed_apart, true);
        let (_, pl_plain) = pack_with(keep_packed_apart, false);
        let extra = placed_bytes(&pl_raw).saturating_sub(placed_bytes(&pl_plain));
        let figures = crate::cardmem::figures();
        let has_raw = ones.iter().any(|o| raw_formats.contains(&o.desc.Format.0));
        let player = AliasPolicy::new(None, keep_packed_apart);
        let chosen = by_policy(
            &player,
            true,
            |fmts| ones.iter().any(|o| fmts.contains(&o.desc.Format.0)),
            |policy| {
                let want_raw = !policy.raw.is_empty();
                let fits = if want_raw {
                    AliasPolicy::fits(figures, extra.max(if raw_member_bytes == 0 { 0 } else { extra }))
                } else {
                    true
                };
                if want_raw && has_raw && !fits {
                    Err(Why::NoHeap)
                } else if want_raw {
                    Ok((off_raw.clone(), pl_raw.clone()))
                } else {
                    Ok(pack(keep_packed_apart))
                }
            },
            || crate::rrraw::state::refuse_reads("too little video memory for their textures"),
        );
        chosen.unwrap_or_else(|_| pack(false))
    } else if packed_apart_members > 0 {
        let (off_apart, pl_apart) = pack(true);
        let (off_together, pl_together) = pack(false);
        let extra = placed_bytes(&pl_apart).saturating_sub(placed_bytes(&pl_together));
        let figures = crate::cardmem::figures();
        if packed_apart_fits_for(extra, figures, crate::cardmem::alias_pack_best()) {
            tracing::debug!(
                packed_apart = packed_apart_members,
                extra_mib = extra >> 20,
                "alias pool: R11G11B10_FLOAT members kept apart (LARP_POOL_PACKED_APART)"
            );
            (off_apart, pl_apart)
        } else {
            let (used_mb, budget_mb, system_mb) = figures
                .map_or((0, 0, 0), |f| (f.used >> 20, f.budget >> 20, f.system >> 20));
            let (mut off_half, mut pl_half) = (off_together, pl_together);
            let descs: Vec<D3D12_RESOURCE_DESC> = ones.iter().map(|o| o.desc).collect();
            let alone: Vec<usize> = (0..descs.len()).filter(|&i| is_half_packed_target(&descs[i], &descs)).collect();
            static LOGGED_PACKED_MEMBERS: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_PACKED_MEMBERS.swap(true, Relaxed) {
                let mut groups: std::collections::BTreeMap<(u64, u32, u16, u16, u32, i32, bool), (usize, u64)> =
                    std::collections::BTreeMap::new();
                for (i, o) in ones.iter().enumerate() {
                    if is_packed_float(&o.desc) {
                        let key = (
                            o.desc.Width,
                            o.desc.Height,
                            o.desc.DepthOrArraySize,
                            o.desc.MipLevels,
                            o.desc.Flags.0 as u32,
                            o.desc.Dimension.0,
                            alone.contains(&i),
                        );
                        let e = groups.entry(key).or_default();
                        e.0 += 1;
                        e.1 += o.size;
                    }
                }
                let summary = groups
                    .into_iter()
                    .map(|((w, h, d, m, f, dim, kept), (cnt, bytes))| {
                        format!(
                            "{w}x{h}x{d} m{m} d{dim} f{f:#x} x{cnt} ({}MiB){}",
                            bytes >> 20,
                            if kept { "*" } else { "" }
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                tracing::info!(
                    packed_members = packed_apart_members,
                    summary = %summary,
                    "alias pool: R11G11B10_FLOAT members (* = kept apart)"
                );
            }
            if alone.is_empty() {
                tracing::warn!(
                    packed_apart = packed_apart_members,
                    extra_mib = extra >> 20,
                    used_mb,
                    budget_mb,
                    system_mb,
                    "alias pool: no half-size R11G11B10_FLOAT targets found; keeping full format apart"
                );
                (off_apart, pl_apart)
            } else {
                let before = placed_bytes(&pl_half);
                let items: Vec<(usize, u64, u64)> = ones.iter().map(|o| (o.heap, o.size, o.alignment)).collect();
                let moved = apart_intervals(&items, &alone, &mut off_half, &mut pl_half);
                tracing::info!(
                    packed_apart = packed_apart_members,
                    extra_mib = extra >> 20,
                    half_alone = alone.len(),
                    half_moved = moved,
                    half_extra_mib = placed_bytes(&pl_half).saturating_sub(before) >> 20,
                    used_mb,
                    budget_mb,
                    system_mb,
                    "alias pool: full R11G11B10_FLOAT isolation skipped (tight VRAM budget); half-size UAV/RT+UAV targets kept apart"
                );
                (off_half, pl_half)
            }
        }
    } else {
        pack(false)
    };
    let nz = poolheap_not_zeroed_flag();
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [nz; 3]
    } else {
        [
            D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES | nz,
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | nz,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | nz,
        ]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut heap_for: Vec<usize> = ones.iter().map(|o| o.heap).collect();
    let mut held = 0u64;
    let sb = slab_bytes();
    let mut boot_hits = 0usize;
    let mut recycled_hits = 0usize;
    for (n, there) in placed.iter().enumerate() {
        let slabs = partition_into_slabs(there, |i| ones[i].alignment, sb);
        for (slab_size, alignment, members) in slabs {
            let heap_idx_out = heaps.len();
            let can_use_boot = one_heap && sb > 0 && slab_size <= sb && alignment <= BOOT_SLAB_ALIGN;
            let (heap, actual_bytes, already_counted) = if can_use_boot
                && let Some(h) = take_boot_slab()
            {
                boot_hits += 1;
                (h, sb, false)
            } else if one_heap
                && sb > 0
                && let Some((h, actual_sz)) = take_recycled_slab(&host.device, slab_size.next_multiple_of(alignment), alignment, nz)
            {
                recycled_hits += 1;
                (h, actual_sz, true)
            } else {
                let desc = D3D12_HEAP_DESC {
                    SizeInBytes: slab_size.next_multiple_of(alignment),
                    Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    Alignment: alignment,
                    Flags: flags[n],
                };
                let admission_res = crate::cardmem::admission::begin_unconditional(
                    crate::hostmem::Place::Card,
                    desc.SizeInBytes,
                );
                let t0 = crate::hitch::enabled().then(std::time::Instant::now);
                // SAFETY: plain creation; `reclaim_emergency` never acquires `poolheap::STATE`.
                let made: windows::core::Result<Option<ID3D12Heap>> =
                    crate::cardmem::commit::retry_d3d12_oom(
                        "poolheap::CreateHeap",
                        desc.SizeInBytes,
                        || {
                            let mut heap: Option<ID3D12Heap> = None;
                            unsafe { host.device.CreateHeap(&desc, &mut heap) }.map(|()| heap)
                        },
                    );
                if let Some(t0) = t0 {
                    crate::hitch::record_extra(
                        crate::hitch::Extra::CreateHeap,
                        t0.elapsed().as_micros() as u64,
                        desc.SizeInBytes,
                    );
                }
                let Some(heap) = made.as_ref().ok().and_then(Clone::clone) else {
                    drop(admission_res);
                    tracing::warn!(
                        error = ?made.err(),
                        bytes = desc.SizeInBytes,
                        "alias pool: no heap for its host copies: each gets memory of its own"
                    );
                    return Err((Why::NoHeap, heaps));
                };
                if let Some(r) = admission_res {
                    r.commit();
                }
                crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Critical);
                (heap, desc.SizeInBytes, false)
            };
            if !already_counted {
                crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
            }
            crate::host::name(&heap, || {
                format!("the alias pool {:#x}+{:#x}, slab {heap_idx_out}", range.0, range.1 - range.0)
            });
            for (new_off, idx) in members {
                offsets[idx] = new_off;
                heap_for[idx] = heap_idx_out;
            }
            held += actual_bytes;
            heaps.push(heap);
        }
    }
    if boot_hits > 0 || recycled_hits > 0 {
        tracing::info!(
            boot_hits,
            recycled_hits,
            slab_mb = sb >> 20,
            total_slabs = heaps.len(),
            held_mb = held >> 20,
            "{}",
            slab_layout_log_line(sb)
        );
    }
    // Pack single-plane colour twins of depth+UAV pool members into a separate
    // sibling alias heap using the exact same physical-page `shares` graph: a
    // twin never overlaps its own depth texture (separate heap) and overlaps
    // another twin only where their parent depth textures share a physical page.
    struct TwinOne {
        one_idx: usize,
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
    }
    let mut twin_ones: Vec<TwinOne> = Vec::new();
    for (idx, o) in ones.iter().enumerate() {
        let Some(tdesc) = o.twin else { continue };
        // SAFETY: plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[tdesc]) };
        if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
            continue;
        }
        twin_ones.push(TwinOne {
            one_idx: idx,
            address: o.address,
            desc: tdesc,
            size: info.SizeInBytes,
            alignment: info.Alignment.max(PAGE as u64),
        });
    }
    let mut twin_heap: Option<LazyTwin<ID3D12Heap>> = None;
    let mut twin_places: HashMap<usize, (u64, u64, D3D12_RESOURCE_DESC)> = HashMap::new();
    let mut twin_own = 0u64;
    let mut twin_held = 0u64;
    if !twin_ones.is_empty() {
        let mut torder: Vec<usize> = (0..twin_ones.len()).collect();
        torder.sort_by_key(|&k| (std::cmp::Reverse(twin_ones[k].size), twin_ones[k].address));
        let mut tplaced: Vec<(u64, u64, usize, u64)> = Vec::new();
        let mut tends: Vec<u64> = vec![0];
        let mut toffsets = vec![0u64; twin_ones.len()];
        for &k in &torder {
            let t = &twin_ones[k];
            let i = t.one_idx;
            let at = tends
                .iter()
                .map(|&end| end.next_multiple_of(t.alignment))
                .find(|&at| {
                    tplaced.iter().all(|&(from, to, j, j_size)| {
                        if to <= at || from >= at + t.size {
                            return true;
                        }
                        if !shares[i][j] {
                            return false;
                        }
                        if !limit_overlap {
                            return true;
                        }
                        let overlap = to.min(at + t.size) - from.max(at);
                        overlap
                            <= allowed_overlap(
                                common[i][j],
                                ones[i].bytes,
                                t.size,
                                ones[j].bytes,
                                j_size,
                            )
                    })
                })
                .unwrap_or(0);
            toffsets[k] = at;
            tplaced.push((at, at + t.size, i, t.size));
            let end = at + t.size;
            if let Err(spot) = tends.binary_search(&end) {
                tends.insert(spot, end);
            }
        }
        let top = tplaced.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let talign = twin_ones.iter().map(|t| t.alignment).max().unwrap_or(PAGE as u64);
        let tdesc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(talign),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: talign,
            Flags: (if one_heap { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES })
                | poolheap_not_zeroed_flag(),
        };
        twin_own = twin_ones.iter().map(|t| t.size).sum();
        for (k, t) in twin_ones.iter().enumerate() {
            twin_places.insert(t.address, (toffsets[k], t.size, t.desc));
        }
        let mut lazy = LazyTwin::Pending(tdesc);
        if lazy_twin_heap() {
            let deferred_heaps = TWIN_DEFERRED_COUNT.fetch_add(1, Relaxed) + 1;
            let total_deferred = TWIN_DEFERRED_BYTES.fetch_add(tdesc.SizeInBytes, Relaxed) + tdesc.SizeInBytes;
            tracing::info!(
                range = ?range,
                members = twin_places.len(),
                twin_own_mb = twin_own >> 20,
                deferred_mb = tdesc.SizeInBytes >> 20,
                deferred_heaps,
                total_deferred_mb = total_deferred >> 20,
                "alias pool: deferred depth-twin CreateHeap until first twin request (LARP_LAZY_TWIN_HEAP=0 disables)"
            );
            twin_heap = Some(lazy);
        } else if lazy
            .get_or_create(|d| {
                create_twin_heap(
                    host,
                    d,
                    "poolheap::CreateHeap(twin)",
                    || format!("the alias pool {:#x}+{:#x}, depth twins", range.0, range.1 - range.0),
                    "alias pool: no heap for depth twins: each twin gets memory of its own",
                )
            })
            .is_some()
        {
            twin_held = tdesc.SizeInBytes;
            TWIN_CREATED_COUNT.fetch_add(1, Relaxed);
            TWIN_CREATED_BYTES.fetch_add(twin_held, Relaxed);
            twin_heap = Some(lazy);
        } else {
            twin_own = 0;
            twin_places.clear();
        }
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    let saved_bytes = own
        .saturating_sub(held)
        .saturating_add(twin_own.saturating_sub(twin_held));
    ALIAS_SAVED_BYTES.store(saved_bytes, Relaxed);
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_update(Relaxed, Relaxed, |n| n.checked_add(1)).expect("layout IDs exhausted");
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    LAST[3].store(twin_own, Relaxed);
    LAST[4].store(twin_held, Relaxed);
    LAST_LAYOUT_ID.store(id, Relaxed);
    let rr_gbuffer_excluded = rr_active && !crate::cardmem::share_pool();
    tracing::info!(
        members = ones.len(),
        own_mb = own >> 20,
        held_mb = held >> 20,
        poolheap_alias_saved_mib = saved_bytes >> 20,
        rg_transient_alias = rg_transient_alias_on(),
        rr_gbuffer_excluded,
        uint_small_isolated = UINT_SMALL_ISOLATED.load(Relaxed),
        heaps = heaps.len(),
        "alias pool: layout complete (poolheap_alias_saved_mib={})",
        saved_bytes >> 20,
    );
    tracing::debug!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s); depth twins: {} members, {} MB with memory of its own each, {} MB in {} heap(s); \
         members overlapping only where the title has them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
        twin_places.len(),
        twin_own >> 20,
        twin_held >> 20,
        usize::from(twin_held > 0),
    );
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: heap_for[i], offset: offsets[i], size: o.size, desc: o.desc }))
        .collect();
    Ok(Layout {
        id,
        range,
        placement,
        heaps,
        places,
        twin_heap,
        twin_places,
        live_tokens: Arc::new(AtomicU32::new(0)),
    })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
pub(crate) fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

// --- 18-larpcity-neo BitMatrix + O(n) FirstFit/BestFitGap + DSATUR/Clique packer ---

/// Wave B.5 (D-OFF #8): auto-select `smallest` tighter VRAM packing on
/// `low_vram()` cards (`<=10 GiB`), while keeping fast packing on `>=12 GiB`.
fn poolheap_fit_smallest() -> bool {
    static SMALLEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SMALLEST.get_or_init(|| match std::env::var("LARP_POOLHEAP_FIT").ok().as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("smallest") => true,
        Some(v) if !v.is_empty() => false,
        _ => crate::cardmem::low_vram(),
    })
}

struct BitMatrix {
    words: usize,
    bits: Vec<u64>,
}

impl BitMatrix {
    fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        Self { words, bits: vec![0; n * words] }
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize) {
        self.bits[i * self.words + (j >> 6)] |= 1u64 << (j & 63);
    }

    #[inline]
    fn test(&self, i: usize, j: usize) -> bool {
        (self.bits[i * self.words + (j >> 6)] >> (j & 63)) & 1 != 0
    }

    #[inline]
    fn row(&self, i: usize) -> &[u64] {
        let start = i * self.words;
        &self.bits[start..start + self.words]
    }
}

#[derive(Clone, Copy)]
struct TakenSpan {
    from: u64,
    to: u64,
    item: u32,
}

#[derive(Default)]
struct EvalScratch {
    placed: Vec<TakenSpan>,
    apart: Vec<TakenSpan>,
    ends: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FitMode {
    FirstFit,
    BestFitGap,
}

fn eval_order(
    mode: FitMode,
    items: &[(u64, u64)],
    conflict: &BitMatrix,
    order: &[u32],
    at: &mut [u64],
    s: &mut EvalScratch,
) -> u64 {
    s.placed.clear();
    if s.placed.capacity() < order.len() {
        s.placed.reserve(order.len() - s.placed.capacity());
    }
    s.apart.resize(order.len(), TakenSpan { from: 0, to: 0, item: 0 });
    s.ends.clear();
    s.ends.push(0);
    let mut top = 0u64;
    for &i in order {
        let (size, align) = items[i as usize];
        let row = conflict.row(i as usize);
        let mut apart_n = 0usize;
        for &t in &s.placed {
            s.apart[apart_n] = t;
            apart_n += ((row[(t.item as usize) >> 6] >> (t.item & 63)) & 1) as usize;
        }
        let pow2 = align.is_power_of_two();
        let mask = align.saturating_sub(1);
        let mut below = 0usize;
        let mut reach = 0u64;
        let mut best = 0u64;
        let mut best_gap = u64::MAX;
        let mut found = false;
        for &end in &s.ends {
            let candidate = if pow2 { (end + mask) & !mask } else { end.next_multiple_of(align.max(1)) };
            while below < apart_n && s.apart[below].from < candidate + size {
                reach = reach.max(s.apart[below].to);
                below += 1;
            }
            if reach > candidate {
                continue;
            }
            if mode == FitMode::FirstFit {
                best = candidate;
                break;
            } else {
                let gap = if below < apart_n { s.apart[below].from - (candidate + size) } else { u64::MAX };
                if !found || gap < best_gap {
                    best = candidate;
                    best_gap = gap;
                    found = true;
                }
            }
        }
        at[i as usize] = best;
        let t = TakenSpan { from: best, to: best + size, item: i };
        let pos = s.placed.partition_point(|x| x.from <= t.from);
        s.placed.insert(pos, t);
        if let Err(spot) = s.ends.binary_search(&t.to) {
            s.ends.insert(spot, t.to);
        }
        top = top.max(t.to);
    }
    top
}

fn heavy_clique(items: &[(u64, u64)], conflict: &BitMatrix, by_size: &[u32]) -> (u64, Vec<u32>) {
    const SEEDS: usize = 64;
    let n = items.len();
    let words = conflict.words;
    let mut best_bytes = 0u64;
    let mut best_items = Vec::new();
    let mut open = vec![0u64; words];
    for &seed in by_size.iter().take(SEEDS.min(n)) {
        let mut bytes = items[seed as usize].0;
        let mut clique = vec![seed];
        open.copy_from_slice(conflict.row(seed as usize));
        loop {
            let mut pick = n;
            for k in 0..words {
                let mut bits = open[k];
                while bits != 0 {
                    let j = k * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if pick == n || items[j].0 > items[pick].0 {
                        pick = j;
                    }
                }
            }
            if pick == n {
                break;
            }
            bytes += items[pick].0;
            clique.push(pick as u32);
            let row = conflict.row(pick);
            for k in 0..words {
                open[k] &= row[k];
            }
        }
        if bytes > best_bytes {
            best_bytes = bytes;
            best_items = clique;
        }
    }
    (best_bytes, best_items)
}

fn dsatur_order(items: &[(u64, u64)], conflict: &BitMatrix, mut left: Vec<u64>) -> Vec<u32> {
    let n = items.len();
    let mut sat = vec![0u64; n];
    let mut taken = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let mut pick = n;
        for j in 0..n {
            if taken[j] {
                continue;
            }
            if pick == n
                || sat[j] > sat[pick]
                || (sat[j] == sat[pick]
                    && (left[j] > left[pick] || (left[j] == left[pick] && items[j].0 > items[pick].0)))
            {
                pick = j;
            }
        }
        taken[pick] = true;
        order.push(pick as u32);
        let row = conflict.row(pick);
        for (k, &word) in row.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let j = k * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                sat[j] += items[pick].0;
                left[j] = left[j].saturating_sub(items[pick].0);
            }
        }
    }
    order
}

fn promoted(order: &[u32], first: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(order.len());
    out.extend_from_slice(first);
    for &i in order {
        if !first.contains(&i) {
            out.push(i);
        }
    }
    out
}

fn pack_heap_bitmatrix(items: &[(u64, u64)], conflict: &BitMatrix, smallest: bool) -> Vec<u64> {
    let n = items.len();
    let mut best_at = vec![0u64; n];
    if n == 0 {
        return best_at;
    }
    let mut scratch = EvalScratch::default();
    let mut by_size: Vec<u32> = (0..n as u32).collect();
    by_size.sort_by_key(|&i| (std::cmp::Reverse(items[i as usize].0), i));
    let reference = eval_order(FitMode::FirstFit, items, conflict, &by_size, &mut best_at, &mut scratch);
    if !smallest {
        return best_at;
    }
    let mut best_top = reference;
    let (bound, mut clique_first) = heavy_clique(items, conflict, &by_size);
    if best_top <= bound {
        return best_at;
    }
    let mut best_order = by_size.clone();
    let mut best_mode = FitMode::FirstFit;
    let mut trial_at = vec![0u64; n];
    let mut attempt = |order: &[u32], mode: FitMode, best_top: &mut u64, best_at: &mut Vec<u64>, best_order: &mut Vec<u32>, best_mode: &mut FitMode, trial_at: &mut Vec<u64>| {
        let top = eval_order(mode, items, conflict, order, trial_at, &mut scratch);
        if top < *best_top {
            *best_top = top;
            best_at.copy_from_slice(trial_at);
            best_order.clear();
            best_order.extend_from_slice(order);
            *best_mode = mode;
        }
    };
    attempt(&by_size, FitMode::BestFitGap, &mut best_top, &mut best_at, &mut best_order, &mut best_mode, &mut trial_at);
    if best_top <= bound {
        return best_at;
    }
    let mut weight = vec![0u64; n];
    for i in 0..n {
        for (k, &word) in conflict.row(i).iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let j = k * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                weight[i] += items[j].0;
            }
        }
    }
    clique_first.sort_by_key(|&i| (std::cmp::Reverse(items[i as usize].0), i));
    let mut by_align: Vec<u32> = (0..n as u32).collect();
    by_align.sort_by_key(|&i| (std::cmp::Reverse(items[i as usize].1), std::cmp::Reverse(items[i as usize].0), i));
    let mut by_weight: Vec<u32> = (0..n as u32).collect();
    by_weight.sort_by_key(|&i| (std::cmp::Reverse(weight[i as usize]), std::cmp::Reverse(items[i as usize].0), i));
    let mut by_sum: Vec<u32> = (0..n as u32).collect();
    by_sum.sort_by_key(|&i| (std::cmp::Reverse(items[i as usize].0 + weight[i as usize]), i));
    let orders = [
        by_align,
        by_weight,
        by_sum,
        promoted(&by_size, &clique_first),
        dsatur_order(items, conflict, weight),
    ];
    for order in &orders {
        for mode in [FitMode::FirstFit, FitMode::BestFitGap] {
            if best_top <= bound {
                return best_at;
            }
            attempt(order, mode, &mut best_top, &mut best_at, &mut best_order, &mut best_mode, &mut trial_at);
        }
    }
    let critical = |order: &[u32], where_at: &[u64]| -> u32 {
        let mut c = order[0];
        for &i in order {
            if where_at[i as usize] + items[i as usize].0 > where_at[c as usize] + items[c as usize].0 {
                c = i;
            }
        }
        c
    };
    let mut walk = best_order.clone();
    let mut walk_at = best_at.clone();
    for _ in 0..8 {
        if best_top <= bound {
            break;
        }
        let c = critical(&walk, &walk_at);
        if walk[0] == c {
            break;
        }
        walk = promoted(&walk, &[c]);
        attempt(&walk, best_mode, &mut best_top, &mut best_at, &mut best_order, &mut best_mode, &mut trial_at);
        walk_at.copy_from_slice(&trial_at);
    }
    let mut walk = best_order.clone();
    let mut walk_at = best_at.clone();
    for _ in 0..4 {
        if best_top <= bound {
            break;
        }
        let mut chain = vec![critical(&walk, &walk_at)];
        loop {
            let c = *chain.last().unwrap() as usize;
            let mut under = n;
            for j in 0..n {
                if conflict.test(c, j)
                    && walk_at[j] + items[j].0 <= walk_at[c]
                    && (under == n || walk_at[j] + items[j].0 > walk_at[under] + items[under].0)
                {
                    under = j;
                }
            }
            if under == n || chain.contains(&(under as u32)) {
                break;
            }
            chain.push(under as u32);
        }
        chain.reverse();
        let next = promoted(&walk, &chain);
        if next == walk {
            break;
        }
        walk = next;
        attempt(&walk, best_mode, &mut best_top, &mut best_at, &mut best_order, &mut best_mode, &mut trial_at);
        walk_at.copy_from_slice(&trial_at);
    }
    best_at
}

/// Two entries mapped to the same physical 64 KiB page genuinely alias if they
/// live at different virtual pages (remapped physical page) or if their byte
/// ranges within the same virtual page overlap. Sub-64 KiB resources packed
/// side-by-side inside the same virtual page do NOT alias and can be live together.
fn page_entries_alias(va_a: usize, s_a: usize, e_a: usize, va_b: usize, s_b: usize, e_b: usize) -> bool {
    va_a != va_b || (s_a < e_b && s_b < e_a)
}

/// Concise release-safe `INFO` summary emitted every 5 s when `LARP_LITE_DIAG=1`.
pub(crate) fn report_lite() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    tracing::info!(
        "lite-diag poolheap (on: {}, rg_alias: {}): layouts {}, last {} members ({} MB own -> {} MB heap), poolheap_alias_saved_mib={}, placed tex/buf/twin {}/{}/{}, fallback late/unlike/refused {}/{}/{}, evicted {} ({} MB), unevicted {}",
        u8::from(crate::cardmem::share_pool()),
        u8::from(rg_transient_alias_on()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        poolheap_alias_saved_mib(),
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[PLACED_TWINS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[EVICTED],
        c[EVICTED_BYTES] >> 20,
        c[NOT_EVICTED],
    );
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps (depth twins: {} MB own -> {} MB in heap; lazy \
         twin heaps deferred {} [{} MB], materialized {} [{} MB]); \
         host copies placed in a heap since the start: {} textures, {} buffers, {} twins; made with memory of their own: \
         {} not in the layout (made after it), {} of another description than laid out, {} whose placement the host refused \
         (each expected 0); layouts put off because the pages' table was busy {}, heaps refused {}; evicted {} ({} MB), \
         left unevicted {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        LAST[3].load(Relaxed) >> 20,
        LAST[4].load(Relaxed) >> 20,
        TWIN_DEFERRED_COUNT.load(Relaxed),
        TWIN_DEFERRED_BYTES.load(Relaxed) >> 20,
        TWIN_CREATED_COUNT.load(Relaxed),
        TWIN_CREATED_BYTES.load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[PLACED_TWINS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
        c[EVICTED],
        c[EVICTED_BYTES] >> 20,
        c[NOT_EVICTED],
    );
    shared_depth::report();
}

/// Shared-address aliasing for single-plane depth+UAV textures and their colour
/// twins outside the alias pool (e.g. the title's 104 local-light shadow-cache
/// slots, each hosting 3 mutually-exclusive shapes at the exact same
/// `Backing::Address`: 1-slice spot, 3-slice paraboloid, 6-slice cube).
///
/// Packs all multi-sibling addresses into one shared depth heap and one shared
/// twin heap (disjoint across distinct addresses; overlapping ONLY across
/// shapes registered at the exact same title address), cutting 531.5 MiB across
/// 624 committed allocations down to 236.0 MiB across 2 heaps (-295.5 MiB VRAM).
pub(crate) mod shared_depth {
    use super::*;

    struct Sibling {
        object: usize,
        desc: D3D12_RESOURCE_DESC,
        casts: Box<[u32]>,
        twin: Option<D3D12_RESOURCE_DESC>,
    }

    pub(super) struct TwinBatch<H = ID3D12Heap> {
        pub(super) state: LazyTwin<H>,
        pub(super) slots_live: usize,
        pub(super) slots_total: usize,
        pub(super) twin_own_bytes: u64,
        pub(super) twin_total_bytes: u64,
    }

    struct Slot {
        depth_heap: ID3D12Heap,
        depth_offset: u64,
        depth_bytes: u64,
        twin_batch: u64,
        twin_offset: u64,
        twin_bytes: u64,
    }

    #[derive(Default)]
    struct SharedState {
        by_addr: HashMap<usize, Vec<Sibling>>,
        slots: HashMap<usize, Slot>,
        twin_heaps: HashMap<u64, TwinBatch>,
        next_batch_id: u64,
        refused: std::collections::HashSet<usize>,
        /// Unique addresses deferred before `poolheap::has_laid_out()` flips true.
        /// Kept separate from `refused` so they rejoin `pending_addrs` once layout completes (`BNT-068`).
        pre_layout_deferred: std::collections::HashSet<usize>,
    }

    /// Cap on individual shared-depth addresses committed during the brief
    /// pre-layout boot window before `poolheap::has_laid_out()` flips true.
    /// Prevents a loading-screen `make_waiting` call from eagerly allocating
    /// 146 MiB of shadow-cache heaps before the 608 MiB hot RT alias pool
    /// claims dedicated VRAM, while bounding worst-case committed fallback.
    const PRE_LAYOUT_COMMIT_LIMIT: usize = 8;

    #[inline]
    pub(super) fn should_defer_before_layout(laid_out: bool, deferred: usize) -> bool {
        !laid_out && deferred < PRE_LAYOUT_COMMIT_LIMIT
    }

    pub(super) fn release_twin_batch<H>(
        batches: &mut HashMap<u64, TwinBatch<H>>,
        batch_id: u64,
    ) -> Option<TwinBatch<H>> {
        let remove = if let Some(batch) = batches.get_mut(&batch_id) {
            batch.slots_live = batch.slots_live.saturating_sub(1);
            batch.slots_live == 0
        } else {
            false
        };
        remove.then(|| batches.remove(&batch_id)).flatten()
    }

    fn retire_placed_heaps(heaps: Vec<(u64, ID3D12Heap)>) {
        for (bytes, heap) in heaps {
            crate::host::retire_as(
                crate::host::Retiring::PlacedHeap,
                bytes,
                heap_dropper::OffThreadHeaps(vec![heap]),
            );
        }
    }
    // SAFETY: D3D12 heaps are free-threaded.
    unsafe impl Send for SharedState {}

    static SHARED: Mutex<Option<SharedState>> = Mutex::new(None);
    // 0=layouts, 1=addrs, 2=depth_placed, 3=twin_placed, 4=depth_own_bytes,
    // 5=depth_heap_bytes, 6=twin_own_bytes, 7=twin_heap_bytes, 8=refused
    static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
    // Diagnostic barrier counters for aliased depth textures:
    // 0=undef_or_discard, 1=keep_to_dsv_write, 2=keep_to_uav
    #[cfg(feature = "diagnostics")]
    static DEPTH_BARRIERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_depth_barrier(kind: usize) {
        if let Some(c) = DEPTH_BARRIERS.get(kind) {
            c.fetch_add(1, Relaxed);
        }
    }

    fn decide_enabled(env: Option<bool>, share_pool: bool, ultra_low_vram: bool) -> bool {
        match env {
            Some(v) => v,
            None => share_pool || ultra_low_vram,
        }
    }

    fn enabled() -> bool {
        static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        static LOGGED: std::sync::Once = std::sync::Once::new();
        let env = *ENV.get_or_init(|| match std::env::var("LARP_SHARE_DEPTH_ALIAS").ok().as_deref().map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("1") || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") => Some(true),
            Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no") => Some(false),
            _ => None,
        });
        let share_pool = crate::cardmem::share_pool();
        let ultra_low_vram = crate::cardmem::cached_figures()
            .or_else(crate::cardmem::figures)
            .is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget));
        let on = decide_enabled(env, share_pool, ultra_low_vram);
        LOGGED.call_once(|| {
            tracing::info!(
                on,
                share_pool,
                ultra_low_vram,
                "shared-address depth alias: gate resolved (LARP_SHARE_DEPTH_ALIAS=0 disables)"
            );
        });
        on
    }

    #[cfg(test)]
    #[test]
    fn depth_alias_gate_decouples_ultra_low_vram_and_honors_env() {
        assert!(!decide_enabled(Some(false), true, true));
        assert!(decide_enabled(Some(true), false, false));
        assert!(decide_enabled(None, true, false));
        assert!(decide_enabled(None, false, true));
        assert!(!decide_enabled(None, false, false));
    }

    /// Assigns `(twin_batch, twin_offset, twin_bytes)` for a slot inside `ensure_slot`.
    /// Depth-only addresses (`twin_map` missing) stay at batch `0` so they never hold
    /// a lazy twin heap alive or prevent an all-depth-only layout from skipping twin creation.
    #[inline]
    pub(super) fn assign_twin_slot(
        batch_id: Option<u64>,
        twin_map: &HashMap<usize, (u64, u64)>,
        addr: usize,
    ) -> (u64, u64, u64) {
        match (batch_id, twin_map.get(&addr).copied()) {
            (Some(bid), Some((off, bytes))) if bytes > 0 => (bid, off, bytes),
            _ => (0, 0, 0),
        }
    }

    /// Registers a non-poolheap single-plane depth texture object created at
    /// `address` (both `DEPTH_AND_UNORDERED` with a colour twin and depth-only
    /// DSVs such as `WL3-M1` `shadow_by_drawing` with `twin: None`).
    pub(crate) fn member(
        object: usize,
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        casts: Box<[u32]>,
        twin: Option<D3D12_RESOURCE_DESC>,
    ) {
        if address == 0 || crate::regions::pool_range_of(address).is_some() {
            return;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.get_or_insert_with(SharedState::default);
        let list = st.by_addr.entry(address).or_default();
        if !list.iter().any(|s| s.object == object) {
            list.push(Sibling { object, desc, casts, twin });
        }
    }

    /// Unregisters a released resource object at `address`.
    pub(crate) fn gone(object: usize, address: usize) {
        if address == 0 {
            return;
        }
        let mut retired_heaps: Vec<(u64, ID3D12Heap)> = Vec::new();
        {
            let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
            let Some(st) = g.as_mut() else { return };
            if let Some(list) = st.by_addr.get_mut(&address) {
                list.retain(|s| s.object != object);
                if list.is_empty() {
                    st.by_addr.remove(&address);
                    if let Some(slot) = st.slots.remove(&address) {
                        retired_heaps.push((slot.depth_bytes, slot.depth_heap));
                        if let Some(batch) = release_twin_batch(&mut st.twin_heaps, slot.twin_batch)
                            && let Some(heap) = batch.state.take_ready()
                        {
                            retired_heaps.push((batch.twin_total_bytes, heap));
                        }
                    }
                    st.refused.remove(&address);
                    st.pre_layout_deferred.remove(&address);
                }
            }
        }
        retire_placed_heaps(retired_heaps);
    }

    /// Packs a set of `(addr, size, align)` groups disjointly into aligned offsets
    /// (largest first), returning `(total_bytes, max_align, Vec<(addr, offset, size)>)`.
    pub(crate) fn pack_disjoint(mut groups: Vec<(usize, u64, u64)>) -> (u64, u64, Vec<(usize, u64, u64)>) {
        groups.sort_by_key(|&(addr, size, _)| (std::cmp::Reverse(size), addr));
        let mut cursor = 0u64;
        let mut max_align = PAGE as u64;
        let mut placed = Vec::with_capacity(groups.len());
        for (addr, size, align) in groups {
            let align = align.max(PAGE as u64);
            max_align = max_align.max(align);
            let offset = cursor.next_multiple_of(align);
            placed.push((addr, offset, size));
            cursor = offset + size;
        }
        let total = cursor.max(PAGE as u64).next_multiple_of(max_align);
        (total, max_align, placed)
    }

    fn ensure_slot(st: &mut SharedState, address: usize) -> (bool, Vec<(u64, ID3D12Heap)>) {
        if st.slots.contains_key(&address) {
            return (true, Vec::new());
        }
        if st.refused.contains(&address) {
            return (false, Vec::new());
        }
        if st.by_addr.get(&address).is_none_or(|v| v.len() < 2) {
            return (false, Vec::new());
        }
        // Defer shared-depth heap creation until the main alias pool has laid
        // out (matching `makeahead.rs:109`). On tight-VRAM GPUs where residency
        // priorities are disabled (e.g. 3 GB Maxwell), allocating 146 MiB of
        // shadow-cache heaps before the 608 MiB hot RT alias pool shifts WDDM
        // placement and regresses steady-state FPS (~-8..-10%, -1.2..-1.6W).
        if should_defer_before_layout(crate::poolheap::has_laid_out(), st.pre_layout_deferred.len()) {
            let is_new = st.pre_layout_deferred.insert(address);
            let deferred = st.pre_layout_deferred.len();
            let registered = st.by_addr.len();
            if is_new && (deferred == 1 || deferred == PRE_LAYOUT_COMMIT_LIMIT) {
                tracing::info!(
                    address = format_args!("{address:#x}"),
                    deferred,
                    limit = PRE_LAYOUT_COMMIT_LIMIT,
                    registered,
                    "shared-address depth alias: deferred heap creation until alias pool layout completes"
                );
            }
            return (false, Vec::new());
        }
        let Some(host) = crate::host::host() else {
            return (false, Vec::new());
        };
        // Batch-lay-out all currently-registered multi-sibling addresses without a slot
        // so all 104 shadow-cache slots share a single depth heap + a single twin heap.
        let pending_addrs: Vec<usize> = st
            .by_addr
            .iter()
            .filter(|&(addr, v)| v.len() >= 2 && !st.slots.contains_key(addr) && !st.refused.contains(addr))
            .map(|(&addr, _)| addr)
            .collect();
        if pending_addrs.is_empty() {
            return (false, Vec::new());
        }
        let mut depth_groups: Vec<(usize, u64, u64)> = Vec::with_capacity(pending_addrs.len());
        let mut twin_groups: Vec<(usize, u64, u64)> = Vec::with_capacity(pending_addrs.len());
        let mut depth_own_sum = 0u64;
        let mut twin_own_sum = 0u64;
        let mut sibling_total = 0usize;
        for &addr in &pending_addrs {
            let Some(sibs) = st.by_addr.get(&addr) else { continue };
            let (mut d_max_size, mut d_max_align) = (0u64, PAGE as u64);
            let (mut t_max_size, mut t_max_align) = (0u64, PAGE as u64);
            let mut ok = true;
            let mut local_d_own = 0u64;
            let mut local_t_own = 0u64;
            for s in sibs {
                // SAFETY: plain query on a live device.
                let di = unsafe { host.device.GetResourceAllocationInfo(0, &[s.desc]) };
                if di.SizeInBytes == u64::MAX || di.Alignment == 0 {
                    ok = false;
                    break;
                }
                let cast = castable_info(host, &s.desc, &s.casts);
                let ds = di.SizeInBytes.max(cast.map_or(0, |c| c.0));
                let da = di.Alignment.max(cast.map_or(0, |c| c.1)).max(PAGE as u64);
                d_max_size = d_max_size.max(ds);
                d_max_align = d_max_align.max(da);
                local_d_own += ds;

                if let Some(twin_desc) = s.twin {
                    // SAFETY: plain query on a live device.
                    let ti = unsafe { host.device.GetResourceAllocationInfo(0, &[twin_desc]) };
                    if ti.SizeInBytes == u64::MAX || ti.Alignment == 0 {
                        ok = false;
                        break;
                    }
                    let ts = ti.SizeInBytes;
                    let ta = ti.Alignment.max(PAGE as u64);
                    t_max_size = t_max_size.max(ts);
                    t_max_align = t_max_align.max(ta);
                    local_t_own += ts;
                }
            }
            if !ok || d_max_size == 0 {
                st.refused.insert(addr);
                continue;
            }
            depth_groups.push((addr, d_max_size, d_max_align));
            if t_max_size > 0 {
                twin_groups.push((addr, t_max_size, t_max_align));
                twin_own_sum += local_t_own;
            }
            depth_own_sum += local_d_own;
            sibling_total += sibs.len();
        }
        if depth_groups.is_empty() {
            return (false, Vec::new());
        }
        let one_heap = crate::hostcaps::of(&host.device).heap_tier >= D3D12_RESOURCE_HEAP_TIER_2.0;
        let (depth_total, depth_align, depth_placed) = pack_disjoint(depth_groups);
        let depth_desc = D3D12_HEAP_DESC {
            SizeInBytes: depth_total,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: depth_align,
            Flags: (if one_heap { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES })
                | poolheap_not_zeroed_flag(),
        };
        let depth_res = crate::cardmem::admission::begin_unconditional(
            crate::hostmem::Place::Card,
            depth_total,
        );
        let t0 = crate::hitch::enabled().then(std::time::Instant::now);
        // SAFETY: plain heap creation on our live device; `reclaim_emergency` never acquires `shared_depth::STATE`.
        let made_d: windows::core::Result<Option<ID3D12Heap>> =
            crate::cardmem::commit::retry_d3d12_oom(
                "poolheap::shared_depth(depth)",
                depth_total,
                || {
                    let mut depth_heap: Option<ID3D12Heap> = None;
                    unsafe { host.device.CreateHeap(&depth_desc, &mut depth_heap) }.map(|()| depth_heap)
                },
            );
        if let Some(t0) = t0 {
            crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, t0.elapsed().as_micros() as u64, depth_total);
        }
        let Some(depth_heap) = made_d.as_ref().ok().and_then(Clone::clone) else {
            drop(depth_res);
            tracing::warn!(error = ?made_d.err(), bytes = depth_total, "shared-address depth alias: depth heap refused");
            for &(addr, _, _) in &depth_placed {
                st.refused.insert(addr);
            }
            STATS[8].fetch_add(1, Relaxed);
            return (false, Vec::new());
        };
        if let Some(r) = depth_res {
            r.commit();
        }
        crate::residency::set_heap(&host.device, &depth_heap, crate::residency::Priority::Critical);
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &depth_heap);
        crate::host::name(&depth_heap, || {
            format!("shared-address depth alias ({} slots, {} MiB)", depth_placed.len(), depth_total >> 20)
        });

        let groups_n = depth_placed.len();
        let (batch_id_opt, twin_map, twin_held) = if twin_groups.is_empty() {
            tracing::info!(
                slots = groups_n,
                siblings = sibling_total,
                depth_own_mb = depth_own_sum >> 20,
                depth_heap_mb = depth_total >> 20,
                "shared-address depth alias: {groups_n} shared addresses ({sibling_total} textures): depth {} MiB -> {} MiB, \
                 no depth twins needed (depth-only)",
                depth_own_sum >> 20,
                depth_total >> 20,
            );
            (None, HashMap::new(), 0u64)
        } else {
            let (twin_total, twin_align, twin_placed) = pack_disjoint(twin_groups);
            let twin_slots_n = twin_placed.len();
            let twin_desc = D3D12_HEAP_DESC {
                SizeInBytes: twin_total,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: twin_align,
                Flags: (if one_heap { D3D12_HEAP_FLAG_NONE } else { D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES })
                    | poolheap_not_zeroed_flag(),
            };
            let twin_map: HashMap<usize, (u64, u64)> = twin_placed.into_iter().map(|(a, o, s)| (a, (o, s))).collect();
            st.next_batch_id = st.next_batch_id.checked_add(1).expect("shared depth batch IDs exhausted");
            let batch_id = st.next_batch_id;
            let mut batch = TwinBatch {
                state: LazyTwin::Pending(twin_desc),
                slots_live: twin_slots_n,
                slots_total: twin_slots_n,
                twin_own_bytes: twin_own_sum,
                twin_total_bytes: twin_total,
            };
            let deferred = lazy_twin_heap();
            let twin_held = if deferred {
                let deferred_heaps = TWIN_DEFERRED_COUNT.fetch_add(1, Relaxed) + 1;
                let total_deferred = TWIN_DEFERRED_BYTES.fetch_add(twin_total, Relaxed) + twin_total;
                tracing::info!(
                    slots = groups_n,
                    twin_slots = twin_slots_n,
                    siblings = sibling_total,
                    depth_own_mb = depth_own_sum >> 20,
                    depth_heap_mb = depth_total >> 20,
                    twin_own_mb = twin_own_sum >> 20,
                    deferred_mb = twin_total >> 20,
                    deferred_heaps,
                    total_deferred_mb = total_deferred >> 20,
                    "shared-address depth alias: {groups_n} shared addresses ({sibling_total} textures): depth {} MiB -> {} MiB, \
                     twins {} MiB deferred ({} MiB heap not created yet; LARP_LAZY_TWIN_HEAP=0 disables)",
                    depth_own_sum >> 20,
                    depth_total >> 20,
                    twin_own_sum >> 20,
                    twin_total >> 20,
                );
                0
            } else if batch
                .state
                .get_or_create(|d| {
                    create_twin_heap(
                        host,
                        d,
                        "poolheap::shared_depth(twin)",
                        || {
                            format!(
                                "shared-address depth-twin alias ({twin_slots_n} slots, {} MiB)",
                                twin_total >> 20
                            )
                        },
                        "shared-address depth alias: twin heap refused; twins committed instead",
                    )
                })
                .is_some()
            {
                TWIN_CREATED_COUNT.fetch_add(1, Relaxed);
                TWIN_CREATED_BYTES.fetch_add(twin_total, Relaxed);
                tracing::info!(
                    "shared-address depth alias: {groups_n} shared addresses ({sibling_total} textures): depth {} MiB -> {} MiB, \
                     twins {} MiB -> {} MiB (saved {} MiB VRAM)",
                    depth_own_sum >> 20,
                    depth_total >> 20,
                    twin_own_sum >> 20,
                    twin_total >> 20,
                    (depth_own_sum.saturating_sub(depth_total) + twin_own_sum.saturating_sub(twin_total)) >> 20,
                );
                twin_total
            } else {
                STATS[8].fetch_add(1, Relaxed);
                tracing::info!(
                    "shared-address depth alias: {groups_n} shared addresses ({sibling_total} textures): depth {} MiB -> {} MiB, \
                     twins {} MiB -> 0 MiB (saved {} MiB VRAM)",
                    depth_own_sum >> 20,
                    depth_total >> 20,
                    twin_own_sum >> 20,
                    (depth_own_sum.saturating_sub(depth_total) + twin_own_sum) >> 20,
                );
                0
            };
            st.twin_heaps.insert(batch_id, batch);
            (Some(batch_id), twin_map, twin_held)
        };
        let mut retired_heaps: Vec<(u64, ID3D12Heap)> = Vec::new();
        for (addr, d_off, d_size) in depth_placed {
            let (t_batch, t_off, t_size) = assign_twin_slot(batch_id_opt, &twin_map, addr);
            if let Some(old) = st.slots.insert(
                addr,
                Slot {
                    depth_heap: depth_heap.clone(),
                    depth_offset: d_off,
                    depth_bytes: d_size,
                    twin_batch: t_batch,
                    twin_offset: t_off,
                    twin_bytes: t_size,
                },
            ) {
                retired_heaps.push((old.depth_bytes, old.depth_heap));
                if let Some(batch) = release_twin_batch(&mut st.twin_heaps, old.twin_batch)
                    && let Some(heap) = batch.state.take_ready()
                {
                    retired_heaps.push((batch.twin_total_bytes, heap));
                }
            }
        }
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(groups_n as u64, Relaxed);
        STATS[4].fetch_add(depth_own_sum, Relaxed);
        STATS[5].fetch_add(depth_total, Relaxed);
        STATS[6].fetch_add(twin_own_sum, Relaxed);
        STATS[7].fetch_add(twin_held, Relaxed);
        (st.slots.contains_key(&address), retired_heaps)
    }

    /// Returns `(depth_heap, offset)` if `address` is a multi-sibling shared-address
    /// depth+UAV group and `desc` fits its laid-out slot.
    pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
        if address == 0 || !enabled() || (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).0 == 0 {
            return None;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.as_mut()?;
        let (ready, retired_heaps) = ensure_slot(st, address);
        if !ready {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        }
        let picked = st.slots.get(&address).map(|slot| (slot.depth_heap.clone(), slot.depth_offset, slot.depth_bytes));
        drop(g);
        retire_placed_heaps(retired_heaps);
        let (depth_heap, depth_offset, depth_bytes) = picked?;
        let host = crate::host::host()?;
        // SAFETY: plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]) };
        if info.SizeInBytes == u64::MAX
            || info.Alignment == 0
            || info.SizeInBytes > depth_bytes
            || !depth_offset.is_multiple_of(info.Alignment)
        {
            clear_last_placed();
            return None;
        }
        record_last_placed(&depth_heap, depth_offset, depth_bytes);
        STATS[2].fetch_add(1, Relaxed);
        Some((depth_heap, depth_offset))
    }

    /// Returns `(twin_heap, offset)` if `address` is a multi-sibling shared-address
    /// depth+UAV group and colour-twin `desc` fits its laid-out twin slot.
    pub(crate) fn twin(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
        if address == 0 || !enabled() {
            return None;
        }
        let mut g = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let st = g.as_mut()?;
        let (ready, retired_heaps) = ensure_slot(st, address);
        if !ready {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        }
        let slot_info = st
            .slots
            .get(&address)
            .map(|slot| (slot.twin_batch, slot.twin_offset, slot.twin_bytes));
        let Some((twin_batch, twin_offset, twin_bytes)) = slot_info else {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        };
        if twin_batch == 0 || twin_bytes == 0 {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        }
        if !st
            .twin_heaps
            .get(&twin_batch)
            .is_some_and(|b| !matches!(b.state, LazyTwin::Refused))
        {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        }
        let Some(host) = crate::host::host() else {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        };
        // SAFETY: plain query on a live device.
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]) };
        if info.SizeInBytes == u64::MAX
            || info.Alignment == 0
            || info.SizeInBytes > twin_bytes
            || !twin_offset.is_multiple_of(info.Alignment)
        {
            drop(g);
            retire_placed_heaps(retired_heaps);
            clear_last_placed();
            return None;
        }
        let Some(batch) = st.twin_heaps.get_mut(&twin_batch) else {
            drop(g);
            retire_placed_heaps(retired_heaps);
            return None;
        };
        let (slots_total, twin_own_bytes, twin_total_bytes) =
            (batch.slots_total, batch.twin_own_bytes, batch.twin_total_bytes);
        let made = batch.state.get_or_create(|tdesc| {
            create_twin_heap(
                host,
                tdesc,
                "poolheap::shared_depth(twin)",
                || {
                    format!(
                        "shared-address depth-twin alias ({slots_total} slots, {} MiB)",
                        twin_total_bytes >> 20
                    )
                },
                "shared-address depth alias: twin heap refused; twins committed instead",
            )
        });
        let Some((heap, created)) = made.map(|(h, c)| (h.clone(), c)) else {
            drop(g);
            retire_placed_heaps(retired_heaps);
            STATS[8].fetch_add(1, Relaxed);
            clear_last_placed();
            return None;
        };
        drop(g);
        retire_placed_heaps(retired_heaps);
        if created {
            STATS[7].fetch_add(twin_total_bytes, Relaxed);
            let created_heaps = TWIN_CREATED_COUNT.fetch_add(1, Relaxed) + 1;
            let total_created = TWIN_CREATED_BYTES.fetch_add(twin_total_bytes, Relaxed) + twin_total_bytes;
            tracing::info!(
                slots = slots_total,
                twin_own_mb = twin_own_bytes >> 20,
                heap_mb = twin_total_bytes >> 20,
                created_heaps,
                total_created_mb = total_created >> 20,
                "shared-address depth alias: materialized lazy depth-twin heap on first twin request"
            );
        }
        record_last_placed(&heap, twin_offset, twin_bytes);
        STATS[3].fetch_add(1, Relaxed);
        Some((heap, twin_offset))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report() {
        let s: [u64; 9] = std::array::from_fn(|i| STATS[i].load(Relaxed));
        if s[0] == 0 && s[2] == 0 && s[3] == 0 {
            return;
        }
        let b: [u64; 3] = std::array::from_fn(|i| DEPTH_BARRIERS[i].load(Relaxed));
        tracing::debug!(
            "shared-address depth alias (outside poolheap): {} layouts, {} shared addresses; depth placed {} ({} MiB own -> \
             {} MiB heap), twins placed {} ({} MiB own -> {} MiB heap), refused {}; aliased depth barriers: {} undef/discard, \
             {} keep->dsv_write, {} keep->uav",
            s[0],
            s[1],
            s[2],
            s[4] >> 20,
            s[5] >> 20,
            s[3],
            s[6] >> 20,
            s[7] >> 20,
            s[8],
            b[0],
            b[1],
            b[2],
        );
    }
}

/// DXGI local budget threshold below which `alias_overlap_limit` auto-disables
/// (`9.5 GiB`, `27-cnf-kittygasm 49ba589`), saving ~865 MiB non-evictable VRAM
/// on 8 GB cards while keeping `>= 10 GB` GPUs protected.
const ALIAS_OVERLAP_MIN_BUDGET: u64 = 9_728 << 20;

fn alias_overlap_limit_for(env: Option<&str>, system_budget: Option<u64>) -> bool {
    if let Some(v) = env {
        match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => return false,
            "1" | "on" | "true" | "yes" => return true,
            _ => {}
        }
    }
    system_budget.is_none_or(|b| b == 0 || b >= ALIAS_OVERLAP_MIN_BUDGET)
}

/// `LARP_ALIAS_OVERLAP_LIMIT` (default ON for `>= 9.5 GiB` DXGI budget, auto-OFF
/// on 8 GB GPUs per `27-cnf-kittygasm 49ba589`; `=0`/`=1` overrides): bounds
/// host-heap overlap between partially-sharing alias-pool members by the
/// proportion of console physical bytes they actually share (`larpcity/larp#1816`).
fn alias_overlap_limit() -> bool {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| std::env::var("LARP_ALIAS_OVERLAP_LIMIT").ok());
    let budget = crate::host::host_if_initialized()
        .and_then(|h| h.video_memory())
        .map(|[system, ..]| system);
    alias_overlap_limit_for(env.as_deref(), budget)
}

/// Maximum host-heap bytes two members with `common` shared physical bytes
/// (out of `bytes_a`/`bytes_b` console bytes and `size_a`/`size_b` host bytes)
/// may overlap without clobbering unshared retained pages.
fn allowed_overlap(common: u64, bytes_a: u64, size_a: u64, bytes_b: u64, size_b: u64) -> u64 {
    let scaled = |bytes: u64, size: u64| {
        if bytes == 0 {
            0
        } else {
            (u128::from(common.min(bytes)) * u128::from(size) / u128::from(bytes)) as u64
        }
    };
    scaled(bytes_a, size_a).min(scaled(bytes_b, size_b))
}

/// Quick format/dimension/flag check for the shoreline RGBA32F UAV and
/// R11G11B10_FLOAT RT+UAV pair (`01-vodka` `f66e98a` / PR `#443`, rison1337).
fn is_shoreline_float_pair(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
    };
    let (storage, target) = match (a.Format, b.Format) {
        (DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R11G11B10_FLOAT) => (a, b),
        (DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT) => (b, a),
        _ => return false,
    };
    storage.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && target.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && storage.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        && target.Flags == (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
}

/// Native layouts of `R32G32B32A32_FLOAT` and `R11G11B10_FLOAT` can clobber
/// retained pixels if the guest only aliases part of their storage (`63-sixseven 5d44cdb`).
/// Requires identical physical-page backing at every byte offset, including
/// partial first and last pages.
fn same_backing(pages: &[(usize, [usize; 2])], a: (usize, usize), b: (usize, usize)) -> bool {
    let offset = a.0 % PAGE;
    if offset != b.0 % PAGE || a.1 <= a.0 || b.1 <= b.0 || a.1 - a.0 != b.1 - b.0 {
        return false;
    }
    let first = a.0 - offset;
    let other = b.0 - offset;
    let count = (a.1 - first).div_ceil(PAGE);
    let left = pages.partition_point(|p| p.0 < first);
    let right = pages.partition_point(|p| p.0 < other);
    (0..count).all(|n| {
        matches!(
            (pages.get(left + n), pages.get(right + n)),
            (Some((x, p)), Some((y, q))) if *x == first + n * PAGE && *y == other + n * PAGE && p == q
        )
    })
}

fn incompatible_float_alias(
    (a, bytes_a): (&D3D12_RESOURCE_DESC, u64),
    (b, bytes_b): (&D3D12_RESOURCE_DESC, u64),
    common: u64,
) -> bool {
    if common >= bytes_a && common >= bytes_b {
        return false;
    }
    is_shoreline_float_pair(a, b)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use super::{
        Layout, Member, PAGE, Place, SpanTable, State, allowed_overlap, held,
        incompatible_float_alias, page_entries_alias, shared_depth,
    };

    #[test]
    fn span_table_batch_lookup_matches_individual() {
        let mut table = SpanTable::default();
        table.insert(1, 0x1000, 0xA000, 0x100, 0x400);
        table.insert(2, 0x2000, 0xA000, 0x800, 0x200);
        // Replace pointer 0x1000 with a newer watch_id (ABA-safe).
        table.insert(3, 0x1000, 0xB000, 0x0, 0x1000);
        // Stale watch_id=1 removal must NOT evict watch_id=3.
        table.remove_by_id(1);
        let queries = [0usize, 0x1000, 0x2000, 0x3000];
        let got: Vec<_> = queries
            .iter()
            .map(|&r| if r == 0 { None } else { table.lookup(r) })
            .collect();
        assert_eq!(
            got,
            vec![
                None,
                Some((0xB000, 0x0, 0x1000)),
                Some((0xA000, 0x800, 0xA00)),
                None,
            ]
        );
        table.remove_by_id(3);
        assert_eq!(table.lookup(0x1000), None);
    }

    #[test]
    fn shoreline_partial_float_alias_is_disallowed() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R8_UNORM,
        };
        let storage = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let target = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..storage
        };
        let full = 4 << 20;
        let part = 960 << 10;
        assert!(incompatible_float_alias((&storage, full), (&target, part), part));
        assert!(incompatible_float_alias((&target, part), (&storage, full), part));
        assert!(!incompatible_float_alias((&storage, full), (&target, full), full));
        let other = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8_UNORM, ..target };
        assert!(!incompatible_float_alias((&storage, full), (&other, part), part));
    }

    #[test]
    fn float_alias_requires_full_backing_even_for_unaligned_views() {
        let pages = [(0, [1, 0]), (PAGE, [2, 0]), (3 * PAGE, [1, 0]), (4 * PAGE, [2, 0])];
        let a = (4, PAGE + 8);
        let b = (3 * PAGE + 4, 4 * PAGE + 8);
        assert!(super::same_backing(&pages, a, b));
        assert!(!super::same_backing(&pages[..3], a, b));
        assert!(!super::same_backing(&pages, a, (b.0, b.1 - 1)));
        assert!(!super::same_backing(&pages, a, (b.0 + 1, b.1 + 1)));
        let mut different = pages;
        different[3].1 = [2, 1];
        assert!(!super::same_backing(&different, a, b));
    }

    #[test]
    fn partial_page_sharing_caps_host_overlap_proportionally() {
        const MIB: u64 = 1 << 20;
        // Two 4 MiB textures sharing 1 MiB physically can overlap by at most 1 MiB on host.
        assert_eq!(allowed_overlap(MIB, 4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB), MIB);
        // Full sharing allows full overlap up to the smaller host allocation.
        assert_eq!(allowed_overlap(4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB, 6 * MIB), 4 * MIB);
        // Zero common bytes allows zero overlap.
        assert_eq!(allowed_overlap(0, 4 * MIB, 4 * MIB, 4 * MIB, 4 * MIB), 0);
    }

    #[test]
    fn poolheap_uint_small_isolation_and_rr_gbuffer_scope() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16_UINT,
        };
        let tex = |fmt, w, h| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: fmt,
            Width: w,
            Height: h,
            ..Default::default()
        };
        let buf = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Format: DXGI_FORMAT_R8_UINT,
            ..Default::default()
        };
        assert!(super::is_uint_or_small_alias_isolated(&tex(DXGI_FORMAT_R8_UINT, 512, 512), 256 << 10));
        assert!(super::is_uint_or_small_alias_isolated(&tex(DXGI_FORMAT_R16_UINT, 512, 512), 512 << 10));
        assert!(super::is_uint_or_small_alias_isolated(&tex(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 64), 64 << 10));
        assert!(!super::is_uint_or_small_alias_isolated(&tex(DXGI_FORMAT_R8G8B8A8_UNORM, 1280, 720), 4 << 20));
        assert!(!super::is_uint_or_small_alias_isolated(&buf, 4 << 10));

        let gbuf = tex(DXGI_FORMAT_R8G8B8A8_UNORM, 1280, 720);
        let gbuf_pad = tex(DXGI_FORMAT_R8G8B8A8_UNORM, 1296, 736);
        let small = tex(DXGI_FORMAT_R8G8B8A8_UNORM, 256, 256);
        assert!(super::is_dlss_rr_gbuffer_excluded_for(&gbuf, true, Some([1280, 720]), false));
        assert!(super::is_dlss_rr_gbuffer_excluded_for(&gbuf_pad, true, Some([1280, 720]), false));
        assert!(!super::is_dlss_rr_gbuffer_excluded_for(&small, true, Some([1280, 720]), false));
        assert!(!super::is_dlss_rr_gbuffer_excluded_for(&gbuf, true, Some([1280, 720]), true));
        assert!(!super::is_dlss_rr_gbuffer_excluded_for(&gbuf, false, Some([1280, 720]), false));
    }

    #[test]
    fn sub_page_disjoint_siblings_do_not_alias() {
        assert!(!page_entries_alias(0x10000, 0x0000, 0x4000, 0x10000, 0x4000, 0x8000));
        assert!(page_entries_alias(0x10000, 0x0000, 0x5000, 0x10000, 0x4000, 0x8000));
        assert!(page_entries_alias(0x10000, 0x0000, 0x4000, 0x20000, 0x4000, 0x8000));
    }

    #[test]
    fn shared_depth_pack_disjoint_packs_shadow_cache_with_zero_waste() {
        const MIB: u64 = 1 << 20;
        const KIB_64: u64 = 64 << 10;
        let mut groups = Vec::new();
        // 4 big (8 MiB), 24 medium (2 MiB), 76 small (0.5 MiB) = 118 MiB exact.
        for i in 0..4usize {
            groups.push((0x1000_0000 + i * 0x80_0000, 8 * MIB, KIB_64));
        }
        for i in 0..24usize {
            groups.push((0x2000_0000 + i * 0x20_0000, 2 * MIB, KIB_64));
        }
        for i in 0..76usize {
            groups.push((0x3000_0000 + i * 0x8_0000, 512 << 10, KIB_64));
        }
        let (total, align, placed) = shared_depth::pack_disjoint(groups);
        assert_eq!(align, KIB_64);
        assert_eq!(total, 118 * MIB);
        assert_eq!(placed.len(), 104);
        // Verify all slots are pairwise disjoint and aligned.
        for w in placed.windows(2) {
            assert_eq!(w[0].1 % KIB_64, 0);
            assert!(w[0].1 + w[0].2 <= w[1].1);
        }
    }

    #[test]
    fn lazy_twin_heap_flag_defaults_on_and_respects_kill_switch() {
        assert!(super::parse_lazy_twin_heap(None));
        assert!(super::parse_lazy_twin_heap(Some("")));
        assert!(super::parse_lazy_twin_heap(Some("1")));
        assert!(super::parse_lazy_twin_heap(Some("true")));
        assert!(super::parse_lazy_twin_heap(Some(" ON ")));
        assert!(super::parse_lazy_twin_heap(Some("yes")));
        assert!(!super::parse_lazy_twin_heap(Some("0")));
        assert!(!super::parse_lazy_twin_heap(Some(" OFF ")));
        assert!(!super::parse_lazy_twin_heap(Some("False")));
        assert!(!super::parse_lazy_twin_heap(Some("no")));
    }

    #[test]
    fn lazy_twin_state_transitions_create_at_most_once() {
        use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_DESC;
        const TWIN_BYTES: u64 = 118 << 20;
        let desc = D3D12_HEAP_DESC { SizeInBytes: TWIN_BYTES, ..Default::default() };

        // Pending -> Ready creates exactly once and never retries.
        let mut ready = super::LazyTwin::<u32>::Pending(desc);
        assert!(ready.is_pending());
        assert_eq!(ready.pending_bytes(), TWIN_BYTES);
        let mut calls = 0usize;
        let first = ready.get_or_create(|d| {
            calls += 1;
            assert_eq!(d.SizeInBytes, TWIN_BYTES);
            Some(42)
        });
        assert_eq!(first, Some((&42, true)));
        assert_eq!(calls, 1);
        assert!(!ready.is_pending());
        assert_eq!(ready.pending_bytes(), 0);
        let second = ready.get_or_create(|_| {
            calls += 1;
            Some(99)
        });
        assert_eq!(second, Some((&42, false)));
        assert_eq!(calls, 1);
        assert_eq!(ready.take_ready(), Some(42));

        // Pending -> Refused fails once and never retries.
        let mut refused = super::LazyTwin::<u32>::Pending(desc);
        let mut fail_calls = 0usize;
        assert_eq!(
            refused.get_or_create(|_| {
                fail_calls += 1;
                None
            }),
            None
        );
        assert_eq!(fail_calls, 1);
        assert!(!refused.is_pending());
        assert_eq!(refused.pending_bytes(), 0);
        assert_eq!(
            refused.get_or_create(|_| {
                fail_calls += 1;
                Some(7)
            }),
            None
        );
        assert_eq!(fail_calls, 1);
        assert_eq!(refused.take_ready(), None);
    }

    #[test]
    fn shared_depth_twin_batch_drops_only_after_last_slot_leaves() {
        use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_DESC;
        let mut batches = HashMap::new();
        let desc = D3D12_HEAP_DESC { SizeInBytes: 118 << 20, ..Default::default() };
        batches.insert(
            1,
            shared_depth::TwinBatch::<u32> {
                state: super::LazyTwin::Pending(desc),
                slots_live: 104,
                slots_total: 104,
                twin_own_bytes: 118 << 20,
                twin_total_bytes: 118 << 20,
            },
        );
        for _ in 0..103 {
            assert!(shared_depth::release_twin_batch(&mut batches, 1).is_none());
        }
        assert!(batches.contains_key(&1));
        assert_eq!(batches[&1].slots_live, 1);
        let removed = shared_depth::release_twin_batch(&mut batches, 1);
        assert!(removed.is_some());
        assert!(!batches.contains_key(&1));
    }

    #[test]
    fn shared_depth_defers_before_alias_layout_up_to_cap() {
        assert!(shared_depth::should_defer_before_layout(false, 0));
        assert!(shared_depth::should_defer_before_layout(false, 7));
        assert!(!shared_depth::should_defer_before_layout(false, 8));
        assert!(!shared_depth::should_defer_before_layout(false, 64));
        assert!(!shared_depth::should_defer_before_layout(true, 0));
        assert!(!shared_depth::should_defer_before_layout(true, 8));
    }

    #[test]
    fn shared_depth_assign_twin_slot_skips_depth_only_entries() {
        let mut twin_map = HashMap::new();
        assert_eq!(shared_depth::assign_twin_slot(None, &twin_map, 0x1000), (0, 0, 0));
        twin_map.insert(0x2000, (0x10000, 0x200000));
        twin_map.insert(0x3000, (0x210000, 0));
        assert_eq!(shared_depth::assign_twin_slot(Some(7), &twin_map, 0x1000), (0, 0, 0));
        assert_eq!(
            shared_depth::assign_twin_slot(Some(7), &twin_map, 0x2000),
            (7, 0x10000, 0x200000)
        );
        assert_eq!(shared_depth::assign_twin_slot(Some(7), &twin_map, 0x3000), (0, 0, 0));
    }

    #[test]
    fn held_found_by_either_answer_with_a_size() {
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};
        assert!(held(&Ok(()), 8));
        assert!(held(&Err(DXGI_ERROR_MORE_DATA.into()), 8));
        assert!(!held(&Ok(()), 0));
        assert!(!held(&Err(DXGI_ERROR_MORE_DATA.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 0));
        assert!(!held(&Err(DXGI_ERROR_NOT_FOUND.into()), 8));
    }

    #[test]
    fn replaced_layouts_track_and_expire_cleanly() {
        const POOL: (usize, usize) = (0x1000_0000, 0x2000_0000);
        let mk = |placement| Layout {
            id: placement,
            range: POOL,
            placement,
            heaps: Vec::new(),
            places: HashMap::new(),
            twin_heap: None,
            twin_places: HashMap::new(),
            live_tokens: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        };
        let mut s = State { layouts: vec![mk(1), mk(2)], ..Default::default() };
        s.replace(3, &[POOL]);
        assert!(s.layouts.is_empty());
        assert_eq!(s.replaced.len(), 2);
        let ended = s.ended(|r| if r.placement == 1 { 3 } else { 0 });
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].layout.placement, 2);
        assert!(s.looked(500, |_| Some(2), |_| 1).is_empty());
        let ended = s.looked(1500, |_| Some(1), |_| 0);
        assert_eq!(ended.len(), 1);
        assert_eq!((ended[0].left, ended[0].layout.slots, ended[0].layout.looks), (0, 3, 2));
        assert!(s.replaced.is_empty());
    }

    #[test]
    fn bitmatrix_smallest_reaches_clique_bound() {
        // 18-larpcity-neo five-member test: A/B/C=10 pairwise apart, W=16 & U=14 apart, W apart from A.
        // Reference first-fit takes 36; clique lower bound is 30, which `smallest` reaches cleanly.
        let items = [(10u64, 1u64), (10, 1), (10, 1), (16, 1), (14, 1)];
        let mut c = super::BitMatrix::new(5);
        for (a, b) in [(0, 1), (0, 2), (1, 2), (3, 4), (0, 3)] {
            c.set(a, b);
            c.set(b, a);
        }
        let ref_at = super::pack_heap_bitmatrix(&items, &c, false);
        let ref_top = (0..5).map(|i| ref_at[i] + items[i].0).max().unwrap();
        assert_eq!(ref_top, 36);
        let opt_at = super::pack_heap_bitmatrix(&items, &c, true);
        let opt_top = (0..5).map(|i| opt_at[i] + items[i].0).max().unwrap();
        assert_eq!(opt_top, 30);
        for a in 0..5 {
            for b in 0..5 {
                if c.test(a, b) {
                    assert!(
                        opt_at[a] + items[a].0 <= opt_at[b] || opt_at[b] + items[b].0 <= opt_at[a],
                        "conflicting pair ({a}, {b}) overlapped"
                    );
                }
            }
        }
    }

    #[test]
    fn partition_into_slabs_preserves_overlaps_and_alignment() {
        const MIB: u64 = 1 << 20;
        const ALIGN_4M: u64 = 4 * MIB;
        // Component 1: two overlapping members at [0, 60 MiB) and [40 MiB, 80 MiB) (4 MiB aligned).
        // Component 2: standalone [96 MiB, 176 MiB) (80 MiB) -> does not fit with Comp 1 in 128 MiB slab.
        // Component 3: standalone [180 MiB, 212 MiB) (32 MiB) -> fits with Comp 1 (80 + 32 = 112 MiB <= 128 MiB).
        let placed = vec![
            (0 * MIB, 60 * MIB, 0usize),
            (40 * MIB, 80 * MIB, 1usize),
            (96 * MIB, 176 * MIB, 2usize),
            (180 * MIB, 212 * MIB, 3usize),
        ];
        let aligns = [ALIGN_4M, 64 << 10, 64 << 10, ALIGN_4M];
        let slabs = super::partition_into_slabs(&placed, |i| aligns[i], 128 * MIB);
        assert_eq!(slabs.len(), 2, "expected 2 x <=128 MiB slabs");
        let mut seen = [None; 4];
        for (si, (size, align, members)) in slabs.iter().enumerate() {
            assert!(*size <= 128 * MIB);
            assert_eq!(*size % *align, 0);
            for &(off, idx) in members {
                assert_eq!(off % aligns[idx], 0, "member {idx} misaligned at {off}");
                seen[idx] = Some((si, off));
            }
        }
        let (s0, o0) = seen[0].unwrap();
        let (s1, o1) = seen[1].unwrap();
        assert_eq!(s0, s1, "overlapping members must stay in the same slab");
        assert_eq!(o1 - o0, 40 * MIB, "intra-component overlap offset must be preserved exactly");
        assert_ne!(seen[0].unwrap().0, seen[2].unwrap().0, "two 80 MiB components must split across slabs");
        // Component 3 (32 MiB) should share a slab with one of the 80 MiB components, non-overlapping.
        let (s3, o3) = seen[3].unwrap();
        for &(other, len) in &[(0usize, 60 * MIB), (1, 40 * MIB), (2, 80 * MIB)] {
            let (so, oo) = seen[other].unwrap();
            if so == s3 {
                assert!(o3 + 32 * MIB <= oo || oo + len <= o3, "non-overlapping component collided");
            }
        }
    }

    #[test]
    fn a_member_with_the_render_target_flag_goes_to_the_targets_heap() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS,
        };
        let tex = |flags| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Flags: flags, ..Default::default() };
        let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(super::kind(&tex(unordered)), 1);
        assert_eq!(super::kind(&tex(D3D12_RESOURCE_FLAGS(unordered.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0))), 0);
        assert_eq!(super::kind(&super::buffer_desc(1 << 16)), 2);
    }

    #[test]
    fn the_flags_of_a_description_tell_two_members_apart() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAGS,
        };
        let tex = |flags| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Flags: flags, ..Default::default() };
        let unordered = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let flagged = tex(D3D12_RESOURCE_FLAGS(unordered.0 | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0));
        assert!(super::same(&flagged, &flagged));
        assert!(!super::same(&flagged, &tex(unordered)));
    }

    #[test]
    fn alias_overlap_limit_auto_disables_below_9_5_gib() {
        assert!(!super::alias_overlap_limit_for(None, Some(7_400 << 20)));
        assert!(!super::alias_overlap_limit_for(None, Some(8_192 << 20)));
        assert!(super::alias_overlap_limit_for(None, Some(9_728 << 20)));
        assert!(super::alias_overlap_limit_for(None, Some(11_229 << 20)));
        assert!(super::alias_overlap_limit_for(None, None));
        assert!(super::alias_overlap_limit_for(Some("1"), Some(7_400 << 20)));
        assert!(!super::alias_overlap_limit_for(Some("0"), Some(16_384 << 20)));
    }

    #[test]
    fn multi_order_pack_respects_limits_and_never_grows_heaps() {
        use super::{Heaps, PAGE, Packed, heaps_bytes, layout_respects, multi_order_pack, pack_offset};
        let p = PAGE as u64;
        let mut seed = 0x5eed_u32;
        let mut next = |n: u64| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            u64::from(seed >> 8) % n
        };
        for round in 0..80 {
            let n = 2 + next(32) as usize;
            let heaps_n = if round % 3 == 0 { 3 } else { 1 };
            let ones: Vec<Packed> = (0..n)
                .map(|address| Packed {
                    size: (1 + next(32)) * p,
                    alignment: if next(4) == 0 { 4 * p } else { p },
                    heap: next(heaps_n as u64) as usize,
                    address,
                })
                .collect();
            let mut shares = vec![vec![false; n]; n];
            let mut limit = vec![vec![0u64; n]; n];
            for i in 0..n {
                for j in i + 1..n {
                    if next(3) != 0 {
                        shares[i][j] = true;
                        shares[j][i] = true;
                        let l = next(ones[i].size.min(ones[j].size) + 1);
                        limit[i][j] = l;
                        limit[j][i] = l;
                    }
                }
            }
            let allow = |i: usize, j: usize| limit[i][j];
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&i| (std::cmp::Reverse(ones[i].size), ones[i].address));
            let mut placed: Heaps = vec![Vec::new(); heaps_n];
            let mut offsets = vec![0u64; n];
            for &i in &order {
                let one = &ones[i];
                let there = &mut placed[one.heap];
                let at = pack_offset(one.size, one.alignment, None, there, &mut Vec::new(), |j| shares[i][j], |j| allow(i, j));
                offsets[i] = at;
                there.push((at, at + one.size, i));
            }
            assert!(layout_respects(&ones, &offsets, &placed, &shares, allow));
            let before = heaps_bytes(
                placed
                    .iter()
                    .map(|there| there.iter().map(|q| (q.1, ones[q.2].alignment)).collect::<Vec<_>>()),
            );
            let hints: Vec<u64> = (0..n).map(|_| next(64) * p).collect();
            let expanded: Vec<bool> = (0..n).map(|_| next(2) == 0).collect();
            let (o, best) = multi_order_pack(
                &ones,
                heaps_n,
                &order,
                &hints,
                &expanded,
                &shares,
                allow,
                round % 2 == 0,
                (offsets, placed),
            );
            assert!(layout_respects(&ones, &o, &best, &shares, allow));
            assert_eq!(best.iter().map(Vec::len).sum::<usize>(), n);
            let after = heaps_bytes(
                best.iter()
                    .map(|there| there.iter().map(|q| (q.1, ones[q.2].alignment)).collect::<Vec<_>>()),
            );
            assert!(after <= before);
        }
    }

    #[test]
    fn get_private_data_falls_back_on_e_invalidarg_and_checks_size() {
        use std::ffi::c_void;
        use windows::Win32::Foundation::E_INVALIDARG;
        use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};

        let fake_ptr = std::ptr::without_provenance_mut::<c_void>(0x1234_5678);
        let mut calls = 0usize;
        let mut released = Vec::new();
        let is_pooled = super::pooled_with(
            |size, data| {
                calls += 1;
                match data {
                    None => Err(E_INVALIDARG.into()),
                    Some(ptr) => {
                        *size = super::HEAP_PTR_SIZE;
                        // SAFETY: `HEAP_PTR_SIZE`-byte slot supplied by caller.
                        unsafe { ptr.cast::<*mut c_void>().write(fake_ptr) };
                        Ok(())
                    }
                }
            },
            |raw| released.push(raw),
        );
        assert!(is_pooled && calls == 2 && released == [fake_ptr]);

        // Mismatched size on buffered read must return None without releasing.
        released.clear();
        let got = super::heap_of_with(
            |size, data| {
                *size = super::HEAP_PTR_SIZE / 2;
                // SAFETY: caller supplies `HEAP_PTR_SIZE`-byte slot.
                unsafe { data.unwrap().cast::<*mut c_void>().write(fake_ptr) };
                Ok(())
            },
            |raw| released.push(raw),
        );
        assert_eq!(got, None);
        assert!(released.is_empty());

        // `MORE_DATA` with size 0 retries buffered; `NOT_FOUND` does not.
        calls = 0;
        let got = super::pooled_with(
            |size, data| {
                calls += 1;
                match data {
                    None => {
                        *size = 0;
                        Err(DXGI_ERROR_MORE_DATA.into())
                    }
                    Some(_) => Err(DXGI_ERROR_NOT_FOUND.into()),
                }
            },
            |_| panic!("unexpected release"),
        );
        assert!(!got && calls == 2);
    }

    #[test]
    fn late_displaced_and_retired_members_clean_up_without_leaking() {
        const POOL: (usize, usize) = (0x1000_0000, 0x1002_0000);
        let mk_member = |object, placement, layout, end| Member {
            object,
            placement,
            layout,
            end,
            desc: super::buffer_desc(PAGE as u64),
            casts: Box::default(),
            twin: None,
        };
        assert!(!mk_member(1, 1, None, POOL.1 + PAGE).fits(1, POOL.1));
        assert!(!mk_member(1, 1, None, POOL.1).fits(2, POOL.1));
        assert!(mk_member(1, 2, None, POOL.1).fits(2, POOL.1));

        let mut s = State::default();
        s.add_member(POOL.0, mk_member(10, 1, None, POOL.0 + PAGE));
        s.publish_layout(Layout {
            id: 7,
            range: POOL,
            placement: 1,
            heaps: Vec::new(),
            places: HashMap::from([(
                POOL.0,
                Place { heap: 0, offset: 0, size: PAGE as u64, desc: super::buffer_desc(PAGE as u64) },
            )]),
            twin_heap: None,
            twin_places: HashMap::new(),
            live_tokens: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        });
        assert_eq!(s.members[&POOL.0].layout, Some(7));
        // Overwriting moves the old laid-out object to `late`.
        s.add_member(POOL.0, mk_member(11, 1, Some(7), POOL.0 + PAGE));
        assert!(s.late.contains_key(&(10, POOL.0)));
        // Cut retires layout 7 and moves object 11 to `late`.
        s.replace(1, &[(POOL.0, POOL.0 + PAGE)]);
        assert!(s.layouts.is_empty());
        assert!(s.members.is_empty());
        assert!(s.late.contains_key(&(11, POOL.0)));
        assert!(s.remove_member(10, POOL.0));
        assert!(s.remove_member(11, POOL.0));
        assert!(!s.remove_member(10, POOL.0));
        assert!(s.late.is_empty());
    }

    #[test]
    fn span_table_tracks_exact_ranges_and_handles_aba_destroy_and_tls_guard() {
        let mut t = super::SpanTable::default();
        const HEAP_A: usize = 0x1_0000;
        const HEAP_B: usize = 0x2_0000;
        const RES_1: usize = 0xA000;
        const RES_2: usize = 0xB000;

        // Zero-sized or null pointers are ignored cleanly.
        t.insert(1, 0, HEAP_A, 0, 4096);
        t.insert(2, RES_1, 0, 0, 4096);
        t.insert(3, RES_1, HEAP_A, 0, 0);
        assert_eq!(t.lookup(RES_1), None);

        // Exact half-open `[start, start + size)` tracking for disjoint resources in one slab.
        t.insert(10, RES_1, HEAP_A, 0, 16 << 20);
        t.insert(11, RES_2, HEAP_A, 16 << 20, 8 << 20);
        assert_eq!(t.lookup(RES_1), Some((HEAP_A, 0, 16 << 20)));
        assert_eq!(t.lookup(RES_2), Some((HEAP_A, 16 << 20, 24 << 20)));

        // ABA address reuse: new COM object reuses `RES_1` on `HEAP_B` before old `id=10` callback runs.
        t.insert(12, RES_1, HEAP_B, 4 << 20, 4 << 20);
        assert_eq!(t.lookup(RES_1), Some((HEAP_B, 4 << 20, 8 << 20)));
        t.remove_by_id(10); // stale destroy must NOT evict id=12!
        assert_eq!(t.lookup(RES_1), Some((HEAP_B, 4 << 20, 8 << 20)));
        t.remove_by_id(12);
        assert_eq!(t.lookup(RES_1), None);
        t.remove_by_id(11);
        assert_eq!(t.lookup(RES_2), None);

        // TLS pending handoff matches exact heap pointer and rejects mismatched heaps (e.g. `ownedslab`).
        super::LAST_PLACED.set(Some((HEAP_A, 0x10_0000, 0x4_0000)));
        assert_eq!(super::take_last_placed_for(HEAP_B), None);
        assert_eq!(super::take_last_placed_for(HEAP_A), None); // consumed even on mismatch
        super::LAST_PLACED.set(Some((HEAP_A, 0x10_0000, 0x4_0000)));
        assert_eq!(super::take_last_placed_for(HEAP_A), Some((HEAP_A, 0x10_0000, 0x4_0000)));
        super::LAST_PLACED.set(Some((HEAP_A, 0x10_0000, 0x4_0000)));
        super::refused();
        assert_eq!(super::take_last_placed_for(HEAP_A), None);
    }

    #[test]
    fn placement_token_evict_guard_and_uav_texture3d_intel_exclusion() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use super::{PlacementToken, can_evict_replaced, is_uav_only_texture, parse_alias_evict};

        // Token drops strictly AFTER resource field in a struct, keeping live count > 0 during resource Drop.
        struct ProbeResource(Arc<AtomicU32>);
        impl Drop for ProbeResource {
            fn drop(&mut self) {
                assert_eq!(self.0.load(Ordering::Acquire), 1);
            }
        }
        struct HostCopy {
            _res: ProbeResource,
            _token: PlacementToken,
        }
        let live = Arc::new(AtomicU32::new(0));
        let copy = Arc::new(HostCopy {
            _res: ProbeResource(Arc::clone(&live)),
            _token: PlacementToken::of(&live),
        });
        assert_eq!(live.load(Ordering::Acquire), 1);
        assert!(!can_evict_replaced(true, 2, live.load(Ordering::Acquire)));
        drop(copy);
        assert_eq!(live.load(Ordering::Acquire), 0);
        assert!(can_evict_replaced(true, 2, live.load(Ordering::Acquire)));
        assert!(!can_evict_replaced(false, 2, 0));
        assert!(!can_evict_replaced(true, 0, 0));

        // Placed buffer path (`poolheap::buffer_with_token` -> `Shadow::_pool_token`):
        // while a placed buffer holds its token (even alongside `poolheap::hold`'s COM
        // ref making `left > 0`), `can_evict_replaced` must return `false`, and only
        // return `true` once the buffer and token drop in field order.
        let buf_live = Arc::new(AtomicU32::new(0));
        let shadow_buf = HostCopy {
            _res: ProbeResource(Arc::clone(&buf_live)),
            _token: PlacementToken::of(&buf_live),
        };
        assert_eq!(buf_live.load(Ordering::Acquire), 1);
        assert!(!can_evict_replaced(true, 1, buf_live.load(Ordering::Acquire)));
        drop(shadow_buf);
        assert_eq!(buf_live.load(Ordering::Acquire), 0);
        assert!(can_evict_replaced(true, 1, buf_live.load(Ordering::Acquire)));

        assert!(parse_alias_evict(None, None));
        assert!(!parse_alias_evict(Some("0"), Some("1")));
        assert!(!parse_alias_evict(None, Some("0")));
        assert!(parse_alias_evict(Some("1"), Some("0")));

        // `Evicted` must be `Send` for `listgate::after`, and timeout cancels eviction
        // without calling `device.Evict()` or bumping `NOT_EVICTED` for empty vecs.
        fn assert_send<T: Send>() {}
        assert_send::<super::Evicted>();
        let mut ready = false;
        let mut given_up = false;
        super::route_evicted(
            crate::listgate::Waited::Out,
            (),
            |()| ready = true,
            |()| given_up = true,
        );
        assert!(ready && !given_up);
        let mut ready = false;
        let mut given_up = false;
        super::route_evicted(
            crate::listgate::Waited::GivenUp,
            (),
            |()| ready = true,
            |()| given_up = true,
        );
        assert!(!ready && given_up);
        let before = super::COUNT[super::NOT_EVICTED].load(Ordering::Relaxed);
        super::Evicted(Vec::new()).stay("empty test");
        assert_eq!(super::COUNT[super::NOT_EVICTED].load(Ordering::Relaxed), before);

        let mut d2 = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(is_uav_only_texture(&d2, false));
        assert!(is_uav_only_texture(&d2, true));

        // TEXTURE3D excluded on Intel, allowed on non-Intel.
        let d3 = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..d2 };
        assert!(is_uav_only_texture(&d3, false));
        assert!(!is_uav_only_texture(&d3, true));

        // RT/DS, MSAA, and buffers are excluded from UAV-only texture sharing.
        d2.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(!is_uav_only_texture(&d2, false));
        d2.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        assert!(!is_uav_only_texture(&d2, false));
        let d_msaa = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert!(!is_uav_only_texture(&d_msaa, false));
        let d_buf = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, ..d2 };
        assert!(!is_uav_only_texture(&d_buf, false));
    }

    #[test]
    fn packed_apart_fits_uses_system_budget_when_nonzero() {
        use super::packed_apart_fits;
        use crate::cardmem::Figures;

        const MIB: u64 = 1 << 20;
        // (a) Safe Mode --card-budget 4096 on a 12 GB RX 6700 XT: system headroom still fits 94 MiB.
        assert!(packed_apart_fits(
            94 * MIB,
            Some(Figures {
                budget: 4096 * MIB,
                system: 11474 * MIB,
                used: 6696 * MIB,
            }),
        ));
        // (b) Genuinely tight system VRAM: only 37 MiB free cannot fit 94 MiB extra.
        assert!(!packed_apart_fits(
            94 * MIB,
            Some(Figures {
                budget: 4096 * MIB,
                system: 6787 * MIB,
                used: 6750 * MIB,
            }),
        ));
        // Exact boundary stays strict (`room > extra`).
        assert!(!packed_apart_fits(
            94 * MIB,
            Some(Figures {
                budget: 4096 * MIB,
                system: 6790 * MIB,
                used: 6696 * MIB,
            }),
        ));
        // `system == 0` falls back to `budget`.
        assert!(packed_apart_fits(
            94 * MIB,
            Some(Figures {
                budget: 8192 * MIB,
                system: 0,
                used: 6000 * MIB,
            }),
        ));
        assert!(!packed_apart_fits(
            94 * MIB,
            Some(Figures {
                budget: 4096 * MIB,
                system: 0,
                used: 4050 * MIB,
            }),
        ));
        // (c) `None` figures preserves the existing fallback (`false`).
        assert!(!packed_apart_fits(94 * MIB, None));
        assert!(!packed_apart_fits(0, None));
    }

    #[test]
    fn packed_apart_fits_for_isolates_12gb_reset_without_starving_8gb() {
        use super::packed_apart_fits_for;
        use crate::cardmem::Figures;

        const MIB: u64 = 1 << 20;
        // 12 GB RTX 3080 Ti during When::Reset: budget dipped to 10,182 MiB (< 10 GiB),
        // used 8,584 MiB, 191 MiB extra -> 1,598 MiB real headroom keeps full isolation ON.
        assert!(packed_apart_fits_for(
            191 * MIB,
            Some(Figures {
                budget: 10_182 * MIB,
                system: 10_182 * MIB,
                used: 8_584 * MIB,
            }),
            true,
        ));
        // 12 GB card with only 400 MiB left above 512 MiB safety margin still keeps headroom.
        assert!(!packed_apart_fits_for(
            289 * MIB,
            Some(Figures {
                budget: 10_400 * MIB,
                system: 10_400 * MIB,
                used: 9_700 * MIB,
            }),
            true,
        ));
        // Genuine 8 GB card falls back to half-size only even at low boot-time `used`
        // (saving ~268 MiB non-evictable alias heap on 8 GB 4K).
        assert!(!packed_apart_fits_for(
            191 * MIB,
            Some(Figures {
                budget: 7_200 * MIB,
                system: 7_200 * MIB,
                used: 5_500 * MIB,
            }),
            true,
        ));
        assert!(!packed_apart_fits_for(
            268 * MIB,
            Some(Figures {
                budget: 7_131 * MIB,
                system: 7_131 * MIB,
                used: 1_977 * MIB,
            }),
            true,
        ));
        // Exact 8.5 GiB boundary still falls back; >8.5 GiB keeps `APART_SLACK_SMALL`.
        assert!(!packed_apart_fits_for(
            191 * MIB,
            Some(Figures {
                budget: 8_704 * MIB,
                system: 8_704 * MIB,
                used: 1_000 * MIB,
            }),
            true,
        ));
        assert!(packed_apart_fits_for(
            191 * MIB,
            Some(Figures {
                budget: 9_200 * MIB,
                system: 9_200 * MIB,
                used: 1_977 * MIB,
            }),
            true,
        ));
    }

    #[test]
    fn half_packed_targets_overlap_nothing_and_the_rest_stays() {
        use super::{apart_intervals, is_half_packed_target};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_UNKNOWN,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC,
        };
        let p = PAGE as u64;
        let both = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let desc = |width: u64, height: u32, fmt, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
            ..Default::default()
        };
        let descs = [
            desc(1712, 960, DXGI_FORMAT_R11G11B10_FLOAT, both),
            desc(856, 480, DXGI_FORMAT_R11G11B10_FLOAT, both),
            desc(854, 480, DXGI_FORMAT_R11G11B10_FLOAT, both),
            desc(856, 480, DXGI_FORMAT_R32G32B32A32_FLOAT, both),
            desc(856, 480, DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            desc(856, 480, DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
            desc(856, 480, DXGI_FORMAT_R11G11B10_FLOAT, both),
        ];
        let matched: Vec<bool> = descs.iter().map(|d| is_half_packed_target(d, &descs)).collect();
        assert_eq!(matched, [false, true, false, false, true, false, true]);
        assert!(!is_half_packed_target(&descs[1], &descs[1..]));
        // Odd side halves down or up (`26-mandy` `light_of_half_a_size`).
        let odd = [
            desc(1707, 960, DXGI_FORMAT_R11G11B10_FLOAT, both),
            desc(853, 480, DXGI_FORMAT_R11G11B10_FLOAT, both),
            desc(854, 480, DXGI_FORMAT_R11G11B10_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        ];
        assert_eq!(
            odd.iter().map(|d| is_half_packed_target(d, &odd)).collect::<Vec<_>>(),
            [false, true, true]
        );
        // Mip chain stays out of `half` match.
        let mipped = [
            desc(1712, 960, DXGI_FORMAT_R11G11B10_FLOAT, both),
            D3D12_RESOURCE_DESC { MipLevels: 5, ..desc(856, 480, DXGI_FORMAT_R11G11B10_FLOAT, both) },
        ];
        assert!(!is_half_packed_target(&mipped[1], &mipped));

        let items = [(0, 4 * p, p), (0, p, p), (0, p, p), (0, p, p), (0, p, p), (0, p, p), (0, p, p)];
        let mut offsets = vec![0u64; 7];
        let mut placed = vec![vec![(0, 4 * p, 0), (0, p, 1), (0, p, 2), (0, p, 3), (0, p, 4), (0, p, 5), (0, p, 6)]];
        assert_eq!(apart_intervals(&items, &[1, 4, 6], &mut offsets, &mut placed), 3);
        assert_eq!(offsets, [0, 4 * p, 0, 0, 5 * p, 0, 6 * p]);
        assert_eq!(apart_intervals(&items, &[1, 4, 6], &mut offsets, &mut placed), 0);
    }

    #[test]
    fn alias_heap_max_mb_caps_slab_bytes_and_defaults_to_64_on_10g_or_less() {
        use super::{
            DEFAULT_SLAB_BYTES, DEFAULT_SLAB_BYTES_ULTRA_LOW_VRAM, alias_heap_max_bytes_for,
            effective_slab_bytes_for, prewarm_count_for,
        };
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // `S-09` Bucket 3 HW-tier gate: default alias-heap max caps at 64 MiB for
        // `<= 4.5 GiB` (`ultra_low_vram`, even without mesh shaders) and native-mesh
        // `<= 10 GiB` GPUs; legacy non-mesh `> 4.5 GiB` (Pascal 8 GB) and `> 10 GiB` stay 512 MiB.
        assert_eq!(alias_heap_max_bytes_for(None, 3 * GIB, false), 64 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 4_608 * MIB, false), 64 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 8 * GIB, true), 64 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 8 * GIB, false), 512 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 10 * GIB, true), 64 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 10 * GIB, false), 512 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 10_241 * MIB, true), 512 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 12 * GIB, true), 512 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 16 * GIB, true), 512 * MIB);
        assert_eq!(alias_heap_max_bytes_for(None, 0, true), 512 * MIB);
        // Explicit `LARP_ALIAS_HEAP_MAX_MB` override always wins.
        assert_eq!(alias_heap_max_bytes_for(Some("256"), 8 * GIB, true), 256 * MIB);
        assert_eq!(alias_heap_max_bytes_for(Some("0"), 8 * GIB, true), 0);
        assert_eq!(alias_heap_max_bytes_for(Some("32"), 16 * GIB, true), 32 * MIB);

        assert_eq!(effective_slab_bytes_for(None, None, false, 12 * GIB, true), DEFAULT_SLAB_BYTES);
        assert_eq!(effective_slab_bytes_for(None, None, false, 16 * GIB, true), DEFAULT_SLAB_BYTES);
        assert_eq!(effective_slab_bytes_for(None, None, false, 8 * GIB, true), 64 * MIB);
        assert_eq!(effective_slab_bytes_for(None, None, false, 8 * GIB, false), DEFAULT_SLAB_BYTES);
        assert_eq!(effective_slab_bytes_for(None, None, false, 10 * GIB, true), 64 * MIB);
        assert_eq!(
            effective_slab_bytes_for(None, None, true, 3 * GIB, false),
            DEFAULT_SLAB_BYTES_ULTRA_LOW_VRAM
        );
        assert_eq!(effective_slab_bytes_for(Some("0"), None, false, 12 * GIB, true), 512 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("0"), None, false, 8 * GIB, true), 64 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("0"), None, false, 8 * GIB, false), 512 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("0"), Some("0"), false, 8 * GIB, true), 0);
        assert_eq!(effective_slab_bytes_for(Some("512"), Some("256"), false, 8 * GIB, true), 256 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("64"), Some("512"), false, 12 * GIB, true), 64 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("256"), Some("0"), false, 8 * GIB, true), 256 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("128"), None, true, 3 * GIB, false), 64 * MIB);
        assert_eq!(effective_slab_bytes_for(Some("128"), Some("512"), true, 3 * GIB, false), 128 * MIB);
        assert_eq!(effective_slab_bytes_for(None, Some("32"), true, 3 * GIB, false), 32 * MIB);

        assert_eq!(prewarm_count_for(None, true, true, true), 0);
        assert_eq!(prewarm_count_for(None, false, true, true), 0);
        assert_eq!(prewarm_count_for(None, true, true, false), 2);
        assert_eq!(prewarm_count_for(None, false, true, false), 4);
        assert_eq!(prewarm_count_for(None, false, false, false), 5);
        assert_eq!(prewarm_count_for(Some("4"), true, true, true), 4);
        assert_eq!(prewarm_count_for(Some("20"), false, false, false), 12);
        assert_eq!(prewarm_count_for(Some("bad"), true, true, true), 0);
    }

    #[test]
    fn recycled_slab_eligibility_checks_size_align_and_flags() {
        use super::{BOOT_SLAB_ALIGN, DEFAULT_SLAB_BYTES, PAGE, recycled_slab_eligible};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, D3D12_HEAP_FLAG_NONE,
        };
        let good = D3D12_HEAP_DESC {
            SizeInBytes: DEFAULT_SLAB_BYTES,
            Alignment: BOOT_SLAB_ALIGN,
            Flags: D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
            ..Default::default()
        };
        assert!(recycled_slab_eligible(&good, PAGE as u64, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED));
        let queried = D3D12_HEAP_DESC { Flags: D3D12_HEAP_FLAG_NONE, ..good };
        assert!(recycled_slab_eligible(&queried, PAGE as u64, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED));
        let partial = D3D12_HEAP_DESC { SizeInBytes: 97 << 20, Alignment: PAGE as u64, Flags: D3D12_HEAP_FLAG_NONE, ..good };
        assert!(recycled_slab_eligible(&partial, PAGE as u64, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED));
        assert!(!recycled_slab_eligible(&good, 0, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED));
        assert!(!recycled_slab_eligible(&queried, PAGE as u64, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS));
        let huge = D3D12_HEAP_DESC { SizeInBytes: DEFAULT_SLAB_BYTES * 3, ..good };
        assert!(!recycled_slab_eligible(&huge, PAGE as u64, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED));
    }

    #[test]
    fn prewarm_slab_counts_right_sized_and_release_after_boot_settles() {
        use super::{
            BOOT_SLAB_RELEASE_WORLD_FRAMES, effective_prewarm_slab_count,
            should_release_boot_slabs,
        };
        assert_eq!(effective_prewarm_slab_count(None, true, true), 2);
        assert_eq!(effective_prewarm_slab_count(None, false, true), 4);
        assert_eq!(effective_prewarm_slab_count(None, false, false), 5);
        assert_eq!(effective_prewarm_slab_count(Some("0"), false, false), 0);
        assert_eq!(effective_prewarm_slab_count(Some(" 8 "), true, true), 8);
        assert_eq!(effective_prewarm_slab_count(Some("99"), false, false), 12);
        assert_eq!(effective_prewarm_slab_count(Some("bad"), false, false), 5);

        assert!(!should_release_boot_slabs(0, false, 3));
        assert!(!should_release_boot_slabs(BOOT_SLAB_RELEASE_WORLD_FRAMES - 1, false, 3));
        assert!(should_release_boot_slabs(BOOT_SLAB_RELEASE_WORLD_FRAMES, false, 3));
        assert!(!should_release_boot_slabs(BOOT_SLAB_RELEASE_WORLD_FRAMES, true, 3));
        assert!(!should_release_boot_slabs(BOOT_SLAB_RELEASE_WORLD_FRAMES, false, 0));
    }

    #[test]
    fn rg_transient_alias_packs_disjoint_and_excludes_dlss_rr_rgba8() {
        use super::{
            ALIAS_SAVED_BYTES, RgTransientInterval, is_dlss_rr_gbuffer_excluded_for,
            pack_rg_transient_intervals, parse_rg_transient_alias, poolheap_alias_saved_mib,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        };
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        assert!(parse_rg_transient_alias(None));
        assert!(parse_rg_transient_alias(Some("")));
        assert!(parse_rg_transient_alias(Some("   ")));
        assert!(!parse_rg_transient_alias(Some("0")));
        assert!(!parse_rg_transient_alias(Some("1")));

        let rgba8 = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ..Default::default()
        };
        let r11 = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            Format: DXGI_FORMAT_R11G11B10_FLOAT,
            ..Default::default()
        };
        assert!(is_dlss_rr_gbuffer_excluded_for(&rgba8, true, Some([1920, 1080]), false));
        assert!(is_dlss_rr_gbuffer_excluded_for(&rgba8, true, None, false));
        assert!(!is_dlss_rr_gbuffer_excluded_for(&rgba8, true, Some([1920, 1080]), true));
        assert!(!is_dlss_rr_gbuffer_excluded_for(&rgba8, false, Some([1920, 1080]), false));
        assert!(!is_dlss_rr_gbuffer_excluded_for(&r11, true, Some([1920, 1080]), false));

        let mib = |n: u64| n << 20;
        let items = [
            RgTransientInterval { id: 1, size: mib(8), alignment: 64 << 10, first_pass: 0, last_pass: 1, can_alias: true, is_buffer: false, dxgi_format: 28 },
            RgTransientInterval { id: 2, size: mib(8), alignment: 64 << 10, first_pass: 2, last_pass: 3, can_alias: true, is_buffer: false, dxgi_format: 26 },
            RgTransientInterval { id: 3, size: mib(8), alignment: 64 << 10, first_pass: 4, last_pass: 5, can_alias: true, is_buffer: false, dxgi_format: 26 },
        ];
        let no_rr = pack_rg_transient_intervals(&items, false);
        assert_eq!(no_rr.unaliased_bytes, mib(24));
        assert_eq!(no_rr.packed_bytes, mib(8));
        assert_eq!(no_rr.saved_bytes, mib(16));

        // With DLSS-RR active, id=1 (RGBA8) stays disjoint from id=2 and id=3 while 2 & 3 still alias!
        let with_rr = pack_rg_transient_intervals(&items, true);
        assert_eq!(with_rr.packed_bytes, mib(16));
        assert_eq!(with_rr.saved_bytes, mib(8));
        assert_eq!(with_rr.offsets[1], with_rr.offsets[2]);
        assert_ne!(with_rr.offsets[0], with_rr.offsets[1]);

        ALIAS_SAVED_BYTES.store(mib(64), std::sync::atomic::Ordering::Relaxed);
        assert_eq!(poolheap_alias_saved_mib(), 64);
    }

    #[test]
    fn raw_reflections_isolate_all_three_trace_formats_and_refuse_on_tight_vram() {
        use super::{AliasPolicy, RAW_REFLECTIONS, Why, by_policy};
        use crate::cardmem::Figures;

        assert_eq!(RAW_REFLECTIONS.map(|f| f.0), [26, 34, 42]);
        for (asked, own) in [
            (None, vec![26, 34, 42]),
            (Some(""), vec![26, 34, 42]),
            (Some("10,34"), vec![10, 34, 26, 42]),
        ] {
            let player = AliasPolicy::new(asked, true);
            let policy = player.for_raw_reflections();
            assert_eq!(policy.own, own);
            assert_eq!(policy.automatic, player.automatic);
            assert!(player.raw.is_empty());
        }

        const MIB: u64 = 1 << 20;
        let members = [(26i32, 32 * MIB), (34, 16 * MIB), (42, 8 * MIB)];
        let tight = Figures { budget: 4096 * MIB, system: 4096 * MIB, used: 4080 * MIB };
        let player = AliasPolicy::new(None, true);
        let ended = std::cell::Cell::new(false);
        let out = by_policy(
            &player,
            true,
            |fmts| members.iter().any(|(f, _)| fmts.contains(f)),
            |policy| {
                let extra = policy.optional_bytes(members.iter().copied());
                if !policy.raw.is_empty() && !AliasPolicy::fits(Some(tight), extra) {
                    Err(Why::NoHeap)
                } else {
                    Ok(policy.own.clone())
                }
            },
            || ended.set(true),
        );
        assert!(ended.get());
        assert_eq!(out.unwrap(), vec![26]);
    }

    #[test]
    fn replaced_retry_backoff_accelerates_under_vram_pressure_without_exhausting_looks() {
        use super::{LOOK_AGAIN_MS, LOOK_PRESSURE_MS, LOOKS, MAX_FAST_LOOKS, Layout, State};
        const TEST_POOL: (usize, usize) = (0x1000, 0x2000);
        let mk = |placement| Layout {
            id: placement,
            range: TEST_POOL,
            placement,
            heaps: Vec::new(),
            places: HashMap::new(),
            twin_heap: None,
            twin_places: HashMap::new(),
            live_tokens: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        };
        let mut s = State { layouts: vec![mk(1)], ..Default::default() };
        s.replace(2, &[TEST_POOL]);
        // Under VRAM pressure, retry at `LOOK_PRESSURE_MS` up to `MAX_FAST_LOOKS` without burning `LOOKS`.
        assert!(s.looked_with_pressure(1000, true, |_| Some(0), |_| 1).is_empty());
        assert_eq!(s.replaced[0].due, 1000 + LOOK_PRESSURE_MS);
        assert_eq!(s.replaced[0].fast_looks, 1);
        assert_eq!(s.replaced[0].looks, 0);
        // Once fast polls hit the cap, normal backoff resumes until `LOOKS`.
        for i in 1..MAX_FAST_LOOKS {
            let now = 1000 + i * LOOK_PRESSURE_MS;
            assert!(s.looked_with_pressure(now, true, |_| Some(0), |_| 1).is_empty());
        }
        assert_eq!(s.replaced[0].fast_looks, MAX_FAST_LOOKS);
        assert_eq!(s.replaced[0].looks, 0);
        assert!(s.looked_with_pressure(9000, true, |_| Some(0), |_| 1).is_empty());
        assert_eq!(s.replaced[0].looks, 1);
        assert_eq!(s.replaced[0].due, 9000 + LOOK_AGAIN_MS);
        for _ in 2..LOOKS {
            assert!(s.looked_with_pressure(9000, false, |_| Some(0), |_| 1).is_empty());
        }
        let ended = s.looked_with_pressure(9000, false, |_| Some(0), |_| 1);
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].layout.looks, LOOKS);
    }

    #[test]
    fn own_textures_swept_until_last_owner_gone_and_buffers_excluded() {
        use super::{Eviction, PAGE, left, own_name};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        };
        const POOL: (usize, usize) = (0x2000_0000, 0x2010_0000);
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            ..Default::default()
        };
        assert_eq!(own_name(0) & 1, 1);
        assert_eq!(own_name(1) & 1, 1);
        assert_ne!(own_name(1), own_name(2));

        let mut s = State::default();
        s.add_member(
            POOL.0,
            Member { object: 10, placement: 1, layout: None, end: POOL.0 + PAGE, desc: tex_desc, casts: Box::default(), twin: None },
        );
        // Buffer at another address must NOT enter `s.objects` or pin separate textures.
        s.add_member(
            POOL.0 + PAGE,
            Member { object: 99, placement: 1, layout: None, end: POOL.0 + 2 * PAGE, desc: super::buffer_desc(PAGE as u64), casts: Box::default(), twin: None },
        );
        s.add_member(
            POOL.0,
            Member { object: 11, placement: 2, layout: None, end: POOL.0 + PAGE, desc: tex_desc, casts: Box::default(), twin: None },
        );
        assert_eq!(s.objects.get(&10).copied(), Some((POOL.0, 1)));
        assert_eq!(s.objects.get(&11).copied(), Some((POOL.0, 2)));
        assert!(!s.objects.contains_key(&99));

        s.own.insert(1, 100 << 20);
        assert!(s.replace(1, &[POOL]).is_empty() && s.replaced.is_empty());
        s.own.insert(2, 1);
        assert!(s.replace(2, &[POOL]).is_empty());
        assert_eq!(s.own.keys().copied().collect::<Vec<_>>(), vec![2]);
        assert!(matches!(s.replaced[0].eviction, Eviction::Owners(ref o) if o.len() == 1 && o.contains(&10)));

        let names = s.take_due_names(0);
        assert_eq!(names, [own_name(1)]);
        assert!(s.looked_with_pressure(0, false, |r| r.names().any(|n| names.contains(&n)).then_some(3), left).is_empty());

        // Releasing a placement-2 object must not release placement 1.
        assert!(s.remove_member(11, POOL.0));
        assert!(matches!(s.replaced[0].eviction, Eviction::Owners(_)));

        // Releasing the last placement-1 owner schedules an immediate final sweep.
        assert!(s.remove_member(10, POOL.0));
        assert!(matches!(s.replaced[0].eviction, Eviction::Released));
        assert_eq!(s.replaced[0].due, 0);

        let names = s.take_due_names(2);
        assert_eq!(names, [own_name(1)]);
        let ended = s.looked_with_pressure(2, false, |r| r.names().any(|n| names.contains(&n)).then_some(4), left);
        assert_eq!(ended.len(), 1);
        assert_eq!((ended[0].layout.placement, ended[0].layout.slots, ended[0].layout.looks, ended[0].left), (1, 7, 2, 0));
        assert!(s.replaced.is_empty());
    }

    #[test]
    fn own_texture_without_owners_and_late_arrival_during_sweep() {
        use super::{Eviction, left, own_name};
        let mut s = State::default();
        s.own.insert(1, 50 << 20);
        assert!(s.replace(2, &[]).is_empty());
        assert!(s.ended(left).is_empty());
        let names = s.take_due_names(0);
        assert_eq!(names, [own_name(1)]);
        // Completes in one sweep even under VRAM pressure (`looks == 0, fast_looks == 1`).
        let ended = s.looked_with_pressure(0, true, |_| Some(5), left);
        assert_eq!(ended.len(), 1);
        assert_eq!((ended[0].layout.slots, ended[0].layout.fast_looks, ended[0].left), (5, 1, 0));
        assert!(s.replaced.is_empty() && s.own.is_empty());

        // Late texture registered while a sweep is in flight must trigger a follow-up sweep.
        s.objects.insert(10, (0x3000, 1));
        s.own.insert(1, 5);
        s.replace(2, &[]);
        let begun = s.take_due_names(0);
        assert_eq!(begun, [own_name(1)]);
        s.own.insert(1, 3);
        assert!(s.remove_member(10, 0x3000));
        s.replace(2, &[]);
        assert_eq!(s.replaced[0].own, Some(8));
        assert!(matches!(s.replaced[0].eviction, Eviction::Released));
        assert!(s.looked_with_pressure(0, false, |r| r.names().any(|n| begun.contains(&n)).then_some(1), left).is_empty());
        assert_eq!(s.replaced[0].due, 0);
        let next = s.take_due_names(0);
        assert_eq!(next, [own_name(1)]);
        let ended = s.looked_with_pressure(0, false, |r| r.names().any(|n| next.contains(&n)).then_some(2), left);
        assert_eq!(ended.len(), 1);
        assert_eq!((ended[0].layout.slots, ended[0].left), (3, 0));
    }

    #[test]
    fn stale_scan_cadence_fires_every_600_frames_even_when_ticks_skip_multiples() {
        use super::{STALE_SCAN_EVERY, StaleTracker};
        assert_eq!(STALE_SCAN_EVERY, 600);
        let mut tracker = StaleTracker::default();
        assert!(!tracker.scan_due(0));
        assert!(!tracker.scan_due(599));
        assert!(tracker.scan_due(600));
        assert!(tracker.scan_due(617));
        assert!(tracker.scan(617).is_empty());
        assert_eq!(tracker.last_scan, 617);
        assert!(!tracker.scan_due(1216));
        assert!(tracker.scan_due(1217));
        assert!(tracker.scan(1217).is_empty());
        assert_eq!(tracker.last_scan, 1217);
    }

    #[test]
    fn stale_demotes_dup_frame_rts_at_1200f_and_overlapped_non_rts_at_3600f() {
        use super::{STALE_OTHER_FRAMES, STALE_PICTURES, STALE_RT_FRAMES, StaleTouch, StaleTracker};
        use crate::residency::Priority;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_FLAG_NONE,
        };

        assert_eq!(STALE_RT_FRAMES, 1200);
        assert_eq!(STALE_OTHER_FRAMES, 3600);
        let mk_desc = |w: u64, h: u32, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Flags: flags,
            ..Default::default()
        };
        let rt_desc = mk_desc(1920, 1080, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        let uav_desc = mk_desc(512, 512, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let plain_desc = mk_desc(512, 512, D3D12_RESOURCE_FLAG_NONE);

        let mut tracker = StaleTracker::default();
        // 8 active sibling frame RTs touched recently (keeps `frame_sizes` populated).
        for i in 0..STALE_PICTURES {
            tracker.record_member(100 + i, 0x1000_0000 + i * 0x1000, 0x1000_1000 + i * 0x1000, &rt_desc, 100);
        }
        // Duplicate boot RT at frame 100 + UAV and plain textures overlapped by a newer texture.
        tracker.record_member(200, 0x2000_0000, 0x2001_0000, &rt_desc, 100);
        tracker.record_member(300, 0x3000_0000, 0x3001_0000, &uav_desc, 100);
        tracker.record_member(301, 0x3000_0000, 0x3001_0000, &uav_desc, 200);
        tracker.record_member(400, 0x4000_0000, 0x4001_0000, &plain_desc, 100);
        tracker.record_member(401, 0x4000_0000, 0x4001_0000, &plain_desc, 200);

        // Touching an untracked object must NOT enable `touch_active`.
        assert_eq!(tracker.touch(999, 100), StaleTouch::Untracked);
        assert!(!tracker.touch_active);

        // Without `touch_active`, live boot-created RTs must NEVER be falsely demoted.
        assert!(tracker.scan(5000).is_empty());
        assert!(!tracker.entries[&200].demoted);
        assert!(!tracker.entries[&300].demoted);
        assert!(!tracker.entries[&400].demoted);

        // Enable touch tracking and reset scan cursor cleanly.
        tracker.last_scan = 0;
        for i in 0..STALE_PICTURES {
            assert_eq!(tracker.touch(100 + i, 1299), StaleTouch::Active);
        }
        assert!(tracker.touch_active);
        assert!(tracker.scan(1299).is_empty(), "1199f age must not demote dup RT");

        // At 1300f (age 1200f): duplicate RT 200 demotes; UAV 300 and plain 400 do not.
        tracker.last_scan = 0;
        for i in 0..STALE_PICTURES {
            assert_eq!(tracker.touch(100 + i, 1300), StaleTouch::Active);
        }
        assert_eq!(tracker.scan(1300), vec![200]);
        assert!(tracker.entries[&200].demoted);
        assert!(!tracker.entries[&300].demoted);
        assert!(!tracker.entries[&400].demoted);

        // Next use of demoted RT restores `Priority::Critical` and resets `last_frame`.
        assert_eq!(tracker.touch(200, 1400), StaleTouch::Restored(Some(Priority::Critical)));
        assert!(!tracker.entries[&200].demoted);
        assert_eq!(tracker.entries[&200].last_frame, 1400);
        assert_eq!(tracker.touch(200, 1401), StaleTouch::Active);

        // Overlapped UAV 300 and plain 400 stay alive at 3699f and demote at 3700f.
        tracker.last_scan = 0;
        assert!(tracker.scan(3699).is_empty());
        tracker.last_scan = 0;
        let mut demoted = tracker.scan(3700);
        demoted.sort_unstable();
        assert_eq!(demoted, vec![300, 400]);
        assert_eq!(tracker.touch(300, 3800), StaleTouch::Restored(Some(Priority::Elevated)));
        assert!(!tracker.entries[&300].demoted);
        assert_eq!(tracker.touch(400, 3800), StaleTouch::Restored(None));
        assert!(!tracker.entries[&400].demoted);
    }

    #[test]
    fn stale_touch_public_api_activates_tracks_and_restores() {
        use super::{Member, PAGE, STALE_PICTURES, State, StaleTouch, state, touch};
        use crate::residency::Priority;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };

        assert_eq!(touch(0, 100), StaleTouch::Untracked);

        const BASE_OBJ: usize = 0x7E57_0000_0000;
        const BASE_ADDR: usize = 0x7E57_1000_0000;
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mk = |idx: usize| Member {
            object: BASE_OBJ + idx,
            placement: u64::MAX - 1,
            layout: None,
            end: BASE_ADDR + idx * PAGE + PAGE,
            desc: rt_desc,
            casts: Box::default(),
            twin: None,
        };
        let saved = {
            let mut g = state();
            let s = g.get_or_insert_with(State::default);
            let prev = (s.stale.last_scan, s.stale.touch_active);
            for i in 0..=STALE_PICTURES {
                s.add_member_at(BASE_ADDR + i * PAGE, mk(i), 100);
            }
            s.stale.last_scan = 0;
            prev
        };
        let touch_retry = |obj, now| {
            let mut out = touch(obj, now);
            for _ in 0..64 {
                if out != StaleTouch::Busy {
                    break;
                }
                std::thread::yield_now();
                out = touch(obj, now);
            }
            out
        };

        // Guard cleanup even on assertion failure.
        struct Cleanup {
            prev: (u64, bool),
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let mut g = state();
                if let Some(s) = g.as_mut() {
                    for i in 0..=STALE_PICTURES {
                        s.remove_member(BASE_OBJ + i, BASE_ADDR + i * PAGE);
                    }
                    s.stale.last_scan = self.prev.0;
                    s.stale.touch_active = self.prev.1;
                }
            }
        }
        let _cleanup = Cleanup { prev: saved };

        for i in 0..STALE_PICTURES {
            assert_eq!(touch_retry(BASE_OBJ + i, 1300), StaleTouch::Active);
        }
        let demoted = {
            let mut g = state();
            g.as_mut().expect("state").stale.scan(1300)
        };
        assert!(demoted.contains(&(BASE_OBJ + STALE_PICTURES)));
        assert_eq!(
            touch_retry(BASE_OBJ + STALE_PICTURES, 1400),
            StaleTouch::Restored(Some(Priority::Critical))
        );
        assert_eq!(touch_retry(BASE_OBJ + STALE_PICTURES, 1401), StaleTouch::Active);
    }

    #[test]
    fn slab_layout_log_line_formats_actual_slab_mib() {
        let s64 = super::slab_layout_log_line(64 << 20);
        assert!(s64.contains("64 MiB slabs"), "{s64}");
        assert!(!s64.contains("128 MiB slabs"), "{s64}");
        let s128 = super::slab_layout_log_line(128 << 20);
        assert!(s128.contains("128 MiB slabs"), "{s128}");
        let s256 = super::slab_layout_log_line(256 << 20);
        assert!(s256.contains("256 MiB slabs"), "{s256}");
    }

    #[test]
    fn heap_dropper_offloads_on_worker_and_bypasses_sync_when_tight_oom_or_shutdown() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc::{Receiver, Sender, channel};
        use std::thread::ThreadId;
        use std::time::Duration;

        use super::heap_dropper::{
            COOP_PAUSE_MAX, Dropper, MANY_PENDING, coop_pause, should_drop_synchronously,
        };

        // 1. Cooperative pause math & synchronous bypass truth table.
        let ms = Duration::from_millis;
        assert_eq!(coop_pause(ms(1), 0, false), Duration::ZERO);
        assert_eq!(coop_pause(ms(1), 5, false), ms(1));
        assert_eq!(coop_pause(ms(30), 500, false), COOP_PAUSE_MAX);
        assert_eq!(coop_pause(ms(1), MANY_PENDING, true), ms(1));
        assert_eq!(coop_pause(ms(1), MANY_PENDING + 1, true), Duration::ZERO);

        assert!(!should_drop_synchronously(false, false, false, true));
        assert!(should_drop_synchronously(true, false, false, true));
        assert!(should_drop_synchronously(false, true, false, true));
        assert!(should_drop_synchronously(false, false, true, true));
        assert!(should_drop_synchronously(false, false, false, false));

        struct DropProbe {
            id: u32,
            tx: Sender<(u32, ThreadId)>,
            entered: Option<Sender<()>>,
            gate: Option<Receiver<()>>,
        }
        impl Drop for DropProbe {
            fn drop(&mut self) {
                if let Some(entered) = &self.entered {
                    let _ = entered.send(());
                }
                if let Some(rx) = &self.gate {
                    let _ = rx.recv();
                }
                let _ = self.tx.send((self.id, std::thread::current().id()));
            }
        }

        let caller_tid = std::thread::current().id();
        let dropper = Arc::new(Dropper::<DropProbe>::new());
        let tight = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();

        // 2. Without a live worker, falls back synchronously on caller thread.
        assert!(!dropper.enqueue_or_drop(
            vec![DropProbe { id: 1, tx: tx.clone(), entered: None, gate: None }],
            false,
        ));
        assert_eq!(rx.try_recv().unwrap(), (1, caller_tid));

        // 3. Start worker thread and wait until alive.
        let worker = {
            let d = Arc::clone(&dropper);
            let t = Arc::clone(&tight);
            std::thread::spawn(move || d.work_loop(|| t.load(Ordering::Acquire)))
        };
        while !dropper.is_worker_alive() {
            std::thread::yield_now();
        }
        let worker_tid = worker.thread().id();

        // 4. Cold/normal drop routes asynchronously to worker thread without blocking caller.
        let (entered_tx, entered_rx) = channel();
        let (gate_tx, gate_rx) = channel();
        assert!(dropper.enqueue_or_drop(
            vec![
                DropProbe { id: 2, tx: tx.clone(), entered: Some(entered_tx), gate: Some(gate_rx) },
                DropProbe { id: 3, tx: tx.clone(), entered: None, gate: None },
            ],
            false,
        ));
        // Wait until worker has popped probe 2 and released the queue mutex before probing OOM drain.
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(rx.try_recv().is_err(), "worker blocked on probe 2; caller did not block");

        // 5. Tight VRAM bypasses queue immediately and drops synchronously on caller thread.
        assert!(!dropper.enqueue_or_drop(
            vec![DropProbe { id: 4, tx: tx.clone(), entered: None, gate: None }],
            true,
        ));
        assert_eq!(rx.try_recv().unwrap(), (4, caller_tid));

        // 6. Active OOM bypass drops synchronously AND `drain_pending_try` deterministically
        //    flushes probe 3 queued behind the in-flight probe 2 on the caller thread.
        {
            let _oom = dropper.enter_oom_bypass_for();
            assert!(!dropper.enqueue_or_drop(
                vec![DropProbe { id: 5, tx: tx.clone(), entered: None, gate: None }],
                false,
            ));
            assert_eq!(rx.try_recv().unwrap(), (5, caller_tid));
            let drained = dropper.drain_pending_try();
            assert_eq!(drained.len(), 1);
            drop(drained);
            assert_eq!(rx.try_recv().unwrap(), (3, caller_tid));
        }

        // 7. Release probe 2 -> completes on worker thread, then shutdown cleanly.
        gate_tx.send(()).unwrap();
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), (2, worker_tid));

        dropper.shutdown();
        worker.join().unwrap();
        assert!(!dropper.is_worker_alive());

        // 8. Post-shutdown drops always execute synchronously on caller thread.
        assert!(!dropper.enqueue_or_drop(
            vec![DropProbe { id: 6, tx, entered: None, gate: None }],
            false,
        ));
        assert_eq!(rx.try_recv().unwrap(), (6, caller_tid));
    }
}
