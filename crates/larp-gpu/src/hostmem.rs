//! The memory the layer takes on the host device, by pool: what each pool
//! holds now, in every build, for a log line ([`second`]) and the
//! performance panel (`crate::overlay::perf`).
//!
//! A pool is a purpose, as one tuning memory names it ([`Pool`]); the
//! maker of a resource names the pool, as a parameter of the function that
//! makes it (`Host::uav_buffer` and its kin, `crate::heaps::buffer`). Each
//! count says where the memory lies ([`Place`], from the heap's
//! properties): the card's own memory (heap types DEFAULT and GPU_UPLOAD,
//! a custom heap in pool L1) or the PC's (UPLOAD, READBACK, the custom
//! write-back heap of `Host::shared_buffer`).
//!
//! What is counted, and its bytes:
//! - A committed resource ([`committed`]): a buffer's width on 64 KiB (the
//!   step D3D12 places a buffer on), a texture's `GetResourceAllocationInfo`
//!   size.
//! - A heap used whole by one maker ([`heap`]): its size. A resource placed
//!   in it takes nothing more (`Host::uav_buffer_from`).
//! - A piece of a heap of `crate::heaps`' ([`piece`]): the piece's length,
//!   in the maker's pool; the heaps themselves ([`heap_of_pieces`]) are
//!   counted apart, and what pieces do not take of them is their free
//!   space.
//! - The textures the title places (`crate::texheap`): D3D12 Memory
//!   Allocator's own counts of its heaps and of the pieces taken, read when
//!   the account is read; the pieces are [`Pool::Streamed`], the rest of
//!   those heaps is free space.
//!
//! What is done with the account, the card's budget and what each pool
//! gives up for it, is `crate::cardmem`; its figures end the line.
//!
//! So the pools on the card and the free space of the layer's heaps there
//! are the card's memory the layer took. The system's count of the card's
//! memory in use (`Host::video_memory_groups`) less that is memory nothing
//! here names: the runtime's and the driver's own, DLSS's, the swap chain,
//! pipelines, descriptor and query heaps (not counted: small, and their
//! memory is the host's to lay out).
//!
//! A count ends when the host destroys the object: a private-data object of
//! the resource's or the heap's ([`Tag`]), which the host releases then, as
//! `crate::host`'s `Gone` and `crate::heaps`' pieces are; no release path
//! has to know of the account. A piece of `crate::heaps` is taken out by
//! that module's own private data, so a piece costs two atomic adds and
//! nothing else. The counts are atomics, read without a lock of the
//! layer's by the panel four times a second ([`now`]).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// What memory is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Pool {
    /// The textures the title places in its memory and streams: pieces of
    /// D3D12 Memory Allocator's heaps (`crate::texheap`), the kept mip
    /// textures among them (`crate::mips`).
    Streamed = 0,
    /// The title's texture objects (its render targets and the other
    /// textures it makes as objects, `crate::resource` `host_texture`),
    /// their depth twins and the buffers copies between twins and aliased
    /// textures go through.
    Textures,
    /// Host copies of title memory (`crate::shadow`): buffers on the card,
    /// windows mapped on the card or in the PC's memory, buffer objects'
    /// copies, the hashes of copies' pieces on the card.
    Copies,
    /// The title's graphics heap fed on the card (`crate::heapfeed`,
    /// `Host::uav_buffer_in_heap`).
    FedHeap,
    /// The buffers streamed geometry is cut from (`crate::pieces`).
    Geometry,
    /// Ray tracing (`crate::rt`): structures, scratch, the positions' pool,
    /// decoded inputs, instance arrays, counts.
    RayTracing,
    /// What binding takes: the lists' scratch chunks and constants on the
    /// card, indirect work's budget and arguments, the shift table
    /// (`crate::descriptor::host`), the walks' directory and tables
    /// (`crate::memory`), buffers a list's copy goes through.
    Bind,
    /// Frame generation's own textures (`crate::dlssfg`).
    FrameGen,
    /// The sharpening pass's copy of the upscaled picture (`crate::sharpen`).
    Sharpen,
    /// Upload and staging memory the CPU fills for the card to read.
    Upload,
    /// Memory the card writes for the CPU to read: read-back buffers,
    /// textures' read-back buffers (`crate::copyback`), what shaders wrote
    /// to copies fetched back, occlusion query results.
    ReadBack,
    /// Diagnostics and timing: time stamps, the pass recorder, captures.
    Diagnostics,
    /// The heaps the title's alias pool's host copies share
    /// (`crate::poolheap`); without sharing those copies are with the
    /// texture objects and the title memory copies.
    AliasPool,
    /// Ray Reconstruction / Ray Regeneration guide textures and denoiser buffers (`crate::rr`).
    RayReconstruction,
}

/// Every pool, in [`Pool`]'s order.
pub(crate) const POOLS: [Pool; 14] = [
    Pool::Streamed,
    Pool::Textures,
    Pool::Copies,
    Pool::FedHeap,
    Pool::Geometry,
    Pool::RayTracing,
    Pool::Bind,
    Pool::FrameGen,
    Pool::Sharpen,
    Pool::Upload,
    Pool::ReadBack,
    Pool::Diagnostics,
    Pool::AliasPool,
    Pool::RayReconstruction,
];
const N: usize = POOLS.len();

impl Pool {
    /// Its name in the log line and on the panel (20 characters at most).
    pub(crate) fn name(self) -> &'static str {
        let (key, fallback) = match self {
            Pool::Streamed => ("pool.streamed", "streamed textures"),
            Pool::Textures => ("pool.textures", "texture objects"),
            Pool::Copies => ("pool.copies", "title memory copies"),
            Pool::FedHeap => ("pool.fed_heap", "fed graphics heap"),
            Pool::Geometry => ("pool.geometry", "geometry pieces"),
            Pool::RayTracing => ("pool.ray_tracing", "ray tracing"),
            Pool::Bind => ("pool.bind", "bind scratch, tables"),
            Pool::FrameGen => ("pool.frame_gen", "frame generation"),
            Pool::Sharpen => ("pool.sharpen", "sharpening"),
            Pool::Upload => ("pool.upload", "upload, staging"),
            Pool::ReadBack => ("pool.read_back", "read-backs"),
            Pool::Diagnostics => ("pool.diagnostics", "diagnostics"),
            Pool::AliasPool => ("pool.alias_pool", "alias pool, shared"),
            Pool::RayReconstruction => ("pool.ray_reconstruction", "ray reconstruction"),
        };
        larp_core::i18n::lookup(key).unwrap_or(fallback)
    }
}

/// Where memory lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    /// The card's own memory.
    Card = 0,
    /// The PC's memory.
    Pc = 1,
}

/// Where a heap of `heap`'s properties lies.
pub(crate) fn place_of(heap: &D3D12_HEAP_PROPERTIES) -> Place {
    match heap.Type {
        D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD => Place::Card,
        D3D12_HEAP_TYPE_CUSTOM if heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L1 => Place::Card,
        D3D12_HEAP_TYPE_CUSTOM
            if heap.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                && heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L0
                && crate::host::uma_opt()
                && crate::cardmem::uma_mode() =>
        {
            Place::Card
        }
        _ => Place::Pc,
    }
}

/// Bytes alive by pool and place: committed resources, heaps used whole,
/// pieces of `crate::heaps`' heaps (not `crate::texheap`'s, read at
/// [`now`]).
static BYTES: [[AtomicU64; 2]; N] = [const { [const { AtomicU64::new(0) }; 2] }; N];
/// `crate::heaps`' heaps by place, and the bytes of their pieces taken.
static HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static IN_HEAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Objects that took no private data, so are not counted (said once).
static UNTAGGED: AtomicU64 = AtomicU64::new(0);
/// Live committed card-side bytes accounted to [`Pool::RayTracing`].
static COMMITTED_RT_CARD: AtomicU64 = AtomicU64::new(0);

/// Live committed card-side bytes in [`Pool::RayTracing`].
pub(crate) fn committed_rt_card() -> u64 {
    COMMITTED_RT_CARD.load(Ordering::Relaxed)
}

fn add(pool: Pool, place: Place, bytes: u64) {
    BYTES[pool as usize][place as usize].fetch_add(bytes, Ordering::Relaxed);
}

fn sub(pool: usize, place: usize, bytes: u64) {
    BYTES[pool][place].fetch_sub(bytes, Ordering::Relaxed);
}

/// `resource`, made committed in a heap of `heap`'s properties, is counted
/// into `pool` until the host destroys it.
pub(crate) fn committed(pool: Pool, heap: &D3D12_HEAP_PROPERTIES, resource: &ID3D12Resource) {
    // SAFETY: a plain query of a live resource.
    let desc = unsafe { resource.GetDesc() };
    let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        desc.Width.next_multiple_of(64 << 10)
    } else {
        let Some(host) = crate::host::host() else { return };
        // SAFETY: a plain query on a live device.
        unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
    };
    tag(resource, pool, place_of(heap), bytes, true);
}

/// `heap`, made for `pool` and used whole by it, is counted into it until
/// the host destroys it.
pub(crate) fn heap(pool: Pool, heap: &ID3D12Heap) {
    // SAFETY: a plain query of a live heap.
    let desc = unsafe { heap.GetDesc() };
    tag(heap, pool, place_of(&desc.Properties), desc.SizeInBytes, false);
}

/// A heap of `crate::heaps`' of `bytes` was made at `place`;
/// [`heap_of_pieces_gone`] when it is released.
pub(crate) fn heap_of_pieces(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A heap [`heap_of_pieces`] counted was released.
pub(crate) fn heap_of_pieces_gone(place: Place, bytes: u64) {
    HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// A piece of `bytes` of a heap of `crate::heaps`' at `place` was taken for
/// `pool`; [`piece_back`] when it is given back.
pub(crate) fn piece(pool: Pool, place: Place, bytes: u64) {
    add(pool, place, bytes);
    IN_HEAPS[place as usize].fetch_add(bytes, Ordering::Relaxed);
}

/// A piece [`piece`] counted was given back.
pub(crate) fn piece_back(pool: Pool, place: Place, bytes: u64) {
    sub(pool as usize, place as usize, bytes);
    IN_HEAPS[place as usize].fetch_sub(bytes, Ordering::Relaxed);
}

/// Counts `bytes` at `place` into `pool` until the host destroys `object`.
fn tag(object: &ID3D12Object, pool: Pool, place: Place, bytes: u64, committed: bool) {
    let tag = Box::into_raw(Box::new(Tag {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        place,
        bytes,
        watched: 0,
        committed,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // Counted first: the host may release the tag at once on a refusal.
    add(pool, place, bytes);
    if committed && pool == Pool::RayTracing && place == Place::Card {
        COMMITTED_RT_CARD.fetch_add(bytes, Ordering::Relaxed);
    }
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own and releases it when it destroys the object.
    if let Err(e) = unsafe { object.SetPrivateDataInterface(&KEY, &unknown) } {
        // `unknown` goes here and takes the bytes out again.
        if UNTAGGED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(error = %e, pool = pool.name(), bytes, "memory account: a host object takes no private data and is not counted (said once; counted)");
        }
    }
}

/// Calls `crate::poolheap::destroyed(id)` when the host destroys `object`
/// (`03-gimzzy 70206f3`, GPL-3.0-or-later). Uses a distinct private-data GUID
/// so it never collides with `tag()`'s `KEY` on the same resource.
pub(crate) fn watch(object: &ID3D12Object, id: u64) {
    if id == 0 {
        return;
    }
    let tag = Box::into_raw(Box::new(Tag {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool: Pool::AliasPool,
        place: Place::Card,
        bytes: 0,
        watched: id,
        committed: false,
    }));
    // SAFETY: a COM object of ours; `IUnknown` owns the initial reference.
    let unknown = unsafe { IUnknown::from_raw(tag.cast()) };
    // SAFETY: plain private-data attachment on a live D3D12 object.
    let _ = unsafe { object.SetPrivateDataInterface(&WATCH_KEY, &unknown) };
}

/// A counted object's pool, place and bytes: private data of the object, a
/// minimal COM object (its first field the table of `IUnknown`'s three
/// methods) whose last release takes the bytes out.
#[repr(C)]
struct Tag {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: Pool,
    place: Place,
    bytes: u64,
    watched: u64,
    committed: bool,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Tag::query, add_ref: Tag::add_ref, release: Tag::release };

/// The key of a [`Tag`] in an object's private data.
const KEY: GUID = GUID::from_u128(0x2b7e_41c9_d305_4a86_b1f2_6c0e_93a5_d71b);
/// Separate private-data key for [`watch`] lifetime observers.
const WATCH_KEY: GUID = GUID::from_u128(0x7c19_5e42_a8b3_4f01_9d64_3a2b_8e7c_1504);

impl Tag {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Tag`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Tag::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        unsafe { &*this.cast::<Tag>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Tag`.
        let left = unsafe { &*this.cast::<Tag>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `tag`/`watch`.
            let tag = unsafe { Box::from_raw(this.cast::<Tag>()) };
            if tag.bytes != 0 {
                sub(tag.pool as usize, tag.place as usize, tag.bytes);
                if tag.committed && tag.pool == Pool::RayTracing && tag.place == Place::Card {
                    COMMITTED_RT_CARD.fetch_sub(tag.bytes, Ordering::Relaxed);
                }
            }
            if tag.watched != 0 {
                crate::poolheap::destroyed(tag.watched);
            }
        }
        left
    }
}

/// The account as it stands.
pub(crate) struct Account {
    /// Bytes by pool and place.
    pub(crate) pools: [[u64; 2]; N],
    /// The free space of the layer's heaps by place, and of it what is in
    /// the streamed textures' heaps (on the card).
    pub(crate) free: [u64; 2],
    pub(crate) streamed_free: u64,
}

impl Account {
    /// Card-side bytes accounted to `pool`.
    pub(crate) fn card_bytes(&self, pool: Pool) -> u64 {
        self.pools[pool as usize][Place::Card as usize]
    }

    /// What the layer took at `place`: its pools and its heaps' free space.
    pub(crate) fn total(&self, place: Place) -> u64 {
        self.pools.iter().map(|p| p[place as usize]).sum::<u64>() + self.free[place as usize]
    }

    /// The pools at `place` with bytes, largest first.
    pub(crate) fn largest(&self, place: Place) -> Vec<(Pool, u64)> {
        let mut pools: Vec<(Pool, u64)> =
            POOLS.iter().map(|&p| (p, self.pools[p as usize][place as usize])).filter(|&(_, b)| b > 0).collect();
        pools.sort_by_key(|&(_, b)| std::cmp::Reverse(b));
        pools
    }
}

/// Reads the account: atomics, and D3D12 Memory Allocator's own counts
/// (`crate::texheap::bytes`, under the allocator's budget lock, which it
/// writes only when it asks the system for the budget; no lock of the
/// layer's).
pub(crate) fn now() -> Account {
    let mut pools = [[0u64; 2]; N];
    for (p, bytes) in pools.iter_mut().zip(&BYTES) {
        *p = [0, 1].map(|i| bytes[i].load(Ordering::Relaxed));
    }
    let free_of = |i: usize| HEAPS[i].load(Ordering::Relaxed).saturating_sub(IN_HEAPS[i].load(Ordering::Relaxed));
    let mut free = [free_of(0), free_of(1)];
    let [heaps, taken] = crate::texheap::bytes().unwrap_or_default();
    let streamed_free = heaps.saturating_sub(taken);
    pools[Pool::Streamed as usize][Place::Card as usize] += taken;
    free[Place::Card as usize] += streamed_free;
    Account { pools, free, streamed_free }
}

/// The title's write-combined heap's allocator object, 0 until named
/// ([`title_wc_heap`]).
static TITLE_WC_HEAP: AtomicU64 = AtomicU64::new(0);

/// Names the title's write-combined heap's allocator (the object's address;
/// `larp_game::hooks::Capacities::wc_heap_allocator`), for the line's
/// reading of how full that heap is: the title stops at a break when an
/// allocation finds no room in it.
pub fn title_wc_heap(allocator: usize) {
    TITLE_WC_HEAP.store(allocator as u64, Ordering::Relaxed);
}

/// The title's write-combined heap as its allocator counts it: bytes
/// handed out, the heap's size, and the largest allocation made so far.
/// Zeros before the title made the heap.
fn title_wc_heap_use() -> Option<[u64; 3]> {
    let allocator = TITLE_WC_HEAP.load(Ordering::Relaxed) as usize;
    if allocator == 0 {
        return None;
    }
    // SAFETY: a static object of the title's image, named by the build's
    // table; three aligned u64 fields the title writes under its own lock,
    // read here as figures for a log line.
    Some([88, 48, 128].map(|at| unsafe { ((allocator + at) as *const u64).read_volatile() }))
}

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(30);

/// When the line was last written, in milliseconds from [`START`]; whether
/// the card's use was above its budget at the last look.
static START: OnceLock<Instant> = OnceLock::new();
static WRITTEN: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicBool = AtomicBool::new(false);
/// Ensures the first VRAM-over-budget crossing in a run is always logged at WARN
/// level even when neither `RUST_LOG=debug` nor `LARP_VRAM_BREAKDOWN=1` is set (`W11E++-1`).
static WARNED_OVER_ONCE: AtomicBool = AtomicBool::new(false);

/// `LARP_VRAM_BREAKDOWN=1`: log the periodic per-pool VRAM breakdown at INFO level
/// even without `RUST_LOG=debug` (`Androtim/MiniXS`, GPL-3.0-or-later).
pub(crate) fn breakdown_info() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_VRAM_BREAKDOWN")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
    })
}

/// Pure decision helper (`W11E++-1`): whether a VRAM-over-budget crossing should emit
/// a `WARN` line before the `DEBUG` early-return.
fn should_warn_first_over(over: bool, was_over: bool, already_warned: bool) -> bool {
    over && !was_over && !already_warned
}

/// Once a second (the frame line's): always logs the first VRAM-over-budget crossing
/// at `WARN` (`W11E++-1`), and writes the periodic breakdown line every [`EVERY`]
/// when `DEBUG` or `LARP_VRAM_BREAKDOWN=1` is active.
pub(crate) fn second() {
    let groups = crate::host::host().and_then(|h| h.video_memory_groups());
    let over = groups.is_some_and(|[own, _]| own[1] > own[0]);
    let was_over = OVER.swap(over, Ordering::Relaxed);
    let passed = over && !was_over;
    let already = WARNED_OVER_ONCE.load(Ordering::Relaxed);
    let first_warn = should_warn_first_over(over, was_over, already)
        && !WARNED_OVER_ONCE.swap(true, Ordering::Relaxed);
    if !first_warn && !tracing::enabled!(tracing::Level::DEBUG) && !breakdown_info() {
        return;
    }
    let start = *START.get_or_init(Instant::now);
    let now = start.elapsed().as_millis() as u64;
    if !passed && now < WRITTEN.load(Ordering::Relaxed) + EVERY.as_millis() as u64 {
        return;
    }
    WRITTEN.store(now, Ordering::Relaxed);
    line(groups, passed, first_warn);
}

/// The account's line. The kept mip textures' bytes in it are read under
/// the mip handles' lock (`crate::mips::kept_bytes`): once a line, not by
/// the panel.
fn line(groups: Option<[[u64; 4]; 2]>, passed: bool, warn_first: bool) {
    let mb = |b: u64| b >> 20;
    let a = now();
    let kept = crate::mips::kept_bytes();
    let list = |place: Place| {
        a.largest(place)
            .iter()
            .map(|&(p, b)| {
                if p == Pool::Streamed {
                    let s = crate::texheap::make::stats_detail();
                    format!(
                        "{} {} (kept mip textures {}, recycled park {} [{} hits/{} misses (empty={} fence={} cont={}) park_drop(max={} q={} st={} cont={} cap={}) def(in={} ok={} ref={} cap={} cont={}) wait(len={} ok={} drop={})])",
                        p.name(),
                        mb(b),
                        mb(kept),
                        mb(s.parked_bytes),
                        s.hits,
                        s.misses,
                        s.miss_empty,
                        s.miss_fence,
                        s.miss_contended,
                        s.park_drop_over_max,
                        s.park_drop_queued,
                        s.park_drop_state,
                        s.park_drop_contended,
                        s.evict_cap_drops,
                        s.park_deferred,
                        s.park_deferred_ok,
                        s.park_deferred_ref,
                        s.park_deferred_cap,
                        s.park_deferred_contended,
                        s.wait_len,
                        s.wait_ok,
                        s.wait_drop,
                    )
                } else if p == Pool::Copies {
                    let (slab_live, slab_res) = crate::ownedslab::stage0_bytes();
                    let cp = crate::heaps::card_pinned_breakdown();
                    let (owned_comm, uploaded_uav) = crate::host::pool_copies_committed_bytes();
                    let free_str = cp.free_bytes.map_or_else(|| "busy".to_owned(), |v| v.to_string());
                    format!(
                        "{} {} (owned_slab_live_bytes={} owned_slab_reserved_bytes={} cardpinned_all_pools_bytes={} cardpinned_copies_bytes={} cardpinned_bind_bytes={} cardpinned_rt_bytes={} cardpinned_other_bytes={} cardpinned_free_bytes={} owned_committed_cum_bytes={} uploaded_uav_cum_bytes={})",
                        p.name(),
                        mb(b),
                        slab_live,
                        slab_res,
                        cp.heap_bytes,
                        cp.copies_bytes,
                        cp.bind_bytes,
                        cp.rt_bytes,
                        cp.other_bytes,
                        free_str,
                        owned_comm,
                        uploaded_uav
                    )
                } else {
                    format!("{} {}", p.name(), mb(b))
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let card = a.total(Place::Card);
    let [up_copies, up_bytes] = crate::shadow::uploaded_copies();
    let system = groups.map_or_else(
        || "the system reports no figures".to_owned(),
        |[own, shared]| {
            format!(
                "the system's count: the card's own memory in use {} of a budget of {}, the PC's shared with the card in \
                 use {} of {}; on the card and in no pool (the runtime's and the driver's, DLSS's, the swap chain, \
                 pipelines, descriptor heaps): {}",
                mb(own[1]),
                mb(own[0]),
                mb(shared[1]),
                mb(shared[0]),
                (own[1] as i64 - card as i64) / (1 << 20)
            )
        },
    );
    let msg = format!(
        "the layer's memory on the host device, MB{}: on the card {}: {}; free in the layer's heaps there {} (of it in the \
         streamed textures' heaps {}); in the PC's memory {}: {}; free in the layer's heaps there {}; uploaded bufobj \
         copies {} ({} MB); {}{}{}{}",
        if passed { ", as the card's use passes its budget" } else { "" },
        mb(card),
        list(Place::Card),
        mb(a.free[0]),
        mb(a.streamed_free),
        mb(a.total(Place::Pc)),
        list(Place::Pc),
        mb(a.free[1]),
        up_copies,
        mb(up_bytes),
        system,
        match title_wc_heap_use() {
            Some([used, size, largest]) if size > 0 => format!(
                "; the title's write-combined heap: {} of {} handed out, its largest allocation {}{}",
                mb(used),
                mb(size),
                mb(largest),
                match crate::wcdemand::figures() {
                    Some(([now, most, outside, refused], [commits, commit_ms, decommits, decommit_ms])) => format!(
                        ", committed for it {} (at most {}), {outside} pages committed for an access outside an \
                         allocation, {refused} commits refused, {commits:.1} commits ({commit_ms:.3} ms) and \
                         {decommits:.1} decommits ({decommit_ms:.3} ms) a frame",
                        mb(now),
                        mb(most)
                    ),
                    None => ", committed whole".to_owned(),
                }
            ),
            _ => String::new(),
        },
        match UNTAGGED.load(Ordering::Relaxed) {
            0 => String::new(),
            n => format!("; {n} objects not counted (they took no private data)"),
        },
        crate::cardmem::line(&a, kept)
    );
    if warn_first {
        tracing::warn!("{msg}");
    } else if breakdown_info() {
        tracing::info!("{msg}");
        let heaps_by_kind = crate::heaps::card_free_summary();
        let top_tex = crate::resource::top_host_texture_shapes();
        tracing::info!("vram breakdown extra: heaps_free_by_kind=[{heaps_by_kind}]; top_host_textures=[{top_tex}]");
    } else {
        tracing::debug!("{msg}");
    }
}

#[cfg(test)]
mod tests {
    use super::should_warn_first_over;

    #[test]
    fn first_vram_budget_crossing_warns_once_before_debug_gate() {
        assert!(!should_warn_first_over(false, false, false));
        assert!(should_warn_first_over(true, false, false));
        assert!(!should_warn_first_over(true, true, false));
        assert!(!should_warn_first_over(true, false, true));
    }
}
