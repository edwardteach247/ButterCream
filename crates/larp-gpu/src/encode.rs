//! Phase 19B (`LARP_PARALLEL_ENCODE=1`): Adaptive Producer/Consumer Split-List
//! Parallel D3D12 Command Encoder.
//!
//! Monolithic single-threaded render phases (`phase 1: lighting`, `phase 11:
//! scene, water`, `phase 69: g-buffer`) spend ~71% of their CPU time inside
//! `larp-gpu` command translation (`State::bind`, `stand`, `ExecuteIndirect`,
//! `barriers::title_groups`) while hardware threads sit idle.
//!
//! When a `DIRECT` title command list crosses `LARP_PARALLEL_ENCODE_THRESHOLD`
//! draw/dispatch/indirect calls (default `256`, keeping small/medium lists at
//! zero overhead), the title thread closes its prefix `HostList` into
//! `List::earlier`, snapshots pure CPU [`LogicalState`], and records subsequent
//! commands into recycled L2-resident [`EncodeChunk`] command streams sealed
//! every `LARP_PARALLEL_ENCODE_CHUNK` draws (default `1024`).
//!
//! Dedicated `larp-encode-*` worker threads (default `2` on `8..23` logical
//! CPUs, `4` on `>=24` logical CPUs) pop sealed chunks, replay `initial_state`
//! onto a fresh `HostList` + pooled `State`, encode all D3D12 commands +
//! `close_title()` in parallel, and publish `EncodedChunk { hosts, state }`
//! back to `List::earlier`. All pending chunks are joined in submission order
//! on `ExecuteCommandLists` (`resolve_pending_parts`), `Reset`, or `Drop`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, LogicalState, State, VertexView};
use crate::host::HostList;
use crate::list::{Barrier, CopyLocation, DirectTableEntry};
use crate::object::This;

// Wave B.3 + Wave 3 (`V3-3.2`): weighted op-cost chunking (~250 us soft budget)
// with soft seals placed BEFORE pass/barrier/pipeline boundaries so MDEI batches
// stay unbroken while heavy barrier/dispatch runs never create 7-54 ms tail chunks.
const DEFAULT_THRESHOLD: u32 = 256;
const DEFAULT_CHUNK_DRAWS: u32 = 512;
const DEFAULT_CHUNK_WEIGHT: u32 = 1152;
const MAX_RECYCLED_CHUNKS: usize = 32;

struct Config {
    enabled: bool,
    workers: usize,
    threshold: u32,
    chunk_draws: u32,
    chunk_weight: u32,
}

fn parse_bool_default_on(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn default_workers(logical_cpus: usize) -> usize {
    if logical_cpus >= 24 {
        6
    } else if logical_cpus >= 16 {
        4
    } else if logical_cpus >= 12 {
        3
    } else if logical_cpus >= 8 {
        2
    } else {
        0
    }
}

fn config() -> &'static Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    CFG.get_or_init(|| {
        let on_flag = parse_bool_default_on("LARP_PARALLEL_ENCODE");
        let cpus = std::thread::available_parallelism().map_or(8, |n| n.get());
        let workers = std::env::var("LARP_PARALLEL_ENCODE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or_else(|| default_workers(cpus), |n| n.min(16));
        let threshold = std::env::var("LARP_PARALLEL_ENCODE_THRESHOLD")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_THRESHOLD)
            .clamp(16, 4096);
        let chunk_draws = std::env::var("LARP_PARALLEL_ENCODE_CHUNK")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_CHUNK_DRAWS)
            .clamp(32, 4096);
        let chunk_weight = std::env::var("LARP_PARALLEL_ENCODE_WEIGHT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(DEFAULT_CHUNK_WEIGHT)
            .clamp(128, 16_384);
        let enabled = on_flag && workers > 0;
        tracing::info!(
            enabled,
            workers,
            threshold,
            chunk_draws,
            chunk_weight,
            cpus,
            "parallel encode (LARP_PARALLEL_ENCODE): adaptive weighted DIRECT+COMPUTE command encoder"
        );
        Config { enabled, workers, threshold, chunk_draws, chunk_weight }
    })
}

/// Fast atomic caches so hot per-draw paths never pay `OnceLock` overhead.
static ENABLED_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static THRESHOLD_CACHE: AtomicU32 = AtomicU32::new(0);
static CHUNK_DRAWS_CACHE: AtomicU32 = AtomicU32::new(0);
static CHUNK_WEIGHT_CACHE: AtomicU32 = AtomicU32::new(0);

#[inline(always)]
pub(crate) fn enabled() -> bool {
    match ENABLED_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_caches().enabled,
    }
}

#[inline(always)]
pub(crate) fn threshold() -> u32 {
    let v = THRESHOLD_CACHE.load(Ordering::Relaxed);
    if v != 0 { v } else { init_caches().threshold }
}

#[inline(always)]
pub(crate) fn chunk_draws() -> u32 {
    let v = CHUNK_DRAWS_CACHE.load(Ordering::Relaxed);
    if v != 0 { v } else { init_caches().chunk_draws }
}

#[inline(always)]
pub(crate) fn chunk_weight() -> u32 {
    let v = CHUNK_WEIGHT_CACHE.load(Ordering::Relaxed);
    if v != 0 { v } else { init_caches().chunk_weight }
}

#[cold]
#[inline(never)]
fn init_caches() -> &'static Config {
    let cfg = config();
    THRESHOLD_CACHE.store(cfg.threshold, Ordering::Relaxed);
    CHUNK_DRAWS_CACHE.store(cfg.chunk_draws, Ordering::Relaxed);
    CHUNK_WEIGHT_CACHE.store(cfg.chunk_weight, Ordering::Relaxed);
    ENABLED_CACHE.store(if cfg.enabled { 2 } else { 1 }, Ordering::Relaxed);
    cfg
}

static CHUNKS_DISPATCHED: AtomicU64 = AtomicU64::new(0);
static CHUNKS_BLOCKED_WAIT: AtomicU64 = AtomicU64::new(0);
static CHUNKS_STOLEN: AtomicU64 = AtomicU64::new(0);
static CHUNKS_COALESCED: AtomicU64 = AtomicU64::new(0);
static LAST_REPORT_FRAME: AtomicU64 = AtomicU64::new(0);

#[cold]
#[inline(never)]
fn report_stats(f: u64, dispatched: u64) {
    let blocked = CHUNKS_BLOCKED_WAIT.load(Ordering::Relaxed);
    let stolen = CHUNKS_STOLEN.load(Ordering::Relaxed);
    let coalesced = CHUNKS_COALESCED.load(Ordering::Relaxed);
    tracing::info!(
        frame = f,
        chunks_dispatched = dispatched,
        chunks_blocked_wait = blocked,
        chunks_stolen = stolen,
        chunks_coalesced = coalesced,
        "parallel encode (LARP_PARALLEL_ENCODE=1) stats"
    );
}

/// Copy-by-value payload for `CopyTextureRegion` stored in [`EncodeChunk::copy_tex`].
#[derive(Clone, Copy)]
pub(crate) struct CopyTexArgs {
    pub(crate) dst: CopyLocation,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) z: u32,
    pub(crate) src: CopyLocation,
    pub(crate) source_box: Option<[u32; 6]>,
}

/// Compact token recorded by the title thread while `List::split_active` is true.
/// All transient title pointers, stack buffers, TLS notes (`tablefill::noted`,
/// `rootsize::bound`), and CPU-only RTV/DSV records are resolved/copied before
/// pushing an `EncodeOp`.
#[derive(Clone, Copy)]
pub(crate) enum EncodeOp {
    // State mutations
    SetPipeline(usize),
    SetQuadMask(u64),
    SetHeaps([usize; 2]),
    SetTable {
        compute: bool,
        slot: u32,
        handle: u64,
        layout: u64,
    },
    SetTablesBatch {
        compute: bool,
        off: u32,
        len: u32,
    },
    SetView {
        compute: bool,
        slot: u32,
        address: u64,
        size: u64,
    },
    SetConstants {
        compute: bool,
        slot: u32,
        offset: u32,
        off: u32,
        len: u32,
    },
    SetVertexBuffers {
        start: u32,
        off: u32,
        len: u32,
    },
    ClearVertexBuffers {
        start: u32,
        count: u32,
    },
    SetIndexBuffer(Option<IndexView>),
    SetTargets {
        handles_off: u32,
        handles_len: u32,
        views_off: u32,
        views_len: u32,
        depth: u64,
        depth_view_idx: u32,
    },
    SetTopology(u32),
    SetViewports {
        off: u32,
        len: u32,
    },
    SetScissors {
        off: u32,
        len: u32,
    },
    SetBlendFactor(Option<[f32; 4]>),
    SetStencilRef(u32),
    SetDepthBounds(f32, f32),
    SetShadingRate {
        base: u32,
        has_comb: bool,
        comb: [u32; 2],
    },
    SetShadingRateImage(usize),

    // GPU commands
    Draw {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
        threads: bool,
    },
    DispatchMesh {
        x: u32,
    },
    ExecuteIndirect {
        kind: u32,
        stride: u32,
        max: u32,
        records_idx: u32,
        counter: u64,
        has_counter: bool,
        sig_raw: usize,
    },
    BarrierGroups {
        group_off: u32,
        group_len: u32,
    },
    LegacyBarrier {
        off: u32,
        len: u32,
    },
    SyncWait {
        flags: u32,
        control: u32,
    },
    ClearRtv {
        view_idx: u32,
        color: [f32; 4],
        rects_off: u32,
        rects_len: u32,
    },
    ClearDsv {
        view_idx: u32,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects_off: u32,
        rects_len: u32,
    },
    CopyBufferRegion {
        dst: usize,
        dst_offset: u64,
        src: usize,
        src_offset: u64,
        len: u64,
    },
    CopyResource {
        dst: usize,
        src: usize,
    },
    CopyTextureRegion(u32),
    Resolve {
        dst: usize,
        dst_sub: u32,
        src: usize,
        src_sub: u32,
        format: u32,
    },
    DeferWrite {
        address: u64,
        what: crate::queue::Written,
        bytes: u8,
    },
}

/// Self-contained command chunk with reusable flat arenas (zero per-chunk heap
/// allocations in steady state via [`CHUNK_RECYCLE`]).
#[derive(Default)]
pub(crate) struct EncodeChunk {
    pub(crate) title_list: usize,
    pub(crate) alloc_kind: usize,
    /// Monotonic per-`ListEncoder` seal sequence number; consecutive chunks
    /// with `prev.seq + 1 == next.seq`, identical `title_list`/`alloc_kind`,
    /// `prev.end_at_write.is_none()`, and identical `own_rt_launches` can be
    /// coalesced into a single `HostList` without re-replaying `initial_state`.
    pub(crate) seq: u32,
    pub(crate) own_rt_launches: Vec<Arc<crate::rt::buildq::Pending>>,
    pub(crate) initial_state: LogicalState,
    pub(crate) ops: Vec<EncodeOp>,
    pub(crate) end_at_write: Option<(u64, crate::queue::Written, u8)>,
    pub(crate) table_entries: Vec<DirectTableEntry>,
    pub(crate) u32s: Vec<u32>,
    pub(crate) vertex_views: Vec<VertexView>,
    pub(crate) u64s: Vec<u64>,
    pub(crate) rtv_records: Vec<RtvRecord>,
    pub(crate) viewports: Vec<D3D12_VIEWPORT>,
    pub(crate) rects: Vec<RECT>,
    pub(crate) barrier_groups: Vec<(u32, u32, u32)>,
    pub(crate) barrier_words: Vec<u64>,
    pub(crate) legacy_barriers: Vec<Barrier>,
    pub(crate) copy_tex: Vec<CopyTexArgs>,
    pub(crate) indirect_records: Vec<crate::indirect::Records>,
}

impl EncodeChunk {
    fn clear_for_reuse(&mut self) {
        self.title_list = 0;
        self.alloc_kind = crate::allocators::DIRECT;
        self.seq = 0;
        self.own_rt_launches.clear();
        self.initial_state.clear();
        self.ops.clear();
        self.end_at_write = None;
        self.table_entries.clear();
        self.u32s.clear();
        self.vertex_views.clear();
        self.u64s.clear();
        self.rtv_records.clear();
        self.viewports.clear();
        self.rects.clear();
        self.barrier_groups.clear();
        self.barrier_words.clear();
        self.legacy_barriers.clear();
        self.copy_tex.clear();
        self.indirect_records.clear();
        // Clamp extreme outlier capacities so idle chunks never pin large buffers.
        if self.ops.capacity() > 16_384 {
            self.ops.shrink_to(4096);
        }
        if self.u32s.capacity() > 65_536 {
            self.u32s.shrink_to(4096);
        }
        if self.barrier_words.capacity() > 32_768 {
            self.barrier_words.shrink_to(2048);
        }
    }
}

static CHUNK_RECYCLE: Mutex<Vec<Box<EncodeChunk>>> = Mutex::new(Vec::new());

fn take_recycled_chunk() -> Box<EncodeChunk> {
    let mut pool = CHUNK_RECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    pool.pop().unwrap_or_else(|| Box::new(EncodeChunk::default()))
}

fn return_recycled_chunk(mut chunk: Box<EncodeChunk>) {
    chunk.clear_for_reuse();
    let mut pool = CHUNK_RECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < MAX_RECYCLED_CHUNKS {
        pool.push(chunk);
    }
}

/// Output of one encoded chunk: one closed `HostList` (or two if an RT trace
/// cut split mid-chunk) plus the worker's `State` holding its dynamic slots.
pub(crate) struct EncodedChunk {
    pub(crate) hosts: Vec<Box<HostList>>,
    pub(crate) state: Box<State>,
}

// SAFETY: `HostList` and `State` are `Send` (D3D12 objects are free-threaded).
unsafe impl Send for EncodedChunk {}

const MAX_RECYCLED_SLOTS: usize = 64;

static SLOT_RECYCLE: Mutex<Vec<Arc<ChunkSlot>>> = Mutex::new(Vec::new());

enum SlotOut {
    Pending,
    Ready(EncodedChunk),
    /// Absorbed into an immediately preceding coalesced chunk (`try_steal_run`),
    /// avoiding allocating a redundant `HostList` + `State` replay.
    Merged,
}

struct ChunkSlot {
    ready: AtomicBool,
    result: Mutex<SlotOut>,
    cv: Condvar,
}

impl ChunkSlot {
    fn take_or_new() -> Arc<Self> {
        if let Some(slot) = SLOT_RECYCLE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            slot.ready.store(false, Ordering::Relaxed);
            *slot.result.lock().unwrap_or_else(|e| e.into_inner()) = SlotOut::Pending;
            return slot;
        }
        Arc::new(Self {
            ready: AtomicBool::new(false),
            result: Mutex::new(SlotOut::Pending),
            cv: Condvar::new(),
        })
    }

    fn publish(&self, encoded: EncodedChunk) {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        *guard = SlotOut::Ready(encoded);
        self.ready.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    fn publish_merged(&self) {
        let mut guard = self.result.lock().unwrap_or_else(|e| e.into_inner());
        *guard = SlotOut::Merged;
        self.ready.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

fn return_recycled_slot(slot: Arc<ChunkSlot>) {
    if Arc::strong_count(&slot) != 1 {
        return;
    }
    let mut pool = SLOT_RECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < MAX_RECYCLED_SLOTS {
        pool.push(slot);
    }
}

/// Join handle for a chunk dispatched asynchronously to [`EncodePool`].
pub(crate) struct ChunkHandle {
    slot: Arc<ChunkSlot>,
}

impl ChunkHandle {
    /// Lock-free check for whether the worker has already published this chunk.
    #[inline]
    pub(crate) fn is_ready(&self) -> bool {
        self.slot.ready.load(Ordering::Acquire)
    }

    /// Non-blocking take: returns `Ok(Some(encoded))` if the worker finished,
    /// `Ok(None)` if this chunk was coalesced into a predecessor, or `Err(self)`
    /// if encoding is still in flight.
    #[inline]
    pub(crate) fn try_take(self) -> Result<Option<EncodedChunk>, Self> {
        if self.slot.ready.load(Ordering::Acquire) {
            let out = match std::mem::replace(
                &mut *self.slot.result.lock().unwrap_or_else(|e| e.into_inner()),
                SlotOut::Pending,
            ) {
                SlotOut::Ready(enc) => Some(enc),
                SlotOut::Merged | SlotOut::Pending => None,
            };
            return_recycled_slot(self.slot);
            Ok(out)
        } else {
            Err(self)
        }
    }

    /// If this chunk is still queued in [`POOL`] (no background worker has
    /// claimed it yet), removes it from the queue, encodes it inline on the
    /// caller thread, and publishes the result to `self.slot` so a subsequent
    /// [`Self::wait`] returns immediately without blocking.
    pub(crate) fn try_steal_self(&self) -> bool {
        Self::try_steal_run(&[self]) > 0
    }

    /// Coalesced steal (`V3-3.3`): pops `handles[0]` plus any immediately
    /// following consecutive queued chunks in `handles[1..]` that share the
    /// same `title_list`, `alloc_kind`, contiguous `seq`, `end_at_write == None`,
    /// and matching RT launch context, encoding the entire run into ONE single
    /// `HostList` + `State` (zero redundant `State::replay`, `Close`, or extra
    /// `ExecuteCommandLists` list entry). Returns the number of chunks stolen.
    pub(crate) fn try_steal_run(handles: &[&ChunkHandle]) -> usize {
        let Some(first) = handles.first() else {
            return 0;
        };
        if first.slot.ready.load(Ordering::Acquire) {
            return 0;
        }
        let Some(p) = POOL.get() else {
            return 0;
        };
        Self::try_steal_run_from(handles, p, run_chunks_coalesced)
    }

    #[cfg(test)]
    fn try_steal_from(
        &self,
        p: &EncodePool,
        runner: fn(&EncodeChunk) -> EncodedChunk,
    ) -> bool {
        if self.slot.ready.load(Ordering::Acquire) || p.queued.load(Ordering::Acquire) == 0 {
            return false;
        }
        let job = {
            let mut q = larp_tracy::lock_mutex(&p.queue, larp_tracy::location!("lock wait: encode::queue"));
            let found = q
                .iter()
                .position(|j| Arc::ptr_eq(&j.slot, &self.slot))
                .and_then(|pos| q.remove(pos));
            if found.is_some() {
                p.queued.store(q.len(), Ordering::Release);
            }
            found
        };
        let Some(job) = job else {
            return false;
        };
        let _zone = larp_tracy::zone_fine!("encode: steal self");
        CHUNKS_STOLEN.fetch_add(1, Ordering::Relaxed);
        let encoded = runner(&job.chunk);
        job.slot.publish(encoded);
        return_recycled_chunk(job.chunk);
        true
    }

    fn try_steal_run_from(
        handles: &[&ChunkHandle],
        p: &EncodePool,
        runner: fn(&[&EncodeChunk]) -> EncodedChunk,
    ) -> usize {
        let Some(first) = handles.first() else {
            return 0;
        };
        if first.slot.ready.load(Ordering::Acquire) || p.queued.load(Ordering::Acquire) == 0 {
            return 0;
        }
        let mut stolen: Vec<Job> = Vec::with_capacity(handles.len().min(4));
        {
            let mut q = larp_tracy::lock_mutex(&p.queue, larp_tracy::location!("lock wait: encode::queue"));
            let Some(pos) = q.iter().position(|j| Arc::ptr_eq(&j.slot, &first.slot)) else {
                return 0;
            };
            stolen.push(q.remove(pos).unwrap());
            for h in &handles[1..] {
                if h.slot.ready.load(Ordering::Acquire) {
                    break;
                }
                let prev = &stolen.last().unwrap().chunk;
                if prev.end_at_write.is_some() {
                    break;
                }
                let Some(next_pos) = q.iter().position(|j| Arc::ptr_eq(&j.slot, &h.slot)) else {
                    break;
                };
                let can_merge = {
                    let next = &q[next_pos].chunk;
                    next.title_list == prev.title_list
                        && next.alloc_kind == prev.alloc_kind
                        && prev.seq.wrapping_add(1) == next.seq
                        && next.own_rt_launches.len() == prev.own_rt_launches.len()
                        && next
                            .own_rt_launches
                            .iter()
                            .zip(prev.own_rt_launches.iter())
                            .all(|(a, b)| Arc::ptr_eq(a, b))
                };
                if !can_merge {
                    break;
                }
                stolen.push(q.remove(next_pos).unwrap());
            }
            p.queued.store(q.len(), Ordering::Release);
        }
        let n = stolen.len();
        let _zone = larp_tracy::zone_fine!("encode: steal self");
        CHUNKS_STOLEN.fetch_add(n as u64, Ordering::Relaxed);
        if n > 1 {
            CHUNKS_COALESCED.fetch_add((n - 1) as u64, Ordering::Relaxed);
        }
        let refs: Vec<&EncodeChunk> = stolen.iter().map(|j| j.chunk.as_ref()).collect();
        let encoded = runner(&refs);
        let mut iter = stolen.into_iter();
        if let Some(first_job) = iter.next() {
            first_job.slot.publish(encoded);
            return_recycled_chunk(first_job.chunk);
        }
        for merged_job in iter {
            merged_job.slot.publish_merged();
            return_recycled_chunk(merged_job.chunk);
        }
        n
    }

    /// Waits for the worker to finish encoding this chunk and returns its
    /// closed `HostList`(s) and `State`, recycling the `ChunkSlot` when unshared.
    /// Returns `None` if this chunk was absorbed into a preceding coalesced chunk.
    pub(crate) fn wait(self) -> Option<EncodedChunk> {
        let out = if self.slot.ready.load(Ordering::Acquire) || self.try_steal_self() {
            match std::mem::replace(
                &mut *self.slot.result.lock().unwrap_or_else(|e| e.into_inner()),
                SlotOut::Pending,
            ) {
                SlotOut::Ready(enc) => Some(enc),
                SlotOut::Merged | SlotOut::Pending => None,
            }
        } else {
            let _zone = larp_tracy::zone_fine!("encode: wait chunk");
            CHUNKS_BLOCKED_WAIT.fetch_add(1, Ordering::Relaxed);
            let mut guard = self.slot.result.lock().unwrap_or_else(|e| e.into_inner());
            while matches!(*guard, SlotOut::Pending) {
                guard = self.slot.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            match std::mem::replace(&mut *guard, SlotOut::Pending) {
                SlotOut::Ready(enc) => Some(enc),
                SlotOut::Merged | SlotOut::Pending => None,
            }
        };
        return_recycled_slot(self.slot);
        out
    }
}

struct Job {
    chunk: Box<EncodeChunk>,
    slot: Arc<ChunkSlot>,
}

struct EncodePool {
    queue: Mutex<VecDeque<Job>>,
    queued: std::sync::atomic::AtomicUsize,
    cv: Condvar,
}

static POOL: OnceLock<Arc<EncodePool>> = OnceLock::new();

fn pool() -> &'static Arc<EncodePool> {
    POOL.get_or_init(|| {
        let workers = config().workers.max(1);
        let shared = Arc::new(EncodePool {
            queue: Mutex::new(VecDeque::with_capacity(32)),
            queued: std::sync::atomic::AtomicUsize::new(0),
            cv: Condvar::new(),
        });
        for i in 0..workers {
            let p = Arc::clone(&shared);
            let name = format!("larp-encode-{i}");
            let _ = std::thread::Builder::new().name(name).spawn(move || {
                crate::profile::role(crate::profile::RECORDS);
                #[cfg(windows)]
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
                }
                worker_loop(&p);
            });
        }
        shared
    })
}

fn worker_loop(pool: &EncodePool) {
    loop {
        let job = {
            let mut q = larp_tracy::lock_mutex(&pool.queue, larp_tracy::location!("lock wait: encode::queue"));
            loop {
                if let Some(job) = q.pop_front() {
                    pool.queued.store(q.len(), Ordering::Release);
                    break job;
                }
                q = pool.cv.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        let encoded = run_chunk(&job.chunk);
        job.slot.publish(encoded);
        return_recycled_chunk(job.chunk);
    }
}

fn dispatch_chunk(chunk: Box<EncodeChunk>) -> ChunkHandle {
    let slot = ChunkSlot::take_or_new();
    let handle = ChunkHandle { slot: Arc::clone(&slot) };
    let p = pool();
    {
        let mut q = larp_tracy::lock_mutex(&p.queue, larp_tracy::location!("lock wait: encode::queue"));
        q.push_back(Job { chunk, slot });
        p.queued.store(q.len(), Ordering::Release);
    }
    p.cv.notify_one();
    let n = CHUNKS_DISPATCHED.fetch_add(1, Ordering::Relaxed) + 1;
    let f = crate::frame::current();
    let prev = LAST_REPORT_FRAME.load(Ordering::Relaxed);
    if n == 1 || (f >= prev.saturating_add(250)
        && LAST_REPORT_FRAME.compare_exchange(prev, f, Ordering::Relaxed, Ordering::Relaxed).is_ok())
    {
        report_stats(f, n);
    }
    handle
}

/// Ensures RT async compute build waits are attached cleanly before a tracing
/// draw/dispatch inside a worker chunk, splitting `host` mid-chunk if needed.
#[inline(always)]
fn check_rt_trace_cut(
    host: &mut Box<HostList>,
    done_hosts: &mut Vec<Box<HostList>>,
    state: &mut State,
    alloc_kind: usize,
    own_rt_launches: &[Arc<crate::rt::buildq::Pending>],
) {
    if !host.rt_waits_before()
        && state.traces_structures()
        && crate::rt::buildq::mode() == crate::rt::buildq::COMPUTE
    {
        check_rt_trace_cut_slow(host, done_hosts, state, alloc_kind, own_rt_launches);
    }
}

#[cold]
#[inline(never)]
fn check_rt_trace_cut_slow(
    host: &mut Box<HostList>,
    done_hosts: &mut Vec<Box<HostList>>,
    state: &mut State,
    alloc_kind: usize,
    own_rt_launches: &[Arc<crate::rt::buildq::Pending>],
) {
    if !host.untouched() && (crate::rt::buildq::has_any_work() || !own_rt_launches.is_empty()) {
        if let Some(fresh) = crate::list::fresh_list(alloc_kind) {
            if state.has_pending_mdei() {
                state.flush_mdei(host);
            }
            host.close();
            let done = std::mem::replace(host, fresh);
            done_hosts.push(done);
            state.replay(host);
        } else {
            crate::rt::buildq::guard(crate::rt::buildq::TRACE_UNCUT);
        }
    }
    host.rt_wait_before(own_rt_launches.to_vec());
}

fn run_chunk(chunk: &EncodeChunk) -> EncodedChunk {
    run_chunks_coalesced(&[chunk])
}

/// Encodes 1 or more contiguous same-list `EncodeChunk`s onto a SINGLE open
/// `HostList` + `State` (`V3-3.3` coalesced encoding), applying `initial_state`
/// and `state.replay(&host)` strictly ONCE at chunk 0.
fn run_chunks_coalesced(chunks: &[&EncodeChunk]) -> EncodedChunk {
    let _zone = larp_tracy::zone!("encode: chunk");
    // `V3-4.5`: Hold one re-entrant `ShadowDir` EBR pin across the entire non-blocking
    // chunk replay, eliminating ~95% of per-draw `XCHG` instructions on encode workers!
    let _dir_pin = crate::shadow::dir_pin();
    let mut state = crate::list::spare_state();
    let Some(&first) = chunks.first() else {
        return EncodedChunk { hosts: Vec::new(), state };
    };
    let alloc_kind = first.alloc_kind;
    let is_compute = alloc_kind == crate::allocators::COMPUTE;
    let Some(mut host) = crate::list::fresh_list(alloc_kind) else {
        return EncodedChunk { hosts: Vec::new(), state };
    };
    let mut done_hosts: Vec<Box<HostList>> = Vec::new();
    crate::cardzones::own(&host, crate::cardzones::START);
    first.initial_state.apply_to(&mut state);
    state.replay(&host);

    for &chunk in chunks {
        for &op in &chunk.ops {
        match op {
            EncodeOp::SetPipeline(p) => {
                let _ = state.set_pipeline(p as This);
            }
            EncodeOp::SetQuadMask(mask) => {
                state.set_quad_mask(mask);
            }
            EncodeOp::SetHeaps(heaps) => {
                let mut arr = [std::ptr::null(); 2];
                let mut n = 0usize;
                for h in heaps {
                    if h != 0 {
                        arr[n] = h as This;
                        n += 1;
                    }
                }
                state.set_heaps(&arr[..n]);
            }
            EncodeOp::SetTable { compute, slot, handle, layout } => {
                state.set_table_with_layout(compute, slot, handle, (layout != 0).then_some(layout));
            }
            EncodeOp::SetTablesBatch { compute, off, len } => {
                let slice = &chunk.table_entries[off as usize..(off + len) as usize];
                state.set_tables_batch(compute, slice);
            }
            EncodeOp::SetView { compute, slot, address, size } => {
                state.set_view(compute, slot, address, size);
            }
            EncodeOp::SetConstants { compute, slot, offset, off, len } => {
                let slice = &chunk.u32s[off as usize..(off + len) as usize];
                state.set_constants(compute, slot, slice, offset);
            }
            EncodeOp::SetVertexBuffers { start, off, len } => {
                let slice = &chunk.vertex_views[off as usize..(off + len) as usize];
                state.set_vertex_buffers(start, slice);
            }
            EncodeOp::ClearVertexBuffers { start, count } => {
                state.clear_vertex_buffers(start, count);
            }
            EncodeOp::SetIndexBuffer(view) => {
                state.set_index_buffer(view.as_ref());
            }
            EncodeOp::SetTargets {
                handles_off,
                handles_len,
                views_off,
                views_len,
                depth,
                depth_view_idx,
            } => {
                let handles = &chunk.u64s[handles_off as usize..(handles_off + handles_len) as usize];
                let views = &chunk.rtv_records[views_off as usize..(views_off + views_len) as usize];
                let depth_view = (depth_view_idx != u32::MAX)
                    .then(|| chunk.rtv_records[depth_view_idx as usize]);
                state.set_targets_resolved(handles, depth, views, depth_view);
            }
            EncodeOp::SetTopology(t) => {
                state.set_topology(t);
            }
            EncodeOp::SetViewports { off, len } => {
                let slice = &chunk.viewports[off as usize..(off + len) as usize];
                state.set_viewports(slice);
            }
            EncodeOp::SetScissors { off, len } => {
                let slice = &chunk.rects[off as usize..(off + len) as usize];
                state.set_scissors(slice);
            }
            EncodeOp::SetBlendFactor(factor) => {
                state.set_blend_factor(factor.as_ref());
            }
            EncodeOp::SetStencilRef(r) => {
                state.set_stencil_ref(r);
            }
            EncodeOp::SetDepthBounds(min, max) => {
                state.set_depth_bounds(min, max);
            }
            EncodeOp::SetShadingRate { base, has_comb, comb } => {
                state.set_shading_rate(base, has_comb.then_some(comb));
            }
            EncodeOp::SetShadingRateImage(img) => {
                state.set_shading_rate_image(img as This);
            }
            EncodeOp::Draw { vertices, instances, first, first_instance } => {
                if is_compute {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                check_rt_trace_cut(&mut host, &mut done_hosts, &mut state, alloc_kind, &chunk.own_rt_launches);
                state.draw(&host, vertices, instances, first, first_instance);
            }
            EncodeOp::DrawIndexed { indices, instances, first, base, first_instance } => {
                if is_compute {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                check_rt_trace_cut(&mut host, &mut done_hosts, &mut state, alloc_kind, &chunk.own_rt_launches);
                state.draw_indexed(&host, indices, instances, first, base, first_instance);
            }
            EncodeOp::Dispatch { x, y, z, threads } => {
                if crate::gametaa::wanted() {
                    crate::gametaa::dispatching(chunk.title_list as This);
                }
                check_rt_trace_cut(&mut host, &mut done_hosts, &mut state, alloc_kind, &chunk.own_rt_launches);
                state.dispatch(&host, x, y, z, threads);
            }
            EncodeOp::DispatchMesh { x } => {
                if is_compute {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                check_rt_trace_cut(&mut host, &mut done_hosts, &mut state, alloc_kind, &chunk.own_rt_launches);
                state.dispatch_mesh(&host, x);
            }
            EncodeOp::ExecuteIndirect { kind, stride, max, records_idx, counter, has_counter, sig_raw } => {
                const DISPATCH: u32 = 2;
                if is_compute && kind != DISPATCH {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                check_rt_trace_cut(&mut host, &mut done_hosts, &mut state, alloc_kind, &chunk.own_rt_launches);
                let records = chunk.indirect_records[records_idx as usize];
                let outcome = state.execute_indirect(
                    &host,
                    (kind, stride, max),
                    records,
                    has_counter.then_some(counter),
                );
                if kind != DISPATCH && outcome != crate::draw::IndirectOutcome::MaskedOut {
                    state.queried(&host, outcome == crate::draw::IndirectOutcome::Ran);
                }
                if outcome == crate::draw::IndirectOutcome::Dropped {
                    crate::list::note_indirect_dropped(
                        sig_raw as This,
                        stride,
                        kind,
                        max,
                        records.address(0, 0).unwrap_or(0),
                        has_counter,
                    );
                }
            }
            EncodeOp::BarrierGroups { group_off, group_len } => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                host.note_barrier_after_write();
                let groups = &chunk.barrier_groups[group_off as usize..(group_off + group_len) as usize];
                let _orders = crate::barriers::title_groups_from_snapshot(&host, groups, &chunk.barrier_words);
                #[cfg(feature = "diagnostics")]
                if _orders {
                    crate::barriers::title_ordered_indirect(&host);
                }
            }
            EncodeOp::LegacyBarrier { off, len } => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                let slice = &chunk.legacy_barriers[off as usize..(off + len) as usize];
                crate::list::barrier_on(&host, slice);
            }
            EncodeOp::SyncWait { flags, control } => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                crate::list::sync_wait_on(&host, flags, control);
            }
            EncodeOp::ClearRtv { view_idx, color, rects_off, rects_len } => {
                if is_compute {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                let record = chunk.rtv_records[view_idx as usize];
                let rects = (rects_len > 0)
                    .then(|| &chunk.rects[rects_off as usize..(rects_off + rects_len) as usize]);
                crate::list::clear_rtv_on(&host, record, &color, rects);
            }
            EncodeOp::ClearDsv { view_idx, flags, depth, stencil, rects_off, rects_len } => {
                if is_compute {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                let record = chunk.rtv_records[view_idx as usize];
                let rects = (rects_len > 0)
                    .then(|| &chunk.rects[rects_off as usize..(rects_off + rects_len) as usize]);
                crate::list::clear_dsv_on(&host, record, flags, depth, stencil, rects);
            }
            EncodeOp::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                crate::list::copy_buffer_region_on(&host, dst as This, dst_offset, src as This, src_offset, len);
            }
            EncodeOp::CopyResource { dst, src } => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                crate::list::copy_resource_on(&host, dst as This, src as This);
            }
            EncodeOp::CopyTextureRegion(idx) => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                let args = chunk.copy_tex[idx as usize];
                crate::list::copy_texture_region_on(
                    &host,
                    args.dst,
                    args.x,
                    args.y,
                    args.z,
                    args.src,
                    args.source_box,
                );
            }
            EncodeOp::Resolve { dst, dst_sub, src, src_sub, format } => {
                if is_compute {
                    crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                    continue;
                }
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                crate::list::resolve_on(&host, dst as This, dst_sub, src as This, src_sub, format);
            }
            EncodeOp::DeferWrite { address, what, bytes } => {
                if state.has_pending_mdei() {
                    state.flush_mdei(&host);
                }
                crate::list::defer_write_on(&host, address, what, usize::from(bytes));
            }
        }
        }
    }

    if state.has_pending_mdei() {
        state.flush_mdei(&host);
    }
    if let Some((address, what, bytes)) = chunks.last().and_then(|c| c.end_at_write) {
        crate::list::defer_write_on(&host, address, what, usize::from(bytes));
        host.end_at_write();
    }
    host.close_title();
    done_hosts.push(host);
    EncodedChunk { hosts: done_hosts, state }
}

/// Per-`List` producer state held inside `Option<Box<ListEncoder>>` and retained
/// across `Reset()` so heavy phases allocate zero chunks in steady state.
pub(crate) struct ListEncoder {
    pub(crate) logical: LogicalState,
    pub(crate) cur: Box<EncodeChunk>,
    pub(crate) draws_in_chunk: u32,
    pub(crate) weight_in_chunk: u32,
    next_seq: u32,
    own_rt_launches: Vec<Arc<crate::rt::buildq::Pending>>,
    title_list: usize,
    alloc_kind: usize,
}

#[inline(always)]
fn encode_op_weight(op: &EncodeOp) -> u32 {
    match *op {
        EncodeOp::Draw { instances, .. } | EncodeOp::DrawIndexed { instances, .. } => {
            if instances > 1 { 2 } else { 1 }
        }
        EncodeOp::ExecuteIndirect { has_counter, max, .. } => {
            if has_counter || max > 1 { 3 } else { 2 }
        }
        EncodeOp::Dispatch { .. } | EncodeOp::DispatchMesh { .. } => 4,
        EncodeOp::SetPipeline(_) => 1,
        EncodeOp::SetTargets { .. }
        | EncodeOp::ClearRtv { .. }
        | EncodeOp::ClearDsv { .. }
        | EncodeOp::CopyBufferRegion { .. }
        | EncodeOp::CopyResource { .. }
        | EncodeOp::CopyTextureRegion(_)
        | EncodeOp::Resolve { .. } => 2,
        EncodeOp::BarrierGroups { group_len, .. } => 3 + group_len,
        EncodeOp::LegacyBarrier { len, .. } => 3 + len,
        EncodeOp::SyncWait { .. } | EncodeOp::DeferWrite { .. } => 2,
        _ => 0,
    }
}

impl ListEncoder {
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self {
            logical: LogicalState::default(),
            cur: take_recycled_chunk(),
            draws_in_chunk: 0,
            weight_in_chunk: 0,
            next_seq: 1,
            own_rt_launches: Vec::new(),
            title_list: 0,
            alloc_kind: crate::allocators::DIRECT,
        })
    }

    /// Initializes the encoder from `state` at the moment `List` promotes to split mode.
    pub(crate) fn start(
        &mut self,
        title_list: usize,
        alloc_kind: usize,
        state: &State,
        own_rt_launches: Vec<Arc<crate::rt::buildq::Pending>>,
    ) {
        self.title_list = title_list;
        self.alloc_kind = alloc_kind;
        self.own_rt_launches = own_rt_launches;
        self.logical.capture_from_in_place(state);
        self.cur.clear_for_reuse();
        self.cur.title_list = title_list;
        self.cur.alloc_kind = alloc_kind;
        self.cur.seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.cur.own_rt_launches.clone_from(&self.own_rt_launches);
        self.logical.clone_into(&mut self.cur.initial_state);
        self.draws_in_chunk = 0;
        self.weight_in_chunk = 0;
    }

    pub(crate) fn reset(&mut self) {
        self.logical.clear();
        self.cur.clear_for_reuse();
        self.own_rt_launches.clear();
        self.draws_in_chunk = 0;
        self.weight_in_chunk = 0;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.title_list = 0;
        self.alloc_kind = crate::allocators::DIRECT;
    }

    /// Accounts for the weight of the most recently appended op.
    #[inline(always)]
    pub(crate) fn account_pushed_ops(&mut self, prev_len: usize) {
        for op in &self.cur.ops[prev_len..] {
            self.weight_in_chunk = self.weight_in_chunk.saturating_add(encode_op_weight(op));
        }
    }

    /// Soft boundary seal: when the current chunk has reached `chunk_weight()`
    /// (~250 us of work) and already contains at least one draw/dispatch, seal
    /// RIGHT BEFORE a `SetPipeline`/`SetTargets`/barrier boundary so consecutive
    /// MDEI batches stay unbroken inside one chunk.
    #[inline]
    pub(crate) fn maybe_seal_before_boundary(&mut self) -> Option<ChunkHandle> {
        if self.draws_in_chunk >= 32 && self.weight_in_chunk >= chunk_weight() {
            return self.seal_now();
        }
        None
    }

    /// Hard seal after a draw/dispatch: caps runaway same-PSO draw runs at
    /// `1.5 * chunk_weight()` or `chunk_draws()` so no single chunk builds a
    /// long unstealable tail.
    #[inline]
    pub(crate) fn maybe_seal(&mut self) -> Option<ChunkHandle> {
        let hard_weight = chunk_weight().saturating_mul(3) / 2;
        if self.draws_in_chunk < chunk_draws() && self.weight_in_chunk < hard_weight {
            return None;
        }
        self.seal_now()
    }

    /// Seals and dispatches any non-empty pending ops into the worker pool without
    /// blocking. Returns `None` if `cur.ops` is empty.
    pub(crate) fn seal_remaining(&mut self) -> Option<ChunkHandle> {
        if self.cur.ops.is_empty() {
            return None;
        }
        self.seal_now()
    }

    /// Seals and dispatches the current chunk ending at a cross-queue waited
    /// bottom-of-pipe write (`end_at_write`), staying in split mode cleanly.
    pub(crate) fn seal_end_at_write(
        &mut self,
        address: u64,
        what: crate::queue::Written,
        bytes: usize,
    ) -> Option<ChunkHandle> {
        self.cur.end_at_write = Some((address, what, bytes as u8));
        self.seal_now()
    }

    #[cold]
    #[inline(never)]
    fn seal_now(&mut self) -> Option<ChunkHandle> {
        let mut next = take_recycled_chunk();
        next.title_list = self.title_list;
        next.alloc_kind = self.alloc_kind;
        next.seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        next.own_rt_launches.clone_from(&self.own_rt_launches);
        self.logical.clone_into(&mut next.initial_state);
        let ready = std::mem::replace(&mut self.cur, next);
        self.draws_in_chunk = 0;
        self.weight_in_chunk = 0;
        Some(dispatch_chunk(ready))
    }

    #[inline]
    pub(crate) fn push_pipeline(&mut self, pipeline: This) {
        self.logical.set_pipeline(pipeline);
        self.cur.ops.push(EncodeOp::SetPipeline(pipeline as usize));
    }

    #[inline]
    pub(crate) fn push_quad_mask(&mut self, mask: u64) {
        self.logical.set_quad_mask(mask);
        self.cur.ops.push(EncodeOp::SetQuadMask(mask));
    }

    #[inline]
    pub(crate) fn push_heaps(&mut self, heaps: &[This]) {
        let mut resolved = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                resolved[usize::from(samplers)] = h as usize;
            }
        }
        self.logical.set_heaps(heaps);
        self.cur.ops.push(EncodeOp::SetHeaps(resolved));
    }

    #[inline]
    pub(crate) fn push_table(&mut self, compute: bool, slot: u32, handle: u64, layout: Option<u64>) {
        self.logical.set_table_with_layout(compute, slot, handle, layout);
        self.cur.ops.push(EncodeOp::SetTable {
            compute,
            slot,
            handle,
            layout: layout.unwrap_or(0),
        });
    }

    #[inline]
    pub(crate) fn push_tables_batch(&mut self, compute: bool, entries: &[DirectTableEntry]) {
        self.logical.set_tables_batch(compute, entries);
        let off = self.cur.table_entries.len() as u32;
        self.cur.table_entries.extend_from_slice(entries);
        self.cur.ops.push(EncodeOp::SetTablesBatch {
            compute,
            off,
            len: entries.len() as u32,
        });
    }

    #[inline]
    pub(crate) fn push_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        self.logical.set_view(compute, slot, address, size);
        self.cur.ops.push(EncodeOp::SetView { compute, slot, address, size });
    }

    #[inline]
    pub(crate) fn push_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        self.logical.set_constants(compute, slot, values, offset);
        let off = self.cur.u32s.len() as u32;
        self.cur.u32s.extend_from_slice(values);
        self.cur.ops.push(EncodeOp::SetConstants {
            compute,
            slot,
            offset,
            off,
            len: values.len() as u32,
        });
    }

    #[inline]
    pub(crate) fn push_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        self.logical.set_vertex_buffers(start, views);
        let off = self.cur.vertex_views.len() as u32;
        self.cur.vertex_views.extend_from_slice(views);
        self.cur.ops.push(EncodeOp::SetVertexBuffers {
            start,
            off,
            len: views.len() as u32,
        });
    }

    #[inline]
    pub(crate) fn push_clear_vertex_buffers(&mut self, start: u32, count: u32) {
        self.logical.clear_vertex_buffers(start, count);
        self.cur.ops.push(EncodeOp::ClearVertexBuffers { start, count });
    }

    #[inline]
    pub(crate) fn push_index_buffer(&mut self, view: Option<&IndexView>) {
        self.logical.set_index_buffer(view);
        self.cur.ops.push(EncodeOp::SetIndexBuffer(view.copied()));
    }

    #[inline]
    pub(crate) fn push_targets(
        &mut self,
        handles: &[u64],
        depth: u64,
        views: &[RtvRecord],
        depth_view: Option<RtvRecord>,
    ) {
        self.logical.set_targets_resolved(handles, depth, views, depth_view);
        let handles_off = self.cur.u64s.len() as u32;
        self.cur.u64s.extend_from_slice(handles);
        let views_off = self.cur.rtv_records.len() as u32;
        self.cur.rtv_records.extend_from_slice(views);
        let depth_view_idx = match depth_view {
            Some(dv) => {
                let idx = self.cur.rtv_records.len() as u32;
                self.cur.rtv_records.push(dv);
                idx
            }
            None => u32::MAX,
        };
        self.cur.ops.push(EncodeOp::SetTargets {
            handles_off,
            handles_len: handles.len() as u32,
            views_off,
            views_len: views.len() as u32,
            depth,
            depth_view_idx,
        });
    }

    #[inline]
    pub(crate) fn push_topology(&mut self, topology: u32) {
        self.logical.set_topology(topology);
        self.cur.ops.push(EncodeOp::SetTopology(topology));
    }

    #[inline]
    pub(crate) fn push_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        self.logical.set_viewports(viewports);
        let off = self.cur.viewports.len() as u32;
        self.cur.viewports.extend_from_slice(viewports);
        self.cur.ops.push(EncodeOp::SetViewports { off, len: viewports.len() as u32 });
    }

    #[inline]
    pub(crate) fn push_scissors(&mut self, rects: &[RECT]) {
        self.logical.set_scissors(rects);
        let off = self.cur.rects.len() as u32;
        self.cur.rects.extend_from_slice(rects);
        self.cur.ops.push(EncodeOp::SetScissors { off, len: rects.len() as u32 });
    }

    #[inline]
    pub(crate) fn push_blend_factor(&mut self, factor: Option<[f32; 4]>) {
        self.logical.set_blend_factor(factor);
        self.cur.ops.push(EncodeOp::SetBlendFactor(factor));
    }

    #[inline]
    pub(crate) fn push_stencil_ref(&mut self, reference: u32) {
        self.logical.set_stencil_ref(reference);
        self.cur.ops.push(EncodeOp::SetStencilRef(reference));
    }

    #[inline]
    pub(crate) fn push_depth_bounds(&mut self, min: f32, max: f32) {
        self.logical.set_depth_bounds(min, max);
        self.cur.ops.push(EncodeOp::SetDepthBounds(min, max));
    }

    #[inline]
    pub(crate) fn push_shading_rate(&mut self, base: u32, comb: Option<[u32; 2]>) {
        self.logical.set_shading_rate(base, comb);
        self.cur.ops.push(EncodeOp::SetShadingRate {
            base,
            has_comb: comb.is_some(),
            comb: comb.unwrap_or([0, 0]),
        });
    }

    #[inline]
    pub(crate) fn push_shading_rate_image(&mut self, image: This) {
        self.logical.set_shading_rate_image(image);
        self.cur.ops.push(EncodeOp::SetShadingRateImage(image as usize));
    }

    #[inline]
    pub(crate) fn push_barrier_groups(&mut self, count: u32, groups: *const u8) {
        let (group_off, group_len) = crate::barriers::snapshot_groups_into(
            count,
            groups,
            &mut self.cur.barrier_groups,
            &mut self.cur.barrier_words,
        );
        if group_len > 0 {
            self.cur.ops.push(EncodeOp::BarrierGroups { group_off, group_len });
        }
    }

    #[inline]
    pub(crate) fn push_legacy_barriers(&mut self, barriers: &[Barrier]) {
        if barriers.is_empty() {
            return;
        }
        let off = self.cur.legacy_barriers.len() as u32;
        self.cur.legacy_barriers.extend_from_slice(barriers);
        self.cur.ops.push(EncodeOp::LegacyBarrier { off, len: barriers.len() as u32 });
    }

    #[inline]
    pub(crate) fn push_clear_rtv(&mut self, record: RtvRecord, color: [f32; 4], rects: Option<&[RECT]>) {
        let view_idx = self.cur.rtv_records.len() as u32;
        self.cur.rtv_records.push(record);
        let rects_off = self.cur.rects.len() as u32;
        let rects_len = if let Some(r) = rects {
            self.cur.rects.extend_from_slice(r);
            r.len() as u32
        } else {
            0
        };
        self.cur.ops.push(EncodeOp::ClearRtv { view_idx, color, rects_off, rects_len });
    }

    #[inline]
    pub(crate) fn push_clear_dsv(
        &mut self,
        record: RtvRecord,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: Option<&[RECT]>,
    ) {
        let view_idx = self.cur.rtv_records.len() as u32;
        self.cur.rtv_records.push(record);
        let rects_off = self.cur.rects.len() as u32;
        let rects_len = if let Some(r) = rects {
            self.cur.rects.extend_from_slice(r);
            r.len() as u32
        } else {
            0
        };
        self.cur.ops.push(EncodeOp::ClearDsv {
            view_idx,
            flags,
            depth,
            stencil,
            rects_off,
            rects_len,
        });
    }

    #[inline]
    pub(crate) fn push_copy_texture_region(&mut self, args: CopyTexArgs) {
        let idx = self.cur.copy_tex.len() as u32;
        self.cur.copy_tex.push(args);
        self.cur.ops.push(EncodeOp::CopyTextureRegion(idx));
    }
}

/// Diagnostic stats snapshot `(chunks_dispatched, chunks_blocked_wait)` for logs.
#[allow(dead_code)]
pub(crate) fn stats() -> (u64, u64) {
    (
        CHUNKS_DISPATCHED.load(Ordering::Relaxed),
        CHUNKS_BLOCKED_WAIT.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_worker_counts_scale_by_logical_cpus() {
        assert_eq!(default_workers(4), 0);
        assert_eq!(default_workers(6), 0);
        assert_eq!(default_workers(8), 2);
        assert_eq!(default_workers(12), 3);
        assert_eq!(default_workers(16), 4);
        assert_eq!(default_workers(20), 4);
        assert_eq!(default_workers(24), 6);
        assert_eq!(default_workers(32), 6);
    }

    #[test]
    fn weighted_op_costs_prioritize_barriers_and_dispatches() {
        assert_eq!(encode_op_weight(&EncodeOp::Draw { vertices: 3, instances: 1, first: 0, first_instance: 0 }), 1);
        assert_eq!(encode_op_weight(&EncodeOp::DrawIndexed { indices: 36, instances: 4, first: 0, base: 0, first_instance: 0 }), 2);
        assert_eq!(encode_op_weight(&EncodeOp::Dispatch { x: 1, y: 1, z: 1, threads: false }), 4);
        assert_eq!(encode_op_weight(&EncodeOp::BarrierGroups { group_off: 0, group_len: 3 }), 6);
        assert_eq!(encode_op_weight(&EncodeOp::SetTablesBatch { compute: false, off: 0, len: 6 }), 0);
    }

    #[test]
    fn encode_pool_preserves_order_and_recycles_chunks() {
        // Test ChunkSlot publish/wait synchronization, multi-threaded worker ordering,
        // and CHUNK_RECYCLE reuse without initializing the global D3D12 host singleton
        // (which other unit tests expect to stay uninitialized).
        let queue = Arc::new((Mutex::new(VecDeque::<(Box<EncodeChunk>, Arc<ChunkSlot>)>::new()), Condvar::new()));
        let mut workers = Vec::new();
        for _ in 0..2 {
            let q = Arc::clone(&queue);
            workers.push(std::thread::spawn(move || {
                loop {
                    let item = {
                        let mut guard = q.0.lock().unwrap();
                        loop {
                            if let Some(item) = guard.pop_front() {
                                break item;
                            }
                            guard = q.1.wait(guard).unwrap();
                        }
                    };
                    let (chunk, slot) = item;
                    let is_stop = chunk.title_list == usize::MAX;
                    if !is_stop {
                        slot.publish(EncodedChunk { hosts: Vec::new(), state: Box::new(State::default()) });
                    }
                    return_recycled_chunk(chunk);
                    if is_stop {
                        break;
                    }
                }
            }));
        }

        let mut handles = Vec::new();
        for i in 0..8usize {
            let mut chunk = take_recycled_chunk();
            chunk.title_list = 0x1000 + i;
            chunk.ops.push(EncodeOp::SetTopology(4));
            chunk.ops.push(EncodeOp::SetStencilRef(i as u32));
            let slot = ChunkSlot::take_or_new();
            handles.push(ChunkHandle { slot: Arc::clone(&slot) });
            {
                let mut guard = queue.0.lock().unwrap();
                guard.push_back((chunk, slot));
            }
            queue.1.notify_one();
        }
        for h in handles {
            let encoded = h.wait().expect("worker published result");
            assert!(encoded.hosts.is_empty());
        }
        for _ in 0..2 {
            let mut stop = take_recycled_chunk();
            stop.title_list = usize::MAX;
            let slot = ChunkSlot::take_or_new();
            queue.0.lock().unwrap().push_back((stop, slot));
            queue.1.notify_one();
        }
        for w in workers {
            w.join().unwrap();
        }
        let recycled_len = CHUNK_RECYCLE.lock().unwrap().len();
        assert!(recycled_len > 0 && recycled_len <= MAX_RECYCLED_CHUNKS);
        let reused = take_recycled_chunk();
        assert!(reused.ops.is_empty());
        assert_eq!(reused.title_list, 0);
        return_recycled_chunk(reused);
    }

    #[test]
    fn encode_op_stays_compact() {
        assert!(
            std::mem::size_of::<EncodeOp>() <= 48,
            "EncodeOp grew unexpectedly large: {} bytes",
            std::mem::size_of::<EncodeOp>()
        );
    }

    #[test]
    fn try_steal_self_claims_queued_chunk_and_skips_in_flight() {
        fn dummy_runner(_chunk: &EncodeChunk) -> EncodedChunk {
            EncodedChunk { hosts: Vec::new(), state: Box::new(State::default()) }
        }
        let local_pool = EncodePool {
            queue: Mutex::new(VecDeque::new()),
            queued: std::sync::atomic::AtomicUsize::new(0),
            cv: Condvar::new(),
        };
        let mut c0 = take_recycled_chunk();
        c0.title_list = 0x2000;
        let mut c1 = take_recycled_chunk();
        c1.title_list = 0x2001;
        let s0 = ChunkSlot::take_or_new();
        let s1 = ChunkSlot::take_or_new();
        let h0 = ChunkHandle { slot: Arc::clone(&s0) };
        let h1 = ChunkHandle { slot: Arc::clone(&s1) };
        {
            let mut q = local_pool.queue.lock().unwrap();
            q.push_back(Job { chunk: c0, slot: s0 });
            q.push_back(Job { chunk: c1, slot: s1 });
            local_pool.queued.store(q.len(), Ordering::Release);
        }
        // Steal the second queued chunk first (matching batch steal of tail chunks).
        assert!(h1.try_steal_from(&local_pool, dummy_runner));
        assert!(h1.is_ready());
        assert_eq!(local_pool.queued.load(Ordering::Acquire), 1);
        // Second steal attempt on already-ready chunk is a no-op.
        assert!(!h1.try_steal_from(&local_pool, dummy_runner));
        // Steal the first chunk too; queue becomes empty.
        assert!(h0.try_steal_from(&local_pool, dummy_runner));
        assert!(h0.is_ready());
        assert_eq!(local_pool.queued.load(Ordering::Acquire), 0);
        // Both handles resolve immediately without blocking.
        assert!(h0.wait().is_some());
        assert!(h1.wait().is_some());
    }

    #[test]
    fn try_steal_run_coalesces_contiguous_chunks_and_respects_boundaries() {
        use std::sync::atomic::AtomicUsize;
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static TOTAL_CHUNKS: AtomicUsize = AtomicUsize::new(0);
        fn count_runner(chunks: &[&EncodeChunk]) -> EncodedChunk {
            CALLS.fetch_add(1, Ordering::Relaxed);
            TOTAL_CHUNKS.fetch_add(chunks.len(), Ordering::Relaxed);
            EncodedChunk { hosts: Vec::new(), state: Box::new(State::default()) }
        }
        CALLS.store(0, Ordering::Relaxed);
        TOTAL_CHUNKS.store(0, Ordering::Relaxed);
        let local_pool = EncodePool {
            queue: Mutex::new(VecDeque::new()),
            queued: std::sync::atomic::AtomicUsize::new(0),
            cv: Condvar::new(),
        };
        let mut c0 = take_recycled_chunk();
        c0.title_list = 0x3000;
        c0.seq = 10;
        let mut c1 = take_recycled_chunk();
        c1.title_list = 0x3000;
        c1.seq = 11;
        c1.end_at_write = Some((0x1000, crate::queue::Written::Value(1), 4));
        let mut c2 = take_recycled_chunk();
        c2.title_list = 0x3000;
        c2.seq = 12;
        let s0 = ChunkSlot::take_or_new();
        let s1 = ChunkSlot::take_or_new();
        let s2 = ChunkSlot::take_or_new();
        let h0 = ChunkHandle { slot: Arc::clone(&s0) };
        let h1 = ChunkHandle { slot: Arc::clone(&s1) };
        let h2 = ChunkHandle { slot: Arc::clone(&s2) };
        {
            let mut q = local_pool.queue.lock().unwrap();
            q.push_back(Job { chunk: c0, slot: s0 });
            q.push_back(Job { chunk: c1, slot: s1 });
            q.push_back(Job { chunk: c2, slot: s2 });
            local_pool.queued.store(q.len(), Ordering::Release);
        }
        // c0 + c1 coalesce into 1 runner call; c1.end_at_write stops c2 from merging.
        let n = ChunkHandle::try_steal_run_from(&[&h0, &h1, &h2], &local_pool, count_runner);
        assert_eq!(n, 2);
        assert_eq!(CALLS.load(Ordering::Relaxed), 1);
        assert_eq!(TOTAL_CHUNKS.load(Ordering::Relaxed), 2);
        assert_eq!(local_pool.queued.load(Ordering::Acquire), 1);
        assert!(h0.wait().is_some());
        assert!(h1.wait().is_none()); // absorbed into h0
        // Remaining c2 steals cleanly on its own.
        let n2 = ChunkHandle::try_steal_run_from(&[&h2], &local_pool, count_runner);
        assert_eq!(n2, 1);
        assert!(h2.wait().is_some());
    }
}
