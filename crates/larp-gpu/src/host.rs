//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own ([`late`]);
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Devices::Display::{
    DISPLAYCONFIG_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
    DisplayConfigGetDeviceInfo,
};
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::askwhy::{Ask, Who};
use crate::hostmem::Pool;
use crate::pipeline::{WindowsIdentity, set_windows_identity};

#[cfg(not(feature = "diagnostics"))]
mod cardwait;
mod heap_copies;
mod neutral;
pub(crate) mod presentq;
pub(crate) mod sendprep;
pub(crate) use neutral::make_neutral_texture;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// A thread's own host target views ([`Host::rtv`], [`Host::dsv`]):
/// [`TARGET_SLOTS`] render target slots and one depth slot, in heaps made
/// at the thread's first view. A view lives only until the command that
/// names it is recorded (`OMSetRenderTargets` or a `Clear*View`: D3D12
/// copies the descriptors at that call), and only the thread that owns a
/// slot writes it, so no other thread's view can take its place between
/// the making and the recording. Every caller records before it makes
/// another view at the same slot: the targets of a draw take one slot each,
/// by their place; a clear and a layer pass make one view and record it at
/// once. The heaps are released when the thread ends; the host device,
/// static, outlives them.
struct TargetViews {
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
}

thread_local! {
    static TARGET_VIEWS: std::cell::OnceCell<TargetViews> = const { std::cell::OnceCell::new() };
}

pub(crate) struct Host {
    pub(crate) dynamic_depth_bias: bool,
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    queues: [ID3D12CommandQueue; 2],
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: frame-critical copies (`Object`, `Taken`, `Heap`, `Directory`)
    /// from upload memory into buffers in the card's memory, run beside the host queues.
    copy_queue: ID3D12CommandQueue,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`], serialized under submission lock).
    copy_waited: [std::sync::atomic::AtomicU64; 2],
    /// Dedicated streaming copy queue (`LARP_STREAM_COPY_QUEUE`, default ON) for
    /// `CopyClass::Pieces` uploads and geometry `UpdateTileMappings`, eliminating
    /// circular `GRAPHICS -> tiles_fence -> copy_queue -> copy_fence -> GRAPHICS`
    /// head-of-line stalls behind frame-critical copies and graphics passes.
    stream_copy_queue: ID3D12CommandQueue,
    stream_copy_fence: ID3D12Fence,
    stream_copy_sent: std::sync::atomic::AtomicU64,
    stream_copy_waited: [std::sync::atomic::AtomicU64; 2],
    stream_tiles_waited: std::sync::atomic::AtomicU64,
    /// Signalled on the graphics queue behind each send that maps (legacy) or unmaps
    /// chunks of the pieces' buffers ([`Host::geometry_tiles_sent`]): the last
    /// value signalled, and the value the copy queue was told to wait for
    /// last ([`Host::copies_behind_tiles`]). Both under the submission lock.
    tiles_fence: ID3D12Fence,
    tiles_sent: std::sync::atomic::AtomicU64,
    tiles_waited: std::sync::atomic::AtomicU64,
    /// Waited on under the submission lock, for `fences[GRAPHICS]`.
    event: HANDLE,
    /// The size of a render target descriptor, for the slots of the
    /// threads' own view heaps ([`TargetViews`]; the depth heap has one).
    rtv_size: u32,
    /// With `LARP_D3D12_DEBUG` set: the debug layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// 1x1 mid-grey stand-in texture for plain 2D SRVs waiting on an upload
    /// (`host/neutral.rs`, prevents green YCoCg/normal loading flashes).
    neutral: OnceLock<ID3D12Resource>,
    neutral_init: Mutex<()>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (
        STARTED
            .load(Ordering::Acquire)
            .saturating_add(crate::queue::pending_submit_runs()),
        FINISHED.load(Ordering::Acquire),
    )
}

/// True if the copy queue's fence has reached `target` (used by `crate::heapfeed`
/// to resume direct ReBAR writes immediately after copy-queue DMA finishes).
#[inline]
pub(crate) fn copy_completed_at_least(target: u64) -> bool {
    if target == 0 {
        return true;
    }
    let Some(host) = host() else { return false };
    // SAFETY: plain query on a live fence.
    unsafe { host.copy_fence.GetCompletedValue() >= target }
}

/// `LARP_PRELUDE_PASSTHROUGH` (default ON, `=0` disables): when a single
/// barrier-only title list precedes a title draw list (or ends a submission
/// with no trailing copyback/compare), submit its already-recorded, closed
/// native command list directly instead of folding and re-recording it into a
/// fresh `small_list` on single-threaded `larp-submit`. Consecutive barrier-only
/// lists and barrier lists paired with `Sync`/`Fills`/trailing work still fold
/// into a single `small_list`.
#[inline]
fn prelude_passthrough() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_PRELUDE_PASSTHROUGH")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("submit: LARP_PRELUDE_PASSTHROUGH=0 (always folding solo barrier-only lists)");
        }
        on
    })
}

/// Pre-cast direct command list for `Host::small_list` so prelude / sync
/// recording never invokes COM `QueryInterface` (`ID3D12GraphicsCommandList7`).
pub(crate) struct SmallCmd {
    list: ID3D12GraphicsCommandList,
    list7: ID3D12GraphicsCommandList7,
}

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
pub(crate) type Small = (crate::allocators::Lease, SmallCmd);
/// A copy-queue command list open on a copy allocator lease.
type CopySmall = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// The graphics queue's lists of the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::small_send`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
type SmallList = (
    u64,
    crate::allocators::Lease,
    SmallCmd,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
static SMALL_LISTS: Mutex<std::collections::VecDeque<SmallList>> = Mutex::new(std::collections::VecDeque::new());
static SMALL_LISTS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static READY_SMALL_LISTS: Mutex<Vec<SmallCmd>> = Mutex::new(Vec::new());

/// The copy queue's allocator leases ([`Host::copy_send`]): the closed
/// `ID3D12GraphicsCommandList` is recycled into [`READY_COPY_LISTS`] immediately
/// after `ExecuteCommandLists` returns (valid per D3D12 spec), while only the
/// allocator lease waits for submission `number` to finish ([`FINISHED`]).
type CopyList = (u64, crate::allocators::Lease);
static COPY_LISTS: Mutex<std::collections::VecDeque<CopyList>> = Mutex::new(std::collections::VecDeque::new());
static COPY_LISTS_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static READY_COPY_LISTS: Mutex<Vec<ID3D12GraphicsCommandList>> = Mutex::new(Vec::new());

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
fn keep_small(number: u64, (lease, cmd): Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    lease.closed();
    let mut pool = SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    if pool.back().is_some_and(|e| e.0 > number) {
        let pos = pool.partition_point(|e| e.0 <= number);
        pool.insert(pos, (number, lease, cmd, held));
    } else {
        pool.push_back((number, lease, cmd, held));
    }
    SMALL_LISTS_COUNT.store(pool.len(), Ordering::Release);
}

/// Immediately recycles the closed copy command list into [`READY_COPY_LISTS`]
/// after `ExecuteCommandLists` returns, and keeps only its allocator `lease`
/// until submission `number` finishes.
fn keep_copy(number: u64, (lease, list): CopySmall) {
    lease.closed();
    READY_COPY_LISTS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(list);
    let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    if pool.back().is_some_and(|e| e.0 > number) {
        let pos = pool.partition_point(|e| e.0 <= number);
        pool.insert(pos, (number, lease));
    } else {
        pool.push_back((number, lease));
    }
    COPY_LISTS_COUNT.store(pool.len(), Ordering::Release);
}

/// Harvests finished `SMALL_LISTS` and `COPY_LISTS` entries (submission `<= finished`)
/// into `READY_SMALL_LISTS`, batch-returning allocator leases and offloading shadow
/// drops off `larp-submit` (called on `larp-land`, and lazily on miss).
fn reap_finished_small_and_copy_lists(finished: u64) {
    let check_small = SMALL_LISTS_COUNT.load(Ordering::Acquire) > 0;
    let check_copy = COPY_LISTS_COUNT.load(Ordering::Acquire) > 0;
    if !check_small && !check_copy {
        return;
    }
    let mut leases: Vec<crate::allocators::Lease> = Vec::new();
    let mut ready_small: Vec<SmallCmd> = Vec::new();
    let mut held_shadows: Vec<Vec<std::sync::Arc<crate::shadow::Shadow>>> = Vec::new();
    if check_small {
        let mut pool = SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        while pool.front().is_some_and(|e| e.0 <= finished) {
            if let Some((_, lease, cmd, held)) = pool.pop_front() {
                leases.push(lease);
                ready_small.push(cmd);
                if !held.is_empty() {
                    held_shadows.push(held);
                }
            }
        }
        SMALL_LISTS_COUNT.store(pool.len(), Ordering::Release);
    }
    if !ready_small.is_empty() {
        READY_SMALL_LISTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(ready_small);
    }
    if check_copy {
        let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        while pool.front().is_some_and(|e| e.0 <= finished) {
            if let Some((_, lease)) = pool.pop_front() {
                leases.push(lease);
            }
        }
        COPY_LISTS_COUNT.store(pool.len(), Ordering::Release);
    }
    if !leases.is_empty() {
        crate::allocators::drop_leases_batch(leases);
    }
    if !held_shadows.is_empty() {
        reap_now(0, held_shadows);
    }
}

/// Copies were sent to the copy queue ([`Host::copy_send`]) that its fence
/// is not yet signalled behind: signalled where the next host submission's
/// queue goes behind them ([`Host::behind_copies`]).
static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Copies or geometry tile maps were sent to `stream_copy_queue` that
/// `stream_copy_fence` is not yet signalled behind.
static STREAM_COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `LARP_STREAM_COPY_QUEUE` (default ON): routes streamed geometry `pieces`
/// uploads and geometry `UpdateTileMappings` onto a dedicated `COPY` queue so
/// frame-critical uploads and `GRAPHICS` never ping-pong behind `tiles_fence`.
#[inline]
pub(crate) fn stream_copy_queue_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_STREAM_COPY_QUEUE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if on {
            tracing::info!("copy queue: dedicated stream_copy_queue enabled for geometry pieces + UpdateTileMappings (LARP_STREAM_COPY_QUEUE=0 disables)");
        }
        on
    })
}

/// Since the last frame line: host submissions whose queue was to go behind
/// copies of the copy queue it was not behind yet ([`Host::behind_copies`]),
/// and of them those for which the copy queue had not reached them (a wait
/// was put on the queue).
static COPY_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: per [`CopyClass`], the copies the copy queue
/// was sent and their bytes; then its lists (each an `ExecuteCommandLists`
/// call of its own) and its fence signals.
static COPY_COUNTS: [std::sync::atomic::AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];
const COPY_LIST_COUNT: usize = 2 * COPY_CLASSES;
const COPY_SIGNAL_COUNT: usize = 2 * COPY_CLASSES + 1;

/// What a copy on the copy queue carries (for the counts only).
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum CopyClass {
    /// The fed graphics heap (`crate::heapfeed`).
    Heap = 0,
    /// A buffer object's bytes (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object = 1,
    /// A taken buffer's bytes (`crate::wcheap`, `crate::shadow::owned_sends`).
    Taken = 2,
    /// Pieces' bytes (`crate::pieces`, [`Host::pieces_send`]).
    Pieces = 3,
    /// Changed staged address-table entries (`crate::memory`, DelusionUMFIX).
    Directory = 4,
}

/// How many [`CopyClass`]es there are.
const COPY_CLASSES: usize = 5;

/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp {
    pub(crate) class: CopyClass,
    pub(crate) to: ID3D12Resource,
    pub(crate) from: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

/// Disjoint ranges `[from, to)` of one buffer by their start, those that
/// touch joined.
/// Borrowed equivalent of [`CopyUp`] so callers can submit without cloning
/// `ID3D12Resource` COM pointers per copy.
#[derive(Clone, Copy)]
pub(crate) struct CopyRef<'a> {
    pub(crate) class: CopyClass,
    pub(crate) to: &'a ID3D12Resource,
    pub(crate) from: &'a ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

#[derive(Default)]
struct Spans(std::collections::BTreeMap<u64, u64>);

impl Spans {
    /// Whether one range holds all of `[from, to)`.
    fn covers(&self, from: u64, to: u64) -> bool {
        self.0.range(..=from).next_back().is_some_and(|(_, &end)| end >= to)
    }

    /// Whether a range shares a byte with `[from, to)`.
    fn meets(&self, from: u64, to: u64) -> bool {
        self.0.range(..to).next_back().is_some_and(|(_, &end)| end > from)
    }

    fn add(&mut self, mut from: u64, mut to: u64, scratch: &mut Vec<u64>) {
        if let Some((&a, &b)) = self.0.range(..=from).next_back()
            && b >= from
        {
            from = a;
            to = to.max(b);
        }
        scratch.clear();
        scratch.extend(self.0.range(from..=to).map(|(&a, _)| a));
        for &a in scratch.iter() {
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(from, to);
    }
}

/// The copies `copies` in the order they were taken, as the copy
/// queue's runs: indices into `copies`, in order. The same bytes are the
/// same offsets of the same buffer (the destinations are buffers of their
/// own: no two alias). A copy all of whose bytes later copies write is left
/// out (those hold later bytes); a copy that writes a byte an earlier copy
/// of the run writes begins the next run, which the queue runs after it.
/// O(N) zero-allocation check (matching VODKA `copy_stream::prepare`) that all
/// `copies` write strictly disjoint destination byte ranges (either grouped by
/// destination in increasing offset order, or interleaved across up to 8
/// destinations with monotonically increasing offsets per destination).
fn copies_are_disjoint(copies: &[CopyRef<'_>]) -> bool {
    if copies.is_empty() {
        return false;
    }
    let mut prev: Option<(usize, u64)> = None;
    let mut linear = true;
    for c in copies {
        let Some(end) = c.at.checked_add(c.len) else {
            return false;
        };
        if c.len == 0 {
            return false;
        }
        let to = c.to.as_raw() as usize;
        if prev.is_some_and(|(p_to, p_end)| to < p_to || (to == p_to && c.at < p_end)) {
            linear = false;
            break;
        }
        prev = Some((to, end));
    }
    if linear {
        return true;
    }
    if copies.len() < 16 {
        return false;
    }
    let mut ends = [(0usize, 0u64); 32];
    let mut used = 0usize;
    for c in copies {
        let Some(end) = c.at.checked_add(c.len) else {
            return false;
        };
        if c.len == 0 {
            return false;
        }
        let to = c.to.as_raw() as usize;
        if let Some((_, last)) = ends[..used].iter_mut().find(|(t, _)| *t == to) {
            if c.at < *last {
                return false;
            }
            *last = end;
        } else {
            if used == ends.len() {
                return false;
            }
            ends[used] = (to, end);
            used += 1;
        }
    }
    true
}

fn copy_runs(copies: &[CopyRef<'_>]) -> Vec<Vec<usize>> {
    copy_runs_core(copies.len(), |i| {
        let c = &copies[i];
        (c.to.as_raw() as usize, c.at, c.len)
    })
}

/// `LARP_HEAP_COPY_COMPACT` (default ON; `0`/`off` disables): merges/shadows
/// overlapping fed-heap uploads targeting a single destination buffer into
/// disjoint last-writer chunks, coalescing contiguous chunks from the same
/// source staging buffer into a single copy-queue region.
fn compact_heap_copies<'a>(copies: &[CopyRef<'a>], heap_start: usize) -> Option<Vec<CopyRef<'a>>> {
    let (other, heap) = copies.split_at(heap_start);
    let target = heap.first()?.to.as_raw();
    if other.iter().any(|copy| copy.to.as_raw() == target)
        || heap
            .iter()
            .any(|copy| copy.to.as_raw() != target || copy.offset.checked_add(copy.len).is_none())
    {
        return None;
    }
    thread_local! {
        static CHUNKS: std::cell::RefCell<Vec<heap_copies::Chunk>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    CHUNKS.with(|cell| {
        let mut chunks = cell.borrow_mut();
        heap_copies::plan_into(heap.len(), |i| (heap[i].at, heap[i].len), &mut chunks)?;
        let mut compacted = Vec::with_capacity(other.len() + chunks.len());
        compacted.extend_from_slice(other);
        let heap_out_start = compacted.len();
        for chunk in chunks.iter() {
            let copy = heap[chunk.copy];
            let at = copy.at + chunk.skip;
            let offset = copy.offset + chunk.skip;
            if compacted.len() > heap_out_start
                && let Some(last) = compacted.last_mut()
                && last.from.as_raw() == copy.from.as_raw()
                && last.at + last.len == at
                && last.offset + last.len == offset
            {
                last.len += chunk.len;
            } else {
                compacted.push(CopyRef {
                    at,
                    offset,
                    len: chunk.len,
                    ..copy
                });
            }
        }
        Some(compacted)
    })
}

#[derive(Default)]
struct GenSpans {
    gen_id: u32,
    spans: Spans,
}

fn copy_runs_core(n: usize, get: impl Fn(usize) -> (usize, u64, u64)) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    thread_local! {
        static COPY_RUNS_SCRATCH: std::cell::RefCell<(
            Vec<(usize, u64, u64, u32)>,
            Vec<u8>,
            Spans,
            FastMap<usize, GenSpans>,
            Vec<u64>,
            u32,
        )> = std::cell::RefCell::new((
            Vec::new(),
            Vec::new(),
            Spans::default(),
            FastMap::default(),
            Vec::new(),
            0,
        ));
    }
    COPY_RUNS_SCRATCH.with(|cell| {
        let (items, state, cluster_spans, run_map, scratch, gen_ctr) = &mut *cell.borrow_mut();
        items.clear();
        if items.capacity() < n {
            items.reserve(n - items.capacity());
        }
        let mut any_zero = false;
        for i in 0..n {
            let (to, at, len) = get(i);
            if len == 0 {
                any_zero = true;
            }
            items.push((to, at, at.saturating_add(len), i as u32));
        }
        // Sort by (buffer, start offset) so overlapping intervals on the same
        // buffer are contiguous connected components.
        items.sort_unstable_by_key(|&(to, at, _, _)| (to, at));

        // 0 = dropped (covered by later copies), 1 = kept & disjoint, 2 = kept & clustered.
        state.clear();
        state.resize(n, 1);
        let mut any_clustered = false;
        let mut kept_count = n;

        let mut start = 0usize;
        while start < n {
            let to = items[start].0;
            let mut max_end = items[start].2;
            let mut end = start + 1;
            while end < n && items[end].0 == to {
                let cur_at = items[end].1;
                if cur_at < max_end || (any_zero && cur_at <= max_end) {
                    if items[end].2 > max_end {
                        max_end = items[end].2;
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let clen = end - start;
            if clen == 1 {
                // Singleton: cannot be covered by or conflict with any other copy.
            } else if clen == 2 && !any_zero {
                let mut a = items[start];
                let mut b = items[start + 1];
                if a.3 > b.3 {
                    std::mem::swap(&mut a, &mut b);
                }
                // `a` is earlier than `b`.
                if b.1 <= a.1 && b.2 >= a.2 {
                    state[a.3 as usize] = 0;
                    kept_count -= 1;
                    // `b` is now alone in this component; stays `1` (disjoint).
                } else {
                    state[a.3 as usize] = 2;
                    state[b.3 as usize] = 2;
                    any_clustered = true;
                }
            } else {
                let cluster = &mut items[start..end];
                cluster.sort_unstable_by(|a, b| b.3.cmp(&a.3));
                cluster_spans.0.clear();
                let mut survivors = 0usize;
                let mut last_survivor = 0usize;
                for &(_, at, end_at, idx) in cluster.iter() {
                    if !cluster_spans.covers(at, end_at) {
                        cluster_spans.add(at, end_at, scratch);
                        survivors += 1;
                        last_survivor = idx as usize;
                    } else {
                        state[idx as usize] = 0;
                        kept_count -= 1;
                    }
                }
                if survivors >= 2 {
                    for &(_, _, _, idx) in cluster.iter() {
                        if state[idx as usize] != 0 {
                            state[idx as usize] = 2;
                        }
                    }
                    any_clustered = true;
                } else if survivors == 1 {
                    // Only one copy survived in this component: disjoint in pass 2.
                    state[last_survivor] = 1;
                }
            }
            start = end;
        }

        if kept_count == 0 {
            return Vec::new();
        }
        if !any_clustered {
            let mut only = Vec::with_capacity(kept_count);
            for (i, &st) in state.iter().enumerate() {
                if st != 0 {
                    only.push(i);
                }
            }
            return vec![only];
        }

        // General pass 2: only clustered copies (`state == 2`) touch `run_map`.
        // Generation tagging avoids freeing `BTreeMap`s on every run split.
        *gen_ctr = gen_ctr.wrapping_add(1);
        if *gen_ctr == 0 {
            run_map.clear();
            *gen_ctr = 1;
        }
        let mut cur_gen = *gen_ctr;
        let mut runs: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            let st = state[i];
            if st == 0 {
                continue;
            }
            if st == 1 {
                if runs.is_empty() {
                    runs.push(Vec::new());
                }
                runs.last_mut().unwrap().push(i);
                continue;
            }
            let (to, at, len) = get(i);
            let end_at = at + len;
            let conflict = runs.is_empty()
                || run_map
                    .get(&to)
                    .is_some_and(|g| g.gen_id == cur_gen && g.spans.meets(at, end_at));
            if conflict {
                runs.push(Vec::new());
                *gen_ctr = gen_ctr.wrapping_add(1);
                if *gen_ctr == 0 {
                    run_map.clear();
                    *gen_ctr = 1;
                }
                cur_gen = *gen_ctr;
            }
            let entry = run_map.entry(to).or_default();
            if entry.gen_id != cur_gen {
                entry.spans.0.clear();
                entry.gen_id = cur_gen;
            }
            entry.spans.add(at, end_at, scratch);
            runs.last_mut().unwrap().push(i);
        }
        if run_map.capacity().saturating_mul(std::mem::size_of::<(usize, GenSpans)>()) > KEEP_BYTES {
            run_map.clear();
            run_map.shrink_to_fit();
        }
        runs
    })
}

#[cfg(test)]
mod copy_runs_tests {
    use super::*;

    fn copy_runs_ref(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
        if copies.is_empty() {
            return Vec::new();
        }
        if copies.len() == 1 {
            return vec![vec![0]];
        }
        let mut later: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        let mut kept = vec![false; copies.len()];
        let mut scratch = Vec::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
            let later = later.entry(to).or_default();
            if !later.covers(at, at + len) {
                kept[i] = true;
                later.add(at, at + len, &mut scratch);
            }
        }
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut run: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
            if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
                runs.push(Vec::new());
                run.clear();
            }
            run.entry(to).or_default().add(at, at + len, &mut scratch);
            if let Some(last) = runs.last_mut() {
                last.push(i);
            }
        }
        runs
    }

    #[test]
    fn copy_runs_matches_reference_fuzz() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let fixed: Vec<Vec<(usize, u64, u64)>> = vec![
            vec![],
            vec![(1, 0, 16)],
            vec![(1, 0, 20), (1, 0, 10), (1, 10, 10)],
            vec![(1, 5, 10), (1, 0, 10), (1, 10, 10)],
            vec![(1, 0, 10), (1, 10, 10), (1, 5, 10)],
            vec![(1, 5, 0), (1, 0, 5), (1, 5, 10)],
            vec![(1, 0, 5), (1, 5, 0), (1, 5, 10)],
            vec![(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
        ];
        for case in &fixed {
            let expected = copy_runs_ref(case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fixed case failed: {case:?}");
        }
        for _ in 0..2000 {
            let n = (next() % 40) as usize;
            let bufs = 1 + (next() % 5) as usize;
            let max_off = 1 + (next() % 64);
            let mut case = Vec::with_capacity(n);
            for _ in 0..n {
                let to = 1 + (next() as usize % bufs);
                let at = next() % max_off;
                let len = if next() % 20 == 0 { 0 } else { 1 + (next() % 16) };
                case.push((to, at, len));
            }
            let expected = copy_runs_ref(&case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fuzz case failed: {case:?}");
        }
    }
}

/// The report's line of the copy queue, per frame: copies and
/// megabytes by [`CopyClass`], lists and fence signals, and the host
/// submissions put behind it ([`Host::behind_copies`]) with those it had
/// not reached. Said only when there is something to say.
pub(crate) fn copy_line(frames: f64) {
    let c: [u64; 2 * COPY_CLASSES + 2] = std::array::from_fn(|i| COPY_COUNTS[i].swap(0, Ordering::Relaxed));
    let waits = COPY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) && waits == [0, 0] {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let class = |k: CopyClass| (n(c[2 * k as usize]), mb(c[2 * k as usize + 1]));
    let [h, o, t, w, d] = [
        CopyClass::Heap,
        CopyClass::Object,
        CopyClass::Taken,
        CopyClass::Pieces,
        CopyClass::Directory,
    ]
    .map(class);
    tracing::debug!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {:.1} ({:.2}), of buffer objects {:.1} \
         ({:.2}), of taken buffers {:.1} ({:.2}), of pieces {:.1} ({:.2}), of address tables {:.1} ({:.2}); {:.1} lists, \
         {:.1} fence signals; host submissions put behind it {:.1}, of them {:.1} it had not reached",
        h.0,
        h.1,
        o.0,
        o.1,
        t.0,
        t.1,
        w.0,
        w.1,
        d.0,
        d.1,
        n(c[COPY_LIST_COUNT]),
        n(c[COPY_SIGNAL_COUNT]),
        n(waits[0]),
        n(waits[1]),
    );
}

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission, at
/// every frame begun and every 100 ms by the thread that watches for stalls
/// (`crate::stall`). 0: not moved yet. A host object is noted as used at
/// every bind that names it (a run's profile: the clock was 4% of the
/// recording threads' samples), for an idle time of seconds.
static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`,
/// cached for 250 ms so per-allocation checks skip kernel queries.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    static LAST_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static CACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    const TTL_US: u64 = 250_000;
    let now = now_us();
    let prev = LAST_US.load(Ordering::Relaxed);
    if prev != 0 && now.saturating_sub(prev) < TTL_US {
        let v = CACHED.load(Ordering::Relaxed);
        return (v != u64::MAX).then_some(v);
    }
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    let out = ok.then_some(m.ullAvailPhys);
    CACHED.store(out.unwrap_or(u64::MAX), Ordering::Relaxed);
    LAST_US.store(now.max(1), Ordering::Relaxed);
    out
}

/// Total installed physical RAM on the host in bytes, queried once.
pub(crate) fn total_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    static TOTAL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *TOTAL.get_or_init(|| {
        // SAFETY: plain data the call fills in.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: a sized structure.
        (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.ullTotalPhys)
    })
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (loose
/// shadows), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// The least free physical RAM, in MiB, for making new host copies
/// (`LARP_HOST_RAM_FLOOR_MB`, default 768; `0` turns the gate off).
/// Ported from Kelvaroq's 0091 host RAM floor: a run there died
/// `E_OUTOFMEMORY` with commit still showing 1,682 MB free but only
/// 147 MB of RAM resident — commit charge is not the resource that ran
/// out.
fn host_ram_floor_mb() -> u64 {
    static FLOOR: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| host_ram_floor_from(std::env::var("LARP_HOST_RAM_FLOOR_MB").ok().as_deref()))
}

/// `LARP_HOST_RAM_FLOOR_MB`'s value: the megabyte count it parses to
/// (default 768, junk reads as the default).
fn host_ram_floor_from(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(768)
        .min(1 << 26)
}

/// Whether new host copies may be made with `avail` bytes of free
/// physical RAM: always when the floor is off or RAM could not be asked
/// (an unanswerable host counts as room, as in Kelvaroq's gate).
fn host_ram_ok_for(avail: Option<u64>, floor_mb: u64) -> bool {
    floor_mb == 0 || avail.map_or(true, |a| (a >> 20) >= floor_mb)
}

/// Whether a new host copy may be made now: [`host_ram_ok_for`] at the
/// run's floor and the RAM available at this moment. Consulted only
/// where a copy is *optional* (a card-side shadow copy): paths that
/// return host memory (uploads) are never gated on it.
pub(crate) fn host_ram_ok() -> bool {
    host_ram_ok_for(available_physical_ram(), host_ram_floor_mb())
}

#[cfg(test)]
mod host_ram_floor_tests {
    use super::*;

    #[test]
    fn the_ram_floor_is_a_megabyte_count_with_a_sane_default() {
        assert_eq!(host_ram_floor_from(None), 768);
        assert_eq!(host_ram_floor_from(Some("512")), 512);
        assert_eq!(host_ram_floor_from(Some(" 0 ")), 0);
        assert_eq!(host_ram_floor_from(Some("soon")), 768);
    }

    #[test]
    fn the_measured_death_state_is_not_room() {
        // 147 MiB resident free with a 768 MiB floor: no new host copies.
        assert!(!host_ram_ok_for(Some(147 << 20), 768));
        assert!(host_ram_ok_for(Some(768 << 20), 768));
        assert!(!host_ram_ok_for(Some((768 << 20) - (1 << 20)), 768));
    }

    #[test]
    fn unknown_ram_and_a_zero_floor_count_as_room() {
        assert!(host_ram_ok_for(None, 768));
        assert!(host_ram_ok_for(Some(0), 0));
        assert!(host_ram_ok_for(None, 0));
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    if crate::perf_flags::memory_experiment() {
        static TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let last_trim = TRIMMED.load(Ordering::Relaxed);
        if now >= 120_000
            && now.saturating_sub(last_trim) >= 30_000
            && TRIMMED
                .compare_exchange(last_trim, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            crate::pipeline::trim_unused();
        }
    }
    crate::shadow::let_go_idle();
    let finished = finished();
    crate::shadow::trim_uploads(finished, now);
    crate::heapfeed::trim_uploads(finished, now);
    crate::heaps::trim_idle(now);
    over_budget_reclaim(now);
}

/// Two-tier preemptive VRAM reclaim (`P8E` + `P6C`, adapted from `ReVIctory` `faa3fc5a`
/// and `larp-dilih` `2409bb1a` / `DelusionFix` `e7fcdccd0`):
/// - **Tier 1 (`>= 88%` of budget, throttled every 2 s):** safely trims idle RT transient
///   UAV/IO pools (up to 56 MiB) + adaptive texture spares before nearing the WDDM cliff.
/// - **Tier 2 (`> 100%` of budget on any GPU, or `>= 93%` on `<= 12 GiB` GPUs with 88%
///   hysteresis release, throttled every 3 s):** runs full reclaim (empty card heaps,
///   RT cache relief, and texture heap spare trim) *before* WDDM paging stalls frames.
fn over_budget_reclaim(now: u64) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let on = *ENABLED.get_or_init(|| {
        !std::env::var("LARP_OVERBUDGET_RECLAIM").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    });
    if !on {
        return;
    }
    let Some(f) = crate::cardmem::figures() else { return };
    if f.budget == 0 {
        return;
    }
    static PREEMPT_TRIM_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let tier1_line = f.budget / 100 * 85;
    if f.used < tier1_line {
        PREEMPT_TRIM_ACTIVE.store(false, Ordering::Relaxed);
        return;
    }
    // Tier 1: lightweight idle RT transient pool trim at >= 85% of budget.
    static LAST_TIER1: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let last1 = LAST_TIER1.load(Ordering::Relaxed);
    if now.saturating_sub(last1) >= 2_000
        && LAST_TIER1
            .compare_exchange(last1, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let rt_idle_b = crate::rt::trim_pools();
        crate::texheap::maybe_trim_to_adaptive();
        if rt_idle_b > 0 {
            tracing::debug!(
                used_mib = f.used >> 20,
                budget_mib = f.budget >> 20,
                rt_idle_mib = rt_idle_b >> 20,
                "vram: preemptive tier-1 RT pool trim (>=85% budget)"
            );
        }
    }
    // Tier 2: full reclaim when > 100% budget (any GPU) or >= target (90% budget) on <= 12 GiB GPUs
    // (latched with hysteresis until VRAM drops back below 85%).
    let tier2_line = f.target();
    let preempt_due = crate::cardmem::mid_or_low_vram()
        && (f.used >= tier2_line || PREEMPT_TRIM_ACTIVE.load(Ordering::Relaxed));
    if f.used <= f.budget && !preempt_due {
        return;
    }
    if f.used >= tier2_line && crate::cardmem::mid_or_low_vram() {
        PREEMPT_TRIM_ACTIVE.store(true, Ordering::Relaxed);
    }
    static LAST_RECLAIM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let last = LAST_RECLAIM.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 3_000
        || LAST_RECLAIM
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    let over = f.used.saturating_sub(f.budget).max(f.used.saturating_sub(f.target()));
    let (heaps_n, heaps_b) = crate::heaps::trim_empty_over_budget();
    let rt_b = crate::rt::trim_for_vram_pressure(over.max(64 << 20));
    crate::texheap::request_trim(over);
    tracing::info!(
        used_mib = f.used >> 20,
        budget_mib = f.budget >> 20,
        over_mib = over >> 20,
        preemptive = f.used <= f.budget,
        heaps_n,
        heaps_mib = heaps_b >> 20,
        rt_pool_mib = rt_b >> 20,
        "vram: over-budget reclaim triggered (LARP_OVERBUDGET_RECLAIM=0 disables)"
    );
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// `LARP_NOTE_BUFFERS=1`: whether host objects of 1 MiB or more are
/// logged as they are made and as they go ([`note_buffer`], [`note_texture`]).
fn notes_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_NOTE_BUFFERS").is_some_and(|v| v == "1"))
}

/// `LARP_NOTE_BUFFERS=1`: a log line for each host buffer of 1 MiB or
/// more as it is made (what it is for, its size, its address on the card),
/// and one as the host destroys it ([`Gone`]), to name the objects whose
/// memory a fault report's address lay in: the report lists every range
/// that ever held the address, with the times it was bound and unbound.
pub(crate) fn note_buffer(what: &'static str, buffer: &ID3D12Resource, size: u64) {
    if size < (1 << 20) || !notes_on() {
        return;
    }
    // SAFETY: a plain query of a buffer.
    let at = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(what, size, at = format_args!("{at:#x}"), "noted host objects: a buffer made");
    Gone::attach(buffer, what, format!("size={size} at={at:#x}"));
}

/// `LARP_NOTE_BUFFERS=1`: as [`note_buffer`], for a host texture of 1 MiB
/// or more (by the host's allocation size). D3D12 gives a texture no address
/// on the card: the fault report names its range by the image's size, levels
/// and format, so its line gives those.
pub(crate) fn note_texture(what: &'static str, texture: &ID3D12Resource) {
    if !notes_on() {
        return;
    }
    let Some(host) = host() else { return };
    // SAFETY: plain queries of a live texture and the device.
    let (desc, size) = unsafe {
        let desc = texture.GetDesc();
        (desc, host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes)
    };
    if size < (1 << 20) {
        return;
    }
    let shape = format!(
        "size={size} {}x{}x{} levels={} format={} flags={:#x}",
        desc.Width, desc.Height, desc.DepthOrArraySize, desc.MipLevels, desc.Format.0, desc.Flags.0
    );
    tracing::debug!(what, "noted host objects: a texture made, {shape}");
    Gone::attach(texture, what, shape);
}

/// What a noted host object was, logged when the host destroys the object:
/// kept as private data of the object, which the host releases when it
/// destroys it, after it gave back the object's memory (vkd3d-proton
/// `d3d12_resource_destroy`, as D3D12 does). A minimal COM object: its first
/// field is the table of `IUnknown`'s three methods.
#[repr(C)]
struct Gone {
    methods: &'static GoneMethods,
    refs: AtomicU32,
    what: &'static str,
    shape: String,
    /// The object, as [`LET_GO`] has it.
    #[cfg(feature = "diagnostics")]
    object: usize,
}

#[repr(C)]
struct GoneMethods {
    query: unsafe extern "system" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

/// The key of [`Gone`] in an object's private data.
const GONE_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f14);

static GONE_METHODS: GoneMethods = GoneMethods { query: Gone::query, add_ref: Gone::add_ref, release: Gone::release };

impl Gone {
    /// Gives `object` a [`Gone`] that logs `what` and `shape` when the host
    /// destroys it.
    fn attach(object: &ID3D12Resource, what: &'static str, shape: String) {
        Gone::attach_as(object, &GONE_KEY, what, shape);
    }

    /// [`Gone::attach`] under `key`: an object has one `Gone` for each key.
    fn attach_as(object: &ID3D12Resource, key: &windows::core::GUID, what: &'static str, shape: String) {
        let gone = Box::into_raw(Box::new(Gone {
            methods: &GONE_METHODS,
            refs: AtomicU32::new(1),
            what,
            shape,
            #[cfg(feature = "diagnostics")]
            object: object.as_raw() as usize,
        }));
        // SAFETY: a COM object of ours, its first field its method table;
        // the `IUnknown` made here owns the reference it was made with.
        let unknown = unsafe { windows::core::IUnknown::from_raw(gone.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own.
        if let Err(e) = unsafe { object.SetPrivateDataInterface(key, &unknown) } {
            tracing::warn!(error = %e, what, "noted host objects: one takes no private data; its end is not said");
        }
    }

    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller passes an interface id and a place for the answer.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Gone::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        unsafe { &*this.cast::<Gone>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        let left = unsafe { &*this.cast::<Gone>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let gone = unsafe { Box::from_raw(this.cast::<Gone>()) };
            #[cfg(feature = "diagnostics")]
            if gone.what == crate::shows::WHAT {
                crate::shows::gone(gone.object, &gone.shape);
                return left;
            }
            tracing::debug!(what = gone.what, "noted host objects: one gone, {}", gone.shape);
            #[cfg(feature = "diagnostics")]
            if gone.what == LET_GO_WHAT {
                let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(map) = let_go.as_mut() {
                    map.remove(&gone.object);
                    LET_GO_N.store(map.len(), Ordering::Relaxed);
                }
            }
        }
        left
    }
}

/// The key of `crate::shows`'s [`Gone`] in an object's private data.
#[cfg(feature = "diagnostics")]
const SHOWN_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// Diagnostics (`crate::shows`): `object`, written into a descriptor for
/// the first time, tells that record its end, with `shape`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(object: &ID3D12Resource, shape: String) {
    Gone::attach_as(object, &SHOWN_KEY, crate::shows::WHAT, shape);
}

/// Diagnostics: the host textures a freed slot's host slot showed when it
/// was made null with the slot still held back from the title's pool
/// (`crate::descriptor::host`, `HostHeap::make_from`; `crate::slotfree`),
/// by the object's address with what was said of it, from that null until
/// the host destroys the texture ([`Gone`] under [`LET_GO_KEY`]). A card
/// fault's dump has named destroyed textures of the sizes such nulls let
/// go, read by a program half a minute after: the lines say whether the
/// null is what ends the texture (who else holds it then), when the host
/// destroys it, and whether a slot is made of it again in between
/// ([`shown_after_let_go`]); named objects carry the null in their name,
/// so a dump says whether its texture is one of these.
#[cfg(feature = "diagnostics")]
static LET_GO: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
static LET_GO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
const LET_GO_WHAT: &str = "a texture let go at a held slot's null";
/// The key of [`LET_GO`]'s [`Gone`] in a texture's private data.
#[cfg(feature = "diagnostics")]
const LET_GO_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);

/// Diagnostics ([`LET_GO`]): the host slot `slot` of the title slot at
/// `handle` is made null while the title's pool has not the slot back, and
/// lets go of `texture`, which it showed (the caller holds `texture` by a
/// reference of its own beside the slot's). `others`: the other slots of
/// the heap that keep the texture, how many and the first of them; asked
/// only when something beside the slot holds it, and at most
/// [`LET_GO_LOOKS`] times a frame (it walks the heap's slots).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go_at_null(texture: &ID3D12Resource, slot: u32, handle: u64, showed: &str, others: impl FnOnce() -> (usize, Vec<u32>)) {
    /// The walks of the heap a frame, and the lines since the start.
    const LET_GO_LOOKS: u64 = 8;
    const LET_GO_SAID: u64 = 4000;
    static LOOKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = texture.as_raw() as usize;
    let frame = crate::frame::current();
    // (The slot's reference and the caller's.)
    let beside = references(texture).saturating_sub(2);
    // SAFETY: a plain query of a live texture.
    let d = unsafe { texture.GetDesc() };
    let shape = format!(
        "{}x{}x{} levels={} format={} flags={:#x}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    );
    let slots = if beside == 0 {
        "none looked for".to_string()
    } else {
        let look = {
            let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
            if looks.0 != frame {
                *looks = (frame, 0);
            }
            looks.1 += 1;
            looks.1 <= LET_GO_LOOKS
        };
        if look {
            let (n, first) = others();
            format!("{n} {first:?}")
        } else {
            "not looked for (the frame's walks are spent)".to_string()
        }
    };
    let said = format!(
        "slot {slot} at {handle:#x}, frame {frame}, {shape}, object {raw:#x}; it showed {showed}; references beside the slot's {beside} (other slots of the heap, lists, staged views, the texture's owner); other slots that keep it: {slots}"
    );
    let first = {
        let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
        let map = let_go.get_or_insert_with(Default::default);
        let first = map.insert(raw, said.clone()).is_none();
        LET_GO_N.store(map.len(), Ordering::Relaxed);
        first
    };
    if SAID.fetch_add(1, Ordering::Relaxed) < LET_GO_SAID {
        tracing::trace!("freed view slots: a held slot's null lets go of a host texture{}: {said}", if first { "" } else { " (let go by another such null before)" });
    }
    if first {
        name(texture, || format!("let go at null: slot {slot} frame {frame} {shape}"));
        Gone::attach_as(texture, &LET_GO_KEY, LET_GO_WHAT, said);
    }
}

/// Diagnostics ([`LET_GO`]): host slot `slot` is made of `texture`; said
/// if a held slot's null let go of that texture and the host has not
/// destroyed it since.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_after_let_go(texture: &ID3D12Resource, slot: u32, by: &str) {
    if LET_GO_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = let_go.as_ref().and_then(|map| map.get(&(texture.as_raw() as usize)))
        && SAID.fetch_add(1, Ordering::Relaxed) < 400
    {
        tracing::debug!(
            "freed view slots: slot {slot} is made ({by}) of a host texture a held slot's null let go of (frame {}): {said}",
            crate::frame::current()
        );
    }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    retired.push((started, Retired(Box::new(object))));
    RETIRED_COUNT.store(retired.len(), Ordering::Release);
}

static RETIRED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static RETIRED_RELEASE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bounded background reaper for release-only GPU objects (upload buffers,
/// shadow Arcs) whose `Drop` performs only COM `Release()` / memory free —
/// never completion side effects such as `rt::Remake`.
type ReleaseEntry = (u64, usize, Box<dyn std::any::Any + Send>);
static RETIRED_RELEASE: Mutex<Vec<ReleaseEntry>> = Mutex::new(Vec::new());
/// Approximate upload bytes currently queued in `larp-reaper`; batches that
/// would push retained memory over `REAPER_BYTE_BUDGET` drop inline instead.
static REAPER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const REAPER_BYTE_BUDGET: usize = 256 * 1024 * 1024;

pub(crate) fn retire_release<T: Send + 'static>(bytes: usize, object: T) {
    let started = STARTED.load(Ordering::Acquire);
    if started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        reap_now(bytes, object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
    retired.push((started, bytes, Box::new(object)));
    RETIRED_RELEASE_COUNT.store(retired.len(), Ordering::Release);
}

fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>> {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>>> =
        OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<ReleaseEntry>)>(256);
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
                }
                while let Ok((bytes, batch)) = rx.recv() {
                    drop(batch);
                    if bytes != 0 {
                        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Drops what waited for submissions up to `finished`.
/// `RETIRED` (which may hold completion actions like `rt::Remake`) is always
/// dropped synchronously before returning; `RETIRED_RELEASE` (release-only COM
/// uploads/shadows) is handed to the bounded `larp-reaper` worker when enabled
/// and within `REAPER_BYTE_BUDGET`, falling back to inline drop otherwise.
fn bury(finished: u64) {
    if RETIRED_COUNT.load(Ordering::Acquire) > 0 {
        let mut done: Vec<(u64, Retired)> = Vec::new();
        {
            let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < retired.len() {
                if retired[i].0 <= finished {
                    done.push(retired.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            RETIRED_COUNT.store(retired.len(), Ordering::Release);
        }
        drop(done);
    }
    if RETIRED_RELEASE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut release_done: Vec<ReleaseEntry> = Vec::new();
    {
        let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < retired.len() {
            if retired[i].0 <= finished {
                release_done.push(retired.swap_remove(i));
            } else {
                i += 1;
            }
        }
        RETIRED_RELEASE_COUNT.store(retired.len(), Ordering::Release);
    };
    if release_done.is_empty() {
        return;
    }
    let batch_bytes = release_done
        .iter()
        .fold(0usize, |acc, (_, b, _)| acc.saturating_add(*b));
    if crate::perf_flags::opt_release_held()
        && batch_bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(batch_bytes, Ordering::Relaxed);
        if prev.saturating_add(batch_bytes) <= REAPER_BYTE_BUDGET {
            if let Err(
                std::sync::mpsc::TrySendError::Full((bytes, batch))
                | std::sync::mpsc::TrySendError::Disconnected((bytes, batch)),
            ) = tx.try_send((batch_bytes, release_done))
            {
                if bytes != 0 {
                    REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(batch_bytes, Ordering::Relaxed);
    }
    drop(release_done);
}

/// Immediately offloads an already-settled release-only object to `larp-reaper`
/// when `LARP_OPT_RELEASE_HELD` is active and within budget; else drops inline.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, object: T) {
    if crate::perf_flags::opt_release_held()
        && bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if prev.saturating_add(bytes) <= REAPER_BYTE_BUDGET {
            let entry: ReleaseEntry = (0, bytes, Box::new(object));
            if let Err(
                std::sync::mpsc::TrySendError::Full((b, batch))
                | std::sync::mpsc::TrySendError::Disconnected((b, batch)),
            ) = tx.try_send((bytes, vec![entry]))
            {
                if b != 0 {
                    REAPER_BYTES.fetch_sub(b, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
    drop(object);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line (`crate::shadow::memory_line`): the objects that
/// wait for a submission to finish now ([`RETIRED`], [`RETIRED_RELEASE`]).
pub(crate) fn retired_waiting() -> usize {
    let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner()).len();
    retired + RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline creations and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses, in three runs, each came within 5 ms of a
/// pipeline creation that no line of the log tied to them.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]).
pub(crate) fn trail(what: impl FnOnce() -> String) {
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What the submitting thread is doing now and for how long (the stall
/// observer's report, `crate::stall::say`).
pub(crate) fn submitting_now() -> String {
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    format!(
        "the submitting thread is {phase} (of {} lists) for {:.1} ms",
        SUBMITTING[1].load(Ordering::Relaxed),
        now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) as f64 / 1000.0
    )
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline creations running,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = SUBMITTING[0].load(Ordering::Relaxed);
    // Submissions sent ahead ([`late`]) run on the card whatever the
    // submitting thread is doing.
    let open = STARTED.load(Ordering::Relaxed).saturating_sub(FINISHED.load(Ordering::Relaxed));
    let card = match (phase, open) {
        (2, _) => String::new(),
        (_, 0) => " (nothing of ours was running on the card)".to_owned(),
        (_, n) => format!(" ({n} submissions started and not finished)"),
    };
    let phase = match phase {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    let mut text = format!(
        "the submitting thread was {phase}{card}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed. Then the flights still in the line, with their
/// lists' pipelines (those the relay took out of it to land are said
/// where it finds the removal, [`Host::relay_land`]); not waited for if
/// another thread holds the line.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("device removal: {}", removal_context());
    let line = match LINE.try_lock() {
        Ok(line) => line,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            tracing::error!("device removal: the line of flights sent ahead was held by another thread; its flights are not said");
            return;
        }
    };
    let flights = flights_of(&line);
    if !flights.is_empty() {
        say_flights(&flights, "in the line at the removal", 0, true);
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued on either
/// host queue; how much of that while the thread that holds the submission
/// lock was working (the card idle behind us: preparing and copying back
/// are done with the card standing); how long that thread stood waiting for
/// the card; how long both host queues had something of ours to run with
/// neither standing at a wait for the other (the card could run both); and
/// per queue how long it stood at a wait for the other ([`card_clock_held`]).
///
/// Every send of lists to a queue is followed by a signal on a fence of the
/// clock's own for that queue ([`Host::card_sent`]). A thread of the clock
/// per queue waits for the newest signal on it and notes the moment the
/// card reached it with nothing newer sent; the next send to that queue
/// ends that queue's idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    /// A fence per host queue.
    fences: [ID3D12Fence; 2],
    /// The host's own fence per host queue ([`Host::fences`]), which a
    /// queue's wait for the other names.
    host: [ID3D12Fence; 2],
    state: Mutex<ClockState>,
    /// Per queue: a signal was sent.
    sent: [std::sync::Condvar; 2],
    /// Per queue: a wait for the other queue was put on it.
    waits: [std::sync::Condvar; 2],
}

/// [`CardClock`]'s state.
struct ClockState {
    /// Signals sent so far on each queue's fence.
    sent: [u64; 2],
    /// Per queue, since when the card has reached its last signal (`None`
    /// while something sent to it is not run).
    idle: [Option<std::time::Instant>; 2],
    /// While both are idle: since when, and what [`worked`] said then.
    none: Option<(std::time::Instant, u64)>,
    /// Per queue, the waits for the other queue put on it and not yet
    /// watched, oldest first: the signals sent on its fence before the
    /// wait, and the value of the other queue's host fence it waits for.
    waits: [std::collections::VecDeque<(u64, u64)>; 2],
    /// Per queue, while it stands at a wait for the other queue (what was
    /// sent to it before the wait has run, the other has not reached the
    /// wait's value): since when.
    held: [Option<std::time::Instant>; 2],
    /// While both have something sent and not run and neither stands at a
    /// wait for the other: since when.
    both: Option<std::time::Instant>,
}

/// After a change of a queue's idle or held time: starts or ends the
/// stretch in which both queues run something ([`ClockState::both`]).
fn clock_both(state: &mut ClockState) {
    let on = (0..2).all(|q| state.idle[q].is_none() && state.held[q].is_none());
    if on {
        state.both.get_or_insert_with(std::time::Instant::now);
    } else if let Some(since) = state.both.take() {
        CARD_CLOCK_US[3].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The clock's second thread for host queue `queue`: for each wait for the
/// other queue put on it, in order, notes from when the queue stands at
/// the wait (what was sent before it has run) until the other queue has
/// reached the wait's value.
fn card_clock_held(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let reached = |fence: &ID3D12Fence, value: u64| {
        // SAFETY: a plain query; the fence and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
    };
    let other = crate::queues::other(queue);
    loop {
        let (before, value) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            loop {
                if let Some(wait) = state.waits[queue].pop_front() {
                    break wait;
                }
                state = clock.waits[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        reached(&clock.fences[queue], before);
        // SAFETY: a plain query.
        if unsafe { clock.host[other].GetCompletedValue() } >= value {
            continue;
        }
        {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            state.held[queue] = Some(std::time::Instant::now());
            clock_both(&mut state);
        }
        reached(&clock.host[other], value);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(since) = state.held[queue].take() {
            CARD_CLOCK_US[4 + queue].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        clock_both(&mut state);
    }
}

// SAFETY: fences (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread for host queue `queue`: waits for the newest signal
/// sent to it and notes when the card got there with nothing newer behind
/// it.
fn card_clock_watch(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let other = crate::queues::other(queue);
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            while state.sent[queue] == seen {
                state = clock.sent[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.sent[queue]
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fences[queue].SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.sent[queue] == target && state.idle[queue].is_none() {
            let now = std::time::Instant::now();
            state.idle[queue] = Some(now);
            clock_both(&mut state);
            if state.idle[other].is_some() {
                state.none = Some((now, worked()));
            }
        }
    }
}

/// Presents sent ahead ([`late`]), since the last frame-rate line: how many
/// earlier ones the card had not finished at each, how long the swap
/// chain's `Present` took, and how long after that call the present's own
/// flight landed (the card had copied the frame to the back buffer). For
/// the question of how far the title's frames run ahead of the picture.
#[derive(Default)]
struct PresentsAhead {
    /// Presents in the air by the submission they flew as, and when their
    /// `Present` returned.
    flying: std::collections::VecDeque<(u64, std::time::Instant)>,
    presents: u64,
    /// Earlier presents in the air at a present: summed, the most.
    air: (u64, u64),
    /// `Present` calls, microseconds: summed, the longest.
    call: (u64, u64),
    /// From `Present` returning to the flight landing, microseconds:
    /// landings, summed, the longest.
    land: (u64, u64, u64),
}

static PRESENTS_AHEAD: Mutex<Option<PresentsAhead>> = Mutex::new(None);
static PRESENTS_FLYING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn presents_ahead() -> std::sync::MutexGuard<'static, Option<PresentsAhead>> {
    PRESENTS_AHEAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A present sent ahead as submission `flown`, with `air` earlier ones not
/// finished, whose `Present` took `call`.
fn present_ahead(flown: u64, air: u64, call: std::time::Duration) {
    let mut p = presents_ahead();
    let p = p.get_or_insert_with(PresentsAhead::default);
    let us = call.as_micros() as u64;
    p.presents += 1;
    p.air = (p.air.0 + air, p.air.1.max(air));
    p.call = (p.call.0 + us, p.call.1.max(us));
    p.flying.push_back((flown, std::time::Instant::now()));
    PRESENTS_FLYING.store(p.flying.len(), Ordering::Release);
}

/// Submissions up to `last` have landed: the presents among them.
fn presents_landed(last: u64) {
    if PRESENTS_FLYING.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    while let Some(&(flown, since)) = p.flying.front() {
        if flown > last {
            break;
        }
        p.flying.pop_front();
        let us = since.elapsed().as_micros() as u64;
        p.land = (p.land.0 + 1, p.land.1 + us, p.land.2.max(us));
    }
    PRESENTS_FLYING.store(p.flying.len(), Ordering::Release);
}

/// For the frame-rate line: [`PresentsAhead`].
fn presents_ahead_line() {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    if p.presents == 0 {
        return;
    }
    let n = p.presents as f64;
    tracing::debug!(
        "presents sent ahead: {} since the last line; earlier presents the card had not finished at each: {:.2} on \
         average, {} at most; the swap chain's Present call {:.2} ms on average, {:.1} ms the longest; from that call \
         to the present's flight landing {:.1} ms on average, {:.1} ms the longest ({} landed)",
        p.presents,
        p.air.0 as f64 / n,
        p.air.1,
        p.call.0 as f64 / n / 1000.0,
        p.call.1 as f64 / 1000.0,
        if p.land.0 == 0 { 0.0 } else { p.land.1 as f64 / p.land.0 as f64 / 1000.0 },
        p.land.2 as f64 / 1000.0,
        p.land.0,
    );
    (p.presents, p.air, p.call, p.land) = (0, (0, 0), (0, 0), (0, 0, 0));
}

/// Bytes of zeros in [`Host::zeros`] (`#5119`), used to zero the unzeroed
/// 64 KiB-rounded tail of placed uploaded buffer copies without allocating extra
/// upload staging memory.
pub(crate) const ZEROS_LEN: u64 = 1 << 16;

/// Splits a tail of `tail` bytes starting at `len` into `(dest_offset, bytes)`
/// pieces of at most [`ZEROS_LEN`] bytes each.
pub(crate) fn zero_pieces(len: u64, tail: u64) -> impl Iterator<Item = (u64, u64)> {
    (0..tail.div_ceil(ZEROS_LEN)).map(move |i| {
        let done = i * ZEROS_LEN;
        (len + done, (tail - done).min(ZEROS_LEN))
    })
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time. Returns the card's busy share by this count, in percent.
/// A profile capture running takes the second's figures, with the
/// submissions' milliseconds a frame (`submission`: preparing, waiting).
fn card_clock_line(frames: f64, ms: f64, submission: [f64; 2]) -> f64 {
    let clock = CARD_CLOCK_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    crate::profile::second(frames, ms, submission, clock);
    let [idle, behind, stood, both, graphics, compute] = clock;
    let busy = if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 };
    tracing::debug!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms; both host queues had \
         something of ours to run, neither standing at a wait for the other, {both:.1} ms; standing at a wait for \
         the other queue: the graphics queue {graphics:.1} ms, the compute queue {compute:.1} ms",
        busy
    );
    busy
}

/// Of the preparing: title memory copies (microseconds, bytes), since the
/// last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of one run,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second list, for its prelude or its list
/// behind, made when it first needs one, [`HostList::prelude`]); and, in
/// diagnostics builds, the bytes the process's private memory grew by while
/// lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in one run, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in one run: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (around the making of lists).
#[cfg(feature = "diagnostics")]
pub(crate) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// The process's private memory that is in the PC's physical memory (the
/// performance panel's RAM row). The private bytes are not that on
/// Windows: they count every page committed, touched or not, and whatever
/// else the system charges to the process's commit. Windows reports the
/// private working set in the longer form of the counters
/// (`PROCESS_MEMORY_COUNTERS_EX2`, Windows 10 22H2 on); a system that
/// fills only the short form leaves the field 0, or refuses the longer
/// one, and the private bytes stand in: an older Windows, and Wine, whose
/// private bytes are the anonymous memory resident or swapped out, so the
/// same thing already.
pub(crate) fn private_resident() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `PROCESS_MEMORY_COUNTERS_EX2`: `cb`, the page faults, six sizes
    /// (the working set's and the quotas'), `PagefileUsage`, its peak and
    /// `PrivateUsage`, `PrivateWorkingSetSize`, `SharedCommitUsage`.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _before: [usize; 6],
        pagefile: usize,
        _between: [usize; 2],
        private_working_set: usize,
        _shared_commit: u64,
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: our own process; the structure begins as the short form does
    // and `cb` says its whole size, which is what the call may fill.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return c.private_working_set as u64;
    }
    // The short form, which every system fills.
    c = Counters { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: as above; the short form is the structure's beginning, up
    // to the peak of `PagefileUsage`.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.pagefile as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// What the runtime prints with the diagnostics report, after the GPU side's
/// lines (`larp-hle`: the storage module's counts, the settings
/// manager's update), in the order they were added.
static ON_REPORT: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Adds to what the runtime prints with each diagnostics report.
pub fn on_report(report: fn()) {
    ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).push(report);
}

/// What the runtime prints with each report in every build, release too
/// (`larp-hle` gameinput's line).
static ON_EVERY_REPORT: OnceLock<fn()> = OnceLock::new();

/// Sets what the runtime prints with each report, in every build.
pub fn on_every_report(report: fn()) {
    let _ = ON_EVERY_REPORT.set(report);
}

/// What each of the layer's threads that does a frame's work beside the
/// title's threads calls first (`larp-hle`'s placement: binds it where
/// the title's threads run).
static ON_FRAME_THREAD: OnceLock<fn()> = OnceLock::new();

/// Sets what each of the layer's frame threads calls first.
pub fn on_frame_thread(start: fn()) {
    let _ = ON_FRAME_THREAD.set(start);
}

/// Called first by each of the layer's frame threads: the relay, its
/// helper and the lander, the memory value watcher, the shadow refresh
/// workers, the texture thread, the frame pacer. The layer's other
/// threads (pipeline compiles, writers, watchers, the window) do not call
/// it.
pub(crate) fn frame_thread() {
    if let Some(start) = ON_FRAME_THREAD.get() {
        start();
    }
}

/// What each of the layer's background bulk worker threads (pipeline compiles,
/// blob writer) calls so `larp-hle` placement can pin it to E-cores on hybrid
/// CPUs (`LARP_BULK_CORES=after_warm|1`).
static ON_BULK_THREAD: OnceLock<fn(&'static str)> = OnceLock::new();

pub fn on_bulk_thread(bind: fn(&'static str)) {
    let _ = ON_BULK_THREAD.set(bind);
}

pub(crate) fn bulk_thread(pool: &'static str) {
    if let Some(bind) = ON_BULK_THREAD.get() {
        bind(pool);
    }
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`LARP_D3D12_DEBUG=1` names
/// the command, on a D3D12 that has the layer).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    let mut removed = false;
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            removed = true;
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; no debug layer messages (LARP_D3D12_DEBUG=1, where the D3D12 has the layer; \
                 vkd3d-proton has none, and reports a fault in its own log with VKD3D_CONFIG=fault and \
                 VKD3D_DEBUG=err)",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // The card driver's dump of the fault, if Aftermath is on: written by
    // a thread of the driver's, which the end of the process would cut off.
    #[cfg(feature = "aftermath")]
    if removed {
        crate::aftermath::wait_dump();
    }
    // vkd3d-proton marks the device removed before it writes its fault
    // report (up to 5 s to see the loss, 1 s for the driver's report: its
    // `device.c`, `d3d12_device_report_fault`); ending the process at once
    // would cut the report off.
    if removed && let Some(config) = vkd3d_reports_faults() {
        tracing::error!("device removal: the process ends in 6 s, after vkd3d-proton's fault report (VKD3D_CONFIG={config})");
        std::thread::sleep(std::time::Duration::from_secs(6));
    }
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// `VKD3D_CONFIG`, if it asks vkd3d-proton for its fault report or its
/// breadcrumbs (`fault`, `breadcrumbs`, `breadcrumbs_sync`,
/// `breadcrumbs_trace`: whole names between commas or semicolons, as it
/// reads them).
fn vkd3d_reports_faults() -> Option<String> {
    let config = std::env::var("VKD3D_CONFIG").ok()?;
    config
        .split([',', ';'])
        .any(|o| o == "fault" || o == "breadcrumbs" || o == "breadcrumbs_sync" || o == "breadcrumbs_trace")
        .then_some(config)
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();
/// Fast-path cached pointer to the initialized [`Host`] (`0` = uninitialized,
/// `1` = initialization failed / `None`, otherwise `&'static Host as usize`).
static HOST_PTR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn host_cell() -> &'static OnceLock<Option<Host>> {
    &HOST
}

pub(crate) fn initialized<T>(cell: &OnceLock<Option<T>>) -> Option<&T> {
    cell.get().and_then(|o| o.as_ref())
}

/// Whether [`larp_shader::emit::ps_keep_waterfall_enabled`] defaults on:
/// only on Windows AMD GPUs without native `SV_Barycentrics` (RDNA 1 / RX 5000),
/// where `amdxc64.dll` hangs (`0x887A0006`) on pixel-shader
/// `createHandleFromHeap(..., nonUniform=true)` feeding implicit-LOD samples (`#5437`).
pub(crate) fn ps_keep_waterfall_default_for(
    is_amd: bool,
    wine: bool,
    missing_barycentrics: bool,
) -> bool {
    is_amd && !wine && missing_barycentrics
}

/// Whether the device supports `SV_Barycentrics`
/// (`D3D12_OPTIONS3.BarycentricsSupported`), `None` if the query fails.
pub(crate) fn barycentrics_supported(device: &ID3D12Device) -> Option<bool> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS3, D3D12_FEATURE_DATA_D3D12_OPTIONS3,
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS3,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    asked.is_ok().then_some(options.BarycentricsSupported.as_bool())
}

/// Fast check for whether the host GPU is initialized and available without
/// touching `OnceLock` state or returning `&Host`.
#[inline(always)]
pub(crate) fn host_is_ready() -> bool {
    let p = HOST_PTR.load(Ordering::Relaxed);
    if p > 1 {
        return true;
    }
    if p == 1 {
        return false;
    }
    host_init().is_some()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
#[inline(always)]
pub(crate) fn host() -> Option<&'static Host> {
    let p = HOST_PTR.load(Ordering::Acquire);
    if p > 1 {
        // SAFETY: `HOST_PTR` is published with `Release` only after `HOST`
        // holds `Some(Host)` for `'static`.
        return Some(unsafe { &*(p as *const Host) });
    }
    if p == 1 {
        return None;
    }
    host_init()
}

#[cold]
#[inline(never)]
fn host_init() -> Option<&'static Host> {
    let res = HOST
        .get_or_init(|| match create() {
            Ok(host) => Some(host),
            Err(e) => {
                tracing::error!(error = %e, "host device: no D3D12 device; command lists will not run");
                None
            }
        })
        .as_ref();
    HOST_PTR.store(res.map_or(1, |h| std::ptr::from_ref(h) as usize), Ordering::Release);
    if let Some(host) = res {
        static HEAPS_BOOT_WARM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !HEAPS_BOOT_WARM.load(Ordering::Relaxed) && !HEAPS_BOOT_WARM.swap(true, Ordering::AcqRel) {
            crate::heaps::prewarm_boot();
            // Prewarm 4 closed COPY + 4 closed DIRECT small command lists so burst
            // copy/readback submissions never stall mid-frame creating fresh lists.
            let mut pre = Vec::with_capacity(4);
            for _ in 0..4 {
                if let Some(list) = host.closed_list(crate::allocators::COPY) {
                    pre.push(list);
                }
            }
            if !pre.is_empty() {
                READY_COPY_LISTS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(pre);
            }
            let mut pre_small = Vec::with_capacity(4);
            for _ in 0..4 {
                if let Some(list) = host.closed_list(crate::allocators::DIRECT)
                    && let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>()
                {
                    pre_small.push(SmallCmd { list, list7 });
                }
            }
            if !pre_small.is_empty() {
                READY_SMALL_LISTS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(pre_small);
            }
        }
    }
    res
}

/// Native driver blob compatibility for the adapter selected by D3D12.
pub(crate) fn windows_pipeline_identity(adapter: &IDXGIAdapter3, pix: bool) -> Option<WindowsIdentity> {
    // SAFETY: the live adapter fills a descriptor with value fields.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    // The LUID addresses this adapter in the current boot. Windows returns a
    // device interface path, which identifies the instance across boots.
    let mut name = DISPLAYCONFIG_ADAPTER_NAME {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
            size: size_of::<DISPLAYCONFIG_ADAPTER_NAME>() as u32,
            adapterId: desc.AdapterLuid,
            id: 0,
        },
        ..Default::default()
    };
    // SAFETY: the header starts a writable packet of its declared size.
    let status = unsafe { DisplayConfigGetDeviceInfo((&raw mut name).cast()) };
    if status != 0 {
        tracing::debug!(status, "host adapter: no display device interface path");
        return None;
    }
    // SAFETY: DXGI accepts this IID to report the selected adapter's driver
    // package version, shared by its D3D9, D3D11 and D3D12 UMDs since WDDM 2.3.
    let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .inspect_err(|error| tracing::debug!(%error, "host adapter: no driver package version"))
        .ok()? as u64;
    adapter_identity(&desc, &name.adapterDevicePath, driver, pix)
}

fn adapter_identity(desc: &DXGI_ADAPTER_DESC1, name: &[u16], driver: u64, pix: bool) -> Option<WindowsIdentity> {
    if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32 != 0
        || desc.VendorId == 0
        || desc.DeviceId == 0
        || driver == 0
    {
        return None;
    }
    let end = name.iter().position(|&unit| unit == 0).filter(|&end| end != 0)?;
    let mut hash = blake3::Hasher::new();
    for id in [desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision] {
        hash.update(&id.to_le_bytes());
    }
    for &unit in &name[..end] {
        let unit = u8::try_from(unit).map_or(unit, |ascii| u16::from(ascii.to_ascii_lowercase()));
        hash.update(&unit.to_le_bytes());
    }
    Some(WindowsIdentity { adapter: *hash.finalize().as_bytes(), driver, pix, sdk: 0 })
}

#[cfg(test)]
#[test]
fn windows_pipeline_identity_uses_device_instance_across_luid_changes() {
    let mut desc = DXGI_ADAPTER_DESC1 { VendorId: 1, DeviceId: 2, ..Default::default() };
    let a = adapter_identity(&desc, &[65, 0], 1, false).unwrap();
    desc.AdapterLuid.LowPart = 3;
    desc.AdapterLuid.HighPart = 4;
    let restarted = adapter_identity(&desc, &[65, 0], 1, false).unwrap();
    let recased = adapter_identity(&desc, &[97, 0], 1, false).unwrap();
    let other_adapter = adapter_identity(&desc, &[66, 0], 1, false).unwrap();
    assert_eq!(a.adapter, restarted.adapter);
    assert_eq!(a.adapter, recased.adapter);
    assert_ne!(a.adapter, other_adapter.adapter);
    assert!(adapter_identity(&desc, &[0], 1, false).is_none());
    assert!(adapter_identity(&desc, &[65], 1, false).is_none());
    assert!(adapter_identity(&desc, &[65, 0], 0, false).is_none());
}

fn create() -> windows::core::Result<Host> {
    // Before any D3D12 call: preview runtime for SM 6.10 position fetch (`LARP_RT_POSITION_FETCH=1`).
    crate::posfetch::before_device();
    // Before the device: vkd3d-proton reads its options when it is made.
    crate::pipeline::prepare_host();
    // And PIX's capture libraries hook its making.
    crate::pix::load();
    // And NVIDIA's Aftermath takes no device made before it was enabled.
    #[cfg(feature = "aftermath")]
    crate::aftermath::enable();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer under its switch, in every build: a fault that
        // shows only at a release build's frame times is looked for there.
        let debug = std::env::var_os("LARP_D3D12_DEBUG").is_some();
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "D3D12 debug layer: not available (LARP_D3D12_DEBUG)"),
            }
            // GPU-based validation (`LARP_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("LARP_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::debug!("D3D12 debug layer: GPU-based validation on (LARP_D3D12_GBV)");
            }
        }
        // Device-removed data (the command that faulted, the faulting
        // address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!("device-removed data on (LARP_D3D12_DRED): breadcrumbs and page faults");
            } else {
                tracing::warn!("device-removed data asked (LARP_D3D12_DRED) but this D3D12 gave no settings for it");
            }
        }
        // Skodar (`LARP_FRAME_GENERATOR=skodar`): Streamline loaded before the
        // device only when opted in; not chosen, nothing of it is loaded or run.
        crate::skodar::init();
        // Streamline, only on explicit opt-in (`LARP_FG_BACKEND=streamline`):
        // loaded before the device. Unset, nothing of it is loaded or run.
        if crate::slfg::backend_streamline() {
            crate::slfg::init();
        }
        let native = !on_wine();
        // PIX can also launch this process with the GPU capturer already loaded.
        let pix = native
            && (crate::pix::capturing() || GetModuleHandleW(w!("WinPixGpuCapturer.dll")).is_ok());
        // The default card, or a discrete one where the default cannot run
        // the host or is integrated (`LARP_D3D12_ADAPTER` names another).
        let device = host_device()?;
        // The card's maker, capabilities, and wave size, before any translation.
        crate::vendor::at_device(&device);
        // Switch off D3D12's background shader re-compilation threads unless opted in.
        crate::background::at_device(&device);
        // Shader Model 6.10 triangle position fetch probe (preview or GA).
        crate::posfetch::after_device(&device);
        // Before Streamline, built-in passes, or title pipelines create static samplers.
        crate::pipeline::samplers::prime(&device);
        crate::tdr::log();
        #[cfg(feature = "aftermath")]
        crate::aftermath::initialize(&device);
        let dynamic_depth_bias = enhanced_barriers(&device)?;
        tracing::info!(dynamic_depth_bias, "host shadow pipelines");
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // With Streamline's frame generation (Skodar or `slfg`) the direct queue
        // is made through its device proxy (the native queue behind it is ours to submit on).
        let queue: ID3D12CommandQueue = match crate::skodar::device_made(&device).or_else(|| crate::slfg::device_made(&device)) {
            Some(queue) => queue,
            None => device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?,
        };
        let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::compute_type(),
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let stream_copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let stream_copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let tiles_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        if native {
            let sdk = device.cast::<ID3D12DeviceConfiguration>().map_or(0, |c| c.GetDesc().SDKVersion);
            set_windows_identity(
                adapter
                    .as_ref()
                    .and_then(|adapter| windows_pipeline_identity(adapter, pix))
                    .map(|identity| WindowsIdentity { sdk, ..identity }),
            );
        }
        let neutral = OnceLock::new();
        match make_neutral_texture(&device, &queue) {
            Ok(tex) => {
                let _ = neutral.set(tex);
            }
            Err(e) => {
                tracing::warn!(error = %e, "host device: neutral stand-in texture not made");
            }
        }
        tracing::info!("host device: D3D12 device made");
        Ok(Host {
            dynamic_depth_bias,
            device,
            queues: [queue, compute],
            fences: [fence, compute_fence],
            submitted: Mutex::new([0; 2]),
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            ordered: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            sends_made: std::sync::atomic::AtomicBool::new(false),
            sends_at: std::sync::atomic::AtomicU64::new(0),
            copy_queue,
            copy_fence,
            copy_sent: std::sync::atomic::AtomicU64::new(0),
            copy_waited: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            stream_copy_queue,
            stream_copy_fence,
            stream_copy_sent: std::sync::atomic::AtomicU64::new(0),
            stream_copy_waited: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            stream_tiles_waited: std::sync::atomic::AtomicU64::new(0),
            tiles_fence,
            tiles_sent: std::sync::atomic::AtomicU64::new(0),
            tiles_waited: std::sync::atomic::AtomicU64::new(0),
            event,
            rtv_size,
            messages,
            presenter: Mutex::new(None),
            adapter,
            neutral,
            neutral_init: Mutex::new(()),
        })
    }
}

/// Whether the adapter named `name`, at index `index` of DXGI's list, is the
/// one `asked` names (`LARP_D3D12_ADAPTER`): its index as a number, else a
/// part of its name in any case.
fn adapter_named(asked: &str, index: u32, name: &str) -> bool {
    match asked.parse::<u32>() {
        Ok(wanted) => wanted == index,
        Err(_) => !asked.is_empty() && name.to_lowercase().contains(&asked.to_lowercase()),
    }
}

/// Of a card: whether it has shader model 6.6 (the translations' floor),
/// and whether it shares the PC's memory (an integrated GPU). `None` if the
/// device cannot be asked.
fn device_traits(device: &ID3D12Device) -> Option<(bool, bool)> {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: feature structures of the asked kinds and sizes.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
            .ok()?;
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_ARCHITECTURE,
                (&raw mut arch).cast(),
                size_of_val(&arch) as u32,
            )
            .ok()?;
    }
    Some((
        model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0,
        arch.UMA.as_bool(),
    ))
}

/// The card the host runs on: `LARP_D3D12_ADAPTER` names one by index or
/// substring; when unset, uses the system default unless it lacks SM 6.6 or
/// is integrated (e.g. Intel iGPU on a hybrid laptop), in which case it
/// selects the first discrete SM 6.6 card in DXGI high-performance order.
fn host_device() -> windows::core::Result<ID3D12Device> {
    let make = |adapter: Option<&IDXGIAdapter1>| -> windows::core::Result<ID3D12Device> {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation.
        unsafe {
            match adapter {
                Some(adapter) => D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?,
                None => D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?,
            }
        }
        device.ok_or_else(windows::core::Error::empty)
    };
    let software = |d: &DXGI_ADAPTER_DESC1| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0;
    let name_of = |d: &DXGI_ADAPTER_DESC1| {
        String::from_utf16_lossy(&d.Description)
            .trim_end_matches('\0')
            .to_owned()
    };
    // SAFETY: plain factory creation.
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }.ok();
    let asked = std::env::var("LARP_D3D12_ADAPTER").unwrap_or_default();
    let asked = asked.trim();
    if !asked.is_empty()
        && let Some(factory) = &factory
    {
        for index in 0.. {
            // SAFETY: plain adapter queries.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            // SAFETY: as above.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            if !software(&desc) && adapter_named(asked, index, &name_of(&desc)) {
                tracing::info!(
                    index,
                    adapter = %name_of(&desc),
                    "host card: chosen by LARP_D3D12_ADAPTER"
                );
                return make(Some(&adapter));
            }
        }
        tracing::warn!(
            asked,
            "host card: LARP_D3D12_ADAPTER names no card; the default one is used"
        );
    }
    let default = make(None)?;
    // SAFETY: a plain query of a live device.
    let taken = unsafe { default.GetAdapterLuid() };
    let named = |luid: windows::Win32::Foundation::LUID| -> String {
        let Some(factory) = &factory else {
            return String::new();
        };
        // SAFETY: plain adapter queries.
        unsafe {
            factory
                .EnumAdapterByLuid::<IDXGIAdapter1>(luid)
                .and_then(|a| a.GetDesc1())
        }
        .map(|d| name_of(&d))
        .unwrap_or_default()
    };
    let Some((capable, integrated)) = device_traits(&default) else {
        return Ok(default);
    };
    if capable && !integrated {
        tracing::info!(adapter = %named(taken), "host card: the default one");
        return Ok(default);
    }
    if let Some(factory) = &factory {
        for index in 0.. {
            // SAFETY: plain adapter queries.
            let listed = unsafe {
                factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    index,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            };
            let Ok(adapter) = listed else { break };
            // SAFETY: as above.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                continue;
            };
            let same =
                desc.AdapterLuid.LowPart == taken.LowPart && desc.AdapterLuid.HighPart == taken.HighPart;
            if software(&desc) || same {
                continue;
            }
            let Ok(device) = make(Some(&adapter)) else {
                continue;
            };
            if device_traits(&device).is_some_and(|(capable, integrated)| capable && !integrated) {
                tracing::info!(
                    adapter = %name_of(&desc),
                    default = %named(taken),
                    default_capable = capable,
                    default_integrated = integrated,
                    "host card: a discrete card with shader model 6.6 in place of the default one (LARP_D3D12_ADAPTER names another)"
                );
                return Ok(device);
            }
        }
    }
    tracing::info!(
        adapter = %named(taken),
        capable,
        integrated,
        "host card: the default one; no discrete card with shader model 6.6 found"
    );
    Ok(default)
}

#[cfg(test)]
mod adapter_tests {
    #[test]
    fn an_asked_adapter_is_found_by_index_or_name() {
        use super::adapter_named;
        let discrete = "NVIDIA GeForce RTX 4060 Laptop GPU";
        let igpu = "Intel(R) UHD Graphics";
        assert!(adapter_named("1", 1, discrete));
        assert!(!adapter_named("1", 0, igpu));
        assert!(adapter_named("rtx", 1, discrete));
        assert!(!adapter_named("rtx", 0, igpu));
        assert!(adapter_named("intel", 0, igpu));
        assert!(!adapter_named("", 0, igpu));
    }
}

/// What the host device must have for the layer's barriers: D3D12 enhanced
/// barriers (`D3D12_OPTIONS12.EnhancedBarriersSupported`), and its lists as
/// `ID3D12GraphicsCommandList7`, whose `Barrier` records them. The title's
/// barrier groups and the layer's own waits go to the host as enhanced
/// barriers (`crate::barriers`), and a title texture's host texture is
/// made in the layout the title names, which `ID3D12Device10` takes. The
/// error names the missing one; a device without it is no host device.
fn enhanced_barriers(device: &ID3D12Device) -> windows::core::Result<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: writes `options` of the given size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut options).cast(), size_of_val(&options) as u32)
            .is_ok()
    };
    if !ok || !options.EnhancedBarriersSupported.as_bool() {
        return Err(windows::core::Error::new(
            DXGI_ERROR_UNSUPPORTED,
            "the host device has no D3D12 enhanced barriers (D3D12_OPTIONS12.EnhancedBarriersSupported), which \
             the layer requires",
        ));
    }
    device.cast::<ID3D12Device10>().map_err(|e| {
        windows::core::Error::new(
            e.code(),
            "the host device is no ID3D12Device10 (D3D12 enhanced barriers: a texture made in a layout), which the \
             layer requires",
        )
    })?;
    let list = crate::allocators::closed_list(crate::allocators::DIRECT, device)?;
    list.cast::<ID3D12GraphicsCommandList7>().map_err(|e| {
        windows::core::Error::new(
            e.code(),
            "the host device's command lists are no ID3D12GraphicsCommandList7 (D3D12 enhanced barriers), \
             which the layer requires",
        )
    })?;
    let mut options16 = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    // SAFETY: writes `options16` of the given size.
    let dynamic_bias = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS16,
                (&raw mut options16).cast(),
                size_of_val(&options16) as u32,
            )
            .is_ok()
    } && options16.DynamicDepthBiasSupported.as_bool()
        && list.cast::<ID3D12GraphicsCommandList9>().is_ok();
    Ok(dynamic_bias)
}

/// Places of a list's lock-free generation-tagged `held_lately` / `kept_lately`
/// caches (power of two, 128 sets x 4 ways = 512 slots = 4 KiB). Generation-tagging
/// the unused upper 16 bits of x64 user-mode pointers makes list reset O(1) (0
/// zeroing loops) while eliminating the 74.6% capacity-eviction miss rate of 128 slots.
const HELD_LATELY: usize = 512;
/// Ring slots of interned `u32` pipeline name IDs stored lock-free on each `HostList`
/// (power of two; 64 x 4 B = 256 B, zero `Mutex`, zero `Vec`, zero `Arc` refcount bouncing).
const PIPE_RING: usize = 64;
/// Places of a list's lock-free generation-tagged `uses_read_lately` cache (128 sets x 4 ways).
const USES_LATELY: usize = HELD_LATELY;

#[inline(always)]
fn lately_tag(key: usize, epoch: u16) -> Option<usize> {
    if (key >> 48) == 0 && epoch != 0 {
        Some(key | ((epoch as usize) << 48))
    } else {
        None
    }
}

#[inline]
fn lately_slot_for<const N: usize>(ptr: usize) -> usize {
    const { assert!(N.is_power_of_two() && N >= 4) };
    let mut x = (ptr as u64) >> 4;
    x ^= x >> 5;
    (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - N.trailing_zeros())) as usize
}

#[inline]
fn lately_slot(ptr: usize) -> usize {
    lately_slot_for::<HELD_LATELY>(ptr)
}

/// 4-way set-associative lookup on an aligned 4-slot set (32 B, half cache line)
/// in a `*_lately` cache (32 sets x 4 ways in the same 128-slot 1 KiB footprint).
#[inline(always)]
fn lately_has<const N: usize>(cache: &[std::sync::atomic::AtomicUsize; N], slot: usize, key: usize) -> bool {
    let p = slot & !3;
    cache[p].load(Ordering::Relaxed) == key
        || cache[p + 1].load(Ordering::Relaxed) == key
        || cache[p + 2].load(Ordering::Relaxed) == key
        || cache[p + 3].load(Ordering::Relaxed) == key
}

/// 4-way MRU insert into a `*_lately` cache set.
#[inline(always)]
fn lately_put<const N: usize>(cache: &[std::sync::atomic::AtomicUsize; N], slot: usize, key: usize) {
    let p = slot & !3;
    let a = cache[p].load(Ordering::Relaxed);
    if a == key {
        return;
    }
    let b = cache[p + 1].load(Ordering::Relaxed);
    let c = cache[p + 2].load(Ordering::Relaxed);
    cache[p + 3].store(c, Ordering::Relaxed);
    cache[p + 2].store(b, Ordering::Relaxed);
    cache[p + 1].store(a, Ordering::Relaxed);
    cache[p].store(key, Ordering::Relaxed);
}

/// Evicts `key` from all 4 ways of its `*_lately` cache set.
#[inline(always)]
fn lately_evict<const N: usize>(cache: &[std::sync::atomic::AtomicUsize; N], slot: usize, key: usize) {
    let p = slot & !3;
    for i in 0..4 {
        if cache[p + i].load(Ordering::Relaxed) == key {
            cache[p + i].store(0, Ordering::Relaxed);
        }
    }
}

/// Evicts both `key` (read-only) and `key | 1` (UAV write) from all 4 ways of `uses_read_lately`.
#[inline(always)]
fn lately_evict_both<const N: usize>(cache: &[std::sync::atomic::AtomicUsize; N], slot: usize, key: usize) {
    let p = slot & !3;
    let uav = key | 1;
    for i in 0..4 {
        let v = cache[p + i].load(Ordering::Relaxed);
        if v == key || v == uav {
            cache[p + i].store(0, Ordering::Relaxed);
        }
    }
}

/// Lightweight non-poisoning mutex backed by an inline 3-state `AtomicU32` futex
/// (`WaitOnAddress` / `WakeByAddressSingle`): uncontended lock/unlock avoids both
/// `ntdll!AcquireSRWLockExclusive` DLL calls and `std::sync::poison::map_result`.
struct FastMutex<T> {
    state: std::sync::atomic::AtomicU32,
    data: std::cell::UnsafeCell<T>,
}

// SAFETY: `FastMutex` enforces mutual exclusion before exposing `&mut T`.
unsafe impl<T: Send> Send for FastMutex<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for FastMutex<T> {}

impl<T: Default> Default for FastMutex<T> {
    fn default() -> Self {
        Self {
            state: std::sync::atomic::AtomicU32::new(0),
            data: std::cell::UnsafeCell::new(T::default()),
        }
    }
}

struct FastMutexGuard<'a, T> {
    lock: &'a FastMutex<T>,
}

impl<T> std::ops::Deref for FastMutexGuard<'_, T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: mutual exclusion held for `'a`.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> std::ops::DerefMut for FastMutexGuard<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: mutual exclusion held for `'a`.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> Drop for FastMutexGuard<'_, T> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.lock.state.swap(0, Ordering::AcqRel) == 2 {
            self.lock.wake_slow();
        }
    }
}

impl<T> FastMutex<T> {
    #[inline(always)]
    fn lock(&self) -> FastMutexGuard<'_, T> {
        if self
            .state
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            self.lock_slow();
        }
        FastMutexGuard { lock: self }
    }

    #[inline(always)]
    fn get_mut(&mut self) -> &mut T {
        self.data.get_mut()
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(&self) {
        let mut spins = 0u32;
        loop {
            let mut s = self.state.load(Ordering::Relaxed);
            if s == 0 {
                if self
                    .state
                    .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return;
                }
                continue;
            }
            if spins < 8 {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            if s != 2 {
                match self.state.compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => s = 2,
                    Err(0) => {
                        if self.state.compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                            return;
                        }
                        continue;
                    }
                    Err(v) => s = v,
                }
            }
            if s == 2 {
                let expected: u32 = 2;
                // SAFETY: aligned live 4-byte futex word.
                unsafe {
                    let _ = crate::fence::wait_on_address(
                        (&self.state as *const std::sync::atomic::AtomicU32).cast(),
                        (&expected as *const u32).cast(),
                        4,
                        u32::MAX,
                    );
                }
            }
            if self.state.swap(2, Ordering::Acquire) == 0 {
                return;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn wake_slow(&self) {
        crate::fence::wake_address_single((&self.state as *const std::sync::atomic::AtomicU32).cast());
    }
}

/// V2 Loop 1 (`LARP_UAV_USES_FAST`, default ON; `0`/`off`/`false` disables):
/// lock-free `uses_read_lately` UAV fast path (`key | 1`) + `copyback_tracked` gating
/// of `deferred.wrote` inserts on `HostList::uses`.
#[inline]
fn uav_uses_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_UAV_USES_FAST")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        tracing::info!(on, "host: lock-free UAV texture uses fast path & copyback-gated wrote tracking (LARP_UAV_USES_FAST)");
        on
    })
}

/// Global interner of pipeline shader-name strings (1-based `u32` IDs; `0` = none).
/// Populated once per unique pipeline at creation time so `HostList::used_pipeline`
/// records a plain `u32` lock-free with zero `Mutex`, zero `Arc::clone`/`Arc::drop`,
/// and zero cross-core cache-line bouncing across recording threads.
struct PipeNameTable {
    names: Vec<String>,
    by_str: FastMap<String, u32>,
}

static PIPE_NAME_TABLE: std::sync::RwLock<Option<PipeNameTable>> = std::sync::RwLock::new(None);

/// Interns `name` once at pipeline creation and returns a stable non-zero `u32` ID.
pub(crate) fn intern_pipe_name(name: &str) -> u32 {
    {
        let guard = PIPE_NAME_TABLE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(table) = guard.as_ref()
            && let Some(&id) = table.by_str.get(name)
        {
            return id;
        }
    }
    let mut guard = PIPE_NAME_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let table = guard.get_or_insert_with(|| PipeNameTable {
        names: Vec::new(),
        by_str: FastMap::default(),
    });
    if let Some(&id) = table.by_str.get(name) {
        return id;
    }
    let id = (table.names.len() + 1) as u32;
    let owned = name.to_owned();
    table.names.push(owned.clone());
    table.by_str.insert(owned, id);
    id
}

/// Cold-path lookup of interned pipeline names for slow-submission / DRED reports.
fn resolve_pipe_names(ids: &[u32]) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let guard = PIPE_NAME_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let Some(table) = guard.as_ref() else {
        return out;
    };
    for &id in ids {
        if let Some(idx) = id.checked_sub(1)
            && let Some(s) = table.names.get(idx as usize)
        {
            out.insert(s.clone());
        }
    }
    out
}

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
/// `HostList::pass_state` codes returned by [`HostList::take_pass_state`].
pub(crate) const PASS_STATE_NONE: u8 = 0;
pub(crate) const PASS_STATE_FULL: u8 = 1;
pub(crate) const PASS_STATE_KEEP_HEAPS: u8 = 2;

/// Dynamic view-heap slots borrowed by `record_plane_pass` on a `HostList`;
/// returned automatically when the list is cleared, released, or dropped.
#[derive(Default)]
struct PlaneSlots(Vec<(usize, u32, u32)>);

impl PlaneSlots {
    fn clear(&mut self) {
        for (heap, first, n) in self.0.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl Drop for PlaneSlots {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Default ON (`LARP_TWIN_SAME_HEAP=0` disables): allocate `record_plane_pass`
/// SRVs in the list's already-bound title view heap so `twin_out` never calls
/// `SetDescriptorHeaps` (eliminating two full GPU pipeline flushes per pass).
#[inline]
fn twin_same_heap_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_TWIN_SAME_HEAP").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "depth twins: reuse bound view heap for plane pass (LARP_TWIN_SAME_HEAP)");
        on
    })
}

/// Default ON (`LARP_SKIP_IDLE_TOUCH=0` disables): skip building `Touch` maps
/// for graphics submissions when the async compute queue has zero flights in
/// flight and has been idle for >8 frames.
#[inline]
fn skip_idle_touch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_SKIP_IDLE_TOUCH").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "submissions: skip Touch::of on graphics when compute queue is idle (LARP_SKIP_IDLE_TOUCH)");
        on
    })
}

/// Default ON (`LARP_COMPUTE_CARD_CHECK=0` disables): record `card.check`
/// compare/fetch compute shaders onto a `COMPUTE` command list for compute
/// submissions so `execute_split` never bounces `COMPUTE -> GRAPHICS -> COMPUTE`.
#[inline]
fn compute_card_check_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_COMPUTE_CARD_CHECK").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "submissions: compute-typed card.check lists (LARP_COMPUTE_CARD_CHECK)");
        on
    })
}

/// Default ON (`LARP_FAST_PRESENT_SUBMIT=0` disables): submit the back-buffer
/// present copy list directly on `GRAPHICS` via [`Host::execute_present_copy`]
/// instead of running full `Host::submit` preparation.
#[inline]
fn fast_present_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_FAST_PRESENT_SUBMIT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off")
        })
    })
}

pub(crate) struct HostList {
    pub(crate) list: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    pub(crate) list7: ID3D12GraphicsCommandList7,
    /// The same list as `ID3D12GraphicsCommandList9`, for dynamic depth bias
    /// (`RSSetDepthBias`).
    pub(crate) list9: Option<ID3D12GraphicsCommandList9>,
    /// Allocator/command-list kind (`crate::allocators::{DIRECT, COMPUTE}`).
    alloc_kind: usize,
    /// `LARP_RT_BUILD_QUEUE=compute`: BLAS build launches and/or wait attached before this list.
    rt_boundary: Mutex<crate::rt::buildq::Boundary>,
    /// Lock-free mirror of `rt_boundary.wait`: lets `list::with_state` check
    /// `rt_waits_before()` without acquiring `rt_boundary`'s `SRWLOCK` on every draw.
    has_rt_wait: std::sync::atomic::AtomicBool,
    /// Lock-free mirror of `!rt_boundary.is_empty()`: lets submit/reset skip
    /// `rt_boundary.lock()` on the >99% of lists that have no RT boundary.
    has_rt_boundary: std::sync::atomic::AtomicBool,
    /// Work for submission time, in recorded order.
    deferred: FastMutex<Deferred>,
    /// Generation stamped into upper 16 bits of `held_lately` / `kept_lately` /
    /// `uses_read_lately` entries: bumped in O(1) on list reset (only zeroing
    /// the arrays on `u16` wrap every 65,535 resets).
    lately_gen: std::sync::atomic::AtomicU16,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no lock. Written with `deferred` locked, and
    /// invalidated with it ([`HostList::clear`]), so a copy found here is held.
    held_lately: [std::sync::atomic::AtomicUsize; HELD_LATELY],
    /// COM interface pointers already kept in `Deferred::kept_ids`: a hit in
    /// `HostList::keep` returns without locking `deferred`.
    kept_lately: [std::sync::atomic::AtomicUsize; HELD_LATELY],
    /// Lock-free ring of interned pipeline name IDs bound by this list (for cold
    /// slow-submission / DRED reports; zero `Mutex`, zero `Vec`, zero `Arc` traffic).
    pipe_ids: [std::sync::atomic::AtomicU32; PIPE_RING],
    pipe_count: std::sync::atomic::AtomicU32,
    last_pipe: std::sync::atomic::AtomicU32,
    /// Texture copy pointers whose last use in `named` is read-only (`TEXTURE_READ`,
    /// no own resting state, no copyback write): a repeat read-only `uses()` hit
    /// returns `false` without locking `named`.
    uses_read_lately: [std::sync::atomic::AtomicUsize; USES_LATELY],
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    has_scratch: std::sync::atomic::AtomicBool,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    named: Mutex<FastMap<usize, Named>>,
    has_named: std::sync::atomic::AtomicBool,
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: host copy, subresource range, host layout. Applied
    /// to the textures when the list is submitted
    /// ([`HostList::layouts_submitted`]).
    entries: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, [u32; 6], u32)>>,
    has_entries: std::sync::atomic::AtomicBool,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    away: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// True when `away` may be non-empty, so `own_back` skips locking `away`
    /// on lists that never moved an owned texture.
    has_away: std::sync::atomic::AtomicBool,
    /// True after the list has been opened for recording and not yet cleared
    /// by `clear()`, so `reset()` skips a redundant second `clear()` on lists
    /// already cleared in `release()`.
    dirty: std::sync::atomic::AtomicBool,
    /// GPU-work state since the list opened: `GPU_EMPTY`, `GPU_BARRIERS`
    /// (barrier-only title list foldable into a submission prelude), `GPU_COMMANDS`,
    /// or `GPU_TWIN_SYNCED` (last depth-twin copy is still valid).
    gpu_work: std::sync::atomic::AtomicU8,
    /// Per-list active shader stage mask (`crate::barriers::STAGE_*`), initialized
    /// to `STAGE_ALL` on creation & reset so barriers never under-sync prior lists.
    stage_state: std::sync::atomic::AtomicU8,
    /// Immediately preceding pure global barrier with zero intervening GPU
    /// commands (`last_global_valid == true`), used to elide back-to-back
    /// redundant global pipeline stalls.
    last_global_valid: std::sync::atomic::AtomicBool,
    last_global: [std::sync::atomic::AtomicU32; 4],
    /// What the last depth copy made equal when `gpu_work` is `GPU_TWIN_SYNCED`.
    synced_twin: Mutex<Option<TwinSync>>,
    has_synced_twin: std::sync::atomic::AtomicBool,
    /// Title barriers recorded while the list is still foldable into a prelude.
    barrier_batches: Mutex<crate::barriers::BarrierArena>,
    has_barriers: std::sync::atomic::AtomicBool,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    twins: Mutex<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    has_twins: std::sync::atomic::AtomicBool,
    has_card_reads: std::sync::atomic::AtomicBool,
    has_card_constants: std::sync::atomic::AtomicBool,
    has_notes: std::sync::atomic::AtomicBool,
    /// Presence flags skipping empty `Mutex` acquisitions in `Host::submit`,
    /// `Touch::of`, `flight_effects`, `declared_writes`, `closed_ranges`, and `read_backs`.
    has_card_declared: std::sync::atomic::AtomicBool,
    has_card_closed: std::sync::atomic::AtomicBool,
    has_card_fills: std::sync::atomic::AtomicBool,
    has_open_uses: std::sync::atomic::AtomicBool,
    has_writes: std::sync::atomic::AtomicBool,
    has_backs: std::sync::atomic::AtomicBool,
    /// Atomic mirrors of `leases[LEASE_LIST].is_some()` and `Deferred` fast-path flags
    /// so `Host::submit`, `prepare_close`, `declared_writes`, and `stage_memory_directories`
    /// skip locking `leases` and `deferred` on empty/unflagged lists.
    list_open: std::sync::atomic::AtomicBool,
    ends_at_write: std::sync::atomic::AtomicBool,
    has_budget: std::sync::atomic::AtomicBool,
    has_at_close: std::sync::atomic::AtomicBool,
    has_gpu_write: std::sync::atomic::AtomicBool,
    has_staged_dirs: std::sync::atomic::AtomicBool,
    /// Presence flags skipping empty `self.deferred()` lock acquisitions on
    /// `larp-submit` (`plan_card_order`, `blocked_by`, `stale_under_flights`,
    /// `AskOnce`, `Touch::of`, and `submit_prepare_and_run`).
    has_copies: std::sync::atomic::AtomicBool,
    has_watched_refreshes: std::sync::atomic::AtomicBool,
    has_copies_held: std::sync::atomic::AtomicBool,
    has_direct_held: std::sync::atomic::AtomicBool,
    has_held_spans: std::sync::atomic::AtomicBool,
    /// Monotonic `HeapPass` stamp required before this list may execute on the GPU
    /// (`0` if this list did not bind heap buffer tables or sync mode ran inline).
    heap_pass_stamp: std::sync::atomic::AtomicU64,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own state
    /// ([`HostList::take_pass_state`]: `PASS_STATE_FULL` or `PASS_STATE_KEEP_HEAPS`).
    pass_state: std::sync::atomic::AtomicU8,
    /// Title view heap (`This as usize`) currently bound via `SetDescriptorHeaps`
    /// on this open host list (`0` if none bound yet or invalidated by foreign pass).
    bound_view_heap: std::sync::atomic::AtomicUsize,
    has_plane_slots: std::sync::atomic::AtomicBool,
    plane_slots: Mutex<PlaneSlots>,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    uses_changed: std::sync::atomic::AtomicU64,
    texture_writes: std::sync::atomic::AtomicU64,
    /// The list that runs just before this one with the fills done on the
    /// card ([`fill_late`]), made when the list first has such fills:
    /// most lists never have one.
    prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list, its prelude and its list
    /// behind were last recorded from ([`LEASE_LIST`], [`LEASE_PRELUDE`],
    /// [`LEASE_BEHIND`]), held until that recording is done with: the list
    /// is opened again, given back ([`HostList::release`]) or dropped. The
    /// list's is `None` once given back: it holds nothing to run then.
    leases: Mutex<[Option<crate::allocators::Lease>; 3]>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// A device-local buffer constant buffer views of the list read, filled by copies on the card ([`HostList::card_constants`]):
    /// the buffer, the bytes used, and whether it is in the constant buffer
    /// state (it decays to the common state when a submission has run).
    card_constants: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    card_reads: Mutex<Vec<(usize, usize, usize)>>,
    /// Whether this list recorded ray-tracing traversal reads (`rt::structure`
    /// or `rt::heap_structures`) or acceleration-structure/positions writes
    /// (`rt::record_jobs` or `rt::copied`), for cross-queue ordering in [`Touch`].
    rt_read: std::sync::atomic::AtomicBool,
    rt_write: std::sync::atomic::AtomicBool,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    repeat: std::sync::atomic::AtomicU8,
    /// The hudless copy this list recorded (`crate::hudless`), taken at its submission.
    hudless: std::sync::atomic::AtomicU64,
    /// With [`fill_late`]: fills of this submission done on the card, in its
    /// prelude: the scratch chunk and the offset in it, the host copy and
    /// the offset in its buffer, the bytes.
    card_fills: Mutex<Vec<(ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>>,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    card_declared: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    card_closed: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    id: std::sync::atomic::AtomicU64,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    refresh_epoch: std::sync::atomic::AtomicU64,
    /// Bumped whenever a GPU command on this list may write or synchronize
    /// memory (barriers, dispatches, copies, clears, foreign passes); scopes
    /// `draw::State`'s cached zero-GS indirect argument expansion.
    indirect_epoch: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The title's occlusion queries recorded into it (`crate::query`).
    queries: crate::query::OnList,
    /// Its timestamps of the card's clock, for the profiler's zones
    /// (`crate::cardzones`).
    pub(crate) zones: crate::cardzones::OnList,
    /// The texts of the markers `note_op` and `note_program` set, in order
    /// (for device-removed data without marker texts), with the host GPU
    /// range a copy reads.
    notes: Mutex<Vec<Note>>,
    /// With `LARP_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// What `crate::barriers` keeps of the list's draws and barrier calls
    /// (`crate::barriers::Marks`).
    #[cfg(feature = "diagnostics")]
    barrier_marks: Mutex<crate::barriers::Marks>,
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Shared pre-submission command list merging `object_send`, `mips_send`,
/// `texture_drain` (non-presentq), and readback `small_and_heap_send` into ONE
/// `ID3D12GraphicsCommandList` open/close pair per late graphics submission.
struct PreBatch<'a> {
    host: &'a Host,
    number: u64,
    open: Option<Small>,
    held: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    lists: Vec<Option<ID3D12CommandList>>,
}

impl<'a> PreBatch<'a> {
    fn new(host: &'a Host, number: u64) -> Self {
        Self {
            host,
            number,
            open: None,
            held: Vec::new(),
            lists: Vec::new(),
        }
    }

    fn list(&mut self) -> &ID3D12GraphicsCommandList {
        if self.open.is_none() {
            let Some(small) = self.host.small_list() else {
                fail(format_args!("no host list for the pre-submission upload batch"));
            };
            crate::cardzones::layer_at(&small.1.list, 0, "layer: pre-submit uploads");
            self.open = Some(small);
        }
        &self.open.as_ref().unwrap().1.list
    }

    fn hold_shadows(&mut self, shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
        self.held.extend(shadows);
    }

    fn finish(mut self) -> Vec<Option<ID3D12CommandList>> {
        if let Some((lease, cmd)) = self.open.take() {
            crate::cardzones::layer_close(&cmd.list);
            // SAFETY: open pre-submit list owned exclusively by this submission.
            match unsafe { cmd.list.Close() } {
                Ok(()) => self.lists.push(Some(cmd.list.clone().into())),
                Err(e) => fail(format_args!("the pre-submission upload batch did not close ({e})")),
            }
            keep_small(self.number, (lease, cmd), self.held);
        }
        self.lists
    }
}

/// The recording at the end of a submission's final fence group.
pub(crate) enum SubmissionTail<'a> {
    CopyBack(&'a HostList, &'a ID3D12GraphicsCommandList),
    Prelude(Small),
    /// A single trailing barrier-only title list already recorded and closed on
    /// its worker. If `copyback::behind` or `card_before` needs to append
    /// trailing work, `ensure_open()` folds it into a `Small` prelude so both
    /// share ONE command list; otherwise `close()` submits `solo.list` directly.
    SoloBarrier {
        host: &'a Host,
        solo: &'a HostList,
        unique: bool,
    },
}

impl SubmissionTail<'_> {
    /// Materializes a deferred `SoloBarrier` into an open `Small` prelude when
    /// trailing work (`copyback::behind` or `card_before`) needs to append to
    /// the same command list.
    pub(crate) fn ensure_open(&mut self) {
        if let Self::SoloBarrier { host, solo, unique } = *self {
            let mut prelude = Vec::new();
            if let Some(batches) = solo.fold_barriers(true, unique) {
                queue_barriers(&mut prelude, batches);
            }
            crate::allocators::skipped();
            *self = host.open_prelude(&mut prelude);
        }
    }

    pub(crate) fn list(&self) -> &ID3D12GraphicsCommandList {
        match self {
            Self::CopyBack(_, list) => list,
            Self::Prelude((_, cmd)) => &cmd.list,
            Self::SoloBarrier { .. } => panic!("SubmissionTail::ensure_open must be called before list()"),
        }
    }

    pub(crate) fn mark(&self, name: &'static str) {
        crate::cardzones::layer(self.list(), false, name);
    }

    pub(crate) fn finish_mark(&self) {
        crate::cardzones::layer_close(self.list());
    }

    pub(crate) fn close(self, number: u64, lists: &mut Vec<Option<ID3D12CommandList>>) {
        match self {
            Self::CopyBack(owner, list) => {
                owner.close_behind(list);
                lists.push(Some((*list).clone().into()));
            }
            Self::Prelude(small) => {
                // SAFETY: this thread owns the open list and its allocator lease.
                match unsafe { small.1.list.Close() } {
                    Ok(()) => lists.push(Some(small.1.list.clone().into())),
                    Err(e) => fail(format_args!("the submission prelude did not close ({e})")),
                }
                keep_small(number, small, Vec::new());
            }
            Self::SoloBarrier { solo, .. } => {
                lists.push(Some(solo.list.clone().into()));
            }
        }
    }
}

/// The places in [`HostList::leases`].
const LEASE_LIST: usize = 0;
const LEASE_PRELUDE: usize = 1;
const LEASE_BEHIND: usize = 2;

const GPU_EMPTY: u8 = 0;
const GPU_BARRIERS: u8 = 1;
const GPU_COMMANDS: u8 = 2;
const GPU_TWIN_SYNCED: u8 = 3;

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
pub(crate) const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads.
type Note = (String, Option<(u64, u64)>);

/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

/// What a list does with a title texture ([`HostList::named`]).
struct Named {
    /// Held until the list is reset.
    _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet; and the states of the uses since that last changed,
    /// together.
    last: u32,
    seen: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    write: bool,
}

impl Named {
    fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named { _copy: copy.clone(), last: 0, seen: 0, write: false }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(crate) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
pub(crate) const PLANE_STEPS: &str = r#"
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
pub(crate) const PLANE_FLOATS: &str = r#"
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with a pass for
/// each command that writes a twin of a depth plane (a handful a frame)
/// the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    /// Lock-free fast cache for the 4 standard depth formats:
    /// [0]=(false, D32_FLOAT=40), [1]=(true, D16_UNORM=55),
    /// [2]=(false, D24_UNORM_S8_UINT=45), [3]=(false, D32_FLOAT_S8X24_UINT=20).
    fast: [OnceLock<Option<PlanePipeline>>; 4],
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                fast: [const { OnceLock::new() }; 4],
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("larp"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("shaders of ours: one did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    #[inline]
    fn fast_slot(steps: bool, format: DXGI_FORMAT) -> Option<usize> {
        match (steps, format.0) {
            (false, 40) => Some(0),
            (true, 55) => Some(1),
            (false, 45) => Some(2),
            (false, 20) => Some(3),
            _ => None,
        }
    }

    fn build_logged(steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "depth planes: no pipeline to draw one from its twin; such planes stay as they are"
                );
                None
            }
        }
    }

    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline_ref(&self, steps: bool, format: DXGI_FORMAT) -> Option<(&ID3D12RootSignature, &ID3D12PipelineState)> {
        let slot = Self::fast_slot(steps, format)?;
        self.fast[slot]
            .get_or_init(|| Self::build_logged(steps, format))
            .as_ref()
            .map(|(r, p)| (r, p))
    }

    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = Self::build_logged(steps, format);
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: `range` lives through serialization inside
        // `root_signature_from_params`; the PSO points at live data.
        unsafe {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let root = root_signature_from_params(device, &[param])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: the list records
/// nothing of the title's after it, or has the title's state set again
/// (`HostList::pass_state_left`).
/// Returns `Some(kept_heaps)` if the pass recorded at least one draw (`kept_heaps == true`
/// means it reused the list's already-bound title descriptor heap with ZERO `SetDescriptorHeaps`
/// pipeline flush; `false` means it bound `pass.views`). Returns `None` if nothing was recorded.
fn record_plane_pass(
    host_list: &HostList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
    sub: [u32; 6],
) -> Option<bool> {
    let list = &host_list.list;
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return None;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let owned_pipe;
    let (root, pipeline) = if let Some(pair) = pass.pipeline_ref(steps, format) {
        pair
    } else {
        owned_pipe = pass.pipeline(steps, format)?;
        (&owned_pipe.0, &owned_pipe.1)
    };
    let slices = u32::from(of.DepthOrArraySize);
    let mips = u32::from(of.MipLevels);
    if slices == 0 || mips == 0 {
        return None;
    }
    let whole = sub == crate::barriers::WHOLE;
    let (slice_range, mip_range) = if whole {
        (0..slices, 0..mips)
    } else if sub[1] == 0 {
        // Single subresource index; skip if it targets only the stencil plane (>= mips * slices).
        let idx = sub[0];
        if idx >= mips * slices {
            return None;
        }
        let s = idx / mips;
        let m = idx % mips;
        (s..(s + 1), m..(m + 1))
    } else {
        // Range barrier: skip if its plane range excludes plane 0 (depth).
        if sub[5] > 0 && sub[4] > 0 {
            return None;
        }
        (
            sub[2]..sub[2].saturating_add(sub[3]).min(slices),
            sub[0]..sub[0].saturating_add(sub[1]).min(mips),
        )
    };
    if slice_range.is_empty() || mip_range.is_empty() {
        return None;
    }
    let needed = (slice_range.len() * mip_range.len()) as u32;
    let bound_heap = if twin_same_heap_enabled() {
        let h = host_list.bound_view_heap.load(Ordering::Relaxed);
        if h != 0
            && let Some(hh) = crate::descriptor::heap(h as crate::object::This).host()
            && let Some(first) = hh.dynamic(needed)
        {
            host_list.plane_slots.lock().unwrap_or_else(|e| e.into_inner()).0.push((h, first, needed));
            host_list.has_plane_slots.store(true, Ordering::Relaxed);
            Some((hh, first))
        } else {
            None
        }
    } else {
        None
    };
    let kept_heaps = bound_heap.is_some();
    // Bind invariant root signature, PSO and topology once before the (slice, mip)
    // loop; skip `SetDescriptorHeaps` completely when reusing the bound title heap!
    // SAFETY: an open list; the pass's heap, root signature and pipeline live
    // for the process.
    unsafe {
        if !kept_heaps {
            list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            host_list.bound_view_heap.store(0, Ordering::Relaxed);
        }
        list.SetGraphicsRootSignature(root);
        list.SetPipelineState(pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    let mut slot_offset = 0u32;
    for slice in slice_range {
        for mip in mip_range.clone() {
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let (cpu, gpu) = if let Some((hh, first)) = bound_heap {
                let idx = first + slot_offset;
                slot_offset += 1;
                (hh.cpu(idx), hh.gpu_handle(idx))
            } else {
                let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
                (
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: pass.cpu + (slot * pass.step) as usize,
                    },
                    D3D12_GPU_DESCRIPTOR_HANDLE {
                        ptr: pass.gpu + u64::from(slot * pass.step),
                    },
                )
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                crate::shows::wrote(cpu, Some(plane), "as a pass's view of a plane");
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    Some(kept_heaps)
}

/// Records into `list` the copy of the subresources `sub` (a barrier's
/// range) of depth texture `depth` into its colour twin (`colour`) or of
/// the twin's into the depth texture, each side where a copy may read or
/// write it: textures of one size in one format family, which the host
/// copies as they are; or, for the twin of a stencil plane, that plane
/// alone and whole, through the twin's buffer.
/// The subresources of a depth plane of `mips` by `slices` that a twin
/// copy of `sub` names, clamped to the texture shape.
fn twin_copy_indices(sub: [u32; 6], mips: u32, slices: u32) -> Vec<u32> {
    let Some(count) = mips.checked_mul(slices) else {
        return Vec::new();
    };
    if sub[1] == 0 {
        return match sub[0] {
            u32::MAX => (0..count).collect(),
            index if index < count => vec![index],
            _ => Vec::new(),
        };
    }
    let mip_end = sub[0].saturating_add(sub[1]).min(mips);
    let slice_end = sub[2].saturating_add(sub[3]).min(slices);
    (sub[2]..slice_end)
        .flat_map(|slice| (sub[0]..mip_end).map(move |mip| mip + slice * mips))
        .collect()
}

fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &crate::resource::HostTexture,
    twin: &crate::resource::Twin,
    sub: [u32; 6],
    colour: bool,
) -> bool {
    let whole = sub == crate::barriers::WHOLE;
    let [mips, slices, _] = depth.shape();
    let depth = &depth.texture;
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures of one shape.
        unsafe {
            if whole {
                list.CopyResource(to, from);
            } else {
                for index in twin_copy_indices(sub, mips, slices) {
                    list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &subresource(from, index), None);
                }
            }
        }
        return true;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let rows = &twin.through_rows;
    let planes = rows.len() as u32;
    if planes == 0 {
        return false;
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
    true
}

/// Whether device-removed data is on (`LARP_D3D12_DRED`, in every
/// build): the runtime keeps each list's commands by kind and how far the
/// card came in it, and names what a faulting address lies in.
///
/// Unset, it is on for the one start after a run whose device was removed
/// without it ([`DRED_MARK`] in the pipeline cache folder, taken at the
/// start): the next removal is then reported with the card's breadcrumbs.
/// `0` keeps it off.
static DRED_ON_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cold]
#[inline(never)]
fn dred_on_init() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let mark = crate::pipeline::cache_dir().map(|d| d.join(DRED_MARK));
        let marked = mark.as_ref().is_some_and(|m| m.exists());
        let on = dred_wanted(std::env::var("LARP_D3D12_DRED").ok().as_deref(), marked);
        if on && marked && std::env::var_os("LARP_D3D12_DRED").is_none() {
            let _ = mark.as_ref().map(std::fs::remove_file);
            tracing::warn!(
                "device-removed data: on for this start, as the last run's device was removed without it \
                 (LARP_D3D12_DRED=0 keeps it off)"
            );
        }
        on
    });
    DRED_ON_CACHE.store(if on { 2 } else { 1 }, Ordering::Release);
    on
}

#[inline(always)]
pub(crate) fn dred_on() -> bool {
    match DRED_ON_CACHE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => dred_on_init(),
    }
}

/// The file whose presence turns device-removed data on for the next start ([`dred_on`]).
const DRED_MARK: &str = "dred-next-start";

/// [`dred_on`] from `LARP_D3D12_DRED` (`env`) and the mark of a removal without it.
fn dred_wanted(env: Option<&str>, marked: bool) -> bool {
    match env {
        Some("0") => false,
        Some(_) => true,
        None => marked,
    }
}

/// The device was removed with device-removed data off: on for the next start ([`dred_on`]),
/// unless `LARP_D3D12_DRED=0` keeps it off. What the report says of it.
fn dred_next_start() -> &'static str {
    if std::env::var("LARP_D3D12_DRED").as_deref() == Ok("0") {
        return "; no breadcrumbs (device-removed data off by LARP_D3D12_DRED=0)";
    }
    match crate::pipeline::cache_dir().map(|d| {
        let _ = std::fs::create_dir_all(d);
        std::fs::write(d.join(DRED_MARK), b"")
    }) {
        Some(Ok(())) => {
            "; no breadcrumbs (device-removed data was off: the next start turns it on once; LARP_D3D12_DRED=1 always)"
        }
        _ => "; no breadcrumbs (device-removed data was off: LARP_D3D12_DRED=1 turns it on)",
    }
}

#[cfg(test)]
mod dred_tests {
    #[test]
    fn device_removed_data_follows_the_switch_then_the_mark() {
        use super::dred_wanted;
        assert!(dred_wanted(Some("1"), false));
        assert!(!dred_wanted(Some("0"), true));
        assert!(dred_wanted(None, true));
        assert!(!dred_wanted(None, false));
    }
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The indirect budget the lists spent since the last frame line (a run
/// late, as [`MESH_GROUPS`]): the most one list's run spent, and the runs
/// that spent all of it (their later records ran empty).
static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the clamp noted about the records it bounded (budget words 5 and
/// 6, taken as [`MESH_GROUPS`] is): those whose counts it changed, and
/// all.
static CLAMP_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`LARP_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `LARP_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_some())
}

/// [`timing`] for the other modules.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_run() -> bool {
    timing()
}

/// The heap a host resource was made in, as the device says
/// (diagnostics): its type, and for a custom heap its memory pool (L0 the
/// PC's memory, L1 the card's) and CPU page property.
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_kind(resource: &ID3D12Resource) -> String {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a plain query of a live resource.
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_err() {
        return "heap unknown (reserved?)".into();
    }
    match heap.Type.0 {
        1 => "default".into(),
        2 => "upload (PC memory)".into(),
        3 => "readback (PC memory)".into(),
        5 => "gpu-upload (card memory)".into(),
        4 => format!(
            "custom {} cpu-page {}",
            match heap.MemoryPoolPreference.0 {
                1 => "L0 (PC memory)",
                2 => "L1 (card memory)",
                _ => "pool unknown",
            },
            match heap.CPUPageProperty.0 {
                1 => "not-available",
                2 => "write-combine",
                3 => "write-back",
                _ => "unknown",
            }
        ),
        t => format!("type {t}"),
    }
}

/// Whether host objects are named: with device-removed data on, whose
/// report names the allocations a page fault hit; with NVIDIA's Aftermath
/// on (`crate::aftermath`, a build with the `aftermath` feature), whose dump names the resource a faulting
/// address lay in, alive or destroyed; or with `LARP_NAME_OBJECTS` set
/// (in every build), for a report taken outside the program: the same dump
/// through Nsight's crash-dump monitor (under vkd3d-proton the names reach
/// the driver only with `debug_utils` in `VKD3D_CONFIG`).
/// `crate::aftermath::wanted`, in a build with the `aftermath` feature.
fn aftermath_wanted() -> bool {
    #[cfg(feature = "aftermath")]
    return crate::aftermath::wanted();
    #[cfg(not(feature = "aftermath"))]
    false
}

pub(crate) fn names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        dred_on() || aftermath_wanted() || std::env::var_os("LARP_NAME_OBJECTS").is_some()
    })
}

/// Names a host object for such a report ([`names_on`]).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if names_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// The lists' scratch memory (what draws read of constant buffer views
/// filled at submission, root views not on a 256-byte line, made
/// rectangles, replay tables) is in the card's memory, mapped for the CPU
/// to write, where the host has such heaps.
///
/// Upload memory is where vkd3d-proton chooses: in the card's memory
/// through the large BAR, within a budget of a sixteenth of the card, as
/// long as nothing was ever made in a GPU upload heap; from the first such
/// buffer on (the walks' page directory, `crate::memory`, or windows with
/// [`crate::shadow`]'s mapped windows) every upload buffer made is in the
/// PC's memory ("UPLOAD_HEAP memory will not use ReBar memory because the
/// game has allocated memory from the GPU_UPLOAD_HEAP in the past",
/// `libs/vkd3d/memory.c`), and every draw's constants are read over the
/// bus. A buffer asked for in a GPU upload heap is in the card's memory
/// whatever was made before. The CPU only writes scratch memory (fills at
/// submission, tables when recording); nothing reads it back.
///
/// Scratch chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory.
#[track_caller]
fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    if (!crate::cardmem::low_vram() || crate::cardmem::may_place(size))
        && let Some((buffer, data)) = host.card_mapped_buffer(Pool::Bind, size)
    {
        crate::made::at("card-mapped buffer", size);
        SCRATCH_ON_CARD[0].fetch_add(1, Ordering::Relaxed);
        SCRATCH_ON_CARD[1].fetch_add(size, Ordering::Relaxed);
        return Some((buffer, data, true));
    }
    host.upload_buffer(Pool::Bind, size).map(|(buffer, data)| (buffer, data, false))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data, card) = scratch_buffer(host, size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            match spare.give(chunk, size, SPARE_MOST) {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Offload excess scratch chunk COM destruction off `larp-lander` / recording threads.
    if !freed.is_empty() {
        reap_now(0, freed);
    }
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// Compute-typed compare lists for `COMPUTE` queue submissions
    /// (`LARP_COMPUTE_CARD_CHECK=1`), avoiding `execute_split` bounces.
    check_compute: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    inflight: Option<CardInflight>,
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

pub(crate) fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
                Num32BitValues: num_32bit_values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

pub(crate) fn root_param_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// Serializes and creates a root signature from `params` without relying on
/// HLSL `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
pub(crate) fn root_signature_from_params(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: `desc` points at the live `params` slice and the serialized
    // blob bytes are consumed completely before `blob` is dropped.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

pub(crate) fn card_compare_root_signature(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 6),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// [`CARD_FETCH`]'s root signature: 8 constants, the copy, the tickets'
/// table, the slots and the compare's results.
pub(crate) fn card_fetch_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 8),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        ],
    )
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, a group of 64 threads per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts
/// them): `differs` gets a dword per piece, 1 where a byte differs. The
/// constants: the first piece, where the copy starts in its piece 0, the
/// copy's buffer in bytes (a multiple of 64 KiB), the pieces, the first
/// piece's dword in `differs` in bytes, and 0 (the hashes are stored) or
/// else compared with those stored (2: and then stored). `hashes` holds
/// 16 bytes per piece: the hash of its bytes when they were last sent up
/// (or hashed whole, the first time). The offsets are widened to 16 bytes;
/// buffers are multiples of 64 KiB, and a piece flagged for a byte just
/// outside the range costs a fetch that finds nothing.
///
/// The threads take the piece's 16-byte steps in turn, 64 each, and their
/// hashes are summed. One thread per piece made 4,096 loads one after the
/// other, so a pass took milliseconds however few its pieces, and a wide
/// one left the card's load units waiting. A change in the steps of one
/// thread always changes that thread's hash; the last mixing keeps changes
/// in several threads from cancelling out in the sum.
/// Written with structured buffers of dwords, the root signature
/// [`card_compare_root_signature`]'s, a group's hashes summed by its first
/// thread from shared memory, no atomics there: the author's
/// `ByteAddressBuffer`/`Load4` form and embedded root signature are not
/// taken by Wine's own compiler (vkd3d-shader, `D3DCOMPILER_DLL=`); under Wine
/// Microsoft's is loaded. Whether Wine's takes the shared memory and
/// the group barrier is not checked. A compile failure turns copies in the
/// card's memory off (`make_card_work`).
/// shortcut: the final mixing is not one-to-one, so a change in one thread's
/// steps changes its hash before that mixing, not certainly after it.

pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// Whether the pieces a flight's compare flags come down to the PC inside
/// the flight itself: with [`late`].
///
/// With the relay the thread that lands flights fetched the flagged pieces
/// with a list of its own on the host's queue, the one the submitting
/// thread keeps filling: the fetch ran behind every flight sent meanwhile.
/// Measured on an RTX 3070 Laptop: 140.9 ms a frame of that thread waiting
/// for fetches, for 63 pieces (3.2 MB) in about five fetches, some 28 ms a
/// fetch spent queued behind newer flights; and the submitting thread
/// waited 81.7 ms a frame in "title memory read" settles for that thread.
///
/// So the compare's list does the fetch: right behind the
/// compare, [`CARD_FETCH`] copies each piece it flagged into a slot of a
/// buffer in the PC's memory ([`CardInflight`]), so when the flight's fence
/// is reached its bytes are there, and the landing merges them
/// (`Shadow::card_merge_relay`) with no list, signal or wait of its own.
/// The merge's "fetched after" is the flight's own send number
/// (`CardPlan::sent_as`): see [`Host::relay_card_back`] for why that is
/// exact and when a landing falls back to the old fetch.
///
/// One run (RTX 5090, fetching inside flights): 1,446 pieces (89 MB) a frame merged with no
/// fetch of their own, none fetched the old way, none overflowing the
/// slots; the relay's waits for fetches went from 78.8 ms a frame (in an earlier run) to
/// 0, the settles for title memory read from 77 to 44 ms a frame, the frame
/// from 255-310 ms to 210-232 ms, the picture right. What it costs where
/// nothing is flagged: one dispatch of one group per compared piece, behind
/// the compare in the same list, that writes the piece's table entry.
fn inflight_fetch() -> bool {
    late()
}

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]): 64 MiB, 1,024 slots ([`inflight_slots`]). A
/// flight whose flagged pieces find no free slot lands the old way.
const INFLIGHT_FETCH_BYTES: u64 = 64 << 20;

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`INFLIGHT_FETCH_BYTES`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes ([`CARD_COMPARE_WIDE`], before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the order the compares run, which is the
/// line's: two compares on different host queues are ordered by a wait,
/// [`meet`]; and flights land in the line's order), so two that get a
/// slot are fewer than `slots` apart and never share one. The arithmetic
/// of the shader.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
/// Written as [`CARD_COMPARE_WIDE`] is (structured buffers of dwords, the root
/// signature [`card_fetch_root_signature`]'s), not as the author's
/// `ByteAddressBuffer` form with an embedded root signature, which Wine's
/// own compiler does not take.
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
            }
        }
    }
}
"#;

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (`0`=sync, `1`=check direct,
    /// `2`=check compute), given back by `Host::card_done`.
    lists: Vec<(u8, Prelude)>,
    /// With [`late`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
}

/// What made a copy or fill step (`Step::Copy`, `Step::Fill`), for the
/// steps' counts (`crate::safecopy::steps_line`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    /// The title's buffer-region copy (`list.rs`, `copy_buffer_region`).
    CopyRegion,
    /// The title's copy of a whole buffer (`list.rs`, `copy_resource`).
    CopyResource,
    /// A constant buffer view in a descriptor table (`draw.rs`).
    FillTable,
    /// A root constant buffer view not on 256 bytes (`draw.rs`,
    /// `root_view`).
    FillRoot,
    /// A block the list handed out to the title (`draw.rs`,
    /// `upload_view`).
    FillUpload,
    /// A texture copy's source footprint in a buffer (`list.rs`).
    FillFootprint,
}

impl StepFrom {
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 6;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ALL: [StepFrom; Self::N] =
        [Self::CopyRegion, Self::CopyResource, Self::FillTable, Self::FillRoot, Self::FillUpload, Self::FillFootprint];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillUpload => "fills of upload blocks",
            Self::FillFootprint => "fills of texture copy footprints",
        }
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes, what made
    /// it): the title's buffer copies, which later refreshes must see.
    Copy(usize, usize, usize, StepFrom),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes, what made it).
    Fill(usize, usize, usize, StepFrom),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes. With who asked (diagnostics, `crate::askwhy`).
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings exactly a range (address, bytes) of a buffer's host copy up
    /// to date, copied whole from title memory with nothing asked of the
    /// guards: a root view read by the engine's size (`crate::rootsize`).
    /// The checks of submissions sent ahead ([`late`]) take it as a read of
    /// title memory, as they take a `Refresh`; it is never done on the card
    /// behind the flights ([`plan_card_order`]).
    Exact(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The objects of `kept`, by interface pointer: each is kept once
    /// however often the list's commands name it.
    kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's that the list's commands
    /// read or write, each once, by pointer ([`HostList::hold_copy`]).
    copies_held: FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
    /// Shared `Picks::cached_spans()` snapshots held alive for the list's lifetime
    /// with 1 `Arc::clone` instead of ~6,400 per-shadow clones/drops per frame.
    held_spans: Vec<std::sync::Arc<HeapPassSpans>>,
    /// True while this list holds a `HeapPassSpans` with non-empty `direct_bufobjs`
    /// that has not yet been stamped in `Host::submit` (counted in
    /// `shadow::HEAP_PASS_UNSUBMITTED`).
    heap_pass_unsubmitted: bool,
    /// What else the list's commands need alive until it has run: a DLSS
    /// feature it evaluated (`crate::dlss`).
    held: Vec<Box<dyn std::any::Any + Send>>,
    /// Staged VRAM address tables bound by this recording (DelusionUMFIX).
    staged_directories: Vec<std::sync::Arc<crate::memory::StagedDirectory>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: FastSet<(usize, usize, usize)>,
    /// Textures the list has used ([`HostList::first_use`]).
    textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// For `crate::copyback`: the textures the list moved into a write
    /// state, by resource, with their host copies.
    wrote: FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>,
    /// For `crate::copyback`: the copies into textures' readback buffers
    /// recorded behind the list's submission, counted once it has run.
    texture_backs: Vec<crate::copyback::Back>,
    /// For `crate::copyback`: the ranges of readback objects the list
    /// declared written, grouped by the copy for each generation.
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// For `crate::copyback`: the copies of readback objects recorded
    /// behind the list's submission, landed once it has run.
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The bytes of the indirect scratch buffer the clamps of this
    /// recording wrote, from its start ([`HostList::indirect_slot`]).
    indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) the list used while a write lock
    /// on them was open, each once: their bytes go up at its submission.
    open_uses: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Fills of table constant views done at the list's close instead of
    /// as steps (`crate::fillclose`).
    at_close: crate::fillclose::AtClose,
    /// Diagnostics: the constants the list reads in the heap view, and
    /// their bytes at its submission (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    heap_constants: crate::constcheck::Held,
    /// Diagnostics, with the fed heap's check: the ranges of the fed heap
    /// the list's binds read, compared at its submission with what went up
    /// (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    fed_reads: crate::heapfeed::Reads,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }
}

/// Send wrapper for COM `IUnknown` references held by a finished `HostList`
/// (`Deferred::kept`). D3D12 COM `Release()` is free-threaded, matching
/// `unsafe impl Send for HostList`.
#[derive(Default)]
struct SendKept(#[allow(dead_code)] Vec<windows::core::IUnknown>);
// SAFETY: D3D12 COM objects stored in `Deferred::kept` (pipelines, root
// signatures, descriptor heaps, resources) are free-threaded interfaces whose
// `Release()` may execute on `larp-reaper`.
unsafe impl Send for SendKept {}

/// Release-only GPU resources taken from one or more finished `HostList`s so
/// `list::recycle` (`Place::Land`) and `HostList::reset` can hand them to
/// `larp-reaper` in a single batch instead of running COM `Release()` and
/// `Shadow`/`HeapPassSpans` drops on the submit/recording threads.
#[derive(Default)]
pub(crate) struct DeferredReap {
    upload_bytes: usize,
    uploads: Vec<ID3D12Resource>,
    held: Vec<Box<dyn std::any::Any + Send>>,
    kept: SendKept,
    shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    spans: Vec<std::sync::Arc<HeapPassSpans>>,
    textures: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    leases: Vec<crate::allocators::Lease>,
    chunks: Vec<(Chunk, u64)>,
    dynamic: Vec<(usize, u32, u32)>,
    live_serials: Vec<u64>,
}

impl DeferredReap {
    pub(crate) fn is_empty(&self) -> bool {
        self.uploads.is_empty()
            && self.held.is_empty()
            && self.kept.0.is_empty()
            && self.shadows.is_empty()
            && self.spans.is_empty()
            && self.textures.is_empty()
    }

    #[inline]
    pub(crate) fn push_resource(&mut self, res: ID3D12Resource) {
        self.uploads.push(res);
    }

    #[inline]
    pub(crate) fn push_shadow(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) {
        self.shadows.push(shadow);
    }

    #[inline]
    pub(crate) fn push_texture(&mut self, texture: std::sync::Arc<crate::resource::HostTexture>) {
        self.textures.push(texture);
    }

    #[inline]
    pub(crate) fn extend_dynamic(&mut self, iter: impl IntoIterator<Item = (usize, u32, u32)>) {
        self.dynamic.extend(iter);
    }

    #[inline]
    pub(crate) fn push_live_serial(&mut self, serial: u64) {
        if serial != 0 {
            self.live_serials.push(serial);
        }
    }

    pub(crate) fn upload_bytes(&self) -> usize {
        self.upload_bytes
    }

    /// Returns batched dynamic slots, live serials, scratch chunks, and allocator
    /// leases immediately on the calling thread (one lock each, preserving
    /// `dynamic` -> `live` -> resource drop order) before offloading heavy COM/Arc drops.
    pub(crate) fn flush_recycled(&mut self) {
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_batch(&mut self.dynamic);
            self.dynamic.clear();
        }
        if !self.live_serials.is_empty() {
            crate::descriptor::stage::end_live_batch(&self.live_serials);
            self.live_serials.clear();
        }
        if !self.chunks.is_empty() {
            give_chunks(std::mem::take(&mut self.chunks));
        }
        if !self.leases.is_empty() {
            crate::allocators::drop_leases_batch(std::mem::take(&mut self.leases));
        }
    }

    pub(crate) fn flush(mut self) {
        self.flush_recycled();
        if !self.is_empty() {
            let bytes = self.upload_bytes;
            reap_now(bytes, self);
        }
    }
}

impl Deferred {
    /// What dropping it and taking a new one did, keeping the containers'
    /// capacity ([`Reuse`]): the counts of [`Drop`] first, then each field
    /// in the order of its declaration, the order they were dropped in.
    /// Appends release-only COM resources and last-ref `Arc`s into `reap` so
    /// the caller can offload them outside `self.deferred()` via `reap_now`.
    fn clear(&mut self, reap: &mut DeferredReap) {
        let Deferred {
            copies,
            uploads,
            upload_bytes,
            kept,
            kept_ids,
            copies_held,
            held_spans,
            heap_pass_unsubmitted,
            held,
            staged_directories,
            refreshed,
            textures,
            writes,
            backs,
            wrote,
            texture_backs,
            readbacks,
            readback_backs,
            budget_zeroed,
            indirect_used,
            open_uses,
            at_close,
            #[cfg(feature = "diagnostics")]
            heap_constants,
            #[cfg(feature = "diagnostics")]
            fed_reads,
        } = self;
        if !uploads.is_empty() {
            ALIVE[6].fetch_sub(uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(*upload_bytes, Ordering::Relaxed);
            reap.upload_bytes = reap.upload_bytes.saturating_add(*upload_bytes as usize);
            reap.uploads.extend(uploads.drain(..));
            uploads.reuse();
            *upload_bytes = 0;
        }
        if !held.is_empty() {
            reap.held.extend(held.drain(..));
            held.reuse();
        }
        copies.reuse();
        if !kept.is_empty() {
            reap.kept.0.extend(kept.drain(..));
            kept.reuse();
        }
        kept_ids.reuse();
        if !copies_held.is_empty() {
            for (_, shadow) in copies_held.drain() {
                shadow.note_unheld();
                if std::sync::Arc::strong_count(&shadow) == 1 {
                    reap.shadows.push(shadow);
                }
            }
            copies_held.reuse();
        }
        if *heap_pass_unsubmitted {
            *heap_pass_unsubmitted = false;
            crate::shadow::note_heap_pass_submitted();
        }
        if !held_spans.is_empty() {
            for span in held_spans.drain(..) {
                if std::sync::Arc::strong_count(&span) == 1 {
                    reap.spans.push(span);
                }
            }
            held_spans.reuse();
        }
        staged_directories.reuse();
        refreshed.reuse();
        textures.reuse();
        writes.reuse();
        if !backs.is_empty() {
            for (res, _, _) in backs.drain(..) {
                reap.uploads.push(res);
            }
            backs.reuse();
        }
        if !wrote.is_empty() {
            for (_, tex) in wrote.drain() {
                if std::sync::Arc::strong_count(&tex) == 1 {
                    reap.textures.push(tex);
                }
            }
            wrote.reuse();
        }
        texture_backs.reuse();
        readbacks.reuse();
        readback_backs.reuse();
        *budget_zeroed = false;
        *indirect_used = 0;
        open_uses.reuse();
        at_close.reuse();
        #[cfg(feature = "diagnostics")]
        heap_constants.reuse();
        #[cfg(feature = "diagnostics")]
        fed_reads.reuse();
    }
}

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again
/// (a run's profile: heap allocation 6% of the recording threads'
/// samples, with the vectors' and maps' growth among it). The bound keeps
/// one large recording from holding its memory for the run on a host list
/// that later records little (host lists move between the title's lists
/// through `crate::list`'s idle ones; rtoff1 had 887 alive), and bounds
/// what clearing a map costs (it walks the map's whole capacity). Not
/// measured: how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;
/// Cap for hash-table reuse across `HostList` resets: hash maps/sets walk their
/// full bucket table on `iter()`/`drain()`/`clear()`, so capping reuse at 8 KiB
/// (~256-512 buckets) prevents one giant list from leaving thousands of empty
/// buckets scanned on every subsequent tiny list (`-156M` `RawIterRange` scans).
const MAP_KEEP_BYTES: usize = 8 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`]
/// (or [`MAP_KEEP_BYTES`] for hash tables).
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > MAP_KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > MAP_KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        for shadow in self.copies_held.values() {
            shadow.note_unheld();
        }
        if self.heap_pass_unsubmitted {
            self.heap_pass_unsubmitted = false;
            crate::shadow::note_heap_pass_submitted();
        }
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each:
/// always but in the timing run (`LARP_GPU_TIMING`, which waits for
/// every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in one run a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// So a queue's submission is sent and joins a line of "flights"
/// ([`Flight`]); the thread goes on to the next one while the card runs.
/// A thread of its own ([`relay_worker`]) lands flights as soon as the
/// card has run them, in the order they were sent and without the
/// submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. Where the title, or our own preparing, can observe what
/// the flights do, [`Host::settle`] waits until that thread has landed
/// what is in the air. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
///    map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]); a read that runs no code of ours waits only
///    until the flights that declared that memory have landed, not for
///    everything in the air (the walls of the first room were found drawn
///    in every run with this and in fewer than half without it);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, the title wrote a page of it since it was last
///    copied, and the bytes the title changed cannot be put in beside the
///    flights' writes ([`stale_under_flights`], below);
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
///    fewer, not until there are none.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind the fence signal right after the list that ends at the
/// write (the flight's own signal for a write no wait had named when it
/// was recorded), which is the order the wait asks for.
///
/// With every settle done on the thread that holds the submission lock
/// (wait for everything in the air, copy back with the card standing, only
/// then go on preparing) the frame stayed a relay: the card worked about
/// 242 ms of it and one thread prepared, waited and copied back for about
/// 220. What makes landing on another thread safe is in
/// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
/// stores into memory the card may be writing; sends to card copies
/// numbered) and here: flights land in the order of [`LINE`] by one
/// thread, so a later flight's results never reach title memory before an
/// earlier flight's; the compare on the card stores the hash it made, so
/// each flight's compare flags exactly what changed since the compare
/// before it, however late the pieces are fetched; the fetch goes to the
/// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
/// card had received when it ran.
///
/// Where the title wrote a page that lies in a range a flight's shaders
/// may write, the bytes the title changed are found (the page as it is now
/// against what the copy held when the flight was prepared) and put into
/// the copy, and only those: what the flight's shaders write beside them
/// stays (`Shadow::merge_under_writes`). The flights are settled for it
/// only where that cannot be done: memory that is not write-watched, or a
/// copy in the card's memory with more changed runs than a submission
/// should send up one by one. Settling there instead settled the flights
/// five times a frame of twelve in one run, each time with the card's work
/// still to wait for: 172 ms a frame of waiting were left of 200. What
/// differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
///
/// The present is no point where flights are settled either. The copy to
/// the back buffer is sent as a flight of its own (`Host::execute_own`, a
/// list of its own for each present in the air) and the swap chain is told
/// to present behind it; the queue's call returns, and the card finishes
/// the frame while the title records the next one. What is left out with
/// it: the look whether the presented frame is black (diagnostics; it
/// reads the frame back at once). A frame that is saved or listed is
/// presented the old way. Once every second and a half a submission
/// settles the flights all the same, for the sweep that lets idle host
/// objects go (it needs nothing in the air).
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_none())
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`late`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
struct FetchMark {
    fence: ID3D12Fence,
    value: u64,
    told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`late`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// order the compares run (a UAV barrier opens every compare's list, and
/// two compares on different host queues are ordered by a wait, [`meet`]),
/// which is the line's, so every ticket of a plan in the air is ahead of
/// these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: its host queue and the value
/// signalled on that queue's fence behind it; a write or a signal behind a
/// flight: `None`): how many, from the front, can be landed when the card
/// has reached `completed` on each queue's fence: everything ahead of the
/// first flight it has not run. A later flight never lands before an
/// earlier one, whichever queue each ran on, and what follows a flight (its
/// bottom-of-pipe writes, signals) never before the flight.
#[cfg(test)]
fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    line.iter().position(|f| f.is_some_and(|(q, f)| f > completed[q])).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`late`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> FastSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 32 settled the flights three times a
/// frame in one run and 64 still 1.3-1.7 times in another, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before.
/// Maximum in-flight host command lists before `Host::execute` paces on the
/// relay (`LARP_LATE_MOST`, default 384; heavy exterior frames submit ~210
/// lists/frame so 256 triggered 30 ms `settle:most` stalls across frame
/// boundaries while 384 avoids the RAM bloat of 512).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("LARP_LATE_MOST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512)
            .clamp(128, 2048)
    })
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// A submission's [`Closed`] ranges, from its lists' notes, each once.
fn closed_ranges(runs: &[&HostList]) -> Vec<Closed> {
    let mut out: Vec<Closed> = Vec::new();
    for list in runs {
        if !list.has_card_closed.load(Ordering::Relaxed) {
            continue;
        }
        for (copy, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let range = (*address, *address + *len);
            match out.iter_mut().find(|(c, _, f)| std::sync::Arc::ptr_eq(c, copy) && std::sync::Arc::ptr_eq(f, from)) {
                Some((_, ranges, _)) => {
                    if !ranges.contains(&range) {
                        ranges.push(range);
                    }
                }
                None => out.push((copy.clone(), vec![range], from.clone())),
            }
        }
    }
    out
}

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

/// Adds ranges not already present, retaining a borrowed slice when no
/// new range is needed. The callback receives each duplicate in input order.
fn merge_release_ranges(
    into: &mut std::borrow::Cow<'_, [(usize, usize)]>,
    ranges: &[(usize, usize)],
    mut duplicate: impl FnMut((usize, usize)),
) {
    for &range in ranges {
        if into.contains(&range) {
            duplicate(range);
        } else {
            into.to_mut().push(range);
        }
    }
}

#[cfg(test)]
mod release_range_tests {
    use super::merge_release_ranges;
    use std::borrow::Cow;

    #[test]
    fn duplicate_ranges_keep_the_borrowed_slice() {
        let back = [(4, 8), (12, 16)];
        let closed = [(4, 8), (12, 16)];
        let mut merged = Cow::Borrowed(&back[..]);
        let mut duplicates = Vec::new();

        merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

        assert!(matches!(merged, Cow::Borrowed(_)));
        assert_eq!(&*merged, &back);
        assert_eq!(duplicates, closed);
    }

    #[test]
    fn new_ranges_clone_only_when_the_merge_is_needed() {
        let back = [(4, 8), (12, 16)];
        let closed = [(4, 8), (20, 24)];
        let mut merged = Cow::Borrowed(&back[..]);
        let mut duplicates = Vec::new();

        merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

        assert!(matches!(merged, Cow::Owned(_)));
        assert_eq!(&*merged, &[(4, 8), (12, 16), (20, 24)]);
        assert_eq!(duplicates, [(4, 8)]);
    }
}

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
fn release(flight: &Flight) {
    // Borrow ranges in the common case; allocate only when ranges from
    // back and closed need to be merged for the same shadow.
    let mut all: Vec<(
        &std::sync::Arc<crate::shadow::Shadow>,
        std::borrow::Cow<'_, [(usize, usize)]>,
    )> = flight
        .back
        .iter()
        .map(|(shadow, ranges)| {
            (shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))
        })
        .collect();
    for (shadow, ranges, _) in &flight.closed {
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => {
                let number = flight.number;
                merge_release_ranges(list, ranges, |range| {
                    crate::shadow::race(1, || {
                        format!("flight {number}: {range:x?} both written and closed, or closed twice")
                    });
                });
            }
            None => all.push((shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (*shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back.iter().any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || format!("flight {number} released {range:x?}, which flight {later} in the air declared"));
            }
        }
    }
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run (either eager or lazily materialized on demand via `FlightTouch::Later`).
    touch: Option<FlightTouch>,
    /// The marks of its lists of the layer's own (`crate::cardzones`).
    layers: Vec<crate::cardzones::Layer>,
    /// How its lists were sent (`crate::cardzones::sent_at`).
    sent_at: crate::cardzones::Sending,
}

/// What a flight's lists touch (`larpcity/larp` #1447, ExzoTikStyle):
/// eagerly materialized when the opposite host queue has work in flight or
/// when `Flight` does not retain the host lists (`execute_own`), or deferred
/// into a `OnceLock` and only materialized if the opposite queue queries
/// `Host::flights()` before this flight lands.
enum FlightTouch {
    Ready(Box<Touch>),
    Later {
        noted: PreludeNotes,
        from: u64,
        made: OnceLock<Box<Touch>>,
    },
}

impl FlightTouch {
    fn get_or_make(&self, make: impl FnOnce(&PreludeNotes, u64) -> Touch) -> &Touch {
        match self {
            FlightTouch::Ready(t) => t,
            FlightTouch::Later { noted, from, made } => made.get_or_init(|| Box::new(make(noted, *from))),
        }
    }
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    closed: Vec<Closed>,
    backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    touch: Option<FlightTouch>,
    /// As [`Sent`]'s, landed with its lists.
    layers: Vec<crate::cardzones::Layer>,
    /// As [`Sent`]'s.
    sent_at: crate::cardzones::Sending,
    /// `LARP_FRAME_AHEAD`: whether landing this flight writes back to title memory.
    effects: bool,
}

impl Flight {
    fn touch_ref(&self) -> Option<&Touch> {
        Some(self.touch.as_ref()?.get_or_make(|noted, from| {
            let runs: Vec<&HostList> = self.order.iter().map(|&i| self.lists[i].host()).collect();
            Touch::of(&runs, self.card.as_ref(), noted, from)
        }))
    }
}

/// `LARP_FRAME_AHEAD`: whether landing the submission writes back into title memory
/// (declared shader writes, card compare, card-copy closed ranges, or read-backs).
fn flight_effects(sent: &Sent, lists: &[crate::list::Detached], order: &[usize]) -> bool {
    if !crate::queue::ahead::on() {
        return false;
    }
    sent.card.is_some()
        || !sent.back.is_empty()
        || !sent.closed.is_empty()
        || !sent.backs.is_empty()
        || order.iter().any(|&i| lists[i].host().has_backs.load(Ordering::Relaxed))
}

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
struct PreludeNotes {
    moves: Vec<usize>,
    read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    bracket: bool,
}

/// Pre-partitioned snapshot of picked heap buffer views from
/// `draw::State::heap_buffers`. Rebuilt only when `Picks::spans` mutates
/// (not every frame), allowing:
/// - `HostList::heap_pass_refresh` to skip pure-hold (`only_held && uploaded.is_none()`)
///   shadows completely and skip all `uploaded` objects in O(1) when `!bufobj::any_open_lock()`.
/// - `Touch::of` to retain ~5,900 `only_held` shadow keys in O(1) (`Arc::clone`)
///   instead of hashing ~5,900 pointers into a fresh `FastSet` inside `Host::submit` every frame.
pub(crate) struct HeapPassSpans {
    /// All picked shadows kept alive for the lifetime of any list holding this snapshot.
    pub(crate) all: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Uploaded buffer objects (`only_held && uploaded_object().is_some()`), scanned only
    /// when `bufobj::any_open_lock()` is true.
    pub(crate) uploaded: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Direct ReBAR `GPU_UPLOAD` `bufobj` shadows stamped with `this_submission` on submit.
    pub(crate) direct_bufobjs: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Non-owned shadows (`!only_held`) requiring `Step::Refresh` on submission.
    pub(crate) refresh: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Pointer set of `only_held` shadows for O(1) `Touch::names` / `meet` queries.
    pub(crate) only_held_ptrs: FastSet<usize>,
    /// Pointer set of all shadows for O(1) diagnostic `HostList::holds_copy`.
    #[cfg(feature = "diagnostics")]
    pub(crate) all_ptrs: FastSet<usize>,
    /// Total covered bytes across all picked spans (for debug growth log).
    pub(crate) total_bytes: u64,
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
struct Touch {
    textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    reads: FastMap<usize, Vec<(usize, usize)>>,
    writes: FastMap<usize, Vec<(usize, usize)>>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    steps: FastMap<usize, Vec<(usize, usize)>>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    held: FastSet<usize>,
    /// Shared `HeapPassSpans` snapshots holding precomputed `only_held_ptrs`
    /// in O(1) without cloning/hashing ~5,900 keys per frame in `Touch::of`.
    held_spans: Vec<std::sync::Arc<HeapPassSpans>>,
    /// The host copies the compare in the card's memory reads.
    card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    fills: FastSet<usize>,
    /// Whether any list in this submission read or wrote host ray-tracing
    /// acceleration structures / positions pools.
    rt_read: bool,
    rt_write: bool,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    from: u64,
}

impl Touch {
    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    fn of(runs: &[&HostList], card: Option<&CardPlan>, noted: &PreludeNotes, from: u64) -> Touch {
        use std::sync::Arc;
        let mut t = Touch { from, ..Touch::default() };
        let add = |to: &mut FastMap<usize, Vec<(usize, usize)>>, shadow: usize, from: usize, end: usize| {
            to.entry(shadow).or_default().push((from, end));
        };
        for list in runs {
            t.rt_read |= list.rt_read.load(Ordering::Relaxed);
            t.rt_write |= list.rt_write.load(Ordering::Relaxed);
            if list.has_named.load(Ordering::Relaxed) {
                let named = list.named.lock().unwrap_or_else(|e| e.into_inner());
                t.textures.reserve(named.len());
                for (&key, n) in named.iter() {
                    t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).write |= n.write;
                }
            }
            if list.has_copies.load(Ordering::Relaxed)
                || list.has_copies_held.load(Ordering::Relaxed)
                || list.has_held_spans.load(Ordering::Relaxed)
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len, _) | Step::Exact(shadow, address, len, _) => {
                            add(&mut t.reads, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        Step::GpuWrite(shadow, address, len) => {
                            add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        _ => {}
                    }
                }
                t.held.reserve(deferred.copies_held.len());
                for &key in deferred.copies_held.keys() {
                    t.held.insert(key);
                }
                for spans in &deferred.held_spans {
                    if !spans.only_held_ptrs.is_empty()
                        && !t.held_spans.iter().any(|s| Arc::ptr_eq(s, spans))
                    {
                        t.held_spans.push(Arc::clone(spans));
                    }
                }
            }
            if list.has_card_declared.load(Ordering::Relaxed) {
                for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                }
            }
            if list.has_card_closed.load(Ordering::Relaxed) {
                for (shadow, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                    add(&mut t.steps, Arc::as_ptr(from) as usize, *address, *address + *len);
                }
            }
            if list.has_card_reads.load(Ordering::Relaxed) {
                for &(shadow, from, end) in list.card_reads.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.steps, shadow, from, end);
                }
            }
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).bracket = true;
        }
        t.fills.extend(noted.read.iter().copied());
        if let Some(plan) = card {
            t.card.extend(plan.ranges.iter().map(|r| Arc::as_ptr(&r.shadow) as usize));
        }
        for ranges in t.reads.values_mut().chain(t.writes.values_mut()).chain(t.steps.values_mut()) {
            if ranges.len() > 1 {
                *ranges = crate::shadow::joined(std::mem::take(ranges));
            }
        }
        t
    }

    /// Whether the submission names host copy `shadow` at all.
    fn names(&self, shadow: usize) -> bool {
        self.held.contains(&shadow)
            || self.held_spans.iter().any(|s| s.only_held_ptrs.contains(&shadow))
            || self.reads.contains_key(&shadow)
            || self.writes.contains_key(&shadow)
            || self.steps.contains_key(&shadow)
            || self.card.contains(&shadow)
            || self.fills.contains(&shadow)
    }

    /// Iterates every `only_held` host copy key named directly or via `held_spans`.
    fn iter_held(&self) -> impl Iterator<Item = usize> + '_ {
        self.held
            .iter()
            .copied()
            .chain(self.held_spans.iter().flat_map(|s| s.only_held_ptrs.iter().copied()))
    }
}

/// What a submission and a flight of the other host queue the card may
/// still run share ([`meet`]).
#[derive(Default)]
struct Shared {
    /// The submission's work goes behind the flight.
    order: bool,
    /// Of that, a texture one of the two writes by a title command, and a
    /// range of a host copy one writes and the other touches: the pairs the
    /// title's own fences are to order between its queues.
    textures: bool,
    ranges: bool,
    /// Both name a copy of memory the GPU owns or a buffer object (reads
    /// and writes not told apart).
    held: bool,
}

/// Whether submission `a` must go behind flight `b` of the other host
/// queue, by what both touch as the layer tracks it (the rule is the same
/// either way round):
/// - a texture both name, one of the two writing it, or taking it to a
///   copy layout and back for a copy back (a layout change of the layer's
///   own on one queue may not meet a use on the other). A layout change a
///   barrier of the title's states is no reason: it stands on the host
///   where it stands on the console, and the title orders it against its
///   other queue's uses by its fences as it does there;
/// - a range of a host copy one writes and the other reads or writes;
/// - a host copy one writes that the other's layer copies on the card,
///   compare in the card's memory or fills on the card read;
/// - a fill of one over a copy the other's compare reads;
/// - two compares in the card's memory, whatever copies they read: the
///   fetch behind a compare takes its tickets on the card in the order the
///   lists run, and the landings count on that being the line's order
///   ([`inflight_tickets_landed`]).
///
/// Copies of memory the GPU owns and buffer objects both name are not a
/// reason: in a list the layer neither copies into them nor moves them
/// (its sends to them go ahead of a submission's lists, ordered by
/// [`Host::graphics_send`] and the compute queue's wait for the sends), so
/// what both do there is the title's commands, ordered by its fences as on
/// the console. They are counted.
fn meet(a: &Touch, b: &Touch) -> Shared {
    let mut s = Shared::default();
    for (k, u) in &a.textures {
        let Some(v) = b.textures.get(k) else { continue };
        if u.write || v.write {
            s.order = true;
            s.textures = true;
        } else if u.bracket || v.bracket {
            s.order = true;
        }
    }
    for (x, y) in [(a, b), (b, a)] {
        for (k, w) in &x.writes {
            if y.reads.get(k).is_some_and(|r| ranges_meet(r, w)) || y.writes.get(k).is_some_and(|r| ranges_meet(r, w)) {
                s.order = true;
                s.ranges = true;
            }
            if y.steps.get(k).is_some_and(|r| ranges_meet(r, w)) || y.card.contains(k) || y.fills.contains(k) {
                s.order = true;
            }
        }
        if x.fills.iter().any(|k| y.card.contains(k)) {
            s.order = true;
        }
    }
    if !a.card.is_empty() && !b.card.is_empty() {
        s.order = true;
    }
    // Order cross-queue ray-tracing structure/positions writes against any RT
    // read or write on the other queue (non-RT compute still overlaps freely).
    if (a.rt_write && (b.rt_read || b.rt_write)) || (b.rt_write && a.rt_read) {
        s.order = true;
    }
    s.held = a
        .held_spans
        .iter()
        .any(|sa| b.held_spans.iter().any(|sb| std::sync::Arc::ptr_eq(sa, sb)))
        || a.iter_held().any(|k| b.names(k))
        || b.iter_held().any(|k| a.names(k));
    s
}

/// The textures of submission `t` that the layer takes to a copy layout
/// and back for a copy back and that its lists do not write, which a
/// flight of the other host queue may read through a view picked from a
/// heap (which no [`Touch`] holds): each asks the wait for every flight of
/// the other queue. A texture the submission writes by the title's
/// commands is not asked about: the title orders its writes against every
/// read on its other queues by its fences. Nor is a layout change a
/// barrier of the title's states ([`meet`]). `newest` is the newest flight
/// of the other queue the submission is not behind yet: one that names the
/// texture is behind every flight before it on its queue, and [`meet`]
/// puts the submission behind it.
fn untold(t: &Touch, newest: &Touch) -> u32 {
    t.textures.iter().filter(|(k, u)| u.bracket && !u.write && !newest.textures.contains_key(*k)).count() as u32
}

/// The other way round from [`untold`]: the textures flight `f` of the
/// other host queue takes to a copy layout and back for a copy back that
/// submission `t`, sent after it, does not name, which `t`'s lists may
/// reach through a view picked from a heap: each asks the wait for all of
/// `f`. The copy back follows `f`'s last list, behind every mark of `f`'s
/// (the signals behind its groups, [`Host::send_groups`]), so a value wait
/// of the title's met at a mark of `f`'s puts `t` behind `f`'s lists up to
/// it and not behind the copy back. A texture `f` writes by the title's
/// commands is asked about only where the title's waits put `t` behind a
/// mark of `f`'s (`floor`, the fence value of `f`'s queue they put it
/// behind, [`Host::title_ordered`], above `f`'s `from`): the title orders a
/// use of it on its other queues behind the write by its fences, and a use
/// behind none of `f` would meet the write on the console. One `f` does
/// not write (a first copy into a buffer just asked for) is asked about
/// whatever the title's waits. A texture `t` names is [`meet`]'s.
fn bracketed(t: &Touch, f: &Touch, floor: u64) -> u32 {
    let into = floor > f.from;
    f.textures.iter().filter(|(k, u)| u.bracket && (into || !u.write) && !t.textures.contains_key(*k)).count() as u32
}

/// [`Host::graphics_lists`] and [`Host::compute_lists`]: submission `t` to
/// host queue `queue` against `flights` of the other queue, those above
/// the title's order (oldest first; `waited`: the other queue's fence value
/// `queue` was told to wait for so far; `floor`: the one the title's waits
/// put `t` behind, [`Host::title_ordered`]). The newest flight it shares
/// something with ([`meet`]; 0: none), and where [`untold`] found textures
/// the newest flight does not name or [`bracketed`] textures of a flight
/// `queue` is not behind yet, the newest such flight with what each found.
/// The pairs the title's waits leave unordered are counted.
fn across(
    queue: usize,
    t: &Touch,
    flights: &[(u64, Option<&Touch>)],
    waited: u64,
    floor: u64,
) -> (u64, Option<(u64, [u32; 2])>) {
    let mut shared = 0;
    let mut pairs = [0u64; 3];
    let (mut latest, mut found) = (0, [0u32; 2]);
    for &(fence, other) in flights {
        let Some(other) = other else {
            shared = fence;
            continue;
        };
        let s = meet(t, other);
        if s.order {
            shared = fence;
        }
        for (n, on) in pairs.iter_mut().zip([s.textures, s.ranges, s.held]) {
            *n += u64::from(on);
        }
        if fence > waited {
            let n = bracketed(t, other, floor);
            if n > 0 {
                latest = fence;
                found[1] += n;
            }
        }
    }
    crate::queues::unordered(queue, pairs);
    if let Some(&(fence, Some(newest))) = flights.last()
        && fence > waited
    {
        let n = untold(t, newest);
        if n > 0 {
            latest = fence;
            found[0] = n;
        }
    }
    (shared, (latest > 0).then_some((latest, found)))
}

/// Whether `ranges` (sorted and joined, of one host copy) meet any of
/// `other`'s.
fn ranges_meet(ranges: &[(usize, usize)], other: &[(usize, usize)]) -> bool {
    other.iter().any(|&(from, to)| touches(ranges, from, to))
}

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of landed flights, with when they landed: reset and given
    /// back by the lander ([`lander`]), on no thread a settle or the frame
    /// waits for. Only the relay adds to it, once the card has run them.
    landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`late`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// Indexed mirror of `Late::Write` items in `line` keyed by 8-byte aligned
    /// qword (`at & !7`) for O(1) lookup inside `late_met` (eliminates scanning
    /// ~85 unrelated in-flight writes per poll under `LINE.lock()`). Any write
    /// spanning > 8 bytes or crossing an 8-byte boundary goes in `wide_pending_writes`.
    pending_by_addr: Option<FastMap<usize, Vec<(Option<(usize, u64, u64)>, usize, crate::queue::Written, usize)>>>,
    wide_pending_writes: Vec<(Option<(usize, u64, u64)>, usize, crate::queue::Written, usize)>,
    pending_write_count: usize,
}

impl Line {
    #[inline]
    fn push_pending_write(
        &mut self,
        by: Option<(usize, u64, u64)>,
        at: usize,
        what: crate::queue::Written,
        n: usize,
    ) {
        self.pending_write_count += 1;
        if n > 0 && n <= 8 && (at & !7) == ((at + n - 1) & !7) {
            self.pending_by_addr
                .get_or_insert_with(FastMap::default)
                .entry(at & !7)
                .or_default()
                .push((by, at, what, n));
        } else {
            self.wide_pending_writes.push((by, at, what, n));
        }
    }

    fn rebuild_pending_writes(&mut self) {
        if let Some(map) = self.pending_by_addr.as_mut() {
            map.clear();
        }
        self.wide_pending_writes.clear();
        self.pending_write_count = 0;
        let mut flight: Option<(usize, u64)> = None;
        for i in 0..self.line.len() {
            match &self.line[i] {
                Late::Run(f) => flight = Some((f.queue, f.fence)),
                Late::Write(at, what, n, mark) => {
                    let (at, what, n, mark) = (*at, *what, *n, *mark);
                    self.push_pending_write(flight.map(|(q, f)| (q, f, mark)), at, what, n);
                }
                Late::Signal(..) => {}
            }
        }
    }

    #[inline]
    fn sync_late_met_active(&self) {
        LATE_ACTIVE.store(
            !self.written.is_empty() || !self.in_hand.is_empty() || self.pending_write_count != 0,
            Ordering::Release,
        );
    }
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    by_copy: Vec::new(),
    lists: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    pending_by_addr: None,
    wide_pending_writes: Vec::new(),
    pending_write_count: 0,
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..; 3, 9 and 11 unused);
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, another host copy).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Diagnostics, since the last frame-rate line: the settles for title
/// memory read with the relay: settles, flights in the air
/// when each began, flights still in the air when each ended, microseconds
/// waited, microseconds of the relay's waits for fetches of card copies'
/// pieces that ended meanwhile, settles that left nothing in the air (the
/// card had nothing of ours queued when the submission went on preparing).
/// Then the settles made for the sweep ([`SWEEP_SETTLE_MS`]) and their
/// microseconds. Then, of the settling submissions' steps, those before
/// the first that the flights block (which could be done while waiting),
/// and all of them.
#[cfg(feature = "diagnostics")]
static READ_SETTLES: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Diagnostics, since the last frame-rate line: the first step of a
/// settling submission that the flights block, by kind: a fill of upload
/// memory whose bytes only one host copy's shaders may write (so a copy on
/// the card, behind the flights, would read them as the fill does after
/// the settle), another fill, a title buffer copy, a read of ours, a
/// refresh of a copy over bytes another copy's shaders write, a step of
/// ours that may write title memory; then the bytes that step reads, and
/// the bytes of the declared shader writes it meets.
#[cfg(feature = "diagnostics")]
static READ_FIRST: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics: [`READ_FIRST`] for `step`, the first that the flights
/// block.
#[cfg(feature = "diagnostics")]
fn read_first(step: &Step, written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let (kind, from, len) = match step {
        &Step::Fill(_, src, len, _) => {
            let only = crate::shadow::find(src as u64, len as u64).is_some_and(|c| {
                let owner = std::sync::Arc::as_ptr(&c) as usize;
                by_copy.iter().filter(|&&(_, a, b)| a < src + len && src < b).all(|&(o, _, _)| o == owner)
            });
            (if only { 0 } else { 1 }, src, len)
        }
        &Step::Copy(_, src, len, _) => (2, src, len),
        &Step::HostRead(src, len, _) => (3, src, len),
        &Step::Refresh(_, at, len, _) => (4, at, len),
        &Step::Exact(_, at, len, _) => (4, at, len),
        _ => (5, 0, 0),
    };
    READ_FIRST[kind].fetch_add(1, Ordering::Relaxed);
    READ_FIRST[6].fetch_add(len as u64, Ordering::Relaxed);
    let met: usize = written.iter().filter(|r| r.0 < from + len && from < r.1).map(|r| r.1 - r.0).sum();
    READ_FIRST[7].fetch_add(met as u64, Ordering::Relaxed);
}

/// Diagnostics: a settle for title memory read under way ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
struct ReadSettle {
    started: std::time::Instant,
    fetching: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadSettle {
    fn flying() -> u64 {
        line().line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64
    }

    fn begin(runs: &[&HostList]) -> Self {
        READ_SETTLES[1].fetch_add(Self::flying(), Ordering::Relaxed);
        let (written, by_copy) = {
            let line = line();
            (line.written.clone(), line.by_copy.clone())
        };
        let (mut before, mut total) = (None, 0u64);
        for list in runs {
            for step in &list.deferred().copies {
                if before.is_none() && blocked_by_steps(&written, &by_copy, std::iter::once(step)).is_some() {
                    before = Some(total);
                    read_first(step, &written, &by_copy);
                }
                total += 1;
            }
        }
        READ_SETTLES[8].fetch_add(before.unwrap_or(total), Ordering::Relaxed);
        READ_SETTLES[9].fetch_add(total, Ordering::Relaxed);
        ReadSettle {
            started: std::time::Instant::now(),
            fetching: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    fn end(self) {
        let left = Self::flying();
        READ_SETTLES[0].fetch_add(1, Ordering::Relaxed);
        READ_SETTLES[2].fetch_add(left, Ordering::Relaxed);
        READ_SETTLES[3].fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
        READ_SETTLES[4].fetch_add(RELAY_STATS[3].load(Ordering::Relaxed).saturating_sub(self.fetching), Ordering::Relaxed);
        READ_SETTLES[5].fetch_add(u64::from(left == 0), Ordering::Relaxed);
    }
}

/// With the present sent ahead ([`late`]): at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for: one run (3.6 frames a second) made 0.2 a
/// frame, 15 ms a frame of waiting. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, written under the line's lock
/// ([`in_air_changed`]): the recording threads ask at every constant view,
/// and do not wait for the line or for each other.
#[allow(clippy::type_complexity)]
static IN_AIR: std::sync::RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    std::sync::RwLock::new((Vec::new(), Vec::new()));
/// Lock-free empty-state guard so all 8 recording threads skip `IN_AIR.read()`
/// SRWLOCK atomic RMW traffic whenever no flights are declaring writes in the air.
static IN_AIR_WRITTEN_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static IN_AIR_BY_COPY_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The line's `written` and `by_copy` are these now.
fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    if written.is_empty()
        && by_copy.is_empty()
        && !IN_AIR_WRITTEN_NONEMPTY.load(Ordering::Relaxed)
        && !IN_AIR_BY_COPY_NONEMPTY.load(Ordering::Relaxed)
    {
        return;
    }
    let mut now = IN_AIR.write().unwrap_or_else(|e| e.into_inner());
    now.0.clear();
    now.0.extend_from_slice(written);
    now.1.clear();
    now.1.extend_from_slice(by_copy);
    IN_AIR_WRITTEN_NONEMPTY.store(!now.0.is_empty(), Ordering::Release);
    IN_AIR_BY_COPY_NONEMPTY.store(!now.1.is_empty(), Ordering::Release);
}

/// Whether title memory `[from, to)` lies in what flights in the air may
/// write (with [`late`]).
#[inline]
pub(crate) fn flights_write(from: usize, to: usize) -> bool {
    if !IN_AIR_WRITTEN_NONEMPTY.load(Ordering::Acquire) {
        return false;
    }
    touches(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).0, from, to)
}

/// Whether what flights in the air may write of title memory `[from, to)`
/// is all written through the host copy `copy` (its shaders write that
/// copy's buffer; a texture read-back, or another copy over the same bytes,
/// lands in title memory only, so `copy`'s card side would not hold it).
#[inline]
pub(crate) fn flights_write_only(copy: &crate::shadow::Shadow, from: usize, to: usize) -> bool {
    if !IN_AIR_BY_COPY_NONEMPTY.load(Ordering::Acquire) {
        return true;
    }
    let owner = copy as *const crate::shadow::Shadow as usize;
    let now = IN_AIR.read().unwrap_or_else(|e| e.into_inner());
    now.1
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .all(|&(o, _, _)| o == owner)
}

/// Whether a fill of upload memory (`Step::Fill`: a table's or a root
/// constant buffer view in the list's scratch memory) that reads bytes a
/// flight's shaders write is done on the card instead of settling the
/// submission (with the relay's exact mode).
///
/// When the submission is planned ([`plan_card_order`]): if only one host
/// copy's shaders write those bytes, no bottom-of-pipe write lands in them,
/// the list's scratch is in a GPU upload heap, and no list of the
/// submission before this one declares a write of those bytes, then at its
/// turn the copy's range is refreshed (around what the shaders write) and
/// the card copies the bytes from the copy's buffer into the scratch in the
/// list's prelude, behind the flights (on the same host queue by its
/// order, on the other by a wait, [`meet`]), as
/// [`HostList::card_constants`] does for what it sees at recording. A fill where that cannot be done
/// (or whose copy the title wrote under the flights' writes, found after
/// the submission's write-watch asking: [`recheck_plan`]) is done on the
/// CPU at its turn as before, the flights it meets waited for just before
/// its list's steps: the lists before it are prepared meanwhile, and by
/// then those flights have often landed. (The first form of the switch
/// waited at the fill itself, with its list's steps held, which a landing
/// that needs the same list's steps could not get past.)
///
/// Two runs: 2.0 and 1.0 settles for title memory read a frame began at
/// such a fill. A third (with the first form of the switch, which waited at
/// the fill itself where it could not copy on the card): the fill settles
/// were gone, and the fills' line counted none met at their turn: the
/// only way that line counts nothing is that by then the flights they met
/// at the start of the submission had landed, so the fills were done on
/// the CPU, after the landing, with the right bytes.
/// The line now also counts the fills that met flights' writes when their
/// submission began.
pub(crate) fn fill_late() -> bool {
    late()
}

/// Since the last frame-rate line, with [`fill_late`]: fills done on the
/// card, waits before a list for its fills' flights and their time
/// (microseconds), fills that met a flight's writes when their submission
/// began; the bytes the card copied, and the preludes that did.
static FILL_LATE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Since the last frame-rate line: tables' constant views in the fed
/// graphics heap read where they are, in the heap view
/// (`crate::draw`'s `table_constants`).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) static CONSTANTS_IN_PLACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Constant views whose bytes are in a buffer on the card
/// (`crate::draw` `table_constants`, `root_view`). Tables' views of what
/// flights write: bound where they are, copied for not lying on 256 bytes,
/// copied for the view's room; the same three of memory the GPU owns; root
/// views of memory the GPU owns not on 256 bytes, copied; of the tables'
/// views not on 256 bytes, those whose title address is on 256 bytes and
/// those inside a piece (`crate::pieces`); of the latter, those filled on
/// the CPU from the piece's system copy (`crate::draw` `piece_constants`;
/// not copied, so in neither count of copies), and those still copied on
/// the card: of a piece a program was declared to write, with no scratch
/// memory.
pub(crate) static CARD_CONSTANTS: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Whether a title buffer copy (`Step::Copy`) whose source bytes a
/// flight's shaders write is done on the card in queue order instead of
/// settling the submission (with the relay's exact mode).
///
/// At submission, if the flights' writes the copy's source meets are all
/// one host copy's (the source's own), the destination is a host copy too,
/// no flight writes the destination, and no other step of the submission
/// reads or writes the destination's bytes in title memory (or through
/// another copy): the source copy's range is brought up to date (around
/// what the flights' shaders write, as any refresh), the destination
/// copy's range too, and that range is declared written by this
/// submission, as a shader's write is. In the list's prelude the card then
/// copies the bytes from the source copy into the destination copy, behind
/// the flights (on the same host queue by its order, on the other by a
/// wait, [`meet`]). Title memory at the destination is not
/// written now: the flight's landing puts the bytes there, as for any
/// shader write, before anything that tells the title its work is done.
///
/// What could read the destination's stale title bytes meanwhile: our
/// refreshes of that copy (they leave declared ranges alone), of other
/// copies over those bytes and other steps reading them (they meet this
/// flight's declared write and wait for it, as for any shader write); the
/// title's CPU (the copy is GPU work: only after the fence, which waits for
/// the landing). Anything else keeps the old way: the submission settles
/// before its steps.
///
/// One run: 1.0 settle a frame began at such a copy (0.34 MB read on
/// average), each draining all flights in the air.
pub(crate) fn copy_late() -> bool {
    late()
}

/// Whether a refresh of a host copy over bytes another copy's shaders
/// write in a flight (`Step::Refresh`, the settle "a refresh of a copy over
/// bytes another copy's shaders write") is done without settling
/// (with the relay's exact mode).
///
/// The bytes the other copy's shaders write are closed to this copy's
/// refreshes ([`Closed`]: declared as this submission's, with nothing put
/// back from them when it lands), the refresh is done around them, and
/// ahead of the submission's lists the card copies them from that copy into
/// this one, behind the flights (on the same host queue by its order, on
/// the other by a wait, [`meet`]): on the card this copy
/// holds what the flight wrote, as it would after a settle. Where each such
/// byte is written by one other copy's flights and by none of this copy's
/// (in the air or in this submission), in any host copy but one in title
/// memory itself: one in the card's memory (its CPU side keeps what it had
/// there) or a window the card reads where the CPU writes it (in the PC's
/// memory, or mapped from the card's: in one run every such refresh was of a
/// 4 MiB window over 8-64-byte writes of other copies).
///
/// Exact: the copy's bytes there are the writing flight's, as after the
/// settle. Until this submission lands they stay closed, so no refresh puts
/// title memory's older bytes over them while its lists may read them, and
/// later submissions find them as the other copy's writes in the air (a
/// refresh of this copy over them is planned the same way again, or
/// settles; title memory read there waits for this flight). Nothing is put
/// back into title memory from them: the other copy's own flight landed
/// first and put the same bytes there, and a write of the title's CPU
/// there after that flight's fence is not overwritten. When this flight
/// lands the bytes open, title memory having changed there since the copy
/// took it, and the next refresh takes them.
///
/// Not chosen: refreshing around those bytes with no card copy, letting the
/// landing bring them. This submission's lists would read the copy's old
/// bytes there, not the flight's: inexact wherever they read them.
///
/// One run: 0.8 settle a frame began at such a refresh; another: 1.2, none taken
/// to the card while only copies in the card's memory were.
pub(crate) fn refresh_late() -> bool {
    late()
}

/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
struct CardCopy {
    src: std::sync::Arc<crate::shadow::Shadow>,
    from: u64,
    dst: std::sync::Arc<crate::shadow::Shadow>,
    to: u64,
    len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(std::sync::Arc<crate::shadow::Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The card copies of the submission the thread prepares, sent in a
    /// list of their own right behind the send-up of host copies' changes
    /// and ahead of the submission's lists ([`Host::card_before`]).
    static CARD_COPIES: std::cell::RefCell<Vec<CardCopy>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The submitting thread's plan for the submission it prepares.
    static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> =
        std::cell::RefCell::new(FastMap::default());
}

/// Whether the submission's plan takes `step` to the card.
fn planned(step: &Step) -> bool {
    PLANNED.with(|p| {
        let p = p.borrow();
        !p.is_empty() && p.contains_key(&(step as *const Step as usize))
    })
}

/// Since the last frame-rate line: title buffer copies done on the card
/// ([`copy_late`]), and their bytes; such copies left to the settle;
/// refreshes followed by card copies ([`refresh_late`]), and the bytes;
/// such refreshes left to the settle; steps taken off the plan after the
/// asking ([`recheck_plan`]), and the waits that made (microseconds); card
/// copies of a title buffer copy's bytes into other copies over its
/// destination; refreshes so followed of copies not in the card's memory.
static CARD_ORDER: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]: steps taken off the
/// plan by kind (a title buffer copy, a refresh, a fill) and why their
/// source counted as written under the flights' writes (`Shadow::stale_why`:
/// the memory not write-watched, the asking not covering it, a page of it
/// written since the copy took it), at `kind * 3 + why`.
static RECHECK: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Before a submission sent ahead is checked against the flights: which of
/// its steps the card can do in queue order instead ([`copy_late`],
/// [`refresh_late`]); and, with [`fill_late`], counts its fills that meet
/// a flight's writes now.
fn plan_card_order(runs: &[&HostList]) {
    let _zone = larp_tracy::zone!("plan_card_order");
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().clear());
    CARD_COPIES.with(|c| c.borrow_mut().clear());
    if !(copy_late() || refresh_late() || fill_late()) {
        return;
    }
    // The card copies go in a list of the card's own work.
    let card = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let written = {
        let line = line();
        if line.written.is_empty() {
            return;
        }
        line.written.clone()
    };
    let any_written = |from: usize, to: usize| touches(&written, from, to);
    // Quick overlap pre-check: avoid cloning `by_copy`, `owners` (Arc<Shadow>s),
    // and building `items` / `gpu_writes` when zero plannable steps touch any
    // in-flight shader write range (or a `Step::Run` forces a settle anyway).
    let mut has_overlap = false;
    for list in runs {
        if !list.has_copies.load(Ordering::Relaxed) {
            continue;
        }
        let deferred = list.deferred();
        for step in &deferred.copies {
            match step {
                &Step::Copy(dst, src, len, _) if copy_late() && card => {
                    if any_written(src, src + len) || any_written(dst, dst + len) {
                        has_overlap = true;
                    }
                }
                &Step::Fill(_, src, len, _) if fill_late() => {
                    if any_written(src, src + len) {
                        has_overlap = true;
                    }
                }
                Step::Refresh(_, address, len, _) if refresh_late() && card => {
                    if any_written(*address, *address + *len) {
                        has_overlap = true;
                    }
                }
                Step::Run(_) => return,
                _ => {}
            }
        }
    }
    if !has_overlap {
        return;
    }
    let (written, by_copy, owners) = {
        let line = line();
        if line.written.is_empty() {
            return;
        }
        let mut owners: Vec<(usize, Arc<crate::shadow::Shadow>)> = Vec::new();
        for item in &line.line {
            if let Late::Run(flight) = item {
                // (Closed ranges count as the copy's they came from.)
                for shadow in flight.back.iter().map(|(s, _)| s).chain(flight.closed.iter().map(|(_, _, from)| from)) {
                    let key = Arc::as_ptr(shadow) as usize;
                    if !owners.iter().any(|o| o.0 == key) {
                        owners.push((key, shadow.clone()));
                    }
                }
            }
        }
        (line.written.clone(), line.by_copy.clone(), owners)
    };
    let any_written = |from: usize, to: usize| touches(&written, from, to);
    // The steps, one list after another: (list, step address, kind, the
    // title bytes it touches, the copy it names). Kinds: 0 copy (and its
    // source second), 1 fill, 2 refresh, 3 other reads, 4 shader writes,
    // 5 a step that may write title memory anywhere.
    struct Item {
        list: usize,
        at: usize,
        kind: u8,
        from: usize,
        to: usize,
        src: usize,
        shadow: Option<Arc<crate::shadow::Shadow>>,
    }
    let mut items: Vec<Item> = Vec::new();
    for (i, list) in runs.iter().enumerate() {
        for step in &list.deferred().copies {
            let at = step as *const Step as usize;
            let item = |kind, from, len, src, shadow| Item { list: i, at, kind, from, to: from + len, src, shadow };
            items.push(match step {
                &Step::Copy(dst, src, len, _) => item(0, dst, len, src, None),
                &Step::Fill(dst, src, len, _) => item(1, src, len, dst, None),
                Step::Refresh(shadow, address, len, _) => item(2, *address, *len, 0, Some(shadow.clone())),
                Step::Exact(shadow, address, len, _) => item(3, *address, *len, 0, Some(shadow.clone())),
                &Step::HostRead(src, len, _) => item(3, src, len, 0, None),
                Step::GpuWrite(shadow, address, len) => item(4, *address, *len, 0, Some(shadow.clone())),
                Step::Run(_) => item(5, 0, 0, 0, None),
                Step::Host(_) => continue,
            });
        }
    }
    // The ranges each copy's shaders write in this submission (`GpuWrite`
    // steps), by copy, as (list, from, to): asked for each fill and each
    // refresh below, where a search of all the steps cost 1.9% of the
    // submitting thread (a run's profile, `plan_card_order`'s `any`).
    let mut gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>> = FastMap::default();
    for t in items.iter().filter(|t| t.kind == 4) {
        if let Some(c) = &t.shadow {
            gpu_writes.entry(Arc::as_ptr(c) as usize).or_default().push((t.list, t.from, t.to));
        }
    }
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| w.iter().any(|&(l, a, b)| l < before_list && a < to && from < b))
    };
    // A step that may write title memory anywhere settles the submission
    // whatever is planned.
    if items.iter().any(|t| t.kind == 5) {
        return;
    }
    if fill_late() {
        let met = items.iter().filter(|t| t.kind == 1 && any_written(t.from, t.to)).count();
        FILL_LATE[3].fetch_add(met as u64, Ordering::Relaxed);
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    // Reuse `PLANNED`'s allocation (cleared at the top of `plan_card_order`).
    let mut plan: FastMap<usize, Planned> = PLANNED.with(|p| std::mem::take(&mut *p.borrow_mut()));
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            1 if fill_late() => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    plan.insert(t.at, Planned::Fill(shadow, chunk, at, from, t.list, src, src + len));
                } else {
                    plan.insert(t.at, Planned::Wait(t.list, src, src + len));
                }
            }
            0 if copy_late() && card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(&written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64).ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64).ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len) || !usable(&dest, dst, len) || key(&source) == key(&dest) {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy.iter().any(|&(o, a, b)| a < src + len && src < b && o != key(&source)) {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n && u.kind == 0 && u.src < dst + len && dst < u.src + (u.to - u.from) {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, &u.shadow) {
                            (2 | 4, Some(c)) if key(c) == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (1, _) if m < n && !(fill_late() && any_written(u.from, u.to)) => {}
                            (2 | 3, _) if m < n => {}
                            (2, Some(c)) => {
                                if key(c) == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == key(c)) {
                                    continue;
                                }
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (dst.max(start as usize), (dst + len).min((start + n) as usize));
                                if a >= b || !usable(c, a, b - a) {
                                    return Err("another copy over its destination is the fed heap's, or too short");
                                }
                                extra.push((c.clone(), a, b));
                            }
                            (4, _) => return Err("another copy's shaders write its destination in this submission"),
                            (0, _) => return Err("another title buffer copy writes its destination"),
                            (1, _) => return Err("a fill after it reads its destination"),
                            (3, _) => return Err("a texture, a read on the CPU or an exact refresh after it reads its destination"),
                            _ => return Err("another step of the submission touches its destination"),
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let tos: Vec<usize> = std::iter::once(key(&dest)).chain(extra.iter().map(|e| key(&e.0))).collect();
                    if tos.iter().any(|&to| to == key(&source) || reads.contains(&to)) || writes.contains(&key(&source)) {
                        return Err("its copies meet another card copy of the list");
                    }
                    for &to in &tos {
                        take(&mut reads, &mut writes, &[key(&source)], to);
                    }
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(runs[t.list], dst, src, len, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            2 if refresh_late() && card => {
                let Some(copy) = &t.shadow else { continue };
                let (from, to) = (t.from, t.to);
                let mine = key(copy);
                if !touches_other(&written, &by_copy, mine, from, to) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners.iter().find(|w| w.0 == o).map(|w| w.1.clone()).ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(copy, from, to, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[5].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            _ => {}
        }
    }
    PLANNED.with(|p| *p.borrow_mut() = plan);
}

/// After the submission's write-watch asking: takes off the plan
/// ([`plan_card_order`]) each step whose source copy the title wrote under
/// the flights' declared writes since the copy took it
/// (`Shadow::stale_why`): on the card that copy holds older bytes
/// there than title memory where the flights' shaders write nothing, and
/// the card would copy those. A fill so taken off is done on the CPU once
/// its flights have landed (`Planned::Wait`); whether a copy or a refresh
/// was taken off (the submission may then be blocked).
fn recheck_plan() -> bool {
    // Whether the source piece `[a, a + n)` of `w` still holds bytes the
    // title changed after the copy took them (`kind`: 0 a copy, 1 a
    // refresh, 2 a fill; counted in `RECHECK`).
    let stale = |w: &crate::shadow::Shadow, a: usize, n: usize, kind: usize| -> bool {
        let Some(why) = w.stale_why(a, n) else {
            return false;
        };
        RECHECK[kind * 3 + why].fetch_add(1, Ordering::Relaxed);
        true
    };
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let before = p.len();
        let mut waits = Vec::new();
        p.retain(|at, planned| match planned {
            Planned::Copy(source, _, src, len, _) => !stale(source, *src, *len, 0),
            &mut Planned::Fill(ref shadow, _, _, _, list, from, to) => {
                if stale(shadow, from, to - from, 2) {
                    // On the CPU after all, once its flights have landed.
                    waits.push((*at, Planned::Wait(list, from, to)));
                    return false;
                }
                true
            }
            // Each piece looked at (and counted), not only up to the first
            // stale one.
            Planned::Refresh(pieces) => !pieces.iter().fold(false, |any, (w, a, b)| stale(w, *a, b - a, 1) || any),
            Planned::Wait(..) => true,
        });
        let dropped = before - p.len();
        CARD_ORDER[6].fetch_add(dropped as u64, Ordering::Relaxed);
        p.extend(waits);
        before > p.len()
    })
}

/// Diagnostics: a title buffer copy whose bytes flights write, said for
/// the first 24 (destination, source, bytes): the copies on both sides,
/// whose writes it meets, the pipelines its list binds, and why it is not
/// done on the card if it is not.
#[cfg(feature = "diagnostics")]
fn say_blocked_copy(list: &HostList, dst: usize, src: usize, len: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(dst, src, len)) {
            return;
        }
        said.push((dst, src, len));
    }
    let span = |at: usize| crate::shadow::find(at as u64, len as u64).map(|c| {
        let (a, n) = c.span();
        format!("{a:#x}+{n:#x}{}", if c.carded() { " on the card" } else { "" })
    });
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < src + len && src < b || a < dst + len && dst < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    let pipelines: Vec<String> = list.pipeline_names().into_iter().take(4).collect();
    tracing::debug!(
        dst = format_args!("{dst:#x}"),
        src = format_args!("{src:#x}"),
        len,
        source = ?span(src),
        destination = ?span(dst),
        met = ?met,
        pipelines = ?pipelines,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a title buffer copy reads or writes bytes flights' shaders write (the first 24)"
    );
}

/// Diagnostics: as [`say_blocked_copy`], for a refresh over bytes another
/// copy's shaders write (the first 24 copies and ranges).
#[cfg(feature = "diagnostics")]
fn say_blocked_refresh(copy: &crate::shadow::Shadow, from: usize, to: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
    let (start, n) = copy.span();
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(start, from, to)) {
            return;
        }
        said.push((start, from, to));
    }
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    tracing::debug!(
        copy = format_args!("{start:#x}+{n:#x}{}", if copy.carded() { " on the card" } else { "" }),
        id = format_args!("{:#x}", copy as *const _ as usize),
        range = format_args!("{from:#x}..{to:#x}"),
        met = ?met,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a refresh meets bytes another copy's shaders write (the first 24)"
    );
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    touches(written, from, to)
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner != copy && a < to && b > from)
}

/// Coalesces `ranges` in place where intervals overlap or touch (zero allocation).
fn coalesce_ranges_in_place(ranges: &mut Vec<(usize, usize)>) {
    if ranges.len() <= 1 {
        if ranges.len() == 1 && ranges[0].0 >= ranges[0].1 {
            ranges.clear();
        }
        return;
    }
    ranges.retain(|r| r.0 < r.1);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut out = 0usize;
    for i in 1..ranges.len() {
        let (from, to) = ranges[i];
        if from <= ranges[out].1 {
            ranges[out].1 = ranges[out].1.max(to);
        } else {
            out += 1;
            ranges[out] = (from, to);
        }
    }
    ranges.truncate(out + 1);
}

/// Coalesces `(owner, from, to)` ranges per `owner` in place (zero allocation).
fn coalesce_copy_ranges_in_place(ranges: &mut Vec<(usize, usize, usize)>) {
    if ranges.len() <= 1 {
        if ranges.len() == 1 && ranges[0].1 >= ranges[0].2 {
            ranges.clear();
        }
        return;
    }
    ranges.retain(|r| r.1 < r.2);
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable();
    let mut out = 0usize;
    for i in 1..ranges.len() {
        let (owner, from, to) = ranges[i];
        if ranges[out].0 == owner && from <= ranges[out].2 {
            ranges[out].2 = ranges[out].2.max(to);
        } else {
            out += 1;
            ranges[out] = (owner, from, to);
        }
    }
    ranges.truncate(out + 1);
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    coalesce_ranges_in_place(ranges);
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    coalesce_copy_ranges_in_place(ranges);
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures, or
/// another host copy over the same bytes) and runs steps of ours that may
/// read or write it anywhere; what the flights write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let _zone = larp_tracy::zone!("late_blocked");
    let (written, by_copy) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), line.by_copy.clone())
    };
    blocked_by(&written, &by_copy, runs, true)
}

/// [`blocked_by`] over one slice of steps against `written` (joined) and
/// `by_copy` (per owner): `(reason,
/// read_stat)`, with `WHY_RUN` taking precedence over an earlier `WHY_READ`.
/// Merges #191 (aliased refreshes, read-backs, late writes) and #207
/// (`Step::HostRead`, run-first ordering).
fn blocked_by_steps<'a>(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    steps: impl IntoIterator<Item = &'a Step>,
) -> Option<(usize, Option<usize>)> {
    if written.is_empty() {
        return None;
    }
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let mut read_stat: Option<Option<usize>> = None;
    for step in steps {
        match step {
            &Step::Copy(dst, src, len, _) => {
                // Done on the card in queue order ([`copy_late`]).
                if planned(step) {
                    continue;
                }
                if read_stat.is_none() && (any_written(src, src + len) || any_written(dst, dst + len)) {
                    read_stat = Some(Some(15));
                }
            }
            &Step::Fill(_, src, len, _) => {
                // Done on the card in the list's prelude ([`fill_late`]).
                if read_stat.is_none() && !planned(step) && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            &Step::HostRead(src, len, _) => {
                if read_stat.is_none() && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            Step::Refresh(shadow, address, len, _) => {
                if read_stat.is_none() && !planned(step) {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            // A refresh of exactly a range reads title memory as a refresh does.
            Step::Exact(shadow, address, len, _) => {
                if read_stat.is_none() {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            Step::Run(_) => return Some((WHY_RUN, None)),
            Step::GpuWrite(..) | Step::Host(_) => {}
        }
    }
    read_stat.map(|stat| (WHY_READ, stat))
}

/// [`late_blocked`] against `written` (joined) and `by_copy` (per owner);
/// `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    runs: &[&HostList],
    count: bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut read_stat: Option<Option<usize>> = None;
    for list in runs {
        if !list.has_copies.load(Ordering::Relaxed) {
            continue;
        }
        let deferred = list.deferred();
        if let Some((why, stat)) = blocked_by_steps(written, by_copy, &deferred.copies) {
            if why == WHY_RUN {
                return Some(WHY_RUN);
            }
            if read_stat.is_none() {
                read_stat = Some(stat);
            }
        }
    }
    if let Some(stat) = read_stat {
        if count
            && let Some(slot) = stat
        {
            LATE_STATS[slot].fetch_add(1, Ordering::Relaxed);
        }
        return Some(WHY_READ);
    }
    None
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> bool {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        if !list.has_copies.load(Ordering::Relaxed) {
            continue;
        }
        for step in &list.deferred().copies {
            // A range brought up to date exactly by the engine's size
            // (`Step::Exact`) leaves what shaders may be writing alone just
            // as a plain refresh does.
            let refreshed = match step {
                Step::Refresh(shadow, address, len, _) => Some((shadow, address, len)),
                Step::Exact(shadow, address, len, _) => Some((shadow, address, len)),
                _ => None,
            };
            if let Some((shadow, address, len)) = refreshed
                && shadow.writes_pending()
            {
                match spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    Some(s) => (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len)),
                    None => spans.push((shadow.clone(), *address, *address + *len)),
                }
            }
        }
    }
    // The title's bytes are put in beside the flights' writes; a settle is
    // still due where that could not be done. At most this many changed
    // runs go up to copies in the card's memory, each a copy of its own
    // there.
    let mut runs_left = 512;
    spans.iter().any(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left))
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    if crate::queue::ahead::on()
        && let Some(host) = host()
    {
        crate::queue::ahead::pushed(fence, value, host.signalled.each_ref().map(|s| s.load(Ordering::Acquire)));
    }
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// `LARP_FRAME_AHEAD`: true when the batch the relay is currently landing writes title memory.
static BATCH_EFFECTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `LARP_FRAME_AHEAD`: whether `fence`'s signal of `value` (or later) is in the line with
/// zero flights ahead of it that still land into title memory ("strict" release point).
pub(crate) fn ahead_strict(fence: usize, value: u64) -> Option<bool> {
    let line = line();
    let mut effects = line.settling && BATCH_EFFECTS.load(Ordering::Relaxed);
    for item in &line.line {
        match item {
            Late::Run(flight) => effects |= flight.effects,
            Late::Signal(f, v) if *f == fence && crate::queue::ahead::reached(*v, value) => return Some(!effects),
            _ => {}
        }
    }
    None
}

/// `LARP_FRAME_AHEAD`: host queue fence values completed by the GPU.
pub(crate) fn ahead_completed() -> [u64; 2] {
    match host() {
        // SAFETY: plain fence queries.
        Some(host) => host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() }),
        None => [u64::MAX; 2],
    }
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind the
/// write's mark (the fence signal behind the list that holds the write,
/// [`Sent`]'s `writes`), which is the order the wait asks for; on the
/// flight's own host queue that is the queue's order, on the other a wait
/// for that value of the flight's queue's fence. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again. If it is met: per
/// host queue (`crate::queues`) the fence value it waits behind (0: none).
/// Lock-free hint mirroring `!line.written.is_empty() || !line.in_hand.is_empty() || !line.pending_writes.is_empty()`
/// so hot `late_met` value-wait polls skip acquiring `LINE` mutex whenever no tracked writes are pending.
static LATE_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    if !LATE_ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let (address, bytes) = wait.place();
    let end = address + bytes;
    {
        let line = line();
        if line.written.is_empty() && line.in_hand.is_empty() && line.pending_write_count == 0 {
            return None;
        }
        let mut unsure = touches(&line.written, address, end);
        // Check flights currently being landed (`in_hand`) first, then O(1) lookup
        // in `pending_by_addr` (keyed by 8-byte qword) + rare `wide_pending_writes`.
        for &(at, what, n) in &line.in_hand {
            if at >= end || address >= at + n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if at == address && n >= bytes => {
                    if wait.holds_for(v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some([0; 2]);
                    }
                }
                _ => unsure = true,
            }
        }
        if line.pending_write_count != 0 {
            let mut check_entries = |entries: &[(Option<(usize, u64, u64)>, usize, crate::queue::Written, usize)]| -> Option<[u64; 2]> {
                for &(by, at, what, n) in entries {
                    if at >= end || address >= at + n {
                        continue;
                    }
                    match what {
                        crate::queue::Written::Value(v) if at == address && n >= bytes => {
                            if wait.holds_for(v) {
                                LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                                let mut after = [0; 2];
                                if let Some((queue, fence, mark)) = by {
                                    after[queue] = if mark == 0 { fence } else { mark.min(fence) };
                                    crate::queues::met_at(mark != 0 && mark < fence);
                                }
                                return Some(after);
                            }
                        }
                        _ => unsure = true,
                    }
                }
                None
            };
            if let Some(map) = &line.pending_by_addr {
                let first_q = address & !7;
                let last_q = end.saturating_sub(1) & !7;
                let mut q = first_q;
                loop {
                    if let Some(entries) = map.get(&q)
                        && let Some(after) = check_entries(entries)
                    {
                        return Some(after);
                    }
                    if q >= last_q {
                        break;
                    }
                    q += 8;
                }
            }
            if !line.wide_pending_writes.is_empty()
                && let Some(after) = check_entries(&line.wide_pending_writes)
            {
                return Some(after);
            }
        }
        if !unsure {
            return None;
        }
    }
    settle_now(WHY_VALUE);
    wait.met().then_some([0; 2])
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    crate::queue::drain_submit_lane();
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    drop(locking);
    host.settle(&mut submitted, why);
}

/// Wakes `larp-late-wait` asynchronously so it calls `queue::release_held`
/// without blocking `larp-submit` on `RELEASING`.
pub(crate) fn poke_late_helper() {
    if !late() {
        return;
    }
    late_threads();
    {
        let mut l = line();
        l.poke = true;
    }
    LINE_MOVED.notify_one();
}

/// [`settle_now`] for a fence the title blocks on.
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Since the last frame-rate line, with [`late`]: the most host lists
/// waiting in [`Line::landed`] at once, and the longest time in
/// microseconds from a flight's landing to the reset of its lists.
static LAND_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The lander ([`late`]): resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
type AvSetMmThreadCharacteristicsWFn =
    unsafe extern "system" fn(*const u16, *mut u32) -> *mut std::ffi::c_void;
type AvRevertMmThreadCharacteristicsFn =
    unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;

struct AvrtFns {
    set: AvSetMmThreadCharacteristicsWFn,
    revert: AvRevertMmThreadCharacteristicsFn,
}

/// Dynamically resolves `avrt.dll` MMCSS entry points (`LoadLibraryW` +
/// `GetProcAddress`) so `avrt.dll` never becomes a static PE import.
fn avrt_fns() -> Option<&'static AvrtFns> {
    static FNS: OnceLock<Option<AvrtFns>> = OnceLock::new();
    FNS.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::s;
        // SAFETY: `avrt.dll` stays loaded for process lifetime; both symbol
        // signatures match Win32 MMCSS (`AvSetMmThreadCharacteristicsW` /
        // `AvRevertMmThreadCharacteristics`).
        unsafe {
            let module = LoadLibraryW(w!("avrt.dll")).ok()?;
            let set_sym = GetProcAddress(module, s!("AvSetMmThreadCharacteristicsW"))?;
            let revert_sym = GetProcAddress(module, s!("AvRevertMmThreadCharacteristics"))?;
            Some(AvrtFns {
                set: std::mem::transmute::<_, AvSetMmThreadCharacteristicsWFn>(set_sym),
                revert: std::mem::transmute::<_, AvRevertMmThreadCharacteristicsFn>(revert_sym),
            })
        }
    })
    .as_ref()
}

/// RAII guard reverting dynamic `"Games"` MMCSS thread registration on drop.
#[must_use]
pub(crate) struct MmcssGuard {
    task_handle: Option<*mut std::ffi::c_void>,
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if let (Some(handle), Some(fns)) = (self.task_handle.take(), avrt_fns()) {
            // SAFETY: `handle` came from `AvSetMmThreadCharacteristicsW` on this thread.
            unsafe {
                let _ = (fns.revert)(handle);
            }
        }
    }
}

/// Elevates the current worker thread via dynamic `avrt.dll` MMCSS `"Games"`
/// when natively available, falling back to `THREAD_PRIORITY_ABOVE_NORMAL`.
pub(crate) fn boost_mmcss_games() -> MmcssGuard {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    if !on_wine()
        && let Some(fns) = avrt_fns()
    {
        let mut task_index = 0u32;
        // SAFETY: `w!("Games")` is null-terminated UTF-16 and `task_index` is valid.
        let handle = unsafe { (fns.set)(w!("Games").as_ptr(), &mut task_index) };
        if !handle.is_null() {
            return MmcssGuard {
                task_handle: Some(handle),
            };
        }
    }
    // SAFETY: valid pseudo-handle to the current thread.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    MmcssGuard { task_handle: None }
}

fn lander() {
    frame_thread();
    // Run at ABOVE_NORMAL (below MMCSS "Games" submit thread, above NORMAL recording
    // threads and BELOW_NORMAL bulk workers) so landed-list recycling never starves
    // allocator/list reuse or spikes `Land` to 4-6 ms during heavy streaming bursts.
    // SAFETY: valid pseudo-handle for current thread.
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    loop {
        let landed = {
            let mut line = line();
            while line.landed.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut line.landed)
        };
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Land);
        let earliest = landed.iter().map(|(at, _, _)| *at).min();
        let batch: Vec<_> = landed.into_iter().map(|(_, lists, order)| (lists, order)).collect();
        crate::list::recycle_batch(batch);
        if let Some(at) = earliest {
            LAND_STATS[1].fetch_max(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        reap_finished_small_and_copy_lists(FINISHED.load(Ordering::Acquire));
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls ([`late`]; it takes locks a waiter may
/// hold). It never ends; the process ends it.
fn late_helper() {
    frame_thread();
    // SAFETY: valid pseudo-handle for current thread; keep held-queue wakeups
    // ahead of NORMAL recording and BELOW_NORMAL bulk threads.
    unsafe {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
    }
    loop {
        {
            let mut line = line();
            while !line.poke {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        let _zone = larp_tracy::zone!("queues looked at after a landing");
        crate::queue::release_held(false, crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of [`late`], once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("larp-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        tracing::debug!("submissions: sent to the card without a wait for each, landed by a thread of their own");
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("larp-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
    });
}

/// With [`late`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    if line.line.iter().any(|item| matches!(item, Late::Run(f) if f.queue == crate::queues::COMPUTE)) {
        crate::queues::settled();
    }
    let was_working = working(false);
    let zone = crate::submitzones::within(crate::submitzones::Kind::Landings);
    let waiting = std::time::Instant::now();
    let noted = crate::stall::doing(crate::stall::Doing::LineWait, why as u64);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(noted);
    drop(line);
    drop(zone);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    crate::hitch::record_settle(why, us);
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`late`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`late`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists is left to [`lander`], looking at what queues hold to
/// [`late_helper`].
fn relay_worker() {
    frame_thread();
    let _mmcss = boost_mmcss_games();
    let Some(host) = host() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::own_thread();
    // Its merges spread over threads are counted apart from the submitting
    // thread's refreshes and snapshots.
    crate::shadow::wide_behind();
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                // SAFETY: plain queries.
                let completed = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
                // Short-circuit scan directly over `line.line` (O(landed) instead of
                // cloning all 50-300+ in-flight entries on every wakeup).
                let mut n = line.line.len();
                let mut first_pending: Option<(usize, u64)> = None;
                for (idx, item) in line.line.iter().enumerate() {
                    if let Late::Run(flight) = item
                        && flight.fence > completed[flight.queue]
                    {
                        n = idx;
                        first_pending = Some((flight.queue, flight.fence));
                        break;
                    }
                }
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(first_pending.unwrap_or((crate::queues::GRAPHICS, 0)));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                if crate::queue::ahead::on() {
                    let any_effects = items.iter().any(|l| matches!(l, Late::Run(f) if f.effects));
                    BATCH_EFFECTS.store(any_effects, Ordering::Relaxed);
                    crate::queue::ahead::landing(|fence, value| {
                        let mut effects = false;
                        for item in &items {
                            match item {
                                Late::Run(f) => effects |= f.effects,
                                Late::Signal(f, v) if *f == fence && crate::queue::ahead::reached(*v, value) => {
                                    return effects;
                                }
                                _ => {}
                            }
                        }
                        effects
                    });
                }
                line.in_hand.clear();
                line.in_hand.extend(items.iter().filter_map(|l| match l {
                    Late::Write(at, what, bytes, _) => Some((*at, *what, *bytes)),
                    _ => None,
                }));
                line.rebuild_pending_writes();
                line.sync_late_met_active();
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err((queue, target)) => {
                let waiting = std::time::Instant::now();
                // SAFETY: the flight's queue's fence and this thread's event.
                let waited = unsafe {
                    host.fences[queue].SetEventOnCompletion(target, event).map(|()| {
                        wait_card(event, "the relay");
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`late`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("relay: hand back what shaders wrote");
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::debug!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles, {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         another copy {:.1}), a step of ours {:.1}, lists in the air {:.1}, \
         a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        s[WHY_MOST],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let most = LAND_STATS[0].swap(0, Ordering::Relaxed);
        let longest = LAND_STATS[1].swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let r = crate::queue::release_waited().map(|us| us as f64 / 1000.0 / frames);
        tracing::debug!(
            "landed lists: at most {most} waiting at once for their reset, {longest:.2} ms the longest from a landing to its reset; \
             waiting to look at what queues hold, per frame: the title's queue calls {:.2} ms, its presents {:.2}, \
             fence signals {:.2}, the thread that looks after a landing {:.2}, the memory value watcher {:.2}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
        );
    }
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::debug!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_FENCE],
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<u64> = READ_SETTLES.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        let n = r[0].max(1) as f64;
        tracing::debug!(
            "settles for title memory read per frame (with the relay): {:.1}, each {:.1} ms; flights in the air when \
             one began {:.1}, still in the air when it ended {:.1} (the card kept busy behind it), {:.1} of them \
             left nothing in the air (the card idle until the next submission is prepared); {:.1} ms of the \
             relay's waits for fetches of card copies' pieces ended inside them (a fetch runs behind every flight \
             sent before it, so pieces come down inside their own flight where they can); \
             of the settling submissions' steps, {:.0} of {:.0} came before the first one the flights block (those \
             could be done while waiting); settles for the sweep (at least {} ms apart): {:.2} a frame, {:.1} \
             ms a frame",
            r[0] as f64 / frames,
            r[3] as f64 / 1e3 / n,
            r[1] as f64 / n,
            r[2] as f64 / n,
            r[5] as f64 / frames,
            r[4] as f64 / 1e3 / frames,
            r[8] as f64 / n,
            r[9] as f64 / n,
            SWEEP_SETTLE_MS,
            r[6] as f64 / frames,
            r[7] as f64 / 1e3 / frames,
        );
        let l: Vec<u64> = FILL_LATE.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  fills of upload memory that met flights' writes when their submission began, per frame \
             (on: {}): {:.1}; done on the card in their list's prelude {:.1} ({:.3} MB, in {:.1} \
             lists' preludes, each a barrier that waits for the work before it, the copies and a barrier for the \
             scratch); the others on the CPU after the flights they meet: before their list's steps {:.1} waits \
             ({:.1} ms), the rest found those flights landed by then",
            u8::from(fill_late()),
            l[3] as f64 / frames,
            l[0] as f64 / frames,
            l[4] as f64 / 1e6 / frames,
            l[5] as f64 / frames,
            l[1] as f64 / frames,
            l[2] as f64 / 1e3 / frames,
        );
        tracing::debug!(
            "  tables' constant views in the fed graphics heap, read in the heap view with no copy: {:.1} a frame",
            CONSTANTS_IN_PLACE.swap(0, Ordering::Relaxed) as f64 / frames,
        );
        let c: Vec<f64> = CARD_CONSTANTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  constant views of bytes in a buffer on the card, a frame: tables' views of what flights write {:.1} \
             bound where they are, {:.1} copied on the card for not lying on 256 bytes, {:.1} for the view's room; \
             of memory the GPU owns {:.1} bound where they are, {:.1} copied for not lying on 256 bytes, {:.1} for \
             the view's room; root views of memory the GPU owns not on 256 bytes, copied {:.1}; of the tables' \
             views not on 256 bytes of their host buffer, {:.1} at a title address on 256 bytes, {:.1} inside a \
             piece: {:.1} filled on the CPU from its system copy (no copy), and copied on the card {:.1} of a \
             piece a program was declared to write, {:.1} with no scratch memory (a copy on the card is three \
             legacy barrier calls and ends an open render pass)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
        );
        let w: Vec<f64> = WIDE_REFRESH.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        let lw: Vec<f64> = crate::watch::LOCK_WAITS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        tracing::debug!(
            "the refreshes spread over threads per frame: {:.1} flushes, {:.1} ms of wall time, \
             {:.0} jobs (a copy each) of {:.1} ms in all (so {:.1} threads at once on average), the longest job of each \
             flush {:.1} ms summed, the submitting thread in jobs itself {:.1} ms (it stood {:.1} ms waiting for the \
             others); waits for the guards' lock {:.1} ms ({:.0} of 0.1 ms or more), for the write-watch journal's {:.1} \
             ms ({:.0}), all threads",
            w[0] / frames,
            w[1] / 1e3 / frames,
            w[2] / frames,
            w[3] / 1e3 / frames,
            w[3] / w[1].max(1.0),
            w[4] / 1e3 / frames,
            w[5] / 1e3 / frames,
            (w[1] - w[5]).max(0.0) / 1e3 / frames,
            lw[0] / 1e3 / frames,
            lw[2] / frames,
            lw[1] / 1e3 / frames,
            lw[3] / frames,
        );
        let p = crate::shadow::wide_stats().map(|v| v as f64);
        let notes = crate::stall::notes();
        tracing::debug!(
            "  the threads kept for work spread over threads, per frame: calls from the submitting side {:.1}, {:.1} ms \
             of wall time, {:.1} ms of it waiting for the kept threads after its own jobs; calls from the thread that \
             lands flights {:.1}, {:.1} ms, {:.1} ms waiting; jobs of another call run by a caller {:.1}; the stall \
             diagnostic's notes {:.0} and lock takers noted {:.0}",
            p[0] / frames,
            p[1] / 1e3 / frames,
            p[2] / 1e3 / frames,
            p[3] / frames,
            p[4] / 1e3 / frames,
            p[5] / 1e3 / frames,
            p[6] / frames,
            notes[0] as f64 / frames,
            notes[1] as f64 / frames,
        );
        let g = crate::shadow::gaps_stats().map(|v| v as f64);
        tracing::debug!(
            "  refreshes around ranges shaders of flights in the air may be writing, per frame: {:.0}, in {:.0} gaps",
            g[0] / frames,
            g[1] / frames,
        );
        let d = crate::shadow::snap_stats().map(|v| v as f64);
        tracing::debug!(
            "  shader-written ranges declared per frame: {:.0} declarations (their time: the phase \
             \"submission: shader-written ranges declared\"; {:.1} ms waiting for the copy's declared ranges' lock, {:.1} for the flights' counts', {:.1} for the snapshot's), each finding {:.1} \
             declared ranges and {:.1} flights' counted ranges in its copy on average; {:.0} found the snapshot's memory \
             without its lock, {:.1} snapshot buffers made ({:.1} ms); {:.1} MB noted for snapshots, taken in {:.1} \
             takings of {:.1} ms",
            d[0] / frames,
            d[2] / 1e3 / frames,
            d[3] / 1e3 / frames,
            d[4] / 1e3 / frames,
            d[1] / d[0].max(1.0),
            d[11] / d[0].max(1.0),
            d[12] / frames,
            d[6] / frames,
            d[7] / 1e3 / frames,
            d[10] / 1e6 / frames,
            d[8] / frames,
            d[9] / 1e3 / frames,
        );
        let k: Vec<[f64; 2]> = crate::safecopy::NOT_IN_PLACE
            .iter()
            .map(|r| [r[0].swap(0, Ordering::Relaxed) as f64 / frames, r[1].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames])
            .collect();
        tracing::debug!(
            "reads of title memory through the kernel per frame, by why not in place: into title memory {:.0} \
             ({:.1} MB), the runtime changing the mapping {:.0} ({:.1} MB), the guards' lock held {:.0} ({:.1} MB), view \
             memory not read-only by us now (open for writing, absent, an alias) {:.0} ({:.1} MB), memory the guards \
             do not keep (write-watched heaps, windows) {:.0} ({:.1} MB)",
            k[0][0], k[0][1], k[2][0], k[2][1], k[3][0], k[3][1], k[4][0], k[4][1], k[5][0], k[5][1],
        );
        let c: Vec<u64> = CARD_ORDER.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  done on the card in queue order instead of settling, per frame: title buffer copies whose bytes \
             flights write (on: {}) {:.1} ({:.3} MB; with {:.1} card copies of their bytes into other \
             copies over the destination that the submission refreshes after the copy), {:.1} left to the settle; \
             refreshes over bytes another copy's shaders write (on: {}) {:.1} followed by card \
             copies ({:.3} MB; {:.1} of them of copies not in the card's memory: windows), {:.1} left to the settle \
             (the first ones of each kind are said once, with why); {:.1} steps taken off the plan after the asking \
             (the title wrote their source under the flights' writes: copies, refreshes and fills), \
             and the waits that made {:.1} ms",
            u8::from(copy_late()),
            c[0] as f64 / frames,
            c[1] as f64 / 1e6 / frames,
            c[8] as f64 / frames,
            c[2] as f64 / frames,
            u8::from(refresh_late()),
            c[3] as f64 / frames,
            c[4] as f64 / 1e6 / frames,
            c[9] as f64 / frames,
            c[5] as f64 / frames,
            c[6] as f64 / frames,
            c[7] as f64 / 1e3 / frames,
        );
        let r: Vec<f64> = RECHECK.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  steps taken off the plan after the asking, per frame, by why their source counted as written under \
             the flights' writes (not write-watched / the asking did not cover it / a 64 KiB page of it written \
             since the copy took it): title buffer copies {:.1} / {:.1} / {:.1}, refreshes (by piece) {:.1} / {:.1} / \
             {:.1}, fills {:.1} / {:.1} / {:.1}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
        );
        let f: Vec<u64> = READ_FIRST.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  the first blocked step of those settles, per frame: a fill of upload memory only one host copy's \
             shaders may write {:.1} (a copy on the card behind the flights could take it without the settle), \
             another fill {:.1}, a title buffer copy {:.1}, a read of ours {:.1}, a refresh of a copy over bytes \
             another copy's shaders write {:.1}, a step that may write title memory {:.1}; it read {:.3} MB on \
             average, and met {:.1} MB of declared shader writes",
            f[0] as f64 / frames,
            f[1] as f64 / frames,
            f[2] as f64 / frames,
            f[3] as f64 / frames,
            f[4] as f64 / frames,
            f[5] as f64 / frames,
            f[6] as f64 / 1e6 / n,
            f[7] as f64 / 1e6 / n,
        );
    }
    {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "the relay per frame: {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if inflight_fetch() {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::debug!(
                "card copies' pieces fetched inside their flights per frame: {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched after their flight (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
    }
    {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::debug!(
            "title bytes put in under flights' shader writes per frame: {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// Uses an O(1) `FastMap` by `Arc` pointer (replacing O(N^2) linear `Vec::find`)
/// while preserving exact insertion order (`larpcity/larp` #1447 / `larp-dilih` `c39a5354`).
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut index: FastMap<usize, usize> = FastMap::default();
    let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        let range = (address, address + len);
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if let Some(&pos) = index.get(&key) {
            let ranges = &mut back[pos].1;
            if !ranges.contains(&range) {
                ranges.push(range);
            }
        } else {
            let pos = back.len();
            index.insert(key, pos);
            back.push((shadow.clone(), vec![range]));
        }
    };
    for list in runs {
        if list.has_gpu_write.load(Ordering::Relaxed) {
            for step in &list.deferred().copies {
                if let Step::GpuWrite(shadow, address, len) = step {
                    add(shadow, *address, *len);
                }
            }
        }
        // What the list's card copies write ([`copy_late`]).
        if list.has_card_declared.load(Ordering::Relaxed) {
            for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                add(shadow, *address, *len);
            }
        }
    }
    back
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    // Diagnostics: the constants the list read in the heap view, against
    // what they held at its submission.
    #[cfg(feature = "diagnostics")]
    list.deferred().heap_constants.compare();
    if !list.has_backs.load(Ordering::Relaxed) {
        return;
    }
    let (texture_backs, readback_backs, backs) = {
        let mut d = list.deferred();
        (
            std::mem::take(&mut d.texture_backs),
            std::mem::take(&mut d.readback_backs),
            std::mem::take(&mut d.backs),
        )
    };
    if !texture_backs.is_empty() {
        crate::copyback::ran(texture_backs);
    }
    if !readback_backs.is_empty() {
        crate::copyback::readbacks::land(readback_backs);
    }
    for (buffer, at, [row, rows, pitch]) in &backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("hand back what shaders wrote");
    // Every range first (the pieces that differ, found on several threads),
    // then the merges, in order. Each byte compared once: the world
    // declares dozens of views of its 174 MB heap that overlap almost
    // entirely, and comparing every one whole was gigabytes a frame
    // (0.3-0.5 s) for the few MB shaders wrote. Only ranges that overlap or
    // touch are joined: what lies between two was not given to shaders
    // (the snapshot does not hold it).
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            continue;
        }
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let written = shadow.copy_back_with(*from, to - from, found);
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
    }
    for (shadow, declared) in back {
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); cached in `crate::hostcaps`.
    pub(crate) fn mesh_shaders(&self) -> bool {
        crate::hostcaps::of(&self.device).mesh
    }

    /// The host device as `ID3D12Device10` if it reports relaxed format
    /// casting (`D3D12_OPTIONS12.RelaxedFormatCastingSupported`): what makes
    /// a texture castable to formats outside its family
    /// (`crate::formatviews`); with the answer and whether the device has
    /// that interface. Asked once.
    pub(crate) fn format_casting(&self) -> (Option<&'static ID3D12Device10>, bool, bool) {
        static CASTING: OnceLock<(Option<ID3D12Device10>, bool, bool)> = OnceLock::new();
        let (device, relaxed, device10) = CASTING.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let relaxed = ok && options.RelaxedFormatCastingSupported.as_bool();
            let device = self.device.cast::<ID3D12Device10>().ok();
            let device10 = device.is_some();
            (device.filter(|_| relaxed), relaxed, device10)
        });
        (device.as_ref(), *relaxed, *device10)
    }

    /// The host device as `ID3D12Device10`, whose creation calls take a
    /// texture's first layout (`crate::resource` `host_texture`).
    pub(crate) fn device10(&self) -> Option<&'static ID3D12Device10> {
        static DEVICE: OnceLock<Option<ID3D12Device10>> = OnceLock::new();
        DEVICE.get_or_init(|| self.device.cast().ok()).as_ref()
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host device: depth bounds test");
            supported
        })
    }

    /// Variable-rate shading capabilities (`D3D12_FEATURE_D3D12_OPTIONS6`):
    /// `(tier, shading_rate_image_tile_size, additional_shading_rates_supported)`.
    pub(crate) fn vrs_caps(&self) -> (D3D12_VARIABLE_SHADING_RATE_TIER, u32, bool) {
        static CAPS: OnceLock<(D3D12_VARIABLE_SHADING_RATE_TIER, u32, bool)> = OnceLock::new();
        *CAPS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS6::default();
            // SAFETY: writes `options` of its size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS6,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let caps = if ok {
                (
                    options.VariableShadingRateTier,
                    options.ShadingRateImageTileSize,
                    options.AdditionalShadingRatesSupported.as_bool(),
                )
            } else {
                (D3D12_VARIABLE_SHADING_RATE_TIER_NOT_SUPPORTED, 0, false)
            };
            tracing::info!(
                tier = caps.0.0,
                tile_size = caps.1,
                additional_rates = caps.2,
                "host device: variable-rate shading"
            );
            caps
        })
    }

    /// A new direct list, open for recording on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.new_list_of(crate::allocators::DIRECT)
    }

    /// A new list of `kind` (`crate::allocators::{DIRECT, COMPUTE}`), open for recording.
    #[track_caller]
    pub(crate) fn new_list_of(&self, kind: usize) -> windows::core::Result<HostList> {
        self.counted_list(kind, true)
    }

    /// A new list of `kind`, closed and on no allocator.
    #[track_caller]
    pub(crate) fn new_closed_list_of(&self, kind: usize) -> windows::core::Result<HostList> {
        self.counted_list(kind, false)
    }

    #[track_caller]
    fn counted_list(&self, kind: usize, open: bool) -> windows::core::Result<HostList> {
        crate::made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(kind, open);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    #[track_caller]
    fn own_pair(&self) -> Option<Prelude> {
        self.own_pair_of(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }

    #[track_caller]
    fn own_pair_of(&self, list_type: D3D12_COMMAND_LIST_TYPE) -> Option<Prelude> {
        crate::made::at("allocator and list", 0);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(list_type)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, list_type, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    #[track_caller]
    fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        crate::made::at(if kind == crate::allocators::COPY { "copy list" } else { "list" }, 0);
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's prelude or list behind,
    /// counted as a prelude ([`LISTS`]).
    #[track_caller]
    fn prelude_list_of(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        self.closed_list(kind)
    }

    /// A host list of `kind`, open on one of this thread's allocators or closed on
    /// none.
    fn make_list(&self, kind: usize, open: bool) -> windows::core::Result<HostList> {
        let _zone = larp_tracy::zone!("host list made");
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(kind, &self.device)?;
            (Some(lease), list)
        } else {
            (None, crate::allocators::closed_list(kind, &self.device)?)
        };
        {
            let prelude = OnceLock::new();
            #[cfg(feature = "diagnostics")]
            crate::passes::watch(&list);
            let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
            let list9 = list.cast::<ID3D12GraphicsCommandList9>().ok();
            Ok(HostList {
                list,
                list7,
                list9,
                alloc_kind: kind,
                rt_boundary: Mutex::default(),
                has_rt_wait: std::sync::atomic::AtomicBool::new(false),
                has_rt_boundary: std::sync::atomic::AtomicBool::new(false),
                deferred: FastMutex::default(),
                lately_gen: std::sync::atomic::AtomicU16::new(1),
                held_lately: [const { std::sync::atomic::AtomicUsize::new(0) }; HELD_LATELY],
                kept_lately: [const { std::sync::atomic::AtomicUsize::new(0) }; HELD_LATELY],
                pipe_ids: [const { std::sync::atomic::AtomicU32::new(0) }; PIPE_RING],
                pipe_count: std::sync::atomic::AtomicU32::new(0),
                last_pipe: std::sync::atomic::AtomicU32::new(0),
                uses_read_lately: [const { std::sync::atomic::AtomicUsize::new(0) }; USES_LATELY],
                scratch: Mutex::default(),
                has_scratch: std::sync::atomic::AtomicBool::new(false),
                named: Mutex::default(),
                has_named: std::sync::atomic::AtomicBool::new(false),
                entries: Mutex::default(),
                has_entries: std::sync::atomic::AtomicBool::new(false),
                away: Mutex::default(),
                has_away: std::sync::atomic::AtomicBool::new(false),
                dirty: std::sync::atomic::AtomicBool::new(lease.is_some()),
                gpu_work: std::sync::atomic::AtomicU8::new(GPU_EMPTY),
                stage_state: std::sync::atomic::AtomicU8::new(crate::barriers::STAGE_ALL),
            last_global_valid: std::sync::atomic::AtomicBool::new(false),
            last_global: [const { std::sync::atomic::AtomicU32::new(0) }; 4],
                synced_twin: Mutex::new(None),
                has_synced_twin: std::sync::atomic::AtomicBool::new(false),
                barrier_batches: Mutex::default(),
                has_barriers: std::sync::atomic::AtomicBool::new(false),
                twins: Mutex::default(),
                has_twins: std::sync::atomic::AtomicBool::new(false),
                has_card_reads: std::sync::atomic::AtomicBool::new(false),
                has_card_constants: std::sync::atomic::AtomicBool::new(false),
                has_notes: std::sync::atomic::AtomicBool::new(false),
                has_card_declared: std::sync::atomic::AtomicBool::new(false),
                has_card_closed: std::sync::atomic::AtomicBool::new(false),
                has_card_fills: std::sync::atomic::AtomicBool::new(false),
                has_open_uses: std::sync::atomic::AtomicBool::new(false),
                has_writes: std::sync::atomic::AtomicBool::new(false),
                has_backs: std::sync::atomic::AtomicBool::new(false),
                list_open: std::sync::atomic::AtomicBool::new(lease.is_some()),
                ends_at_write: std::sync::atomic::AtomicBool::new(false),
                has_budget: std::sync::atomic::AtomicBool::new(false),
                has_at_close: std::sync::atomic::AtomicBool::new(false),
                has_gpu_write: std::sync::atomic::AtomicBool::new(false),
                has_staged_dirs: std::sync::atomic::AtomicBool::new(false),
                has_copies: std::sync::atomic::AtomicBool::new(false),
                has_watched_refreshes: std::sync::atomic::AtomicBool::new(false),
                has_copies_held: std::sync::atomic::AtomicBool::new(false),
                has_direct_held: std::sync::atomic::AtomicBool::new(false),
                has_held_spans: std::sync::atomic::AtomicBool::new(false),
                heap_pass_stamp: std::sync::atomic::AtomicU64::new(0),
                pass_state: std::sync::atomic::AtomicU8::new(PASS_STATE_NONE),
                bound_view_heap: std::sync::atomic::AtomicUsize::new(0),
                has_plane_slots: std::sync::atomic::AtomicBool::new(false),
                plane_slots: Mutex::default(),
                uses_changed: std::sync::atomic::AtomicU64::new(0),
                texture_writes: std::sync::atomic::AtomicU64::new(0),
                prelude,
                behind: OnceLock::new(),
                leases: Mutex::new([lease, None, None]),
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                card_constants: Mutex::default(),
                card_reads: Mutex::default(),
                rt_read: std::sync::atomic::AtomicBool::new(false),
                rt_write: std::sync::atomic::AtomicBool::new(false),
                repeat: std::sync::atomic::AtomicU8::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                card_fills: Mutex::default(),
                card_declared: Mutex::default(),
                card_closed: Mutex::default(),
                id: std::sync::atomic::AtomicU64::new(fresh_id()),
                refresh_epoch: std::sync::atomic::AtomicU64::new(0),
                indirect_epoch: std::sync::atomic::AtomicU64::new(0),
                _alive: Counted::new(),
                queries: crate::query::OnList::default(),
                zones: crate::cardzones::OnList::default(),
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                barrier_marks: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send when needed
    /// (diagnostics, performance overlay visible, debug logging, or `LARP_CARD_CLOCK=1`).
    fn card_clock(&self) -> Option<&'static CardClock> {
        static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
        let active = match *OVERRIDE.get_or_init(|| {
            std::env::var("LARP_CARD_CLOCK").ok().map(|v| !matches!(v.trim(), "" | "0" | "false" | "off"))
        }) {
            Some(on) => on,
            None => {
                cfg!(feature = "diagnostics")
                    || crate::overlay::perf::visible()
                    || tracing::enabled!(tracing::Level::DEBUG)
            }
        };
        if !active {
            return None;
        }
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: plain fences on our device.
                let fence = || unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
                let now = std::time::Instant::now();
                Some(CardClock {
                    fences: [fence()?, fence()?],
                    host: self.fences.clone(),
                    state: Mutex::new(ClockState {
                        sent: [0; 2],
                        idle: [Some(now); 2],
                        none: None,
                        waits: Default::default(),
                        held: [None; 2],
                        both: None,
                    }),
                    sent: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                    waits: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                let name = format!("larp-card-clock-{}", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_watch(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its idle times stay 0");
                }
                let name = format!("larp-card-clock-{}-held", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_held(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its held times stay 0");
                }
            }
        });
        Some(clock)
    }

    /// A list for the sends ahead of a submission ([`Host::small_send`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    fn small_list(&self) -> Option<Small> {
        let mut kept = READY_SMALL_LISTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        if kept.is_none() {
            reap_finished_small_and_copy_lists(FINISHED.load(Ordering::Acquire));
            kept = READY_SMALL_LISTS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
        }
        let cmd = match kept {
            Some(cmd) => cmd,
            None => {
                let list = self.closed_list(crate::allocators::DIRECT)?;
                let list7 = list
                    .cast::<ID3D12GraphicsCommandList7>()
                    .unwrap_or_else(|e| fail(format_args!("no host barrier interface ({e})")));
                SmallCmd { list, list7 }
            }
        };
        match crate::submitzones::host(|| crate::allocators::open(crate::allocators::DIRECT, &cmd.list)) {
            Ok(lease) => Some((lease, cmd)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// A list of ours with the title's wait for earlier work as
    /// `crate::barriers::sync_wait` records it, for a title list submitted
    /// again with no reset since ([`Repeat`]): one of the small lists, kept
    /// until submission `number` has finished, so that no list is sent
    /// again while it may be on the card. `None` where no list could be
    /// had, the wait not be recorded or the list not be closed.
    fn sync_list(&self, number: u64) -> Option<ID3D12CommandList> {
        let (lease, cmd) = self.small_list()?;
        crate::cardzones::layer(&cmd.list, false, "layer: title's waits for earlier work, recorded again");
        crate::barriers::sync_on(&cmd.list7);
        crate::cardzones::layer_close(&cmd.list);
        // SAFETY: an open list of ours; closed also where nothing was
        // recorded, as a list kept is.
        let closed = unsafe { cmd.list.Close() }.is_ok();
        let out = closed.then(|| cmd.list.clone().into());
        keep_small(number, (lease, cmd), Vec::new());
        out
    }

    /// Records contiguous maintenance before the next title list or fence,
    /// on the preceding title recording if it still belongs to this group.
    fn flush_prelude(
        &self,
        number: u64,
        prelude: &mut Vec<PreludeWork<CardFill>>,
        lists: &mut Vec<Option<ID3D12CommandList>>,
    ) -> bool {
        if prelude.is_empty() {
            return false;
        }
        self.open_prelude(prelude).close(number, lists);
        true
    }

    fn open_prelude(&self, prelude: &mut Vec<PreludeWork<CardFill>>) -> SubmissionTail<'static> {
        let Some(small) = self.small_list() else {
            fail(format_args!("no host list for the submission prelude"));
        };
        Self::record_prelude(&small.1, prelude);
        SubmissionTail::Prelude(small)
    }

    fn record_prelude(cmd: &SmallCmd, prelude: &mut Vec<PreludeWork<CardFill>>) {
        let list = &cmd.list;
        let list7 = &cmd.list7;
        for work in prelude.drain(..) {
            let name = match &work {
                PreludeWork::Sync => "layer: title's waits for earlier work, recorded again",
                PreludeWork::TitleBarriers(_) => "layer: title's barriers",
                PreludeWork::Fills(_) => "layer: preludes",
            };
            crate::cardzones::layer(list, false, name);
            match work {
                PreludeWork::Sync => crate::barriers::sync_on(list7),
                PreludeWork::TitleBarriers(batches) => {
                    for batch in batches {
                        batch.record(list7);
                    }
                }
                PreludeWork::Fills(fills) => {
                    let mut chunks: FastSet<usize> = FastSet::default();
                    let mut read = Vec::new();
                    // SAFETY: the title lists keep the source and scratch buffers alive through the submission.
                    unsafe {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            ..Default::default()
                        }]);
                        for (chunk, at, shadow, from, len) in fills {
                            list.CopyBufferRegion(&chunk, at, &shadow.buffer, from, len);
                            if chunks.insert(chunk.as_raw() as usize) {
                                read.push(transition(
                                    &chunk,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_GENERIC_READ,
                                ));
                            }
                        }
                        list.ResourceBarrier(&read);
                    }
                }
            }
            crate::cardzones::layer_close(list);
        }
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// Buffer objects' and taken buffers' go to the copy queue
    /// ([`Host::copy_send`]), in the order they were taken, and order
    /// neither host queue: every host submission from this one on goes
    /// behind them ([`Host::behind_copies`]). Each was taken at the title's
    /// event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that.
    /// Early copy-queue kick at the start of [`Host::submit`]: drains already-queued
    /// streamed geometry `pieces`, non-readback buffer objects / taken buffers (~22 MB/frame),
    /// and any queued fed-heap copies onto the copy queue and signals `copy_fence` immediately,
    /// so PCIe DMA (and any required geometry `UpdateTileMappings`) runs in parallel with CPU
    /// submission prep (`object_send`, `AskOnce`, `Steps`, `Preludes`, `TextureSend`) and
    /// typically finishes before `behind_copies()` checks the fence.
    /// Any readback objects are returned untouched to be submitted on the graphics queue
    /// in [`Self::small_and_heap_send`].
    fn early_copy_kick(&self, number: u64, kick_pieces: bool) -> Vec<crate::shadow::OwnedSend> {
        let hitch = crate::hitch::enabled();
        let t0 = hitch.then(std::time::Instant::now);
        let (pieces_fresh, pieces_overwrite) = if kick_pieces {
            crate::pieces::take_split()
        } else {
            (Vec::new(), Vec::new())
        };
        let t1 = hitch.then(std::time::Instant::now);
        let owned_all = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        let t2 = hitch.then(std::time::Instant::now);
        let (owned, up): (Vec<_>, Vec<_>) = owned_all
            .into_iter()
            .partition(|send| send.copy.readback().is_some() || send.copy.is_slab());
        let heap = if crate::heapfeed::queued() {
            crate::heapfeed::take_for_send(number)
        } else {
            None
        };
        let t3 = hitch.then(std::time::Instant::now);
        let n_fresh = pieces_fresh.len();
        let n_over = pieces_overwrite.len();
        let n_pieces = n_fresh + n_over;
        let n_up = up.len();
        let non_pieces = n_up + heap.as_ref().map_or(0, |(q, ..)| q.len());
        let total = n_pieces + non_pieces;
        let mut copy_exec_us = 0u64;
        let mut sparse_us = 0u64;
        let mut stream_exec_us = 0u64;
        if total > 0 {
            if stream_copy_queue_on() {
                // Route rare `filled()` overwrite pieces onto `copy_queue` (which already
                // carries `ahead::copy_barrier`), keeping `stream_copy_queue` 100% free of
                // `GRAPHICS` frame waits!
                let copy_q_count = non_pieces + n_over;
                if copy_q_count > 0 {
                    let tc = hitch.then(std::time::Instant::now);
                    let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
                    let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(copy_q_count);
                    for send in &up {
                        let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                        copies.push(CopyRef {
                            class,
                            to: &send.copy.buffer,
                            from: &send.upload,
                            offset: send.offset,
                            at: send.copy.base(),
                            len: send.len,
                        });
                        if send.tail > 0
                            && let Some(z) = zeros
                        {
                            for (at, len) in zero_pieces(send.len, send.tail) {
                                copies.push(CopyRef {
                                    class,
                                    to: &send.copy.buffer,
                                    from: z,
                                    offset: 0,
                                    at: send.copy.base() + at,
                                    len,
                                });
                            }
                        }
                    }
                    if let Some((ref queued, ref arenas, ref buffer, _)) = heap {
                        copies.extend(queued.iter().map(|q| q.copy_to(buffer, arenas)));
                    }
                    for c in &pieces_overwrite {
                        copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    self.copy_send_refs_on(number, &copies, false, true);
                    drop(copies);
                    let copy_fence_val = self.signal_copies();
                    for send in &up {
                        send.copy.note_copy_fence(copy_fence_val);
                    }
                    if let Some((_, _, _, copy_gen)) = &heap {
                        crate::heapfeed::copy_signaled(*copy_gen, copy_fence_val);
                    }
                    if let Some(tc) = tc {
                        copy_exec_us = tc.elapsed().as_micros() as u64;
                    }
                }
                if !pieces_fresh.is_empty() {
                    let ts0 = hitch.then(std::time::Instant::now);
                    crate::sparse::send(self);
                    let ts1 = hitch.then(std::time::Instant::now);
                    let mut piece_copies: Vec<CopyRef<'_>> = Vec::with_capacity(pieces_fresh.len());
                    for c in &pieces_fresh {
                        piece_copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    // Fresh pieces only occupy newly settled/virgin units: never stall behind GRAPHICS!
                    self.copy_send_refs_on(number, &piece_copies, true, false);
                    drop(piece_copies);
                    self.signal_stream_copies();
                    if let (Some(ts0), Some(ts1)) = (ts0, ts1) {
                        sparse_us = ts1.duration_since(ts0).as_micros() as u64;
                        stream_exec_us = ts1.elapsed().as_micros() as u64;
                    }
                }
            } else {
                let split_for_tiles = n_pieces > 0
                    && non_pieces > 0
                    && (crate::sparse::has_pending() || self.tiles_would_wait());
                if split_for_tiles {
                    let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
                    let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(non_pieces);
                    for send in &up {
                        let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                        copies.push(CopyRef {
                            class,
                            to: &send.copy.buffer,
                            from: &send.upload,
                            offset: send.offset,
                            at: send.copy.base(),
                            len: send.len,
                        });
                        if send.tail > 0
                            && let Some(z) = zeros
                        {
                            for (at, len) in zero_pieces(send.len, send.tail) {
                                copies.push(CopyRef {
                                    class,
                                    to: &send.copy.buffer,
                                    from: z,
                                    offset: 0,
                                    at: send.copy.base() + at,
                                    len,
                                });
                            }
                        }
                    }
                    if let Some((ref queued, ref arenas, ref buffer, _)) = heap {
                        copies.extend(queued.iter().map(|q| q.copy_to(buffer, arenas)));
                    }
                    self.copy_send_refs(number, &copies);
                    drop(copies);
                    crate::sparse::send(self);
                    self.copies_behind_tiles();
                    let mut piece_copies: Vec<CopyRef<'_>> = Vec::with_capacity(n_pieces);
                    for c in pieces_fresh.iter().chain(pieces_overwrite.iter()) {
                        piece_copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    self.copy_send_refs(number, &piece_copies);
                    drop(piece_copies);
                } else {
                    if n_pieces > 0 {
                        crate::sparse::send(self);
                        self.copies_behind_tiles();
                    }
                    let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
                    let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(total);
                    for c in pieces_fresh.iter().chain(pieces_overwrite.iter()) {
                        copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    for send in &up {
                        let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                        copies.push(CopyRef {
                            class,
                            to: &send.copy.buffer,
                            from: &send.upload,
                            offset: send.offset,
                            at: send.copy.base(),
                            len: send.len,
                        });
                        if send.tail > 0
                            && let Some(z) = zeros
                        {
                            for (at, len) in zero_pieces(send.len, send.tail) {
                                copies.push(CopyRef {
                                    class,
                                    to: &send.copy.buffer,
                                    from: z,
                                    offset: 0,
                                    at: send.copy.base() + at,
                                    len,
                                });
                            }
                        }
                    }
                    if let Some((ref queued, ref arenas, ref buffer, _)) = heap {
                        copies.extend(queued.iter().map(|q| q.copy_to(buffer, arenas)));
                    }
                    self.copy_send_refs(number, &copies);
                    drop(copies);
                }
                let copy_fence_val = self.signal_copies();
                for send in &up {
                    send.copy.note_copy_fence(copy_fence_val);
                }
                if let Some((_, _, _, copy_gen)) = &heap {
                    crate::heapfeed::copy_signaled(*copy_gen, copy_fence_val);
                }
            }
            if !pieces_fresh.is_empty() {
                crate::pieces::sent(&pieces_fresh);
            }
            if !pieces_overwrite.is_empty() {
                crate::pieces::sent(&pieces_overwrite);
            }
            let mut retired_bytes: usize = pieces_fresh
                .iter()
                .chain(pieces_overwrite.iter())
                .fold(0usize, |acc, c| acc.saturating_add(c.len as usize));
            let mut retired_up: Vec<ID3D12Resource> = Vec::new();
            let mut retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> =
                Vec::with_capacity(up.len());
            for send in up {
                if send.own_buffer() {
                    retired_bytes = retired_bytes.saturating_add(send.len as usize);
                    retired_up.push(send.upload);
                }
                retired_shadows.push(send.copy);
            }
            if let Some((queued, _arenas, _buffer, _gen)) = heap {
                for q in queued {
                    if let Some(buf) = q.own_buffer {
                        retired_bytes = retired_bytes.saturating_add(q.len as usize);
                        retired_up.push(buf);
                    }
                }
            }
            if n_pieces > 0 || !retired_up.is_empty() || !retired_shadows.is_empty() {
                retire_release(retired_bytes, (pieces_fresh, pieces_overwrite, retired_up, retired_shadows));
            }
        }
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let total_dur = t0.elapsed();
            if total_dur.as_micros() >= 4_000 {
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    frame = crate::frame::current(),
                    total_ms = format_args!("{:.1}", total_dur.as_secs_f64() * 1000.0),
                    pieces_take_ms = format_args!("{:.1}", t1.duration_since(t0).as_secs_f64() * 1000.0),
                    owned_take_ms = format_args!("{:.1}", t2.duration_since(t1).as_secs_f64() * 1000.0),
                    heap_take_ms = format_args!("{:.1}", t3.duration_since(t2).as_secs_f64() * 1000.0),
                    copy_exec_ms = format_args!("{:.1}", copy_exec_us as f64 / 1000.0),
                    sparse_ms = format_args!("{:.1}", sparse_us as f64 / 1000.0),
                    stream_exec_ms = format_args!("{:.1}", stream_exec_us as f64 / 1000.0),
                    n_up,
                    n_pieces,
                    n_over,
                    "early_kick_detail"
                );
            }
        }
        owned
    }

    /// Unified path (`LARP_OPT_COPY_BATCH`): drains disjoint `pieces_send`,
    /// `small_send` (non-readback), and `heapfeed` copies into a single
    /// `copy_send_refs` submission with zero per-copy COM clones and batched retirement.
    fn small_and_heap_send(
        &self,
        number: u64,
        mut early_readbacks: Vec<crate::shadow::OwnedSend>,
        mut pre: Option<&mut PreBatch<'_>>,
    ) {
        let _zone = larp_tracy::zone!("small_and_heap_send");
        let hitch_on = crate::hitch::enabled();
        let t_start = hitch_on.then(std::time::Instant::now);
        // `early_copy_kick` already drained all pieces referenced by this submission's
        // lists (`pieces::make` calls `go_up()` before returning its GPU address). Only
        // re-drain mid-submit if `pieces::filled()` queued an in-place vertex overwrite,
        // halving `stream_copy_queue` WDDM submissions and avoiding spurious backpressure.
        let (pieces, pieces_overwrite) = if crate::pieces::has_filled_copies() {
            crate::pieces::take_with_overwrite()
        } else {
            (Vec::new(), false)
        };
        let owned_all = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        let (mut owned, up): (Vec<_>, Vec<_>) = owned_all
            .into_iter()
            .partition(|send| send.copy.readback().is_some() || send.copy.is_slab());
        if !early_readbacks.is_empty() {
            early_readbacks.append(&mut owned);
            owned = early_readbacks;
        }
        let heap = if crate::heapfeed::queued() {
            crate::heapfeed::take_for_send(number)
        } else {
            None
        };
        let t_after_take = t_start.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
        let n_pieces = pieces.len();
        let n_up = up.len();
        let n_heap = heap.as_ref().map_or(0, |(q, ..)| q.len());
        let n_owned = owned.len();
        struct SmallSendLog {
            start: Option<std::time::Instant>,
            take_us: u64,
            copy_us: u64,
            sig_us: u64,
            owned_us: u64,
            pieces: usize,
            up: usize,
            heap: usize,
            owned: usize,
            stream_q: bool,
        }
        impl Drop for SmallSendLog {
            fn drop(&mut self) {
                if let Some(t0) = self.start {
                    let us = t0.elapsed().as_micros();
                    if us >= 5_000 {
                        tracing::warn!(
                            target: "larp_gpu::hitch",
                            frame = crate::frame::current(),
                            total_ms = format_args!("{:.1}", us as f64 / 1000.0),
                            take_ms = format_args!("{:.1}", self.take_us as f64 / 1000.0),
                            copy_ms = format_args!("{:.1}", self.copy_us as f64 / 1000.0),
                            sig_ms = format_args!("{:.1}", self.sig_us as f64 / 1000.0),
                            owned_ms = format_args!("{:.1}", self.owned_us as f64 / 1000.0),
                            pieces = self.pieces,
                            up = self.up,
                            heap = self.heap,
                            owned = self.owned,
                            stream_q = self.stream_q,
                            "small_send_detail"
                        );
                    }
                }
            }
        }
        let mut _small_log = SmallSendLog {
            start: t_start,
            take_us: t_after_take,
            copy_us: 0,
            sig_us: 0,
            owned_us: 0,
            pieces: n_pieces,
            up: n_up,
            heap: n_heap,
            owned: n_owned,
            stream_q: stream_copy_queue_on(),
        };
        let non_pieces = n_up + n_heap;
        let total = n_pieces + non_pieces;
        if total > 0 {
            if stream_copy_queue_on() {
                if non_pieces > 0 {
                    let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
                    let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(non_pieces);
                    for send in &up {
                        let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                        copies.push(CopyRef {
                            class,
                            to: &send.copy.buffer,
                            from: &send.upload,
                            offset: send.offset,
                            at: send.copy.base(),
                            len: send.len,
                        });
                        if send.tail > 0
                            && let Some(z) = zeros
                        {
                            for (at, len) in zero_pieces(send.len, send.tail) {
                                copies.push(CopyRef {
                                    class,
                                    to: &send.copy.buffer,
                                    from: z,
                                    offset: 0,
                                    at: send.copy.base() + at,
                                    len,
                                });
                            }
                        }
                    }
                    if let Some((ref queued, ref arenas, ref buffer, _)) = heap {
                        copies.extend(queued.iter().map(|q| q.copy_to(buffer, arenas)));
                    }
                    let t_c = hitch_on.then(std::time::Instant::now);
                    self.copy_send_refs_on(number, &copies, false, true);
                    if let Some(t) = t_c {
                        _small_log.copy_us += t.elapsed().as_micros() as u64;
                    }
                    drop(copies);
                    if heap.is_some() || up.iter().any(|s| s.copy.has_direct()) {
                        let t_s = hitch_on.then(std::time::Instant::now);
                        let copy_fence_val = self.signal_copies();
                        if let Some(t) = t_s {
                            _small_log.sig_us += t.elapsed().as_micros() as u64;
                        }
                        for send in &up {
                            send.copy.note_copy_fence(copy_fence_val);
                        }
                        if let Some((_, _, _, copy_gen)) = &heap {
                            crate::heapfeed::copy_signaled(*copy_gen, copy_fence_val);
                        }
                    }
                }
                if !pieces.is_empty() {
                    crate::sparse::send(self);
                    let mut piece_copies: Vec<CopyRef<'_>> = Vec::with_capacity(pieces.len());
                    for c in &pieces {
                        piece_copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    let t_c = hitch_on.then(std::time::Instant::now);
                    self.copy_send_refs_on(number, &piece_copies, true, pieces_overwrite);
                    if let Some(t) = t_c {
                        _small_log.copy_us += t.elapsed().as_micros() as u64;
                    }
                    drop(piece_copies);
                    let t_s = hitch_on.then(std::time::Instant::now);
                    self.signal_stream_copies();
                    if let Some(t) = t_s {
                        _small_log.sig_us += t.elapsed().as_micros() as u64;
                    }
                }
            } else {
                // If `pieces` are waiting behind uncompleted graphics tile mappings,
                // kick the independent `up` + `heap` copies onto the copy queue first
                // so PCIe DMA is never stalled behind graphics `UpdateTileMappings`.
                let split_for_tiles = !pieces.is_empty() && non_pieces > 0 && self.tiles_would_wait();
                if split_for_tiles {
                    let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
                    let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(non_pieces);
                    for send in &up {
                        let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                        copies.push(CopyRef {
                            class,
                            to: &send.copy.buffer,
                            from: &send.upload,
                            offset: send.offset,
                            at: send.copy.base(),
                            len: send.len,
                        });
                        if send.tail > 0
                            && let Some(z) = zeros
                        {
                            for (at, len) in zero_pieces(send.len, send.tail) {
                                copies.push(CopyRef {
                                    class,
                                    to: &send.copy.buffer,
                                    from: z,
                                    offset: 0,
                                    at: send.copy.base() + at,
                                    len,
                                });
                            }
                        }
                    }
                    if let Some((ref queued, ref arenas, ref buffer, _)) = heap {
                        copies.extend(queued.iter().map(|q| q.copy_to(buffer, arenas)));
                    }
                    self.copy_send_refs(number, &copies);
                    drop(copies);
                    crate::sparse::send(self);
                    self.copies_behind_tiles();
                    let mut piece_copies: Vec<CopyRef<'_>> = Vec::with_capacity(pieces.len());
                    for c in &pieces {
                        piece_copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    self.copy_send_refs(number, &piece_copies);
                    drop(piece_copies);
                } else {
                    if !pieces.is_empty() {
                        crate::sparse::send(self);
                        self.copies_behind_tiles();
                    }
                    let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
                    let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(total);
                    for c in &pieces {
                        copies.push(CopyRef {
                            class: c.class,
                            to: &c.to,
                            from: &c.from,
                            offset: c.offset,
                            at: c.at,
                            len: c.len,
                        });
                    }
                    for send in &up {
                        let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                        copies.push(CopyRef {
                            class,
                            to: &send.copy.buffer,
                            from: &send.upload,
                            offset: send.offset,
                            at: send.copy.base(),
                            len: send.len,
                        });
                        if send.tail > 0
                            && let Some(z) = zeros
                        {
                            for (at, len) in zero_pieces(send.len, send.tail) {
                                copies.push(CopyRef {
                                    class,
                                    to: &send.copy.buffer,
                                    from: z,
                                    offset: 0,
                                    at: send.copy.base() + at,
                                    len,
                                });
                            }
                        }
                    }
                    if let Some((ref queued, ref arenas, ref buffer, _)) = heap {
                        copies.extend(queued.iter().map(|q| q.copy_to(buffer, arenas)));
                    }
                    self.copy_send_refs(number, &copies);
                    drop(copies);
                }
                if heap.is_some() || up.iter().any(|s| s.copy.has_direct()) {
                    let copy_fence_val = self.signal_copies();
                    for send in &up {
                        send.copy.note_copy_fence(copy_fence_val);
                    }
                    if let Some((_, _, _, copy_gen)) = &heap {
                        crate::heapfeed::copy_signaled(*copy_gen, copy_fence_val);
                    }
                }
            }
            if !pieces.is_empty() {
                crate::pieces::sent(&pieces);
            }
            let mut retired_bytes: usize = pieces
                .iter()
                .fold(0usize, |acc, c| acc.saturating_add(c.len as usize));
            let mut retired_up: Vec<ID3D12Resource> = Vec::new();
            let mut retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> =
                Vec::with_capacity(up.len());
            for send in up {
                if send.own_buffer() {
                    retired_bytes = retired_bytes.saturating_add(send.len as usize);
                    retired_up.push(send.upload);
                }
                retired_shadows.push(send.copy);
            }
            if let Some((queued, _arenas, _buffer, _gen)) = heap {
                for q in queued {
                    if let Some(buf) = q.own_buffer {
                        retired_bytes = retired_bytes.saturating_add(q.len as usize);
                        retired_up.push(buf);
                    }
                }
            }
            if !pieces.is_empty() || !retired_up.is_empty() || !retired_shadows.is_empty() {
                retire_release(retired_bytes, (pieces, retired_up, retired_shadows));
            }
        }
        if owned.is_empty() {
            return;
        }
        self.graphics_send_mode(crate::queues::SEND_READBACK, pre.is_some(), |t| {
            owned
                .iter()
                .any(|send| send.copy.is_slab() || t.names(std::sync::Arc::as_ptr(&send.copy) as usize))
        });
        let record_owned = |list: &ID3D12GraphicsCommandList| unsafe {
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
            let mut seen_copies = FastSet::default();
            let mut seen_dsts = FastSet::default();
            let mut back_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
            for send in &owned {
                let copy_key = std::sync::Arc::as_ptr(&send.copy) as usize;
                if !seen_copies.insert(copy_key) {
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        ..Default::default()
                    }]);
                }
                list.CopyBufferRegion(
                    &send.copy.buffer,
                    send.copy.base(),
                    &send.upload,
                    send.offset,
                    send.len,
                );
                if send.tail > 0
                    && let Some(z) = self.zeros()
                {
                    for (at, len) in zero_pieces(send.len, send.tail) {
                        list.CopyBufferRegion(&send.copy.buffer, send.copy.base() + at, z, 0, len);
                    }
                }
                if seen_dsts.insert(send.copy.buffer.as_raw() as usize) {
                    back_barriers.push(transition(
                        &send.copy.buffer,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COMMON,
                    ));
                }
            }
            if !back_barriers.is_empty() {
                list.ResourceBarrier(&back_barriers);
            }
        };
        let t_own = hitch_on.then(std::time::Instant::now);
        let standalone = if let Some(batch) = pre.as_deref_mut() {
            record_owned(batch.list());
            None
        } else {
            let Some((lease, cmd)) = self.small_list() else {
                fail(format_args!("no host list to send readback/slab objects' bytes up"));
            };
            crate::cardzones::layer(&cmd.list, true, "layer: readback and slab objects' bytes up");
            record_owned(&cmd.list);
            crate::cardzones::layer_close(&cmd.list);
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    cmd.list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(cmd.list.clone().into())]);
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("readback/slab objects' bytes could not be sent up ({e})"));
            }
            self.card_sent(crate::queues::GRAPHICS);
            Some((lease, cmd))
        };
        if let Some(t) = t_own {
            _small_log.owned_us += t.elapsed().as_micros() as u64;
        }
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::with_capacity(owned.len());
        let mut retired_up: Vec<ID3D12Resource> = Vec::new();
        let mut retired_bytes: usize = 0;
        for send in owned {
            if send.own_buffer() {
                retired_bytes = retired_bytes.saturating_add(send.len as usize);
                retired_up.push(send.upload);
            }
            held.push(send.copy);
        }
        if !retired_up.is_empty() {
            retire_release(retired_bytes, retired_up);
        }
        if let Some(batch) = pre {
            batch.hold_shadows(held);
        } else if let Some(small) = standalone {
            keep_small(number, small, held);
        }
    }

    fn small_send(&self, number: u64) {
        let _zone = larp_tracy::zone!("small_send");
        let owned = if crate::shadow::owned_sends_waiting() { crate::shadow::owned_sends(number) } else { Vec::new() };
        if owned.is_empty() {
            return;
        }
        let (owned, up): (Vec<_>, Vec<_>) = owned
            .into_iter()
            .partition(|send| send.copy.readback().is_some() || send.copy.is_slab());
        if !up.is_empty() {
            let zeros = up.iter().any(|s| s.tail > 0).then(|| self.zeros()).flatten();
            let mut copies: Vec<CopyUp> = Vec::with_capacity(up.len());
            for send in &up {
                let class = if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken };
                copies.push(CopyUp {
                    class,
                    to: send.copy.buffer.clone(),
                    from: send.upload.clone(),
                    offset: send.offset,
                    at: send.copy.base(),
                    len: send.len,
                });
                if send.tail > 0
                    && let Some(z) = zeros
                {
                    for (at, len) in zero_pieces(send.len, send.tail) {
                        copies.push(CopyUp {
                            class,
                            to: send.copy.buffer.clone(),
                            from: z.clone(),
                            offset: 0,
                            at: send.copy.base() + at,
                            len,
                        });
                    }
                }
            }
            self.copy_send(number, &copies);
            if up.iter().any(|s| s.copy.has_direct()) {
                let copy_fence_val = self.signal_copies();
                for send in &up {
                    send.copy.note_copy_fence(copy_fence_val);
                }
            }
            // Until this submission has finished (it is counted started),
            // whose queue runs behind the copies: the copies they go into,
            // and the upload buffers of their own (an arena's piece is kept
            // by its arena until then).
            for send in up {
                if send.own_buffer() {
                    retire(send.upload);
                }
                retire(send.copy);
            }
        }
        if owned.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_READBACK, |t| owned.iter().any(|send| t.names(std::sync::Arc::as_ptr(&send.copy) as usize)));
        let Some((lease, cmd)) = self.small_list() else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        crate::cardzones::layer(&cmd.list, true, "layer: readback objects' bytes up");
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                // What shaders of submissions before wrote, first.
                cmd.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                // In the order they were made: a later one holds later bytes.
                for send in &owned {
                    cmd.list.CopyBufferRegion(&send.copy.buffer, send.copy.base(), &send.upload, send.offset, send.len);
                    if send.tail > 0
                        && let Some(z) = self.zeros()
                    {
                        for (at, len) in zero_pieces(send.len, send.tail) {
                            cmd.list.CopyBufferRegion(&send.copy.buffer, send.copy.base() + at, z, 0, len);
                        }
                    }
                }
                crate::cardzones::layer_close(&cmd.list);
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    cmd.list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(cmd.list.clone().into())]);
                    Ok(())
                })?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("readback objects' bytes could not be sent up ({e})"));
        }
        self.card_sent(crate::queues::GRAPHICS);
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::new();
        for send in owned {
            // Until this submission has finished (it is counted started);
            // an arena's piece is kept by its arena until then.
            if send.own_buffer() {
                retire(send.upload);
            }
            held.push(send.copy);
        }
        keep_small(number, (lease, cmd), held);
    }

    /// A list of the copy queue's for [`Host::copy_send`], open on one of
    /// this thread's copy allocators: one whose submission has finished, or
    /// a new one. [`keep_copy`] keeps it once it is closed and sent.
    fn copy_list(&self) -> Option<CopySmall> {
        let mut kept = READY_COPY_LISTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop();
        if kept.is_none() {
            reap_finished_small_and_copy_lists(FINISHED.load(Ordering::Acquire));
            kept = READY_COPY_LISTS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
        }
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(crate::allocators::COPY)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(crate::allocators::COPY, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "copy queue: no list");
                None
            }
        }
    }

    /// Ahead of submission `number`'s lists, under the submission lock:
    /// `copies` go to the copy queue in the order given, which is the order
    /// their bytes were taken ([`copy_runs`]: a copy all of whose bytes
    /// later ones write is left out; each run is a list of its own and an
    /// `ExecuteCommandLists` call of its own, in order, its copies writing no
    /// byte another copy of the run writes; a byte two runs write is written
    /// by the later run last, the calls finishing in order on the queue).
    /// The copy queue's fence is signalled behind them where the next host
    /// submission's queue goes behind them ([`Host::behind_copies`]), so
    /// that one submission's sends of every class take one signal. The lists
    /// are used again once submission `number` has finished; what they read
    /// and write (the upload buffers and the destinations) is the caller's
    /// to keep until then.
    /// Uploads changed staged address-table entries via the copy queue before
    /// the consuming lists execute (DelusionUMFIX). Zero work when inactive.
    fn stage_memory_directories(
        &self,
        runs: &[&HostList],
        number: u64,
    ) -> Vec<std::sync::Arc<crate::memory::StagedDirectory>> {
        let mut directories = Vec::new();
        if !crate::memory::staging_active() {
            return directories;
        }
        for list in runs {
            if !list.has_staged_dirs.load(Ordering::Relaxed) {
                continue;
            }
            for directory in &list.deferred().staged_directories {
                if !directories.iter().any(|other| std::sync::Arc::ptr_eq(other, directory)) {
                    directories.push(directory.clone());
                }
            }
        }
        for directory in &directories {
            let Some(upload) = directory.prepare(self) else { continue };
            for (fence, value) in self.fences.iter().zip(upload.readers) {
                // SAFETY: live queue and fences; each value was signalled by an earlier submission.
                if value != 0
                    && unsafe { fence.GetCompletedValue() } < value
                    && let Err(e) = unsafe { self.copy_queue.Wait(fence, value) }
                {
                    fail(format_args!(
                        "DelusionUMFIX: copy queue could not wait for address-table readers ({e})"
                    ));
                }
            }
            let copies: Vec<_> = upload
                .spans
                .iter()
                .map(|span| CopyRef {
                    class: CopyClass::Directory,
                    to: &directory.buffer,
                    from: &upload.buffer,
                    at: span.to,
                    offset: span.from,
                    len: span.len,
                })
                .collect();
            self.copy_send_refs(number, &copies);
            drop(copies);
            retire_release(upload.bytes, upload.buffer);
        }
        directories
    }

    pub(crate) fn copy_send(&self, number: u64, copies: &[CopyUp]) {
        if copies.is_empty() {
            return;
        }
        let refs: Vec<CopyRef<'_>> = copies
            .iter()
            .map(|c| CopyRef {
                class: c.class,
                to: &c.to,
                from: &c.from,
                offset: c.offset,
                at: c.at,
                len: c.len,
            })
            .collect();
        self.copy_send_refs(number, &refs);
    }

    pub(crate) fn copy_send_refs(&self, number: u64, copies: &[CopyRef<'_>]) {
        self.copy_send_refs_on(number, copies, false, true);
    }

    fn copy_send_refs_on(&self, number: u64, copies: &[CopyRef<'_>], stream: bool, needs_ahead_barrier: bool) {
        let _zone = larp_tracy::zone!("copy_send");
        if copies.is_empty() {
            return;
        }
        let use_stream = stream && stream_copy_queue_on();
        let target_queue = if use_stream { &self.stream_copy_queue } else { &self.copy_queue };
        let unsignalled = if use_stream { &STREAM_COPIES_UNSIGNALLED } else { &COPIES_UNSIGNALLED };
        // `LARP_FRAME_AHEAD=1`: after an early frame-end release whose card work may
        // still be reading buffers, put a GPU-side wait on the copy queue before DMA.
        // Brand-new `pieces::make()` slots on `stream_copy_queue` (`!needs_ahead_barrier`)
        // cannot be read by Frame N-1 (freed piece units rest until true GPU `FINISHED`),
        // so skipping the `GRAPHICS` wait prevents 49 ms `stream_copy_queue` stalls.
        if needs_ahead_barrier && crate::queue::ahead::on() {
            let q_idx = usize::from(use_stream);
            let completed = ahead_completed();
            let (seen, barrier) = crate::queue::ahead::copy_barrier(q_idx, completed);
            if let Some(targets) = barrier {
                for (queue, &target) in targets.iter().enumerate() {
                    if target > completed[queue] {
                        // SAFETY: our copy queue and host queue's fence at an already-signalled value.
                        if let Err(e) = unsafe { target_queue.Wait(&self.fences[queue], target) } {
                            fail(format_args!("copy queue could not wait for host queue ({e})"));
                        }
                    }
                }
            }
            crate::queue::ahead::copy_sent(q_idx, completed, seen);
        }
        let opt = crate::perf_flags::opt_copy_batch();
        let compacted = if crate::perf_flags::heap_copy_compact() {
            let heap_start = copies
                .iter()
                .rposition(|c| !matches!(c.class, CopyClass::Heap))
                .map_or(0, |i| i + 1);
            if copies.len() - heap_start > 1 {
                compact_heap_copies(copies, heap_start).map(|c| (heap_start, c))
            } else {
                None
            }
        } else {
            None
        };
        let copies_slice = compacted.as_ref().map_or(copies, |(_, c)| c.as_slice());
        // Disjoint fast path (`copy_stream` semantics): when uploads are already
        // monotonically ordered per destination (linear or bounded-interleaved),
        // skip `copy_runs` Vec allocations and stream merged contiguous regions
        // straight into one copy command list.
        if opt && copies_are_disjoint(copies_slice) {
            let Some((lease, list)) = self.copy_list() else {
                fail(format_args!("no list for the copy queue"));
            };
            let mut local = [0u64; 2 * COPY_CLASSES];
            // SAFETY: open copy list; caller keeps buffers live until `number` finishes.
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    let mut i = 0;
                    while i < copies_slice.len() {
                        let first = &copies_slice[i];
                        let mut len = first.len;
                        let to_raw = first.to.as_raw();
                        let from_raw = first.from.as_raw();
                        while i + 1 < copies_slice.len() {
                            let next = &copies_slice[i + 1];
                            if next.class as usize == first.class as usize
                                && next.to.as_raw() == to_raw
                                && next.from.as_raw() == from_raw
                                && first.at.checked_add(len) == Some(next.at)
                                && first.offset.checked_add(len) == Some(next.offset)
                            {
                                len += next.len;
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        list.CopyBufferRegion(first.to, first.at, first.from, first.offset, len);
                        local[2 * first.class as usize] += 1;
                        local[2 * first.class as usize + 1] += len;
                        i += 1;
                    }
                    list.Close()?;
                    crate::heapfeed::flush_wc();
                    target_queue.ExecuteCommandLists(&[Some(list.clone().into())]);
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("copies could not be sent on the copy queue ({e})"));
            }
            keep_copy(number, (lease, list));
            for (idx, val) in local.into_iter().enumerate() {
                if val != 0 {
                    COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
                }
            }
            COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
            unsignalled.store(true, Ordering::Relaxed);
            return;
        }
        let (copies, mut runs, direct_heap_tail): (&[CopyRef<'_>], Vec<Vec<usize>>, &[CopyRef<'_>]) =
            if let Some((heap_start, compacted)) = &compacted {
                // `compacted[*heap_start..]` is already disjoint from `compacted[..*heap_start]`,
                // sorted by destination offset, and coalesced by `compact_heap_copies`:
                // emit it straight into the first list in O(N) without re-sorting in `emit_run`.
                let mut runs = copy_runs(&compacted[..*heap_start]);
                if runs.is_empty() {
                    runs.push(Vec::new());
                }
                (compacted.as_slice(), runs, &compacted[*heap_start..])
            } else {
                (copies, copy_runs(copies), &[])
            };
        if runs.is_empty() {
            return;
        }
        let emit_direct = |list: &ID3D12GraphicsCommandList,
                           tail: &[CopyRef<'_>],
                           local: &mut [u64; 2 * COPY_CLASSES]| unsafe {
            for copy in tail {
                list.CopyBufferRegion(copy.to, copy.at, copy.from, copy.offset, copy.len);
                local[2 * copy.class as usize] += 1;
                local[2 * copy.class as usize + 1] += copy.len;
            }
        };
        let emit_run = |list: &ID3D12GraphicsCommandList,
                        run: &mut [usize],
                        local: &mut [u64; 2 * COPY_CLASSES]| unsafe {
            if opt {
                if run.len() > 2 {
                    run.sort_unstable_by_key(|&i| {
                        let c = &copies[i];
                        (c.to.as_raw() as usize, c.from.as_raw() as usize, c.at)
                    });
                }
                let mut i = 0;
                while i < run.len() {
                    let first = &copies[run[i]];
                    let mut len = first.len;
                    let to_raw = first.to.as_raw();
                    let from_raw = first.from.as_raw();
                    while i + 1 < run.len() {
                        let next = &copies[run[i + 1]];
                        if next.class as usize == first.class as usize
                            && next.to.as_raw() == to_raw
                            && next.from.as_raw() == from_raw
                            && first.at + len == next.at
                            && first.offset + len == next.offset
                        {
                            len += next.len;
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    list.CopyBufferRegion(first.to, first.at, first.from, first.offset, len);
                    local[2 * first.class as usize] += 1;
                    local[2 * first.class as usize + 1] += len;
                    i += 1;
                }
            } else {
                for &idx in run.iter() {
                    let copy = &copies[idx];
                    list.CopyBufferRegion(copy.to, copy.at, copy.from, copy.offset, copy.len);
                    local[2 * copy.class as usize] += 1;
                    local[2 * copy.class as usize + 1] += copy.len;
                }
            }
        };
        let mut first_list: Option<CopySmall> = None;
        if opt && runs.len() > 1 {
            let Some((lease, list)) = self.copy_list() else {
                fail(format_args!("no list for the copy queue"));
            };
            if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
                let global = D3D12_GLOBAL_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC_COPY,
                    SyncAfter: D3D12_BARRIER_SYNC_COPY,
                    AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                    AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
                };
                let group = D3D12_BARRIER_GROUP {
                    Type: D3D12_BARRIER_TYPE_GLOBAL,
                    NumBarriers: 1,
                    Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                };
                let mut local = [0u64; 2 * COPY_CLASSES];
                // SAFETY: `list` is open on this thread's copy allocator; buffers
                // stay live until `number` finishes; global COPY_DEST->COPY_DEST
                // enhanced barrier orders overlapping runs on a COPY queue.
                let sent = unsafe {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        for (r_idx, run) in runs.iter_mut().enumerate() {
                            if r_idx > 0 {
                                list7.Barrier(&[group]);
                            }
                            emit_run(&list, run, &mut local);
                            if r_idx == 0 && !direct_heap_tail.is_empty() {
                                emit_direct(&list, direct_heap_tail, &mut local);
                            }
                        }
                        list.Close()?;
                        crate::heapfeed::flush_wc();
                        target_queue.ExecuteCommandLists(&[Some(list.clone().into())]);
                        Ok(())
                    })
                };
                if let Err(e) = sent {
                    fail(format_args!("copies could not be sent on the copy queue ({e})"));
                }
                keep_copy(number, (lease, list));
                for (idx, val) in local.into_iter().enumerate() {
                    if val != 0 {
                        COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
                    }
                }
                COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
                unsignalled.store(true, Ordering::Relaxed);
                return;
            }
            // Reuse the already-open base list for the first fallback run.
            first_list = Some((lease, list));
        }
        for (r_idx, run) in runs.iter_mut().enumerate() {
            let Some((lease, list)) = first_list.take().or_else(|| self.copy_list()) else {
                fail(format_args!("no list for the copy queue"));
            };
            let mut local = [0u64; 2 * COPY_CLASSES];
            // SAFETY: the list's last submission finished; live buffers (the
            // caller keeps them until this one has).
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    emit_run(&list, run, &mut local);
                    if r_idx == 0 && !direct_heap_tail.is_empty() {
                        emit_direct(&list, direct_heap_tail, &mut local);
                    }
                    list.Close()?;
                    crate::heapfeed::flush_wc();
                    target_queue.ExecuteCommandLists(&[Some(list.clone().into())]);
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("copies could not be sent on the copy queue ({e})"));
            }
            keep_copy(number, (lease, list));
            for (idx, val) in local.into_iter().enumerate() {
                if val != 0 {
                    COPY_COUNTS[idx].fetch_add(val, Ordering::Relaxed);
                }
            }
            COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
            unsignalled.store(true, Ordering::Relaxed);
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copy queue has run everything sent to it so far ([`Host::copy_send`]):
    /// the copy queue's fence signalled behind what it was sent since its
    /// last signal, and a wait on the queue for that value, unless the
    /// queue was told to wait for that much before or the fence has reached
    /// it. Counted ([`COPY_WAITS`]) where the queue was not behind it yet.
    /// Called under the submission lock, as [`Host::copy_send`] is; taken
    /// under the lock of [`Host::copy_waited`], so that whatever any thread
    /// sends to the queue after it returns is behind the copies.
    /// Signals `copy_fence` behind any copy-queue lists submitted since the
    /// last signal. Called both right after [`Self::early_copy_kick`] (so DMA
    /// can complete and signal the fence during CPU prep) and in [`Self::behind_copies`].
    pub(crate) fn signal_copies(&self) -> u64 {
        if COPIES_UNSIGNALLED.swap(false, Ordering::Relaxed) {
            let value = self.copy_sent.load(Ordering::Acquire) + 1;
            // SAFETY: our queue and its fence.
            if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, value) } {
                fail(format_args!("the copy queue's fence could not be signalled ({e})"));
            }
            self.copy_sent.store(value, Ordering::Release);
            COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
            value
        } else {
            self.copy_sent.load(Ordering::Acquire)
        }
    }

    pub(crate) fn signal_stream_copies(&self) -> u64 {
        if STREAM_COPIES_UNSIGNALLED.swap(false, Ordering::Relaxed) {
            let value = self.stream_copy_sent.load(Ordering::Acquire) + 1;
            // SAFETY: our streaming copy queue and its fence.
            if let Err(e) = unsafe { self.stream_copy_queue.Signal(&self.stream_copy_fence, value) } {
                fail(format_args!("the stream copy queue's fence could not be signalled ({e})"));
            }
            self.stream_copy_sent.store(value, Ordering::Release);
            COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
            value
        } else {
            self.stream_copy_sent.load(Ordering::Acquire)
        }
    }

    fn behind_copies(&self, queue: usize) {
        if crate::queue::ahead::on() {
            let completed = ahead_completed();
            if let Some(target) = crate::queue::ahead::queue_barrier(queue, completed) {
                let other = crate::queues::other(queue);
                // SAFETY: our host queue and the other host queue's fence at an already-signalled value.
                if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[other], target) } {
                    fail(format_args!("host queue could not wait for other host queue ({e})"));
                }
            }
        }
        let mut waited_any = false;
        self.signal_copies();
        let value = self.copy_sent.load(Ordering::Acquire);
        if value > self.copy_waited[queue].load(Ordering::Relaxed) {
            self.copy_waited[queue].store(value, Ordering::Relaxed);
            COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
            // SAFETY: a plain query.
            if unsafe { self.copy_fence.GetCompletedValue() } < value {
                // SAFETY: our queue and the copy queue's fence, at a value whose
                // signal is on the copy queue.
                if let Err(e) = unsafe { self.queues[queue].Wait(&self.copy_fence, value) } {
                    fail(format_args!("a host queue could not be told to wait for the copy queue ({e})"));
                }
                COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
                waited_any = true;
            }
        }
        if stream_copy_queue_on() {
            self.signal_stream_copies();
            let s_val = self.stream_copy_sent.load(Ordering::Acquire);
            if s_val > self.stream_copy_waited[queue].load(Ordering::Relaxed) {
                self.stream_copy_waited[queue].store(s_val, Ordering::Relaxed);
                COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
                // SAFETY: a plain query.
                if unsafe { self.stream_copy_fence.GetCompletedValue() } < s_val {
                    if let Err(e) = unsafe { self.queues[queue].Wait(&self.stream_copy_fence, s_val) } {
                        fail(format_args!("a host queue could not be told to wait for the stream copy queue ({e})"));
                    }
                    COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
                    waited_any = true;
                }
            }
        }
        if waited_any {
            crate::cardzones::behind(queue, crate::cardzones::WAIT_COPY);
        }
    }

    /// Ahead of submission `number`'s lists and of everything else of it:
    /// the pieces' bytes waiting to go up (`crate::pieces`), on the copy
    /// queue, as the title's pager puts its page mappings on a copy queue of
    /// its own that nothing orders against its other queues. Every host
    /// submission from this one on goes behind them
    /// ([`Host::behind_copies`]).
    ///
    /// A piece's memory is a chunk of a reserved buffer, mapped on the
    /// graphics queue (`crate::sparse`): the mappings of every chunk taken
    /// so far go out first here, which holds those of every copy taken (a
    /// piece takes its chunks before its bytes are queued), and the copy
    /// queue goes behind them ([`Host::copies_behind_tiles`]).
    fn pieces_send(&self, number: u64) {
        let _zone = larp_tracy::zone!("pieces_send");
        let (copies, pieces_overwrite) = crate::pieces::take_with_overwrite();
        if copies.is_empty() {
            return;
        }
        crate::sparse::send(self);
        if stream_copy_queue_on() {
            let refs: Vec<CopyRef<'_>> = copies
                .iter()
                .map(|c| CopyRef {
                    class: c.class,
                    to: &c.to,
                    from: &c.from,
                    offset: c.offset,
                    at: c.at,
                    len: c.len,
                })
                .collect();
            self.copy_send_refs_on(number, &refs, true, pieces_overwrite);
            self.signal_stream_copies();
        } else {
            self.copies_behind_tiles();
            self.copy_send(number, &copies);
        }
        crate::pieces::sent(&copies);
        // Until this submission has finished (it is counted started), whose
        // queue runs behind the copies: the upload memory, and the buffer
        // written (a piece's own buffer is let go when its piece's release
        // has settled, which can be before the copy has run).
        if crate::perf_flags::opt_copy_batch() {
            retire(copies);
        } else {
            for c in copies {
                retire(c.from);
                retire(c.to);
            }
        }
    }

    /// Ahead of submission `number`'s lists: what waits in
    /// `crate::texevents`. The slots showing textures whose memory was
    /// released keep them for the lists that may still read them
    /// (`crate::texevents::linger`), and are made null last here, once
    /// those have finished; one list moves the textures filled again to
    /// the copy state, copies every upload, and moves every texture of the
    /// drain to the shader-read state, where they stay; then the slots the
    /// events wrote are made, but those held on what they showed
    /// (`crate::texevents::hold`); then the held slots whose texture's
    /// copy now runs before every list that may read them, or whose texture
    /// left the registry.
    fn texture_send(&self, number: u64, mut pre: Option<&mut PreBatch<'_>>) {
        let _zone = larp_tracy::zone!("texture_send");
        let prof = crate::hitch::enabled().then(std::time::Instant::now);
        // The mip handles' first: a handle's slots are made again after its
        // texture's copies, under the same holds.
        self.mips_send(number, pre.as_deref_mut());
        let t_mips = prof.map(|t| t.elapsed());
        let drained = crate::texevents::take();
        let t_take = prof.map(|t| t.elapsed());
        let uploads_n = drained.as_ref().map_or(0, |d| d.uploads.len());
        let mirrors_n = drained.as_ref().map_or(0, |d| d.mirrors.len());
        let unbind_n = drained.as_ref().map_or(0, |d| d.unbind.len());
        let slot_created_before = prof.map(|_| crate::descriptor::host::slot_textures_created());
        let (drain_created, d_unbind, d_uploads, d_mirrors) = if let Some(drained) = drained {
            self.texture_drain(number, drained, pre, prof.is_some())
        } else {
            (0, std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO)
        };
        let t_drain = prof.map(|t| t.elapsed());
        let mut due = crate::texevents::due();
        let due_n = due.len();
        if !due.is_empty() {
            let began = std::time::Instant::now();
            if due.len() >= 16 {
                due.sort_unstable();
                due.dedup();
            }
            if due.len() >= 64 {
                run_parallel_handles(&due, |handle| {
                    crate::descriptor::mirror_now(handle);
                    crate::texevents::tried(handle);
                });
            } else {
                for handle in due {
                    crate::descriptor::mirror_now(handle);
                    crate::texevents::tried(handle);
                }
            }
            crate::texevents::flips_took(began.elapsed().as_micros() as u64);
        }
        let t_due = prof.map(|t| t.elapsed());
        // Last, so that a slot held on a released texture is flipped
        // first: the slots whose released texture no list reads any more.
        for (handle, hosted) in crate::texevents::lingered(finished()) {
            // (A slot shows only a texture that was made.)
            if let Some(texture) = hosted.made()
                && crate::descriptor::unmake_shown(handle, texture)
            {
                crate::slotfree::nulled(
                    handle,
                    false,
                    || "a released texture of the registry".to_string(),
                    || "by the end of a linger".to_string(),
                );
                crate::texevents::nulled();
            }
        }
        if let Some(t0) = prof {
            let total = t0.elapsed();
            if total.as_micros() >= 4_000 {
                let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
                let tm = t_mips.unwrap_or_default();
                let tt = t_take.unwrap_or(tm);
                let td = t_drain.unwrap_or(tt);
                let tu = t_due.unwrap_or(td);
                let slot_created = crate::descriptor::host::slot_textures_created()
                    .saturating_sub(slot_created_before.unwrap_or(0));
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    "texture_send_detail frame={} total_ms={:.1} mips_ms={:.1} take_ms={:.1} drain_ms={:.1} (unbind={:.1} uploads={:.1} mirrors={:.1}) due_ms={:.1} linger_ms={:.1} uploads={uploads_n} mirrors={mirrors_n} unbind={unbind_n} due={due_n} drain_created={drain_created} slot_created={slot_created}",
                    crate::frame::current(),
                    ms(total),
                    ms(tm),
                    ms(tt.saturating_sub(tm)),
                    ms(td.saturating_sub(tt)),
                    ms(d_unbind),
                    ms(d_uploads),
                    ms(d_mirrors),
                    ms(tu.saturating_sub(td)),
                    ms(total.saturating_sub(tu)),
                );
            }
        }
    }

    /// [`Host::texture_send`]'s drain of what the events queued.
    /// Returns `(drain_created, unbind_dur, uploads_dur, mirrors_dur)`.
    fn texture_drain(
        &self,
        number: u64,
        drained: crate::texevents::Drained,
        pre: Option<&mut PreBatch<'_>>,
        timed: bool,
    ) -> (u32, std::time::Duration, std::time::Duration, std::time::Duration) {
        let mut drain_created: u32 = 0;
        let t0 = timed.then(std::time::Instant::now);
        // Slots showing a texture whose memory was released keep it for
        // the lists that may still read them (`crate::texevents::linger_many`).
        crate::texevents::linger_many(drained.unbind, number);
        let t_unbind = t0.map(|t| t.elapsed());
        if !drained.uploads.is_empty() {
            // Fresh textures (`!hosted.ready()`) have never been bound on any
            // in-flight compute list, so only existing textures need to wait
            // behind in-flight compute work.
            let any_ready = drained.uploads.iter().any(|u| u.hosted.ready());
            if any_ready {
                self.graphics_send_mode(crate::queues::SEND_EVENT_TEXTURES, pre.is_some(), |_| false);
            } else if pre.is_none() {
                self.sends_made.store(true, Ordering::Relaxed);
            }
            let read = crate::texevents::shader_read();
            // Each texture moves once to the copy state and once out of it,
            // however many uploads of it the drain has.
            let mut seen = FastSet::default();
            // (Each with its texture, made here if neither the texture
            // thread nor a slot needed it yet; one the host had no memory
            // for has no copy and no state.)
            let textures: Vec<(&crate::texevents::Hosted, &ID3D12Resource)> = drained
                .uploads
                .iter()
                .map(|u| &*u.hosted)
                .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
                .filter_map(|h| {
                    let was_made = h.made().is_some();
                    let tex = h.texture(crate::texevents::Maker::Drain)?;
                    if !was_made {
                        drain_created += 1;
                    }
                    Some((h, tex))
                })
                .collect();
            let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .filter_map(|(h, texture)| {
                    // Recycled textures may start in `SHADER_READ` (`0xC0`) or
                    // `SHADER_READ | COPY_SOURCE` (`0x8C0`) even before `!h.ready()`.
                    let state = if h.ready() { read } else { h.first_state() };
                    (state != D3D12_RESOURCE_STATE_COPY_DEST)
                        .then(|| transition(texture, state, D3D12_RESOURCE_STATE_COPY_DEST))
                })
                .collect();
            // `LARP_PRESENT_QUEUE=1` (part `own`): first-fill texture event uploads go to
            // the dedicated `own` direct queue, handing textures back in COMMON state.
            let first_fill = to_copy.is_empty();
            let moved = first_fill && !textures.is_empty() && presentq::own_moves(self);
            let rest = if moved { D3D12_RESOURCE_STATE_COMMON } else { read };
            let to_read: Vec<D3D12_RESOURCE_BARRIER> =
                textures.iter().map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, rest)).collect();
            let record_tex = |list: &ID3D12GraphicsCommandList| unsafe {
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for upload in &drained.uploads {
                    let Some((buffer, copies)) = upload.copies() else { continue };
                    let Some(texture) = upload.hosted.made() else { continue };
                    for (subresource, footprint) in copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                if !to_read.is_empty() {
                    list.ResourceBarrier(&to_read);
                }
            };
            if !moved
                && let Some(batch) = pre
            {
                record_tex(batch.list());
            } else {
                let Some((lease, cmd)) = self.small_list() else {
                    fail(format_args!("no host list for the texture events' uploads"));
                };
                if !moved {
                    crate::cardzones::layer(&cmd.list, true, "layer: texture uploads");
                }
                record_tex(&cmd.list);
                if !moved {
                    crate::cardzones::layer_close(&cmd.list);
                }
                let sent = unsafe {
                    (|| -> windows::core::Result<bool> {
                        if moved {
                            cmd.list.Close()?;
                            let refilled = textures.iter().any(|(h, _)| h.ready());
                            let moving: Vec<&ID3D12Resource> = textures.iter().map(|(_, t)| *t).collect();
                            crate::submitzones::host(|| presentq::own_send(self, &cmd.list, &moving, read, refilled));
                            return Ok(true);
                        }
                        crate::submitzones::host(|| -> windows::core::Result<()> {
                            cmd.list.Close()?;
                            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(cmd.list.clone().into())]);
                            Ok(())
                        })?;
                        Ok(false)
                    })()
                };
                let batched = match sent {
                    Ok(b) => b,
                    Err(e) => fail(format_args!("the texture events' uploads could not be sent ({e})")),
                };
                keep_small(number, (lease, cmd), Vec::new());
                if !batched {
                    self.card_sent(crate::queues::GRAPHICS);
                }
            }
            for (h, _) in &textures {
                h.set_sent(number);
            }
        }
        // Until this submission has finished (it is counted started).
        retire_unique_upload_buffers(drained.uploads.into_iter().filter_map(|u| u.buffer()));
        let t_uploads = t0.map(|t| t.elapsed());
        let mut mirrors = drained.mirrors;
        if mirrors.len() >= 16 {
            mirrors.sort_unstable();
            mirrors.dedup();
        }
        if mirrors.len() >= 256 {
            run_parallel_handles(&mirrors, crate::descriptor::mirror_now);
        } else {
            let _retire_batch = (mirrors.len() >= 8).then(crate::descriptor::host::batch_retire_guard);
            for handle in mirrors {
                crate::descriptor::mirror_now(handle);
            }
        }
        let t_end = t0.map(|t| t.elapsed());
        let du = t_unbind.unwrap_or_default();
        let dup = t_uploads.unwrap_or(du);
        let dm = t_end.unwrap_or(dup);
        (drain_created, du, dup.saturating_sub(du), dm.saturating_sub(dup))
    }

    /// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
    /// one list makes their queued uploads and card copies in the order
    /// they were queued, each texture moved to the copy state it needs
    /// (destination, or source for a card copy) from the state the last op
    /// left it in (one never drained is in the copy-destination state, one
    /// drained in its resting state, `crate::texevents::Hosted::rest`), and
    /// every texture of the list to its resting state at its end. A texture
    /// that became a handle's
    /// is recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`crate::texevents::handle_shows`:
    /// exchanged while no drain had sent it), and the slots
    /// showing the handle are made again ([`crate::texevents::hold`] keeps
    /// each on its old texture until the new one's copies run before every
    /// list that can read it).
    fn mips_send(&self, number: u64, mut pre: Option<&mut PreBatch<'_>>) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        let hitch_on = crate::hitch::enabled();
        let t_all = hitch_on.then(std::time::Instant::now);
        // The kept textures' look at the card's memory, once a submission.
        crate::mips::submission();
        let t_sub = hitch_on.then(std::time::Instant::now);
        let ops = crate::mips::take_paced();
        if ops.is_empty() {
            if let (Some(t0), Some(t1)) = (t_all, t_sub)
                && t1.duration_since(t0).as_micros() >= 4_000
            {
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    frame = crate::frame::current(),
                    sub_ms = format_args!("{:.1}", t1.duration_since(t0).as_secs_f64() * 1000.0),
                    "mips_send_detail (empty ops, slow submission trim)"
                );
            }
            return;
        }
        let t_take = hitch_on.then(std::time::Instant::now);
        let _zone = larp_tracy::zone!("mips: the handles' copies");
        struct Seen {
            hosted: std::sync::Arc<Hosted>,
            texture: ID3D12Resource,
            state: D3D12_RESOURCE_STATES,
        }
        // (A texture the host had no memory for has no copy and no state.)
        fn find(
            seen: &mut Vec<Seen>,
            seen_idx: &mut FastMap<usize, usize>,
            hosted: &std::sync::Arc<Hosted>,
            created: &mut u32,
        ) -> Option<usize> {
            let key = std::sync::Arc::as_ptr(hosted) as usize;
            if let Some(&i) = seen_idx.get(&key) {
                return Some(i);
            }
            let was_made = hosted.made().is_some();
            let texture = hosted.texture(crate::texevents::Maker::Drain)?.clone();
            if !was_made {
                *created += 1;
            }
            let state = if hosted.ready() { hosted.rest() } else { hosted.first_state() };
            let i = seen.len();
            seen.push(Seen { hosted: hosted.clone(), texture, state });
            seen_idx.insert(key, i);
            Some(i)
        }
        fn move_to(seen: &mut [Seen], i: usize, state: D3D12_RESOURCE_STATES, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) {
            if seen[i].state != state {
                barriers.push(transition(&seen[i].texture, seen[i].state, state));
                seen[i].state = state;
            }
        }
        let needs_compute_wait = ops.iter().any(|op| match op {
            Op::Copy { .. } => true,
            Op::Upload { into, .. } | Op::GpuDetile { into, .. } => into.ready(),
            Op::Shows { .. } => false,
        });
        if needs_compute_wait {
            self.graphics_send_mode(crate::queues::SEND_MIP_HANDLES, pre.is_some(), |_| false);
        } else if pre.is_none() {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        let batched = pre.is_some();
        let mut standalone = if !batched {
            let Some(small) = self.small_list() else {
                fail(format_args!("no host list for the mip handles' copies"));
            };
            crate::cardzones::layer(&small.1.list, true, "layer: mip handles' copies");
            Some(small)
        } else {
            None
        };
        let list: &ID3D12GraphicsCommandList = match pre.as_deref_mut() {
            Some(batch) => batch.list(),
            None => &standalone.as_ref().unwrap().1.list,
        };
        let t_open = hitch_on.then(std::time::Instant::now);
        let mut seen: Vec<Seen> = Vec::new();
        let mut seen_idx: FastMap<usize, usize> = FastMap::default();
        let mut role: Vec<u8> = Vec::new();
        let mut shows = Vec::new();
        let mut buffers = Vec::new();
        let mut seen_buffers = FastSet::default();
        let mut created: u32 = 0;
        // World-entry bursts can arrive with hundreds/thousands of unmade `Hosted`
        // textures in a single `mips_send`: pre-create them in parallel across up to
        // 4 threads so serial `CreatePlacedResource` doesn't spike `TextureSend`.
        if ops.len() > 32 {
            let mut unmade: Vec<&std::sync::Arc<Hosted>> = Vec::new();
            let mut unmade_keys: FastSet<usize> = FastSet::default();
            let mut collect = |h: &'static ()| { let _ = h; };
            let _ = &mut collect;
            for op in &ops {
                match op {
                    Op::Upload { into, .. } | Op::GpuDetile { into, .. } => {
                        if into.made().is_none()
                            && unmade_keys.insert(std::sync::Arc::as_ptr(into) as usize)
                        {
                            unmade.push(into);
                        }
                    }
                    Op::Copy { from, into, .. } => {
                        if from.made().is_none()
                            && unmade_keys.insert(std::sync::Arc::as_ptr(from) as usize)
                        {
                            unmade.push(from);
                        }
                        if into.made().is_none()
                            && unmade_keys.insert(std::sync::Arc::as_ptr(into) as usize)
                        {
                            unmade.push(into);
                        }
                    }
                    Op::Shows { hosted, .. } => {
                        if hosted.made().is_none()
                            && unmade_keys.insert(std::sync::Arc::as_ptr(hosted) as usize)
                        {
                            unmade.push(hosted);
                        }
                    }
                }
            }
            if unmade.len() >= 16 {
                // Dispatch onto the persistent warm `run_parallel_handles` worker pool
                // instead of spawning OS threads per burst on `larp-submit`.
                fn make_hosted_drain(ptr: u64) {
                    // SAFETY: `unmade` borrows live `Arc<Hosted>`s inside `ops` for the call's duration.
                    let h = unsafe { &*(ptr as *const Hosted) };
                    let _ = h.texture(crate::texevents::Maker::Drain);
                }
                let ptrs: Vec<u64> = unmade.iter().map(|h| std::sync::Arc::as_ptr(h) as u64).collect();
                run_parallel_handles(&ptrs, make_hosted_drain);
                for h in &unmade {
                    if h.made().is_some() {
                        created += 1;
                    }
                }
            }
        }
        let mut waves: u32 = 0;
        let mut barrier_calls: u32 = 0;
        let ops_len = ops.len();
        let mut t_encode: Option<std::time::Instant> = None;
        // Pre-dispatch any GPU compute detiling ops into a single pooled VRAM staging
        // buffer ahead of the `CopyTextureRegion` waves.
        let mut gpu_batches: Vec<(usize, &crate::gpu_detile::Batch)> = Vec::new();
        let mut gpu_scratch_need = 0u64;
        for (idx, op) in ops.iter().enumerate() {
            if let Op::GpuDetile { batch, .. } = op {
                gpu_scratch_need = gpu_scratch_need.next_multiple_of(crate::gpu_detile::SCRATCH_ALIGN);
                gpu_scratch_need = gpu_scratch_need.saturating_add(batch.dst_total);
                gpu_batches.push((idx, batch));
            }
        }
        let mut gpu_scratch: Option<(ID3D12Resource, u64)> = None;
        let mut gpu_op_offsets: FastMap<usize, u64> = FastMap::default();
        if !gpu_batches.is_empty()
            && let Some((scratch, scratch_size, scratch_state)) =
                crate::gpu_detile::take_scratch(&self.device, gpu_scratch_need, finished())
        {
            let batch_refs: Vec<&crate::gpu_detile::Batch> = gpu_batches.iter().map(|&(_, b)| b).collect();
            // SAFETY: `list` is open; `scratch` and all `batch.src_buffer`s are retained in `buffers`.
            if let Some(offsets) = unsafe {
                crate::gpu_detile::record_dispatches(&self.device, &list, &scratch, scratch_state, &batch_refs)
            } {
                for (&(idx, _), off) in gpu_batches.iter().zip(offsets) {
                    gpu_op_offsets.insert(idx, off);
                }
                if seen_buffers.insert(scratch.as_raw() as usize) {
                    buffers.push(scratch.clone());
                }
                gpu_scratch = Some((scratch, scratch_size));
            } else {
                crate::gpu_detile::return_scratch(scratch, scratch_size, scratch_state, finished());
            }
        }
        let gpu_scratch_ref = gpu_scratch.as_ref().map(|(b, _)| b);
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints and
        // subresources inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<bool> {
                let mut barriers = Vec::new();
                // Wave entries: `(op_idx, src_seen_opt, dst_seen)`.
                // Within one wave every `src` is in `COPY_SOURCE` (`role == 1`) and every
                // `dst` is in `COPY_DEST` (`role == 2`), so `[Op::Upload, Op::Copy, Op::Shows]`
                // sequences across hundreds of mip handles batch into one `ResourceBarrier` call,
                // flushing only when a later op needs a conflicting state for a texture already
                // in the current wave.
                let mut wave: Vec<(usize, Option<usize>, usize)> = Vec::new();
                let flush_wave = |list: &ID3D12GraphicsCommandList,
                                  seen: &[Seen],
                                  ops: &[Op],
                                  gpu_scratch_ref: Option<&ID3D12Resource>,
                                  gpu_op_offsets: &FastMap<usize, u64>,
                                  barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
                                  wave: &mut Vec<(usize, Option<usize>, usize)>,
                                  role: &mut [u8],
                                  waves: &mut u32,
                                  barrier_calls: &mut u32| {
                    if !barriers.is_empty() {
                        list.ResourceBarrier(barriers);
                        *barrier_calls += 1;
                        barriers.clear();
                    }
                    for &(op_idx, src_opt, dst) in wave.iter() {
                        match &ops[op_idx] {
                            Op::Upload { buffer, copies, .. } => {
                                for &(subresource, footprint) in copies {
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[dst].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(buffer),
                                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                    };
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            Op::GpuDetile { batch, .. } => {
                                let (Some(scratch), Some(&slice_off)) =
                                    (gpu_scratch_ref, gpu_op_offsets.get(&op_idx))
                                else {
                                    continue;
                                };
                                for &(subresource, mut footprint) in &batch.copies {
                                    footprint.Offset += slice_off;
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[dst].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(scratch),
                                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                    };
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            Op::Copy { subresources, .. } => {
                                let src = src_opt.unwrap();
                                for &(source, destination) in subresources {
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[dst].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: destination },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[src].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: source },
                                    };
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            Op::Shows { .. } => {}
                        }
                    }
                    for &(_, src_opt, dst) in wave.iter() {
                        if let Some(src) = src_opt {
                            role[src] = 0;
                        }
                        role[dst] = 0;
                    }
                    wave.clear();
                    *waves += 1;
                };
                for (idx, op) in ops.iter().enumerate() {
                    match op {
                        Op::Upload { into, buffer, .. } => {
                            if seen_buffers.insert(buffer.as_raw() as usize) {
                                buffers.push(buffer.clone());
                            }
                            let Some(dst) = find(&mut seen, &mut seen_idx, into, &mut created) else {
                                continue;
                            };
                            if role.len() < seen.len() {
                                role.resize(seen.len(), 0);
                            }
                            if role[dst] == 1 {
                                flush_wave(&list, &seen, &ops, gpu_scratch_ref, &gpu_op_offsets, &mut barriers, &mut wave, &mut role, &mut waves, &mut barrier_calls);
                            }
                            move_to(&mut seen, dst, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            role[dst] = 2;
                            wave.push((idx, None, dst));
                        }
                        Op::GpuDetile { into, batch } => {
                            if seen_buffers.insert(batch.src_buffer.as_raw() as usize) {
                                buffers.push(batch.src_buffer.clone());
                            }
                            if !gpu_op_offsets.contains_key(&idx) {
                                continue;
                            }
                            let Some(dst) = find(&mut seen, &mut seen_idx, into, &mut created) else {
                                continue;
                            };
                            if role.len() < seen.len() {
                                role.resize(seen.len(), 0);
                            }
                            if role[dst] == 1 {
                                flush_wave(&list, &seen, &ops, gpu_scratch_ref, &gpu_op_offsets, &mut barriers, &mut wave, &mut role, &mut waves, &mut barrier_calls);
                            }
                            move_to(&mut seen, dst, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            role[dst] = 2;
                            wave.push((idx, None, dst));
                        }
                        Op::Copy { from, into, .. } => {
                            let (Some(src), Some(dst)) = (
                                find(&mut seen, &mut seen_idx, from, &mut created),
                                find(&mut seen, &mut seen_idx, into, &mut created),
                            ) else {
                                continue;
                            };
                            if role.len() < seen.len() {
                                role.resize(seen.len(), 0);
                            }
                            if src == dst || role[src] == 2 || role[dst] == 1 {
                                flush_wave(&list, &seen, &ops, gpu_scratch_ref, &gpu_op_offsets, &mut barriers, &mut wave, &mut role, &mut waves, &mut barrier_calls);
                            }
                            move_to(&mut seen, src, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut barriers);
                            move_to(&mut seen, dst, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            role[src] = 1;
                            role[dst] = 2;
                            wave.push((idx, Some(src), dst));
                        }
                        Op::Shows { handle, hosted } => {
                            let _ = find(&mut seen, &mut seen_idx, hosted, &mut created);
                            if role.len() < seen.len() {
                                role.resize(seen.len(), 0);
                            }
                            shows.push((*handle, hosted.clone()));
                        }
                    }
                }
                if !wave.is_empty() {
                    flush_wave(&list, &seen, &ops, gpu_scratch_ref, &gpu_op_offsets, &mut barriers, &mut wave, &mut role, &mut waves, &mut barrier_calls);
                }
                for i in 0..seen.len() {
                    let rest = seen[i].hosted.rest();
                    move_to(&mut seen, i, rest, &mut barriers);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                    barrier_calls += 1;
                }
                t_encode = hitch_on.then(std::time::Instant::now);
                if !batched {
                    crate::cardzones::layer_close(list);
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        list.Close()?;
                        self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.clone().into())]);
                        Ok(())
                    })?;
                }
                Ok(batched)
            })()
        };
        let batched = match sent {
            Ok(b) => b,
            Err(e) => fail(format_args!("the mip handles' copies could not be sent ({e})")),
        };
        let t_record = hitch_on.then(std::time::Instant::now);
        for s in &seen {
            s.hosted.drained();
        }
        let shows_len = shows.len();
        let mut loaded_show_handles: Vec<u64> = Vec::new();
        for (handle, hosted) in &shows {
            hosted.set_sent(number);
            if hosted.is_loaded() {
                loaded_show_handles.push(*handle);
            }
        }
        // Batched registry update + slot collection (1 `REGISTRY` lock instead of 2*N).
        // Defer `crate::mips::sent_many` onto the off-thread reaper so the submit thread
        // never stalls behind streaming workers holding `MIPS.lock()` (`Unsent` owns its
        // upload buffer, so any concurrent `level_image()` before the reaper runs stays valid).
        struct DeferredSent(Vec<u64>);
        impl Drop for DeferredSent {
            fn drop(&mut self) {
                if !self.0.is_empty() {
                    crate::mips::sent_many(&self.0);
                }
            }
        }
        let (mut all_slots, remade_count, t_reg) = if !shows.is_empty() {
            let res = crate::texevents::handle_sent_and_slots(&shows);
            let t_reg = hitch_on.then(std::time::Instant::now);
            if !loaded_show_handles.is_empty() {
                reap_now(0, DeferredSent(loaded_show_handles));
            }
            (res.0, res.1, t_reg)
        } else {
            (Vec::new(), 0, t_record)
        };
        if remade_count > 0 {
            crate::mips::remade(remade_count);
        }
        let t_sent = hitch_on.then(std::time::Instant::now);
        if let Some(small) = standalone.take() {
            keep_small(number, small, Vec::new());
        }
        if !batched {
            self.card_sent(crate::queues::GRAPHICS);
        }
        if let Some((scratch, scratch_size)) = gpu_scratch {
            crate::gpu_detile::return_scratch(scratch, scratch_size, D3D12_RESOURCE_STATE_COPY_SOURCE, number);
        }
        // Until this submission has finished (it is counted started).
        retire_unique_upload_buffers(buffers);
        // Keep all `Arc<Hosted>` handles alive until `reap_now` drops them off-thread so
        // dropping `seen`'s `ID3D12Resource` clones or `shows` never triggers final COM
        // Release on the critical submit thread.
        let seen_hosted: Vec<_> = seen.iter().map(|s| s.hosted.clone()).collect();
        drop(seen);
        if !seen_hosted.is_empty() || !shows.is_empty() || !ops.is_empty() {
            reap_now(0, (seen_hosted, shows, ops));
        }
        if all_slots.len() >= 16 {
            all_slots.sort_unstable();
            all_slots.dedup();
        }
        if all_slots.len() >= 256 {
            run_parallel_handles(&all_slots, |slot| {
                crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
            });
        } else {
            let _retire_batch = (all_slots.len() >= 8).then(crate::descriptor::host::batch_retire_guard);
            for slot in all_slots {
                crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
            }
        }
        if let (Some(t0), Some(t1), Some(t2), Some(t_op), Some(t_enc), Some(t3), Some(t4)) =
            (t_all, t_sub, t_take, t_open, t_encode, t_record, t_sent)
        {
            let total = t0.elapsed();
            if total.as_micros() >= 4_000 {
                let t5 = std::time::Instant::now();
                let ms = |a: std::time::Instant, b: std::time::Instant| b.saturating_duration_since(a).as_secs_f64() * 1000.0;
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    frame = crate::frame::current(),
                    total_ms = format_args!("{:.1}", total.as_secs_f64() * 1000.0),
                    sub_ms = format_args!("{:.1}", ms(t0, t1)),
                    take_ms = format_args!("{:.1}", ms(t1, t2)),
                    open_ms = format_args!("{:.1}", ms(t2, t_op)),
                    encode_ms = format_args!("{:.1}", ms(t_op, t_enc)),
                    close_ms = format_args!("{:.1}", ms(t_enc, t3)),
                    sent_ms = format_args!("{:.1}", ms(t3, t4)),
                    reg_ms = format_args!("{:.1}", t_reg.map_or(0.0, |tr| ms(t3, tr))),
                    mips_ms = format_args!("{:.1}", t_reg.map_or(0.0, |tr| ms(tr, t4))),
                    remake_ms = format_args!("{:.1}", ms(t4, t5)),
                    ops = ops_len,
                    shows = shows_len,
                    waves,
                    barriers = barrier_calls,
                    created,
                    "mips_send_detail"
                );
            }
        }
    }

    /// Ahead of submission `number`'s lists: the uploads of
    /// `crate::texevents` into title texture objects' host copies (the
    /// video planes). One list takes each texture from the layouts the
    /// lists submitted so far left it in to the copy destination layout
    /// where those do not hold a copy's write (`crate::barriers::bracket`),
    /// copies every upload in event order, and takes it back.
    fn object_send(&self, number: u64, mut pre: Option<&mut PreBatch<'_>>) {
        let _zone = larp_tracy::zone!("object_send");
        let hitch = crate::hitch::enabled();
        let t0 = hitch.then(std::time::Instant::now);
        let uploads = crate::texevents::take_objects();
        if uploads.is_empty() {
            return;
        }
        let t1 = hitch.then(std::time::Instant::now);
        self.graphics_send_mode(crate::queues::SEND_OBJECT_TEXTURES, pre.is_some(), |t| {
            uploads.iter().any(|u| t.textures.contains_key(&(std::sync::Arc::as_ptr(&u.host) as usize)))
        });
        let t2 = hitch.then(std::time::Instant::now);
        // Each texture is taken once to the copy layout and once out of it.
        let mut seen = FastSet::default();
        let mut to_copy = Vec::new();
        let mut back = Vec::new();
        let mut subresources = 0usize;
        for u in &uploads {
            subresources += u.copies.len();
            if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
                continue;
            }
            let (there, from) = crate::barriers::bracket(&u.host, crate::barriers::ACCESS_COPY_DEST);
            to_copy.extend(there);
            back.extend(from);
        }
        let record_objs = |list: &ID3D12GraphicsCommandList| unsafe {
            crate::barriers::record_textures(list, &to_copy);
            for u in &uploads {
                for &(subresource, footprint) in &u.copies {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&u.host.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&u.buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
            }
            crate::barriers::record_textures(list, &back);
        };
        let batched = pre.is_some();
        let t3 = hitch.then(std::time::Instant::now);
        if let Some(batch) = pre.as_deref_mut() {
            record_objs(batch.list());
        } else {
            let Some((lease, cmd)) = self.small_list() else {
                fail(format_args!("no host list for the texture events' uploads into texture objects"));
            };
            crate::cardzones::layer(&cmd.list, true, "layer: uploads into texture objects");
            record_objs(&cmd.list);
            crate::cardzones::layer_close(&cmd.list);
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    cmd.list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(cmd.list.clone().into())]);
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("the texture events' uploads into texture objects could not be sent ({e})"));
            }
            keep_small(number, (lease, cmd), Vec::new());
            self.card_sent(crate::queues::GRAPHICS);
        }
        let t4 = hitch.then(std::time::Instant::now);
        // Until this submission has finished (it is counted started).
        let n_uploads = uploads.len();
        let mut hosts = Vec::with_capacity(n_uploads);
        let bufs: Vec<ID3D12Resource> = uploads
            .into_iter()
            .map(|u| {
                hosts.push(u.host);
                u.buffer
            })
            .collect();
        retire_unique_upload_buffers(bufs);
        if !hosts.is_empty() {
            retire_release(0, hosts);
        }
        if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4)) = (t0, t1, t2, t3, t4) {
            let total = t0.elapsed();
            if total.as_micros() >= 4_000 {
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    frame = crate::frame::current(),
                    total_ms = format_args!("{:.1}", total.as_secs_f64() * 1000.0),
                    take_ms = format_args!("{:.1}", t1.duration_since(t0).as_secs_f64() * 1000.0),
                    mode_ms = format_args!("{:.1}", t2.duration_since(t1).as_secs_f64() * 1000.0),
                    bracket_ms = format_args!("{:.1}", t3.duration_since(t2).as_secs_f64() * 1000.0),
                    exec_ms = format_args!("{:.1}", t4.duration_since(t3).as_secs_f64() * 1000.0),
                    retire_ms = format_args!("{:.1}", t4.elapsed().as_secs_f64() * 1000.0),
                    uploads = n_uploads,
                    subresources,
                    batched,
                    "object_send_detail"
                );
            }
        }
    }

    /// Lists of ours just went to host queue `queue`: the clock's signal
    /// goes behind them, and that queue's idle stretch, if one was under
    /// way, ends here, with the card's if the other queue was idle too
    /// ([`CARD_CLOCK_US`]).
    fn card_sent(&self, queue: usize) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let _host = crate::submitzones::within(crate::submitzones::Kind::Host);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sent[queue] += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queues[queue].Signal(&clock.fences[queue], state.sent[queue]) };
        if state.idle[queue].take().is_some() {
            if let Some((since, worked_then)) = state.none.take() {
                CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
                CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
            }
            clock_both(&mut state);
        }
        drop(state);
        clock.sent[queue].notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: off; the compare pass could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let source = CARD_COMPARE_WIDE;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        let compiled = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            if let Some(errors) = errors {
                let text = unsafe {
                    std::slice::from_raw_parts(
                        errors.GetBufferPointer().cast::<u8>(),
                        errors.GetBufferSize(),
                    )
                };
                tracing::warn!("card compare: its shader did not compile: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.own_pair().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(Pool::ReadBack, RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let root = card_compare_root_signature(&self.device)?;
        // SAFETY: the blob's own bytes.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                check_compute: Vec::new(),
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
                inflight: if inflight_fetch() { self.make_card_inflight(RESULTS) } else { None },
            })
        }
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let made = (|| -> windows::core::Result<CardInflight> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; the out
            // pointer is ours.
            unsafe {
                D3DCompile(
                    CARD_FETCH.as_ptr().cast(),
                    CARD_FETCH.len(),
                    windows::core::s!("card fetch in flight"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )?;
            }
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let slots = inflight_slots(INFLIGHT_FETCH_BYTES);
            let (table, table_data) =
                self.shared_buffer(Pool::ReadBack, 4 + results).ok_or_else(windows::core::Error::empty)?;
            name(&table, || "card fetch in flight: tickets".into());
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) =
                self.shared_buffer(Pool::ReadBack, fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            name(&fetched, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            let root = card_fetch_root_signature(&self.device)?;
            // SAFETY: the blob's own bytes.
            unsafe {
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(CardInflight {
                    root,
                    pso,
                    table: (table, table_data as usize, 4 + results),
                    fetched: (fetched, fetched_data as usize, slots),
                    landed: 0,
                    brought: Vec::new(),
                })
            }
        })();
        match made {
            Ok(inflight) => {
                tracing::debug!(
                    slots = inflight.fetched.2,
                    "card copies' pieces: flagged ones are fetched inside their flights"
                );
                Some(inflight)
            }
            Err(e) => {
                tracing::warn!(error = %e, "card copies' pieces: no fetch inside flights; they are fetched after their flight lands");
                None
            }
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`late`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `crate::shadow`'s notes on the relay).
    fn card_before(
        &self,
        runs: &[&HostList],
        flown: bool,
        queue: usize,
        mut tail: Option<&mut SubmissionTail<'_>>,
    ) -> Option<CardPlan> {
        let _zone = larp_tracy::zone!("card_before: copies in the card's memory up");
        use std::sync::Arc;
        // The ranges this submission's shaders may write, per copy.
        let mut declared: Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)> = Vec::new();
        let mut places = FastMap::default();
        let mut declare = |shadow: &Arc<crate::shadow::Shadow>, address, len| {
            if shadow.carded() {
                let at = *places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    let at = declared.len();
                    declared.push((shadow.clone(), Vec::new()));
                    at
                });
                let range = (address, address + len);
                let ranges = &mut declared[at].1;
                if ranges.last() != Some(&range) {
                    ranges.push(range);
                }
            }
        };
        for list in runs {
            if list.has_gpu_write.load(Ordering::Relaxed) {
                for step in &list.deferred().copies {
                    if let Step::GpuWrite(shadow, address, len) = step {
                        declare(shadow, *address, *len);
                    }
                }
            }
            // What the list's card copies write ([`copy_late`]).
            if list.has_card_declared.load(Ordering::Relaxed) {
                for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    declare(shadow, *address, *len);
                }
            }
        }
        // Fast-exit before scanning in-flight compute flights (`self.flights`,
        // which otherwise flattens ~5,900 `HeapPassSpans` pointers into a fresh
        // `FastSet<usize>` on every submission only to discard it when empty).
        if declared.is_empty()
            && !crate::shadow::has_card_dirty()
            && CARD_COPIES.with(|c| c.borrow().is_empty())
        {
            return None;
        }
        // The compute flights in the air the sends below go behind
        // ([`Host::graphics_send`]): the newest, and the host copies they
        // name (`None`: one of them is not known). Taken before the order of
        // the queue is held, which the line's lock must not be taken under.
        let air = self
            .flights(crate::queues::COMPUTE, 0, |flights, waited| {
                let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
                let latest = live.last()?.0;
                let mut named: Option<FastSet<usize>> = Some(FastSet::default());
                for (_, t) in &live {
                    match (t, named.as_mut()) {
                        (Some(t), Some(n)) => n.extend(
                            t.iter_held()
                                .chain(t.reads.keys().copied())
                                .chain(t.writes.keys().copied())
                                .chain(t.steps.keys().copied())
                                .chain(t.card.iter().copied()),
                        ),
                        _ => named = None,
                    }
                }
                Some((latest, named))
            })
            .flatten();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = late().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let mut dirty = crate::shadow::card_dirty(sent_as);
        // The submission's copies between host copies ([`copy_late`],
        // [`refresh_late`]).
        let copies = CARD_COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
        if declared.is_empty() && dirty.is_empty() && copies.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(Pool::Copies, crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        // The sends below behind the compute flights in the air, and
        // marked for the compute queue's lists ([`Host::sends_signal`]).
        if !dirty.is_empty() || !copies.is_empty() {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        if let Some((latest, named)) = &air
            && (!dirty.is_empty() || !copies.is_empty())
        {
            let key = |s: &Arc<crate::shadow::Shadow>| Arc::as_ptr(s) as usize;
            let touches = named.as_ref().is_none_or(|n| {
                dirty.iter().map(|(s, _)| key(s)).any(|k| n.contains(&k))
                    || copies.iter().any(|c| n.contains(&key(&c.src)) || n.contains(&key(&c.dst)))
            });
            let why = if touches { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, *latest, why) && !touches {
                crate::queues::untold_send(crate::queues::SEND_COPIES);
            }
        }
        // A copy between host copies may write or read a buffer the copy
        // queue was sent bytes for (a taken buffer's copy, a buffer
        // object's): the graphics queue, which runs them, goes behind
        // those first, as the submission's lists do.
        if !copies.is_empty() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        let mut used: Vec<(u8, Prelude)> = Vec::new();
        let mut to_exec: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2);
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)
                    })?;
                    crate::cardzones::layer(list, true, "layer: card copies brought up to date");
                    let copies = |shadow: &crate::shadow::Shadow, staging: &ID3D12Resource, ranges: &[(usize, usize)]| {
                        for &(a, b) in ranges {
                            list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            crate::shadow::CARD_STATS[0].fetch_add((b - a) as u64, Ordering::Relaxed);
                        }
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                    };
                    // All copies first, then one barrier, then all passes.
                    let mut barriers = Vec::new();
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        copies(shadow, staging, ranges);
                        if before.is_some() && !ranges.is_empty() {
                            barriers.push(transition(
                                &shadow.buffer,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            ));
                        }
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(&barriers);
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((_, before, size)) = shadow.card_sides() else {
                            continue;
                        };
                        let Some(before) = before else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in one run): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                        let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                        };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        for run in runs {
                            let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            list.Dispatch(run.pieces, 1, 1);
                        }
                    }
                    crate::cardzones::layer_close(list);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(cmd) => to_exec.push(Some(cmd)),
                Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
            }
            used.push((0, sync));
        }
        // Behind the send-up, in a list of their own (every buffer starts
        // it in the common state and is in one state there: a copy's
        // source, or its destination): the copies between host copies,
        // behind the flights' shader writes (the graphics queue's by its
        // order, the compute queue's by the wait above), ahead of the
        // submission's lists.
        if !copies.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                fail(format_args!("no host list for copies between host copies on the card"));
            };
            let (allocator, list) = &sync;
            // SAFETY: as for the send-up's list; the ranges lie in the
            // buffers (checked when they were planned).
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    crate::submitzones::host(|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)
                    })?;
                    crate::cardzones::layer(list, true, "layer: copies between card copies");
                    for c in &copies {
                        list.CopyBufferRegion(&c.dst.buffer, c.to, &c.src.buffer, c.from, c.len);
                    }
                    crate::cardzones::layer_close(list);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(cmd) => to_exec.push(Some(cmd)),
                Err(e) => fail(format_args!("copies between host copies on the card could not be sent ({e})")),
            }
            used.push((0, sync));
        }
        if !to_exec.is_empty() {
            // SAFETY: closed command lists recorded above, executed in order in one WDDM batch.
            crate::submitzones::host(|| unsafe {
                self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&to_exec);
            });
            self.card_sent(crate::queues::GRAPHICS);
        }
        // The copies' buffers live until the flight lands.
        let held: Vec<Arc<crate::shadow::Shadow>> = copies.into_iter().flat_map(|c| [c.src, c.dst]).collect();
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).chain(held).collect(),
            lists: used,
            sent_as,
            inflight: false,
            inflight_landed: 0,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for (shadow, mut ranges) in declared {
            join_ranges(&mut ranges, []);
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in ranges {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        work.taken = at;
        if plan.ranges.iter().any(|r| r.compared) {
            if let Some(tail) = tail.as_deref_mut() {
                tail.ensure_open();
            }
            let tail = tail.as_deref();
            let use_compute_check = queue == crate::queues::COMPUTE
                && crate::queues::compute_queue()
                && compute_card_check_enabled()
                && tail.is_none();
            let check = new_tail_list_if_needed(tail.is_some(), || {
                if use_compute_check {
                    work.check_compute
                        .pop()
                        .or_else(|| self.own_pair_of(D3D12_COMMAND_LIST_TYPE_COMPUTE))
                        .unwrap_or_else(|| {
                            fail(format_args!("no compute host list for the compare of host copies in the card's memory"))
                        })
                } else {
                    work.check.pop().or_else(|| self.own_pair()).unwrap_or_else(|| {
                        fail(format_args!("no host list for the compare of host copies in the card's memory"))
                    })
                }
            });
            let list = tail
                .map(SubmissionTail::list)
                .or_else(|| check.as_ref().map(|(_, list)| list))
                .expect("an existing or new tail list");
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                    if let Some((allocator, _)) = &check {
                        allocator.Reset()?;
                        list.Reset(allocator, None)?;
                    }
                    const NAME: &str = "layer: compare of card copies";
                    if let Some(tail) = tail {
                        tail.mark(NAME);
                    } else {
                        crate::cardzones::layer(list, false, NAME);
                    }
                    // What the submission's shaders wrote, first — scoped to the
                    // compared shadow buffers instead of a global `UAV(NULL)` flush.
                    let mut pre_uavs: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                    let mut seen_uavs: Vec<usize> = Vec::new();
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let key = r.shadow.buffer.as_raw() as usize;
                        if !seen_uavs.contains(&key) {
                            seen_uavs.push(key);
                            pre_uavs.push(D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(Some(r.shadow.buffer.clone())),
                                    }),
                                },
                            });
                        }
                    }
                    if !pre_uavs.is_empty() {
                        list.ResourceBarrier(&pre_uavs);
                        for mut b in pre_uavs {
                            std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
                        }
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                            continue;
                        };
                        let store = flown;
                        let constants = [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, if store { 2 } else { 1 }];
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.Dispatch(r.span.pieces, 1, 1);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    // The fetch inside the flight (`inflight_fetch`): behind
                    // every compare of the list, the pieces they flagged go
                    // to slots in the PC's memory. Scoped strictly to `work.differs`.
                    if flown && let Some(inflight) = &work.inflight {
                        let mut differs_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(Some(work.differs.0.clone())),
                                }),
                            },
                        };
                        list.ResourceBarrier(std::slice::from_ref(&differs_uav));
                        std::mem::ManuallyDrop::drop(&mut (*differs_uav.Anonymous.UAV).pResource);
                        list.SetComputeRootSignature(&inflight.root);
                        list.SetPipelineState(&inflight.pso);
                        list.SetComputeRootUnorderedAccessView(2, work.differs.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, inflight.table.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(4, inflight.fetched.0.GetGPUVirtualAddress());
                        let mut every = true;
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let Some((_, Some(_), size)) = r.shadow.card_sides() else {
                                every = false;
                                continue;
                            };
                            let groups = r.span.pieces.clamp(1, 65535);
                            let constants =
                                [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, inflight.landed, inflight.fetched.2, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = inflight.landed;
                    }
                    if let Some(tail) = tail {
                        tail.finish_mark();
                    } else {
                        crate::cardzones::layer_close(list);
                        list.Close()?;
                        return list.cast().map(Some);
                    }
                    Ok(None)
                })()
            };
            match recorded {
                Ok(list) => plan.check = list,
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            if let Some(check) = check {
                plan.lists.push((if use_compute_check { 2 } else { 1 }, check));
            }
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`late`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (kind, list) in plan.lists {
            match kind {
                2 => work.check_compute.push(list),
                1 => work.check.push(list),
                _ => work.sync.push(list),
            }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !late() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.own_pair()?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// Copies subresources of `texture` (in a state a copy reads, with no
    /// move) into a read-back buffer at their footprints (`parts`, offsets
    /// from the buffer's start; `total` its bytes), on the graphics queue
    /// behind everything sent to it so far, with a list, a fence and an
    /// event of the layer's own (one such read at a time), and waits for it:
    /// the buffer's bytes. The layer's fences and submission numbers are
    /// not touched; the card's clock hears of the list as of any of ours.
    /// For `crate::mips::level_image`, on the thread that asks.
    pub(crate) fn read_now(
        &self,
        texture: &ID3D12Resource,
        parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
        total: u64,
    ) -> Option<Vec<u8>> {
        struct Own {
            list: Prelude,
            fence: ID3D12Fence,
            event: HANDLE,
            sent: u64,
        }
        // SAFETY: D3D12 objects and an event handle, used under the lock.
        unsafe impl Send for Own {}
        static OWN: Mutex<Option<Own>> = Mutex::new(None);
        let _zone = larp_tracy::zone!("mips: a level read back");
        let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
        if own.is_none() {
            let list = self.own_pair()?;
            // SAFETY: plain objects of our own.
            *own = unsafe {
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Own { list, fence, event, sent: 0 })
            };
        }
        let o = own.as_mut()?;
        let buffer = self.read_back_buffer(Pool::ReadBack, total)?;
        o.sent += 1;
        let ((allocator, list), fence, event, sent) = (&o.list, &o.fence, o.event, o.sent);
        // SAFETY: the list's last run was waited for under this lock; a live
        // texture and buffer, footprints inside the buffer, subresources of
        // the texture; the fence and the event are ours.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                for (sub, footprint) in parts {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *sub },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.Close()?;
                let graphics = &self.queues[crate::queues::GRAPHICS];
                graphics.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
                graphics.Signal(fence, sent)?;
                self.card_sent(crate::queues::GRAPHICS);
                fence.SetEventOnCompletion(sent, event)?;
                let _waiting = larp_tracy::zone!("wait: the card (a level read back)");
                WaitForSingleObject(event, INFINITE);
                Ok(())
            })()
        };
        if let Err(e) = ran {
            tracing::warn!(error = %e, "mips: a level could not be read back from the card");
            return None;
        }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: 0, End: total as usize };
        let written = D3D12_RANGE::default();
        // SAFETY: a read-back buffer of `total` bytes the card has written
        // and finished with; mapped for reading, copied, unmapped with
        // nothing written.
        unsafe {
            buffer.Map(0, Some(&raw const read), Some(&mut data)).ok()?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), total as usize).to_vec();
            buffer.Unmap(0, Some(&raw const written));
            Some(bytes)
        }
    }

    /// [`late`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// With [`inflight_fetch`] the pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    fn relay_card_back(&self, plans: &[&CardPlan], fetch: &mut Option<RelayFetch>) {
        let _zone = larp_tracy::zone!("relay: card copies back");
        if inflight_fetch() {
            let landed = self.relay_card_inflight(plans);
            inflight_tickets_landed(plans);
            if landed {
                return;
            }
        }
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = FastSet::default();
            for plan in plans {
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if pieces.is_empty() {
            if inflight_fetch() {
                // The next merge may be of a flight in the air now, with
                // bytes from when it ran: only sends up to these plans' are
                // older than it.
                if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
                    crate::shadow::relay_fetched(last);
                }
                return;
            }
            // Nothing to fetch: every send so far is older than the next fetch.
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
            return;
        }
        if inflight_fetch() {
            INFLIGHT_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the graphics queue, where every send
                // goes: the sends of title bytes so far are ahead of this
                // fetch, every later one behind it. Behind the compute
                // queue's work sent so far too: the copies it reads may be
                // written there; and the compute queue's lists sent after it
                // go behind it ([`Host::behind_fetch`]), so it never reads
                // a piece a later flight is writing.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                let graphics = &self.queues[crate::queues::GRAPHICS];
                self.order(
                    crate::queues::GRAPHICS,
                    self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
                    crate::queues::WHY_SEND,
                );
                graphics.ExecuteCommandLists(&lists);
                graphics.Signal(&fence, sent)?;
                {
                    let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
                    let told = mark.as_ref().map_or(0, |m| m.told);
                    *mark = Some(FetchMark { fence: fence.clone(), value: sent, told });
                }
                let after = *order;
                drop(order);
                self.card_sent(crate::queues::GRAPHICS);
                fence.SetEventOnCompletion(sent, event)?;
                let waiting = larp_tracy::zone!("wait: the card (card copies fetched)");
                WaitForSingleObject(event, INFINITE);
                drop(waiting);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if inflight_fetch()
            && after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        // The pieces' guards opened together, copy by copy, before any is
        // put back.
        for chunk in pieces.chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
            chunk[0].0.opening(chunk.iter().map(|(_, lo, hi, _)| (*lo, *hi - *lo)));
        }
        let mut title = Vec::new();
        let mut written = 0;
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            written += merged;
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        // Sends up to `after` are of no use to any later merge; with the
        // fetch inside flights only those up to these plans' are
        // (`fallback_fetched_mark`).
        let landed = plans.iter().map(|p| p.sent_as).max();
        crate::shadow::relay_fetched(fallback_fetched_mark(inflight_fetch(), after, landed));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, as without the switch.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        let _zone = larp_tracy::zone!("relay: card copies fetched in flight");
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_ref() else {
                return false;
            };
            let Some(inflight) = &work.inflight else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(work.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !plan.inflight || plan.ranges.iter().any(|r| !r.compared) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: FastMap<(usize, u32), u32> = FastMap::default();
                let mut flags: Vec<(usize, u32, bool)> = Vec::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                INFLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                        }
                        flags.push((copy, r.span.first + p, flag != 0));
                    }
                }
                let fetched = flagged_pieces(&flags);
                let mut seen = FastSet::default();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        if !fetched.contains(&(copy, piece)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            return false;
                        };
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                        // Bytes a fetch the old way brought after this flight ran.
                        let newer: Vec<(usize, usize)> = inflight
                            .brought
                            .iter()
                            .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                            .map(|b| (b.1, b.2))
                            .collect();
                        for (a, b) in crate::shadow::outside(lo, hi, newer) {
                            pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                        }
                    }
                }
            }
        }
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed (`inflight_tickets_landed`, after this).
        let mut title = Vec::new();
        let (mut written, mut bytes) = (0, 0u64);
        for (shadow, lo, hi, at, after) in &pieces {
            // SAFETY: inside the mapping of the slots (checked above); the
            // copy into it ran in the plan's flight, which the card has run.
            let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
            written += shadow.card_merge_relay(*lo, gpu, *after, &mut title);
            bytes += (hi - lo) as u64;
        }
        for plan in plans {
            for r in &plan.ranges {
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        INFLIGHT_STATS[0].fetch_add(pieces.len() as u64, Ordering::Relaxed);
        INFLIGHT_STATS[1].fetch_add(bytes, Ordering::Relaxed);
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
            crate::shadow::relay_fetched(last);
        }
        true
    }

    /// [`late`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let _zone = larp_tracy::zone!("relay: land flights");
        let landing = std::time::Instant::now();
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayLand);
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    // A removed device's fences read as reached (vkd3d-proton
                    // with its fault report and breadcrumbs off), so these are
                    // every flight the line held, the ones the card finished
                    // before the fault among them: which one it stood in is
                    // not known here, so all are named. (With the fault
                    // report on, fences stay blocked and the wait for the
                    // first unfinished flight names it, [`wait_card`].)
                    say_flights(&flights, "landing at the removal", 3, true);
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                if !plans.is_empty() {
                    self.relay_card_back(&plans, fetch);
                }
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                if !back.is_empty() {
                    relay_hand_back(&back);
                }
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    if !flight.back.is_empty() || !flight.closed.is_empty() {
                        release(flight);
                    }
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    for (run, &i) in flight.order.iter().enumerate() {
                        crate::cardzones::layers_landed(&mut flight.layers, run, flight.sent_at);
                        read_backs(flight.lists[i].host());
                        crate::cardzones::landed(flight.queue, flight.lists[i].host(), flight.sent_at);
                    }
                    crate::cardzones::layers_landed(&mut flight.layers, usize::MAX, flight.sent_at);
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes, _) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => {
                    if crate::queue::ahead::on() {
                        crate::queue::ahead::fence_set(fence, value);
                    }
                    crate::fence::set(fence as crate::object::This, value);
                }
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            presents_landed(last);
        }
        crate::rt::buildq::retire_completed();
        self.log_messages();
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                by_copy,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                pending_write_count,
                ..
            } = &mut *line;
            if !landed.is_empty() {
                let at = std::time::Instant::now();
                kept.extend(landed.into_iter().map(|(lists, order)| (at, lists, order)));
                let waiting: usize = kept.iter().map(|(_, lists, _)| lists.len()).sum();
                LAND_STATS[0].fetch_max(waiting as u64, Ordering::Relaxed);
            }
            in_hand.clear();
            // What is still in the air, from the flights that are (coalesced in place, 0 allocs).
            written.clear();
            by_copy.clear();
            *lists = 0;
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    for (shadow, r) in &flight.back {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        written.extend(r.iter().copied());
                        by_copy.extend(r.iter().map(|&(a, b)| (owner, a, b)));
                    }
                    written.extend(flight.backs.iter().copied());
                    by_copy.extend(flight.backs.iter().map(|&(a, b)| (0, a, b)));
                    for (owner, a, b) in closed_in_line(&flight.closed) {
                        written.push((a, b));
                        by_copy.push((owner, a, b));
                    }
                }
            }
            coalesce_ranges_in_place(written);
            LATE_ACTIVE.store(!written.is_empty() || *pending_write_count != 0, Ordering::Release);
            coalesce_copy_ranges_in_place(by_copy);
            in_air_changed(written, by_copy);
            *settling = false;
            // What queues hold is looked at by the helper thread (it takes
            // locks a waiter may hold); the landed lists are reset by the
            // lander ([`lander`]), which this landing's notice wakes: not
            // here, where every settle waits for the landing to end.
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        if crate::queue::ahead::on() {
            crate::queue::ahead::relay_landed();
        }
        // Only now, with no lock held and the waiters woken: the drops need
        // neither the line's lock nor the submission lock, and no waiter
        // counts on these objects being gone when it wakes (a settle is for
        // title memory, a fence, a value or the count of lists in the air,
        // all set above; the card's budget figures are read, not waited on).
        if last > 0 {
            bury(last);
        }
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` holds the last values signalled on the queues' fences
    /// (the fetch goes to the graphics queue). `seen` holds the pieces
    /// fetched already since the card was last waited for (several
    /// submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut [u64; 2],
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        let _zone = larp_tracy::zone!("card copies back");
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched =
                    self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent(crate::queues::GRAPHICS);
                    let value = self.signal(submitted, crate::queues::GRAPHICS)?;
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)?;
                    let was_working = working(false);
                    wait_card(self.event, "a submission waited for at once");
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // The pieces' guards opened together, copy by copy, before
            // any is put back.
            for chunk in pieces.chunk_by(|a, b| a.0 == b.0) {
                plan.ranges[chunk[0].0].shadow.opening(chunk.iter().map(|&(_, lo, hi, _)| (lo, hi - lo)));
            }
            let mut title = Vec::new();
            for &(i, lo, hi, at) in &pieces {
                // SAFETY: the mapping of the fetched bytes, `total` of
                // them; the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                written[i] += merged;
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        crate::queue::drain_submit_lane();
        let _ = self.submit(runs, false, false, crate::queues::GRAPHICS, [0; 2], false);
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before. Counted for `why` (a `WHY_` place of
    /// `crate::queues`) if a wait was put on the queue. Taken under the
    /// lock of [`Host::waited`], so that whatever any thread sends to the
    /// queue after it returns is behind the wait.
    fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query.
        if value <= waited[queue] || unsafe { self.fences[crate::queues::other(queue)].GetCompletedValue() } >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[crate::queues::other(queue)], value) } {
            fail(format_args!("a host queue could not be told to wait for the other ({e})"));
        }
        waited[queue] = value;
        crate::queues::waited(queue, why);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_OTHER);
        // For the card's clock: the queue stands at this wait once what
        // was sent to it so far has run, until the other reaches `value`.
        if let Some(clock) = self.card_clock() {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let before = state.sent[queue];
            state.waits[queue].push_back((before, value));
            drop(state);
            clock.waits[queue].notify_one();
        }
        true
    }

    /// What host queue `queue`'s clock reads now, the clock its lists'
    /// timestamps are taken from, and its ticks a second.
    pub(crate) fn queue_clock(&self, queue: usize) -> Option<(u64, u64)> {
        let (mut card, mut ours) = (0, 0);
        // SAFETY: plain queries of our queue.
        unsafe {
            self.queues[queue].GetClockCalibration(&mut card, &mut ours).ok()?;
            Some((card, self.queues[queue].GetTimestampFrequency().ok()?))
        }
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    fn signal(&self, submitted: &mut [u64; 2], queue: usize) -> windows::core::Result<u64> {
        submitted[queue] += 1;
        let value = submitted[queue];
        // SAFETY: our queue and its fence.
        unsafe { self.queues[queue].Signal(&self.fences[queue], value) }?;
        self.signalled[queue].store(value, Ordering::Release);
        Ok(value)
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value. Counted as sent beside the other
    /// queue's work where that queue has work the card may still run that
    /// this one was not told to wait for (diagnostics).
    /// One-time per-submission WC buffer flush + submitter thread ID publication
    /// hoisted out of `execute_split` so multi-group submissions (`ends` / RT boundaries)
    /// execute it once instead of per group.
    #[inline]
    fn prepare_execute_flush(&self) {
        crate::heapfeed::flush_wc();
        crate::shadow::flush_direct_bufobj_wc();
        // SAFETY: plain query of the current thread ID for the F9 overlay thread tracker.
        crate::overlay::threads::submitter_is(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
    }

    fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.)
        if !lists.is_empty() {
            self.prepare_execute_flush();
            presentq::title_send(self, queue);
            crate::cardzones::sending(self, queue);
            self.execute_split(submitted, queue, lists)?;
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            // SAFETY: a plain query.
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(queue, self.signalled[other].load(Ordering::Acquire) > waited.max(done));
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        self.signal(submitted, queue)
    }

    /// Executes `lists` on host queue `queue`. Under `LARP_COMPUTE_QUEUE=compute`,
    /// fast-paths homogeneous `COMPUTE` slices directly into `ExecuteCommandLists`
    /// with zero `Vec` allocation or COM `AddRef`/`Release`, and splits mixed
    /// compute + layer-direct runs across `COMPUTE` and `GRAPHICS` preserving order.
    fn execute_split(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<()> {
        use crate::queues::{COMPUTE, GRAPHICS};
        if queue != COMPUTE || !crate::queues::compute_queue() {
            // SAFETY: closed lists and our queue.
            unsafe { self.queues[queue].ExecuteCommandLists(lists) };
            return Ok(());
        }
        // SAFETY: plain GetType query on closed command lists.
        let is_compute = |l: &Option<ID3D12CommandList>| {
            l.as_ref().is_some_and(|l| unsafe { l.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE)
        };
        // Fast path (~99% of COMPUTE calls): homogeneous `COMPUTE` slice with no `None`s.
        if lists.iter().all(is_compute) {
            // SAFETY: every entry is `Some` with `D3D12_COMMAND_LIST_TYPE_COMPUTE`.
            unsafe { self.queues[COMPUTE].ExecuteCommandLists(lists) };
            return Ok(());
        }
        let behind = |submitted: &mut [u64; 2], to: usize, from: usize, fresh: bool| -> windows::core::Result<()> {
            let value = if fresh { self.signal(submitted, from)? } else { self.signalled[from].load(Ordering::Acquire) };
            // SAFETY: our queue and already-signalled fence value on `from`.
            if let Err(e) = unsafe { self.queues[to].Wait(&self.fences[from], value) } {
                crate::queues::guard(crate::queues::EARLY_USE);
                tracing::warn!(error = %e, "host queues: cross-queue fence wait failed during compute split");
            }
            Ok(())
        };
        let mut start = 0;
        let mut last: Option<usize> = None;
        while start < lists.len() {
            let on_compute = is_compute(&lists[start]);
            let end = start + lists[start..].iter().take_while(|l| is_compute(l) == on_compute).count();
            let to = if on_compute { COMPUTE } else { GRAPHICS };
            match last {
                Some(from) if from != to => behind(submitted, to, from, true)?,
                None if to == GRAPHICS => behind(submitted, GRAPHICS, COMPUTE, false)?,
                _ => {}
            }
            let slice = &lists[start..end];
            if slice.iter().all(Option::is_some) {
                // SAFETY: closed lists matching `to`'s D3D12 command list type.
                unsafe { self.queues[to].ExecuteCommandLists(slice) };
            } else {
                let run: Vec<Option<ID3D12CommandList>> = slice.iter().filter(|l| l.is_some()).cloned().collect();
                if !run.is_empty() {
                    // SAFETY: closed lists matching `to`'s D3D12 command list type.
                    unsafe { self.queues[to].ExecuteCommandLists(&run) };
                }
            }
            last = Some(to);
            start = end;
        }
        if last == Some(GRAPHICS) {
            behind(submitted, COMPUTE, GRAPHICS, true)?;
        }
        Ok(())
    }

    fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        if !lists.is_empty() {
            self.prepare_execute_flush();
        }
        let mut marks = Vec::with_capacity(ends.len());
        let mut start = 0;
        for &end in ends {
            presentq::title_send(self, queue);
            crate::cardzones::sending(self, queue);
            self.execute_split(submitted, queue, &lists[start..end])?;
            marks.push(self.signal(submitted, queue)?);
            crate::queues::marked(queue);
            start = end;
        }
        let rest = &lists[start..];
        if !rest.is_empty() {
            presentq::title_send(self, queue);
            crate::cardzones::sending(self, queue);
            self.execute_split(submitted, queue, rest)?;
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(queue, self.signalled[other].load(Ordering::Acquire) > waited.max(done));
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        let last = self.signal(submitted, queue)?;
        Ok((marks, last))
    }

    /// [`Host::send_groups`] extended for `LARP_RT_BUILD_QUEUE=compute` boundaries.
    fn send_groups_rt(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
        rt: &[(usize, crate::rt::buildq::Boundary)],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        if !lists.is_empty() {
            self.prepare_execute_flush();
        }
        let mut marks = Vec::with_capacity(ends.len());
        let (mut start, mut e, mut r) = (0, 0, 0);
        loop {
            while let Some((_, b)) = rt.get(r) {
                if b.launches.is_empty() && !crate::rt::buildq::has_unwaited_on(queue) {
                    r += 1;
                } else {
                    break;
                }
            }
            let at = match (ends.get(e), rt.get(r)) {
                (None, None) => break,
                (a, b) => (*a.unwrap_or(&usize::MAX)).min(b.map_or(usize::MAX, |b| b.0)),
            };
            if at > start {
                presentq::title_send(self, queue);
                crate::cardzones::sending(self, queue);
                self.execute_split(submitted, queue, &lists[start..at])?;
                start = at;
            }
            let launches = rt[r..].iter().take_while(|b| b.0 == at).any(|b| !b.1.launches.is_empty());
            let is_end = ends.get(e) == Some(&at);
            let mark = if is_end || launches { Some(self.signal(submitted, queue)?) } else { None };
            while ends.get(e) == Some(&at) {
                marks.push(mark.unwrap_or_default());
                crate::queues::marked(queue);
                e += 1;
            }
            let signalled = [
                self.signalled[crate::queues::GRAPHICS].load(Ordering::Acquire),
                self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
            ];
            while let Some((_, b)) = rt.get(r).filter(|b| b.0 == at) {
                crate::rt::buildq::boundary(queue, &self.queues[queue], &self.fences, mark, signalled, b);
                r += 1;
            }
        }
        let rest = &lists[start..];
        if !rest.is_empty() {
            presentq::title_send(self, queue);
            crate::cardzones::sending(self, queue);
            self.execute_split(submitted, queue, rest)?;
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(queue, self.signalled[other].load(Ordering::Acquire) > waited.max(done));
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        let last = self.signal(submitted, queue)?;
        Ok((marks, last))
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    /// Lock-free check whether host queue `of` may still be running work signalled
    /// above `floor` (`larpcity/larp` #1447 `LARP_LAZY_TOUCH`).
    fn flies_above(&self, of: usize, floor: u64) -> bool {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return false;
        }
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        latest > floor.max(done)
    }

    /// [`Host::compute_lists`] fast path when no graphics flight is in the air above `floor`.
    fn compute_lists_no_flights(&self, title: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        let (value, why) = need;
        self.order(COMPUTE, value, why);
    }

    fn flights<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        let line = line();
        let flights: Vec<(u64, Option<&Touch>)> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if flight.queue == of && flight.fence > floor => Some((flight.fence, flight.touch_ref())),
                _ => None,
            })
            .collect();
        if flights.is_empty() {
            return None;
        }
        Some(f(&flights, waited))
    }

    /// Before a send of the layer's to the graphics queue (title bytes,
    /// textures, tile mappings, copies on the card): behind every compute
    /// flight in the air, as what the title's shaders read through views
    /// picked from a heap is not tracked. Counted as a send if `touches`
    /// says a flight names what it writes, else as could not tell, by the
    /// send's `kind` (a `SEND_` place of `crate::queues`). The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    fn graphics_send(&self, kind: usize, touches: impl Fn(&Touch) -> bool) {
        self.graphics_send_mode(kind, false, touches);
    }

    /// As [`Host::graphics_send`], except when `deferred_in_pre` is true the
    /// list is batched into `pre_lists` instead of executing immediately, so
    /// `sends_made` is left unset (avoiding a premature empty `sends_signal`
    /// before `pre_lists` even executes).
    fn graphics_send_mode(&self, kind: usize, deferred_in_pre: bool, touches: impl Fn(&Touch) -> bool) {
        if !deferred_in_pre {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        let decided = self.flights(crate::queues::COMPUTE, 0, |flights, waited| {
            let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
            let latest = live.last()?.0;
            Some((latest, live.iter().any(|(_, t)| t.is_none_or(&touches))))
        });
        if let Some(Some((latest, named))) = decided {
            let why = if named { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, latest, why) && !named {
                crate::queues::untold_send(kind);
            }
        }
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it.
    fn sends_signal(&self, submitted: &mut [u64; 2], late: bool) {
        if !self.sends_made.swap(false, Ordering::Relaxed) || !late {
            return;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => self.sends_at.store(value, Ordering::Release),
            Err(e) => fail(format_args!("the sends to the graphics queue could not be followed by a signal ({e})")),
        }
    }

    /// Tile mappings of reserved buffers (`crate::sparse`) go to the
    /// graphics queue ahead of the submission's lists: `send` puts them on
    /// the queue it is given. With `unmaps` (mappings taken out) the queue
    /// goes behind every compute flight in the air first
    /// ([`Host::graphics_send`]): a list that holds nothing of the tiles
    /// may still run there. New mappings need no wait: nothing sent before
    /// them reaches their tiles. Either way the send is marked, so that every
    /// compute submission from here on goes behind it ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, unmaps: bool, send: impl FnOnce(&ID3D12CommandQueue)) {
        if unmaps {
            self.graphics_send(crate::queues::SEND_TILES, |_| false);
        } else {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        // D3D12 forbids UpdateTileMappings on sparse RT buffers while the async
        // RT build compute queue has in-flight writes (`id=1047`).
        crate::rt::buildq::wait_queue(crate::queues::GRAPHICS, &self.queues[crate::queues::GRAPHICS]);
        crate::submitzones::host(|| send(&self.queues[crate::queues::GRAPHICS]));
    }

    /// Sends new geometry `UpdateTileMappings` directly on `stream_copy_queue`
    /// (D3D12 legal on `COPY` queues!), ordered strictly ahead of `pieces`
    /// `CopyBufferRegion`s on the same queue without touching `GRAPHICS` or
    /// `tiles_fence` (except after a rare graphics-side geometry unmap).
    pub(crate) fn stream_tiles_send(&self, send: impl FnOnce(&ID3D12CommandQueue)) {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value > self.stream_tiles_waited.load(Ordering::Relaxed) {
            self.stream_tiles_waited.store(value, Ordering::Relaxed);
            // SAFETY: plain query + Wait on our own fence signalled on GRAPHICS.
            if unsafe { self.tiles_fence.GetCompletedValue() } < value
                && let Err(e) = unsafe { self.stream_copy_queue.Wait(&self.tiles_fence, value) }
            {
                fail(format_args!("the stream copy queue could not wait for tile unmaps ({e})"));
            }
        }
        crate::submitzones::host(|| send(&self.stream_copy_queue));
        STREAM_COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
    }

    /// A send mapped chunks of the pieces' buffers on the graphics queue
    /// (`crate::sparse::send`, under the submission lock): a fence of
    /// their own is signalled behind them there, for the copy queue
    /// ([`Host::copies_behind_tiles`]). The queues' own fences are left to
    /// the submissions.
    pub(crate) fn geometry_tiles_sent(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our queue and a fence of ours.
        if let Err(e) = unsafe { self.queues[crate::queues::GRAPHICS].Signal(&self.tiles_fence, value) } {
            fail(format_args!("the tile mappings' fence could not be signalled on the graphics queue ({e})"));
        }
        self.tiles_sent.store(value, Ordering::Relaxed);
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has mapped every chunk of the pieces' buffers whose
    /// mapping was sent to it so far: a wait on the copy queue for the mappings' fence,
    /// unless it waits for that much already or the fence has reached it.
    /// Under the submission lock, as the sends are. No queue waits for
    /// what is sent after its own wait: the fence's signal is on the
    /// graphics queue before this wait is on the copy queue, and a host
    /// queue's wait for the copy queue ([`Host::behind_copies`]) is for a
    /// signal the copy queue got before or gets behind this.
    fn tiles_would_wait(&self) -> bool {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return false;
        }
        // SAFETY: a plain query.
        unsafe { self.tiles_fence.GetCompletedValue() < value }
    }

    fn copies_behind_tiles(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return;
        }
        self.tiles_waited.store(value, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and a fence of ours, at a value whose signal is
        // on the graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, value) } {
            fail(format_args!("the copy queue could not be told to wait for the tile mappings ({e})"));
        }
        crate::pieces::copies_waited();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue].fetch_max(other, Ordering::AcqRel).max(other)
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    fn graphics_lists(&self, g: &Touch, floor: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) =
            self.flights(COMPUTE, floor, |flights, waited| across(GRAPHICS, g, flights, waited, floor))
        else {
            return;
        };
        self.order(GRAPHICS, shared, crate::queues::WHY_SHARED);
        if let Some((latest, found)) = untold {
            let waited = self.order(GRAPHICS, latest, crate::queues::WHY_UNTOLD);
            crate::queues::untold_textures(GRAPHICS, found, waited);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// counted for the reason that asked the furthest (the title's first on
    /// a tie, then a setup list's, the sends', what both touch). `floor` is
    /// the graphics queue's fence value the title's waits put them behind
    /// ([`Host::title_ordered`]).
    fn compute_lists(&self, c: &Touch, title: u64, floor: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        let mut found = [0; 2];
        if let Some((shared, untold)) = self.flights(GRAPHICS, floor, |flights, waited| across(COMPUTE, c, flights, waited, floor)) {
            raise(shared, crate::queues::WHY_SHARED);
            if let Some((latest, textures)) = untold {
                raise(latest, crate::queues::WHY_UNTOLD);
                found = textures;
            }
        }
        let (value, why) = need;
        let waited = self.order(COMPUTE, value, why) && why == crate::queues::WHY_UNTOLD;
        if found != [0; 2] {
            crate::queues::untold_textures(COMPUTE, found, waited);
        }
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue ([`RELAY_FETCH`]), if
    /// the card has not run it: a wait on the relay's own fence. Called
    /// with [`QUEUE_ORDER`] held up to the lists' `ExecuteCommandLists`, so
    /// that a fetch is either behind them (it waits for every compute flight
    /// sent before it) or ahead of them. (Not in the card's clock's waits:
    /// the compute queue counts as running while it stands there.)
    fn behind_fetch(&self) {
        let mark = {
            let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
            match mark.as_mut() {
                Some(m) if m.told < m.value => {
                    m.told = m.value;
                    Some((m.fence.clone(), m.value))
                }
                _ => None,
            }
        };
        let Some((fence, value)) = mark else { return };
        // SAFETY: a plain query.
        if unsafe { fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        if let Err(e) = unsafe { self.queues[crate::queues::COMPUTE].Wait(&fence, value) } {
            fail(format_args!("the compute queue could not be told to wait for the relay's fetch ({e})"));
        }
        crate::queues::waited(crate::queues::COMPUTE, crate::queues::WHY_FETCH);
        crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_FETCH);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` on host queue `queue`
    /// (`crate::queues`), behind the flights whose fence values `after`
    /// names per host queue (the title's value waits before them met by
    /// those flights' bottom-of-pipe writes), and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        // The profiler's zones of what is done here around the submission.
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Join);
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, true, false, queue, after, order.len() == lists.len())
        };
        let Some((submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        // Compute `flight_effects` outside `LINE.lock()` using atomic `has_backs`.
        let effects = flight_effects(&sent, &lists, &order);
        let most = {
            let mut line = line();
            let flight_q = sent.queue;
            let flight_f = sent.fence;
            {
                let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
                join_ranges(
                    written,
                    sent.back
                        .iter()
                        .flat_map(|(_, ranges)| ranges.iter().copied())
                        .chain(sent.backs.iter().copied())
                        .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
                );
                join_copy_ranges(
                    by_copy,
                    sent.back
                        .iter()
                        .flat_map(|(shadow, ranges)| {
                            let owner = std::sync::Arc::as_ptr(shadow) as usize;
                            ranges.iter().map(move |&(a, b)| (owner, a, b))
                        })
                        .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                        .chain(closed_in_line(&sent.closed)),
                );
                in_air_changed(written, by_copy);
                *flying += order.len();
                items.push(Late::Run(Flight {
                    number: sent.number,
                    queue: flight_q,
                    fence: flight_f,
                    lists,
                    order,
                    card: sent.card,
                    back: sent.back,
                    closed: sent.closed,
                    backs: sent.backs,
                    touch: sent.touch,
                    layers: sent.layers,
                    sent_at: sent.sent_at,
                    effects,
                }));
            }
            for (at, what, bytes, mark) in sent.writes {
                line.line.push(Late::Write(at, what, bytes, mark));
                line.push_pending_write(Some((flight_q, flight_f, mark)), at, what, bytes);
            }
            line.sync_late_met_active();
            line.lists >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        crate::submitzones::to(crate::submitzones::Place::Most);
        if most {
            let cap = late_most();
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < cap);
        } else {
            LINE_MOVED.notify_one();
        }
        // (The lists of landed flights are reset by the lander, which each
        // landing wakes: not here, on the thread the frame waits for, nor
        // on the relay, whose landings every settle waits for.)
        drop(submitted);
    }

    /// Runs `list`, a closed list of frame generation's
    /// (`crate::dlssfg`), on the graphics queue, behind everything sent to
    /// it so far, and signals `fence` with `value` behind it. The list
    /// reads the texture the title presents and textures of the caller's
    /// own, and writes those and the swap chain's buffer: nothing a flight
    /// lands, so it is no flight and nothing settles for it.
    pub(crate) fn run_own(&self, list: &ID3D12GraphicsCommandList, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // SAFETY: a closed list, our queue and the caller's fence.
        unsafe {
            self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
            self.queues[crate::queues::GRAPHICS].Signal(fence, value)?;
        }
        self.card_sent(crate::queues::GRAPHICS);
        Ok(())
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        crate::queue::drain_submit_lane();
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], true, true, crate::queues::GRAPHICS, [0; 2], false) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let flight_q = sent.queue;
            let flight_f = sent.fence;
            let effects = flight_effects(&sent, &[], &[]);
            {
                let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
                join_ranges(
                    written,
                    sent.back
                        .iter()
                        .flat_map(|(_, ranges)| ranges.iter().copied())
                        .chain(sent.backs.iter().copied())
                        .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
                );
                join_copy_ranges(
                    by_copy,
                    sent.back
                        .iter()
                        .flat_map(|(shadow, ranges)| {
                            let owner = std::sync::Arc::as_ptr(shadow) as usize;
                            ranges.iter().map(move |&(a, b)| (owner, a, b))
                        })
                        .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                        .chain(closed_in_line(&sent.closed)),
                );
                in_air_changed(written, by_copy);
                *flying += 1;
                items.push(Late::Run(Flight {
                    number,
                    queue: flight_q,
                    fence: flight_f,
                    lists: Vec::new(),
                    order: Vec::new(),
                    card: sent.card,
                    back: sent.back,
                    closed: sent.closed,
                    backs: sent.backs,
                    touch: sent.touch,
                    layers: sent.layers,
                    sent_at: sent.sent_at,
                    effects,
                }));
            }
            for (at, what, bytes, mark) in sent.writes {
                line.line.push(Late::Write(at, what, bytes, mark));
                line.push_pending_write(Some((flight_q, flight_f, mark)), at, what, bytes);
            }
            line.sync_late_met_active();
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Lightweight submission path for the present back-buffer copy list
    /// (`LARP_FAST_PRESENT_SUBMIT`, default ON): executes and signals only
    /// `list` on `GRAPHICS` ordered behind any active async compute work,
    /// bypassing full `Host::submit` preparation (write-watch, descriptor/slot
    /// drains, `PreBatch`, `Touch::of`, and buffer-copy scans).
    fn execute_present_copy(&self, list: &HostList) -> u64 {
        crate::queue::drain_submit_lane();
        late_threads();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        let compute_sent = self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire);
        if compute_sent > 0 {
            self.order(crate::queues::GRAPHICS, compute_sent, crate::queues::WHY_SHARED);
        }
        let lists = [Some(list.list.clone().into())];
        let (_, fence) = match self.send_groups(&mut submitted, crate::queues::GRAPHICS, &lists, &[]) {
            Ok(sent) => sent,
            Err(e) => fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")),
        };
        self.card_sent(crate::queues::GRAPHICS);
        {
            let mut line = line();
            line.lists += 1;
            line.line.push(Late::Run(Flight {
                number: this_submission,
                queue: crate::queues::GRAPHICS,
                fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: None,
                back: Vec::new(),
                closed: Vec::new(),
                backs: Vec::new(),
                touch: None,
                layers: crate::cardzones::layers_sent(1, crate::queues::GRAPHICS),
                sent_at: crate::cardzones::sent_at(),
                effects: false,
            }));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        this_submission
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air ([`late`]) and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// `submitted` is the submission lock's value (held by the caller; the
    /// landing thread never takes it); `why` one of the `WHY_` places.
    /// Nothing happens if nothing flies.
    fn settle(&self, _submitted: &mut [u64; 2], why: usize) {
        if !late() {
            return;
        }
        let _zone = larp_tracy::zone!("settle: every flight landed", "why {why}");
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
        relay_wait(why, |line| line.line.is_empty() && !line.settling);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent to host
    /// queue `queue` (the graphics queue without `late`), behind the flights
    /// `after` names, and what is to be done once they have run comes back
    /// with the submission lock still held.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        own: bool,
        queue: usize,
        after: [u64; 2],
        unique: bool,
    ) -> Option<(std::sync::MutexGuard<'a, [u64; 2]>, Sent)> {
        let queue = if late { queue } else { crate::queues::GRAPHICS };
        // Diagnostics, with the fed heap's check: the lists' host queue,
        // for its lines (`crate::heapfeed::Reads::check`).
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Submitting::to(queue);
        // The profiler's zones of the stages from here to the return.
        let _zones = crate::submitzones::submission();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // Diagnostics: the phases of the submission (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let locked = std::time::Instant::now();
        crate::submitzones::to(crate::submitzones::Place::Plan);
        let was_working = working(true);
        submitting(1, runs.len());
        // If `LARP_HEAP_PASS_ASYNC=1` offloaded this frame's descriptor-heap
        // buffer sweep to `larp-heap-pass`, ensure it has finished and attach
        // its buffer-copy refreshes before `plan_card_order` / `AskOnce`.
        {
            let mut heap_need = 0u64;
            let mut heap_target: Option<&HostList> = None;
            for &list in runs {
                let s = list.heap_pass_stamp();
                if s > 0 {
                    if heap_target.is_none() {
                        heap_target = Some(list);
                    }
                    if s > heap_need {
                        heap_need = s;
                    }
                }
            }
            if let Some(target) = heap_target {
                crate::draw::wait_async_heap_pass_for_submit(heap_need, target);
            }
        }
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        if late {
            plan_card_order(runs);
        } else {
            PLANNED.with(|p| p.borrow_mut().clear());
        }
        crate::submitzones::to(crate::submitzones::Place::Blocked);
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some(why) = late_blocked(runs) {
            if why == WHY_READ {
                #[cfg(feature = "diagnostics")]
                let read_settle = ReadSettle::begin(runs);
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| blocked_by(&line.written, &line.by_copy, runs, false).is_none());
                #[cfg(feature = "diagnostics")]
                read_settle.end();
            } else {
                self.settle(&mut submitted, why);
            }
        }
        crate::submitzones::to(crate::submitzones::Place::Sweep);
        tick();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if now_ms() > SWEPT.load(Ordering::Relaxed) + SWEEP_SETTLE_MS {
            // Run sweep without draining the GPU pipeline: stage::sweep and
            // shadow::let_go_idle guard in-flight resources via IDLE_FRAMES,
            // refcounts, and deferred retirement (`retire_release`).
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        crate::submitzones::to(crate::submitzones::Place::Begin);
        let begin_hitch = crate::hitch::enabled();
        let t_begin0 = begin_hitch.then(std::time::Instant::now);
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        let t_begin1 = begin_hitch.then(std::time::Instant::now);
        // The title's freed view slots whose lists have finished go back to its pool.
        crate::slotfree::send();
        let t_begin2 = begin_hitch.then(std::time::Instant::now);
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        if queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, after[crate::queues::COMPUTE], crate::queues::WHY_TITLE);
        }
        let floor = self.title_ordered(queue, after);
        crate::queues::submitted(queue);
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        let setup = runs.iter().any(|r| r.repeat().syncs);
        for r in runs {
            let repeat = r.repeat();
            if repeat.again {
                crate::queues::repeated(queue, repeat.syncs, repeat.worked);
            }
        }
        if setup && queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE], crate::queues::WHY_SETUP);
        }
        // Kick off already-queued geometry `pieces` (with any required tile
        // mappings), buffer-object / taken-buffer, and fed-heap DMA on the copy
        // queue immediately so PCIe transfers overlap with submission preparation.
        // Skip for `present_copy` (`own`) and empty no-GPU-work submissions so
        // they never fire redundant `ExecuteCommandLists` into a congested WDDM queue.
        let early_readbacks = if crate::perf_flags::opt_copy_batch()
            && !own
            && runs.iter().any(|r| r.has_gpu_work())
        {
            let kick_pieces = queue == crate::queues::GRAPHICS
                || runs.iter().any(|r| {
                    r.has_copies_held.load(Ordering::Relaxed)
                        || r.has_held_spans.load(Ordering::Relaxed)
                });
            self.early_copy_kick(this_submission, kick_pieces)
        } else {
            Vec::new()
        };
        let t_begin3 = begin_hitch.then(std::time::Instant::now);
        // Batch layer upload helper lists (`object_send`, `mips_send`, `texture_drain`,
        // readbacks) into ONE shared pre-submission command list when submitting late
        // on the graphics queue, eliminating 1-4 separate Reset/Close + WDDM submits.
        let mut pre_lists: Option<PreBatch<'_>> =
            (late && queue == crate::queues::GRAPHICS).then(|| PreBatch::new(self, this_submission));
        // Uploads into title texture objects at the title's events (`crate::texevents`,
        // video planes): skip for `present_copy` (`own`) and for compute submissions
        // that bind neither a view heap nor named textures (so they stay batched into
        // the next `GRAPHICS` `PreBatch` instead of issuing a standalone `GRAPHICS`
        // `ExecuteCommandLists` + cross-queue wait).
        let need_object_send = !own
            && (queue == crate::queues::GRAPHICS
                || runs.iter().any(|r| {
                    r.has_named.load(Ordering::Relaxed) || r.bound_view_heap.load(Ordering::Relaxed) != 0
                }));
        if need_object_send {
            self.object_send(this_submission, pre_lists.as_mut());
        }
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t_begin0, t_begin1, t_begin2, t_begin3) {
            let total = t0.elapsed();
            if total.as_micros() >= 4_000 {
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    frame = crate::frame::current(),
                    queue,
                    total_ms = format_args!("{:.1}", total.as_secs_f64() * 1000.0),
                    make_waiting_ms = format_args!("{:.1}", t1.duration_since(t0).as_secs_f64() * 1000.0),
                    slotfree_ms = format_args!("{:.1}", t2.duration_since(t1).as_secs_f64() * 1000.0),
                    early_kick_ms = format_args!("{:.1}", t3.duration_since(t2).as_secs_f64() * 1000.0),
                    object_send_ms = format_args!("{:.1}", t3.elapsed().as_secs_f64() * 1000.0),
                    "begin_detail"
                );
            }
        }
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let (lock, before) = ((locked - called).as_micros() as u64, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len() + 1);
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        // Reuse the submitting thread's `Batch` capacity across submissions.
        thread_local! {
            static BATCH_POOL: std::cell::RefCell<Batch> = std::cell::RefCell::new(Batch::default());
        }
        let mut batch = BATCH_POOL.with(|b| std::mem::take(&mut *b.borrow_mut()));
        let mut prelude: Vec<PreludeWork<CardFill>> = Vec::new();
        let fold_barriers = !own && !dred_on() && queue == crate::queues::GRAPHICS;
        #[cfg(feature = "diagnostics")]
        let fold_barriers = fold_barriers
            && !timing()
            && crate::capture::folder().is_none()
            && !crate::passrec::on();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (one run showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        crate::submitzones::to(crate::submitzones::Place::AskOnce);
        crate::vmcalls::set(crate::vmcalls::Phase::AskOnce);
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        {
            thread_local! {
                static ASK_SCRATCH: std::cell::RefCell<(FastMap<usize, (usize, usize)>, Vec<(usize, usize)>)> =
                    std::cell::RefCell::new((FastMap::default(), Vec::new()));
            }
            ASK_SCRATCH.with(|cell| {
                let (spans, ranges) = &mut *cell.borrow_mut();
                spans.reuse();
                ranges.reuse();
                for list in runs {
                    if !list.has_watched_refreshes.load(Ordering::Relaxed) {
                        continue;
                    }
                    for step in &list.deferred().copies {
                        if let Step::Refresh(shadow, address, len, _) = step
                            && !shadow.unwatched()
                        {
                            let span = spans
                                .entry(std::sync::Arc::as_ptr(shadow) as usize)
                                .or_insert((*address, *address + *len));
                            *span = (span.0.min(*address), span.1.max(*address + *len));
                        }
                    }
                }
                // The sources of steps done on the card ([`copy_late`],
                // [`refresh_late`]): whether the title wrote them under the
                // flights' writes is told by this asking.
                let mut add_span = |shadow: &std::sync::Arc<crate::shadow::Shadow>, a: usize, b: usize| {
                    if shadow.unwatched() {
                        return;
                    }
                    let span = spans.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert((a, b));
                    *span = (span.0.min(a), span.1.max(b));
                };
                PLANNED.with(|p| {
                    for planned in p.borrow().values() {
                        match planned {
                            Planned::Copy(source, _, src, len, _) => add_span(source, *src, *src + *len),
                            Planned::Refresh(pieces) => {
                                for (w, a, b) in pieces {
                                    add_span(w, *a, *b);
                                }
                            }
                            Planned::Fill(shadow, _, _, _, _, from, to) => add_span(shadow, *from, *to),
                            Planned::Wait(..) => {}
                        }
                    }
                });
                ranges.extend(spans.values().copied());
                crate::watch::ask_once(ranges);
                // Steps planned for the card whose source the title wrote under
                // the flights' writes: off the plan, and if that blocks the
                // submission now, the wait it would have had before its steps
                // (only for the flights that write what it reads), and the
                // asking again (the landing wrote title memory).
                if late && recheck_plan() && late_blocked(runs) == Some(WHY_READ) {
                    let settling = std::time::Instant::now();
                    {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                        relay_wait(WHY_READ, |line| blocked_by(&line.written, &line.by_copy, runs, false).is_none());
                    }
                    let waited = settling.elapsed();
                    CARD_ORDER[7].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                    settled += waited;
                    crate::watch::ask_once(ranges);
                }
                // Behind flights: the title wrote memory that a flight's shaders
                // may write too, and this submission refreshes it. The flights
                // are settled, and the asking made again: the copy-back wrote
                // title memory, which other copies of it must see.
                if behind && stale_under_flights(runs) {
                    let settling = std::time::Instant::now();
                    self.settle(&mut submitted, WHY_STALE);
                    settled += settling.elapsed();
                    crate::watch::ask_once(ranges);
                }
            });
        }
        crate::vmcalls::set(crate::vmcalls::Phase::Refresh);
        let mut noted = PreludeNotes::default();
        // Where groups of `lists` end ([`Host::send_groups`]), and per run
        // the group its list is in.
        let mut ends: Vec<usize> = Vec::new();
        let mut groups_of: Vec<usize> = Vec::with_capacity(runs.len());
        // `LARP_RT_BUILD_QUEUE=compute`: places in `lists` with RT build launches or waits.
        let mut rt_at: Vec<(usize, crate::rt::buildq::Boundary)> = Vec::new();
        let mut pending_solo: Option<&HostList> = None;
        let materialize_solo = |pending_solo: &mut Option<&HostList>, prelude: &mut Vec<PreludeWork<CardFill>>| {
            if let Some(solo) = pending_solo.take() {
                if let Some(batches) = solo.fold_barriers(true, unique) {
                    queue_barriers(prelude, batches);
                }
                crate::allocators::skipped();
            }
        };
        let passthrough = prelude_passthrough();
        let any_waits = PLANNED.with(|p| p.borrow().values().any(|v| matches!(v, Planned::Wait(..))));
        for (i, list) in runs.iter().enumerate() {
            crate::submitzones::to(crate::submitzones::Place::Steps);
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            if any_waits {
                let waits: Vec<(usize, usize)> = PLANNED.with(|p| {
                    p.borrow().values().filter_map(|v| match v {
                        &Planned::Wait(l, a, b) if l == i => Some((a, b)),
                        _ => None,
                    }).collect()
                });
                if !waits.is_empty() {
                    let met = |line: &Line| waits.iter().any(|&(a, b)| touches(&line.written, a, b));
                    if met(&line()) {
                        let waiting = std::time::Instant::now();
                        {
                            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                            relay_wait(WHY_READ, |line| !met(line));
                        }
                        let waited = waiting.elapsed();
                        FILL_LATE[1].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                        settled += waited;
                    }
                }
            }
            let was_untouched = list.submit_prepare_and_run(this_submission, &mut batch);
            crate::submitzones::to(crate::submitzones::Place::Preludes);
            firsts.push(lists.len());
            let repeat = list.repeat();
            let rt_boundary = list.rt_boundary_now();
            if queue == crate::queues::GRAPHICS {
                let repeat_sync = repeat.again && repeat.syncs;
                let fills = list.prelude_fills(&mut noted);
                if repeat_sync || !fills.is_empty() {
                    materialize_solo(&mut pending_solo, &mut prelude);
                }
                queue_prelude(&mut prelude, repeat_sync, fills);
                let released = list.released();
                let list_foldable = fold_barriers
                    && !released
                    && list.alloc_kind() == crate::allocators::DIRECT
                    && rt_boundary.is_none()
                    && list.hudless() == 0;
                let write_mark = late && list.ends_at_write();
                #[cfg(feature = "diagnostics")]
                let separate = !late && timing();
                #[cfg(not(feature = "diagnostics"))]
                let separate = false;
                if list_foldable && list.is_barrier_only() {
                    if passthrough && prelude.is_empty() && pending_solo.is_none() && !separate {
                        if i == 0 {
                            crate::cardzones::layers_before(0, queue);
                        }
                        list.layouts_submitted();
                        if write_mark {
                            lists.push(Some(list.list.clone().into()));
                            groups_of.push(ends.len());
                            ends.push(lists.len());
                        } else {
                            pending_solo = Some(list);
                            groups_of.push(ends.len());
                        }
                        continue;
                    }
                    materialize_solo(&mut pending_solo, &mut prelude);
                    if let Some(batches) = list.fold_barriers(true, unique) {
                        list.layouts_submitted();
                        queue_barriers(&mut prelude, batches);
                    }
                    let standalone = if write_mark || separate {
                        self.flush_prelude(this_submission, &mut prelude, &mut lists)
                    } else {
                        false
                    };
                    if i == 0 || standalone {
                        crate::cardzones::layers_before(i, queue);
                    }
                    crate::allocators::skipped();
                    groups_of.push(ends.len());
                    if write_mark {
                        ends.push(lists.len());
                    }
                    continue;
                }
                let skip_empty = late
                    && !own
                    && !released
                    && crate::perf_flags::opt_skip_empty_lists()
                    && !crate::cardzones::active()
                    && was_untouched
                    && !list.has_gpu_work()
                    && !list.ends_at_write()
                    && list.hudless() == 0;
                let send_title_list = !released && !skip_empty;
                let standalone = if send_title_list || write_mark || separate || rt_boundary.is_some() {
                    if prelude.is_empty()
                        && let Some(solo) = pending_solo.take()
                    {
                        lists.push(Some(solo.list.clone().into()));
                        false
                    } else {
                        materialize_solo(&mut pending_solo, &mut prelude);
                        self.flush_prelude(this_submission, &mut prelude, &mut lists)
                    }
                } else {
                    false
                };
                if i == 0 || standalone {
                    crate::cardzones::layers_before(i, queue);
                }
                if let Some(b) = rt_boundary {
                    rt_at.push((lists.len(), b));
                }
                if !send_title_list {
                    crate::allocators::skipped();
                } else {
                    #[cfg(feature = "diagnostics")]
                    if list.untouched() {
                        crate::allocators::sent_untouched();
                    }
                    list.layouts_submitted();
                    lists.push(Some(list.list.clone().into()));
                    crate::hudless::submitted(list.take_hudless());
                }
                groups_of.push(ends.len());
                if write_mark {
                    ends.push(lists.len());
                }
            } else {
                if repeat.again
                    && repeat.syncs
                    && let Some(sync) = self.sync_list(this_submission)
                {
                    lists.push(Some(sync));
                }
                if let Some(p) = list.prelude(&mut noted) {
                    lists.push(Some(p));
                }
                crate::cardzones::layers_before(i, queue);
                if let Some(b) = rt_boundary {
                    rt_at.push((lists.len(), b));
                }
                if list.released() {
                    crate::allocators::skipped();
                } else if late
                    && !own
                    && crate::perf_flags::opt_skip_empty_lists()
                    && !crate::cardzones::active()
                    && was_untouched
                    && !list.has_gpu_work()
                    && !list.ends_at_write()
                    && list.hudless() == 0
                {
                    crate::allocators::skipped();
                } else {
                    #[cfg(feature = "diagnostics")]
                    if list.untouched() {
                        crate::allocators::sent_untouched();
                    }
                    list.layouts_submitted();
                    lists.push(Some(list.list.clone().into()));
                    crate::hudless::submitted(list.take_hudless());
                }
                groups_of.push(ends.len());
                if late && list.ends_at_write() {
                    ends.push(lists.len());
                }
            }
        }
        let mut tail = if prelude.is_empty()
            && let Some(solo) = pending_solo.take()
        {
            if share_trailing_prelude(true, late && fold_barriers) {
                Some(SubmissionTail::SoloBarrier {
                    host: self,
                    solo,
                    unique,
                })
            } else {
                lists.push(Some(solo.list.clone().into()));
                None
            }
        } else {
            materialize_solo(&mut pending_solo, &mut prelude);
            if share_trailing_prelude(!prelude.is_empty(), late && fold_barriers) {
                Some(self.open_prelude(&mut prelude))
            } else {
                self.flush_prelude(this_submission, &mut prelude, &mut lists);
                None
            }
        };
        crate::cardzones::layers_before(runs.len(), queue);
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        if !own {
            crate::copyback::behind(self, runs, this_submission, &mut noted.moves, &mut tail);
        }
        crate::submitzones::to(crate::submitzones::Place::Flush);
        batch.flush();
        batch.refreshes.reuse();
        batch.index.reuse();
        BATCH_POOL.with(|b| *b.borrow_mut() = batch);
        crate::submitzones::to(crate::submitzones::Place::Snapshots);
        crate::watch::ask_once_end();
        crate::vmcalls::set(crate::vmcalls::Phase::Snapshot);
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::CardBefore);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late;
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // The pieces' uploads (`crate::pieces`): ahead of everything of
        // this submission (merged into `small_and_heap_send` when copy batching is ON).
        if !crate::perf_flags::opt_copy_batch() {
            crate::submitzones::to(crate::submitzones::Place::PiecesSend);
            self.pieces_send(this_submission);
        }
        // Textures of the title's events (`crate::texevents`): their copies
        // ahead of this submission's lists, then the slots the events wrote.
        crate::submitzones::to(crate::submitzones::Place::TextureSend);
        self.texture_send(this_submission, pre_lists.as_mut());
        // Buffer objects (`crate::bufobj`, diagnostics): the lists that used
        // one while a write lock on it was open, against the lock now; and
        // the check's sweep, once a frame.
        // An object a list used under an open write lock: the title wrote
        // the bytes the list reads before it recorded the use, and the
        // close that would send them up has not come or comes later. Its
        // bytes as they are now go up ahead of this submission, as the
        // console's GPU reads them when the list runs.
        // Each object goes up once a submission however many of its lists used it: every
        // upload lands ahead of all of them and reads the same title memory.
        let mut sent_objects: FastSet<*const crate::bufobj::Object> = FastSet::default();
        for l in runs.iter() {
            // Diagnostics: the list's uses of textures against the title's
            // barriers, in the order of submission.
            #[cfg(feature = "diagnostics")]
            crate::barriers::submitted(l);
            let used = l.take_open_uses();
            for object in used.iter().filter(|o| o.in_class()) {
                if !sent_objects.insert(std::sync::Arc::as_ptr(object)) {
                    continue;
                }
                // Skip redundant whole-buffer re-upload when the write lock closed
                // after the list recorded its use and the close's fresher upload is
                // already queued ahead of this submission (`larp-dilih` `opensend.rs`).
                if object.close_queued() {
                    continue;
                }
                crate::bufobj::lock_event(object);
                if matches!(
                    crate::shadow::object_written_at_submit(object, this_submission),
                    crate::bufobj::Closed::Sent
                ) {
                    crate::bufobj::sent_at_submission(object.len as u64);
                }
            }
            #[cfg(feature = "diagnostics")]
            if !used.is_empty() {
                crate::bufobj::submitting(used);
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::perf_flags::diag_checks() {
            crate::bufobj::check::sweep();
        }
        // Taken buffers' and buffer objects' bytes
        // (`crate::shadow::owned_sends`): up ahead of everything.
        crate::submitzones::to(crate::submitzones::Place::SmallSend);
        if crate::perf_flags::opt_copy_batch() {
            self.small_and_heap_send(this_submission, early_readbacks, pre_lists.as_mut());
        } else {
            if crate::shadow::owned_sends_waiting() {
                self.small_send(this_submission);
            }
            // The fed heap's copies (`crate::heapfeed`), whichever threads
            // queued them: to the copy queue, and this submission's lists behind
            // them where they are sent ([`Host::behind_copies`]).
            if crate::heapfeed::queued() {
                crate::heapfeed::send(self, this_submission);
            }
        }
        // Signal copy_fence early behind upload work so DMA can complete and
        // signal concurrently with tile mapping and card_before prep.
        self.signal_copies();
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, on the
        // graphics queue (RT) or stream_copy_queue (geometry) ahead of them.
        crate::sparse::send(self);
        if stream_copy_queue_on() {
            self.signal_stream_copies();
        }
        crate::submitzones::to(crate::submitzones::Place::CardBefore);
        crate::watchdog::mark(crate::watchdog::SUBMIT, crate::watchdog::SUBMIT_PREP);
        let card = self.card_before(runs, flown, queue, tail.as_mut());
        if let Some(tail) = tail {
            tail.close(this_submission, &mut lists);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        self.sends_signal(&mut submitted, late);
        let prepared = std::time::Instant::now();
        static LAST_COMPUTE_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if late && queue == crate::queues::COMPUTE {
            LAST_COMPUTE_FRAME.store(crate::frame::current().max(1), Ordering::Relaxed);
        }
        let last_c = LAST_COMPUTE_FRAME.load(Ordering::Relaxed);
        let compute_active = last_c != 0 && crate::frame::current().saturating_sub(last_c) <= 8;
        let compute_in_flight = late
            && queue == crate::queues::GRAPHICS
            && {
                let sig = self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire);
                // SAFETY: plain fence query.
                sig > 0 && unsafe { self.fences[crate::queues::COMPUTE].GetCompletedValue() } < sig
            };
        let need_touch = late
            && (!skip_idle_touch_enabled()
                || queue != crate::queues::GRAPHICS
                || compute_active
                || compute_in_flight);
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. When the opposite queue has no flights above
        // `floor` (and `!own` so `Flight` retains `lists`/`card`), defer
        // `Touch::of` construction lazily into `FlightTouch::Later` (`larpcity/larp` #1447).
        let touch = if !need_touch {
            None
        } else if !own && !self.flies_above(crate::queues::other(queue), floor) {
            if queue == crate::queues::COMPUTE {
                self.compute_lists_no_flights(after[crate::queues::GRAPHICS], setup);
            }
            Some(FlightTouch::Later {
                noted,
                from: submitted[queue],
                made: OnceLock::new(),
            })
        } else {
            let t = Box::new(Touch::of(runs, card.as_ref(), &noted, submitted[queue]));
            if queue == crate::queues::GRAPHICS {
                self.graphics_lists(&t, floor);
            } else {
                self.compute_lists(&t, after[crate::queues::GRAPHICS], floor, setup);
            }
            Some(FlightTouch::Ready(t))
        };
        let staged_directories = self.stage_memory_directories(runs, this_submission);
        if late {
            let mut pre_count = 0usize;
            let mut pre_marked = false;
            if let Some(batch) = pre_lists {
                let mut pre = batch.finish();
                if !pre.is_empty() {
                    pre_count = pre.len();
                    for e in &mut ends {
                        *e += pre_count;
                    }
                    for (pos, _) in &mut rt_at {
                        *pos += pre_count;
                    }
                    if pre_count == 1 {
                        lists.insert(0, pre.pop().unwrap());
                    } else {
                        pre.extend(lists);
                        lists = pre;
                    }
                    // When title async compute is actively submitting and title draws
                    // follow `pre_lists`, place a fence mark right after `pre_lists` so
                    // subsequent compute submissions wait only for ~0.1 ms texture uploads
                    // instead of the full graphics render pass. When compute is idle
                    // (e.g. `LARP_SUBRENDER_WORKERS=8`), skip the extra WDDM Execute/Signal split.
                    let pre_compute_active = last_c != 0
                        && crate::frame::current().saturating_sub(last_c) <= 4;
                    if pre_count < lists.len() && pre_compute_active {
                        ends.insert(0, pre_count);
                        for g in &mut groups_of {
                            *g += 1;
                        }
                        pre_marked = true;
                    }
                }
            }
            crate::submitzones::to(crate::submitzones::Place::Execute);
            crate::watchdog::mark(crate::watchdog::SUBMIT, crate::watchdog::SUBMIT_EXEC);
            let signalled = crate::submitzones::host(|| {
                // The compute queue's lists and the relay's fetch go to the
                // queues one at a time ([`Host::behind_fetch`]).
                let _order = (queue == crate::queues::COMPUTE).then(|| {
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.behind_fetch();
                    order
                });
                // A group that would end with the submission's last list
                // is the submission itself.
                ends.retain(|&end| end < lists.len());
                // Behind every copy the copy queue was sent so far, whichever
                // thread queued it: the lists may read what any of them
                // copies.
                self.behind_copies(queue);
                if rt_at.is_empty() {
                    self.send_groups(&mut submitted, queue, &lists, &ends)
                } else {
                    self.send_groups_rt(&mut submitted, queue, &lists, &ends, &rt_at)
                }
            });
            self.card_sent(queue);
            crate::submitzones::to(crate::submitzones::Place::After);
            let (marks, fence) = match signalled {
                Ok(sent) => sent,
                Err(e) => fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")),
            };
            sendprep::sent(queue, fence, runs);
            crate::copyback::signalled(this_submission, queue, fence);
            for directory in staged_directories {
                directory.read_by(queue, fence);
            }
            if pre_count > 0 {
                let pre_fence = if pre_marked { marks.first().copied().unwrap_or(fence) } else { fence };
                self.sends_at.store(pre_fence, Ordering::Release);
            }
            let back = declared_writes(runs);
            let closed = closed_ranges(runs);
            let mut backs: Vec<(usize, usize)> = Vec::new();
            for l in runs {
                if !l.has_backs.load(Ordering::Relaxed) {
                    continue;
                }
                let d = l.deferred();
                for &(_, at, [row, rows, pitch]) in &d.backs {
                    if row > 0 && rows > 0 {
                        let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                        backs.push((at, at.saturating_add(span)));
                    }
                }
            }
            // Each write counts from the signal behind its list's group.
            let mut writes: Vec<(usize, crate::queue::Written, usize, u64)> = Vec::new();
            for (l, &group) in runs.iter().zip(&groups_of) {
                if !l.has_writes.load(Ordering::Relaxed) {
                    continue;
                }
                let mark = marks.get(group).copied().unwrap_or(fence);
                let d = l.deferred();
                writes.extend(d.writes.iter().map(|&(at, what, bytes)| (at, what, bytes, mark)));
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            crate::watchdog::mark(crate::watchdog::SUBMIT, crate::watchdog::IDLE);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock, before);
            let sent = Sent {
                number: this_submission,
                queue,
                fence,
                card,
                back,
                closed,
                backs,
                writes,
                touch,
                layers: crate::cardzones::layers_sent(runs.len(), queue),
                sent_at: crate::cardzones::sent_at(),
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`LARP_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        crate::submitzones::to(crate::submitzones::Place::Sync);
        submitting(2, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Card);
        // Behind every copy the copy queue was sent so far, as above.
        self.behind_copies(crate::queues::GRAPHICS);
        for (i, group) in groups.iter().enumerate() {
            let _zone = larp_tracy::zone!("synchronous submission: run and wait");
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let waited = self.send_lists(&mut submitted, crate::queues::GRAPHICS, group).and_then(|value| {
                    if !rt_at.is_empty() && i + 1 == groups.len() {
                        crate::rt::buildq::sync_sent(&self.fences[crate::queues::GRAPHICS], value, &rt_at);
                    }
                    self.card_sent(crate::queues::GRAPHICS);
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)
                });
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _waiting = crate::submitzones::within(crate::submitzones::Kind::Landings);
                        // A submission the card has not finished in 5 s is
                        // named with what it holds, then waited for as
                        // before: a title that waits on it gives up
                        // (the title's watchdog after about 30 s)
                        // and nothing said which lists were on the card.
                        #[cfg(feature = "diagnostics")]
                        if WaitForSingleObject(self.event, 5000) == windows::Win32::Foundation::WAIT_TIMEOUT {
                            let held = if timing() { &runs[i..=i] } else { &runs[..] };
                            tracing::warn!(lists = held.len(), submission = this_submission, "host submission: not finished after 5 s; its lists follow");
                            for (n, run) in held.iter().enumerate() {
                                let pipelines = run.pipeline_names();
                                let notes = run.notes.lock().unwrap_or_else(|e| e.into_inner());
                                tracing::warn!("  unfinished list {n}: {} commands, pipelines {pipelines:?}", notes.len());
                                // (all of them: the one the card stopped in may be the
                                // list's first, as vkd3d-proton's breadcrumbs showed)
                                for note in notes.iter().take(400) {
                                    tracing::warn!("  unfinished list {n} command: {}", note.0.chars().take(6000).collect::<String>());
                                }
                            }
                            wait_long(self.event, "a host submission");
                            tracing::warn!(ms = started.elapsed().as_millis(), submission = this_submission, "host submission: finished after all");
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        {
                            let _waiting = crate::submitzones::within(crate::submitzones::Kind::Landings);
                            WaitForSingleObject(self.event, INFINITE);
                        }
                        stood(started);
                        working(true);
                    }
                    // Not sent, or sent and not waited for: what follows
                    // counts this submission finished, and what it retired
                    // is freed on that count, under lists that may run.
                    Err(e) => fail(format_args!("a synchronous submission could not be sent and waited for ({e})")),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let mut timed = 0.0;
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    timed += ms;
                    crate::copystat::command_took(&op, ms);
                }
                // What the wait took past the timed commands.
                use crate::copystat::C;
                let outside = (started.elapsed().as_secs_f64() * 1e3 - timed).max(0.0);
                crate::copystat::add(C::TimedGroups, 1);
                crate::copystat::add(if i == 0 { C::TimedOutsideFirstUs } else { C::TimedOutsideUs }, (outside * 1e3) as u64);
                let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                crate::copystat::add(C::UntimedCommands, notes.saturating_sub(STAMPS as usize - 1) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::debug!(ms = started.elapsed().as_millis(), commands, "host lists: a slow one (timing run)");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::debug!("  slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        crate::cardzones::layers_unread();
        FINISHED.store(this_submission, Ordering::Release);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipeline_names())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipeline_names())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "host submission: slow, over 250 ms");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            // Flights sent ahead were settled before this submission was
            // sent: the card stood in one of these lists.
            for (n, run) in runs.iter().enumerate() {
                let pipelines = run.pipeline_names();
                tracing::error!("the submission at the removal, list {n} of {}: pipelines {pipelines:?}", runs.len());
            }
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Back);
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = declared_writes(runs);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock, before);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if crate::host::late() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // What waited for this submission goes once the submission lock is
        // let go (the drops need no lock of ours, and no other submission
        // need wait for them), and still before the caller hears that the
        // submission is done.
        drop(submitted);
        bury(this_submission);
        working(was_working);
        None
    }

    /// With `LARP_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (the whole
    /// command in a diagnostics build, the program in one without; or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        if !dred_on() {
            return dred_next_start().to_owned();
        }
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            // vkd3d-proton has only the settings, as stubs: no data.
            return "; no device-removed data from this D3D12".to_owned();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                // Without the settings the runtime answers DXGI_ERROR_UNSUPPORTED
                // (0x887A0004), which reads like the removal's reason: it is not.
                Err(_) if !dred_on() => {
                    text.push_str(
                        "; no breadcrumbs: device-removed data is off (LARP_D3D12_DRED=1 records the command \
                         each list stopped at and the faulting address)",
                    );
                    return text;
                }
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            // No list in flight and no faulting address: the GPU was not
            // stopped in a command of ours. The removal came from outside the
            // lists (the driver itself, e.g. NVIDIA's shader heap filled, or
            // a reset), which a switch on what the lists do will not change.
            if progress.is_empty() && fault_va.is_none() {
                text.push_str(
                    "; no list was in flight and no page fault: the device was removed outside our command \
                     lists (on NVIDIA check the shader heap: larp.exe nv-profile)",
                );
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipeline_names();
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12 debug layer: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// This thread's own view heaps ([`TargetViews`]): the start of each,
    /// render target and depth.
    fn target_views(&self) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE) {
        TARGET_VIEWS.with(|views| {
            let views = views.get_or_init(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: kind,
                            NumDescriptors: count,
                            ..Default::default()
                        })
                    }
                    .unwrap_or_else(|e| fail(format_args!("no heap for a thread's target views ({e})")))
                };
                TargetViews {
                    rtvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_SLOTS),
                    dsvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
                }
            });
            // SAFETY: plain queries of live heaps.
            unsafe { (views.rtvs.GetCPUDescriptorHandleForHeapStart(), views.dsvs.GetCPUDescriptorHandleForHeapStart()) }
        })
    }

    /// A host render target view of `resource` in this thread's render
    /// target slot `slot` (below [`TARGET_SLOTS`]), valid until it is
    /// recorded or this thread makes another view at that slot
    /// ([`TargetViews`]).
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(slot < TARGET_SLOTS, "render target slot {slot}");
        // (A list binds no more targets than there are slots.)
        let slot = slot % TARGET_SLOTS;
        // A view of a mip or slice the host texture does not have is a
        // typed null view instead (`descriptor::host::in_texture`: a render
        // target view's description is laid out as an unordered access
        // view's): the host would draw into memory that is not the
        // texture's.
        let resource = match (resource, desc) {
            (Some(texture), Some(d))
                if !crate::descriptor::host::in_texture(
                    texture,
                    &crate::descriptor::host::view_words(d),
                    2,
                    true,
                ) =>
            {
                None
            }
            _ => resource,
        };
        // SAFETY: a slot of this thread's heap and a live resource, or none
        // with a description (a typed null view).
        unsafe {
            let mut handle = self.target_views().0;
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource` in this thread's depth slot, valid
    /// until it is recorded or this thread makes another depth view
    /// ([`TargetViews`]).
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: this thread's depth slot and a live resource.
        unsafe {
            let handle = self.target_views().1;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                crate::hostmem::committed(Pool::Diagnostics, &readback, back.as_ref()?);
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                // The head, and the placements the note ends with (`{mem
                // ...}`, which the sums by placement read): a dispatch's
                // note runs to thousands of characters, and cut at 300
                // those sums saw only the shortest notes.
                let full = &notes[i].0;
                let mut text: String = full.chars().take(300).collect();
                if text.len() < full.len()
                    && let Some(at) = full.rfind(" {mem ")
                {
                    text.push_str(&full[at..]);
                }
                (ticks as f64 * 1e3 / frequency.max(1) as f64, text)
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        self.prepare_close();
        self.close_native();
    }

    /// Finish the title's recording work on its worker.
    /// Closes the native list directly on the worker thread (hot L1/L2 cache,
    /// 8-way parallel) so `ID3D12GraphicsCommandList::Close()` never serializes
    /// on `Host::submit`. Barrier-only title lists (`fold_barriers`) and trailing
    /// preludes/copybacks/compares (`SubmissionTail`) still coalesce cleanly.
    pub(crate) fn close_title(&self) {
        self.prepare_close();
        self.close_native();
    }

    fn prepare_close(&self) {
        crate::query::close(self);
        self.card_budget_out();
        // The fills held for the close (`crate::fillclose`), on the thread
        // that closes the list.
        if self.has_at_close.swap(false, Ordering::Relaxed) {
            self.deferred().at_close.run(true);
        }
        // After everything else the list records.
        self.own_back();
    }

    fn close_native(&self) {
        if self.has_gpu_work() {
            crate::cardzones::close(self);
        } else {
            self.zones.reset();
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        self.closed_side(LEASE_LIST);
    }

    /// Opens the list for recording on one of this thread's allocators,
    /// with nothing of its last recording kept. Only after the list's last
    /// submission finished (a host list is submitted again only after
    /// that), and with the list closed.
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        if !crate::perf_flags::opt_list_reuse() || self.dirty.load(Ordering::Relaxed) {
            self.clear();
        }
        self.open();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// [`HostList::reset`] for a list given back ([`HostList::release`]) or
    /// with nothing recorded since: it is opened, and holds nothing of what
    /// it held before.
    pub(crate) fn open(&self) {
        self.bound_view_heap.store(0, Ordering::Relaxed);
        if let Err(e) = self.open_side(LEASE_LIST, &self.list) {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    /// Once the list's last submission finished, with the list closed: what
    /// it kept for its commands goes, as at [`HostList::reset`], and its
    /// recording, its prelude's and its list behind's give their
    /// allocators back. It stays closed and holds nothing to run
    /// ([`HostList::released`]) until it is opened again.
    pub(crate) fn release(&self) {
        let mut reap = DeferredReap::default();
        self.release_into(&mut reap);
        reap.flush();
    }

    /// As [`HostList::release`], appending release-only objects to `reap` so
    /// callers recycling many lists (`list::recycle`) flush in a single batch.
    pub(crate) fn release_into(&self, reap: &mut DeferredReap) {
        self.clear_into(reap);
        self.list_open.store(false, Ordering::Relaxed);
        let old = std::mem::replace(
            &mut *self.leases.lock().unwrap_or_else(|e| e.into_inner()),
            [None, None, None],
        );
        for lease in old.into_iter().flatten() {
            reap.leases.push(lease);
        }
    }

    /// Lock-free release for a uniquely owned `HostList` (`list::recycle` on
    /// `larp-land`): uses `Mutex::get_mut()` across every field (~1,600 fewer
    /// mutex acquisitions/frame) and batches scratch chunks + allocator leases
    /// into `reap` so they return in one lock per landed flight.
    pub(crate) fn release_owned(&mut self, reap: &mut DeferredReap) {
        self._alive.used();
        *self.id.get_mut() = fresh_id();
        {
            // O(1) generation bump invalidates all 3 `*_lately` caches without
            // zeroing 12 KiB of slots; only zero on u16 wrap (every 65,535 resets).
            let g = self.lately_gen.get_mut();
            *g = g.wrapping_add(1);
            if *g == 0 {
                *g = 1;
                for held in &mut self.held_lately {
                    *held.get_mut() = 0;
                }
                for kept in &mut self.kept_lately {
                    *kept.get_mut() = 0;
                }
                for read in &mut self.uses_read_lately {
                    *read.get_mut() = 0;
                }
            }
            self.deferred.get_mut().clear(reap);
        }
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset_owned(&mut self.queries);
        self.zones.reset_owned();
        if std::mem::replace(self.has_named.get_mut(), false) {
            let named = self.named.get_mut().unwrap_or_else(|e| e.into_inner());
            for (_, entry) in named.drain() {
                if std::sync::Arc::strong_count(&entry._copy) == 1 {
                    reap.push_texture(entry._copy);
                }
            }
            named.reuse();
        }
        if std::mem::replace(self.has_entries.get_mut(), false) {
            for (tex, _, _) in self.entries.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                if std::sync::Arc::strong_count(&tex) == 1 {
                    reap.push_texture(tex);
                }
            }
        }
        if std::mem::replace(self.has_away.get_mut(), false) {
            for (tex, _) in self.away.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                if std::sync::Arc::strong_count(&tex) == 1 {
                    reap.push_texture(tex);
                }
            }
        }
        *self.dirty.get_mut() = false;
        *self.gpu_work.get_mut() = GPU_EMPTY;
        *self.stage_state.get_mut() = crate::barriers::STAGE_ALL;
        *self.last_global_valid.get_mut() = false;
        *self.indirect_epoch.get_mut() = 0;
        if std::mem::replace(self.has_synced_twin.get_mut(), false) {
            *self.synced_twin.get_mut().unwrap_or_else(|e| e.into_inner()) = None;
        }
        if std::mem::replace(self.has_barriers.get_mut(), false) {
            self.barrier_batches.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if std::mem::replace(self.has_twins.get_mut(), false) {
            self.twins.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        *self.pass_state.get_mut() = PASS_STATE_NONE;
        *self.bound_view_heap.get_mut() = 0;
        if std::mem::replace(self.has_plane_slots.get_mut(), false) {
            self.plane_slots.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        *self.pipe_count.get_mut() = 0;
        *self.last_pipe.get_mut() = 0;
        if std::mem::replace(self.has_card_reads.get_mut(), false) {
            self.card_reads.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        *self.rt_read.get_mut() = false;
        *self.rt_write.get_mut() = false;
        *self.repeat.get_mut() = 0;
        *self.hudless.get_mut() = 0;
        *self.has_rt_wait.get_mut() = false;
        if std::mem::replace(self.has_rt_boundary.get_mut(), false) {
            self.rt_boundary.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if std::mem::replace(self.has_card_constants.get_mut(), false)
            && let Some(c) = self.card_constants.get_mut().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            (c.1, c.2) = (0, false);
        }
        if std::mem::replace(self.has_notes.get_mut(), false) {
            self.notes.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if std::mem::replace(self.has_card_declared.get_mut(), false) {
            for (shadow, _, _) in self.card_declared.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                if std::sync::Arc::strong_count(&shadow) == 1 {
                    reap.push_shadow(shadow);
                }
            }
        }
        if std::mem::replace(self.has_card_closed.get_mut(), false) {
            for (s0, _, _, s1) in self.card_closed.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                if std::sync::Arc::strong_count(&s0) == 1 {
                    reap.push_shadow(s0);
                }
                if std::sync::Arc::strong_count(&s1) == 1 {
                    reap.push_shadow(s1);
                }
            }
        }
        if std::mem::replace(self.has_card_fills.get_mut(), false) {
            for (res, _, shadow, _, _) in self.card_fills.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
                reap.push_resource(res);
                if std::sync::Arc::strong_count(&shadow) == 1 {
                    reap.push_shadow(shadow);
                }
            }
        }
        *self.has_open_uses.get_mut() = false;
        *self.has_writes.get_mut() = false;
        *self.has_backs.get_mut() = false;
        *self.list_open.get_mut() = false;
        *self.ends_at_write.get_mut() = false;
        *self.has_budget.get_mut() = false;
        *self.has_at_close.get_mut() = false;
        *self.has_gpu_write.get_mut() = false;
        *self.has_staged_dirs.get_mut() = false;
        *self.has_copies.get_mut() = false;
        *self.has_watched_refreshes.get_mut() = false;
        *self.has_copies_held.get_mut() = false;
        *self.has_direct_held.get_mut() = false;
        *self.has_held_spans.get_mut() = false;
        *self.heap_pass_stamp.get_mut() = 0;
        if std::mem::replace(self.has_scratch.get_mut(), false) {
            let scratch = self.scratch.get_mut().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            reap.chunks.extend(scratch.chunks.drain(..));
        }
        let leases = self.leases.get_mut().unwrap_or_else(|e| e.into_inner());
        for slot in leases.iter_mut() {
            if let Some(lease) = slot.take() {
                reap.leases.push(lease);
            }
        }
    }

    /// Whether the list was given back ([`HostList::release`]) and not
    /// opened since: it holds nothing, and its allocator may have been
    /// reset, so it is not to be run.
    pub(crate) fn released(&self) -> bool {
        !self.list_open.load(Ordering::Relaxed)
    }

    /// Allocator/list kind (`crate::allocators::{DIRECT, COMPUTE}`).
    pub(crate) fn alloc_kind(&self) -> usize {
        self.alloc_kind
    }

    pub(crate) fn rt_last_launch(&self) -> Option<std::sync::Arc<crate::rt::buildq::Pending>> {
        if !self.has_rt_boundary.load(Ordering::Relaxed) {
            return None;
        }
        self.rt_boundary.lock().unwrap_or_else(|e| e.into_inner()).launches.last().cloned()
    }

    pub(crate) fn rt_launch_before(&self, p: std::sync::Arc<crate::rt::buildq::Pending>) {
        self.rt_boundary.lock().unwrap_or_else(|e| e.into_inner()).launches.push(p);
        self.has_rt_boundary.store(true, Ordering::Release);
    }

    pub(crate) fn rt_launches(&self) -> Vec<std::sync::Arc<crate::rt::buildq::Pending>> {
        if !self.has_rt_boundary.load(Ordering::Relaxed) {
            return Vec::new();
        }
        self.rt_boundary.lock().unwrap_or_else(|e| e.into_inner()).launches.clone()
    }

    #[inline(always)]
    pub(crate) fn rt_waits_before(&self) -> bool {
        self.has_rt_wait.load(Ordering::Relaxed)
    }

    pub(crate) fn rt_wait_before(&self, own: Vec<std::sync::Arc<crate::rt::buildq::Pending>>) {
        let mut b = self.rt_boundary.lock().unwrap_or_else(|e| e.into_inner());
        b.wait = true;
        b.own = own;
        self.has_rt_wait.store(true, Ordering::Relaxed);
        self.has_rt_boundary.store(true, Ordering::Release);
    }

    fn rt_boundary_now(&self) -> Option<crate::rt::buildq::Boundary> {
        if crate::rt::buildq::mode() == crate::rt::buildq::OFF
            || !self.has_rt_boundary.load(Ordering::Acquire)
        {
            return None;
        }
        let b = self.rt_boundary.lock().unwrap_or_else(|e| e.into_inner());
        (!b.is_empty()).then(|| b.clone())
    }

    /// Opens `list` (this list, its prelude or its list behind: `side`, a
    /// place in [`HostList::leases`]) on one of this thread's allocators;
    /// the side's last recording gives its allocator back first. Only once
    /// the side's last submission has finished.
    fn open_side(&self, side: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
        let mut leases = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        leases[side] = None;
        if side == LEASE_LIST {
            self.list_open.store(false, Ordering::Relaxed);
        }
        let kind = if side == LEASE_BEHIND { crate::allocators::DIRECT } else { self.alloc_kind };
        let lease = crate::submitzones::host(|| crate::allocators::open(kind, list))?;
        leases[side] = Some(lease);
        if side == LEASE_LIST {
            self.list_open.store(true, Ordering::Relaxed);
            self.dirty.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The side `side` was closed ([`HostList::open_side`]).
    fn closed_side(&self, side: usize) {
        if let Some(lease) = &self.leases.lock().unwrap_or_else(|e| e.into_inner())[side] {
            lease.closed();
        }
    }

    /// What the list kept for its last recording goes. Only after the
    /// list's last submission finished.
    fn clear(&self) {
        let mut reap = DeferredReap::default();
        self.clear_into(&mut reap);
        reap.flush();
    }

    fn clear_into(&self, reap: &mut DeferredReap) {
        self._alive.used();
        self.id.store(fresh_id(), Ordering::Relaxed);
        {
            let mut deferred = self.deferred();
            deferred.clear(reap);
            let next_g = self.lately_gen.load(Ordering::Relaxed).wrapping_add(1);
            if next_g == 0 {
                for held in &self.held_lately {
                    held.store(0, Ordering::Relaxed);
                }
                for kept in &self.kept_lately {
                    kept.store(0, Ordering::Relaxed);
                }
                for read in &self.uses_read_lately {
                    read.store(0, Ordering::Relaxed);
                }
                self.lately_gen.store(1, Ordering::Relaxed);
            } else {
                self.lately_gen.store(next_g, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset(self);
        self.zones.reset();
        if self.has_named.swap(false, Ordering::Relaxed) {
            self.named.lock().unwrap_or_else(|e| e.into_inner()).reuse();
        }
        if self.has_entries.swap(false, Ordering::Relaxed) {
            self.entries.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_away.swap(false, Ordering::Relaxed) {
            self.away.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.dirty.store(false, Ordering::Relaxed);
        self.gpu_work.store(GPU_EMPTY, Ordering::Relaxed);
        self.stage_state.store(crate::barriers::STAGE_ALL, Ordering::Relaxed);
        self.last_global_valid.store(false, Ordering::Relaxed);
        self.indirect_epoch.store(0, Ordering::Relaxed);
        if self.has_synced_twin.swap(false, Ordering::Relaxed) {
            *self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        if self.has_barriers.swap(false, Ordering::Relaxed) {
            self.barrier_batches.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_twins.swap(false, Ordering::Relaxed) {
            self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.pass_state.store(PASS_STATE_NONE, Ordering::Relaxed);
        self.bound_view_heap.store(0, Ordering::Relaxed);
        if self.has_plane_slots.swap(false, Ordering::Relaxed) {
            self.plane_slots.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.pipe_count.store(0, Ordering::Relaxed);
        self.last_pipe.store(0, Ordering::Relaxed);
        if self.has_card_reads.swap(false, Ordering::Relaxed) {
            self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.rt_read.store(false, Ordering::Relaxed);
        self.rt_write.store(false, Ordering::Relaxed);
        self.repeat.store(0, Ordering::Relaxed);
        self.hudless.store(0, Ordering::Relaxed);
        self.has_rt_wait.store(false, Ordering::Relaxed);
        if self.has_rt_boundary.swap(false, Ordering::Relaxed) {
            self.rt_boundary.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_card_constants.swap(false, Ordering::Relaxed)
            && let Some(c) = self.card_constants.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        {
            // Every submission of the list has run: the buffer is free, and
            // in the common state again.
            (c.1, c.2) = (0, false);
        }
        if self.has_notes.swap(false, Ordering::Relaxed) {
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_card_declared.swap(false, Ordering::Relaxed) {
            self.card_declared.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_card_closed.swap(false, Ordering::Relaxed) {
            self.card_closed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_card_fills.swap(false, Ordering::Relaxed) {
            self.card_fills.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.has_open_uses.store(false, Ordering::Relaxed);
        self.has_writes.store(false, Ordering::Relaxed);
        self.has_backs.store(false, Ordering::Relaxed);
        self.ends_at_write.store(false, Ordering::Relaxed);
        self.has_budget.store(false, Ordering::Relaxed);
        self.has_at_close.store(false, Ordering::Relaxed);
        self.has_gpu_write.store(false, Ordering::Relaxed);
        self.has_staged_dirs.store(false, Ordering::Relaxed);
        self.has_copies.store(false, Ordering::Relaxed);
        self.has_watched_refreshes.store(false, Ordering::Relaxed);
        self.has_copies_held.store(false, Ordering::Relaxed);
        self.has_direct_held.store(false, Ordering::Relaxed);
        self.has_held_spans.store(false, Ordering::Relaxed);
        self.heap_pass_stamp.store(0, Ordering::Relaxed);
        if self.has_scratch.swap(false, Ordering::Relaxed) {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            give_chunks(std::mem::take(&mut scratch.chunks));
        }
    }

    /// Notes that this list recorded a ray-tracing traversal read so cross-queue
    /// submissions carrying RT structure/positions writes are ordered against it.
    pub(crate) fn note_rt_read(&self) {
        self.rt_read.store(true, Ordering::Relaxed);
        self.dirty.store(true, Ordering::Relaxed);
    }

    /// Notes that this list recorded a ray-tracing structure/positions write so
    /// cross-queue submissions carrying RT reads or writes are ordered against it.
    pub(crate) fn note_rt_write(&self) {
        self.rt_write.store(true, Ordering::Relaxed);
        self.dirty.store(true, Ordering::Relaxed);
        self.note_all_stages();
    }

    /// A command of the title's about to be recorded uses title texture
    /// `resource`, host copy `copy`, in a way that needs legacy state
    /// `wanted` (a target, a depth target read or written, a shader's read
    /// or unordered access, a copy's or resolve's side). The list records
    /// no layout change for it: the title's barriers have the texture in a
    /// layout that holds the use (`crate::barriers`; diagnostics count a
    /// use they do not, `crate::barriers::used`). Noted: that the list
    /// names the texture and whether it writes it ([`Touch`]), and a write
    /// for the copy back (`crate::copyback`). A texture of the layer's own
    /// (an object at a loaded handle) is moved for the use
    /// ([`HostList::own_use`]).
    ///
    /// Whether the use is another than the list's last of the texture: a
    /// write after a read or another write, a read after a write, or the
    /// first ([`Named::last`]).
    #[inline]
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uses(&self, resource: crate::object::This, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> bool {
        #[cfg(not(feature = "diagnostics"))]
        const UNORDERED_ACCESS: u32 = 0x8;
        let write = wanted & WRITE_STATES != 0;
        self.note_gpu_commands(|| !write);
        let key = std::sync::Arc::as_ptr(copy) as usize;
        let slot = lately_slot_for::<USES_LATELY>(key);
        let no_rest = copy.rest().is_none();
        // `legal_for` only clears state bits, so `!write` implies `!copyback::writes(legal)`.
        #[cfg(not(feature = "diagnostics"))]
        if no_rest {
            if let Some(tagged) = lately_tag(key, self.lately_gen.load(Ordering::Relaxed)) {
                if !write && lately_has(&self.uses_read_lately, slot, tagged) {
                    return false;
                }
                if wanted == UNORDERED_ACCESS
                    && uav_uses_fast()
                    && !copy.copyback_tracked()
                    && lately_has(&self.uses_read_lately, slot, tagged | 1)
                {
                    return false;
                }
            }
        }
        self.uses_slow(resource, copy, wanted, write, key, slot, no_rest)
    }

    #[cfg_attr(feature = "diagnostics", track_caller)]
    fn uses_slow(
        &self,
        resource: crate::object::This,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
        write: bool,
        key: usize,
        slot: usize,
        no_rest: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        #[cfg(not(feature = "diagnostics"))]
        if !write && no_rest {
            // `!write` implies `!copyback::writes(legal_for(flags, wanted))` and `use_class(wanted) == TEXTURE_READ`.
            let before = {
                let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
                match named.entry(key) {
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        std::mem::replace(&mut o.get_mut().last, TEXTURE_READ)
                    }
                    std::collections::hash_map::Entry::Vacant(v) => {
                        v.insert(Named { _copy: copy.clone(), last: TEXTURE_READ, seen: 0, write: false });
                        self.has_named.store(true, Ordering::Relaxed);
                        0
                    }
                }
            };
            if let Some(tagged) = lately_tag(key, self.lately_gen.load(Ordering::Relaxed)) {
                lately_evict(&self.uses_read_lately, slot, tagged | 1);
                lately_put(&self.uses_read_lately, slot, tagged);
            }
            if before == TEXTURE_READ {
                return false;
            }
            self.uses_changed.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let legal = legal_for(copy.flags(), wanted);
        let read_only = no_rest && !write && !crate::copyback::writes(legal);
        let uav_fast = uav_uses_fast();
        if !no_rest {
            self.own_use(copy, wanted);
        }
        if crate::copyback::writes(legal) {
            if !uav_fast || copy.copyback_tracked() {
                self.deferred().wrote.entry(resource as usize).or_insert_with(|| copy.clone());
            }
            // Diagnostics: a GPU writer of a texture whose lock writes go
            // into its host copy (`crate::texevents` `lock_written`).
            #[cfg(feature = "diagnostics")]
            copy.note_list_write();
        }
        // (By what the title asks: unordered access to a depth texture,
        // which its host copy's flags do not allow, writes its twin.)
        let class = use_class(wanted);
        let (before, _new) = {
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            let n = named.entry(key).or_insert_with(|| Named::of(copy));
            let before = std::mem::replace(&mut n.last, class);
            if before != class {
                n.seen = 0;
            }
            let new = n.seen & wanted != wanted || wanted == 0 && before != class;
            n.seen |= wanted;
            n.write |= write;
            (before, new)
        };
        self.has_named.store(true, Ordering::Relaxed);
        if let Some(tagged) = lately_tag(key, self.lately_gen.load(Ordering::Relaxed)) {
            if read_only {
                lately_evict(&self.uses_read_lately, slot, tagged | 1);
                lately_put(&self.uses_read_lately, slot, tagged);
            } else if wanted == UNORDERED_ACCESS && no_rest && uav_fast && !copy.copyback_tracked() {
                lately_evict(&self.uses_read_lately, slot, tagged);
                lately_put(&self.uses_read_lately, slot, tagged | 1);
            } else {
                lately_evict_both(&self.uses_read_lately, slot, tagged);
            }
        }
        // Diagnostics: what the title's barriers say of the texture where
        // the use stands. (Unordered access asked of a depth texture is
        // its twin's: the title has the texture in that layout all the
        // same.)
        #[cfg(feature = "diagnostics")]
        if _new && copy.rest().is_none() {
            const UNORDERED_ACCESS: u32 = 0x8;
            let needed = if wanted == UNORDERED_ACCESS { wanted } else { legal };
            crate::barriers::used(self, resource as usize, needed, std::panic::Location::caller());
        }
        if before == class {
            return false;
        }
        self.uses_changed.fetch_add(1, Ordering::Relaxed);
        // (A texture the list names first has no draw of the list that
        // made it readable.)
        if write && before != 0 {
            self.texture_writes.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// How often a texture the list names went from another use to one
    /// that writes it (a target, unordered access, a copy or resolve
    /// destination, a clear): while it and [`HostList::id`] stand, what a
    /// draw did to make a texture readable for its shaders still holds
    /// (`crate::draw`'s `Seen`).
    #[inline(always)]
    pub(crate) fn texture_writes(&self) -> u64 {
        self.texture_writes.load(Ordering::Relaxed)
    }

    /// The list's last use of `copy` ([`HostList::uses`]), if it has one:
    /// for the diagnostics that read a texture inside the list.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn last_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        let named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        named.get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|n| n.last).filter(|&last| last != 0)
    }

    /// The list's number and how often the last use of a texture it names
    /// changed since: while the key is the same, the last use noted of
    /// every texture is the one noted when the key was read.
    #[inline(always)]
    pub(crate) fn uses_key(&self) -> (u64, u64) {
        (self.id(), self.uses_changed.load(Ordering::Relaxed))
    }

    /// Batched recording of all texture barriers from one `Barrier()` call
    /// (`crate::barriers::title_groups`): single pass over `says`, lazily
    /// taking `self.named` at most once (skipped completely when every entry is
    /// read-only and already in `uses_read_lately`) and `self.entries` once.
    pub(crate) fn stated_batch(
        &self,
        copies: &[std::sync::Arc<crate::resource::HostTexture>],
        textures: &[crate::barriers::Texture],
        says: &[(usize, bool)],
    ) {
        if textures.is_empty() {
            return;
        }
        let mut named_guard = None;
        let epoch = self.lately_gen.load(Ordering::Relaxed);
        for &(at, written) in says {
            let copy = &copies[at];
            let key = std::sync::Arc::as_ptr(copy) as usize;
            let slot = lately_slot_for::<USES_LATELY>(key);
            if let Some(tagged) = lately_tag(key, epoch)
                && ((!written && lately_has(&self.uses_read_lately, slot, tagged))
                    || (written && lately_has(&self.uses_read_lately, slot, tagged | 1)))
            {
                continue;
            }
            let named = named_guard.get_or_insert_with(|| self.named.lock().unwrap_or_else(|e| e.into_inner()));
            named.entry(key).or_insert_with(|| Named::of(copy)).write |= written;
        }
        if named_guard.is_some() {
            drop(named_guard);
            self.has_named.store(true, Ordering::Relaxed);
        }
        {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.reserve(textures.len());
            for (texture, &(at, _)) in textures.iter().zip(says) {
                entries.push((copies[at].clone(), texture.sub, texture.layout[1]));
            }
        }
        self.has_entries.store(true, Ordering::Relaxed);
    }

    /// Move-only fast path of [`HostList::stated_batch`] when each texture in
    /// the barrier call is distinct (`copies.len() == textures.len()`) and the
    /// caller no longer needs `copies` afterwards: moves each `Arc<HostTexture>`
    /// directly into `self.entries` with zero extra atomic refcount bump/drop.
    pub(crate) fn stated_batch_owned(
        &self,
        copies: &mut Vec<std::sync::Arc<crate::resource::HostTexture>>,
        textures: &[crate::barriers::Texture],
        says: &[(usize, bool)],
    ) {
        if textures.is_empty() {
            return;
        }
        let mut named_guard = None;
        let epoch = self.lately_gen.load(Ordering::Relaxed);
        for &(at, written) in says {
            let copy = &copies[at];
            let key = std::sync::Arc::as_ptr(copy) as usize;
            let slot = lately_slot_for::<USES_LATELY>(key);
            if let Some(tagged) = lately_tag(key, epoch)
                && ((!written && lately_has(&self.uses_read_lately, slot, tagged))
                    || (written && lately_has(&self.uses_read_lately, slot, tagged | 1)))
            {
                continue;
            }
            let named = named_guard.get_or_insert_with(|| self.named.lock().unwrap_or_else(|e| e.into_inner()));
            named.entry(key).or_insert_with(|| Named::of(copy)).write |= written;
        }
        if named_guard.is_some() {
            drop(named_guard);
            self.has_named.store(true, Ordering::Relaxed);
        }
        {
            let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            entries.reserve(textures.len());
            for (copy, texture) in copies.drain(..).zip(textures.iter()) {
                entries.push((copy, texture.sub, texture.layout[1]));
            }
        }
        self.has_entries.store(true, Ordering::Relaxed);
    }

    /// The list is submitted, in the title's order: its textures are in
    /// the layouts its barriers leave them in
    /// (`crate::resource::HostTexture::stated`).
    fn layouts_submitted(&self) {
        if !self.has_entries.load(Ordering::Relaxed) {
            return;
        }
        for (copy, sub, layout) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            copy.stated(*sub, *layout);
        }
    }

    /// The host layout `copy` is in at this point of the list's recording:
    /// the layouts the lists submitted so far left it in
    /// ([`crate::resource::HostTexture::layouts`]) with this list's own
    /// barrier entries of it applied in order. Only a texture of one
    /// subresource (a presented frame's): `None` for any other.
    pub(crate) fn layout_now(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        if copy.shape() != [1, 1, 1] {
            return None;
        }
        let mut layout = copy.layouts().first()?.1;
        if !self.has_entries.load(Ordering::Relaxed) {
            return Some(layout);
        }
        for (held, _sub, stated) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            if std::sync::Arc::ptr_eq(held, copy) {
                layout = *stated;
            }
        }
        Some(layout)
    }

    /// The layout of subresource `subresource` of host texture `copy` at this
    /// point in the list, starting from its submitted layout and applying this
    /// list's own barrier entries for `copy` in order.
    pub(crate) fn layout_of_now(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        subresource: u32,
    ) -> Option<u32> {
        let initial = copy.layout_of(subresource)?;
        if !self.has_entries.load(Ordering::Relaxed) {
            return Some(initial);
        }
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        crate::barriers::resolve_subresource_layout(
            copy.shape(),
            initial,
            entries
                .iter()
                .filter(|(held, _, _)| std::sync::Arc::ptr_eq(held, copy))
                .map(|(_, sub, stated)| (*sub, *stated)),
            subresource,
        )
    }

    /// A texture of the layer's own (`crate::resource::HostTexture::rest`)
    /// is about to be used in this list in a way that needs legacy state
    /// `wanted`: moved there from the state the list has it in, its resting
    /// state where that holds the use. [`HostList::own_back`] brings it
    /// back before the list closes, so every list finds it resting.
    /// Legacy resource state bits legal on a D3D12 COMPUTE command list.
    const COMPUTE_STATES: u32 = (D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
        | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
        | D3D12_RESOURCE_STATE_COPY_DEST.0
        | D3D12_RESOURCE_STATE_COPY_SOURCE.0
        | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0) as u32;

    fn own_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let Some(rest) = copy.rest() else { return };
        let wanted = legal_for(copy.flags(), wanted);
        let to = if wanted & !rest == 0 { rest } else { wanted };
        let from = {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            let at = away.iter().position(|(c, _)| std::sync::Arc::ptr_eq(c, copy));
            let from = at.map_or(rest, |at| away[at].1);
            match at {
                _ if from == to => return,
                Some(at) if to == rest => drop(away.swap_remove(at)),
                Some(at) => away[at].1 = to,
                None => {
                    away.push((copy.clone(), to));
                    self.has_away.store(true, Ordering::Relaxed);
                }
            }
            from
        };
        let (from, to) = if self.alloc_kind == crate::allocators::COMPUTE {
            (from & Self::COMPUTE_STATES, to & Self::COMPUTE_STATES)
        } else {
            (from, to)
        };
        if from == to {
            return;
        }
        let barrier = transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32));
        self.mark_gpu_barrier_work();
        // SAFETY: an open list and a live texture.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// Before the close: every texture of the layer's own the list has out
    /// of its resting state goes back to it ([`HostList::own_use`]).
    fn own_back(&self) {
        if crate::perf_flags::opt_list_reuse() && !self.has_away.swap(false, Ordering::Relaxed) {
            return;
        }
        let away = std::mem::take(&mut *self.away.lock().unwrap_or_else(|e| e.into_inner()));
        let compute = self.alloc_kind == crate::allocators::COMPUTE;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = away
            .iter()
            .filter_map(|(copy, state)| {
                let rest = copy.rest()?;
                let (from, to) = if compute {
                    (*state & Self::COMPUTE_STATES, rest & Self::COMPUTE_STATES)
                } else {
                    (*state, rest)
                };
                (from != to).then(|| {
                    transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32))
                })
            })
            .collect();
        if !barriers.is_empty() {
            self.mark_gpu_work();
            // SAFETY: an open list and live textures (`away`).
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// The list's commands name the twin of a depth texture (a view of it,
    /// a copy): held until the list is reset, whatever the title releases.
    pub(crate) fn holds_twin(&self, twin: &std::sync::Arc<crate::resource::Twin>) {
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).entry(std::sync::Arc::as_ptr(twin) as usize).or_insert_with(|| twin.clone());
        self.has_twins.store(true, Ordering::Relaxed);
    }

    /// Records the copy of the subresources `sub` of depth texture `depth`
    /// into its colour twin (`colour`) or of the twin's into the depth
    /// texture, the depth texture in the common layout
    /// (`crate::barriers`); the twin from its resting state and back.
    /// False, counted and said once, for a range of a depth texture with a
    /// stencil plane: its planes' twins are copied whole.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if twin.through.is_some() && sub != crate::barriers::WHOLE {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_NOT, 1);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    ?sub,
                    "title barriers: one takes a range of a depth texture with a stencil plane into or out of \
                     unordered access; the planes' twins are copied whole, and this one is not (said once; counted)"
                );
            });
            return false;
        }
        let sync = TwinSync::for_copy(
            depth.texture.as_raw() as usize,
            twin.colour.texture.as_raw() as usize,
            sub,
            depth.shape(),
            twin.plane.is_some(),
        );
        if let Some(sync) = sync
            && self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED
            && self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|old| old.covers(sync))
        {
            return false;
        }
        self.holds_twin(twin);
        if !colour {
            let key = std::sync::Arc::as_ptr(depth) as usize;
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            named.entry(key).or_insert_with(|| Named::of(depth)).write = true;
            self.has_named.store(true, Ordering::Relaxed);
            if let Some(tagged) = lately_tag(key, self.lately_gen.load(Ordering::Relaxed)) {
                lately_evict_both(&self.uses_read_lately, lately_slot_for::<USES_LATELY>(key), tagged);
            }
        }
        crate::cardzones::own(self, "layer: depth textures and their twins");
        self.mark_gpu_work();
        self.own_use(&twin.colour, if colour { COPY_DEST } else { COPY_SOURCE });
        let sub = if sync.is_some_and(|range| range.is_whole(depth.shape())) {
            crate::barriers::WHOLE
        } else {
            sub
        };
        let copied = record_twin_copy(&self.list, depth, twin, sub, colour);
        self.own_use(&twin.colour, UNORDERED_ACCESS);
        if copied && sync.is_some() {
            *self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()) = sync;
            self.has_synced_twin.store(true, Ordering::Relaxed);
            self.gpu_work.store(GPU_TWIN_SYNCED, Ordering::Relaxed);
        }
        true
    }

    /// Emits a batched `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` for aliased depth
    /// twins entering `UNORDERED_ACCESS` (`crate::barriers`), so cache/metadata
    /// from any aliased sibling in `crate::poolheap`'s twin heap is flushed
    /// before `twin_in` or subsequent compute shaders touch the twin.
    pub(crate) fn twin_aliases(&self, twins: &[std::sync::Arc<crate::resource::Twin>]) {
        if twins.is_empty() {
            return;
        }
        let mut barriers = Vec::with_capacity(twins.len());
        for twin in twins {
            self.holds_twin(twin);
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                        // SAFETY: a borrowed pointer; `self.holds_twin` keeps it live until list reset.
                        pResourceAfter: unsafe { std::mem::transmute_copy(&twin.colour.texture) },
                    }),
                },
            });
        }
        self.mark_gpu_work();
        // SAFETY: open command list and live placed resources held by `self.twins`.
        unsafe { self.list.ResourceBarrier(&barriers) };
    }

    /// V2 Loop 2A (`LARP_SCOPED_TWIN_BARRIER`): emits resource-scoped legacy
    /// `D3D12_RESOURCE_BARRIER_TYPE_UAV` barriers on depth twins' `colour` (and
    /// optional `plane`) textures instead of a global `ANY_ACCESS` barrier.
    /// Both `twin.colour` and `twin.plane` rest in `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
    pub(crate) fn twin_uavs(&self, twins: &[std::sync::Arc<crate::resource::Twin>]) {
        if twins.is_empty() {
            return;
        }
        let mut barriers = Vec::with_capacity(twins.len() * 2);
        for twin in twins {
            self.holds_twin(twin);
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        // SAFETY: borrowed pointer; `self.holds_twin` keeps it live until list reset.
                        pResource: unsafe { std::mem::transmute_copy(&twin.colour.texture) },
                    }),
                },
            });
            if let Some(plane) = &twin.plane {
                barriers.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            // SAFETY: borrowed pointer; `self.holds_twin` keeps `plane` live until list reset.
                            pResource: unsafe { std::mem::transmute_copy(&plane.texture) },
                        }),
                    },
                });
            }
        }
        self.mark_gpu_barrier_work();
        // SAFETY: open command list and live resources in `UNORDERED_ACCESS` held by `self.twins`.
        unsafe { self.list.ResourceBarrier(&barriers) };
    }

    /// Behind a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` into UNORDERED_ACCESS: its twin, which the
    /// shaders write and read from here, is given what the texture holds.
    pub(crate) fn twin_in(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        // When a depth+stencil texture only ever had a depth-plane UAV created
        // (never a stencil UAV), skip the expensive stencil `through`-buffer copy.
        let (asked_colour, _) = twin.uav_asked();
        if crate::perf_flags::opt_twin_elide() && !asked_colour && twin.plane.is_some() {
            return;
        }
        if self.twin_copy(depth, twin, sub, true) {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
    }

    /// Ahead of a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` out of UNORDERED_ACCESS: the texture is
    /// given what the shaders wrote to its twin. A depth plane's twin is
    /// drawn into the plane by a pass ([`record_plane_pass`]), outside the
    /// title's occlusion queries, the whole texture taken to
    /// DEPTH_STENCIL_WRITE for it and back; the pass leaves the list with
    /// its own state, which the next draw or dispatch replaces with the
    /// title's before it sets anything ([`HostList::pass_state_left`]).
    pub(crate) fn twin_out(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let elide = crate::perf_flags::opt_twin_elide();
        let (asked_colour, asked_plane) = twin.uav_asked();
        let need_colour = !elide || asked_colour || twin.plane.is_none();
        if need_colour {
            if !self.twin_copy(depth, twin, sub, false) {
                return;
            }
            self.clear_last_global_barrier();
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
        }
        let Some(plane) = &twin.plane else { return };
        if elide && !asked_plane {
            return;
        }
        self.holds_twin(twin);
        self.mark_gpu_work();
        let mut recorded_pass: Option<bool> = None;
        crate::query::outside(self, || {
            let [write, back] = crate::barriers::depth_written(depth);
            crate::barriers::record_textures(&self.list, &[write]);
            self.own_use(plane, PIXEL_SHADER_RESOURCE);
            recorded_pass = record_plane_pass(self, &depth.texture, &plane.texture, sub);
            self.own_use(plane, UNORDERED_ACCESS);
            crate::barriers::record_textures(&self.list, &[back]);
        });
        if let Some(kept_heaps) = recorded_pass {
            // Plane pass is a pure pixel-shader + DSV write (zero UAV writes,
            // zero compute); keep `narrow_barriers` stage tracking accurate!
            self.note_gfx_stage(false);
            let next_state = if kept_heaps { PASS_STATE_KEEP_HEAPS } else { PASS_STATE_FULL };
            // Never downgrade a pending `PASS_STATE_FULL` to `PASS_STATE_KEEP_HEAPS`.
            if next_state == PASS_STATE_FULL {
                self.pass_state.store(PASS_STATE_FULL, Ordering::Relaxed);
            } else {
                let _ = self.pass_state.compare_exchange(
                    PASS_STATE_NONE,
                    PASS_STATE_KEEP_HEAPS,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
        }
    }

    /// Notes the title CBV/SRV/UAV view heap currently bound on this host list
    /// via `SetDescriptorHeaps` so `record_plane_pass` can reuse it directly.
    #[inline]
    pub(crate) fn set_bound_view_heap(&self, heap: usize) {
        self.bound_view_heap.store(heap, Ordering::Relaxed);
    }

    /// Peeks the pending plane-pass state on this list without clearing it.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn peek_pass_state(&self) -> u8 {
        self.pass_state.load(Ordering::Relaxed)
    }

    /// Before a draw or dispatch sets anything on the list: returns what state
    /// a plane pass (`HostList::twin_out`) left on the list (`PASS_STATE_NONE`,
    /// `PASS_STATE_FULL`, or `PASS_STATE_KEEP_HEAPS`) and clears the flag.
    #[inline]
    pub(crate) fn take_pass_state(&self) -> u8 {
        let cur = self.pass_state.load(Ordering::Relaxed);
        if cur == PASS_STATE_NONE {
            PASS_STATE_NONE
        } else {
            self.pass_state.swap(PASS_STATE_NONE, Ordering::Relaxed)
        }
    }

    /// At submission, take this list's card fills and note what they read.
    fn prelude_fills(&self, noted: &mut PreludeNotes) -> Vec<CardFill> {
        if !self.has_card_fills.swap(false, Ordering::Relaxed) {
            return Vec::new();
        }
        let fills = std::mem::take(&mut *self.card_fills.lock().unwrap_or_else(|e| e.into_inner()));
        noted.read.extend(fills.iter().map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize));
        if !fills.is_empty() {
            FILL_LATE[5].fetch_add(1, Ordering::Relaxed);
        }
        fills
    }

    /// At submission: the list that runs just before this one with the
    /// fills done on the card ([`fill_late`]), if it has any (compute queue path).
    fn prelude(&self, noted: &mut PreludeNotes) -> Option<ID3D12CommandList> {
        if !self.has_card_fills.swap(false, Ordering::Relaxed) {
            return None;
        }
        let _zone = larp_tracy::zone!("list prelude");
        let fills = std::mem::take(&mut *self.card_fills.lock().unwrap_or_else(|e| e.into_inner()));
        noted.read.extend(fills.iter().map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize));
        if fills.is_empty() {
            return None;
        }
        let Some(list) = self.prelude.get_or_init(|| host().and_then(|h| h.prelude_list_of(self.alloc_kind))).as_ref()
        else {
            fail(format_args!("no host list for a prelude"));
        };
        // SAFETY: the prelude's last submission has finished (the list's
        // has: a host list is submitted again only after that); the
        // buffers are live.
        let recorded = unsafe {
            self.open_side(LEASE_PRELUDE, list).and_then(|()| {
                crate::cardzones::layer(list, false, "layer: preludes");
                // Behind what the flights' shaders wrote to the copies,
                // into the scratch (a GPU upload heap's buffer, in the
                // common state, taken to the copy state by the copy),
                // which the list's draws then read.
                FILL_LATE[5].fetch_add(1, Ordering::Relaxed);
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
                let mut chunks: Vec<&ID3D12Resource> = Vec::new();
                for (chunk, at, shadow, from, len) in &fills {
                    list.CopyBufferRegion(chunk, *at, &shadow.buffer, *from, *len);
                    if !chunks.iter().any(|c| c.as_raw() == chunk.as_raw()) {
                        chunks.push(chunk);
                    }
                }
                let read_state = if self.alloc_kind == crate::allocators::COMPUTE {
                    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                        | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
                        | D3D12_RESOURCE_STATE_COPY_SOURCE
                } else {
                    D3D12_RESOURCE_STATE_GENERIC_READ
                };
                let read: Vec<D3D12_RESOURCE_BARRIER> = chunks
                    .iter()
                    .map(|c| transition(c, D3D12_RESOURCE_STATE_COPY_DEST, read_state))
                    .collect();
                list.ResourceBarrier(&read);
                crate::cardzones::layer_close(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host prelude did not record ({e})"));
        }
        self.closed_side(LEASE_PRELUDE);
        // The copies are held by the list's steps until it is reset.
        drop(fills);
        Some(list.clone().into())
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            self.marker(what, range);
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// In a build without diagnostics, with device-removed data on: notes
    /// the program the title's draw or dispatch about to be recorded runs
    /// (`what`: its kind and the pipeline's name), as [`HostList::note_op`]
    /// notes the whole command in a diagnostics build. Called where that
    /// is, so the report reads the two alike; with nothing else noted, a
    /// command of the layer's own has no marker before it.
    #[cfg(not(feature = "diagnostics"))]
    #[inline(always)]
    pub(crate) fn note_program(&self, what: impl FnOnce() -> String) {
        if dred_on() {
            self.marker(what(), None);
        }
    }

    /// A marker command with `what` as its text, and the text kept in the
    /// order recorded: the runtime's history of a list has the marker
    /// commands and not their texts, so the k-th marker is the k-th note.
    fn marker(&self, what: String, range: Option<(u64, u64)>) {
        let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
        const UNICODE: u32 = 0;
        // SAFETY: an open list; the marker is copied when recorded.
        unsafe {
            self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
        };
        self.notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((what, range));
        self.has_notes.store(true, Ordering::Relaxed);
    }

    /// A submission takes this host list for a title list holding `repeat`.
    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = u8::from(repeat.syncs) | (u8::from(repeat.again) << 1) | (u8::from(repeat.worked) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    /// What [`HostList::mark`] was told.
    fn repeat(&self) -> Repeat {
        let bits = self.repeat.load(Ordering::Relaxed);
        Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 }
    }

    /// A hudless copy of the colour without the interface was recorded into the list
    /// (`crate::hudless` `before_target_draw`): its id, taken at the submission.
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The hudless copy the list recorded, if any.
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn last_global_barrier(&self) -> Option<crate::barriers::Global> {
        if !self.last_global_valid.load(Ordering::Relaxed) {
            return None;
        }
        Some(crate::barriers::Global {
            sync: [
                self.last_global[0].load(Ordering::Relaxed),
                self.last_global[1].load(Ordering::Relaxed),
            ],
            access: [
                self.last_global[2].load(Ordering::Relaxed),
                self.last_global[3].load(Ordering::Relaxed),
            ],
        })
    }

    #[inline(always)]
    pub(crate) fn set_last_global_barrier(&self, g: crate::barriers::Global) {
        self.last_global[0].store(g.sync[0], Ordering::Relaxed);
        self.last_global[1].store(g.sync[1], Ordering::Relaxed);
        self.last_global[2].store(g.access[0], Ordering::Relaxed);
        self.last_global[3].store(g.access[1], Ordering::Relaxed);
        self.last_global_valid.store(true, Ordering::Relaxed);
    }

    #[inline(always)]
    pub(crate) fn clear_last_global_barrier(&self) {
        if self.last_global_valid.load(Ordering::Relaxed) {
            self.last_global_valid.store(false, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn mark_gpu_work(&self) {
        self.clear_last_global_barrier();
        self.note_gpu_commands(|| false);
    }

    /// Fused `mark_gpu_work()` + `note_compute_stage()` clearing `last_global_valid`
    /// once instead of 3x per dispatch.
    #[inline(always)]
    pub(crate) fn note_compute_work(&self) {
        self.clear_last_global_barrier();
        if self.gpu_work.load(Ordering::Relaxed) != GPU_COMMANDS {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
        let cur = self.stage_state.load(Ordering::Relaxed);
        let next = crate::barriers::stage_state_after_compute(cur);
        if next != cur {
            self.stage_state.store(next, Ordering::Relaxed);
        }
    }

    /// Fused `mark_gpu_work()` + `note_gfx_stage(writes_uav)` clearing `last_global_valid`
    /// once instead of 3x per draw / indirect draw.
    #[inline(always)]
    pub(crate) fn note_draw_work(&self, writes_uav: bool) {
        self.clear_last_global_barrier();
        if self.gpu_work.load(Ordering::Relaxed) != GPU_COMMANDS {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
        let cur = self.stage_state.load(Ordering::Relaxed);
        let next = crate::barriers::stage_state_after_gfx(cur, writes_uav);
        if next != cur {
            self.stage_state.store(next, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn stage_state(&self) -> u8 {
        self.stage_state.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn set_stage_state(&self, st: u8) {
        self.stage_state.store(st, Ordering::Relaxed);
    }

    #[inline(always)]
    pub(crate) fn note_compute_stage(&self) {
        self.clear_last_global_barrier();
        let cur = self.stage_state.load(Ordering::Relaxed);
        let next = crate::barriers::stage_state_after_compute(cur);
        if next != cur {
            self.stage_state.store(next, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn note_gfx_stage(&self, writes_uav: bool) {
        self.clear_last_global_barrier();
        let cur = self.stage_state.load(Ordering::Relaxed);
        let next = crate::barriers::stage_state_after_gfx(cur, writes_uav);
        if next != cur {
            self.stage_state.store(next, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(crate) fn note_all_stages(&self) {
        self.clear_last_global_barrier();
        self.stage_state.store(crate::barriers::STAGE_ALL, Ordering::Relaxed);
    }

    /// Only known read-only work can retain a synchronized depth region.
    #[inline(always)]
    pub(crate) fn note_gpu_commands(&self, preserves_twin: impl FnOnce() -> bool) {
        self.clear_last_global_barrier();
        let work = self.gpu_work.load(Ordering::Relaxed);
        let next = work_after_command(work, preserves_twin);
        if next != work {
            self.gpu_work.store(next, Ordering::Relaxed);
        }
    }

    /// A synchronization-only command recorded natively.
    #[inline(always)]
    pub(crate) fn mark_gpu_barrier_work(&self) {
        self.note_gpu_commands(|| true);
        self.bump_indirect_epoch();
    }

    pub(crate) fn invalidate_twin_contents(&self) {
        if self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
        self.bump_indirect_epoch();
    }

    /// Tracks a title barrier call while the list can still be folded.
    pub(crate) fn note_barriers(
        &self,
        globals: &[crate::barriers::Global],
        buffers: &[crate::barriers::Buffer],
        textures: &[crate::barriers::Texture],
    ) {
        self.bump_indirect_epoch();
        if self.gpu_work.load(Ordering::Relaxed) < GPU_COMMANDS {
            self.barrier_batches
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(globals, buffers, textures);
            self.has_barriers.store(true, Ordering::Relaxed);
            self.gpu_work.store(GPU_BARRIERS, Ordering::Relaxed);
        }
    }

    /// Bumps the list's indirect-argument invalidation epoch when a GPU
    /// command (barrier, dispatch, copy, clear, or foreign pass) may alter
    /// indirect argument buffers. Command-list recording is single-threaded, so
    /// load+store avoids `LOCK XADD` bus traffic.
    #[inline(always)]
    pub(crate) fn bump_indirect_epoch(&self) {
        let next = self.indirect_epoch.load(Ordering::Relaxed).wrapping_add(1);
        self.indirect_epoch.store(next, Ordering::Relaxed);
    }

    /// Current indirect-argument invalidation epoch for this recording.
    #[inline(always)]
    pub(crate) fn indirect_epoch(&self) -> u64 {
        self.indirect_epoch.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn has_gpu_work(&self) -> bool {
        self.gpu_work.load(Ordering::Relaxed) != GPU_EMPTY
    }

    #[inline(always)]
    fn is_barrier_only(&self) -> bool {
        self.gpu_work.load(Ordering::Relaxed) == GPU_BARRIERS
    }

    /// Keep native recordings for diagnostic command traces and for lists
    /// with work besides the recorded title barrier batches.
    fn fold_barriers(&self, enabled: bool, take: bool) -> Option<Vec<crate::barriers::Batch>> {
        if enabled && self.gpu_work.load(Ordering::Relaxed) == GPU_BARRIERS {
            self.zones.reset();
            let mut batches = self.barrier_batches.lock().unwrap_or_else(|e| e.into_inner());
            return Some(batches.to_batches(take));
        }
        None
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or name a texture), no barrier
    /// of a texture, no bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held_spans.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty())
            {
                return false;
            }
        }
        if !self.has_named.load(Ordering::Relaxed) {
            return true;
        }
        self.named.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a pipeline the list binds (100% lock-free ring of interned `u32` IDs:
    /// zero `Mutex`, zero `Vec`, zero O(N) dedup scan, zero `Arc` refcount bouncing).
    #[inline]
    pub(crate) fn used_pipeline(&self, name_id: u32) {
        if name_id == 0 || self.last_pipe.load(Ordering::Relaxed) == name_id {
            return;
        }
        self.last_pipe.store(name_id, Ordering::Relaxed);
        let idx = self.pipe_count.fetch_add(1, Ordering::Relaxed) as usize;
        self.pipe_ids[idx & (PIPE_RING - 1)].store(name_id, Ordering::Relaxed);
    }

    /// Cold-path sorted set of pipeline names bound by this list (for slow-submission / DRED reports).
    fn pipeline_names(&self) -> std::collections::BTreeSet<String> {
        let count = (self.pipe_count.load(Ordering::Relaxed) as usize).min(PIPE_RING);
        if count == 0 {
            return std::collections::BTreeSet::new();
        }
        let mut ids = [0u32; PIPE_RING];
        for (dst, src) in ids[..count].iter_mut().zip(&self.pipe_ids[..count]) {
            *dst = src.load(Ordering::Relaxed);
        }
        resolve_pipe_names(&ids[..count])
    }

    #[inline(always)]
    fn deferred(&self) -> FastMutexGuard<'_, Deferred> {
        self.deferred.lock()
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    ///
    /// Each copy is done at submission through the kernel, which reports a
    /// page that is not there instead of faulting (`copy_mapped`), tells
    /// the write watch and the guards, and ends the refreshes gathered so
    /// far: a call into the kernel for some 480 bytes, 14,042 times a frame
    /// in one run (6.8 MB; "moves 19 ms" with the refreshes' own reads).
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len, from));
        deferred.refreshed.clear();
        self.has_copies.store(true, Ordering::Relaxed);
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
        self.bump_indirect_epoch();
    }

    /// `len` bytes of the host copy `shadow` from title
    /// address `address`, copied on the card where the list stands into its
    /// device-local constants buffer: the GPU address of the bytes there (on
    /// 256 bytes, for a constant buffer view), or `None` (no buffer, no room).
    ///
    /// A fill of upload memory reads title memory on the CPU at submission,
    /// and a submission whose fill reads what a flight's shaders write waits
    /// for the flight to land (52-80 ms a frame in the world, one table
    /// constant buffer of 512 bytes). Read on the card, behind the flight (on
    /// the same host queue by its order, on the other by a wait for what the
    /// list's copies on the card read, [`meet`]), those bytes are what the
    /// shaders wrote without the wait; title writes to them reach the copy
    /// first, through its refresh.
    pub(crate) fn card_constants(&self, shadow: &crate::shadow::Shadow, address: u64, len: u64) -> Option<u64> {
        let (buffer, at) = self.card_constants_at(shadow, address, len)?;
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() } + at)
    }

    /// [`Self::card_constants`], as the buffer and the byte in it (on 256
    /// bytes) the copy is at: what a raw view of the bytes is made from (a
    /// table's constants, `crate::draw`).
    pub(crate) fn card_constants_at(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        const SIZE: u64 = 1 << 20;
        let host = host()?;
        let offset = shadow.offset_in(address)?;
        if len == 0 || shadow.left(address) < len {
            return None;
        }
        let room = len.next_multiple_of(256);
        let mut c = self.card_constants.lock().unwrap_or_else(|e| e.into_inner());
        if c.is_none() {
            let buffer = host.uav_buffer(Pool::Bind, SIZE)?;
            name(&buffer, || "list constants on the card".into());
            *c = Some((buffer, 0, false));
        }
        let (buffer, used, readable) = c.as_mut()?;
        let buffer: &ID3D12Resource = buffer;
        if *used + room > SIZE {
            return None;
        }
        let at = *used;
        *used += room;
        // Read as a constant buffer (a root view) and through a raw view (a
        // table's constants): omit PIXEL_SHADER_RESOURCE on compute lists.
        let constants = if self.alloc_kind == crate::allocators::COMPUTE {
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        };
        // SAFETY: an open list; both buffers are live and the ranges inside
        // them (checked above).
        self.mark_gpu_work();
        unsafe {
            if *readable {
                self.list.ResourceBarrier(&[
                    transition(buffer, constants, D3D12_RESOURCE_STATE_COPY_DEST),
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        ..Default::default()
                    },
                ]);
            } else {
                self.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
            }
            self.list.CopyBufferRegion(buffer, at, &shadow.buffer, offset, len);
            self.list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, constants)]);
            *readable = true;
            self.has_card_constants.store(true, Ordering::Relaxed);
            self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).push((
                std::ptr::from_ref(shadow) as usize,
                address as usize,
                (address + len) as usize,
            ));
            self.has_card_reads.store(true, Ordering::Relaxed);
            Some((buffer.clone(), at))
        }
    }

    /// [`copy_late`], at a title buffer copy the submission's plan takes to
    /// the card: both copies' ranges brought up to date, the destination's
    /// declared written by this submission, and the copy recorded for the
    /// list's prelude.
    fn copy_on_card(
        &self,
        source: &std::sync::Arc<crate::shadow::Shadow>,
        dest: &std::sync::Arc<crate::shadow::Shadow>,
        dst: usize,
        src: usize,
        len: usize,
        batch: &mut Batch,
    ) {
        let (Some(from), Some(to)) = (source.offset_in(src as u64), dest.offset_in(dst as u64)) else {
            return;
        };
        // The source's title bytes around what the flights' shaders write.
        batch.add(source, src, len, Ask::sized(Who::Fill, len as u64));
        // The destination as title memory has it, then declared written:
        // what changes there is found after the flight and put back, as
        // for a shader's write (`Step::GpuWrite`).
        batch.add(dest, dst, len, Ask::sized(Who::Fill, len as u64));
        batch.flush_one(dest);
        {
            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
            dest.writing(dst, len);
        }
        self.card_declared.lock().unwrap_or_else(|e| e.into_inner()).push((dest.clone(), dst, len));
        self.has_card_declared.store(true, Ordering::Relaxed);
        CARD_COPIES.with(|c| {
            c.borrow_mut().push(CardCopy {
                src: source.clone(),
                from,
                dst: dest.clone(),
                to,
                len: len as u64,
            })
        });
    }

    /// The scratch chunk of this list in a GPU upload heap that holds
    /// `[dst, dst + len)`, and the offset there ([`fill_late`]).
    fn fill_chunk(&self, dst: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        let s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        s.chunks
            .iter()
            .find(|(c, size)| c.card && c.data <= dst && dst + len <= c.data + *size as usize)
            .map(|(c, _)| (c.buffer.clone(), (dst - c.data) as u64))
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    /// (Or at the list's close, on the recording thread, for a table's
    /// constant view whose source is in the transient pool:
    /// `crate::fillclose`.)
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        // A piece's address is not memory: its system copy is read
        // (`crate::pieces`).
        let src = crate::pieces::readable(src as u64, len as u64, crate::pieces::Reader::Fill) as *const u8;
        let mut deferred = self.deferred();
        if deferred.at_close.hold(dst as usize, src as usize, len, from) {
            self.has_at_close.store(true, Ordering::Relaxed);
            return;
        }
        deferred.copies.push(Step::Fill(dst as usize, src as usize, len, from));
        self.has_copies.store(true, Ordering::Relaxed);
    }

    /// Diagnostics: a bind of `pipeline` names `size` bytes of constants at
    /// title address `address` that the card reads in the heap view
    /// (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn heap_constants(&self, address: u64, size: u32, pipeline: usize) {
        self.deferred().heap_constants.note(address, size, pipeline);
    }

    /// Diagnostics, with the fed heap's check: a bind reads `len` bytes at
    /// title address `address` of the fed heap (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.deferred().fed_reads.note(address, len, ask);
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len, ask));
            self.has_copies.store(true, Ordering::Relaxed);
            if !shadow.unwatched() {
                self.has_watched_refreshes.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Records that this list bound heap buffer tables under async `HeapPass` stamp `stamp`.
    #[inline]
    pub(crate) fn note_heap_pass_stamp(&self, stamp: u64) {
        self.heap_pass_stamp.fetch_max(stamp, Ordering::Relaxed);
    }

    /// Highest async `HeapPass` stamp required before this list executes on the GPU (`0` if none).
    #[inline]
    pub(crate) fn heap_pass_stamp(&self) -> u64 {
        self.heap_pass_stamp.load(Ordering::Relaxed)
    }

    /// Batched refresh/hold pass for `draw::State::heap_buffers`: acquires
    /// `self.deferred()` ONCE, keeps all ~6,000 shadows alive via a single
    /// `Arc::clone(spans)`, iterates ONLY the tiny `!only_held` refresh subset,
    /// and skips all ~2,600 `uploaded` buffer objects in O(1) when zero write
    /// locks are open (`!bufobj::any_open_lock()`).
    pub(crate) fn heap_pass_refresh(
        &self,
        spans: &std::sync::Arc<HeapPassSpans>,
        frame: u64,
    ) {
        use crate::askwhy::{Ask, Who};
        if !spans.all.is_empty() || !spans.refresh.is_empty() {
            let mut deferred = self.deferred();
            if !spans.all.is_empty()
                && !deferred.held_spans.iter().any(|s| std::sync::Arc::ptr_eq(s, spans))
            {
                if !crate::shadow::direct_heap_trust()
                    && !spans.direct_bufobjs.is_empty()
                    && !deferred.heap_pass_unsubmitted
                {
                    deferred.heap_pass_unsubmitted = true;
                    crate::shadow::note_heap_pass_recorded();
                }
                deferred.held_spans.push(std::sync::Arc::clone(spans));
                self.has_held_spans.store(true, Ordering::Relaxed);
            }
            for (shadow, from, to) in &spans.refresh {
                let asked = to - from;
                if shadow.unwatched() && !shadow.whole_due(frame) {
                    continue;
                }
                let (start, total_len) = shadow.span();
                let len = asked.min(start + total_len - *from) as usize;
                let addr = *from as usize;
                let key = (std::sync::Arc::as_ptr(shadow) as usize, addr, len);
                if deferred.refreshed.insert(key) {
                    deferred.copies.push(Step::Refresh(
                        shadow.clone(),
                        addr,
                        len,
                        Ask::sized(Who::HeapViews, asked),
                    ));
                    self.has_copies.store(true, Ordering::Relaxed);
                    if !shadow.unwatched() {
                        self.has_watched_refreshes.store(true, Ordering::Relaxed);
                    }
                }
            }
        }
        if !spans.uploaded.is_empty() && crate::bufobj::any_open_lock() {
            for object in &spans.uploaded {
                if object.lock_open() {
                    let _ = self.note_open_use(object);
                }
            }
        }
    }

    /// Brings exactly `[address, address + len)` of a buffer's host copy up
    /// to date when the list is submitted, copied whole (`Step::Exact`),
    /// once per range until a title copy intervenes; keeps the copy alive
    /// until the list is reset.
    pub(crate) fn defer_exact(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        // Apart from a plain refresh of the same range.
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len | 1 << 63);
        if deferred.refreshed.insert(key) {
            deferred.copies.push(Step::Exact(shadow.clone(), address, len, ask));
            self.has_copies.store(true, Ordering::Relaxed);
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred()
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len));
        self.has_copies.store(true, Ordering::Relaxed);
        self.has_gpu_write.store(true, Ordering::Relaxed);
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
        self.has_backs.store(true, Ordering::Relaxed);
    }

    /// For `crate::copyback`: the textures the list moved into a write
    /// state since its reset, by resource, with their host copies.
    pub(crate) fn wrote(&self) -> Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> {
        self.deferred().wrote.iter().map(|(&k, c)| (k, c.clone())).collect()
    }

    /// Opens the fallback copy-back list when the final fence group has no open title list.
    /// Always uses a `DIRECT` command list matching `open_side(LEASE_BEHIND)` so texture
    /// layout transitions (e.g. `RENDER_TARGET`/`DEPTH_WRITE`) are legal even when attached
    /// to a compute-queue title list (`execute_split` routes it onto `GRAPHICS`).
    pub(crate) fn open_behind(&self) -> Option<SubmissionTail<'_>> {
        let list = self.behind.get_or_init(|| host().and_then(|h| h.prelude_list_of(crate::allocators::DIRECT))).as_ref()?;
        if let Err(e) = self.open_side(LEASE_BEHIND, list) {
            fail(format_args!("a host list of texture copies back did not open ({e})"));
        }
        Some(SubmissionTail::CopyBack(self, list))
    }

    fn close_behind(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: this submission opened the list and owns the recording.
        if let Err(e) = unsafe { list.Close() } {
            fail(format_args!("the submission's trailing maintenance list did not close ({e})"));
        }
        self.closed_side(LEASE_BEHIND);
    }

    /// For `crate::copyback`: copies into textures' readback buffers
    /// recorded behind this submission of the list, counted once it has run
    /// (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        if !backs.is_empty() {
            self.deferred().texture_backs.extend(backs);
            self.has_backs.store(true, Ordering::Relaxed);
        }
    }

    /// For `crate::copyback`: the list declares `[address, address + len)`
    /// of the readback object whose copy is `shadow` written (shader
    /// writes, a copy into it): copied back behind its submission.
    pub(crate) fn note_readback(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred();
        match d.readbacks.iter_mut().find(|writes| std::sync::Arc::ptr_eq(&writes.shadow, shadow)) {
            Some(writes) => writes.insert(address, end),
            None => {
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    /// For `crate::copyback`: the readback objects' ranges the list
    /// declared written since its reset ([`HostList::note_readback`]).
    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        self.deferred().readbacks.clone()
    }

    /// For `crate::copyback`: copies of readback objects recorded behind
    /// this submission of the list, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        if !backs.is_empty() {
            self.deferred().readback_backs.extend(backs);
            self.has_backs.store(true, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        read_backs(self);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
        self.has_writes.store(true, Ordering::Release);
    }

    /// Executes and clears any deferred CPU-side writes attached to this list
    /// (used by `rt::buildq::retire` once the compute queue fence has passed).
    pub(crate) fn run_writes(&self) {
        if !self.has_writes.load(Ordering::Acquire) {
            return;
        }
        let writes = std::mem::take(&mut self.deferred().writes);
        self.has_writes.store(false, Ordering::Relaxed);
        for (at, what, bytes) in writes {
            what.write(at as *mut u8, bytes);
        }
    }

    /// The list ends at a bottom-of-pipe value write a queue may wait for
    /// (`crate::list`'s cut there): its submission signals the host queue's
    /// fence behind it, and the write counts from that signal.
    pub(crate) fn end_at_write(&self) {
        self.ends_at_write.store(true, Ordering::Relaxed);
    }

    /// Whether [`HostList::end_at_write`] was said since the list's reset.
    pub(crate) fn ends_at_write(&self) -> bool {
        self.ends_at_write.load(Ordering::Relaxed)
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(Pool::Upload, size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_at(len, 256, false).map(|(_, gpu, data)| (gpu, data))
    }

    /// As [`Self::scratch`], for a view of the bytes: the buffer they are
    /// in and their offset there, the host GPU address and the CPU pointer.
    ///
    /// The buffer is lent, not counted (no AddRef, and no Release when the
    /// caller is done: a count every recording thread's binds changed
    /// under vkd3d-proton). The list holds it until it is reset or released
    /// (`HostList::clear`: its chunks given back, its uploads let go), and
    /// that is done only with the list closed after its submissions ran,
    /// never while a recording call holds the list: within the caller's
    /// recording call the buffer lives. A caller that keeps it past that
    /// takes a count of its own (`InterfaceRef::to_owned`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view(&self, len: u64) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(len, 256, true)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// As [`Self::scratch_view`], with caller-specified power-of-two alignment
    /// (e.g., 16 bytes for raw `ByteAddressBuffer` `SLOT_TABLES` lists instead of 256-byte CBV alignment).
    #[inline]
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view_aligned(
        &self,
        len: u64,
        align: u64,
    ) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(len, align, true)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// [`Self::scratch`]; with `place`, also the buffer, lent as
    /// [`Self::scratch_view`] says, and the offset in it.
    #[inline]
    #[allow(clippy::type_complexity)]
    fn scratch_at(
        &self,
        len: u64,
        align: u64,
        place: bool,
    ) -> Option<(Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>, u64, *mut u8)> {
        debug_assert!(align.is_power_of_two() && align <= 256);
        let mask = align - 1;
        let len = (len.max(1) + mask) & !mask;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if s.current < s.chunks.len() {
            let at = (s.used + mask) & !mask;
            let entry = &s.chunks[s.current];
            if at.saturating_add(len) <= entry.1 {
                let (data, gpu) = (entry.0.data, entry.0.gpu);
                // SAFETY: a buffer the list holds until its reset or release, which
                // a recording call that borrows the list does not see happen
                // ([`Self::scratch_view`]).
                let place = place.then(|| {
                    let r = unsafe {
                        windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(entry.0.buffer.as_raw()))
                    };
                    (r, at)
                });
                s.used = at + len;
                return Some((place, gpu + at, (data + at as usize) as *mut u8));
            }
        }
        self.scratch_at_slow(s, len, mask, place)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::type_complexity)]
    fn scratch_at_slow(
        &self,
        mut s: std::sync::MutexGuard<'_, Scratch>,
        len: u64,
        mask: u64,
        place: bool,
    ) -> Option<(Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>, u64, *mut u8)> {
        let lent = |buffer: &ID3D12Resource| unsafe {
            windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw()))
        };
        let host = host()?;
        if len > SCRATCH_CHUNK {
            let (buffer, data, _) = scratch_buffer(host, len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let place = place.then(|| (lent(&buffer), 0));
            self.deferred().hold_upload(buffer, len);
            return Some((place, gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() {
            let at = (s.used + mask) & !mask;
            if at.saturating_add(len) <= s.chunks[s.current].1 {
                s.used = at + len;
                let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
                let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), at));
                return Some((place, gpu + at, (data + at as usize) as *mut u8));
            }
            (s.current, s.used) = (s.current + 1, 0);
        }
        let size = if s.chunks.is_empty() && len <= SCRATCH_FIRST {
            SCRATCH_FIRST
        } else {
            SCRATCH_CHUNK
        };
        let chunk = take_chunk(host, size)?;
        s.chunks.push((chunk, size));
        s.used = len;
        self.has_scratch.store(true, Ordering::Relaxed);
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), 0));
        Some((place, gpu, data as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none).
    pub(crate) fn scratch_kept(&self) -> u64 {
        if !self.has_scratch.load(Ordering::Relaxed) {
            return 0;
        }
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(Pool::Bind, 256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            self.has_budget.store(true, Ordering::Relaxed);
            self.has_copies.store(true, Ordering::Relaxed);
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                // Word 0: the budget the last run spent (with the card's
                // copy, as the list's end copied it here).
                let spent = u64::from(words.read_volatile());
                BUDGET_SPENT[0].fetch_max(spent, Ordering::Relaxed);
                if spent >= 1 << 27 {
                    BUDGET_SPENT[1].fetch_add(1, Ordering::Relaxed);
                }
                for (k, note) in CLAMP_NOTES.iter().enumerate() {
                    note.fetch_add(u64::from(words.add(5 + k).read_volatile()), Ordering::Relaxed);
                }
                // Words 7 and 8: the check of records executed as made
                // (`crate::indirect::record_check`).
                #[cfg(feature = "diagnostics")]
                {
                    let asked = &crate::indirect::EXEMPT_ASKED;
                    asked[0].fetch_add(u64::from(words.add(7).read_volatile()), Ordering::Relaxed);
                    asked[1].fetch_max(u64::from(words.add(8).read_volatile()), Ordering::Relaxed);
                    asked[2].fetch_max(u64::from(words.add(9).read_volatile()), Ordering::Relaxed);
                }
                for k in 0..10 {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory, if the list can zero
    /// them itself (`WriteBufferImmediate`). The clamp charges them with
    /// atomics, at least two in a row for every clamp; in mapped memory on
    /// a card of its own each of them crosses the bus.
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.placed_uav_buffer(Pool::Bind, 256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16, 20, 24, 28, 32, 36].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        self.mark_gpu_work();
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.has_budget.load(Ordering::Relaxed) {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            // The budget spent too, for the frame line (`BUDGET_SPENT`).
            self.list.CopyBufferRegion(mapped, 0, card, 0, 40);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        // A piece of a heap of ours (`crate::heaps`): a clamp writes a place
        // of it before the execution it is for fetches there.
        let host = host()?;
        let buffer = crate::heaps::buffer(
            &host.device,
            crate::heaps::Kind::CardPinned,
            Pool::Bind,
            alloc,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )
        .or_else(|| host.uav_buffer(Pool::Bind, alloc))?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// A place of `size` bytes in the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]) that no earlier clamp of this
    /// recording wrote: from where the last one's ended, in a bigger buffer
    /// when the one in use is full (nothing of this recording read that
    /// one). A clamp's write is ordered after nothing, so it must not land
    /// where an earlier execution of the list fetches. The buffer and the
    /// offset.
    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let at = self.deferred().indirect_used;
        let buffer = self.indirect_scratch(at.checked_add(size)?)?;
        self.deferred().indirect_used = at + size;
        Some((buffer, at))
    }

    /// The list uses the buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted once per object, and counted.
    /// Whether this was the list's first such use of it.
    pub(crate) fn note_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        let mut d = self.deferred();
        if d.open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object)) {
            return false;
        }
        d.open_uses.push(object.clone());
        self.has_open_uses.store(true, Ordering::Relaxed);
        drop(d);
        #[cfg(feature = "diagnostics")]
        crate::bufobj::used_open(object);
        true
    }

    /// Diagnostics (the repeat check): whether the list noted a use of
    /// `object` under an open write lock ([`HostList::note_open_use`]) not
    /// yet taken.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn noted_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        if !self.has_open_uses.load(Ordering::Relaxed) {
            return false;
        }
        self.deferred().open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object))
    }

    /// The buffer objects noted by [`HostList::note_open_use`] since the
    /// reset, taken (at the list's submission).
    pub(crate) fn take_open_uses(&self) -> Vec<std::sync::Arc<crate::bufobj::Object>> {
        if !self.has_open_uses.swap(false, Ordering::Relaxed) {
            return Vec::new();
        }
        std::mem::take(&mut self.deferred().open_uses)
    }

    /// What the list's refreshes are at: its number and how often
    /// `refreshed` was emptied since. While the key is the same, a refresh
    /// the list asked for is in `refreshed`.
    #[inline(always)]
    pub(crate) fn refresh_epoch(&self) -> u64 {
        self.refresh_epoch.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn refresh_key(&self) -> (u64, u64) {
        (self.id(), self.refresh_epoch.load(Ordering::Relaxed))
    }

    /// Diagnostics (the repeat check): whether the list asked a refresh of
    /// `len` bytes at `address` of `shadow` since `refreshed` was last
    /// emptied.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        self.deferred().refreshed.contains(&(std::sync::Arc::as_ptr(shadow) as usize, address, len))
    }

    /// Holds host copy `shadow` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the list is reset, once
    /// however often it is asked: the copy holds its buffer, and the
    /// submission's plan counts it as read by the list. Whether this was
    /// the list's first hold of it. A copy asked again while it is at its
    /// place in `held_lately` takes no lock (a table's entries ask once per
    /// list and view, `crate::draw`'s `Seen`; root views, vertex buffers
    /// and the heap pass ask at their every use).
    #[inline]
    pub(crate) fn hold_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let slot = lately_slot(copy);
        if let Some(tagged) = lately_tag(copy, self.lately_gen.load(Ordering::Relaxed))
            && lately_has(&self.held_lately, slot, tagged)
        {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::COPIES_HELD_AGAIN, 1);
            return false;
        }
        self.hold_copy_miss(shadow, copy, slot)
    }

    /// Batched variant of [`HostList::hold_copy`] for barrier groups: skips all
    /// lock-free `held_lately` hits first and acquires `self.deferred` at most
    /// once across all misses in the batch.
    pub(crate) fn hold_copies(&self, shadows: &[std::sync::Arc<crate::shadow::Shadow>]) {
        let mut deferred_guard = None;
        let epoch = self.lately_gen.load(Ordering::Relaxed);
        for shadow in shadows {
            let copy = std::sync::Arc::as_ptr(shadow) as usize;
            let slot = lately_slot(copy);
            let tagged = lately_tag(copy, epoch);
            if let Some(t) = tagged
                && lately_has(&self.held_lately, slot, t)
            {
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::COPIES_HELD_AGAIN, 1);
                continue;
            }
            let deferred = deferred_guard.get_or_insert_with(|| self.deferred());
            let first = match deferred.copies_held.entry(copy) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    shadow.note_held();
                    self.has_copies_held.store(true, Ordering::Relaxed);
                    if shadow.has_direct() {
                        self.has_direct_held.store(true, Ordering::Relaxed);
                    }
                    v.insert(shadow.clone());
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            if let Some(t) = tagged {
                lately_put(&self.held_lately, slot, t);
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::descriptor::host::drawstat;
                drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = first;
        }
    }

    fn hold_copy_miss(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, copy: usize, slot: usize) -> bool {
        let first = {
            let mut deferred = self.deferred();
            let first = match deferred.copies_held.entry(copy) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    shadow.note_held();
                    self.has_copies_held.store(true, Ordering::Relaxed);
                    if shadow.has_direct() {
                        self.has_direct_held.store(true, Ordering::Relaxed);
                    }
                    v.insert(shadow.clone());
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            if let Some(t) = lately_tag(copy, self.lately_gen.load(Ordering::Relaxed)) {
                lately_put(&self.held_lately, slot, t);
            }
            first
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
        }
        first
    }

    /// Diagnostics (the repeat check): whether the list holds `shadow`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let deferred = self.deferred();
        deferred.copies_held.contains_key(&key)
            || deferred.held_spans.iter().any(|spans| spans.all_ptrs.contains(&key))
    }

    /// Keeps `object` alive until the list is reset.
    #[inline]
    pub(crate) fn keep(&self, object: &impl Interface) {
        let raw = object.as_raw();
        let id = raw as usize;
        let slot = lately_slot(id);
        if let Some(t) = lately_tag(id, self.lately_gen.load(Ordering::Relaxed))
            && lately_has(&self.kept_lately, slot, t)
        {
            return;
        }
        self.keep_raw_miss(raw, id, slot);
    }

    fn keep_raw_miss(&self, raw: *mut std::ffi::c_void, id: usize, slot: usize) {
        let mut deferred = self.deferred();
        // Once per list: a pipeline and its root signature are named at
        // every change of pipeline, and one hold keeps them. Every COM
        // interface inherits `IUnknown` at vtable slot 0, so borrowing as
        // `IUnknown` and cloning calls `AddRef` directly without `QueryInterface`.
        if deferred.kept_ids.insert(id)
            && let Some(unknown) = unsafe { windows::core::IUnknown::from_raw_borrowed(&raw) }
        {
            deferred.kept.push(unknown.clone());
        }
        if let Some(t) = lately_tag(id, self.lately_gen.load(Ordering::Relaxed)) {
            lately_put(&self.kept_lately, slot, t);
        }
    }

    #[cfg(test)]
    pub(crate) fn kept_for_test(&self, object: &impl Interface) -> bool {
        self.deferred().kept_ids.contains(&(object.as_raw() as usize))
    }

    /// Whether this is the list's first sight of `id` since its reset: the
    /// address of a thing alive that the list then holds as one
    /// ([`HostList::hold`]), among the objects' own ([`HostList::keep`]).
    #[inline]
    pub(crate) fn first(&self, id: usize) -> bool {
        let slot = lately_slot(id);
        let tagged = lately_tag(id, self.lately_gen.load(Ordering::Relaxed));
        if let Some(t) = tagged
            && lately_has(&self.kept_lately, slot, t)
        {
            return false;
        }
        let inserted = self.deferred().kept_ids.insert(id);
        if let Some(t) = tagged {
            lately_put(&self.kept_lately, slot, t);
        }
        inserted
    }

    /// Keeps `thing` until the list is reset (after it has run, or without
    /// running).
    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred().held.push(thing);
    }

    /// Combines [`HostList::first`] and [`HostList::hold`] under a single
    /// `deferred` lock when `id` is not already in `kept_lately`.
    #[inline]
    pub(crate) fn hold_if_first(&self, id: usize, make: impl FnOnce() -> Box<dyn std::any::Any + Send>) {
        let slot = lately_slot(id);
        let tagged = lately_tag(id, self.lately_gen.load(Ordering::Relaxed));
        if let Some(t) = tagged
            && lately_has(&self.kept_lately, slot, t)
        {
            return;
        }
        let mut deferred = self.deferred();
        if deferred.kept_ids.insert(id) {
            deferred.held.push(make());
        }
        if let Some(t) = tagged {
            lately_put(&self.kept_lately, slot, t);
        }
    }

    pub(crate) fn use_staged_directory(&self, directory: &std::sync::Arc<crate::memory::StagedDirectory>) {
        let mut deferred = self.deferred();
        if !deferred.staged_directories.iter().any(|other| std::sync::Arc::ptr_eq(other, directory)) {
            deferred.staged_directories.push(directory.clone());
        }
        self.has_staged_dirs.store(true, Ordering::Relaxed);
    }

    /// The title's occlusion queries on the list (`crate::query`).
    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// The list's number since its last reset ([`HostList::id`]).
    #[inline(always)]
    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    /// What `crate::barriers` keeps of the list's draws and barrier calls.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> std::sync::MutexGuard<'_, crate::barriers::Marks> {
        self.barrier_marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        self.has_copies.store(true, Ordering::Relaxed);
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
        self.has_copies.store(true, Ordering::Relaxed);
    }

    /// As [`HostList::defer_host`], recording the title-memory range
    /// `[src, src + len)` read by `work` so late-wait / relay waits for
    /// in-flight writes to that range.
    pub(crate) fn defer_host_read(&self, src: *const u8, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::HostRead(src as usize, len, Box::new(work)));
        self.has_copies.store(true, Ordering::Relaxed);
    }

    /// Fuses `submit_prepare` (`untouched()`, direct-shadow `note_submitted`,
    /// `heap_pass_unsubmitted`, unclosed `at_close.run(false)`) and
    /// `run_deferred_steps` into a single `self.deferred()` lock acquisition
    /// per list on `larp-submit`, and skips scanning `copies_held` when
    /// `has_direct_held` is false.
    fn submit_prepare_and_run(&self, this_submission: u64, batch: &mut Batch) -> bool {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let _zone = larp_tracy::zone!("steps of a list");
        #[cfg(feature = "diagnostics")]
        crate::texlevels::submitted(std::ptr::from_ref(self) as usize, started());
        #[cfg(feature = "diagnostics")]
        crate::passrec::submitted(self);
        if self.has_card_declared.swap(false, Ordering::Relaxed) {
            self.card_declared.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_card_closed.swap(false, Ordering::Relaxed) {
            self.card_closed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        let deferred_empty = {
            let mut deferred = self.deferred();
            let deferred_empty = deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held_spans.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty();
            if self.has_direct_held.load(Ordering::Relaxed) {
                for shadow in deferred.copies_held.values() {
                    if shadow.has_direct() {
                        shadow.note_submitted(this_submission);
                    }
                }
            }
            if !crate::shadow::direct_heap_trust() && self.has_held_spans.load(Ordering::Relaxed) {
                for spans in &deferred.held_spans {
                    for shadow in &spans.direct_bufobjs {
                        shadow.note_submitted(this_submission);
                    }
                }
            }
            if deferred.heap_pass_unsubmitted {
                deferred.heap_pass_unsubmitted = false;
                crate::shadow::note_heap_pass_submitted();
            }
            // Fills held for a close that did not come; with the check,
            // those done at the close against their sources now.
            if self.has_at_close.swap(false, Ordering::Relaxed) {
                deferred.at_close.run(false);
            }
            #[cfg(feature = "diagnostics")]
            {
                deferred.at_close.check();
                // Diagnostics: the constants read in the heap view, as a fill
                // done now would copy them.
                deferred.heap_constants.take();
                // Diagnostics, with the fed heap's check: what the list reads in
                // the fed heap against what went up, before this submission's
                // copies are sent.
                deferred.fed_reads.check();
            }
            for step in &deferred.copies {
            // The profiler's zone of the step, by kind (fine zones).
            let _zone = if larp_tracy::fine() {
                use larp_tracy::location as at;
                larp_tracy::Zone::at(match step {
                    Step::Copy(..) => at!("step: title buffer copy"),
                    Step::Fill(..) => at!("step: fill of upload memory"),
                    Step::Refresh(..) => at!("step: refresh"),
                    Step::Exact(..) => at!("step: exact refresh"),
                    Step::Run(_) => at!("step: work that may write title memory"),
                    Step::Host(_) | Step::HostRead(..) => at!("step: host work"),
                    Step::GpuWrite(..) => at!("step: shader writes declared"),
                })
            } else {
                larp_tracy::Zone::off()
            };
            // Timed only where it is counted (the CPU's copies, fills and
            // steps of ours): most steps are refreshes and shader-write
            // declarations, 14,000 a frame, and a clock read each was part
            // of a run's 2.3% of the submitting thread in the clock.
            let started = matches!(step, Step::Copy(..) | Step::Fill(..) | Step::Run(_) | Step::Host(_) | Step::HostRead(..))
                .then(std::time::Instant::now);
            let since = || started.map_or(0, |s| s.elapsed().as_micros() as u64);
            let copied = match step {
                &Step::Copy(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, behind the flights ([`copy_late`]).
                    if let Some((source, dest, extra)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                        Some(Planned::Copy(a, b, _, _, extra)) => Some((a.clone(), b.clone(), extra.clone())),
                        _ => None,
                    }) {
                        self.copy_on_card(&source, &dest, dst, src, len, batch);
                        CARD_ORDER[0].fetch_add(1, Ordering::Relaxed);
                        CARD_ORDER[1].fetch_add(len as u64, Ordering::Relaxed);
                        // Other copies over the destination's bytes that the
                        // submission refreshes after the copy: the same.
                        for (other, a, b) in &extra {
                            self.copy_on_card(&source, other, *a, src + (a - dst), b - a, batch);
                            CARD_ORDER[8].fetch_add(1, Ordering::Relaxed);
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    batch.title_written();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    len
                }
                &Step::Fill(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, in the list's prelude ([`fill_late`]).
                    if let Some((shadow, chunk, at, from)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                        Some(Planned::Fill(shadow, chunk, at, from, ..)) => Some((shadow.clone(), chunk.clone(), *at, *from)),
                        _ => None,
                    }) {
                        // The title's bytes there first (the refresh leaves
                        // what the shaders are writing alone); they go up
                        // ahead of the lists.
                        batch.add(&shadow, src, len, Ask::sized(Who::Fill, len as u64));
                        self.card_fills.lock().unwrap_or_else(|e| e.into_inner()).push((chunk, at, shadow, from, len as u64));
                        self.has_card_fills.store(true, Ordering::Relaxed);
                        FILL_LATE[0].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[4].fetch_add(len as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    // Its source in place where views the runtime mapped
                    // show it (`crate::safecopy::read`).
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    len
                }
                Step::Refresh(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    // What other copies' shaders write there, from them on
                    // the card behind the flights ([`refresh_late`]): those
                    // bytes closed to this copy's refreshes first (the
                    // refresh leaves them as they are), until this flight
                    // lands.
                    PLANNED.with(|p| {
                        if let Some(Planned::Refresh(pieces)) = p.borrow().get(&(step as *const Step as usize)) {
                            for (source, a, b) in pieces {
                                if let (Some(from), Some(to)) = (source.offset_in(*a as u64), shadow.offset_in(*a as u64)) {
                                    {
                                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                                        shadow.closing(*a, b - a);
                                    }
                                    self.card_closed.lock().unwrap_or_else(|e| e.into_inner()).push((
                                        shadow.clone(),
                                        *a,
                                        b - a,
                                        source.clone(),
                                    ));
                                    self.has_card_closed.store(true, Ordering::Relaxed);
                                    CARD_COPIES.with(|c| {
                                        c.borrow_mut().push(CardCopy {
                                            src: source.clone(),
                                            from,
                                            dst: shadow.clone(),
                                            to,
                                            len: (b - a) as u64,
                                        })
                                    });
                                    CARD_ORDER[4].fetch_add((b - a) as u64, Ordering::Relaxed);
                                }
                            }
                            CARD_ORDER[3].fetch_add(1, Ordering::Relaxed);
                            if !shadow.carded() {
                                CARD_ORDER[9].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                    batch.add(shadow, *address, *len, *ask);
                    continue;
                }
                Step::Exact(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add_exact(shadow, *address, *len, *ask);
                    continue;
                }
                Step::Run(work) | Step::Host(work) | Step::HostRead(_, _, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    let phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    work();
                    drop(phase);
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, since());
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    if batch.has(shadow) {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RefreshOne);
                        batch.flush_one(shadow);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(since(), Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
            }
            deferred_empty
        };
        deferred_empty
            && (!self.has_named.load(Ordering::Relaxed)
                || self.named.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
    }
}

/// A submission's refreshes of host copies run on several threads, a copy
/// to a thread, when a flush holds four or more.
///
/// A submission brings some sixty copies up to date: for each, the pages
/// the title wrote are asked for and read through the kernel into the
/// copy. One after the other on the submitting thread that was the frame
/// line's "copies", 45-50 ms a frame, and the copies have nothing to do
/// with one another: each refresh writes its own copy and its own notes,
/// and reads title memory. So the copies of a flush are spread over the
/// threads kept for the snapshots (`crate::shadow::wide`). The write-watch
/// journal and the guards are behind their own locks, as they are for the
/// title's threads.
const WIDE_FROM: usize = 4;

/// Since the last frame-rate line: flushes spread
/// over threads, their wall time (us), their jobs (a copy each), the jobs'
/// summed time, the longest job of each flush summed, and the time the
/// submitting thread spent in jobs itself.
static WIDE_REFRESH: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<Gathered>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: FastMap<usize, usize>,
}

/// What a batch has gathered for one copy.
struct Gathered {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span that covers its plain refreshes (`Step::Refresh`; `from >
    /// to`: none).
    from: usize,
    to: usize,
    /// The ranges to bring up to date exactly (`Step::Exact`).
    exact: Vec<(usize, usize)>,
    /// With `LARP_ASK_WHY=1`: the plain refreshes (address, bytes, who
    /// asked) and the exact ones (`crate::askwhy`), in order.
    #[cfg(feature = "diagnostics")]
    members: Vec<(usize, usize, Ask)>,
    #[cfg(feature = "diagnostics")]
    exact_members: Vec<(usize, usize, Ask)>,
}

impl Batch {
    /// The copy's entry, made if it has none.
    fn entry(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut Gathered {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push(Gathered {
                    shadow: shadow.clone(),
                    from: usize::MAX,
                    to: 0,
                    exact: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    members: Vec::new(),
                    #[cfg(feature = "diagnostics")]
                    exact_members: Vec::new(),
                });
                self.refreshes.len() - 1
            }
        };
        &mut self.refreshes[at]
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: Ask) {
        let end = address + len;
        let r = self.entry(shadow);
        (r.from, r.to) = (r.from.min(address), r.to.max(end));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// A range of `shadow`'s copy to bring up to date exactly
    /// (`Step::Exact`).
    fn add_exact(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, ask: Ask) {
        let r = self.entry(shadow);
        r.exact.push((address, address + len));
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            r.exact_members.push((address, len, ask));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ask;
    }

    /// Whether a refresh of `shadow`'s copy is gathered.
    fn has(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.index.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let gathered = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.shadow) as usize, at);
        }
        Self::update(gathered);
    }

    /// Brings what was gathered for a copy up to date, timed.
    fn update(gathered: Gathered) {
        let Gathered { shadow, from, to, .. } = &gathered;
        // (Plain refreshes there were: `from` is their lowest address.)
        if from <= to {
            // Why it asks (`crate::askwhy`).
            #[cfg(feature = "diagnostics")]
            let why = !gathered.members.is_empty();
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::begin();
            }
            let started = std::time::Instant::now();
            let copied = shadow.update(*from, to - from);
            let us = started.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            if why {
                crate::askwhy::end(shadow, *from, *to, &gathered.members, crate::askwhy::Unit::Update);
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(*from, to - from, us, 0);
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        if !gathered.exact.is_empty() {
            let started = std::time::Instant::now();
            let (ranges, copied, busy) = shadow.take_exact(&gathered.exact);
            let us = started.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            crate::rootsize::taken_exact(ranges, copied as u64, busy as u64, us);
            #[cfg(not(feature = "diagnostics"))]
            let _ = (ranges, busy);
            #[cfg(feature = "diagnostics")]
            if !gathered.exact_members.is_empty() {
                let low = gathered.exact.iter().map(|r| r.0).min().unwrap_or(0);
                let high = gathered.exact.iter().map(|r| r.1).max().unwrap_or(0);
                crate::askwhy::end(shadow, low, high, &gathered.exact_members, crate::askwhy::Unit::Exact);
            }
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first.
    fn title_written(&mut self) {
        self.flush();
    }

    fn flush(&mut self) {
        let _zone = larp_tracy::zone!("flush: refreshes");
        self.index.clear();
        let _phase = crate::vmcalls::enter(if self.refreshes.len() >= WIDE_FROM {
            crate::vmcalls::Phase::RefreshWide
        } else {
            crate::vmcalls::Phase::RefreshSmall
        });
        // One write-watch asking for the copies that lie close together,
        // not one per copy (skipped when `ask_once` already covers the submission).
        let ahead = self.refreshes.len() > 1 && !crate::watch::kept();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.from <= r.to && !r.shadow.unwatched())
                .map(|r| (r.from, r.to))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if self.refreshes.len() >= WIDE_FROM {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            // Diagnostics ([`WIDE_REFRESH`]): each job's time, the longest,
            // and the submitting thread's own share.
            let me = std::thread::current().id();
            let times = std::sync::Arc::new([const { std::sync::atomic::AtomicU64::new(0) }; 3]);
            let n = self.refreshes.len() as u64;
            let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                .refreshes
                .drain(..)
                .map(|gathered| {
                    let times = times.clone();
                    Box::new(move || {
                        let at = std::time::Instant::now();
                        Self::update(gathered);
                        let us = at.elapsed().as_micros() as u64;
                        times[0].fetch_add(us, Ordering::Relaxed);
                        times[1].fetch_max(us, Ordering::Relaxed);
                        if std::thread::current().id() == me {
                            times[2].fetch_add(us, Ordering::Relaxed);
                        }
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(jobs);
            let wall = started.elapsed().as_micros() as u64;
            for (i, v) in [1, wall, n, times[0].load(Ordering::Relaxed), times[1].load(Ordering::Relaxed), times[2].load(Ordering::Relaxed)]
                .into_iter()
                .enumerate()
            {
                WIDE_REFRESH[i].fetch_add(v, Ordering::Relaxed);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for gathered in self.refreshes.drain(..) {
                Self::update(gathered);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _zone = larp_tracy::zone_fine!("copy of title memory");
    // A title copy to or from a piece's address (`crate::pieces`) is made
    // on the card (`crate::list` `copy_owned`); here it is refused.
    if title_dst && (crate::pieces::holds(dst as u64, len as u64) || crate::pieces::holds(src as u64, len as u64)) {
        crate::pieces::refused(crate::pieces::Refused::TitleCopy, dst as u64, len as u64);
        return;
    }
    // Into a live piece's system copy: the piece does not see it (counted).
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::pieces::ours(dst as usize, len, crate::pieces::Ours::TitleCopy);
    }
    // A source in a buffer the GPU owns (`crate::wcheap`): its bytes there
    // are not the GPU's; counted by reader.
    if crate::regions::touches_taken(src as usize, len) {
        crate::regions::stale_read(src as usize, len, std::panic::Location::caller());
    }
    if len == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, len);
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::regions::into(dst as usize, len);
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (one run: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // The kernel writes the destination: it must not be guarded. Its
    // consumers are told when this is dropped, at the function's end,
    // whichever way below the bytes went in.
    let _written = title_dst.then(|| {
        // A title copy carried out in title memory: buffer objects of
        // `crate::bufobj`'s class there leave it.
        crate::bufobj::layer_writes(dst as usize, len);
        crate::watch::writing(dst as usize, len)
    });
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // Into title memory: through the kernel (its protection is the
    // title's, or ours just given back; `crate::safecopy` reads in place
    // only into memory of ours).
    let whole = read_to(src, dst, len, !title_dst);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, !title_dst);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    let _zone = larp_tracy::zone!("read around unmapped pages");
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, true);
            break;
        }
        // Diagnostics: a guard page in a copy's range (a thread's stack
        // beside title memory), said once per region.
        #[cfg(feature = "diagnostics")]
        if info.State == MEM_COMMIT && info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0 {
            static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if said.len() < 64 && !said.contains(&(info.AllocationBase as usize)) {
                said.push(info.AllocationBase as usize);
                tracing::debug!(
                    copy = format_args!("{:#x}+{:#x}", src as usize, len),
                    region = format_args!("{:#x}+{:#x}", info.BaseAddress as usize, info.RegionSize),
                    allocation = format_args!("{:#x}", info.AllocationBase as usize),
                    "title memory copies: a copy spans a guard page, read as zeros (said once per region, the first 64)"
                );
            }
        }
        // A guard page (a thread's stack beside title memory)
        // holds nothing of the title's GPU data: zeros, without touching it
        // (reading it takes the guard off, or overflows a stack). Two runs
        // found copies of title memory reaching ten guard pages at
        // the bottom of thread stacks (a window at 0, windows in the low
        // heaps), each read through the kernel.
        let guard = info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0;
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guard {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, true);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read_to(at as *const u8, to, n, in_place) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read_to(at as *const u8, to, n, in_place) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// The flights in `line`, oldest first.
fn flights_of(line: &Line) -> Vec<&Flight> {
    line.line
        .iter()
        .filter_map(|l| match l {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .collect()
}

/// Says `flights` (oldest first, the order they land in; each host queue
/// runs its own in that order): their numbers, then each one's lists in
/// the order they run, each with its
/// pipelines (the title's programs it binds, and of the layer's own passes
/// the host ray-tracing builds and position copies) and, for the
/// first `noted` flights in a diagnostics build, the commands it noted
/// (`LARP_D3D12_DRED`). `what` heads every line; `error` says them as
/// errors, else as warnings.
fn say_flights(flights: &[&Flight], what: &str, noted: usize, error: bool) {
    macro_rules! say {
        ($($t:tt)*) => {
            if error { tracing::error!($($t)*) } else { tracing::warn!($($t)*) }
        };
    }
    let numbers: Vec<u64> = flights.iter().map(|f| f.number).collect();
    say!("{what}: {} flights, oldest first (the order they land in): submissions {numbers:?}", flights.len());
    for (i, f) in flights.iter().enumerate() {
        #[cfg(not(feature = "diagnostics"))]
        let _ = (i, noted);
        for (k, &n) in f.order.iter().enumerate() {
            let Some(list) = f.lists.get(n).map(crate::list::Detached::host) else { continue };
            let pipelines = list.pipeline_names();
            #[cfg(feature = "diagnostics")]
            let notes = list.notes.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            let count = format!("{} commands noted, ", notes.len());
            #[cfg(not(feature = "diagnostics"))]
            let count = "";
            say!(
                "{what}, submission {} ({} queue, fence {}), list {n} ({} of {} as they run): {count}pipelines {pipelines:?}",
                f.number,
                crate::queues::name(f.queue),
                f.fence,
                k + 1,
                f.order.len()
            );
            #[cfg(feature = "diagnostics")]
            if i < noted {
                for note in notes.iter().take(400) {
                    say!("{what}, submission {}, list {n} command: {}", f.number, note.0.chars().take(6000).collect::<String>());
                }
            }
        }
    }
}

/// Diagnostics: the flights the card has not finished, as the line holds
/// them now, each with its lists' pipelines and host queue, and the first
/// one's noted commands (each host queue runs its flights in order, so the
/// card stands in that one or in the first of the other queue's). Said
/// when a wait for the card does not end ([`wait_card`]).
#[cfg(feature = "diagnostics")]
fn unfinished_flights() {
    let line = line();
    let flights = flights_of(&line);
    if flights.is_empty() {
        tracing::warn!("unfinished: no flight in the line");
        return;
    }
    say_flights(&flights, "unfinished", 1, false);
}

/// Diagnostics: the rest of a wait for the card that already took long, in
/// 1 s slices; a removed host device ends the run here. With vkd3d-proton's
/// fault report or breadcrumbs on (`VKD3D_CONFIG=fault`, `breadcrumbs`) a
/// removed device's fences stay where they were (its `command.c`,
/// `d3d12_device_removed_unblocks_fences`), so the wait would never end.
#[cfg(feature = "diagnostics")]
fn wait_long(event: HANDLE, what: &str) {
    loop {
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 1000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        // SAFETY: a plain query.
        if let Some(host) = host()
            && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        {
            fail(format_args!("host GPU device removed while {what} waited for the card"));
        }
    }
}

/// Persistent work-stealing pool for parallelizing large `texture_drain`
/// mirror batches (`drained.mirrors`, `due` >= 128 unique descriptor handles)
/// on the submit thread without per-call thread spawning.
fn run_parallel_handles(handles: &[u64], func: fn(u64)) {
    use std::sync::atomic::AtomicUsize;
    struct Job {
        ptr: *const u64,
        len: usize,
        func: fn(u64),
        next: AtomicUsize,
    }
    // SAFETY: `handles` stays valid until `active_helpers == 0`.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    struct Dispatch {
        epoch: u64,
        tickets: usize,
    }

    struct Shared {
        dispatch: Mutex<Dispatch>,
        work_cv: std::sync::Condvar,
        done_lock: Mutex<()>,
        done_cv: std::sync::Condvar,
        active_helpers: AtomicUsize,
        job: std::cell::UnsafeCell<Job>,
    }
    // SAFETY: `job` is written only under `dispatch` while `active_helpers == 0`.
    unsafe impl Send for Shared {}
    unsafe impl Sync for Shared {}

    struct Pool {
        run_lock: Mutex<()>,
        helpers: usize,
        shared: &'static Shared,
    }

    fn noop(_: u64) {}

    fn drain_chunks(job: &Job) {
        const CHUNK: usize = 32;
        let _retire_batch = crate::descriptor::host::batch_retire_guard();
        let len = job.len;
        let f = job.func;
        loop {
            let start = job.next.fetch_add(CHUNK, Ordering::Relaxed);
            if start >= len {
                break;
            }
            let end = (start + CHUNK).min(len);
            for k in start..end {
                // SAFETY: `k < len` and `ptr` is valid until all helpers finish.
                let h = unsafe { *job.ptr.add(k) };
                f(h);
            }
        }
    }

    static POOL: OnceLock<Pool> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        // Scale helpers up to half the logical threads (capped at 6, so caller + helpers <= 7)
        // and boost priority to `frame_thread()` so submit-thread mirror bursts finish quickly
        // without oversubscribing recording cores or stalling on OS-preempted helpers.
        let helpers = (logical / 2).clamp(2, 6);
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            dispatch: Mutex::new(Dispatch { epoch: 0, tickets: 0 }),
            work_cv: std::sync::Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: std::sync::Condvar::new(),
            active_helpers: AtomicUsize::new(0),
            job: std::cell::UnsafeCell::new(Job {
                ptr: std::ptr::null(),
                len: 0,
                func: noop,
                next: AtomicUsize::new(0),
            }),
        }));
        let mut spawned = 0usize;
        for i in 0..helpers {
            if std::thread::Builder::new()
                .name(format!("larp-drain-mirror-{i}"))
                .spawn(move || {
                    frame_thread();
                    let mut seen = 0u64;
                    loop {
                        {
                            let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                            while g.epoch == seen || g.tickets == 0 {
                                g = shared.work_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            seen = g.epoch;
                            g.tickets -= 1;
                        }
                        // SAFETY: synchronized via `dispatch`; caller waits for `active_helpers == 0`.
                        let job = unsafe { &*shared.job.get() };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drain_chunks(job)));
                        if shared.active_helpers.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let _done = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                            shared.done_cv.notify_one();
                        }
                    }
                })
                .is_ok()
            {
                spawned += 1;
            }
        }
        Pool { run_lock: Mutex::new(()), helpers: spawned, shared }
    });

    let wake_helpers = if handles.len() >= 256 {
        (handles.len() / 256).saturating_sub(1).clamp(1, pool.helpers)
    } else {
        0
    };
    if wake_helpers == 0 {
        let _retire_batch = (handles.len() >= 8).then(crate::descriptor::host::batch_retire_guard);
        for &h in handles {
            func(h);
        }
        return;
    }
    let _run = pool.run_lock.lock().unwrap_or_else(|e| e.into_inner());
    let shared = pool.shared;
    {
        let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `active_helpers == 0` under `run_lock` + `dispatch`.
        unsafe {
            *shared.job.get() = Job {
                ptr: handles.as_ptr(),
                len: handles.len(),
                func,
                next: AtomicUsize::new(0),
            };
        }
        shared.active_helpers.store(wake_helpers, Ordering::Release);
        g.epoch = g.epoch.wrapping_add(1);
        g.tickets = wake_helpers;
        for _ in 0..wake_helpers {
            shared.work_cv.notify_one();
        }
    }
    struct WaitDone(&'static Shared);
    impl Drop for WaitDone {
        fn drop(&mut self) {
            if self.0.active_helpers.load(Ordering::Acquire) != 0 {
                let mut done = self.0.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.0.active_helpers.load(Ordering::Acquire) != 0 {
                    done = self.0.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
                }
            }
            let mut g = self.0.dispatch.lock().unwrap_or_else(|e| e.into_inner());
            g.tickets = 0;
            // SAFETY: all woken helpers done; clear raw pointer.
            unsafe {
                let job = &mut *self.0.job.get();
                job.ptr = std::ptr::null();
                job.len = 0;
            }
        }
    }
    let _wait = WaitDone(shared);
    // SAFETY: valid until `_wait` drops.
    let job = unsafe { &*shared.job.get() };
    drain_chunks(job);
}

/// Waits for `event`, which the card sets at a fence value. With the
/// debugging aids, a wait of more than 10 s is said (once per wait, and
/// again when it ends): a title that stops making frames with no other
/// line then shows whether the card is what it waits for (a shader that
/// does not end, a fence nothing signals) or not; a removed device found
/// after that ends the run ([`wait_long`]).
fn wait_card(event: HANDLE, what: &'static str) {
    let _noted = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    #[cfg(feature = "diagnostics")]
    {
        let started = std::time::Instant::now();
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 10_000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        tracing::warn!(what, "card wait: not ended after 10 s");
        unfinished_flights();
        wait_long(event, what);
        tracing::warn!(what, ms = started.elapsed().as_millis() as u64, "card wait: ended after all");
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        cardwait::wait(event, what);
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    // In a buffer the GPU owns (`crate::wcheap`): counted by reader.
    if crate::regions::touches_taken(src as usize, dst.len()) {
        crate::regions::stale_read(src as usize, dst.len(), std::panic::Location::caller());
    }
    read_title(src, dst)
}

/// [`read_into`] with no count of reads inside buffers the GPU owns: for
/// the one reader that is meant to read them, the upload of a taken
/// buffer's bytes to its copy on the card (`crate::shadow`).
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, dst.len());
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Fast-path [`read_title`] for caller-verified non-stack title allocations
/// (e.g. `texevents::video_written` / `tex_unlock` texture planes): tries the
/// leaf AVX2 VEH-protected copy directly without taking `watch` locks or
/// falling back to `ReadProcessMemory` when the allocation lies outside
/// `regions::COMMITTED` and `pager` (e.g. Bink video buffers), falling back to
/// [`read_title`] only if a page faults.
pub(crate) fn read_title_known(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, dst.len());
    let ok = crate::vmcalls::timed(
        || crate::safecopy::copy_known(src, dst.as_mut_ptr(), dst.len()),
        |_| crate::vmcalls::Vm::ReadInPlace,
    );
    if ok {
        return true;
    }
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_to(src, dst, len, true)
}

/// [`read`]; in place ([`crate::safecopy`]) only with `in_place` (the
/// destination is memory of ours) and where the source is known readable.
fn read_to(src: *const u8, dst: *mut u8, len: usize, in_place: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // In place, with no call into the system (`crate::safecopy`), where
    // the source is known readable; else the kernel, as before.
    if in_place && crate::safecopy::read(src, dst, len) {
        return true;
    }
    if !in_place {
        crate::safecopy::not_in_place(0, len);
        crate::safecopy::step_read(crate::safecopy::how::TITLE_DST);
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    // (timed with `crate::vmcalls` in diagnostics builds)
    crate::vmcalls::timed(
        || unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) },
        |_| crate::vmcalls::Vm::Read,
    ) != 0
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether we run under Wine (ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone. Returns whether every byte
/// was written.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // Under Wine, writes into our own process (`NtWriteVirtualMemory`,
    // `WriteProcessMemory`) are wineserver requests, thousands a second
    // in gameplay behind one busy server thread; a read of our own process
    // is copied in place, and checks that its destination is writable
    // first. So there the write is a read from the host copy into the
    // title page.
    let wine = on_wine();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if wine {
            // SAFETY: the source is our mapped host copy; Wine checks the
            // destination before it copies.
            return unsafe {
                ReadProcessMemory(GetCurrentProcess(), from.cast(), at as _, n, &mut done) != 0
            };
        }
        // Elsewhere with the kernel's own call (`NtWriteVirtualMemory`) and
        // not `WriteProcessMemory`, which first asks what the pages are (as
        // `VirtualQuery` does: about 2 ms a call in the title's big pools,
        // see [`copy_mapped`]): putting back what shaders wrote cost
        // 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their
        // size.
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination and writes nothing it cannot (the caller opened its
        // guards: `crate::watch::writing`).
        unsafe { NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0 }
    };
    // (timed with `crate::vmcalls` in diagnostics builds)
    let write = |at: usize, n: usize| crate::vmcalls::timed(|| write(at, n), |_| crate::vmcalls::Vm::Write);
    if len == 0 || write(dst as usize, len) {
        return true;
    }
    let mut all = true;
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if !write(at, n) {
                    all = false;
                    crate::shadow::race(7, || format!("our write into title memory at {at:#x}+{n:#x} failed"));
                }
            });
        }
    });
    all
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The 1x1 mid-grey stand-in texture for plain 2D SRVs waiting on upload.
    pub(crate) fn neutral_texture(&self) -> Option<&ID3D12Resource> {
        if let Some(tex) = self.neutral.get() {
            return Some(tex);
        }
        let _guard = self.neutral_init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tex) = self.neutral.get() {
            return Some(tex);
        }
        match make_neutral_texture(&self.device, &self.queues[crate::queues::GRAPHICS]) {
            Ok(tex) => {
                let _ = self.neutral.set(tex);
                self.neutral.get()
            }
            Err(_) => None,
        }
    }

    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn signal_graphics(&self, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // SAFETY: live host graphics queue and caller's fence.
        unsafe { self.queues[crate::queues::GRAPHICS].Signal(fence, value) }
    }

    pub(crate) fn read_back_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        // A piece of a heap of ours (`crate::heaps`): a copy fills what is
        // read from it.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::ReadBack,
            pool,
            size,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            note_buffer("read-back", &buffer, size);
            return Some(buffer);
        }
        crate::made::at("read-back buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("read-back", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no read-back buffer");
                None
            }
        }
    }

    /// A buffer in the upload heap, mapped for writing, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn upload_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        // A piece of a heap of ours (`crate::heaps`): the CPU fills what it
        // sends, so what the piece held before does not matter.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Upload,
            pool,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live upload buffer, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                note_buffer("upload", &buffer, size);
                return Some((buffer, data.cast()));
            }
        }
        crate::made::at("upload buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("upload", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 3;

/// The swap chain's back buffers: [`BUFFERS`], or more where Streamline's
/// frame generation (`crate::slfg::buffers` or Skodar `crate::dlssfg::swap_chain_buffers`) owns it.
fn buffers() -> u32 {
    if crate::slfg::ready() {
        crate::slfg::buffers()
    } else {
        crate::dlssfg::swap_chain_buffers(BUFFERS)
    }
}

pub(crate) fn swap_chain_buffer_count() -> u32 {
    buffers()
}

/// Whether the swap chain was made to present without waiting for the
/// screen's refresh and with tearing allowed (the system says it can:
/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING`). A present that names it goes to the
/// screen when it is made, which a screen of variable refresh follows
/// (G-SYNC, FreeSync); one that does not is held to the fixed refresh, in a
/// window as on the whole screen. Set where the swap chain is made.
static TEARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The swap chain's flags, at its making and at every resize (which must
/// name them again).
fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// The flags of a present at interval 0 ([`TEARING`]).
pub(crate) fn present_flags() -> DXGI_PRESENT {
    if TEARING.load(Ordering::Relaxed) { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) }
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
}

/// The profiler's plots (`larp_tracy`), at each present: the frame's
/// time and its share of counters, some of which the lines below take
/// every second (`Second`) or every five (`Lines`, diagnostics builds).
/// Each is read at every present and the difference plotted; a counter
/// taken by a line counts from 0 again.
struct Plots {
    at: Option<std::time::Instant>,
    last: [u64; PLOTTED],
}

/// [`Plots::read`]'s figures, and those of them the one-second lines take.
const PLOTTED: usize = 17;
const TAKEN_EACH_SECOND: [usize; 7] = [2, 4, 5, 6, 7, 8, 9];
#[cfg(feature = "diagnostics")]
const TAKEN_BY_LINES: [usize; 7] = [10, 11, 12, 13, 14, 15, 16];

impl Plots {
    fn new() -> Plots {
        Plots { at: None, last: Plots::read() }
    }

    fn read() -> [u64; PLOTTED] {
        let mut v = [0; PLOTTED];
        if !larp_tracy::ON {
            return v;
        }
        v[0] = crate::draw::drawn();
        v[1] = crate::draw::dispatched();
        v[2] = crate::draw::dropped_now();
        v[3] = STARTED.load(Ordering::Relaxed);
        v[4] = SUBMISSION_US[0].load(Ordering::Relaxed);
        v[5] = SUBMISSION_US[1].load(Ordering::Relaxed);
        for i in 0..2 {
            v[6 + i] = PREPARING[i].load(Ordering::Relaxed);
        }
        v[8] = COPY_BACK[0].load(Ordering::Relaxed);
        v[9] = COPY_BACK[1].load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, count};
            for (i, c) in [C::Copies, C::CopyBytes, C::Refreshes, C::RefreshBytes, C::RecordCalls, C::RecordNs, C::WatchUs]
                .into_iter()
                .enumerate()
            {
                v[10 + i] = count(c);
            }
        }
        v
    }

    /// A frame was presented: its plots.
    fn frame(&mut self) {
        if !larp_tracy::ON {
            return;
        }
        let now = Plots::read();
        let d: [f64; PLOTTED] = std::array::from_fn(|i| now[i].saturating_sub(self.last[i]) as f64);
        self.last = now;
        let at = std::time::Instant::now();
        if let Some(before) = self.at.replace(at) {
            larp_tracy::plot!("frame ms", (at - before).as_secs_f64() * 1e3);
        }
        larp_tracy::plot!("draws", d[0]);
        larp_tracy::plot!("dispatches", d[1]);
        larp_tracy::plot!("draws dropped", d[2]);
        larp_tracy::plot!("pipelines being made", crate::pipeline::making() as f64);
        larp_tracy::plot!("submissions", d[3]);
        larp_tracy::plot!("submissions: preparing ms", d[4] / 1e3);
        larp_tracy::plot!("submissions: waiting for the card ms", d[5] / 1e3);
        larp_tracy::plot!("copies ms", d[6] / 1e3);
        larp_tracy::plot!("copies MB", d[7] / 1e6);
        larp_tracy::plot!("copying back ms", d[8] / 1e3);
        larp_tracy::plot!("copying back MB", d[9] / 1e6);
        #[cfg(feature = "diagnostics")]
        {
            larp_tracy::plot!("title copies", d[10]);
            larp_tracy::plot!("title copies MB", d[11] / 1e6);
            larp_tracy::plot!("refreshes", d[12]);
            larp_tracy::plot!("refreshes MB", d[13] / 1e6);
            larp_tracy::plot!("list calls", d[14]);
            larp_tracy::plot!("list calls ms", d[15] / 1e6);
            larp_tracy::plot!("write-watch askings ms", d[16] / 1e3);
        }
    }

    /// The counters `which` were taken (set to 0) by a line.
    fn taken(&mut self, which: &[usize]) {
        for &i in which {
            self.last[i] = 0;
        }
    }
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    logged_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// When the frame before was presented, and the times between
    /// presents since the last logged line, in microseconds
    /// ([`Meter::intervals_line`]).
    presented: Option<std::time::Instant>,
    intervals: Vec<u32>,
    samples: Vec<(u64, u32, u64)>,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
    plots: Plots,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            logged_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            presented: None,
            intervals: Vec::new(),
            samples: Vec::new(),
            caption: None,
            plots: Plots::new(),
        }
    }

    /// The line of the times between the title's presents since the last
    /// such line, each taken where the present call returned: how even
    /// the frames reach the screen, which the frame line's average does
    /// not say. The title moves its world by the time its frame before took,
    /// so what shows as uneven motion is the change from
    /// one time to the next.
    fn intervals_line(&mut self) {
        let mut samples = std::mem::take(&mut self.samples);
        crate::hitch::report_intervals(&samples);
        samples.clear();
        self.samples = samples;
        let mut times = std::mem::take(&mut self.intervals);
        if times.len() >= 2 {
            let mut steps: Vec<u32> = times.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
            times.sort_unstable();
            steps.sort_unstable();
            let at = |sorted: &[u32], share: f64| {
                f64::from(sorted[((sorted.len() - 1) as f64 * share).round() as usize]) / 1e3
            };
            tracing::info!(
                "times between presents over {} frames: shortest {:.1} ms, median {:.1}, 95th percentile {:.1}, 99th \
                 {:.1}, longest {:.1}; change from one to the next: median {:.1} ms, 95th percentile {:.1}, largest {:.1}",
                times.len(),
                at(&times, 0.0),
                at(&times, 0.5),
                at(&times, 0.95),
                at(&times, 0.99),
                at(&times, 1.0),
                at(&steps, 0.5),
                at(&steps, 0.95),
                at(&steps, 1.0),
            );
        }
        times.clear();
        self.intervals = times;
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        let now = std::time::Instant::now();
        if let Some(before) = self.presented.replace(now) {
            let dt_us = (now - before).as_micros().min(u128::from(u32::MAX)) as u32;
            self.intervals.push(dt_us);
            let (t_ms, draws_delta) = crate::hitch::frame_end(dt_us);
            crate::queue::ahead::note_frame_draws(draws_delta);
            self.samples.push((t_ms, dt_us, draws_delta));
        }
        #[cfg(feature = "diagnostics")]
        tracing::trace!(target: "larp_gpu::frame", token = crate::frame::current(), "present: counted");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        self.logged_frames += 1;
        self.plots.frame();
        crate::overlay::perf::frame();
        crate::cardzones::frame();
        crate::profile::frame();
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb] = [0, 1].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        self.plots.taken(&TAKEN_EACH_SECOND);
        let indirect = crate::list::take_indirect() as f64 / frames;
        let debug_on = tracing::enabled!(tracing::Level::DEBUG);
        if debug_on {
            let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
            let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
            let [spent, full] = [0, 1].map(|i| BUDGET_SPENT[i].swap(0, Ordering::Relaxed));
            tracing::debug!(
                "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame \
                 by records clamped for their own draw (alone or replayed); the most of a list's indirect budget one run spent {:.2}%, \
                 {full} runs spent all of it (their later records ran empty)",
                spent as f64 * 100.0 / f64::from(1u32 << 27),
            );
            {
                let n = CLAMP_NOTES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::debug!(
                    "indirect records the clamp bounded per frame: for their own execution {:.1}, the counts of {:.2} of them \
                     changed (bounds or budget)",
                    n[1],
                    n[0],
                );
            }
            {
                let m = |i: usize| crate::shadow::MAPPED[i].load(Ordering::Relaxed);
                let c = |i: usize| SCRATCH_ON_CARD[i].load(Ordering::Relaxed);
                tracing::debug!(
                    "buffers in the card's memory that the CPU maps (GPU upload heaps), since the start: windows outside buffers \
                     {} MB alive ({} made, {} left in the PC's memory for room), {} declarations of \
                     shader writes to them (the CPU reads those over the bus); list scratch {} chunks {} MB",
                    m(0) >> 20,
                    m(1),
                    m(2),
                    m(3),
                    c(0),
                    c(1) >> 20
                );
                let r = crate::shadow::MAPPED_READ.each_ref().map(|r| r.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
                tracing::debug!(
                    "  read by the CPU from copies mapped in the card's memory (write-combined, over the bus; each megabyte \
                     costs some tens of milliseconds), MB per frame: snapshots of declared ranges {:.3}, the compare after \
                     the card {:.3}, the landing's merges {:.3}, diagnostics {:.3}",
                    r[0],
                    r[1],
                    r[3],
                    r[4],
                );
            }
            {
                let r = crate::shadow::RACE.each_ref().map(|r| r.swap(0, Ordering::Relaxed));
                tracing::debug!(
                    "  shader-written bytes at risk since the last line (each kind warned the first 8 times): declared ranges \
                     released while a flight in the air still declared them {} (diagnostics builds), released twice by one \
                     landing {}, snapshots given back with parts not yet taken {}, compares or merges that \
                     found no snapshot {}, merges left with title memory not there {}; snapshot parts taken {}; \
                     4 KiB pieces of our writes into title memory that failed {}",
                    r[0],
                    r[1],
                    r[2],
                    r[4],
                    r[5],
                    r[6],
                    r[7],
                );
            }
            late_line(frames);
            #[cfg(feature = "diagnostics")]
            crate::queues::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::safecopy::steps_line(frames);
            #[cfg(feature = "diagnostics")]
            crate::fillclose::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::constcheck::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::passrec::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::descriptor::stage::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::list::dispatch_x_line(frames);
            #[cfg(feature = "diagnostics")]
            crate::skinstat::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::line(frames);
        }
        crate::overlay::perf::second(card_clock_line(frames, ms, [cpu, gpu]), copy_mb, cpu);
        crate::drivercache::second();
        crate::pipeline::pressure_pass();
        crate::rt::second();
        if debug_on {
            crate::hostmem::second();
            crate::heapfeed::line(frames);
            copy_line(frames);
            presents_ahead_line();
            crate::shadow::back_line(frames);
            {
                let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if passes + compares > 0.0 {
                    tracing::debug!(
                        "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                         ranges were sent up, {compares:.0} compare passes"
                    );
                }
            }
            {
                #[cfg(feature = "diagnostics")]
                crate::texture::unfed_line(frames);
                let [changes, waiting, under_way] = [0, 1, 2].map(|i| {
                    crate::watch::REMAPS[i].swap(0, Ordering::Relaxed) as f64 / [1.0, 1e3, 1e3][i] / frames
                });
                if changes > 0.0 {
                    let [maps, mapped, unmaps, unmapped, cuts, again, faults, late, section, place, singly, joined] =
                        crate::watch::VIEW_CALLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::debug!(
                        "changes of title memory's mapping per frame: {changes:.0}, {waiting:.1} ms of them waiting for reads in place, \
                         {under_way:.1} ms under way (each holds the bytes it changes); views mapped {maps:.1} showing {mapped:.1} \
                         pages, taken away {unmaps:.1} showing {unmapped:.1} pages, of them {cuts:.1} for a part only ({again:.1} \
                         pages mapped again) and {joined:.1} to be mapped again as part of a longer view; views that \
                         ended short of the pages asked for: {section:.1} at a page of another section, {place:.1} at a page not at the next place of the section, {singly:.1} pages \
                         mapped one by one over placeholders that would not join; title threads' faults in such a gap: \
                         {faults:.2} waited out, {late:.2} that found the address mapped again; views alive now {}",
                        crate::watch::VIEWS_ALIVE.load(Ordering::Relaxed)
                    );
                }
                // The layer's allocator makes no such changes: its own line.
                crate::pager::line(frames);
                crate::mips::line(frames);
                crate::slotfree::line(frames);
                #[cfg(feature = "diagnostics")]
                crate::shows::line();
                #[cfg(feature = "diagnostics")]
                crate::tableslots::line(frames);
            }
        }
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            let frames_5s = std::mem::take(&mut self.logged_frames).max(1) as f64;
            self.intervals_line();
            if debug_on {
                // Passes over the heap's buffer views for shaders that pick them by index.
                let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames_5s;
                let picked_ms =
                    crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames_5s;
                let [picked_views, picked_copies] =
                    [0, 1].map(|i| crate::draw::HEAP_PASS_VIEWS[i].swap(0, Ordering::Relaxed) as f64 / frames_5s);
                // Copies between depth textures and their colour twins, each way.
                let [twin_to_depth, twin_to_colour] =
                    [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames_5s);
                // Depth planes drawn from their twins.
                let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames_5s;
                // Copies in the card's memory (`crate::shadow::cards`).
                let card = crate::shadow::card_stats();
                #[cfg(feature = "diagnostics")]
                let slow = crate::watch::slow_asks();
                crate::reflex::line();
                #[cfg(feature = "diagnostics")]
                crate::descriptor::makings_line();
                #[cfg(feature = "diagnostics")]
                tracing::debug!(
                    "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                    slow[0] as f64 / frames_5s,
                    slow[1] as f64 / 1e3 / frames_5s,
                    slow[2] as f64 / 1e3
                );
                {
                    use crate::shadow::SMALL;
                    let taken: [f64; 2] = std::array::from_fn(|i| SMALL[1 + i].swap(0, Ordering::Relaxed) as f64 / frames_5s);
                    let merge: [f64; 4] =
                        std::array::from_fn(|i| crate::shadow::MERGE_SETTLES[i].swap(0, Ordering::Relaxed) as f64 / frames_5s);
                    tracing::debug!(
                        "small title buffers' copies (under the least size of a copy in the card's memory) alive: {} in the \
                         PC's memory; per frame: {:.0} asked for in the card's memory, {:.0} in the PC's memory only; \
                         settles asked by the merge of title bytes under flights' writes, per frame, by why: not \
                         write-watched {:.2}, the journal could not say {:.2}, no snapshot {:.2}, too many changed runs for \
                         copies in the card's memory {:.2}",
                        SMALL[0].load(Ordering::Relaxed),
                        taken[0],
                        taken[1],
                        merge[0],
                        merge[1],
                        merge[2],
                        merge[3],
                    );
                }
                {
                    let per_frame = |i: usize| card[i] as f64 / frames_5s;
                    tracing::debug!(
                        "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                         {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                         ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                        card[7],
                        card[8] >> 20,
                        card[9] >> 20,
                        per_frame(0) / 1e6,
                        per_frame(1),
                        per_frame(2),
                        per_frame(3),
                        per_frame(4) / 1e6,
                        per_frame(5),
                        per_frame(6) / 1e3
                    );
                }
                crate::made::log(frames_5s);
                crate::allocators::log(frames_5s);
                {
                    let why = [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_PASS_WHY[i].swap(0, Ordering::Relaxed) as f64 / frames_5s);
                    let freed = [0, 1].map(|i| crate::descriptor::host::FREED_SLOTS[i].swap(0, Ordering::Relaxed) as f64 / frames_5s);
                    // The sweep is a diagnostics build's (`crate::draw`'s pass).
                    #[cfg(feature = "diagnostics")]
                    let sweep = {
                        let found = [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_SWEEP_FOUND[i].load(Ordering::Relaxed));
                        format!(
                            "{:.0} as the sweep's share; slots the sweep found changed that none of those had named, so far: {} \
                             whose view had ended, {} whose memory has no copy any more, {} with a copy where there was none, {} \
                             with another copy, {} reading another range of the same copy",
                            why[4], found[0], found[1], found[2], found[3], found[4],
                        )
                    };
                    #[cfg(not(feature = "diagnostics"))]
                    let sweep = "no sweep in this build";
                    tracing::debug!(
                        "buffer views picked by index, looked at per frame by what named them: {:.0} written, {:.0} whose \
                         view a release ended, {:.0} whose memory's host copies changed, {:.0} in a pass over all of them, \
                         {sweep}; view slots the title freed per frame: {:.0}, {:.0} of them holding a buffer view (named as \
                         written)",
                        why[0],
                        why[1],
                        why[2],
                        why[3],
                        freed[0],
                        freed[1],
                    );
                }
                tracing::debug!(
                    "heap buffer views picked by index per frame: {picked:.1} passes, {picked_ms:.1} ms, {picked_views:.0} \
                     buffer views looked at, {picked_copies:.0} host copies refreshed; texture slots written so far: {placed} \
                     placed, {objects} of objects; buffer views left null as the host would refuse them, so far: {refused}",
                    placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                    objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed),
                    refused = crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                );
                tracing::debug!(
                    "depth textures with unordered access, so far: {du0} made, bound as depth {du1} times, cleared as depth \
                     {du2} times, unordered views refused {du3} times; depth twins: {} alive, {} depth textures left without \
                     one; per frame: twin copies {twin_to_depth:.1} into depth textures and {twin_to_colour:.1} into twins, \
                     depth planes drawn from their twins {planes:.1}; depth planes not given back to a twin, so far: {}",
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                    du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                    du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                    du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                );
            }
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} ms preparing: copies {copy_ms:.1} ms {copy_mb:.1} MB; {gpu:.1} ms \
                 on the GPU; {back_ms:.1} ms copying back {back_mb:.1} MB), {draws:.0} draws/frame; dropped per frame: \
                 {dropped:.0} without a host pipeline ({making} being made), {indirect:.0} indirect executions",
                making = crate::pipeline::making(),
            );
            crate::cardzones::report();
            crate::shadow::memory_line();
            if let Some(report) = ON_EVERY_REPORT.get() {
                report();
            }
            #[cfg(feature = "diagnostics")]
            if debug_on {
                let drops = crate::pipeline::take_drops();
                crate::copystat::log(frames_5s);
                let reports = ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).clone();
                for report in reports {
                    report();
                }
                self.plots.taken(&TAKEN_BY_LINES);
                for (why, n) in drops.iter().take(40) {
                    tracing::debug!(
                        "draws dropped without a host pipeline: {:.1} a frame, {why}",
                        *n as f64 / frames_5s
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | ButterCreme (larp fork) {fps:.0} fps {ms:.1} ms (prep {cpu:.1} ms) {draws:.0} draws");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("larp-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `shown`, a title texture's host copy, as frame `frame` (saved
    /// if captures are on), with the planes `over` laid over it in their
    /// order (`crate::planes`), at the selected output size or, without an
    /// override, the size of the largest plane. The title has handed them to the display, which
    /// on the host is the common layout (`crate::barriers`): the copy and
    /// the draws read them there, bracketed like any of the layer's own at
    /// a submission if they are not. `None` if nothing was shown; else, in
    /// diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        shown: &crate::resource::HostTexture,
        over: &[(std::sync::Arc<crate::resource::HostTexture>, bool)],
        frame: u64,
    ) -> Option<bool> {
        let _zone = larp_tracy::zone!("present: copy and Present");
        let present_t0 = crate::hitch::enabled().then(std::time::Instant::now);
        let texture = &shown.texture;
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "present: a picture of this format cannot be presented");
            return None;
        };
        // The planes laid over the first, each with the format it is read
        // in: its own as the window has it, plus HDR & pre-strip `_SRGB` flags.
        let over: Vec<(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32, crate::planes::UiFlags)> = over
            .iter()
            .filter_map(|(plane, is_hdr)| {
                // SAFETY: a live resource.
                let of = unsafe { plane.texture.GetDesc() };
                // Capture `_SRGB` BEFORE `swap_format` strips it to `_UNORM`!
                let ui_was_srgb =
                    matches!(of.Format, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB);
                let Some(viewed) = swap_format(of.Format) else {
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::warn!(format = of.Format.0, "present: a plane of this format is not shown (said once)");
                    }
                    return None;
                };
                let ui_flags = crate::planes::UiFlags { is_hdr: *is_hdr, linear_premul: ui_was_srgb };
                Some((&**plane, viewed, of.Width as u32, of.Height, ui_flags))
            })
            .collect();
        let own = (desc.Width as u32, desc.Height);
        let (width, height) = crate::output_mode::for_planes(own, over.iter().map(|p| (p.2, p.3)));
        crate::overlay::perf::output(width, height);
        if larp_core::NATIVE_OUTPUT.get() == Some(&own) {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| println!("resolution     title presented a {}x{} primary plane", own.0, own.1));
        }
        // The first plane is copied where it has the picture's size and no
        // exposure adjustment is active; otherwise it is drawn through `planes`.
        let whole = own == (width, height)
            && !crate::planes::exposure_active()
            && crate::planes::aspect_viewport([width, height]).is_none();
        if !over.is_empty() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    first = ?own,
                    over = ?over.iter().map(|plane| (plane.2, plane.3)).collect::<Vec<_>>(),
                    picture = ?(width, height),
                    frame,
                    "present: the title presents more than one plane; the later ones are blended over the first"
                );
            }
        }
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "swap chain: not made");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            crate::dlssfg::before_resize();
            crate::slfg::resizing();
            presentq::idle(self);
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(buffers(), width, height, format, swap_chain_flags())
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    crate::hdr::apply_swap_chain(&p.swap_chain, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "swap chain: buffers made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain: not resized");
                    return None;
                }
            }
        }
        // Frame generation shows the frame itself, behind the frames it
        // generates before it, unless the frame is read back at once.
        let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
        let laid: Vec<crate::dlssfg::Over> = over.iter().map(|plane| (plane.0, plane.1, plane.4)).collect();
        // Streamline's or Intel XeFG's frame generation: the proxy swap chain
        // generates at our present; larp's own frame pacer stays out.
        let streamline = crate::slfg::live();
        let xefg_live = !streamline && crate::xefg::presents();
        if !streamline
            && !xefg_live
            && crate::dlssfg::present(self, &p.swap_chain, shown, &laid, [own.0, own.1], [width, height], format, read_now)
        {
            if let Some(t0) = present_t0 {
                crate::hitch::record_extra(crate::hitch::Extra::PresentTotal, t0.elapsed().as_micros() as u64, frame);
            }
            crate::watchdog::presented(frame);
            p.meter.frame(p.hwnd);
            return Some(false);
        }
        // When Streamline or XeFG owns frame generation, `dlssfg::present` was skipped;
        // still consume any HUD-less capture submitted for `shown` so it can be
        // tagged on `copy` (and never leaks to a later frame).
        let sl_hudless = if streamline || xefg_live { crate::hudless::presented(&shown.texture) } else { None };
        // `LARP_PRESENT_QUEUE=1`: order graphics queue behind previous present before
        // touching the next swap-chain back buffer or FG inputs.
        presentq::behind(self);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            presentq::back_buffer_written(self);
            // Sent ahead ([`late`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            let pq_live = presentq::present_live();
            let mut air = 0;
            let slot = if late() && !read_now {
                let finished = if pq_live {
                    presentq::completed_copy(self)
                } else {
                    FINISHED.load(Ordering::Acquire)
                };
                air = p.ahead.iter().filter(|(_, flown)| *flown > finished).count() as u64;
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.mark_gpu_work();
            let list = &copy.list;
            // Its card time under its own name; it goes with the
            // submission made of it below (`crate::cardzones::layer`).
            if !pq_live {
                crate::cardzones::layer(list, false, "layer: the present's copy");
            }
            let sl_valid_hwnd = streamline
                && p.swap_chain
                    .GetHwnd()
                    .ok()
                    .is_none_or(|hwnd| IsWindow(Some(hwnd)).as_bool());
            // Under HDR with a single UI overlay (and Streamline/XeFG not needing an
            // intermediate HUD-less back buffer), always use single-pass linear
            // compositing so SDR UI blends cleanly in linear light instead of
            // hardware PQ-space blending.
            let hdr_composite = !sl_valid_hwnd && !xefg_live && over.len() == 1 && crate::hdr::hdr_active();
            let sharpen_present = crate::dlss::upscaler() == crate::dlss::OWN && crate::sharpen::strength() > 0.0;
            let want_copy_first = whole && !hdr_composite;
            let reads = if want_copy_first && !sharpen_present {
                crate::barriers::ACCESS_COPY_SOURCE
            } else {
                crate::barriers::ACCESS_SHADER_RESOURCE
            };
            let (mut read, mut unread) = crate::barriers::bracket(shown, reads);
            for plane in &over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            // Native-TAAU (`upscaler = off`) sharpening runs on the scene plane
            // BEFORE HUD/UI overlay compositing so UI text stays untouched.
            let sharpened = if sharpen_present {
                let color_mode = if format == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_pq_active() {
                    crate::sharpen::ColorMode::PqHdr
                } else if format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                    crate::sharpen::ColorMode::LinearHdr
                } else {
                    crate::sharpen::ColorMode::Sdr
                };
                crate::sharpen::record_present(self, list, texture, format, color_mode)
            } else {
                None
            };
            let copy_first = want_copy_first && (!sharpen_present || sharpened.is_some());
            let scene_tex: &ID3D12Resource = sharpened.as_ref().unwrap_or(texture);
            // The picture: the first plane, then the others over it. With
            // planes drawn, a saved frame is read from the picture.
            let drawn = !copy_first || !over.is_empty();
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            };
            let mut composed = false;
            if copy_first {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyResource(&back, scene_tex);
            }
            if drawn {
                to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                composed = !copy_first
                    && !sl_valid_hwnd
                    && !xefg_live
                    && match &over[..] {
                        [(ui, viewed, _, _, ui_flags)] => crate::planes::record_composite(
                            self,
                            list,
                            &back,
                            [width, height],
                            format,
                            (scene_tex, format),
                            (&ui.texture, *viewed),
                            *ui_flags,
                        ),
                        _ => false,
                    };
                if !composed && !copy_first {
                    crate::planes::record(
                        self,
                        list,
                        &back,
                        [width, height],
                        format,
                        scene_tex,
                        format,
                        false,
                        crate::planes::UiFlags::default(),
                    );
                }
            }
            // Streamline: tag depth, motion vectors, and HUD-less colour right
            // on `copy` (`ONLY_VALID_NOW`) while `back` holds the scene before
            // separate UI planes (`over`) or our F9 panel are drawn over it.
            let sl_reflex_frame = if sl_valid_hwnd { crate::reflex::presenting() } else { 0 };
            let sl_tagged = if sl_valid_hwnd {
                // On single-plane presents where exposure, aspect letterboxing, or
                // window-size scaling applies, draw `sl_hudless` through `planes::record`
                // into a cached RT so Streamline's HUD-less colour matches `back`.
                let mut sl_hudless_matched: Option<ID3D12Resource> = None;
                let hudless_tag = if !over.is_empty() {
                    Some(crate::slfg::HudlessTag {
                        texture: &back,
                        state: state.0 as u32,
                        extent: [width, height],
                    })
                } else if let Some(h) = sl_hudless.as_ref() {
                    let d = h.GetDesc();
                    let needs_draw = d.Width as u32 != width
                        || d.Height != height
                        || crate::planes::exposure_active()
                        || crate::planes::aspect_viewport([width, height]).is_some();
                    if needs_draw
                        && let Some(matched) = crate::dlssfg::streamline_hudless_scratch([width, height], format)
                    {
                        list.ResourceBarrier(&[
                            transition(
                                h,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            ),
                            transition(
                                &matched,
                                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                            ),
                        ]);
                        let ok = crate::planes::record(
                            self,
                            list,
                            &matched,
                            [width, height],
                            format,
                            h,
                            d.Format,
                            false,
                            crate::planes::UiFlags::default(),
                        );
                        list.ResourceBarrier(&[
                            transition(
                                h,
                                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            ),
                            transition(
                                &matched,
                                D3D12_RESOURCE_STATE_RENDER_TARGET,
                                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                            ),
                        ]);
                        if ok {
                            sl_hudless_matched = Some(matched);
                        }
                    }
                    if let Some(m) = sl_hudless_matched.as_ref() {
                        Some(crate::slfg::HudlessTag {
                            texture: m,
                            state: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32,
                            extent: [width, height],
                        })
                    } else {
                        Some(crate::slfg::HudlessTag {
                            texture: h,
                            state: D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
                            extent: [d.Width as u32, d.Height],
                        })
                    }
                } else {
                    None
                };
                let (tagged, keep) = crate::slfg::tag_on_list(sl_reflex_frame, [width, height], list, hudless_tag);
                if let Some(keep) = keep {
                    copy.hold(keep);
                }
                if let Some(m) = sl_hudless_matched {
                    copy.hold(Box::new(m));
                }
                if let Some(h) = sl_hudless {
                    copy.hold(Box::new(h));
                }
                tagged
            } else if xefg_live {
                // Intel XeFG: tag depth, motion vectors, and HUD-less back buffer before UI planes.
                let mut xefg_hudless_matched: Option<ID3D12Resource> = None;
                let (h_tex, h_state) = if !over.is_empty() {
                    (&back, state)
                } else if let Some(h) = sl_hudless.as_ref() {
                    let d = h.GetDesc();
                    if (d.Width as u32 != width || d.Height != height)
                        && let Some(matched) = crate::dlssfg::streamline_hudless_scratch([width, height], format)
                    {
                        list.ResourceBarrier(&[
                            transition(h, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                            transition(&matched, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                        ]);
                        let ok = crate::planes::record(
                            self,
                            list,
                            &matched,
                            [width, height],
                            format,
                            h,
                            d.Format,
                            false,
                            crate::planes::UiFlags::default(),
                        );
                        list.ResourceBarrier(&[
                            transition(h, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST),
                            transition(&matched, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                        ]);
                        if ok {
                            xefg_hudless_matched = Some(matched);
                        }
                    }
                    if let Some(m) = xefg_hudless_matched.as_ref() {
                        (m, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
                    } else {
                        (h, D3D12_RESOURCE_STATE_COPY_DEST)
                    }
                } else {
                    (&back, state)
                };
                if let Some(keep) = crate::xefg::tag(list, h_tex, h_state, [width, height]) {
                    copy.hold(Box::new(keep));
                }
                if let Some(m) = xefg_hudless_matched {
                    copy.hold(Box::new(m));
                }
                if let Some(h) = sl_hudless {
                    copy.hold(Box::new(h));
                }
                false
            } else {
                false
            };
            if drawn && !composed {
                for plane in &over {
                    crate::planes::record(self, list, &back, [width, height], format, &plane.0.texture, plane.1, true, plane.4);
                }
            }
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if drawn {
                        to(&mut state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        crate::capture::read_back(&self.device, list, &back)
                    } else {
                        crate::capture::read_back(&self.device, list, scene_tex)
                    }
                })
                .flatten();
            let shot = crate::screenshot::take().and_then(|mode| {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                crate::screenshot::record(self, list, &back, format, mode)
            });
            if state != D3D12_RESOURCE_STATE_COPY_DEST {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
            }
            // The layer's panel over the frame, if one shows.
            let overlay =
                if crate::overlay::shown() { crate::overlay::record(self, list, &back, format, width, height) } else { None };
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
            // Diagnostics: rows for the pass recorder's flash detector.
            #[cfg(feature = "diagnostics")]
            let rows = crate::passrec::rows(list, texture, frame);
            crate::barriers::record_textures(list, &unread);
            if let Some(sharpened) = sharpened {
                list.ResourceBarrier(&[transition(
                    &sharpened,
                    crate::sharpen::PRESENT_OUT_AFTER,
                    D3D12_RESOURCE_STATE_COMMON,
                )]);
                copy.hold(Box::new(sharpened));
            }
            list.ResourceBarrier(&[transition(&back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)]);
            if !pq_live {
                crate::cardzones::layer_close(list);
            }
            if pq_live
                && let Some(panel) = overlay.as_ref()
            {
                copy.hold(Box::new(panel.clone()));
            }
            copy.close();
            let copy_t0 = crate::hitch::enabled().then(std::time::Instant::now);
            let flown = if pq_live {
                let sync_wait = slot.is_none();
                match presentq::execute_present_list(self, &copy.list, None, sync_wait) {
                    Ok(copy_val) => {
                        if let Some(i) = slot {
                            p.ahead[i].1 = copy_val;
                        }
                        0
                    }
                    Err(e) => fail(format_args!("present queue: back-buffer copy failed ({e})")),
                }
            } else {
                match slot {
                    Some(i) => {
                        let flown = if fast_present_submit() {
                            self.execute_present_copy(copy)
                        } else {
                            self.execute_own(copy)
                        };
                        p.ahead[i].1 = flown;
                        flown
                    }
                    None => {
                        self.execute(&[copy]);
                        0
                    }
                }
            };
            presentq::back_buffer_sent(self);
            presentq::handed(D3D12_RESOURCE_STATE_PRESENT);
            if let Some(t0) = copy_t0 {
                crate::hitch::record_extra(crate::hitch::Extra::PresentCopy, t0.elapsed().as_micros() as u64, frame);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::rows_sent(rows, flown);
            if let Some(panel) = overlay {
                // Until the list that copies from it has run.
                retire(panel);
            }
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            if let Some(shot) = shot {
                crate::screenshot::sent(self, shot);
            }
            {
                let _zone = larp_tracy::zone!("swap chain Present");
                crate::watchdog::mark(crate::watchdog::PRESENT, crate::watchdog::PRESENT_EXEC);
                let called = std::time::Instant::now();
                let sl_ok = if streamline {
                    // Guard against Streamline querying `getRefreshRate` on a
                    // destroyed window during shutdown.
                    let valid_hwnd = sl_valid_hwnd
                        && p.swap_chain
                            .GetHwnd()
                            .ok()
                            .is_none_or(|hwnd| IsWindow(Some(hwnd)).as_bool());
                    if valid_hwnd {
                        crate::slfg::before_present(sl_reflex_frame, [width, height], format, sl_tagged);
                        true
                    } else {
                        crate::slfg::window_closed();
                        false
                    }
                } else {
                    false
                };
                presentq::before_present(self);
                crate::framecap::pace(streamline || xefg_live, true);
                if xefg_live {
                    crate::xefg::before_present();
                }
                let result = p.swap_chain.Present(0, present_flags());
                presented(result);
                if xefg_live {
                    crate::xefg::after_present();
                }
                if sl_ok && result.is_ok() {
                    crate::slfg::after_present(&p.swap_chain);
                }
                // Skodar: what Streamline's swap chain made of the present.
                crate::dlssfg::skodar_presented(&p.swap_chain, result.is_ok());
                presentq::after_present(self);
                crate::watchdog::mark(crate::watchdog::PRESENT, crate::watchdog::IDLE);
                crate::watchdog::presented(frame);
                let call_elapsed = called.elapsed();
                crate::hitch::record_extra(
                    crate::hitch::Extra::PresentCall,
                    call_elapsed.as_micros() as u64,
                    frame,
                );
                if flown != 0 {
                    present_ahead(flown, air, call_elapsed);
                }
            }
            if let Some(t0) = present_t0 {
                crate::hitch::record_extra(crate::hitch::Extra::PresentTotal, t0.elapsed().as_micros() as u64, frame);
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Presents that the screen's refresh does not hold, where the
            // system has them ([`TEARING`]).
            let mut tearing = windows::core::BOOL(0);
            let asked = factory.cast::<IDXGIFactory5>().and_then(|f| {
                f.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    std::ptr::from_mut(&mut tearing).cast(),
                    std::mem::size_of::<windows::core::BOOL>() as u32,
                )
            });
            let no_tearing = std::env::var("LARP_NO_TEARING")
                .or_else(|_| std::env::var("JAXE_NO_TEARING"))
                .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
            TEARING.store(!no_tearing && asked.is_ok() && tearing.as_bool(), Ordering::Relaxed);
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: buffers(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_chain_flags().0 as u32,
                ..Default::default()
            };
            // With Streamline's frame generation: through its factory proxy
            // and on its queue proxy (Skodar when opted in, else `slfg` with
            // optional Streamline-proxied `present_queue` when `LARP_PRESENT_QUEUE=1`).
            let present_q = self.present_swap_chain_queue();
            let fallback_q = present_q.clone().unwrap_or_else(|| self.queues[crate::queues::GRAPHICS].clone());
            let skodar = crate::skodar::swap_chain_factory(&factory);
            let by_skodar = skodar.is_some();
            let proxied = skodar
                .or_else(|| crate::slfg::swap_chain_factory(&factory, present_q))
                .map(|(proxy, queue)| {
                    proxy.CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None).and_then(|s| s.cast::<IDXGISwapChain3>())
                });
            let made = |proxied: bool, error: Option<&windows::core::Error>| {
                if by_skodar {
                    crate::skodar::swap_chain_made(proxied, error);
                } else {
                    crate::slfg::swap_chain_made(proxied, error);
                }
            };
            let swap_chain = match proxied {
                Some(Ok(swap_chain)) => {
                    made(true, None);
                    swap_chain
                }
                Some(Err(e)) => {
                    made(false, Some(&e));
                    factory
                        .CreateSwapChainForHwnd(&fallback_q, hwnd, &desc, None, None)?
                        .cast::<IDXGISwapChain3>()?
                }
                None => {
                    if let Some(xefg_chain) = crate::xefg::swap_chain(&factory, &self.device, &fallback_q, hwnd, &desc) {
                        xefg_chain
                    } else {
                        factory
                            .CreateSwapChainForHwnd(&fallback_q, hwnd, &desc, None, None)?
                            .cast::<IDXGISwapChain3>()?
                    }
                }
            };
            crate::hdr::apply_swap_chain(&swap_chain, format);
            // DXGI's own Alt+Enter puts the swap chain into its full-screen
            // state, where a flip-model swap chain presents nothing until
            // its buffers are made again for the screen; ours follow the
            // title's picture. The layer takes the key itself
            // ([`alt_enter`]). On the factory the swap chain names as its
            // parent, which is the one whose association counts.
            let associated = swap_chain
                .GetParent::<IDXGIFactory1>()
                .and_then(|parent| parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
            if let Err(e) = associated {
                tracing::warn!(error = %e, "window: DXGI still handles Alt+Enter (its full-screen state shows nothing)");
            }
            SHOWN_IN.store(hwnd.0 as usize, Ordering::Release);
            let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                Some(hwnd),
                crate::display_awake::WM_APP_DISPLAY_AWAKE,
                windows::Win32::Foundation::WPARAM(0),
                windows::Win32::Foundation::LPARAM(0),
            );
            // Apply startup display mode (`LARP_DISPLAY_MODE=borderless|fullscreen|windowed`)
            // asynchronously via PostMessageW to the window thread so we never deadlock the
            // Win32 message loop from the render thread (Issue #31 & Wine PR #23).
            let display_mode = std::env::var("LARP_DISPLAY_MODE")
                .or_else(|_| std::env::var("DARNER_DISPLAY_MODE"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            match display_mode.as_str() {
                "borderless" | "borderless-fullscreen" | "borderless_fullscreen" | "fullscreen" | "exclusive" => {
                    let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                        Some(hwnd),
                        WM_APP_BORDERLESS,
                        windows::Win32::Foundation::WPARAM(0),
                        windows::Win32::Foundation::LPARAM(0),
                    );
                    tracing::info!(
                        mode = %display_mode,
                        "display mode: borderless fullscreen queued on window thread"
                    );
                }
                _ => {}
            }
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(
                width,
                height,
                format = format.0,
                tearing = TEARING.load(Ordering::Relaxed),
                "swap chain: presenting to a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// The window the swap chain shows the picture in; 0 before there is one.
static SHOWN_IN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The window the swap chain presents into, or null before there is one (`#2205`).
pub fn presentation_hwnd() -> *mut std::ffi::c_void {
    SHOWN_IN.load(Ordering::Acquire) as *mut _
}

/// Retire a presentation window on `WM_NCDESTROY`, before the next Present (`#2205`).
pub fn window_destroyed(hwnd: *mut std::ffi::c_void) {
    clear_if_shown(&SHOWN_IN, HWND(hwnd));
}

fn clear_if_shown(shown: &std::sync::atomic::AtomicUsize, hwnd: HWND) {
    let _ = shown.compare_exchange(hwnd.0 as usize, 0, Ordering::Release, Ordering::Relaxed);
}

/// Whether a close request targets the swap chain's window (`#2205`).
pub fn is_title_window(hwnd: *mut std::ffi::c_void) -> bool {
    matches_title_window(HWND(hwnd), &SHOWN_IN, title_window)
}

fn matches_title_window(
    hwnd: HWND,
    shown: &std::sync::atomic::AtomicUsize,
    startup_window: impl FnOnce() -> Option<HWND>,
) -> bool {
    let recorded = || {
        let raw = shown.load(Ordering::Acquire);
        (raw != 0).then_some(HWND(raw as *mut _))
    };
    let target = recorded().or_else(|| {
        let candidate = startup_window();
        recorded().or(candidate)
    });
    target == Some(hwnd)
}

/// Handle of the window the swap chain presents into, if created.
pub(crate) fn window_hwnd() -> Option<HWND> {
    let raw = SHOWN_IN.load(Ordering::Acquire);
    (raw != 0).then_some(HWND(raw as *mut _))
}

/// Client-area dimensions (`[width, height]`) of the window the swap chain presents into.
pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    let mut rc = RECT::default();
    // SAFETY: plain client-rect query on the presentation window.
    if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() {
        return None;
    }
    let w = (rc.right - rc.left).max(0) as u32;
    let h = (rc.bottom - rc.top).max(0) as u32;
    (w > 0 && h > 0).then_some([w, h])
}

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`crate::overlay`). Asked as a thread that
/// knows each monitor's DPI, whatever the process declared of itself (one
/// that declared nothing is told 96 and a client area scaled to match).
pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(monitor: *mut std::ffi::c_void, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    /// `MDT_EFFECTIVE_DPI`.
    const EFFECTIVE: u32 = 0;
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: plain queries of a window of this process; the thread's
    // context is put back as it was.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let asked = GetDpiForMonitor(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST).0, EFFECTIVE, &mut x, &mut y);
        let mut client = RECT::default();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized.is_ok() && client.bottom > client.top).then(|| (y, (client.bottom - client.top) as u32))
    }
}

/// The result of a swap chain's Present, and whether it took the picture (`#5120`):
/// only `S_OK` does. Every other result (including `DXGI_STATUS_OCCLUDED`) is
/// not a shown picture and is not counted in overlay/FG presents.
pub(crate) fn presented(result: windows::core::HRESULT) -> bool {
    if took_present(result) {
        crate::overlay::perf::presented();
        crate::profile::presented();
        return true;
    }
    static SAID: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&result.0) {
        said.push(result.0);
        tracing::warn!(
            result = format_args!("{:#010x}", result.0 as u32),
            message = %result.message(),
            "swap chain: Present did not plainly succeed (said once per result)"
        );
    }
    false
}

/// Whether a Present with this result took the picture (`#5120`).
fn took_present(result: windows::core::HRESULT) -> bool {
    result.0 == 0
}

/// What a list notes as its last use of a texture for every use that
/// reads it ([`use_class`]): by shaders through a view (both shader read
/// states), by a depth view that writes no plane (the depth read state),
/// as a copy's or resolve's source. One for every read: a depth texture
/// one draw tests and another's shaders read is used the same way by
/// both.
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;

/// A use that needs legacy state `state` as a list notes it
/// (`HostList::uses`): the state for one that writes the texture,
/// [`TEXTURE_READ`] for one that reads it.
pub(crate) fn use_class(state: u32) -> u32 {
    if state & WRITE_STATES != 0 { state } else { TEXTURE_READ }
}

/// `state` without the bits a host texture's flags `flags` forbid: the
/// console lets the title name states its own resources allow (unordered
/// access on a depth target, whose host copy cannot have both).
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in seven runs, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::debug!(
                "card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} MB of \
                 the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// The host DXGI adapter, when known.
    pub(crate) fn adapter(&self) -> Option<&IDXGIAdapter3> {
        self.adapter.as_ref()
    }

    /// The host adapter's dedicated video memory in bytes (its physical
    /// size), or 0 where it cannot be asked. Unlike [`Self::video_memory`]'s
    /// budget this does not move with other processes or `--card-budget`.
    pub(crate) fn adapter_memory(&self) -> u64 {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map_or(0, |d| d.DedicatedVideoMemory as u64)
    }

    /// PCI vendor ID of the host GPU adapter (e.g. `0x10de` NVIDIA, `0x1002` AMD, `0x8086` Intel).
    pub(crate) fn adapter_vendor(&self) -> Option<u32> {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map(|d| d.VendorId)
    }

    /// Whether host queue `queue`'s fence has reached `value`, waited for at
    /// most `most` (none: a look): `crate::copyback`'s exposure reads.
    pub(crate) fn card_reached(&self, queue: usize, value: u64, most: std::time::Duration) -> bool {
        thread_local! {
            // SAFETY: a plain event of our own, kept for the thread's life so D3D12
            // never signals a closed handle after a timed-out wait.
            static EVENT: Option<HANDLE> = unsafe { CreateEventW(None, false, false, None) }.ok();
        }
        let fence = &self.fences[queue.min(1)];
        // SAFETY: plain fence query; treat `u64::MAX` (device removed) as not reached.
        let reached = || {
            let cur = unsafe { fence.GetCompletedValue() };
            cur != u64::MAX && cur >= value
        };
        if reached() {
            return true;
        }
        if most.is_zero() {
            return false;
        }
        let until = std::time::Instant::now() + most;
        EVENT.with(|event| {
            let Some(event) = *event else { return false };
            // SAFETY: our fence and this thread's event.
            if unsafe { fence.SetEventOnCompletion(value, event) }.is_err() {
                return false;
            }
            // The event may have been set by an earlier wait's value, so re-check
            // the fence after each wake.
            loop {
                if reached() {
                    return true;
                }
                let left = until.saturating_duration_since(std::time::Instant::now());
                if left.is_zero() {
                    return false;
                }
                // SAFETY: this thread's event.
                unsafe { WaitForSingleObject(event, left.as_millis().clamp(1, 1000) as u32) };
            }
        })
    }

    /// Whether the host GPU adapter is an AMD GPU (`VendorId == 0x1002`).
    pub(crate) fn is_amd(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == crate::vendor::AMD)
    }

    /// Whether the host GPU adapter is an Intel GPU (`VendorId == 0x8086`).
    pub(crate) fn is_intel(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == crate::vendor::INTEL)
    }

    /// Whether the host GPU adapter is a discrete NVIDIA GPU (`VendorId == 0x10de`).
    pub(crate) fn is_discrete_nvidia(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == 0x10de && d.DedicatedVideoMemory > 0)
    }

    /// Whether the adapter is an NVIDIA Blackwell GPU (RTX 50xx / Blackwell workstation)
    /// on native Windows (used to scope `#249`'s `ptxas` OOM workaround away from
    /// Ada/Ampere/Turing `#1201`).
    pub(crate) fn is_nvidia_blackwell(&self) -> bool {
        static BLACKWELL: OnceLock<bool> = OnceLock::new();
        *BLACKWELL.get_or_init(|| {
            if on_wine() {
                return false;
            }
            let Some(adapter) = self.adapter.as_ref() else {
                return false;
            };
            // SAFETY: plain DXGI descriptor query on live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                return false;
            };
            if desc.VendorId != 0x10de {
                return false;
            }
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]);
            is_nvidia_blackwell_description(&name)
        })
    }

    /// NVIDIA display driver version (e.g. `61664` for `616.64`) on native
    /// Windows (`VendorId == 0x10de` and `!on_wine()`), via `IDXGIAdapter::CheckInterfaceSupport`.
    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        static VERSION: OnceLock<Option<u32>> = OnceLock::new();
        *VERSION.get_or_init(|| {
            if on_wine() {
                return None;
            }
            let adapter = self.adapter.as_ref()?;
            // SAFETY: plain DXGI descriptor query on live adapter.
            let desc = unsafe { adapter.GetDesc1() }.ok()?;
            if desc.VendorId != 0x10de {
                return None;
            }
            // SAFETY: queries the UMD version for IDXGIDevice on this adapter.
            let umd = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()? as u64;
            let c = ((umd >> 16) & 0xffff) as u32;
            let d = (umd & 0xffff) as u32;
            Some((c % 10) * 10_000 + d)
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::debug!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// [`Host::shared_buffer`] for a taker that writes every byte it later
    /// reads: a piece of a heap of ours (`crate::heaps`), not zeroed; a
    /// committed one where none can be placed.
    #[track_caller]
    pub(crate) fn shared_scratch(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Shared,
            pool,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live buffer in memory the CPU maps, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(pool, size)
    }

    /// Whether shadow copies of title buffers (`Shadow::mirrored`,
    /// `Shadow::uploaded_copy`) are placed in `crate::heaps` 128 MiB pools
    /// instead of creating individual committed WDDM resources (`LARP_PLACED_SHADOWS`,
    /// default ON; `0`/`off` disables).
    pub(crate) fn placed_shadows_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("LARP_PLACED_SHADOWS").ok().as_deref(),
                Some("0" | "false" | "off")
            )
        })
    }

    /// A zeroed buffer in system memory the CPU maps and shaders read and write,
    /// placed in `crate::heaps::Kind::Shared` when `<= 32 MiB` to avoid
    /// per-buffer `CreateCommittedResource` WDDM stalls, falling back to
    /// [`Host::shared_buffer`] for larger sizes.
    #[track_caller]
    pub(crate) fn placed_shared_buffer_zeroed(
        &self,
        pool: Pool,
        size: u64,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        if Self::placed_shadows_enabled()
            && let Some(buffer) = crate::heaps::buffer(
                &self.device,
                crate::heaps::Kind::Shared,
                pool,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        {
            let mut data = std::ptr::null_mut();
            // SAFETY: placed buffer in a CPU-visible write-back heap; zeroing
            // its full width makes it identical to a committed buffer.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                let bytes = size.max(1) as usize;
                unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, bytes) };
                crate::made::at("shared buffer (placed)", size);
                MADE[2].fetch_add(1, Ordering::Relaxed);
                MADE[3].fetch_add(size, Ordering::Relaxed);
                note_buffer("shared placed", &buffer, size);
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(pool, size)
    }

    /// Whether `Shadow::uploaded_copy` (`bufobj`) backs buffers directly in
    /// ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` (`LARP_BUFOBJ_DIRECT`, default ON;
    /// `0`/`false`/`off` disables).
    fn bufobj_direct_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("LARP_BUFOBJ_DIRECT").ok().as_deref(),
                Some("0" | "false" | "off")
            )
        })
    }

    /// ReBAR `GPU_UPLOAD` UAV buffer placed in `crate::heaps::Kind::CardUpload`
    /// when `<= 32 MiB` (falling back to committed `GPU_UPLOAD`), persistently
    /// CPU-mapped for direct `bufobj` writes. Returns `(resource, ptr, zeroed)`
    /// where `zeroed` is `true` only for committed allocations.
    #[track_caller]
    pub(crate) fn placed_uav_buffer_direct_tracked(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
        if !Self::bufobj_direct_enabled() || !self.gpu_upload_supported() {
            return None;
        }
        if Self::placed_shadows_enabled()
            && let Some(buffer) = crate::heaps::buffer(
                &self.device,
                crate::heaps::Kind::CardUpload,
                pool,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        {
            let mut data = std::ptr::null_mut();
            // SAFETY: placed in a `GPU_UPLOAD` heap.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() && !data.is_null() {
                crate::made::at("card buffer (placed GPU_UPLOAD)", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                note_buffer("unordered access placed (GPU_UPLOAD)", &buffer, size);
                return Some((buffer, data.cast(), false));
            }
        }
        self.uav_buffer_direct(pool, size).map(|(b, p)| (b, p, true))
    }

    /// Committed `D3D12_HEAP_TYPE_GPU_UPLOAD` UAV buffer, persistently mapped
    /// for direct ReBAR CPU writes (`Shadow::uploaded_copy` slabs & large buffers).
    #[track_caller]
    pub(crate) fn uav_buffer_direct(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if !Self::bufobj_direct_enabled() || !self.gpu_upload_supported() {
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: committed GPU_UPLOAD buffer + persistent map.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) if !data.is_null() => {
                let b = buffer?;
                crate::residency::set_resource(&self.device, &b, crate::residency::Priority::Elevated);
                crate::made::at("card buffer (GPU_UPLOAD direct)", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                crate::hostmem::committed(pool, &heap, &b);
                note_buffer("unordered access (GPU_UPLOAD direct)", &b, size);
                Some((b, data.cast()))
            }
            _ => None,
        }
    }

    /// A device-local UAV buffer placed in `crate::heaps::Kind::Card` when
    /// `<= 32 MiB` (for callers that upload the buffer's contents before first
    /// shader read, e.g. `Shadow::uploaded_copy`), falling back to
    /// [`Host::uav_buffer`] for larger sizes.
    /// Like [`Host::placed_uav_buffer`], also returning whether the resource
    /// is guaranteed zero-initialized (`true` for committed fallback, `false`
    /// for recycled card-heap placement).
    #[track_caller]
    pub(crate) fn placed_uav_buffer_tracked(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, bool)> {
        if Self::placed_shadows_enabled()
            && let Some(buffer) = crate::heaps::buffer(
                &self.device,
                crate::heaps::Kind::CardPinned,
                pool,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        {
            crate::made::at("card buffer (placed)", size);
            MADE[4].fetch_add(1, Ordering::Relaxed);
            MADE[5].fetch_add(size, Ordering::Relaxed);
            note_buffer("unordered access placed", &buffer, size);
            return Some((buffer, false));
        }
        self.uav_buffer(pool, size).map(|b| (b, true))
    }

    #[track_caller]
    pub(crate) fn placed_uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        self.placed_uav_buffer_tracked(pool, size).map(|(b, _)| b)
    }

    /// [`ZEROS_LEN`] bytes of zeros in the card's memory, for copies to take
    /// zeros from (`crate::shadow::OwnedSend::tail`, `#5119`): a committed
    /// buffer as the system made it, which nothing writes.
    pub(crate) fn zeros(&self) -> Option<&'static ID3D12Resource> {
        static ZEROS: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
        ZEROS
            .get_or_init(|| {
                let zeros = self.uav_buffer(Pool::Copies, ZEROS_LEN)?;
                name(&zeros, || "zeros for copies' tails".to_owned());
                Some(zeros)
            })
            .as_ref()
    }

    /// A buffer in system memory the CPU maps and shaders read and write,
    /// counted in `pool` (`crate::hostmem`); committed, so zeroed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        crate::made::at("shared buffer", size);
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("shared", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no shared buffer");
                None
            }
        }
    }

    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// if the host has such heaps (`GPUUploadHeapSupported`; a large BAR).
    /// Starts in the common state. Counted in `pool` (`crate::hostmem`).
    pub(crate) fn card_mapped_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(pool, size, false)
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access). Uses `D3D12_HEAP_TYPE_GPU_UPLOAD` when advertised,
    /// or opt-in NVAPI CPU-visible VRAM (`nvapi_cvv = on` / `LARP_CVV=1`) on
    /// discrete NVIDIA cards whose BAR1 exceeds 256 MiB (e.g. RTX 20 Turing
    /// with expanded BAR1 or Windows 10 / pre-24H2 RTX 30/40/50 with ReBAR).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        pool: Pool,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        #[derive(Clone, Copy)]
        enum Kind {
            GpuUpload,
            Cvv,
        }
        static KIND: OnceLock<Option<Kind>> = OnceLock::new();
        let kind = (*KIND.get_or_init(|| {
            if !crate::hostcaps::cpu_visible_vram_enabled() || crate::hostcaps::pretend_pascal() {
                return None;
            }
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if asked.is_ok() && options.GPUUploadHeapSupported.as_bool() {
                tracing::info!(supported = true, way = "GPU_UPLOAD", "card memory the CPU maps");
                crate::nvapi::note_status("D3D12 GPU_UPLOAD already active (CVV not needed)");
                Some(Kind::GpuUpload)
            } else if self.is_discrete_nvidia()
                && let Some(total) = crate::nvapi::cpu_visible_vidmem(&self.device)
            {
                if crate::nvapi::has_expanded_bar(total) {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = true,
                        way = "NVAPI CVV",
                        cvv_mib = mib,
                        "card memory the CPU maps"
                    );
                    crate::nvapi::note_status(format!("active: NVAPI CVV ({mib} MiB BAR1)"));
                    Some(Kind::Cvv)
                } else {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = false,
                        cvv_mib = mib,
                        "card memory the CPU maps (NVAPI CVV is not larger than 256 MiB)"
                    );
                    crate::nvapi::note_status(format!("inactive: BAR1 only {mib} MiB (needs > 256 MiB)"));
                    None
                }
            } else {
                tracing::info!(supported = false, "card memory the CPU maps");
                crate::nvapi::note_status("off or unavailable");
                None
            }
        }))?;
        let reported_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        // Keep `placed_heap` declared before `buffer` so on any error path `buffer` drops first.
        let mut placed_heap: Option<ID3D12Heap> = None;
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            let created = match kind {
                Kind::GpuUpload => self.device.CreateCommittedResource(
                    &reported_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                ),
                Kind::Cvv => {
                    let heap = crate::nvapi::create_cpu_visible_heap(&self.device, size);
                    match heap {
                        Ok(heap) => {
                            let r = self.device.CreatePlacedResource(
                                &heap,
                                0,
                                &desc,
                                D3D12_RESOURCE_STATE_COMMON,
                                None,
                                &mut buffer,
                            );
                            placed_heap = Some(heap);
                            r
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            created.and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                if let Some(heap) = &placed_heap {
                    // Keep the NVAPI CVV heap alive at least as long as its placed buffer.
                    const CVV_HEAP_KEY: windows::core::GUID =
                        windows::core::GUID::from_u128(0x4f78_1c83_9b0a_4d62_a3f1_28e9_6c0d_5a11);
                    b.SetPrivateDataInterface(&CVV_HEAP_KEY, heap)?;
                }
                b.Map(0, None, Some(&mut data))
            })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    if let Some(heap) = &placed_heap {
                        crate::residency::set_heap(&self.device, heap, crate::residency::Priority::Elevated);
                    } else {
                        crate::residency::set_resource(&self.device, b, crate::residency::Priority::Elevated);
                    }
                    crate::hostmem::committed(pool, &reported_heap, b);
                    note_buffer("mapped in the card's memory", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no buffer in the card's memory that the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::residency::set_resource(&self.device, b, crate::residency::Priority::Elevated);
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("unordered access", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no unordered-access buffer");
                None
            }
        }
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        if placement.is_none()
            && Self::placed_shadows_enabled()
            && let Some(buffer) = crate::heaps::buffer_enhanced(
                &self.device,
                crate::heaps::Kind::CardPinned,
                Pool::Copies,
                size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        {
            crate::made::at("card buffer (placed)", size);
            MADE[4].fetch_add(1, Ordering::Relaxed);
            MADE[5].fetch_add(size, Ordering::Relaxed);
            note_buffer("unordered access placed", &buffer, size);
            return Some(buffer);
        }
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buffer)
            } else {
                crate::made::at("card buffer", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut buffer,
                ).map(|()| {
                    if let Some(buffer) = &buffer {
                        crate::residency::set_resource(&self.device, buffer, crate::residency::Priority::Elevated);
                        crate::hostmem::committed(Pool::Copies, &heap, buffer);
                        note_buffer("unordered access", buffer, size);
                    }
                })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, placed = placement.is_some(), "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed over the whole of a heap of its own in the card's
    /// memory, with the heap: the buffer's bytes are the heap's, so a
    /// further buffer placed in the heap shows the same bytes from another
    /// first byte ([`Host::uav_buffer_from`]). Zeroed, as a committed buffer
    /// is: the heap is new and made zeroed. The heap is counted in `pool`
    /// (`crate::hostmem`).
    /// Cached query for `D3D12_FEATURE_DATA_D3D12_OPTIONS16::GPUUploadHeapSupported` (ReBAR).
    fn gpu_upload_supported(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            if !crate::hostcaps::cpu_visible_vram_enabled() || crate::hostcaps::pretend_pascal() {
                return false;
            }
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: plain feature query into a struct of its size.
            let ok = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok();
            ok && options.GPUUploadHeapSupported.as_bool()
        })
    }

    /// Whether the fed graphics heap (`Shadow::fed_copy`) attempts to place its
    /// card buffer in `D3D12_HEAP_TYPE_GPU_UPLOAD` (ReBAR CPU-visible VRAM) so
    /// `heapfeed::written` writes directly without staging arenas or copy-queue
    /// fence waits (`LARP_FED_HEAP_DIRECT`, default ON; `0`/`off` disables).
    fn fed_heap_direct_enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            !matches!(
                std::env::var("LARP_FED_HEAP_DIRECT").ok().as_deref(),
                Some("0" | "false" | "off")
            )
        })
    }

    /// Like [`Host::uav_buffer_in_heap`], but placed in `D3D12_HEAP_TYPE_GPU_UPLOAD`
    /// and persistently CPU-mapped when ReBAR `GPUUploadHeapSupported` is available
    /// and `LARP_FED_HEAP_DIRECT` is enabled. Falls back (`None`) cleanly when
    /// unsupported so the caller uses the default VRAM + copy-queue path.
    #[track_caller]
    pub(crate) fn uav_buffer_in_heap_direct_at(
        &self,
        pool: Pool,
        size: u64,
        offset: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap, *mut u8)> {
        if !Self::fed_heap_direct_enabled() || !self.gpu_upload_supported() {
            return None;
        }
        let heap_size = size.saturating_add(offset).max(1);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: heap_size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation of a GPU_UPLOAD heap.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::info!(size, "fed graphics heap: GPU_UPLOAD heap creation failed, falling back to DEFAULT + copy queue");
                return None;
            }
        };
        let Some(buffer) = self.uav_buffer_from(&heap, offset, size) else {
            return None;
        };
        let mut data = std::ptr::null_mut();
        // SAFETY: buffer is placed in a GPU_UPLOAD heap.
        if let Err(e) = unsafe { buffer.Map(0, None, Some(&mut data)) } {
            tracing::warn!(error = %e, size, "fed graphics heap: GPU_UPLOAD Map failed, falling back to DEFAULT + copy queue");
            return None;
        }
        crate::made::at("card buffer (GPU_UPLOAD direct)", heap_size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(heap_size, Ordering::Relaxed);
        let prio = if pool == Pool::FedHeap {
            crate::residency::Priority::Critical
        } else {
            crate::residency::Priority::Elevated
        };
        crate::residency::set_heap(&self.device, &heap, prio);
        crate::hostmem::heap(pool, &heap);
        note_buffer("unordered access, over a GPU_UPLOAD heap of its own", &buffer, size);
        Some((buffer, heap, data.cast()))
    }

    #[track_caller]
    pub(crate) fn uav_buffer_in_heap_at(
        &self,
        pool: Pool,
        size: u64,
        offset: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap)> {
        let heap_size = size.saturating_add(offset).max(1);
        crate::made::at("card buffer", heap_size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(heap_size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: heap_size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size, "host buffers: no heap in the card's memory for an unordered-access buffer");
                return None;
            }
        };
        let prio = if pool == Pool::FedHeap {
            crate::residency::Priority::Critical
        } else {
            crate::residency::Priority::Elevated
        };
        crate::residency::set_heap(&self.device, &heap, prio);
        crate::hostmem::heap(pool, &heap);
        let buffer = self.uav_buffer_from(&heap, offset, size)?;
        note_buffer("unordered access, over a heap of its own", &buffer, size);
        Some((buffer, heap))
    }

    /// A zeroed device-local buffers-only heap of `size` bytes for shared small
    /// shadow copies (`crate::copyheaps`), counted in `pool`.
    pub(crate) fn buffer_heap(&self, pool: Pool, size: u64) -> Option<ID3D12Heap> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size.max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on live device.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = made.ok().and(heap)?;
        crate::residency::set_heap(&self.device, &heap, crate::residency::Priority::Elevated);
        crate::hostmem::heap(pool, &heap);
        Some(heap)
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap.
        let made =
            unsafe { self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, from, size, "host buffers: no unordered-access buffer placed in its heap");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (with
/// `LARP_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    let mut text = String::new();
    for (i, r) in runs.iter().enumerate() {
        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
        for (n, _) in notes.iter().rev().take(6).rev() {
            text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
        }
    }
    text
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads.
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`, `HostList::note_program`: with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th.
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("larp-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_NCDESTROY {
        window_destroyed(hwnd.0);
    }
    if alt_enter(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(0);
    }
    if erase_background(hwnd.0, message, wparam.0) {
        return LRESULT(1);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// For the procedure of a window the picture may be shown in (the title's,
/// through `larp-hle`, or ours), before anything else sees `message`: true
/// if it is `WM_ERASEBKGND`, which is then answered here and goes no
/// further (the procedure returns 1, erased). The client area is filled
/// black in the device context the message names; without a usable
/// context or client rectangle nothing is erased and this is false.
///
/// The default procedure erases with the class's brush, and a title's
/// class may name `COLOR_WINDOW + 1`, white in the light theme. Erasing
/// black avoids an SDR white flash over HDR10 when Alt+Tab uncovers the
/// window.
pub fn erase_background(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize) -> bool {
    use windows::Win32::Graphics::Gdi::{BLACK_BRUSH, FillRect, GetStockObject, HBRUSH, HDC};
    if message != WM_ERASEBKGND {
        return false;
    }
    let hdc = HDC(wparam as *mut std::ffi::c_void);
    let mut client = RECT::default();
    // SAFETY: the device context and window the system named for this
    // message, on the window's thread; a stock brush, never deleted.
    unsafe {
        if hdc.is_invalid() || GetClientRect(HWND(hwnd), &mut client).is_err() {
            return false;
        }
        FillRect(hdc, &client, HBRUSH(GetStockObject(BLACK_BRUSH).0));
    }
    static SAID: AtomicU32 = AtomicU32::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(
            hwnd = format_args!("{hwnd:p}"),
            shown_in = hwnd as usize == SHOWN_IN.load(Ordering::Acquire),
            "window: background erased black, not with its class's brush (first 8 said)"
        );
    }
    true
}

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), before anything else sees `message`: true if it is Alt+Enter in
/// the window the picture is shown in, which then goes no further. The key
/// switches that window between how it was and a borderless window over
/// its monitor ([`switch_borderless`]). The swap chain is not touched: its
/// buffers keep the title's size and stretch to the window, as they do to
/// a window of any size, so neither the copy into them nor frame
/// generation (made for the picture's size) is told anything.
/// Private message posted from the render thread to switch `hwnd` to
/// borderless fullscreen safely on its own Win32 message-loop thread.
const WM_APP_BORDERLESS: u32 = 0x8000 + 0x4C;
/// The window back as it was, if it is borderless ([`set_borderless`]).
const WM_APP_WINDOWED: u32 = 0x8000 + 0x4D;

/// Makes the shown window borderless over its monitor (`on`) or puts it
/// back as it was, as Alt+Enter does, on the window's own thread. False if
/// no window is shown yet.
pub fn set_borderless(on: bool) -> bool {
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd == 0 {
        return false;
    }
    let message = if on { WM_APP_BORDERLESS } else { WM_APP_WINDOWED };
    // SAFETY: a plain post to the window the swap chain was made for.
    unsafe {
        windows::Win32::UI::WindowsAndMessaging::PostMessageW(
            Some(HWND(hwnd as *mut std::ffi::c_void)),
            message,
            windows::Win32::Foundation::WPARAM(0),
            windows::Win32::Foundation::LPARAM(0),
        )
        .is_ok()
    }
}

pub fn alt_enter(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    if crate::display_awake::on_window_message(hwnd, message, wparam, SHOWN_IN.load(Ordering::Acquire)) {
        return true;
    }
    if message == WM_APP_BORDERLESS {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    if message == WM_APP_WINDOWED {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    // Alt held: bit 29 of the key's flags.
    const ALT: isize = 1 << 29;
    // The key was already down: a repeat.
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        // The character the key makes, which the default procedure would
        // turn into the window menu's key.
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != SHOWN_IN.load(Ordering::Acquire) {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        switch_borderless(HWND(hwnd));
    }
    true
}

/// How a window was before [`switch_borderless`] made it cover its monitor.
struct Windowed {
    hwnd: usize,
    style: isize,
    ex_style: isize,
    placement: WINDOWPLACEMENT,
}

// SAFETY: a window's handle as a number and plain values.
unsafe impl Send for Windowed {}

static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);

/// Temporarily switches the calling thread to Per-Monitor DPI v2 while querying
/// monitor bounds and sizing borderless windows so Windows DPI scaling (125–200%)
/// places exact physical monitor pixels (ported from `01-vodka`).
struct PerMonitorDpiAwareness(isize);

impl PerMonitorDpiAwareness {
    fn enter() -> Self {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SetThreadDpiAwarenessContext(context: isize) -> isize;
        }
        const PER_MONITOR_AWARE_V2: isize = -4;
        // SAFETY: updates only the current thread's DPI context; Drop restores it.
        Self(unsafe { SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2) })
    }
}

impl Drop for PerMonitorDpiAwareness {
    fn drop(&mut self) {
        if self.0 != 0 {
            #[link(name = "user32")]
            unsafe extern "system" {
                fn SetThreadDpiAwarenessContext(context: isize) -> isize;
            }
            // SAFETY: restores the context saved by `enter()`.
            unsafe { SetThreadDpiAwarenessContext(self.0) };
        }
    }
}

/// Borderless window style (`#4195`): strips the overlapped frame, and under
/// Wine/Proton also sets `WS_POPUP` so Wayland/KWin/Hyprland compositors treat
/// it as a true borderless fullscreen surface without altering native Windows
/// DWM Direct/Composed Flip style bits.
fn borderless_style(style: isize, wine: bool) -> isize {
    let frame = WS_OVERLAPPEDWINDOW.0 as isize;
    let stripped = style & !frame;
    if wine {
        stripped | (WS_POPUP.0 as isize)
    } else {
        stripped
    }
}

/// Restored windowed style (`#4195`): preserves live `WS_VISIBLE` so exiting
/// borderless never hides a visible window.
fn restored_style(saved: isize, current: isize) -> isize {
    let visible = WS_VISIBLE.0 as isize;
    (saved & !visible) | (current & visible)
}

/// Makes `hwnd` a borderless window over the monitor it is on, or, if it
/// is one, puts back its frame, place and size. On the window's thread.
fn switch_borderless(hwnd: HWND) {
    let _dpi = PerMonitorDpiAwareness::enter();
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
    // Not held while the window is moved: that sends it messages.
    let was = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd.0 as usize) {
            let current = GetWindowLongPtrW(hwnd, GWL_STYLE);
            SetWindowLongPtrW(hwnd, GWL_STYLE, restored_style(was.style, current));
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            // The frame put back is drawn.
            let _ = SetWindowPos(
                hwnd,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
            );
            tracing::debug!("Alt+Enter: the window is back as it was");
            return;
        }
        let mut placement = WINDOWPLACEMENT { length: size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
        let mut monitor = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if GetWindowPlacement(hwnd, &mut placement).is_err()
            || !GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor).as_bool()
        {
            tracing::warn!("Alt+Enter: the window's place or its monitor is not known; the window stays as it is");
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0 as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, borderless_style(style, on_wine()));
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let m = monitor.rcMonitor;
        // Opt-in 1px-short Composed Flip borderless (`LARP_BORDERLESS_SHORT=1`) for 240 Hz+ DSC displays.
        let short_px = if !on_wine()
            && std::env::var("LARP_BORDERLESS_SHORT").is_ok_and(|v| v.trim() == "1")
        {
            1
        } else {
            0
        };
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOP),
            m.left,
            m.top,
            m.right - m.left,
            (m.bottom - m.top).saturating_sub(short_px),
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        );
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Windowed { hwnd: hwnd.0 as usize, style, ex_style, placement });
        tracing::debug!(
            left = m.left,
            top = m.top,
            width = m.right - m.left,
            height = m.bottom - m.top,
            "Alt+Enter: the window covers its monitor, without a frame"
        );
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    use windows::Win32::Graphics::Gdi::{BLACK_BRUSH, GetStockObject, HBRUSH};
    const CLASS: PCWSTR = w!("larp");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            hbrBackground: HBRUSH(GetStockObject(BLACK_BRUSH).0),
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        let win_w = rect.right - rect.left;
        let win_h = rect.bottom - rect.top;
        let (win_x, win_y) = crate::monitor::window_origin(win_w, win_h)
            .unwrap_or((CW_USEDEFAULT, CW_USEDEFAULT));
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("larp"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            win_x,
            win_y,
            win_w,
            win_h,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

#[cfg(test)]
mod erase_tests {
    use super::*;
    use windows::Win32::Graphics::Gdi::{
        BLACK_BRUSH, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetPixel, GetStockObject, PatBlt, ReleaseDC, SelectObject, WHITENESS,
    };

    #[test]
    fn erase_background_answers_only_its_message_and_fills_black() {
        let hwnd = make_window(64, 48).expect("a window");
        // SAFETY: the test's own window, a memory device context, all
        // released before the test ends.
        unsafe {
            assert_eq!(
                GetClassLongPtrW(hwnd, GCLP_HBRBACKGROUND),
                GetStockObject(BLACK_BRUSH).0 as usize,
                "the layer's own window class erases black"
            );
            let screen = GetDC(Some(hwnd));
            let dc = CreateCompatibleDC(Some(screen));
            let bitmap = CreateCompatibleBitmap(screen, 64, 48);
            let old = SelectObject(dc, bitmap.into());
            assert!(PatBlt(dc, 0, 0, 64, 48, WHITENESS).as_bool());
            assert!(!erase_background(hwnd.0, WM_PAINT, dc.0 as usize));
            assert!(
                !erase_background(hwnd.0, WM_ERASEBKGND, 0),
                "no device context: nothing erased"
            );
            assert_ne!(
                GetPixel(dc, 4, 4).0,
                0,
                "other messages leave the surface alone"
            );
            assert!(erase_background(hwnd.0, WM_ERASEBKGND, dc.0 as usize));
            assert_eq!(GetPixel(dc, 4, 4).0, 0, "erased black");
            assert!(PatBlt(dc, 0, 0, 64, 48, WHITENESS).as_bool());
            assert_eq!(
                SendMessageW(hwnd, WM_ERASEBKGND, Some(WPARAM(dc.0 as usize)), None),
                LRESULT(1)
            );
            assert_eq!(
                GetPixel(dc, 4, 4).0,
                0,
                "the layer's window procedure erases black"
            );
            SelectObject(dc, old);
            let _ = DeleteObject(bitmap.into());
            let _ = DeleteDC(dc);
            ReleaseDC(Some(hwnd), screen);
            let _ = DestroyWindow(hwnd);
        }
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// A prelude copy from a host shadow into a title list's scratch buffer.
type CardFill = (ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64);

enum PreludeWork<T> {
    Sync,
    Fills(Vec<T>),
    TitleBarriers(Vec<crate::barriers::Batch>),
}

fn share_trailing_prelude(has_prelude: bool, enabled: bool) -> bool {
    enabled && has_prelude
}

#[inline(always)]
fn work_after_command(work: u8, preserves_twin: impl FnOnce() -> bool) -> u8 {
    if work == GPU_TWIN_SYNCED && preserves_twin() { GPU_TWIN_SYNCED } else { GPU_COMMANDS }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TwinSync {
    depth: usize,
    colour: usize,
    mips: [u32; 2],
    slices: [u32; 2],
}

impl TwinSync {
    fn for_copy(depth: usize, colour: usize, sub: [u32; 6], shape: [u32; 3], has_plane_pass: bool) -> Option<Self> {
        let [mips, slices, planes] = shape;
        if has_plane_pass || mips == 0 || slices == 0 {
            return None;
        }
        let [first_mip, mip_count, first_slice, slice_count, first_plane, plane_count] = sub;
        let (mips, slices) = if sub == crate::barriers::WHOLE {
            ([0, mips], [0, slices])
        } else if planes != 1 {
            return None;
        } else if mip_count == 0 {
            let (mip, slice) = (first_mip % mips, first_mip / mips);
            if slice >= slices {
                return None;
            }
            ([mip, mip + 1], [slice, slice + 1])
        } else {
            let end_mip = first_mip.checked_add(mip_count)?;
            let end_slice = first_slice.checked_add(slice_count)?;
            if end_mip > mips || end_slice > slices || slice_count == 0 || first_plane != 0 || plane_count != 1 {
                return None;
            }
            ([first_mip, end_mip], [first_slice, end_slice])
        };
        Some(Self { depth, colour, mips, slices })
    }

    fn covers(self, next: Self) -> bool {
        self.depth == next.depth
            && self.colour == next.colour
            && self.mips[0] <= next.mips[0]
            && next.mips[1] <= self.mips[1]
            && self.slices[0] <= next.slices[0]
            && next.slices[1] <= self.slices[1]
    }

    fn is_whole(self, [mips, slices, planes]: [u32; 3]) -> bool {
        planes == 1 && self.mips == [0, mips] && self.slices == [0, slices]
    }
}

fn queue_barriers<T>(work: &mut Vec<PreludeWork<T>>, batches: Vec<crate::barriers::Batch>) {
    let mut previous_full = ends_in_full_wait(work);
    let keep = |batch: &crate::barriers::Batch| {
        let full = batch.full();
        !(std::mem::replace(&mut previous_full, full) && full)
    };
    if let Some(PreludeWork::TitleBarriers(queued)) = work.last_mut() {
        queued.extend(batches.into_iter().filter(keep));
    } else {
        let mut batches = batches;
        batches.retain(keep);
        if !batches.is_empty() {
            work.push(PreludeWork::TitleBarriers(batches));
        }
    }
}

fn ends_in_full_wait<T>(work: &[PreludeWork<T>]) -> bool {
    match work.last() {
        Some(PreludeWork::Sync) => true,
        Some(PreludeWork::TitleBarriers(batches)) => batches.last().is_some_and(crate::barriers::Batch::full),
        _ => false,
    }
}

fn queue_prelude<T>(work: &mut Vec<PreludeWork<T>>, sync: bool, mut fills: Vec<T>) {
    if sync && !ends_in_full_wait(work) {
        work.push(PreludeWork::Sync);
    }
    if !fills.is_empty() {
        if let Some(PreludeWork::Fills(queued)) = work.last_mut() {
            queued.append(&mut fills);
        } else {
            work.push(PreludeWork::Fills(fills));
        }
    }
}

fn new_tail_list_if_needed<T>(has_copybacks: bool, make: impl FnOnce() -> T) -> Option<T> {
    (!has_copybacks).then(make)
}

#[cfg(test)]
pub(crate) mod wait_test_support;

#[cfg(test)]
mod submission_coalesce_tests {
    use super::*;

    #[test]
    fn trailing_prelude_sharing_requires_enabled_and_work() {
        assert!(share_trailing_prelude(true, true));
        assert!(!share_trailing_prelude(false, true));
        assert!(!share_trailing_prelude(true, false));
    }

    #[test]
    fn a_twin_copy_covers_only_contained_subresources_of_the_same_pair() {
        let whole = crate::barriers::WHOLE;
        let shape = [3, 4, 1];
        let region = [1, 2, 1, 2, 0, 1];
        let flat = [5, 0, 0, 0, 0, 0];
        let pair = |sub| TwinSync::for_copy(1, 2, sub, shape, false).unwrap();
        let synced = pair(region);
        assert!(pair([0, 3, 0, 4, 0, 1]).is_whole(shape));
        assert!(!synced.is_whole(shape));
        assert!(!pair(whole).is_whole([3, 4, 2]));
        assert!(pair(whole).covers(synced));
        assert!(synced.covers(pair(flat)));
        assert_eq!(pair(flat), pair([2, 1, 1, 1, 0, 1]));
        assert!(!synced.covers(pair([2, 1, 1, 3, 0, 1])));
        assert!(!synced.covers(pair([0, 1, 1, 1, 0, 1])));
        assert!(!synced.covers(pair(whole)));
        assert!(!synced.covers(TwinSync::for_copy(3, 2, flat, shape, false).unwrap()));
        assert!(!synced.covers(TwinSync::for_copy(1, 3, flat, shape, false).unwrap()));
        assert!(TwinSync::for_copy(1, 2, whole, shape, true).is_none());
        assert!(TwinSync::for_copy(1, 2, flat, [3, 4, 2], false).is_none());
        let one = |sub| TwinSync::for_copy(1, 2, sub, [1, 1, 1], false);
        assert_eq!(one(whole), one([0; 6]));
        assert_eq!(one(whole), one([0, 1, 0, 1, 0, 1]));
    }

    #[test]
    fn only_read_only_commands_retain_a_twin_sync() {
        assert_eq!(work_after_command(GPU_TWIN_SYNCED, || true), GPU_TWIN_SYNCED);
        assert_eq!(work_after_command(GPU_TWIN_SYNCED, || false), GPU_COMMANDS);
        for work in [GPU_EMPTY, GPU_BARRIERS, GPU_COMMANDS] {
            assert_eq!(work_after_command(work, || panic!("no synchronized twin")), GPU_COMMANDS);
        }
    }

    #[test]
    fn folded_title_barriers_and_preludes_preserve_order() {
        use crate::barriers::{Batch, FULL, Global};
        use PreludeWork::{Fills, Sync, TitleBarriers};

        let narrower = Global { sync: [0, 0], access: [0, 0] };
        let full = || Batch::new(&[FULL], &[], &[]);
        let mut prelude = Vec::new();
        queue_prelude(&mut prelude, false, vec![1]);
        queue_barriers(&mut prelude, vec![full(), full()]);
        queue_barriers(&mut prelude, vec![Batch::new(&[narrower], &[], &[]), full()]);
        queue_prelude(&mut prelude, true, vec![2]);
        queue_barriers(&mut prelude, vec![full()]);
        assert!(matches!(
            prelude.as_slice(),
            [Fills(first), TitleBarriers(global), Fills(second), TitleBarriers(tail)]
                if first == &[1] && second == &[2]
                    && global.iter().map(Batch::full).eq([true, false, true])
                    && tail.iter().map(Batch::full).eq([true])
        ));

        let mut p2 = Vec::new();
        queue_prelude(&mut p2, true, vec![]);
        queue_barriers(&mut p2, vec![full()]);
        queue_prelude(&mut p2, false, vec![1]);
        queue_barriers(&mut p2, vec![full()]);
        assert!(matches!(p2.as_slice(), [Sync, Fills(fills), TitleBarriers(batches)]
            if fills == &[1] && batches.len() == 1 && batches[0].full()));
    }
}

#[cfg(test)]
mod lately_slot_tests {
    use super::{HELD_LATELY, USES_LATELY, intern_pipe_name, lately_slot, lately_slot_for, resolve_pipe_names};
    use std::collections::HashSet;

    #[test]
    fn aligned_512b_pointers_spread_across_lately_slots() {
        let base = 0x2000_0000_0000usize;
        let slots: HashSet<usize> = (0..HELD_LATELY).map(|i| lately_slot(base + i * 512)).collect();
        // Multiplicative mixing spreads 512-byte mimalloc-aligned pointers across all slots
        // instead of collapsing to slot 0 as `(ptr >> 6) % 8` did.
        assert!(slots.len() >= HELD_LATELY / 2, "expected broad slot spread, got {} distinct slots", slots.len());
        let use_slots: HashSet<usize> = (0..USES_LATELY).map(|i| lately_slot_for::<USES_LATELY>(base + i * 512)).collect();
        assert!(use_slots.len() >= USES_LATELY / 2, "expected broad uses slot spread, got {} distinct slots", use_slots.len());
        assert!(use_slots.iter().all(|&s| s < USES_LATELY));
    }

    #[test]
    fn pipe_name_interner_dedups_and_resolves() {
        let a = intern_pipe_name("vs+ps-test-a");
        let b = intern_pipe_name("vs+ps-test-a");
        let c = intern_pipe_name("[layer-test]");
        assert_ne!(a, 0);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let names = resolve_pipe_names(&[a, b, c, 0]);
        assert_eq!(names.len(), 2);
        assert!(names.contains("vs+ps-test-a"));
        assert!(names.contains("[layer-test]"));
    }

    #[test]
    fn meet_orders_cross_queue_rt_writes_without_serializing_non_rt_work() {
        use super::{Touch, meet};
        let none = Touch::default();
        let read = Touch { rt_read: true, ..Touch::default() };
        let write = Touch { rt_write: true, ..Touch::default() };
        let both = Touch { rt_read: true, rt_write: true, ..Touch::default() };

        assert!(meet(&write, &read).order);
        assert!(meet(&read, &write).order);
        assert!(meet(&write, &write).order);
        assert!(meet(&both, &read).order);
        assert!(meet(&read, &both).order);

        assert!(!meet(&read, &read).order);
        assert!(!meet(&write, &none).order);
        assert!(!meet(&none, &write).order);
        assert!(!meet(&read, &none).order);
        assert!(!meet(&none, &none).order);
    }

    #[test]
    fn twin_copy_indices_clamps_ranges_and_rejects_out_of_bounds() {
        use super::twin_copy_indices;
        assert_eq!(twin_copy_indices([1, 2, 1, 2, 0, 1], 4, 3), [5, 6, 9, 10]);
        assert_eq!(twin_copy_indices([1, u32::MAX, 0, 1, 0, 1], 4, 3), [1, 2, 3]);
        assert_eq!(twin_copy_indices([0, 1, 1, u32::MAX, 0, 1], 4, 3), [4, 8]);
        assert_eq!(twin_copy_indices([3, u32::MAX, 2, u32::MAX, 0, 1], 4, 3), [11]);
        assert_eq!(twin_copy_indices([11, 0, 0, 0, 0, 0], 4, 3), [11]);
        assert!(twin_copy_indices([12, 0, 0, 0, 0, 0], 4, 3).is_empty());
        assert_eq!(twin_copy_indices([u32::MAX, 0, 0, 0, 0, 0], 2, 2), [0, 1, 2, 3]);
        assert!(twin_copy_indices([4, 1, 0, 1, 0, 1], 4, 3).is_empty());
        assert!(twin_copy_indices([0, 1, 3, 1, 0, 1], 4, 3).is_empty());
        assert!(twin_copy_indices([0, 1, 0, 0, 0, 1], 4, 3).is_empty());
        assert!(twin_copy_indices([0, 1, 0, 1, 0, 1], u32::MAX, u32::MAX).is_empty());
    }

    #[test]
    fn uses_read_lately_separates_read_and_uav_bit0() {
        use super::{USES_LATELY, lately_evict, lately_evict_both, lately_has, lately_put, lately_slot_for};
        let cache: [std::sync::atomic::AtomicUsize; USES_LATELY] =
            [const { std::sync::atomic::AtomicUsize::new(0) }; USES_LATELY];
        let key = 0x0000_7FF0_1234_5680usize;
        let slot = lately_slot_for::<USES_LATELY>(key);
        lately_put(&cache, slot, key);
        assert!(lately_has(&cache, slot, key));
        assert!(!lately_has(&cache, slot, key | 1));
        lately_evict(&cache, slot, key);
        lately_put(&cache, slot, key | 1);
        assert!(!lately_has(&cache, slot, key));
        assert!(lately_has(&cache, slot, key | 1));
        lately_evict_both(&cache, slot, key);
        assert!(!lately_has(&cache, slot, key));
        assert!(!lately_has(&cache, slot, key | 1));
    }

    #[test]
    fn deduplicates_upload_buffers_and_counts_unique_bytes_once() {
        use super::dedup_buffers_by_key;
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Buf {
            ptr: usize,
            bytes: usize,
        }
        let a = Buf { ptr: 0x1000, bytes: 32 << 20 };
        let b = Buf { ptr: 0x2000, bytes: 12 << 20 };
        let c = Buf { ptr: 0x3000, bytes: 32 << 20 };
        let (unique, total) = dedup_buffers_by_key([a, a, b, a, c, b], |x| x.ptr, |x| x.bytes);
        assert_eq!(unique, vec![a, b, c]);
        assert_eq!(total, (32 + 12 + 32) << 20);
        let (empty, zero) = dedup_buffers_by_key(Vec::<Buf>::new(), |x| x.ptr, |x| x.bytes);
        assert!(empty.is_empty());
        assert_eq!(zero, 0);
    }
}

/// Deduplicates upload buffers by key and sums each unique buffer's width once (#5399).
fn dedup_buffers_by_key<T>(
    buffers: impl IntoIterator<Item = T>,
    mut key_of: impl FnMut(&T) -> usize,
    mut bytes_of: impl FnMut(&T) -> usize,
) -> (Vec<T>, usize) {
    let mut seen = FastSet::default();
    let mut unique = Vec::new();
    let mut total_bytes = 0usize;
    for buffer in buffers {
        if seen.insert(key_of(&buffer)) {
            total_bytes = total_bytes.saturating_add(bytes_of(&buffer));
            unique.push(buffer);
        }
    }
    (unique, total_bytes)
}

/// Deduplicates upload `ID3D12Resource` handles by raw COM pointer and retires
/// them in one `retire_release` batch weighted by unique buffer bytes.
fn retire_unique_upload_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let (unique, bytes) = dedup_buffers_by_key(
        buffers,
        |b| b.as_raw() as usize,
        |b| {
            // SAFETY: live D3D12 buffer resource.
            usize::try_from(unsafe { b.GetDesc() }.Width).unwrap_or(usize::MAX)
        },
    );
    if !unique.is_empty() {
        retire_release(bytes, unique);
    }
}

pub(crate) fn is_nvidia_blackwell_description(description: &str) -> bool {
    let upper = description.to_ascii_uppercase();
    if upper.contains("BLACKWELL") {
        return true;
    }
    if upper.contains("QUADRO")
        || upper.contains("RTX 5000")
        || upper
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "ADA")
    {
        return false;
    }
    upper.contains("RTX 50")
}

#[cfg(test)]
mod blackwell_and_waterfall_tests {
    use super::*;

    #[test]
    fn blackwell_description_excludes_quadro_and_ada() {
        assert!(is_nvidia_blackwell_description("NVIDIA GeForce RTX 5090"));
        assert!(is_nvidia_blackwell_description("NVIDIA GeForce RTX 5080"));
        assert!(is_nvidia_blackwell_description("NVIDIA RTX PRO 6000 Blackwell"));
        assert!(!is_nvidia_blackwell_description("NVIDIA GeForce RTX 3080 Ti"));
        assert!(!is_nvidia_blackwell_description("NVIDIA GeForce RTX 4090"));
        assert!(!is_nvidia_blackwell_description("NVIDIA RTX 5000 Ada Generation"));
        assert!(!is_nvidia_blackwell_description("NVIDIA Quadro RTX 5000"));
    }

    #[test]
    fn ps_keep_waterfall_default_is_windows_amd_without_barycentrics_only() {
        assert!(!ps_keep_waterfall_default_for(false, false, false));
        assert!(!ps_keep_waterfall_default_for(false, false, true));
        assert!(!ps_keep_waterfall_default_for(true, true, true));
        assert!(!ps_keep_waterfall_default_for(true, false, false));
        assert!(ps_keep_waterfall_default_for(true, false, true));
    }

    #[test]
    fn zero_pieces_splits_tail_into_64kib_chunks() {
        assert_eq!(zero_pieces(100, 0).collect::<Vec<_>>(), Vec::<(u64, u64)>::new());
        assert_eq!(zero_pieces(0, ZEROS_LEN).collect::<Vec<_>>(), [(0, ZEROS_LEN)]);
        assert_eq!(
            zero_pieces(100, 2 * ZEROS_LEN + 7).collect::<Vec<_>>(),
            [(100, ZEROS_LEN), (100 + ZEROS_LEN, ZEROS_LEN), (100 + 2 * ZEROS_LEN, 7)]
        );
    }

    #[test]
    fn only_a_present_the_swap_chain_took_is_counted() {
        use windows::core::HRESULT;
        for refused in [HRESULT(0x087A_0001), HRESULT(0x087A_0008), HRESULT(0x887A_0005_u32 as i32)] {
            assert!(!took_present(refused));
            assert!(!presented(refused));
        }
        assert!(took_present(HRESULT(0)));
        let before = crate::overlay::perf::presents();
        assert!(presented(HRESULT(0)));
        assert!(crate::overlay::perf::presents() > before);
    }

    #[test]
    fn borderless_and_restored_styles_handle_wine_and_visibility() {
        let initial = (WS_OVERLAPPEDWINDOW | WS_VISIBLE).0 as isize;
        let wine = borderless_style(initial, true);
        assert_eq!(wine & (WS_OVERLAPPEDWINDOW.0 as isize), 0);
        assert_ne!(wine & (WS_POPUP.0 as isize), 0);
        assert_ne!(wine & (WS_VISIBLE.0 as isize), 0);
        let native = borderless_style(initial, false);
        assert_eq!(native & (WS_POPUP.0 as isize), 0);
        let restored = restored_style(WS_OVERLAPPEDWINDOW.0 as isize, (WS_POPUP | WS_VISIBLE).0 as isize);
        assert_ne!(restored & (WS_VISIBLE.0 as isize), 0);
    }

    #[test]
    fn close_target_tracks_presentation_window_and_ignores_late_destroy() {
        use std::sync::atomic::AtomicUsize;
        let old = HWND(std::ptr::without_provenance_mut(1));
        let new = HWND(std::ptr::without_provenance_mut(2));
        let shown = AtomicUsize::new(old.0 as usize);
        clear_if_shown(&shown, old);
        assert!(matches_title_window(new, &shown, || Some(new)));
        assert!(!matches_title_window(old, &shown, || Some(new)));
        shown.store(new.0 as usize, Ordering::Release);
        clear_if_shown(&shown, old);
        assert!(matches_title_window(new, &shown, || None));
    }

    #[test]
    fn landable_respects_queue_order() {
        assert_eq!(landable(&[], [0, 0]), 0);
        let line = [
            Some((0, 1)),
            None,
            Some((1, 2)),
            None,
            Some((0, 2)),
        ];
        assert_eq!(landable(&line, [0, 2]), 0);
        assert_eq!(landable(&line, [1, 1]), 2);
        assert_eq!(landable(&line, [2, 1]), 2);
        assert_eq!(landable(&line, [1, 2]), 4);
        assert_eq!(landable(&line, [2, 2]), 5);
    }
}
