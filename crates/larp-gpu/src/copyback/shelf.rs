//! Card-memory ring staging shelf for compute-queue texture readbacks (`NS3-9.4`,
//! clean-room after `20-tequila 4b550463`).
//!
//! When a compute-queue submission writes a CPU-read texture (`k.expo.is_none()`),
//! copying directly into `READBACK` memory stalls the compute queue over PCIe while
//! graphics waits on the compute fence. Instead, the compute tail copies into a lazy
//! 16 MiB `DEFAULT` ring buffer (`shelf`) pre-signal, and a dedicated lazy `COPY`
//! DMA queue waits on the compute fence post-signal and drains `shelf -> k.buffer`
//! (row-tight `CopyBufferRegion` when `row_bytes < row_pitch`). Each [`Room`] stays
//! alive both on `copyback::Back` and in the drain queue until the drain fence
//! retires, so `Room::drop` never frees a slot before the GPU drain completes.
//! Textures written more than once in a frame fall back inline permanently (`twice`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Total ring capacity (16 MiB `DEFAULT` committed buffer).
pub(crate) const SHELF_BYTES: u64 = 16 << 20;

/// Placement alignment for placed subresource footprints (`512` bytes).
pub(crate) const STEP: u64 = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as u64;

/// Maximum idle recycled `(allocator, command_list)` pairs kept for shelf drains.
const MAX_READY_CMDS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    id: u64,
    from: u64,
    to: u64,
    over: bool,
}

/// Byte-range ring allocator with wrap-around and out-of-order completion.
/// Uses strict `< oldest` on wrap and below-oldest allocation so empty and full
/// are never ambiguous.
struct Ring {
    len: u64,
    next: u64,
    ids: u64,
    going: VecDeque<Piece>,
}

impl Ring {
    fn new(len: u64) -> Self {
        Self {
            len,
            next: 0,
            ids: 0,
            going: VecDeque::new(),
        }
    }

    fn take(&mut self, len: u64) -> Option<(u64, u64)> {
        let len = len.max(1).checked_next_multiple_of(STEP)?;
        if len > self.len {
            return None;
        }
        let from = match self.going.front().map(|p| p.from) {
            None => 0,
            Some(oldest) if self.next > oldest && self.next.checked_add(len).is_some_and(|e| e <= self.len) => {
                self.next
            }
            // Never advance up to `oldest`: `next == oldest` would make full look empty.
            Some(oldest) if self.next > oldest && len < oldest => 0,
            Some(oldest) if self.next < oldest && self.next.checked_add(len).is_some_and(|e| e < oldest) => {
                self.next
            }
            _ => return None,
        };
        self.next = from + len;
        self.ids = self.ids.wrapping_add(1).max(1);
        self.going.push_back(Piece {
            id: self.ids,
            from,
            to: self.next,
            over: false,
        });
        Some((self.ids, from))
    }

    fn over(&mut self, id: u64) {
        if let Some(p) = self.going.iter_mut().find(|p| p.id == id) {
            p.over = true;
        }
        // Equivalent to `VecDeque::pop_front_if`, compatible with MSRV 1.88.
        while self.going.front().is_some_and(|p| p.over) {
            let _ = self.going.pop_front();
        }
    }

    fn used(&self) -> u64 {
        self.going.iter().map(|p| p.to - p.from).sum()
    }
}

/// Reservation token for one shelf slice; dropping the last `Arc<Room>` marks
/// the slice complete and reclaims contiguous completed slices at the ring front.
pub(crate) struct Room {
    ring: Arc<Mutex<Ring>>,
    id: u64,
}

impl Drop for Room {
    fn drop(&mut self) {
        lock(&self.ring).over(self.id);
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One post-signal `shelf -> readback` DMA drain descriptor.
pub(crate) struct Drain {
    src: ID3D12Resource,
    src_offset: u64,
    dst: ID3D12Resource,
    dst_offset: u64,
    row_pitch: u32,
    row_bytes: u32,
    rows: u32,
    depth: u32,
    total_bytes: u64,
    // Held alive solely for its `Drop` guard reclaiming the ring slot.
    _room: Arc<Room>,
}

// SAFETY: D3D12 buffer COM handles are free-threaded and `room` is `Send + Sync`.
unsafe impl Send for Drain {}

/// Computes `(row_bytes, total_bytes, row_tight)` policy for a `shelf -> k.buffer` drain.
#[inline]
const fn should_copy_row_tight(row_bytes: u32, row_pitch: u32, rows: u32, depth: u32) -> bool {
    row_bytes > 0 && row_bytes < row_pitch && rows > 0 && depth > 0
}

impl Drain {
    pub(crate) fn new(
        src: ID3D12Resource,
        src_offset: u64,
        dst: ID3D12Resource,
        dst_offset: u64,
        row_pitch: u32,
        row_bytes: u32,
        rows: u32,
        depth: u32,
        total_bytes: u64,
        room: Arc<Room>,
    ) -> Self {
        Self {
            src,
            src_offset,
            dst,
            dst_offset,
            row_pitch,
            row_bytes,
            rows,
            depth,
            total_bytes,
            _room: room,
        }
    }

    /// Records `shelf -> k.buffer` copies on an open `COPY` command list.
    /// Uses row-tight `CopyBufferRegion` calls when `row_bytes < row_pitch` so
    /// row-pitch padding bytes never cross PCIe.
    fn record_copy(&self, list: &ID3D12GraphicsCommandList) {
        if self.total_bytes == 0 {
            return;
        }
        if !should_copy_row_tight(self.row_bytes, self.row_pitch, self.rows, self.depth) {
            // SAFETY: open COPY list; `src` and `dst` are live buffers sized for `total_bytes`.
            unsafe {
                list.CopyBufferRegion(&self.dst, self.dst_offset, &self.src, self.src_offset, self.total_bytes);
            }
            return;
        }
        let pitch = u64::from(self.row_pitch);
        let bytes = u64::from(self.row_bytes);
        let rows = u64::from(self.rows);
        let depth = u64::from(self.depth);
        for slice in 0..depth {
            let slice_base = slice * rows * pitch;
            for row in 0..rows {
                let off = slice_base + row * pitch;
                if off.saturating_add(bytes) <= self.total_bytes {
                    // SAFETY: open COPY list; `off + bytes <= total_bytes` inside both live buffers.
                    unsafe {
                        list.CopyBufferRegion(
                            &self.dst,
                            self.dst_offset + off,
                            &self.src,
                            self.src_offset + off,
                            bytes,
                        );
                    }
                }
            }
        }
    }
}

struct PendingDrain {
    fence_val: u64,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    drains: Vec<Drain>,
}

struct DrainQueue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    next_val: u64,
    ready: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    pending: VecDeque<PendingDrain>,
}

// SAFETY: D3D12 queue/fence/command objects are free-threaded and mutated solely under `Mutex`.
unsafe impl Send for DrainQueue {}

impl DrainQueue {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        };
        // SAFETY: plain COPY queue and fence creation on the live host device.
        let (queue, fence): (ID3D12CommandQueue, ID3D12Fence) = unsafe {
            let q = device.CreateCommandQueue(&desc)?;
            let f = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            (q, f)
        };
        Ok(Self {
            queue,
            fence,
            next_val: 0,
            ready: Vec::new(),
            pending: VecDeque::new(),
        })
    }

    fn acquire_cmd(
        &mut self,
        device: &ID3D12Device,
    ) -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        if let Some((alloc, list)) = self.ready.pop() {
            // SAFETY: recycled entry retired strictly after `fence >= fence_val`.
            unsafe {
                alloc.Reset()?;
                list.Reset(&alloc, None)?;
            }
            return Ok((alloc, list));
        }
        // SAFETY: creates a fresh COPY allocator + open command list.
        unsafe {
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)?;
            Ok((alloc, list))
        }
    }

    fn extract_completed(&mut self) -> Vec<Vec<Drain>> {
        let done = crate::host::fence_completed_value(&self.fence);
        let mut finished = Vec::new();
        while self.pending.front().is_some_and(|p| p.fence_val <= done) {
            if let Some(entry) = self.pending.pop_front() {
                finished.push(entry.drains);
                if self.ready.len() < MAX_READY_CMDS {
                    self.ready.push((entry.alloc, entry.list));
                }
            }
        }
        finished
    }
}

/// Process-wide lazy staging shelf and dedicated async `COPY` drain queue.
pub(crate) struct Shelf {
    buffer: OnceLock<Option<ID3D12Resource>>,
    drain_q: OnceLock<Option<Mutex<DrainQueue>>>,
    pending_count: AtomicUsize,
    ring: Arc<Mutex<Ring>>,
    /// Stage 0 counters: rows staged via shelf, fell back (ring full / OOM), and fell back (>1x/frame).
    pub(crate) shelf_went: AtomicU64,
    pub(crate) shelf_full: AtomicU64,
    pub(crate) shelf_twice: AtomicU64,
}

// SAFETY: `ID3D12Resource` is free-threaded; ring and drain queue are mutex-protected.
unsafe impl Send for Shelf {}
unsafe impl Sync for Shelf {}

impl Default for Shelf {
    fn default() -> Self {
        Self {
            buffer: OnceLock::new(),
            drain_q: OnceLock::new(),
            pending_count: AtomicUsize::new(0),
            ring: Arc::new(Mutex::new(Ring::new(SHELF_BYTES))),
            shelf_went: AtomicU64::new(0),
            shelf_full: AtomicU64::new(0),
            shelf_twice: AtomicU64::new(0),
        }
    }
}

impl Shelf {
    fn make_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: SHELF_BYTES,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: plain committed DEFAULT-heap buffer in COMMON state (implicit promote/decay across COPY & COMPUTE).
        let res = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buf,
            )
        };
        if let Err(e) = res {
            tracing::warn!(error = %e, bytes = SHELF_BYTES, "copyback shelf: DEFAULT staging ring allocation failed");
            return None;
        }
        buf
    }

    fn drain_queue(&self, device: &ID3D12Device) -> Option<&Mutex<DrainQueue>> {
        self.drain_q
            .get_or_init(|| match DrainQueue::new(device) {
                Ok(q) => Some(Mutex::new(q)),
                Err(e) => {
                    tracing::warn!(error = %e, "copyback shelf: COPY drain queue creation failed");
                    None
                }
            })
            .as_ref()
    }

    /// Reserves `len` bytes (rounded up to `STEP`) in the lazy 16 MiB ring.
    /// Returns `None` when buffer creation fails or the ring has insufficient space.
    pub(crate) fn take(&self, device: &ID3D12Device, len: u64) -> Option<(Arc<Room>, &ID3D12Resource, u64)> {
        self.reap_completed();
        let buffer = self.buffer.get_or_init(|| Self::make_buffer(device)).as_ref()?;
        let _ = self.drain_queue(device)?;
        let taken = lock(&self.ring).take(len);
        if taken.is_some() {
            self.shelf_went.fetch_add(1, Relaxed);
        } else {
            self.shelf_full.fetch_add(1, Relaxed);
        }
        let (id, offset) = taken?;
        Some((
            Arc::new(Room {
                ring: Arc::clone(&self.ring),
                id,
            }),
            buffer,
            offset,
        ))
    }

    pub(crate) fn note_twice(&self) {
        self.shelf_twice.fetch_add(1, Relaxed);
    }

    /// Submits `drains` on the dedicated `COPY` queue strictly behind `cmp_fence >= cmp_value`.
    /// On any recording/wait error, drops `drains` outside the lock so ring slots never leak.
    pub(crate) fn submit_drains(
        &self,
        device: &ID3D12Device,
        cmp_fence: &ID3D12Fence,
        cmp_value: u64,
        drains: Vec<Drain>,
    ) {
        if drains.is_empty() {
            return;
        }
        let Some(dq_mutex) = self.drain_queue(device) else {
            drop(drains);
            return;
        };
        let finished = {
            let mut dq = lock(dq_mutex);
            let finished = dq.extract_completed();
            let cmd = match dq.acquire_cmd(device) {
                Ok(pair) => pair,
                Err(e) => {
                    tracing::warn!(error = %e, "copyback shelf: COPY list acquisition failed");
                    self.pending_count.store(dq.pending.len(), Release);
                    drop(dq);
                    drop(finished);
                    drop(drains);
                    return;
                }
            };
            let (alloc, list) = cmd;
            for d in &drains {
                d.record_copy(&list);
            }
            // SAFETY: open COPY list owned exclusively by this submission.
            if let Err(e) = unsafe { list.Close() } {
                tracing::warn!(error = %e, "copyback shelf: COPY drain list close failed");
                self.pending_count.store(dq.pending.len(), Release);
                drop(dq);
                drop(finished);
                drop(drains);
                return;
            }
            // SAFETY: `cmp_value` was already signalled on `COMPUTE` before `after_signal`.
            if let Err(e) = unsafe { crate::host::queue_wait(&dq.queue, cmp_fence, cmp_value) } {
                tracing::warn!(error = %e, cmp_value, "copyback shelf: COPY queue wait failed");
                if dq.ready.len() < MAX_READY_CMDS {
                    dq.ready.push((alloc, list));
                }
                self.pending_count.store(dq.pending.len(), Release);
                drop(dq);
                drop(finished);
                drop(drains);
                return;
            }
            let cmd_list: ID3D12CommandList = list.clone().into();
            // SAFETY: closed COPY list executed on our dedicated COPY queue.
            unsafe { crate::host::queue_execute(&dq.queue, &[Some(cmd_list)]) };
            dq.next_val = dq.next_val.saturating_add(1);
            let fence_val = dq.next_val;
            // SAFETY: signal our own drain fence immediately behind the COPY list.
            if let Err(e) = unsafe { crate::host::queue_signal(&dq.queue, &dq.fence, fence_val) } {
                tracing::warn!(error = %e, fence_val, "copyback shelf: COPY fence signal failed");
            }
            dq.pending.push_back(PendingDrain {
                fence_val,
                alloc,
                list,
                drains,
            });
            self.pending_count.store(dq.pending.len(), Release);
            finished
        };
        // Drop completed `Drain` vectors (and last `Arc<Room>` refs) strictly outside `DrainQueue` lock.
        drop(finished);
    }

    /// Reaps completed drain entries outside the mutex (fast zero-lock return when empty).
    pub(crate) fn reap_completed(&self) {
        if self.pending_count.load(Acquire) == 0 {
            return;
        }
        let Some(dq_mutex) = self.drain_q.get().and_then(Option::as_ref) else {
            return;
        };
        let finished = {
            let mut dq = lock(dq_mutex);
            let finished = dq.extract_completed();
            self.pending_count.store(dq.pending.len(), Release);
            finished
        };
        drop(finished);
    }

    pub(crate) fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.shelf_went.load(Relaxed),
            self.shelf_full.load(Relaxed),
            self.shelf_twice.load(Relaxed),
            lock(&self.ring).used(),
        )
    }

    pub(crate) fn format_line(&self) -> String {
        let (went, full, twice, used) = self.stats();
        format!(
            "copyback shelf: shelf_went={went} shelf_full={full} shelf_twice={twice} used={}KiB",
            used >> 10
        )
    }
}

pub(crate) fn shelf() -> &'static Shelf {
    static SHELF: OnceLock<Shelf> = OnceLock::new();
    SHELF.get_or_init(Shelf::default)
}

pub(crate) fn reap_completed() {
    shelf().reap_completed();
}

pub(crate) fn submit_drains(
    device: &ID3D12Device,
    cmp_fence: &ID3D12Fence,
    cmp_value: u64,
    drains: Vec<Drain>,
) {
    shelf().submit_drains(device, cmp_fence, cmp_value, drains);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_wrap_around_strict_lt_oldest_never_aliases_empty_and_full() {
        let mut r = Ring::new(4 * STEP);
        // Empty accepts exact full capacity.
        let (id1, off1) = r.take(2 * STEP).unwrap();
        assert_eq!(off1, 0);
        let (id2, off2) = r.take(2 * STEP).unwrap();
        assert_eq!(off2, 2 * STEP);
        assert_eq!(r.used(), 4 * STEP);
        assert!(r.take(1).is_none());

        // Freeing first 2 * STEP leaves oldest at 2 * STEP; next == 4 * STEP.
        // Wrap-around MUST reject `len == oldest` (strict `< oldest` prevents empty == full).
        r.over(id1);
        assert_eq!(r.used(), 2 * STEP);
        assert!(r.take(2 * STEP).is_none());
        let (id3, off3) = r.take(STEP).unwrap();
        assert_eq!(off3, 0);
        // Still below oldest (2 * STEP): `next = STEP`, `len = STEP` -> `next + len == oldest` rejected.
        assert!(r.take(STEP).is_none());
        assert_eq!(r.used(), 3 * STEP);

        // Drain remaining entries and verify clean reset back to offset 0.
        r.over(id2);
        r.over(id3);
        assert_eq!(r.used(), 0);
        let (_, off4) = r.take(4 * STEP).unwrap();
        assert_eq!(off4, 0);
    }

    #[test]
    fn ring_out_of_order_over_retains_front_until_head_completes() {
        let mut r = Ring::new(8 * STEP);
        let (id1, _) = r.take(STEP).unwrap();
        let (id2, _) = r.take(STEP).unwrap();
        let (id3, _) = r.take(STEP).unwrap();
        assert_eq!(r.used(), 3 * STEP);

        // Out-of-order completion of tail items must not pop past unfinished head.
        r.over(id3);
        r.over(id2);
        assert_eq!(r.going.len(), 3);
        assert_eq!(r.used(), 3 * STEP);

        // Completing head pops all three contiguous finished pieces.
        r.over(id1);
        assert!(r.going.is_empty());
        assert_eq!(r.used(), 0);
    }

    #[test]
    fn ring_rejects_oversized_and_overflowing_requests() {
        let mut r = Ring::new(2 * STEP);
        assert!(r.take(2 * STEP + 1).is_none());
        assert!(r.take(u64::MAX).is_none());
        assert_eq!(r.used(), 0);
        // Sub-STEP request aligns up to STEP.
        let (id, off) = r.take(1).unwrap();
        assert_eq!(off, 0);
        assert_eq!(r.used(), STEP);
        r.over(id);
        assert_eq!(r.used(), 0);
    }

    #[test]
    fn room_drop_releases_slot_and_row_tight_predicate_matches_pitch() {
        let ring = Arc::new(Mutex::new(Ring::new(2 * STEP)));
        let (id, off) = lock(&ring).take(STEP).unwrap();
        assert_eq!(off, 0);
        let room = Room {
            ring: Arc::clone(&ring),
            id,
        };
        assert_eq!(lock(&ring).used(), STEP);
        drop(room);
        assert_eq!(lock(&ring).used(), 0);

        assert!(should_copy_row_tight(128, 256, 4, 1));
        assert!(!should_copy_row_tight(256, 256, 4, 1));
        assert!(!should_copy_row_tight(0, 256, 4, 1));
        assert!(!should_copy_row_tight(128, 256, 0, 1));
        assert!(!should_copy_row_tight(128, 256, 4, 0));
    }

    #[test]
    fn shelf_counters_track_twice_and_format_line() {
        let s = Shelf::default();
        s.shelf_went.fetch_add(7, Relaxed);
        s.shelf_full.fetch_add(2, Relaxed);
        s.note_twice();
        assert_eq!(s.stats(), (7, 2, 1, 0));
        let line = s.format_line();
        assert!(line.contains("shelf_went=7"));
        assert!(line.contains("shelf_full=2"));
        assert!(line.contains("shelf_twice=1"));
    }
}
