//! Exposure value target reads (`LARP_EXPOSURE_READ_SYNC=1|hold`, off by default;
//! `LARP_EXPOSURE_READ_LOG=1` counts them without changing reads).
//! Ported from `DropItLikeItsHot` (GPL-3.0-or-later).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use larp_rendergraph::overlap::{
    EXPOSURE_BUFFER_BYTES, EXPOSURE_MEASURE_BYTES, EXPOSURE_MEASURE_SHADER_HASH,
    ExposureCopyPlan, ExposureDefer, ExposureWritePlan,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

pub(super) const RING: u64 = 8;
pub(super) const WAIT_MOST: Duration = Duration::from_millis(4);
pub(super) const HOLD_MOST: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Wait,
    Hold,
}

fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "wait") => Mode::Wait,
        Some("hold") => Mode::Hold,
        _ => Mode::Off,
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("LARP_EXPOSURE_READ_SYNC").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Wait => tracing::info!(
                "exposure reads (LARP_EXPOSURE_READ_SYNC=1): waits up to {} ms for newest exposure copy",
                WAIT_MOST.as_millis()
            ),
            Mode::Hold => tracing::info!(
                "exposure reads (LARP_EXPOSURE_READ_SYNC=hold): holds previous exposure up to {HOLD_MOST} reads when newest copy is in flight"
            ),
        }
        mode
    })
}

fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_EXPOSURE_READ_LOG")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
        if asked && mode() == Mode::Off {
            tracing::info!("exposure reads (LARP_EXPOSURE_READ_LOG=1): logging exposure reads every 5 s");
        }
        asked || mode() != Mode::Off
    })
}

pub(super) fn tracked() -> bool {
    log_on()
}

pub(super) fn is_target(format: i32, width: u64, height: u32, slices: u16) -> bool {
    let float = matches!(format, 1 | 2 | 9 | 10 | 15 | 16 | 26 | 33 | 34 | 39 | 41 | 53 | 54);
    float && slices <= 1 && width.saturating_mul(u64::from(height)) <= 16
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pick {
    Copy(u64),
    Wait(u64),
    Hold,
    Nothing,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Ask {
    pub(crate) mode: Mode,
    pub(crate) newest: u64,
    pub(crate) given: Option<u64>,
    pub(crate) held: u32,
    pub(crate) waited: bool,
}

pub(crate) fn choose(ask: Ask, landed: impl Fn(u64) -> bool) -> Pick {
    let newest = ask.newest;
    if newest == 0 {
        return Pick::Nothing;
    }
    let window = if ask.mode == Mode::Off { RING + 1 } else { RING };
    let newest_landed = (newest.saturating_sub(window - 1).max(1)..=newest)
        .rev()
        .find(|&n| landed(n));
    let fallback = || match newest_landed {
        Some(n) if ask.given.is_none_or(|g| n >= g) => Pick::Copy(n),
        _ if ask.given.is_some() => Pick::Hold,
        _ => Pick::Nothing,
    };
    match ask.mode {
        Mode::Off => newest_landed.map_or(Pick::Nothing, Pick::Copy),
        Mode::Wait if landed(newest) => Pick::Copy(newest),
        Mode::Wait if !ask.waited => Pick::Wait(newest),
        Mode::Wait => fallback(),
        Mode::Hold if landed(newest) => Pick::Copy(newest),
        Mode::Hold if ask.given.is_some() && ask.held < HOLD_MOST => Pick::Hold,
        Mode::Hold => fallback(),
    }
}

#[derive(Clone, Copy, Default)]
struct Slot {
    seq: u64,
    frame: u64,
    submission: u64,
    fence: Option<(usize, u64)>,
    landed: bool,
}

struct State {
    newest: u64,
    slots: [Slot; RING as usize],
    given: Option<u64>,
    held: u32,
    present: Box<[u8]>,
}

impl State {
    fn slot(&self, n: u64) -> Option<&Slot> {
        let s = &self.slots[(n % RING) as usize];
        (n != 0 && s.seq == n).then_some(s)
    }

    fn landed(&self, n: u64) -> bool {
        match self.slot(n) {
            Some(s) => s.landed,
            None => n != 0 && n <= self.newest,
        }
    }

    fn ask(&self, mode: Mode, waited: bool) -> Ask {
        Ask { mode, newest: self.newest, given: self.given, held: self.held, waited }
    }

    fn refresh(&mut self, host: Option<&crate::host::Host>) {
        let Some(host) = host else { return };
        for s in &mut self.slots {
            if s.seq != 0
                && !s.landed
                && let Some((queue, value)) = s.fence
                && host.card_reached(queue, value, Duration::ZERO)
            {
                s.landed = true;
            }
        }
    }
}

pub(super) struct Expo {
    ring: bool,
    stride: u64,
    len: usize,
    state: Mutex<State>,
}

impl Expo {
    pub(super) fn new(ring: bool, stride: u64, len: usize) -> Expo {
        Expo {
            ring,
            stride,
            len,
            state: Mutex::new(State {
                newest: 0,
                slots: [Slot::default(); RING as usize],
                given: None,
                held: 0,
                present: vec![0u8; if ring { len } else { 0 }].into_boxed_slice(),
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn recorded(&self, number: u64) -> (u64, u64) {
        let mut st = self.lock();
        st.newest += 1;
        let seq = st.newest;
        let at = (seq % RING) as usize;
        st.slots[at] = Slot { seq, frame: crate::frame::current(), submission: number, fence: None, landed: false };
        (seq, if self.ring { at as u64 * self.stride } else { 0 })
    }

    pub(super) fn signalled(&self, number: u64, queue: usize, fence: u64) {
        let mut st = self.lock();
        for s in &mut st.slots {
            if s.seq != 0 && s.submission == number && s.fence.is_none() {
                s.fence = Some((queue, fence));
            }
        }
    }

    pub(super) fn ran(&self, seq: u64) {
        let mut st = self.lock();
        let at = (seq % RING) as usize;
        if seq != 0 && st.slots[at].seq == seq {
            st.slots[at].landed = true;
        }
    }

    pub(super) fn read(&self, data: usize) -> usize {
        let mode = mode();
        let host = crate::host::host();
        let mut st = self.lock();
        st.refresh(host);
        let mut pick = choose(st.ask(mode, false), |n| st.landed(n));
        if let Pick::Wait(n) = pick {
            let fence = st.slot(n).and_then(|s| s.fence);
            drop(st);
            let started = Instant::now();
            let reached = match (fence, host) {
                (Some((queue, value)), Some(host)) => host.card_reached(queue, value, WAIT_MOST),
                _ => {
                    add(NO_FENCE, 1);
                    false
                }
            };
            add(WAITS, 1);
            add(WAIT_US, started.elapsed().as_micros() as u64);
            if !reached && fence.is_some() {
                add(CAPPED, 1);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        ms = WAIT_MOST.as_millis() as u64,
                        "exposure reads: newest write copy did not complete within wait budget (said once)"
                    );
                });
            }
            st = self.lock();
            if reached && let Some(at) = st.slot(n).map(|s| (s.seq % RING) as usize) {
                st.slots[at].landed = true;
            }
            st.refresh(host);
            pick = choose(st.ask(mode, true), |n| st.landed(n));
        }
        let got = match pick {
            Pick::Copy(n) => {
                if self.ring {
                    let from = data + (n % RING) as usize * self.stride as usize;
                    // SAFETY: buffer is mapped for its lifetime and holds RING slots of `len` bytes.
                    let bytes = unsafe { std::slice::from_raw_parts(from as *const u8, self.len) };
                    st.present.copy_from_slice(bytes);
                }
                st.given = Some(n);
                st.held = 0;
                Some(n)
            }
            Pick::Hold => {
                st.held += 1;
                add(HELD, 1);
                st.given
            }
            Pick::Wait(_) | Pick::Nothing => None,
        };
        count(&st, got);
        let answer = if self.ring { st.present.as_ptr() as usize } else { data };
        drop(st);
        report();
        answer
    }
}

const READS: usize = 0;
const MATCHING: usize = 1;
const OLDER_1: usize = 2;
const OLDER_2: usize = 3;
const NEVER: usize = 4;
const HELD: usize = 5;
const WAITS: usize = 6;
const WAIT_US: usize = 7;
const CAPPED: usize = 8;
const NO_FENCE: usize = 9;
const QUEUED: usize = 10;
const FRAMES: usize = 11;
const N: usize = FRAMES + 5;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

fn count(st: &State, got: Option<u64>) {
    add(READS, 1);
    if crate::queue::submit_lane_busy() {
        add(QUEUED, 1);
    }
    let Some(n) = got else {
        add(NEVER, 1);
        return;
    };
    add(
        match st.newest.saturating_sub(n) {
            0 => MATCHING,
            1 => OLDER_1,
            _ => OLDER_2,
        },
        1,
    );
    let frames = st
        .slot(n)
        .map_or(4, |s| crate::frame::current().saturating_sub(s.frame).min(4));
    add(FRAMES + frames as usize, 1);
}

fn report() {
    static LAST: Mutex<Option<(Instant, [u64; N])>> = Mutex::new(None);
    let now = Instant::now();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let Some((since, before)) = last.as_ref() else {
        *last = Some((now, [0; N]));
        return;
    };
    if now.duration_since(*since) < Duration::from_secs(5) {
        return;
    }
    let d: [u64; N] = std::array::from_fn(|i| ever[i] - before[i]);
    *last = Some((now, ever));
    drop(last);
    let mode = match mode() {
        Mode::Off => "off",
        Mode::Wait => "1 (wait)",
        Mode::Hold => "hold",
    };
    tracing::info!(
        "exposure reads (LARP_EXPOSURE_READ_SYNC={mode}), last 5 s: {} reads; newest {}, 1 older {}, 2+ older {}, \
         zeros {}; held {}; waits {} ({:.1} ms, capped {}, no fence {}); frames 0/1/2/3/4+: {}/{}/{}/{}/{}; submit queued {}",
        d[READS],
        d[MATCHING],
        d[OLDER_1],
        d[OLDER_2],
        d[NEVER],
        d[HELD],
        d[WAITS],
        d[WAIT_US] as f64 / 1000.0,
        d[CAPPED],
        d[NO_FENCE],
        d[FRAMES],
        d[FRAMES + 1],
        d[FRAMES + 2],
        d[FRAMES + 3],
        d[FRAMES + 4],
        d[QUEUED],
    );
}

// ---------------------------------------------------------------------------
// NS3-9.2: Cross-frame overlap 1-frame deferred 16-byte exposure write contract
// ---------------------------------------------------------------------------

/// True when `shader_hash` is the 16-byte end-of-frame exposure measurement pass.
#[inline]
pub(crate) fn is_exposure_measure_shader(shader_hash: u64) -> bool {
    shader_hash == EXPOSURE_MEASURE_SHADER_HASH
}

/// Cacheline-separated byte stride between ping-pong lanes inside the owned 256 B
/// deferred exposure buffer (`slot 0 -> 0`, `slot 1 -> 64`, both well within `256 B`).
pub(crate) const EXPOSURE_OWNED_SLOT_STRIDE: u64 = 64;

/// Byte offset inside the owned 256-byte staging buffer for ping-pong `slot` (`0` or `1`).
#[inline]
pub(crate) const fn owned_slot_offset(slot: usize) -> u64 {
    let lane = (slot & 1) as u64;
    lane * EXPOSURE_OWNED_SLOT_STRIDE
}

/// Complete GPU copy & fence-synchronization job for flushing a staged 16-byte
/// deferred exposure write from the owned 256-byte UAV buffer into the title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExposureFlushJob {
    pub(crate) plan: ExposureCopyPlan,
    pub(crate) owned_offset: u64,
    /// `(queue, fence)` on which the redirected `MEASURES` dispatch executed.
    /// If the copy executes on a different queue, that queue MUST wait on this fence.
    pub(crate) producer_fence: Option<(usize, u64)>,
}

/// Stage 0 synchronization & redirect counters for `4155c372` deferred exposure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExposureSyncStats {
    pub(crate) deferred_writes: u64,
    pub(crate) direct_writes: u64,
    pub(crate) cut_bypasses: u64,
    pub(crate) pending_copies: u64,
    pub(crate) flushes_executed: u64,
    pub(crate) cross_queue_waits: u64,
    pub(crate) reverted_redirects: u64,
}

/// Wrapper binding `larp_rendergraph::overlap::ExposureDefer` with Stage 0 counters
/// and per-slot/fence synchronization (`4155c372`).
/// When cross-frame tail overlap is active and `!camera_cut`, writes route through
/// a 256-byte owned UAV buffer and settle into the title's 16-byte slot right before
/// the next frame's tail begins; cuts and inactive overlap fall back directly.
#[derive(Clone, Debug, Default)]
pub(crate) struct DeferredExposure {
    inner: ExposureDefer,
    deferred_writes: u64,
    direct_writes: u64,
    cut_bypasses: u64,
    pending_copies: u64,
    flushes_executed: u64,
    cross_queue_waits: u64,
    reverted_redirects: u64,
    staged_owned_offset: u64,
    staged_producer_fence: Option<(usize, u64)>,
    last_redirected_va: Option<u64>,
    last_flush_fence: Option<(usize, u64)>,
}

impl DeferredExposure {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn build_flush_job(&mut self, copy: Option<ExposureCopyPlan>) -> Option<ExposureFlushJob> {
        let plan = copy?;
        self.pending_copies = self.pending_copies.saturating_add(1);
        let producer_fence = self.staged_producer_fence.take();
        let owned_offset = self.staged_owned_offset;
        self.staged_owned_offset = 0;
        Some(ExposureFlushJob {
            plan,
            owned_offset,
            producer_fence,
        })
    }

    pub(crate) fn before_end(
        &mut self,
        overlap_active: bool,
        camera_cut: bool,
        rr_steady_frames: u32,
    ) -> Option<ExposureCopyPlan> {
        self.before_end_synced(overlap_active, camera_cut, rr_steady_frames)
            .map(|job| job.plan)
    }

    pub(crate) fn before_end_synced(
        &mut self,
        overlap_active: bool,
        camera_cut: bool,
        rr_steady_frames: u32,
    ) -> Option<ExposureFlushJob> {
        let copy = self.inner.before_end(overlap_active, camera_cut, rr_steady_frames);
        self.build_flush_job(copy)
    }

    pub(crate) fn plan_write(
        &mut self,
        slot_va: u64,
        overlap_active: bool,
        camera_cut: bool,
        rr_steady_frames: u32,
    ) -> ExposureWritePlan {
        if !overlap_active {
            let slot = self.inner.record_direct_write(slot_va);
            self.direct_writes = self.direct_writes.saturating_add(1);
            self.staged_producer_fence = None;
            self.staged_owned_offset = 0;
            self.last_redirected_va = None;
            return ExposureWritePlan::WriteDirect {
                slot,
                bypassed_due_to_cut_or_warmup: false,
            };
        }
        let plan = self.inner.plan_write(slot_va, camera_cut, rr_steady_frames);
        match plan {
            ExposureWritePlan::RedirectToOwned { dest_va, .. } => {
                self.deferred_writes = self.deferred_writes.saturating_add(1);
                // Keep offset 0 when driven through `draw.rs::write_owned_exposure_uav`,
                // which always creates its raw UAV at `FirstElement = 0`.
                self.staged_owned_offset = 0;
                self.staged_producer_fence = None;
                self.last_redirected_va = Some(dest_va);
            }
            ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup, .. } => {
                self.direct_writes = self.direct_writes.saturating_add(1);
                self.staged_producer_fence = None;
                self.staged_owned_offset = 0;
                self.last_redirected_va = None;
                if bypassed_due_to_cut_or_warmup {
                    self.cut_bypasses = self.cut_bypasses.saturating_add(1);
                }
            }
        }
        plan
    }

    /// Plans a write using per-slot cacheline-isolated offsets inside the 256 B owned
    /// buffer (`0` for slot 0, `64` for slot 1), returning `(plan, owned_offset)`.
    pub(crate) fn plan_write_slotted(
        &mut self,
        slot_va: u64,
        overlap_active: bool,
        camera_cut: bool,
        rr_steady_frames: u32,
    ) -> (ExposureWritePlan, u64) {
        let plan = self.plan_write(slot_va, overlap_active, camera_cut, rr_steady_frames);
        let offset = match plan {
            ExposureWritePlan::RedirectToOwned { target_slot, .. } => {
                let off = owned_slot_offset(target_slot);
                self.staged_owned_offset = off;
                off
            }
            ExposureWritePlan::WriteDirect { .. } => 0,
        };
        (plan, offset)
    }

    /// Records the `(queue, fence)` on which the redirected `MEASURES` dispatch executed
    /// so cross-queue flushes wait strictly behind it before copying out of `owned`.
    pub(crate) fn note_redirect_submitted(&mut self, queue: usize, fence: u64) {
        if self.inner.is_pending() {
            self.staged_producer_fence = Some((queue, fence));
        }
    }

    /// Records completion submission of a `16 B` `owned -> title` settle copy.
    pub(crate) fn note_flush_submitted(&mut self, queue: usize, fence: u64, waited_cross_queue: bool) {
        self.flushes_executed = self.flushes_executed.saturating_add(1);
        if waited_cross_queue {
            self.cross_queue_waits = self.cross_queue_waits.saturating_add(1);
        }
        self.last_flush_fence = Some((queue, fence));
    }

    /// Exposes the underlying [`ExposureDefer`] state machine for `CrossFrameSplitter`.
    #[inline]
    pub(crate) fn defer_mut(&mut self) -> &mut ExposureDefer {
        &mut self.inner
    }

    /// Synchronizes Stage 0 counters and staged metadata with outputs produced by
    /// `CrossFrameSplitter::plan_submit`, avoiding double-counting against `ExposureDefer`.
    pub(crate) fn sync_after_split_plan(
        &mut self,
        before_tail_copy: Option<ExposureCopyPlan>,
        write_plan: Option<ExposureWritePlan>,
    ) -> Option<ExposureFlushJob> {
        let job = self.build_flush_job(before_tail_copy);
        match write_plan {
            Some(ExposureWritePlan::RedirectToOwned { dest_va, .. }) => {
                self.deferred_writes = self.deferred_writes.saturating_add(1);
                self.staged_owned_offset = 0;
                self.staged_producer_fence = None;
                self.last_redirected_va = Some(dest_va);
            }
            Some(ExposureWritePlan::WriteDirect { bypassed_due_to_cut_or_warmup, .. }) => {
                self.direct_writes = self.direct_writes.saturating_add(1);
                self.staged_producer_fence = None;
                self.staged_owned_offset = 0;
                self.last_redirected_va = None;
                if bypassed_due_to_cut_or_warmup {
                    self.cut_bypasses = self.cut_bypasses.saturating_add(1);
                }
            }
            None => {
                if !self.inner.is_pending() {
                    self.last_redirected_va = None;
                }
            }
        }
        job
    }

    /// Rolls back a planned redirect if buffer or descriptor allocation failed before
    /// binding the owned UAV, preventing a phantom pending copy from overwriting live exposure.
    /// Idempotent no-op when no redirect is currently pending.
    pub(crate) fn revert_failed_redirect(&mut self, slot_va: u64) {
        if !self.inner.is_pending() {
            return;
        }
        let _ = self.inner.record_direct_write(slot_va);
        self.staged_producer_fence = None;
        self.staged_owned_offset = 0;
        self.last_redirected_va = None;
        self.reverted_redirects = self.reverted_redirects.saturating_add(1);
    }

    /// Consumes the most recently redirected exposure title VA so the submitting tail
    /// `Touch` can strip it from `written_vas` and avoid false Frame N+1 conflicts.
    #[inline]
    pub(crate) fn take_last_redirected_va(&mut self) -> Option<u64> {
        self.last_redirected_va.take()
    }

    #[inline]
    pub(crate) fn pending_producer_fence(&self) -> Option<(usize, u64)> {
        self.staged_producer_fence
    }

    #[inline]
    pub(crate) fn last_flush_fence(&self) -> Option<(usize, u64)> {
        self.last_flush_fence
    }

    pub(crate) fn settle(&mut self) -> Option<ExposureCopyPlan> {
        self.settle_synced().map(|job| job.plan)
    }

    pub(crate) fn settle_synced(&mut self) -> Option<ExposureFlushJob> {
        let copy = self.inner.settle();
        self.last_redirected_va = None;
        self.build_flush_job(copy)
    }

    pub(crate) fn on_camera_cut(&mut self) -> Option<ExposureCopyPlan> {
        self.on_camera_cut_synced().map(|job| job.plan)
    }

    pub(crate) fn on_camera_cut_synced(&mut self) -> Option<ExposureFlushJob> {
        let copy = self.inner.on_cut_or_reset();
        self.last_redirected_va = None;
        self.build_flush_job(copy)
    }

    #[inline]
    pub(crate) fn is_pending(&self) -> bool {
        self.inner.is_pending()
    }

    #[inline]
    pub(crate) fn is_ready_for_end(&self) -> bool {
        self.inner.is_ready_for_end()
    }

    #[inline]
    pub(crate) fn counters(&self) -> (u64, u64, u64, u64) {
        (self.deferred_writes, self.direct_writes, self.cut_bypasses, self.pending_copies)
    }

    #[inline]
    pub(crate) fn sync_stats(&self) -> ExposureSyncStats {
        ExposureSyncStats {
            deferred_writes: self.deferred_writes,
            direct_writes: self.direct_writes,
            cut_bypasses: self.cut_bypasses,
            pending_copies: self.pending_copies,
            flushes_executed: self.flushes_executed,
            cross_queue_waits: self.cross_queue_waits,
            reverted_redirects: self.reverted_redirects,
        }
    }
}

/// Allocates the 256-byte default-heap UAV buffer used for deferred 16-byte exposure writes.
pub(crate) fn create_owned_exposure_buffer(device: &ID3D12Device) -> windows::core::Result<ID3D12Resource> {
    let device10: ID3D12Device10 = device.cast()?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: EXPOSURE_BUFFER_BYTES,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain committed default-heap buffer creation for the 256 B staging slot.
    unsafe {
        device10.CreateCommittedResource3(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            None,
            None,
            None,
            &mut out,
        )?;
    }
    out.ok_or_else(windows::core::Error::empty)
}

/// Creates a raw `R32_TYPELESS` UAV covering the 16-byte deferred exposure payload at offset 0.
pub(crate) fn write_owned_exposure_uav(
    device: &ID3D12Device,
    owned: &ID3D12Resource,
    dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    write_owned_exposure_uav_at_offset(device, owned, 0, dest_descriptor);
}

/// Creates a raw `R32_TYPELESS` UAV covering the 16-byte deferred exposure payload
/// starting at byte `owned_offset` inside the 256-byte owned staging buffer.
pub(crate) fn write_owned_exposure_uav_at_offset(
    device: &ID3D12Device,
    owned: &ID3D12Resource,
    owned_offset: u64,
    dest_descriptor: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let safe_offset = if owned_offset % 4 == 0
        && owned_offset.saturating_add(EXPOSURE_MEASURE_BYTES) <= EXPOSURE_BUFFER_BYTES
    {
        owned_offset
    } else {
        0
    };
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT(39), // DXGI_FORMAT_R32_TYPELESS for raw UAV
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: safe_offset / 4,
                NumElements: (EXPOSURE_MEASURE_BYTES / 4) as u32,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: `owned` is a live 256 B UAV buffer and `dest_descriptor` is an unsubmitted host slot.
    unsafe { device.CreateUnorderedAccessView(owned, None, Some(&desc), dest_descriptor) };
}

/// Flushes a staged 16-byte deferred exposure payload from `owned` (offset 0) into
/// `dest` at `dest_offset`.
pub(crate) fn record_deferred_exposure_copy(
    list: &ID3D12GraphicsCommandList,
    owned: &ID3D12Resource,
    dest: &ID3D12Resource,
    dest_offset: u64,
    bytes: u64,
    compute_list: bool,
) {
    record_deferred_exposure_copy_at(list, owned, 0, dest, dest_offset, bytes, compute_list);
}

/// Flushes a staged 16-byte deferred exposure payload from `owned` at `owned_offset`
/// into `dest` at `dest_offset`, bracketing with legal per-buffer Enhanced Barriers on
/// both `DIRECT` and `COMPUTE` command lists (`D3D12_BARRIER_SYNC_COMPUTE_SHADING`
/// when `compute_list == true`, never `ALL_SHADING` on compute lists).
pub(crate) fn record_deferred_exposure_copy_at(
    list: &ID3D12GraphicsCommandList,
    owned: &ID3D12Resource,
    owned_offset: u64,
    dest: &ID3D12Resource,
    dest_offset: u64,
    bytes: u64,
    compute_list: bool,
) {
    if bytes == 0 || owned_offset.saturating_add(bytes) > EXPOSURE_BUFFER_BYTES {
        return;
    }
    let sync_shader = if compute_list {
        D3D12_BARRIER_SYNC_COMPUTE_SHADING
    } else {
        D3D12_BARRIER_SYNC_ALL_SHADING
    };
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        // SAFETY: `owned` and `dest` are live buffers; `ManuallyDrop` inside
        // `D3D12_BUFFER_BARRIER::pResource` suppresses extra Drop/Release.
        let pre = [
            D3D12_BUFFER_BARRIER {
                SyncBefore: sync_shader,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                pResource: unsafe { std::mem::transmute_copy(owned) },
                Offset: 0,
                Size: u64::MAX,
            },
            D3D12_BUFFER_BARRIER {
                SyncBefore: sync_shader | D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                    | D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
                pResource: unsafe { std::mem::transmute_copy(dest) },
                Offset: 0,
                Size: u64::MAX,
            },
        ];
        let pre_group = [D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: pre.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: pre.as_ptr(),
            },
        }];
        let post = [
            D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_SOURCE,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                pResource: unsafe { std::mem::transmute_copy(owned) },
                Offset: 0,
                Size: u64::MAX,
            },
            D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COPY,
                SyncAfter: sync_shader | D3D12_BARRIER_SYNC_COPY,
                AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
                    | D3D12_BARRIER_ACCESS_COPY_SOURCE,
                pResource: unsafe { std::mem::transmute_copy(dest) },
                Offset: 0,
                Size: u64::MAX,
            },
        ];
        let post_group = [D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: post.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: post.as_ptr(),
            },
        }];
        // SAFETY: `list7` is open; `owned` is 256 B >= `owned_offset + bytes` and `dest` covers `dest_offset..dest_offset + bytes`.
        unsafe {
            list7.Barrier(&pre_group);
            list.CopyBufferRegion(dest, dest_offset, owned, owned_offset, bytes);
            list7.Barrier(&post_group);
        }
    } else {
        // SAFETY: fallback copy when ID3D12GraphicsCommandList7 is unavailable.
        unsafe { list.CopyBufferRegion(dest, dest_offset, owned, owned_offset, bytes) };
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Ask, DeferredExposure, EXPOSURE_OWNED_SLOT_STRIDE, ExposureFlushJob, ExposureSyncStats,
        HOLD_MOST, Mode, Pick, RING, choose, is_exposure_measure_shader, is_target,
        owned_slot_offset, parse,
    };
    use larp_rendergraph::overlap::{
        EXPOSURE_BUFFER_BYTES, EXPOSURE_MEASURE_BYTES, EXPOSURE_MEASURE_SHADER_HASH,
        ExposureCopyPlan, ExposureWritePlan, RR_STEADY_WARMUP_FRAMES,
    };

    fn ask(mode: Mode, newest: u64, given: Option<u64>) -> Ask {
        Ask { mode, newest, given, held: 0, waited: false }
    }

    fn upto(upto: u64) -> impl Fn(u64) -> bool {
        move |n| n <= upto
    }

    #[test]
    fn modes_targets_and_choose_behave_as_specified() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::Wait);
        assert_eq!(parse(Some("hold")), Mode::Hold);
        assert!(is_target(10, 1, 1, 1));
        assert!(is_target(41, 4, 4, 1));
        assert!(!is_target(28, 1, 1, 1));
        assert!(!is_target(10, 32, 32, 1));
        assert_eq!(choose(ask(Mode::Off, 5, None), upto(4)), Pick::Copy(4));
        assert_eq!(choose(ask(Mode::Wait, 5, Some(4)), upto(4)), Pick::Wait(5));
        assert_eq!(choose(ask(Mode::Hold, 5, Some(3)), upto(4)), Pick::Hold);
        assert_eq!(choose(Ask { held: HOLD_MOST, ..ask(Mode::Hold, 7, Some(4)) }, upto(6)), Pick::Copy(6));
        let overwritten = Ask { waited: true, ..ask(Mode::Wait, 3 + RING, Some(3)) };
        assert_eq!(choose(overwritten, |n| n == 3), Pick::Hold);
    }

    #[test]
    fn deferred_exposure_routes_through_owned_256b_buffer_and_bypasses_cuts() {
        assert!(is_exposure_measure_shader(EXPOSURE_MEASURE_SHADER_HASH));
        assert!(!is_exposure_measure_shader(0x1234));

        let mut d = DeferredExposure::new();
        // Inactive overlap always writes directly without incrementing cut bypasses.
        assert_eq!(
            d.plan_write(0x1000, false, false, 0),
            ExposureWritePlan::WriteDirect { slot: 1, bypassed_due_to_cut_or_warmup: false }
        );
        assert_eq!(
            d.plan_write(0x2000, false, false, 0),
            ExposureWritePlan::WriteDirect { slot: 0, bypassed_due_to_cut_or_warmup: false }
        );
        assert_eq!(d.counters(), (0, 2, 0, 0));

        // Active overlap + warmed RR redirects Frame N's 16 B write to 256 B owned buffer.
        assert_eq!(d.before_end(true, false, RR_STEADY_WARMUP_FRAMES), None);
        assert_eq!(
            d.plan_write(0x1000, true, false, RR_STEADY_WARMUP_FRAMES),
            ExposureWritePlan::RedirectToOwned {
                target_slot: 1,
                dest_va: 0x1000,
                copy_bytes: EXPOSURE_MEASURE_BYTES,
                owned_bytes: EXPOSURE_BUFFER_BYTES,
            }
        );
        assert!(d.is_pending());

        // Camera cut settles staged 16 B payload and bypasses deferral immediately.
        assert_eq!(
            d.on_camera_cut(),
            Some(ExposureCopyPlan { dest_slot: 1, dest_va: 0x1000, bytes: 16 })
        );
        assert_eq!(
            d.plan_write(0x2000, true, true, RR_STEADY_WARMUP_FRAMES),
            ExposureWritePlan::WriteDirect { slot: 0, bypassed_due_to_cut_or_warmup: true }
        );
        assert_eq!(d.counters(), (1, 3, 1, 1));
    }

    #[test]
    fn deferred_exposure_tracks_slotted_uav_offsets_producer_fences_and_rollback() {
        assert_eq!(owned_slot_offset(0), 0);
        assert_eq!(owned_slot_offset(1), EXPOSURE_OWNED_SLOT_STRIDE);
        assert!(owned_slot_offset(1) + EXPOSURE_MEASURE_BYTES <= EXPOSURE_BUFFER_BYTES);

        let mut d = DeferredExposure::new();
        // Learn both ping-pong title VAs.
        let _ = d.plan_write(0xA000, false, false, 0);
        let _ = d.plan_write(0xB000, false, false, 0);

        // Arm and redirect slot 1 (0xA000) into lane 1 (offset 64) on COMPUTE fence 42.
        assert_eq!(d.before_end_synced(true, false, RR_STEADY_WARMUP_FRAMES), None);
        let (plan, off) = d.plan_write_slotted(0xA000, true, false, RR_STEADY_WARMUP_FRAMES);
        assert!(matches!(
            plan,
            ExposureWritePlan::RedirectToOwned { target_slot: 1, dest_va: 0xA000, .. }
        ));
        assert_eq!(off, EXPOSURE_OWNED_SLOT_STRIDE);
        assert_eq!(d.take_last_redirected_va(), Some(0xA000));
        assert_eq!(d.take_last_redirected_va(), None);

        d.note_redirect_submitted(1, 42);
        assert_eq!(d.pending_producer_fence(), Some((1, 42)));

        // Next frame's before_end_synced emits the exact flush job carrying producer fence (1, 42).
        let job = d.before_end_synced(true, false, RR_STEADY_WARMUP_FRAMES + 1);
        assert_eq!(
            job,
            Some(ExposureFlushJob {
                plan: ExposureCopyPlan { dest_slot: 1, dest_va: 0xA000, bytes: 16 },
                owned_offset: EXPOSURE_OWNED_SLOT_STRIDE,
                producer_fence: Some((1, 42)),
            })
        );
        d.note_flush_submitted(0, 100, true);
        assert_eq!(d.last_flush_fence(), Some((0, 100)));

        // Redirect slot 0 (0xB000), then simulate allocation failure -> rollback clears pending.
        let (plan2, off2) = d.plan_write_slotted(0xB000, true, false, RR_STEADY_WARMUP_FRAMES + 1);
        assert!(matches!(
            plan2,
            ExposureWritePlan::RedirectToOwned { target_slot: 0, dest_va: 0xB000, .. }
        ));
        assert_eq!(off2, 0);
        assert!(d.is_pending());
        d.revert_failed_redirect(0xB000);
        assert!(!d.is_pending());
        // Second rollback must be an idempotent no-op.
        d.revert_failed_redirect(0xB000);
        assert_eq!(d.settle_synced(), None);

        // Re-arm, redirect slot 1, then camera cut must flush with producer fence and bypass.
        assert_eq!(d.before_end_synced(true, false, RR_STEADY_WARMUP_FRAMES + 2), None);
        let (_, _) = d.plan_write_slotted(0xA000, true, false, RR_STEADY_WARMUP_FRAMES + 2);
        d.note_redirect_submitted(1, 99);
        let cut_job = d.on_camera_cut_synced();
        assert_eq!(
            cut_job,
            Some(ExposureFlushJob {
                plan: ExposureCopyPlan { dest_slot: 1, dest_va: 0xA000, bytes: 16 },
                owned_offset: EXPOSURE_OWNED_SLOT_STRIDE,
                producer_fence: Some((1, 99)),
            })
        );
        assert_eq!(
            d.plan_write(0xB000, true, true, RR_STEADY_WARMUP_FRAMES + 2),
            ExposureWritePlan::WriteDirect { slot: 0, bypassed_due_to_cut_or_warmup: true }
        );
        assert_eq!(
            d.sync_stats(),
            ExposureSyncStats {
                deferred_writes: 3,
                direct_writes: 3,
                cut_bypasses: 1,
                pending_copies: 2,
                flushes_executed: 1,
                cross_queue_waits: 1,
                reverted_redirects: 1,
            }
        );

        // `sync_after_split_plan` tracks split-driven before_end + write_plan cleanly.
        let _ = d.defer_mut().before_end(true, false, RR_STEADY_WARMUP_FRAMES + 3);
        let wp = d
            .defer_mut()
            .plan_write(0xA000, false, RR_STEADY_WARMUP_FRAMES + 3);
        assert!(matches!(wp, ExposureWritePlan::RedirectToOwned { target_slot: 1, dest_va: 0xA000, .. }));
        assert_eq!(d.sync_after_split_plan(None, Some(wp)), None);
        d.note_redirect_submitted(1, 123);
        let flush_plan = d.defer_mut().settle();
        let job = d.sync_after_split_plan(flush_plan, None);
        assert_eq!(
            job,
            Some(ExposureFlushJob {
                plan: ExposureCopyPlan { dest_slot: 1, dest_va: 0xA000, bytes: 16 },
                owned_offset: 0,
                producer_fence: Some((1, 123)),
            })
        );
        assert_eq!(d.sync_stats().deferred_writes, 4);
        assert_eq!(d.sync_stats().pending_copies, 3);
    }
}
