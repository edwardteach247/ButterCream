//! `NS3-0.8`: Zero-wait 4-slot D3D12 hardware GPU timestamp ring feeding
//! `present_pacer::note_hw_gpu_us()` on non-Reflex runs (all AMD GPUs, all
//! Intel GPUs, and NVIDIA whenever `LARP_REFLEX=off` or `LARP_REFLEX_POLL=0`).
//!
//! Total GPU memory: one `D3D12_QUERY_HEAP_TYPE_TIMESTAMP` with `8` queries
//! (`4` frames × `[begin, end]`) + one `64`-byte persistently-mapped
//! `D3D12_HEAP_TYPE_READBACK` buffer kept permanently in
//! `D3D12_RESOURCE_STATE_COPY_DEST` (never transitioned illegally).

use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, Once};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_READBACK, D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
    D3D12_QUERY_TYPE_TIMESTAMP, D3D12_RANGE, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandQueue,
    ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12QueryHeap, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use super::pace::fence_completed_valid;
use super::present_pacer;

/// Number of in-flight frame timestamp slots in the ring.
pub(crate) const SLOTS: usize = 4;
/// Queries per frame slot (`[begin, end]`).
pub(crate) const QUERIES_PER_SLOT: u32 = 2;
/// Total queries in the timestamp heap (`8`).
pub(crate) const TOTAL_QUERIES: u32 = (SLOTS as u32) * QUERIES_PER_SLOT;
/// Total readback buffer size in bytes (`8 * 8 = 64` bytes).
pub(crate) const READBACK_BYTES: u64 = (TOTAL_QUERIES as u64) * 8;
/// Minimum accepted GPU frame duration (µs); filters zero/sub-µs noise.
pub(crate) const MIN_VALID_US: u64 = 1;
/// Maximum accepted GPU frame duration (µs); filters wrap/pause/reset noise.
pub(crate) const MAX_VALID_US: u64 = 500_000;

/// Stage 0 active-path counter: number of valid non-Reflex hardware GPU
/// timestamp samples harvested and forwarded to `present_pacer::note_gpu_timer_us`.
pub(crate) static PACER_HW_TIMESTAMP_SAMPLES: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counters tracking inline `begin` injection onto an existing open
/// `DIRECT` list (`PreBatch` / slot-0 prelude) vs standalone `small_list()` fallback.
pub(crate) static PACER_BEGIN_INLINE: AtomicU64 = AtomicU64::new(0);
pub(crate) static PACER_BEGIN_STANDALONE: AtomicU64 = AtomicU64::new(0);

static ATEXIT_REGISTERED: Once = Once::new();
static LOGGED_FIRST_SAMPLE: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn atexit(func: extern "C" fn()) -> core::ffi::c_int;
}

extern "C" fn log_shutdown_summary() {
    let n = PACER_HW_TIMESTAMP_SAMPLES.load(Relaxed);
    let begin_inline = PACER_BEGIN_INLINE.load(Relaxed);
    let begin_standalone = PACER_BEGIN_STANDALONE.load(Relaxed);
    if n == 0 && begin_inline == 0 && begin_standalone == 0 {
        return;
    }
    let ema = present_pacer::gpu_tail_ema_us();
    let active = present_pacer::is_actively_pacing();
    let (wall_span, starvation_skips, last_sleep_us, frame_wall_ema_us) =
        present_pacer::live_diagnostics();
    tracing::info!(
        pacer_hw_timestamp_samples = n,
        begin_inline,
        begin_standalone,
        gpu_tail_ema_us = ema,
        actively_pacing = active,
        wall_span,
        starvation_skips,
        last_sleep_us,
        frame_wall_ema_us,
        "gpu_timer (shutdown): pacer_hw_timestamp_samples={n} begin_inline={begin_inline} begin_standalone={begin_standalone} gpu_tail_ema_us={ema} actively_pacing={active} wall_span={wall_span} starvation_skips={starvation_skips} last_sleep_us={last_sleep_us} frame_wall_ema_us={frame_wall_ema_us}"
    );
}

#[inline]
pub(crate) fn note_begin_source(inline: bool) {
    if inline {
        PACER_BEGIN_INLINE.fetch_add(1, Relaxed);
    } else {
        PACER_BEGIN_STANDALONE.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(crate) fn samples_collected() -> u64 {
    PACER_HW_TIMESTAMP_SAMPLES.load(Relaxed)
}

#[inline]
pub(crate) fn should_run_for(pacer_enabled: bool, reflex_supplies_timestamps: bool) -> bool {
    pacer_enabled && !reflex_supplies_timestamps
}

/// Restricts non-Reflex `gpu_timer` capture strictly to modes where Mode B
/// (`UncappedRenderGate`) can actively consume timing (skipping Mode A AL2/Reflex,
/// Mode C capped where wall-span timestamps are never trusted, and Mode D FG).
#[inline]
pub(crate) fn should_run_for_mode(
    pacer_enabled: bool,
    reflex_supplies_timestamps: bool,
    mode_b_can_sleep: bool,
) -> bool {
    should_run_for(pacer_enabled, reflex_supplies_timestamps) && mode_b_can_sleep
}

/// Converts raw D3D12 timestamp ticks into clamped microseconds, rejecting
/// zero frequency, backwards/wrapped ticks, and out-of-range reset/pause spikes.
#[inline]
pub(crate) fn ticks_to_valid_us(begin_ticks: u64, end_ticks: u64, freq: u64) -> Option<u64> {
    if freq == 0 || end_ticks <= begin_ticks {
        return None;
    }
    let delta = u128::from(end_ticks - begin_ticks);
    let us = delta.checked_mul(1_000_000)? / u128::from(freq);
    if us < u128::from(MIN_VALID_US) || us > u128::from(MAX_VALID_US) {
        return None;
    }
    Some(us as u64)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlotMeta {
    pub(crate) fence_value: u64,
    pub(crate) active: bool,
}

/// Pure lock-free-compatible state machine for the 4-slot timestamp ring.
#[derive(Debug, Default)]
pub(crate) struct RingCore {
    pub(crate) slots: [SlotMeta; SLOTS],
    /// `(slot_index, frame_id)` once `begin` (`slot * 2`) has been recorded and
    /// awaits `end` + `ResolveQueryData` right before `Present()`.
    pub(crate) open_slot: Option<(usize, u64)>,
}

impl RingCore {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [SlotMeta {
                fence_value: 0,
                active: false,
            }; SLOTS],
            open_slot: None,
        }
    }

    /// Harvests every active slot completed by `completed_fence` without blocking.
    /// Never reads mapped memory when `completed_fence == u64::MAX` (device lost).
    pub(crate) fn harvest_ready(
        &mut self,
        completed_fence: u64,
        freq: u64,
        mut read_pair: impl FnMut(usize) -> (u64, u64),
    ) -> ([u64; SLOTS], usize) {
        let mut samples = [0u64; SLOTS];
        let mut count = 0usize;
        if !fence_completed_valid(completed_fence) {
            return (samples, 0);
        }
        for slot in 0..SLOTS {
            let meta = self.slots[slot];
            if meta.active && meta.fence_value > 0 && completed_fence >= meta.fence_value {
                let (begin_ticks, end_ticks) = read_pair(slot);
                self.slots[slot] = SlotMeta {
                    fence_value: 0,
                    active: false,
                };
                if let Some(us) = ticks_to_valid_us(begin_ticks, end_ticks, freq) {
                    samples[count] = us;
                    count += 1;
                }
            }
        }
        (samples, count)
    }

    /// Lock-free check matching `RingCore::try_begin`'s duplicate/stale open guard.
    #[inline]
    pub(crate) fn is_open_and_fresh(open_frame_plus1: u64, frame_id: u64) -> bool {
        open_frame_plus1 != 0 && frame_id.saturating_sub(open_frame_plus1 - 1) <= 2
    }

    /// Reserves `frame_id % 4` for `begin` if no frame is currently open (clearing
    /// a stale open slot if a prior present was skipped for `> 2` frames) and the
    /// target slot is not still active on the GPU.
    pub(crate) fn try_begin(&mut self, frame_id: u64) -> Option<usize> {
        if let Some((_, open_frame)) = self.open_slot {
            if frame_id.saturating_sub(open_frame) > 2 {
                self.open_slot = None;
            } else {
                return None;
            }
        }
        let slot = (frame_id as usize) % SLOTS;
        if self.slots[slot].active {
            return None;
        }
        self.open_slot = Some((slot, frame_id));
        Some(slot)
    }

    /// Cancels an uncommitted `begin` reservation (e.g. if command list open/close failed).
    pub(crate) fn cancel_begin(&mut self, slot: usize) {
        if let Some((open, _)) = self.open_slot
            && open == slot
        {
            self.open_slot = None;
        }
    }

    /// Consumes the currently open `begin` slot so `end` + `ResolveQueryData` can
    /// be recorded on the pre-`Present()` `DIRECT` copy command list.
    pub(crate) fn take_open_for_end(&mut self) -> Option<usize> {
        self.open_slot.take().map(|(slot, _)| slot)
    }

    /// Marks `slot` active with `fence_value` after the pre-`Present()` command list
    /// has been submitted on `GRAPHICS`. A zero fence cancels activation cleanly.
    pub(crate) fn commit_end(&mut self, slot: usize, fence_value: u64) {
        if slot < SLOTS && fence_value > 0 {
            self.slots[slot] = SlotMeta {
                fence_value,
                active: true,
            };
        }
    }
}

struct GpuResources {
    query_heap: ID3D12QueryHeap,
    readback_buf: ID3D12Resource,
    /// Persistent CPU mapping into `readback_buf` (always kept in `COPY_DEST`).
    mapped_ptr: *const u64,
    freq: u64,
}

// SAFETY: `query_heap` and `readback_buf` are free-threaded D3D12 objects; the
// persistent readback mapping is exclusively read under `PacerGpuTimer::state`
// after `completed_fence >= slot.fence_value` and unmapped once on `Drop`.
unsafe impl Send for GpuResources {}

impl Drop for GpuResources {
    fn drop(&mut self) {
        if !self.mapped_ptr.is_null() {
            let written = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: `mapped_ptr` was returned by `Map(0, None, ...)` during init;
            // CPU writes 0 bytes to a `READBACK` buffer.
            unsafe { self.readback_buf.Unmap(0, Some(&written)) };
            self.mapped_ptr = std::ptr::null();
        }
    }
}

impl GpuResources {
    fn create(device: &ID3D12Device, graphics_queue: &ID3D12CommandQueue) -> Option<Self> {
        // SAFETY: plain D3D12 frequency query on the live `GRAPHICS` queue.
        let freq = unsafe { graphics_queue.GetTimestampFrequency() }.ok()?;
        if freq == 0 {
            return None;
        }
        let mut query_heap: Option<ID3D12QueryHeap> = None;
        let heap_desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: TOTAL_QUERIES,
            NodeMask: 0,
        };
        let mut readback_buf: Option<ID3D12Resource> = None;
        let heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let res_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: READBACK_BYTES,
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
        // SAFETY: plain D3D12 resource creation; `READBACK` buffer starts and stays
        // permanently in `D3D12_RESOURCE_STATE_COPY_DEST`.
        unsafe {
            device.CreateQueryHeap(&heap_desc, &mut query_heap).ok()?;
            if let Err(e) = device.CreateCommittedResource(
                &heap_props,
                D3D12_HEAP_FLAG_NONE,
                &res_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback_buf,
            ) {
                crate::heaps::creation_lost(&e, "pacer timestamp readback buffer");
                return None;
            }
        }
        let query_heap = query_heap?;
        let readback_buf = readback_buf?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap_props, &readback_buf);
        let mut raw_ptr = std::ptr::null_mut();
        // SAFETY: `readback_buf` is a live `64`-byte `READBACK` buffer kept mapped
        // for the lifetime of `GpuResources` and unmapped in `Drop`.
        unsafe { readback_buf.Map(0, None, Some(&mut raw_ptr)) }.ok()?;
        if raw_ptr.is_null() {
            let written = D3D12_RANGE { Begin: 0, End: 0 };
            // SAFETY: unwind mapping if driver returned null pointer.
            unsafe { readback_buf.Unmap(0, Some(&written)) };
            return None;
        }
        Some(Self {
            query_heap,
            readback_buf,
            mapped_ptr: raw_ptr.cast::<u64>(),
            freq,
        })
    }

    #[inline]
    fn read_pair(&self, slot: usize) -> (u64, u64) {
        debug_assert!(slot < SLOTS);
        let base = slot * (QUERIES_PER_SLOT as usize);
        // SAFETY: caller verified `completed_fence >= slot.fence_value` and
        // `slot < SLOTS`, so `[base..base+2]` lies inside the 8-u64 mapped buffer.
        unsafe {
            let begin = std::ptr::read_volatile(self.mapped_ptr.add(base));
            let end = std::ptr::read_volatile(self.mapped_ptr.add(base + 1));
            (begin, end)
        }
    }
}

struct TimerState {
    core: RingCore,
    resources: Option<GpuResources>,
    init_attempted: bool,
    disabled: bool,
}

impl TimerState {
    const fn new() -> Self {
        Self {
            core: RingCore::new(),
            resources: None,
            init_attempted: false,
            disabled: false,
        }
    }
}

/// Zero-wait 4-slot GPU frame timestamp ring owned by `Host`.
pub(crate) struct PacerGpuTimer {
    state: Mutex<TimerState>,
    has_open: AtomicBool,
    /// `0` when no slot is open; otherwise `open_frame.saturating_add(1).max(1)` so
    /// subsequent submissions in the same frame skip `GetCompletedValue()` and the
    /// state mutex entirely without losing stale-slot recovery after `> 2` frames.
    open_frame_plus1: AtomicU64,
}

impl PacerGpuTimer {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(TimerState::new()),
            has_open: AtomicBool::new(false),
            open_frame_plus1: AtomicU64::new(0),
        }
    }

    #[inline]
    fn sync_open_atomics(&self, open_slot: Option<(usize, u64)>) {
        match open_slot {
            Some((_, frame)) => {
                self.open_frame_plus1
                    .store(frame.saturating_add(1).max(1), Release);
                self.has_open.store(true, Release);
            }
            None => {
                self.open_frame_plus1.store(0, Release);
                self.has_open.store(false, Release);
            }
        }
    }

    #[inline]
    fn active_mode() -> bool {
        let pacer_on = present_pacer::enabled();
        let auth = crate::frame::cadence_engine::authority();
        should_run_for_mode(
            pacer_on,
            super::supplies_hw_gpu_timestamps(),
            crate::frame::cadence_engine::allows_render_gate_sleep(auth, pacer_on),
        )
    }

    fn publish_samples(samples: &[u64; SLOTS], count: usize) {
        for &us in &samples[..count] {
            present_pacer::note_gpu_timer_us(us);
            let n = PACER_HW_TIMESTAMP_SAMPLES.fetch_add(1, Relaxed) + 1;
            let first = !LOGGED_FIRST_SAMPLE.swap(true, Relaxed);
            if first || n.is_multiple_of(300) {
                let begin_inline = PACER_BEGIN_INLINE.load(Relaxed);
                let begin_standalone = PACER_BEGIN_STANDALONE.load(Relaxed);
                let ema = present_pacer::gpu_tail_ema_us();
                let active = present_pacer::is_actively_pacing();
                let (wall_span, starvation_skips, last_sleep_us, frame_wall_ema_us) =
                    present_pacer::live_diagnostics();
                tracing::info!(
                    pacer_hw_timestamp_samples = n,
                    begin_inline,
                    begin_standalone,
                    gpu_tail_ema_us = ema,
                    actively_pacing = active,
                    hw_gpu_us = us,
                    wall_span,
                    starvation_skips,
                    last_sleep_us,
                    frame_wall_ema_us,
                    "gpu_timer: pacer_hw_timestamp_samples={n} begin_inline={begin_inline} begin_standalone={begin_standalone} gpu_tail_ema_us={ema} actively_pacing={active} wall_span={wall_span} starvation_skips={starvation_skips} last_sleep_us={last_sleep_us} frame_wall_ema_us={frame_wall_ema_us}"
                );
            }
        }
    }

    /// Zero-wait harvest of completed timestamp slots, followed by reserving
    /// `frame_id % 4` for the first `DIRECT` graphics command list of the frame.
    pub(crate) fn try_begin_slot(
        &self,
        device: &ID3D12Device,
        graphics_queue: &ID3D12CommandQueue,
        graphics_fence: &ID3D12Fence,
        frame_id: u64,
    ) -> Option<usize> {
        if !Self::active_mode() {
            return None;
        }
        if RingCore::is_open_and_fresh(self.open_frame_plus1.load(Acquire), frame_id) {
            return None;
        }
        ATEXIT_REGISTERED.call_once(|| {
            // SAFETY: plain C-ABI function reading relaxed atomics only.
            unsafe { atexit(log_shutdown_summary) };
        });
        // SAFETY: lock-free D3D12 completed-value query; never blocks CPU.
        let completed_fence = unsafe { graphics_fence.GetCompletedValue() };
        let (samples, count, slot) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.disabled {
                return None;
            }
            if !st.init_attempted {
                st.init_attempted = true;
                match GpuResources::create(device, graphics_queue) {
                    Some(res) => {
                        tracing::info!(
                            freq = res.freq,
                            slots = SLOTS,
                            readback_bytes = READBACK_BYTES,
                            "gpu_timer: initialized 4-slot 64-byte non-Reflex timestamp ring"
                        );
                        st.resources = Some(res);
                    }
                    None => {
                        st.disabled = true;
                        tracing::debug!(
                            "gpu_timer: timestamp query ring unavailable; leaving non-Reflex Mode B fence-gated"
                        );
                        return None;
                    }
                }
            }
            let TimerState { core, resources, .. } = &mut *st;
            let freq = resources.as_ref()?.freq;
            let (samples, count) = if let Some(res) = resources.as_ref() {
                core.harvest_ready(completed_fence, freq, |s| res.read_pair(s))
            } else {
                ([0; SLOTS], 0)
            };
            let slot = core.try_begin(frame_id);
            self.sync_open_atomics(core.open_slot);
            (samples, count, slot)
        };
        if count > 0 {
            Self::publish_samples(&samples, count);
        }
        slot
    }

    /// Emits `EndQuery(slot * 2)` on an open `D3D12_COMMAND_LIST_TYPE_DIRECT` list.
    /// Returns `false` if the list is not `DIRECT` or resources are unavailable.
    pub(crate) fn record_begin_on_list(
        &self,
        list: &ID3D12GraphicsCommandList,
        slot: usize,
    ) -> bool {
        if slot >= SLOTS {
            return false;
        }
        // SAFETY: plain command-list type query on an open command list.
        if unsafe { list.GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return false;
        }
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(res) = st.resources.as_ref() else {
            return false;
        };
        let query_index = (slot as u32) * QUERIES_PER_SLOT;
        // SAFETY: `list` is an open `DIRECT` command list and `query_index < TOTAL_QUERIES`.
        unsafe {
            list.EndQuery(&res.query_heap, D3D12_QUERY_TYPE_TIMESTAMP, query_index);
        }
        true
    }

    /// Cancels an uncommitted `begin` slot reservation.
    pub(crate) fn cancel_begin_slot(&self, slot: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.core.cancel_begin(slot);
        self.sync_open_atomics(st.core.open_slot);
    }

    /// Emits `EndQuery(slot * 2 + 1)` + `ResolveQueryData` on the open pre-`Present()`
    /// `DIRECT` copy command list, keeping `readback_buf` strictly in `COPY_DEST`.
    pub(crate) fn record_end_on_list(&self, list: &ID3D12GraphicsCommandList) -> Option<usize> {
        if !self.has_open.load(Acquire) {
            return None;
        }
        if !Self::active_mode() {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let _ = st.core.take_open_for_end();
            self.sync_open_atomics(None);
            return None;
        }
        // SAFETY: plain command-list type query on an open command list.
        if unsafe { list.GetType() } != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return None;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let slot = st.core.take_open_for_end()?;
        self.sync_open_atomics(None);
        let res = st.resources.as_ref()?;
        let start_index = (slot as u32) * QUERIES_PER_SLOT;
        let end_index = start_index + 1;
        let dst_offset = (start_index as u64) * 8;
        // SAFETY: `list` is an open `DIRECT` command list, `readback_buf` stays
        // permanently in `D3D12_RESOURCE_STATE_COPY_DEST`, and `slot` is inactive.
        unsafe {
            list.EndQuery(&res.query_heap, D3D12_QUERY_TYPE_TIMESTAMP, end_index);
            list.ResolveQueryData(
                &res.query_heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                start_index,
                QUERIES_PER_SLOT,
                &res.readback_buf,
                dst_offset,
            );
        }
        Some(slot)
    }

    /// Stamps `slot` with the `GRAPHICS` fence signalled after the pre-`Present()`
    /// copy command list submission.
    pub(crate) fn commit_end_slot(&self, slot: usize, submitted_graphics_fence: u64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.core.commit_end(slot, submitted_graphics_fence);
    }

    /// Non-blocking post-`Present()` harvest of completed GPU timestamp slots.
    pub(crate) fn harvest(&self, graphics_fence: &ID3D12Fence) {
        if !Self::active_mode() {
            return;
        }
        // SAFETY: lock-free D3D12 completed-value query; never blocks CPU.
        let completed_fence = unsafe { graphics_fence.GetCompletedValue() };
        let (samples, count) = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let TimerState { core, resources, .. } = &mut *st;
            let Some(res) = resources.as_ref() else {
                return;
            };
            core.harvest_ready(completed_fence, res.freq, |s| res.read_pair(s))
        };
        if count > 0 {
            Self::publish_samples(&samples, count);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::cadence_engine;

    #[test]
    fn ticks_to_valid_us_converts_and_guards_wrap_zero_and_clamp() {
        assert_eq!(READBACK_BYTES, 64);
        assert_eq!(TOTAL_QUERIES, 8);
        // 1 GHz tick clock: 16_667_000 ticks == 16_667 us.
        assert_eq!(ticks_to_valid_us(1_000, 16_668_000, 1_000_000_000), Some(16_667));
        // 100 MHz tick clock: 1_234 ticks == 12 us.
        assert_eq!(ticks_to_valid_us(500, 1_734, 100_000_000), Some(12));
        // Boundary valid limits: 1 us and 500_000 us.
        assert_eq!(ticks_to_valid_us(0, 1_000, 1_000_000_000), Some(1));
        assert_eq!(ticks_to_valid_us(0, 500_000_000, 1_000_000_000), Some(500_000));
        // Guards: zero freq, equal/backwards/wrapped ticks, sub-us, >500 ms spike.
        assert_eq!(ticks_to_valid_us(10, 1_000, 0), None);
        assert_eq!(ticks_to_valid_us(500, 500, 1_000_000_000), None);
        assert_eq!(ticks_to_valid_us(1_000, 500, 1_000_000_000), None);
        assert_eq!(ticks_to_valid_us(u64::MAX - 5, 10, 1_000_000_000), None);
        assert_eq!(ticks_to_valid_us(0, 999, 1_000_000_000), None);
        assert_eq!(ticks_to_valid_us(0, 500_001_000, 1_000_000_000), None);
    }

    #[test]
    fn ring_core_completes_without_blocking_and_respects_tdr_and_active_slots() {
        let mut ring = RingCore::new();
        let freq = 1_000_000_000u64;
        let pairs = [
            (0, 14_000_000),
            (14_000_000, 30_000_000),
            (30_000_000, 48_000_000),
            (48_000_000, 65_000_000),
        ];

        // Fill all 4 slots (frame 0..4).
        for f in 0u64..4 {
            let s = ring.try_begin(f).expect("slot free");
            assert_eq!(s, (f as usize) % SLOTS);
            // Duplicate begin within same frame is rejected.
            assert_eq!(ring.try_begin(f), None);
            let ended = ring.take_open_for_end().expect("open slot for end");
            assert_eq!(ended, s);
            ring.commit_end(ended, (f + 1) * 10);
        }

        // Frame 4 maps to slot 0 which is still active -> skips cleanly without blocking.
        assert_eq!(ring.try_begin(4), None);

        // Device reset sentinel `u64::MAX` must NOT harvest or clear slots.
        let (bad, bad_n) = ring.harvest_ready(u64::MAX, freq, |s| pairs[s]);
        assert_eq!(bad_n, 0);
        assert_eq!(bad, [0; SLOTS]);
        assert!(ring.slots[0].active);

        // Completing fence 25 harvests slots 0 and 1 (14_000 us and 16_000 us) only.
        let (samples, n) = ring.harvest_ready(25, freq, |s| pairs[s]);
        assert_eq!(n, 2);
        assert_eq!(&samples[..n], &[14_000, 16_000]);
        assert!(!ring.slots[0].active);
        assert!(!ring.slots[1].active);
        assert!(ring.slots[2].active);
        assert!(ring.slots[3].active);

        // Slot 0 is immediately reusable for frame 4.
        let s4 = ring.try_begin(4).expect("slot 0 freed");
        assert_eq!(s4, 0);
        ring.cancel_begin(s4);
        assert!(ring.open_slot.is_none());

        // Stale open slot (>2 frames without Present) recovers automatically.
        assert_eq!(ring.try_begin(1), Some(1));
        assert_eq!(ring.try_begin(5), Some(1));
    }

    #[test]
    fn non_reflex_feed_activates_mode_b_without_double_sleep_in_other_modes() {
        assert!(should_run_for(true, false));
        assert!(!should_run_for(true, true));
        assert!(!should_run_for(false, false));

        // In unit tests NVAPI is inactive, so `supplies_hw_gpu_timestamps()` is false.
        assert!(!crate::reflex::supplies_hw_gpu_timestamps());
        present_pacer::note_hw_gpu_us(12_500);
        assert!(present_pacer::is_actively_pacing());
        assert!(present_pacer::gpu_tail_ema_us() > 0);
        present_pacer::note_gpu_timer_us(15_200);
        assert!(present_pacer::is_actively_pacing());
        assert!(present_pacer::live_diagnostics().0);

        // Mode A (Reflex/AL2), Mode C (capped), and Mode D (FG) must never let Mode B sleep.
        for auth in [
            cadence_engine::CadenceAuthority::VendorLatencySdk,
            cadence_engine::CadenceAuthority::TwoStageFlatLimiter,
            cadence_engine::CadenceAuthority::FrameGenPaced,
        ] {
            assert!(!cadence_engine::allows_render_gate_sleep(auth, true));
        }
        assert!(cadence_engine::allows_render_gate_sleep(
            cadence_engine::CadenceAuthority::UncappedRenderGate,
            true,
        ));
    }

    #[test]
    fn inline_begin_and_mode_gating_preserve_query_pairing() {
        // Non-Reflex timer skips Mode A (AL2/Reflex), Mode C (capped), and Mode D (FG).
        for auth in [
            cadence_engine::CadenceAuthority::VendorLatencySdk,
            cadence_engine::CadenceAuthority::TwoStageFlatLimiter,
            cadence_engine::CadenceAuthority::FrameGenPaced,
        ] {
            let can_sleep = cadence_engine::allows_render_gate_sleep(auth, true);
            assert!(!should_run_for_mode(true, false, can_sleep));
        }
        assert!(should_run_for_mode(
            true,
            false,
            cadence_engine::allows_render_gate_sleep(
                cadence_engine::CadenceAuthority::UncappedRenderGate,
                true,
            ),
        ));
        assert!(!should_run_for_mode(true, true, true));
        assert!(!should_run_for_mode(false, false, true));

        // Lock-free duplicate-submit fast skip matches RingCore::try_begin stale recovery.
        assert!(!RingCore::is_open_and_fresh(0, 10));
        assert!(RingCore::is_open_and_fresh(1, 0)); // frame 0 open, submit 2 of frame 0
        assert!(RingCore::is_open_and_fresh(1, 2)); // +2 frames still waits for Present
        assert!(!RingCore::is_open_and_fresh(1, 3)); // >2 frames triggers stale recovery

        // Query pairing: begin -> end -> commit leaves no unpaired open slot; cancel recovers.
        let mut ring = RingCore::new();
        let slot = ring.try_begin(10).expect("inline begin slot");
        assert!(ring.open_slot.is_some());
        assert_eq!(ring.try_begin(10), None, "must not emit second begin in same frame");
        assert_eq!(ring.take_open_for_end(), Some(slot));
        assert!(ring.open_slot.is_none());
        ring.commit_end(slot, 100);
        assert!(ring.slots[slot].active);

        let slot2 = ring.try_begin(11).expect("next frame slot");
        ring.cancel_begin(slot2);
        assert!(ring.open_slot.is_none());
        assert_eq!(ring.try_begin(11), Some(slot2));

        let bi0 = PACER_BEGIN_INLINE.load(Relaxed);
        let bs0 = PACER_BEGIN_STANDALONE.load(Relaxed);
        note_begin_source(true);
        note_begin_source(false);
        assert_eq!(PACER_BEGIN_INLINE.load(Relaxed), bi0 + 1);
        assert_eq!(PACER_BEGIN_STANDALONE.load(Relaxed), bs0 + 1);
    }
}
