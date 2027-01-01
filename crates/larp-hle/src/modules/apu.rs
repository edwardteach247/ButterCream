//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out,
//! and its sample-rate converter (Opus decoded then converted, or float PCM
//! converted), driven by a pitch that ramps toward a target.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. We decode each command when it is queued, so its result is ready
//! at once; the order of results is the order of commands.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
#[allow(dead_code)]
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Stage 0 counter: corrupt/bad Opus packets isolated per-voice (`WL-B14`, `[CLEAN-ROOM]`).
static OPUS_VOICE_ISOLATED_ERRORS: AtomicU64 = AtomicU64::new(0);

fn note_isolated_opus_error(stream: u32, why: &str) {
    let n = OPUS_VOICE_ISOLATED_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        tracing::warn!(
            stream,
            isolated_errors = n,
            error = why,
            "audio decoder: isolated corrupt Opus packet on single voice (decoder reset + silence; sibling voices unaffected)"
        );
    }
}

/// Zeroes non-finite or violently out-of-range (`|s| > 4.0`, +12 dBFS)
/// decoded Opus samples (`B-32`), returning `true` if any sample was corrupt
/// so the caller can reset the decoder state.
fn sanitize_pcm_slice(samples: &mut [f32]) -> bool {
    const MAX_ABS: f32 = 4.0;
    let mut bad = false;
    for s in samples {
        if !s.is_finite() || s.abs() > MAX_ABS {
            *s = 0.0;
            bad = true;
        }
    }
    bad
}

/// Processing kinds (`XApuProcessType`).
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command options: signal the connection's event when the result is ready;
/// give out converted frames without waiting for a whole output; (with a
/// reset) reset the decoder only.
const SIGNAL: u32 = 1;
const FLUSH: u32 = 2;
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

// SAFETY: the raw pointers are title addresses inside `ConnectionInner::memory`,
// valid until `XApuDisconnect` drains all in-flight jobs.
unsafe impl Send for Process {}

enum ApuCmd {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset { decoder_only: bool },
    Notify,
    Process(Process),
}

struct ApuJob {
    seq: u64,
    id: CommandId,
    cmd: ApuCmd,
}

struct StreamSlot {
    stream: Option<Box<Stream>>,
    running: bool,
    pending: VecDeque<ApuJob>,
}

enum Decoder {
    Lib(larp_opus::Decoder),
    Pure(OpusDecoder),
}

/// Whether `libopus 1.5.2` is used for Opus decoding (default ON;
/// set `LARP_OPUS=pure` or `0` to fall back to `opus-pure`).
fn use_libopus() -> bool {
    static USE: OnceLock<bool> = OnceLock::new();
    *USE.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_OPUS")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("pure" | "opus-pure" | "0" | "off" | "false")
        );
        if on {
            tracing::info!("audio decoder: Opus packets decoded with libopus 1.5.2 (set LARP_OPUS=pure for opus-pure)");
        }
        on
    })
}

impl Decoder {
    fn new(rate: u32, channels: usize) -> Result<Self, String> {
        if use_libopus() {
            larp_opus::Decoder::new(rate, channels)
                .map(Self::Lib)
                .map_err(|e| format!("libopus {}", e.0))
        } else {
            OpusDecoder::new(rate as i32, channels)
                .map(Self::Pure)
                .map_err(|e| format!("{e:?}"))
        }
    }

    fn channels(&self) -> usize {
        match self {
            Self::Lib(d) => d.channels(),
            Self::Pure(d) => d.channels(),
        }
    }

    fn reset_state(&mut self) {
        match self {
            Self::Lib(d) => {
                let _ = d.reset_state();
            }
            Self::Pure(d) => {
                let _ = d.reset_state();
            }
        }
    }

    fn decode(&mut self, packet: &[u8], max_frames: usize, pcm: &mut [f32]) -> Result<usize, String> {
        match self {
            Self::Lib(d) => d
                .decode(packet, max_frames, pcm)
                .map_err(|e| format!("libopus {}", e.0)),
            Self::Pure(d) => d
                .decode(packet, max_frames, pcm)
                .map_err(|e| format!("{e:?}")),
        }
    }
}

struct ConnQueue {
    /// Deactivated boxed `Stream`s pooled per channel count (1ch / 2ch) so
    /// `Decoder`, `pcm`, AND `Converter` (`input`/`output` vecs) stay warm across
    /// activations (`W8C-4` `#1955`).
    spare_streams: [Vec<Box<Stream>>; 2],
    results: VecDeque<ApuResult>,
    completed_oob: BTreeMap<u64, (ApuResult, bool)>,
    next_publish: u64,
}

struct ConnectionInner {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    options: u32,
    per_stream: u32,
    /// `XApuProcessType`, and the frames of each converted output.
    process: u32,
    chunk: usize,
    handle_addr: AtomicUsize,
    /// Wave B.4 (Wall V2-18): lock-free per-stream queued counts & sequence/result
    /// counters eliminate `inner.queue` mutex acquisition from `XApuEnqueueCommand`,
    /// `XApuGetResultCount`, and empty `XApuDequeueResult` polls!
    queued: Box<[AtomicU32]>,
    next_seq: AtomicU64,
    commands: AtomicU32,
    in_flight: AtomicUsize,
    ready_count: AtomicU32,
    dequeued: AtomicU32,
    streams: Vec<Mutex<StreamSlot>>,
    queue: Mutex<ConnQueue>,
    idle_cv: Condvar,
}

// SAFETY: `memory` and `event` stay valid until `XApuDisconnect` waits for `in_flight == 0`.
unsafe impl Send for ConnectionInner {}
unsafe impl Sync for ConnectionInner {}

pub struct Connection {
    inner: Arc<ConnectionInner>,
}

const APU_RING_CAP: usize = 512;

struct RingSlot<T> {
    seq: AtomicUsize,
    val: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: synchronized via per-slot `seq` Release/Acquire protocol.
unsafe impl<T: Send> Sync for RingSlot<T> {}

/// Bounded lock-free Vyukov MPMC ring with Dekker-guarded condvar sleep when idle.
struct ApuReadyQueue<T> {
    slots: Box<[RingSlot<T>]>,
    enqueue_pos: AtomicUsize,
    dequeue_pos: AtomicUsize,
    overflow: Mutex<VecDeque<T>>,
    overflow_len: AtomicUsize,
    parked: AtomicUsize,
    wait_mu: Mutex<()>,
    wake: Condvar,
}

impl<T> Drop for ApuReadyQueue<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

impl<T> ApuReadyQueue<T> {
    fn new() -> Self {
        let slots = (0..APU_RING_CAP)
            .map(|i| RingSlot {
                seq: AtomicUsize::new(i),
                val: UnsafeCell::new(MaybeUninit::uninit()),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            slots,
            enqueue_pos: AtomicUsize::new(0),
            dequeue_pos: AtomicUsize::new(0),
            overflow: Mutex::new(VecDeque::new()),
            overflow_len: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            wait_mu: Mutex::new(()),
            wake: Condvar::new(),
        }
    }

    fn try_push(&self, item: T) -> Result<(), T> {
        const MASK: usize = APU_RING_CAP - 1;
        let mut pos = self.enqueue_pos.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & MASK];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos) as isize;
            if diff == 0 {
                match self.enqueue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: this thread exclusively claimed `slot` for `pos`.
                        unsafe { (*slot.val.get()).write(item) };
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return Err(item);
            } else {
                pos = self.enqueue_pos.load(Ordering::Relaxed);
            }
        }
    }

    fn try_pop(&self) -> Option<T> {
        const MASK: usize = APU_RING_CAP - 1;
        let mut pos = self.dequeue_pos.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & MASK];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos.wrapping_add(1)) as isize;
            if diff == 0 {
                match self.dequeue_pos.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: producer published `item` with Release on `slot.seq`.
                        let item = unsafe { (*slot.val.get()).assume_init_read() };
                        slot.seq.store(pos.wrapping_add(APU_RING_CAP), Ordering::Release);
                        return Some(item);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                if self.overflow_len.load(Ordering::Acquire) == 0 {
                    return None;
                }
                let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
                let item = ov.pop_front();
                if item.is_some() {
                    self.overflow_len.fetch_sub(1, Ordering::Release);
                }
                return item;
            } else {
                pos = self.dequeue_pos.load(Ordering::Relaxed);
            }
        }
    }

    fn push(&self, item: T) {
        if let Err(item) = self.try_push(item) {
            let mut ov = self.overflow.lock().unwrap_or_else(|e| e.into_inner());
            ov.push_back(item);
            self.overflow_len.fetch_add(1, Ordering::Release);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.parked.load(Ordering::Acquire) > 0 {
            let _g = self.wait_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_one();
        }
    }

    fn pop(&self) -> T {
        loop {
            for _ in 0..8 {
                if let Some(item) = self.try_pop() {
                    return item;
                }
                std::hint::spin_loop();
            }
            let guard = self.wait_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.parked.fetch_add(1, Ordering::SeqCst);
            if let Some(item) = self.try_pop() {
                self.parked.fetch_sub(1, Ordering::Relaxed);
                return item;
            }
            let _guard = self.wake.wait(guard).unwrap_or_else(|e| e.into_inner());
            self.parked.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Stage 0 counter for `PROCESS` commands dispatched through the async APU ring.
static APU_ASYNC_BLOCKS: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn apu_async_blocks() -> u64 {
    APU_ASYNC_BLOCKS.load(Ordering::Relaxed)
}

struct ApuPool {
    ready: ApuReadyQueue<(Arc<ConnectionInner>, usize)>,
}

fn parse_mmcss_on(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
}

/// Parses MMCSS `"Pro Audio"` opt-in from `LARP_APU_MMCSS` or its Launcher
/// `v2.64.0` Workbench alias `LARP_AUDIO_MMCSS` (default OFF; explicit
/// non-empty `LARP_APU_MMCSS` takes precedence over `LARP_AUDIO_MMCSS`).
fn parse_apu_mmcss(apu: Option<&str>, audio: Option<&str>) -> bool {
    if let Some(v) = apu.map(str::trim).filter(|s| !s.is_empty()) {
        return parse_mmcss_on(v);
    }
    audio
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some_and(parse_mmcss_on)
}

pub(in crate::modules) fn apu_mmcss_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_apu_mmcss(
            std::env::var("LARP_APU_MMCSS").ok().as_deref(),
            std::env::var("LARP_AUDIO_MMCSS").ok().as_deref(),
        )
    })
}

/// Caps the async APU decoder pool to 1 worker when MMCSS `"Pro Audio"` is
/// enabled on `<= 16T` CPUs (`20-tequila 0cdb91ee`, `GPL-3.0-or-later`) so two
/// real-time audio decoder threads do not starve game threads for P-cores.
/// Reconciled with `waits.rs` (`C-01`): the remaining 3 reserved MMCSS slots
/// admit only `<5%` CPU title audio clocks so total active audio work stays
/// bounded alongside the capped APU decoder.
fn apu_worker_count(mmcss_on: bool, logical_cpus: usize) -> usize {
    if mmcss_on && logical_cpus <= 16 { 1 } else { 2 }
}

/// Maximum open (up to 30% busy) pacer slots allowed alongside the APU pool on
/// `logical_cpus` when `apu_mmcss_on` is active (`C-01` + `apu.rs:483` reconciliation).
pub(in crate::modules) fn open_pacer_cap_for_apu(apu_mmcss_on: bool, logical_cpus: usize) -> u32 {
    if apu_mmcss_on && logical_cpus <= 16 { 2 } else { 3 }
}

/// Sets priority and affinity for the calling APU coprocessor thread:
/// pinned via `LARP_AUDIO_CORES=auto|eco|fast|primary|all` (`W19Q-2F`, defaulting
/// to hybrid E-cores when `>= 4` background E-core LPs exist so `ABOVE_NORMAL`
/// Opus/SRC workers hit the `5.3 ms` block deadline without preempting P-core
/// game/recording threads; stays `ABOVE_NORMAL` on `<= 12T` non-hybrid CPUs
/// alongside GH `#78`). Opt in to MMCSS `"Pro Audio"` with `LARP_APU_MMCSS=1`
/// (or Launcher Workbench alias `LARP_AUDIO_MMCSS=1`).
fn register_pro_audio_mmcss() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
        };
        super::placement::audio_coproc_thread("apu");
        // SAFETY: calling thread's own pseudo handle.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        }
        if !apu_mmcss_enabled() {
            return;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows_sys::core::w;
        type AvSetMmThreadCharacteristicsW = unsafe extern "system" fn(*const u16, *mut u32) -> HANDLE;
        // SAFETY: dynamic lookup of `avrt.dll!AvSetMmThreadCharacteristicsW`; optional on Wine.
        unsafe {
            let avrt = LoadLibraryW(w!("avrt.dll"));
            if avrt.is_null() {
                return;
            }
            let Some(proc) = GetProcAddress(avrt, c"AvSetMmThreadCharacteristicsW".as_ptr().cast::<u8>()) else {
                return;
            };
            let set_mm: AvSetMmThreadCharacteristicsW = std::mem::transmute(proc);
            let mut task_index = 0u32;
            let handle = set_mm(w!("Pro Audio"), &mut task_index);
            if !handle.is_null() {
                static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    tracing::info!("audio decoder: APU worker pool registered with Windows MMCSS \"Pro Audio\" (LARP_APU_MMCSS=0 / LARP_AUDIO_MMCSS=0 disables)");
                }
            }
        }
    }
}

/// Enables x86-64 SSE FTZ + DAZ (`MXCSR |= 0x8040`) on audio DSP/decode worker
/// threads so decaying silence tails never trigger 100-cycle subnormal traps
/// (`LARP_DENORMALS=keep` disables, `W8C-4` `#1955`).
pub(crate) fn enable_audio_ftz_daz() {
    #[cfg(target_arch = "x86_64")]
    {
        static KEEP: OnceLock<bool> = OnceLock::new();
        let keep = *KEEP.get_or_init(|| {
            std::env::var("LARP_DENORMALS")
                .ok()
                .is_some_and(|v| v.trim().eq_ignore_ascii_case("keep"))
        });
        if !keep {
            // SAFETY: setting MXCSR FTZ (bit 15) + DAZ (bit 6) on our dedicated audio worker thread.
            unsafe {
                let mut csr: u32 = 0;
                std::arch::asm!("stmxcsr [{0}]", in(reg) &mut csr, options(nostack, preserves_flags));
                csr |= 0x8040;
                std::arch::asm!("ldmxcsr [{0}]", in(reg) &csr, options(nostack, preserves_flags));
            }
        }
    }
}

fn apu_pool() -> &'static ApuPool {
    static POOL: OnceLock<Arc<ApuPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = Arc::new(ApuPool {
            ready: ApuReadyQueue::new(),
        });
        let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(8);
        let workers = apu_worker_count(apu_mmcss_enabled(), cpus);
        for i in 0..workers {
            let p = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("larp-apu-{i}"))
                .spawn(move || {
                    register_pro_audio_mmcss();
                    enable_audio_ftz_daz();
                    super::audio::hold_audio_thread_stack("APU worker");
                    loop {
                        let (conn, stream_idx) = p.ready.pop();
                        conn.drain_stream(stream_idx);
                    }
                });
        }
        pool
    })
}

fn parse_apu_async(coproc: Option<&str>, legacy: Option<&str>) -> bool {
    if let Some(v) = coproc {
        return !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no");
    }
    legacy.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn apu_async_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_apu_async(
            std::env::var("LARP_AUDIO_ASYNC_COPROC").ok().as_deref(),
            std::env::var("LARP_APU_ASYNC").ok().as_deref(),
        );
        if !on {
            tracing::info!("audio decoder: async coprocessor disabled (LARP_AUDIO_ASYNC_COPROC=0); synchronous submit");
        }
        on
    })
}

impl ConnectionInner {
    fn lock_queue(&self) -> std::sync::MutexGuard<'_, ConnQueue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn execute_job(&self, stream_idx: usize, slot: &mut Option<Box<Stream>>, job: &ApuJob) -> ApuResult {
        let id = job.id;
        let mut result = ApuResult {
            id,
            state: 0,
            state_data: 0,
            usec: 0,
            error: S_OK,
            frames: 0,
            output_length: 0,
            output: std::ptr::null_mut(),
            pitch: 1.0,
            input_length: 0,
            input: std::ptr::null(),
        };
        match &job.cmd {
            ApuCmd::Activate { channels, start_pitch } => {
                let (channels, start_pitch) = (*channels, *start_pitch);
                tracing::debug!(stream = stream_idx, channels, process = self.process, "audio stream activated");
                result.error = if slot.is_some() {
                    ALREADY_ACTIVE
                } else {
                    let mut q = self.lock_queue();
                    match Stream::acquire(self.process, channels, start_pitch, &mut q.spare_streams) {
                        Some(s) => {
                            *slot = Some(s);
                            S_OK
                        }
                        None => {
                            tracing::warn!(stream = stream_idx, channels, process = self.process, "audio decoder: a stream of these channels is not taken");
                            E_INVALIDARG
                        }
                    }
                };
            }
            ApuCmd::Deactivate => {
                if let Some(old) = slot.take() {
                    let ch_idx = old.channels().saturating_sub(1).min(1);
                    let mut q = self.lock_queue();
                    if q.spare_streams[ch_idx].len() < q.spare_streams[ch_idx].capacity() {
                        q.spare_streams[ch_idx].push(old);
                    }
                }
                #[cfg(feature = "diagnostics")]
                opus_log(self.handle_addr.load(std::sync::atomic::Ordering::Relaxed) as *const Connection, stream_idx, None);
            }
            ApuCmd::Reset { decoder_only } => {
                if let Some(s) = slot {
                    s.reset(*decoder_only);
                }
            }
            ApuCmd::Notify => {}
            ApuCmd::Process(command) => {
                match slot.as_deref_mut() {
                    Some(Stream { decoder: Some(d), converter: None, pcm }) => {
                        process(d, pcm, self.options, command, &mut result);
                    }
                    Some(s) => s.convert(self, command, &mut result),
                    None => result.error = INVALID_STREAM,
                }
                #[cfg(feature = "diagnostics")]
                opus_log(self.handle_addr.load(std::sync::atomic::Ordering::Relaxed) as *const Connection, stream_idx, Some(result.frames));
            }
        }
        report(&id, self.process, &result);
        result
    }

    fn publish_result(&self, seq: u64, result: ApuResult, signal: bool) {
        let mut should_signal = false;
        let mut q = self.lock_queue();
        let mut published = 0u32;
        if seq == q.next_publish {
            q.results.push_back(result);
            q.next_publish += 1;
            published += 1;
            should_signal |= signal;
            loop {
                let want = q.next_publish;
                let Some((res, sig)) = q.completed_oob.remove(&want) else {
                    break;
                };
                q.results.push_back(res);
                q.next_publish += 1;
                published += 1;
                should_signal |= sig;
            }
        } else {
            q.completed_oob.insert(seq, (result, signal));
        }
        if published > 0 {
            self.ready_count.fetch_add(published, Ordering::Release);
        }
        // Decrement `in_flight` while holding `queue` so `wait_idle` never misses a notify.
        let prev = self.in_flight.fetch_sub(1, Ordering::AcqRel);
        let idle = prev == 1;
        drop(q);
        if should_signal && !self.event.is_null() {
            // SAFETY: our event, alive until `XApuDisconnect` waits for `in_flight == 0`.
            unsafe { SetEvent(self.event) };
        }
        if idle {
            self.idle_cv.notify_all();
        }
    }

    fn drain_stream(&self, stream_idx: usize) {
        let mutex = &self.streams[stream_idx];
        loop {
            let mut slot = mutex.lock().unwrap_or_else(|e| e.into_inner());
            let Some(job) = slot.pending.pop_front() else {
                slot.running = false;
                return;
            };
            let seq = job.seq;
            let signal = job.id.options & SIGNAL != 0;
            let result = self.execute_job(stream_idx, &mut slot.stream, &job);
            drop(slot);
            self.publish_result(seq, result, signal);
        }
    }

    fn wait_idle(&self) {
        let mut q = self.lock_queue();
        while self.in_flight.load(Ordering::Acquire) > 0 {
            q = self.idle_cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    // Converted outputs come in one of these sizes; decoding alone has none.
    match (input.process, input.frames_per_output) {
        (DECODE_OPUS, 0) => {}
        (DECODE_CONVERT_OPUS | CONVERT_PCM, 256 | 480 | 512 | 960 | 1024) => {}
        (DECODE_OPUS | DECODE_CONVERT_OPUS | CONVERT_PCM, _) => return E_INVALIDARG,
        (process, _) => {
            tracing::warn!(process, "audio decoder: unknown processing kind");
            return E_NOTIMPL;
        }
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder connected"
    );
    let inner = Arc::new(ConnectionInner {
        memory,
        layout,
        event,
        options: input.options,
        per_stream: input.commands_per_stream,
        process: input.process,
        chunk: input.frames_per_output as usize,
        handle_addr: AtomicUsize::new(0),
        queued: (0..streams).map(|_| AtomicU32::new(0)).collect(),
        next_seq: AtomicU64::new(0),
        commands: AtomicU32::new(0),
        in_flight: AtomicUsize::new(0),
        ready_count: AtomicU32::new(0),
        dequeued: AtomicU32::new(0),
        streams: (0..streams)
            .map(|_| {
                Mutex::new(StreamSlot {
                    stream: None,
                    running: false,
                    pending: VecDeque::new(),
                })
            })
            .collect(),
        queue: Mutex::new(ConnQueue {
            spare_streams: [Vec::with_capacity(streams), Vec::with_capacity(streams)],
            results: VecDeque::with_capacity(streams * input.commands_per_stream as usize),
            completed_oob: BTreeMap::new(),
            next_publish: 0,
        }),
        idle_cv: Condvar::new(),
    });
    let connection = Box::new(Connection { inner: Arc::clone(&inner) });
    let raw = Box::into_raw(connection);
    inner.handle_addr.store(raw as usize, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(raw);
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    // Drain all async APU jobs before releasing connection memory and event handle.
    connection.inner.wait_idle();
    if !connection.inner.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.inner.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.inner.memory, connection.inner.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let inner = &connection.inner;
    let stream = id.stream as usize;
    if stream >= inner.streams.len() {
        return INVALID_STREAM;
    }
    let cmd = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            ApuCmd::Activate {
                channels: activate.channels,
                start_pitch: activate.start_pitch,
            }
        }
        DEACTIVATE => ApuCmd::Deactivate,
        RESET => ApuCmd::Reset {
            decoder_only: id.options & RESET_DECODER != 0,
        },
        NOTIFY => ApuCmd::Notify,
        PROCESS => {
            // SAFETY: a process command is this struct.
            let process_cmd = unsafe { command.cast::<Process>().read_unaligned() };
            ApuCmd::Process(process_cmd)
        }
        _ => return INVALID_COMMAND,
    };
    // Reserve a slot on `stream` lock-free (no `inner.queue` mutex acquisition!).
    let q_atomic = &inner.queued[stream];
    let mut cur = q_atomic.load(Ordering::Relaxed);
    loop {
        if cur >= inner.per_stream {
            return QUEUE_FULL;
        }
        match q_atomic.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    let seq = inner.next_seq.fetch_add(1, Ordering::AcqRel);
    let cmds_total = inner.commands.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    inner.in_flight.fetch_add(1, Ordering::Release);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(cmds_total) };
    }
    let job = ApuJob { seq, id, cmd };
    let is_process = matches!(job.cmd, ApuCmd::Process(_));
    if apu_async_enabled() {
        if is_process {
            let n = APU_ASYNC_BLOCKS.fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 {
                tracing::info!(
                    apu_async_blocks = n,
                    "audio coprocessor: async ring active (LARP_AUDIO_ASYNC_COPROC=0 disables)"
                );
            }
        }
        let mut slot = inner.streams[stream].lock().unwrap_or_else(|e| e.into_inner());
        slot.pending.push_back(job);
        let wake = !slot.running;
        if wake {
            slot.running = true;
        }
        drop(slot);
        if wake {
            apu_pool().ready.push((Arc::clone(inner), stream));
        }
    } else {
        let mut slot = inner.streams[stream].lock().unwrap_or_else(|e| e.into_inner());
        let signal = job.id.options & SIGNAL != 0;
        let result = inner.execute_job(stream, &mut slot.stream, &job);
        drop(slot);
        inner.publish_result(seq, result, signal);
    }
    S_OK
}

/// The first commands of each outcome are logged (CodeFloe #243: music silent while voices and
/// effects play, with nothing in the log): the first packet decoded, and the first 16 refused
/// with what they were.
fn report(id: &CommandId, process: u32, result: &ApuResult) {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    static DECODED: AtomicBool = AtomicBool::new(false);
    static REFUSED: AtomicU32 = AtomicU32::new(0);
    let (kind, stream, error) = (id.kind, id.stream, result.error);
    let (frames, bytes, input) = (result.frames, result.input_length, result.input);
    if error == S_OK {
        if kind == PROCESS && frames > 0 && !DECODED.swap(true, Ordering::Relaxed) {
            tracing::info!(process, frames, bytes, "audio decoder: first packet decoded");
        }
        return;
    }
    if REFUSED.fetch_add(1, Ordering::Relaxed) >= 16 {
        return;
    }
    let head: Vec<u8> = if input.is_null() || bytes == 0 {
        Vec::new()
    } else {
        // SAFETY: the title's input in its connection memory, as decoded above.
        unsafe { std::slice::from_raw_parts(input, (bytes as usize).min(8)) }.to_vec()
    };
    tracing::warn!(
        kind,
        stream,
        process,
        error = format_args!("{error:#x}"),
        bytes,
        head = format_args!("{head:02x?}"),
        "audio decoder: command refused (the first 16 are logged)"
    );
}

/// An active stream: its Opus decoder (decoding kinds) and its converter
/// (converting kinds).
struct Stream {
    decoder: Option<Decoder>,
    converter: Option<Converter>,
    /// Reusable PCM decode scratch buffer (avoids allocating and zero-filling
    /// 46 KiB on every single Opus packet).
    pcm: Vec<f32>,
}

impl Stream {
    fn channels(&self) -> usize {
        self.converter
            .as_ref()
            .map(|c| c.channels)
            .or_else(|| self.decoder.as_ref().map(|d| d.channels()))
            .unwrap_or(1)
    }

    fn acquire(
        process: u32,
        channels: u32,
        start_pitch: f32,
        spare: &mut [Vec<Box<Stream>>; 2],
    ) -> Option<Box<Stream>> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let channels = channels as usize;
        if let Some(mut s) = spare[channels - 1].pop() {
            if let Some(d) = &mut s.decoder {
                d.reset_state();
            }
            if let Some(c) = &mut s.converter {
                c.reinit(start_pitch);
            }
            return Some(s);
        }
        let decoder = match process {
            CONVERT_PCM => None,
            _ => Some(Decoder::new(48_000, channels).ok()?),
        };
        let pcm = if decoder.is_some() {
            vec![0f32; MAX_FRAMES * channels]
        } else {
            Vec::new()
        };
        let converter = (process != DECODE_OPUS).then(|| Converter::new(channels, start_pitch));
        Some(Box::new(Stream { decoder, converter, pcm }))
    }

    /// Back to as activated: the decoder and the converter, or with
    /// `XApuCommandOptions::Decoder` the decoder only.
    fn reset(&mut self, decoder_only: bool) {
        if let Some(d) = &mut self.decoder {
            d.reset_state();
        }
        if let Some(c) = &mut self.converter
            && !decoder_only
        {
            c.reset();
        }
    }

    /// One command of a converting kind: its frames (an Opus packet decoded,
    /// from `first_frame` on and at most `frame_count`, or the title's float
    /// PCM) go into the converter, and a whole output of converted frames
    /// comes out once there is one (all there is, with `Flush`).
    fn convert(&mut self, connection: &ConnectionInner, command: &Process, result: &mut ApuResult) {
        let Some(converter) = &mut self.converter else {
            result.error = INVALID_STREAM;
            return;
        };
        let channels = converter.channels;
        let (input, input_length) = (command.input, command.input_length);
        let (output, output_length) = (command.output, command.output_length);
        (result.input, result.input_length, result.output) = (input, input_length, output);
        if input.is_null() || output.is_null() {
            result.error = E_INVALIDARG;
            return;
        }
        // SAFETY: the title's input in its connection memory.
        let bytes = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
        // Zero-allocation input ingest directly into `converter.input`.
        let unconverted_before = converter.input.len() / channels;
        let added = match &mut self.decoder {
            Some(decoder) => {
                let need = MAX_FRAMES * channels;
                if self.pcm.len() < need {
                    self.pcm.resize(need, 0.0);
                }
                let count = match decoder.decode(bytes, MAX_FRAMES, &mut self.pcm[..need]) {
                    Ok(decoded) => {
                        let first = (command.first_frame as usize).min(decoded);
                        let count = (decoded - first).min(command.frame_count as usize);
                        let slice = &mut self.pcm[first * channels..(first + count) * channels];
                        if sanitize_pcm_slice(slice) {
                            decoder.reset_state();
                        }
                        converter.input.extend_from_slice(slice);
                        count
                    }
                    Err(why) => {
                        // `WL-B14` (`[CLEAN-ROOM]`): isolate corrupt Opus packets to this single voice:
                        // reset only this voice's decoder and feed clean silence so neither future packets
                        // on this voice nor sibling voices on the shared APU connection are disrupted.
                        decoder.reset_state();
                        note_isolated_opus_error(command.id.stream, &why);
                        let silent = (command.frame_count as usize).min(MAX_FRAMES);
                        converter
                            .input
                            .resize(converter.input.len() + silent * channels, 0.0);
                        silent
                    }
                };
                count
            }
            None => {
                let n_f32 = bytes.len() / 4;
                let count = n_f32 / channels;
                let total = count * channels;
                converter.input.reserve(total);
                if connection.options & DEINTERLEAVED_INPUT != 0 && channels == 2 {
                    let chunks = bytes.as_chunks::<4>().0;
                    for i in 0..count {
                        converter.input.push(f32::from_le_bytes(chunks[i]));
                        converter.input.push(f32::from_le_bytes(chunks[count + i]));
                    }
                } else if total > 0 {
                    #[cfg(target_endian = "little")]
                    {
                        let base = converter.input.len();
                        // SAFETY: `total` f32s reserved; `bytes` has at least `total * 4` bytes;
                        // LE `f32` bytes match native layout regardless of source alignment.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                converter.input.as_mut_ptr().add(base).cast::<u8>(),
                                total * 4,
                            );
                            converter.input.set_len(base + total);
                        }
                    }
                    #[cfg(not(target_endian = "little"))]
                    {
                        let chunks = bytes.as_chunks::<4>().0;
                        for b in &chunks[..total] {
                            converter.input.push(f32::from_le_bytes(*b));
                        }
                    }
                }
                count
            }
        };
        let flush = command.id.options & FLUSH != 0;
        let used = converter.run(command.target_pitch, command.pitch_ramp, flush);
        let used_here = used.min(unconverted_before + added);

        let chunk = connection.chunk;
        let deinterleaved = connection.options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
        let ready = converter.output.len() / channels;
        // Room: a deinterleaved output has its second channel at `chunk`.
        // On `FLUSH`, drain all ready frames that fit in `cap` rather than capping at
        // one `chunk` (`51-larp-battlemage 6cd5fbf`, W12A-22d).
        let room = output_length as usize / 4;
        let cap = if deinterleaved { room.saturating_sub(chunk).min(chunk) } else { room / channels };
        let give = if flush {
            ready.min(cap)
        } else if ready >= chunk {
            chunk.min(cap)
        } else {
            0
        };
        if give > 0 {
            if deinterleaved {
                // SAFETY: `give <= chunk` and `chunk + give <= room = output_length / 4`.
                let write = |at: usize, v: f32| unsafe {
                    output.add(at * 4).cast::<[u8; 4]>().write_unaligned(v.to_le_bytes())
                };
                for i in 0..give {
                    write(i, converter.output[2 * i]);
                    write(chunk + i, converter.output[2 * i + 1]);
                }
            } else {
                #[cfg(target_endian = "little")]
                // SAFETY: `give * channels <= room = output_length / 4`; unaligned byte copy.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        converter.output.as_ptr().cast::<u8>(),
                        output,
                        give * channels * 4,
                    );
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let write = |at: usize, v: f32| unsafe {
                        output.add(at * 4).cast::<[u8; 4]>().write_unaligned(v.to_le_bytes())
                    };
                    for i in 0..give * channels {
                        write(i, converter.output[i]);
                    }
                }
            }
            converter.output.drain(..give * channels);
        }
        let left = converter.output.len() / channels;
        result.frames = give as u32;
        result.output_length = match (give, deinterleaved) {
            (0, _) => 0,
            (_, true) => ((chunk + give) * 4) as u32,
            _ => (give * channels * 4) as u32,
        };
        result.pitch = converter.pitch;
        result.state = (u32::from(give > 0) * OUTPUT_READY)
            | if left >= chunk { MORE_OUTPUT_AVAILABLE } else { NEED_MORE_INPUT };
        // As u16s: converted frames kept, input frames converted by this
        // command, an internal value, input frames kept unconverted.
        let kept = (converter.input.len() / channels) as u64;
        result.state_data = (left as u64).min(0xffff) | (used_here as u64).min(0xffff) << 16 | kept.min(0xffff) << 48;
    }
}

/// `XApuStateOptions`.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The pitches the converter takes (1/8 to 8/1).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;

/// Sample-rate converter filter quality (`LARP_APU_SRC=sinc|cubic|linear`, default `sinc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SrcMode {
    Sinc,
    Cubic,
    Linear,
}

fn src_mode() -> SrcMode {
    static MODE: std::sync::OnceLock<SrcMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_APU_SRC").ok().as_deref().map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("linear") => SrcMode::Linear,
        Some(s) if s.eq_ignore_ascii_case("cubic") => SrcMode::Cubic,
        _ => SrcMode::Sinc,
    })
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = 0.5 * x;
    for k in 1..25 {
        let r = half / k as f64;
        term *= r * r;
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Precomputed 64-phase × 8-tap Kaiser (β = 5.0) windowed-sinc LUT (`2,080` bytes, L1-resident).
/// Row 0 is exact cardinal `[0, 0, 0, 1, 0, 0, 0, 0]` (0.0 dB error at unity pitch).
fn sinc_lut() -> &'static [[f32; 8]; 65] {
    static LUT: std::sync::LazyLock<[[f32; 8]; 65]> = std::sync::LazyLock::new(|| {
        const BETA: f64 = 5.0;
        let inv_i0 = 1.0 / bessel_i0(BETA);
        let mut table = [[0.0f32; 8]; 65];
        table[0] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        table[64] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        for (p, row) in table.iter_mut().enumerate().take(64).skip(1) {
            let f = p as f64 / 64.0;
            let mut weights = [0.0f64; 8];
            let mut sum = 0.0f64;
            for (k, slot) in weights.iter_mut().enumerate() {
                let x = (k as isize - 3) as f64 - f;
                let u = x / 4.0;
                let w = if u.abs() < 1.0 {
                    bessel_i0(BETA * (1.0 - u * u).max(0.0).sqrt()) * inv_i0
                } else {
                    0.0
                };
                let v = sinc(x) * w;
                *slot = v;
                sum += v;
            }
            let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
            for k in 0..8 {
                row[k] = (weights[k] * inv) as f32;
            }
        }
        table
    });
    &LUT
}

/// 2D precomputed polyphase windowed-sinc LUT for downsampling (`pitch in (1.0, 8.0]`),
/// replacing 96 `f64::sin`/`cos` calls per sample with an L2-resident table lookup.
/// 32 log-spaced pitch bands × 65 phases × 32 `f32` taps (~266 KiB).
const DOWN_BANDS: usize = 32;

struct DownBand {
    half: usize,
    rows: [[f32; 32]; 65],
}

fn sinc_down_lut() -> &'static [DownBand; DOWN_BANDS] {
    static LUT: std::sync::LazyLock<Box<[DownBand; DOWN_BANDS]>> = std::sync::LazyLock::new(|| {
        let mut bands = Vec::with_capacity(DOWN_BANDS);
        for b in 0..DOWN_BANDS {
            let pitch_hi = 8.0_f64.powf((b + 1) as f64 / DOWN_BANDS as f64);
            let fc = (0.95 / pitch_hi).min(1.0);
            let half = (4.0 * pitch_hi).ceil().min(16.0) as isize;
            let inv_half = 1.0 / half as f64;
            let mut rows = [[0.0f32; 32]; 65];
            for (p, row) in rows.iter_mut().enumerate() {
                let t = p as f64 / 64.0;
                let mut weights = [0.0f64; 32];
                let mut w_sum = 0.0f64;
                for m in -(half - 1)..=half {
                    let x = m as f64 - t;
                    let a = std::f64::consts::PI * x * inv_half;
                    let win = 0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos();
                    let tap = sinc(fc * x) * win;
                    weights[(m + 15) as usize] = tap;
                    w_sum += tap;
                }
                let inv = if w_sum.abs() > 1e-12 { 1.0 / w_sum } else { 1.0 };
                for k in 0..32 {
                    row[k] = (weights[k] * inv) as f32;
                }
            }
            bands.push(DownBand { half: half as usize, rows });
        }
        bands.into_boxed_slice().try_into().ok().unwrap()
    });
    &LUT
}

#[inline]
fn down_band_index(pitch: f32) -> usize {
    // Log2(pitch) / Log2(8.0) * DOWN_BANDS; clamp safely into 0..DOWN_BANDS.
    let norm = pitch.log2() * (DOWN_BANDS as f32 / 3.0);
    (norm.floor().max(0.0) as usize).min(DOWN_BANDS - 1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// 8-tap AVX2+FMA interpolated FIR on contiguous mono slice `samples` (`len >= 8`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir8_mono_avx2(samples: *const f32, r0: *const f32, r1: *const f32, frac: f32) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let vf = _mm256_set1_ps(frac);
        let w0 = _mm256_loadu_ps(r0);
        let w1 = _mm256_loadu_ps(r1);
        let w = _mm256_fmadd_ps(_mm256_sub_ps(w1, w0), vf, w0);
        let s = _mm256_loadu_ps(samples);
        hsum256_ps(_mm256_mul_ps(s, w))
    }
}

/// N-tap (multiple of 8) AVX2+FMA interpolated FIR on contiguous mono slice.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_mono_avx2(samples: *const f32, r0: *const f32, r1: *const f32, frac: f32, taps: usize) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let vf = _mm256_set1_ps(frac);
        let mut acc = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < taps {
            let w0 = _mm256_loadu_ps(r0.add(k));
            let w1 = _mm256_loadu_ps(r1.add(k));
            let w = _mm256_fmadd_ps(_mm256_sub_ps(w1, w0), vf, w0);
            let s = _mm256_loadu_ps(samples.add(k));
            acc = _mm256_fmadd_ps(s, w, acc);
            k += 8;
        }
        hsum256_ps(acc)
    }
}

/// N-tap (multiple of 8) AVX2+FMA interpolated FIR on contiguous interleaved stereo slice (`2*taps` f32s).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_stereo_avx2(samples: *const f32, r0: *const f32, r1: *const f32, frac: f32, taps: usize) -> (f32, f32) {
    use std::arch::x86_64::*;
    unsafe {
        let vf = _mm256_set1_ps(frac);
        let mut acc_l = _mm256_setzero_ps();
        let mut acc_r = _mm256_setzero_ps();
        let mut k = 0usize;
        while k < taps {
            let w0 = _mm256_loadu_ps(r0.add(k));
            let w1 = _mm256_loadu_ps(r1.add(k));
            let w = _mm256_fmadd_ps(_mm256_sub_ps(w1, w0), vf, w0);
            let s0 = _mm256_loadu_ps(samples.add(2 * k));
            let s1 = _mm256_loadu_ps(samples.add(2 * k + 8));
            let l_shuf = _mm256_shuffle_ps(s0, s1, 0x88);
            let r_shuf = _mm256_shuffle_ps(s0, s1, 0xDD);
            let sl = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(l_shuf), 0xD8));
            let sr = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(r_shuf), 0xD8));
            acc_l = _mm256_fmadd_ps(sl, w, acc_l);
            acc_r = _mm256_fmadd_ps(sr, w, acc_r);
            k += 8;
        }
        (hsum256_ps(acc_l), hsum256_ps(acc_r))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn resample_sinc_up_batch_avx2(
    input: &[f32],
    frames: usize,
    channels: usize,
    lut: &[[f32; 8]; 65],
    pos: &mut f64,
    pitch: f32,
    out: &mut Vec<f32>,
) {
    let in_ptr = input.as_ptr();
    let step = f64::from(pitch);
    let mut p = *pos;
    if channels == 1 {
        while {
            let i = p as usize;
            i >= 3 && i + 4 < frames
        } {
            let i = p as usize;
            let t = p - i as f64;
            let scaled = t * 64.0;
            let phase = (scaled as usize).min(63);
            let frac = (scaled - phase as f64) as f32;
            // SAFETY: `i >= 3 && i + 4 < frames` => `[i - 3 .. i + 5]` in bounds; `phase < 64`.
            let y = unsafe {
                fir8_mono_avx2(
                    in_ptr.add(i - 3),
                    lut.get_unchecked(phase).as_ptr(),
                    lut.get_unchecked(phase + 1).as_ptr(),
                    frac,
                )
            };
            out.push(y);
            p += step;
        }
    } else {
        while {
            let i = p as usize;
            i >= 3 && i + 4 < frames
        } {
            let i = p as usize;
            let t = p - i as f64;
            let scaled = t * 64.0;
            let phase = (scaled as usize).min(63);
            let frac = (scaled - phase as f64) as f32;
            // SAFETY: `i >= 3 && i + 4 < frames` => 8 stereo pairs from `(i - 3) * 2` in bounds.
            let (yl, yr) = unsafe {
                fir_stereo_avx2(
                    in_ptr.add((i - 3) * 2),
                    lut.get_unchecked(phase).as_ptr(),
                    lut.get_unchecked(phase + 1).as_ptr(),
                    frac,
                    8,
                )
            };
            out.push(yl);
            out.push(yr);
            p += step;
        }
    }
    *pos = p;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn resample_sinc_down_batch_avx2(
    input: &[f32],
    channels: usize,
    band: &DownBand,
    slot_off: usize,
    taps: usize,
    min_i: usize,
    max_i_incl: usize,
    pos: &mut f64,
    pitch: f32,
    out: &mut Vec<f32>,
) {
    let in_ptr = input.as_ptr();
    let step = f64::from(pitch);
    let mut p = *pos;
    if channels == 1 {
        while {
            let i = p as usize;
            i >= min_i && i <= max_i_incl
        } {
            let i = p as usize;
            let t = p - i as f64;
            let scaled = t * 64.0;
            let phase = (scaled as usize).min(63);
            let frac = (scaled - phase as f64) as f32;
            // SAFETY: `i >= min_i && i <= max_i_incl` guarantees `[i - min_i .. i - min_i + taps]` in bounds.
            let y = unsafe {
                fir_mono_avx2(
                    in_ptr.add(i - min_i),
                    band.rows.get_unchecked(phase).as_ptr().add(slot_off),
                    band.rows.get_unchecked(phase + 1).as_ptr().add(slot_off),
                    frac,
                    taps,
                )
            };
            out.push(y);
            p += step;
        }
    } else {
        while {
            let i = p as usize;
            i >= min_i && i <= max_i_incl
        } {
            let i = p as usize;
            let t = p - i as f64;
            let scaled = t * 64.0;
            let phase = (scaled as usize).min(63);
            let frac = (scaled - phase as f64) as f32;
            // SAFETY: stereo range `[(i - min_i) * 2 .. + 2 * taps]` in bounds.
            let (yl, yr) = unsafe {
                fir_stereo_avx2(
                    in_ptr.add((i - min_i) * 2),
                    band.rows.get_unchecked(phase).as_ptr().add(slot_off),
                    band.rows.get_unchecked(phase + 1).as_ptr().add(slot_off),
                    frac,
                    taps,
                )
            };
            out.push(yl);
            out.push(yr);
            p += step;
        }
    }
    *pos = p;
}

/// Cross-packet history depth in frames (16 frames covers `half <= 16` up to 8× downsampling).
const HISTORY_FRAMES: usize = 16;

/// A stream's sample-rate converter: `pitch` input frames per output frame,
/// using adaptive windowed-sinc (`LARP_APU_SRC=sinc`, default), Catmull-Rom
/// cubic (`cubic`), or 2-tap linear (`linear`) interpolation with zero-alloc
/// cross-packet history and `FLUSH` tail draining.
struct Converter {
    channels: usize,
    start_pitch: f32,
    pitch: f32,
    /// Input frames not used up yet (interleaved), and where in them the
    /// next output frame is read.
    input: Vec<f32>,
    pos: f64,
    /// Fixed zero-alloc history of the last 16 consumed input frames before `input[0]`:
    /// `history[15]` is frame `-1`, `history[16 - k]` is frame `-k`.
    history: [[f32; 2]; HISTORY_FRAMES],
    /// Converted frames not given out yet (interleaved).
    output: Vec<f32>,
}

impl Converter {
    fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = if start_pitch.is_finite() { start_pitch.clamp(*PITCHES.start(), *PITCHES.end()) } else { 1.0 };
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            input: Vec::new(),
            pos: 0.0,
            history: [[0.0; 2]; HISTORY_FRAMES],
            output: Vec::new(),
        }
    }

    fn reinit(&mut self, start_pitch: f32) {
        let sp = if start_pitch.is_finite() {
            start_pitch.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            1.0
        };
        self.start_pitch = sp;
        self.reset();
    }

    fn reset(&mut self) {
        self.pitch = self.start_pitch;
        self.input.clear();
        self.pos = 0.0;
        self.history = [[0.0; 2]; HISTORY_FRAMES];
        self.output.clear();
    }

    #[inline]
    fn sample_at(&self, idx: isize, c: usize, frames: usize) -> f32 {
        if idx < 0 {
            let back = (-idx) as usize;
            if back <= HISTORY_FRAMES {
                self.history[HISTORY_FRAMES - back][c]
            } else {
                0.0
            }
        } else {
            let u = idx as usize;
            if u < frames {
                self.input[u * self.channels + c]
            } else {
                0.0
            }
        }
    }

    fn run(&mut self, target: f32, ramp: f32, flush: bool) -> usize {
        self.run_with_mode(target, ramp, flush, src_mode())
    }

    /// Converts as far as the input (and lookahead) reaches, draining trailing
    /// buffered frames when `flush` is set; returns the input frames consumed.
    fn run_with_mode(&mut self, target: f32, ramp: f32, flush: bool, mode: SrcMode) -> usize {
        let channels = self.channels;
        let frames = self.input.len() / channels;
        let target = if target.is_finite() { target.clamp(*PITCHES.start(), *PITCHES.end()) } else { self.pitch };
        let ramp = ramp.abs();
        // Bit-exact unity-pitch fast path: at exact integer `pos` with `pitch == 1.0`
        // and `target == 1.0`, Linear/Cubic/Sinc (`lut[0] = [0,0,0,1,0,0,0,0]`) all
        // evaluate identically to copying `input[i]` verbatim.
        if self.pitch == 1.0 && target == 1.0 && self.pos == self.pos.trunc() {
            let lookahead = match mode {
                SrcMode::Linear => 1usize,
                SrcMode::Cubic => 2usize,
                SrcMode::Sinc => 4usize,
            };
            let start = self.pos as usize;
            let end = if flush {
                frames
            } else {
                frames.saturating_sub(lookahead)
            };
            if start < end {
                self.output
                    .extend(&self.input[start * channels..end * channels]);
                self.pos = end as f64;
            }
        } else {
            let lut = sinc_lut();
            let down_lut = sinc_down_lut();
            #[cfg(target_arch = "x86_64")]
            let has_avx2 = std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma");
            let mut band_idx = if self.pitch > 1.0 { down_band_index(self.pitch) } else { 0 };

            loop {
                let lookahead = match mode {
                    SrcMode::Linear => 1usize,
                    SrcMode::Cubic => 2usize,
                    SrcMode::Sinc => {
                        if self.pitch <= 1.0 {
                            4usize
                        } else {
                            down_lut[band_idx].half
                        }
                    }
                };
                let i = self.pos as usize;
                if flush {
                    if self.pos >= frames as f64 {
                        break;
                    }
                } else if i + lookahead >= frames {
                    break;
                }
                // Single-entry AVX2+FMA interior batch path when pitch is steady:
                // eliminates per-sample `vzeroupper`, `down_band_index` (`log2`), and branch overhead.
                #[cfg(target_arch = "x86_64")]
                if mode == SrcMode::Sinc && has_avx2 && self.pitch == target {
                    if self.pitch <= 1.0 {
                        if i >= 3 && i + 4 < frames {
                            let est = ((frames - 4 - i) as f64 / f64::from(self.pitch)) as usize + 1;
                            self.output.reserve(est * channels);
                            // SAFETY: `has_avx2` verified; interior bounds checked inside batch loop.
                            unsafe {
                                resample_sinc_up_batch_avx2(
                                    &self.input,
                                    frames,
                                    channels,
                                    lut,
                                    &mut self.pos,
                                    self.pitch,
                                    &mut self.output,
                                );
                            }
                            continue;
                        }
                    } else {
                        let band = &down_lut[band_idx];
                        let (slot_off, taps) = if band.half <= 8 { (8usize, 16usize) } else { (0usize, 32usize) };
                        let min_i = 15 - slot_off;
                        let need_right = taps - min_i;
                        if frames >= need_right {
                            let max_i_incl = frames - need_right;
                            if i >= min_i && i <= max_i_incl {
                                let est = ((max_i_incl - i) as f64 / f64::from(self.pitch)) as usize + 1;
                                self.output.reserve(est * channels);
                                // SAFETY: `has_avx2` verified; `[i - min_i .. + taps]` in bounds & `i + half < frames`.
                                unsafe {
                                    resample_sinc_down_batch_avx2(
                                        &self.input,
                                        channels,
                                        band,
                                        slot_off,
                                        taps,
                                        min_i,
                                        max_i_incl,
                                        &mut self.pos,
                                        self.pitch,
                                        &mut self.output,
                                    );
                                }
                                continue;
                            }
                        }
                    }
                }
                let t = self.pos - i as f64;
                let base = i as isize;
                match mode {
                    SrcMode::Linear => {
                        let tf = t as f32;
                        for c in 0..channels {
                            let a = self.sample_at(base, c, frames);
                            let b = self.sample_at(base + 1, c, frames);
                            self.output.push(a + (b - a) * tf);
                        }
                    }
                    SrcMode::Cubic => {
                        let tf = t as f32;
                        for c in 0..channels {
                            let y0 = self.sample_at(base - 1, c, frames);
                            let y1 = self.sample_at(base, c, frames);
                            let y2 = self.sample_at(base + 1, c, frames);
                            let y3 = self.sample_at(base + 2, c, frames);
                            let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
                            let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
                            let a2 = -0.5 * y0 + 0.5 * y2;
                            self.output.push(((a0 * tf + a1) * tf + a2) * tf + y1);
                        }
                    }
                    SrcMode::Sinc if self.pitch <= 1.0 => {
                        let scaled = t * 64.0;
                        let phase = (scaled as usize).min(63);
                        let frac = (scaled - phase as f64) as f32;
                        let r0 = &lut[phase];
                        let r1 = &lut[phase + 1];
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2 && i >= 3 && i + 4 < frames {
                            let start = (i - 3) * channels;
                            if channels == 1 {
                                // SAFETY: `has_avx2` verified; `i - 3 + 8 <= frames`.
                                let y = unsafe {
                                    fir8_mono_avx2(self.input.as_ptr().add(start), r0.as_ptr(), r1.as_ptr(), frac)
                                };
                                self.output.push(y);
                            } else {
                                // SAFETY: `has_avx2` verified; `i - 3 + 8 <= frames` stereo pairs.
                                let (yl, yr) = unsafe {
                                    fir_stereo_avx2(self.input.as_ptr().add(start), r0.as_ptr(), r1.as_ptr(), frac, 8)
                                };
                                self.output.push(yl);
                                self.output.push(yr);
                            }
                        } else {
                            let mut w = [0.0f32; 8];
                            for k in 0..8 {
                                w[k] = r0[k] + (r1[k] - r0[k]) * frac;
                            }
                            for c in 0..channels {
                                let mut acc = 0.0f32;
                                for (k, &wk) in w.iter().enumerate() {
                                    acc += self.sample_at(base + (k as isize - 3), c, frames) * wk;
                                }
                                self.output.push(acc);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut w = [0.0f32; 8];
                            for k in 0..8 {
                                w[k] = r0[k] + (r1[k] - r0[k]) * frac;
                            }
                            for c in 0..channels {
                                let mut acc = 0.0f32;
                                for (k, &wk) in w.iter().enumerate() {
                                    acc += self.sample_at(base + (k as isize - 3), c, frames) * wk;
                                }
                                self.output.push(acc);
                            }
                        }
                    }
                    SrcMode::Sinc => {
                        let band = &down_lut[band_idx];
                        let scaled = t * 64.0;
                        let phase = (scaled as usize).min(63);
                        let frac = (scaled - phase as f64) as f32;
                        let r0 = &band.rows[phase];
                        let r1 = &band.rows[phase + 1];
                        let half = band.half;
                        // Taps occupy `m in -(half-1)..=half`, stored at slot `m + 15`.
                        // When `half <= 8`, all active taps fit in the center 16 slots `8..24`.
                        let (slot_off, taps) = if half <= 8 { (8usize, 16usize) } else { (0usize, 32usize) };
                        let m_first = slot_off as isize - 15;
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2 && base + m_first >= 0 && (base + m_first) as usize + taps <= frames {
                            let start = (base + m_first) as usize * channels;
                            if channels == 1 {
                                // SAFETY: `has_avx2` verified and `[start..start+taps]` is in bounds.
                                let y = unsafe {
                                    fir_mono_avx2(
                                        self.input.as_ptr().add(start),
                                        r0.as_ptr().add(slot_off),
                                        r1.as_ptr().add(slot_off),
                                        frac,
                                        taps,
                                    )
                                };
                                self.output.push(y);
                            } else {
                                // SAFETY: `has_avx2` verified and stereo range is in bounds.
                                let (yl, yr) = unsafe {
                                    fir_stereo_avx2(
                                        self.input.as_ptr().add(start),
                                        r0.as_ptr().add(slot_off),
                                        r1.as_ptr().add(slot_off),
                                        frac,
                                        taps,
                                    )
                                };
                                self.output.push(yl);
                                self.output.push(yr);
                            }
                        } else {
                            let mut acc = [0.0f32; 2];
                            for k in slot_off..slot_off + taps {
                                let wk = r0[k] + (r1[k] - r0[k]) * frac;
                                let m = k as isize - 15;
                                for (c, slot) in acc.iter_mut().enumerate().take(channels) {
                                    *slot += self.sample_at(base + m, c, frames) * wk;
                                }
                            }
                            for &val in acc.iter().take(channels) {
                                self.output.push(val);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut acc = [0.0f32; 2];
                            for k in slot_off..slot_off + taps {
                                let wk = r0[k] + (r1[k] - r0[k]) * frac;
                                let m = k as isize - 15;
                                for (c, slot) in acc.iter_mut().enumerate().take(channels) {
                                    *slot += self.sample_at(base + m, c, frames) * wk;
                                }
                            }
                            for &val in acc.iter().take(channels) {
                                self.output.push(val);
                            }
                        }
                    }
                }
                self.pos += f64::from(self.pitch);
                // No ramp: straight to the target.
                let next_pitch = if ramp == 0.0 {
                    target
                } else if self.pitch < target {
                    (self.pitch + ramp).min(target)
                } else {
                    (self.pitch - ramp).max(target)
                };
                if next_pitch != self.pitch {
                    self.pitch = next_pitch;
                    if self.pitch > 1.0 {
                        band_idx = down_band_index(self.pitch);
                    }
                }
            }
        }

        let used = (self.pos as usize).min(frames);
        if used > 0 {
            if used >= HISTORY_FRAMES {
                let start = used - HISTORY_FRAMES;
                for h in 0..HISTORY_FRAMES {
                    let f = start + h;
                    for c in 0..channels {
                        self.history[h][c] = self.input[f * channels + c];
                    }
                }
            } else {
                self.history.copy_within(used..HISTORY_FRAMES, 0);
                let dst_start = HISTORY_FRAMES - used;
                for h in 0..used {
                    for c in 0..channels {
                        self.history[dst_start + h][c] = self.input[h * channels + c];
                    }
                }
            }
            self.input.drain(..used * channels);
            self.pos -= used as f64;
        }
        used
    }
}

/// `LARP_VOICE_LOG=<ms>`: every `ms`, a line per active stream with the
/// frames decoded for it since it was activated (`None`: deactivated).
#[cfg(feature = "diagnostics")]
fn opus_log(connection: *const Connection, stream: usize, frames: Option<u32>) {
    use std::collections::BTreeMap;
    use std::time::Instant;
    type Log = (Option<Instant>, BTreeMap<(usize, usize), u64>);
    static LOG: Mutex<Log> = Mutex::new((None, BTreeMap::new()));
    let Some(ms) = super::audio::voice_log_ms() else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    let key = (connection as usize, stream);
    let Some(frames) = frames else {
        log.1.remove(&key);
        return;
    };
    *log.1.entry(key).or_default() += u64::from(frames);
    if log.0.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    log.0 = Some(Instant::now());
    for (&(connection, stream), &frames) in &log.1 {
        tracing::info!(
            connection = format_args!("{connection:#x}"),
            stream,
            frames,
            "Opus stream position"
        );
    }
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(decoder: &mut Decoder, pcm: &mut Vec<f32>, options: u32, command: &Process, result: &mut ApuResult) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let need = MAX_FRAMES * channels;
    if pcm.len() < need {
        pcm.resize(need, 0.0);
    }
    let decoded = match decoder.decode(packet, MAX_FRAMES, &mut pcm[..need]) {
        Ok(n) => n,
        Err(why) => {
            // `WL-B14` (`[CLEAN-ROOM]`): isolate corrupt Opus packets to this single voice
            // (reset decoder state + output zeroed silence with `S_OK`).
            decoder.reset_state();
            note_isolated_opus_error(command.id.stream, &why);
            let frames = (command.frame_count as usize)
                .min(MAX_FRAMES)
                .min(output_length as usize / (4 * channels));
            let bytes = frames * channels * 4;
            if bytes > 0 {
                // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes.
                unsafe { std::ptr::write_bytes(output, 0, bytes) };
            }
            result.frames = frames as u32;
            result.output_length = bytes as u32;
            result.error = S_OK;
            return;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &mut pcm[first * channels..(first + frames) * channels];
    if sanitize_pcm_slice(kept) {
        decoder.reset_state();
    }
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            #[cfg(target_endian = "little")]
            // SAFETY: `out.len() == kept.len() * 4`; unaligned byte copy on LE host.
            unsafe {
                std::ptr::copy_nonoverlapping(kept.as_ptr().cast::<u8>(), out.as_mut_ptr(), bytes);
            }
            #[cfg(not(target_endian = "little"))]
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let inner = &unsafe { &*handle }.inner;
    if inner.ready_count.load(Ordering::Acquire) == 0 {
        return PENDING_RESULTS;
    }
    let mut state = inner.lock_queue();
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    inner.ready_count.fetch_sub(1, Ordering::Release);
    let stream = result.id.stream as usize;
    inner.queued[stream].fetch_sub(1, Ordering::AcqRel);
    inner.dequeued.fetch_add(1, Ordering::Relaxed);
    drop(state);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let inner = &unsafe { &*handle }.inner;
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(inner.dequeued.load(Ordering::Acquire)) };
    }
    inner.ready_count.load(Ordering::Acquire)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn the_converter_follows_its_pitch() {
        // Legacy linear mode keeps exact 1-frame lookahead parity.
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run_with_mode(1.0, 0.0, false, SrcMode::Linear), 99);
        assert_eq!(c.output.iter().copied().collect::<Vec<_>>(), (0..99).map(|i| i as f32).collect::<Vec<_>>());
        let mut c = Converter::new(1, 0.5);
        c.input.extend([0.0, 1.0, 2.0]);
        c.run_with_mode(0.5, 0.0, false, SrcMode::Linear);
        assert_eq!(c.output.iter().copied().collect::<Vec<_>>(), [0.0, 0.5, 1.0, 1.5]);

        // Sinc mode at unity pitch (1.0): exact cardinal row 0 -> bit-exact passthrough (lookahead 4).
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run_with_mode(1.0, 0.0, false, SrcMode::Sinc), 96);
        assert_eq!(c.output.iter().copied().collect::<Vec<_>>(), (0..96).map(|i| i as f32).collect::<Vec<_>>());
        // Flush drains the remaining 4 frames cleanly.
        assert_eq!(c.run_with_mode(1.0, 0.0, true, SrcMode::Sinc), 4);
        assert_eq!(c.output.iter().copied().collect::<Vec<_>>(), (0..100).map(|i| i as f32).collect::<Vec<_>>());

        // Pitch 2 with flush: half as many frames.
        let mut c = Converter::new(2, 2.0);
        c.input.extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run_with_mode(2.0, 0.0, true, SrcMode::Sinc);
        assert_eq!(c.output.len() / 2, 100);
        // A ramp moves the pitch by its rate per output frame, up to the target.
        let mut c = Converter::new(1, 1.0);
        c.input.extend(std::iter::repeat_n(0.0, 60));
        c.run_with_mode(1.5, 0.01, false, SrcMode::Sinc);
        assert!(c.pitch > 1.3 && c.pitch <= 1.5, "{}", c.pitch);
        c.input.extend(std::iter::repeat_n(0.0, 500));
        c.run_with_mode(1.5, 0.01, false, SrcMode::Sinc);
        assert_eq!(c.pitch, 1.5);
        // Pitches outside 1/8 to 8 are taken to the nearest.
        assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
    }

    #[test]
    fn sinc_src_high_snr_alias_rejection_and_packet_continuity() {
        // 1. Sine-wave SNR at non-integer upsampling (0.73) and downsampling (1.37).
        for (pitch, freq) in [(0.73f32, 1000.0f64), (1.37f32, 1000.0f64)] {
            let n_in = 1024usize;
            let sr = 48_000.0f64;
            let mut c = Converter::new(1, pitch);
            c.input.extend((0..n_in).map(|i| (std::f64::consts::TAU * freq * i as f64 / sr).sin() as f32));
            c.run_with_mode(pitch, 0.0, false, SrcMode::Sinc);
            let out: Vec<f32> = c.output.iter().copied().collect();
            assert!(out.len() > 400);
            // Skip startup edge transient (first 32 samples) and measure SNR vs analytical sine.
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for (k, &y) in out.iter().enumerate().skip(32) {
                let expected = (std::f64::consts::TAU * freq * (k as f64 * f64::from(pitch)) / sr).sin();
                sig += expected * expected;
                let d = f64::from(y) - expected;
                err += d * d;
            }
            let snr_db = 10.0 * (sig / err.max(1e-18)).log10();
            assert!(snr_db > 45.0, "pitch {pitch}: expected >45 dB SNR, got {snr_db:.1} dB");
        }

        // 2. Alias rejection at pitch = 3.0 (input Nyquist/3 = 8 kHz; 15 kHz tone must be strongly attenuated).
        let mut c = Converter::new(1, 3.0);
        let n_in = 1536usize;
        c.input.extend((0..n_in).map(|i| (std::f64::consts::TAU * 15_000.0 * i as f64 / 48_000.0).sin() as f32));
        c.run_with_mode(3.0, 0.0, false, SrcMode::Sinc);
        let rms = (c.output.iter().skip(32).map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
            / (c.output.len() - 32) as f64)
            .sqrt();
        assert!(rms < 0.02, "15 kHz alias at 3x downsample must be strongly attenuated, rms={rms:.5}");

        // 3. Multi-packet split continuity vs single-buffer conversion (< 1e-5 RMS).
        let total = 600usize;
        let signal: Vec<f32> = (0..total)
            .map(|i| {
                (i as f32 * 0.09).sin() * 0.6 + (i as f32 * 0.23).cos() * 0.3
            })
            .collect();
        for pitch in [0.73f32, 1.37f32] {
            let mut single = Converter::new(1, pitch);
            single.input.extend_from_slice(&signal);
            single.run_with_mode(pitch, 0.0, true, SrcMode::Sinc);

            let mut split = Converter::new(1, pitch);
            for chunk in signal.chunks(73) {
                split.input.extend_from_slice(chunk);
                split.run_with_mode(pitch, 0.0, false, SrcMode::Sinc);
            }
            split.run_with_mode(pitch, 0.0, true, SrcMode::Sinc);

            assert_eq!(single.output.len(), split.output.len(), "pitch {pitch}: split length mismatch");
            let diff_rms = (single
                .output
                .iter()
                .zip(split.output.iter())
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum::<f64>()
                / single.output.len() as f64)
                .sqrt();
            assert!(diff_rms < 1e-5, "pitch {pitch}: packet-split RMS error {diff_rms:.2e}");
        }
    }

    fn connect(process: u32, chunk: u32, options: u32) -> (*mut Connection, *mut u8) {
        let input = ConnectInput { process, streams: 2, commands_per_stream: 4, memory: 0x4_0000, frames_per_output: chunk, options };
        let mut output = ConnectOutput { memory: std::ptr::null_mut(), result_event: std::ptr::null_mut() };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output.memory.cast())
    }

    fn dequeue_wait(handle: *mut Connection) -> ApuResult {
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        loop {
            let hr = XApuDequeueResult(handle, result.as_mut_ptr());
            if hr == S_OK {
                // SAFETY: written above.
                return unsafe { result.assume_init() };
            }
            assert_eq!(hr, PENDING_RESULTS);
            std::thread::yield_now();
        }
    }

    fn run(handle: *mut Connection, command: *const CommandId) -> ApuResult {
        assert_eq!(XApuEnqueueCommand(handle, command, std::ptr::null_mut()), S_OK);
        dequeue_wait(handle)
    }

    fn activate(stream: u32, channels: u32, pitch: f32) -> Activate {
        Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: pitch,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        }
    }

    /// Float PCM converted at pitch 1 comes out in whole outputs of the
    /// connection's size, the rest kept; `Flush` gives out what there is.
    #[test]
    fn pcm_converts_in_whole_outputs() {
        // A converting kind needs an output size; decoding alone has none.
        let bad = ConnectInput { process: CONVERT_PCM, streams: 1, commands_per_stream: 1, memory: 0x1000, frames_per_output: 300, options: 0 };
        let mut out = ConnectOutput { memory: std::ptr::null_mut(), result_event: std::ptr::null_mut() };
        let mut h = std::ptr::null_mut();
        assert_eq!(XApuConnect(&bad, &mut out, &mut h), E_INVALIDARG);

        for deinterleaved in [false, true] {
            let options = if deinterleaved { DEINTERLEAVED_OUTPUT } else { 0 };
            let (handle, base) = connect(CONVERT_PCM, 256, options);
            let start = activate(0, 2, 1.0);
            let error = run(handle, (&raw const start).cast()).error;
            assert_eq!(error, S_OK);
            // 200 stereo frames: left counts up, right down.
            let frames = 200usize;
            let samples: Vec<f32> = (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect();
            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(samples.as_ptr().cast::<u8>(), base, samples.len() * 4) };
            let mut command = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: frames as u32,
                input_length: (samples.len() * 4) as u32,
                input: base,
                output_length: 256 * 2 * 4,
                output: base.wrapping_add(0x1_0000),
            };
            // 196 converted with sinc 4-frame lookahead: less than an output, kept.
            let first = run(handle, (&raw const command).cast());
            let (error, given, state, data) = (first.error, first.frames, first.state, first.state_data);
            assert_eq!((error, given, state & NEED_MORE_INPUT), (S_OK, 0, NEED_MORE_INPUT));
            assert_eq!(data & 0xffff, 196, "converted and kept");
            // 396 converted: one output of 256 frames, 140 kept in output, 4 in input lookahead.
            let second = run(handle, (&raw const command).cast());
            let (given, state, data) = (second.frames, second.state, second.state_data);
            assert_eq!((given, state & OUTPUT_READY), (256, OUTPUT_READY));
            assert_eq!(data & 0xffff, 140);
            // SAFETY: the output just written.
            let pcm = unsafe { std::slice::from_raw_parts(base.wrapping_add(0x1_0000).cast::<f32>(), 512) };
            let frame = |i: usize| if deinterleaved { (pcm[i], pcm[256 + i]) } else { (pcm[2 * i], pcm[2 * i + 1]) };
            for i in [0, 1, 199, 200, 255] {
                assert_eq!(frame(i), ((i % 200) as f32, -((i % 200) as f32)), "frame {i}");
            }
            // Flush: drains both the 140 kept AND the 4 remaining lookahead frames -> 144 (400 total!).
            command.id.options = FLUSH;
            command.input_length = 0;
            let flushed = run(handle, (&raw const command).cast());
            let given = flushed.frames;
            assert_eq!(given, 144);
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Opus decoded and converted at pitch 2: half the frames, in outputs.
    #[test]
    fn decoded_opus_converts_at_its_pitch() {
        let tone: Vec<f32> = (0..960).map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5).collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        let (handle, base) = connect(DECODE_CONVERT_OPUS, 480, 0);
        let start = activate(1, 1, 2.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let mut command = Process {
            id: id(PROCESS, 1),
            pitch_ramp: 0.0,
            target_pitch: 2.0,
            first_frame: 0,
            frame_count: u32::MAX,
            input_length: n as u32,
            input: base,
            output_length: 480 * 4,
            output: base.wrapping_add(0x1_0000),
        };
        command.id.options = FLUSH;
        // 960 frames at pitch 2 with FLUSH: 480 out, one whole output.
        let result = run(handle, (&raw const command).cast());
        let (error, frames, pitch) = (result.error, result.frames, result.pitch);
        assert_eq!((error, frames, pitch), (S_OK, 480, 2.0));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        while XApuGetResultCount(handle, std::ptr::null_mut()) < 2 {
            std::thread::yield_now();
        }
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let first = dequeue_wait(handle);
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        let decoded = dequeue_wait(handle);
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        let error = dequeue_wait(handle).error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let err = dequeue_wait(handle).error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let err = dequeue_wait(handle).error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let decoded = dequeue_wait(handle);
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn flush_drains_all_ready_frames_that_fit_beyond_one_chunk() {
        let chunk = 256usize;
        let (handle, base) = connect(CONVERT_PCM, chunk as u32, 0);
        let act = activate(0, 1, 1.0);
        assert_eq!(XApuEnqueueCommand(handle, (&raw const act).cast(), std::ptr::null_mut()), S_OK);
        let r = dequeue_wait(handle);
        assert_eq!({ r.error }, S_OK);

        let frames = 400usize;
        let input_bytes = frames * 4;
        let out_offset = 4096usize;
        // SAFETY: connection memory holds both input and output slices.
        unsafe {
            for i in 0..frames {
                base.add(i * 4)
                    .cast::<[u8; 4]>()
                    .write_unaligned((i as f32 * 0.01).to_le_bytes());
            }
        }
        let cmd = Process {
            id: CommandId { options: FLUSH, ..id(CONVERT_PCM, 0) },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 0,
            input_length: input_bytes as u32,
            input: base,
            output_length: (512 * 4) as u32,
            output: unsafe { base.add(out_offset) },
        };
        assert_eq!(XApuEnqueueCommand(handle, (&raw const cmd).cast(), std::ptr::null_mut()), S_OK);
        let r = dequeue_wait(handle);
        assert_eq!({ r.error }, S_OK);
        assert!(
            r.frames as usize > chunk,
            "flush should drain more than one chunk (got {})",
            { r.frames }
        );
        assert_eq!(r.state & MORE_OUTPUT_AVAILABLE, 0);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn async_coproc_ring_ordering_and_kill_switch() {
        assert!(parse_apu_async(None, None));
        assert!(!parse_apu_async(Some("0"), None));
        assert!(!parse_apu_async(None, Some("0")));
        assert!(parse_apu_async(Some("1"), Some("0")));

        // Verify Vyukov lock-free ring FIFO ordering across wraparound and concurrent producers.
        let ring = Arc::new(ApuReadyQueue::new());
        for i in 0..1024usize {
            ring.push(i);
            assert_eq!(ring.pop(), i);
        }
        let total = 2000usize;
        let producers = 4usize;
        let per = total / producers;
        let r_cons = Arc::clone(&ring);
        let cons = std::thread::spawn(move || {
            let mut out = Vec::with_capacity(total);
            for _ in 0..total {
                out.push(r_cons.pop());
            }
            out
        });
        std::thread::scope(|s| {
            for p in 0..producers {
                let r_prod = Arc::clone(&ring);
                s.spawn(move || {
                    for k in 0..per {
                        r_prod.push(p * per + k);
                    }
                });
            }
        });
        let mut got = cons.join().unwrap();
        got.sort_unstable();
        assert_eq!(got, (0..total).collect::<Vec<_>>());

        // End-to-end async multi-stream signal/event ordering on `XApuEnqueueCommand`.
        let before = apu_async_blocks();
        let (handle, mem) = connect(CONVERT_PCM, 256, RESULT_EVENT);
        let act0 = activate(0, 1, 1.0);
        let act1 = activate(1, 1, 1.0);
        assert_eq!(XApuEnqueueCommand(handle, &act0.id, std::ptr::null_mut()), S_OK);
        assert_eq!(XApuEnqueueCommand(handle, &act1.id, std::ptr::null_mut()), S_OK);
        let e_act0 = dequeue_wait(handle).error;
        let e_act1 = dequeue_wait(handle).error;
        assert_eq!(e_act0, S_OK);
        assert_eq!(e_act1, S_OK);
        let pcm = [0.5f32; 256];
        let pcm_bytes = unsafe { std::slice::from_raw_parts(pcm.as_ptr().cast::<u8>(), 256 * 4) };
        unsafe { std::ptr::copy_nonoverlapping(pcm_bytes.as_ptr(), mem, pcm_bytes.len()) };
        for seq in 0..2u32 {
            let p = Process {
                id: CommandId {
                    kind: PROCESS,
                    stream: seq,
                    sequence: 100 + seq,
                    options: SIGNAL | FLUSH,
                    context: u64::from(seq),
                },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 256,
                input_length: (256 * 4) as u32,
                input: mem,
                output_length: (256 * 4) as u32,
                output: unsafe { mem.add(0x1000 + seq as usize * 0x1000) },
            };
            assert_eq!(XApuEnqueueCommand(handle, &p.id, std::ptr::null_mut()), S_OK);
        }
        let r0 = dequeue_wait(handle);
        let r1 = dequeue_wait(handle);
        let s0 = unsafe { std::ptr::addr_of!(r0.id.sequence).read_unaligned() };
        let s1 = unsafe { std::ptr::addr_of!(r1.id.sequence).read_unaligned() };
        let (e0, e1) = (r0.error, r1.error);
        assert_eq!((s0, s1), (100, 101));
        assert_eq!(e0, S_OK);
        assert_eq!(e1, S_OK);
        assert!(apu_async_blocks() >= before + 2);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn apu_mmcss_honors_both_apu_and_audio_aliases() {
        assert!(!parse_apu_mmcss(None, None));
        assert!(!parse_apu_mmcss(Some(""), Some("  ")));
        for on in ["1", "on", "ON", "true", "yes", " 1 "] {
            assert!(parse_apu_mmcss(Some(on), None), "LARP_APU_MMCSS={on:?}");
            assert!(parse_apu_mmcss(None, Some(on)), "LARP_AUDIO_MMCSS={on:?}");
            assert!(parse_apu_mmcss(Some(""), Some(on)), "empty primary + LARP_AUDIO_MMCSS={on:?}");
        }
        for off in ["0", "off", "false", "no", "bogus"] {
            assert!(!parse_apu_mmcss(Some(off), None), "LARP_APU_MMCSS={off:?}");
            assert!(!parse_apu_mmcss(None, Some(off)), "LARP_AUDIO_MMCSS={off:?}");
        }
        // Explicit primary LARP_APU_MMCSS takes precedence over Launcher alias LARP_AUDIO_MMCSS.
        assert!(!parse_apu_mmcss(Some("0"), Some("1")));
        assert!(parse_apu_mmcss(Some("1"), Some("0")));
    }

    #[test]
    fn apu_worker_count_caps_pro_audio_to_one_on_up_to_16t() {
        assert_eq!(apu_worker_count(false, 8), 2);
        assert_eq!(apu_worker_count(false, 16), 2);
        assert_eq!(apu_worker_count(true, 8), 1);
        assert_eq!(apu_worker_count(true, 16), 1);
        assert_eq!(apu_worker_count(true, 20), 2);
        assert_eq!(open_pacer_cap_for_apu(true, 16), 2);
        assert_eq!(open_pacer_cap_for_apu(true, 24), 3);
        assert_eq!(open_pacer_cap_for_apu(false, 8), 3);
    }

    #[test]
    fn wlb14_corrupt_opus_packet_isolates_to_single_voice_and_recovers() {
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let tone: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut good_packet = vec![0u8; 4000];
        let good_len = encoder.encode(&tone, 960, &mut good_packet).unwrap();
        good_packet.truncate(good_len);

        let (handle, base) = connect(DECODE_OPUS, 0, 0);
        for stream in [0u32, 1u32] {
            let act = activate(stream, 1, 1.0);
            let err = run(handle, (&raw const act).cast()).error;
            assert_eq!(err, S_OK);
        }

        // Feed an invalid/corrupt Opus packet to stream 0 (bad TOC / truncated frame).
        let bad_in = base;
        let out0 = unsafe { base.add(4096) };
        let good_in = unsafe { base.add(16384) };
        let out1 = unsafe { base.add(20480) };
        unsafe {
            // 0xFF with length 1 is an invalid multi-frame Opus packet.
            *bad_in = 0xFF;
            std::ptr::write_bytes(out0, 0x55, 960 * 4);
            std::ptr::copy_nonoverlapping(good_packet.as_ptr(), good_in, good_packet.len());
        }
        let bad_cmd = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: 1,
            input: bad_in,
            output_length: (960 * 4) as u32,
            output: out0,
        };
        let r_bad = run(handle, (&raw const bad_cmd).cast());
        let r_bad_err = r_bad.error;
        let r_bad_frames = r_bad.frames;
        assert_eq!(r_bad_err, S_OK, "bad packet must isolate with S_OK silence");
        assert_eq!(r_bad_frames, 960);
        let silent = unsafe { std::slice::from_raw_parts(out0, 960 * 4) };
        assert!(silent.iter().all(|&b| b == 0), "isolated bad packet must output silence");

        // Both stream 0 (post-reset) and sibling stream 1 decode valid packets cleanly.
        for (stream, dst) in [(1u32, out1), (0u32, out0)] {
            let cmd = Process {
                id: id(PROCESS, stream),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: good_packet.len() as u32,
                input: good_in,
                output_length: (960 * 4) as u32,
                output: dst,
            };
            let r = run(handle, (&raw const cmd).cast());
            let r_err = r.error;
            let r_frames = r.frames;
            assert_eq!(r_err, S_OK);
            assert_eq!(r_frames, 960);
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(ConnectInput, 24, {
            process: 0, streams: 4, commands_per_stream: 8, memory: 12, frames_per_output: 16, options: 20,
        });
        assert_layout!(ConnectOutput, 16, { memory: 0, result_event: 8 });
        assert_layout!(CommandId, 24, { kind: 0, stream: 4, sequence: 8, options: 12, context: 16 });
        assert_layout!(Activate, 56, {
            id: 0, channels: 24, init_length: 28, init: 32, start_pitch: 40, processing_length: 44,
            processing: 48,
        });
        assert_layout!(Process, 64, {
            id: 0, pitch_ramp: 24, target_pitch: 28, first_frame: 32, frame_count: 36,
            input_length: 40, input: 44, output_length: 52, output: 56,
        });
        assert_layout!(ApuResult, 80, {
            id: 0, state: 24, state_data: 28, usec: 36, error: 44, frames: 48, output_length: 52,
            output: 56, pitch: 64, input_length: 68, input: 72,
        });
    }
}
