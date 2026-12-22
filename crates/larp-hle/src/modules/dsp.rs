//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution with a 2048-point radix-2 FFT.
//! Unsupported stream kinds, channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// GDKX `XDSP_STREAM_OPTIONS` bits (`xdspaudio.h`):
/// `2` = Deinterleaved, `4` = EnablePolarFormat (disallowed for convolution),
/// `8` = StereoImpulseResponse (dual-mono 2-IR layout).
const DEINTERLEAVED: u32 = 2;
const NOT_FOR_CONVOLUTION: u32 = 4;
const STEREO_IR: u32 = 8;
const STEREO_OPTIONS: u32 = DEINTERLEAVED | STEREO_IR;

const BLOCK_512: usize = 512;
const BLOCK_SIZE: usize = 1024;
#[cfg(test)]
const FFT_SIZE: usize = 2048;
#[cfg(test)]
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
#[cfg(test)]
const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

/// Upper bound on cached IR spectra so synthetic per-call responses cannot grow
/// memory without bound (the title uses ~50 distinct responses in a session).
const IR_CACHE_LIMIT: usize = 256;

type IrCacheKey = (usize, [u8; 32]);

static IR_CACHE: Mutex<Option<HashMap<IrCacheKey, Arc<convolve::IrSpectrum>>>> = Mutex::new(None);

fn parse_cached_ir(raw: &[f32], block: usize) -> Option<Arc<convolve::IrSpectrum>> {
    // SAFETY: `raw` is a valid aligned slice of `f32`s; viewing its bytes is sound for hashing.
    let bytes = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u8>(), std::mem::size_of_val(raw)) };
    let key = (block, *blake3::hash(bytes).as_bytes());
    if let Some(hit) = IR_CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|map| map.get(&key).cloned())
    {
        return Some(hit);
    }
    let parsed = convolve::IrSpectrum::parse(raw, block)?;
    let mut guard = IR_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if let Some(existing) = map.get(&key) {
        return Some(Arc::clone(existing));
    }
    if map.len() < IR_CACHE_LIMIT {
        map.insert(key, Arc::clone(&parsed));
    }
    Some(parsed)
}

struct ConvolutionState {
    block: usize,
    channels: usize,
    deinterleaved: bool,
    left: convolve::Convolver,
    right: Option<convolve::Convolver>,
    /// Zero-alloc per-stream scratch buffers preventing `in_ptr == out_ptr` aliasing UB.
    in_l: Vec<f32>,
    in_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    #[cfg(test)]
    num_partitions: usize,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono or stereo (dual-mono or
    /// shared mono-IR) 512- or 1024-sample AVX2 convolution (`convolve::Convolver`).
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, options, frames, channels, ir_floats, ir) =
            (desc.kind, desc.options, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        let block = frames as usize;
        let channels = channels as usize;
        if kind != CONVOLUTION
            || !matches!(channels, 1 | 2)
            || !matches!(block, BLOCK_512 | BLOCK_SIZE)
            || options & NOT_FOR_CONVOLUTION != 0
            || ir.is_null()
        {
            return None;
        }
        // Bound impulse response length so a corrupt or uninitialized count
        // cannot read gigabytes past `ir` (title's longest is 243,712 floats).
        const MAX_IR_FLOATS: u32 = 0x8_0000;
        if ir_floats > MAX_IR_FLOATS {
            tracing::warn!(
                ir_floats,
                max = MAX_IR_FLOATS,
                "audio DSP: impulse response exceeds bound; stream will output silence"
            );
            return None;
        }
        let fft_size = 2 * block;
        let per_chan_floats = (ir_floats as usize / fft_size) * fft_size;
        if per_chan_floats == 0 {
            return None;
        }
        let stereo_ir = channels == 2 && (options & STEREO_IR != 0);
        // SAFETY: `ir` is non-null; GDKX `StereoImpulseResponse` provides two
        // back-to-back `ir_floats` channels (`raw[0..ir_floats]` = L, `raw[ir_floats..2*ir_floats]` = R).
        let (left_spec, right_spec) = if stereo_ir {
            let stride = ir_floats as usize;
            let raw = unsafe { std::slice::from_raw_parts(ir, stride * 2) };
            let l = parse_cached_ir(&raw[..per_chan_floats], block)?;
            let r = parse_cached_ir(&raw[stride..stride + per_chan_floats], block)?;
            (l, Some(r))
        } else {
            let raw = unsafe { std::slice::from_raw_parts(ir, per_chan_floats) };
            let l = parse_cached_ir(raw, block)?;
            let r = (channels == 2).then(|| Arc::clone(&l));
            (l, r)
        };
        #[cfg(test)]
        let num_partitions = left_spec.valid_blocks;
        let left = convolve::Convolver::from_spectrum(left_spec);
        let right = right_spec.map(convolve::Convolver::from_spectrum);
        Some(Self {
            block,
            channels,
            deinterleaved: channels == 2 && (options & DEINTERLEAVED != 0),
            left,
            right,
            in_l: vec![0.0; block],
            in_r: if channels == 2 { vec![0.0; block] } else { Vec::new() },
            out_l: vec![0.0; block],
            out_r: if channels == 2 { vec![0.0; block] } else { Vec::new() },
            #[cfg(test)]
            num_partitions,
        })
    }

    fn apply_gain_ramp(buf: &mut [f32], gains: [f32; 2], block: usize) {
        if gains != [1.0, 1.0] {
            let gain_start = gains[0];
            let gain_step = (gains[1] - gains[0]) / (block as f32);
            for (i, sample) in buf.iter_mut().enumerate().take(block) {
                *sample *= gain_start + gain_step * (i as f32);
            }
        }
    }

    /// Processes `self.in_l` (and `self.in_r` for stereo) into `self.out_l`/`self.out_r`.
    fn process_buffers(&mut self, gains: [f32; 2]) {
        // Hardware-equivalent gain = 2.0 (matches IFFT_SCALE = 2.0 / FFT_SIZE).
        self.left.process(&self.in_l, &mut self.out_l, 2.0);
        Self::apply_gain_ramp(&mut self.out_l, gains, self.block);
        if let Some(right) = self.right.as_mut() {
            right.process(&self.in_r, &mut self.out_r, 2.0);
            Self::apply_gain_ramp(&mut self.out_r, gains, self.block);
        }
    }

    #[cfg(test)]
    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        self.in_l.copy_from_slice(&input[..self.block]);
        self.process_buffers(gains);
        output[..self.block].copy_from_slice(&self.out_l);
    }

    /// Safe raw-pointer command execution supporting in-place aliasing (`in_ptr == out_ptr`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must each be readable/writable for `block * channels` floats.
    unsafe fn process_raw(&mut self, in_ptr: *const f32, out_ptr: *mut f32, gains: [f32; 2]) {
        let block = self.block;
        // 1. Copy input into our disjoint scratch buffers BEFORE touching `out_ptr`.
        unsafe {
            if self.channels == 1 {
                std::ptr::copy_nonoverlapping(in_ptr, self.in_l.as_mut_ptr(), block);
            } else if self.deinterleaved {
                std::ptr::copy_nonoverlapping(in_ptr, self.in_l.as_mut_ptr(), block);
                std::ptr::copy_nonoverlapping(in_ptr.add(block), self.in_r.as_mut_ptr(), block);
            } else {
                for i in 0..block {
                    self.in_l[i] = in_ptr.add(2 * i).read();
                    self.in_r[i] = in_ptr.add(2 * i + 1).read();
                }
            }
        }
        // 2. Run AVX2 convolution on disjoint scratch slices.
        self.process_buffers(gains);
        // 3. Write output back to `out_ptr`.
        unsafe {
            if self.channels == 1 {
                std::ptr::copy_nonoverlapping(self.out_l.as_ptr(), out_ptr, block);
            } else if self.deinterleaved {
                std::ptr::copy_nonoverlapping(self.out_l.as_ptr(), out_ptr, block);
                std::ptr::copy_nonoverlapping(self.out_r.as_ptr(), out_ptr.add(block), block);
            } else {
                for i in 0..block {
                    out_ptr.add(2 * i).write(self.out_l[i]);
                    out_ptr.add(2 * i + 1).write(self.out_r[i]);
                }
            }
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Arc<AtomicU32>,
    /// Handle shells stay allocated until disconnect so a stale stream pointer
    /// cannot be recycled into a different live stream (`02-larpcity #695`).
    handles: Mutex<Vec<Box<Stream>>>,
}

/// Only live handles are registered. Retired shells stay in their owning Dsp's
/// handle vector, while this table stays bounded by the number of live streams.
#[derive(Default)]
struct Registry {
    active: HashMap<usize, usize>,
}

static LIVE: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

fn register_stream(dsp: &Dsp, raw: *mut Stream) -> bool {
    let address = raw as usize;
    let owner = dsp as *const Dsp as usize;
    let mut registry = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if registry.active.contains_key(&address) {
        return false;
    }
    registry.active.insert(address, owner);
    true
}

/// Removes one live handle before touching its shell. Disconnect removes all
/// of its handles from `LIVE` before freeing any shell, so a stale or unknown
/// pointer is rejected without being dereferenced.
fn retire_stream(raw: *mut Stream) -> Option<Arc<StreamInner>> {
    let mut registry = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    registry.active.remove(&(raw as usize))?;
    // SAFETY: this address was registered by `XDspActivate` and its `Box` stays
    // in the owning `Dsp`'s `handles` vector until `XDspDisconnect`. `LIVE` is
    // held, so disconnect cannot free the shell between lookup and this access.
    let handle = unsafe { &*raw };
    handle.live.store(false, Ordering::Release);
    let inner = handle.inner.lock().unwrap_or_else(|e| e.into_inner()).take();
    if inner.is_some() {
        handle.active.fetch_sub(1, Ordering::AcqRel);
    } else {
        tracing::error!("audio DSP: registered handle had no live stream");
    }
    inner
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: AtomicU32,
    result: AtomicI32,
}

const _: () = assert!(size_of::<Status>() == 16);

struct PendingCmd {
    ticket: u32,
    gains: [f32; 2],
    input: usize,
    output: usize,
}

struct StreamQueue {
    running: bool,
    pending: VecDeque<PendingCmd>,
}

struct StreamInner {
    frames: u32,
    channels: u32,
    has_convolution: bool,
    status: Box<Status>,
    convolution: Mutex<Option<ConvolutionState>>,
    queue: Mutex<StreamQueue>,
    done_cv: Condvar,
}

impl StreamInner {
    fn execute_one(&self, cmd: PendingCmd) {
        let mut convolution = self.convolution.lock().unwrap_or_else(|e| e.into_inner());
        let out_ptr = cmd.output as *mut f32;
        let in_ptr = cmd.input as *const f32;
        if !out_ptr.is_null() {
            if let Some(conv) = convolution.as_mut()
                && !in_ptr.is_null()
            {
                // SAFETY: title provides `block * channels` floats for both input and output;
                // `process_raw` copies into disjoint scratch buffers first so `input == output` is safe.
                unsafe { conv.process_raw(in_ptr, out_ptr, cmd.gains) };
            } else {
                let samples = (self.frames * self.channels) as usize;
                // SAFETY: the title's output buffer holds one block of the stream (`samples` f32s).
                unsafe { std::ptr::write_bytes(out_ptr, 0, samples) };
            }
        }
        self.status.result.store(S_OK, Ordering::Relaxed);
        self.status.completed.store(cmd.ticket, Ordering::Release);
    }

    fn drain_worker(&self) {
        loop {
            let cmd = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                match q.pending.pop_front() {
                    Some(c) => c,
                    None => {
                        q.running = false;
                        self.done_cv.notify_all();
                        return;
                    }
                }
            };
            self.execute_one(cmd);
        }
    }

    fn wait_idle(&self) {
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        while q.running || !q.pending.is_empty() {
            q = self.done_cv.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct DspPool {
    ready: Mutex<VecDeque<Arc<StreamInner>>>,
    wake: Condvar,
}

fn dsp_pool() -> &'static DspPool {
    static POOL: OnceLock<Arc<DspPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = Arc::new(DspPool {
            ready: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        });
        for i in 0..2usize {
            let p = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("larp-dsp-{i}"))
                .spawn(move || {
                    // Enable FTZ+DAZ (0x8040) once at worker spawn (matching `audio.rs` and
                    // `convolve::FtzDazGuard`) so decaying reverb tails skip both cold `ldmxcsr`
                    // writes per block and FFT/IFFT/gain-ramp stages avoid subnormal assists.
                    super::placement::console_float_mode();
                    super::audio::hold_audio_thread_stack("DSP worker");
                    #[cfg(windows)]
                    {
                        use windows_sys::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        };
                        super::placement::bulk_thread("dsp");
                        // SAFETY: calling thread's own pseudo handle (Tier 3 background audio DSP).
                        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                    }
                    loop {
                        let stream = {
                            let mut q = p.ready.lock().unwrap_or_else(|e| e.into_inner());
                            while q.is_empty() {
                                q = p.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                            }
                            q.pop_front().unwrap()
                        };
                        stream.drain_worker();
                    }
                });
        }
        pool
    })
}

fn dsp_async_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_DSP_ASYNC").map_or(true, |v| v.trim() != "0"))
}

/// Opaque title-owned stream handle shell. Its small shell stays allocated
/// until `XDspDisconnect`, while heavy `StreamInner` / convolution state is
/// released on `XDspDeactivate`.
pub struct Stream {
    active: Arc<AtomicU32>,
    live: AtomicBool,
    inner: Mutex<Option<Arc<StreamInner>>>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnect(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    XDspConnectWithMaximumStreamLimit(base, base_length, ir_seconds, 256, 2, out)
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Arc::new(AtomicU32::new(0)),
        handles: Mutex::new(Vec::new()),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    let dsp_key = dsp as usize;
    let mut to_drain = Vec::new();
    {
        // SAFETY: a live connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp_ref = unsafe { &*dsp };
        {
            let mut registry = LIVE.lock().unwrap_or_else(|e| e.into_inner());
            registry.active.retain(|_, owner| *owner != dsp_key);
        }
        let handles = dsp_ref.handles.lock().unwrap_or_else(|e| e.into_inner());
        for handle in handles.iter() {
            handle.live.store(false, Ordering::Release);
            if let Some(inner) = handle.inner.lock().unwrap_or_else(|e| e.into_inner()).take() {
                handle.active.fetch_sub(1, Ordering::AcqRel);
                to_drain.push(inner);
            }
        }
        debug_assert_eq!(dsp_ref.active.load(Ordering::Acquire), 0);
    }
    for inner in to_drain {
        inner.wait_idle();
        drop(inner);
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected once.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

fn convolution_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = ["LARP_DSP_CONVOLUTION", "LARP_AUDIO_REVERB"]
            .into_iter()
            .all(|name| std::env::var(name).map_or(true, |value| value.trim() != "0"));
        if !on {
            tracing::info!("audio DSP: convolution reverb disabled");
        }
        on
    })
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description and connection.
    let (dsp, desc) = unsafe { (&*dsp, &*desc) };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    // Reserve the live slot before allocating the impulse response and FFT state.
    if dsp
        .active
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |active| {
            (active < dsp.max_streams).then_some(active + 1)
        })
        .is_err()
    {
        return E_OUTOFMEMORY;
    }
    let conv = if kind == CONVOLUTION && convolution_enabled() {
        ConvolutionState::from_desc(desc)
    } else {
        None
    };
    let has_convolution = conv.is_some();
    let inner = Arc::new(StreamInner {
        frames: desc.frames,
        channels: desc.channels,
        has_convolution,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
        }),
        convolution: Mutex::new(conv),
        queue: Mutex::new(StreamQueue {
            running: false,
            pending: VecDeque::new(),
        }),
        done_cv: Condvar::new(),
    });
    let status_ptr: *const Status = &*inner.status;
    let new = Box::new(Stream {
        active: Arc::clone(&dsp.active),
        live: AtomicBool::new(true),
        inner: Mutex::new(Some(inner)),
    });
    let raw = (&*new) as *const Stream as *mut Stream;
    if !register_stream(dsp, raw) {
        dsp.active.fetch_sub(1, Ordering::AcqRel);
        return E_OUTOFMEMORY;
    }
    dsp.handles.lock().unwrap_or_else(|e| e.into_inner()).push(new);
    // SAFETY: checked non-null; `status_ptr` points to the heap-boxed `Status` inside `Arc<StreamInner>`
    // which stays pinned and alive until `XDspDeactivate` drains and drops the stream.
    unsafe {
        status.write(status_ptr);
        stream.write(raw);
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    let Some(inner) = retire_stream(stream) else {
        return E_INVALIDARG;
    };
    // Drain any in-flight async DSP jobs and drop convolution state off `LIVE`.
    inner.wait_idle();
    drop(inner);
    S_OK
}

/// Processes one block and publishes completion: active convolution streams run
/// asynchronously on the DSP worker pool (`LARP_DSP_ASYNC`, default ON) with strict
/// per-stream FIFO ordering; unsupported/silent streams complete inline.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes a handle returned by `XDspActivate`. Its small
    // shell stays allocated until `XDspDisconnect`, including after deactivate.
    let handle = unsafe { &*stream };
    if !handle.live.load(Ordering::Acquire) {
        return E_INVALIDARG;
    }
    let inner = {
        let slot = handle.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !handle.live.load(Ordering::Acquire) {
            return E_INVALIDARG;
        }
        let Some(inner) = slot.as_ref().map(Arc::clone) else {
            return E_INVALIDARG;
        };
        inner
    };
    // SAFETY: the title provides one command for this stream.
    let command = unsafe { &*command };
    let inner = &inner;
    let run_async = inner.has_convolution
        && dsp_async_enabled()
        && !command.output.is_null()
        && !command.input.is_null();
    let next = if run_async {
        let mut q = inner.queue.lock().unwrap_or_else(|e| e.into_inner());
        let next = inner.status.submitted.load(Ordering::Relaxed).wrapping_add(1);
        inner.status.submitted.store(next, Ordering::Release);
        q.pending.push_back(PendingCmd {
            ticket: next,
            gains: command.gains,
            input: command.input as usize,
            output: command.output as usize,
        });
        let wake_pool = !q.running;
        if wake_pool {
            q.running = true;
        }
        drop(q);
        if wake_pool {
            let pool = dsp_pool();
            let mut ready = pool.ready.lock().unwrap_or_else(|e| e.into_inner());
            ready.push_back(Arc::clone(inner));
            pool.wake.notify_one();
        }
        next
    } else {
        // Ensure any earlier queued async commands on this stream complete first
        // so ticket ordering stays monotonic even on mixed/null commands.
        inner.wait_idle();
        let mut convolution = inner.convolution.lock().unwrap_or_else(|e| e.into_inner());
        let next = inner.status.submitted.load(Ordering::Relaxed).wrapping_add(1);
        inner.status.submitted.store(next, Ordering::Release);
        if !command.output.is_null() {
            if let Some(conv) = convolution.as_mut()
                && !command.input.is_null()
            {
                // SAFETY: title provides `block * channels` floats for both input and output;
                // `process_raw` copies into disjoint scratch buffers first so `input == output` is safe.
                unsafe { conv.process_raw(command.input, command.output, command.gains) };
            } else {
                let samples = (inner.frames * inner.channels) as usize;
                // SAFETY: the title's output buffer holds one block of the stream (`samples` f32s).
                unsafe { std::ptr::write_bytes(command.output, 0, samples) };
            }
        }
        inner.status.result.store(S_OK, Ordering::Relaxed);
        inner.status.completed.store(next, Ordering::Release);
        next
    };
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnect),
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
        StreamDesc {
            kind,
            options: 0,
            frames,
            channels,
            ir_floats: ir.len() as u32,
            ir: if ir.is_empty() {
                std::ptr::null()
            } else {
                ir.as_ptr()
            },
        }
    }

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos()
                    * IFFT_SCALE
                    * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert!(ConvolutionState::from_desc(&empty_desc).is_none());
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / FFT_SIZE as f32).cos() * IFFT_SCALE;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn unsupported_modes_output_silence_and_publish_completion() {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        for (kind, channels) in [(CONVOLUTION, 2), (2, 1)] {
            let desc = make_desc(kind, BLOCK_SIZE as u32, channels, &[]);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(
                XDspActivate(dsp, &desc, &mut status_ptr, &mut stream),
                S_OK
            );
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = BLOCK_SIZE * channels as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output.iter().all(|&s| s == 0.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted.load(Ordering::Relaxed), 1);
            assert_eq!(status.completed.load(Ordering::Acquire), 1);
            assert_eq!(status.result.load(Ordering::Relaxed), S_OK);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn concurrent_stream_submissions_publish_unique_tickets() {
        let mut base = vec![0u8; 0x10000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), base.len() as u32, 1, 2, 2, &mut dsp),
            S_OK
        );
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &make_desc(CONVOLUTION, 512, 1, &[]), &mut status, &mut stream), S_OK);
        let address = stream as usize;
        let mut tickets = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(move || {
                        let command = Command {
                            gains: [1.0; 2],
                            input: std::ptr::null(),
                            output: std::ptr::null_mut(),
                            reserved: 0,
                        };
                        (0..50)
                            .map(|_| {
                                let mut ticket = 0;
                                assert_eq!(XDspSubmitCommand(address as *mut Stream, &command, &mut ticket), S_OK);
                                ticket
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            workers.into_iter().flat_map(|w| w.join().unwrap()).collect::<Vec<_>>()
        });
        tickets.sort_unstable();
        assert_eq!(tickets, (1..=200).collect::<Vec<_>>());
        // SAFETY: the stream still owns this status and all submissions joined.
        assert_eq!(unsafe { &*status }.completed.load(Ordering::Acquire), 200);
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn stereo_mono_ir_dual_ir_and_in_place_aliasing_work() {
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnect(base.as_mut_ptr().cast(), base.len() as u32, 1, &mut dsp), S_OK);

        // 1. Stereo interleaved with shared mono IR + in-place `in_ptr == out_ptr`!
        let ir_l = convolve::layout_for(&[0.5, 0.25], BLOCK_512);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: BLOCK_512 as u32,
            channels: 2,
            ir_floats: ir_l.len() as u32,
            ir: ir_l.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        let mut buf = vec![0.0f32; BLOCK_512 * 2];
        buf[0] = 1.0; // L impulse
        buf[1] = -2.0; // R impulse
        let cmd = Command {
            gains: [1.0, 1.0],
            input: buf.as_ptr(),
            output: buf.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        while unsafe { &*status }.completed.load(Ordering::Acquire) < ticket {
            std::thread::yield_now();
        }
        // Output is hardware-scaled by 2.0 (matches IFFT_SCALE = 2/N); tolerance accounts
        // for the omitted Nyquist bin in the 512-sample hardware layout (<= 2/(2*512)).
        assert!((buf[0] - 1.0).abs() < 2e-3, "L[0]={}", buf[0]);
        assert!((buf[1] - (-2.0)).abs() < 2e-3, "R[0]={}", buf[1]);
        assert!((buf[2] - 0.5).abs() < 2e-3, "L[1]={}", buf[2]);
        assert!((buf[3] - (-1.0)).abs() < 2e-3, "R[1]={}", buf[3]);
        assert_eq!(XDspDeactivate(stream), S_OK);

        // 2. Stereo deinterleaved with independent dual-mono StereoImpulseResponse (each with 0xFFFFACE1 trailer).
        let ir_r = convolve::layout_for(&[-0.25, 0.5], BLOCK_512);
        assert_eq!(ir_l.len(), ir_r.len());
        let mut dual_ir = Vec::with_capacity(ir_l.len() * 2);
        dual_ir.extend_from_slice(&ir_l);
        dual_ir.extend_from_slice(&ir_r);
        let dual_desc = StreamDesc {
            kind: CONVOLUTION,
            options: DEINTERLEAVED | STEREO_IR,
            frames: BLOCK_512 as u32,
            channels: 2,
            ir_floats: ir_l.len() as u32,
            ir: dual_ir.as_ptr(),
        };
        let (mut status2, mut stream2) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &dual_desc, &mut status2, &mut stream2), S_OK);

        let mut deint = vec![0.0f32; BLOCK_512 * 2];
        deint[0] = 1.0; // L[0]
        deint[BLOCK_512] = 1.0; // R[0]
        let cmd2 = Command {
            gains: [1.0, 1.0],
            input: deint.as_ptr(),
            output: deint.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(stream2, &cmd2, &mut ticket), S_OK);
        while unsafe { &*status2 }.completed.load(Ordering::Acquire) < ticket {
            std::thread::yield_now();
        }
        assert!((deint[0] - 1.0).abs() < 2e-3, "deint L[0]={}", deint[0]);
        assert!((deint[1] - 0.5).abs() < 2e-3, "deint L[1]={}", deint[1]);
        assert!((deint[BLOCK_512] - (-0.5)).abs() < 2e-3, "deint R[0]={}", deint[BLOCK_512]);
        assert!((deint[BLOCK_512 + 1] - 1.0).abs() < 2e-3, "deint R[1]={}", deint[BLOCK_512 + 1]);
        assert_eq!(XDspDeactivate(stream2), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn corrupt_ir_floats_exceeding_bound_outputs_silence_without_oob_read() {
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnect(base.as_mut_ptr().cast(), base.len() as u32, 1, &mut dsp), S_OK);
        let tiny = [0.0f32; 4];
        for (options, channels, ir_floats) in [
            (0u32, 1u32, 0x8_0001u32),
            (0, 1, 0xFFFF_F800),
            (STEREO_IR, 2, 0x8_0001),
            (STEREO_IR, 2, 0xFFFF_F800),
        ] {
            let desc = StreamDesc {
                kind: CONVOLUTION,
                options,
                frames: BLOCK_512 as u32,
                channels,
                ir_floats,
                ir: tiny.as_ptr(),
            };
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            let input = vec![1.0f32; BLOCK_512 * channels as usize];
            let mut output = vec![99.0f32; BLOCK_512 * channels as usize];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            while unsafe { &*status }.completed.load(Ordering::Acquire) < ticket {
                std::thread::yield_now();
            }
            assert!(output.iter().all(|&s| s == 0.0), "expected silence for ir_floats={ir_floats:#x}");
            assert_eq!(XDspDeactivate(stream), S_OK);
        }
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn cached_ir_reuses_spectrum_across_activations() {
        let ir = convolve::layout_for(&[0.5, -0.25, 0.125], BLOCK_512);
        let desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &ir);
        let a = ConvolutionState::from_desc(&desc).expect("first parse");
        let b = ConvolutionState::from_desc(&desc).expect("cached parse");
        assert_eq!(a.left.spectrum_ptr(), b.left.spectrum_ptr());

        let mut modified = ir.clone();
        modified[2] += 0.25;
        let desc_mod = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &modified);
        let c = ConvolutionState::from_desc(&desc_mod).expect("distinct parse");
        assert_ne!(a.left.spectrum_ptr(), c.left.spectrum_ptr());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn worker_spawn_console_float_mode_enables_ftz_daz() {
        if std::env::var("LARP_DENORMALS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("keep")) {
            return;
        }
        const FTZ_DAZ: u32 = 0x8040;
        let csr = std::thread::spawn(|| {
            crate::modules::placement::console_float_mode();
            let mut v = 0u32;
            // SAFETY: reads this thread's own MXCSR register.
            unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags)) };
            v
        })
        .join()
        .expect("dsp ftz/daz probe thread");
        assert_eq!(csr & FTZ_DAZ, FTZ_DAZ, "expected FTZ+DAZ (0x8040), got {csr:#x}");
    }

    #[test]
    fn duplicate_and_stale_deactivate_cannot_free_other_or_replacement_stream() {
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), base.len() as u32, 1, 2, 2, &mut dsp),
            S_OK
        );
        let desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &[]);
        let activate = || {
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            (stream, status)
        };
        let (a, _sa) = activate();
        let (b, sb) = activate();
        assert_eq!(XDspDeactivate(a), S_OK);
        assert_eq!(XDspDeactivate(a), E_INVALIDARG);
        let cmd = Command { gains: [1.0; 2], input: std::ptr::null(), output: std::ptr::null_mut(), reserved: 0 };
        assert_eq!(XDspSubmitCommand(a, &cmd, std::ptr::null_mut()), E_INVALIDARG);
        let (c, _sc) = activate();
        assert_ne!(c as usize, a as usize, "retired shell address must not be reused");
        let (mut extra_s, mut extra_h) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut extra_s, &mut extra_h), E_OUTOFMEMORY);
        assert_eq!(XDspDeactivate(a), E_INVALIDARG);
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(b, &cmd, &mut ticket), S_OK);
        // SAFETY: `b` is still live.
        assert_eq!(unsafe { &*sb }.completed.load(Ordering::Acquire), 1);
        assert_eq!(XDspDeactivate(c), S_OK);
        assert_eq!(XDspDeactivate(b), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
        let remaining = LIVE.lock().unwrap_or_else(|e| e.into_inner()).active.values().filter(|&&o| o == dsp as usize).count();
        assert_eq!(remaining, 0);
    }

    #[test]
    fn concurrent_deactivate_retires_stream_once_and_shell_stays_small() {
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), base.len() as u32, 1, 1, 2, &mut dsp),
            S_OK
        );
        let desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &[]);
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let addr = stream as usize;
        let results: Vec<HRESULT> = (0..2)
            .map(|_| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    XDspDeactivate(addr as *mut Stream)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        assert_eq!(results.iter().filter(|&&hr| hr == S_OK).count(), 1);
        assert_eq!(results.iter().filter(|&&hr| hr == E_INVALIDARG).count(), 1);
        assert!(size_of::<Stream>() <= 48, "shell grew: {}", size_of::<Stream>());
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
