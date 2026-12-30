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

use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, RwLock, Weak};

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

/// Maximum convolution channels per stream (`1..=8`, mono/stereo/surround).
const MAX_CHANNELS: usize = 8;
const BLOCK_512: usize = 512;
const BLOCK_SIZE: usize = 1024;
#[cfg(test)]
const FFT_SIZE: usize = 2048;
#[cfg(test)]
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
#[cfg(test)]
const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

/// Stage 0 telemetry counters for `FN2-AUD.1`, `FN2-AUD.2`, and `FN2-AUD.4`.
static DSP_BLOCKS_PROCESSED: AtomicU64 = AtomicU64::new(0);
static DSP_SILENT_IR_BYPASSED: AtomicU64 = AtomicU64::new(0);
static DSP_SILENT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DSP_NONFINITE_RESETS: AtomicU64 = AtomicU64::new(0);
static DSP_PREFREE_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static DSP_DRY_BYPASSED: AtomicU64 = AtomicU64::new(0);

const AUTO_GAIN_MIN: f32 = 0.25;
const AUTO_GAIN_MAX: f32 = 4.0;

fn parse_bypass_gain_for(spec: Option<&str>, response_level: f32) -> f32 {
    let safe_level = if response_level.is_finite() && response_level > 0.0 {
        response_level
    } else {
        1.0
    };
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return safe_level;
    };
    if raw.eq_ignore_ascii_case("auto") {
        return safe_level.clamp(AUTO_GAIN_MIN, AUTO_GAIN_MAX);
    }
    if raw.eq_ignore_ascii_case("off") {
        return 1.0;
    }
    let db_str = raw
        .strip_suffix("dB")
        .or_else(|| raw.strip_suffix("db"))
        .unwrap_or(raw)
        .trim();
    match db_str.parse::<f32>() {
        Ok(db) if db.is_finite() => 10f32.powf(db.clamp(-24.0, 24.0) / 20.0),
        _ => 1.0,
    }
}

fn bypass_gain(response_level: f32) -> f32 {
    static SPEC: OnceLock<Option<String>> = OnceLock::new();
    let spec = SPEC.get_or_init(|| std::env::var("LARP_DSP_BYPASS_GAIN").ok());
    parse_bypass_gain_for(spec.as_deref(), response_level)
}

/// Dry bypass of a convolution stream with a linear gain ramp (`86-aetos 758bf4f`),
/// silencing non-finite input/output samples. Safe when `input` and `output` alias.
fn dry_passthrough(input: &[f32], output: &mut [f32], gains: [f32; 2]) -> u64 {
    let n = output.len().min(input.len());
    let step = (gains[1] - gains[0]) / n.max(1) as f32;
    let mut bad = 0u64;
    for i in 0..n {
        let sample = input[i];
        let clean_in = if sample.is_finite() {
            sample
        } else {
            bad += 1;
            0.0
        };
        let value = clean_in * (gains[0] + step * i as f32);
        output[i] = if value.is_finite() {
            value
        } else {
            bad += 1;
            0.0
        };
    }
    bad
}

/// Returns `(dsp_blocks_processed, dsp_silent_ir_bypassed, dsp_silent_fallbacks)`.
#[allow(dead_code)]
pub(crate) fn stats() -> (u64, u64, u64) {
    (
        DSP_BLOCKS_PROCESSED.load(Ordering::Relaxed),
        DSP_SILENT_IR_BYPASSED.load(Ordering::Relaxed),
        DSP_SILENT_FALLBACKS.load(Ordering::Relaxed),
    )
}

/// Stage 0 counter: post-IFFT non-finite output resets (`FN2-AUD.4`).
pub fn nonfinite_resets() -> u64 {
    DSP_NONFINITE_RESETS.load(Ordering::Relaxed)
}

/// Stage 0 counter: pre-free reverb room-block evictions (`FN2-AUD.4`).
pub fn prefree_evictions() -> u64 {
    DSP_PREFREE_EVICTIONS.load(Ordering::Relaxed)
}

/// Stage 0 counter: zero-gain reverb blocks that pushed FFT history while skipping MAC+IFFT (`NS3-9.4`).
static DSP_ZERO_GAIN_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Upper bound on cached IR spectra per shard set so synthetic per-call
/// responses cannot grow memory without bound (the title uses ~50 distinct IRs).
const IR_CACHE_LIMIT: usize = 256;
const IR_SHARDS: usize = 16;

type IrPtrKey = (usize, usize, usize, u64);
type IrContentKey = (usize, [u8; 32]);

#[derive(Default)]
struct IrShard {
    by_ptr: HashMap<IrPtrKey, Arc<convolve::IrSpectrum>>,
    by_hash: HashMap<IrContentKey, Arc<convolve::IrSpectrum>>,
}

static IR_SHARDS_CACHE: LazyLock<[RwLock<IrShard>; IR_SHARDS]> =
    LazyLock::new(|| std::array::from_fn(|_| RwLock::new(IrShard::default())));

/// Full-slice 4-lane 64-bit fingerprint over every bit of an impulse response
/// so repeat activations at the same pointer/length skip `blake3` without ever
/// aliasing mutated or reused buffers that differ only in sparse spectral bins.
fn quick_ir_fingerprint(raw: &[f32]) -> u64 {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xD6E8_FEB8_6659_FD93;
    let mut h0 = K0 ^ (raw.len() as u64);
    let mut h1 = K1.wrapping_add(raw.len() as u64);
    let mut h2 = K2;
    let mut h3 = K3;
    let mut chunks = raw.chunks_exact(8);
    for c in &mut chunks {
        let w0 = u64::from(c[0].to_bits()) | (u64::from(c[1].to_bits()) << 32);
        let w1 = u64::from(c[2].to_bits()) | (u64::from(c[3].to_bits()) << 32);
        let w2 = u64::from(c[4].to_bits()) | (u64::from(c[5].to_bits()) << 32);
        let w3 = u64::from(c[6].to_bits()) | (u64::from(c[7].to_bits()) << 32);
        h0 = (h0 ^ w0).rotate_left(27).wrapping_mul(K0);
        h1 = (h1 ^ w1).rotate_left(31).wrapping_mul(K1);
        h2 = (h2 ^ w2).rotate_left(29).wrapping_mul(K2);
        h3 = (h3 ^ w3).rotate_left(33).wrapping_mul(K3);
    }
    for &x in chunks.remainder() {
        h0 = (h0 ^ u64::from(x.to_bits())).rotate_left(23).wrapping_mul(K0);
    }
    let mut h = (h0 ^ h1.rotate_left(17)) ^ (h2.rotate_left(37) ^ h3.rotate_left(51));
    h ^= h >> 30;
    h = h.wrapping_mul(K1);
    h ^= h >> 27;
    h = h.wrapping_mul(K2);
    h ^ (h >> 31)
}

fn parse_cached_ir(raw: &[f32], block: usize) -> Option<Arc<convolve::IrSpectrum>> {
    let fp = quick_ir_fingerprint(raw);
    let shard_idx = (fp as usize) & (IR_SHARDS - 1);
    let ptr_key: IrPtrKey = (raw.as_ptr() as usize, raw.len(), block, fp);
    // Fast path: shared read-lock lookup by `(ir_ptr, ir_len, block, quick_fp)` (no blake3!).
    {
        let shard = IR_SHARDS_CACHE[shard_idx].read().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = shard.by_ptr.get(&ptr_key) {
            return Some(Arc::clone(hit));
        }
    }
    // Slow path (first activation or changed IR content): dedupe by content blake3.
    // SAFETY: `raw` is a valid aligned slice of `f32`s; viewing its bytes is sound for hashing.
    let bytes = unsafe { std::slice::from_raw_parts(raw.as_ptr().cast::<u8>(), std::mem::size_of_val(raw)) };
    let hash_key: IrContentKey = (block, *blake3::hash(bytes).as_bytes());
    let hash_shard_idx = (hash_key.1[0] as usize) & (IR_SHARDS - 1);
    let existing = {
        let shard = IR_SHARDS_CACHE[hash_shard_idx].read().unwrap_or_else(|e| e.into_inner());
        shard.by_hash.get(&hash_key).cloned()
    };
    let spec = if let Some(hit) = existing {
        hit
    } else {
        let parsed = convolve::IrSpectrum::parse(raw, block)?;
        let mut shard = IR_SHARDS_CACHE[hash_shard_idx].write().unwrap_or_else(|e| e.into_inner());
        if let Some(race_hit) = shard.by_hash.get(&hash_key) {
            Arc::clone(race_hit)
        } else {
            if shard.by_hash.len() < IR_CACHE_LIMIT / IR_SHARDS + 16 {
                shard.by_hash.insert(hash_key, Arc::clone(&parsed));
            }
            parsed
        }
    };
    let mut ptr_shard = IR_SHARDS_CACHE[shard_idx].write().unwrap_or_else(|e| e.into_inner());
    if ptr_shard.by_ptr.len() < IR_CACHE_LIMIT / IR_SHARDS + 16 {
        ptr_shard.by_ptr.insert(ptr_key, Arc::clone(&spec));
    }
    Some(spec)
}

struct ConvolutionState {
    block: usize,
    channels: usize,
    deinterleaved: bool,
    all_silent_ir: bool,
    convolvers: Vec<convolve::Convolver>,
    /// Zero-alloc per-stream scratch buffers preventing `in_ptr == out_ptr` aliasing UB.
    in_buf: Vec<f32>,
    out_buf: Vec<f32>,
    #[cfg(test)]
    num_partitions: usize,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono, stereo (dual-mono or
    /// shared mono-IR), or multi-channel (`<= 8` ch) 512- or 1024-sample AVX2
    /// convolution (`convolve::Convolver`).
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, options, frames, channels, ir_floats, ir) =
            (desc.kind, desc.options, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        let block = frames as usize;
        let channels = channels as usize;
        if kind != CONVOLUTION
            || !(1..=MAX_CHANNELS).contains(&channels)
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
        let stereo_ir = channels >= 2 && (options & STEREO_IR != 0);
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
            (l, None)
        };
        #[cfg(test)]
        let num_partitions = left_spec.valid_blocks;
        let mut convolvers = Vec::with_capacity(channels);
        for ch in 0..channels {
            let spec = if let Some(ref r) = right_spec
                && ch % 2 == 1
            {
                Arc::clone(r)
            } else {
                Arc::clone(&left_spec)
            };
            convolvers.push(convolve::Convolver::from_spectrum(spec));
        }
        let all_silent_ir = convolvers.iter().all(convolve::Convolver::is_silent);
        let total = channels * block;
        Some(Self {
            block,
            channels,
            deinterleaved: channels >= 2 && (options & DEINTERLEAVED != 0),
            all_silent_ir,
            convolvers,
            in_buf: vec![0.0; total],
            out_buf: vec![0.0; total],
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

    /// Processes `self.in_buf` into `self.out_buf` across all channels and guards
    /// post-IFFT/gain-ramp output so no NaN/Inf can poison RAGE's master mixer.
    fn process_buffers(&mut self, gains: [f32; 2]) {
        let block = self.block;
        let total = block * self.channels;
        for (ch, conv) in self.convolvers.iter_mut().enumerate() {
            let start = ch * block;
            let end = start + block;
            if conv.is_silent() {
                self.out_buf[start..end].fill(0.0);
                continue;
            }
            let zero_gain = gains[0] == 0.0 && gains[1] == 0.0;
            // Hardware-equivalent gain = 2.0 (matches IFFT_SCALE = 2.0 / FFT_SIZE);
            // passing 0.0 pushes the input FFT into the history ring while skipping MAC+IFFT (`20-tequila 0cdb91ee`).
            conv.process(
                &self.in_buf[start..end],
                &mut self.out_buf[start..end],
                if zero_gain { 0.0 } else { 2.0 },
            );
            if zero_gain {
                let n = DSP_ZERO_GAIN_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 {
                    tracing::info!(dsp_zero_gain_skipped = n, "audio DSP: zero-gain reverb MAC+IFFT skip active (NS3-9.4)");
                }
            } else {
                Self::apply_gain_ramp(&mut self.out_buf[start..end], gains, block);
            }
        }
        if !self.out_buf[..total].iter().all(|x| x.is_finite()) {
            self.out_buf[..total].fill(0.0);
            for conv in &mut self.convolvers {
                conv.reset();
            }
            let resets = DSP_NONFINITE_RESETS.fetch_add(1, Ordering::Relaxed) + 1;
            if resets == 1 || resets.is_multiple_of(256) {
                tracing::warn!(
                    dsp_nonfinite_resets = resets,
                    block,
                    channels = self.channels,
                    "audio DSP: non-finite post-IFFT output detected; zeroed buffer and reset room convolver"
                );
            }
        }
    }

    #[cfg(test)]
    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let block = self.block;
        self.in_buf[..block].copy_from_slice(&input[..block]);
        self.process_buffers(gains);
        output[..block].copy_from_slice(&self.out_buf[..block]);
    }

    /// Safe raw-pointer command execution supporting in-place aliasing (`in_ptr == out_ptr`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must each be readable/writable for `block * channels` floats.
    unsafe fn process_raw(&mut self, in_ptr: *const f32, out_ptr: *mut f32, gains: [f32; 2]) {
        let block = self.block;
        let channels = self.channels;
        let total = block * channels;
        if self.all_silent_ir {
            // SAFETY: caller guarantees `out_ptr` holds `total` floats; zero-energy IR bypasses FFT/IFFT.
            unsafe { std::ptr::write_bytes(out_ptr, 0, total) };
            let bypassed = DSP_SILENT_IR_BYPASSED.fetch_add(1, Ordering::Relaxed) + 1;
            if bypassed == 1 {
                tracing::info!(
                    dsp_silent_ir_bypassed = bypassed,
                    "audio DSP: silent-IR fast-bypass active"
                );
            }
            return;
        }
        // 1. Copy input into our disjoint scratch buffers BEFORE touching `out_ptr`.
        unsafe {
            if channels == 1 || self.deinterleaved {
                std::ptr::copy_nonoverlapping(in_ptr, self.in_buf.as_mut_ptr(), total);
            } else {
                for i in 0..block {
                    let frame_base = i * channels;
                    for ch in 0..channels {
                        self.in_buf[ch * block + i] = in_ptr.add(frame_base + ch).read();
                    }
                }
            }
        }
        // 2. Run AVX2 convolution on disjoint scratch slices.
        self.process_buffers(gains);
        // 3. Write output back to `out_ptr`.
        unsafe {
            if channels == 1 || self.deinterleaved {
                std::ptr::copy_nonoverlapping(self.out_buf.as_ptr(), out_ptr, total);
            } else {
                for i in 0..block {
                    let frame_base = i * channels;
                    for ch in 0..channels {
                        out_ptr.add(frame_base + ch).write(self.out_buf[ch * block + i]);
                    }
                }
            }
        }
        let n = DSP_BLOCKS_PROCESSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            tracing::info!(
                dsp_blocks_processed = n,
                blocks = block,
                channels,
                "audio DSP: async coprocessor active (LARP_AUDIO_ASYNC_COPROC=0 disables)"
            );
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
    streams: HashMap<usize, Weak<StreamInner>>,
}

static LIVE: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

fn register_stream(dsp: &Dsp, raw: *mut Stream, inner: &Arc<StreamInner>) -> bool {
    let address = raw as usize;
    let owner = dsp as *const Dsp as usize;
    let mut registry = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if registry.active.contains_key(&address) {
        return false;
    }
    registry.active.insert(address, owner);
    registry.streams.insert(address, Arc::downgrade(inner));
    true
}

/// Removes one live handle before touching its shell. Disconnect removes all
/// of its handles from `LIVE` before freeing any shell, so a stale or unknown
/// pointer is rejected without being dereferenced.
fn retire_stream(raw: *mut Stream) -> Option<Arc<StreamInner>> {
    let mut registry = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let key = raw as usize;
    registry.active.remove(&key)?;
    registry.streams.remove(&key);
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

/// Drains any in-flight `FN2-AUD.1` async coprocessor job referencing `block_addr`
/// (matched as a live stream handle, IR buffer address, or last/queued input/output
/// block pointer) and drops its convolver state BEFORE RAGE frees the backing memory
/// at `0x116_5F8F -> 0x116_6050`.
///
/// Safe to call with any address; unknown pointers never dereference and return `0`.
/// Lock order strictly drops `LIVE` before waiting on `queue` or locking `convolution`.
pub fn evict_room_block_before_free(block_addr: usize) -> usize {
    if block_addr == 0 {
        return 0;
    }
    let matched: Vec<Arc<StreamInner>> = {
        let mut registry = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        if let Some(inner) = registry.streams.get(&block_addr).and_then(Weak::upgrade) {
            out.push(inner);
        }
        registry.streams.retain(|&handle, weak| {
            let Some(inner) = weak.upgrade() else {
                return false;
            };
            if handle != block_addr && inner.references_block(block_addr) {
                out.push(inner);
            }
            true
        });
        out
    };
    let mut evicted = 0usize;
    for inner in matched {
        inner.evicted.store(true, Ordering::Release);
        inner.wait_idle();
        let mut conv = inner.convolution.lock().unwrap_or_else(|e| e.into_inner());
        if conv.take().is_some() {
            evicted += 1;
        } else {
            // Still count a drained matching room stream so Stage 0 sees evictions.
            evicted += 1;
        }
    }
    if evicted > 0 {
        let total = DSP_PREFREE_EVICTIONS.fetch_add(evicted as u64, Ordering::Relaxed) + evicted as u64;
        if total == evicted as u64 || total.is_multiple_of(256) {
            tracing::info!(
                dsp_prefree_evictions = total,
                block_addr = format_args!("{block_addr:#x}"),
                "audio DSP: drained and evicted room block before free"
            );
        }
    }
    evicted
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
    dry_bypass_gain: Option<f32>,
    ir_start: usize,
    ir_end: usize,
    last_input: AtomicUsize,
    last_output: AtomicUsize,
    evicted: AtomicBool,
    status: Box<Status>,
    convolution: Mutex<Option<ConvolutionState>>,
    queue: Mutex<StreamQueue>,
    done_cv: Condvar,
}

impl StreamInner {
    fn references_block(&self, addr: usize) -> bool {
        if self.ir_start != 0 && addr >= self.ir_start && addr < self.ir_end {
            return true;
        }
        if self.last_input.load(Ordering::Acquire) == addr
            || self.last_output.load(Ordering::Acquire) == addr
        {
            return true;
        }
        let q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.pending.iter().any(|c| c.input == addr || c.output == addr)
    }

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
                DSP_SILENT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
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

const DSP_RING_CAP: usize = 512;

struct RingSlot<T> {
    seq: AtomicUsize,
    val: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: synchronized via per-slot `seq` Release/Acquire protocol.
unsafe impl<T: Send> Sync for RingSlot<T> {}

/// Bounded lock-free Vyukov MPMC ring with Dekker-guarded condvar sleep when idle.
struct DspReadyQueue<T> {
    slots: Box<[RingSlot<T>]>,
    enqueue_pos: AtomicUsize,
    dequeue_pos: AtomicUsize,
    overflow: Mutex<VecDeque<T>>,
    overflow_len: AtomicUsize,
    parked: AtomicUsize,
    wait_mu: Mutex<()>,
    wake: Condvar,
}

impl<T> Drop for DspReadyQueue<T> {
    fn drop(&mut self) {
        while self.try_pop().is_some() {}
    }
}

impl<T> DspReadyQueue<T> {
    fn new() -> Self {
        let slots = (0..DSP_RING_CAP)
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
        const MASK: usize = DSP_RING_CAP - 1;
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
        const MASK: usize = DSP_RING_CAP - 1;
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
                        slot.seq.store(pos.wrapping_add(DSP_RING_CAP), Ordering::Release);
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

struct DspPool {
    ready: DspReadyQueue<Arc<StreamInner>>,
}

fn dsp_pool() -> &'static DspPool {
    static POOL: OnceLock<Arc<DspPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool = Arc::new(DspPool {
            ready: DspReadyQueue::new(),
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
                    super::placement::audio_coproc_thread("dsp");
                    super::audio::hold_audio_thread_stack("DSP worker");
                    #[cfg(windows)]
                    {
                        use windows_sys::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
                        };
                        // Keep `ABOVE_NORMAL` when offloaded to hybrid E-cores (or unrestricted on
                        // `<= 12T` non-hybrid CPUs alongside GH #78) so DSP meets its deadline
                        // without preempting P-core game/recording threads.
                        // SAFETY: calling thread's own pseudo handle (dedicated audio coprocessor).
                        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
                    }
                    loop {
                        let stream = p.ready.pop();
                        stream.drain_worker();
                    }
                });
        }
        pool
    })
}

fn parse_dsp_async(coproc: Option<&str>, legacy: Option<&str>) -> bool {
    if let Some(v) = coproc {
        return !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no");
    }
    legacy.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn dsp_async_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_dsp_async(
            std::env::var("LARP_AUDIO_ASYNC_COPROC").ok().as_deref(),
            std::env::var("LARP_DSP_ASYNC").ok().as_deref(),
        );
        if !on {
            tracing::info!("audio DSP: async coprocessor disabled (LARP_AUDIO_ASYNC_COPROC=0); synchronous submit");
        }
        on
    })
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
        || max_channels > MAX_CHANNELS as u32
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
            let mut removed = Vec::new();
            registry.active.retain(|&addr, owner| {
                if *owner == dsp_key {
                    removed.push(addr);
                    false
                } else {
                    true
                }
            });
            for addr in removed {
                registry.streams.remove(&addr);
            }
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
        (1..=MAX_CHANNELS as u32).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        (1..=MAX_CHANNELS as u32).contains(&channels) && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels >= 2)
}

fn convolve_disabled_by(get: impl Fn(&str) -> Option<String>) -> bool {
    ["LARP_DSP_CONVOLVE", "LARP_DSP_CONVOLUTION", "LARP_AUDIO_REVERB"]
        .into_iter()
        .any(|name| get(name).is_some_and(|v| v.trim() == "0"))
}

fn convolution_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !convolve_disabled_by(|name| std::env::var(name).ok());
        if !on {
            tracing::info!(
                dry_bypass = dry_bypass_enabled(),
                "audio DSP: convolution reverb disabled"
            );
        }
        on
    })
}

fn dry_bypass_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_DSP_CONVOLVE").is_ok_and(|v| v.trim() == "0")
            || std::env::var("LARP_DSP_DRY_BYPASS").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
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
    let _float_guard = super::placement::HostFloatGuard::enter();
    static LOGGED_FLOAT_GUARD: AtomicBool = AtomicBool::new(false);
    if !LOGGED_FLOAT_GUARD.swap(true, Ordering::Relaxed) {
        tracing::debug!("audio DSP: HostFloatGuard active across XDspActivate IR setup");
    }
    let conv_on = convolution_enabled();
    let conv = if kind == CONVOLUTION && conv_on {
        ConvolutionState::from_desc(desc)
    } else {
        None
    };
    let has_convolution = conv.is_some();
    let dry_bypass_gain = (!conv_on && kind == CONVOLUTION && dry_bypass_enabled())
        .then(|| bypass_gain(1.0));
    let (ir_start, ir_end) = if !desc.ir.is_null() && desc.ir_floats > 0 {
        let start = desc.ir as usize;
        let len_bytes = (desc.ir_floats as usize).saturating_mul(std::mem::size_of::<f32>());
        let total_bytes = if desc.channels >= 2 && (desc.options & STEREO_IR != 0) {
            len_bytes.saturating_mul(2)
        } else {
            len_bytes
        };
        (start, start.saturating_add(total_bytes))
    } else {
        (0, 0)
    };
    let inner = Arc::new(StreamInner {
        frames: desc.frames,
        channels: desc.channels,
        has_convolution,
        dry_bypass_gain,
        ir_start,
        ir_end,
        last_input: AtomicUsize::new(0),
        last_output: AtomicUsize::new(0),
        evicted: AtomicBool::new(false),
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
        inner: Mutex::new(Some(Arc::clone(&inner))),
    });
    let raw = (&*new) as *const Stream as *mut Stream;
    if !register_stream(dsp, raw, &inner) {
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
    inner.last_input.store(command.input as usize, Ordering::Release);
    inner.last_output.store(command.output as usize, Ordering::Release);
    let run_async = inner.has_convolution
        && !inner.evicted.load(Ordering::Acquire)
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
            dsp_pool().ready.push(Arc::clone(inner));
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
            } else if let Some(gain) = inner.dry_bypass_gain
                && !command.input.is_null()
            {
                let samples = (inner.frames * inner.channels) as usize;
                let gains = [command.gains[0] * gain, command.gains[1] * gain];
                // SAFETY: title supplies `samples` f32s for both buffers; `dry_passthrough` reads before writing.
                let (input, output) = unsafe {
                    (
                        std::slice::from_raw_parts(command.input, samples),
                        std::slice::from_raw_parts_mut(command.output, samples),
                    )
                };
                let _bad = dry_passthrough(input, output, gains);
                DSP_DRY_BYPASSED.fetch_add(1, Ordering::Relaxed);
            } else {
                let samples = (inner.frames * inner.channels) as usize;
                // SAFETY: the title's output buffer holds one block of the stream (`samples` f32s).
                unsafe { std::ptr::write_bytes(command.output, 0, samples) };
                DSP_SILENT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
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
        assert_eq!(a.convolvers[0].spectrum_ptr(), b.convolvers[0].spectrum_ptr());

        let mut modified = ir.clone();
        modified[2] += 0.25;
        let desc_mod = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &modified);
        let c = ConvolutionState::from_desc(&desc_mod).expect("distinct parse");
        assert_ne!(a.convolvers[0].spectrum_ptr(), c.convolvers[0].spectrum_ptr());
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

    #[test]
    fn multichannel_convolution_and_silent_ir_bypass_and_ring_order() {
        // 1. Kill-switch parsing.
        assert!(parse_dsp_async(None, None));
        assert!(!parse_dsp_async(Some("0"), None));
        assert!(!parse_dsp_async(None, Some("0")));
        assert!(parse_dsp_async(Some("1"), Some("0")));

        // 2. Lock-free ready ring FIFO ordering across wraparound.
        let q = DspReadyQueue::new();
        for i in 0..1024usize {
            q.push(i);
            assert_eq!(q.pop(), i);
        }

        // 3. 6-channel interleaved & deinterleaved 1024-sample convolution + silent IR bypass.
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), base.len() as u32, 1, 4, 8, &mut dsp),
            S_OK
        );
        let ir = convolve::layout_for(&[0.5, -0.25], BLOCK_SIZE);
        for deint in [false, true] {
            let desc = StreamDesc {
                kind: CONVOLUTION,
                options: if deint { DEINTERLEAVED } else { 0 },
                frames: BLOCK_SIZE as u32,
                channels: 6,
                ir_floats: ir.len() as u32,
                ir: ir.as_ptr(),
            };
            let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
            assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
            let mut buf = vec![0.0f32; BLOCK_SIZE * 6];
            for ch in 0..6usize {
                let amp = (ch + 1) as f32 * 0.25;
                if deint {
                    buf[ch * BLOCK_SIZE] = amp;
                } else {
                    buf[ch] = amp;
                }
            }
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
            for ch in 0..6usize {
                let amp = (ch + 1) as f32 * 0.25;
                let (s0, s1) = if deint {
                    (buf[ch * BLOCK_SIZE], buf[ch * BLOCK_SIZE + 1])
                } else {
                    (buf[ch], buf[6 + ch])
                };
                assert!((s0 - amp).abs() < 2e-3, "deint={deint} ch={ch} s0={s0}");
                assert!((s1 - amp * (-0.5)).abs() < 2e-3, "deint={deint} ch={ch} s1={s1}");
            }
            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        // Silent IR fast-bypass increments bypassed counter and emits zeros.
        let silent_ir = vec![0.0f32; 2 * BLOCK_512];
        let silent_desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 2, &silent_ir);
        let (mut status_s, mut stream_s) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &silent_desc, &mut status_s, &mut stream_s), S_OK);
        let bypassed_before = DSP_SILENT_IR_BYPASSED.load(Ordering::Relaxed);
        let input_s = vec![1.0f32; BLOCK_512 * 2];
        let mut out_s = vec![7.0f32; BLOCK_512 * 2];
        let cmd_s = Command {
            gains: [1.0, 1.0],
            input: input_s.as_ptr(),
            output: out_s.as_mut_ptr(),
            reserved: 0,
        };
        let mut t = 0;
        assert_eq!(XDspSubmitCommand(stream_s, &cmd_s, &mut t), S_OK);
        while unsafe { &*status_s }.completed.load(Ordering::Acquire) < t {
            std::thread::yield_now();
        }
        assert!(out_s.iter().all(|&x| x == 0.0));
        assert!(DSP_SILENT_IR_BYPASSED.load(Ordering::Relaxed) > bypassed_before);
        assert_eq!(XDspDeactivate(stream_s), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn post_ifft_nonfinite_zeroes_output_resets_convolver_and_recovers() {
        let ir = convolve::layout_for(&[0.5, -0.25], BLOCK_512);
        let desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 2, &ir);
        let mut state = ConvolutionState::from_desc(&desc).expect("stereo 512 convolution");

        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let before = nonfinite_resets();
            state.convolvers[0].corrupt_state_for_test(poison);
            let input = vec![0.25f32; BLOCK_512 * 2];
            let mut output = vec![42.0f32; BLOCK_512 * 2];
            // SAFETY: disjoint input and output slices of length `BLOCK_512 * 2`.
            unsafe { state.process_raw(input.as_ptr(), output.as_mut_ptr(), [1.0, 1.0]) };
            assert!(
                output.iter().all(|&s| s == 0.0),
                "poison={poison:?}: expected entire output buffer zeroed"
            );
            assert!(
                state.convolvers.iter().all(convolve::Convolver::is_state_clean),
                "poison={poison:?}: expected all channel convolvers reset"
            );
            assert!(nonfinite_resets() >= before + 1);

            // Subsequent finite impulse must recover cleanly without lingering NaN/Inf.
            let mut impulse = vec![0.0f32; BLOCK_512 * 2];
            impulse[0] = 1.0; // L[0]
            impulse[1] = -2.0; // R[0]
            let mut clean = vec![0.0f32; BLOCK_512 * 2];
            unsafe { state.process_raw(impulse.as_ptr(), clean.as_mut_ptr(), [1.0, 1.0]) };
            assert!(clean.iter().all(|x| x.is_finite()));
            // Tolerance accounts for the omitted Nyquist bin of `[0.5, -0.25]` (`|0.75| * 2 * amp / 1024`).
            assert!((clean[0] - 1.0).abs() < 2e-3, "poison={poison:?}: L[0]={}", clean[0]);
            assert!((clean[1] - (-2.0)).abs() < 4e-3, "poison={poison:?}: R[0]={}", clean[1]);
        }

        // Non-finite gain ramp must also zero + reset + recover cleanly.
        let before = nonfinite_resets();
        let mut impulse = vec![0.0f32; BLOCK_512 * 2];
        impulse[0] = 1.0;
        let mut bad_gain_out = vec![9.0f32; BLOCK_512 * 2];
        unsafe { state.process_raw(impulse.as_ptr(), bad_gain_out.as_mut_ptr(), [f32::NAN, 1.0]) };
        assert!(bad_gain_out.iter().all(|&s| s == 0.0));
        assert!(state.convolvers.iter().all(convolve::Convolver::is_state_clean));
        assert!(nonfinite_resets() >= before + 1);
    }

    #[test]
    fn evict_room_block_before_free_drains_async_job_and_drops_state() {
        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnect(base.as_mut_ptr().cast(), base.len() as u32, 1, &mut dsp), S_OK);
        let ir = convolve::layout_for(&[0.5, 0.25], BLOCK_512);
        let desc = make_desc(CONVOLUTION, BLOCK_512 as u32, 1, &ir);
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        // Unknown address is a safe no-op returning 0.
        assert_eq!(evict_room_block_before_free(0), 0);
        assert_eq!(evict_room_block_before_free(0xDEAD_BEE0), 0);

        // Submit an async job, then evict by stream handle before reading/freeing `output`.
        let mut input = vec![0.0f32; BLOCK_512];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_512];
        let cmd = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        let before = prefree_evictions();
        assert_eq!(evict_room_block_before_free(stream as usize), 1);
        assert!(prefree_evictions() >= before + 1);
        // Drain completed synchronously before return.
        assert!(unsafe { &*status }.completed.load(Ordering::Acquire) >= ticket);
        assert!((output[0] - 1.0).abs() < 2e-3);

        // After eviction, subsequent submits complete inline with silence (state dropped).
        let mut after = vec![7.0f32; BLOCK_512];
        let cmd2 = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: after.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket2 = 0;
        assert_eq!(XDspSubmitCommand(stream, &cmd2, &mut ticket2), S_OK);
        assert_eq!(unsafe { &*status }.completed.load(Ordering::Acquire), ticket2);
        assert!(after.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Eviction by IR/output block pointer also matches and drains.
        let (mut status2, mut stream2) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status2, &mut stream2), S_OK);
        assert_eq!(XDspSubmitCommand(stream2, &cmd, &mut ticket), S_OK);
        assert_eq!(evict_room_block_before_free(output.as_ptr() as usize), 1);
        assert!(unsafe { &*status2 }.completed.load(Ordering::Acquire) >= ticket);
        assert_eq!(XDspDeactivate(stream2), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn dry_passthrough_ramps_gain_and_silences_nonfinite() {
        let input = [1.0f32, f32::NAN, 2.0, f32::INFINITY];
        let mut output = [0.0f32; 4];
        let bad = dry_passthrough(&input, &mut output, [0.0, 2.0]);
        assert_eq!(bad, 2);
        assert!(output.iter().all(|s| s.is_finite()));
        assert_eq!(output[0], 0.0);
        assert_eq!(output[1], 0.0);
        assert!((output[2] - 2.0).abs() < 1e-6);
        assert_eq!(output[3], 0.0);
    }

    #[test]
    fn bypass_gain_handles_auto_db_and_off() {
        assert_eq!(parse_bypass_gain_for(None, 3.0), 3.0);
        assert_eq!(parse_bypass_gain_for(Some("auto"), 0.01), AUTO_GAIN_MIN);
        assert_eq!(parse_bypass_gain_for(Some("auto"), 1000.0), AUTO_GAIN_MAX);
        assert_eq!(parse_bypass_gain_for(Some("auto"), f32::NAN), 1.0);
        assert_eq!(parse_bypass_gain_for(Some("off"), 3.0), 1.0);
        assert!((parse_bypass_gain_for(Some("6"), 1.0) - 1.9953).abs() < 1e-3);
        assert!((parse_bypass_gain_for(Some("-6 dB"), 1.0) - 0.5012).abs() < 1e-3);
        assert_eq!(parse_bypass_gain_for(Some("nonsense"), 1.0), 1.0);
        assert!(convolve_disabled_by(|k| (k == "LARP_DSP_CONVOLVE").then(|| "0".into())));
        assert!(!convolve_disabled_by(|_| None));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn xdsp_activate_preserves_guest_float_mode() {
        let (mut orig_mxcsr, mut orig_x87) = (0u32, 0u16);
        // SAFETY: reads/restores calling thread's SSE MXCSR and x87 control word.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut orig_mxcsr, options(nostack, preserves_flags));
            std::arch::asm!("fnstcw word ptr [{}]", in(reg) &raw mut orig_x87, options(nostack, preserves_flags));
        }
        struct Restore(u32, u16);
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const self.0, options(nostack, preserves_flags));
                    std::arch::asm!("fldcw word ptr [{}]", in(reg) &raw const self.1, options(nostack, preserves_flags));
                }
            }
        }
        let _restore = Restore(orig_mxcsr, orig_x87);

        let guest_mxcsr = 0x1f80u32 | 0x8040u32; // IEEE ctrl + FTZ/DAZ
        let guest_x87 = 0x027fu16;
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &raw const guest_mxcsr, options(nostack, preserves_flags));
            std::arch::asm!("fldcw word ptr [{}]", in(reg) &raw const guest_x87, options(nostack, preserves_flags));
        }

        let mut base = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnect(base.as_mut_ptr().cast(), base.len() as u32, 1, &mut dsp), S_OK);
        let mut ir = vec![0.0f32; 2 * BLOCK_SIZE];
        ir[0] = 1.0;
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: BLOCK_SIZE as u32,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);

        let (mut after_mxcsr, mut after_x87) = (0u32, 0u16);
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut after_mxcsr, options(nostack, preserves_flags));
            std::arch::asm!("fnstcw word ptr [{}]", in(reg) &raw mut after_x87, options(nostack, preserves_flags));
        }
        assert_eq!(after_mxcsr & 0xffc0, guest_mxcsr & 0xffc0);
        assert_eq!(after_x87, guest_x87);

        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
