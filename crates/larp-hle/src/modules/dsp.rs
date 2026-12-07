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

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_512: usize = 512;
const BLOCK_SIZE: usize = 1024;
#[cfg(test)]
const FFT_SIZE: usize = 2048;
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
#[cfg(test)]
const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    fn mul_add_to(&self, rhs: Self, acc: &mut Self) {
        acc.re += self.re * rhs.re - self.im * rhs.im;
        acc.im += self.re * rhs.im + self.im * rhs.re;
    }
}

struct FftPlan512 {
    bit_rev: [u16; 1024],
    fwd_twiddles: Vec<Complex>,
    inv_twiddles: Vec<Complex>,
}

fn fft_plan_512() -> &'static FftPlan512 {
    static PLAN: OnceLock<FftPlan512> = OnceLock::new();
    PLAN.get_or_init(|| {
        const N: usize = 1024;
        const LOG2: u32 = 10;
        let mut bit_rev = [0u16; N];
        let shift = u16::BITS - LOG2;
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_twiddles = Vec::with_capacity(N - 1);
        let mut inv_twiddles = Vec::with_capacity(N - 1);
        for stage in 0..LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                fwd_twiddles.push(Complex { re: cos as f32, im: -sin as f32 });
                inv_twiddles.push(Complex { re: cos as f32, im: sin as f32 });
            }
        }
        FftPlan512 { bit_rev, fwd_twiddles, inv_twiddles }
    })
}

fn fft_1024(plan: &FftPlan512, buf: &mut [Complex], inverse: bool) {
    const N: usize = 1024;
    for i in 0..N {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            buf.swap(i, j);
        }
    }
    let twiddles_all = if inverse { &plan.inv_twiddles } else { &plan.fwd_twiddles };
    for stage in 0..10u32 {
        let half = 1usize << stage;
        let step = half << 1;
        let twiddles = &twiddles_all[(half - 1)..(half - 1 + half)];
        for block_start in (0..N).step_by(step) {
            for k in 0..half {
                let i0 = block_start + k;
                let i1 = i0 + half;
                let t = buf[i1].mul(twiddles[k]);
                let u = buf[i0];
                buf[i0] = Complex { re: u.re + t.re, im: u.im + t.im };
                buf[i1] = Complex { re: u.re - t.re, im: u.im - t.im };
            }
        }
    }
}

struct Convolver512 {
    ir_partitions: Vec<Complex>,
    num_partitions: usize,
    ring: Vec<Complex>,
    ring_head: usize,
    fft_buf: Vec<Complex>,
}

impl Convolver512 {
    fn from_ir(ir_slice: &[f32], num_partitions: usize) -> Self {
        const FFT: usize = 2 * BLOCK_512;
        let mut ir_partitions = Vec::with_capacity(num_partitions * BLOCK_512);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT..(p + 1) * FFT];
            for b in 0..BLOCK_512 {
                ir_partitions.push(Complex { re: part[2 * b], im: part[2 * b + 1] });
            }
        }
        Self {
            ir_partitions,
            num_partitions,
            ring: vec![Complex::ZERO; num_partitions * BLOCK_512],
            ring_head: 0,
            fft_buf: vec![Complex::ZERO; FFT],
        }
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        const FFT: usize = 2 * BLOCK_512;
        let plan = fft_plan_512();
        for i in 0..BLOCK_512 {
            self.fft_buf[i] = Complex { re: input[i], im: 0.0 };
        }
        self.fft_buf[BLOCK_512..FFT].fill(Complex::ZERO);
        fft_1024(plan, &mut self.fft_buf, false);
        let head_offset = self.ring_head * BLOCK_512;
        self.ring[head_offset..head_offset + BLOCK_512].copy_from_slice(&self.fft_buf[..BLOCK_512]);
        self.fft_buf[..BLOCK_512].fill(Complex::ZERO);
        for k in 0..self.num_partitions {
            let slot = (self.ring_head + self.num_partitions - k) % self.num_partitions;
            let x_part = &self.ring[slot * BLOCK_512..(slot + 1) * BLOCK_512];
            let ir_part = &self.ir_partitions[k * BLOCK_512..(k + 1) * BLOCK_512];
            for b in 0..BLOCK_512 {
                x_part[b].mul_add_to(ir_part[b], &mut self.fft_buf[b]);
            }
        }
        self.ring_head = (self.ring_head + 1) % self.num_partitions;
        self.fft_buf[BLOCK_512] = Complex::ZERO;
        for b in 1..BLOCK_512 {
            self.fft_buf[FFT - b] = self.fft_buf[b].conj();
        }
        fft_1024(plan, &mut self.fft_buf, true);
        let ifft_scale = 2.0 / (FFT as f32);
        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_512 as f32);
        for i in 0..BLOCK_512 {
            let gain = gain_start + gain_step * (i as f32);
            output[i] = self.fft_buf[BLOCK_512 + i].re * ifft_scale * gain;
        }
    }
}

enum ConvolverKind {
    Fast1024(convolve::Convolver),
    Block512(Convolver512),
}

struct ConvolutionState {
    block: usize,
    kind: ConvolverKind,
    #[cfg(test)]
    num_partitions: usize,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 512- or 1024-sample
    /// convolution (1024 backed by `larp-simd` AVX2/FMA kernels).
    fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) =
            (desc.kind, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        let block = frames as usize;
        if kind != CONVOLUTION || channels != 1 || !matches!(block, BLOCK_512 | BLOCK_SIZE) || ir.is_null() {
            return None;
        }
        let fft_size = 2 * block;
        let num_blocks = (ir_floats as usize) / fft_size;
        if num_blocks == 0 {
            return None;
        }
        // SAFETY: `ir` is non-null and the title provides at least `ir_floats` f32 values.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_blocks * fft_size) };
        let valid_blocks = if ir_slice[(num_blocks - 1) * fft_size].to_bits() == IR_SENTINEL {
            num_blocks - 1
        } else {
            num_blocks
        };
        if valid_blocks == 0 {
            return None;
        }
        let convolver_kind = if block == BLOCK_SIZE {
            ConvolverKind::Fast1024(convolve::Convolver::new(ir_slice)?)
        } else {
            ConvolverKind::Block512(Convolver512::from_ir(ir_slice, valid_blocks))
        };
        Some(Self {
            block,
            kind: convolver_kind,
            #[cfg(test)]
            num_partitions: valid_blocks,
        })
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        match &mut self.kind {
            ConvolverKind::Fast1024(convolver) => {
                // Hardware-equivalent gain = 2.0 (matches IFFT_SCALE = 2.0 / 2048.0).
                convolver.process(input, output, 2.0);
                if gains != [1.0, 1.0] {
                    let gain_start = gains[0];
                    let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
                    for (i, sample) in output.iter_mut().enumerate().take(BLOCK_SIZE) {
                        *sample *= gain_start + gain_step * (i as f32);
                    }
                }
            }
            ConvolverKind::Block512(convolver) => convolver.process(input, output, gains),
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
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

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    convolution: Mutex<Option<ConvolutionState>>,
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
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
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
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
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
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
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
            result: AtomicI32::new(S_OK),
        }),
        convolution: Mutex::new(if kind == CONVOLUTION && convolution_enabled() {
            ConvolutionState::from_desc(desc)
        } else {
            None
        }),
    });
    let raw = Box::into_raw(new);
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*(*raw).status);
        stream.write(raw);
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Processes one block and publishes completion: mono 1024-sample convolution
/// runs on the CPU; unsupported modes write silence.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let mut convolution = stream.convolution.lock().unwrap_or_else(|e| e.into_inner());
    let status = &*stream.status;
    let next = status.submitted.load(Ordering::Relaxed).wrapping_add(1);
    status.submitted.store(next, Ordering::Release);
    if !command.output.is_null() {
        if let Some(conv) = convolution.as_mut()
            && !command.input.is_null()
        {
            let block = conv.block;
            // SAFETY: mono convolution stream; title provides one `block`
            // input block and one `block` output block.
            let (input, output) = unsafe {
                (
                    std::slice::from_raw_parts(command.input, block),
                    std::slice::from_raw_parts_mut(command.output, block),
                )
            };
            conv.process(input, output, command.gains);
        } else {
            let samples = (stream.frames * stream.channels) as usize;
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
    }
    status.result.store(S_OK, Ordering::Relaxed);
    status.completed.store(next, Ordering::Release);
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
}
