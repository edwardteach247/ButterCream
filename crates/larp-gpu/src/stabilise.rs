//! Post-upscaler stabiliser for DLSS Super Resolution, DLAA, and FSR
//! (adapted from `02-larpcity` `stabilise.rs`, GPL-3.0-or-later).
//!
//! The title renders its ray-traced reflections and shadows at half size
//! and relies on its native TAA2 to average away the residual period-2
//! checkerboard stipple. External upscalers (DLSS, DLAA, FSR) preserve
//! that pattern as high-frequency detail and boil on slow camera/character
//! movement (BNT-225).
//!
//! Two parts suppress it, controlled by [`Mode`] (`LARP_DLSS_STABILISE`):
//! - **notch**: at native / DLAA resolution (`render == upscale`), removes
//!   period-2 checkerboard energy in a 7x7 binomial window where coherence
//!   dominates the window variance ([`NOTCH_LOW`], [`NOTCH_HIGH`]).
//! - **temporal**: reprojects a tone-mapped YCoCg history (with per-pixel
//!   flicker variance in alpha) via the title's motion vectors, clips it to
//!   the 3x3 neighbourhood box, and blends it in where the notch fired or
//!   where the pixel flickers more than its neighbours differ.
//!
//! Motion vectors point from this frame to the last: `last(p + m(p)) = this(p)`.
//! Last-frame UV is `uv + mv * mv_scale / mv_grid`.
//!
//! Compiled strictly with `D3DCompile` (`cs_5_1`) — zero `dxc.exe`, zero
//! `.dxil`, zero SM6 `isfinite()` intrinsics (`stabilise.hlsl` uses
//! IEEE-754 exponent-bit checks).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::barriers::{
    ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE,
    ACCESS_UNORDERED_ACCESS, Global, LAYOUT_COMMON, SYNC_ALL, SYNC_COMPUTE_SHADING,
};
use crate::host::HostList;

/// Fixed-size slot ring for per-list descriptor slices (no growth; free only
/// after every in-flight command list referencing the slot resets).
struct RingState<const N: usize> {
    tokens: [Arc<()>; N],
    cursor: usize,
}

impl<const N: usize> RingState<N> {
    fn new() -> Self {
        Self {
            tokens: std::array::from_fn(|_| Arc::new(())),
            cursor: 0,
        }
    }

    fn acquire(&mut self) -> Option<(usize, Arc<()>)> {
        let idx = (0..N)
            .map(|k| (self.cursor + k) % N)
            .find(|&i| Arc::strong_count(&self.tokens[i]) == 1)?;
        // Acquire pairs with Arc::drop's Release decrement when the last list resets.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        self.cursor = (idx + 1) % N;
        Some((idx, Arc::clone(&self.tokens[idx])))
    }
}

/// What the stabiliser does (`LARP_DLSS_STABILISE=off|notch|temporal|on|strong`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Disabled: leave upscaler output untouched.
    Off = 0,
    /// Spatial period-2 notch alone (native/DLAA only).
    Notch = 1,
    /// Temporal flicker-gated history alone.
    Temporal = 2,
    /// Both notch and temporal (default).
    On = 3,
    /// Both with looser thresholds and higher motion tolerance.
    Strong = 4,
}

impl Mode {
    pub const DEFAULT: Mode = Mode::On;

    pub fn of_value(value: Option<f64>) -> Mode {
        match value {
            Some(0.0) => Mode::Off,
            Some(1.0) => Mode::Notch,
            Some(2.0) => Mode::Temporal,
            Some(3.0) => Mode::On,
            Some(4.0) => Mode::Strong,
            _ => Mode::DEFAULT,
        }
    }

    pub fn parse_env(value: Option<&str>) -> Mode {
        let Some(raw) = value else {
            return Mode::DEFAULT;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "none" => Mode::Off,
            "1" | "notch" | "spatial" => Mode::Notch,
            "2" | "temporal" => Mode::Temporal,
            "3" | "on" | "true" | "yes" | "auto" | "" => Mode::On,
            "4" | "strong" | "high" => Mode::Strong,
            _ => Mode::DEFAULT,
        }
    }

    fn of_bits(bits: u8) -> Mode {
        Mode::of_value(Some(f64::from(bits)))
    }

    fn notch(self) -> bool {
        matches!(self, Mode::Notch | Mode::On | Mode::Strong)
    }

    fn temporal(self) -> bool {
        matches!(self, Mode::Temporal | Mode::On | Mode::Strong)
    }

    fn strong(self) -> bool {
        self == Mode::Strong
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Off => "off",
            Mode::Notch => "notch",
            Mode::Temporal => "temporal",
            Mode::On => "on",
            Mode::Strong => "strong",
        }
    }
}

const MODE_UNSET: u8 = u8::MAX;
static ASKED: AtomicU8 = AtomicU8::new(MODE_UNSET);

/// Sets the stabiliser mode live. `Off` also drops idle history textures
/// (in-flight command lists retain theirs via `list.hold`).
pub fn ask(mode: Mode) {
    ASKED.store(mode as u8, Relaxed);
    if mode == Mode::Off {
        let mut history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
        history.textures = None;
        history.last = None;
    }
}

/// Active mode (initialized once from `LARP_DLSS_STABILISE`, default [`Mode::On`]).
pub fn mode() -> Mode {
    let raw = ASKED.load(Relaxed);
    if raw != MODE_UNSET {
        return Mode::of_bits(raw);
    }
    let env_mode = Mode::parse_env(std::env::var("LARP_DLSS_STABILISE").ok().as_deref());
    match ASKED.compare_exchange(MODE_UNSET, env_mode as u8, Relaxed, Relaxed) {
        Ok(_) => env_mode,
        Err(other) => Mode::of_bits(other),
    }
}

pub(crate) const NOTCH_LOW: f32 = 0.45;
pub(crate) const NOTCH_HIGH: f32 = 0.75;
pub(crate) const STRONG_NOTCH_LOW: f32 = 0.2;
pub(crate) const STRONG_NOTCH_HIGH: f32 = 0.4;
pub(crate) const NOTCH_FLOOR: f32 = 1e-6;
const NOTCH_STRENGTH: f32 = 1.0;
const FLICKER_RATE: f32 = 0.25;
const FLICKER_FADE: f32 = 0.75;
const FLICKER_FLOOR: f32 = 1e-6;
const FLICKER_BIAS: f32 = 0.5;
const STRONG_FLICKER_BIAS: f32 = 0.0;
const STILL_PIXELS: f32 = 1.0;
const STRONG_STILL_PIXELS: f32 = 64.0;
const LEAST_ALPHA: f32 = 0.1;
const MOTION_PIXELS: f32 = 8.0;
const STRONG_MOTION_PIXELS: f32 = 32.0;
const SPREAD_START: f32 = 0.5;
const SPREAD_RANGE: f32 = 1.5;

fn source() -> String {
    let defines = [
        ("NOTCH_LOW", NOTCH_LOW),
        ("NOTCH_HIGH", NOTCH_HIGH),
        ("STRONG_NOTCH_LOW", STRONG_NOTCH_LOW),
        ("STRONG_NOTCH_HIGH", STRONG_NOTCH_HIGH),
        ("FLICKER_BIAS", FLICKER_BIAS),
        ("STRONG_FLICKER_BIAS", STRONG_FLICKER_BIAS),
        ("NOTCH_FLOOR", NOTCH_FLOOR),
        ("FLICKER_RATE", FLICKER_RATE),
        ("FLICKER_FADE", FLICKER_FADE),
        ("FLICKER_FLOOR", FLICKER_FLOOR),
        ("STILL_PIXELS", STILL_PIXELS),
        ("LEAST_ALPHA", LEAST_ALPHA),
        ("MOTION_PIXELS", MOTION_PIXELS),
        ("STRONG_STILL_PIXELS", STRONG_STILL_PIXELS),
        ("STRONG_MOTION_PIXELS", STRONG_MOTION_PIXELS),
        ("SPREAD_START", SPREAD_START),
        ("SPREAD_RANGE", SPREAD_RANGE),
    ];
    let mut text: String = defines
        .iter()
        .map(|(name, value)| format!("#define {name} {value:?}\n"))
        .collect();
    text.push_str(SHADER);
    text
}

const SHADER: &str = include_str!("stabilise.hlsl");

const TILE: u32 = 16;
const VIEWS: usize = 5;
const READS: u32 = 3;
const RING: usize = 8;

const HISTORY_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const NULL_VECTORS: DXGI_FORMAT = DXGI_FORMAT_R16G16_FLOAT;

const HISTORY_VALID: u32 = 1;
const HDR: u32 = 2;
const STRONG: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Constants {
    size: [u32; 2],
    mv_size: [u32; 2],
    mv_to_uv: [f32; 2],
    notch: f32,
    temporal: f32,
    flags: u32,
}

const CONSTANTS: u32 = (size_of::<Constants>() / 4) as u32;
const _: () = assert!(CONSTANTS == 9);
const _: () = assert!(std::mem::offset_of!(Constants, mv_size) == 8);
const _: () = assert!(std::mem::offset_of!(Constants, mv_to_uv) == 16);
const _: () = assert!(std::mem::offset_of!(Constants, notch) == 24);
const _: () = assert!(std::mem::offset_of!(Constants, temporal) == 28);
const _: () = assert!(std::mem::offset_of!(Constants, flags) == 32);

const FIRST: [u32; 6] = [0; 6];

static GIVEN_UP: OnceLock<String> = OnceLock::new();
static USED: AtomicBool = AtomicBool::new(false);

fn give_up(why: String) {
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!(
            "stabiliser: given up for the run; upscaler output is not stabilised: {why} (said once)"
        );
    }
}

#[cfg(feature = "diagnostics")]
mod counts {
    use std::sync::atomic::AtomicU64;
    pub(super) static PASSES: AtomicU64 = AtomicU64::new(0);
    pub(super) static RESTARTS: AtomicU64 = AtomicU64::new(0);
    pub(super) static RING_FULL: AtomicU64 = AtomicU64::new(0);
}

struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    ring: Mutex<RingState<RING>>,
    root: ID3D12RootSignature,
    pipeline: OnceLock<Option<ID3D12PipelineState>>,
}

// SAFETY: D3D12 objects are free-threaded; the ring is behind its Mutex.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        Pass::new(device)
            .map_err(|e| give_up(format!("its heap or root signature ({e})")))
            .ok()
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: READS,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: VIEWS as u32 - READS,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: READS,
            },
        ];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: `desc` borrows live `params`, `ranges`, and `sampler`; blob bytes
        // are copied into the root signature before the blob is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(
                &D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: (RING * VIEWS) as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                },
            )?;
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                ring: Mutex::new(RingState::new()),
                root,
                pipeline: OnceLock::new(),
            })
        }
    }

    fn pipeline(&self, device: &ID3D12Device) -> Option<&ID3D12PipelineState> {
        self.pipeline
            .get_or_init(|| {
                self.make(device)
                    .map_err(|e| give_up(format!("its pipeline ({e})")))
                    .ok()
            })
            .as_ref()
    }

    fn make(&self, device: &ID3D12Device) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let code = crate::host::compile(&source(), s!("main"), s!("cs_5_1"))?;
        // SAFETY: live root signature and shader bytecode throughout the call.
        unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
        }
    }
}

struct Textures {
    size: [u32; 2],
    format: DXGI_FORMAT,
    copy: ID3D12Resource,
    history: [ID3D12Resource; 2],
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Textures {}
// SAFETY: as above.
unsafe impl Sync for Textures {}

impl Textures {
    fn make_texture(
        device: &ID3D12Device,
        size: [u32; 2],
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        what: &str,
    ) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain committed texture creation in `COMMON` state.
        let result = unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
        };
        match (result, made) {
            (Ok(()), Some(t)) => {
                crate::hostmem::committed(crate::hostmem::Pool::Sharpen, &heap, &t);
                crate::residency::set_resource(device, &t, crate::residency::Priority::Critical);
                Some(t)
            }
            (result, _) => {
                give_up(format!(
                    "{what} ({}x{}, format {}: {result:?})",
                    size[0], size[1], desc.Format.0
                ));
                None
            }
        }
    }

    fn make(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> Option<Textures> {
        let copy = Self::make_texture(
            device,
            size,
            format,
            D3D12_RESOURCE_FLAG_NONE,
            "a copy of the output",
        )?;
        let h0 = Self::make_texture(
            device,
            size,
            HISTORY_FORMAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            "history 0",
        )?;
        let h1 = Self::make_texture(
            device,
            size,
            HISTORY_FORMAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            "history 1",
        )?;
        Some(Textures {
            size,
            format,
            copy,
            history: [h0, h1],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seen {
    frame: u64,
    output: usize,
}

fn history_follows(last: Option<Seen>, now: Seen, reset: bool) -> bool {
    !reset
        && last.is_some_and(|l| l.frame.checked_add(1) == Some(now.frame) && l.output == now.output)
}

struct History {
    textures: Option<Arc<Textures>>,
    last: Option<Seen>,
    written: usize,
}

static HISTORY: Mutex<History> = Mutex::new(History {
    textures: None,
    last: None,
    written: 0,
});

fn textures(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<(Arc<Textures>, bool)> {
    {
        let history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = history
            .textures
            .as_ref()
            .filter(|t| t.size == size && t.format == format)
        {
            return Some((t.clone(), false));
        }
    }
    let made = Arc::new(Textures::make(device, size, format)?);
    tracing::info!(
        size = format_args!("{}x{}", size[0], size[1]),
        format = format.0,
        mode = mode().name(),
        "stabiliser: upscaler output stabilised; textures made for output size and format"
    );
    let mut history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    history.textures = Some(made.clone());
    history.last = None;
    Some((made, true))
}

const IDLE_FRAMES: u64 = 240;
static LAST_PASS: AtomicU64 = AtomicU64::new(0);

fn should_reclaim_idle(upscaler: u32, last_pass: u64, now: u64) -> bool {
    (upscaler != crate::dlss::DLSS && upscaler != crate::dlss::FSR)
        || now.saturating_sub(last_pass) > IDLE_FRAMES
}

/// Drops idle history textures when neither DLSS nor FSR runs (or after
/// [`IDLE_FRAMES`] without a pass, e.g. while Ray Reconstruction is active).
pub(crate) fn reclaim_idle() {
    if !should_reclaim_idle(
        crate::dlss::upscaler(),
        LAST_PASS.load(Relaxed),
        crate::frame::current(),
    ) {
        return;
    }
    let Ok(mut history) = HISTORY.try_lock() else {
        return;
    };
    let Some(textures) = history.textures.take() else {
        return;
    };
    history.last = None;
    drop(history);
    let references = vec![
        textures.copy.clone(),
        textures.history[0].clone(),
        textures.history[1].clone(),
    ];
    crate::host::retire_release(0, references);
}

/// Marks the next stabiliser pass to restart its temporal history (e.g. on a
/// Ray Reconstruction frame or when all ring slots are busy).
pub(crate) fn skipped() {
    HISTORY.lock().unwrap_or_else(|e| e.into_inner()).last = None;
}

fn acquire_slot(ring: &Mutex<RingState<RING>>) -> Option<(usize, Arc<()>)> {
    let slot = ring.lock().unwrap_or_else(|e| e.into_inner()).acquire();
    if slot.is_none() {
        skipped();
    }
    slot
}

fn motion_mapping(
    scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    at_output: bool,
) -> ([u32; 2], [f32; 2]) {
    let grid = if at_output { upscale } else { render };
    (
        grid,
        [
            scale[0] / grid[0].max(1) as f32,
            scale[1] / grid[1].max(1) as f32,
        ],
    )
}

/// Inputs for one post-upscaler stabilisation pass.
pub(crate) struct Frame {
    /// Host resource written by the upscaler (may be sharpen scratch or title output).
    pub(crate) output: *mut c_void,
    /// Stable identity key for history continuity (the title's output resource).
    pub(crate) output_key: usize,
    /// Current Enhanced Barrier layout of `output` (`LAYOUT_UNORDERED_ACCESS` or `LAYOUT_COMMON`).
    pub(crate) output_layout: u32,
    /// Host motion-vector texture (plain 2D).
    pub(crate) vectors: *mut c_void,
    pub(crate) render: [u32; 2],
    pub(crate) upscale: [u32; 2],
    pub(crate) vectors_scale: [f32; 2],
    pub(crate) vectors_at_output: bool,
    pub(crate) vectors_jittered: bool,
    pub(crate) hdr: bool,
    pub(crate) reset: bool,
}

fn shader_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    let read = crate::mvfg::read_format(format);
    (read == crate::mvfg::write_format(format) && crate::sharpen::sharpens(read)).then_some(read)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Parts {
    notch: bool,
    temporal: bool,
}

fn parts(mode: Mode, native: bool, vectors: bool) -> Option<Parts> {
    let parts = Parts {
        notch: mode.notch() && native,
        temporal: mode.temporal() && vectors,
    };
    (parts.notch || parts.temporal).then_some(parts)
}

/// Records the stabiliser pass directly behind DLSS SR / DLAA / FSR dispatch
/// and ahead of sharpening (`crate::sharpen::record_from`).
pub(crate) fn record(list: &HostList, state: &mut crate::draw::State, frame: &Frame) {
    let mode = mode();
    if mode == Mode::Off || GIVEN_UP.get().is_some() {
        return;
    }
    // SAFETY: host textures remain alive throughout this dispatch recording.
    let (Some(output), vectors) = (
        unsafe { ID3D12Resource::from_raw_borrowed(&frame.output) },
        unsafe { ID3D12Resource::from_raw_borrowed(&frame.vectors) },
    ) else {
        return;
    };
    let vectors = vectors.and_then(|v| {
        // SAFETY: live D3D12 resource.
        let d = unsafe { v.GetDesc() };
        let plain = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.DepthOrArraySize == 1
            && d.SampleDesc.Count == 1;
        (plain && !frame.vectors_jittered).then(|| (v, crate::mvfg::read_format(d.Format)))
    });
    let Some(parts) = parts(mode, frame.render == frame.upscale, vectors.is_some()) else {
        skipped();
        return;
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    let device = &host.device;
    let Some(pass) = pass(device) else {
        return;
    };
    let Some(pipeline) = pass.pipeline(device) else {
        return;
    };
    // SAFETY: live D3D12 resource.
    let desc = unsafe { output.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
    {
        give_up(format!("the output is no plain 2D texture ({desc:?})"));
        return;
    }
    let Some(view_format) = shader_format(desc.Format) else {
        give_up(format!(
            "the output's format {} cannot be read and written alike by shaders on this host",
            desc.Format.0
        ));
        return;
    };
    let size = [desc.Width as u32, desc.Height];
    let Some((textures, made)) = textures(device, size, desc.Format) else {
        return;
    };
    LAST_PASS.store(crate::frame::current(), Relaxed);
    let Some((slot, token)) = acquire_slot(&pass.ring) else {
        #[cfg(feature = "diagnostics")]
        counts::RING_FULL.fetch_add(1, Relaxed);
        return;
    };
    let (follows, read, write) = {
        let mut history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
        if !history
            .textures
            .as_ref()
            .is_some_and(|kept| Arc::ptr_eq(kept, &textures))
        {
            return;
        }
        let now = Seen {
            frame: crate::frame::current(),
            output: frame.output_key,
        };
        let follows = history_follows(history.last, now, frame.reset || made);
        let read = history.written;
        let write = 1 - history.written;
        history.written = write;
        history.last = Some(now);
        (follows, read, write)
    };
    #[cfg(feature = "diagnostics")]
    if !follows {
        counts::RESTARTS.fetch_add(1, Relaxed);
    }
    let (grid, mv_to_uv) = motion_mapping(
        frame.vectors_scale,
        frame.render,
        frame.upscale,
        frame.vectors_at_output,
    );
    let temporal = parts.temporal;
    let constants = Constants {
        size,
        mv_size: grid,
        mv_to_uv,
        notch: if parts.notch { NOTCH_STRENGTH } else { 0.0 },
        temporal: if temporal { 1.0 } else { 0.0 },
        flags: (if follows && temporal { HISTORY_VALID } else { 0 })
            | (if frame.hdr { HDR } else { 0 })
            | (if mode.strong() { STRONG } else { 0 }),
    };
    let history_read = &textures.history[read];
    let history_written = &textures.history[write];
    let first = slot * VIEWS;
    let cpu = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: pass.cpu + (first + at) * pass.step as usize,
    };
    let read_view = |format| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    let write_view = |format| D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };
    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed pointer never released by the location struct.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };

    let out_is_common = frame.output_layout == LAYOUT_COMMON;
    let [output_to_copy, output_back_from_copy] =
        crate::barriers::around(output, FIRST, frame.output_layout, ACCESS_COPY_SOURCE);
    let [output_common_to_uav, output_uav_to_common] =
        crate::barriers::around(output, FIRST, LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS);
    let [copy_to_dest, copy_to_common] =
        crate::barriers::around(&textures.copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
    let [history_there, history_back] =
        crate::barriers::around(history_written, FIRST, LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS);
    let read_ahead = Global {
        sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
        access: [ACCESS_COMMON, ACCESS_COMMON],
    };
    let read_behind = Global {
        sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
        access: [ACCESS_SHADER_RESOURCE, ACCESS_COMMON],
    };

    crate::barriers::loom_work(list);
    crate::cardzones::own(list, "layer: stabilising upscaler output");
    #[cfg(feature = "diagnostics")]
    list.note_op(|| "stabiliser (ours): upscaler output copied, stabilised back into it".to_owned());
    let l = &list.list;
    // SAFETY: open host list, free descriptor ring slot, live resources and
    // held textures, process-lifetime root signature/heap/pipeline.
    unsafe {
        device.CreateShaderResourceView(&textures.copy, Some(&read_view(view_format)), cpu(0));
        crate::shows::wrote(
            cpu(0),
            Some(&textures.copy),
            "as the stabiliser's view of its copy of the upscaled picture",
        );
        device.CreateShaderResourceView(history_read, Some(&read_view(HISTORY_FORMAT)), cpu(1));
        crate::shows::wrote(
            cpu(1),
            Some(history_read),
            "as the stabiliser's view of its history",
        );
        match vectors {
            Some((v, format)) => {
                device.CreateShaderResourceView(v, Some(&read_view(format)), cpu(2));
                crate::shows::wrote(
                    cpu(2),
                    Some(v),
                    "as the stabiliser's view of the motion vectors",
                );
            }
            None => {
                device.CreateShaderResourceView(
                    None::<&ID3D12Resource>,
                    Some(&read_view(NULL_VECTORS)),
                    cpu(2),
                );
                crate::shows::wrote(
                    cpu(2),
                    None,
                    "as the stabiliser's view of no motion vectors",
                );
            }
        }
        device.CreateUnorderedAccessView(
            output,
            None::<&ID3D12Resource>,
            Some(&write_view(view_format)),
            cpu(3),
        );
        crate::shows::wrote(
            cpu(3),
            Some(output),
            "as the stabiliser's view of the upscaled picture",
        );
        device.CreateUnorderedAccessView(
            history_written,
            None::<&ID3D12Resource>,
            Some(&write_view(HISTORY_FORMAT)),
            cpu(4),
        );
        crate::shows::wrote(
            cpu(4),
            Some(history_written),
            "as the stabiliser's view of its next history",
        );
        crate::barriers::record_for_list(list, &[], &[], &[output_to_copy, copy_to_dest]);
        l.CopyTextureRegion(&location(&textures.copy), 0, 0, 0, &location(output), None);
        crate::barriers::record_for_list(
            list,
            &[read_ahead],
            &[],
            &[output_back_from_copy, copy_to_common, history_there],
        );
        if out_is_common {
            crate::barriers::record_for_list(list, &[], &[], &[output_common_to_uav]);
        }
        l.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(pipeline);
        l.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const constants).cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + (first * pass.step as usize) as u64,
            },
        );
        l.Dispatch(size[0].div_ceil(TILE), size[1].div_ceil(TILE), 1);
        if out_is_common {
            crate::barriers::record_for_list(
                list,
                &[read_behind],
                &[],
                &[history_back, output_uav_to_common],
            );
        } else {
            crate::barriers::record_for_list(list, &[read_behind], &[], &[history_back]);
        }
    }
    list.hold(Box::new((token, textures)));
    state.after_foreign(list);
    if !USED.swap(true, Relaxed) {
        tracing::info!(
            mode = mode.name(),
            notch = constants.notch > 0.0,
            temporal,
            hdr = frame.hdr,
            out_layout = frame.output_layout,
            "stabiliser: first pass on upscaler output"
        );
    }
    #[cfg(feature = "diagnostics")]
    counts::PASSES.fetch_add(1, Relaxed);
}

#[allow(dead_code)]
pub fn status() -> String {
    if mode() == Mode::Off {
        return "Off".to_owned();
    }
    if let Some(why) = GIVEN_UP.get() {
        return format!("Failed ({why})");
    }
    let up = crate::dlss::upscaler();
    if up != crate::dlss::DLSS && up != crate::dlss::FSR {
        return "Inactive (native TAAU)".to_owned();
    }
    if crate::dlss::rr_active() {
        return "Paused (DLSS Ray Reconstruction)".to_owned();
    }
    format!("Running ({})", mode().name())
}

#[cfg(feature = "diagnostics")]
#[allow(dead_code)]
pub(crate) fn report(frames: f64) {
    if !USED.load(Relaxed) {
        return;
    }
    tracing::debug!(
        "  stabiliser per frame: {:.2} passes; {} history restarts, {} passes left out for a full \
         ring since the last line; mode {}{}",
        counts::PASSES.swap(0, Relaxed) as f64 / frames,
        counts::RESTARTS.swap(0, Relaxed),
        counts::RING_FULL.swap(0, Relaxed),
        mode().name(),
        GIVEN_UP.get().map_or(String::new(), |why| format!("; given up: {why}")),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stabilise_hlsl_compiles_under_fxc() {
        let code = crate::host::compile(
            &source(),
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        );
        let code = code.unwrap_or_else(|e| panic!("stabilise.hlsl does not compile: {e}"));
        assert!(!code.is_empty());
    }

    #[test]
    fn the_shader_avoids_sm6_and_wine_banned_intrinsics() {
        for banned in ["isfinite(", "isnan(", "ByteAddressBuffer"] {
            assert!(!SHADER.contains(banned), "banned token in stabilise.hlsl: {banned}");
        }
        assert!(
            SHADER.contains("0x7f800000u"),
            "expected IEEE-754 exponent-bit finite check"
        );
    }

    #[test]
    fn the_shader_reads_the_constants_in_the_structs_order() {
        let fields = [
            "uint2 size;",
            "uint2 mv_size;",
            "float2 mv_to_uv;",
            "float notch;",
            "float temporal;",
            "uint flags;",
        ];
        let at: Vec<usize> = fields
            .iter()
            .map(|f| SHADER.find(f).unwrap_or_else(|| panic!("{f} missing")))
            .collect();
        assert!(
            at.windows(2).all(|w| w[0] < w[1]),
            "the cbuffer's order changed: {at:?}"
        );
        assert!(SHADER.contains("static const uint HISTORY = 1;") && HISTORY_VALID == 1);
        assert!(SHADER.contains("static const uint HDR = 2;") && HDR == 2);
        assert!(SHADER.contains("static const uint STRONG = 4;") && STRONG == 4);
        assert!(SHADER.contains("#define TILE 16") && TILE == 16);
    }

    #[test]
    fn every_define_the_shader_uses_is_given_once() {
        let text = source();
        for name in [
            "NOTCH_LOW",
            "NOTCH_HIGH",
            "NOTCH_FLOOR",
            "FLICKER_RATE",
            "FLICKER_FADE",
            "FLICKER_FLOOR",
            "STILL_PIXELS",
            "LEAST_ALPHA",
            "MOTION_PIXELS",
            "SPREAD_START",
            "SPREAD_RANGE",
            "STRONG_NOTCH_LOW",
            "STRONG_NOTCH_HIGH",
            "FLICKER_BIAS",
            "STRONG_FLICKER_BIAS",
            "STRONG_STILL_PIXELS",
            "STRONG_MOTION_PIXELS",
        ] {
            assert_eq!(text.matches(&format!("#define {name} ")).count(), 1, "{name}");
            assert!(SHADER.contains(name), "{name} is not used by the shader");
        }
        assert!(text.contains("#define NOTCH_LOW 0.45\n"));
    }

    #[test]
    fn ring_slot_is_reused_only_after_release() {
        let mut ring = RingState::<RING>::new();
        let mut held: Vec<_> = (0..RING).map(|_| ring.acquire().expect("slot")).collect();
        assert!(ring.acquire().is_none());
        let (freed, token) = held.remove(3);
        drop(token);
        let (reused, _t) = ring.acquire().expect("freed slot");
        assert_eq!(reused, freed);
        assert!(ring.acquire().is_none());
    }

    #[test]
    fn history_follows_only_consecutive_frame_same_output() {
        let seen = |frame, output| Some(Seen { frame, output });
        let now = Seen {
            frame: 10,
            output: 0x1000,
        };
        assert!(history_follows(seen(9, 0x1000), now, false));
        assert!(!history_follows(None, now, false));
        assert!(!history_follows(seen(9, 0x1000), now, true));
        assert!(!history_follows(seen(8, 0x1000), now, false));
        assert!(!history_follows(seen(10, 0x1000), now, false));
        assert!(!history_follows(seen(9, 0x2000), now, false));
        assert!(!history_follows(
            seen(u64::MAX, 0x1000),
            Seen {
                frame: 0,
                output: 0x1000
            },
            false
        ));
    }

    #[test]
    fn parts_matrix_matches_spec() {
        let both = Some(Parts {
            notch: true,
            temporal: true,
        });
        assert_eq!(parts(Mode::On, true, true), both);
        assert_eq!(parts(Mode::Strong, true, true), both);
        assert_eq!(parts(Mode::On, false, false), None);
        assert_eq!(parts(Mode::Notch, false, true), None);
        assert_eq!(parts(Mode::Temporal, true, false), None);
        assert_eq!(parts(Mode::Off, true, true), None);
        assert_eq!(
            parts(Mode::On, false, true),
            Some(Parts {
                notch: false,
                temporal: true
            })
        );
        assert_eq!(
            parts(Mode::On, true, false),
            Some(Parts {
                notch: true,
                temporal: false
            })
        );
    }

    #[test]
    fn reclaim_idle_gates_dlss_fsr_and_idle_frames() {
        assert!(!should_reclaim_idle(crate::dlss::DLSS, 1000, 1000));
        assert!(!should_reclaim_idle(crate::dlss::FSR, 1000, 1000));
        assert!(!should_reclaim_idle(
            crate::dlss::DLSS,
            1000,
            1000 + IDLE_FRAMES
        ));
        assert!(should_reclaim_idle(
            crate::dlss::DLSS,
            1000,
            1001 + IDLE_FRAMES
        ));
        assert!(should_reclaim_idle(0, 1000, 1000));
    }

    #[test]
    fn parse_env_defaults_to_on() {
        assert_eq!(Mode::parse_env(None), Mode::On);
        assert_eq!(Mode::parse_env(Some("off")), Mode::Off);
        assert_eq!(Mode::parse_env(Some("0")), Mode::Off);
        assert_eq!(Mode::parse_env(Some("notch")), Mode::Notch);
        assert_eq!(Mode::parse_env(Some("temporal")), Mode::Temporal);
        assert_eq!(Mode::parse_env(Some("on")), Mode::On);
        assert_eq!(Mode::parse_env(Some("strong")), Mode::Strong);
        assert_eq!(Mode::parse_env(Some("bogus")), Mode::On);
    }

    #[test]
    fn motion_mapping_matches_this_to_last_pixels() {
        let prev = |p: [f32; 2], mv: [f32; 2], mv_to_uv: [f32; 2], size: [u32; 2]| {
            [0, 1].map(|i| ((p[i] / size[i] as f32) + mv[i] * mv_to_uv[i]) * size[i] as f32)
        };
        let (grid, to_uv) = motion_mapping([1.0, 1.0], [2560, 1440], [2560, 1440], false);
        assert_eq!(grid, [2560, 1440]);
        let p = prev([100.5, 50.5], [4.0, -2.0], to_uv, [2560, 1440]);
        assert!((p[0] - 104.5).abs() < 1e-3 && (p[1] - 48.5).abs() < 1e-3);
        let (grid, to_uv) = motion_mapping([1.0, 1.0], [1280, 720], [2560, 1440], false);
        assert_eq!(grid, [1280, 720]);
        let p = prev([100.5, 50.5], [2.0, 1.0], to_uv, [2560, 1440]);
        assert!((p[0] - 104.5).abs() < 1e-3 && (p[1] - 52.5).abs() < 1e-3);
        assert!(
            motion_mapping([1.0, 1.0], [0, 0], [0, 0], false)
                .1
                .iter()
                .all(|v| v.is_finite())
        );
    }

    #[test]
    fn notch_suppresses_period_two_and_keeps_lines() {
        const W: usize = 32;
        const H: usize = 32;
        const L: [f32; 7] = [1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0];
        let notch = |y: &[f32]| -> Vec<f32> {
            let at = |x: isize, v: isize| {
                y[v.clamp(0, H as isize - 1) as usize * W + x.clamp(0, W as isize - 1) as usize]
            };
            let sign = |i: isize| if i % 2 == 0 { 1.0 } else { -1.0 };
            (0..H * W)
                .map(|n| {
                    let (x, v) = ((n % W) as isize, (n / W) as isize);
                    let (mut lp, mut m2, mut nh, mut nv, mut nd) = (0.0f32, 0.0, 0.0, 0.0, 0.0);
                    for j in -3isize..=3 {
                        for i in -3isize..=3 {
                            let weight = L[(i + 3) as usize] * L[(j + 3) as usize] / 4096.0;
                            let s = at(x + i, v + j);
                            lp += weight * s;
                            m2 += weight * s * s;
                            nh += weight * sign(i) * s;
                            nv += weight * sign(j) * s;
                            nd += weight * sign(i + j) * s;
                        }
                    }
                    let variance = (m2 - lp * lp).max(0.0);
                    let coherence = (nh * nh + nv * nv + nd * nd) / (variance + NOTCH_FLOOR);
                    let t = ((coherence - NOTCH_LOW) / (NOTCH_HIGH - NOTCH_LOW)).clamp(0.0, 1.0);
                    let k = NOTCH_STRENGTH * t * t * (3.0 - 2.0 * t);
                    at(x, v) - k * (nh + nv + nd)
                })
                .collect()
        };
        let checker: Vec<f32> = (0..W * H)
            .map(|n| {
                let (x, v) = (n % W, n / W);
                0.4 + if (x + v) % 2 == 0 { 0.1 } else { -0.1 }
            })
            .collect();
        let after = notch(&checker);
        let rest = (8..H - 8)
            .flat_map(|v| (8..W - 8).map(move |x| (x, v)))
            .map(|(x, v)| (after[v * W + x] - 0.4).abs())
            .fold(0.0f32, f32::max);
        assert!(rest < 0.005, "checker residue {rest} too high");

        let line: Vec<f32> = (0..W * H)
            .map(|n| if n % W == 16 { 0.7 } else { 0.3 })
            .collect();
        let after_line = notch(&line);
        let kept = after_line[16 * W + 16] - after_line[16 * W + 13];
        assert!(kept >= 0.9 * 0.4, "1px line contrast dropped to {kept}");
    }

    #[test]
    fn record_sequence_closes_cleanly_under_d3d12_enhanced_barriers() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        unsafe {
            let mut debug: Option<windows::Win32::Graphics::Direct3D12::ID3D12Debug> = None;
            let _ = D3D12GetDebugInterface(&mut debug);
            if let Some(d) = debug {
                d.EnableDebugLayer();
            }
            let mut dev: Option<ID3D12Device> = None;
            let warp: Option<IDXGIAdapter> = CreateDXGIFactory1::<IDXGIFactory4>()
                .ok()
                .and_then(|f| f.EnumWarpAdapter().ok());
            if let Some(w) = warp {
                let _ = D3D12CreateDevice(&w, D3D_FEATURE_LEVEL_11_0, &mut dev);
            }
            if dev.is_none() {
                let _ = D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev);
            }
            let Some(device) = dev else {
                eprintln!("skipped: no D3D12 device");
                return;
            };
            let pass = Pass::new(&device).expect("pass");
            let pipeline = pass.make(&device).expect("pipeline");
            let size = [64u32, 64u32];
            let fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
            let output = Textures::make_texture(
                &device,
                size,
                fmt,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                "out",
            )
            .expect("output");
            let textures = Textures::make(&device, size, fmt).expect("textures");
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("alloc");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .expect("list");
            let list7: ID3D12GraphicsCommandList7 = list.cast().expect("list7");

            let [output_to_copy, output_back_from_copy] = crate::barriers::around(
                &output,
                FIRST,
                crate::barriers::LAYOUT_UNORDERED_ACCESS,
                ACCESS_COPY_SOURCE,
            );
            let [copy_to_dest, copy_to_common] =
                crate::barriers::around(&textures.copy, FIRST, LAYOUT_COMMON, ACCESS_COPY_DEST);
            let [history_there, history_back] = crate::barriers::around(
                &textures.history[1],
                FIRST,
                LAYOUT_COMMON,
                ACCESS_UNORDERED_ACCESS,
            );
            let read_ahead = Global {
                sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
                access: [ACCESS_COMMON, ACCESS_COMMON],
            };
            let read_behind = Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_COMMON],
            };
            let loc = |t: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(t),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let constants = Constants {
                size,
                mv_size: size,
                mv_to_uv: [1.0 / 64.0, 1.0 / 64.0],
                notch: 0.0,
                temporal: 1.0,
                flags: HDR,
            };
            let cpu = |at: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + at * pass.step as usize,
            };
            let rv = |format| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            let wv = |format| D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV {
                        MipSlice: 0,
                        PlaneSlice: 0,
                    },
                },
            };
            device.CreateShaderResourceView(&textures.copy, Some(&rv(fmt)), cpu(0));
            device.CreateShaderResourceView(&textures.history[0], Some(&rv(HISTORY_FORMAT)), cpu(1));
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&rv(NULL_VECTORS)), cpu(2));
            device.CreateUnorderedAccessView(&output, None::<&ID3D12Resource>, Some(&wv(fmt)), cpu(3));
            device.CreateUnorderedAccessView(
                &textures.history[1],
                None::<&ID3D12Resource>,
                Some(&wv(HISTORY_FORMAT)),
                cpu(4),
            );
            crate::barriers::record_textures7(&list7, &[output_to_copy, copy_to_dest]);
            list.CopyTextureRegion(&loc(&textures.copy), 0, 0, 0, &loc(&output), None);
            crate::barriers::record_globals_and_buffers7(&list7, &[read_ahead], &[]);
            crate::barriers::record_textures7(&list7, &[output_back_from_copy, copy_to_common, history_there]);
            list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
            list.SetComputeRootSignature(&pass.root);
            list.SetPipelineState(&pipeline);
            list.SetComputeRoot32BitConstants(0, CONSTANTS, (&raw const constants).cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu });
            list.Dispatch(4, 4, 1);
            crate::barriers::record_globals_and_buffers7(&list7, &[read_behind], &[]);
            crate::barriers::record_textures7(&list7, &[history_back]);
            let close_res = list.Close();
            if let Ok(iq) = device.cast::<ID3D12InfoQueue>() {
                let n = iq.GetNumStoredMessages();
                for i in 0..n {
                    let mut len = 0usize;
                    let _ = iq.GetMessage(i, None, &mut len);
                    if len > 0 {
                        let mut buf = vec![0u8; len];
                        let msg = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                        if iq.GetMessage(i, Some(msg), &mut len).is_ok() {
                            let s = std::ffi::CStr::from_ptr((*msg).pDescription.cast()).to_string_lossy();
                            eprintln!("[D3D12 #{i} id={}] {s}", (*msg).ID.0);
                        }
                    }
                }
            }
            assert!(close_res.is_ok(), "list.Close() failed: {close_res:?}");
        }
    }
}
