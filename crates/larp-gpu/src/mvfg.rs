//! The layer's own frame generation from the title's motion vectors and depth: the third of [`crate::dlssfg`]'s
//! generators, beside NVIDIA's and AMD's. It needs neither vendor's runtime, so it runs on any card, and it generates
//! one, two or three frames to each of the title's (2x to 4x).
//!
//! Ported from the frame generator written for the PS5 version of the same title (`mvfg.hlsl` says where from). Its
//! rules were tuned there against real frames: B's texels are carried to the time being generated (the nearest wins a
//! place), the gaps that leaves get their motion from a pyramid fill checked against A's own motion, and each pixel of
//! the generated frame is taken from A and B where both see it, from the one that does where only one does, and from
//! the same place in both where the title's motion does not describe what is shown (shading that stays in place on
//! screen, text outside the interface plane).
//!
//! It is given what FSR's generation is given ([`Frame`]) and keeps the rest itself: the frame before's picture,
//! depth and motion vectors, copied at the end of each generation into textures of its own. The first frame after it
//! is made, or after a reset, has no frame before: the generated frames are the title's picture.
//!
//! The passes are recorded on [`crate::dlssfg`]'s list, with a root signature, pipelines and a shader-visible heap of
//! their own; the shaders are compiled by `D3DCompile` when the first context is made (`crate::host::compile`,
//! cs_5_1). A failure there makes no context, and [`crate::dlssfg`] says why.
//!
//! [`interface`] is a pass of the same shader for any generator given the title's picture without its interface
//! ([`crate::hudless`]): it puts the interface back, unmoved, over the frames generated from such pictures.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::transition;

const SOURCE: &str = include_str!("mvfg.hlsl");

/// The most frames generated to one of the title's.
pub(crate) const MOST: u32 = 3;

/// Pyramid levels below the render size (7 textures in all).
const LEVELS: usize = 6;

/// Descriptors in one generated frame's table: t0-t5, then u0 (dilated motion), u1 (keys), u2-u8 (the levels),
/// u9 (the output).
const TABLE: u32 = 16;
const SRVS: u32 = 6;

/// Tables in our heap, used as a ring: each lasts until its list has run.
const TABLES: u32 = 96;

#[cfg(feature = "diagnostics")]
static MIXED_PICTURE_RESETS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
#[allow(dead_code)]
pub(crate) fn take_mixed_picture_resets() -> u64 {
    MIXED_PICTURE_RESETS.swap(0, Relaxed)
}

/// The tables one generation takes from the ring (`02-larpcity 5b93652c7`, #152).
pub(crate) fn tables_for(outputs: usize, bare: bool) -> u32 {
    let generated = (outputs as u32).min(MOST);
    if bare { generated + generated } else { generated }
}

/// Ring-admission choice for one frame's MVFG generation (`#152`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pick {
    Bare(u32),
    Kept(u32),
    Full,
}

impl Pick {
    pub(crate) fn tables(self) -> u32 {
        match self {
            Pick::Bare(n) | Pick::Kept(n) => n,
            Pick::Full => 0,
        }
    }

    pub(crate) fn bare(self) -> bool {
        matches!(self, Pick::Bare(_))
    }
}

pub(crate) fn starts_anew(anew: bool, title_reset: bool, has_earlier: bool) -> bool {
    anew || title_reset || !has_earlier
}

pub(crate) fn skipped<T>(anew: &mut bool, earlier: &mut Option<T>) {
    *anew = true;
    *earlier = None;
}

pub(crate) fn pick(in_use: u32, outputs: usize, bare_ready: bool) -> Pick {
    let both = tables_for(outputs, true);
    if bare_ready && Ledger::fits(in_use, both) {
        return Pick::Bare(both);
    }
    let generation = tables_for(outputs, false);
    if Ledger::fits(in_use, generation) { Pick::Kept(generation) } else { Pick::Full }
}

/// Tracks MVFG descriptor-table slices still referenced by uncompleted GPU lists
/// so the 96-table ring never overwrites live descriptors (`02-larpcity 5b93652c7`, #152).
pub(crate) struct Ledger {
    held: std::collections::VecDeque<(u64, u32)>,
}

impl Default for Ledger {
    fn default() -> Self {
        Self { held: std::collections::VecDeque::with_capacity(TABLES as usize) }
    }
}

impl Ledger {
    pub(crate) fn in_use(&mut self, finished: u64) -> u32 {
        self.held.retain(|&(value, _)| value > finished);
        self.held.iter().map(|&(_, n)| n).sum()
    }

    pub(crate) fn fits(in_use: u32, wanted: u32) -> bool {
        in_use.saturating_add(wanted) <= TABLES
    }

    pub(crate) fn hold(&mut self, value: u64, tables: u32) {
        if tables > 0 {
            self.held.push_back((value, tables));
        }
    }
}

/// Converts a motion-vector multiplier from `source` render grid to `target` grid
/// (`02-larpcity 7a1e06438`, `W15B-3`): MVFG compares A's and B's motion in B's pixels.
fn motion_scale_to_render_grid(scale: [f32; 2], source: [u32; 2], target: [u32; 2]) -> [f32; 2] {
    if source == target {
        return scale;
    }
    [
        scale[0] * target[0] as f32 / source[0].max(1) as f32,
        scale[1] * target[1] as f32 / source[1].max(1) as f32,
    ]
}

/// The constants' 32-bit values (`Constants` in the shader).
const CONSTANTS: u32 = 16;

/// The passes, by the shader's PASS number.
const CLEAR: usize = 0;
const PREP: usize = 1;
const KEYS: usize = 2;
const SCATTER: usize = 3;
const DOWN: usize = 4;
const UP: usize = 5;
const RESOLVE: usize = 6;
const INTERFACE: usize = 7;
const BORDER: usize = 8;
const SCALE_DEPTH: usize = 9;
const PASSES: usize = 10;

// DISPLAY_RESOLUTION_MV changes only the motion grid. MVFG loads depth and motion at the same
// integer coordinates, so map depth to that grid once, before both generation and the history copy.
// Point sampling preserves depth discontinuities. The active rectangle can be smaller than the texture.
const SCALE_DEPTH_SOURCE: &str = r#"
cbuffer Sizes : register(b0) { uint2 grid; uint2 depthSize; };
Texture2D<float> depth : register(t0);
RWTexture2D<float> scaled : register(u0);
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= grid)) return;
    uint2 q = ((2u * id.xy + 1u) * depthSize) / (2u * grid);
    scaled[id.xy] = depth.Load(int3(q, 0));
}
"#;

// The shader's flags.
const F_DEPTH_INVERTED: u32 = 1;
const F_HDR: u32 = 2;
const F_SHOW_B: u32 = 4;

/// The rules turned off for comparing, as the shader's flag bits: `LARP_MVFG_OFF`, names separated by commas
/// (nogap, noedge, noshade, nocore, noboth, nofringe), and `mvflip` for vectors that point the other way.
fn switches() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let Ok(list) = std::env::var("LARP_MVFG_OFF") else { return 0 };
        let mut flags = 0;
        for name in list.split(',').map(str::trim) {
            flags |= match name {
                "nogap" => 8,
                "noedge" => 16,
                "noshade" => 32,
                "nocore" => 64,
                "noboth" => 128,
                "mvflip" => 256,
                "nofringe" => 0x8000_0000,
                _ => 0,
            };
        }
        if flags != 0 {
            tracing::info!(flags = format_args!("{flags:#x}"), "MVFG frame generation: rules off by LARP_MVFG_OFF={list}");
        }
        flags
    })
}

/// `Constants` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    rsz: [u32; 2],
    rsz_a: [u32; 2],
    osz: [u32; 2],
    vscale: [f32; 2],
    vscale_a: [f32; 2],
    t: f32,
    level: u32,
    flags: u32,
    near: f32,
    far: f32,
    pad: u32,
}
const _: () = assert!(size_of::<Constants>() == CONSTANTS as usize * 4);

/// What one generation is given.
pub(crate) struct Frame<'a> {
    /// Our copies of the frame's depth and motion vectors, in the state of a shader's read outside the pixel stage.
    pub depth: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    /// The title's picture, in the same state; and the generated ones' textures, in the state of unordered access.
    /// Each is left as it was.
    pub picture: &'a ID3D12Resource,
    pub outputs: &'a [ID3D12Resource],
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    /// The motion grid and the active depth rectangle, equal unless the vectors are at display resolution.
    pub render: [u32; 2],
    pub depth_size: [u32; 2],
    pub vectors_scale: [f32; 2],
    /// The two plane distances, in the title's order.
    pub planes: [f32; 2],
    pub depth_inverted: bool,
    pub reset: bool,
    /// `picture` is without the interface (`crate::hudless`), restored over generated frames.
    pub bare: bool,
}

/// The root signatures, the pipelines and the heap, made once for the run.
struct Shared {
    root: ID3D12RootSignature,
    depth_root: ID3D12RootSignature,
    pipelines: Vec<ID3D12PipelineState>,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| Shared::new(device)).as_ref().map_err(Clone::clone)
}

const fn ranges(srvs: u32, uavs: u32) -> [D3D12_DESCRIPTOR_RANGE; 2] {
    let srv = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: srvs,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let uav = D3D12_DESCRIPTOR_RANGE {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: uavs,
        OffsetInDescriptorsFromTableStart: srvs,
        ..srv
    };
    [srv, uav]
}

const FRAME_RANGES: [D3D12_DESCRIPTOR_RANGE; 2] = ranges(SRVS, TABLE - SRVS);
static DEPTH_RANGES: [D3D12_DESCRIPTOR_RANGE; 2] = ranges(1, 1);
const DEPTH_TABLE: u32 = DEPTH_RANGES[0].NumDescriptors + DEPTH_RANGES[1].NumDescriptors;
const DEPTH_CONSTANTS: u32 = 4;

fn root_params(ranges: &'static [D3D12_DESCRIPTOR_RANGE; 2], constants: u32) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, constants),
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
    ]
}

fn depth_params() -> [D3D12_ROOT_PARAMETER; 2] {
    root_params(&DEPTH_RANGES, DEPTH_CONSTANTS)
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Shared, String> {
        let depth_root = crate::host::root_signature_from_params(device, &depth_params())
            .map_err(|e| format!("its depth root signature ({e})"))?;
        let params = root_params(&FRAME_RANGES, CONSTANTS);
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
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the description points at the live parameters, ranges and sampler; the blob's bytes are used
        // before it is dropped; plain heap creation and queries.
        let (root, views) = unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).map_err(|e| format!("its root signature ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: (TABLE + DEPTH_TABLE) * TABLES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its heap ({e})"))?;
            (root, views)
        };
        let started = std::time::Instant::now();
        let mut pipelines = Vec::with_capacity(PASSES);
        for pass in 0..PASSES {
            let (source, signature) = if pass == SCALE_DEPTH {
                (SCALE_DEPTH_SOURCE.to_owned(), &depth_root)
            } else {
                (format!("#define PASS {pass}\n{SOURCE}"), &root)
            };
            let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| format!("its pass {pass} did not compile ({e})"))?;
            // SAFETY: the description points at the live code and root signature through the call.
            let pso = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(signature),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("its pass {pass}'s pipeline ({e})"))?;
            pipelines.push(pso);
        }
        tracing::info!(ms = started.elapsed().as_millis() as u64, "MVFG frame generation: {PASSES} passes compiled");
        // SAFETY: plain queries of a live heap and device.
        unsafe {
            Ok(Shared {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                root,
                depth_root,
                pipelines,
                next: AtomicU32::new(0),
            })
        }
    }
}

/// The frame before: our copies of its picture, depth and motion vectors, the part of the latter in use and their
/// scale; `valid` once a generation has copied them.
struct History<T = ID3D12Resource> {
    picture: T,
    inputs: Option<[T; 2]>,
    render: [u32; 2],
    vectors_scale: [f32; 2],
    valid: bool,
    /// Whether `picture` was without the interface (`#152`).
    bare: bool,
}

impl<T> History<T> {
    /// True when blending would mix a HUD-less picture with one containing the HUD.
    fn mixes_pictures(&self, bare: bool) -> bool {
        self.valid && self.bare != bare
    }

    fn recorded(&mut self, render: [u32; 2], vectors_scale: [f32; 2], bare: bool) {
        self.render = render;
        self.vectors_scale = vectors_scale;
        self.valid = true;
        self.bare = bare;
    }

    fn prepare_inputs(
        &mut self,
        [depth, vectors]: [D3D12_RESOURCE_DESC; 2],
        reset: bool,
        bare: bool,
        describe: impl Fn(&T) -> D3D12_RESOURCE_DESC,
        mut make: impl FnMut(&D3D12_RESOURCE_DESC, &str) -> Result<T, String>,
    ) -> Result<(Option<[T; 2]>, bool, bool), String> {
        let mixed = self.mixes_pictures(bare);
        let like = |mut d: D3D12_RESOURCE_DESC| {
            d.Alignment = 0;
            d.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            d
        };
        let fits = |ours: &T, source: D3D12_RESOURCE_DESC| {
            let copy = describe(ours);
            copy.Dimension == source.Dimension
                && copy.Width == source.Width
                && copy.Height == source.Height
                && copy.DepthOrArraySize == source.DepthOrArraySize
                && copy.MipLevels == source.MipLevels
                && copy.Format == source.Format
                && copy.SampleDesc == source.SampleDesc
        };
        let replaced = if self.inputs.as_ref().is_some_and(|[d, v]| fits(d, depth) && fits(v, vectors)) {
            None
        } else {
            self.replace_inputs(
                make(&like(depth), "the depth before")?,
                make(&like(vectors), "the motion vectors before")?,
            )
        };
        Ok((replaced, !self.valid || reset || mixed, mixed))
    }

    fn replace_inputs(&mut self, depth: T, vectors: T) -> Option<[T; 2]> {
        self.valid = false;
        self.inputs.replace([depth, vectors])
    }
}

fn scaled_depth<T>(slot: &OnceLock<T>, make: impl FnOnce() -> Result<T, String>) -> Result<&T, String> {
    if let Some(depth) = slot.get() {
        return Ok(depth);
    }
    let depth = make()?;
    Ok(slot.get_or_init(|| depth))
}

/// A frame generation context: for pictures of one size and format, and inputs of one render size at most.
pub(crate) struct Context {
    size: [u32; 2],
    format: DXGI_FORMAT,
    render: [u32; 2],
    scaled_depth: OnceLock<ID3D12Resource>,
    dilated: ID3D12Resource,
    keys: ID3D12Resource,
    levels: Vec<ID3D12Resource>,
    level_size: Vec<[u32; 2]>,
    history: Mutex<History>,
    base_memory: u64,
}

// SAFETY: D3D12 objects are free-threaded; the history is behind its lock.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

fn heap_default() -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
}

fn make_resource(desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES, what: &str) -> Result<ID3D12Resource, String> {
    let host = crate::host::host().ok_or("no host device")?;
    let heap = heap_default();
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a resource.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) }
        .map_err(|e| format!("{what} could not be made ({e})"))?;
    let made = made.ok_or_else(|| format!("{what} could not be made"))?;
    crate::residency::set_resource(&host.device, &made, crate::residency::Priority::Critical);
    crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &made);
    Ok(made)
}

fn texture_desc(size: [u32; 2], format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    }
}

/// The state our history copies rest in: a shader's read outside the pixel stage, as the inputs.
const HISTORY_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// A format a shader can read a texture of `format` through: depth formats and typeless ones by their data.
fn read_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        other => other,
    }
}

/// A format the generated pictures can be written through (no sRGB storage).
fn write_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match read_format(format) {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

impl Context {
    /// A context for pictures of `size` and `format`, from inputs of `render` at most.
    pub(crate) fn make(size: [u32; 2], format: DXGI_FORMAT, render: [u32; 2]) -> Result<Context, String> {
        let host = crate::host::host().ok_or("no host device")?;
        shared(&host.device)?;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dilated = make_resource(&texture_desc(render, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "the dilated motion")?;
        let elements = u64::from(render[0].max(1)) * u64::from(render[1].max(1));
        let keys_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: elements * 4,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: uav,
            ..Default::default()
        };
        let keys = make_resource(&keys_desc, D3D12_RESOURCE_STATE_COMMON, "the scatter keys")?;
        let mut levels = Vec::with_capacity(LEVELS + 1);
        let mut level_size = Vec::with_capacity(LEVELS + 1);
        let mut s = render;
        for l in 0..=LEVELS {
            if l > 0 {
                s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
            }
            levels.push(make_resource(&texture_desc(s, DXGI_FORMAT_R16G16B16A16_FLOAT, uav), state, "a motion level")?);
            level_size.push(s);
        }
        let picture = make_resource(&texture_desc(size, format, D3D12_RESOURCE_FLAG_NONE), HISTORY_REST, "the picture before")?;
        let memory = 8 * u64::from(render[0]) * u64::from(render[1]) * 2 + elements * 4 + 4 * u64::from(size[0]) * u64::from(size[1]);
        Ok(Context {
            size,
            format,
            render,
            scaled_depth: OnceLock::new(),
            dilated,
            keys,
            levels,
            level_size,
            history: Mutex::new(History {
                picture,
                inputs: None,
                render: [0, 0],
                vectors_scale: [0.0, 0.0],
                valid: false,
                bare: false,
            }),
            base_memory: memory,
        })
    }

    /// Estimated card memory in bytes, including the optional R32_FLOAT texture once allocated.
    pub(crate) fn memory(&self) -> u64 {
        let [w, h] = self.render;
        self.base_memory + if self.scaled_depth.get().is_some() { 4 * u64::from(w) * u64::from(h) } else { 0 }
    }

    /// Records the generation of `f.outputs.len()` frames between the frame before and `f`'s picture on `list`,
    /// at even steps. The caller retires any replaced depth and motion copies with the list.
    pub(crate) fn generate(
        &self,
        list: &ID3D12GraphicsCommandList,
        f: &Frame,
    ) -> Result<Option<[ID3D12Resource; 2]>, String> {
        if f.render.contains(&0) || f.depth_size.contains(&0) {
            return Err(format!(
                "motion {}x{} and depth {}x{} must have non-zero dimensions",
                f.render[0], f.render[1], f.depth_size[0], f.depth_size[1]
            ));
        }
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let shared = shared(device)?;
        if f.size != self.size || f.format != self.format || f.render[0] > self.render[0] || f.render[1] > self.render[1] {
            return Err(format!(
                "the frame ({}x{} format {}, render {}x{}) does not fit the context",
                f.size[0], f.size[1], f.format.0, f.render[0], f.render[1]
            ));
        }
        let count = f.outputs.len().min(MOST as usize);
        if count == 0 {
            return Ok(None);
        }
        let scale_depth = f.depth_size != f.render;
        let depth = if scale_depth {
            scaled_depth(&self.scaled_depth, || {
                let desc = texture_desc(self.render, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
                make_resource(&desc, HISTORY_REST, "the depth at motion resolution")
            })?
        } else {
            f.depth
        };
        let mut history = self.history.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the frame and context keep the resources alive throughout generation.
        let describe = |r: &ID3D12Resource| unsafe { r.GetDesc() };
        let (replaced, show_b, _mixed) = history.prepare_inputs(
            [describe(depth), describe(f.vectors)],
            f.reset,
            f.bare,
            describe,
            |desc, what| make_resource(desc, HISTORY_REST, what),
        )?;
        #[cfg(feature = "diagnostics")]
        if _mixed {
            MIXED_PICTURE_RESETS.fetch_add(1, Relaxed);
        }
        let Some([depth_a, vectors_a]) = history.inputs.as_ref() else {
            return Err("no copies of the frame before".to_owned());
        };
        let mut flags = switches();
        if f.depth_inverted {
            flags |= F_DEPTH_INVERTED;
        }
        // Intentionally only set F_HDR for linear scRGB (FP16): mvfg.hlsl uses
        // F_HDR solely to PQ-encode linear scRGB into perceptual [0..255] space.
        // HDR10 R10G10B10A2_UNORM is already PQ-encoded, so setting F_HDR on PQ
        // would double-PQ-encode every pixel and crush dynamic range to [0..0.28].
        if read_format(f.format) == DXGI_FORMAT_R16G16B16A16_FLOAT {
            flags |= F_HDR;
        }
        if show_b {
            flags |= F_SHOW_B;
        }
        let a_render = if history.valid { history.render } else { f.render };
        let a_scale = if history.valid { history.vectors_scale } else { f.vectors_scale };
        let a_scale = motion_scale_to_render_grid(a_scale, a_render, f.render);
        let base = Constants {
            rsz: f.render,
            rsz_a: a_render,
            osz: f.size,
            vscale: f.vectors_scale,
            vscale_a: a_scale,
            t: 0.5,
            level: 0,
            flags,
            near: f.planes[0],
            far: f.planes[1],
            pad: 0,
        };

        // The tables: one per generated frame, alike but for the output.
        let first = shared.next.fetch_add(count as u32, Relaxed);
        let srv = |resource: &ID3D12Resource, format: DXGI_FORMAT, at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: read_format(format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            // SAFETY: a live resource and a slot of our heap.
            unsafe { device.CreateShaderResourceView(resource, Some(&desc), at) };
        };
        let uav_tex = |resource: &ID3D12Resource, format: DXGI_FORMAT, at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            // SAFETY: a live resource and a slot of our heap.
            unsafe { device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&desc), at) };
        };
        let format_of = |r: &ID3D12Resource| {
            // SAFETY: a live resource.
            unsafe { r.GetDesc() }.Format
        };
        let cpu_at = |slot: u32, at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
        let gpu_at = |slot: u32| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) };
        let mut tables = Vec::with_capacity(count);
        for k in 0..count {
            let slot = first.wrapping_add(k as u32) % TABLES * TABLE;
            let cpu = |at: u32| cpu_at(slot, at);
            srv(&history.picture, f.format, cpu(0));
            srv(f.picture, f.format, cpu(1));
            srv(depth, format_of(depth), cpu(2));
            srv(f.vectors, format_of(f.vectors), cpu(3));
            srv(depth_a, format_of(depth_a), cpu(4));
            srv(vectors_a, format_of(vectors_a), cpu(5));
            uav_tex(&self.dilated, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(6));
            let keys = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: self.render[0].max(1) * self.render[1].max(1),
                        ..Default::default()
                    },
                },
            };
            // SAFETY: a live buffer and a slot of our heap.
            unsafe { device.CreateUnorderedAccessView(&self.keys, None::<&ID3D12Resource>, Some(&keys), cpu(7)) };
            for (l, level) in self.levels.iter().enumerate() {
                uav_tex(level, DXGI_FORMAT_R16G16B16A16_FLOAT, cpu(8 + l as u32));
            }
            uav_tex(&f.outputs[k], write_format(f.format), cpu(15));
            tables.push(gpu_at(slot));
        }

        let groups = |s: [u32; 2]| (s[0].div_ceil(8), s[1].div_ceil(8));
        // SAFETY: an open list; our heap, root signatures and pipelines, live for the run; tables written above;
        // resources that live at least as long as the list.
        unsafe {
            let dispatch = |pass: usize,
                            table: D3D12_GPU_DESCRIPTOR_HANDLE,
                            c: &Constants,
                            size: [u32; 2],
                            written: &ID3D12Resource| {
                list.SetPipelineState(&shared.pipelines[pass]);
                list.SetComputeRoot32BitConstants(0, CONSTANTS, (c as *const Constants).cast(), 0);
                list.SetComputeRootDescriptorTable(1, table);
                let (x, y) = groups(size);
                list.Dispatch(x, y, 1);
                let mut uav = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(written.clone())),
                        }),
                    },
                };
                list.ResourceBarrier(std::slice::from_ref(&uav));
                std::mem::ManuallyDrop::drop(&mut (*uav.Anonymous.UAV).pResource);
            };
            list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
            if scale_depth {
                let slot = TABLES * TABLE + first % TABLES * DEPTH_TABLE;
                let [input, output] = DEPTH_RANGES;
                srv(f.depth, format_of(f.depth), cpu_at(slot, input.OffsetInDescriptorsFromTableStart));
                uav_tex(depth, DXGI_FORMAT_R32_FLOAT, cpu_at(slot, output.OffsetInDescriptorsFromTableStart));
                let sizes = [f.render, f.depth_size];
                let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                list.ResourceBarrier(&[transition(depth, HISTORY_REST, write)]);
                list.SetComputeRootSignature(&shared.depth_root);
                list.SetPipelineState(&shared.pipelines[SCALE_DEPTH]);
                list.SetComputeRoot32BitConstants(0, DEPTH_CONSTANTS, sizes.as_ptr().cast(), 0);
                list.SetComputeRootDescriptorTable(1, gpu_at(slot));
                let (x, y) = groups(f.render);
                list.Dispatch(x, y, 1);
                list.ResourceBarrier(&[transition(depth, write, HISTORY_REST)]);
            }
            list.SetComputeRootSignature(&shared.root);
            if !show_b {
                dispatch(PREP, tables[0], &base, f.render, &self.dilated);
            }
            for (k, &table) in tables.iter().enumerate() {
                let mut c = base;
                c.t = (k + 1) as f32 / (count + 1) as f32;
                if !show_b {
                    dispatch(CLEAR, table, &c, f.render, &self.keys);
                    dispatch(KEYS, table, &c, f.render, &self.keys);
                    dispatch(SCATTER, table, &c, f.render, &self.levels[0]);
                    for l in 0..LEVELS {
                        c.level = l as u32;
                        dispatch(DOWN, table, &c, self.level_size[l + 1], &self.levels[l + 1]);
                    }
                    for l in (0..LEVELS).rev() {
                        c.level = l as u32;
                        dispatch(UP, table, &c, self.level_size[l], &self.levels[l]);
                    }
                    c.level = 0;
                }
                dispatch(RESOLVE, table, &c, f.size, &f.outputs[k]);
            }
            // This frame becomes the frame before.
            let copy = |from: &ID3D12Resource, to: &ID3D12Resource| {
                list.ResourceBarrier(&[
                    transition(from, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    transition(to, HISTORY_REST, D3D12_RESOURCE_STATE_COPY_DEST),
                ]);
                list.CopyResource(to, from);
                list.ResourceBarrier(&[
                    transition(from, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    transition(to, D3D12_RESOURCE_STATE_COPY_DEST, HISTORY_REST),
                ]);
            };
            copy(f.picture, &history.picture);
            copy(depth, depth_a);
            copy(f.vectors, vectors_a);
        }
        history.recorded(f.render, f.vectors_scale, f.bare);
        Ok(replaced)
    }
}

#[cfg(test)]
mod mvfg_history_tests {
    use super::*;
    use std::sync::Arc;

    const GRID: [u32; 2] = [1920, 1080];

    #[test]
    fn display_motion_depth_pass_compiles() {
        let code = crate::host::compile(SCALE_DEPTH_SOURCE, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("the depth pass must compile for cs_5_1");
        assert!(!code.is_empty());
    }

    #[test]
    fn scale_depth_table_covers_only_the_two_written_views() {
        let [sizes, views] = depth_params();
        assert_eq!(sizes.ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(views.ParameterType, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE);
        let (constants, table) = unsafe { (sizes.Anonymous.Constants, views.Anonymous.DescriptorTable) };
        assert_eq!((constants.ShaderRegister, constants.RegisterSpace, constants.Num32BitValues), (0, 0, 4));
        assert_eq!(table.NumDescriptorRanges, 2);
        assert_eq!(DEPTH_TABLE, 2);
    }

    fn inputs(mips: u16) -> [D3D12_RESOURCE_DESC; 2] {
        let mut depth = texture_desc(GRID, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE);
        depth.MipLevels = mips;
        [depth, texture_desc(GRID, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE)]
    }

    fn previous(mips: u16) -> History<Arc<D3D12_RESOURCE_DESC>> {
        History {
            picture: Arc::new(texture_desc(GRID, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE)),
            inputs: Some(inputs(mips).map(Arc::new)),
            render: GRID,
            vectors_scale: [1.0; 2],
            valid: true,
            bare: false,
        }
    }

    #[test]
    fn previous_motion_scale_is_converted_to_current_render_grid() {
        assert_eq!(motion_scale_to_render_grid([1.0, 1.0], [1280, 720], [1920, 1080]), [1.5, 1.5]);
        assert_eq!(motion_scale_to_render_grid([0.5, 2.0], [1280, 720], [2560, 720]), [1.0, 2.0]);
        assert_eq!(motion_scale_to_render_grid([1.5, 1.5], [1920, 1080], [1280, 720]), [1.0, 1.0]);
        assert_eq!(motion_scale_to_render_grid([1.25, 0.5], [1920, 1080], [1920, 1080]), [1.25, 0.5]);
    }

    #[test]
    fn ledger_and_mixed_picture_reset_never_overlap_or_blend_hud_states() {
        let mut ledger = Ledger::default();
        let cap = ledger.held.capacity();
        assert!(cap >= TABLES as usize);
        let mut history: History<Arc<D3D12_RESOURCE_DESC>> = History {
            picture: Arc::new(texture_desc(GRID, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE)),
            inputs: None,
            render: GRID,
            vectors_scale: [1.0; 2],
            valid: false,
            bare: false,
        };
        let (mut anew, mut earlier) = (true, None::<()>);
        let mut next = 0u32;
        let mut pending: Vec<(u64, Vec<u32>)> = Vec::new();
        // Frame 1 takes 3 tables (Kept), frames 2..=16 take 6 each (Bare, total 93),
        // frame 17 falls back to Kept (96, bare->kept resets), frame 18 is Full,
        // frame 19 finishes frame 1 (frees 3 -> 93, Kept, resets after skip),
        // frame 20 finishes frame 2 (frees 6 -> 90, Bare, kept->bare resets),
        // frame 21 finishes frame 3 (frees 6 -> 90, Bare, interpolates).
        let steps: Vec<(bool, u64)> = (0..18)
            .map(|i| (i != 0, 0))
            .chain([(true, 1), (true, 2), (true, 3)])
            .collect();
        let mut resets = Vec::new();
        for (i, (offer_bare, finished)) in steps.into_iter().enumerate() {
            let frame = i as u64 + 1;
            let in_use = ledger.in_use(finished);
            pending.retain(|(v, _)| *v > finished);
            let p = pick(in_use, 3, offer_bare);
            if p == Pick::Full {
                skipped(&mut anew, &mut earlier);
                resets.push(None);
                continue;
            }
            let n = p.tables();
            let taken: Vec<u32> = (0..n).map(|k| (next + k) % TABLES).collect();
            for (v, theirs) in &pending {
                assert!(taken.iter().all(|t| !theirs.contains(t)), "frame {frame} overlapped list {v}");
            }
            next += n;
            let reset = starts_anew(anew, false, earlier.is_some());
            let (_, show_b, _) = history
                .prepare_inputs(inputs(1), reset, p.bare(), |r| **r, |d, _| Ok(Arc::new(*d)))
                .unwrap();
            history.recorded(GRID, [1.0; 2], p.bare());
            (anew, earlier) = (false, Some(()));
            ledger.hold(frame, n);
            pending.push((frame, taken));
            resets.push(Some((p.bare(), show_b)));
        }
        assert_eq!(resets[0], Some((false, true)));
        assert_eq!(resets[1], Some((true, true)), "kept->bare resets history");
        assert!(resets[2..16].iter().all(|&r| r == Some((true, false))));
        assert_eq!(resets[16], Some((false, true)), "bare->kept resets history");
        assert_eq!(resets[17], None, "full ring skips generation");
        assert_eq!(resets[18], Some((false, true)), "first frame after full ring resets");
        assert_eq!(resets[19], Some((true, true)), "kept->bare resets history");
        assert_eq!(resets[20], Some((true, false)));
        assert_eq!(ledger.held.capacity(), cap);
    }

    #[test]
    fn history_prepare_inputs_checks_full_desc_and_retires_replaced_pair() {
        let mut history = previous(2);
        let old = history.inputs.as_ref().unwrap().each_ref().map(Arc::downgrade);
        let (retired, show_b, _) = history
            .prepare_inputs(inputs(1), false, false, |r| **r, |d, _| Ok(Arc::new(*d)))
            .unwrap();
        assert!(retired.is_some() && show_b && !history.valid);
        assert!(old.iter().all(|r| r.upgrade().is_some()));
        drop(retired);
        assert!(old.iter().all(|r| r.upgrade().is_none()));

        let mut history2 = previous(2);
        let old2 = history2.inputs.clone().unwrap();
        let mut allocs = 0;
        let err = history2.prepare_inputs(inputs(1), true, false, |r| **r, |d, _| {
            allocs += 1;
            if allocs == 2 { Err("oom".into()) } else { Ok(Arc::new(*d)) }
        });
        assert!(err.is_err() && history2.valid);
        assert!(history2.inputs.unwrap().iter().zip(&old2).all(|(a, b)| Arc::ptr_eq(a, b)));
    }

    #[test]
    fn scaled_depth_retries_after_failure_and_reuses_success() {
        let slot = OnceLock::new();
        assert!(scaled_depth(&slot, || Err("oom".into())).is_err());
        assert_eq!(scaled_depth(&slot, || Ok(42)), Ok(&42));
        assert_eq!(scaled_depth(&slot, || panic!("already allocated")), Ok(&42));
    }
}

/// Whether [`interface`] can run: its shader compiled (the first call compiles it).
pub(crate) fn interface_ready() -> bool {
    crate::host::host().is_some_and(|host| shared(&host.device).is_ok())
}

/// Records on `list` the title's interface put back over `outputs`, frames generated from its pictures without it:
/// where `picture` (the title's) and `hudless` (the same before the interface was drawn, [`crate::hudless`]) differ,
/// `picture`'s, unmoved, so the interface does not move with the scene. `picture` and `hudless` of `size` and
/// `format`, in the state of a shader's read outside the pixel stage; the outputs in that of unordered access; each
/// left as it was. Err: what failed.
pub(crate) fn interface(
    list: &ID3D12GraphicsCommandList,
    picture: &ID3D12Resource,
    hudless: &ID3D12Resource,
    outputs: &[ID3D12Resource],
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Result<(), String> {
    let host = crate::host::host().ok_or("no host device")?;
    let device = &host.device;
    let shared = shared(device)?;
    // SAFETY: live resources.
    let (a, b) = unsafe { (picture.GetDesc(), hudless.GetDesc()) };
    if (a.Width, a.Height) != (b.Width, b.Height) || read_format(a.Format) != read_format(b.Format) {
        return Err(format!(
            "the picture ({}x{} format {}) and the one without the interface ({}x{} format {}) differ",
            a.Width, a.Height, a.Format.0, b.Width, b.Height, b.Format.0
        ));
    }
    if outputs.is_empty() {
        return Ok(());
    }
    let mut flags = 0;
    if read_format(format) == DXGI_FORMAT_R16G16B16A16_FLOAT {
        flags |= F_HDR;
    }
    let constants = Constants { osz: size, flags, ..Default::default() };
    // One table a frame: t0 the picture, t1 the one without the interface, u9 the frame; the pass reads no other.
    let first = shared.next.fetch_add(outputs.len() as u32, Relaxed);
    let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: read_format(format),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: write_format(format),
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
    };
    let mut tables = Vec::with_capacity(outputs.len());
    for (k, output) in outputs.iter().enumerate() {
        let slot = (first + k as u32) % TABLES * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
        // SAFETY: live resources and slots of our heap.
        unsafe {
            device.CreateShaderResourceView(picture, Some(&srv), cpu(0));
            device.CreateShaderResourceView(hudless, Some(&srv), cpu(1));
            device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&uav), cpu(15));
        }
        tables.push(D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) });
    }
    let emit_output_uavs = |list: &ID3D12GraphicsCommandList| unsafe {
        let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = outputs
            .iter()
            .map(|out| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(out.clone())),
                    }),
                },
            })
            .collect();
        list.ResourceBarrier(&barriers);
        for b in &mut barriers {
            std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
        }
    };
    // SAFETY: an open list; our heap, root signature and pipeline, live for the run; tables written above; the
    // caller's resources live until the list has run.
    unsafe {
        // (the generator's writes to the frames finished before they are read here)
        emit_output_uavs(list);
        list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
        list.SetComputeRootSignature(&shared.root);
        list.SetPipelineState(&shared.pipelines[INTERFACE]);
        list.SetComputeRoot32BitConstants(0, CONSTANTS, (&constants as *const Constants).cast(), 0);
        for table in tables {
            list.SetComputeRootDescriptorTable(1, table);
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        emit_output_uavs(list);
    }
    Ok(())
}

/// Previous real picture held for [`border`] (`30-port-gellhorn 9786974`, GPL-3.0-or-later).
struct Before {
    picture: Option<(ID3D12Resource, [u32; 2], DXGI_FORMAT)>,
    replaced: Vec<ID3D12Resource>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Before {}
static BEFORE: Mutex<Before> = Mutex::new(Before { picture: None, replaced: Vec::new() });

/// Records `PASS == 8` (`BORDER`) edge mending on `output` for FSR/DittoSR generated
/// frames (`30-port-gellhorn 9786974`), eliminating doubled road bands and side-edge
/// ghosting during camera turns, then saves `picture` as next frame's `A`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn border(
    list: &ID3D12GraphicsCommandList,
    picture: &ID3D12Resource,
    vectors: &ID3D12Resource,
    output: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    render: [u32; 2],
    vectors_scale: [f32; 2],
    t: f32,
    fresh: bool,
) -> Result<(), String> {
    let host = crate::host::host().ok_or("no host device")?;
    let device = &host.device;
    let shared = shared(device)?;
    let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
    let had = before.picture.as_ref().is_some_and(|(_, s, f)| *s == size && *f == format);
    if !had {
        let made = make_resource(&texture_desc(size, format, D3D12_RESOURCE_FLAG_NONE), HISTORY_REST, "fg border history")?;
        if let Some((old, ..)) = before.picture.replace((made, size, format)) {
            before.replaced.push(old);
        }
    }
    let a = before.picture.as_ref().map(|(p, ..)| p.clone()).ok_or("no border history")?;
    drop(before);
    if had && !fresh {
        static LOOK: OnceLock<bool> = OnceLock::new();
        let look = *LOOK.get_or_init(|| std::env::var("LARP_FG_LOOK").is_ok_and(|v| !v.is_empty() && v != "0"));
        let flags = switches() | if look { 512 } else { 0 };
        let constants = Constants { rsz: render, osz: size, vscale: vectors_scale, t, flags, ..Default::default() };
        let slot = shared.next.fetch_add(1, Relaxed) % TABLES * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: shared.cpu + ((slot + at) * shared.step) as usize };
        let srv = |resource: &ID3D12Resource, at: u32| {
            // SAFETY: a live resource.
            let fmt = read_format(unsafe { resource.GetDesc() }.Format);
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            // SAFETY: live resource and our heap slot.
            unsafe { device.CreateShaderResourceView(resource, Some(&desc), cpu(at)) };
        };
        srv(&a, 0);
        srv(picture, 1);
        srv(vectors, 3);
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: write_format(format),
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
        };
        // SAFETY: live resource and our heap slot.
        unsafe { device.CreateUnorderedAccessView(output, None::<&ID3D12Resource>, Some(&uav), cpu(15)) };
        let emit_uav = |list: &ID3D12GraphicsCommandList| unsafe {
            let mut b = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(Some(output.clone())),
                    }),
                },
            };
            list.ResourceBarrier(std::slice::from_ref(&b));
            std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.UAV).pResource);
        };
        // SAFETY: open list with live pipeline, heap, and caller/history resources.
        unsafe {
            emit_uav(list);
            list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
            list.SetComputeRootSignature(&shared.root);
            list.SetPipelineState(&shared.pipelines[BORDER]);
            list.SetComputeRoot32BitConstants(0, CONSTANTS, (&constants as *const Constants).cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: shared.gpu + u64::from(slot * shared.step) },
            );
            list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
            emit_uav(list);
        }
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!("frame generation: screen-edge border mending active (PASS 8)");
        }
    }
    // Save current picture as next frame's `A`.
    // SAFETY: open list; live resources in known states.
    unsafe {
        list.ResourceBarrier(&[
            transition(picture, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&a, HISTORY_REST, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.CopyResource(&a, picture);
        list.ResourceBarrier(&[
            transition(picture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            transition(&a, D3D12_RESOURCE_STATE_COPY_DEST, HISTORY_REST),
        ]);
    }
    Ok(())
}
