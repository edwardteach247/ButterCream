//! Static samplers given to NVIDIA's Windows driver in one order in every run.
//!
//! The driver gives each distinct static sampler a place in a table of the
//! device's when a root signature with it is made, first come first served,
//! and a compiled pipeline holds its samplers' places. So does its cached
//! blob (`super::blobs`), and the driver takes the blob in a later run
//! whatever the places are then: the pipeline samples through other samplers,
//! with no error. The pipeline workers' order differs from run to run, so a
//! first start was right and the next ones showed blocky shadows and dark
//! skin (larpcity/larp #1858, #3431; gamingwithhomie/larp #1554, #1607).
//!
//! So the title's 27 static samplers ([`TITLE`]) are made right after the
//! device, in the table's order, and kept ([`prime`]). The places are part of
//! a blob's name ([`places`]): blobs written before this are not read.
//! Only VODKA's own blob names change: the serialized root signatures stay
//! byte for byte the same, so the driver's own shader cache still serves
//! what it holds, and pipelines without static samplers, AMD, Intel and Wine
//! are as before.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};
use windows::core::Interface;

/// Filter, the three address modes, LOD bias (bits), anisotropy, comparison,
/// border, least and greatest LOD (bits).
type Words = [u32; 10];

/// Every static sampler of the title's shaders and of `shaders/replace`
/// (25 from larpcity/larp #1858 + 2 pixel-shader samplers from #3431).
/// Shared single source of truth with `larp_shader::emit::CANONICAL_SAMPLERS`.
const TITLE: [Words; 27] = larp_shader::emit::CANONICAL_SAMPLERS;

/// Part of the name of every blob with static samplers ([`places`]). Bumped
/// when a release must pass over earlier blobs with static samplers on native
/// Windows NVIDIA without touching serialized root signatures or the driver's
/// own shader cache.
const GENERATION: u32 = 1;

/// The samplers made, by place, and their root signatures: kept, so that the
/// driver keeps the places.
struct Made {
    samplers: Vec<Words>,
    /// Number of [`TITLE`] samplers placed in exact order during [`prime`].
    placed: usize,
    _roots: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for Made {}

/// Set by [`prime`] where the order matters (NVIDIA, native Windows).
static MADE: OnceLock<Mutex<Made>> = OnceLock::new();

thread_local! {
    /// Set whenever [`places`] emits a run-specific unlisted sampler tag on this
    /// thread so [`super::manifest::note`] excludes it from `warm-manifest-v1.bin`.
    static RUN_OWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Takes and clears whether the last pipeline described on this thread used an
/// unlisted run-specific static sampler slot (`larpcity` warm manifest).
pub(crate) fn take_run_own() -> bool {
    RUN_OWN.replace(false)
}

/// Host anisotropy for a static sampler (`LARP_ANISOTROPY` raises anisotropic ones).
#[inline]
pub(crate) fn host_anisotropy(filter: u32, level: u32) -> u32 {
    crate::sampler::raised(level, crate::sampler::anisotropic(filter), crate::sampler::anisotropy_floor())
}

/// Clean-room far-tree static sampler mip LOD bias (`W23D-8(c)`).
/// Leaves comparison samplers, point/non-aniso samplers, and default `0.0` bias
/// untouched so canonical PSO blob keys stay identical unless a non-zero bias is active.
#[inline]
#[allow(dead_code)]
pub(crate) fn far_tree_mip_bias(filter: u32, max_anisotropy: u32, comparison: u32, bias: f32) -> f32 {
    let eligible = comparison == 1 && crate::sampler::anisotropic(filter) && max_anisotropy >= 2;
    if eligible && bias.is_finite() && bias != 0.0 {
        bias.clamp(-2.0, 2.0)
    } else {
        0.0
    }
}

/// Encodes any non-zero static sampler `mip_lod_bias` into the PSO blob key so
/// biased static root signatures never collide with unbiased cached blobs (`W23D-8(c)`).
fn mip_bias_key_tag(samplers: &[StaticSampler]) -> Vec<u8> {
    let any_nonzero = samplers.iter().any(|s| s.mip_lod_bias != 0.0);
    if !any_nonzero {
        return Vec::new();
    }
    let mut out = b"mipbias".to_vec();
    for s in samplers {
        out.extend_from_slice(&s.mip_lod_bias.to_bits().to_le_bytes());
    }
    out
}

/// Tag appended to a pipeline blob name when `LARP_ANISOTROPY` changes any of its
/// static samplers so raised blobs stay separate from default blobs. Empty when
/// `floor` is `None` or no sampler in `samplers` changes.
fn raised_tag(samplers: &[StaticSampler], floor: Option<u32>) -> Vec<u8> {
    let changed = samplers.iter().any(|s| {
        crate::sampler::raised(s.max_anisotropy, crate::sampler::anisotropic(s.filter), floor) != s.max_anisotropy
    });
    match floor {
        Some(n) if changed => [b"anisotropy at least".as_slice(), &n.to_le_bytes()].concat(),
        _ => Vec::new(),
    }
}

/// Tag for unified Global Root Signatures carrying all 27 canonical [`TITLE`] samplers.
fn raised_tag_canonical(floor: Option<u32>) -> Vec<u8> {
    let changed = TITLE.iter().any(|w| {
        crate::sampler::raised(w[5], crate::sampler::anisotropic(w[0]), floor) != w[5]
    });
    match floor {
        Some(n) if changed => [b"anisotropy at least".as_slice(), &n.to_le_bytes()].concat(),
        _ => Vec::new(),
    }
}

/// Identity tag for [`super::manifest`] capturing static sampler placement state.
pub(crate) fn identity() -> Vec<u8> {
    let mut out = match MADE.get() {
        None => b"unordered".to_vec(),
        Some(made) => {
            let placed = made.lock().unwrap_or_else(|e| e.into_inner()).placed as u32;
            let mut v = b"title places".to_vec();
            v.extend_from_slice(&GENERATION.to_le_bytes());
            v.extend_from_slice(&placed.to_le_bytes());
            v
        }
    };
    if let Some(n) = crate::sampler::anisotropy_floor() {
        out.extend_from_slice(b"aniso");
        out.extend_from_slice(&n.to_le_bytes());
    }
    out
}

/// Makes the title's samplers in their order. Called right after the device
/// is made, before anything else has a static sampler.
pub(crate) fn prime(device: &ID3D12Device) {
    if !nvidia(device) {
        return;
    }
    if crate::host::on_wine() {
        prime_wine(device);
        return;
    }
    let mut roots = Vec::with_capacity(TITLE.len());
    for w in &TITLE {
        match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(e) => {
                tracing::warn!(error = %e, sampler = ?w, "static samplers: one was refused, pipelines with any are not kept");
                let _ = MADE.set(Mutex::new(Made { samplers: Vec::new(), placed: 0, _roots: roots }));
                return;
            }
        }
    }
    tracing::info!(samplers = roots.len(), "static samplers: made first, in a fixed order (NVIDIA)");
    let _ = MADE.set(Mutex::new(Made { samplers: TITLE.to_vec(), placed: TITLE.len(), _roots: roots }));
}

/// What the name of a blob takes besides its root signature: the places of
/// its samplers. Empty without samplers and where the order does not matter.
/// For a sampler not in [`TITLE`] the place is this run's own, and so is the
/// name: a later run never reads the blob. Call before the root signature is
/// made.
pub(crate) fn places(device: &ID3D12Device, samplers: &[StaticSampler]) -> Vec<u8> {
    if samplers.is_empty() {
        return Vec::new();
    }
    let tag = raised_tag(samplers, crate::sampler::anisotropy_floor());
    let Some(made) = MADE.get() else {
        return tag;
    };
    let mut made = made.lock().unwrap_or_else(|e| e.into_inner());
    let Made { samplers: list, _roots: roots, .. } = &mut *made;
    let mut unlisted_hit = false;
    let mut bytes = places_in(
        list,
        samplers,
        || {
            unlisted_hit = true;
            run()
        },
        |w| match root_with(device, w) {
            Ok(root) => roots.push(root),
            Err(e) => tracing::warn!(error = %e, "static samplers: refused"),
        },
    );
    if unlisted_hit {
        RUN_OWN.set(true);
    }
    bytes.extend_from_slice(&tag);
    bytes.extend_from_slice(&mip_bias_key_tag(samplers));
    bytes
}

/// Sampler-places tag for a unified global root signature carrying all 27
/// canonical [`TITLE`] samplers (`s0..s26, space2`) in exact `prime()` order.
pub(crate) fn canonical_places() -> Vec<u8> {
    let tag = raised_tag_canonical(crate::sampler::anisotropy_floor());
    let Some(made) = MADE.get() else {
        return tag;
    };
    let placed = made.lock().unwrap_or_else(|e| e.into_inner()).placed;
    let mut bytes = if placed < TITLE.len() {
        RUN_OWN.set(true);
        let run_id = run();
        let places: Vec<(u32, Option<u128>)> = (0..TITLE.len() as u32).map(|i| (i, Some(run_id))).collect();
        encode(&places)
    } else {
        let places: Vec<(u32, Option<u128>)> = (0..TITLE.len() as u32).map(|i| (i, None)).collect();
        encode(&places)
    };
    bytes.extend_from_slice(&tag);
    bytes
}

fn places_in(
    made: &mut Vec<Words>,
    samplers: &[StaticSampler],
    mut run: impl FnMut() -> u128,
    mut unlisted: impl FnMut(&Words),
) -> Vec<u8> {
    let mut places = Vec::with_capacity(samplers.len());
    for s in samplers {
        let w = words(s);
        let place = made.iter().position(|m| *m == w).unwrap_or_else(|| {
            tracing::warn!(sampler = ?w, "static samplers: one not in the list, its pipelines are compiled at every start");
            unlisted(&w);
            made.push(w);
            made.len() - 1
        });
        let run_id = (TITLE.get(place) != Some(&w)).then(&mut run);
        places.push((place as u32, run_id));
    }
    encode(&places)
}

fn encode(places: &[(u32, Option<u128>)]) -> Vec<u8> {
    if places.is_empty() {
        return Vec::new();
    }
    let mut name = b"sampler places".to_vec();
    name.extend(GENERATION.to_le_bytes());
    for &(place, run) in places {
        name.extend(place.to_le_bytes());
        if let Some(run) = run {
            name.extend(run.to_le_bytes());
        }
    }
    name
}

fn run() -> u128 {
    static RUN: OnceLock<u128> = OnceLock::new();
    *RUN.get_or_init(|| std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos()) ^ u128::from(std::process::id()) << 96)
}

fn nvidia(device: &ID3D12Device) -> bool {
    // SAFETY: plain calls on live objects.
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| d.VendorId == 0x10de)
    }
}

fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

/// The pipelines [`prime_wine`] made: kept for the process, so that vkd3d-proton
/// keeps the places it gave their samplers (`09-darner 2cda7a35`).
struct WinePrimed {
    _pipelines: Vec<(ID3D12RootSignature, ID3D12PipelineState)>,
}
// SAFETY: D3D12 objects are free-threaded; these are only held.
unsafe impl Send for WinePrimed {}
static WINE_PRIMED: OnceLock<Mutex<WinePrimed>> = OnceLock::new();

/// Under Wine (vkd3d-proton) with NVIDIA: a small compute pipeline that samples
/// through each of the title's samplers ([`TITLE`]), made in canonical order
/// right after the device so `VK_EXT_descriptor_heap` assigns deterministic
/// sampler slots across runs without changing blob names.
fn prime_wine(device: &ID3D12Device) {
    let code = [SAMPLE, COMPARE].map(|source| {
        crate::host::compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .inspect_err(|e| tracing::warn!(error = %e, "static samplers (Wine): the shader that samples through them was not compiled"))
            .ok()
    });
    let mut pipelines = Vec::with_capacity(TITLE.len());
    for w in &TITLE {
        let Some(bytes) = code[usize::from(compares(w))].as_deref() else {
            return;
        };
        let made = sampling_root(device, w).and_then(|root| {
            // SAFETY: `root` and `bytes` live through the call; the description
            // borrows `root` without taking a reference of its own.
            let pso = unsafe {
                device.CreateComputePipelineState::<ID3D12PipelineState>(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                    ..Default::default()
                })
            }?;
            Ok((root, pso))
        });
        match made {
            Ok(pair) => pipelines.push(pair),
            Err(e) => {
                tracing::warn!(error = %e, sampler = ?w, "static samplers (Wine): a pipeline was not made, the rest are left to come");
                break;
            }
        }
    }
    tracing::info!(samplers = pipelines.len(), "static samplers: met first, in a fixed order, through a pipeline each (NVIDIA under Wine)");
    let _ = WINE_PRIMED.set(Mutex::new(WinePrimed { _pipelines: pipelines }));
}

const COMPARE: &str = "Texture2D t : register(t0); SamplerComparisonState s : register(s0);
RWTexture2D<float> o : register(u0);
[numthreads(1, 1, 1)] void main() { o[uint2(0, 0)] = t.SampleCmpLevelZero(s, float2(0.5, 0.5), 0.5); }";

const SAMPLE: &str = "Texture2D t : register(t0); SamplerState s : register(s0);
RWTexture2D<float> o : register(u0);
[numthreads(1, 1, 1)] void main() { o[uint2(0, 0)] = t.SampleLevel(s, float2(0.5, 0.5), 0).x; }";

fn compares(w: &Words) -> bool {
    (w[0] >> 7) & 3 == 1
}

fn sampler_desc(w: &Words) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: host_anisotropy(w[0], w[5]),
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn sampling_root(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = sampler_desc(w);
    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 1,
        },
    ];
    let table = D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 2, pDescriptorRanges: ranges.as_ptr() },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: 1,
        pParameters: &table,
        NumStaticSamplers: 1,
        pStaticSamplers: &sampler,
        ..Default::default()
    };
    // SAFETY: `table`, `ranges`, and `sampler` live through the call; blob is read before release.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// Dedup key ignoring comparison/reduction filter bits (`Filter & 0x7f`) and
/// `ComparisonFunc` so Pascal GPUs never alias comparison samplers with upgraded
/// non-comparison samplers sharing the same `MaxLOD` (clean-room after `DanShag/deVIant`
/// `6a133b8`, GPL-3.0-or-later).
fn sampler_max_lod_key(s: &D3D12_STATIC_SAMPLER_DESC) -> (i32, i32, i32, i32, u32, u32, i32, u32, u32) {
    (
        s.Filter.0 & 0x7f,
        s.AddressU.0,
        s.AddressV.0,
        s.AddressW.0,
        s.MipLODBias.to_bits(),
        s.MaxAnisotropy,
        s.BorderColor.0,
        s.MinLOD.to_bits(),
        s.MaxLOD.to_bits(),
    )
}

/// Steps colliding static samplers' `MaxLOD` by `+1.0` so comparison and non-comparison
/// samplers remain distinct in Pascal's hardware sampler table (fixing CSM C1/C2 blackout
/// on GTX 10-series `SampleCmpLevelZero`). Returns the indices whose `MaxLOD` changed.
pub(crate) fn dedup_static_sampler_max_lod(samplers: &mut [D3D12_STATIC_SAMPLER_DESC]) -> Vec<usize> {
    let mut seen = std::collections::HashSet::with_capacity(samplers.len());
    let mut changed = Vec::new();
    for (idx, s) in samplers.iter_mut().enumerate() {
        let mut stepped = false;
        while !seen.insert(sampler_max_lod_key(s)) {
            if !s.MaxLOD.is_finite() || s.MaxLOD >= 1024.0 {
                break;
            }
            s.MaxLOD += 1.0;
            stepped = true;
        }
        if stepped {
            changed.push(idx);
        }
    }
    changed
}

fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = sampler_desc(w);
    let desc = D3D12_ROOT_SIGNATURE_DESC { NumStaticSamplers: 1, pStaticSamplers: &sampler, ..Default::default() };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// `HPCPLAC2` 6-probe NVIDIA static-sampler drift detector (`FN2-P0.9` #1,
/// `121-cointosser` `sampler_places.rs`).
///
/// Pre-saves `READY = 6` never-executed 27-sampler probe PSO blobs in
/// `<scope>/places.bin`, consumes 1 fresh probe per launch (replenishing back
/// to 6 on clean starts), and bypasses disk PSO blobs (`drifted() == true`) if
/// an injected overlay/mod shifted NVIDIA's internal static-sampler table.
const PLACES_FILE: &str = "places.bin";
const PLACES_TAG: &[u8; 8] = b"HPCPLAC2";
const PLACES_READY: usize = 6;

/// Expected outputs when sampling a 2×2 `R32_FLOAT` texture (`[[0, 1], [1, 1]]`)
/// at `(0.5, 0.0)` through each of the 27 canonical `TITLE` static samplers.
const PROBE_READS: [f32; 27] = [
    0.5, 0.75, 1.0, 0.5, 0.75, 0.75, 0.25, 1.0, 0.5, 0.75, 0.75, 1.0, 0.75, 0.75, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75,
    0.75, 0.25, 0.25, 1.0, 0.5, 0.5, 1.0,
];

/// First 14 canonical static samplers (`0..14`) as scalar `s0..s13, space0`
/// bindings (D3D12 static samplers require `Count = 1` scalar bindings and FXC
/// `cs_5_1` caps distinct sampler bindings at 16 per shader).
const PROBE_LO_HLSL: &str = r#"
Texture2D<float> from : register(t0, space0);
RWStructuredBuffer<float> to : register(u0, space0);
#define EACH_LO(X) X(0) X(1) X(2) X(3) X(5) X(6) X(7) X(9) X(10) X(11) X(12) X(13)
#define THERE(n) SamplerState how##n : register(s##n, space0);
#define READ(n) to[n] = from.SampleLevel(how##n, at, 0);
EACH_LO(THERE)
SamplerComparisonState how4 : register(s4, space0);
SamplerComparisonState how8 : register(s8, space0);
[numthreads(1, 1, 1)]
void main() {
    float2 at = float2(0.5, 0.0);
    EACH_LO(READ)
    to[4] = from.SampleCmpLevelZero(how4, at, 0.5);
    to[8] = from.SampleCmpLevelZero(how8, at, 0.5);
}
"#;

/// Remaining 13 canonical static samplers (`14..27`) as scalar `s0..s12, space1`.
const PROBE_HI_HLSL: &str = r#"
Texture2D<float> from : register(t0, space0);
RWStructuredBuffer<float> to : register(u0, space0);
#define EACH_HI(X) X(14, 0) X(15, 1) X(16, 2) X(17, 3) X(18, 4) X(19, 5) X(20, 6) X(21, 7) X(22, 8) X(23, 9) X(24, 10) X(25, 11) X(26, 12)
#define THERE(n, r) SamplerState how##n : register(s##r, space1);
#define READ(n, r) to[n] = from.SampleLevel(how##n, at, 0);
EACH_HI(THERE)
[numthreads(1, 1, 1)]
void main() {
    float2 at = float2(0.5, 0.0);
    EACH_HI(READ)
}
"#;

static SAMPLER_DRIFTED: AtomicBool = AtomicBool::new(false);
static PROBES_CHECKED: OnceLock<()> = OnceLock::new();

fn parse_sampler_probes(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn sampler_probes_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_sampler_probes(std::env::var("LARP_SAMPLER_PROBES").ok().as_deref()))
}

/// True when the `HPCPLAC2` 6-probe detector observed static-sampler table
/// drift on this launch; `blobs.rs` bypasses on-disk PSO blobs for this run.
pub(crate) fn drifted() -> bool {
    SAMPLER_DRIFTED.load(Ordering::Acquire)
}

type KeptProbe = (u32, Vec<u8>, Vec<u8>);

fn parse_probes(mut file: &[u8]) -> Vec<KeptProbe> {
    let Some(rest) = file.strip_prefix(PLACES_TAG) else {
        return Vec::new();
    };
    file = rest;
    let mut all = Vec::new();
    while let Some((&[a, b, c, d, e, f, g, h], rest)) = file.split_first_chunk::<8>() {
        let len_lo = u32::from_le_bytes([e, f, g, h]) as usize;
        let Some((blob_lo, after_lo)) = rest.split_at_checked(len_lo) else {
            break;
        };
        let Some((&[i, j, k, l], rest_hi)) = after_lo.split_first_chunk::<4>() else {
            break;
        };
        let len_hi = u32::from_le_bytes([i, j, k, l]) as usize;
        let Some((blob_hi, after_hi)) = rest_hi.split_at_checked(len_hi) else {
            break;
        };
        all.push((u32::from_le_bytes([a, b, c, d]), blob_lo.to_vec(), blob_hi.to_vec()));
        file = after_hi;
    }
    all
}

fn encode_probes(all: &[KeptProbe]) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        PLACES_TAG.len() + all.iter().map(|(_, lo, hi)| 12 + lo.len() + hi.len()).sum::<usize>(),
    );
    out.extend_from_slice(PLACES_TAG);
    for (number, blob_lo, blob_hi) in all {
        out.extend_from_slice(&number.to_le_bytes());
        out.extend_from_slice(&(blob_lo.len() as u32).to_le_bytes());
        out.extend_from_slice(blob_lo);
        out.extend_from_slice(&(blob_hi.len() as u32).to_le_bytes());
        out.extend_from_slice(blob_hi);
    }
    out
}

#[cfg(test)]
fn advance_probes(
    file: &[u8],
    ask: &mut dyn FnMut(&KeptProbe) -> Result<Option<usize>, String>,
    make: &mut dyn FnMut(bool) -> Result<KeptProbe, String>,
) -> Result<(usize, Vec<KeptProbe>), String> {
    let (others, mut ready, refill) = split_probe_check(file, ask, make)?;
    for _ in 0..refill {
        ready.push(make(false)?);
    }
    Ok((others, ready))
}

/// Runs the synchronous drift check portion of `HPCPLAC2` and returns
/// `(mismatched_samplers, remaining_ready_probes, async_refill_needed)`:
/// - Warm `places.bin` (1..6 cached probes): validates ONE probe via `ask()`
///   synchronously with **zero** cold `CreateComputePipelineState` on the
///   startup critical path blocking pipeline workers.
/// - Empty `places.bin` (first boot): creates and verifies `make(true)` once
///   synchronously and defers the remaining `PLACES_READY - 1` probes.
/// - Drift (`others > 0`) or exhausted marker (`PLACES_TAG` alone): returns
///   `refill_needed = 0`.
fn split_probe_check(
    file: &[u8],
    ask: &mut dyn FnMut(&KeptProbe) -> Result<Option<usize>, String>,
    make: &mut dyn FnMut(bool) -> Result<KeptProbe, String>,
) -> Result<(usize, Vec<KeptProbe>, usize), String> {
    if file == PLACES_TAG {
        return Ok((TITLE.len(), Vec::new(), 0));
    }
    let mut left = parse_probes(file).into_iter();
    let mut said = None;
    while said.is_none()
        && let Some(one) = left.next()
    {
        said = ask(&one)?;
    }
    let (others, mut ready) = (said.unwrap_or(0), left.collect::<Vec<_>>());
    if others != 0 {
        return Ok((others, ready, 0));
    }
    if said.is_none() && ready.is_empty() {
        ready.push(make(true)?);
    }
    let refill_needed = PLACES_READY.saturating_sub(ready.len());
    Ok((0, ready, refill_needed))
}

fn write_probes_atomic(path: &Path, ready: &[KeptProbe]) {
    let tmp = path.with_extension(format!("bin.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, encode_probes(ready)).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn make_probe_pair(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    bc_lo: &[u8],
    bc_hi: &[u8],
    seq: &mut u32,
    first: bool,
) -> Result<KeptProbe, String> {
    *seq = seq.wrapping_add(1);
    let number = std::time::UNIX_EPOCH
        .elapsed()
        .map_or(*seq, |t| ((t.as_nanos() / 100) as u32).wrapping_add(*seq));
    let triple = build_probe_pair(device, bc_lo, bc_hi, number, &[], &[])?;
    if first {
        let read = run_probe_pair(device, queue, &triple.0, &triple.1, &triple.2)?;
        let n = read
            .iter()
            .zip(&PROBE_READS)
            .filter(|(a, b)| (*a - *b).abs() > 1e-3)
            .count();
        if n > 0 {
            return Err(format!("{n}/{} samplers mismatched on fresh probe", PROBE_READS.len()));
        }
    }
    let get_blob = |pso: &ID3D12PipelineState| -> Result<Vec<u8>, String> {
        // SAFETY: live PSO returning its cached blob.
        unsafe {
            let b = pso.GetCachedBlob().map_err(|e| format!("probe GetCachedBlob: {e}"))?;
            Ok(std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec())
        }
    };
    Ok((number, get_blob(&triple.1)?, get_blob(&triple.2)?))
}

fn probe_root_sig(device: &ID3D12Device, number: u32) -> Result<ID3D12RootSignature, String> {
    let samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = TITLE
        .iter()
        .enumerate()
        .map(|(reg, w)| {
            let mut d = sampler_desc(w);
            if reg < 14 {
                d.ShaderRegister = reg as u32;
                d.RegisterSpace = 0;
            } else {
                d.ShaderRegister = (reg - 14) as u32;
                d.RegisterSpace = 1;
            }
            d.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            d
        })
        .collect();
    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 1,
        },
    ];
    let params = [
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
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 1,
                    RegisterSpace: 2 + (number & 0x3fff_ffff),
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: samplers.len() as u32,
        pStaticSamplers: samplers.as_ptr(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: descriptors live for the duration of the D3D12 calls.
    unsafe {
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &mut blob, None)
            .map_err(|e| format!("serialize probe root sig: {e}"))?;
        let blob = blob.ok_or("serialize probe root sig returned null")?;
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device
            .CreateRootSignature(0, bytes)
            .map_err(|e| format!("create probe root sig: {e}"))
    }
}

fn build_probe_pair(
    device: &ID3D12Device,
    bc_lo: &[u8],
    bc_hi: &[u8],
    number: u32,
    cached_lo: &[u8],
    cached_hi: &[u8],
) -> Result<(ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState), String> {
    let root = probe_root_sig(device, number)?;
    let make_one = |bc: &[u8], cached: &[u8]| -> Result<ID3D12PipelineState, String> {
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bc.as_ptr().cast(),
                BytecodeLength: bc.len(),
            },
            CachedPSO: if cached.is_empty() {
                D3D12_CACHED_PIPELINE_STATE::default()
            } else {
                D3D12_CACHED_PIPELINE_STATE {
                    pCachedBlob: cached.as_ptr().cast(),
                    CachedBlobSizeInBytes: cached.len(),
                }
            },
            ..Default::default()
        };
        // SAFETY: live device, root signature, bytecode, and optional cached blob.
        let res = unsafe { device.CreateComputePipelineState(&desc) }
            .map_err(|e| format!("create probe pso: {e}"));
        unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
        res
    };
    let pso_lo = make_one(bc_lo, cached_lo)?;
    let pso_hi = make_one(bc_hi, cached_hi)?;
    Ok((root, pso_lo, pso_hi))
}

fn run_probe_pair(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    root: &ID3D12RootSignature,
    pso_lo: &ID3D12PipelineState,
    pso_hi: &ID3D12PipelineState,
) -> Result<[f32; 27], String> {
    let heap_props = |ty| D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() };
    let buf_desc = |bytes: u64, flags| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 2,
        Height: 2,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let make_res = |ty, desc: &D3D12_RESOURCE_DESC, state| -> Result<ID3D12Resource, String> {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid D3D12 committed resource description.
        unsafe { device.CreateCommittedResource(&heap_props(ty), D3D12_HEAP_FLAG_NONE, desc, state, None, &mut r) }
            .map_err(|e| format!("probe resource: {e}"))?;
        r.ok_or_else(|| "probe resource null".to_owned())
    };
    let out_bytes = (27 * size_of::<f32>()) as u64;
    let pitch = 256u64; // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
    let tex = make_res(D3D12_HEAP_TYPE_DEFAULT, &tex_desc, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let up = make_res(D3D12_HEAP_TYPE_UPLOAD, &buf_desc(pitch * 2, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let out_buf = make_res(D3D12_HEAP_TYPE_DEFAULT, &buf_desc(out_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
    let back = make_res(D3D12_HEAP_TYPE_READBACK, &buf_desc(out_bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST)?;
    // Upload 2×2 texels: row 0 = [0.0, 1.0], row 1 = [1.0, 1.0].
    unsafe {
        let mut ptr = std::ptr::null_mut();
        up.Map(0, None, Some(&mut ptr)).map_err(|e| format!("map upload: {e}"))?;
        let base = ptr.cast::<u8>();
        std::ptr::write_bytes(base, 0, (pitch * 2) as usize);
        std::ptr::copy_nonoverlapping([0.0f32, 1.0f32].as_ptr().cast::<u8>(), base, 8);
        std::ptr::copy_nonoverlapping([1.0f32, 1.0f32].as_ptr().cast::<u8>(), base.add(pitch as usize), 8);
        up.Unmap(0, None);
    }
    let desc_heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .map_err(|e| format!("probe heap: {e}"))?;
    let inc = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
    let cpu0 = unsafe { desc_heap.GetCPUDescriptorHandleForHeapStart() };
    let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + inc };
    let gpu0 = unsafe { desc_heap.GetGPUDescriptorHandleForHeapStart() };
    unsafe {
        device.CreateShaderResourceView(
            &tex,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_FLOAT,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            }),
            cpu0,
        );
        device.CreateUnorderedAccessView(
            &out_buf,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 27,
                        StructureByteStride: 4,
                        ..Default::default()
                    },
                },
            }),
            cpu1,
        );
    }
    let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }
        .map_err(|e| format!("probe alloc: {e}"))?;
    let list: ID3D12GraphicsCommandList =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, pso_lo) }
            .map_err(|e| format!("probe list: {e}"))?;
    let dst = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let src = D3D12_TEXTURE_COPY_LOCATION {
        pResource: std::mem::ManuallyDrop::new(Some(up.clone())),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    Width: 2,
                    Height: 2,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            },
        },
    };
    let barrier = |res: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    unsafe {
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        let b1 = [barrier(&tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)];
        list.ResourceBarrier(&b1);
        for mut b in b1 {
            std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
            std::mem::ManuallyDrop::drop(&mut b.Anonymous.Transition);
        }
        list.SetDescriptorHeaps(&[Some(desc_heap.clone())]);
        list.SetComputeRootSignature(root);
        list.SetComputeRootDescriptorTable(0, gpu0);
        list.Dispatch(1, 1, 1);
        list.SetPipelineState(pso_hi);
        list.Dispatch(1, 1, 1);
        let b2 = [barrier(&out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)];
        list.ResourceBarrier(&b2);
        for mut b in b2 {
            std::mem::ManuallyDrop::drop(&mut (*b.Anonymous.Transition).pResource);
            std::mem::ManuallyDrop::drop(&mut b.Anonymous.Transition);
        }
        list.CopyBufferRegion(&back, 0, &out_buf, 0, out_bytes);
        let mut dst = dst;
        let mut src = src;
        std::mem::ManuallyDrop::drop(&mut dst.pResource);
        std::mem::ManuallyDrop::drop(&mut src.pResource);
        list.Close().map_err(|e| format!("probe close: {e}"))?;
        let cmd: ID3D12CommandList = list.cast().map_err(|e| format!("probe cast: {e}"))?;
        queue.ExecuteCommandLists(&[Some(cmd)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("probe fence: {e}"))?;
        let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None)
            .map_err(|e| format!("probe event: {e}"))?;
        queue.Signal(&fence, 1).map_err(|e| format!("probe signal: {e}"))?;
        fence.SetEventOnCompletion(1, ev).map_err(|e| format!("probe wait: {e}"))?;
        windows::Win32::System::Threading::WaitForSingleObject(ev, 5_000);
        let _ = windows::Win32::Foundation::CloseHandle(ev);
        let mut ptr = std::ptr::null_mut();
        back.Map(0, None, Some(&mut ptr)).map_err(|e| format!("map back: {e}"))?;
        let mut read = [0.0f32; 27];
        std::ptr::copy_nonoverlapping(ptr.cast::<f32>(), read.as_mut_ptr(), 27);
        back.Unmap(0, None);
        Ok(read)
    }
}

/// Runs the one-shot `HPCPLAC2` 6-probe NVIDIA static-sampler drift check in
/// `scope_dir` (`places.bin`) right before disk PSO blobs are loaded.
/// Safe no-op on Wine, AMD/Intel, when `LARP_SAMPLER_PROBES=0`, or when
/// `LARP_ANISOTROPY` overrides sampler anisotropy.
pub(crate) fn verify_probes_once(device: &ID3D12Device, scope_dir: &Path) {
    if !sampler_probes_enabled()
        || crate::host::on_wine()
        || !nvidia(device)
        || crate::sampler::anisotropy_floor().is_some()
        || MADE.get().is_none()
    {
        return;
    }
    PROBES_CHECKED.get_or_init(|| {
        let total_t0 = std::time::Instant::now();
        let fxc_t0 = std::time::Instant::now();
        let (Ok(bc_lo), Ok(bc_hi)) = (
            crate::host::compile(PROBE_LO_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")),
            crate::host::compile(PROBE_HI_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1")),
        ) else {
            tracing::warn!("static samplers (HPCPLAC2): probe shader compile unavailable; skipping check");
            return;
        };
        let fxc_ms = fxc_t0.elapsed().as_millis() as u64;
        let queue: ID3D12CommandQueue = match unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        } {
            Ok(q) => q,
            Err(e) => {
                tracing::warn!(error = %e, "static samplers (HPCPLAC2): could not create probe queue");
                return;
            }
        };
        let path = scope_dir.join(PLACES_FILE);
        let existing = std::fs::read(&path).unwrap_or_default();
        let wrong = |(root, pso_lo, pso_hi): &(ID3D12RootSignature, ID3D12PipelineState, ID3D12PipelineState)| -> Result<usize, String> {
            let read = run_probe_pair(device, &queue, root, pso_lo, pso_hi)?;
            Ok(read
                .iter()
                .zip(&PROBE_READS)
                .filter(|(a, b)| (*a - *b).abs() > 1e-3)
                .count())
        };
        let mut ask_ms = 0u64;
        let mut ask = |(number, blob_lo, blob_hi): &KeptProbe| {
            let t0 = std::time::Instant::now();
            let res = build_probe_pair(device, &bc_lo, &bc_hi, *number, blob_lo, blob_hi)
                .ok()
                .map(|triple| wrong(&triple))
                .transpose();
            ask_ms = ask_ms.saturating_add(t0.elapsed().as_millis() as u64);
            res
        };
        let mut seq = 0u32;
        let mut make_ms = 0u64;
        let mut make = |first: bool| -> Result<KeptProbe, String> {
            let t0 = std::time::Instant::now();
            let res = make_probe_pair(device, &queue, &bc_lo, &bc_hi, &mut seq, first);
            make_ms = make_ms.saturating_add(t0.elapsed().as_millis() as u64);
            res
        };
        match split_probe_check(&existing, &mut ask, &mut make) {
            Ok((others, ready, refill_needed)) => {
                write_probes_atomic(&path, &ready);
                let total_ms = total_t0.elapsed().as_millis() as u64;
                if others > 0 {
                    SAMPLER_DRIFTED.store(true, Ordering::Release);
                    tracing::warn!(
                        mismatched_samplers = others,
                        probes_remaining = ready.len(),
                        fxc_ms,
                        ask_ms,
                        make_ms,
                        total_ms,
                        "static samplers (HPCPLAC2): NVIDIA sampler table drifted (overlay/mod registered samplers first); bypassing disk PSO blobs for this run (LARP_SAMPLER_PROBES=0 disables)"
                    );
                } else {
                    tracing::info!(
                        mismatched_samplers = 0usize,
                        probes_ready = ready.len(),
                        refill_queued = refill_needed,
                        fxc_ms,
                        ask_ms,
                        make_ms,
                        total_ms,
                        "static samplers (HPCPLAC2): 6-probe NVIDIA sampler-order check passed (LARP_SAMPLER_PROBES=0 disables)"
                    );
                    // Replenish consumed probes off the blocking `PROBES_CHECKED` path so
                    // warm boots never stall pipeline workers on a cold random-space PSO compile.
                    if refill_needed > 0 && !crate::pipeline::exiting() {
                        let dev_bg = device.clone();
                        let mut ready_bg = ready;
                        let path_bg = path;
                        let _ = std::thread::Builder::new()
                            .name("larp-sampler-probe-refill".into())
                            .spawn(move || {
                                // SAFETY: drop priority on current background refill thread.
                                unsafe {
                                    windows::Win32::System::Threading::SetThreadPriority(
                                        windows::Win32::System::Threading::GetCurrentThread(),
                                        windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
                                    )
                                    .ok();
                                }
                                let refill_t0 = std::time::Instant::now();
                                let mut made = 0usize;
                                for _ in 0..refill_needed {
                                    if crate::pipeline::exiting() {
                                        return;
                                    }
                                    match make_probe_pair(&dev_bg, &queue, &bc_lo, &bc_hi, &mut seq, false) {
                                        Ok(probe) => {
                                            ready_bg.push(probe);
                                            made += 1;
                                        }
                                        Err(e) => {
                                            tracing::debug!(error = %e, "static samplers (HPCPLAC2): async probe refill stopped");
                                            break;
                                        }
                                    }
                                }
                                if made > 0 && !crate::pipeline::exiting() {
                                    write_probes_atomic(&path_bg, &ready_bg);
                                    tracing::debug!(
                                        probes_added = made,
                                        probes_ready = ready_bg.len(),
                                        ms = refill_t0.elapsed().as_millis() as u64,
                                        "static samplers (HPCPLAC2): async probe refill complete"
                                    );
                                }
                            });
                    }
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "static samplers (HPCPLAC2): probe check skipped");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampler(w: &Words) -> StaticSampler {
        StaticSampler {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            mip_lod_bias: f32::from_bits(w[4]),
            max_anisotropy: w[5],
            comparison: w[6],
            border: w[7],
            min_lod: f32::from_bits(w[8]),
            max_lod: f32::from_bits(w[9]),
        }
    }

    #[test]
    fn wine_priming_picks_the_comparing_shader_for_exactly_the_comparing_samplers() {
        for w in &TITLE {
            assert_eq!(compares(w), w[6] != 1, "sampler {w:x?}");
        }
        assert_eq!(TITLE.iter().filter(|w| compares(w)).count(), 2);
        assert!(compares(&[0x95, 0, 0, 0, 0, 0, 4, 0, 0, 0]));
        assert!(!compares(&[0x55, 0, 0, 0, 0, 0, 1, 0, 0, 0]));
        assert!(!compares(&[0x115, 0, 0, 0, 0, 0, 1, 0, 0, 0]));
    }

    #[test]
    fn the_titles_samplers_are_distinct() {
        let distinct: std::collections::HashSet<_> = TITLE.iter().collect();
        assert_eq!(distinct.len(), TITLE.len());
    }

    #[test]
    fn places_lookup_encodes_title_and_unlisted_with_generation() {
        use std::cell::Cell;
        let root = b"a serialized root signature".as_slice();
        let named = |places: &[u8]| super::super::blobs::name("compute", &[root, places].concat(), &[b"code"], "");
        let tag = |places: &[u32]| {
            let mut bytes = b"sampler places".to_vec();
            bytes.extend(GENERATION.to_le_bytes());
            places.iter().for_each(|p| bytes.extend(p.to_le_bytes()));
            bytes
        };
        let run_id = 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128;
        let runs = Cell::new(0);
        let run = || {
            runs.set(runs.get() + 1);
            run_id
        };
        let made_now = Cell::new(0);
        let mut made = TITLE.to_vec();

        for (i, w) in TITLE.iter().enumerate() {
            let now = places_in(&mut made, &[sampler(w)], run, |_| made_now.set(made_now.get() + 1));
            assert_eq!(now, tag(&[i as u32]));
        }
        let two = places_in(&mut made, &[sampler(&TITLE[3]), sampler(&TITLE[5])], run, |_| unreachable!());
        assert_eq!(two, tag(&[3, 5]));
        assert_eq!((runs.get(), made_now.get(), made.len()), (0, 0, TITLE.len()));

        let mut other = TITLE[0];
        other[4] = 0.25f32.to_bits();
        let first = places_in(&mut made, &[sampler(&TITLE[2]), sampler(&other)], run, |w| {
            assert_eq!(*w, other);
            made_now.set(made_now.get() + 1);
        });
        let mut own = tag(&[2, TITLE.len() as u32]);
        own.extend(run_id.to_le_bytes());
        assert_eq!(first, own);
        assert_eq!((runs.get(), made_now.get(), made.len(), made[TITLE.len()]), (1, 1, TITLE.len() + 1, other));
        assert!(places_in(&mut made, &[], run, |_| unreachable!()).is_empty());
        assert_eq!(named(&[]), super::super::blobs::name("compute", root, &[b"code"], ""));
    }

    #[test]
    fn raised_anisotropy_names_separate_blobs() {
        let aniso = TITLE.iter().find(|w| crate::sampler::anisotropic(w[0]) && w[5] < 16).unwrap();
        let linear = TITLE.iter().find(|w| !crate::sampler::anisotropic(w[0])).unwrap();
        assert!(raised_tag(&[sampler(aniso)], None).is_empty());
        assert!(raised_tag(&[sampler(linear)], Some(16)).is_empty());
        assert!(!raised_tag(&[sampler(aniso)], Some(16)).is_empty());
        assert!(raised_tag_canonical(None).is_empty());
        assert!(!raised_tag_canonical(Some(16)).is_empty());
    }

    #[test]
    fn comparison_static_sampler_max_lod_key_separates_from_non_comparison() {
        let base = |reg: u32, filter: D3D12_FILTER, cmp: D3D12_COMPARISON_FUNC, max_lod: f32| {
            D3D12_STATIC_SAMPLER_DESC {
                Filter: filter,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MipLODBias: 0.0,
                MaxAnisotropy: 1,
                ComparisonFunc: cmp,
                BorderColor: D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                MinLOD: 0.0,
                MaxLOD: max_lod,
                ShaderRegister: reg,
                RegisterSpace: 0,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            }
        };
        let mut samplers = [
            base(0, D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_COMPARISON_FUNC_NEVER, 12.0),
            base(1, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_COMPARISON_FUNC_NEVER, 12.0),
            base(2, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_COMPARISON_FUNC_NEVER, 12.0),
            base(
                3,
                D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                D3D12_COMPARISON_FUNC_LESS_EQUAL,
                12.0,
            ),
        ];
        let changed = dedup_static_sampler_max_lod(&mut samplers);
        assert_eq!(changed, vec![2, 3]);
        assert_eq!(samplers[0].MaxLOD, 12.0);
        assert_eq!(samplers[1].MaxLOD, 12.0);
        assert_eq!(samplers[2].MaxLOD, 13.0);
        assert_eq!(samplers[3].MaxLOD, 14.0);
        {
            let mut s = sampler(&TITLE[0]);
            s.mip_lod_bias = 0.0;
            assert!(mip_bias_key_tag(&[s]).is_empty());
            assert_eq!(far_tree_mip_bias(0x55, 8, 1, 0.0), 0.0);
            assert_eq!(far_tree_mip_bias(0x55, 8, 1, -0.5), -0.5);
            assert_eq!(far_tree_mip_bias(0x55, 8, 1, -9.0), -2.0);
            assert_eq!(far_tree_mip_bias(0x55, 8, 1, f32::NAN), 0.0);
            assert_eq!(far_tree_mip_bias(0x55, 8, 4, -0.5), 0.0);
            let mut biased = s;
            biased.mip_lod_bias = -0.5;
            let tag = mip_bias_key_tag(&[biased]);
            assert!(tag.starts_with(b"mipbias"));
            assert_ne!(tag, mip_bias_key_tag(&[s]));
        }
        // Comparing filter bits (0x80) and ComparisonFunc must NOT hide a collision.
        let mut colliding_pair = [
            base(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_COMPARISON_FUNC_NEVER, 12.0),
            base(
                1,
                D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
                D3D12_COMPARISON_FUNC_LESS_EQUAL,
                12.0,
            ),
        ];
        assert_eq!(dedup_static_sampler_max_lod(&mut colliding_pair), vec![1]);
        assert_eq!(colliding_pair[0].MaxLOD, 12.0);
        assert_eq!(colliding_pair[1].MaxLOD, 13.0);
    }

    #[test]
    fn hpcplac2_round_trips_rotates_and_flags_drift() {
        assert!(parse_sampler_probes(None));
        assert!(!parse_sampler_probes(Some("0")));

        // Cold start: creates READY = 6 fresh probes and reports 0 drift.
        let mut next_id = 10u32;
        let (others, ready) = advance_probes(
            &[],
            &mut |_| Ok(None),
            &mut |_| {
                next_id += 1;
                Ok((next_id, vec![next_id as u8; 8], vec![(next_id + 100) as u8; 6]))
            },
        )
        .unwrap();
        assert_eq!(others, 0);
        assert_eq!(ready.len(), PLACES_READY);
        let encoded = encode_probes(&ready);
        assert_eq!(parse_probes(&encoded), ready);

        // Clean run: consumes 1 probe (11) and replenishes back to 6.
        let mut asked = Vec::new();
        let (others2, ready2) = advance_probes(
            &encoded,
            &mut |p| {
                asked.push(p.0);
                Ok(Some(0))
            },
            &mut |_| {
                next_id += 1;
                Ok((next_id, vec![next_id as u8; 8], vec![(next_id + 100) as u8; 6]))
            },
        )
        .unwrap();
        assert_eq!(others2, 0);
        assert_eq!(asked, vec![11]);
        assert_eq!(ready2.len(), PLACES_READY);
        assert_eq!(ready2[0].0, 12);

        // Drifted run: consumes 1 probe, reports drift > 0, does NOT replenish.
        let encoded2 = encode_probes(&ready2);
        let (others3, ready3) = advance_probes(
            &encoded2,
            &mut |_| Ok(Some(24)),
            &mut |_| panic!("must not make probes during drift"),
        )
        .unwrap();
        assert_eq!(others3, 24);
        assert_eq!(ready3.len(), PLACES_READY - 1);

        // Exhausted file (`PLACES_TAG` alone) flags full drift.
        let (others4, ready4) = advance_probes(PLACES_TAG, &mut |_| Ok(None), &mut |_| panic!("exhausted")).unwrap();
        assert_eq!(others4, TITLE.len());
        assert!(ready4.is_empty());
    }

    #[test]
    fn split_probe_check_skips_sync_make_on_warm_boot() {
        let mut seed = 10u32;
        let (others0, ready0, refill0) = split_probe_check(
            &[],
            &mut |_| Ok(None),
            &mut |first| {
                assert!(first, "first boot must verify fresh probe synchronously");
                seed += 1;
                Ok((seed, vec![seed as u8; 8], vec![(seed + 100) as u8; 6]))
            },
        )
        .unwrap();
        assert_eq!(others0, 0);
        assert_eq!(ready0.len(), 1);
        assert_eq!(refill0, PLACES_READY - 1);

        let full: Vec<KeptProbe> = (1..=PLACES_READY as u32)
            .map(|id| (id, vec![id as u8; 8], vec![(id + 100) as u8; 6]))
            .collect();
        let encoded = encode_probes(&full);
        let mut asked = Vec::new();
        let (others1, ready1, refill1) = split_probe_check(
            &encoded,
            &mut |p| {
                asked.push(p.0);
                Ok(Some(0))
            },
            &mut |_| panic!("warm boot must not create a cold probe synchronously"),
        )
        .unwrap();
        assert_eq!(others1, 0);
        assert_eq!(asked, vec![1]);
        assert_eq!(ready1.len(), PLACES_READY - 1);
        assert_eq!(ready1[0].0, 2);
        assert_eq!(refill1, 1);

        let (others2, ready2, refill2) = split_probe_check(
            &encoded,
            &mut |_| Ok(Some(2)),
            &mut |_| panic!("drift must not create probes"),
        )
        .unwrap();
        assert_eq!(others2, 2);
        assert_eq!(ready2.len(), PLACES_READY - 1);
        assert_eq!(refill2, 0);
    }

    #[test]
    fn probe_27_hlsl_compiles_with_fxc_cs_5_1() {
        let bc_lo = crate::host::compile(
            PROBE_LO_HLSL,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        );
        let bc_hi = crate::host::compile(
            PROBE_HI_HLSL,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        );
        assert!(bc_lo.is_ok(), "PROBE_LO_HLSL must compile cleanly under cs_5_1: {:?}", bc_lo.err());
        assert!(bc_hi.is_ok(), "PROBE_HI_HLSL must compile cleanly under cs_5_1: {:?}", bc_hi.err());
        assert!(!bc_lo.unwrap().is_empty());
        assert!(!bc_hi.unwrap().is_empty());
    }

    #[test]
    #[ignore = "requires a native Windows NVIDIA D3D12 hardware adapter"]
    fn hpcplac2_hw_probe_executes_and_rotates() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut dev: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.expect("D3D12CreateDevice");
        let device = dev.unwrap();
        prime(&device);
        let bc_lo = crate::host::compile(PROBE_LO_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("compile PROBE_LO_HLSL");
        let bc_hi = crate::host::compile(PROBE_HI_HLSL, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("compile PROBE_HI_HLSL");
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .expect("CreateCommandQueue");
        let (root, pso_lo, pso_hi) =
            build_probe_pair(&device, &bc_lo, &bc_hi, 42, &[], &[]).expect("build_probe_pair");
        let read = run_probe_pair(&device, &queue, &root, &pso_lo, &pso_hi).expect("run_probe_pair");
        eprintln!("read = {read:?}");
        let mut diffs = Vec::new();
        for (i, (&a, &b)) in read.iter().zip(&PROBE_READS).enumerate() {
            if (a - b).abs() > 1e-3 {
                diffs.push((i, a, b));
            }
        }
        assert!(diffs.is_empty(), "PROBE_READS mismatches: {diffs:?}");
        let get_blob = |pso: &ID3D12PipelineState| unsafe {
            let b = pso.GetCachedBlob().expect("GetCachedBlob");
            std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()).to_vec()
        };
        let blob_lo = get_blob(&pso_lo);
        let blob_hi = get_blob(&pso_hi);
        assert!(!blob_lo.is_empty() && !blob_hi.is_empty());
        let (root2, pso_lo2, pso_hi2) =
            build_probe_pair(&device, &bc_lo, &bc_hi, 42, &blob_lo, &blob_hi).expect("build_probe_pair cached");
        let read2 = run_probe_pair(&device, &queue, &root2, &pso_lo2, &pso_hi2).expect("run_probe_pair cached");
        assert_eq!(read, read2);
    }
}
