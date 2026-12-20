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

use std::sync::{Mutex, OnceLock};

use larp_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};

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
}
