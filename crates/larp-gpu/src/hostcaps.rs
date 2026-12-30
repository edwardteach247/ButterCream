//! What the host card lacks of the D3D12 features the layer uses, and what the layer does
//! without each: asked once ([`of`]); the facts go in the start's "host GPU" line
//! (`crate::vendor`), then one warning a missing feature ("this card lacks ...: ..."). And
//! `LARP_PRETEND_GPU=pascal`: this PC's card taken for a GeForce GTX 1080 Ti, to run the paths
//! such a card takes on a bigger one.
//!
//! A GTX 1080 Ti (Pascal, 11 GB) on NVIDIA's 555-582 drivers reports: shader model 6.8, waves
//! of 32, binding tier 3, tiled resources tier 3, enhanced barriers, relaxed format casting,
//! 64-bit atomics on typed and heap resources, the depth bounds test, unaligned block textures;
//! and none of: mesh shaders, ray tracing tier 1.1 (1.0 only, the driver's emulation on the
//! shader cores), barycentrics, a pixel program's stencil reference, GPU upload heaps,
//! byte-offset buffer views (`D3D12_OPTIONS22`), resource heap tier 2, DLSS (no tensor cores).
//!
//! `LARP_PRETEND_GPU=pascal` hides those features of this card (and its DLSS and DLSS frame
//! generation), and holds the card budget to [`PASCAL_BUDGET_MB`] (`crate::cardmem`). It
//! cannot imitate the card's speed, or a driver that refuses something this card's accepts.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicI32, AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// `D3D12_FEATURE_D3D12_OPTIONS22` (Agility SDK 1.620+).
const FEATURE_OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_WORK_GRAPHS_TIER_1_0` (`10`) and Agility SDK 1.620+ `D3D12_WORK_GRAPHS_TIER_1_1` (`11`, Mesh Nodes).
#[allow(dead_code)]
pub(crate) const WORK_GRAPHS_TIER_1_0: i32 = D3D12_WORK_GRAPHS_TIER_1_0.0;
pub(crate) const WORK_GRAPHS_TIER_1_1: i32 = 11;
static MAX_1D_DISPATCH_SIZE: AtomicU32 = AtomicU32::new(65_535);
static MAX_1D_DISPATCH_MESH_SIZE: AtomicU32 = AtomicU32::new(65_535);
static SER_ACTUALLY_REORDERS: AtomicBool = AtomicBool::new(false);
static SHADER_MODEL: AtomicI32 = AtomicI32::new(0);
static BARYCENTRICS: AtomicI8 = AtomicI8::new(-1);
static MESH_SHADERS: AtomicI8 = AtomicI8::new(-1);
static BINDING_TIER3: AtomicI8 = AtomicI8::new(-1);

/// Hardware `SV_Barycentrics` support once [`of`] has queried the device (`None` before init).
#[inline]
pub(crate) fn barycentrics_if_known() -> Option<bool> {
    match BARYCENTRICS.load(Ordering::Relaxed) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Hardware mesh-shader (`D3D12_MESH_SHADER_TIER_1+`) support once [`of`] has queried the
/// device (`None` before init). Used by `poolheap.rs` (`S-09` Bucket 3 gate) so modern
/// `<= 10 GiB` mesh/RT cards cap alias slabs to `64 MiB` while legacy non-mesh `8 GB` cards
/// (Pascal `GTX 1080`) stay on `128 MiB`.
#[inline]
pub(crate) fn mesh_shaders_if_known() -> Option<bool> {
    match MESH_SHADERS.load(Ordering::Acquire) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Hardware `D3D12_RESOURCE_BINDING_TIER_3` support once [`of`] has queried the device (`None` before init).
#[inline]
pub(crate) fn binding_tier3_if_known() -> Option<bool> {
    match BINDING_TIER3.load(Ordering::Acquire) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Hardware `D3D12_OPTIONS22.Max1DDispatchSize` (default 65,535; up to 16,777,215+
/// on Agility 1.620 + modern GPUs when `LARP_MAX_1D_DISPATCH != 0`).
#[inline]
pub(crate) fn max_1d_dispatch_size() -> u32 {
    MAX_1D_DISPATCH_SIZE.load(Ordering::Relaxed)
}

#[allow(dead_code)]
#[inline]
pub(crate) fn max_1d_dispatch_mesh_size() -> u32 {
    MAX_1D_DISPATCH_MESH_SIZE.load(Ordering::Relaxed)
}

#[allow(dead_code)]
#[inline]
pub(crate) fn ser_actually_reorders() -> bool {
    SER_ACTUALLY_REORDERS.load(Ordering::Relaxed)
}

/// Highest supported D3D shader model (`0x66` = 6.6, `0x69` = 6.9, `0x6a` = 6.10).
#[inline]
pub(crate) fn shader_model() -> i32 {
    SHADER_MODEL.load(Ordering::Acquire)
}

/// The budget the system gives an 11 GB card (the share a 16 GB card shows, 93 %).
pub(crate) const PASCAL_BUDGET_MB: u64 = 10_496;

/// `LARP_PRETEND_GPU`'s value as a pretend card: only Pascal is known.
fn pretend_of(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("pascal" | "1080ti" | "gtx1080ti")
    )
}

/// Whether `LARP_PRETEND_GPU=pascal` is on; said once.
pub(crate) fn pretend_pascal() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let given = std::env::var("LARP_PRETEND_GPU").ok();
        let on = pretend_of(given.as_deref());
        if on {
            tracing::warn!(
                "LARP_PRETEND_GPU=pascal: this card is taken for a GeForce GTX 1080 Ti: no mesh shaders, no ray tracing \
                 tier 1.1, no barycentrics, no stencil reference output, no GPU upload heaps, no byte-offset views, \
                 resource heap tier 1, no DLSS, a card budget of at most {PASCAL_BUDGET_MB} MB. Not its speed"
            );
        } else if given.as_deref().is_some_and(|v| !v.trim().is_empty()) {
            tracing::warn!(
                value = given.as_deref().unwrap_or(""),
                "LARP_PRETEND_GPU: not a card the layer can imitate (pascal); ignored"
            );
        }
        on
    })
}

/// Whether allocations may use CPU-mapped VRAM. Hiding it for an A/B run
/// leaves the card's shader, ray tracing and descriptor capabilities intact.
pub(crate) fn cpu_visible_vram_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = std::env::var_os("LARP_CPU_VISIBLE_VRAM").is_none_or(|value| value != "0");
        if !enabled {
            crate::nvapi::note_status("disabled by LARP_CPU_VISIBLE_VRAM=0");
            tracing::info!("card memory the CPU maps: disabled by LARP_CPU_VISIBLE_VRAM=0");
        }
        enabled
    })
}

/// `SFI0` feature bits of a DXIL container the layer checks against the card.
const SFI0_STENCIL_REF: u64 = 0x200;
const SFI0_BARYCENTRICS: u64 = 0x2_0000;
const SFI0_NATIVE_16BIT: u64 = 0x4_0000;
const SFI0_RAYTRACING_1_1: u64 = 0x10_0000;

/// What the layer asks of the card, as the card reports it (less what
/// `LARP_PRETEND_GPU` hides).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Caps {
    /// The highest shader model (`D3D_SHADER_MODEL`, 0x66: 6.6).
    pub(crate) shader_model: i32,
    /// Mesh shaders at shader model 6.6 (translated mesh shaders need both).
    pub(crate) mesh: bool,
    /// `D3D12_RAYTRACING_TIER` (10: 1.0, 11: 1.1).
    pub(crate) rt_tier: i32,
    pub(crate) barycentrics: bool,
    pub(crate) stencil_ref: bool,
    pub(crate) upload_heaps: bool,
    /// `D3D12_RESOURCE_HEAP_TIER` (1 or 2).
    pub(crate) heap_tier: i32,
    /// The narrowest and widest wave (`WaveLaneCountMin`, `WaveLaneCountMax`).
    pub(crate) waves: (u32, u32),
    /// 64-bit integers in shaders.
    pub(crate) int64: bool,
    /// Resource binding tier 3: heaps indexed from shaders.
    pub(crate) binding_tier3: bool,
    /// Wave operations.
    pub(crate) wave_ops: bool,
    /// Typed unordered-access loads of the additional formats.
    pub(crate) typed_uav_loads: bool,
    /// SM 6.2+ native 16-bit shader ops (`half` / `i16`).
    pub(crate) native_16bit: bool,
    /// `D3D12_RENDER_PASS_TIER` (0: emulated, 1: native writes, 2: native reads+writes).
    pub(crate) render_passes_tier: i32,
    /// `D3D12_WORK_GRAPHS_TIER` (0: unsupported, 10: tier 1.0).
    pub(crate) work_graphs_tier: i32,
    /// `D3D12_OPTIONS22.Max1DDispatchSize` (at least 65,535).
    pub(crate) max_1d_dispatch_size: u32,
    /// `D3D12_OPTIONS22.Max1DDispatchMeshSize` (at least 65,535).
    pub(crate) max_1d_dispatch_mesh_size: u32,
    /// `D3D12_OPTIONS22.ShaderExecutionReorderingActuallyReorders`.
    pub(crate) ser_actually_reorders: bool,
}

impl Caps {
    /// Everything the layer uses (the card `pretend` hides from).
    #[cfg(test)]
    fn full() -> Caps {
        Caps {
            shader_model: D3D_SHADER_MODEL_6_8.0,
            mesh: true,
            rt_tier: D3D12_RAYTRACING_TIER_1_1.0,
            barycentrics: true,
            stencil_ref: true,
            upload_heaps: true,
            heap_tier: 2,
            waves: (32, 32),
            int64: true,
            binding_tier3: true,
            wave_ops: true,
            typed_uav_loads: true,
            native_16bit: true,
            render_passes_tier: 0,
            work_graphs_tier: 0,
            max_1d_dispatch_size: 65_535,
            max_1d_dispatch_mesh_size: 65_535,
            ser_actually_reorders: false,
        }
    }

    /// The same with what a GTX 1080 Ti lacks taken away.
    fn into_pascal(self) -> Caps {
        Caps {
            shader_model: self.shader_model.min(D3D_SHADER_MODEL_6_8.0),
            mesh: false,
            rt_tier: self.rt_tier.min(D3D12_RAYTRACING_TIER_1_0.0),
            barycentrics: false,
            stencil_ref: false,
            upload_heaps: false,
            heap_tier: 1,
            native_16bit: false,
            work_graphs_tier: 0,
            max_1d_dispatch_size: 65_535,
            max_1d_dispatch_mesh_size: 65_535,
            ser_actually_reorders: false,
            ..self
        }
    }

    /// Why a program whose container declares the `SFI0` bits `features` cannot run on this
    /// card; `None` when it can, as far as the layer checks.
    pub(crate) fn lacks(&self, features: u64) -> Option<&'static str> {
        if features & SFI0_RAYTRACING_1_1 != 0 && self.rt_tier < D3D12_RAYTRACING_TIER_1_1.0 {
            return Some(
                "its program traces rays (inline ray queries), which need ray tracing tier 1.1",
            );
        }
        if features & SFI0_BARYCENTRICS != 0 && !self.barycentrics {
            return Some(
                "its program reads barycentrics (SV_Barycentrics), which the host GPU lacks",
            );
        }
        if features & SFI0_STENCIL_REF != 0 && !self.stencil_ref {
            return Some(
                "its program writes the stencil reference (SV_StencilRef), which the host GPU lacks",
            );
        }
        if features & SFI0_NATIVE_16BIT != 0 && !self.native_16bit {
            return Some(
                "its program uses SM 6.2 native 16-bit shader ops, which the host GPU lacks",
            );
        }
        None
    }

    /// The features every translated program uses that the device lacks: a card without
    /// one refuses every pipeline whose program uses it (the driver answers `E_INVALIDARG`).
    pub(crate) fn missing(&self) -> Vec<&'static str> {
        [
            (self.shader_model >= D3D_SHADER_MODEL_6_6.0, "shader model 6.6"),
            (self.binding_tier3, "resource binding tier 3 (heaps indexed from shaders)"),
            (self.int64, "64-bit integer shader operations"),
            (self.wave_ops, "wave operations"),
            (self.typed_uav_loads, "typed unordered-access loads of additional formats"),
        ]
        .into_iter()
        .filter(|(has, _)| !has)
        .map(|(_, what)| what)
        .collect()
    }

    fn query(device: &ID3D12Device) -> Caps {
        fn ask<T: Default>(device: &ID3D12Device, feature: D3D12_FEATURE, mut data: T) -> T {
            // SAFETY: a feature structure of the asked kind and its size, into a local.
            let asked = unsafe {
                device.CheckFeatureSupport(feature, (&raw mut data).cast(), size_of::<T>() as u32)
            };
            if asked.is_ok() { data } else { T::default() }
        }
        let shader_model = [
            D3D_SHADER_MODEL(0x6a), // SM 6.10 (Triangle Position Fetch)
            D3D_SHADER_MODEL(0x69), // SM 6.9 (DXR 1.2 SER)
            D3D_SHADER_MODEL_6_8,
            D3D_SHADER_MODEL_6_7,
            D3D_SHADER_MODEL_6_6,
        ]
        .into_iter()
        .map(|m| {
            ask(
                device,
                D3D12_FEATURE_SHADER_MODEL,
                D3D12_FEATURE_DATA_SHADER_MODEL {
                    HighestShaderModel: m,
                },
            )
        })
        .map(|m| m.HighestShaderModel.0)
        .find(|&m| m != 0)
        .unwrap_or(0);
        let o = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS,
            D3D12_FEATURE_DATA_D3D12_OPTIONS::default(),
        );
        let o1 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS1,
            D3D12_FEATURE_DATA_D3D12_OPTIONS1::default(),
        );
        let o3 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS3,
            D3D12_FEATURE_DATA_D3D12_OPTIONS3::default(),
        );
        let o4 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS4,
            D3D12_FEATURE_DATA_D3D12_OPTIONS4::default(),
        );
        let o5 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS5,
            D3D12_FEATURE_DATA_D3D12_OPTIONS5::default(),
        );
        let o7 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS7,
            D3D12_FEATURE_DATA_D3D12_OPTIONS7::default(),
        );
        let o16 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS16,
            D3D12_FEATURE_DATA_D3D12_OPTIONS16::default(),
        );
        let o21 = ask(
            device,
            D3D12_FEATURE_D3D12_OPTIONS21,
            D3D12_FEATURE_DATA_D3D12_OPTIONS21::default(),
        );
        // `D3D12_FEATURE_DATA_D3D12_OPTIONS22`:
        // [0] BOOL ShaderExecutionReorderingActuallyReorders,
        // [1] BOOL CreateByteOffsetViewsSupported,
        // [2] UINT Max1DDispatchSize,
        // [3] UINT Max1DDispatchMeshSize.
        let mut o22 = [0u32; 4];
        let o22_ok = unsafe {
            device.CheckFeatureSupport(FEATURE_OPTIONS22, o22.as_mut_ptr().cast(), size_of_val(&o22) as u32)
        }
        .is_ok();
        let max_1d_dispatch_size = if o22_ok { o22[2].max(65_535) } else { 65_535 };
        let max_1d_dispatch_mesh_size = if o22_ok { o22[3].max(65_535) } else { 65_535 };
        let ser_actually_reorders = o22_ok && o22[0] != 0;
        Caps {
            shader_model,
            mesh: o7.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && shader_model >= D3D_SHADER_MODEL_6_6.0,
            rt_tier: o5.RaytracingTier.0,
            barycentrics: o3.BarycentricsSupported.as_bool(),
            stencil_ref: o.PSSpecifiedStencilRefSupported.as_bool(),
            upload_heaps: o16.GPUUploadHeapSupported.as_bool(),
            heap_tier: o.ResourceHeapTier.0,
            waves: (o1.WaveLaneCountMin, o1.WaveLaneCountMax),
            int64: o1.Int64ShaderOps.as_bool(),
            binding_tier3: o.ResourceBindingTier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0,
            wave_ops: o1.WaveOps.as_bool(),
            typed_uav_loads: o.TypedUAVLoadAdditionalFormats.as_bool(),
            native_16bit: o4.Native16BitShaderOpsSupported.as_bool(),
            render_passes_tier: o5.RenderPassesTier.0,
            work_graphs_tier: o21.WorkGraphsTier.0,
            max_1d_dispatch_size,
            max_1d_dispatch_mesh_size,
            ser_actually_reorders,
        }
    }

    /// Computes the automatic [`crate::legacy::LegacyCompat`] wall flags for this adapter.
    #[cfg(test)]
    pub(crate) fn legacy_compat(
        &self,
        bary_mode: crate::legacy::LegacyBaryMode,
    ) -> crate::legacy::LegacyCompat {
        self.legacy_compat_with_nan(bary_mode, false)
    }

    pub(crate) fn legacy_compat_with_nan(
        &self,
        bary_mode: crate::legacy::LegacyBaryMode,
        nan_scrub: bool,
    ) -> crate::legacy::LegacyCompat {
        let sm66_ok = self.missing().is_empty();
        crate::legacy::LegacyCompat {
            mesh_emul: !self.mesh && sm66_ok,
            bary_compat: !self.barycentrics && sm66_ok,
            no_rt_miss: self.rt_tier < D3D12_RAYTRACING_TIER_1_1.0 && sm66_ok,
            no_native_16bit: !self.native_16bit && sm66_ok,
            bary_mode,
            nan_scrub,
        }
    }

    /// A warning for each feature the card lacks; the facts are in the start's "host GPU"
    /// line (`crate::vendor::at_device`), which calls this.
    pub(crate) fn warn_missing(&self) {
        let missing = self.missing();
        if !missing.is_empty() {
            tracing::error!(
                ?missing,
                "host card: lacks what the translated programs use; every pipeline whose program uses it is refused \
                 (update the graphics driver: a newer one may add it)"
            );
        }
        let lacks: [(bool, &str); 5] = [
            (
                self.mesh,
                if self.missing().is_empty() {
                    "mesh shaders: automatic LegacyCompat wall enabled (MeshCorner + SoA CS fallback)"
                } else {
                    "mesh shaders: every mesh draw is dropped, most of the world is not drawn (adapter below SM 6.6 minimum)"
                },
            ),
            (
                self.rt_tier >= D3D12_RAYTRACING_TIER_1_1.0,
                "ray tracing tier 1.1: host ray tracing is off, the programs that trace rays are not run",
            ),
            (
                self.barycentrics,
                if self.missing().is_empty() {
                    "barycentrics: automatic LegacyCompat fallback enabled (Fast constant 1/3 or LARP_LEGACY_BARY=exact)"
                } else {
                    "barycentrics: pixel programs that read them are not run"
                },
            ),
            (
                self.stencil_ref,
                "a pixel program's stencil reference: programs that write it are not run",
            ),
            (
                self.upload_heaps,
                "GPU upload heaps (Resizable BAR): scratch memory is in the PC's memory, read over the bus",
            ),
        ];
        for (_, what) in lacks.iter().filter(|(has, _)| !has) {
            tracing::warn!("this card lacks {what}");
        }
    }
}

/// The card's features, asked once of the first device given (the host's).
pub(crate) fn of(device: &ID3D12Device) -> &'static Caps {
    static CAPS: OnceLock<Caps> = OnceLock::new();
    CAPS.get_or_init(|| {
        let caps = Caps::query(device);
        let caps = if pretend_pascal() { caps.into_pascal() } else { caps };
        let disable_1d = std::env::var("LARP_MAX_1D_DISPATCH")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        let eff_1d = if disable_1d { 65_535 } else { caps.max_1d_dispatch_size };
        let eff_mesh_1d = if disable_1d { 65_535 } else { caps.max_1d_dispatch_mesh_size };
        MAX_1D_DISPATCH_SIZE.store(eff_1d, Ordering::Relaxed);
        MAX_1D_DISPATCH_MESH_SIZE.store(eff_mesh_1d, Ordering::Relaxed);
        SER_ACTUALLY_REORDERS.store(caps.ser_actually_reorders, Ordering::Relaxed);
        BINDING_TIER3.store(i8::from(caps.binding_tier3), Ordering::Release);
        SHADER_MODEL.store(caps.shader_model, Ordering::Release);
        BARYCENTRICS.store(i8::from(caps.barycentrics), Ordering::Relaxed);
        MESH_SHADERS.store(i8::from(caps.mesh), Ordering::Release);
        let legacy = caps.legacy_compat_with_nan(
            crate::legacy::env_bary_mode(),
            crate::legacy::env_nan_scrub(),
        );
        crate::legacy::install(legacy);
        // Live `#29` fix: only arm default-ON `LARP_HALF_PAIRS` when the host GPU actually
        // supports `SV_Barycentrics` (eliminates all 1,257 VS+PS 0x80070057 refusals on
        // GTX 1080 / RDNA 1 / Polaris with zero change on RTX 20–50 / RDNA 2–4 / Arc).
        larp_shader::emit::hpairs::set_host_pairing_ready(caps.barycentrics);
        larp_shader::emit::set_host_work_graphs_tier(caps.work_graphs_tier);
        tracing::info!(
            max_1d_dispatch_size = eff_1d,
            max_1d_dispatch_mesh_size = eff_mesh_1d,
            ser_actually_reorders = caps.ser_actually_reorders,
            work_graphs_tier = caps.work_graphs_tier,
            work_graphs_mesh_nodes = caps.work_graphs_tier >= WORK_GRAPHS_TIER_1_1,
            shader_model = format_args!("{:#x}", caps.shader_model),
            "hostcaps: D3D12_OPTIONS21/22 wired (LARP_MAX_1D_DISPATCH=0 disables extended 1D dispatch)"
        );
        caps
    })
}

/// The `SFI0` feature bits of DXIL container `dxil` (0 where it has none).
pub(crate) fn features(dxil: &[u8]) -> u64 {
    larp_shader::Container::parse(dxil)
        .ok()
        .and_then(|c| {
            c.part(larp_shader::FourCC::SFI0)
                .and_then(|p| p.data.get(..8)?.try_into().ok())
        })
        .map_or(0, u64::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_with_everything_misses_nothing() {
        let all = Caps::full();
        assert!(all.missing().is_empty());
        assert!(all.clone().into_pascal().missing().is_empty(), "a GTX 1080 Ti has them all");
        let old = Caps { shader_model: D3D_SHADER_MODEL_6_5.0, int64: false, ..all };
        assert_eq!(old.missing(), ["shader model 6.6", "64-bit integer shader operations"]);
    }

    #[test]
    fn pretend_values() {
        assert!(pretend_of(Some("pascal")));
        assert!(pretend_of(Some(" GTX1080Ti ")));
        assert!(!pretend_of(Some("turing")));
        assert!(!pretend_of(None));
    }

    #[test]
    fn pascal_lacks_what_it_should() {
        let p = Caps {
            shader_model: 0x69,
            work_graphs_tier: WORK_GRAPHS_TIER_1_1,
            ..Caps::full()
        }
        .into_pascal();
        assert!(!p.mesh && !p.barycentrics && !p.stencil_ref && !p.upload_heaps);
        assert_eq!(p.rt_tier, D3D12_RAYTRACING_TIER_1_0.0);
        assert_eq!(p.heap_tier, 1);
        assert_eq!(p.work_graphs_tier, 0);
        assert_eq!(p.shader_model, D3D_SHADER_MODEL_6_8.0);
        // A card without ray tracing keeps none.
        let none = Caps {
            rt_tier: 0,
            ..Caps::full()
        }
        .into_pascal();
        assert_eq!(none.rt_tier, 0);
    }

    #[test]
    fn programs_refused_by_their_features() {
        let full = Caps::full();
        let pascal = Caps::full().into_pascal();
        for bits in [SFI0_RAYTRACING_1_1, SFI0_BARYCENTRICS, SFI0_STENCIL_REF] {
            assert_eq!(full.lacks(bits), None);
            assert!(pascal.lacks(bits | 0x1).is_some(), "{bits:#x}");
        }
        // Wave ops, int64, 64-bit atomics, heap indexing: a GTX 1080 Ti has them.
        assert_eq!(
            pascal.lacks(0x4000 | 0x8000 | 0x40_0000 | 0x1000_0000 | 0x200_0000 | 0x400_0000),
            None
        );
    }

    #[test]
    fn legacy_compat_six_gpu_matrix() {
        use crate::legacy::{LegacyBaryMode, LegacyCompat};

        // 1. RTX 5090 (modern native fast path — mask MUST stay 0x00 even if Exact env is set)
        let rtx5090 = Caps::full();
        assert_eq!(rtx5090.legacy_compat(LegacyBaryMode::Fast).mask(), 0x00);
        assert_eq!(rtx5090.legacy_compat(LegacyBaryMode::Exact).mask(), 0x00);

        // 2. GTX 1080 (Pascal: mesh=false, bary=false, rt=1.0, f16=false)
        let gtx1080 = Caps::full().into_pascal();
        let p_fast = gtx1080.legacy_compat(LegacyBaryMode::Fast);
        assert_eq!(
            p_fast,
            LegacyCompat {
                mesh_emul: true,
                bary_compat: true,
                no_rt_miss: true,
                no_native_16bit: true,
                bary_mode: LegacyBaryMode::Fast,
                nan_scrub: false,
            }
        );
        assert_eq!(p_fast.mask(), 0x0f);
        assert_eq!(gtx1080.legacy_compat(LegacyBaryMode::Exact).mask(), 0x1f);
        assert_eq!(gtx1080.legacy_compat_with_nan(LegacyBaryMode::Fast, true).mask(), 0x2f);
        assert_eq!(rtx5090.legacy_compat_with_nan(LegacyBaryMode::Exact, true).mask(), 0x00);

        // 3. GTX 1660 (Turing non-RTX: keeps native mesh + bary + f16, only NO_RT_MISS)
        let gtx1660 = Caps {
            rt_tier: D3D12_RAYTRACING_TIER_1_0.0,
            ..Caps::full()
        };
        let g16 = gtx1660.legacy_compat(LegacyBaryMode::Fast);
        assert_eq!(
            g16,
            LegacyCompat {
                mesh_emul: false,
                bary_compat: false,
                no_rt_miss: true,
                no_native_16bit: false,
                bary_mode: LegacyBaryMode::Fast,
                nan_scrub: false,
            }
        );
        assert_eq!(g16.mask(), 0x04);

        // 4. RX 5700 XT (RDNA 1: mesh=false, bary=false, rt=0, f16=true)
        let rx5700xt = Caps {
            mesh: false,
            barycentrics: false,
            rt_tier: 0,
            native_16bit: true,
            ..Caps::full()
        };
        let rdna1 = rx5700xt.legacy_compat(LegacyBaryMode::Fast);
        assert_eq!(
            rdna1,
            LegacyCompat {
                mesh_emul: true,
                bary_compat: true,
                no_rt_miss: true,
                no_native_16bit: false,
                bary_mode: LegacyBaryMode::Fast,
                nan_scrub: false,
            }
        );
        assert_eq!(rdna1.mask(), 0x07);

        // 5. RX 580 (Polaris: mesh=false, bary=false, rt=0, f16=false)
        let rx580 = Caps {
            native_16bit: false,
            ..rx5700xt
        };
        assert_eq!(rx580.legacy_compat(LegacyBaryMode::Fast).mask(), 0x0f);

        // 6. < SM 6.6 (Kepler / Maxwell: missing required SM 6.6 -> rejected cleanly, mask 0x00)
        let pre_sm66 = Caps {
            shader_model: D3D_SHADER_MODEL_6_5.0,
            ..gtx1080
        };
        let old = pre_sm66.legacy_compat(LegacyBaryMode::Exact);
        assert!(!old.mesh_emul && !old.bary_compat && !old.no_rt_miss && !old.no_native_16bit);
        assert_eq!(old.mask(), 0x00);
    }
}
