//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A view
//!   table (CBV/SRV/UAV) is the byte offset of its list in
//!   `t<`[`SLOT_TABLES`]`>` times 8 (below); a sampler table is the byte
//!   offset of its first descriptor in its heap, the descriptor index times
//!   16 (the console's descriptor size). The code adds offsets in the
//!   console's units (32 bytes a view descriptor, 16 a sampler). The heap
//!   bases of dynamic resources are 0 and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`. The root signature needs
//!   `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//!   - A view descriptor loaded through a root parameter of type `Table` is
//!     the view at the heap slot the host wrote in dword (address / 32) of
//!     the raw buffer `t<`[`SLOT_TABLES`]`>` in [`ROOT_CBV_SPACE`] (listed
//!     in [`HostShader::root_srvs`]): the stage's lists of host view slots,
//!     one per view table.
//!   - A table's constant view is no descriptor of its own: the dword of
//!     its list says where its constants lie, in the raw view of the title
//!     memory the card reads in place ([`heap_view_slot`], by offset:
//!     [`CONSTANTS_IN_HEAP`]) or at the start of a raw view the host made
//!     for them, and the scalar loads of the console code read raw bytes
//!     there.
//!   - A sampler descriptor through a table, and any descriptor through the
//!     heap itself (root types `ResourceHeap`, `SamplerHeap`: an index the
//!     program computes), is at the index the console address gives: the
//!     host heaps keep the title's order for the title's own slots. A
//!     computed view index is clamped to [`view_title_limit`], the null
//!     slot that ends the title's slots in the host heap.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling: an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch**. The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

pub(crate) mod abi;
mod alike;
pub mod amd;
mod bitcode;
/// Typed buffer accesses run on the host GPU (normalized codes, d16 data).
#[cfg(test)]
mod buffer_tests;
/// The wave-wide retry of SCC joined behind a per-lane skip, by thread-group size.
#[cfg(test)]
mod widen_tests;
pub(crate) mod by_hash;
pub use by_hash::{RR_RAW, RrRaw, code_key, no_vignette, no_vignette_mode, rr_raw, rules_for};
pub mod cascade_tiles;
pub(crate) mod bvh_lift;
pub mod sites;
mod container;
mod counted;
mod diffuse_guard;
pub(crate) mod dxc_opt;
mod exchanges;
mod f16native;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod fp16_probe;
pub mod hdr_join;
#[cfg(any(feature = "host", all(test, windows)))]
pub mod host;
pub mod hpairs;
mod interphigh;
mod join;
mod lamp_profiles;
pub mod legacy;
mod lds;
mod levers;
mod local_visibility;
mod lower;
#[path = "lower/tables.rs"]
pub(crate) mod tables;
mod made;
mod mesh_bounds;
pub mod mesh_link;
mod meshexact;
mod origins;
mod own_bits;
mod postfx;
pub use postfx::{Strips, postfx_grid_enabled, postfx_strips_for, with_postfx_strips};
mod rect;
pub mod rect_vs;
pub mod replay;
mod sampler;
mod shader;
mod store_provenance;
pub use store_provenance::{StoreKind, StoreProvenance};
pub(crate) mod target_ir;
mod threading;
pub(crate) mod tile_balance;
mod unseen_old;
pub use unseen_old::{same_loads, trim_guards};
pub mod validator;
mod waterfall;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use abi::{AbiStage0Stats, stage0_stats as abi_stage0_stats};
pub use tables::{
    DirectBindingManifest, DirectBindingStats, DirectBindingSummary, direct_binding_stats,
};
pub use amd::separate_texture_size_handles;
pub use bitcode::opt::{
    b2_blackwell_stage0_stats, flm3_stage0_stats, opt_stage0_stats, scene_opt_enabled,
    wavec_ir_stage0_stats,
};
pub use bitcode::opt::sample_grad_bias::applied_count as road_sample_grad_bias_applied;
pub use bitcode::opt::ser_hint::{
    NATIVE_COMPUTE_FOLDS, NativeComputeFold, NativeFoldKind, SER_HINT_ONLY, SER_HINT_PLANS,
    SerHintKind, SerHintLowerReport, SerHintPlan, SerHintSite, native_compute_fold_for,
    ser_hint_plan_for, ser_hint_stage0_stats,
};
pub use lower::intel_wave_none_applied;

/// Backend-agnostic target GPU capability descriptor governing pure-Rust Mid-IR lowering
/// (`NS3-5.1` Wave 2: folds `shaders/replace/intel/`, `shaders/replace/6_9/`, and
/// `shaders/native/` into `larp-shader` instead of build-time `dxc.exe` shader copies).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetCaps {
    /// Target DXIL shader model minor version (`6..=10`).
    pub sm_minor: u32,
    /// Maximum host wave size (`32` or `64`).
    pub max_wave: u32,
    /// Whether the host runs 32-lane waves by default.
    pub uses_wave32: bool,
    /// Whether native 16-bit FP16 lowering is verified on this host.
    pub native_16bit: bool,
    /// Host DXR ray-tracing tier (`0`, `11`, `12`).
    pub rt_tier: u32,
    /// Intel Arc `Wave=NONE` Group64 lowering (`LARP_INTEL_WAVE_NONE`).
    pub intel_wave_none_group64: bool,
    /// Hard guardrail: DXR 1.2 SER is strictly hint-only (`dx::MaybeReorderThread` with
    /// `HitObject::MakeNop()`, NEVER `HitObject::TraceRay` / `Invoke`).
    pub ser_hint_only: bool,
    /// Whether DXR 1.2 SER coherence hints are active (`lib_6_9` target).
    pub ser_reorders: bool,
    /// True only when emitting a DXR 1.2 `lib_6_9` RayGen shader (never true for `cs_6_6`/`cs_6_10`).
    pub ser_raygen_target: bool,
}

impl TargetCaps {
    /// Captures the active host capability configuration from `larp-shader` globals.
    pub fn from_host() -> Self {
        Self {
            sm_minor: lower::target_shader_model() & 0xF,
            max_wave: lower::host_max_wave(),
            uses_wave32: lower::host_uses_wave32(),
            native_16bit: lower::host_native_16bit_verified(),
            rt_tier: lower::host_rt_tier().max(0) as u32,
            intel_wave_none_group64: lower::host_intel_wave_none(),
            ser_hint_only: SER_HINT_ONLY,
            ser_reorders: lower::host_supports_dxr12(),
            ser_raygen_target: false,
        }
    }

    /// Preset for Intel Arc Windows `Wave=NONE` Group64 lowering (`-171.7k` LOC `intel/`).
    pub const fn intel_arc_wave_none() -> Self {
        Self {
            sm_minor: 6,
            max_wave: 32,
            uses_wave32: true,
            native_16bit: true,
            rt_tier: 11,
            intel_wave_none_group64: true,
            ser_hint_only: SER_HINT_ONLY,
            ser_reorders: false,
            ser_raygen_target: false,
        }
    }

    /// Preset for DXR 1.2 hint-only SER lowering (`-5.1k` LOC `6_9/`, `SER_HINT_ONLY = true`).
    pub const fn dxr12_ser_hint_only() -> Self {
        Self {
            sm_minor: 9,
            max_wave: 32,
            uses_wave32: true,
            native_16bit: true,
            rt_tier: 12,
            intel_wave_none_group64: false,
            ser_hint_only: SER_HINT_ONLY,
            ser_reorders: true,
            ser_raygen_target: true,
        }
    }
}
pub use bvh_lift::{LiftStatsSnapshot as BvhLiftStats, lift_stats as bvh_lift_stats};
pub use by_hash::{
    glass_rays, glass_rays_refused, reflection_program, reflection_quality,
    reflection_quality_refused,
};
pub use dxc_opt::{
    active as dxc_opt_active, dll_fingerprint as dxc_opt_fingerprint, enabled as dxc_opt_enabled,
    finalize_stats as dxc_finalize_stats, stats as dxc_opt_stats,
};
pub use lower::{
    SAMPLER_DATA_SLOT, SAMPLER_DATA_SPACE, sampler_as_data_refusals, sampler_as_data_resolved,
};
pub use sampler::{CANONICAL_SAMPLERS, MIP_LOD_BIAS_MAX, MIP_LOD_BIAS_MIN, StaticSampler, lod_bias};

/// A static sampler's filter as a comparison sampler: replaces the reduction bits
/// (`0x180`) with comparison (`0x80`) instead of ORing (which turned min `0x100` into
/// max `0x180`; `47-clancy-larp` `f5989a2`, after `framepace`, W11D-7b).
pub fn comparison_filter(filter: u32) -> u32 {
    (filter & !0x180) | 0x80
}
pub use lower::{
    USER_TABLE_WORD, direct_alone, direct_buffers, direct_buffers_srv, direct_cbv, direct_views,
    exchange_pair_enabled, f16_carry_free,
    flag_gates_lowered, global_gfx_rs_enabled, global_root_sig_enabled, hdr_clamp_on,
    heap_nonuniform_programs, host_amd, host_amd_windows, host_float_bits, host_max_wave,
    host_native_16bit, host_native_16bit_verified, host_native16,
    host_native_amd, host_nvidia, host_rdna2, host_rt_tier, host_shader_model, host_supports_dxr12,
    host_supports_sm610, host_supports_work_graphs, host_ultra_gi_reflections, host_uses_wave32,
    host_work_graphs_tier, moves_user_data, nan_guard_on, packed_t252_enabled,
    pingpong_exchange_enabled, ps_keep_waterfall_enabled, raw_store_i16_enabled, root_views,
    rv_free_begin, rv_free_end, rv_note_lowered, set_host_amd, set_host_max_wave,
    set_host_native_16bit, set_host_native16, set_host_nvidia, set_host_rdna2, set_host_rdna4, set_host_rt_tier,
    set_host_shader_model, set_host_ultra_gi_reflections, set_host_work_graphs_tier,
    set_ps_keep_waterfall_default, shader_specialize, take_list_reads, target_shader_model,
    user_data_dense, user_data_layout, user_data_layout_in, user_table_words, user_words_cap,
    with_console_layout, with_space0_samplers,
};
pub use rect::rect_list_gs;
pub use shader::{
    BYTES_IN_HEAP, BYTES_PLACE, CONSTANTS_IN_HEAP, CONSTANTS_REACH, DirectPlan, DirectSource,
    GLOBAL_SAMPLER_SPACE, IN_HEAP_UNITS, MAX_DIRECT_SLOTS, MEMORY_FAULTS, MEMORY_PAGES,
    PS_USER_DATA_REG, ROOT_CBV_SPACE, SAMPLER_SPACE, SHIFT_MASK, SHIFT_STRUCTURE,
    SLOT_DIRECT_BASE, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_STRIDES_COUNT,
    SLOT_TABLES, SLOT_TABLES_PS, TABLE_SHIFT_SHIFT, TABLE_SLOT_MASK, TABLE_STRUCTURE,
    USER_DATA_SPACE, USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_REFLECTIONS,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, USER_ZERO, VIEW_CONSTANT, REFLECTION_FRAME,
    REFLECTION_LAYER_SIZE, REFLECTION_OPAQUE_SIZE, REFLECTION_RATES, VIEW_INTEGER,
    VIEW_SHIFT_MASK, VIEW_SHIFT_SHIFT, VIEW_SIGNED, VIEW_STRIDE_BITS, VIEW_STRUCTURE,
    VIRTUAL_VIEWS_MAX, direct_plan, heap_view_slot, indirection_table_enabled,
    indirection_view_slot, is_direct_constant_slot, set_indirection_table, set_view_heap_limit,
    set_view_title_limit, view_heap_limit, view_title_limit,
};
pub use shader::{LOOP_REPORT_ENTRIES, loop_report_read, loop_report_slot};
pub use meshexact::{MeshExact, mesh_exact, mesh_exact_setting, summary as mesh_exact_summary};
pub use f16native::{
    F16Native, f16_native, f16_native_live, f16_native_setting,
    program_lines as f16_native_programs, summary as f16_native_summary,
};
pub use interphigh::{
    InterpHigh, interp_high_half, interp_high_half_setting, summary as interp_high_half_summary,
};
pub use shader::{MESH_REPORT_BUCKETS, MESH_REPORT_DWORDS, mesh_report_cell, mesh_report_slot};

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `LARP_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`larp-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("LARP_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Whether a lane stopped by the iteration limit ([`loop_limit`]) says so:
/// with the `diagnostics` feature and `LARP_LOOP_REPORT` set (not `0`),
/// the back edge that stops it stores the program's hash and the loop
/// header's console offset into the host's report buffer
/// ([`loop_report_slot`], `shader::Shader::report_loop`), and the host says
/// each loop once (`larp-gpu`'s `loopreport`). So one run names every
/// program whose loop ends at the limit and not by its own test: a
/// translation that does not end (a value two host waves do not share), or
/// a count read from data the host has not got. The store changes the
/// translation, so the switch is part of the shader cache's key
/// ([`crate::SWITCHES`]); a pixel program with it writes a view, which the
/// card may run without early depth tests.
pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("LARP_LOOP_REPORT").is_some_and(|v| v != "0")
    })
}

/// Whether this process runs under Wine (ntdll exports `wine_get_version`), for
/// switches whose defaults were measured on native Windows only.
pub fn on_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(|| {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // SAFETY: plain lookups in ntdll, always loaded.
            unsafe {
                let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                !ntdll.is_null()
                    && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
            }
        }
        #[cfg(not(windows))]
        {
            false
        }
    })
}

/// AMD's PCI vendor id.
const AMD: u32 = 0x1002;
/// Intel's PCI vendor id.
const INTEL: u32 = 0x8086;

/// The host GPU's PCI vendor id (`0x1002` AMD, `0x10DE` NVIDIA, `0x8086` Intel; `0` unknown),
/// set by `larp-gpu` when the host device is created, before the first translation.
static HOST_VENDOR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_INTEL_WINDOWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the host is an Intel GPU on native Windows (not Wine/vkd3d-proton), gating
/// `51-larp-battlemage` IGC workarounds & optimizations (WD-2/3/4/6) with 0 NVIDIA/AMD change.
pub fn host_intel_windows() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_INTEL_WINDOWS.get() {
        return on;
    }
    host_vendor() == INTEL && !on_wine()
}

pub use lower::{
    amd_nonuniform_vgpr_marked, sm66_direct_heap_ops, step_bias_applied, wave_scans_lowered,
};

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_WAVE_SCANS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_DIRECT_SM66_BINDLESS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Parses an explicit boolean environment switch (`1`/`on`/`true`/`yes` or
/// `0`/`off`/`false`/`no`), returning `None` when unset or unrecognized.
pub(super) fn switch_word(value: Option<&str>) -> Option<bool> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// `LARP_SHADER_NONUNIFORM_HELPER` (`09-darner` `f5456b63`, `#1118`, `WL2-D2`
/// `113-build-z3r0 abd1fd2`/`6731d44`, GPL-3.0-or-later): whether a pixel program's
/// heap handle whose descriptor address comes from a first-lane/lane read that helper
/// lanes take their own value of (`lower::Lower::helper_reads_own`) is emitted with
/// `NonUniformResourceIndex`. Extended VGPR/load/phi/`wavePrefixOp` provenance is
/// strictly gated on `host_amd()` ([`nonuniform_helper_extended_on`], `0` NVIDIA DXIL
/// digest change). Defaults to ON on AMD GPUs and OFF on NVIDIA/Intel; `1`/`0` overrides.
pub fn nonuniform_helper_on() -> bool {
    #[cfg(test)]
    if let Some(on) = lower::TEST_NONUNIFORM_HELPER.get() {
        return on;
    }
    static EXPLICIT: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        std::env::var("LARP_SHADER_NONUNIFORM_HELPER")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .map(|v| v != "0")
    });
    explicit.unwrap_or_else(host_amd)
}

/// Strictly `host_amd()`-gated extended VGPR/load/phi/`wavePrefixOp` helper-lane
/// provenance (`WL2-D2`, `113-build-z3r0 abd1fd2`/`6731d44`, GPL-3.0-or-later).
/// Always `false` when `!host_amd()` so NVIDIA/Intel shader digests cannot change.
pub(crate) fn nonuniform_helper_extended_on() -> bool {
    host_amd() && nonuniform_helper_on()
}

/// `LARP_WAVE_SCANS` (`WL2-D3`, adapted from `103-pinacolada 22f8937` / `mandy d18ad6757`,
/// GPL-3.0-or-later): replace post-divergent-loop LDS `scan_blocks` reductions/scans
/// with `group_sync` + native Wave32 intrinsic prefix scans (`wavePrefixOp`/`waveActiveOp`)
/// when `subgroup_size == 32`. Defaults to ON on NVIDIA Wave32 (`host_nvidia() && host_uses_wave32()`);
/// `1`/`0` overrides explicitly for `shader_ab ~b` evaluation.
pub fn wave_scans() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WAVE_SCANS.get() {
        return on;
    }
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let explicit = *ASKED.get_or_init(|| {
        switch_word(std::env::var("LARP_WAVE_SCANS").ok().as_deref())
    });
    explicit.unwrap_or_else(|| host_nvidia() && host_uses_wave32())
}

/// `LARP_DIRECT_SM66_BINDLESS` (`FN2-SHD.4`): emit direct SM 6.6
/// `ResourceDescriptorHeap[idx]` / `SamplerDescriptorHeap[idx]` (`dx.op.createHandleFromHeap`)
/// and cross-vendor promoted root CBVs through the pure [`target_ir::TargetEmitter`] seam,
/// bypassing `SLOT_TABLES` (`t252`) and `IndirectionTable` indirection loads.
/// Default OFF until paired with `FN2-GFX.3`'s live 1:1 root-signature flip.
pub fn direct_sm66_bindless() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DIRECT_SM66_BINDLESS.get() {
        return on;
    }
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ASKED
        .get_or_init(|| switch_word(std::env::var("LARP_DIRECT_SM66_BINDLESS").ok().as_deref()))
        .unwrap_or(false)
}

/// `LARP_EARLY_DEPTH_RECOVER` (`12-funk-larp 0ea0850e`, W9D-9): strict DXIL
/// `ForceEarlyDepthStencil` recovery for provably clean pixel shaders. Default ON; `=0` disables.
pub fn early_depth_recover_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_EARLY_DEPTH_RECOVER").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// `LARP_SKIP_GATES` / `RAVANA_SKIP_GATES` (`46-ravana ce508937`, W9D-7a): hoist
/// heavy pure select cones in non-pixel stages behind `if (WaveActiveAnyTrue(cond))`.
/// Default ON; `=0` disables.
pub fn skip_gates_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LARP_SKIP_GATES")
            .ok()
            .or_else(|| std::env::var("RAVANA_SKIP_GATES").ok());
        !matches!(v.as_deref().map(str::trim), Some("0" | "false" | "off" | "no"))
    })
}

/// `LARP_LDS_WAVE_FENCE` / `RAVANA_LDS_WAVE_FENCE` (`46-ravana b39e2c89`, W9D-7b):
/// emit non-syncing TGSM fences (`dx.op.barrier(80, 8)`) before intra-wave unordered
/// LDS hazards on single-PC-wave compute shaders. Default ON; `=0` disables.
pub fn lds_wave_fence_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LARP_LDS_WAVE_FENCE")
            .ok()
            .or_else(|| std::env::var("RAVANA_LDS_WAVE_FENCE").ok());
        !matches!(v.as_deref().map(str::trim), Some("0" | "false" | "off" | "no"))
    })
}

/// `LARP_SHADER_SIGNS` (`55-larp-lite bf51c70f`, W9D-10): exact backward-liveness
/// elimination of unneeded `FMax`/`FMin` `±0.0` sign-fixup selects. Default ON; `=0` disables.
pub fn shader_signs_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_SHADER_SIGNS").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Tells the translator the host GPU's PCI vendor id, for vendor-default switches.
pub fn set_host_vendor(id: u32) {
    HOST_VENDOR.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// The host GPU's PCI vendor id (`0x1002` AMD, `0x10DE` NVIDIA, `0x8086` Intel; `0` unknown).
pub(crate) fn host_vendor() -> u32 {
    HOST_VENDOR.load(std::sync::atomic::Ordering::Relaxed)
}

/// Default for a switch targeting AMD's Windows D3D12 compiler: explicit override, else
/// ON on AMD under native Windows, OFF elsewhere (including under Wine/vkd3d-proton).
fn amd_default(asked: Option<bool>, vendor: u32, wine: bool) -> bool {
    asked.unwrap_or(vendor == AMD && !wine)
}

/// `LARP_HEAP_FIRST_LANE`: on AMD under Windows, wrap non-constant uniform
/// pixel heap indices in `waveReadLaneFirst.i32` (`05-larp-dilih`, default ON on AMD Windows).
pub fn heap_first_lane() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let asked = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_HEAP_FIRST_LANE").ok().and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" => Some(true),
                "0" | "off" | "false" => Some(false),
                _ => None,
            }
        })
    });
    amd_default(asked, HOST_VENDOR.load(std::sync::atomic::Ordering::Relaxed), on_wine())
}

/// `LARP_REPEATED_TESTS`: AMD RDNA 3/3.5 jump threading (`Module::thread()`,
/// `17-revive` / `JAXE 735b23a`). Default ON on AMD (`host_amd()`), OFF elsewhere.
pub fn repeated_tests_enabled() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let asked = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_REPEATED_TESTS").ok().and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" => Some(true),
                "0" | "off" | "false" => Some(false),
                _ => None,
            }
        })
    });
    asked.unwrap_or_else(host_amd)
}

/// `LARP_JOIN_EDGES`: empty edge blocks are left out on the 64 classified light-gather
/// programs ([`bitcode::Module::skip_empty_edges`], ported from `JAXE` / `cool_fox`
/// `1e316adbe`). Default ON on native Windows, OFF under Wine; `0` / `1` override.
pub fn join_edges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_JOIN_EDGES").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => !on_wine(),
    })
}

/// `LARP_SMEM_VEC`: emit up to 4-dword `rawBufferLoad` directly when lowering
/// `s_buffer_load_dwordx2..x16` (`05-larp-dilih` `#354`, default ON; `0` disables).
pub(crate) fn smem_vec() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SMEM_VEC").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
        })
    })
}

/// `LARP_EXCHANGE_OPT`: dedicated per-site LDS slots for loop split-wave64 exchanges +
/// CFG trailing-barrier pruning (`05-larp-dilih` `#355`, default ON; `0` disables).
pub(crate) fn exchange_opt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_EXCHANGE_OPT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false")
        })
    })
}

/// `LARP_W32_BARRIER_OPT` (default ON on Wave32 hosts; `0`/`off`/`false`/`no` disables):
/// Wave32 lowering-level same-constant `ds_write*` WAW barrier coalescing and hardened
/// `lane_uniform` first-lane read elision (`14-minixs` / `larpcity/larp` #772).
/// Always `false` on Wave64 hosts.
pub fn w32_barrier_opt() -> bool {
    if !host_uses_wave32() {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_W32_BARRIER_OPT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// `LARP_SELECTIVE_SKIPS` (default ON; `0`/`off`/`false`/`no` disables):
/// strips only the `s_cbranch_execz` skips and early-outs whose guarded region actually
/// contains a cross-lane / LDS blocker (`ir::without_skips_for`), keeping unrelated
/// per-lane skips intact (`14-minixs`).
pub fn selective_skips_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_SELECTIVE_SKIPS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// `LARP_LOOP_FOLD` (also accepts `JAXE_LOOP_FOLD`): fold loop iteration-limit checks into
/// a dominating natural loop exit instead of branching to `abort_block` (`04-jaxe` `251ce4f`).
/// Default `all` (every program with a dominating natural exit, unlocking dynamic mesh counts
/// and cutting VGPR pressure across compute/graphics loops); `lights` restricts to the 32
/// `Gather_Classified_*` shaders; `0` / `off` disables.
fn loop_fold_asked() -> u8 {
    static ASKED: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let val = std::env::var("LARP_LOOP_FOLD")
            .ok()
            .or_else(|| std::env::var("JAXE_LOOP_FOLD").ok());
        match val.as_deref().map(str::trim) {
            Some("0") | Some("off") => 0,
            Some("lights") => 1,
            Some("all") | Some("1") | None => 2,
            _ => 2,
        }
    })
}

/// Which programs fold jump-closed loop limits to a dominating natural exit (`lower::fold_limits`).
/// Default (`all` / `1` / unset): fold all programs; `lights`: fold light gathers + non-pixel
/// barrier programs ([`loop_fold_barriers`]); `0` / `off`: disable.
pub fn loop_fold() -> bool {
    match loop_fold_asked() {
        0 => false,
        2 => true,
        _ => FOLDED_PROGRAMS.binary_search(&by_hash::current_hash()).is_ok(),
    }
}

/// When `LARP_LOOP_FOLD=lights` restricts folding to light gathers, still fold loops in
/// non-pixel group programs with an `s_barrier` (`04-jaxe 0401b6b`, `W12D-7a`) so a lane
/// stopped by the iteration limit still reaches the group barrier instead of hanging.
pub fn loop_fold_barriers() -> bool {
    loop_fold_asked() == 1
}

/// `LARP_BUFFER_BOUND_CLAMP`: whether `Shader::op` injects `UMin(offset, 0x7fff_ffc0 / 0x07ff_ffff)`
/// on every buffer load/store/atomic. Native Windows D3D12 hardware bounds-checks every SRV/UAV
/// descriptor natively (returning 0 on OOB reads and dropping OOB writes), whereas `vkd3d-proton`
/// under Wine lowers raw buffers to unbounded Vulkan BDA on NVIDIA. Default: `on_wine()` (OFF on
/// native Windows, ON under Wine); set `LARP_BUFFER_BOUND_CLAMP=1|0` to force explicitly.
pub fn buffer_bound_clamp() -> bool {
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let explicit = *ASKED.get_or_init(|| {
        std::env::var("LARP_BUFFER_BOUND_CLAMP")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .filter(|v| !v.is_empty())
            .map(|v| !matches!(v.as_str(), "0" | "off" | "false" | "no"))
    });
    explicit.unwrap_or_else(on_wine)
}

/// The 32 `Gather_Classified_*` light-gather shaders (`04-jaxe` `251ce4f`, sorted).
const FOLDED_PROGRAMS: &[u64] = &[
    0x0184869d6e47e5fa,
    0x037ba4fa5aecbf89,
    0x0a4eca09cad151c0,
    0x26cf79a814c4a7c8,
    0x2862e80ae0bfbd1f,
    0x481d8caa494c661c,
    0x5d31643ffcd84085,
    0x756fa3f4e4b4e935,
    0x776d835da5ffa646,
    0x7c1419b5888b6d38,
    0x84eafa50504bc9ef,
    0x85f8e9aba7fde2a6,
    0x87df99711607dd60,
    0x8a7b68076089f7a8,
    0x8bbcbda6008eaa37,
    0x90f66a7ce8cd6085,
    0x915ed81ea580a276,
    0x919bafe017d59512,
    0x9c6637ef8c1f1d96,
    0xa76402b7158613cf,
    0xb3077d23eaff71b8,
    0xb4939788e50c1ed7,
    0xbba90b2f0ff2eada,
    0xbc6ca78d5425c179,
    0xc33149466b5352ed,
    0xc7feccae4e01e454,
    0xce30cb330ef34306,
    0xdb18772fff8e2c62,
    0xdd1a1a8167ae636e,
    0xdf3aef23e6df0b24,
    0xe5008781a83e9e6d,
    0xede59e0c382bd4d9,
];

/// Use the host's float multiply for the legacy multiply family.
const FAST_MUL_LEGACY: u32 = 256;

/// Enable LLVM/DXIL fast-math flags (`fast`) on f32 arithmetic and lower
/// f32/f16 max/min, med3, fract, f32-to-f16, and mad/mac to direct hardware
/// DXIL intrinsics instead of multi-instruction NaN/signed-zero/software
/// emulations.
pub(crate) const FAST_FP: u32 = 512;

/// Native `fptrunc` to `half` when `host_native_16bit_verified()` is true (`G5`, JAXE).
pub(crate) const OPT_NATIVE_F16: u32 = 0x4000;
/// Bit-exact RNE tie-break correction on `fptrunc` (`G5`, JAXE — required on RDNA).
pub(crate) const OPT_F16_RNE: u32 = 0x8000;
/// Native `half` `v_add_f16`/`v_sub_f16`/`v_subrev_f16`/`v_mul_f16` (`G5`, JAXE).
pub(crate) const OPT_F16_OPS: u32 = 0x1_0000;
/// `fpext half` instead of `legacyF16ToF32` (`G5`, JAXE).
pub(crate) const OPT_F16_WIDEN: u32 = 0x2_0000;
/// Exact `a == b` two-zeros test in `max_min` (`G5`, JAXE).
pub(crate) const OPT_MINMAX_EQUAL: u32 = 0x4_0000;

const ALL_FP16_OPTS: u32 = OPT_NATIVE_F16 | OPT_F16_RNE | OPT_F16_OPS | OPT_F16_WIDEN;

pub(crate) fn f16_native_opt() -> bool {
    host_native_16bit_verified() && (shader_opt() & OPT_NATIVE_F16 != 0)
}

/// What `LARP_HOST_NATIVE16` asks for (`None` when unset or unrecognized;
/// `02-larpcity` `0a7a86bd`, W11D-7f).
pub fn native16_env_override() -> Option<bool> {
    std::env::var("LARP_HOST_NATIVE16").ok().and_then(|v| {
        match v.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Some(true),
            "0" | "off" | "false" | "no" => Some(false),
            _ => None,
        }
    })
}

/// Resolves whether a host may use probe-verified native 16-bit lowering (`02-larpcity`
/// `0a7a86bd`, W11D-7f): `checked` is `Some(passed)` after [`fp16_probe::check`] or `None`
/// offline (where `LARP_HOST_NATIVE16=1` is required).
pub fn resolve_host_native16(checked: Option<bool>, asked: Option<bool>) -> bool {
    match (checked, asked) {
        (_, Some(false)) => false,
        (Some(passed), _) => passed,
        (None, asked) => asked == Some(true),
    }
}

/// Whether `LARP_SHADER_OPT` enables native 16-bit FP16 lowering (`OPT_NATIVE_F16`).
pub fn native_f16_asked() -> bool {
    shader_opt() & OPT_NATIVE_F16 != 0
}

/// Whether probe-verified native FP16 lowering is active (`02-larpcity` `0a7a86bd`, W11D-7f).
/// Defaults conservatively to `false` until [`set_host_native16`] reports a passing probe.
pub fn native_f16() -> bool {
    native_f16_asked() && host_native16()
}

pub(crate) fn f16_rne_opt() -> bool {
    host_native_16bit_verified() && (shader_opt() & OPT_F16_RNE != 0)
}

pub(crate) fn f16_ops() -> bool {
    host_native_16bit_verified() && (shader_opt() & OPT_F16_OPS != 0)
}

pub(crate) fn f16_widen_opt() -> bool {
    host_native_16bit_verified() && (shader_opt() & OPT_F16_WIDEN != 0)
}

pub(crate) fn minmax_equal_opt() -> bool {
    shader_opt() & OPT_MINMAX_EQUAL != 0
}

/// Whether RDNA SGPR-budget capping on pixel-shader heap-handle hoisting is active
/// (`G5`, ReVIctory): default ON on AMD (`host_amd()`), OFF on NVIDIA/Intel unless
/// overridden via `LARP_CAP_HANDLE_HOIST=1|0`.
pub(crate) fn cap_handle_hoist_on() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_CAP_HANDLE_HOIST").ok().and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" => Some(true),
                "0" | "off" | "false" => Some(false),
                _ => None,
            }
        })
    });
    ov.unwrap_or_else(host_amd)
}

/// `LARP_SHADER_D2`: exact D2 DXIL lifting passes (`BARRIER`, `LDSRANGE`, `WAVESPLIT`,
/// `DESCHOIST`, `MEMFENCE` in `bitcode::d2`; Atlas Package + `larpception` `b8164b8`).
/// Default OFF on AMD RDNA 2/3 (`W14D-8`, `80-vcrr` #24); default ON elsewhere.
/// Explicit env overrides (`1`/`on`/`true`/`yes` or `0`/`false`/`off`/`no`) always win.
pub(crate) fn shader_d2() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_bool_env_opt("LARP_SHADER_D2"))
        .unwrap_or_else(|| !amd::is_rdna2_or_3())
}

thread_local! {
    static WAVEC_BARRIERS_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static FUSE_CBUFFER_ROWS_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static LOOP_GUARD_BREAK_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `LARP_WAVEC_BARRIERS` (`57-larp-more-better` `v0.8.1`, `GPL-3.0-or-later`):
/// Wave32 compute barrier elimination, serial-LDS parallelization, and
/// `trim_wave32_lds`. Default ON; `=0`/`off`/`false`/`no` disables.
/// Always additionally gated on `ctx.is_compute && ctx.host_wave == 32 && !lane_pairs`.
pub fn wavec_barriers_enabled() -> bool {
    if let Some(v) = WAVEC_BARRIERS_OVR.with(|c| c.get()) {
        return v;
    }
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_bool_env_opt("LARP_WAVEC_BARRIERS"))
        .unwrap_or(true)
}

#[cfg(test)]
pub(crate) fn with_wavec_barriers<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = WAVEC_BARRIERS_OVR.with(|c| c.replace(Some(on)));
    let out = f();
    WAVEC_BARRIERS_OVR.with(|c| c.set(prev));
    out
}

/// `LARP_FUSE_CBUFFER_ROWS` (`57-larp-more-better` `v0.8.1`, `GPL-3.0-or-later`):
/// 16-byte-aligned `dx.op.cbufferLoadLegacy.*` row-load CSE and dword-lane extract
/// folding. Default ON; `=0`/`off`/`false`/`no` disables.
pub fn fuse_cbuffer_rows_enabled() -> bool {
    if let Some(v) = FUSE_CBUFFER_ROWS_OVR.with(|c| c.get()) {
        return v;
    }
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_bool_env_opt("LARP_FUSE_CBUFFER_ROWS"))
        .unwrap_or(true)
}

#[cfg(test)]
pub(crate) fn with_fuse_cbuffer_rows<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = FUSE_CBUFFER_ROWS_OVR.with(|c| c.replace(Some(on)));
    let out = f();
    FUSE_CBUFFER_ROWS_OVR.with(|c| c.set(prev));
    out
}

/// `LARP_LOOP_GUARD_BREAK` (`57-larp-more-better` `v0.8.1`, `GPL-3.0-or-later`):
/// redirects `LOOP_LIMIT` guard aborts to the loop's post-loop merge before
/// `single_latches()`. Default ON; `=0`/`off`/`false`/`no` disables.
pub fn loop_guard_break_enabled() -> bool {
    if let Some(v) = LOOP_GUARD_BREAK_OVR.with(|c| c.get()) {
        return v;
    }
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_bool_env_opt("LARP_LOOP_GUARD_BREAK"))
        .unwrap_or(true)
}

#[cfg(test)]
pub(crate) fn with_loop_guard_break<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = LOOP_GUARD_BREAK_OVR.with(|c| c.replace(Some(on)));
    let out = f();
    LOOP_GUARD_BREAK_OVR.with(|c| c.set(prev));
    out
}

/// `LARP_MESH_DECL_BOUNDS` (`Mangrove` DC-ARCH-1): statically lower declared
/// mesh `PSV0` maxima (`max_vertices`, `max_primitives`) to proven `GS_ALLOC_REQ`
/// `M0` upper bounds. Default ON; `0`/`off`/`false`/`no` disables.
pub(crate) fn mesh_decl_bounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_MESH_DECL_BOUNDS")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// `LARP_MAXMIN_PROVE` (`Mangrove` `spec.rs`): eliminate proven-identity `v_max_f32` /
/// `v_min_f32` two-zero ordering fixups post-lowering. Default ON; `0`/`off`/`false` disables.
pub(crate) fn maxmin_prove_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_MAXMIN_PROVE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// `LARP_CLAMP_PROVE` (`Mangrove` `spec.rs`): eliminate `UMin(x, K)` buffer/heap
/// clamps when `umax(x) <= K` is statically proven. Default ON; `0`/`off`/`false` disables.
pub(crate) fn clamp_prove_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_CLAMP_PROVE")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Opt-in `Mangrove` `LARP_REMAT` bitmask (`0`=off [default], `1`=i1, `2`=cheap+i1).
pub(crate) fn remat_forms() -> u32 {
    static FORMS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *FORMS.get_or_init(|| {
        match std::env::var("LARP_REMAT").ok().as_deref().map(str::trim) {
            Some("1") => 1,
            Some("2") | Some("all") => 3,
            _ => 0,
        }
    })
}

/// Opt-in `Mangrove` `LARP_SINK` bitmask (`0`=off [default], `1`=pure, `2`=reads+pure).
pub(crate) fn sink_forms() -> u32 {
    static FORMS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *FORMS.get_or_init(|| {
        match std::env::var("LARP_SINK").ok().as_deref().map(str::trim) {
            Some("1") => 1,
            Some("2") | Some("all") => 3,
            _ => 0,
        }
    })
}

/// `Mangrove` `LARP_LOAD_SPEC` (`1`=speculate read-only heap loads [default], `0`=off).
pub(crate) fn load_spec_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_LOAD_SPEC").ok().as_deref().map(str::trim),
            Some("0" | "off" | "false" | "OFF" | "FALSE")
        )
    })
}

/// `Mangrove` `LARP_LOOP_PREFETCH` (`0`=off, `1` [default]|`2`|`3`).
pub(crate) fn loop_prefetch_form() -> u8 {
    static FORM: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FORM.get_or_init(|| {
        match std::env::var("LARP_LOOP_PREFETCH").ok().as_deref().map(str::trim) {
            Some("0" | "off" | "false" | "OFF" | "FALSE") => 0,
            Some("2") => 2,
            Some("3") => 3,
            _ => 1,
        }
    })
}

/// The lowering and clean-up passes that run before DXIL is written.
/// `LARP_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: disable all optional passes.
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///   64 one read for one place of a buffer the program cannot change,
///   over the blocks above it.
///   128 unsigned address bounds and integer cast chains.
///   256 host float multiplication for legacy instructions, including its
///   usual signed-zero and NaN/Inf behavior.
///   512 fast-math flags on f32 binary ops (`fast`), hardware `legacyF32ToF16`,
///   direct `FMax`/`FMin`/`Frac`/`FMad`/`Saturate`, and f32 algebraic folding.
///   1024 native float classification and folds for lane counts, uniform
///   broadcasts, quad differences, float joins, and (with 512) f16 round trips.
///   2048 eliminate per-lane register selects where all uses share a guard,
///   and reuse dominating values exposed by late rewrites.
///   4096 coalescing contiguous raw SRV loads (`WIDE`) and Wave32 cooperative
///   interval scan loop rewriting.
///   8192 raw SRV load reuse across write-free dominated blocks (`DOM_LOADS`).
///
/// Part of the translation: the shader cache keys on it (`larp-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let all = *PASSES.get_or_init(|| {
        parse_shader_opt(std::env::var("LARP_SHADER_OPT").ok().as_deref())
    });
    match by_hash::opt_passes_of(by_hash::current_hash()) {
        Some(mask) => all & mask,
        None => all,
    }
}

/// `LARP_SHADER_OPT`'s value; safe default passes (excludes unsafe `FAST_FP`
/// and `FAST_MUL_LEGACY` by default — S3; both remain selectable via bitmask).
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    let default_on = bitcode::opt::ALL
        | bitcode::opt::GUARDED_FACTS
        | ALL_FP16_OPTS
        | OPT_MINMAX_EQUAL;
    let allowed = default_on
        | FAST_MUL_LEGACY
        | FAST_FP
        | bitcode::opt::JUMPS_ALL;
    parsed.map_or(default_on, |n| n & allowed)
}

#[cfg(test)]
#[test]
fn fast_legacy_mul_is_opt_in_and_selectable() {
    assert_eq!(parse_shader_opt(None) & FAST_MUL_LEGACY, 0);
    assert_eq!(parse_shader_opt(Some("invalid")) & FAST_MUL_LEGACY, 0);
    assert_eq!(parse_shader_opt(Some("0x100")), FAST_MUL_LEGACY);
    assert_eq!(parse_shader_opt(Some("256")), FAST_MUL_LEGACY);
    assert_eq!(parse_shader_opt(Some("0")), 0);
    assert_eq!(parse_shader_opt(Some("255")) & FAST_MUL_LEGACY, 0);
}

#[cfg(test)]
#[test]
fn fast_fp_is_opt_in_and_exact_fp16_is_default_on() {
    assert_eq!(parse_shader_opt(None) & FAST_FP, 0);
    assert_eq!(parse_shader_opt(Some("invalid")) & FAST_FP, 0);
    assert_ne!(parse_shader_opt(None) & OPT_NATIVE_F16, 0);
    assert_ne!(parse_shader_opt(None) & OPT_F16_RNE, 0);
    assert_ne!(parse_shader_opt(None) & OPT_F16_OPS, 0);
    assert_ne!(parse_shader_opt(None) & OPT_F16_WIDEN, 0);
    assert_ne!(parse_shader_opt(None) & OPT_MINMAX_EQUAL, 0);
    assert_eq!(parse_shader_opt(Some("0x200")), FAST_FP);
    assert_eq!(parse_shader_opt(Some("512")), FAST_FP);
    assert_eq!(parse_shader_opt(Some("0")), 0);
    assert_eq!(parse_shader_opt(Some("511")) & FAST_FP, 0);
}

/// `LARP_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
/// hash of the container's bytes from 20 on, as translations carry it
/// (`container::hash`). For containers made elsewhere (shader replacement).
pub fn container_digest(container: &[u8]) -> [u8; 16] {
    container::hash(container.get(20..).unwrap_or_default())
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Bitmask of canonical static samplers (`0..27`, [`CANONICAL_SAMPLERS`])
    /// bound in [`GLOBAL_SAMPLER_SPACE`] (`s<idx>, space2`).
    pub global_samplers_mask: u32,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword in the table), in order,
    /// whose buffer the shader moves sixteen bits a channel through as
    /// unsigned integers, through an unsigned handle: every access through
    /// the place is a d16
    /// typed access (`buffer_load_format_d16_*`, `buffer_store_format_d16_*`)
    /// or a format load whose result the code reads only as halves, and the
    /// program picks nothing from that table at run time. On the console
    /// those 16 bits move as they are through a 16-bit integer view (the
    /// title's `R16G16B16A16_UINT` and `R16_UINT` buffers) and a 16-bit
    /// float one alike; an unsigned view carries them unchanged, and the
    /// host shows a 16-bit float or signed buffer view at these places as
    /// the unsigned format of the same layout.
    pub half_views: Vec<(u8, u32)>,
    /// The accesses lowered so, for the log.
    pub half_accesses: u32,
    /// A console wave64 compute program run as two host waves of 32 that meet at a group
    /// barrier around its LDS accesses (`lower::Lower::split_lds`): the meetings made, and
    /// those left out where no LDS write can lie since the halves last met
    /// (`lower::lds_left_out`). Zero for every other program.
    pub lds_meetings: [u32; 2],
    /// The tables' constant views the program reads, each one it loads from
    /// a fixed place in a table ([`SLOT_TABLES`]): root parameter, dword of
    /// the view in its table, the end of the bytes it reads there at
    /// offsets fixed in its code, and the number of its reads at offsets
    /// the code computes. For the host's diagnostics: the reads past a
    /// view's size.
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    /// The table entries (root parameter, entry) whose dword the program
    /// takes as a view's heap slot alone: it reads the view's descriptor as
    /// numbers (its size), or reads or writes the view through a handle that
    /// is no raw shader view's. With
    /// [`EVERY_ENTRY`] for the entry: any entry of the table (it reaches
    /// the table for such a use at a place its code does not fix). At
    /// every other entry the host may name a buffer view's bytes where they
    /// lie in place of a view ([`BYTES_IN_HEAP`]): the program makes only
    /// raw handles of it, which take the dword either way, or none.
    pub slot_views: Vec<(u8, u32)>,
    /// User-data CBV register in [`USER_DATA_SPACE`] (`0` = `b0`, `1` = `b1` for
    /// Pixel Shaders under unified `GlobalGfx`).
    pub user_data_reg: u8,
    /// Whether this shader unpacks `(shift >> 2)` & `is_structure` from bits
    /// `28..30` of non-heap [`SLOT_TABLES`] / [`SLOT_TABLES_PS`] words and
    /// masks heap slots by [`TABLE_SLOT_MASK`] (`LARP_PACKED_T252=1`).
    pub packed_t252: bool,
    /// Table constant/buffer views promoted directly to root SRVs/CBVs
    /// (`SLOT_DIRECT_BASE + k`, `LARP_ROOT_VIEWS` / `LARP_DIRECT_*`).
    pub direct_constants: Vec<DirectConstant>,
    /// Exported `FN2-SHD.4` direct-binding manifest for this shader (populated when
    /// `LARP_DIRECT_SM66_BINDLESS=1` or `LARP_USER_DATA_DENSE=1`), persisted in
    /// `shader_cache` so warm cache hits restore `last_direct_binding_manifest()`.
    pub direct_manifest: Option<DirectBindingManifest>,
}

/// A table's constant or raw-buffer view promoted directly to a root SRV/CBV
/// (`t<root_slot>` / `b<root_slot>` in [`ROOT_CBV_SPACE`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectConstant {
    pub root_slot: u8,
    pub table_param: u8,
    pub entry: u32,
    pub end: u32,
}

/// The dwords D3D12 allows in a root signature.
pub const ROOT_DWORDS: u32 = 64;
/// Max root-signature dwords per graphics stage with direct views promoted.
pub const DIRECT_BUDGET_GRAPHICS: u32 = 30;
/// Max root-signature dwords for a compute stage with direct views promoted.
pub const DIRECT_BUDGET_COMPUTE: u32 = 56;
const _: () =
    assert!(2 * DIRECT_BUDGET_GRAPHICS + 4 <= ROOT_DWORDS && DIRECT_BUDGET_COMPUTE <= ROOT_DWORDS);

/// Upper bound on host root-signature dwords consumed by a stage's bindings.
pub fn root_dwords_bound(
    user_data: &[UserData],
    root_srvs: &[u8],
    root_cbvs: usize,
    root_uavs: usize,
) -> u32 {
    let user = user_data
        .iter()
        .map(|u| u.index + 1)
        .max()
        .unwrap_or(0)
        .next_multiple_of(4);
    let srvs: u32 = root_srvs
        .iter()
        .map(|&s| if s == SLOT_TABLES || s == SLOT_TABLES_PS { 1 } else { 2 })
        .sum();
    user + srvs + 2 * (root_cbvs + root_uavs) as u32
}

/// A user-data dword (root constant) that decides branches of a translated
/// program by itself (`Whiskey` `LARP_SHADER_SPECIALIZE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlagGate {
    pub index: u32,
    pub branches: u32,
    pub guarded: [u32; 2],
}

/// Most user-data dwords one specialized translation assumes (`translate_assuming`).
pub const MOST_ASSUMED: usize = 4;

/// Translates `container` taking `(index, value)` user-data dwords as known constants
/// (`Whiskey` `LARP_SHADER_SPECIALIZE`), returning `(shader, replaced_reads)`.
pub fn translate_assuming(
    container: &[u8],
    assumed: &[(u32, u32)],
) -> Result<(HostShader, u32), ShaderError> {
    if assumed.len() > MOST_ASSUMED {
        return Err(ShaderError::Malformed(
            "more assumed user-data dwords than a translation takes",
        ));
    }
    lower::with_user_data_assumed(assumed, || translate(container))
}

/// The entry of [`HostShader::slot_views`] that stands for every entry of
/// its table.
pub const EVERY_ENTRY: u32 = u32::MAX;

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }

    pub fn root_dwords_bound(&self) -> u32 {
        root_dwords_bound(
            &self.user_data,
            &self.root_srvs,
            self.root_cbvs.len(),
            self.root_uavs.len(),
        )
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer: the console's user-data index, or under
    /// `LARP_USER_DATA_DENSE` its place in the order the program first reads them.
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
/// [`translate`] returning both the [`HostShader`] and its static/post-optimization
/// [`StoreProvenance`] (`57-larp-more-better`, W9D+-5).
pub fn translate_with_stores(
    container: &[u8],
) -> Result<(HostShader, StoreProvenance), ShaderError> {
    LAST_STORE_PROVENANCE.with(|s| *s.borrow_mut() = None);
    let shader = translate(container)?;
    let stores = LAST_STORE_PROVENANCE
        .with(|s| s.borrow_mut().take())
        .unwrap_or_else(StoreProvenance::unknown);
    Ok((shader, stores))
}

thread_local! {
    static LAST_STORE_PROVENANCE: std::cell::RefCell<Option<StoreProvenance>> =
        const { std::cell::RefCell::new(None) };
}

pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: translate");
    let c = Container::parse(container)?;
    let mut native = translated_program(&c)?;
    if let Some(shader) = rect_vs::try_emit(&c, &native) {
        return Ok(shader);
    }
    // The PostFX effects [`with_postfx_strips`] leaves out, in the console code before anything
    // reads it: every form and retry below starts from this program (as Darner's
    // `translate_plain`).
    postfx::apply(&mut native);
    let p = crate::spill::build(&native)?;
    let attempt = || {
        // Host ray queries in place of listed structure walks ([`sites`]); as before if that
        // form does not translate.
        if let Some(q) = sites::substituted(&c, &native, &p) {
            match translate_built(&c, &native, &q) {
                Ok(shader) => return Ok(shader),
                Err(e) => sites::note(by_hash::hash(&c), &format!("translated with its walks: {e}")),
            }
        }
        translate_built(&c, &native, &p)
    };
    let first = attempt();
    // RDNA (64-lane max wave) can retry an unsupported wave64 form with 32-lane forms
    // without unpacking the container again (`02-larpcity` / `12-funk-larp`).
    if matches!(first, Err(ShaderError::Unsupported { .. }))
        && lower::host_runs_wave64()
        && !host_uses_wave32()
        && let Ok(shader) = lower::with_forced_wave32(attempt)
    {
        return Ok(shader);
    }
    first
}

/// Runs `f` with the five raw reflection siblings translated in `rr_raw` mode.
pub fn with_raw_reflections<R>(raw: RrRaw, f: impl FnOnce() -> R) -> R {
    by_hash::with_rr_raw(raw, f)
}

/// Translates `container` with the five raw reflection siblings scoped to `raw`.
pub fn translate_rr_raw(container: &[u8], raw: RrRaw) -> Result<HostShader, ShaderError> {
    with_raw_reflections(raw, || translate(container))
}

/// [`translate`] of a pixel program's container, as the variant that takes the
/// quad sample mask: the program begins by killing every pixel whose bit of the
/// [`USER_QUAD_MASK`] dword is clear, and is depth-tested after it runs
/// (`lower::with_quad_mask`). Programs of other stages translate as by [`translate`].
pub fn translate_quad_masked(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_quad_mask(|| translate(container))
}

/// [`translate`] with all table views kept in [`SLOT_TABLES`] (no `direct_constants`),
/// for shader replacements or multi-stage pipelines exceeding the 64-dword root budget.
/// [`translate`] with 16-bit attribute pairs unpacked whatever `LARP_HALF_PAIRS` says
/// (`hpairs`; for pipelines beside replaced shaders or non-triangle topologies).
pub fn translate_unpacked(container: &[u8]) -> Result<HostShader, ShaderError> {
    hpairs::with_level(hpairs::Level::Off, || translate(container))
}

/// [`translate_quad_masked`] with 16-bit attribute pairs unpacked (`hpairs`).
pub fn translate_quad_masked_unpacked(container: &[u8]) -> Result<HostShader, ShaderError> {
    hpairs::with_level(hpairs::Level::Off, || translate_quad_masked(container))
}

pub fn translate_with_lists(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_lists(|| translate(container))
}

/// [`translate_quad_masked`] with all table views kept in [`SLOT_TABLES`] (`lean` quad
/// mask variant when promoted graphics stages exceed the 64-dword root-signature limit).
pub fn translate_quad_masked_with_lists(container: &[u8]) -> Result<HostShader, ShaderError> {
    lower::with_lists(|| lower::with_quad_mask(|| translate(container)))
}

/// The pixel stage of the quad mask variant of a pipeline that has none (depth or
/// stencil only): it reads the position the first stage writes (`first`, its
/// translation's container, at the same row of its signature), kills the pixels
/// whose bit of the [`USER_QUAD_MASK`] dword is clear and writes no target.
pub fn quad_mask_ps(first: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(first)?;
    let outputs = match c.part(FourCC::OSG1) {
        Some(part) => signature(part.data)?,
        None => Vec::new(),
    };
    let mut position = outputs
        .into_iter()
        .find(|e| e.kind == 3)
        .ok_or(ShaderError::Malformed("a first stage that writes no position"))?;
    position.interp = 4;
    position.usage = 0;
    let mut s = shader::Shader::new(true);
    s.quad_mask = true;
    s.inputs = vec![position];
    let b = s.entry;
    let h = s.user_data_handle();
    // The row plus the host's zero, as `lower::Lower::user_at` does (`USER_ZERO`).
    let zeroed = lower::user_zero_wanted(HwStage::Ps);
    s.user_data = 1 + u32::from(zeroed);
    let row = s.m.i32(0);
    let mut r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    if zeroed {
        let zero = s.m.extract(b, r, 1);
        let row = s.m.bin(b, bitcode::Bin::Add, row, zero);
        r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, &[h, row]);
    }
    let mask = s.m.extract(b, r, 0);
    s.kill_by_quad_mask(b, 0, mask);
    s.m.terminate(b, bitcode::Term::Ret);
    let ud_reg = s.user_data_reg() as u8;
    let mut user_data = vec![UserData { index: 0, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 }];
    if zeroed {
        user_data.push(UserData { index: 1, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 });
    }
    Ok(HostShader {
        stage: HwStage::Ps,
        dxil: s.finish(),
        user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        lds_meetings: [0; 2],
        user_data_reg: ud_reg,
        packed_t252: false,
        direct_constants: Vec::new(),
        direct_manifest: None,
    })
}

/// The program of `c` that [`translate`] translates: its vertex, pixel, compute or mesh
/// program.
fn translated_program(c: &Container) -> Result<NativeProgram, ShaderError> {
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let mut native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })?;
    tile_balance::apply(c.raw, &mut native);
    Ok(native)
}

/// Whether `LARP_SHADER_SINK_LCA` is explicitly enabled (default OFF; used by
/// `sink_lca_enabled` and `opt::sink_to_lca`).
pub fn sink_lca() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_sink_lca_env(std::env::var("LARP_SHADER_SINK_LCA").ok().as_deref()))
}

fn parse_sink_lca_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

fn parse_explicit_off_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        )
    })
}

pub(crate) fn sink_lca_explicitly_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        parse_explicit_off_env(std::env::var("LARP_SHADER_SINK_LCA").ok().as_deref())
    })
}

fn parse_bool_env_str(raw: Option<&str>) -> Option<bool> {
    match raw.map(str::trim) {
        None | Some("") => None,
        Some(v) => Some(!matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")),
    }
}

fn parse_bool_env_opt(key: &str) -> Option<bool> {
    parse_bool_env_str(std::env::var(key).ok().as_deref())
}

fn parse_bool_env_default(key: &str, default: bool) -> bool {
    parse_bool_env_opt(key).unwrap_or(default)
}

fn with_opt_override<R>(
    cell: &'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>,
    on: bool,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(&'static std::thread::LocalKey<std::cell::Cell<Option<bool>>>, Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let prev = cell.replace(Some(on));
    let _guard = Restore(cell, prev);
    f()
}

thread_local! {
    static W14_MESH_FOLD_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W14_MESH_FOLD_V2_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static E3_MESH_FOLD_DYN_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static E3_NATIVE_F16_EXT_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static F16_SSA_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static W6_F16_INTRINSIC_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    #[cfg(test)]
    static FLM3_OVR: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Pure policy helper for [`flm3_enabled`]: default ON, disabled only by `0`/`off`/`false`/`no`.
pub(crate) fn parse_flm3(value: Option<&str>) -> bool {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
        None => true,
    }
}

/// Whether strictly sound 0-ULP `FLM3` legacy-mul guard removal and post-guard `FMad`
/// fusion are enabled (`LARP_FLM3`, default ON; `=0`/`off`/`false`/`no` burn-in kill-switch).
/// Ported from `57-larp-more-better` `v0.8.1` (`GPL-3.0-or-later`).
pub fn flm3_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = FLM3_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_flm3(std::env::var("LARP_FLM3").ok().as_deref()))
}

#[cfg(test)]
pub(crate) fn with_flm3<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&FLM3_OVR, on, f)
}

/// Whether provably bounded single-latch natural loop guard elimination is enabled
/// (`LARP_BOUNDED_LOOPS`, default ON; `57-larp-more-better` / `Native-Runtime-AMD`, W9D+-2).
pub(crate) fn bounded_loops_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_BOUNDED_LOOPS", true))
}

/// `W14-MESH-WORKGROUP-FOLD` (`LARP_MESH_FOLD`, default ON on Wave32 hosts; W9D+-2).
pub fn w14_mesh_workgroup_fold_enabled() -> bool {
    if let Some(v) = W14_MESH_FOLD_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_MESH_FOLD", true))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn with_w14_mesh_workgroup_fold<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W14_MESH_FOLD_OVR, on, f)
}

/// `W14-MESH-WORKGROUP-FOLD-V2` uniform hoisting (`LARP_MESH_FOLD_V2`, default ON; W9D+-2).
pub fn w14_mesh_workgroup_fold_v2_enabled() -> bool {
    if let Some(v) = W14_MESH_FOLD_V2_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_MESH_FOLD_V2", true))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn with_w14_mesh_workgroup_fold_v2<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&W14_MESH_FOLD_V2_OVR, on, f)
}

/// Dynamic trip-count mesh folding (`LARP_E3_MESH_FOLD_DYN`, default ON; W9D+-2).
pub fn e3_mesh_fold_dyn_enabled() -> bool {
    if let Some(v) = E3_MESH_FOLD_DYN_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_E3_MESH_FOLD_DYN", true))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn with_e3_mesh_fold_dyn<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&E3_MESH_FOLD_DYN_OVR, on, f)
}

pub(crate) fn mesh_fold_dyn() -> bool {
    match by_hash::tune_table::current_tune().and_then(|tv| tv.mesh_fold) {
        Some(
            by_hash::tune_table::MeshFoldMode::V1DynTrip
            | by_hash::tune_table::MeshFoldMode::V2UniformHoist,
        ) => true,
        Some(by_hash::tune_table::MeshFoldMode::Off | by_hash::tune_table::MeshFoldMode::V1) => {
            false
        }
        None => e3_mesh_fold_dyn_enabled(),
    }
}

/// Expanded native SM 6.2 `half` join retyping (`LARP_E3_NATIVE_F16_EXT`, default ON; W9D+-2).
pub fn e3_native_f16_ext_enabled() -> bool {
    if let Some(v) = E3_NATIVE_F16_EXT_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_E3_NATIVE_F16_EXT", true))
}

pub(crate) fn native_f16_ext_on() -> bool {
    match by_hash::tune_table::current_tune().and_then(|tv| tv.native_f16) {
        Some(by_hash::tune_table::NativeF16Mode::ExpandedFma) => true,
        Some(
            by_hash::tune_table::NativeF16Mode::Off | by_hash::tune_table::NativeF16Mode::Basic6,
        ) => false,
        None => e3_native_f16_ext_enabled(),
    }
}

/// Packed `f16x2` SSA register join splitting (`LARP_F16_SSA`, opt-in default OFF; W9D+-2).
pub fn f16_ssa_enabled() -> bool {
    if let Some(v) = F16_SSA_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_F16_SSA", false))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn with_f16_ssa<R>(on: bool, f: impl FnOnce() -> R) -> R {
    with_opt_override(&F16_SSA_OVR, on, f)
}

/// W6 native `fptrunc` + 6-op exact RTZ narrowing (`LARP_W6_F16_INTRINSIC`, default ON; W9D+-2).
pub fn w6_f16_intrinsic_enabled() -> bool {
    if let Some(v) = W6_F16_INTRINSIC_OVR.get() {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_W6_F16_INTRINSIC", true))
}

/// Opt-in W4 mesh-shader switches (`LARP_W4_BYTE_LOOP`, `LARP_W4_EARLY_COUNTS`, `LARP_MESH_GUARD_MERGE`).
pub(crate) fn w4_byte_loop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    host_nvidia()
        && host_uses_wave32()
        && *ON.get_or_init(|| parse_bool_env_default("LARP_W4_BYTE_LOOP", false))
}

pub(crate) fn w4_byte_loop_for_current() -> bool {
    by_hash::tune_table::current_tune()
        .and_then(|tv| tv.byte_loop)
        .unwrap_or_else(w4_byte_loop)
}

pub(crate) fn w4_early_counts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    host_nvidia()
        && host_uses_wave32()
        && *ON.get_or_init(|| parse_bool_env_default("LARP_W4_EARLY_COUNTS", false))
}

pub(crate) fn w4_early_counts_for_current() -> bool {
    by_hash::tune_table::current_tune()
        .and_then(|tv| tv.early_counts)
        .unwrap_or_else(w4_early_counts)
}

/// Whether adjacent 1-dword `rawBufferLoad` coalescing + host offset masks (`bitcode::groups`,
/// `LARP_LOAD_GROUPS`, default ON; `26-mandy` W9D+-3) are enabled.
pub(crate) fn load_groups_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_LOAD_GROUPS", true))
}

pub(crate) fn mesh_guard_merge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    host_nvidia()
        && host_uses_wave32()
        && *ON.get_or_init(|| parse_bool_env_default("LARP_MESH_GUARD_MERGE", false))
}

static HOST_BLACKWELL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_HOST_BLACKWELL: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Records whether the host GPU is NVIDIA Blackwell (`sm_120`, `57-larp-more-better`, W9D+-5).
/// An unknown adapter must not opt into architecture-specific scheduling.
pub fn set_host_blackwell(available: bool) {
    HOST_BLACKWELL.store(available, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host GPU is NVIDIA Blackwell (`sm_120`), honoring thread-local test overrides.
pub(crate) fn host_blackwell() -> bool {
    #[cfg(test)]
    if let Some(bw) = TEST_HOST_BLACKWELL.get() {
        return bw;
    }
    HOST_BLACKWELL.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn w4_cliff_requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    host_nvidia()
        && host_uses_wave32()
        && *ON.get_or_init(|| parse_bool_env_default("LARP_W4_CLIFF", false))
}

pub(crate) fn w4_cliff() -> bool {
    w4_cliff_requested()
        && HOST_BLACKWELL.load(std::sync::atomic::Ordering::Relaxed)
        && !w32_cbv_remat_enabled()
        && !demand_sink_explicitly_off()
}

pub(crate) fn w32_pressure_hoist_enabled() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_bool_env_opt("LARP_W32_PRESSURE_HOIST"))
        .unwrap_or_else(|| !amd::is_rdna2_or_3())
}

pub(crate) fn w32_pressure_v2_enabled() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    OVERRIDE
        .get_or_init(|| parse_bool_env_opt("LARP_W32_PRESSURE_V2"))
        .unwrap_or_else(|| !amd::is_rdna2_or_3())
}

pub(crate) fn w32_cbv_remat_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_W32_CBV_REMAT", false))
}

pub(crate) fn e3_demand_sink_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_E3_DEMAND_SINK", false))
}

pub(crate) fn demand_sink_explicitly_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("LARP_E3_DEMAND_SINK").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
    })
}

pub(crate) fn demand_sink_exit_loads_on() -> bool {
    match by_hash::tune_table::current_tune().and_then(|tv| tv.demand_sink) {
        Some(by_hash::tune_table::DemandSinkMode::Off) => false,
        Some(by_hash::tune_table::DemandSinkMode::ExitLoadsOnly) => !demand_sink_explicitly_off(),
        None => e3_demand_sink_enabled(),
    }
}

fn sink_lca_enabled_for(
    env_on: bool,
    env_off: bool,
    tune: Option<by_hash::tune_table::SinkLcaMode>,
) -> bool {
    match tune {
        Some(by_hash::tune_table::SinkLcaMode::Off) => false,
        Some(by_hash::tune_table::SinkLcaMode::Full | by_hash::tune_table::SinkLcaMode::CbvOnly) => {
            !env_off
        }
        None => env_on,
    }
}

pub(crate) fn sink_lca_enabled() -> bool {
    sink_lca_enabled_for(
        sink_lca(),
        sink_lca_explicitly_off(),
        by_hash::tune_table::current_tune().and_then(|tv| tv.sink_lca),
    )
}

pub(crate) fn e3_uniform_viewid_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_E3_UNIFORM_VIEWID", false))
}

/// AMD-only native float forms (`LARP_AMD_NATIVE_FLOAT`, default ON on AMD; `44-lumegx-rdna1 6548792`, W9D+-4).
pub fn amd_native_float() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_bool_env_default("LARP_AMD_NATIVE_FLOAT", true))
}

/// Whether AMD-only native float forms are active on this host.
pub fn host_native_float() -> bool {
    lower::native_float()
}

/// Joins a branch's region shares with code outside it split (`bitcode::joins`, `LARP_STRUCTURED_EXITS`;
/// `44-lumegx-rdna1 6548792`, W9D+-4). Unset defaults to the 5 proven `CS_Gather_Classified` hashes;
/// `0` disables; `1` enables for all programs; comma-separated 16-hex list enables those programs.
pub fn structured_exits() -> bool {
    !structured_exits_programs().is_empty()
}

const STRUCTURED_EXITS_DEFAULT: &str =
    "ce30cb330ef34306,776d835da5ffa646,8bbcbda6008eaa37,c7feccae4e01e454,0184869d6e47e5fa";

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_STRUCTURED_EXITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn structured_exits_programs() -> &'static [u64] {
    #[cfg(test)]
    if let Some(on) = TEST_STRUCTURED_EXITS.get() {
        return if on { &[0] } else { &[] };
    }
    static ON: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    ON.get_or_init(|| parse_structured_exits(&std::env::var("LARP_STRUCTURED_EXITS").unwrap_or_default()))
}

pub(crate) fn parse_structured_exits(value: &str) -> Vec<u64> {
    match value.trim() {
        "" => parse_structured_exits(STRUCTURED_EXITS_DEFAULT),
        "0" | "off" | "false" | "no" => Vec::new(),
        "1" | "on" | "true" | "yes" => vec![0],
        list => {
            let mut v: Vec<u64> = list
                .split(',')
                .filter_map(|t| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok())
                .filter(|&h| h != 0)
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        }
    }
}

pub(crate) fn structured_exits_here() -> bool {
    let programs = structured_exits_programs();
    programs == [0] || programs.contains(&by_hash::current_hash())
}

pub fn structured_exits_key() -> Option<String> {
    let programs = structured_exits_programs();
    match programs {
        [] => None,
        [0] => Some("1".to_owned()),
        list => Some(
            list.iter()
                .map(|h| format!("{h:016x}"))
                .collect::<Vec<_>>()
                .join(","),
        ),
    }
}

/// Returning LDS counter/exchange/CAS/append/consume operations whose ordering across two
/// 32-lane halves of one 64-lane console wave can interleave when executed more than once
/// (`57-larp-more-better` W9D+-6, `CS_Visibility` `369cbe906ea72764`).
pub(super) fn is_returning_lds_counter(name: &str) -> bool {
    matches!(
        name,
        "ds_add_rtn_u32"
            | "ds_sub_rtn_u32"
            | "ds_rsub_rtn_u32"
            | "ds_inc_rtn_u32"
            | "ds_dec_rtn_u32"
            | "ds_add_rtn_u64"
            | "ds_sub_rtn_u64"
            | "ds_rsub_rtn_u64"
            | "ds_inc_rtn_u64"
            | "ds_dec_rtn_u64"
            | "ds_wrxchg_rtn_b32"
            | "ds_wrxchg_rtn_b64"
            | "ds_wrxchg2_rtn_b32"
            | "ds_wrxchg2_rtn_b64"
            | "ds_wrxchg2st64_rtn_b32"
            | "ds_wrxchg2st64_rtn_b64"
            | "ds_cmpst_rtn_b32"
            | "ds_cmpst_rtn_b64"
            | "ds_cmpst_rtn_f32"
            | "ds_cmpst_rtn_f64"
            | "ds_condxchg32_rtn_b64"
            | "ds_append"
            | "ds_consume"
            | "ds_ordered_count"
    )
}

fn block_in_loop(p: &ir::Program, start: usize) -> bool {
    let mut seen = vec![false; p.blocks.len()];
    let mut stack = p.blocks[start].exit.successors().to_vec();
    while let Some(b) = stack.pop() {
        if b == start {
            return true;
        }
        if !seen[b] {
            seen[b] = true;
            stack.extend(p.blocks[b].exit.successors());
        }
    }
    false
}

/// Whether `p` can execute two or more returning LDS counter/exchange atomics dynamically
/// (either >= 2 static ops, or a single op in a loop block).
pub(super) fn has_multi_returning_lds_counters(p: &ir::Program) -> bool {
    let mut first_block = None;
    let mut count = 0usize;
    for (b, blk) in p.blocks.iter().enumerate() {
        for inst in &blk.insts {
            if is_returning_lds_counter(inst.name()) {
                count += 1;
                if count >= 2 {
                    return true;
                }
                first_block = Some(b);
            }
        }
    }
    first_block.is_some_and(|b| block_in_loop(p, b))
}

/// Whether `native` is a compute shader whose thread group is a single 64-lane console wave.
pub(super) fn one_console_wave(native: &NativeProgram) -> bool {
    native.wave64
        && matches!(
            native.io,
            crate::native::StageIo::Cs(cs)
                if cs.threads.iter().copied().fold(1u32, u32::saturating_mul) == 64
        )
}

thread_local! {
    /// DXIL of each form lowered on this thread with multiple returning LDS counter atomics
    /// across split 32-lane host waves (`02-larpcity` `38d35b8a`, W11D-6).
    static SPLIT_LDS_ATOMIC_FORMS: std::cell::RefCell<Vec<Vec<u8>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn pair_lds_counters(c: &Container, native: &NativeProgram, p: &ir::Program, io: &io::Io) -> bool {
    let crate::native::StageIo::Cs(cs) = native.io else {
        return false;
    };
    if !host_uses_wave32()
        || !one_console_wave(native)
        || cs.lds_bytes().max(by_hash::lds_bytes(&native.code).unwrap_or(0)) == 0
        || (by_hash::hash(c) != 0x369c_be90_6ea7_2764 && by_hash::rule(c).is_some())
    {
        return false;
    }
    if lower::has_two_shared_returning_lds_atomics(p, &io.inputs, cs.threads) {
        return true;
    }
    // Preserve coverage for other returning LDS atomics (CAS/xchg/append/consume) or any
    // returning counter executed inside a loop, while exempting provably lane-private
    // loop-free `ds_add_rtn_u32`/`ds_sub_rtn_u32` ops.
    let mut has_other_or_loop = false;
    for (b, blk) in p.blocks.iter().enumerate() {
        for inst in &blk.insts {
            let name = inst.name();
            if is_returning_lds_counter(name)
                && (!matches!(name, "ds_add_rtn_u32" | "ds_sub_rtn_u32") || block_in_loop(p, b))
            {
                has_other_or_loop = true;
                break;
            }
        }
        if has_other_or_loop {
            break;
        }
    }
    has_other_or_loop && has_multi_returning_lds_counters(p)
}

/// Whether [`translate`] of `container` can differ between builds with and without the
/// `diagnostics` feature: in a diagnostics build, for a program with a site with a candidate body
/// in [`sites`]' table, which such a build counts ([`sites::counted`], for no other program).
/// The translation reads the feature nowhere else but in [`loop_limit`], whose value is a setting
/// of its own. The shader cache keys on it.
pub fn differs_by_diagnostics(container: &[u8]) -> bool {
    sites::counted() && Container::parse(container).is_ok_and(|c| sites::has_bodies(by_hash::hash(&c)))
}

/// What `LARP_NO_LIVE_QUADS` says of pixel programs whose killed lanes go on with their
/// quad (`structure::live_quad_sources`, ported from `DropItLikeItsHot` / `larpcity/larp`
/// AMD `release/amd-v1.2.4` and `#2246` for Intel): default ON on AMD and Intel under
/// native Windows (preventing AMD `0x887A0006` page faults and Intel `igc-default64`
/// compiler crashes), OFF on NVIDIA and under Wine.
#[derive(Debug, Clone, PartialEq, Eq)]
enum NoLiveQuads {
    ByHost,
    None,
    All,
    Named(Vec<u64>),
}

const NO_LIVE_QUADS_ALL: [&str; 5] = ["1", "on", "all", "true", "yes"];
const NO_LIVE_QUADS_NONE: [&str; 5] = ["0", "off", "none", "false", "no"];

fn read_no_live_quads(value: Option<&str>) -> (NoLiveQuads, Vec<String>) {
    let v = value.map(str::trim).unwrap_or_default();
    let word = v.to_ascii_lowercase();
    if word.is_empty() {
        return (NoLiveQuads::ByHost, Vec::new());
    }
    if NO_LIVE_QUADS_NONE.contains(&word.as_str()) {
        return (NoLiveQuads::None, Vec::new());
    }
    if NO_LIVE_QUADS_ALL.contains(&word.as_str()) {
        return (NoLiveQuads::All, Vec::new());
    }
    let hash = |h: &str| {
        let digits = h
            .strip_prefix("0x")
            .or_else(|| h.strip_prefix("0X"))
            .unwrap_or(h);
        (digits.len() == 16)
            .then(|| u64::from_str_radix(digits, 16).ok())
            .flatten()
    };
    let (mut named, mut unread, mut all) = (Vec::new(), Vec::new(), false);
    for entry in v.split(',').map(str::trim).filter(|h| !h.is_empty()) {
        if NO_LIVE_QUADS_ALL.contains(&entry.to_ascii_lowercase().as_str()) {
            all = true;
        } else if let Some(h) = hash(entry) {
            named.push(h);
        } else {
            unread.push(entry.to_owned());
        }
    }
    let asked = if all {
        NoLiveQuads::All
    } else if named.is_empty() || !unread.is_empty() {
        NoLiveQuads::ByHost
    } else {
        named.sort_unstable();
        named.dedup();
        NoLiveQuads::Named(named)
    };
    (asked, unread)
}

impl NoLiveQuads {
    fn takes(&self, host: bool, hash: u64) -> bool {
        match self {
            NoLiveQuads::ByHost => host,
            NoLiveQuads::None => false,
            NoLiveQuads::All => true,
            NoLiveQuads::Named(named) => named.binary_search(&hash).is_ok(),
        }
    }

    fn key(&self, host: bool) -> Option<String> {
        match self {
            NoLiveQuads::ByHost => host.then(|| "all".to_owned()),
            NoLiveQuads::None => None,
            NoLiveQuads::All => Some("all".to_owned()),
            NoLiveQuads::Named(named) => Some(
                named
                    .iter()
                    .map(|h| format!("{h:016x}"))
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        }
    }

    fn said(&self, vendor: u32, wine: bool) -> String {
        let card = match vendor {
            AMD => "an AMD card",
            0x10DE => "an NVIDIA card",
            INTEL => "an Intel card",
            _ => "this card",
        };
        let leave = "killed pixels leave at the kill, not with their quad";
        let stay = "killed pixels go on with their quad";
        match self {
            NoLiveQuads::ByHost if live_quads_host_for(vendor, wine) => {
                let kind = if vendor == INTEL { "Intel" } else { "AMD" };
                format!("{leave} (default on {kind} cards under Windows; LARP_NO_LIVE_QUADS=0 turns it off)")
            }
            NoLiveQuads::ByHost => format!(
                "{stay} (default on {card}{}; LARP_NO_LIVE_QUADS=1 for the other form)",
                if wine { " under Wine" } else { "" }
            ),
            NoLiveQuads::None => format!("{stay} (LARP_NO_LIVE_QUADS=0)"),
            NoLiveQuads::All => format!("{leave} (LARP_NO_LIVE_QUADS=1)"),
            NoLiveQuads::Named(named) => format!(
                "{leave} in the {} pixel programs LARP_NO_LIVE_QUADS names; the others go on with their quad",
                named.len()
            ),
        }
    }
}

fn no_live_quads_read() -> &'static (NoLiveQuads, Vec<String>) {
    static ASKED: std::sync::OnceLock<(NoLiveQuads, Vec<String>)> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| read_no_live_quads(std::env::var("LARP_NO_LIVE_QUADS").ok().as_deref()))
}

fn no_live_quads() -> &'static NoLiveQuads {
    &no_live_quads_read().0
}

pub fn no_live_quads_unread() -> &'static [String] {
    &no_live_quads_read().1
}

pub fn no_live_quads_key() -> Option<String> {
    no_live_quads().key(live_quads_host())
}

pub fn no_live_quads_said() -> String {
    no_live_quads().said(HOST_VENDOR.load(std::sync::atomic::Ordering::Relaxed), on_wine())
}

/// Host default for `LARP_NO_LIVE_QUADS` (`W6A-5`, `larpcity/larp #2246`): AMD and Intel
/// under native Windows; OFF on NVIDIA and under Wine/vkd3d-proton.
fn live_quads_host_for(vendor: u32, wine: bool) -> bool {
    amd_default(None, vendor, wine) || (vendor == INTEL && !wine)
}

fn live_quads_host() -> bool {
    live_quads_host_for(HOST_VENDOR.load(std::sync::atomic::Ordering::Relaxed), on_wine())
}

/// Host default for `LARP_KILLS_GO_ON`: strictly AMD under native Windows (never Intel or Wine).
fn kills_go_on_host_for(vendor: u32, wine: bool) -> bool {
    amd_default(None, vendor, wine)
}

fn kills_go_on_host() -> bool {
    kills_go_on_host_for(HOST_VENDOR.load(std::sync::atomic::Ordering::Relaxed), on_wine())
}

/// `LARP_KILLS_GO_ON` (`27-cnf-kittygasm` / `larpcity/larp #3535`): on AMD under Windows,
/// keep killed lanes running past kills (preserving foliage quad derivatives without
/// `isHelperLane`/`QuadReadLaneAt`) except for the 5 device-loss hashes below.
fn kills_go_on() -> &'static NoLiveQuads {
    &kills_go_on_read().0
}

fn kills_go_on_read() -> &'static (NoLiveQuads, Vec<String>) {
    static ASKED: std::sync::OnceLock<(NoLiveQuads, Vec<String>)> = std::sync::OnceLock::new();
    ASKED.get_or_init(|| read_no_live_quads(std::env::var("LARP_KILLS_GO_ON").ok().as_deref()))
}

/// Pixel programs known to cause `0x887A0006` device removals or tinted-glass
/// rendering faults on AMD Windows drivers (`amdxc64.dll`) unless killed lanes exit
/// immediately (`without_live_quads`). Must remain sorted for `binary_search`.
const AMD_UNSAFE_KILLS_GO_ON: [u64; 7] = [
    0x35df_f737_5942_8365,
    0x43fc_2af1_f709_20f1,
    0x59b1_ba49_4f18_c894,
    0xb375_6505_5f2f_7d3b,
    0xb8ca_32a6_899b_87fb, // PS_OctaSLODFireReZ (`04-jaxe 60bcd99`, `W12D-1`)
    0xc10e_7d95_d826_6d2a,
    0xc5d4_ff74_b695_d1f2, // tinted glass (`01-vodka` `b487da3`, #1928 / RDNA #87, W11D-7e)
];

fn kills_go_on_takes_on(asked: &NoLiveQuads, host: bool, rdna2: bool, hash: u64) -> bool {
    if !host {
        return false;
    }
    if matches!(asked, NoLiveQuads::ByHost) {
        if rdna2 || AMD_UNSAFE_KILLS_GO_ON.binary_search(&hash).is_ok() {
            return false;
        }
    }
    asked.takes(host, hash)
}

fn kills_go_on_takes(asked: &NoLiveQuads, host: bool, hash: u64) -> bool {
    kills_go_on_takes_on(asked, host, lower::host_rdna2(), hash)
}

fn kills_go_on_key_of(asked: &NoLiveQuads, host: bool, rdna2: bool) -> Option<String> {
    if !host {
        return None;
    }
    if matches!(asked, NoLiveQuads::ByHost) {
        if rdna2 {
            return None;
        }
        // Keep `ByHost` cache-distinct from explicit `LARP_KILLS_GO_ON=all` and embed the
        // exclusion list so adding/removing an unsafe hash automatically invalidates AMD
        // entries (`04-jaxe 60bcd99`, `W12D-1`).
        let mut key = String::from("all-except:");
        for (i, hash) in AMD_UNSAFE_KILLS_GO_ON.iter().enumerate() {
            if i != 0 {
                key.push(',');
            }
            use std::fmt::Write;
            let _ = write!(key, "{hash:016x}");
        }
        return Some(key);
    }
    asked.key(true)
}

pub fn kills_go_on_key() -> Option<String> {
    kills_go_on_key_of(kills_go_on(), kills_go_on_host(), lower::host_rdna2())
}

pub fn translate_going_on_past_kills(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let native = translated_program(&c)?;
    let p = crate::spill::build(&native)?;
    FELL_BACK.with(|f| f.set(None));
    lower::with_kills_going_on(|| translate_structured(&c, &native, &p))
}

fn translate_built(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    FELL_BACK.with(|f| f.set(None));
    if native.stage != HwStage::Ps {
        // Whole-quad mode is a pixel program's: no other stage has a kill that goes on.
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    let hash = by_hash::hash(c);
    if by_hash::pascal_no_live_quads_of(hash) && !structure::live_quad_sources(p).is_empty() {
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    if no_live_quads().takes(live_quads_host(), hash) && !structure::live_quad_sources(p).is_empty() {
        if kills_go_on_takes(kills_go_on(), kills_go_on_host(), hash) {
            return match lower::with_kills_going_on(|| translate_structured(c, native, p)) {
                Err(e) => {
                    FELL_BACK.with(|f| f.set(Some(e)));
                    structure::without_live_quads(|| translate_structured(c, native, p))
                }
                r => r,
            };
        }
        return structure::without_live_quads(|| translate_structured(c, native, p));
    }
    match translate_structured(c, native, p) {
        Err(e) if !structure::live_quad_sources(p).is_empty() => {
            FELL_BACK.with(|f| f.set(Some(e)));
            structure::without_live_quads(|| translate_structured(c, native, p))
        }
        r => r,
    }
}

thread_local! {
    /// Why the last [`translate_built`] on this thread left its killed lanes leaving at the
    /// kill, if it did ([`live_quads_fell_back`]).
    static FELL_BACK: std::cell::Cell<Option<ShaderError>> = const { std::cell::Cell::new(None) };
}

/// Whether the last translation on this thread fell back to killed lanes leaving at the kill,
/// with the error of the attempt that had them go on; taken once.
pub fn live_quads_fell_back() -> Option<ShaderError> {
    FELL_BACK.take()
}

/// The kills of the last emission on this thread ([`emit`]) whose branch a lane takes by its
/// quad ([`structure::live_quad_sources`]): those where a quad with no live lane leaves, and
/// those where every lane goes on (the kill sits where a quad's lanes may be apart).
pub fn live_quads_lowered() -> [u32; 2] {
    lower::take_live_quads()
}

/// Host thread group of the last emission on this thread when `LARP_WIDEN_32_GROUPS=1` widened it.
pub fn widened_group() -> Option<[u32; 3]> {
    bitcode::opt::widened_group()
}

/// Cross-lane reads deduplicated during the last emission on this thread.
pub fn lane_reads_deduped() -> u32 {
    bitcode::opt::lane_reads_deduped()
}

/// The kills of `container`'s pixel program whose killed lanes go on with their quad
/// ([`structure::live_quad_sources`]): mask operations whose result an `s_wqm` reads and whose
/// SCC a branch reads. Zero for any other program, and for one that does not build.
pub fn live_quad_kills(container: &[u8]) -> usize {
    let Ok(c) = Container::parse(container) else { return 0 };
    let Ok(native) = translated_program(&c) else { return 0 };
    if native.stage != HwStage::Ps {
        return 0;
    }
    let Ok(p) = crate::spill::build(&native) else { return 0 };
    let sources = structure::live_quad_sources(&p);
    let read: std::collections::HashSet<_> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.name().starts_with("s_cbranch_scc"))
        .filter_map(|i| i.read(ir::Reg::Scc))
        .collect();
    p.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.write(ir::Reg::Scc).is_some_and(|s| read.contains(&s)))
        .filter(|i| i.writes.iter().any(|&(r, v)| matches!(r, ir::Reg::S(_)) && sources.contains(&v)))
        .count()
}

/// The instructions of `container`'s program that read other lanes as the console's lanes:
/// [pixel reads within a quad, compute samples with implicit derivatives, `ds_bpermute_b32` in a
/// compute wave of 64] ([`lower::lane_reads`]). Zeros for a program that does not build.
pub fn lane_reads(container: &[u8]) -> [usize; 3] {
    let Ok(c) = Container::parse(container) else { return [0; 3] };
    let Ok(native) = translated_program(&c) else { return [0; 3] };
    let Ok(p) = crate::spill::build(&native) else { return [0; 3] };
    lower::lane_reads(&p, native.stage, native.wave64)
}

/// [`translate_built`] of one structurisation.
fn translate_structured(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<HostShader, ShaderError> {
    if let Some(shader) = replay::try_emit(c, native, p) {
        return Ok(shader);
    }
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(p);
    let res = resource::track(p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(p, native)?;
    let st = st?;
    // A pixel program whose samples with implicit derivatives sit behind per-lane branches
    // (`13-larp-rt` `#3554`): take those branches by each quad together (`dx.op.quadReadLaneAt`).
    if native.stage == HwStage::Ps
        && quad_branches_on()
        && let Some(together) = quads_together(p, &st)
    {
        lower::take_quad_wide();
        if let Ok(shader) = emit(c, native, p, &together, &io, &res) {
            QUADS_TOGETHER.with(|n| n.set(n.get() + lower::take_quad_wide()));
            return Ok(shader);
        }
        lower::take_quad_wide();
    }
    emit(c, native, p, &st, &io, &res)
}

/// `LARP_QUAD_BRANCHES=off`: pixel branches around implicit-derivative samples stay per-lane.
pub fn quad_branches_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_QUAD_BRANCHES").is_ok_and(|v| {
            let v = v.trim();
            v == "0" || v.eq_ignore_ascii_case("off")
        })
    })
}

thread_local! {
    static QUADS_TOGETHER: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static LAST_ABI_PLAN: std::cell::Cell<Option<(HwStage, u32, u8, u8, u8)>> =
        const { std::cell::Cell::new(None) };
    static LAST_DIRECT_MANIFEST: std::cell::RefCell<Option<DirectBindingManifest>> =
        const { std::cell::RefCell::new(None) };
}

/// Summary `(stage, dwords, cbvs, srvs, bundled)` of the most recent [`abi::plan_for_stage`]
/// computed on this thread inside [`emit`] (`FN2-SHD.4`).
pub fn last_abi_plan() -> Option<(HwStage, u32, u8, u8, u8)> {
    LAST_ABI_PLAN.get()
}

/// Most recent [`DirectBindingManifest`] built on this thread inside [`emit`]
/// when `LARP_DIRECT_SM66_BINDLESS=1` or `LARP_USER_DATA_DENSE=1` (`FN2-SHD.4`).
pub fn last_direct_binding_manifest() -> Option<DirectBindingManifest> {
    LAST_DIRECT_MANIFEST.with(|slot| slot.borrow().clone())
}

/// Sets or clears the thread-local [`DirectBindingManifest`] returned by
/// [`last_direct_binding_manifest`] so warm `shader_cache` hits expose the
/// decoded shader's manifest without leaking a prior shader's entry.
pub fn set_last_direct_binding_manifest(manifest: Option<DirectBindingManifest>) {
    LAST_DIRECT_MANIFEST.with(|slot| *slot.borrow_mut() = manifest);
}

pub fn quad_branches_taken() -> u32 {
    QUADS_TOGETHER.take()
}

fn quads_together(p: &ir::Program, st: &structure::Structured) -> Option<structure::Structured> {
    let mut wide = std::collections::HashSet::new();
    let mut made: Option<structure::Structured> = None;
    for _ in 0..32 {
        let at = made.as_ref().unwrap_or(st);
        let more: Vec<usize> = lower::branches_apart_quads(p, at)?
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            break;
        }
        wide.extend(more);
        made = Some(structure::structure_wide(p, &wide).ok()?);
    }
    made
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let _zone = larp_tracy::zone!("shader: emit");
    // Stage 0 unified ABI binding plan (`FN2-SHD.4`): runs deterministically without
    // altering emitted DXIL while `LARP_DIRECT_SM66_BINDLESS=0`; full `TableRegisters`
    // and `DirectBindingManifest` only materialize when either direct flag is enabled.
    let dense = lower::user_data_dense();
    let direct_on = direct_sm66_bindless() || dense;
    let (abi_plan, abi_regs) = tables::plan_stage_tables(native, p, res, dense, direct_on);
    LAST_ABI_PLAN.with(|slot| {
        slot.set(Some((
            native.stage,
            abi_regs.dwords,
            abi_plan.cbvs.len() as u8,
            (abi_plan.root_srvs.len() + abi_plan.raw_tables.len()) as u8,
            abi_plan.bundled.len() as u8,
        )));
    });
    if direct_on {
        let manifest = tables::DirectBindingManifest::from_registers(native.stage, &abi_regs);
        tables::record_direct_manifest(&manifest, abi_plan.bundled.len());
        LAST_DIRECT_MANIFEST.with(|slot| *slot.borrow_mut() = Some(manifest));
    } else {
        LAST_DIRECT_MANIFEST.with(|slot| *slot.borrow_mut() = None);
    }
    // `LARP_INTERP_HIGH_HALF` (report or 1): the program's f16 interpolations counted once.
    if interphigh::interp_high_half() != interphigh::InterpHigh::Off {
        interphigh::scan(by_hash::hash(c), native.stage, p);
    }
    // `LARP_F16_NATIVE` (report or 1): the narrowings of the form that stands, counted once.
    f16native::begin();
    let gone = by_hash::gone_all() || by_hash::stripped_gone(c);
    let loops_open = by_hash::loops_open(c);
    let sound_legacy = by_hash::sound_legacy_muls(c);
    let r = lower::with_sound_legacy_muls(sound_legacy, || {
        ir::with_gone(gone, || {
            ir::with_loops_open(loops_open, || {
                let met = (native.stage == HwStage::Cs)
                    .then(|| met_at_entry_barrier(native, p, st))
                    .flatten();
                let (p, st, io, res) = match &met {
                    Some((p, st, io, res)) => (p, st, io, res),
                    None => (p, st, io, res),
                };
                match emit_forms(c, native, p, st, io, res) {
                    // A descriptor only measured: once more with eight-dword loads taken for 2D
                    // images ([`lower::with_measured_descriptors`]).
                    Err(ShaderError::Unsupported { what, .. }) if what == lower::ONLY_DATA => {
                        lower::with_measured_descriptors(|| emit_forms(c, native, p, st, io, res))
                    }
                    // A lane mask no ballot gives: error-path-only retry synthesizing its dwords
                    // from the scalar bitwise op that wrote it (`56-mothercore` `21a110b`, W11D-7g).
                    Err(ShaderError::Unsupported { what, .. }) if what == lower::MASK_ELSEWHERE => {
                        lower::with_mask_numbers(|| emit_forms(c, native, p, st, io, res))
                    }
                    r => r,
                }
            })
        })
    });
    if f16native::f16_native() != f16native::F16Native::Off
        && let Ok(shader) = &r
    {
        f16native::settle(by_hash::hash(c), native.stage, &shader.dxil);
    }
    r
}

/// [`emit`] returning both the [`HostShader`] and its [`StoreProvenance`] (`W9D+-5`).
pub fn emit_with_stores(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, StoreProvenance), ShaderError> {
    LAST_STORE_PROVENANCE.with(|s| *s.borrow_mut() = None);
    let shader = emit(c, native, p, st, io, res)?;
    let stores = LAST_STORE_PROVENANCE
        .with(|s| s.borrow_mut().take())
        .unwrap_or_else(StoreProvenance::unknown);
    Ok((shader, stores))
}

fn met_at_entry_barrier(
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
) -> Option<(
    ir::Program,
    structure::Structured,
    io::Io,
    resource::Resources,
)> {
    let met = ir::reconverge_entry_barrier(p)?;
    let structured = if lower::escaping_execz_branches(p, st).contains(&0) {
        let ir::Exit::Branch { taken: meeting, .. } = met.blocks[0].exit else {
            return None;
        };
        structure::structure_wide(&met, &[0, meeting].into_iter().collect()).ok()?
    } else {
        structure::structure(&met).ok()?
    };
    let res = resource::track(&met, &native.layout, native.stage, Some(&structured)).ok()?;
    let io = io::raise(&met, native).ok()?;
    Some((met, structured, io, res))
}

/// V3-5.6: automatically attempt `lane_pairs` for low-pressure wave64 compute shaders
/// on wave32 hosts (NVIDIA/RDNA) when `threads[0] >= 64`, `total % 64 == 0`,
/// `vgprs <= 48`, and cross-lane ops justify pairing (`LARP_AUTO_LANE_PAIRS`, default ON).
pub fn auto_lane_pairs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_AUTO_LANE_PAIRS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
    })
}

fn should_auto_lane_pairs(native: &NativeProgram, p: &ir::Program) -> bool {
    if !auto_lane_pairs() {
        return false;
    }
    let crate::native::StageIo::Cs(cs) = &native.io else {
        return false;
    };
    let total = cs.threads.iter().copied().fold(1u32, u32::saturating_mul);
    if cs.threads[0] < 64 || total == 0 || !total.is_multiple_of(64) {
        return false;
    }
    let lds = cs.lds_bytes();
    if lds > 16 * 1024 {
        return false;
    }
    let mut max_vgpr = 0u16;
    for &(r, _) in &p.inputs {
        if let crate::ir::Reg::V(v) = r {
            max_vgpr = max_vgpr.max(u16::from(v) + 1);
        }
    }
    let mut cross_lane_ops = 0u32;
    for blk in &p.blocks {
        for inst in &blk.insts {
            for &(r, _) in &inst.writes {
                if let crate::ir::Reg::V(v) = r {
                    max_vgpr = max_vgpr.max(u16::from(v) + 1);
                }
            }
            let name = inst.name();
            let is_dpp = matches!(&inst.fields, crate::gfx10::Fields::Valu(v) if v.dpp.is_some());
            if is_dpp
                || matches!(
                    name,
                    "ds_bpermute_b32"
                        | "ds_permute_b32"
                        | "ds_swizzle_b32"
                        | "v_readlane_b32"
                        | "v_readfirstlane_b32"
                        | "v_writelane_b32"
                        | "v_mbcnt_lo_u32_b32"
                        | "v_mbcnt_hi_u32_b32"
                        | "s_bcnt1_i32_b64"
                        | "s_ff1_i32_b64"
                        | "s_flbit_i32_b64"
                )
            {
                cross_lane_ops = cross_lane_ops.saturating_add(1);
            }
        }
    }
    if max_vgpr > 48 {
        return false;
    }
    (cross_lane_ops >= 2 && lds <= 16 * 1024) || (cross_lane_ops >= 1 && lds == 0)
}

/// Per-program scoped state shared between replay and full search (`50-larp-nerr 54ea8fa`).
fn with_rules<T>(c: &Container, f: impl FnOnce() -> T) -> T {
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    let gone = by_hash::gone_all() || by_hash::stripped_gone(c);
    let loops_open = by_hash::loops_open(c);
    ir::with_gone(gone, || ir::with_loops_open(loops_open, f))
}

fn reset_lowering() {
    lower::take_needs();
    lower::take_live_quads();
}

/// [`emit`]: the forms tried.
fn emit_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let atomic_mark = SPLIT_LDS_ATOMIC_FORMS.with_borrow(Vec::len);
    let mut early_paired: Option<Result<(HostShader, Option<u32>), ShaderError>> = None;
    let chosen = emit_forms_inner(c, native, p, st, io, res, &mut early_paired);
    let kept_atomics = matches!(&chosen, Ok(shader)
        if SPLIT_LDS_ATOMIC_FORMS.with_borrow(|forms| forms[atomic_mark..].contains(&shader.dxil)));
    SPLIT_LDS_ATOMIC_FORMS.with_borrow_mut(|forms| forms.truncate(atomic_mark));
    let one_wave = one_console_wave(native);
    if !(kept_atomics && one_wave) {
        return chosen;
    }
    let paired = early_paired.unwrap_or_else(|| {
        let _rules = by_hash::enter(by_hash::rules(c));
        let _hash = by_hash::enter_hash(by_hash::hash(c));
        let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
        lane_pairs(c, native, p)
    });
    paired_or_fallback(chosen, Some(paired), host_uses_wave32())
}

/// Refuses an unsafe Wave32 split-LDS fallback when lane pairing fails for a one-wave
/// shader with multiple shared returning LDS counter atomics (`02-larpcity` `38d35b8a`).
/// Preserves [`lower::ONLY_DATA`] so [`emit`] retries once with measured descriptors.
fn paired_or_fallback(
    chosen: Result<HostShader, ShaderError>,
    paired: Option<Result<(HostShader, Option<u32>), ShaderError>>,
    host_wave32: bool,
) -> Result<HostShader, ShaderError> {
    if let Some(Err(ShaderError::Unsupported { offset, what })) = &paired
        && *what == lower::ONLY_DATA
    {
        return Err(ShaderError::Unsupported {
            offset: *offset,
            what: *what,
        });
    }
    match paired {
        None if !host_wave32 => chosen,
        Some(Ok((shader, wave))) if wave != Some(64) => Ok(shader),
        Some(_) if !host_wave32 => chosen,
        Some(Ok(_)) => Err(ShaderError::Unsupported {
            offset: 0,
            what: "one-wave split-LDS counter atomics: lane pairs asked for 64-lane waves",
        }),
        Some(Err(ShaderError::Unsupported { offset, what })) => {
            Err(ShaderError::Unsupported { offset, what })
        }
        Some(Err(_)) | None => Err(ShaderError::Unsupported {
            offset: 0,
            what: "one-wave compute shader with multiple returning LDS counter atomics across split host waves; lane pairs refused",
        }),
    }
}

fn emit_forms_inner(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    early_paired: &mut Option<Result<(HostShader, Option<u32>), ShaderError>>,
) -> Result<HostShader, ShaderError> {
    let known: Option<Known<'_>> = Some((st, io, res));
    // (what an earlier program's lowering on this thread left behind)
    reset_lowering();
    // the rules of this one program, for every form of it tried below
    let _rules = by_hash::enter(by_hash::rules(c));
    let _hash = by_hash::enter_hash(by_hash::hash(c));
    // and its lowering details by its own hash ([`by_hash::Lowering`])
    let _lowering = by_hash::enter_lowering(by_hash::lowering(c));
    // `#4114`: conditional scalar assignment joining an EXECZ bypass edge is one assignment per
    // console wave; take the guard wave-wide while guarding against barrier bypass / split-wave
    // unconverged votes.
    if let crate::native::StageIo::Cs(compute) = native.io {
        let mut wide = lower::escaping_execz_branches(p, st);
        wide.extend(st.wide.iter().copied());
        if !wide.is_empty() {
            if compute.threads.iter().product::<u32>() > (if native.wave64 { 64 } else { 32 })
                && lower::unsafe_scalar_widening(p, &wide)
            {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a wave-wide EXECZ branch can bypass a group barrier",
                });
            }
            if native.wave64
                && host_uses_wave32()
                && compute.threads.iter().product::<u32>() > 64
                && wide.iter().any(|&block| block != 0)
                && lower::branch_regions(st, true)
                    .is_none_or(|regions| regions.iter().any(|(_, region)| wide.iter().any(|&block| region[block])))
            {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a split-wave scalar vote without group convergence",
                });
            }
            let exact = structure::structure_wide(p, &wide)?;
            let tracked = resource::track(p, &native.layout, native.stage, Some(&exact))?;
            return emit_program(c, native, p, &exact, io, &tracked).map(|(shader, _)| shader);
        }
    }
    // A program named in [`by_hash`]: each host wave as a wave of its own, where its wave-wide
    // values are the allocation idiom's ([`lower::wave_local`]), before the form that has the
    // two host waves exchange them. With `LARP_WAVE32_NATIVE=1` (default ON), any un-ruled
    // wave64 compute program that passes the exact `wave_local` proof also takes native Wave32
    // directly (including LDS programs: `split_lds` still guards guest LDS accesses while
    // eliminating all `exchange_halves` barriers and keeping early-outs intact).
    let _lds_bytes = match native.io {
        crate::native::StageIo::Cs(cs) => cs
            .lds_bytes()
            .max(by_hash::lds_bytes(&native.code).unwrap_or(0)),
        _ => 0,
    };
    let mut local_seed_offsets: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let auto_local = lower::wave32_native() && by_hash::rule(c).is_none();
    if (by_hash::rule(c) == Some(by_hash::Rule::LocalWaves) || auto_local)
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
        && lower::wave_local(p, st).is_ok()
    {
        lower::take_needs();
        let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
        let local_needs = lower::take_needs();
        if matches!(&local, Ok((_, wave)) if *wave != Some(64)) {
            return local.map(|(shader, _)| shader);
        }
        for &b in &local_needs {
            if let Some(blk) = p.blocks.get(b) {
                local_seed_offsets.insert(blk.offset);
            }
        }
    }
    // `56-mothercore 045ace51` / `12-funk-larp 48cf4e3c` (W9D-11) & `CS_Visibility`
    // (`57-larp-more-better` W9D+-6): try `Rule::LanePairs` (and multi returning LDS counters)
    // BEFORE `emit_program` on Wave32 hosts so shaders whose half-wave form compiles but
    // loops forever on inactive lanes or races across returning LDS counter atomics take
    // exact 2-lanes-per-thread pairing immediately.
    if (by_hash::rule(c) == Some(by_hash::Rule::LanePairs) || pair_lds_counters(c, native, p, io))
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
    {
        let paired = lane_pairs(c, native, p);
        if matches!(&paired, Ok((_, wave)) if *wave != Some(64)) {
            return paired.map(|(shader, _)| shader);
        }
        *early_paired = Some(paired);
    }
    // `LARP_DECAL_WHOLE=1` (`05-larp-dilih` `9db9033`): try `Rule::ConsoleBranches` first for
    // `CS_ProjDecalResolve_Vectorized` before forms `emit_program` takes as exact so tiles are
    // not split across Wave32 halves.
    if by_hash::console_branches_first(c)
        && native.stage == HwStage::Cs
        && native.wave64
        && host_uses_wave32()
    {
        let whole = lower::with_console_branches(|| widen(c, native, p, true, known));
        if matches!(&whole, Ok((_, wave)) if *wave != Some(64)) {
            return whole.map(|(shader, _)| shader);
        }
    }
    let original = emit_program(c, native, p, st, io, res);
    let original_needs = lower::take_needs();
    let mut seed_offsets: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for &b in &original_needs {
        if let Some(blk) = p.blocks.get(b) {
            seed_offsets.insert(blk.offset);
        }
    }
    if let Err(ShaderError::Unsupported { offset, what }) = &original
        && *offset != 0
        && (lower::needs_every_lane(what) || *what == lower::LANE_MASK)
    {
        seed_offsets.insert(*offset);
    }
    // `#5459` / `12-funk-larp` + `14-minixs` `LARP_SELECTIVE_SKIPS` + `37-legend 3328ebf`:
    // a console wave64 compute program on a 64-lane host (AMD) refused where not every lane
    // runs tries native Wave64 widening first (preserving skips), then selective skip
    // stripping, then full early-out / skip stripping (with widening fallback).
    if !host_uses_wave32()
        && native.stage == HwStage::Cs
        && native.wave64
        && matches!(&original, Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what))
    {
        let initial_wide: std::collections::HashSet<usize> = if original_needs.is_empty() {
            std::collections::HashSet::new()
        } else {
            lower::branches_around_of(p, st, res, &original_needs)
                .unwrap_or_default()
                .into_iter()
                .collect()
        };
        if !initial_wide.is_empty() && let Ok((shader, _)) = widen_loop(c, native, p, io, None, initial_wide) {
            return Ok(shader);
        }
        if selective_skips_enabled() {
            for deep in [false, true] {
                if let Some(shader) = try_selective_skips(c, native, p, deep, false, &seed_offsets, |r| r.is_ok()) {
                    return Ok(shader);
                }
            }
        }
        for form in [ir::without_early_outs(p), ir::without_skips(p, false), ir::without_skips(p, true)] {
            let Some(sp) = form else { continue };
            let Ok(sst) = structure::structure(&sp) else { continue };
            let Ok(sio) = io::raise(&sp, native) else { continue };
            let Ok(sres) = resource::track(&sp, &native.layout, native.stage, Some(&sst)) else { continue };
            lower::take_needs();
            let again = emit_program(c, native, &sp, &sst, &sio, &sres);
            if again.is_ok() {
                return again.map(|(shader, _)| shader);
            }
            if matches!(&again, Err(ShaderError::Unsupported { what, .. }) if lower::needs_every_lane(what)) {
                let needs = lower::take_needs();
                let init_w: std::collections::HashSet<usize> = if needs.is_empty() {
                    std::collections::HashSet::new()
                } else {
                    lower::branches_around_of(&sp, &sst, &sres, &needs)
                        .unwrap_or_default()
                        .into_iter()
                        .collect()
                };
                if !init_w.is_empty() && let Ok((shader, _)) = widen_loop(c, native, &sp, &sio, None, init_w) {
                    return Ok(shader);
                }
            }
        }
    }
    if native.stage == HwStage::Cs
        && matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::IEEE_WAVE)
    {
        // A host lane cannot have its own MODE bit (`larpcity/larp` #4694). Start from the
        // original program and widen all its lane branches, including those choosing an SGPR
        // written to MODE.
        let wide: std::collections::HashSet<usize> = lower::ieee_lane_branches(st).collect();
        if !wide.is_empty() && wide.iter().all(|&b| st.wave_any[b].is_some()) {
            let (shader, wave) = widen_loop(c, native, p, io, None, wide)?;
            if !(native.wave64 && host_uses_wave32() && wave == Some(64)) {
                return Ok(shader);
            }
        }
        return original.map(|(shader, _)| shader);
    }
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own; `LARP_WAVE_WHOLE=listed` `Exchange` hashes likewise refuse local half-wave)
    let wave_whole = by_hash::wave_whole_for(by_hash::hash(c));
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE)
        || wave_whole == Some(by_hash::WaveWhole::Exchange);
    if stuck && native.stage == HwStage::Cs && native.wave64 && host_uses_wave32() {
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // A program named in [`by_hash`], `LARP_WAVE_WHOLE=listed`, or eligible under
        // `V3-5.6` `LARP_AUTO_LANE_PAIRS`: two console lanes to a host thread ([`lane_pairs`]).
        if by_hash::rule(c) == Some(by_hash::Rule::LanePairs)
            || wave_whole == Some(by_hash::WaveWhole::LanePairs)
            || (by_hash::rule(c).is_none()
                && wave_whole.is_none()
                && should_auto_lane_pairs(native, p))
        {
            let paired = lane_pairs(c, native, p);
            if done(&paired) {
                return paired.map(|(shader, _)| shader);
            }
        }
        // Opt-in wave64->wave32 register-doubling fold (`LARP_WAVE_FOLDED=1`, G7 GIMZZY).
        // Off by default because broad folding doubles register pressure and can drop FPS.
        if crate::fold::enabled()
            && let Ok(shader) = folded(c, native)
        {
            return Ok(shader);
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs. Where the
        // wave operations are the allocation idiom ([`lower::wave_local`])
        // that is exact. Other programs are taken the same way last of all,
        // each half-wave giving its own results (approximate: a tile-wide
        // result becomes two half-tile ones).
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err(_) => false,
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), and the two host
        // waves exchange there.
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWide) {
            let wide: std::collections::HashSet<usize> = register_waterfalls(p).into_iter().collect();
            let again = widen_with(c, native, p, false, wide, known);
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // A program named in [`by_hash`]: as the console runs it. No skip is left out (a
        // lane the console keeps out of a region stays out of it), the per-lane branches
        // around its cross-lane code are the whole wave's ([`widen`]), the two host waves
        // exchange there, and first-lane reads of values made of scalars need no exchange
        // ([`lower::with_made`]).
        if by_hash::rule(c) == Some(by_hash::Rule::WaveWideMade) {
            let again = lower::with_made(|| widen(c, native, p, false, known));
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // With `LARP_WAVE32_NATIVE=1`, try exact `with_local_waves` on the unstripped program
        // BEFORE `without_early_outs`/`without_skips` so wave-local LDS shaders keep their
        // early-outs and drop `exchange_halves` barriers (while keeping `split_lds` for LDS).
        if lower::wave32_native() && !exact_only && by_hash::rule(c).is_none() && idiom(p, st) {
            let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
            if done(&local) {
                return local.map(|(shader, _)| shader);
            }
        }
        // `14-minixs` `LARP_SELECTIVE_SKIPS`: strip only the skips/early-outs whose guarded
        // region contains a cross-lane / LDS blocker before falling back to full stripping.
        // For wave-local LDS shaders (`auto_local`), try selective skip stripping with
        // `with_local_waves` first so clean write-only/read-only `!all` regions keep their skips
        // AND wave ops stay barrier-free!
        if selective_skips_enabled() {
            if auto_local
                && !exact_only
                && !local_seed_offsets.is_empty()
                && let Some(shader) =
                    try_selective_skips(c, native, p, false, true, &local_seed_offsets, done)
            {
                return Ok(shader);
            }
            if let Some(shader) = try_selective_skips(c, native, p, false, false, &seed_offsets, done) {
                return Ok(shader);
            }
        }
        // (each made where it is first tried: a program the first form takes never makes the
        // second; `form` reads nothing the lowering of the first changes)
        let mut forms = [None, None];
        for (n, f) in forms.iter_mut().enumerate() {
            *f = form(if n == 0 {
                ir::without_early_outs(p)
            } else {
                ir::without_skips(p, false)
            });
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                if selective_skips_enabled() {
                    if auto_local
                        && !exact_only
                        && !local_seed_offsets.is_empty()
                        && let Some(shader) =
                            try_selective_skips(c, native, p, true, true, &local_seed_offsets, done)
                    {
                        return Ok(shader);
                    }
                    if let Some(shader) =
                        try_selective_skips(c, native, p, true, false, &seed_offsets, done)
                    {
                        return Ok(shader);
                    }
                }
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                let deep = form(ir::without_skips(p, true));
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // A program named in [`by_hash`]: as the console runs it. The branches around
                // its wave-wide values are taken by the whole console wave ([`widen`], on the
                // program as it is: no skip is left out, so a wave with no lane left for a
                // region stays out of it as on the console), and the two host waves exchange
                // those values there.
                if by_hash::rule(c) == Some(by_hash::Rule::ConsoleBranches) {
                    let again = lower::with_console_branches(|| widen(c, native, p, true, known));
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
            }
            if exact_only {
                continue;
            }
            // The program as it is before its other forms: a host wave on
            // its own may leave at an early-out as the console's wave does,
            // so nothing is gained by leaving the early-outs out, and
            // without them the lanes and groups the console drops after a
            // few loads walk every loop on whatever their records hold
            // (CS_Prop_BatchCull and CS_Tree_BatchCull: counts and offsets
            // read from the heap, in loops nested three deep).
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
            for f in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
        }
        if !exact_only {
            // Last: every mask and lane read per host wave.
            for f in &forms {
                if let Some((p, st, io, res)) = f {
                    let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
            if done(&local) {
                return local.map(|(shader, _)| shader);
            }
        }
        // Last of all: the per-lane branches around the places still stopped taken as the
        // console takes them, by the whole wave at once ([`widen`]), at two group barriers per
        // such branch, for a program every other form left at 64 lanes. It comes after every
        // other form because it puts group barriers inside branches and loops, and four runs
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`); those programs are taken by an earlier
        // form and never get here. A program left at 64 lanes is refused by a host of 32-lane
        // waves (its pipeline fails, E_INVALIDARG on an RTX 5070), so it never runs either
        // way. On an RTX 5070 this brings `CS_Tiling_Generate_Opaque` and `CS_Visibility` to
        // 32 lanes.
        let sel_wide = if selective_skips_enabled() && !seed_offsets.is_empty() {
            form(ir::without_skips_for(p, true, Some(&seed_offsets)))
        } else {
            None
        };
        let deep = form(ir::without_skips(p, true));
        let bases: [Option<(&ir::Program, Option<Known<'_>>)>; 5] = [
            sel_wide.as_ref().map(|f| (&f.0, Some((&f.1, &f.2, &f.3)))),
            deep.as_ref().map(|f| (&f.0, Some((&f.1, &f.2, &f.3)))),
            forms[1].as_ref().map(|f| (&f.0, Some((&f.1, &f.2, &f.3)))),
            forms[0].as_ref().map(|f| (&f.0, Some((&f.1, &f.2, &f.3)))),
            Some((p, known)),
        ];
        for (base, base_known) in bases.into_iter().flatten() {
            let again = widen(c, native, base, false, base_known);
            if done(&again) {
                return again.map(|(shader, _)| shader);
            }
        }
        // True last-resort fallback before leaving a wave64 compute program at 64 lanes
        // (which fails `CreateComputePipelineState` with `E_INVALIDARG` on 32-lane hosts):
        // try exact wave64->wave32 folding unless `LARP_WAVE_FOLDED=0`.
        if crate::fold::last_resort()
            && let Ok(shader) = folded(c, native)
        {
            return Ok(shader);
        }
        if matches!(&original, Ok((_, Some(64)))) {
            if ir::stall_guard_off() {
                ir::note_still_wide();
            } else {
                let (again, wide) =
                    ir::without_stall_guard(|| emit_forms(c, native, p, st, io, res));
                if again.is_ok() && !wide {
                    return again;
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs), or a scalar descriptor joined there (`lower::Lower::split_join`): right
    // once the wave takes that skip together ([`widen_seeded`]; the lowering has named the
    // skipped blocks).
    let mut deferred_split_joins = false;
    let original = match original {
        Err(ShaderError::Unsupported { offset, what })
            if native.stage == HwStage::Cs && what == lower::LANE_MASK =>
        {
            let again = widen_seeded(
                c,
                native,
                p,
                st,
                io,
                res,
                Err(ShaderError::Unsupported { offset, what }),
                &original_needs,
            );
            match again {
                Ok(_) => again,
                Err(ShaderError::Unsupported { what: w, .. })
                    if w != lower::LANE_MASK && !threading::constant_edges(p, st).is_empty() =>
                {
                    deferred_split_joins = true;
                    again
                }
                // (a descriptor joined after a per-lane skip: each lane's own, non-uniform,
                // rather than no translation)
                Err(_) => lower::with_split_joins(|| emit_program(c, native, p, st, io, res)),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let threaded = (|| -> Result<HostShader, ShaderError> {
        let tp = ir::thread_edges(p, &edges)?;
        let tst = structure::structure(&tp)?;
        let tio = io::raise(&tp, native)?;
        let tres = resource::track(&tp, &native.layout, native.stage, Some(&tst))?;
        lower::take_needs();
        let attempt = emit_program(c, native, &tp, &tst, &tio, &tres);
        let tneeds = lower::take_needs();
        let mut split_used = false;
        let mut widen_used = false;
        let out = match attempt {
            // (a descriptor joined after a per-lane skip, as above: widened where possible in a
            // compute program, else each lane's own rather than no translation)
            Err(ShaderError::Unsupported { offset, what }) if what == lower::LANE_MASK => {
                if native.stage == HwStage::Cs {
                    let widened = widen_seeded(
                        c,
                        native,
                        &tp,
                        &tst,
                        &tio,
                        &tres,
                        Err(ShaderError::Unsupported { offset, what }),
                        &tneeds,
                    );
                    if widened.is_ok() {
                        widen_used = true;
                        widened
                    } else {
                        split_used = true;
                        lower::with_split_joins(|| emit_program(c, native, &tp, &tst, &tio, &tres))
                    }
                } else {
                    split_used = true;
                    lower::with_split_joins(|| emit_program(c, native, &tp, &tst, &tio, &tres))
                }
            }
            r => r,
        };
        if let Ok((shader, _)) = &out
            && !widen_used
        {
            replay::record_if_active(
                c,
                native,
                shader,
                replay::Form::Threaded { split: split_used },
            );
        }
        out.map(|(shader, _)| shader)
    })();
    if threaded.is_err() && deferred_split_joins {
        return lower::with_split_joins(|| emit_program(c, native, p, st, io, res))
            .map(|(shader, _)| shader);
    }
    threaded
}

#[cfg(test)]
thread_local! {
    /// How many branches the last [`widen`] on this thread took wave-wide, for tests.
    pub(super) static WIDENED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many widened `emit_program` iterations the last [`widen`] on this thread ran, for tests.
    pub(super) static WIDEN_PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What [`widen`] stops with for a group barrier in a widened branch's region in a thread group
/// of several console waves.
const BARRIER_IN_WIDE: ShaderError = ShaderError::Unsupported {
    offset: 0,
    what: "a group barrier in a wave-wide branch in a thread group of several console waves",
};

/// Whether a group barrier (`s_barrier`) is in a widened branch's region or its loop header
/// reached again from that region (`larpcity/larp` #5980). With an indirect exit, any group
/// barrier is considered guarded.
fn barrier_in_wide(
    p: &ir::Program,
    st: &structure::Structured,
    wide: &std::collections::HashSet<usize>,
) -> bool {
    let barrier = |blk: &ir::Block| blk.insts.iter().any(|i| i.name() == "s_barrier");
    if wide.is_empty() || !p.blocks.iter().any(barrier) {
        return false;
    }
    let Some(regions) = lower::branch_regions(st, true) else {
        return true;
    };
    let can_reach = |starts: &[usize], target: usize| -> bool {
        let mut seen = vec![false; st.exits.len()];
        let mut stack = Vec::new();
        for &from in starts {
            match st.exits.get(from) {
                Some(&structure::LaneExit::Jump(t)) => stack.push(t),
                Some(&structure::LaneExit::Branch { taken, not_taken, .. }) => {
                    stack.push(taken);
                    stack.push(not_taken);
                }
                Some(&structure::LaneExit::Indirect) => return true,
                _ => {}
            }
        }
        while let Some(u) = stack.pop() {
            if u == target {
                return true;
            }
            if u >= seen.len() {
                return true;
            }
            if seen[u] {
                continue;
            }
            seen[u] = true;
            match st.exits[u] {
                structure::LaneExit::Jump(t) => stack.push(t),
                structure::LaneExit::Branch { taken, not_taken, .. } => {
                    stack.push(taken);
                    stack.push(not_taken);
                }
                structure::LaneExit::Indirect => return true,
                _ => {}
            }
        }
        false
    };
    regions.into_iter().filter(|(b, _)| wide.contains(b)).any(|(d, region)| {
        region
            .iter()
            .enumerate()
            .any(|(blk, &inside)| inside && p.blocks.get(blk).is_some_and(barrier))
            || (p.blocks.get(d).is_some_and(barrier)
                && (region.get(d).copied().unwrap_or(true) || {
                    let starts: Vec<usize> = (0..st.exits.len())
                        .filter(|&b| b == d || region.get(b).copied().unwrap_or(true))
                        .collect();
                    can_reach(&starts, d)
                }))
    })
}

/// A console wave64 compute program on a host of 32-lane waves, rewritten so that one host
/// wave is one console wave: every host lane runs console lanes `t` and `t + 32`, masks stay
/// 64-bit, and every branch is the console's scalar one (`crate::fold`, G7 GIMZZY).
fn folded(c: &Container, native: &NativeProgram) -> Result<HostShader, ShaderError> {
    let (f, _info) = crate::fold::fold(native)
        .map_err(|(offset, what)| ShaderError::Unsupported { offset, what })?;
    let p = crate::spill::build(&f)?;
    let shares_lanes = |i: &ir::Inst| {
        let n = i.name();
        n == "s_barrier"
            || matches!(i.fields, crate::gfx10::Fields::Ds { .. })
                && !(n.starts_with("ds_swizzle") || n.contains("permute"))
    };
    let wave_wide_branches =
        |p: &ir::Program, st: &structure::Structured| -> std::collections::HashSet<usize> {
            if !p.blocks.iter().flat_map(|b| &b.insts).any(shares_lanes) {
                return std::collections::HashSet::new();
            }
            (0..p.blocks.len())
                .filter(|&b| st.wave_any.get(b).copied().flatten().is_some())
                .collect()
        };
    let exec_branches: std::collections::HashSet<usize> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            matches!(b.exit, ir::Exit::Branch { .. })
                && b.insts
                    .last()
                    .is_some_and(|i| matches!(i.name(), "s_cbranch_execz" | "s_cbranch_execnz"))
        })
        .map(|(i, _)| i)
        .collect();
    let wide_exec = |exec_branches: &std::collections::HashSet<usize>| {
        match structure::structure_wide(&p, exec_branches) {
            Ok(st) => {
                let more = wave_wide_branches(&p, &st);
                if more.is_subset(exec_branches) {
                    Ok(st)
                } else {
                    let all: std::collections::HashSet<usize> =
                        exec_branches.union(&more).copied().collect();
                    structure::structure_wide(&p, &all)
                }
            }
            e => e,
        }
    };
    let widens_exec = {
        let code = native.patched_code();
        crate::gfx10::decode(&code).is_ok_and(|list| {
            list.iter().any(|i| {
                let Some(name) = i.name() else { return false };
                let crate::gfx10::Fields::Sop { dst, src, .. } = i.fields(true) else {
                    return false;
                };
                src.iter()
                    .any(|s| matches!(s, crate::gfx10::Operand::Const(193)))
                    && (name.contains("saveexec")
                        || matches!(dst, Some(crate::gfx10::Operand::Scalar { code: 126, .. })))
            })
        })
    };
    let st = if widens_exec {
        wide_exec(&exec_branches)?
    } else {
        match structure::structure(&p) {
            Err(ShaderError::Isa {
                reason: "lane conditions too large",
                ..
            }) => wide_exec(&exec_branches)?,
            Ok(st) => {
                let wide = wave_wide_branches(&p, &st);
                if wide.is_empty() {
                    st
                } else {
                    structure::structure_wide(&p, &wide)?
                }
            }
            Err(e) => return Err(e),
        }
    };
    let io = io::raise(&p, &f)?;
    let res = resource::track(&p, &f.layout, f.stage, Some(&st))?;
    let (shader, _) = emit_program(c, &f, &p, &st, &io, &res)?;
    Ok(shader)
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
///
/// A program whose console waves are the host's (the first arm below) is taken wave-wide in
/// a group of several waves too: each wave then takes a widened branch on its own, as the
/// console's waves do, and nothing has the waves meet. That holds only while no group
/// barrier (`s_barrier`) of the program stands in a widened branch's region: a wave that does
/// not enter would leave the others waiting there. Such a program is not widened
/// ([`BARRIER_IN_WIDE`]); `emit_forms` then goes on with the program's other forms.
///
/// `per_lane_resources`: the resources are tracked on the per-lane form of the program
/// instead of the widened one. A waterfall loop is proven on what a lane knows where it
/// enters the loop ([`resource::track`]); inside a widened branch a lane knows nothing of
/// its own EXEC bit, the proof fails, and the loop's first-lane read would be exchanged
/// between the host waves inside a loop each lane leaves on its own. The loop is the same
/// console code either way: a lane in EXEC is served on the pass that reads its own value,
/// and a lane outside EXEC (which the per-lane form does not bring there) has every
/// instruction of the loop masked off and leaves after one pass.
fn widen_can_run(native: &NativeProgram) -> Result<(), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && host_uses_wave32()) => Ok(()),
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => Ok(()),
        _ => Err(NOT),
    }
}

/// [`widen`] seeded from an already-run per-lane attempt `(st, io, res)` that left `initial_needs`:
/// skips re-running the un-widened `wide = {}` iteration and reuses `io`.
#[allow(clippy::too_many_arguments)]
fn widen_seeded(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
    initial: Result<(HostShader, Option<u32>), ShaderError>,
    initial_needs: &[usize],
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_can_run(native)?;
    if initial_needs.is_empty() {
        #[cfg(test)]
        {
            WIDENED.set(0);
            WIDEN_PASSES.set(0);
        }
        return initial;
    }
    let wide: std::collections::HashSet<usize> =
        lower::branches_around_of(p, st, res, initial_needs)
            .unwrap_or_default()
            .into_iter()
            .collect();
    if wide.is_empty() {
        #[cfg(test)]
        {
            WIDENED.set(0);
            WIDEN_PASSES.set(0);
        }
        return initial;
    }
    widen_loop(c, native, p, io, None, wide)
}

/// A program's per-lane form, its I/O, and its resources tracked on that form ([`widen`],
/// `50-larp-nerr 54ea8fa`, W9D-13).
type Known<'a> = (&'a structure::Structured, &'a io::Io, &'a resource::Resources);

fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    known: Option<Known<'_>>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_with(
        c,
        native,
        p,
        per_lane_resources,
        std::collections::HashSet::new(),
        known,
    )
}

fn widen_with(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    per_lane_resources: bool,
    seed: std::collections::HashSet<usize>,
    known: Option<Known<'_>>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_can_run(native)?;
    let raised;
    let io = match known {
        Some((_, io, _)) => io,
        None => {
            raised = io::raise(p, native)?;
            &raised
        }
    };
    let tracked_per_lane;
    let per_lane = match (per_lane_resources, known) {
        (false, _) => None,
        (true, Some((_, _, res))) => Some(res),
        (true, None) => {
            let st = structure::structure(p)?;
            tracked_per_lane = resource::track(p, &native.layout, native.stage, Some(&st))?;
            Some(&tracked_per_lane)
        }
    };
    widen_loop_with_known(c, native, p, io, per_lane, seed, known)
}

/// Register-waterfall self-loops (`37-legend a3be0e2`, W9D-11): single-block
/// `v_readfirstlane_b32` + `v_movrels_b32` + `s_cbranch_execnz` backedges must widen so
/// both halves of a Wave64 console wave take retry iterations together on Wave32 hosts.
fn register_waterfalls(p: &ir::Program) -> Vec<usize> {
    p.blocks
        .iter()
        .enumerate()
        .filter_map(|(b, block)| {
            (matches!(block.exit, ir::Exit::Branch { taken, .. } if taken == b)
                && block.insts.last().is_some_and(|i| i.name() == "s_cbranch_execnz")
                && block.insts.iter().any(|i| i.name() == "v_readfirstlane_b32")
                && block.insts.iter().any(|i| i.name() == "v_movrels_b32"))
                .then_some(b)
        })
        .collect()
}

fn widen_loop(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    io: &io::Io,
    per_lane: Option<&resource::Resources>,
    wide: std::collections::HashSet<usize>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    widen_loop_with_known(c, native, p, io, per_lane, wide, None)
}

fn widen_loop_with_known(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    io: &io::Io,
    per_lane: Option<&resource::Resources>,
    mut wide: std::collections::HashSet<usize>,
    known: Option<Known<'_>>,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    // (a thread group of several console waves: see above)
    let several_waves = match native.io {
        crate::native::StageIo::Cs(cs) => {
            cs.threads.iter().product::<u32>() > if native.wave64 { 64 } else { 32 }
        }
        _ => false,
    };
    #[cfg(test)]
    let mut passes = 0usize;
    loop {
        #[cfg(test)]
        {
            passes += 1;
        }
        let first = known.filter(|_| wide.is_empty());
        let made_st;
        let st = match first {
            Some((st, _, _)) => st,
            None => {
                made_st = structure::structure_wide(p, &wide)?;
                &made_st
            }
        };
        if several_waves && barrier_in_wide(p, st, &wide) {
            return Err(BARRIER_IN_WIDE);
        }
        let tracked;
        let res = match (per_lane, first) {
            (Some(res), _) | (None, Some((_, _, res))) => res,
            (None, None) => {
                tracked = resource::track(p, &native.layout, native.stage, Some(st))?;
                &tracked
            }
        };
        lower::take_needs();
        let r = emit_program(c, native, p, st, io, res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = !needs.is_empty()
            && (matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK)
                || matches!(&r, Ok((_, Some(64)))));
        if !stuck {
            // The console-wave form ([`lower::with_made`]) gives every thread the console
            // wave's scalars only if none written where some lanes run is read where the
            // others run too (a thread that skipped the writer would hold another value):
            // refused otherwise.
            if lower::made_on() && r.is_ok() {
                let escapes = lower::scalar_escapes(p, st);
                if escapes.is_none_or(|e| !e.is_empty()) {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a scalar written where some lanes run, read where the others run",
                    });
                }
            }
            if let Ok((shader, _)) = &r
                && !wide.is_empty()
            {
                replay::record_if_active(
                    c,
                    native,
                    shader,
                    replay::Form::Wide(st.wide.iter().copied().collect()),
                );
            }
            #[cfg(test)]
            {
                WIDENED.set(wide.len());
                WIDEN_PASSES.set(passes);
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around_of(p, st, res, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            #[cfg(test)]
            {
                WIDENED.set(wide.len());
                WIDEN_PASSES.set(passes);
            }
            return r;
        }
        wide.extend(more);
    }
}

/// The bits of a corner's vertex index in a mesh primitive export. The hardware's export
/// gives each corner ten bits: a 9-bit index and above it the corner's edge flag (bits 9,
/// 19 and 29), which is no part of the index. `LARP_MESH_EDGE_FLAGS=1` reads it so;
/// without it all ten bits are taken as the index, and a primitive with an edge flag set
/// names a vertex past the declared count and is culled.
fn corner_index_mask() -> u32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("LARP_MESH_EDGE_FLAGS").is_some_and(|v| v == "1")) {
        0x1FF
    } else {
        0x3FF
    }
}

/// A console wave64 compute program for a host of 32-lane waves, exact and without a group
/// barrier in its body: the program as the console runs it, each host thread running two
/// console lanes.
///
/// Every branch on a lane mask is taken by the whole wave ([`structure::structure_wide`]
/// with all of them), so the lanes of a wave stay together from the first instruction to the
/// last as on the console, EXEC is a guard on each vector instruction, and a scalar register
/// holds the wave's one value. Lowered as for a host of 64-lane waves, that is the console's
/// program lane for lane. [`lower::with_lane_pairs`] then gives each host thread lanes `n` and
/// `n + 32` of a console wave: a host wave of 32 holds all 64, and a ballot, a reduction, a
/// first-lane read is the console wave's without anything crossing between host waves.
///
/// For a thread group of whole console waves that uses no group memory (the console waves of
/// a group then share nothing; each is a host wave of the group's `threads / 2` host
/// threads).
fn lane_pairs(c: &Container, native: &NativeProgram, p: &ir::Program) -> Result<(HostShader, Option<u32>), ShaderError> {
    let per_lane = structure::structure(p)?;
    let wide: std::collections::HashSet<usize> =
        (0..p.blocks.len()).filter(|&b| per_lane.wave_any.get(b).copied().flatten().is_some()).collect();
    let st = structure::structure_wide(p, &wide)?;
    let io = io::raise(p, native)?;
    let res = match resource::track(p, &native.layout, native.stage, Some(&st)) {
        Ok(res) => res,
        Err(_) => resource::track(p, &native.layout, native.stage, Some(&per_lane))?,
    };
    lower::take_needs();
    let r = lower::with_lane_pairs(|| emit_program(c, native, p, &st, &io, &res));
    lower::take_needs();
    r
}

/// Tries stripping only the early-outs and pure `s_cbranch_execz` skips whose guarded region
/// contains a machine byte offset that blocked lowering, growing the offset set across up to 6
/// fixpoint rounds so unrelated per-lane skips remain intact (`14-minixs` `LARP_SELECTIVE_SKIPS`).
fn try_selective_skips(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    deep: bool,
    use_local_waves: bool,
    seed: &std::collections::HashSet<usize>,
    done: impl Fn(&Result<(HostShader, Option<u32>), ShaderError>) -> bool,
) -> Option<HostShader> {
    if seed.is_empty() {
        return None;
    }
    let mut need = seed.clone();
    for _ in 0..6 {
        let Some(cur_p) = ir::without_skips_for(p, deep, Some(&need)) else {
            return None;
        };
        let Ok(st) = structure::structure(&cur_p) else {
            return None;
        };
        if use_local_waves && lower::wave_local(&cur_p, &st).is_err() {
            return None;
        }
        let Ok(io) = io::raise(&cur_p, native) else {
            return None;
        };
        let Ok(res) = resource::track(&cur_p, &native.layout, native.stage, Some(&st)) else {
            return None;
        };
        lower::take_needs();
        let again = if use_local_waves {
            lower::with_local_waves(|| emit_program(c, native, &cur_p, &st, &io, &res))
        } else {
            emit_program(c, native, &cur_p, &st, &io, &res)
        };
        let more_needs = lower::take_needs();
        if done(&again) {
            return again.ok().map(|(shader, _)| shader);
        }
        let before = need.len();
        for b in more_needs {
            if let Some(blk) = cur_p.blocks.get(b) {
                need.insert(blk.offset);
            }
        }
        if let Err(ShaderError::Unsupported { offset, what }) = &again
            && *offset != 0
            && (lower::needs_every_lane(what) || *what == lower::LANE_MASK)
        {
            need.insert(*offset);
        }
        if need.len() == before {
            return None;
        }
    }
    None
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    if pixel && legacy::bary::drops_barycentrics() {
        inputs.retain(|e| e.kind != 28);
    }
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as the console container's PSV0 declares it, falling back
    // to DXC's defaults when no PSV0 is present; pixel inputs that are read
    // also get the mode their barycentrics say.
    let psv_modes = c
        .part(FourCC::PSV0)
        .and_then(|p| psv_interps(p.data, pixel));
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        let from_psv = psv_modes.as_ref().and_then(|m| {
            let key = match e.row {
                Some(r) => (true, r, e.col, 0),
                None => (false, 0, 0, e.kind),
            };
            m.get(&key).copied().filter(|&mode| mode != 0)
        });
        e.interp = from_psv.unwrap_or(match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        });
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            if !matches!(e.interp, 5 | 7) {
                e.interp = 5;
            }
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let parts = lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
    };
    let mut l = lower::with_idle_lds_reads(by_hash::idle_lds_reads(c), || {
        lower::with_idle_raw_loads(by_hash::idle_raw_loads(c), || lower::lower(&parts))
    })?;
    if l.split_lds_atomics {
        SPLIT_LDS_ATOMIC_FORMS.with_borrow_mut(|forms| forms.push(l.dxil.clone()));
    }
    f16native::attempt(&l.dxil, std::mem::take(&mut l.f16_sites));
    LAST_STORE_PROVENANCE.with(|s| *s.borrow_mut() = Some(l.store_provenance));
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter = comparison_filter(s.filter);
                }
                s
            })
            .collect(),
        global_samplers_mask: l.global_samplers_mask,
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        half_accesses: l.half_accesses,
        lds_meetings: l.lds_meetings,
        constant_reads: l.constant_reads,
        slot_views: l.slot_views,
        user_data_reg: l.user_data_reg,
        packed_t252: l.packed_t252,
        direct_constants: l.direct_constants,
        direct_manifest: last_direct_binding_manifest(),
    };
    Ok((shader, wave_size))
}

/// Per-element interpolation modes from a console container's `PSV0` part,
/// keyed by `(allocated, row, col, unallocated_kind)`.
fn psv_interps(
    d: &[u8],
    inputs: bool,
) -> Option<std::collections::HashMap<(bool, u32, u8, u8), u8>> {
    use crate::dxbc::u32_at;
    let info_sz = u32_at(d, 0).ok()? as usize;
    if info_sz < 36 || 4 + info_sz > d.len() {
        return None;
    }
    let in_el = usize::from(*d.get(4 + 28)?);
    let out_el = usize::from(*d.get(4 + 29)?);
    let mut pos = 4 + info_sz;
    let res_cnt = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if res_cnt > 0 {
        let res_sz = u32_at(d, pos).ok()? as usize;
        pos = pos.checked_add(4)?.checked_add(res_cnt.checked_mul(res_sz)?)?;
    }
    let str_len = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(str_len)?;
    let idx_cnt = u32_at(d, pos).ok()? as usize;
    pos = pos.checked_add(4)?.checked_add(idx_cnt.checked_mul(4)?)?;
    if pos >= d.len() {
        return Some(std::collections::HashMap::new());
    }
    let el_sz = u32_at(d, pos).ok()? as usize;
    pos += 4;
    if el_sz < 14 {
        return None;
    }
    let (start, count) = if inputs { (0, in_el) } else { (in_el, out_el) };
    let end = start.checked_add(count)?;
    if pos.checked_add(end.checked_mul(el_sz)?)? > d.len() {
        return None;
    }
    let mut out = std::collections::HashMap::with_capacity(count);
    for k in start..end {
        let e = &d[pos + k * el_sz..pos + (k + 1) * el_sz];
        let alloc = e[10] >> 6 & 1 != 0;
        let key = if alloc {
            (true, u32::from(e[9]), (e[10] >> 4) & 3, 0)
        } else {
            (false, 0, 0, e[11])
        };
        out.insert(key, e[13]);
    }
    Some(out)
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod wave5b_tests {
    use super::*;

    #[test]
    #[ignore = "requires LARP_TEST_TOP_CS_DIR with unpacked game .cdxil containers"]
    fn top_cs_containers_translate_and_validate() {
        let dir = std::env::var("LARP_TEST_TOP_CS_DIR")
            .expect("set LARP_TEST_TOP_CS_DIR to a directory of .cdxil containers");
        let out_dir = std::env::var("LARP_TEST_TOP_CS_OUT").ok();
        if let Some(ref d) = out_dir {
            std::fs::create_dir_all(d).expect("create LARP_TEST_TOP_CS_OUT");
        }
        set_host_vendor(0x10DE);
        set_host_nvidia(true);
        set_host_max_wave(32);
        set_host_native_16bit(true);
        let path = validator::Validator::default_path()
            .expect("dxil.dll not found via Windows SDK default_path");
        let mut val = validator::Validator::load(Some(&path)).expect("load dxil.dll");
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "cdxil"))
            .collect();
        entries.sort_by_key(|e| e.file_name());
        assert!(!entries.is_empty(), "no .cdxil files in {dir}");
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = std::fs::read(entry.path()).expect("read container");
            let mut res = translate(&bytes)
                .unwrap_or_else(|e| panic!("{name}: translate failed: {e}"));
            val.validate(&mut res.dxil)
                .unwrap_or_else(|e| panic!("{name}: dxil.dll validation failed: {e}"));
            let old_path = entry.path().with_extension("dxil");
            let old_len = std::fs::metadata(&old_path).map(|m| m.len()).unwrap_or(0);
            if let Some(ref d) = out_dir {
                let dst = std::path::Path::new(d)
                    .join(entry.path().file_name().unwrap())
                    .with_extension("dxil");
                std::fs::write(&dst, &res.dxil).expect("write new dxil");
            }
            eprintln!(
                "VALIDATED {name}: old={}B -> new={}B ({:+}B)",
                old_len,
                res.dxil.len(),
                res.dxil.len() as i64 - old_len as i64,
            );
        }
    }
}

#[cfg(test)]
mod live_quads_host_tests {
    use super::*;

    #[test]
    fn live_quads_and_kills_go_on_host_defaults_split_intel_from_amd() {
        const NVIDIA: u32 = 0x10DE;
        const SAMPLE_HASH: u64 = 0x0123_4567_89ab_cdef;

        // (vendor, wine, expect_no_live_quads, expect_kills_go_on)
        let cases = [
            (NVIDIA, false, false, false),
            (NVIDIA, true, false, false),
            (AMD, false, true, true),
            (AMD, true, false, false),
            (INTEL, false, true, false),
            (INTEL, true, false, false),
            (0, false, false, false),
        ];
        for (vendor, wine, want_nlq, want_kgo) in cases {
            assert_eq!(
                live_quads_host_for(vendor, wine),
                want_nlq,
                "live_quads_host_for({vendor:#06x}, wine={wine})"
            );
            assert_eq!(
                kills_go_on_host_for(vendor, wine),
                want_kgo,
                "kills_go_on_host_for({vendor:#06x}, wine={wine})"
            );
        }

        let intel_nlq = live_quads_host_for(INTEL, false);
        let intel_kgo = kills_go_on_host_for(INTEL, false);
        assert!(NoLiveQuads::ByHost.takes(intel_nlq, SAMPLE_HASH));
        assert_eq!(NoLiveQuads::ByHost.key(intel_nlq).as_deref(), Some("all"));
        assert!(!kills_go_on_takes_on(&NoLiveQuads::ByHost, intel_kgo, false, SAMPLE_HASH));
        assert!(!kills_go_on_takes_on(&NoLiveQuads::All, intel_kgo, false, SAMPLE_HASH));
        assert_eq!(kills_go_on_key_of(&NoLiveQuads::ByHost, intel_kgo, false), None);

        let amd_kgo = kills_go_on_host_for(AMD, false);
        assert!(kills_go_on_takes_on(&NoLiveQuads::ByHost, amd_kgo, false, SAMPLE_HASH));
        assert!(!kills_go_on_takes_on(&NoLiveQuads::ByHost, amd_kgo, true, SAMPLE_HASH));
        assert!(!kills_go_on_takes_on(
            &NoLiveQuads::ByHost,
            amd_kgo,
            false,
            0xb8ca_32a6_899b_87fb,
        ));
        assert!(kills_go_on_takes_on(
            &NoLiveQuads::All,
            amd_kgo,
            false,
            0xb8ca_32a6_899b_87fb,
        ));
        assert!(AMD_UNSAFE_KILLS_GO_ON.windows(2).all(|w| w[0] < w[1]));
        let by_host_key = kills_go_on_key_of(&NoLiveQuads::ByHost, amd_kgo, false).unwrap();
        let all_key = kills_go_on_key_of(&NoLiveQuads::All, amd_kgo, false).unwrap();
        assert_ne!(by_host_key, all_key, "ByHost key must not alias explicit all");
        assert_eq!(all_key, "all");
        for hash in AMD_UNSAFE_KILLS_GO_ON {
            assert!(
                by_host_key.contains(&format!("{hash:016x}")),
                "ByHost key must embed {hash:016x}: {by_host_key}"
            );
        }
        assert_eq!(kills_go_on_key_of(&NoLiveQuads::ByHost, amd_kgo, true), None);

        assert!(NoLiveQuads::ByHost.said(INTEL, false).contains("Intel cards under Windows"));
        assert!(NoLiveQuads::ByHost.said(AMD, false).contains("AMD cards under Windows"));
        assert!(NoLiveQuads::ByHost.said(INTEL, true).contains("an Intel card under Wine"));
    }
}

#[cfg(test)]
mod cache_key_completeness_tests {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    fn collect_rs_files(base: &Path, dir: &Path, out: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect_rs_files(base, &path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.insert(
                    path.strip_prefix(base)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
            }
        }
    }

    fn core_source_paths(crate_root: &Path) -> BTreeSet<String> {
        let lib = std::fs::read_to_string(crate_root.join("src/lib.rs")).unwrap();
        let start = lib.find("pub fn sources()").unwrap();
        let body = &lib[start..];
        let end = body.find("\n}").unwrap();
        body[..end]
            .split("include_str!(\"")
            .skip(1)
            .map(|rest| rest[..rest.find('"').unwrap()].to_owned())
            .collect()
    }

    /// Verifies that every `.rs` source file under `crates/larp-shader/src/` that
    /// participates in shader translation is covered by the cache fingerprint/hash list
    /// (`crate::sources()` -> `crate::SOURCES`, `crate::SCOPED_DIGESTS`, `emit::amd::source()`,
    /// or per-program hash tables under `emit/by_hash/` and `emit/sites/`), so future
    /// translator edits can never silently produce stale shader caches (`04-jaxe 0401b6b`,
    /// `W12E-3a`).
    #[test]
    fn every_translator_file_is_keyed() {
        /// Modules compiled strictly under `#[cfg(test)]` (zero production translation code).
        const TEST_ONLY: &[&str] = &[
            "emit/buffer_tests.rs",
            "emit/widen_tests.rs",
            "ir/tests.rs",
        ];
        /// Metadata/switch-registry module kept outside `larp_shader::sources()` so
        /// registering new metadata constants or default-OFF switches never busts
        /// unaffected shader caches.
        const METADATA_ONLY: &[&str] = &["meta.rs"];
        /// AMD-only policy file hashed into the cache key exclusively on AMD hosts via
        /// `emit::amd::source()`.
        const AMD_ONLY: &str = "emit/amd.rs";

        let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let src_dir = crate_root.join("src");
        let mut on_disk = BTreeSet::new();
        collect_rs_files(&src_dir, &src_dir, &mut on_disk);

        let core = core_source_paths(&crate_root);
        let scoped: BTreeSet<String> = crate::SCOPED_DIGESTS
            .iter()
            .map(|(path, _)| (*path).to_owned())
            .collect();

        assert_eq!(
            core.len(),
            crate::sources().len(),
            "lib.rs::sources() duplicate or unparsed entry"
        );
        assert_eq!(
            crate::SOURCE_FILES.parse::<usize>().unwrap(),
            core.len(),
            "LARP_SHADER_SOURCE_FILES must match lib.rs::sources()"
        );
        assert!(
            !crate::emit::amd::source().is_empty(),
            "emit::amd::source() must expose emit/amd.rs for AMD cache keys"
        );

        let overlap: Vec<&String> = core.intersection(&scoped).collect();
        assert!(
            overlap.is_empty(),
            "files listed in both sources() and SCOPED_DIGESTS: {overlap:?}"
        );
        assert!(
            !core.contains(AMD_ONLY) && !scoped.contains(AMD_ONLY),
            "{AMD_ONLY} must stay isolated to emit::amd::source() (zero NVIDIA/Intel rebuilds)"
        );

        let stale_core: Vec<&String> = core.difference(&on_disk).collect();
        assert!(stale_core.is_empty(), "sources() names missing files: {stale_core:?}");
        let stale_scoped: Vec<&String> = scoped.difference(&on_disk).collect();
        assert!(
            stale_scoped.is_empty(),
            "SCOPED_DIGESTS names missing files: {stale_scoped:?}"
        );

        let is_hash_table =
            |f: &str| f.starts_with("emit/by_hash/") || f.starts_with("emit/sites/");
        let missing: Vec<&String> = on_disk
            .iter()
            .filter(|f| {
                let s = f.as_str();
                !core.contains(s)
                    && !scoped.contains(s)
                    && s != AMD_ONLY
                    && !is_hash_table(s)
                    && !TEST_ONLY.contains(&s)
                    && !METADATA_ONLY.contains(&s)
            })
            .collect();
        assert!(
            missing.is_empty(),
            "translator source files missing from cache key (add to lib.rs::sources() or build.rs::SCOPED_SOURCES): {missing:?}"
        );
    }

    /// Guards against drift between `build.rs::SCOPED_SOURCES` (`crate::SCOPED_DIGESTS`)
    /// and the `gates` array in `emit/by_hash.rs` (`V7-A7a`).
    #[test]
    fn scoped_gates_match_scoped_digests_one_to_one() {
        let gate_names = super::by_hash::scoped_gate_names();
        let gate_set: BTreeSet<&str> = gate_names.iter().copied().collect();
        assert_eq!(
            gate_names.len(),
            gate_set.len(),
            "duplicate entries in by_hash::scoped_gates: {gate_names:?}"
        );
        let scoped_set: BTreeSet<&str> = crate::SCOPED_DIGESTS
            .iter()
            .map(|(name, _)| *name)
            .collect();
        assert_eq!(
            gate_set, scoped_set,
            "by_hash::scoped_gates must match crate::SCOPED_DIGESTS 1-to-1"
        );
    }

    /// Ensures `emit/legacy/*` never invalidate modern (`legacy::mask() == 0`) shaders,
    /// each legacy flag opens only its governed files, and `emit/bvh_lift.rs` stays gated
    /// to BVH / `all` shaders when `LARP_AUTO_BVH_LIFT != 0` (`V7-A7a`).
    #[test]
    fn scoped_legacy_and_bvh_gates_stay_isolated() {
        use super::bvh_lift::{LiftMode, TEST_AUTO_BVH_LIFT};
        use super::legacy::{LegacyShaderConfig, with_config};
        use crate::native::{ComputeIo, HwStage, MeshIo, NativeProgram, StageIo};

        struct LiftGuard(Option<LiftMode>);
        impl Drop for LiftGuard {
            fn drop(&mut self) {
                TEST_AUTO_BVH_LIFT.set(self.0);
            }
        }
        let with_lift = |mode: LiftMode, f: &dyn Fn()| {
            let _g = LiftGuard(TEST_AUTO_BVH_LIFT.replace(Some(mode)));
            f();
        };
        let gate_on = |prog: Option<&NativeProgram>, sited: bool, name: &str| -> bool {
            super::by_hash::scoped_gates_for_test(0, prog, sited, false)
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1
        };
        let prog = |stage: HwStage, io: StageIo, code: Vec<u8>| NativeProgram {
            stage,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io,
            code,
        };
        let mesh_io = || {
            StageIo::Ms(MeshIo {
                outputs: Vec::new(),
                clip_cntl: 0,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                lds_bytes: 0,
            })
        };
        let ps_io = || StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask: 0,
            patches: Vec::new(),
        };
        let vs_io = || StageIo::Vs {
            inputs: Vec::new(),
            outputs: Vec::new(),
        };
        let cs_io = || StageIo::Cs(ComputeIo { rsrc2: 0, threads: [32, 1, 1] });

        let endpgm = 0xBF81_0000_u32.to_le_bytes().to_vec();
        let ps = prog(HwStage::Ps, ps_io(), endpgm.clone());
        let vs = prog(HwStage::Vs, vs_io(), endpgm.clone());
        let ms = prog(HwStage::Ms, mesh_io(), endpgm.clone());
        let cs = prog(HwStage::Cs, cs_io(), endpgm);
        // Undecodable byte sequence yields `Features::ALL` (fail-closed `features.bvh == true`).
        let bvh_cs = prog(HwStage::Cs, cs_io(), vec![0xFF]);

        // Modern GPU (`mask == 0`): zero legacy invalidation even for `sited` or `None`.
        with_config(LegacyShaderConfig::default(), || {
            for (p, sited) in [
                (Some(&ps), false),
                (Some(&vs), false),
                (Some(&ms), false),
                (Some(&cs), false),
                (Some(&bvh_cs), false),
                (Some(&ps), true),
                (None, false),
            ] {
                for name in [
                    "emit/legacy/bary.rs",
                    "emit/legacy/mesh_corner.rs",
                    "emit/legacy/mesh_expand.rs",
                    "emit/legacy/mod.rs",
                ] {
                    assert!(!gate_on(p, sited, name), "{name} must stay off when legacy mask == 0");
                }
            }
        });

        // `bvh_lift.rs`: off on non-BVH shaders, on for BVH / sited / None, off when LiftMode::Off.
        with_lift(LiftMode::Auto, &|| {
            assert!(!gate_on(Some(&ps), false, "emit/bvh_lift.rs"));
            assert!(!gate_on(Some(&cs), false, "emit/bvh_lift.rs"));
            assert!(gate_on(Some(&bvh_cs), false, "emit/bvh_lift.rs"));
            assert!(gate_on(Some(&ps), true, "emit/bvh_lift.rs"));
            assert!(gate_on(None, false, "emit/bvh_lift.rs"));
        });
        with_lift(LiftMode::Off, &|| {
            assert!(!gate_on(Some(&bvh_cs), false, "emit/bvh_lift.rs"));
            assert!(gate_on(Some(&ps), true, "emit/bvh_lift.rs"));
            assert!(gate_on(None, false, "emit/bvh_lift.rs"));
        });

        // `mesh_emul`: only `Ms` (and `None`) open `mesh_corner`, `mesh_expand`, `legacy/mod`.
        with_config(
            LegacyShaderConfig {
                mesh_emul: true,
                ..Default::default()
            },
            || {
                assert!(gate_on(Some(&ms), false, "emit/legacy/mesh_corner.rs"));
                assert!(gate_on(Some(&ms), false, "emit/legacy/mesh_expand.rs"));
                assert!(gate_on(Some(&ms), false, "emit/legacy/mod.rs"));
                assert!(gate_on(None, false, "emit/legacy/mesh_corner.rs"));
                assert!(!gate_on(Some(&ps), false, "emit/legacy/mesh_corner.rs"));
                assert!(!gate_on(Some(&cs), false, "emit/legacy/mesh_expand.rs"));
                assert!(!gate_on(Some(&cs), false, "emit/legacy/mod.rs"));
                assert!(!gate_on(Some(&ms), false, "emit/legacy/bary.rs"));
            },
        );

        // `bary_compat` (NoGs): `Ps` opens `bary.rs` + `legacy/mod.rs`; `Vs`/`Ms`/`Cs` stay closed.
        with_config(
            LegacyShaderConfig {
                bary_compat: true,
                ..Default::default()
            },
            || {
                assert!(gate_on(Some(&ps), false, "emit/legacy/bary.rs"));
                assert!(gate_on(Some(&ps), false, "emit/legacy/mod.rs"));
                assert!(!gate_on(Some(&vs), false, "emit/legacy/bary.rs"));
                assert!(!gate_on(Some(&ms), false, "emit/legacy/bary.rs"));
                assert!(!gate_on(Some(&cs), false, "emit/legacy/bary.rs"));
            },
        );

        // `bary_compat` + `bary_exact` + `mesh_emul`: `Ps`, `Vs`, and `Ms` open `bary.rs`; `Cs` stays closed.
        with_config(
            LegacyShaderConfig {
                mesh_emul: true,
                bary_compat: true,
                bary_exact: true,
                ..Default::default()
            },
            || {
                assert!(gate_on(Some(&ps), false, "emit/legacy/bary.rs"));
                assert!(gate_on(Some(&vs), false, "emit/legacy/bary.rs"));
                assert!(gate_on(Some(&ms), false, "emit/legacy/bary.rs"));
                assert!(!gate_on(Some(&cs), false, "emit/legacy/bary.rs"));
            },
        );

        // `no_native_16bit`: opens `legacy/mod.rs` across stages, leaves `bary`/mesh files closed.
        with_config(
            LegacyShaderConfig {
                no_native_16bit: true,
                ..Default::default()
            },
            || {
                assert!(gate_on(Some(&cs), false, "emit/legacy/mod.rs"));
                assert!(!gate_on(Some(&ms), false, "emit/legacy/mesh_corner.rs"));
                assert!(!gate_on(Some(&ps), false, "emit/legacy/bary.rs"));
            },
        );

        // `no_rt_miss`: opens `legacy/mod.rs` only for `all || features.bvh`.
        with_config(
            LegacyShaderConfig {
                no_rt_miss: true,
                ..Default::default()
            },
            || {
                assert!(!gate_on(Some(&cs), false, "emit/legacy/mod.rs"));
                assert!(gate_on(Some(&bvh_cs), false, "emit/legacy/mod.rs"));
                assert!(gate_on(Some(&ps), true, "emit/legacy/mod.rs"));
                assert!(gate_on(None, false, "emit/legacy/mod.rs"));
            },
        );
    }

    #[test]
    fn sink_lca_and_sink_lca_enabled_agree_for_unset_zero_and_one() {
        use crate::emit::by_hash::tune_table::SinkLcaMode;
        use crate::emit::{
            parse_explicit_off_env, parse_sink_lca_env, sink_lca, sink_lca_enabled,
            sink_lca_enabled_for, sink_lca_explicitly_off,
        };

        // Truth table across env spellings and tune_table overrides:
        for (raw, want_on, want_off) in [
            (None, false, false),
            (Some(""), false, false),
            (Some("0"), false, true),
            (Some("OFF"), false, true),
            (Some(" false "), false, true),
            (Some("no"), false, true),
            (Some("1"), true, false),
            (Some("yes"), true, false),
            (Some("nope"), false, false),
        ] {
            let env_on = parse_sink_lca_env(raw);
            let env_off = parse_explicit_off_env(raw);
            assert_eq!((env_on, env_off), (want_on, want_off), "raw={raw:?}");
            assert_eq!(sink_lca_enabled_for(env_on, env_off, None), want_on, "None raw={raw:?}");
            assert!(!sink_lca_enabled_for(env_on, env_off, Some(SinkLcaMode::Off)));
            assert_eq!(
                sink_lca_enabled_for(env_on, env_off, Some(SinkLcaMode::Full)),
                !want_off,
                "Full raw={raw:?}"
            );
            assert_eq!(
                sink_lca_enabled_for(env_on, env_off, Some(SinkLcaMode::CbvOnly)),
                !want_off,
                "CbvOnly raw={raw:?}"
            );
        }

        // Subprocess check on the real OnceLock-backed `sink_lca()` and `sink_lca_enabled()`.
        if let Ok(expect) = std::env::var("LARP_TEST_SINK_LCA_EXPECT") {
            let (want_on, want_off) = match expect.as_str() {
                "unset" | "nope" => (false, false),
                "off" => (false, true),
                "on" => (true, false),
                other => panic!("unexpected LARP_TEST_SINK_LCA_EXPECT={other}"),
            };
            assert_eq!(sink_lca(), want_on);
            assert_eq!(sink_lca_explicitly_off(), want_off);
            assert_eq!(sink_lca_enabled(), sink_lca());
            return;
        }

        let (_, here) = module_path!().split_once("::").unwrap();
        let inner = format!("{here}::sink_lca_and_sink_lca_enabled_agree_for_unset_zero_and_one");
        for (raw, expect) in [
            (None, "unset"),
            (Some("0"), "off"),
            (Some("OFF"), "off"),
            (Some("1"), "on"),
            (Some("yes"), "on"),
            (Some("nope"), "nope"),
        ] {
            let mut run = std::process::Command::new(std::env::current_exe().unwrap());
            run.args([inner.as_str(), "--exact", "--test-threads=1"]);
            run.env("LARP_TEST_SINK_LCA_EXPECT", expect);
            run.env("LARP_SHADER_TUNE_JSON", "0");
            match raw {
                Some(v) => run.env("LARP_SHADER_SINK_LCA", v),
                None => run.env_remove("LARP_SHADER_SINK_LCA"),
            };
            let out = run.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "raw={raw:?} expect={expect}: {stdout}"
            );
        }
    }

    #[test]
    fn w14d8_amd_rdna2_rdna3_default_off_for_d2_and_w32_pressure() {
        use super::amd::{self, Generation};
        use super::{
            parse_bool_env_str, shader_d2, w32_pressure_hoist_enabled, w32_pressure_v2_enabled,
        };
        for (generation, want_default) in [
            (Generation::Rdna2, false),
            (Generation::Rdna3, false),
            (Generation::Rdna4, true),
            (Generation::NotAmd, true),
            (Generation::Other, true),
            (Generation::Older, true),
        ] {
            let resolve = |raw| parse_bool_env_str(raw).unwrap_or(!amd::is_rdna2_or_3_gen(generation));
            assert_eq!(resolve(None), want_default, "{generation:?} unset");
            assert_eq!(resolve(Some("")), want_default, "{generation:?} empty");
            assert!(resolve(Some("1")), "{generation:?} =1 override");
            assert!(resolve(Some("on")), "{generation:?} =on override");
            assert!(!resolve(Some("0")), "{generation:?} =0 override");
            assert!(!resolve(Some("off")), "{generation:?} =off override");
        }

        if let Ok(expect) = std::env::var("LARP_TEST_W14D8_EXPECT") {
            let check = |amd: bool, rdna2: bool, expected: bool| {
                let prev_amd = super::lower::TEST_HOST_AMD.replace(Some(amd));
                let prev_rdna2 = super::lower::TEST_HOST_RDNA2.replace(Some(rdna2));
                let got = (
                    shader_d2(),
                    w32_pressure_hoist_enabled(),
                    w32_pressure_v2_enabled(),
                );
                super::lower::TEST_HOST_RDNA2.set(prev_rdna2);
                super::lower::TEST_HOST_AMD.set(prev_amd);
                assert_eq!(got, (expected, expected, expected), "expect={expect} amd={amd} rdna2={rdna2}");
            };
            match expect.as_str() {
                "unset" => {
                    check(true, true, false);
                    check(false, false, true);
                    check(true, false, true);
                }
                "1" => {
                    check(true, true, true);
                    check(false, false, true);
                    check(true, false, true);
                }
                "0" => {
                    check(true, true, false);
                    check(false, false, false);
                    check(true, false, false);
                }
                other => panic!("unexpected LARP_TEST_W14D8_EXPECT={other}"),
            }
            return;
        }

        let (_, here) = module_path!().split_once("::").unwrap();
        let inner = format!("{here}::w14d8_amd_rdna2_rdna3_default_off_for_d2_and_w32_pressure");
        for (raw, expect) in [(None, "unset"), (Some("1"), "1"), (Some("0"), "0")] {
            let mut run = std::process::Command::new(std::env::current_exe().unwrap());
            run.args([inner.as_str(), "--exact", "--test-threads=1"]);
            run.env("LARP_TEST_W14D8_EXPECT", expect);
            for var in [
                "LARP_SHADER_D2",
                "LARP_W32_PRESSURE_HOIST",
                "LARP_W32_PRESSURE_V2",
            ] {
                match raw {
                    Some(v) => run.env(var, v),
                    None => run.env_remove(var),
                };
            }
            let out = run.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "raw={raw:?} expect={expect}: {stdout}"
            );
        }
    }

    #[test]
    fn quad_mask_ps_pushes_user_zero_and_adds_row_when_wanted() {
        use super::{HostShader, RootType, USER_QUAD_MASK, USER_ZERO, quad_mask_ps};
        let mut part: Vec<u8> = [1u32, 8, 0, 40, 0, 1, 3, 0, 0xf, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        part.extend(b"SV_Position\0");
        let mut first = b"DXBC".to_vec();
        first.extend([0; 16]);
        for v in [1, 44 + part.len() as u32, 1, 36] {
            first.extend(v.to_le_bytes());
        }
        first.extend(b"OSG1");
        first.extend((part.len() as u32).to_le_bytes());
        first.extend(part);

        let emit = |zero: bool| {
            let prev = super::lower::TEST_USER_ZERO.replace(Some(zero));
            let res = quad_mask_ps(&first);
            super::lower::TEST_USER_ZERO.set(prev);
            res.unwrap()
        };
        let (plain, zeroed) = (emit(false), emit(true));
        let dwords = |h: &HostShader| {
            h.user_data
                .iter()
                .map(|u| (u.index, u.root))
                .collect::<Vec<_>>()
        };
        let mask = RootType::Other(USER_QUAD_MASK);
        let zero = RootType::Other(USER_ZERO);
        assert_eq!(dwords(&plain), [(0, mask)]);
        assert_eq!(dwords(&zeroed), [(0, mask), (1, zero)]);
        assert_ne!(plain.dxil, zeroed.dxil, "USER_ZERO path must emit row+zero load");
        if let Ok(mut v) =
            super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
        {
            v.validate(&mut plain.dxil.clone())
                .expect("plain quad_mask_ps DXIL validation failed");
            v.validate(&mut zeroed.dxil.clone())
                .expect("zeroed quad_mask_ps DXIL validation failed");
        }
    }

    #[test]
    fn pascal_driver_workarounds_strictly_gated_to_nvidia_legacy() {
        let std_hashes = [
            0x6297_43ca_4122_96d4u64,
            0xa150_9a88_82a8_9054,
            0xace4_9ab0_2fd5_9ea2,
            0xe52a_e174_2beb_610f,
            0xf04b_f071_260c_6dc8,
        ];
        let nlq_hash = 0x82b7_719a_9232_280bu64;

        let check = |nv: bool, legacy_mask: u8, expect_active: bool| {
            let prev_nv = super::lower::TEST_HOST_NVIDIA.replace(Some(nv));
            let prev_mask = super::legacy::TEST_MASK.replace(Some(legacy_mask));
            for &h in &std_hashes {
                let prof = super::by_hash::opt_profile_of(h);
                if expect_active {
                    assert_eq!(prof, super::by_hash::OptProfile::Standard, "hash {h:016x}");
                } else {
                    assert_eq!(prof, super::by_hash::OptProfile::Auto, "hash {h:016x}");
                }
            }
            assert_eq!(super::by_hash::pascal_no_live_quads_of(nlq_hash), expect_active);
            assert!(!super::by_hash::pascal_no_live_quads_of(nlq_hash ^ 1));
            super::legacy::TEST_MASK.set(prev_mask);
            super::lower::TEST_HOST_NVIDIA.set(prev_nv);
        };

        // RTX (NVIDIA, legacy mask 0): completely inert
        check(true, 0, false);
        // AMD / Intel modern or legacy (non-NVIDIA): completely inert
        check(false, 0, false);
        check(false, super::legacy::BIT_MESH_EMUL | super::legacy::BIT_NO_RT_MISS, false);
        // NVIDIA Pascal (host_nvidia && legacy mask != 0): active for all 6 hashes
        check(true, super::legacy::BIT_MESH_EMUL | super::legacy::BIT_NO_RT_MISS, true);
    }

    #[test]
    fn amd_weather_particle_heap_nonuniform_strictly_gated_to_amd() {
        let rain_hashes = [
            0x175b_7bea_0cfc_9a9cu64,
            0x6497_4027_a11d_aa59,
            0x89e9_ab13_95b5_d1c9,
        ];
        let rdna2_only = [0x3e28_ebd6_128b_d351u64, 0x3e7c_51f5_a390_d0f0];

        let prev_amd = super::lower::TEST_HOST_AMD.replace(Some(false));
        let prev_rdna2 = super::lower::TEST_HOST_RDNA2.replace(Some(false));
        assert!(super::heap_nonuniform_programs().is_empty());

        // AMD RDNA 3/4 (host_amd=true, rdna2=false): weather particle shaders only
        super::lower::TEST_HOST_AMD.set(Some(true));
        let amd_only = super::heap_nonuniform_programs();
        assert_eq!(amd_only, rain_hashes);

        // AMD RDNA 2 (host_amd=true, rdna2=true): weather particle + RDNA 2 decal/lighting shaders
        super::lower::TEST_HOST_RDNA2.set(Some(true));
        let rdna2_list = super::heap_nonuniform_programs();
        for &h in rain_hashes.iter().chain(rdna2_only.iter()) {
            assert!(rdna2_list.contains(&h), "missing {h:016x} in {rdna2_list:?}");
        }
        assert_eq!(rdna2_list.len(), rain_hashes.len() + rdna2_only.len());
        assert!(rdna2_list.windows(2).all(|w| w[0] < w[1]), "must be sorted & unique");

        super::lower::TEST_HOST_RDNA2.set(prev_rdna2);
        super::lower::TEST_HOST_AMD.set(prev_amd);
    }
}
