//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`larp_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::CStr;
use std::sync::{Arc, OnceLock};

use larp_shader::emit::{GLOBAL_SAMPLER_SPACE, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

mod fixed_list;
pub(crate) use fixed_list::FixedList;
#[path = "runaway.rs"]
pub(crate) mod runaway;
#[path = "suspects.rs"]
pub(crate) mod suspects;

use super::{Shader, Translated};
use crate::host::host;

/// The root signature and stage plans use the original translations (`37-legend fc9bb4c`,
/// `W8D-5`). A linked translation must agree on every host-visible field except DXIL.
fn linked_code(
    original: &Translated,
    mut linked: larp_shader::emit::HostShader,
) -> Result<Vec<u8>, String> {
    let code = std::mem::replace(&mut linked.dxil, original.host.dxil.clone());
    if linked != original.host {
        return Err("linked stage changed its host contract".into());
    }
    Ok(code)
}

#[derive(Debug, PartialEq, Eq)]
struct MeshCode {
    mesh: Vec<u8>,
    pixel: Option<Vec<u8>>,
}

/// The cable mesh programs (`MSNC_VS_Cable` and `Cable_LocalShadow`,
/// `W37-A02`). The title asks for conservative rasterization in their
/// pipelines, which hangs native Windows RDNA 3 drivers (`02-larpcity`
/// `da72b5c54` / `85004632c`, `GPL-3.0-or-later`; finding by DominickDuh /
/// BoogieWoogie23 / Sauce / RYUKI, switch by hombagay, RDNA 3 default + cache
/// key by CJWLai-poem).
const CABLE_MESH: &str = "38ad582f523fd7cf";
const CABLE_LOCAL_SHADOW_MESH: &str = "32c5e0e62380b489";

/// Parses `LARP_MESH_CONSERVATIVE`: `1/on/true/yes` -> `Some(true)` (keep on
/// every card), `0/off/false/no` -> `Some(false)` (off for every mesh pipeline),
/// unset/empty -> `None` (default: off for `CABLE_MESH` / `CABLE_LOCAL_SHADOW_MESH`
/// on native Windows RDNA 3).
fn parse_mesh_conservative(raw: Option<&str>) -> Option<bool> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        other => {
            tracing::warn!(value = other, "ignoring unknown LARP_MESH_CONSERVATIVE value");
            None
        }
    }
}

/// Whether a mesh pipeline of mesh program `mesh` is made without conservative
/// rasterization (`02-larpcity` `da72b5c54`, `GPL-3.0-or-later`).
fn conservative_left_out(asked: Option<bool>, rdna3: bool, mesh: &str) -> bool {
    asked.map_or_else(
        || {
            rdna3
                && (mesh.eq_ignore_ascii_case(CABLE_MESH)
                    || mesh.eq_ignore_ascii_case(CABLE_LOCAL_SHADOW_MESH))
        },
        |keep| !keep,
    )
}

/// Adjusts a mesh pipeline's rasterizer state and cache-key state suffix when
/// conservative rasterization is disabled so modified pipelines never share a
/// disk cache entry with unmodified ones (`02-larpcity` `da72b5c54`, `GPL-3.0-or-later`).
fn mesh_raster(
    mut raster: D3D12_RASTERIZER_DESC,
    mut state: String,
    leave_out: bool,
) -> (D3D12_RASTERIZER_DESC, String, bool) {
    let changed =
        leave_out && raster.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
    if changed {
        raster.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
        state.push_str(" conservative off");
    }
    (raster, state, changed)
}

/// How the consumer pixel stage participates in `mesh_link` (`W12D-2`).
#[derive(Clone, Copy)]
enum MeshPixelLink<'a> {
    /// Depth-only pipeline (or synthetic quad-mask-only pixel stage): keep system values only.
    NoPixel,
    /// Translated pixel stage: prune unused generic inputs via `shader_cache::linked_pixel`
    /// and pass the pruned pixel DXIL into `shader_cache::linked_mesh`.
    Translate { ps: &'a Shader, translated: &'a Translated, quad: bool },
    /// Replaced pixel stage (`shader_replace` DXIL): retain the replacement pixel bytecode
    /// as-is and feed its `ISG1` input signature directly into `shader_cache::linked_mesh`.
    ReplacedDxil { ps_hash: &'a str, dxil: &'a [u8] },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct MeshLinkKey {
    mesh_hash: String,
    pixel_hash: Option<String>,
    quad: bool,
    pixel_replaced: bool,
    pixel_dxil_digest: Option<[u8; 32]>,
}

static MESH_LINK_CACHE: OnceLock<std::sync::Mutex<crate::host::FastMap<MeshLinkKey, Result<Arc<MeshCode>, String>>>> =
    OnceLock::new();

fn ms_full_corner(ms: &Shader, cached_only: bool) -> Option<(&Translated, u32)> {
    if cached_only {
        ms.legacy_corner
            .get()
            .and_then(Option::as_ref)
            .map(|(t, v)| (t, *v))
    } else {
        ms.legacy_corner()
    }
}

static HOLD_CORNER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOLD_RS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns `(corner_ms, rs_ms)` accumulated while `HOLD` was active.
pub(super) fn hold_host_timing_stats() -> (u64, u64) {
    (
        HOLD_CORNER_NS.load(std::sync::atomic::Ordering::Relaxed) / 1_000_000,
        HOLD_RS_NS.load(std::sync::atomic::Ordering::Relaxed) / 1_000_000,
    )
}

/// Releases cached linked mesh+pixel DXIL payloads after startup warmup so
/// `evict_warm_payloads` does not leave linked bytecodes pinned in RAM, and
/// emits a single Stage 0 summary of paired mesh+pixel compaction counters.
pub(super) fn clear_mesh_link_cache() {
    let c = larp_shader::emit::mesh_link::mesh_stage_compact::counters();
    let bary_pairs_unlocked = larp_shader::emit::mesh_link::bary_pairs_unlocked();
    if c.pairs_analyzed > 0
        || c.bary_bitcode_scanned > 0
        || c.hpairs_mixed_split > 0
        || bary_pairs_unlocked > 0
    {
        tracing::info!(
            pairs_analyzed = c.pairs_analyzed,
            over_32k = c.pairs_compacted_over_32k,
            compacted_rows = c.pairs_compacted_rows,
            compacted_channels = c.pairs_compacted_channels,
            rows_trimmed = c.rows_trimmed,
            cols_trimmed = c.cols_trimmed,
            occupancy_groups_gained = c.occupancy_groups_gained,
            bytes_saved = c.bytes_saved_total,
            bary_bitcode_scanned = c.bary_bitcode_scanned,
            bary_pairs_unlocked = bary_pairs_unlocked,
            hpairs_mixed_split = c.hpairs_mixed_split,
            "mesh_link: paired stage compaction summary (NS3-9.3)"
        );
    }
    if let Some(cache) = MESH_LINK_CACHE.get() {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
        guard.shrink_to_fit();
    }
    crate::legacy::clear_expanded_mesh_cache();
}

/// `LARP_MESH_LINK=0|off|false|no` disables mesh-to-pixel signature linking at pipeline creation
/// (`60-vodka-rdna 8a29ae9`, `W16C-3`). Intentionally NOT in `manifest::RUNTIME_ONLY` so changing
/// it rejects stale warm manifests (`752ad2f`).
fn mesh_link_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_MESH_LINK").ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// Whether a mesh pipeline should run `mesh_link` (`W12D-2`, `W16C-3`): runs on regular,
/// warm-manifest, and `cached_only` hydration paths alike (skipping replaced mesh shaders,
/// unpacked half-pair stages, unpromoted lean translations, synthetic quad PS, or `LARP_MESH_LINK=0`).
#[inline]
fn should_link_mesh(
    ms_link_mesh: bool,
    ms_replaced: bool,
    any_unpacked: bool,
    ms_lean: bool,
    pixel_lean_unreplaced: bool,
) -> bool {
    ms_link_mesh && !ms_replaced && !any_unpacked && !ms_lean && !pixel_lean_unreplaced
}

#[inline]
fn should_link_mesh_with_switch(
    ms_link_mesh: bool,
    ms_replaced: bool,
    any_unpacked: bool,
    ms_lean: bool,
    pixel_lean_unreplaced: bool,
    synthetic_pixel: bool,
    enabled: bool,
) -> bool {
    enabled
        && !synthetic_pixel
        && should_link_mesh(ms_link_mesh, ms_replaced, any_unpacked, ms_lean, pixel_lean_unreplaced)
}

/// Safe `NS3-9.3` widening of `should_link_mesh`:
/// - Allows synthetic `quad_stage` pixel shaders (`quad_mask_ps` reads ONLY `SV_Position`,
///   which `mesh_link` preserves untouched, with fail-closed `create(None)` fallback on mismatch).
/// - Allows `first_unpacked` paired with a replaced pixel shader (as long as `!pixel_unpacked`,
///   so `linked_pixel` never emits `attributeAtVertex(2)` on non-triangle topologies and
///   `mesh_link::mesh` retries unpacked if signatures disagree).
#[inline]
#[allow(clippy::too_many_arguments)]
fn should_link_mesh_compat(
    ms_link_mesh: bool,
    ms_replaced: bool,
    first_unpacked: bool,
    pixel_unpacked: bool,
    ms_lean: bool,
    pixel_lean_unreplaced: bool,
    pixel_replaced: bool,
    enabled: bool,
) -> bool {
    let unpacked_ok = !pixel_unpacked && (!first_unpacked || pixel_replaced);
    enabled && ms_link_mesh && !ms_replaced && unpacked_ok && !ms_lean && !pixel_lean_unreplaced
}

#[cfg(test)]
mod should_link_mesh_tests {
    use super::should_link_mesh_compat;

    #[test]
    fn should_link_mesh_widens_quad_stage_and_replaced_unpacked_safely() {
        assert!(should_link_mesh_compat(true, false, false, false, false, false, false, true));
        // `quad_stage` no longer disables depth-only linking (`quad_mask_ps` reads SV_Position only).
        // `first_unpacked` with replaced pixel is allowed; `pixel_unpacked` stays fail-closed.
        assert!(should_link_mesh_compat(true, false, true, false, false, false, true, true));
        assert!(!should_link_mesh_compat(true, false, true, false, false, false, false, true));
        assert!(!should_link_mesh_compat(true, false, false, true, false, false, true, true));
        assert!(!should_link_mesh_compat(true, false, true, true, false, false, true, true));
        assert!(!should_link_mesh_compat(true, true, false, false, false, false, false, true));
        assert!(!should_link_mesh_compat(true, false, false, false, true, false, false, true));
        assert!(!should_link_mesh_compat(true, false, false, false, false, true, false, true));
        assert!(!should_link_mesh_compat(true, false, false, false, false, false, false, false));
    }
}

fn select_mesh_pixel_link<'a>(
    pixel: Option<(&'a Shader, &'a Translated, &'a [u8])>,
    quad: bool,
) -> MeshPixelLink<'a> {
    match pixel {
        None => MeshPixelLink::NoPixel,
        Some((ps, translated, dxil)) if translated.replaced => {
            MeshPixelLink::ReplacedDxil { ps_hash: &ps.hash, dxil }
        }
        Some((ps, translated, _)) => MeshPixelLink::Translate { ps, translated, quad },
    }
}

fn mesh_link_key(mesh_hash: &str, pixel: MeshPixelLink<'_>) -> MeshLinkKey {
    match pixel {
        MeshPixelLink::NoPixel => MeshLinkKey {
            mesh_hash: mesh_hash.to_owned(),
            pixel_hash: None,
            quad: false,
            pixel_replaced: false,
            pixel_dxil_digest: None,
        },
        MeshPixelLink::Translate { ps, quad, .. } => MeshLinkKey {
            mesh_hash: mesh_hash.to_owned(),
            pixel_hash: Some(ps.hash.clone()),
            quad,
            pixel_replaced: false,
            pixel_dxil_digest: None,
        },
        MeshPixelLink::ReplacedDxil { ps_hash, dxil } => MeshLinkKey {
            mesh_hash: mesh_hash.to_owned(),
            pixel_hash: Some(ps_hash.to_owned()),
            quad: false,
            pixel_replaced: true,
            pixel_dxil_digest: Some(*blake3::hash(dxil).as_bytes()),
        },
    }
}

fn mesh_code_with(
    pixel: MeshPixelLink<'_>,
    ms_container: &[u8],
    ms: &Translated,
    link_pixel: impl FnOnce(&[u8], bool) -> Result<larp_shader::emit::HostShader, String>,
    link_mesh: impl FnOnce(&[u8], Option<&[u8]>) -> Result<larp_shader::emit::HostShader, String>,
) -> Result<MeshCode, String> {
    mesh_code_with_compactor(
        pixel,
        ms_container,
        ms,
        link_pixel,
        link_mesh,
        |mesh_dxil, consumer| {
            larp_shader::emit::mesh_link::compact_pair_dxil(mesh_dxil, consumer)
            .map(|(ms_out, ps_out, summary)| {
                if summary.rows_compacted > 0 || summary.channels_trimmed > 0 {
                    tracing::debug!(
                        raw_bytes = summary.raw_bytes,
                        packed_bytes = summary.packed_bytes,
                        rows_compacted = summary.rows_compacted,
                        channels_trimmed = summary.channels_trimmed,
                        elements_packed = summary.elements_packed,
                        "mesh_link: compacted MS+PS pair (NS3-9.3)"
                    );
                }
                (ms_out, ps_out)
            })
            .map_err(|e| e.to_string())
        },
    )
}

fn mesh_code_with_compactor(
    pixel: MeshPixelLink<'_>,
    ms_container: &[u8],
    ms: &Translated,
    link_pixel: impl FnOnce(&[u8], bool) -> Result<larp_shader::emit::HostShader, String>,
    link_mesh: impl FnOnce(&[u8], Option<&[u8]>) -> Result<larp_shader::emit::HostShader, String>,
    compact_pair: impl FnOnce(&[u8], Option<&[u8]>) -> Result<(Vec<u8>, Option<Vec<u8>>), String>,
) -> Result<MeshCode, String> {
    if ms_container.is_empty() {
        return Err("missing mesh container".into());
    }
    let asked_strips = crate::postfx::asked_strips();
    let strips_for = |bytes: &[u8]| {
        if asked_strips.any() {
            larp_shader::emit::postfx_strips_for(bytes, asked_strips)
        } else {
            larp_shader::emit::Strips::default()
        }
    };
    let (linked_pixel, consumer_dxil): (Option<Vec<u8>>, Option<&[u8]>) = match pixel {
        MeshPixelLink::NoPixel => (None, None),
        MeshPixelLink::ReplacedDxil { dxil, .. } => {
            if dxil.is_empty() {
                return Err("missing replacement pixel DXIL".into());
            }
            (None, Some(dxil))
        }
        MeshPixelLink::Translate { ps, translated, quad } => {
            let ps_container = ps.container.get(crate::memman::Kind::Container);
            if ps_container.is_empty() {
                return Err("missing pixel container".into());
            }
            let ps_strips = strips_for(&ps_container);
            let linked_ps = larp_shader::emit::with_postfx_strips(ps_strips, || link_pixel(&ps_container, quad))?;
            let code = linked_code(translated, linked_ps)?;
            (Some(code), None)
        }
    };
    let consumer = linked_pixel.as_deref().or(consumer_dxil);
    let ms_strips = strips_for(ms_container);
    let linked = larp_shader::emit::with_postfx_strips(ms_strips, || link_mesh(ms_container, consumer))?;
    let mesh_dxil = linked_code(ms, linked)?;
    // NS3-9.3: run atomic paired MS+PS DXIL compaction (dense row-hole compaction,
    // unread-channel trimming, and same-qualifier sub-vec4 packing) across BOTH stages.
    // Fails closed to the uncompacted `(mesh_dxil, linked_pixel)` pair on any refusal.
    let (final_mesh, final_pixel) = match compact_pair(&mesh_dxil, consumer) {
        Ok((new_ms, new_ps)) => {
            let pixel_out = match (linked_pixel, new_ps, consumer_dxil) {
                (Some(_), Some(ps), _) => Some(ps),
                (None, Some(ps), Some(orig)) if ps.as_slice() != orig => Some(ps),
                (orig_linked, _, _) => orig_linked,
            };
            (new_ms, pixel_out)
        }
        Err(_) => (mesh_dxil, linked_pixel),
    };
    Ok(MeshCode {
        mesh: final_mesh,
        pixel: final_pixel,
    })
}

fn mesh_code(
    first: &Shader,
    ms: &Translated,
    pixel: MeshPixelLink<'_>,
) -> Result<Arc<MeshCode>, String> {
    let key = mesh_link_key(&first.hash, pixel);
    let cache = MESH_LINK_CACHE.get_or_init(|| std::sync::Mutex::new(Default::default()));
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return hit;
    }
    let ms_container = first.container.get(crate::memman::Kind::Container);
    let result = mesh_code_with(
        pixel,
        &ms_container,
        ms,
        crate::shader_cache::linked_pixel,
        crate::shader_cache::linked_mesh,
    )
    .map(Arc::new);
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, result.clone());
    result
}

/// Interns an input-layout semantic name (`POSITION`, `TEXCOORD`, etc.) into a
/// process-lifetime `&'static CStr`, avoiding ~450,000 duplicate `CString` heap
/// allocations across the title's ~84,000 graphics pipelines.
fn intern_semantic(name: &CStr) -> &'static CStr {
    match name.to_bytes() {
        b"POSITION" => return c"POSITION",
        b"TEXCOORD" => return c"TEXCOORD",
        b"NORMAL" => return c"NORMAL",
        b"COLOR" => return c"COLOR",
        b"TANGENT" => return c"TANGENT",
        b"BINORMAL" => return c"BINORMAL",
        b"BLENDWEIGHT" => return c"BLENDWEIGHT",
        b"BLENDINDICES" => return c"BLENDINDICES",
        b"PSIZE" => return c"PSIZE",
        b"SV_Position" => return c"SV_Position",
        _ => {}
    }
    static NAMES: OnceLock<std::sync::Mutex<crate::host::FastMap<&'static [u8], &'static CStr>>> = OnceLock::new();
    let bytes = name.to_bytes();
    let map = NAMES.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&existing) = guard.get(bytes) {
        return existing;
    }
    let leaked: &'static CStr = Box::leak(name.to_owned().into_boxed_c_str());
    guard.insert(leaked.to_bytes(), leaked);
    leaked
}

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their `SemanticName` pointing to `&'static CStr`
    /// interned via [`intern_semantic`].
    inputs: Box<[D3D12_INPUT_ELEMENT_DESC]>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    /// Console depth format was 16-bit (`118..=120`), promoted to 24-bit on host (`CLANCY_D16_BIAS`, `W9A-12`).
    depth_d16: bool,
    samples: DXGI_SAMPLE_DESC,
    /// Cached formatted description for `(self.rasterizer, quad=false, dynamic_bias=false)`
    /// (shared across all interned pipelines referencing this `Arc<GraphicsState>`).
    described: OnceLock<Box<str>>,
    /// Cached formatted description for the zeroed-depth-bias rasterizer variant
    /// produced by `host_raster(true)` (eliminates ~244k uncached `Debug::fmt` calls).
    described_zero_bias: OnceLock<Box<str>>,
    /// Cached BLAKE3 right-subtree chaining values of `described` keyed by
    /// shader-name prefix byte length (`02-larpcity #2905`), shared across every
    /// pipeline referencing this interned `Arc<GraphicsState>` for byte-identical
    /// fast key hashing.
    described_tails: std::sync::Mutex<Vec<(usize, Vec<blake3::hazmat::ChainingValue>)>>,
}

// SAFETY: `inputs[i].SemanticName` points exclusively to `&'static CStr`
// interned via `intern_semantic`; all other fields are plain value types and
// `GraphicsState` is immutable once interned.
unsafe impl Send for GraphicsState {}
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Box::new([]),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            depth_d16: false,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            described: OnceLock::new(),
            described_zero_bias: OnceLock::new(),
            described_tails: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl GraphicsState {
    /// Whether this pipeline renders depth-tested world geometry or depth-only
    /// Opaque depth-writing world geometry or depth-only shadow PSO (safe to
    /// compile asynchronously during warm gameplay, unlike fullscreen no-depth
    /// lighting/post-process passes AND depth-tested transparent VFX/explosion/
    /// smoke/fire/decal PSOs with `DepthWriteMask == ZERO` which must be prebound
    /// and never silently dropped per `V3-1.1.6`).
    pub(crate) fn is_depth_tested_geometry(&self) -> bool {
        self.depth.DepthEnable.as_bool()
            && self.depth.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO
            && self.depth_format != DXGI_FORMAT_UNKNOWN
    }

    /// Deduplicates immutable `GraphicsState` instances across the title's
    /// ~84,000 graphics pipelines into shared `Arc<GraphicsState>` objects.
    pub(crate) fn intern(self) -> Arc<Self> {
        use std::sync::atomic::Ordering;
        INTERN_CALLS.fetch_add(1, Ordering::Relaxed);
        let h = state_hash(&self);
        let map = INTERNED_STATES.get_or_init(|| std::sync::Mutex::new(Default::default()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = guard.entry(h).or_default();
        for existing in bucket.iter() {
            if state_eq(existing, &self) {
                return Arc::clone(existing);
            }
        }
        let arc = Arc::new(self);
        bucket.push(Arc::clone(&arc));
        INTERN_UNIQUE.fetch_add(1, Ordering::Relaxed);
        arc
    }

    pub(crate) fn intern_stats() -> (u64, u64) {
        use std::sync::atomic::Ordering;
        (INTERN_UNIQUE.load(Ordering::Relaxed), INTERN_CALLS.load(Ordering::Relaxed))
    }
}

static INTERNED_STATES: OnceLock<std::sync::Mutex<crate::host::FastMap<u64, Vec<Arc<GraphicsState>>>>> =
    OnceLock::new();
static INTERN_UNIQUE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INTERN_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn state_hash(g: &GraphicsState) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = crate::descriptor::stage::KeyHasher::default();
    g.blend.AlphaToCoverageEnable.0.hash(&mut h);
    g.blend.IndependentBlendEnable.0.hash(&mut h);
    for rt in &g.blend.RenderTarget {
        rt.BlendEnable.0.hash(&mut h);
        rt.LogicOpEnable.0.hash(&mut h);
        rt.SrcBlend.0.hash(&mut h);
        rt.DestBlend.0.hash(&mut h);
        rt.BlendOp.0.hash(&mut h);
        rt.SrcBlendAlpha.0.hash(&mut h);
        rt.DestBlendAlpha.0.hash(&mut h);
        rt.BlendOpAlpha.0.hash(&mut h);
        rt.LogicOp.0.hash(&mut h);
        rt.RenderTargetWriteMask.hash(&mut h);
    }
    g.sample_mask.hash(&mut h);
    let r = &g.rasterizer;
    r.FillMode.0.hash(&mut h);
    r.CullMode.0.hash(&mut h);
    r.FrontCounterClockwise.0.hash(&mut h);
    r.DepthBias.hash(&mut h);
    r.DepthBiasClamp.to_bits().hash(&mut h);
    r.SlopeScaledDepthBias.to_bits().hash(&mut h);
    r.DepthClipEnable.0.hash(&mut h);
    r.MultisampleEnable.0.hash(&mut h);
    r.AntialiasedLineEnable.0.hash(&mut h);
    r.ForcedSampleCount.hash(&mut h);
    r.ConservativeRaster.0.hash(&mut h);
    let d = &g.depth;
    d.DepthEnable.0.hash(&mut h);
    d.DepthWriteMask.0.hash(&mut h);
    d.DepthFunc.0.hash(&mut h);
    d.StencilEnable.0.hash(&mut h);
    d.StencilReadMask.hash(&mut h);
    d.StencilWriteMask.hash(&mut h);
    for f in [&d.FrontFace, &d.BackFace] {
        f.StencilFailOp.0.hash(&mut h);
        f.StencilDepthFailOp.0.hash(&mut h);
        f.StencilPassOp.0.hash(&mut h);
        f.StencilFunc.0.hash(&mut h);
    }
    g.depth_bounds.hash(&mut h);
    g.inputs.len().hash(&mut h);
    for e in g.inputs.iter() {
        (e.SemanticName.0 as usize).hash(&mut h);
        e.SemanticIndex.hash(&mut h);
        e.Format.0.hash(&mut h);
        e.InputSlot.hash(&mut h);
        e.AlignedByteOffset.hash(&mut h);
        e.InputSlotClass.0.hash(&mut h);
        e.InstanceDataStepRate.hash(&mut h);
    }
    g.strip_cut.0.hash(&mut h);
    g.topology.0.hash(&mut h);
    g.targets.NumRenderTargets.hash(&mut h);
    for f in &g.targets.RTFormats {
        f.0.hash(&mut h);
    }
    g.depth_format.0.hash(&mut h);
    g.depth_d16.hash(&mut h);
    g.samples.Count.hash(&mut h);
    g.samples.Quality.hash(&mut h);
    h.finish()
}

fn state_eq(a: &GraphicsState, b: &GraphicsState) -> bool {
    let ra = &a.rasterizer;
    let rb = &b.rasterizer;
    let raster_eq = ra.FillMode == rb.FillMode
        && ra.CullMode == rb.CullMode
        && ra.FrontCounterClockwise == rb.FrontCounterClockwise
        && ra.DepthBias == rb.DepthBias
        && ra.DepthBiasClamp.to_bits() == rb.DepthBiasClamp.to_bits()
        && ra.SlopeScaledDepthBias.to_bits() == rb.SlopeScaledDepthBias.to_bits()
        && ra.DepthClipEnable == rb.DepthClipEnable
        && ra.MultisampleEnable == rb.MultisampleEnable
        && ra.AntialiasedLineEnable == rb.AntialiasedLineEnable
        && ra.ForcedSampleCount == rb.ForcedSampleCount
        && ra.ConservativeRaster == rb.ConservativeRaster;
    a.sample_mask == b.sample_mask
        && a.depth_bounds == b.depth_bounds
        && a.strip_cut == b.strip_cut
        && a.topology == b.topology
        && a.depth_format == b.depth_format
        && a.depth_d16 == b.depth_d16
        && a.samples == b.samples
        && a.targets == b.targets
        && a.depth == b.depth
        && a.blend == b.blend
        && raster_eq
        && a.inputs.len() == b.inputs.len()
        && a.inputs.iter().zip(b.inputs.iter()).all(|(ea, eb)| {
            ea.SemanticName.0 == eb.SemanticName.0
                && ea.SemanticIndex == eb.SemanticIndex
                && ea.Format == eb.Format
                && ea.InputSlot == eb.InputSlot
                && ea.AlignedByteOffset == eb.AlignedByteOffset
                && ea.InputSlotClass == eb.InputSlotClass
                && ea.InstanceDataStepRate == eb.InstanceDataStepRate
        })
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
/// On native Windows Intel Arc (`is_intel_windows`, `12-funk-larp 35c366e` /
/// `#2246/#3990`), non-integer targets with `RenderTargetWriteMask == 0` get a
/// no-op blend (`0 * src + 1 * dst`) to prevent `igc-default64.dll` null reads
/// when compiling pixel shaders with discard.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    host_blend_for(blend, targets, crate::host::is_intel_windows())
}

fn host_blend_for(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY, intel: bool) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let of = |i: usize| blend.RenderTarget[if per_target { i } else { 0 }];
    let integer_blend = (0..count).any(|i| {
        integer_format(targets.RTFormats[i])
            && (of(i).BlendEnable.as_bool() || (per_target && of(i).LogicOpEnable.as_bool()))
    });
    let masked = intel
        && (0..count).any(|i| !integer_format(targets.RTFormats[i]) && of(i).RenderTargetWriteMask == 0);
    // WL-A11 (`61-aura d81dd77`, vodka PR #1043, GPL-3.0-or-later) extended by
    // `L12-bloody 5f450e8`: whenever target 0 uses SRC1 dual-source blending on a
    // non-integer RT0, disable BlendEnable on slots 1..=7 even when `count > 1`
    // (and force IndependentBlendEnable when `!per_target`).
    let clear_unused_dual_src =
        count >= 1 && !integer_format(targets.RTFormats[0]) && dual_source(&blend.RenderTarget[0]);
    if !integer_blend && !masked && !clear_unused_dual_src {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
        // D3D12 forbids LogicOpEnable when IndependentBlendEnable is TRUE.
        for target in &mut host.RenderTarget {
            target.LogicOpEnable = false.into();
        }
    }
    if integer_blend {
        for i in 0..count {
            if integer_format(targets.RTFormats[i]) {
                host.RenderTarget[i].BlendEnable = false.into();
                host.RenderTarget[i].LogicOpEnable = false.into();
            }
        }
    }
    if clear_unused_dual_src {
        for target in &mut host.RenderTarget[1..] {
            target.BlendEnable = false.into();
        }
    }
    if masked {
        for i in 0..count {
            if !integer_format(targets.RTFormats[i]) && host.RenderTarget[i].RenderTargetWriteMask == 0 {
                host.RenderTarget[i] = D3D12_RENDER_TARGET_BLEND_DESC {
                    BlendEnable: true.into(),
                    LogicOpEnable: false.into(),
                    SrcBlend: D3D12_BLEND_ZERO,
                    DestBlend: D3D12_BLEND_ONE,
                    BlendOp: D3D12_BLEND_OP_ADD,
                    SrcBlendAlpha: D3D12_BLEND_ZERO,
                    DestBlendAlpha: D3D12_BLEND_ONE,
                    BlendOpAlpha: D3D12_BLEND_OP_ADD,
                    LogicOp: D3D12_LOGIC_OP_NOOP,
                    RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
                };
            }
        }
    }
    host
}

fn dual_source(t: &D3D12_RENDER_TARGET_BLEND_DESC) -> bool {
    t.BlendEnable.as_bool()
        && [t.SrcBlend, t.DestBlend, t.SrcBlendAlpha, t.DestBlendAlpha]
            .into_iter()
            .any(|factor| {
                matches!(
                    factor,
                    D3D12_BLEND_SRC1_COLOR
                        | D3D12_BLEND_INV_SRC1_COLOR
                        | D3D12_BLEND_SRC1_ALPHA
                        | D3D12_BLEND_INV_SRC1_ALPHA
                )
            })
}

impl GraphicsState {
    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.inputs = elements
                        .iter()
                        .map(|e| {
                            let name = intern_semantic(CStr::from_ptr(e.SemanticName.0.cast()));
                            D3D12_INPUT_ELEMENT_DESC {
                                SemanticName: PCSTR(name.as_ptr().cast()),
                                Format: DXGI_FORMAT(
                                    crate::resource::pc_format(e.Format.0 as u32) as i32
                                ),
                                ..*e
                            }
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_d16 = matches!(f, 118..=120);
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// `CLANCY_D16_BIAS` (`47-clancy-larp 87084ed`, `W9A-12`, default ON): scales
    /// console 16-bit depth (`118..=120`) constant `DepthBias` by `256` on host 24-bit DSVs.
    fn host_depth_bias(&self) -> i32 {
        if self.depth_d16 && d16_bias() {
            self.rasterizer.DepthBias.saturating_mul(256)
        } else {
            self.rasterizer.DepthBias
        }
    }

    /// Blob-name suffix for host-side rasterizer adjustments (not hashed into across-run pipeline keys).
    pub(crate) fn host_changes(&self) -> &'static str {
        if self.host_depth_bias() != self.rasterizer.DepthBias {
            " d16 bias x256"
        } else {
            ""
        }
    }

    /// Only migrate biased shadows in the depth formats checked against static rendering.
    /// The common zero-bias path keeps its existing cache entry.
    pub(crate) fn host_raster(&self, dynamic_bias: bool) -> (D3D12_RASTERIZER_DESC, Option<[f32; 3]>) {
        let r = D3D12_RASTERIZER_DESC {
            DepthBias: self.host_depth_bias(),
            ..self.rasterizer
        };
        let bias = [r.DepthBias as f32, r.DepthBiasClamp, r.SlopeScaledDepthBias];
        if dynamic_bias
            && matches!(
                self.depth_format,
                DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            )
            && r.DepthBias.unsigned_abs() <= 1 << 24
            && bias.iter().all(|v| v.is_finite())
            && bias != [0.0; 3]
        {
            (
                D3D12_RASTERIZER_DESC {
                    DepthBias: 0,
                    DepthBiasClamp: 0.0,
                    SlopeScaledDepthBias: 0.0,
                    ..r
                },
                Some(bias),
            )
        } else {
            (r, None)
        }
    }

    /// Computes the byte-identical BLAKE3 hash of `shaders` followed by
    /// `self.described` using cached right-subtree chaining values (`02-larpcity #2905`)
    /// so repeated key generation over ~95k pipelines hashes only the first 1 KiB chunk.
    pub(crate) fn key_hash_with_shaders<'a>(
        &self,
        shaders: impl Iterator<Item = (&'a str, &'a str)> + Clone,
    ) -> blake3::Hash {
        let text = self
            .described
            .get_or_init(|| self.format_described_raster(self.rasterizer))
            .as_bytes();
        let names: usize = shaders.clone().map(|(stage, hash)| stage.len() + hash.len()).sum();
        if names >= blake3::CHUNK_LEN || names + text.len() <= blake3::CHUNK_LEN {
            let mut h = blake3::Hasher::new();
            for (stage, hash) in shaders {
                h.update(stage.as_bytes());
                h.update(hash.as_bytes());
            }
            h.update(text);
            return h.finalize();
        }
        let mut tails = self.described_tails.lock().unwrap_or_else(|e| e.into_inner());
        let at = tails.iter().position(|(n, _)| *n == names).unwrap_or_else(|| {
            tails.push((names, Self::blake3_right_subtrees(names, text)));
            tails.len() - 1
        });
        let mut first = blake3::Hasher::new();
        for (stage, hash) in shaders {
            first.update(stage.as_bytes());
            first.update(hash.as_bytes());
        }
        first.update(&text[..blake3::CHUNK_LEN - names]);
        use blake3::hazmat::{HasherExt, Mode, merge_subtrees_non_root, merge_subtrees_root};
        let mut left = first.finalize_non_root();
        let (root, below) = tails[at].1.split_first().expect("more than one chunk");
        for right in below.iter().rev() {
            left = merge_subtrees_non_root(&left, right, Mode::Hash);
        }
        merge_subtrees_root(&left, root, Mode::Hash)
    }

    /// For an input of `names` bytes followed by `text` (longer than one BLAKE3
    /// chunk): the chaining value of each right subtree met walking from the root
    /// down to the first chunk, root first (`02-larpcity #2905`).
    fn blake3_right_subtrees(names: usize, text: &[u8]) -> Vec<blake3::hazmat::ChainingValue> {
        use blake3::hazmat::{HasherExt, left_subtree_len};
        let mut rights = Vec::new();
        let mut len = names + text.len();
        while len > blake3::CHUNK_LEN {
            let left = left_subtree_len(len as u64) as usize;
            let mut right = blake3::Hasher::new();
            right.set_input_offset(left as u64);
            right.update(&text[left - names..len - names]);
            rights.push(right.finalize_non_root());
            len = left;
        }
        rights
    }

    pub(crate) fn with_described_raster<R>(
        &self,
        raster: D3D12_RASTERIZER_DESC,
        quad: bool,
        dynamic_bias: bool,
        f: impl FnOnce(&str) -> R,
    ) -> R {
        let cached_base = if raster == self.rasterizer {
            Some(self.described.get_or_init(|| self.format_described_raster(self.rasterizer)))
        } else if raster.DepthBias == 0
            && raster.DepthBiasClamp == 0.0
            && raster.SlopeScaledDepthBias == 0.0
            && raster
                == (D3D12_RASTERIZER_DESC {
                    DepthBias: 0,
                    DepthBiasClamp: 0.0,
                    SlopeScaledDepthBias: 0.0,
                    ..self.rasterizer
                })
        {
            Some(self.described_zero_bias.get_or_init(|| self.format_described_raster(raster)))
        } else {
            None
        };
        let changes = self.host_changes();
        if let Some(base) = cached_base {
            if !quad && !dynamic_bias && changes.is_empty() {
                return f(base);
            }
            thread_local! {
                static SUFFIX_SCRATCH: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
            }
            return SUFFIX_SCRATCH.with(|cell| {
                let mut out = cell.borrow_mut();
                out.clear();
                out.push_str(base);
                if quad {
                    out.push_str(" quad mask");
                }
                if dynamic_bias {
                    out.push_str(" dynamic depth bias");
                }
                if !changes.is_empty() {
                    out.push_str(changes);
                }
                f(out.as_str())
            });
        }
        let mut s = self.format_described_raster(raster).into_string();
        if quad {
            s.push_str(" quad mask");
        }
        if dynamic_bias {
            s.push_str(" dynamic depth bias");
        }
        if !changes.is_empty() {
            s.push_str(changes);
        }
        f(s.as_str())
    }

    fn format_described_raster(&self, raster: D3D12_RASTERIZER_DESC) -> Box<str> {
        use std::fmt::Write;
        let mut out = String::with_capacity(2048);
        let mut elem = String::with_capacity(64);
        let bounds = if self.depth_bounds { " depth-bounds" } else { "" };
        let _ = write!(
            out,
            "{:?} {} {:?} {:?}{bounds} [",
            self.blend, self.sample_mask, raster, self.depth
        );
        for (idx, e) in self.inputs.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            // SAFETY: `SemanticName` points to a `&'static CStr` interned by `intern_semantic`.
            let name = unsafe { CStr::from_ptr(e.SemanticName.0.cast()) };
            elem.clear();
            let _ = write!(
                elem,
                "{name:?} {} {} {} {} {} {}",
                e.SemanticIndex,
                e.Format.0,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0,
                e.InstanceDataStepRate
            );
            let _ = write!(out, "{elem:?}");
        }
        let _ = write!(
            out,
            "] {} {} {:?} {} {:?}",
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        );
        out.into_boxed_str()
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// `CLANCY_D16_BIAS` (`47-clancy-larp 87084ed`, `W9A-12`): default ON (`0`/`off`/`false` disables).
fn d16_bias() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("CLANCY_D16_BIAS").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Called from `pipeline::prepare_host()` before D3D12 device init: sets Wine mode
/// and defers `set_host_pairing_ready` until `hostcaps::of(device)` queries hardware
/// `SV_Barycentrics` (preventing 1,257 self-sabotaged VS+PS `0x80070057` refusals
/// on GTX 1080 / RDNA 1 / Polaris while keeping RTX 20–50 / RDNA 2–4 / Arc identical).
pub(super) fn arm_half_pairs_pairing() {
    larp_shader::emit::hpairs::set_wine(crate::host::on_wine());
    if let Some(bary) = crate::hostcaps::barycentrics_if_known() {
        larp_shader::emit::hpairs::set_host_pairing_ready(bary);
    }
}

fn hpairs_primitive(g: Option<&GraphicsState>) -> larp_shader::emit::hpairs::Primitive {
    use larp_shader::emit::hpairs::Primitive;
    match g.map(|g| g.topology) {
        Some(t) if t == D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT => Primitive::Points,
        Some(t) if t == D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE => Primitive::Lines,
        Some(t) if t.0 == RECTANGLES => Primitive::Rectangles,
        _ => Primitive::Triangles,
    }
}

fn hdr_join_needs_cbv(hash: &str) -> bool {
    u64::from_str_radix(hash, 16).is_ok_and(larp_shader::emit::hdr_join::needs_layer_constants)
}

/// How a `RECTANGLES` (`TOPO(19)`) pipeline turns each 3-vertex console
/// rectangle into two triangles on the host.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RectMode {
    /// Not a rectangle pipeline, or falls back to CPU vertex-buffer expansion.
    None,
    /// Completed in a host geometry stage (`larp_shader::emit::rect_list_gs`):
    /// draws go out as 3 vertices per rectangle.
    GeometryShader,
    /// Completed directly in a zero-GS vertex shader replacement: no GS stage
    /// is attached and `draw` / `indirect` expand counts `3 -> 6` vertices per
    /// rectangle into a native `TRIANGLELIST`.
    ExpandTriangles,
}

/// Vertex shader hashes whose replacement (`shaders/replace/<hash>.vertex.hlsl`)
/// expands each console 3-vertex rectangle into 6 triangle-list vertices without
/// a geometry shader, reading only system values (`SV_VertexID`/`SV_InstanceID`).
/// Sorted for binary search.
const ZERO_GS_RECT_VS: &[&str] = &[
    "1d7b30217b395cd8", // tiled-lighting TOPO(19) VS
    "23f70fe3863757dc", // tiled-lighting TOPO(19) VS
    "25ebc92075b62822", // tiled-lighting TOPO(19) VS
    "72c739b61097456d", // tiled-lighting TOPO(19) VS
    "e732a8b4bea4c0dd", // VS_TileGridDefaultPass (DoF composite)
];

/// Parsed DXBC `ISG1`/`OSG1` signature element for zero-GS compatibility checks.
struct DxbcSigElem<'a> {
    name: &'a [u8],
    index: u32,
    sys_val: u32,
    mask: u8,
    rw_mask: u8,
}

/// Companion raw `ByteAddressBuffer` SRV (`t0, space4`) for sampler descriptors read
/// as numeric data (`W15D-4`; matches `larp_shader::emit::lower::SAMPLER_DATA_SPACE` /
/// `SAMPLER_DATA_SLOT`). Zero collisions with `space0..=space3`.
pub(crate) const SAMPLER_DATA_SPACE: u32 = 4;
pub(crate) const SAMPLER_DATA_SLOT: u8 = 0;

/// Returns whether a DXIL container's `PSV0` resource binding table declares a raw SRV
/// (`kind == 4`) covering `(space, register)`. Zero-allocation scan; returns `false` on
/// empty/malformed/non-PSV0 inputs.
pub(crate) fn dxil_uses_srv(dxil: &[u8], space: u32, register: u32) -> bool {
    if dxil.len() < 4 || &dxil[0..4] != b"DXBC" {
        return false;
    }
    let Ok(container) = larp_shader::Container::parse(dxil) else {
        return false;
    };
    let Some(psv) = container.part(larp_shader::FourCC::PSV0) else {
        return false;
    };
    let u32_at = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(psv.data.get(at..at + 4)?.try_into().ok()?))
    };
    let Some(info_sz) = u32_at(0).map(|n| n as usize) else {
        return false;
    };
    let Some(pos) = 4usize.checked_add(info_sz) else {
        return false;
    };
    let Some(res_cnt) = u32_at(pos).map(|n| n as usize) else {
        return false;
    };
    if res_cnt == 0 {
        return false;
    }
    let Some(res_sz) = u32_at(pos + 4).map(|n| n as usize) else {
        return false;
    };
    if res_sz < 24 {
        return false;
    }
    let Some(table_start) = pos.checked_add(8) else {
        return false;
    };
    for i in 0..res_cnt {
        let Some(at) = i.checked_mul(res_sz).and_then(|off| table_start.checked_add(off)) else {
            return false;
        };
        if u32_at(at) == Some(4)
            && u32_at(at + 4) == Some(space)
            && u32_at(at + 8).is_some_and(|lo| lo <= register)
            && u32_at(at + 12).is_some_and(|hi| register <= hi)
        {
            return true;
        }
    }
    false
}

/// Returns whether a DXIL container's `PSV0` resource binding table declares the
/// NVIDIA NVAPI `op98` extension UAV (`u127, space99`, `UAVStructuredWithCounter`,
/// `kind == 9`, `dxil_kind == 12`; `S-19`, `84-victory-ma @ 5202b23f6`).
pub(crate) fn dxil_uses_nvapi_op98(dxil: &[u8]) -> bool {
    if dxil.len() < 4 || &dxil[0..4] != b"DXBC" {
        return false;
    }
    let Ok(container) = larp_shader::Container::parse(dxil) else {
        return false;
    };
    let Some(psv) = container.part(larp_shader::FourCC::PSV0) else {
        return false;
    };
    let u32_at = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(psv.data.get(at..at + 4)?.try_into().ok()?))
    };
    let Some(info_sz) = u32_at(0).map(|n| n as usize) else {
        return false;
    };
    let Some(pos) = 4usize.checked_add(info_sz) else {
        return false;
    };
    let Some(res_cnt) = u32_at(pos).map(|n| n as usize) else {
        return false;
    };
    if res_cnt == 0 {
        return false;
    }
    let Some(res_sz) = u32_at(pos + 4).map(|n| n as usize) else {
        return false;
    };
    if res_sz < 24 {
        return false;
    }
    let Some(table_start) = pos.checked_add(8) else {
        return false;
    };
    for i in 0..res_cnt {
        let Some(at) = i.checked_mul(res_sz).and_then(|off| table_start.checked_add(off)) else {
            return false;
        };
        if u32_at(at) == Some(9)
            && u32_at(at + 4) == Some(crate::nvapi::NVAPI_EXTN_SPACE)
            && u32_at(at + 8).is_some_and(|lo| lo <= crate::nvapi::NVAPI_EXTN_REGISTER)
            && u32_at(at + 12).is_some_and(|hi| crate::nvapi::NVAPI_EXTN_REGISTER <= hi)
            && u32_at(at + 16) == Some(12)
        {
            return true;
        }
    }
    false
}

/// Parses a DXBC `ISG1`/`OSG1` part into its signature elements.
fn parse_dxbc_sig(part: &[u8]) -> Option<Vec<DxbcSigElem<'_>>> {
    let u32_at = |at: usize| -> Option<u32> {
        let bytes: [u8; 4] = part.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(bytes))
    };
    let count = u32_at(0)? as usize;
    let base = u32_at(4)? as usize;
    // Bound the capacity hint by what the part can actually hold (32-byte
    // records): a hostile `count` must not abort the process before the
    // loop's bounds checks run.
    let mut out = Vec::with_capacity(count.min(part.len() / 32));
    for i in 0..count {
        let at = base.checked_add(32usize.checked_mul(i)?)?;
        let name_at = u32_at(at + 4)? as usize;
        let name = part.get(name_at..)?.split(|&b| b == 0).next()?;
        out.push(DxbcSigElem {
            name,
            index: u32_at(at + 8)?,
            sys_val: u32_at(at + 12)?,
            mask: *part.get(at + 24)?,
            rw_mask: *part.get(at + 25)?,
        });
    }
    Some(out)
}

/// Whether a `RECTANGLES` (`TOPO(19)`) pipeline can bypass `rect_list_gs` and
/// run in `RectMode::ExpandTriangles`.
fn zero_gs_rect_eligible(vs_hash: &str, vs_replaced: bool, vs_dxil: &[u8], ps_dxil: Option<&[u8]>) -> bool {
    let native_zero_gs = larp_shader::emit::rect_vs::is_zero_gs_rect_vs_hex(vs_hash);
    if (!vs_replaced && !native_zero_gs) || ZERO_GS_RECT_VS.binary_search(&vs_hash).is_err() {
        return false;
    }
    if vs_dxil.len() < 4 || &vs_dxil[0..4] != b"DXBC" {
        return false;
    }
    let Ok(vs) = larp_shader::Container::parse(vs_dxil) else {
        return false;
    };
    if let Some(isg) = vs.part(larp_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        if inputs.iter().any(|e| e.sys_val == 0) {
            return false;
        }
    }
    let Some(osg) = vs.part(larp_shader::FourCC::OSG1).and_then(|p| parse_dxbc_sig(p.data)) else {
        return false;
    };
    if !osg.iter().any(|e| e.sys_val == 1) {
        return false;
    }
    let Some(ps_bytes) = ps_dxil else {
        return true;
    };
    if ps_bytes.len() < 4 || &ps_bytes[0..4] != b"DXBC" {
        return false;
    }
    let Ok(ps) = larp_shader::Container::parse(ps_bytes) else {
        return false;
    };
    const D3D_SHADER_REQUIRES_BARYCENTRICS: u32 = 0x2_0000;
    if let Some(sfi) = ps.part(larp_shader::FourCC::SFI0) {
        let Some(flags) = sfi.data.get(0..4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes) else {
            return false;
        };
        if flags & D3D_SHADER_REQUIRES_BARYCENTRICS != 0 {
            return false;
        }
    }
    if let Some(isg) = ps.part(larp_shader::FourCC::ISG1) {
        let Some(inputs) = parse_dxbc_sig(isg.data) else {
            return false;
        };
        for inp in inputs {
            if inp.sys_val == 7 || inp.sys_val == 23 {
                return false;
            }
            if inp.sys_val == 0 && inp.rw_mask != 0 {
                let matched = osg.iter().any(|o| {
                    o.sys_val == 0
                        && o.index == inp.index
                        && o.name.eq_ignore_ascii_case(inp.name)
                        && (o.mask & inp.mask) == inp.mask
                });
                if !matched {
                    return false;
                }
            }
        }
    }
    true
}

fn uses_heap_structures(hash: &str, replaced: bool, root_srvs: &[u8]) -> bool {
    if replaced {
        return crate::shader_replace::heap_structures(hash);
    }
    root_srvs
        .iter()
        .copied()
        .any(larp_shader::emit::sites::is_rtas_slot)
        && u64::from_str_radix(hash, 16).is_ok_and(larp_shader::emit::sites::heap_views)
}

/// Whether a stage must be treated as a listed console BVH walker (`BNT-110`).
///
/// Under `sites::host_no_rt()`, successful synthetic-miss substitution removes
/// `SLOT_RTAS` and emits zero `RayQuery` instructions (`sites.rs:7039`, `rayquery.rs:532`).
/// Because `HostShader` does not carry a `substituted` flag (and `larp-shader` is
/// cache-locked here), `walks_listed` clears under `host_no_rt()` only when both
/// `SLOT_MEMORY` and descriptor-backed `BvhNodes::Resource` walks are absent —
/// any failed substitution of a memory walk keeps `SLOT_MEMORY` (`intersect.rs:146`).
fn stage_walks_listed(
    hash: &str,
    replaced: bool,
    root_srvs: &[u8],
    host_no_rt: bool,
    has_bvh_resource: bool,
) -> bool {
    if replaced
        || root_srvs
            .iter()
            .copied()
            .any(larp_shader::emit::sites::is_rtas_slot)
        || !u64::from_str_radix(hash, 16).is_ok_and(larp_shader::emit::sites::listed)
    {
        return false;
    }
    if host_no_rt {
        return root_srvs.contains(&larp_shader::emit::SLOT_MEMORY) || has_bvh_resource;
    }
    true
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// Direct pointer to the selected `Translated` inside `shader`'s heap-stable
    /// `OnceLock` (`Stage` owns `Arc<Shader>`), replacing 4 branches + `OnceLock`
    /// Acquire load on ~175M `Stage::translated()` calls per run with 1 load.
    translated_ptr: *const Translated,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    /// Root SRVs excluding the pre-extracted layer system slots (`tables_param`,
    /// `strides_param`, `shifts_param`, `heap_views_param`) so `State::bind` skips
    /// linear special-slot matching on every draw.
    pub(crate) root_srvs: Vec<(u8, u32)>,
    pub(crate) tables_param: Option<u32>,
    pub(crate) strides_param: Option<u32>,
    pub(crate) shifts_param: Option<u32>,
    /// Unbounded view-heap mirror SRV descriptor table (`t0..u32::MAX, space5`,
    /// `SLOT_HEAP_VIEWS = 246`, compute-only).
    pub(crate) heap_views_param: Option<u32>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`larp_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Reads local-light RT shadows of the previous frame (`crate::oldshadows`).
    pub(crate) old_shadows: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    pub(crate) quad: bool,
    /// The stage fell back to the unreplaced translation after D3D12 refused
    /// a pipeline that used a shader replacement (`Shader::unreplaced_translated`).
    pub(crate) fallback: bool,
    /// The stage runs its unpacked (`hpairs::Level::Off`) translation (`26-mandy 3b20bede0`).
    #[allow(dead_code)]
    pub(crate) unpacked: bool,
    /// The root parameter of the layer's constants (`crate::tonemap`, `b13 space50`,
    /// 32-bit root constants) where a `.hdr.dxil` replacement binds them.
    pub(crate) layer_constants: Option<u32>,
    /// Root CBV parameter (`b13 space50`, 128 B / 32 dwords) for `larp_shader::emit::hdr_join`
    /// (`W9D-15`), bound via scratch upload CBV when `hdr_join::needs_layer_constants` is active.
    pub(crate) layer_constants_cbv: Option<u32>,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Arc<Plan>,
    /// Root-SRV `t252` span for the 37-word NVIDIA hair-strand compute PSO (`03-gimzzy b64ac7a`).
    pub(crate) fixed_list: Option<FixedList>,
    /// Root SRV parameter for the companion `t0, space4` sampler-data raw buffer (`W15D-4`).
    /// `None` for all shaders that do not read sampler descriptor words as numeric data.
    /// Read by the `draw.rs` coordinator bind hook via `self.sent.set_srv`.
    #[allow(dead_code)]
    pub(crate) sampler_data_srv: Option<u32>,
    /// Root descriptor table parameter for NVIDIA NVAPI `op98` extension UAV
    /// (`u127, space99`, compute-only bespoke root signatures; `S-19`).
    /// Read by the `draw.rs` integrator bind hook using `crate::nvapi::null_extn_view`.
    #[allow(dead_code)]
    pub(crate) nvapi_extn_param: Option<u32>,
}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; larp_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<larp_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
    /// Table constant/buffer views promoted directly to root SRVs/CBVs
    /// (`DirectConstant`), excluded from `tables`.
    pub(crate) direct: Vec<larp_shader::emit::DirectConstant>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<larp_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<larp_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// Precomputed intersection of `slot_views` (`slot_bits`, or all slots when
    /// `every_slot`) and `named_bits`: eliminates scanning `Built::bytes` on draws
    /// whose fed-heap byte entries do not intersect any slot-viewed named entry.
    pub(crate) slot_and_named_bits: Vec<u64>,
    /// First 4 words (slots `0..256`) of `slot_and_named_bits` stored inline.
    pub(crate) slot_and_named_inline: [u64; 4],
    /// Whether `slot_and_named_bits` has any non-zero bit at slot `>= 256` (word `>= 4`).
    pub(crate) slot_and_named_hi: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

/// Stage 0 counter: ray-hit lookup table entries bounded via `LARP_HIT_RECORD_ENDS`.
static HIT_RECORD_ENDS_APPLIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn parse_hit_record_ends(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"].iter().any(|off| v.eq_ignore_ascii_case(off))
    })
}

/// Whether 64-byte hit-lookup paint records receive bounded views (default-ON unless
/// `LARP_HIT_RECORD_ENDS=0`, ref `02-larpcity 579e4a76b #1150`).
fn hit_record_ends() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_hit_record_ends(std::env::var("LARP_HIT_RECORD_ENDS").ok().as_deref());
        tracing::info!(
            on,
            "descriptors: bounded 64 B ray-hit paint views (LARP_HIT_RECORD_ENDS=0 disables)"
        );
        on
    })
}

/// Returns `(table_slot, entry_index)` pairs for 64-byte `Srv` record tables inside
/// ray-hit lookup programs (identified by reading both 68-byte and 116-byte `Srv`
/// scene-record lists) so reads past a single-record view yield zero instead of
/// adjacent heap bytes (`02-larpcity 579e4a76b #1150`).
fn ended_entries(table_used: &[larp_shader::UsedResource]) -> Vec<(u8, u32)> {
    let has_stride = |stride| {
        table_used
            .iter()
            .any(|u| u.kind == larp_shader::ResourceType::Srv && u.stride == stride)
    };
    if !has_stride(68) || !has_stride(116) {
        return Vec::new();
    }
    table_used
        .iter()
        .filter(|u| u.kind == larp_shader::ResourceType::Srv && u.stride == 64)
        .map(|u| (u.slot, u.table_offset_dwords / 8))
        .collect()
}

fn compute_slot_and_named(every_slot: bool, slot_bits: &[u64], named_bits: &[u64]) -> (Vec<u64>, [u64; 4], bool) {
    let bits: Vec<u64> = if every_slot {
        named_bits.to_vec()
    } else {
        let len = slot_bits.len().min(named_bits.len());
        (0..len).map(|w| slot_bits[w] & named_bits[w]).collect()
    };
    let mut inline = [0u64; 4];
    for (dst, &src) in inline.iter_mut().zip(bits.iter()) {
        *dst = src;
    }
    let hi = bits.iter().skip(4).any(|&w| w != 0);
    (bits, inline, hi)
}

impl Plan {
    pub(super) fn of(t: &Translated) -> Plan {
        Self::build(
            t,
            &t.host.user_data,
            &t.host.root_srvs,
            &t.host.direct_constants,
        )
    }

    /// Builds a [`Plan`] for a lowered Tier-B `ExpandedCs` stage (`BNT-080`).
    ///
    /// `lower_expanded_mesh` lowers with `Direct::of(&[])` and always emits
    /// `direct_constants = []`, whereas `t` is the native mesh shader's translation
    /// whose `host.direct_constants` may have promoted table CBV/SRV entries to
    /// `SLOT_DIRECT_BASE + k` (`b128..`/`t128..`). Using `t.plan()` silently strips
    /// those entries from `table_used`/`tables[*]` (leaving `t252` unpopulated for
    /// `ExpandedCs`) and reads `lists`/`memory`/`structures`/`biased` from the
    /// native mesh shader instead of `expanded.cs_bindings`.
    pub(super) fn of_expanded_cs(
        t: &Translated,
        user_data: &[larp_shader::emit::UserData],
        root_srvs: &[u8],
    ) -> Plan {
        Self::build(t, user_data, root_srvs, &[])
    }

    fn build(
        t: &Translated,
        user_data: &[larp_shader::emit::UserData],
        root_srvs: &[u8],
        direct_constants: &[larp_shader::emit::DirectConstant],
    ) -> Plan {
        use larp_shader::RootType;
        use larp_shader::emit::{SLOT_MEMORY, SLOT_TABLES, SLOT_TABLES_PS, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let direct_entry = |u: &larp_shader::UsedResource| {
            matches!(u.kind, larp_shader::ResourceType::Cbv | larp_shader::ResourceType::Srv)
                && direct_constants
                    .iter()
                    .any(|d| (d.table_param, d.entry) == (u.slot, u.table_offset_dwords / 8))
        };
        let table_used: Vec<_> = t
            .used
            .iter()
            .filter(|u| u.root == RootType::Table && !direct_entry(u))
            .copied()
            .collect();
        let ended = if hit_record_ends() {
            let entries = ended_entries(&table_used);
            if !entries.is_empty()
                && HIT_RECORD_ENDS_APPLIED.fetch_add(entries.len() as u64, std::sync::atomic::Ordering::Relaxed) == 0
            {
                tracing::info!(
                    entries = entries.len(),
                    "descriptors: first bounded 64 B ray-hit paint view plan applied (LARP_HIT_RECORD_ENDS=0 disables)"
                );
            }
            entries
        } else {
            Vec::new()
        };
        let mut slots: Vec<u8> = user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables: Vec<TablePlan> = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                let slot_bits = {
                    let mut bits = Vec::new();
                    for v in host
                        .slot_views
                        .iter()
                        .filter(|v| v.1 != larp_shader::emit::EVERY_ENTRY)
                        .chain(&ended)
                        .filter(|v| v.0 == slot)
                    {
                        let at = v.1 as usize / 64;
                        if bits.len() <= at {
                            bits.resize(at + 1, 0u64);
                        }
                        bits[at] |= 1 << (v.1 % 64);
                    }
                    bits
                };
                let every_slot = host.slot_views.contains(&(slot, larp_shader::emit::EVERY_ENTRY));
                let (slot_and_named_bits, slot_and_named_inline, slot_and_named_hi) =
                    compute_slot_and_named(every_slot, &slot_bits, &named_bits);
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits,
                    every_slot,
                    slot_and_named_bits,
                    slot_and_named_inline,
                    slot_and_named_hi,
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: root_srvs.contains(&SLOT_TABLES) || root_srvs.contains(&SLOT_TABLES_PS),
            memory: root_srvs.contains(&SLOT_MEMORY),
            structures: root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
            direct: direct_constants.to_vec(),
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

// SAFETY: `translated_ptr` points into `self.shader`'s immutable `OnceLock<Translated>`,
// kept alive for the entire lifetime of `Stage` by `self.shader: Arc<Shader>`.
unsafe impl Send for Stage {}
unsafe impl Sync for Stage {}

impl Stage {
    #[inline(always)]
    pub(crate) fn translated(&self) -> &Translated {
        // SAFETY: `self.shader` owns the `OnceLock<Translated>` holding this immutable
        // `Translated` for at least `&self`'s lifetime.
        unsafe { &*self.translated_ptr }
    }
}

// A weak index allows the existing warm-and-release policy to reclaim driver objects.
type ShadowSlot = std::sync::Mutex<Option<ID3D12PipelineState>>;
static SHADOWS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, std::sync::Weak<ShadowSlot>>>> =
    std::sync::LazyLock::new(Default::default);

#[inline]
fn should_share_shadow_pso(
    name: &str,
    dynamic: bool,
    warming: bool,
    pix_or_rdoc: bool,
    cached_only: bool,
) -> bool {
    if cached_only {
        return false;
    }
    // Share non-dynamic exact-state PSOs via weak `SHADOWS` refs too
    // (`DelusionalWizard/Delusion 5121e31`, W11C-8c).
    dynamic || (!warming && !pix_or_rdoc && name.len() == 32)
}

fn shadow_pipeline(
    name: &str,
    dynamic: bool,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<(ID3D12PipelineState, Option<Arc<ShadowSlot>>)> {
    if !should_share_shadow_pso(
        name,
        dynamic,
        super::blobs::is_warming(),
        crate::pix::capturing() || super::blobs::renderdoc_loaded(),
        super::blobs::is_cached_only(),
    ) {
        return create().map(|pso| (pso, None));
    }
    let slot = {
        let mut shadows = SHADOWS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = shadows.get(name).and_then(std::sync::Weak::upgrade) {
            slot
        } else {
            if shadows.len() == shadows.capacity() {
                shadows.retain(|_, slot| slot.strong_count() != 0);
            }
            let slot = Arc::new(std::sync::Mutex::new(None));
            shadows.insert(name.to_owned(), Arc::downgrade(&slot));
            slot
        }
    };
    let mut entry = slot.lock().unwrap_or_else(|e| e.into_inner());
    let pso = match entry.as_ref() {
        Some(pso) => {
            // Record the blob name on `SHADOWS` cache hit so the warm manifest
            // still captures shared dynamic-depth-bias and exact-state pipelines (Extra-5C-3, W11C-8c).
            super::blobs::note_last_name(name);
            pso.clone()
        }
        None => {
            let pso = create()?;
            *entry = Some(pso.clone());
            pso
        }
    };
    drop(entry);
    Ok((pso, Some(slot)))
}

/// Optional escape hatch to bypass compute PSO disk blobs with static samplers
/// on NVIDIA Windows (`LARP_SKIP_STATIC_SAMPLER_PSO_BLOBS=1`).
fn compute_pipeline(
    device: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    name: &str,
    has_static_samplers: bool,
    cache: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    static BYPASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let bypass = has_static_samplers
        && *BYPASS.get_or_init(|| {
            let enabled = std::env::var("LARP_SKIP_STATIC_SAMPLER_PSO_BLOBS")
                .is_ok_and(|v| v.trim() == "1")
                && !crate::host::on_wine()
                && host().and_then(|h| h.adapter_vendor()) == Some(0x10DE);
            if enabled {
                tracing::info!(
                    "pipeline blobs: bypassing compute PSOs with static samplers (LARP_SKIP_STATIC_SAMPLER_PSO_BLOBS)"
                );
            }
            enabled
        });
    // SAFETY: the description points at live data; the blob, if any, outlives the call.
    let create = |cached: Option<&[u8]>| unsafe {
        let mode = if cached.is_some() { "load" } else { "make" };
        super::blobs::create_compute_pso(device, &*with_cached(desc, cached, |d, c| d.CachedPSO = c), mode)
    };
    let load_lib = |lib: &ID3D12PipelineLibrary1, wname: windows::core::PCWSTR| unsafe {
        lib.LoadComputePipeline(wname, desc)
    };
    super::blobs::pipeline_with_lib(device, name, "compute", cache && !bypass, load_lib, create)
}

/// Exact 3-bit OM fixed-function read bitmask stored on `HostPipeline::ff_reads`
/// (PEG-7 Release enablement).
pub(crate) const FF_READ_BLEND: u8 = 1 << 0;
pub(crate) const FF_READ_STENCIL: u8 = 1 << 1;
pub(crate) const FF_READ_DEPTH_BOUNDS: u8 = 1 << 2;

#[inline]
fn is_blend_factor(b: D3D12_BLEND) -> bool {
    b == D3D12_BLEND_BLEND_FACTOR || b == D3D12_BLEND_INV_BLEND_FACTOR
}

/// Computes the exact 3-bit OM fixed-function read bitmask from graphics PSO state:
/// - bit 0 (`FF_READ_BLEND`): any enabled RT (all 8 if `IndependentBlendEnable`, else RT0)
///   uses `D3D12_BLEND_BLEND_FACTOR` or `D3D12_BLEND_INV_BLEND_FACTOR` in any RGB/alpha blend operand.
/// - bit 1 (`FF_READ_STENCIL`): `StencilEnable` is true.
/// - bit 2 (`FF_READ_DEPTH_BOUNDS`): resolved `depth_bounds` test is enabled.
#[inline]
fn compute_ff_reads(
    blend: &D3D12_BLEND_DESC,
    depth: &D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
) -> u8 {
    let mut bits = 0u8;
    let rt_count = if blend.IndependentBlendEnable.as_bool() { 8 } else { 1 };
    if blend.RenderTarget[..rt_count].iter().any(|rt| {
        rt.BlendEnable.as_bool()
            && (is_blend_factor(rt.SrcBlend)
                || is_blend_factor(rt.DestBlend)
                || is_blend_factor(rt.SrcBlendAlpha)
                || is_blend_factor(rt.DestBlendAlpha))
    }) {
        bits |= FF_READ_BLEND;
    }
    if depth.StencilEnable.as_bool() {
        bits |= FF_READ_STENCIL;
    }
    if depth_bounds {
        bits |= FF_READ_DEPTH_BOUNDS;
    }
    bits
}

/// Precomputed full-res stochastic reflection indirect-dispatch shift classification
/// (eliminates per-dispatch string hash comparisons in `State::execute_indirect`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SrShift {
    None,
    /// `63381c3250b287fa` / `ff6fdf23ce0b9048` (`+64` B when full-res).
    Filter,
    /// `9a33a94e28209a2f` (`-64` B when full-res).
    WaterResolve,
}

/// Precomputed union of `TablePlan::named_bits` across stages of a multi-stage
/// graphics pipeline that read the same root descriptor table `slot`, letting
/// stage 0 pre-ready shared table entries in one `State::stand()` pass so
/// subsequent stages hit `fast_placed`.
pub(crate) struct SharedTableRead {
    pub(crate) slot: u8,
    pub(crate) named_bits: Vec<u64>,
    pub(crate) any_stores: bool,
}

fn compute_shared_table_reads(stages: &[Stage]) -> Vec<SharedTableRead> {
    if stages.len() < 2 {
        return Vec::new();
    }
    let mut slots: Vec<u8> = stages
        .iter()
        .flat_map(|s| s.plan.tables.iter().map(|tp| tp.slot))
        .collect();
    slots.sort_unstable();
    slots.dedup();
    let mut out = Vec::new();
    for slot in slots {
        let mut count = 0usize;
        let mut max_words = 0usize;
        let mut any_stores = false;
        for s in stages {
            if let Some(tp) = s.plan.tables.iter().find(|tp| tp.slot == slot) {
                count += 1;
                max_words = max_words.max(tp.named_bits.len());
                if s.translated().stores {
                    any_stores = true;
                }
            }
        }
        if count >= 2 {
            let mut named_bits = vec![0u64; max_words];
            for s in stages {
                if let Some(tp) = s.plan.tables.iter().find(|tp| tp.slot == slot) {
                    for (dst, &src) in named_bits.iter_mut().zip(tp.named_bits.iter()) {
                        *dst |= src;
                    }
                }
            }
            out.push(SharedTableRead { slot, named_bits, any_stores });
        }
    }
    out
}

fn compute_simple_draw_eligible(
    compute: bool,
    any_uav_writes: bool,
    traces_structures: bool,
    stages: &[Stage],
) -> bool {
    !compute
        && !any_uav_writes
        && !traces_structures
        && stages.iter().all(|s| {
            !s.plan.memory
                && s.layer_constants.is_none()
                && s.layer_constants_cbv.is_none()
                && s.root_uavs.is_empty()
                && s.root_cbvs.is_empty()
                && !s.walks_listed
        })
}

fn is_alpha_blend_pipeline(g: &GraphicsState) -> bool {
    let rt0 = &g.blend.RenderTarget[0];
    let additive = rt0.SrcBlend == D3D12_BLEND_ONE
        && rt0.DestBlend == D3D12_BLEND_ONE
        && rt0.BlendOp == D3D12_BLEND_OP_ADD;
    rt0.BlendEnable.as_bool()
        && g.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ZERO
        && !additive
}

/// Conservative `no_depth_stencil_reject` proof for `FN2-MEM.5` / `V7-E2`:
/// true iff depth bounds and stencil testing are disabled and depth testing
/// is either disabled or `ALWAYS` (never true if any depth/stencil test can reject).
#[inline]
fn compute_no_depth_stencil_reject(depth: &D3D12_DEPTH_STENCIL_DESC, depth_bounds: bool) -> bool {
    !depth_bounds
        && !depth.StencilEnable.as_bool()
        && (!depth.DepthEnable.as_bool() || depth.DepthFunc == D3D12_COMPARISON_FUNC_ALWAYS)
}

/// Scans a pixel shader DXIL container's `OSG1` (rejecting `SV_Coverage`, sys_val 14)
/// and LLVM 3.7 module-level `VALUE_SYMTAB_BLOCK` (id 14) — supporting
/// `BLOCKINFO_BLOCK` (id 0), local `DEFINE_ABBREV` (`abbrev == 2`), all LLVM 3.7
/// operand encodings (`Literal`, `Fixed`, `VBR`, `Array`, `Char6`, `Blob`),
/// `UNABBREV_RECORD` (`abbrev == 3`), and abbreviated `VST_CODE_ENTRY` (code 1) /
/// `VST_CODE_FNENTRY` (code 3) — to prove the shader contains no `dx.op.discard`
/// (exact or `dx.op.discard.` prefix). Fails closed (`false`) on non-pixel shaders,
/// `SV_Coverage`, missing symtab, unknown symtab codes, or malformed bitcode.
fn dxil_ps_no_discard(ps_dxil: &[u8]) -> bool {
    const LLVM_BITCODE_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];
    const BLOCKINFO_BLOCK: u64 = 0;
    const MODULE_BLOCK: u64 = 8;
    const VALUE_SYMTAB_BLOCK: u64 = 14;
    const BLOCKINFO_SETBID: u64 = 1;
    const BLOCKINFO_BLOCKNAME: u64 = 2;
    const BLOCKINFO_SETRECORDNAME: u64 = 3;
    const VST_CODE_ENTRY: u64 = 1;
    const VST_CODE_BBENTRY: u64 = 2;
    const VST_CODE_FNENTRY: u64 = 3;
    const D3D_NAME_COVERAGE: u32 = 14;
    const DISCARD_NAME: &[u8] = b"dx.op.discard";
    const DISCARD_PREFIX: &[u8] = b"dx.op.discard.";
    const CHAR6: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
    const MAX_ABBREVS: usize = 256;
    const MAX_ABBREV_OPS: usize = 64;

    #[derive(Clone, Copy)]
    enum AbbrevOp {
        Literal(u64),
        Fixed(u8),
        Vbr(u8),
        Array,
        Char6,
        Blob,
    }

    struct BitReader<'a> {
        bytes: &'a [u8],
        pos: usize,
        end_bit: usize,
    }
    impl<'a> BitReader<'a> {
        #[inline]
        fn read(&mut self, width: usize) -> Option<u64> {
            if width == 0 || width > 64 || self.pos.checked_add(width)? > self.end_bit {
                return None;
            }
            let mut out = 0u64;
            let mut written = 0usize;
            while written < width {
                let byte_idx = self.pos >> 3;
                let bit_off = self.pos & 7;
                let take = (8 - bit_off).min(width - written);
                let mask = ((1u16 << take) - 1) as u8;
                let chunk = (self.bytes[byte_idx] >> bit_off) & mask;
                out |= u64::from(chunk) << written;
                self.pos += take;
                written += take;
            }
            Some(out)
        }
        #[inline]
        fn vbr(&mut self, width: usize) -> Option<u64> {
            if !(2..=32).contains(&width) {
                return None;
            }
            let hi = 1u64 << (width - 1);
            let lo = hi - 1;
            let mut out = 0u64;
            let mut shift = 0usize;
            loop {
                let chunk = self.read(width)?;
                if shift >= 64 {
                    return None;
                }
                let payload = chunk & lo;
                if shift + (width - 1) > 64 && (payload >> (64 - shift)) != 0 {
                    return None;
                }
                out |= payload << shift;
                if (chunk & hi) == 0 {
                    return Some(out);
                }
                shift += width - 1;
            }
        }
        #[inline]
        fn align32(&mut self) -> Option<()> {
            let rem = self.pos & 31;
            if rem != 0 {
                let next = self.pos.checked_add(32 - rem)?;
                if next > self.end_bit {
                    return None;
                }
                self.pos = next;
            }
            Some(())
        }
        fn parse_abbrev(&mut self) -> Option<Vec<AbbrevOp>> {
            let count = usize::try_from(self.vbr(5)?).ok()?;
            if count == 0 || count > MAX_ABBREV_OPS {
                return None;
            }
            let mut ops = Vec::with_capacity(count);
            for idx in 0..count {
                if self.read(1)? != 0 {
                    ops.push(AbbrevOp::Literal(self.vbr(8)?));
                } else {
                    match self.read(3)? {
                        1 => {
                            let w = u8::try_from(self.vbr(5)?).ok()?;
                            if !(1..=32).contains(&w) {
                                return None;
                            }
                            ops.push(AbbrevOp::Fixed(w));
                        }
                        2 => {
                            let w = u8::try_from(self.vbr(5)?).ok()?;
                            if !(2..=32).contains(&w) {
                                return None;
                            }
                            ops.push(AbbrevOp::Vbr(w));
                        }
                        3 => {
                            // LLVM 3.7: Array must be the penultimate operand.
                            if idx + 2 != count {
                                return None;
                            }
                            ops.push(AbbrevOp::Array);
                        }
                        4 => ops.push(AbbrevOp::Char6),
                        5 => {
                            // LLVM 3.7: Blob must be the final operand.
                            if idx + 1 != count {
                                return None;
                            }
                            ops.push(AbbrevOp::Blob);
                        }
                        _ => return None,
                    }
                }
            }
            if count >= 2
                && matches!(ops[count - 2], AbbrevOp::Array)
                && !matches!(
                    ops[count - 1],
                    AbbrevOp::Fixed(_) | AbbrevOp::Vbr(_) | AbbrevOp::Char6
                )
            {
                return None;
            }
            Some(ops)
        }
        #[inline]
        fn read_scalar(&mut self, op: AbbrevOp) -> Option<u64> {
            match op {
                AbbrevOp::Literal(v) => Some(v),
                AbbrevOp::Fixed(w) => self.read(usize::from(w)),
                AbbrevOp::Vbr(w) => self.vbr(usize::from(w)),
                AbbrevOp::Char6 => Some(u64::from(CHAR6[self.read(6)? as usize])),
                AbbrevOp::Array | AbbrevOp::Blob => None,
            }
        }
        fn read_record(&mut self, abbrev: Option<&[AbbrevOp]>, out: &mut Vec<u64>) -> Option<()> {
            out.clear();
            if let Some(mut ops) = abbrev {
                while let Some((&op, rest)) = ops.split_first() {
                    ops = rest;
                    match op {
                        AbbrevOp::Array => {
                            let &[elem] = ops else { return None };
                            if !matches!(elem, AbbrevOp::Fixed(_) | AbbrevOp::Vbr(_) | AbbrevOp::Char6) {
                                return None;
                            }
                            let count = usize::try_from(self.vbr(6)?).ok()?;
                            let rem_bits = self.end_bit.checked_sub(self.pos)?;
                            if count > rem_bits {
                                return None;
                            }
                            out.reserve(count);
                            for _ in 0..count {
                                out.push(self.read_scalar(elem)?);
                            }
                            break;
                        }
                        AbbrevOp::Blob => {
                            if !ops.is_empty() {
                                return None;
                            }
                            let count = usize::try_from(self.vbr(6)?).ok()?;
                            self.align32()?;
                            let start = self.pos / 8;
                            let end = start.checked_add(count)?;
                            if end > self.end_bit / 8 {
                                return None;
                            }
                            out.extend(self.bytes.get(start..end)?.iter().map(|&b| u64::from(b)));
                            self.pos = end.checked_mul(8)?;
                            self.align32()?;
                        }
                        scalar => out.push(self.read_scalar(scalar)?),
                    }
                }
            } else {
                let code = self.vbr(6)?;
                let count = usize::try_from(self.vbr(6)?).ok()?;
                let rem_bits = self.end_bit.checked_sub(self.pos)?;
                if count.checked_mul(6)? > rem_bits {
                    return None;
                }
                out.reserve(count.saturating_add(1));
                out.push(code);
                for _ in 0..count {
                    out.push(self.vbr(6)?);
                }
            }
            (!out.is_empty()).then_some(())
        }
        fn enter_subblock(&mut self) -> Option<(u64, usize, usize)> {
            let id = self.vbr(8)?;
            let new_width = usize::try_from(self.vbr(4)?).ok()?;
            if !(2..=32).contains(&new_width) {
                return None;
            }
            self.align32()?;
            let len_words = usize::try_from(self.read(32)?).ok()?;
            let block_bits = len_words.checked_mul(32)?;
            let block_end = self.pos.checked_add(block_bits)?;
            if block_end > self.end_bit {
                return None;
            }
            Some((id, new_width, block_end))
        }
    }

    #[inline]
    fn name_is_discard(raw: &[u64]) -> Option<bool> {
        let mut is_exact = raw.len() == DISCARD_NAME.len();
        let mut is_prefix = raw.len() >= DISCARD_PREFIX.len();
        for (idx, &ch) in raw.iter().enumerate() {
            if ch > 255 {
                return None;
            }
            let b = ch as u8;
            if is_exact && b != DISCARD_NAME[idx] {
                is_exact = false;
            }
            if is_prefix && idx < DISCARD_PREFIX.len() && b != DISCARD_PREFIX[idx] {
                is_prefix = false;
            }
        }
        Some(is_exact || is_prefix)
    }

    #[derive(Default)]
    struct State {
        blockinfo_0: Vec<Vec<AbbrevOp>>,
        blockinfo_vst: Vec<Vec<AbbrevOp>>,
        saw_module: bool,
        saw_symtab: bool,
        record: Vec<u64>,
    }

    impl State {
        fn scan_blockinfo(&mut self, bytes: &[u8], start: usize, width: usize, end_bit: usize) -> Option<()> {
            let mut br = BitReader { bytes, pos: start, end_bit };
            let mut target_bid: Option<u64> = None;
            while br.pos < br.end_bit {
                match br.read(width)? {
                    0 => {
                        br.align32()?;
                        return (br.pos == br.end_bit).then_some(());
                    }
                    2 => {
                        let bid = target_bid?;
                        let abbrev = br.parse_abbrev()?;
                        let table = match bid {
                            BLOCKINFO_BLOCK => Some(&mut self.blockinfo_0),
                            VALUE_SYMTAB_BLOCK => Some(&mut self.blockinfo_vst),
                            _ => None,
                        };
                        if let Some(table) = table {
                            if table.len() >= MAX_ABBREVS {
                                return None;
                            }
                            table.push(abbrev);
                        }
                    }
                    abbrev if abbrev >= 3 => {
                        let ops = if abbrev == 3 {
                            None
                        } else {
                            Some(self.blockinfo_0.get((abbrev - 4) as usize)?.as_slice())
                        };
                        br.read_record(ops, &mut self.record)?;
                        match self.record[0] {
                            BLOCKINFO_SETBID => {
                                target_bid = self.record.get(1).copied();
                                if target_bid.is_none() {
                                    return None;
                                }
                            }
                            BLOCKINFO_BLOCKNAME | BLOCKINFO_SETRECORDNAME => {}
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            None
        }

        fn scan_symtab(&mut self, bytes: &[u8], start: usize, width: usize, end_bit: usize) -> Option<bool> {
            let mut br = BitReader { bytes, pos: start, end_bit };
            let mut abbrevs = self.blockinfo_vst.clone();
            while br.pos < br.end_bit {
                match br.read(width)? {
                    0 => {
                        br.align32()?;
                        return (br.pos == br.end_bit).then_some(true);
                    }
                    2 => {
                        if abbrevs.len() >= MAX_ABBREVS {
                            return None;
                        }
                        abbrevs.push(br.parse_abbrev()?);
                    }
                    abbrev if abbrev >= 3 => {
                        let ops = if abbrev == 3 {
                            None
                        } else {
                            Some(abbrevs.get((abbrev - 4) as usize)?.as_slice())
                        };
                        br.read_record(ops, &mut self.record)?;
                        match self.record[0] {
                            VST_CODE_ENTRY => {
                                if self.record.len() < 2 {
                                    return None;
                                }
                                if name_is_discard(&self.record[2..])? {
                                    return Some(false);
                                }
                            }
                            VST_CODE_BBENTRY => {
                                if self.record.len() < 2 {
                                    return None;
                                }
                            }
                            VST_CODE_FNENTRY => {
                                if self.record.len() < 3 {
                                    return None;
                                }
                                if name_is_discard(&self.record[3..])? {
                                    return Some(false);
                                }
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            None
        }

        fn scan_module(&mut self, bytes: &[u8], start: usize, width: usize, end_bit: usize) -> Option<bool> {
            let mut br = BitReader { bytes, pos: start, end_bit };
            let mut abbrevs: Vec<Vec<AbbrevOp>> = Vec::new();
            while br.pos < br.end_bit {
                match br.read(width)? {
                    0 => {
                        br.align32()?;
                        return (br.pos == br.end_bit).then_some(self.saw_symtab);
                    }
                    1 => {
                        let (id, new_width, block_end) = br.enter_subblock()?;
                        match id {
                            BLOCKINFO_BLOCK => self.scan_blockinfo(bytes, br.pos, new_width, block_end)?,
                            VALUE_SYMTAB_BLOCK => {
                                self.saw_symtab = true;
                                if !self.scan_symtab(bytes, br.pos, new_width, block_end)? {
                                    return Some(false);
                                }
                            }
                            MODULE_BLOCK => return None,
                            _ => {}
                        }
                        br.pos = block_end;
                    }
                    2 => {
                        if abbrevs.len() >= MAX_ABBREVS {
                            return None;
                        }
                        abbrevs.push(br.parse_abbrev()?);
                    }
                    abbrev if abbrev >= 3 => {
                        let ops = if abbrev == 3 {
                            None
                        } else {
                            Some(abbrevs.get((abbrev - 4) as usize)?.as_slice())
                        };
                        br.read_record(ops, &mut self.record)?;
                    }
                    _ => return None,
                }
            }
            None
        }
    }

    if ps_dxil.len() < 4 || &ps_dxil[0..4] != b"DXBC" {
        return false;
    }
    let Ok(container) = larp_shader::Container::parse(ps_dxil) else {
        return false;
    };
    let Some(dxil_part) = container.part(larp_shader::FourCC::DXIL) else {
        return false;
    };
    let Ok(prog) = larp_shader::DxilProgram::parse(dxil_part.data) else {
        return false;
    };
    if prog.kind != larp_shader::ShaderKind::Pixel {
        return false;
    }
    if let Some(osg) = container.part(larp_shader::FourCC::OSG1) {
        let Some(outputs) = parse_dxbc_sig(osg.data) else {
            return false;
        };
        if outputs.iter().any(|o| o.sys_val == D3D_NAME_COVERAGE) {
            return false;
        }
    }
    let bc = prog.bitcode;
    if bc.len() < 4 || bc[..4] != LLVM_BITCODE_MAGIC || !bc.len().is_multiple_of(4) {
        return false;
    }

    let mut top = BitReader {
        bytes: bc,
        pos: 32,
        end_bit: bc.len() * 8,
    };
    let mut state = State::default();
    while top.pos < top.end_bit {
        let Some(1) = top.read(2) else {
            return false;
        };
        let Some((id, new_width, block_end)) = top.enter_subblock() else {
            return false;
        };
        match id {
            BLOCKINFO_BLOCK => {
                if state.scan_blockinfo(bc, top.pos, new_width, block_end).is_none() {
                    return false;
                }
            }
            MODULE_BLOCK if !state.saw_module => {
                state.saw_module = true;
                match state.scan_module(bc, top.pos, new_width, block_end) {
                    Some(true) => return true,
                    _ => return false,
                }
            }
            _ => return false,
        }
        top.pos = block_end;
    }
    false
}

/// Computes immutable `FN2-MEM.5` full-overwrite proof fields from the final host
/// blend state, depth-stencil state, depth-bounds flag, and optional pixel shader DXIL:
/// `(rt0_color_write_mask, rt0_blend_enabled, logic_op_enabled, no_depth_stencil_reject, no_shader_discard)`.
fn compute_overwrite_flags(
    blend: &D3D12_BLEND_DESC,
    depth: &D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    ps_dxil: Option<&[u8]>,
) -> (u8, bool, bool, bool, bool) {
    let rt0 = &blend.RenderTarget[0];
    let rt0_color_write_mask = rt0.RenderTargetWriteMask;
    let rt0_blend_enabled = rt0.BlendEnable.as_bool();
    let logic_op_enabled = rt0.LogicOpEnable.as_bool();
    let no_depth_stencil_reject = compute_no_depth_stencil_reject(depth, depth_bounds);
    let no_shader_discard =
        !blend.AlphaToCoverageEnable.as_bool() && ps_dxil.is_some_and(dxil_ps_no_discard);
    (
        rt0_color_write_mask,
        rt0_blend_enabled,
        logic_op_enabled,
        no_depth_stencil_reject,
        no_shader_discard,
    )
}

/// Serializes `SetPipelineState` calls across threads (`01-vodka 42d8d12`,
/// `W16A-10 #1`, #2624/#911; NVIDIA driver `621.47` `nvwgf2umx.dll+0xfd8ab9`
/// `0xC0000409` `FAST_FAIL_FATAL_APP_EXIT` mitigation).
///
/// `LARP_PSO_FIRST_BIND_LOCK` modes:
/// - unset / `auto`: `Striped` when NVIDIA leaves D3D12 background shader work
///   active (Windows Developer Mode off), otherwise `First`.
/// - `first` / `1` / `on` / `true` / `yes`: serialize only each PSO's first
///   bind; subsequent binds cost one Acquire load.
/// - `striped`: hold the 64-stripe lock on every `SetPipelineState` for a PSO
///   key (serializes concurrent same-PSO binds even after the first bind).
/// - `always` / `global`: hold a single global lock across all `SetPipelineState`
///   calls (strictest diagnostic/workaround mode).
/// - `0` / `off` / `false` / `no`: disabled.
#[derive(Default)]
pub(crate) struct FirstBind(std::sync::atomic::AtomicBool);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum FirstBindMode {
    Off = 1,
    First = 2,
    Striped = 3,
    Always = 4,
}

/// Clean-room NVIDIA 256-stripe lock table (`W23A-14`): wider striping reduces
/// false contention while sorted multi-shader locking prevents cross-PSO shared
/// shader first-bind races (`0x444` RTX 5060 fault) deadlock-free.
const FIRST_BIND_STRIPES: usize = 256;
static FIRST_BIND_LOCKS: [std::sync::Mutex<()>; FIRST_BIND_STRIPES] =
    [const { std::sync::Mutex::new(()) }; FIRST_BIND_STRIPES];
static GLOBAL_BIND_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static FIRST_BIND_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

thread_local! {
    /// Set when the current thread's most recent `HostPipeline::build` ended in
    /// a transient D3D12 driver refusal eligible for bounded backoff retry
    /// (`W23A-14`, ported from `48-amer dd1af49`, `GPL-3.0-or-later`).
    /// Copyright (C) 2026 Moriz Brasco (AMER) — GPL-3.0 §7(b) notice preserved.
    static TRANSIENT_DRIVER_REFUSAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Returns and clears whether the last `HostPipeline::new` on this thread ended
/// in a D3D12 driver refusal eligible for bounded backoff retry.
pub(super) fn take_transient_driver_refusal() -> bool {
    TRANSIENT_DRIVER_REFUSAL.replace(false)
}

fn parse_first_bind_lock_mode(raw: Option<&str>) -> Option<FirstBindMode> {
    let trimmed = raw.map(str::trim).unwrap_or("");
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    if ["0", "off", "false", "no"].iter().any(|off| trimmed.eq_ignore_ascii_case(off)) {
        return Some(FirstBindMode::Off);
    }
    if ["striped", "all_striped"].iter().any(|s| trimmed.eq_ignore_ascii_case(s)) {
        return Some(FirstBindMode::Striped);
    }
    if ["always", "global"].iter().any(|s| trimmed.eq_ignore_ascii_case(s)) {
        return Some(FirstBindMode::Always);
    }
    if ["first", "1", "on", "true", "yes"].iter().any(|s| trimmed.eq_ignore_ascii_case(s)) {
        return Some(FirstBindMode::First);
    }
    tracing::warn!(
        value = trimmed,
        "LARP_PSO_FIRST_BIND_LOCK: unknown value; using auto (expected auto|first|striped|always|0)"
    );
    None
}

fn auto_first_bind_mode(is_nvidia: bool, bg_still_running: bool) -> FirstBindMode {
    if is_nvidia && bg_still_running {
        FirstBindMode::Striped
    } else {
        FirstBindMode::First
    }
}

#[cold]
#[inline(never)]
fn resolve_first_bind_mode() -> FirstBindMode {
    let raw = std::env::var("LARP_PSO_FIRST_BIND_LOCK").ok();
    let explicit = parse_first_bind_lock_mode(raw.as_deref());
    let (mode, cache) = if let Some(mode) = explicit {
        (mode, true)
    } else {
        let vendor = crate::vendor::vendor();
        let bg = crate::background::still_running_unasked();
        match bg {
            Some(bg_running) if vendor != 0 => {
                (auto_first_bind_mode(vendor == crate::vendor::NVIDIA, bg_running), true)
            }
            _ => (FirstBindMode::First, false),
        }
    };
    if cache
        && FIRST_BIND_MODE
            .compare_exchange(0, mode as u8, std::sync::atomic::Ordering::Release, std::sync::atomic::Ordering::Relaxed)
            .is_ok()
        && mode != FirstBindMode::First
    {
        tracing::info!(
            ?mode,
            explicit = explicit.is_some(),
            "pipelines: SetPipelineState lock mode active (LARP_PSO_FIRST_BIND_LOCK)"
        );
    }
    mode
}

#[inline]
fn first_bind_mode() -> FirstBindMode {
    match FIRST_BIND_MODE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => FirstBindMode::Off,
        2 => FirstBindMode::First,
        3 => FirstBindMode::Striped,
        4 => FirstBindMode::Always,
        _ => resolve_first_bind_mode(),
    }
}

fn first_bind_stripe(key: usize) -> usize {
    let mixed = (key as u64 >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed >> 56) as usize & (FIRST_BIND_STRIPES - 1)
}

/// Computes sorted, deduplicated stripe indices covering `pso_key` plus every
/// shared stage shader pointer so multi-stage PSO binds lock in strict total order.
fn sorted_stage_stripes(pso_key: usize, stages: &[Stage]) -> Vec<usize> {
    let mut stripes = Vec::with_capacity(stages.len() + 1);
    stripes.push(first_bind_stripe(pso_key));
    for stage in stages {
        let skey = Arc::as_ptr(&stage.shader) as usize;
        stripes.push(first_bind_stripe(skey));
    }
    stripes.sort_unstable();
    stripes.dedup();
    stripes
}

#[inline]
fn run_with_mode<R>(
    mode: FirstBindMode,
    done: Option<&std::sync::atomic::AtomicBool>,
    key: usize,
    bind: impl FnOnce() -> R,
) -> R {
    match mode {
        FirstBindMode::Off => bind(),
        FirstBindMode::First => {
            if let Some(flag) = done {
                if flag.load(std::sync::atomic::Ordering::Acquire) {
                    bind()
                } else {
                    run_first_locked(key, flag, bind)
                }
            } else {
                bind()
            }
        }
        FirstBindMode::Striped => run_striped_locked(key, done, bind),
        FirstBindMode::Always => run_global_locked(done, bind),
    }
}

#[cold]
#[inline(never)]
fn run_first_locked<R>(key: usize, flag: &std::sync::atomic::AtomicBool, bind: impl FnOnce() -> R) -> R {
    let _held = FIRST_BIND_LOCKS[first_bind_stripe(key)].lock().unwrap_or_else(|e| e.into_inner());
    let result = bind();
    flag.store(true, std::sync::atomic::Ordering::Release);
    result
}

#[inline(never)]
fn run_striped_locked<R>(key: usize, flag: Option<&std::sync::atomic::AtomicBool>, bind: impl FnOnce() -> R) -> R {
    let _held = FIRST_BIND_LOCKS[first_bind_stripe(key)].lock().unwrap_or_else(|e| e.into_inner());
    let result = bind();
    if let Some(flag) = flag {
        flag.store(true, std::sync::atomic::Ordering::Release);
    }
    result
}

#[inline(never)]
fn run_global_locked<R>(flag: Option<&std::sync::atomic::AtomicBool>, bind: impl FnOnce() -> R) -> R {
    let _held = GLOBAL_BIND_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let result = bind();
    if let Some(flag) = flag {
        flag.store(true, std::sync::atomic::Ordering::Release);
    }
    result
}

impl FirstBind {
    #[inline]
    pub(crate) fn run<R>(&self, key: usize, bind: impl FnOnce() -> R) -> R {
        run_with_mode(first_bind_mode(), Some(&self.0), key, bind)
    }

    /// Serializes first-bind (or striped NVIDIA bind) across `pso_key` and all
    /// shared stage shaders in ascending stripe order (`W23A-14`).
    #[inline]
    pub(crate) fn run_for_stages<R>(
        &self,
        pso_key: usize,
        stages: &[Stage],
        bind: impl FnOnce() -> R,
    ) -> R {
        let mode = first_bind_mode();
        match mode {
            FirstBindMode::Off => bind(),
            FirstBindMode::Always => run_global_locked(Some(&self.0), bind),
            FirstBindMode::First if self.0.load(std::sync::atomic::Ordering::Acquire) => bind(),
            FirstBindMode::First | FirstBindMode::Striped => {
                run_sorted_stripes_locked(pso_key, stages, Some(&self.0), bind)
            }
        }
    }
}

#[cold]
#[inline(never)]
fn run_sorted_stripes_locked<R>(
    pso_key: usize,
    stages: &[Stage],
    flag: Option<&std::sync::atomic::AtomicBool>,
    bind: impl FnOnce() -> R,
) -> R {
    let stripes = sorted_stage_stripes(pso_key, stages);
    let mut guards = Vec::with_capacity(stripes.len());
    for idx in stripes {
        guards.push(FIRST_BIND_LOCKS[idx].lock().unwrap_or_else(|e| e.into_inner()));
    }
    let result = bind();
    if let Some(flag) = flag {
        flag.store(true, std::sync::atomic::Ordering::Release);
    }
    drop(guards);
    result
}

/// Applies the active [`FirstBindMode`] guard at `SetPipelineState` sites that
/// rebind an already-created `ID3D12PipelineState` without holding a `&FirstBind`
/// (e.g. MDEI restores and POD replay). Zero-lock fast path under `First`/`Off`.
#[inline]
pub(crate) fn bind_pso_raw<R>(key: usize, bind: impl FnOnce() -> R) -> R {
    run_with_mode(first_bind_mode(), None, key, bind)
}

/// `RootType::Other` code matching `larp_shader::emit::USER_PACKED_GROUPS` (`WL3-D1.1` / `NS3-7.3`).
pub(crate) const USER_PACKED_GROUPS_ROOT: u32 = 0x10d;
/// Low bits of the `USER_PACKED_GROUPS` root word holding the title's group count along the packed axis.
pub(crate) const PACKED_GROUPS_COUNT_BITS: u32 = 28;
/// `USER_PACKED_GROUPS` word executing one title group per host group (identity / fail-closed fallback).
pub(crate) const PACKED_ONE: u32 = (1 << PACKED_GROUPS_COUNT_BITS) - 1;

/// Decoded `USER_PACKED_GROUPS` root slot and packing shape mirroring
/// `larp_shader::emit::bitcode::pack::PackedShape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackedGroupsBinding {
    pub(crate) param: u32,
    pub(crate) dword: u32,
    /// `log2(groups_per_host_group)` (`1` for `2x`, `2` for `4x`).
    pub(crate) by: u32,
    /// Dispatch axis packed (`0..=2`).
    pub(crate) axis: u32,
    /// `log2` partner spacing (`0` = contiguous).
    pub(crate) apart: u32,
}

impl PackedGroupsBinding {
    /// Decodes `PackedShape::code()` (`by:4 | axis:2 << 4 | apart:4 << 6`),
    /// returning `None` for unpacked (`by == 0`) or out-of-range shapes.
    pub(crate) const fn from_code(param: u32, dword: u32, code: u32) -> Option<Self> {
        let by = code & 0xF;
        let axis = (code >> 4) & 0x3;
        let apart = (code >> 6) & 0xF;
        if by == 0 || by > 2 || axis > 2 || apart > 15 {
            None
        } else {
            Some(Self { param, dword, by, axis, apart })
        }
    }

    /// Title groups packed into one host group (`2` or `4`).
    #[cfg(test)]
    pub(crate) const fn factor(self) -> u32 {
        1u32 << self.by
    }

    /// Host groups needed for `title_groups` title groups along `self.axis`.
    pub(crate) const fn host_groups(self, title_groups: u32) -> u32 {
        let groups = 1u32 << self.by;
        let block = 1u32 << self.apart;
        let chunk = groups * block;
        let full = title_groups / chunk;
        let rem = title_groups % chunk;
        full * block + if rem > block { block } else { rem }
    }

    /// Encodes the `USER_PACKED_GROUPS` root word for `title_groups` title groups.
    pub(crate) const fn word(self, title_groups: u32) -> u32 {
        (self.by << PACKED_GROUPS_COUNT_BITS) | (title_groups & PACKED_ONE)
    }
}

/// Scales a direct compute dispatch for `binding` (`None` / factor 1 = zero-cost identity no-op).
/// Fails closed to `(groups, PACKED_ONE)` when any dimension is zero, exceeds `PACKED_ONE`, or
/// would still exceed the host dispatch limit after packing.
pub(crate) fn scale_packed_dispatch(
    binding: Option<PackedGroupsBinding>,
    groups: [u32; 3],
    max_x: u32,
    max_yz: u32,
) -> ([u32; 3], u32) {
    let Some(pg) = binding else {
        return (groups, PACKED_ONE);
    };
    if groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
        return (groups, PACKED_ONE);
    }
    let axis = pg.axis as usize;
    let title_groups = groups[axis];
    if title_groups > PACKED_ONE {
        return (groups, PACKED_ONE);
    }
    let host_groups = pg.host_groups(title_groups);
    let limit = if axis == 0 { max_x } else { max_yz };
    if host_groups == 0 || host_groups > limit {
        return (groups, PACKED_ONE);
    }
    let mut scaled = groups;
    scaled[axis] = host_groups;
    (scaled, pg.word(title_groups))
}

pub(crate) struct HostPipeline {
    pub(crate) depth_bias: Option<[f32; 3]>,
    _shared_shadow: Option<Arc<ShadowSlot>>,
    /// Serializes first `SetPipelineState` bind per PSO (`W16A-10 #1`).
    pub(crate) first_bind: FirstBind,
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    /// Native hardware mesh execution on 100% of RTX 20–50 / RDNA 2–4 / Arc PSOs;
    /// Tier-A `CornerVs` or Tier-B `ExpandedCs` on `LegacyCompat` GPUs (`NM-2b`).
    pub(crate) mesh_exec: crate::legacy::MeshExec,
    /// R2-3: non-additive alpha-blended graphics pipeline with `DepthWriteMask == ZERO`
    /// (available in release builds too so FSR reactive-mask tagging does not rely on
    /// diagnostics-only `state` text).
    pub(crate) alpha_blend: bool,
    /// Immutable `FN2-MEM.5` RT0 full-overwrite proof fields (from final host blend,
    /// depth-stencil, depth-bounds, and pixel shader DXIL metadata).
    pub(crate) rt0_color_write_mask: u8,
    pub(crate) rt0_blend_enabled: bool,
    pub(crate) logic_op_enabled: bool,
    pub(crate) no_depth_stencil_reject: bool,
    pub(crate) no_shader_discard: bool,
    /// Dynamic RGB blend-factor scaling for `PS_corona` (`aa234683ca380edb`, `crate::corona`).
    pub(crate) corona: bool,
    pub(crate) pso: ID3D12PipelineState,
    /// R2-2 / V3-6.1: optional DXR 1.2 SER RayGen-only state object sharing `root`
    /// for compute RT shaders replaced with a `.raygen.hlsl` SER library (`LARP_RT_SER=1`).
    pub(crate) ser: Option<crate::shader_replace::SerStateObject>,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// Precomputed union of `TablePlan::named_bits` for root table slots read
    /// by at least two stages of a graphics pipeline (sorted by `slot`).
    pub(crate) shared_table_reads: Vec<SharedTableRead>,
    /// Precomputed: whether any stage traces or reads host ray-tracing acceleration structures.
    pub(crate) traces_structures: bool,
    /// Precomputed: whether any stage can store to buffers/UAVs (`Translated::stores`).
    pub(crate) any_stores: bool,
    /// Precomputed: whether any stage can store to buffer OR image UAVs (`stores || stores_images`).
    pub(crate) any_uav_writes: bool,
    /// Precomputed: whether this graphics pipeline qualifies for the zero-dirty
    /// `State::execute_indirect` fast path (`LARP_DRAW_DIRTY_SKIP=1`).
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(crate) simple_draw_eligible: bool,
    /// Precomputed: for compute pipelines whose shader consumes `USER_GROUP_BASE`,
    /// `(root_param, dword_index)` of the user-data word holding the base group.
    pub(crate) group_base: Option<(u32, u32)>,
    /// Precomputed: for compute pipelines whose shader consumes `USER_PACKED_GROUPS`
    /// (`WL3-D1.1` / `NS3-7.3`), decoded root slot and packing shape (`None` = factor 1).
    pub(crate) packed_groups: Option<PackedGroupsBinding>,
    /// Precomputed static indirect-dispatch bound class for `stages[0]` (eliminates
    /// per-call `&str` binary searches in `State::execute_indirect`).
    pub(crate) indirect_bound: crate::indirect::BoundClass,
    /// Precomputed reflection indirect-dispatch record shift class for `stages[0]`.
    pub(crate) sr_shift: SrShift,
    /// Exact 3-bit OM fixed-function read bitmask (`FF_READ_BLEND | FF_READ_STENCIL | FF_READ_DEPTH_BOUNDS`;
    /// always `0` for compute pipelines, available in both Release and diagnostics builds).
    pub(crate) ff_reads: u8,
    /// True on NVIDIA Blackwell for `c89f7bd38af4f529` (`CS_SceneColorTemporalResolveDualOutputDOFAware`)
    /// so `draw.rs` emits a post-dispatch compute UAV barrier (`W8A-19` clean-room).
    pub(crate) post_temporal_barrier: bool,
    /// Precomputed: `a1f6cdf8874960a9` (`CS_DistanceWindowEmissivesCulling`,
    /// `larpcity/larp e06dad52`, W11A-5) so `draw.rs` avoids per-dispatch string compares.
    pub(crate) window_visibility_barrier: bool,
    /// Precomputed: `3592426e3e9142d8` far-structure primary RT gather tracing RTAS
    /// (`cuddlyblanket/larp-frontier 44bb4db` / `ka1qux/clancy-larp de8f57a`, W11A-11).
    pub(crate) rt_gather_primary_far: bool,
    /// Precomputed: `b58eb3ca6ee46427` far-structure irradiance RT gather tracing RTAS
    /// (`cuddlyblanket/larp-frontier 44bb4db` / `ka1qux/clancy-larp de8f57a`, W11A-11).
    pub(crate) rt_gather_irradiance_far: bool,
    /// Precomputed: true for compute pipelines that need RT-off post-dispatch stand-in
    /// passes (`ambient`, `gloss`, or `sky_gather_zero`) so indirect dispatch excludes
    /// them from MDEI batching when RT is off (`GH #65/#67`).
    pub(crate) rt_off_post_dispatch: bool,
    /// Precomputed `(table_slot, table_offset_dwords)` for RAGE's 116-byte
    /// `grcRtHitRecord` SRV table on compute ray-hit lookup pipelines (`NS3-4.2`).
    pub(crate) hit_record_table: Option<(u8, u32)>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// How `RECTANGLES` (`TOPO(19)`) draws are completed on the host:
    /// geometry stage (`rect_list_gs`), zero-GS vertex expansion
    /// (`ExpandTriangles`), or CPU fallback (`None`).
    pub(crate) rects: RectMode,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: Arc<str>,
    /// Interned 1-based pipeline name ID for lock-free `HostList::used_pipeline`.
    pub(crate) name_id: u32,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
    /// Record-time raw reflection sibling PSOs for Beer RR's five programs (`crate::rrraw`).
    pub(crate) raw: Option<Box<crate::rrraw::sibling::RawSibling>>,
}

// SAFETY: `HostPipeline` is immutable after construction (aside from `card_name: OnceLock`)
// and D3D12 `ID3D12PipelineState` / `ID3D12RootSignature` COM objects are free-threaded.
unsafe impl Send for HostPipeline {}
// SAFETY: as above.
unsafe impl Sync for HostPipeline {}

/// Precomputed compute barrier classification (`W11A-5` / `W11A-11`).
#[inline]
fn classify_compute_barriers(hash: &str, traces_structures: bool) -> (bool, bool, bool) {
    (
        hash.eq_ignore_ascii_case("a1f6cdf8874960a9"),
        traces_structures && hash.eq_ignore_ascii_case("3592426e3e9142d8"),
        traces_structures && hash.eq_ignore_ascii_case("b58eb3ca6ee46427"),
    )
}

/// Per-stage lean (unpromoted) retry schedule for VS+PS 64-DWORD root-signature
/// overflow (`skuza-oss/vodka b487da3`, W11D-9c).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum LeanStages {
    None,
    Vertex,
    Pixel,
    All,
}

impl LeanStages {
    #[inline]
    fn of(self, i: usize) -> bool {
        matches!((self, i), (Self::All, _) | (Self::Vertex, 0) | (Self::Pixel, 1))
    }

    fn retry(
        self,
        cost: u32,
        pair: bool,
        promoted: &[bool],
        available: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        if cost <= larp_shader::emit::ROOT_DWORDS || !promoted.contains(&true) {
            return None;
        }
        if !pair {
            return (self == Self::None).then_some(Self::All);
        }
        debug_assert_eq!(promoted.len(), 2);
        [Self::Vertex, Self::Pixel, Self::All].into_iter().find(|&candidate| {
            candidate > self
                && promoted
                    .iter()
                    .enumerate()
                    .all(|(i, &has)| !candidate.of(i) || (has && available(i)))
        })
    }

    #[inline]
    fn can_fallback(self, fallback: bool, index: usize, quad: bool, replaced: bool) -> bool {
        !fallback && !self.of(index) && !quad && replaced
    }
}

/// Action taken when a pipeline stage's active DXIL declares `SFI0` features the
/// host adapter lacks: fall back to the original translation when the offending
/// stage is a shader replacement, otherwise refuse the pipeline outright.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MissingCapAction {
    Proceed,
    Fallback(&'static str),
    Refuse(&'static str),
}

#[inline]
fn missing_cap_action(
    caps: &crate::hostcaps::Caps,
    dxil: &[u8],
    stage_can_fallback: bool,
) -> MissingCapAction {
    let Some(why) = caps.lacks(crate::hostcaps::features(dxil)) else {
        return MissingCapAction::Proceed;
    };
    if stage_can_fallback {
        MissingCapAction::Fallback(why)
    } else {
        MissingCapAction::Refuse(why)
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// Returns the active `ID3D12PipelineState` together with its own [`FirstBind`]
    /// guard so alternate `rrraw` sibling PSOs never bypass first-bind locking.
    #[inline]
    pub(crate) fn bound_pso_and_guard(
        &self,
        token: crate::rrraw::state::Token,
    ) -> (&ID3D12PipelineState, &FirstBind) {
        self.raw
            .as_ref()
            .and_then(|raw| raw.bound_with_guard(token))
            .unwrap_or((&self.pso, &self.first_bind))
    }

    pub(crate) fn raw_program(&self) -> Option<u64> {
        self.raw_programs().next()
    }

    pub(crate) fn raw_programs(&self) -> impl Iterator<Item = u64> + Clone + '_ {
        self.stages.iter().filter_map(crate::rrraw::sibling::program_of)
    }

    pub(crate) fn raw_executed(
        &self,
        list: &crate::host::HostList,
        program: u64,
        token: crate::rrraw::state::Token,
        boot: Option<crate::rrraw::state::BootFrame>,
        pso: usize,
    ) {
        use crate::rrraw::state::{BootNote, Taint, boot_note, note_bound, taint};
        let sibling = self
            .raw
            .as_ref()
            .and_then(|raw| raw.bound(token))
            .is_some_and(|raw| windows::core::Interface::as_raw(raw) as usize == pso);
        match boot {
            Some(frame) => boot_note(list, frame, BootNote::Dispatch { program, sibling }),
            None if sibling => note_bound(program, token),
            None if token.raw => taint(Taint::Refused(crate::rrraw::SIBLING_ABSENT)),
            None => {}
        }
    }

    /// Looks up the precomputed union of `named_bits` across stages sharing
    /// root table `slot`, if at least two stages of this pipeline read `slot`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn shared_table_read(&self, slot: u8) -> Option<&SharedTableRead> {
        self.shared_table_reads.iter().find(|r| r.slot == slot)
    }

    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let dynamic = g.is_some_and(|g| g.host_raster(true).1.is_some()) && host()?.dynamic_depth_bias;
        let made = Self::build(shaders, g, quad, dynamic, false, LeanStages::None, true);
        if dynamic && made.is_none() && !super::blobs::passed_over() && !super::blobs::is_cached_only() {
            return Self::build(shaders, g, quad, false, false, LeanStages::None, true);
        }
        made
    }

    fn build(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
        dynamic: bool,
        fallback: bool,
        lean: LeanStages,
        allow_fixed: bool,
    ) -> Option<HostPipeline> {
        TRANSIENT_DRIVER_REFUSAL.set(false);
        let _zone = larp_tracy::zone!("host pipeline", "{shaders:?}");
        let warming = super::blobs::is_warming();
        let cached_only = super::blobs::is_cached_only();
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first)?),
            _ => None,
        };
        let legacy_mesh = mesh.is_some() && !host()?.mesh_shaders();
        if legacy_mesh && !crate::legacy::compat().mesh_emul {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        fn translation_inner(
            s: &Shader,
            use_legacy_corner: bool,
            quad: bool,
            fallback: bool,
            lean: bool,
            unpacked: bool,
        ) -> Option<&Translated> {
            if use_legacy_corner
                && s.stage == "mesh"
                && let Some((ct, _)) = s.legacy_corner.get().and_then(Option::as_ref)
            {
                return Some(ct);
            }
            if super::blobs::is_cached_only() {
                let slot = if unpacked {
                    match (lean, quad) {
                        (true, true) => &s.quad_lean_unpacked,
                        (true, false) => &s.lists_unpacked,
                        (false, true) => &s.quad_unpacked,
                        (false, false) => &s.unpacked,
                    }
                } else if lean {
                    if quad { &s.quad_lean } else { &s.lists }
                } else if quad {
                    &s.quad
                } else if fallback && s.translated.get().and_then(Option::as_ref).is_some_and(|t| t.replaced) {
                    &s.unreplaced
                } else {
                    &s.translated
                };
                return slot.get().and_then(Option::as_ref);
            }
            if unpacked {
                if lean {
                    if quad {
                        s.quad_unpromoted_unpacked_translated()
                    } else {
                        s.lists_unpacked_translated()
                    }
                } else if quad {
                    s.quad_unpacked_translated()
                } else {
                    s.unpacked_translated()
                }
            } else if lean {
                if quad {
                    s.quad_unpromoted_translated()
                } else {
                    s.lists_translated()
                }
            } else if quad {
                s.quad_translated()
            } else if fallback && s.translated().is_some_and(|t| t.replaced) {
                s.unreplaced_translated()
            } else {
                s.translated()
            }
        }
        // On legacy GPUs lacking mesh shaders (`V7-L1`), lower Tier-A `MeshCorner` ONCE
        // up front so root signatures, `Stage` binding plans, and graphics PSOs share
        // the lowered VS's exact `user_data` and root descriptors.
        let force_expanded = legacy_mesh
            && mesh.is_some_and(|ms| crate::legacy::prefer_expanded(&ms.hash));
        let legacy_corner = if legacy_mesh && !force_expanded {
            let corner_t0 = super::make::holding_input().then(std::time::Instant::now);
            let resolved = mesh.and_then(|ms| ms_full_corner(ms, cached_only));
            if let Some(t0) = corner_t0 {
                HOLD_CORNER_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            resolved
        } else {
            None
        };
        // Each stage: `(shader, visibility, quad_masked, unpacked_hpairs)`.
        let mut any_unpacked = false;
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false, false)]
        } else {
            let (first_shader, first_vis) = match (mesh, find("vertex")) {
                (Some(ms), _) => (
                    ms,
                    if legacy_mesh {
                        D3D12_SHADER_VISIBILITY_VERTEX
                    } else {
                        D3D12_SHADER_VISIBILITY_MESH
                    },
                ),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let pixel = find("pixel");
            let (first_unpacked, pixel_unpacked) =
                if larp_shader::emit::hpairs::level() == larp_shader::emit::hpairs::Level::On {
                    let first_t = if let Some((ct, _)) = legacy_corner {
                        ct
                    } else if cached_only {
                        first_shader.translated.get()?.as_ref()?
                    } else {
                        first_shader.translated()?
                    };
                    let pixel_t = match pixel {
                        Some(ps) => Some(if cached_only {
                            ps.translated.get()?.as_ref()?
                        } else {
                            ps.translated()?
                        }),
                        None => None,
                    };
                    let first_replaced = !fallback && first_t.replaced;
                    let pixel_replaced = pixel_t.map(|p| !fallback && p.replaced);
                    let packs = if cached_only {
                        *first_shader.packs_outputs.get()?
                    } else {
                        first_shader.packs_outputs()
                    };
                    larp_shader::emit::hpairs::unpacked_stages(
                        packs,
                        first_replaced,
                        pixel_replaced,
                        hpairs_primitive(g),
                    )
                } else {
                    (false, false)
                };
            any_unpacked = first_unpacked || pixel_unpacked;
            let mut stages = vec![(first_shader, first_vis, false, first_unpacked)];
            stages.extend(pixel.map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad, pixel_unpacked)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false, false)));
            stages
        };
        struct StageLookup<'c>(Option<&'c Translated>);
        impl<'c> StageLookup<'c> {
            #[inline]
            fn get<'s>(
                &self,
                s: &'s Shader,
                quad: bool,
                fallback: bool,
                lean: bool,
                unpacked: bool,
            ) -> Option<&'s Translated>
            where
                'c: 's,
            {
                if let Some(ct) = self.0
                    && s.stage == "mesh"
                {
                    return Some(ct);
                }
                translation_inner(s, false, quad, fallback, lean, unpacked)
            }
        }
        let lookup = StageLookup(legacy_corner.map(|(ct, _)| ct));
        let translation = |s, quad, fallback, lean, unpacked| lookup.get(s, quad, fallback, lean, unpacked);
        let mut can_fallback = false;
        for (i, &(s, _, quad, unpacked)) in stages.iter().enumerate() {
            let selected = translation(s, quad, fallback, lean.of(i), unpacked)?;
            can_fallback |= !unpacked && lean.can_fallback(fallback, i, quad, selected.replaced);
        }
        if compute.is_none() && g.is_none() {
            return refuse("graphics state not kept (plain description)", shaders);
        }
        let host = host()?;
        let is_shared_sys_srv = |slot: u8| {
            slot == larp_shader::emit::SLOT_SHIFTS
                || slot == larp_shader::emit::SLOT_STRIDES
                || slot == larp_shader::emit::SLOT_MEMORY
        };
        let both_use_sys_srv = |slot: u8| -> bool {
            compute.is_none()
                && stages.len() >= 2
                && is_shared_sys_srv(slot)
                && stages.iter().enumerate().all(|(i, &(s, _, q, u))| {
                    translation(s, q, fallback, lean.of(i), u).is_some_and(|tr| tr.host.root_srvs.contains(&slot))
                })
        };
        let mut shared_sys_srvs: Vec<(u8, u32)> = Vec::new();
        // What the card lacks (`crate::hostcaps`): said here once a reason, not left to the
        // driver's refusal of each pipeline. Inspect `.dxil()` (the active translated or
        // replacement DXIL; `seal_dxil()` moves bytes out of `.host.dxil`).
        let caps = crate::hostcaps::of(&host.device);
        for (i, &(s, _, quad, unpacked)) in stages.iter().enumerate() {
            if legacy_mesh && i == 0 {
                continue;
            }
            let selected = translation(s, quad, fallback, lean.of(i), unpacked)?;
            let dxil = selected.dxil();
            let stage_fallback =
                !unpacked && lean.can_fallback(fallback, i, quad, selected.replaced);
            match missing_cap_action(caps, &dxil, stage_fallback) {
                MissingCapAction::Proceed => {}
                MissingCapAction::Fallback(why) => {
                    tracing::warn!(
                        ?shaders,
                        stage = i,
                        reason = why,
                        "host pipeline: shader replacement uses a feature the host GPU lacks, retrying with the translation"
                    );
                    return Self::build(shaders, g, quad, dynamic, true, LeanStages::None, allow_fixed);
                }
                MissingCapAction::Refuse(why) => return refuse(why, shaders),
            }
        }

        // The root signature the translated shaders' bindings define.
        // Phase 12A (`LARP_GLOBAL_ROOT_SIG=1`): match one of 3 unified global root
        // signatures (`GlobalMesh`, `GlobalVs`, `GlobalCompute`) first so PSO switches
        // never re-bind root signatures or flush `Sent` root-arg caches.
        let zero_gs_rect = compute.is_none()
            && mesh.is_none()
            && g.is_some_and(|g| g.topology.0 == RECTANGLES)
            && stages.first().is_some_and(|&(vs_shader, _, vs_quad, vs_unpacked)| {
                let Some(vs_t) = translation(vs_shader, vs_quad, fallback, lean.of(0), vs_unpacked) else {
                    return false;
                };
                let vs_dxil = vs_t.dxil();
                let ps_dxil = stages
                    .get(1)
                    .and_then(|&(ps_shader, _, ps_quad, ps_unpacked)| {
                        translation(ps_shader, ps_quad, fallback, lean.of(1), ps_unpacked)
                    })
                    .map(|t| t.dxil());
                zero_gs_rect_eligible(&vs_shader.hash, vs_t.replaced, &vs_dxil, ps_dxil.as_deref())
            });
        let cache = true;
        let has_any_static_samplers = stages.iter().enumerate().any(|(i, &(s, _, quad, unpacked))| {
            translation(s, quad, fallback, lean.of(i), unpacked)
                .is_some_and(|tr| !tr.host.static_samplers.is_empty() || tr.host.global_samplers_mask != 0)
        });
        let fixed_list = if allow_fixed
            && crate::vendor::vendor() == crate::vendor::NVIDIA
            && !crate::host::on_wine()
        {
            compute.and_then(|cs| {
                let tr = translation(cs, false, fallback, lean.of(0), false)?;
                FixedList::prove(cs, tr, &tr.plan().tables)
            })
        } else {
            None
        };
        let (lazy_root, root_blob, stage_bindings, sampler_places) = if fixed_list.is_none()
            && let Some((root, root_blob, stage_bindings, sampler_places)) =
                try_global_root_signature(host, compute.is_some(), mesh.is_some() && !legacy_mesh, &stages, fallback, lean, &translation)
        {
            (LazyRoot::Ready(root), root_blob, stage_bindings, sampler_places)
        } else {
            // Bespoke per-pipeline fallback (rare: custom space0 static samplers,
            // layer_constants, root_cbvs, or non-standard root slots).
            let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
            let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
            let mut samplers = Vec::new();
            let mut param_keys: Vec<RootParamKey> = Vec::new();
            let mut sampler_keys: Vec<StaticSamplerKey> = Vec::new();
            let mut stage_bindings: Vec<StageBindingTuple> = Vec::with_capacity(stages.len());
            let mut sampler_places = Vec::new();
            let mut combined_global_samplers = 0u32;
            let mut shared_sampler_data_srv: Option<u32> = None;
            let multi_sampler_data = stages
                .iter()
                .enumerate()
                .filter(|&(i, &(s, _, q, u))| {
                    translation(s, q, fallback, lean.of(i), u).is_some_and(|tr| {
                        dxil_uses_srv(&tr.dxil(), SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT))
                    })
                })
                .count()
                > 1;
            // On AMD (`is_amd()`), hoist every stage's user-data root constants ahead
            // of all root views/tables so per-draw constants stay in the first user-data
            // SGPRs (`#5401`). On NVIDIA (`!is_amd`), `constants_first` is false so
            // `params`, `param_keys`, `rs_flags`, and `root_blob` stay bit-identical.
            static IS_AMD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let is_amd = *IS_AMD.get_or_init(|| host.is_amd());
            let hoisted_user_data = if constants_first(is_amd) {
                let wanted = stages
                    .iter()
                    .enumerate()
                    .map(|(i, &(shader, visibility, quad, unpacked))| {
                        let h = &translation(shader, quad, fallback, lean.of(i), unpacked)?.host;
                        Some((h.user_data_dwords(), u32::from(h.user_data_reg), visibility))
                    })
                    .collect::<Option<Vec<_>>>()?;
                hoist_user_data(&mut params, &mut param_keys, &wanted)
            } else {
                vec![None; stages.len()]
            };
            for (stage_idx, &(shader, visibility, quad, unpacked)) in stages.iter().enumerate() {
                let stage_lean = lean.of(stage_idx);
                let translated = translation(shader, quad, fallback, stage_lean, unpacked)?;
                let stage_stores = translated.stores;
                let t = &translated.host;
                combined_global_samplers |= t.global_samplers_mask;
                let mut user_data = hoisted_user_data[stage_idx];
                let mut root_cbvs = Vec::new();
                let mut root_srvs = Vec::new();
                let mut root_uavs = Vec::new();
                let dwords = t.user_data_dwords();
                if dwords > 0 && user_data.is_none() {
                    user_data = Some((params.len() as u32, dwords));
                    push_user_data(&mut params, &mut param_keys, dwords, u32::from(t.user_data_reg), visibility);
                }
                for (slots, kind, out) in [
                    (&t.root_cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &mut root_cbvs),
                    (&t.root_srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &mut root_srvs),
                    (&t.root_uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &mut root_uavs),
                ] {
                    for &slot in slots {
                        let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                        let heap = !uav && slot == larp_shader::emit::SLOT_HEAP_VIEWS;
                        let tabled = if uav {
                            !(slot == larp_shader::emit::SLOT_FAULTS
                                || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                                || crate::rt::is_positions_slot(slot))
                        } else {
                            kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                                && (heap
                                    || (fixed_list.is_none()
                                        && (slot == larp_shader::emit::SLOT_TABLES
                                            || slot == larp_shader::emit::SLOT_TABLES_PS)))
                        };
                        if tabled {
                            let range_flags = if uav {
                                D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                            } else if heap {
                                // The title writes its view heap while command lists are recorded.
                                D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                    | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                            } else {
                                D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                            };
                            let range_type = if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            };
                            let num_descriptors = if heap { u32::MAX } else { 1 };
                            let base_register = if heap { 0 } else { u32::from(slot) };
                            let register_space = if heap {
                                larp_shader::emit::HEAP_VIEWS_SPACE
                            } else {
                                ROOT_CBV_SPACE
                            };
                            ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                                RangeType: range_type,
                                NumDescriptors: num_descriptors,
                                BaseShaderRegister: base_register,
                                RegisterSpace: register_space,
                                Flags: range_flags,
                                OffsetInDescriptorsFromTableStart: 0,
                            }));
                            let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                            out.push((slot, params.len() as u32));
                            param_keys.push(RootParamKey::Table {
                                range_type: range_type.0,
                                num_descriptors,
                                base_register,
                                register_space,
                                flags: range_flags.0,
                                offset: 0,
                                visibility: visibility.0,
                            });
                            params.push(D3D12_ROOT_PARAMETER1 {
                                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                        NumDescriptorRanges: 1,
                                        pDescriptorRanges: range,
                                    },
                                },
                                ShaderVisibility: visibility,
                            });
                            continue;
                        }
                        if kind == D3D12_ROOT_PARAMETER_TYPE_SRV && both_use_sys_srv(slot) {
                            if let Some(&(_, param)) = shared_sys_srvs.iter().find(|&&(s, _)| s == slot) {
                                out.push((slot, param));
                                continue;
                            }
                            let param = params.len() as u32;
                            shared_sys_srvs.push((slot, param));
                            out.push((slot, param));
                            param_keys.push(RootParamKey::Descriptor {
                                param_type: kind.0,
                                shader_register: u32::from(slot),
                                register_space: ROOT_CBV_SPACE,
                                flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE.0,
                                visibility: D3D12_SHADER_VISIBILITY_ALL.0,
                            });
                            params.push(D3D12_ROOT_PARAMETER1 {
                                ParameterType: kind,
                                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                        ShaderRegister: u32::from(slot),
                                        RegisterSpace: ROOT_CBV_SPACE,
                                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                    },
                                },
                                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                            });
                            continue;
                        }
                        let desc_flags = if kind == D3D12_ROOT_PARAMETER_TYPE_CBV {
                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                        } else if kind == D3D12_ROOT_PARAMETER_TYPE_SRV {
                            if is_shared_sys_srv(slot) || larp_shader::emit::sites::is_rtas_slot(slot) {
                                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                            } else if !stage_stores {
                                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                            } else {
                                D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                            }
                        } else {
                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                        };
                        out.push((slot, params.len() as u32));
                        param_keys.push(RootParamKey::Descriptor {
                            param_type: kind.0,
                            shader_register: u32::from(slot),
                            register_space: ROOT_CBV_SPACE,
                            flags: desc_flags.0,
                            visibility: visibility.0,
                        });
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: kind,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: u32::from(slot),
                                    RegisterSpace: ROOT_CBV_SPACE,
                                    Flags: desc_flags,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                    }
                }
                sampler_places.extend(super::samplers::places(&host.device, &t.static_samplers));
                for (n, s) in t.static_samplers.iter().enumerate() {
                    push_static_sampler(&mut samplers, &mut sampler_keys, s, n as u32, SAMPLER_SPACE, visibility);
                }
                let stage_fallback = fallback && !quad && !stage_lean && !unpacked && shader.translated().is_some_and(|t| t.replaced);
                let (layer_constants, layer_constants_cbv) = if !stage_fallback && crate::shader_replace::layer_constants(&shader.hash) {
                    let param = params.len() as u32;
                    param_keys.push(RootParamKey::Constants {
                        shader_register: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                        register_space: crate::tonemap::LAYER_CONSTANTS_SPACE,
                        num_values: crate::tonemap::LAYER_CONSTANTS_DWORDS,
                        visibility: visibility.0,
                    });
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Constants: D3D12_ROOT_CONSTANTS {
                                ShaderRegister: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                                RegisterSpace: crate::tonemap::LAYER_CONSTANTS_SPACE,
                                Num32BitValues: crate::tonemap::LAYER_CONSTANTS_DWORDS,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    (Some(param), None)
                } else if !translated.replaced && hdr_join_needs_cbv(&shader.hash) {
                    // W9D-15 (`hdr_join`): root CBV at `b13, space50` (128 B / 32 dwords).
                    let param = params.len() as u32;
                    let flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
                    param_keys.push(RootParamKey::Descriptor {
                        param_type: D3D12_ROOT_PARAMETER_TYPE_CBV.0,
                        shader_register: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                        register_space: crate::tonemap::LAYER_CONSTANTS_SPACE,
                        flags: flags.0,
                        visibility: visibility.0,
                    });
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                                RegisterSpace: crate::tonemap::LAYER_CONSTANTS_SPACE,
                                Flags: flags,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                    (None, Some(param))
                } else {
                    (None, None)
                };
                let sampler_data_srv = if dxil_uses_srv(
                    &translated.dxil(),
                    SAMPLER_DATA_SPACE,
                    u32::from(SAMPLER_DATA_SLOT),
                ) {
                    if multi_sampler_data && let Some(param) = shared_sampler_data_srv {
                        Some(param)
                    } else {
                        let vis = if multi_sampler_data {
                            D3D12_SHADER_VISIBILITY_ALL
                        } else {
                            visibility
                        };
                        let param = push_sampler_data_srv(&mut params, &mut param_keys, vis);
                        if multi_sampler_data {
                            shared_sampler_data_srv = Some(param);
                        }
                        Some(param)
                    }
                } else {
                    None
                };
                let nvapi_extn_param =
                    if compute.is_some() && dxil_uses_nvapi_op98(&translated.dxil()) {
                        debug_assert!(
                            !root_params_have_nvapi_collision(&param_keys),
                            "NVAPI op98 slot u127, space99 collides with an existing root parameter"
                        );
                        Some(push_nvapi_extn_table(&mut params, &mut ranges, &mut param_keys, visibility))
                    } else {
                        None
                    };
                stage_bindings.push((user_data, layer_constants, layer_constants_cbv, root_cbvs, root_srvs, root_uavs, sampler_data_srv, nvapi_extn_param));
            }
            if combined_global_samplers != 0 {
                let mut gmask = combined_global_samplers;
                let mut g_descs = Vec::new();
                while gmask != 0 {
                    let idx = gmask.trailing_zeros() as usize;
                    gmask &= gmask - 1;
                    if let Some(&w) = larp_shader::emit::CANONICAL_SAMPLERS.get(idx) {
                        let s = larp_shader::emit::StaticSampler::from_canonical_words(w);
                        g_descs.push(s);
                        push_static_sampler(
                            &mut samplers,
                            &mut sampler_keys,
                            &s,
                            idx as u32,
                            GLOBAL_SAMPLER_SPACE,
                            D3D12_SHADER_VISIBILITY_ALL,
                        );
                    }
                }
                sampler_places.extend(super::samplers::places(&host.device, &g_descs));
            }
            let has_pixel = stages.iter().any(|&(_, vis, _, _)| vis == D3D12_SHADER_VISIBILITY_PIXEL);
            let has_inputs =
                compute.is_none() && mesh.is_none() && !zero_gs_rect && g.is_some_and(|g| !g.inputs.is_empty());
            let rs_flags = root_flags(
                compute.is_some(),
                mesh.is_some() && !legacy_mesh,
                has_pixel,
                has_inputs,
                host.mesh_shaders(),
            );
            if crate::legacy::is_active() {
                for idx in super::samplers::dedup_static_sampler_max_lod(&mut samplers) {
                    if let Some(k) = sampler_keys.get_mut(idx) {
                        k.max_lod_bits = samplers[idx].MaxLOD.to_bits();
                    }
                }
            }
            note_root_cost(&params);
            let desc_key = RootSigKey { flags: rs_flags.0, params: param_keys, samplers: sampler_keys };
            let root_dwords = root_cost(&params).0;
            let can_lean = stages.iter().enumerate().any(|(i, &(s, _, q, u))| {
                !lean.of(i)
                    && translation(s, q, fallback, false, u).is_some_and(|t| !t.host.direct_constants.is_empty())
            });
            if root_dwords > larp_shader::emit::ROOT_DWORDS {
                if fixed_list.is_some() {
                    tracing::warn!(
                        ?shaders,
                        root_dwords,
                        "host root signature: fixed-list root SRV exceeded 64-dword budget, retrying tabled"
                    );
                    return Self::build(shaders, g, quad, dynamic, fallback, lean, false);
                }
                if lean != LeanStages::All {
                    let pair = mesh.is_none() && compute.is_none() && find("pixel").is_some() && stages.len() == 2;
                    let promoted: Vec<bool> = stages
                        .iter()
                        .map(|&(s, _, q, u)| {
                            translation(s, q, fallback, false, u).is_some_and(|t| !t.host.direct_constants.is_empty())
                        })
                        .collect();
                    if let Some(next) = lean.retry(root_dwords, pair, &promoted, |i| {
                        let (s, _, q, u) = stages[i];
                        translation(s, q, fallback, true, u).is_some()
                    }) {
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| {
                            tracing::warn!(
                                ?shaders,
                                root_dwords,
                                ?next,
                                "host root signature: promoted direct views exceeded 64-dword budget, retrying per-stage lean (said once)"
                            );
                        });
                        return Self::build(shaders, g, quad, dynamic, fallback, next, allow_fixed);
                    }
                    if pair && can_fallback {
                        tracing::warn!(
                            ?shaders,
                            root_dwords,
                            "host root signature: exceeded 64-dword budget with a shader replacement, retrying with the translation"
                        );
                        return Self::build(shaders, g, quad, dynamic, true, LeanStages::None, allow_fixed);
                    }
                }
                return refuse("root signature exceeds 64 DWORDs", shaders);
            }
            if compute.is_none() && super::blobs::is_warming() {
                let root_blob = match serialize_root_signature_cached(&desc_key, &params, &samplers, rs_flags) {
                    Ok(blob) => blob,
                    Err(e) if fixed_list.is_some() => {
                        tracing::warn!(error = %e, ?shaders, "host root signature: refused with fixed-list root SRV, retrying tabled");
                        return Self::build(shaders, g, quad, dynamic, fallback, lean, false);
                    }
                    Err(e) if can_lean && !super::make::out_of_memory(&e) => {
                        tracing::debug!(
                            error = %e,
                            ?shaders,
                            quad,
                            "host root signature: promoted direct views exceeded 64-dword budget, retrying lean"
                        );
                        return Self::build(shaders, g, quad, dynamic, fallback, LeanStages::All, allow_fixed);
                    }
                    Err(e) if can_fallback && !super::make::out_of_memory(&e) => {
                        tracing::warn!(
                            error = %e,
                            ?shaders,
                            "host root signature: refused with a shader replacement, retrying with the translation"
                        );
                        return Self::build(shaders, g, quad, dynamic, true, LeanStages::None, allow_fixed);
                    }
                    Err(e) => {
                        super::make::note_graphics_error(&e);
                        tracing::warn!(error = %e, ?shaders, "host root signature: not serialized");
                        return None;
                    }
                };
                (
                    LazyRoot::Deferred {
                        desc_key,
                        bytes: root_blob.clone(),
                        slot: OnceLock::new(),
                    },
                    root_blob,
                    stage_bindings,
                    sampler_places,
                )
            } else {
                let (root, root_blob) = match root_signature(&host.device, &desc_key, &params, &samplers, rs_flags) {
                    Ok(root) => root,
                    Err(e) if fixed_list.is_some() => {
                        tracing::warn!(error = %e, ?shaders, "host root signature: refused with fixed-list root SRV, retrying tabled");
                        return Self::build(shaders, g, quad, dynamic, fallback, lean, false);
                    }
                    Err(e) if can_lean && !super::make::out_of_memory(&e) => {
                        tracing::debug!(
                            error = %e,
                            ?shaders,
                            quad,
                            "host root signature: promoted direct views exceeded 64-dword budget, retrying lean"
                        );
                        return Self::build(shaders, g, quad, dynamic, fallback, LeanStages::All, allow_fixed);
                    }
                    Err(e) if can_fallback && !super::make::out_of_memory(&e) => {
                        tracing::warn!(
                            error = %e,
                            ?shaders,
                            "host root signature: refused with a shader replacement, retrying with the translation"
                        );
                        return Self::build(shaders, g, quad, dynamic, true, LeanStages::None, allow_fixed);
                    }
                    Err(e) => {
                        if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                            TRANSIENT_DRIVER_REFUSAL.set(true);
                        }
                        super::make::note_graphics_error(&e);
                        tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                        return None;
                    }
                };
                (LazyRoot::Ready(root), root_blob, stage_bindings, sampler_places)
            }
        };
        let build_stages = |stage_bindings: Vec<StageBindingTuple>| -> Vec<Stage> {
            stages
                .iter()
                .enumerate()
                .zip(stage_bindings)
                .map(
                    |(
                        (stage_idx, &(shader, _, quad, unpacked)),
                        (user_data, layer_constants, layer_constants_cbv, root_cbvs, mut root_srvs, root_uavs, sampler_data_srv, nvapi_extn_param),
                    )| {
                        let stage_lean = lean.of(stage_idx);
                        let translated =
                            translation(shader, quad, fallback, stage_lean, unpacked).expect("validated shader translation");
                        let t = &translated.host;
                        let stage_fallback =
                            fallback && !quad && !stage_lean && !unpacked && shader.translated().is_some_and(|t| t.replaced);
                        let mut tables_param = None;
                        let mut strides_param = None;
                        let mut shifts_param = None;
                        let mut heap_views_param = None;
                        root_srvs.retain(|&(slot, param)| match slot {
                            larp_shader::emit::SLOT_TABLES | larp_shader::emit::SLOT_TABLES_PS => {
                                tables_param = Some(param);
                                false
                            }
                            larp_shader::emit::SLOT_STRIDES => {
                                strides_param = Some(param);
                                false
                            }
                            larp_shader::emit::SLOT_SHIFTS => {
                                shifts_param = Some(param);
                                false
                            }
                            larp_shader::emit::SLOT_HEAP_VIEWS => {
                                heap_views_param = Some(param);
                                false
                            }
                            _ => true,
                        });
                        let translated_ptr: *const Translated = translated;
                        Stage {
                            shader: shader.clone(),
                            translated_ptr,
                            user_data,
                            root_cbvs,
                            root_srvs,
                            tables_param,
                            strides_param,
                            shifts_param,
                            heap_views_param,
                            root_uavs,
                            walks_listed: stage_walks_listed(
                                &shader.hash,
                                translated.replaced,
                                &t.root_srvs,
                                larp_shader::emit::sites::host_no_rt(),
                                translated.has_bvh_resource,
                            ),
                            old_shadows: crate::oldshadows::is_tracer(&shader.hash),
                            heap_structures: !stage_fallback
                                && uses_heap_structures(&shader.hash, translated.replaced, &t.root_srvs),
                            quad,
                            fallback: stage_fallback,
                            unpacked,
                            layer_constants,
                            layer_constants_cbv,
                            plan: translated.plan(),
                            fixed_list,
                            sampler_data_srv,
                            nvapi_extn_param,
                        }
                    },
                )
                .collect()
        };
        // From here the serialized root plus `sampler_places` only names cached
        // PSO blobs; hash them without concatenating into a temporary buffer.
        let stage_codes: Vec<Option<(usize, crate::memman::Code<'_>)>> = stages
            .iter()
            .enumerate()
            .map(|(i, &(s, _, quad, unpacked))| {
                translation(s, quad, fallback, lean.of(i), unpacked)
                    .map(|t| (std::ptr::from_ref(t) as usize, t.dxil()))
            })
            .collect();
        let can_cache_name = quad_stage.is_none()
            && stages.iter().all(|&(s, _, _, _)| {
                s.hash.len() == 16 && s.hash.bytes().all(|b| b.is_ascii_hexdigit())
            });
        let name_stages = |kind: &'static str, indices: &[usize], state: &str| -> String {
            let mut slices = [&[][..]; 2];
            let mut keyed = [(0usize, &[][..]); 2];
            let mut any_shared = false;
            let len = indices.len().min(2);
            for (slot, &idx) in indices.iter().take(len).enumerate() {
                if let Some((tr_ptr, code)) = stage_codes.get(idx).and_then(Option::as_ref) {
                    let bytes: &[u8] = code;
                    slices[slot] = bytes;
                    keyed[slot] = (*tr_ptr, bytes);
                    if matches!(code, crate::memman::Code::Shared(_)) {
                        any_shared = true;
                    }
                }
            }
            if !can_cache_name {
                super::blobs::name_root_places(kind, &root_blob, &sampler_places, &slices[..len], state)
            } else if any_shared {
                super::blobs::name_cached_keyed(kind, &root_blob, &sampler_places, &keyed[..len], state)
            } else {
                super::blobs::name_cached(kind, &root_blob, &sampler_places, &slices[..len], state)
            }
        };
        let code = |i: usize| {
            stage_codes
                .get(i)
                .and_then(Option::as_ref)
                .map_or(D3D12_SHADER_BYTECODE::default(), |(_, c)| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: c.as_ptr().cast(),
                    BytecodeLength: c.len(),
                })
        };
        if compute.is_some() {
            let root = match lazy_root.resolve(&host.device) {
                Ok(root) => root,
                Err(e) => {
                    if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                        TRANSIENT_DRIVER_REFUSAL.set(true);
                    }
                    super::make::note_graphics_error(&e);
                    tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                    return None;
                }
            };
            let cs_stage = &stages[0];
            let cs_lean = lean.of(0);
            let cs_tr = translation(cs_stage.0, cs_stage.2, fallback, cs_lean, cs_stage.3)?;
            let cs_fallback = fallback && !cs_stage.2 && !cs_lean && !cs_stage.3 && cs_stage.0.translated().is_some_and(|t| t.replaced);
            let cs_heap_structures = !cs_fallback
                && uses_heap_structures(&cs_stage.0.hash, cs_tr.replaced, &cs_tr.host.root_srvs);
            let omm_flag_raw = crate::rt::omm::pipeline_flag();
            let wants_omm = omm_flag_raw != 0 && (cs_tr.plan().structures || cs_heap_structures);
            let uses_nvapi_extn = stage_bindings.first().is_some_and(|b| b.7.is_some());
            let make_compute = |flags: D3D12_PIPELINE_STATE_FLAGS, tag: &str| {
                let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    // SAFETY: a borrowed pointer the description never releases.
                    pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                    CS: code(0),
                    Flags: flags,
                    ..Default::default()
                };
                let name = name_stages("compute", &[0], tag);
                if !warming || !super::blobs::has_blob_on_disk(&name) {
                    super::blobs::label(format!("{shaders:?}"));
                }
                // Before the host compiles it: a crash in the driver's compiler
                // leaves this line without the "made" line after it.
                tracing::trace!(?shaders, "host pipeline: creating");
                let _nvapi_guard = if uses_nvapi_extn {
                    match crate::nvapi::enter_extn_slot_space(
                        &host.device,
                        crate::nvapi::NVAPI_EXTN_REGISTER,
                        crate::nvapi::NVAPI_EXTN_SPACE,
                    ) {
                        Ok(guard) => Some(guard),
                        Err(e) => {
                            return Err(e);
                        }
                    }
                } else {
                    None
                };
                compute_pipeline(&host.device, &desc, &name, has_any_static_samplers, cache)
            };
            let mut made = if wants_omm {
                make_compute(D3D12_PIPELINE_STATE_FLAGS(omm_flag_raw), "omm")
            } else {
                make_compute(D3D12_PIPELINE_STATE_FLAG_NONE, "")
            };
            if wants_omm {
                match &made {
                    Ok(_) => crate::rt::omm::set_pipelines_allow(true),
                    Err(e)
                        if !super::blobs::passed_over()
                            && !super::blobs::compiler_fault_caught()
                            && !super::make::out_of_memory(e)
                            && !super::blobs::device_lost(e.code()) =>
                    {
                        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            tracing::warn!(
                                error = %e,
                                "D3D12 refused RAYQUERY_ALLOW_OMM_PRE_SM69 (0x80) — Agility SDK 1.620+ missing or older; retrying compute pipelines without OMM flag"
                            );
                        }
                        crate::rt::omm::set_pipelines_allow(false);
                        made = make_compute(D3D12_PIPELINE_STATE_FLAG_NONE, "");
                    }
                    Err(_) => {}
                }
            }
            let pso = match made {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) if fixed_list.is_some() && !super::blobs::compiler_fault_caught() && !super::blobs::device_lost(e.code()) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused with fixed-list root SRV, retrying tabled");
                    host.log_messages();
                    return Self::build(shaders, g, quad, dynamic, fallback, lean, false);
                }
                Err(e) if can_fallback && !super::blobs::compiler_fault_caught() && !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) => {
                    tracing::warn!(
                        error = %e,
                        ?shaders,
                        "host pipeline: refused with a shader replacement, retrying with the translation"
                    );
                    host.log_messages();
                    return Self::build(shaders, g, quad, dynamic, true, LeanStages::None, allow_fixed);
                }
                Err(e) => {
                    if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                        TRANSIENT_DRIVER_REFUSAL.set(true);
                    }
                    super::make::note_graphics_error(&e);
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let name: Arc<str> = Arc::from(format!("{shaders:?}"));
            let name_id = crate::host::intern_pipe_name(&name);
            let stages = build_stages(stage_bindings);
            let traces_structures = stages.iter().any(|s| {
                s.heap_structures
                    || s.plan.structures
                    || s.root_uavs
                        .iter()
                        .any(|&(slot, _)| crate::rt::is_positions_slot(slot) || slot == larp_shader::emit::sites::SLOT_RT_COUNTS)
            });
            let any_stores = stages.iter().any(|s| s.translated().stores);
            let any_uav_writes = any_stores || stages.iter().any(|s| s.translated().stores_images);
            let group_base = stages.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let base = larp_shader::RootType::Other(larp_shader::emit::USER_GROUP_BASE);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == base)?;
                Some((param, word.index))
            });
            let packed_groups = stages.first().and_then(|stage| {
                let (param, _) = stage.user_data?;
                let tag = larp_shader::RootType::Other(USER_PACKED_GROUPS_ROOT);
                let word = stage.translated().host.user_data.iter().find(|u| u.root == tag)?;
                PackedGroupsBinding::from_code(param, word.index, word.dword)
            });
            let indirect_bound = stages.first().map_or(crate::indirect::BoundClass::Unread, |s| {
                crate::indirect::BoundClass::classify(s.shader.hash.as_str())
            });
            let sr_shift = stages.first().map_or(SrShift::None, |s| {
                // `63381c3250b287fa` and `ff6fdf23ce0b9048` now run 4 passes in 1 group on
                // the title's own `+0x120/+0x60` lists (`by_hash/code.rs`, from
                // `zeldapkmn/larp-RT` `60d5d4a16`); shifting `+64 B` hit unused `+0xa0/+0xe0`.
                if s.shader.hash.eq_ignore_ascii_case("9a33a94e28209a2f") {
                    SrShift::WaterResolve
                } else {
                    SrShift::None
                }
            });
            let post_temporal_barrier = stages
                .first()
                .is_some_and(|s| s.shader.hash.eq_ignore_ascii_case("c89f7bd38af4f529"))
                && crate::host::host().is_some_and(|h| h.is_nvidia_blackwell());
            let (window_visibility_barrier, rt_gather_primary_far, rt_gather_irradiance_far) = stages
                .first()
                .map_or((false, false, false), |s| classify_compute_barriers(&s.shader.hash, s.plan.structures));
            let rt_off_post_dispatch = stages.first().is_some_and(|s| {
                s.shader.ambient.is_some()
                    || s.shader.gloss.is_some()
                    || crate::pipeline::sky_gather_slot(&s.shader.hash).is_some()
            });
            let hit_record_table = stages
                .iter()
                .find_map(|s| crate::rt::omm::find_hit_record_table_entry(&s.plan.table_used));
            let ser = if !fallback {
                stages
                    .first()
                    .and_then(|s| crate::shader_replace::ser_raygen(&s.shader.hash, &s.translated().host))
                    .and_then(|rg| match crate::shader_replace::SerStateObject::create(&host.device, &root, &rg) {
                        Ok(so) => {
                            tracing::info!(hash = %stages[0].shader.hash, "DXR 1.2 SER state object ready");
                            Some(so)
                        }
                        Err(e) => {
                            tracing::warn!(
                                hash = %stages[0].shader.hash,
                                error = %e,
                                "DXR 1.2 SER state object creation failed; falling back to compute PSO"
                            );
                            None
                        }
                    })
            } else {
                None
            };
            let raw = match &stages[..] {
                [stage]
                    if crate::rrraw::state::preparing()
                        && crate::rrraw::sibling::program_of(stage).is_some_and(larp_shader::emit::rr_raw) =>
                {
                    let bytes = stage.shader.container();
                    crate::rrraw::sibling::RawSibling::of(stage, &root, &bytes)
                }
                _ => None,
            };
            return Some(HostPipeline {
                depth_bias: None,
                _shared_shadow: None,
                first_bind: FirstBind::default(),
                compute: true,
                mesh: false,
                mesh_exec: crate::legacy::MeshExec::Native,
                alpha_blend: false,
                rt0_color_write_mask: 0,
                rt0_blend_enabled: false,
                logic_op_enabled: false,
                no_depth_stencil_reject: false,
                no_shader_discard: false,
                corona: false,
                pso,
                ser,
                root,
                stages,
                shared_table_reads: Vec::new(),
                traces_structures,
                any_stores,
                any_uav_writes,
                simple_draw_eligible: false,
                group_base,
                packed_groups,
                indirect_bound,
                sr_shift,
                ff_reads: 0,
                post_temporal_barrier,
                window_visibility_barrier,
                rt_gather_primary_far,
                rt_gather_irradiance_far,
                rt_off_post_dispatch,
                hit_record_table,
                name,
                name_id,
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::None,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                card_name: std::sync::OnceLock::new(),
                raw,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let (raster, depth_bias) = g.host_raster(dynamic);
        let flags = if depth_bias.is_some() {
            D3D12_PIPELINE_STATE_FLAG_DYNAMIC_DEPTH_BIAS
        } else {
            D3D12_PIPELINE_STATE_FLAG_NONE
        };
        if let Some(first) = mesh {
            let ms = translation(stages[0].0, stages[0].2, fallback, lean.of(0), stages[0].3)?;
            if legacy_mesh {
                let root = match lazy_root.resolve(&host.device) {
                    Ok(root) => root,
                    Err(e) => {
                        if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                            TRANSIENT_DRIVER_REFUSAL.set(true);
                        }
                        super::make::note_graphics_error(&e);
                        tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                        return None;
                    }
                };
                let pixel_bytes = code_bytes(&code(1));
                let build_expanded = |expanded: crate::legacy::mesh_expand::ExpandedMeshArtifact| -> Result<_, String> {
                        use larp_shader::emit::legacy::{
                            LEGACY_MESH_SPACE, SLOT_MESH_META, SLOT_MESH_RECORDS, SLOT_MESH_SRV,
                        };
                        if let MissingCapAction::Refuse(why) =
                            missing_cap_action(caps, &expanded.cs_dxil, false)
                        {
                            return Err(format!("expanded CS lacks host cap: {why}"));
                        }
                        if let MissingCapAction::Refuse(why) =
                            missing_cap_action(caps, &expanded.vs_dxil, false)
                        {
                            return Err(format!("expanded pull-VS lacks host cap: {why}"));
                        }

                        // Helper to push a stage's space1 bindings + space0/global static samplers.
                        let push_bindings = |params: &mut Vec<D3D12_ROOT_PARAMETER1>,
                                             ranges: &mut Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
                                             param_keys: &mut Vec<RootParamKey>,
                                             samplers: &mut Vec<D3D12_STATIC_SAMPLER_DESC>,
                                             sampler_keys: &mut Vec<StaticSamplerKey>,
                                             sampler_places: &mut Vec<u8>,
                                             user_data_dwords: u32,
                                             user_data_reg: u8,
                                             cbvs: &[u8],
                                             srvs: &[u8],
                                             uavs: &[u8],
                                             static_samplers: &[larp_shader::emit::StaticSampler],
                                             global_samplers_mask: u32,
                                             stage_stores: bool,
                                             visibility: D3D12_SHADER_VISIBILITY|
                         -> Result<
                            (
                                Option<(u32, u32)>,
                                Vec<(u8, u32)>,
                                Vec<(u8, u32)>,
                                Vec<(u8, u32)>,
                            ),
                            String,
                        > {
                            let user_data = if user_data_dwords > 0 {
                                let param = params.len() as u32;
                                push_user_data(
                                    params,
                                    param_keys,
                                    user_data_dwords,
                                    u32::from(user_data_reg),
                                    visibility,
                                );
                                Some((param, user_data_dwords))
                            } else {
                                None
                            };
                            let mut out_cbvs = Vec::new();
                            let mut out_srvs = Vec::new();
                            let mut out_uavs = Vec::new();
                            for (slots, kind, out) in [
                                (cbvs, D3D12_ROOT_PARAMETER_TYPE_CBV, &mut out_cbvs),
                                (srvs, D3D12_ROOT_PARAMETER_TYPE_SRV, &mut out_srvs),
                                (uavs, D3D12_ROOT_PARAMETER_TYPE_UAV, &mut out_uavs),
                            ] {
                                for &slot in slots {
                                    let is_uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                                    let heap = !is_uav && slot == larp_shader::emit::SLOT_HEAP_VIEWS;
                                    let tabled = if is_uav {
                                        !(slot == larp_shader::emit::SLOT_FAULTS
                                            || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                                            || crate::rt::is_positions_slot(slot))
                                    } else {
                                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV
                                            && (heap
                                                || slot == larp_shader::emit::SLOT_TABLES
                                                || slot == larp_shader::emit::SLOT_TABLES_PS)
                                    };
                                    if tabled {
                                        let range_flags = if is_uav {
                                            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                                        } else if heap {
                                            // The title writes its view heap while command lists are recorded.
                                            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
                                        } else {
                                            D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                        };
                                        let range_type = if is_uav {
                                            D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                        } else {
                                            D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                                        };
                                        let num_descriptors = if heap { u32::MAX } else { 1 };
                                        let base_register = if heap { 0 } else { u32::from(slot) };
                                        let register_space = if heap {
                                            larp_shader::emit::HEAP_VIEWS_SPACE
                                        } else {
                                            ROOT_CBV_SPACE
                                        };
                                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                                            RangeType: range_type,
                                            NumDescriptors: num_descriptors,
                                            BaseShaderRegister: base_register,
                                            RegisterSpace: register_space,
                                            Flags: range_flags,
                                            OffsetInDescriptorsFromTableStart: 0,
                                        }));
                                        let range: *const D3D12_DESCRIPTOR_RANGE1 =
                                            &**ranges.last().ok_or("missing descriptor range")?;
                                        out.push((slot, params.len() as u32));
                                        param_keys.push(RootParamKey::Table {
                                            range_type: range_type.0,
                                            num_descriptors,
                                            base_register,
                                            register_space,
                                            flags: range_flags.0,
                                            offset: 0,
                                            visibility: visibility.0,
                                        });
                                        params.push(D3D12_ROOT_PARAMETER1 {
                                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                                    NumDescriptorRanges: 1,
                                                    pDescriptorRanges: range,
                                                },
                                            },
                                            ShaderVisibility: visibility,
                                        });
                                        continue;
                                    }
                                    let desc_flags = if kind == D3D12_ROOT_PARAMETER_TYPE_CBV {
                                        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                    } else if kind == D3D12_ROOT_PARAMETER_TYPE_SRV {
                                        if slot == larp_shader::emit::SLOT_SHIFTS
                                            || slot == larp_shader::emit::SLOT_STRIDES
                                            || slot == larp_shader::emit::SLOT_MEMORY
                                            || larp_shader::emit::sites::is_rtas_slot(slot)
                                        {
                                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                        } else if !stage_stores {
                                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                        } else {
                                            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                        }
                                    } else {
                                        D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE
                                    };
                                    out.push((slot, params.len() as u32));
                                    param_keys.push(RootParamKey::Descriptor {
                                        param_type: kind.0,
                                        shader_register: u32::from(slot),
                                        register_space: ROOT_CBV_SPACE,
                                        flags: desc_flags.0,
                                        visibility: visibility.0,
                                    });
                                    params.push(D3D12_ROOT_PARAMETER1 {
                                        ParameterType: kind,
                                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                                ShaderRegister: u32::from(slot),
                                                RegisterSpace: ROOT_CBV_SPACE,
                                                Flags: desc_flags,
                                            },
                                        },
                                        ShaderVisibility: visibility,
                                    });
                                }
                            }
                            sampler_places.extend(super::samplers::places(&host.device, static_samplers));
                            for (n, s) in static_samplers.iter().enumerate() {
                                push_static_sampler(
                                    samplers,
                                    sampler_keys,
                                    s,
                                    n as u32,
                                    SAMPLER_SPACE,
                                    visibility,
                                );
                            }
                            if global_samplers_mask != 0 {
                                let mut gmask = global_samplers_mask;
                                let mut g_descs = Vec::new();
                                while gmask != 0 {
                                    let idx = gmask.trailing_zeros() as usize;
                                    gmask &= gmask - 1;
                                    if let Some(&w) = larp_shader::emit::CANONICAL_SAMPLERS.get(idx) {
                                        let s = larp_shader::emit::StaticSampler::from_canonical_words(w);
                                        g_descs.push(s);
                                        push_static_sampler(
                                            samplers,
                                            sampler_keys,
                                            &s,
                                            idx as u32,
                                            GLOBAL_SAMPLER_SPACE,
                                            visibility,
                                        );
                                    }
                                }
                                sampler_places.extend(super::samplers::places(&host.device, &g_descs));
                            }
                            Ok((user_data, out_cbvs, out_srvs, out_uavs))
                        };

                        let make_stage = |stage_idx: usize,
                                          shader: &Arc<Shader>,
                                          stage_quad: bool,
                                          stage_unpacked: bool,
                                          user_data: Option<(u32, u32)>,
                                          root_cbvs: Vec<(u8, u32)>,
                                          mut root_srvs: Vec<(u8, u32)>,
                                          root_uavs: Vec<(u8, u32)>,
                                          layer_constants: Option<u32>,
                                          layer_constants_cbv: Option<u32>|
                         -> Result<Stage, String> {
                            let stage_lean = lean.of(stage_idx);
                            let translated = translation_inner(
                                shader,
                                false,
                                stage_quad,
                                fallback,
                                stage_lean,
                                stage_unpacked,
                            )
                            .ok_or("missing translated stage for legacy Tier-B pipeline")?;
                            let stage_fallback = fallback
                                && !stage_quad
                                && !stage_lean
                                && !stage_unpacked
                                && shader.translated().is_some_and(|t| t.replaced);
                            let mut tables_param = None;
                            let mut strides_param = None;
                            let mut shifts_param = None;
                            let mut heap_views_param = None;
                            root_srvs.retain(|&(slot, param)| match slot {
                                larp_shader::emit::SLOT_TABLES | larp_shader::emit::SLOT_TABLES_PS => {
                                    tables_param = Some(param);
                                    false
                                }
                                larp_shader::emit::SLOT_STRIDES => {
                                    strides_param = Some(param);
                                    false
                                }
                                larp_shader::emit::SLOT_SHIFTS => {
                                    shifts_param = Some(param);
                                    false
                                }
                                larp_shader::emit::SLOT_HEAP_VIEWS => {
                                    heap_views_param = Some(param);
                                    false
                                }
                                _ => true,
                            });
                            Ok(Stage {
                                shader: shader.clone(),
                                translated_ptr: translated,
                                user_data,
                                root_cbvs,
                                root_srvs,
                                tables_param,
                                strides_param,
                                shifts_param,
                                heap_views_param,
                                root_uavs,
                                walks_listed: stage_walks_listed(
                                    &shader.hash,
                                    translated.replaced,
                                    &translated.host.root_srvs,
                                    larp_shader::emit::sites::host_no_rt(),
                                    translated.has_bvh_resource,
                                ),
                                old_shadows: crate::oldshadows::is_tracer(&shader.hash),
                                heap_structures: !stage_fallback
                                    && uses_heap_structures(
                                        &shader.hash,
                                        translated.replaced,
                                        &translated.host.root_srvs,
                                    ),
                                quad: stage_quad,
                                fallback: stage_fallback,
                                unpacked: stage_unpacked,
                                layer_constants,
                                layer_constants_cbv,
                                plan: translated.plan(),
                                fixed_list: None,
                                sampler_data_srv: None,
                                nvapi_extn_param: None,
                            })
                        };

                        // 1) Compute expansion root signature: original MS bindings + space2 u0/u1.
                        let mut cs_params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
                        let mut cs_ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
                        let mut cs_param_keys: Vec<RootParamKey> = Vec::new();
                        let mut cs_samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = Vec::new();
                        let mut cs_sampler_keys: Vec<StaticSamplerKey> = Vec::new();
                        let mut cs_sampler_places = Vec::new();
                        let cs_b = &expanded.cs_bindings;
                        let ms_stores = stages[0].0.translated().map_or(ms.stores, |t| t.stores);
                        let (cs_ud, cs_cbvs, cs_srvs, cs_uavs) = push_bindings(
                            &mut cs_params,
                            &mut cs_ranges,
                            &mut cs_param_keys,
                            &mut cs_samplers,
                            &mut cs_sampler_keys,
                            &mut cs_sampler_places,
                            cs_b.user_data_dwords,
                            cs_b.user_data_reg,
                            &cs_b.root_cbvs,
                            &cs_b.root_srvs,
                            &cs_b.root_uavs,
                            &cs_b.static_samplers,
                            cs_b.global_samplers_mask,
                            ms_stores,
                            D3D12_SHADER_VISIBILITY_ALL,
                        )?;
                        let cs_records_param = cs_params.len() as u32;
                        let cs_meta_param = cs_records_param + 1;
                        for slot in [SLOT_MESH_RECORDS, SLOT_MESH_META] {
                            cs_param_keys.push(RootParamKey::Descriptor {
                                param_type: D3D12_ROOT_PARAMETER_TYPE_UAV.0,
                                shader_register: u32::from(slot),
                                register_space: LEGACY_MESH_SPACE,
                                flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE.0,
                                visibility: D3D12_SHADER_VISIBILITY_ALL.0,
                            });
                            cs_params.push(D3D12_ROOT_PARAMETER1 {
                                ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                        ShaderRegister: u32::from(slot),
                                        RegisterSpace: LEGACY_MESH_SPACE,
                                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                                    },
                                },
                                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                            });
                        }
                        for idx in super::samplers::dedup_static_sampler_max_lod(&mut cs_samplers) {
                            if let Some(k) = cs_sampler_keys.get_mut(idx) {
                                k.max_lod_bits = cs_samplers[idx].MaxLOD.to_bits();
                            }
                        }
                        if root_cost(&cs_params).0 > larp_shader::emit::ROOT_DWORDS {
                            return Err(format!(
                                "legacy Tier-B CS root signature exceeds 64 DWORDs ({})",
                                root_cost(&cs_params).0
                            ));
                        }
                        let cs_flags = root_flags(true, false, false, false, host.mesh_shaders());
                        let cs_key = RootSigKey {
                            flags: cs_flags.0,
                            params: cs_param_keys,
                            samplers: cs_sampler_keys,
                        };
                        let (cs_root, cs_root_blob) =
                            root_signature(&host.device, &cs_key, &cs_params, &cs_samplers, cs_flags)
                                .map_err(|e| format!("legacy Tier-B CS root sig refused: {e}"))?;

                        // 2) Pull-VS graphics root signature: space2 t0 + optional PS bindings.
                        let mut vs_params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
                        let mut vs_ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
                        let mut vs_param_keys: Vec<RootParamKey> = Vec::new();
                        let mut vs_samplers: Vec<D3D12_STATIC_SAMPLER_DESC> = Vec::new();
                        let mut vs_sampler_keys: Vec<StaticSamplerKey> = Vec::new();
                        let mut vs_sampler_places = Vec::new();
                        let vs_srv_param = 0u32;
                        vs_param_keys.push(RootParamKey::Descriptor {
                            param_type: D3D12_ROOT_PARAMETER_TYPE_SRV.0,
                            shader_register: u32::from(SLOT_MESH_SRV),
                            register_space: LEGACY_MESH_SPACE,
                            flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE.0,
                            visibility: D3D12_SHADER_VISIBILITY_VERTEX.0,
                        });
                        vs_params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                    ShaderRegister: u32::from(SLOT_MESH_SRV),
                                    RegisterSpace: LEGACY_MESH_SPACE,
                                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                                },
                            },
                            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
                        });
                        let mut expanded_stages = Vec::with_capacity(stages.len());
                        let mut stage0 = make_stage(
                            0,
                            stages[0].0,
                            stages[0].2,
                            stages[0].3,
                            cs_ud,
                            cs_cbvs,
                            cs_srvs,
                            cs_uavs,
                            None,
                            None,
                        )?;
                        let (cs_walks_listed, cs_heap_structures, cs_plan) = {
                            let t0 = stage0.translated();
                            (
                                stage_walks_listed(
                                    &stages[0].0.hash,
                                    t0.replaced,
                                    &cs_b.root_srvs,
                                    larp_shader::emit::sites::host_no_rt(),
                                    t0.has_bvh_resource,
                                ),
                                !stage0.fallback
                                    && uses_heap_structures(
                                        &stages[0].0.hash,
                                        t0.replaced,
                                        &cs_b.root_srvs,
                                    ),
                                Arc::new(Plan::of_expanded_cs(t0, &cs_b.user_data, &cs_b.root_srvs)),
                            )
                        };
                        stage0.walks_listed = cs_walks_listed;
                        stage0.heap_structures = cs_heap_structures;
                        stage0.plan = cs_plan;
                        expanded_stages.push(stage0);
                        for (ps_idx, &(ps_shader, ps_vis, ps_quad, ps_unpacked)) in
                            stages.iter().enumerate().skip(1)
                        {
                            let ps_lean = lean.of(ps_idx);
                            let ps_tr = translation(ps_shader, ps_quad, fallback, ps_lean, ps_unpacked)
                                .ok_or("missing translated PS stage for legacy Tier-B pipeline")?;
                            let ps_t = &ps_tr.host;
                            let (ps_ud, ps_cbvs, ps_srvs, ps_uavs) = push_bindings(
                                &mut vs_params,
                                &mut vs_ranges,
                                &mut vs_param_keys,
                                &mut vs_samplers,
                                &mut vs_sampler_keys,
                                &mut vs_sampler_places,
                                ps_t.user_data_dwords(),
                                ps_t.user_data_reg,
                                &ps_t.root_cbvs,
                                &ps_t.root_srvs,
                                &ps_t.root_uavs,
                                &ps_t.static_samplers,
                                ps_t.global_samplers_mask,
                                ps_tr.stores,
                                ps_vis,
                            )?;
                            let stage_fb = fallback
                                && !ps_quad
                                && !ps_lean
                                && !ps_unpacked
                                && ps_shader.translated().is_some_and(|t| t.replaced);
                            let (layer_constants, layer_constants_cbv) =
                                if !stage_fb && crate::shader_replace::layer_constants(&ps_shader.hash) {
                                    let param = vs_params.len() as u32;
                                    vs_param_keys.push(RootParamKey::Constants {
                                        shader_register: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                                        register_space: crate::tonemap::LAYER_CONSTANTS_SPACE,
                                        num_values: crate::tonemap::LAYER_CONSTANTS_DWORDS,
                                        visibility: ps_vis.0,
                                    });
                                    vs_params.push(D3D12_ROOT_PARAMETER1 {
                                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                            Constants: D3D12_ROOT_CONSTANTS {
                                                ShaderRegister: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                                                RegisterSpace: crate::tonemap::LAYER_CONSTANTS_SPACE,
                                                Num32BitValues: crate::tonemap::LAYER_CONSTANTS_DWORDS,
                                            },
                                        },
                                        ShaderVisibility: ps_vis,
                                    });
                                    (Some(param), None)
                                } else if !ps_tr.replaced && hdr_join_needs_cbv(&ps_shader.hash) {
                                    let param = vs_params.len() as u32;
                                    let dflags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
                                    vs_param_keys.push(RootParamKey::Descriptor {
                                        param_type: D3D12_ROOT_PARAMETER_TYPE_CBV.0,
                                        shader_register: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                                        register_space: crate::tonemap::LAYER_CONSTANTS_SPACE,
                                        flags: dflags.0,
                                        visibility: ps_vis.0,
                                    });
                                    vs_params.push(D3D12_ROOT_PARAMETER1 {
                                        ParameterType: D3D12_ROOT_PARAMETER_TYPE_CBV,
                                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                                ShaderRegister: crate::tonemap::LAYER_CONSTANTS_REGISTER,
                                                RegisterSpace: crate::tonemap::LAYER_CONSTANTS_SPACE,
                                                Flags: dflags,
                                            },
                                        },
                                        ShaderVisibility: ps_vis,
                                    });
                                    (None, Some(param))
                                } else {
                                    (None, None)
                                };
                            expanded_stages.push(make_stage(
                                ps_idx,
                                ps_shader,
                                ps_quad,
                                ps_unpacked,
                                ps_ud,
                                ps_cbvs,
                                ps_srvs,
                                ps_uavs,
                                layer_constants,
                                layer_constants_cbv,
                            )?);
                        }
                        for idx in super::samplers::dedup_static_sampler_max_lod(&mut vs_samplers) {
                            if let Some(k) = vs_sampler_keys.get_mut(idx) {
                                k.max_lod_bits = vs_samplers[idx].MaxLOD.to_bits();
                            }
                        }
                        if root_cost(&vs_params).0 > larp_shader::emit::ROOT_DWORDS {
                            return Err(format!(
                                "legacy Tier-B pull-VS root signature exceeds 64 DWORDs ({})",
                                root_cost(&vs_params).0
                            ));
                        }
                        let vs_has_pixel = stages
                            .iter()
                            .skip(1)
                            .any(|&(_, vis, _, _)| vis == D3D12_SHADER_VISIBILITY_PIXEL);
                        let vs_flags = root_flags(false, false, vs_has_pixel, false, host.mesh_shaders());
                        let vs_key = RootSigKey {
                            flags: vs_flags.0,
                            params: vs_param_keys,
                            samplers: vs_sampler_keys,
                        };
                        let (vs_root, vs_root_blob) =
                            root_signature(&host.device, &vs_key, &vs_params, &vs_samplers, vs_flags)
                                .map_err(|e| format!("legacy Tier-B pull-VS root sig refused: {e}"))?;

                        // 3) Compile CS PSO (compute_pipeline reuses `-compatXX` cache blobs).
                        // Keep `name_root_places` here: `cs_dxil` depends on `ps_dxil`, which is not
                        // a separate hash input in this single-part key, so avoiding `name_cached_keyed`
                        // guarantees exact `-compatXX` key compatibility with zero collisions.
                        let cs_name = super::blobs::name_root_places(
                            "mesh expand cs",
                            &cs_root_blob,
                            &cs_sampler_places,
                            &[&expanded.cs_dxil],
                            "",
                        );
                        if !warming || !super::blobs::has_blob_on_disk(&cs_name) {
                            super::blobs::label(format!("{shaders:?} (legacy expanded cs)"));
                        }
                        let cs_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            // SAFETY: borrowed reference outlives `CreateComputePipelineState`.
                            pRootSignature: unsafe { std::mem::transmute_copy(&cs_root) },
                            CS: D3D12_SHADER_BYTECODE {
                                pShaderBytecode: expanded.cs_dxil.as_ptr().cast(),
                                BytecodeLength: expanded.cs_dxil.len(),
                            },
                            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
                            ..Default::default()
                        };
                        let cs_pso = compute_pipeline(
                            &host.device,
                            &cs_desc,
                            &cs_name,
                            !cs_samplers.is_empty(),
                            cache,
                        )
                        .map_err(|e| {
                            super::make::note_graphics_error(&e);
                            format!("legacy Tier-B CS PSO refused: {e}")
                        })?;

                        // 4) Compile pull-VS graphics PSO (empty InputLayout, TRIANGLE, depth_bounds).
                        let ps_bytes = expanded.ps_dxil.as_deref().unwrap_or(&[]);
                        let vs_name = g.with_described_raster(raster, quad, depth_bias.is_some(), |state| {
                            if can_cache_name && crate::legacy::mesh_lowering().is_none() {
                                let ms_id = Arc::as_ptr(first) as usize;
                                let ps_id = stage_codes
                                    .get(1)
                                    .and_then(Option::as_ref)
                                    .map_or(0, |(tr_ptr, _)| *tr_ptr);
                                super::blobs::name_cached_keyed(
                                    "mesh expand vs",
                                    &vs_root_blob,
                                    &vs_sampler_places,
                                    &[(ms_id, &expanded.vs_dxil), (ps_id, ps_bytes)],
                                    state,
                                )
                            } else {
                                super::blobs::name_root_places(
                                    "mesh expand vs",
                                    &vs_root_blob,
                                    &vs_sampler_places,
                                    &[&expanded.vs_dxil, ps_bytes],
                                    state,
                                )
                            }
                        });
                        if !warming || !super::blobs::has_blob_on_disk(&vs_name) {
                            super::blobs::label(format!("{shaders:?} (legacy expanded vs)"));
                        }
                        let vs_desc = crate::legacy::mesh_corner::corner_graphics_desc(
                            &crate::legacy::mesh_corner::CornerPsoDesc {
                                root: &vs_root,
                                vs: &expanded.vs_dxil,
                                ps: ps_bytes,
                                blend: host_blend(&g.blend, &g.targets),
                                sample_mask,
                                raster,
                                depth: g.depth,
                                targets: g.targets,
                                depth_format: g.depth_format,
                                samples: g.samples,
                                flags,
                            },
                        );
                        let vs_pso = if depth_bounds {
                            graphics_depth_bounds_pipeline(
                                &host.device,
                                &vs_root,
                                &vs_desc,
                                g.depth1(),
                                &vs_name,
                                cache,
                            )
                        } else {
                            super::blobs::pipeline_with_lib(
                                &host.device,
                                &vs_name,
                                "graphics",
                                cache,
                                |lib, wname| unsafe { lib.LoadGraphicsPipeline(wname, &vs_desc) },
                                |cached| unsafe {
                                    let mode = if cached.is_some() { "load" } else { "make" };
                                    super::blobs::create_graphics_pso(
                                        &host.device,
                                        &*with_cached(&vs_desc, cached, |d, c| d.CachedPSO = c),
                                        mode,
                                    )
                                },
                            )
                        }
                        .map_err(|e| {
                            let hr = e.code().0 as u32;
                            let ms_hash = first.hash.as_str();
                            let ps_hash = stages.get(1).map(|(ps, _, _, _)| ps.hash.as_str());
                            let headroom = super::make::memory_headroom().map(|(avail, _)| avail);
                            let device_ok = crate::host::removed_reason(&host.device).is_ok();
                            let quarantine_on = super::make::tier_b_oom_quarantine_on();
                            let quarantined = tier_b_oom_should_quarantine(
                                hr,
                                super::blobs::passed_over(),
                                cached_only,
                                device_ok,
                                headroom,
                                quarantine_on,
                            ) && super::make::quarantine_tier_b_oom(ms_hash, ps_hash, hr);
                            dump_bad_pso_from_desc(
                                "tier_b_vs",
                                hr,
                                ms_hash,
                                ps_hash.unwrap_or("none"),
                                &expanded.vs_dxil,
                                ps_bytes,
                                depth_bounds,
                                &vs_desc,
                            );
                            if !quarantined {
                                super::make::note_graphics_error(&e);
                            }
                            format!("legacy Tier-B pull-VS PSO refused: {e}")
                        })?;

                        crate::host::name(&cs_pso, || format!("{shaders:?} (legacy expanded cs)"));
                        crate::host::name(&vs_pso, || format!("{shaders:?} (legacy expanded vs)"));
                        let mut cs_biased = [0u64; 4];
                        for u in expanded.cs_bindings.user_data.iter().filter(|u| {
                            u.root == larp_shader::RootType::Other(larp_shader::emit::USER_VIEW_BIAS)
                        }) {
                            cs_biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
                        }
                        let pipe = crate::legacy::ExpandedMeshPipe {
                            cs_pso,
                            vs_pso: vs_pso.clone(),
                            cs_root,
                            root: vs_root.clone(),
                            cs_records_param,
                            cs_meta_param,
                            vs_srv_param,
                            cs_user_data: expanded.cs_bindings.user_data,
                            cs_biased,
                            max_vertices: expanded.max_vertices,
                            max_primitives: expanded.max_primitives,
                            threads_per_group: expanded.threads_per_group,
                            record_bytes_per_group: expanded.record_bytes_per_group,
                        };
                        Ok((
                            vs_pso,
                            crate::legacy::MeshExec::ExpandedCs(Arc::new(pipe)),
                            Some((vs_root, expanded_stages)),
                        ))
                };
                let try_tier_b_after_corner = |hr: u32, corner_err: String| {
                    let headroom =
                        crate::host::system_commit().map(|(used, limit)| limit.saturating_sub(used));
                    let device_ok = crate::host::removed_reason(&host.device).is_ok();
                    if !corner_pso_error_allows_tier_b(
                        hr,
                        super::blobs::passed_over(),
                        cached_only,
                        device_ok,
                        headroom,
                    ) {
                        return Err(corner_err);
                    }
                    let ms_container = first.container.get(crate::memman::Kind::Container);
                    let req = crate::legacy::MeshLowerRequest {
                        ms_hash: &first.hash,
                        ms_container: &ms_container,
                        ps_hash: stages.get(1).map(|(ps, _, _, _)| ps.hash.as_str()),
                        ps_dxil: (!pixel_bytes.is_empty()).then_some(pixel_bytes),
                        bary_mode: crate::legacy::compat().bary_mode,
                    };
                    tracing::warn!(
                        hash = %first.hash,
                        ps = ?stages.get(1).map(|(ps, _, _, _)| ps.hash.as_str()),
                        hr = format_args!("{hr:#010x}"),
                        reason = %corner_err,
                        "MeshCorner graphics PSO refused by driver; falling back to Tier-B MeshExpand (GH #40/#41)"
                    );
                    let expanded = crate::legacy::lower_expanded_mesh(&req)
                        .map_err(|e| format!("{corner_err}; Tier-B lowering failed: {e}"))?;
                    build_expanded(expanded)
                        .map_err(|e| format!("{corner_err}; Tier-B fallback failed: {e}"))
                };
                let res = if let Some((corner_t, vertices_per_group)) = legacy_corner {
                    let vs_dxil = corner_t.dxil();
                    if let MissingCapAction::Refuse(why) = missing_cap_action(caps, &vs_dxil, false) {
                        Err(format!("corner VS lacks host cap: {why}"))
                    } else if vs_dxil.is_empty() {
                        Err("corner mesh artifact has empty VS DXIL".to_owned())
                    } else if vertices_per_group == 0 || !vertices_per_group.is_multiple_of(3) {
                        Err(format!(
                            "corner mesh vertices_per_group ({vertices_per_group}) must be a positive multiple of 3"
                        ))
                    } else {
                        let pso_name = g.with_described_raster(raster, quad, depth_bias.is_some(), |state| {
                            if can_cache_name {
                                let vs_id = std::ptr::from_ref(corner_t) as usize;
                                let ps_id = stage_codes
                                    .get(1)
                                    .and_then(Option::as_ref)
                                    .map_or(0, |(tr_ptr, _)| *tr_ptr);
                                super::blobs::name_cached_keyed(
                                    "mesh corner",
                                    &root_blob,
                                    &sampler_places,
                                    &[(vs_id, &vs_dxil), (ps_id, pixel_bytes)],
                                    state,
                                )
                            } else {
                                super::blobs::name_root_places(
                                    "mesh corner",
                                    &root_blob,
                                    &sampler_places,
                                    &[&vs_dxil, pixel_bytes],
                                    state,
                                )
                            }
                        });
                        if !warming || !super::blobs::has_blob_on_disk(&pso_name) {
                            super::blobs::label(format!("{shaders:?} (legacy corner)"));
                        }
                        let desc = crate::legacy::mesh_corner::corner_graphics_desc(
                            &crate::legacy::mesh_corner::CornerPsoDesc {
                                root: &root,
                                vs: &vs_dxil,
                                ps: pixel_bytes,
                                blend: host_blend(&g.blend, &g.targets),
                                sample_mask,
                                raster,
                                depth: g.depth,
                                targets: g.targets,
                                depth_format: g.depth_format,
                                samples: g.samples,
                                flags,
                            },
                        );
                        let made = if depth_bounds {
                            graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &pso_name, cache)
                        } else {
                            super::blobs::pipeline_with_lib(
                                &host.device,
                                &pso_name,
                                "graphics",
                                cache,
                                |lib, wname| unsafe { lib.LoadGraphicsPipeline(wname, &desc) },
                                |cached| unsafe {
                                    let mode = if cached.is_some() { "load" } else { "make" };
                                    super::blobs::create_graphics_pso(
                                        &host.device,
                                        &*with_cached(&desc, cached, |d, c| d.CachedPSO = c),
                                        mode,
                                    )
                                },
                            )
                        };
                        match made {
                            Ok(pso) => Ok((
                                pso,
                                crate::legacy::MeshExec::CornerVs { vertices_per_group },
                                None,
                            )),
                            Err(e) => {
                                dump_bad_pso_from_desc(
                                    "mesh_corner_legacy",
                                    e.code().0 as u32,
                                    first.hash.as_str(),
                                    stages.get(1).map_or("none", |(ps, _, _, _)| ps.hash.as_str()),
                                    &vs_dxil,
                                    pixel_bytes,
                                    depth_bounds,
                                    &desc,
                                );
                                super::make::note_graphics_error(&e);
                                try_tier_b_after_corner(
                                    e.code().0 as u32,
                                    format!("corner mesh graphics PSO refused: {e}"),
                                )
                            }
                        }
                    }
                } else {
                    let ms_container = first.container.get(crate::memman::Kind::Container);
                    let req = crate::legacy::MeshLowerRequest {
                        ms_hash: &first.hash,
                        ms_container: &ms_container,
                        ps_hash: stages.get(1).map(|(ps, _, _, _)| ps.hash.as_str()),
                        ps_dxil: (!pixel_bytes.is_empty()).then_some(pixel_bytes),
                        bary_mode: crate::legacy::compat().bary_mode,
                    };
                    let orig_bindings = crate::legacy::BindingParity {
                        user_data_dwords: ms.host.user_data_dwords(),
                        static_sampler_count: ms.host.static_samplers.len(),
                        root_cbvs: ms.host.root_cbvs.clone(),
                        root_srvs: ms.host.root_srvs.clone(),
                        root_uavs: ms.host.root_uavs.clone(),
                    };
                    let corner_hr = std::cell::Cell::new(None);
                    let skip_corner =
                        force_expanded || matches!(first.legacy_corner.get(), Some(None));
                    let built = crate::legacy::build_mesh_pipeline_opts(
                        &req,
                        skip_corner,
                        |artifact| {
                            if let MissingCapAction::Refuse(why) =
                                missing_cap_action(caps, &artifact.vs_dxil, false)
                            {
                                return Err(format!("corner VS lacks host cap: {why}"));
                            }
                            let pso_name =
                                g.with_described_raster(raster, quad, depth_bias.is_some(), |state| {
                                    super::blobs::name_root_places(
                                        "mesh corner",
                                        &root_blob,
                                        &sampler_places,
                                        &[&artifact.vs_dxil, artifact.ps_dxil.as_deref().unwrap_or(&[])],
                                        state,
                                    )
                                });
                            if !warming || !super::blobs::has_blob_on_disk(&pso_name) {
                                super::blobs::label(format!("{shaders:?} (legacy corner)"));
                            }
                            let (pso, vertices_per_group) =
                                crate::legacy::mesh_corner::build_corner_mesh_pso(
                                    &orig_bindings,
                                    &artifact,
                                    |vs, ps| {
                                        let desc = crate::legacy::mesh_corner::corner_graphics_desc(
                                            &crate::legacy::mesh_corner::CornerPsoDesc {
                                                root: &root,
                                                vs,
                                                ps,
                                                blend: host_blend(&g.blend, &g.targets),
                                                sample_mask,
                                                raster,
                                                depth: g.depth,
                                                targets: g.targets,
                                                depth_format: g.depth_format,
                                                samples: g.samples,
                                                flags,
                                            },
                                        );
                                        let made = if depth_bounds {
                                            graphics_depth_bounds_pipeline(
                                                &host.device,
                                                &root,
                                                &desc,
                                                g.depth1(),
                                                &pso_name,
                                                cache,
                                            )
                                        } else {
                                            super::blobs::pipeline_with_lib(
                                                &host.device,
                                                &pso_name,
                                                "graphics",
                                                cache,
                                                |lib, wname| unsafe {
                                                    lib.LoadGraphicsPipeline(wname, &desc)
                                                },
                                                |cached| unsafe {
                                                    let mode = if cached.is_some() {
                                                        "load"
                                                    } else {
                                                        "make"
                                                    };
                                                    super::blobs::create_graphics_pso(
                                                        &host.device,
                                                        &*with_cached(&desc, cached, |d, c| {
                                                            d.CachedPSO = c
                                                        }),
                                                        mode,
                                                    )
                                                },
                                            )
                                        };
                                        if let Err(ref e) = made {
                                            dump_bad_pso_from_desc(
                                                "mesh_corner",
                                                e.code().0 as u32,
                                                first.hash.as_str(),
                                                stages
                                                    .get(1)
                                                    .map_or("none", |(ps, _, _, _)| ps.hash.as_str()),
                                                vs,
                                                ps,
                                                depth_bounds,
                                                &desc,
                                            );
                                            super::make::note_graphics_error(e);
                                            corner_hr.set(Some(e.code().0 as u32));
                                        }
                                        made
                                    },
                                )?;
                            Ok((
                                pso,
                                crate::legacy::MeshExec::CornerVs { vertices_per_group },
                                None,
                            ))
                        },
                        &build_expanded,
                    );
                    match (built, corner_hr.get()) {
                        (Err(why), Some(hr)) => try_tier_b_after_corner(hr, why),
                        (other, _) => other,
                    }
                };
                let (pso, mesh_exec, expanded_override) = match res {
                    Ok(triple) => triple,
                    // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                    Err(_) if super::blobs::passed_over() => return None,
                    Err(why) => {
                        tracing::warn!(reason = %why, ?shaders, "legacy mesh pipeline refused");
                        return refuse("legacy mesh pipeline refused", shaders);
                    }
                };
                let (pipe_root, stages, tier_tag) = match expanded_override {
                    Some((exp_root, exp_stages)) => {
                        crate::legacy::note_tier_b_built();
                        (exp_root, exp_stages, "legacy expanded")
                    }
                    None => {
                        crate::legacy::note_tier_a_built();
                        crate::host::name(&pso, || format!("{shaders:?} (legacy corner)"));
                        (root, build_stages(stage_bindings), "legacy corner")
                    }
                };
                let name: Arc<str> = Arc::from(format!("{shaders:?} ({tier_tag})"));
                let name_id = crate::host::intern_pipe_name(&name);
                let traces_structures = stages.iter().any(|s| {
                    s.heap_structures
                        || s.plan.structures
                        || s.root_uavs
                            .iter()
                            .any(|&(slot, _)| crate::rt::is_positions_slot(slot) || slot == larp_shader::emit::sites::SLOT_RT_COUNTS)
                });
                let any_stores = stages.iter().any(|s| s.translated().stores);
                let any_uav_writes = any_stores || stages.iter().any(|s| s.translated().stores_images);
                let shared_table_reads = compute_shared_table_reads(&stages);
                let simple_draw_eligible =
                    compute_simple_draw_eligible(false, any_uav_writes, traces_structures, &stages);
                let alpha_blend = is_alpha_blend_pipeline(g);
                let hb = host_blend(&g.blend, &g.targets);
                let ff_reads = compute_ff_reads(&hb, &g.depth, depth_bounds);
                let ps_dxil = stages.get(1).map(|s| s.translated().dxil());
                let (
                    rt0_color_write_mask,
                    rt0_blend_enabled,
                    logic_op_enabled,
                    no_depth_stencil_reject,
                    no_shader_discard,
                ) = compute_overwrite_flags(&hb, &g.depth, depth_bounds, ps_dxil.as_deref());
                return Some(HostPipeline {
                    depth_bias,
                    _shared_shadow: None,
                    first_bind: FirstBind::default(),
                    compute: false,
                    mesh: true,
                    mesh_exec,
                    alpha_blend,
                    rt0_color_write_mask,
                    rt0_blend_enabled,
                    logic_op_enabled,
                    no_depth_stencil_reject,
                    no_shader_discard,
                    corona: false,
                    pso,
                    ser: None,
                    root: pipe_root,
                    stages,
                    shared_table_reads,
                    traces_structures,
                    any_stores,
                    any_uav_writes,
                    simple_draw_eligible,
                    group_base: None,
                    packed_groups: None,
                    indirect_bound: crate::indirect::BoundClass::Unread,
                    sr_shift: SrShift::None,
                    ff_reads,
                    post_temporal_barrier: false,
                    window_visibility_barrier: false,
                    rt_gather_primary_far: false,
                    rt_gather_irradiance_far: false,
                    rt_off_post_dispatch: false,
                    hit_record_table: None,
                    name,
                    name_id,
                    slots: 0,
                    inputs: Vec::new(),
                    rects: RectMode::None,
                    state: String::new(),
                    samples: g.samples.Count.max(1),
                    sample_mask: g.sample_mask,
                    quad_stage: quad_stage.is_some(),
                    card_name: std::sync::OnceLock::new(),
                    raw: None,
                });
            }
            let pixel_stage = if find("pixel").is_some() { stages.get(1).copied() } else { None };
            let pixel_t = match pixel_stage {
                Some((ps, _, ps_quad, ps_unpacked)) => {
                    Some((ps, translation(ps, ps_quad, fallback, lean.of(1), ps_unpacked)?))
                }
                None => None,
            };
            if let Some((ps, _)) = pixel_t
                && let (Ok(mh), Ok(ph)) = (
                    u64::from_str_radix(&first.hash, 16),
                    u64::from_str_radix(&ps.hash, 16),
                )
                && larp_shader::emit::travels_in_pairs(mh, ph)
            {
                tracing::debug!(
                    mesh = %first.hash,
                    pixel = %ps.hash,
                    "mesh+pixel paired-halves table hit (W22D-2)"
                );
            }
            let pixel_lean_unreplaced = pixel_t.is_some_and(|(_, t)| !t.replaced && lean.of(1));
            let first_unpacked = stages.first().is_some_and(|&(_, _, _, u)| u);
            let pixel_unpacked = pixel_stage.is_some_and(|(_, _, _, u)| u);
            let pixel_replaced = pixel_t.is_some_and(|(_, t)| t.replaced);
            let _ = (any_unpacked, quad_stage.is_some());
            let linked = if should_link_mesh_compat(
                ms.link_mesh,
                ms.replaced,
                first_unpacked,
                pixel_unpacked,
                lean.of(0),
                pixel_lean_unreplaced,
                pixel_replaced,
                mesh_link_enabled(),
            ) {
                let pixel_bytes = stage_codes
                    .get(1)
                    .and_then(Option::as_ref)
                    .map(|(_, c)| &**c)
                    .unwrap_or(&[]);
                let pixel_link = select_mesh_pixel_link(
                    pixel_t.map(|(ps, t)| (ps.as_ref(), t, pixel_bytes)),
                    quad,
                );
                match mesh_code(first, ms, pixel_link) {
                    Ok(pair) => Some(pair),
                    Err(error) => {
                        tracing::warn!(%error, ?shaders, "mesh link failed, retaining original stages");
                        None
                    }
                }
            } else {
                None
            };
            static MESH_CONSERVATIVE_ASKED: OnceLock<Option<bool>> = OnceLock::new();
            let conservative_asked = *MESH_CONSERVATIVE_ASKED.get_or_init(|| {
                parse_mesh_conservative(std::env::var("LARP_MESH_CONSERVATIVE").ok().as_deref())
            });
            let windows_rdna3 = !crate::host::on_wine()
                && host.amd_generation() == Some(crate::amdgen::AmdGen::Rdna3);
            let leave_out_conservative =
                conservative_left_out(conservative_asked, windows_rdna3, &first.hash);
            let (raster, conservative_suffix, conservative_changed) =
                mesh_raster(raster, String::new(), leave_out_conservative);
            if conservative_changed {
                tracing::info!(
                    ?shaders,
                    "host mesh pipeline: made without conservative rasterization (LARP_MESH_CONSERVATIVE=1 keeps it)"
                );
            }
            let create = |pair: Option<&MeshCode>| {
                let mesh_bytes = pair.map_or_else(|| code_bytes(&code(0)), |p| &p.mesh[..]);
                let pixel_bytes = pair
                    .and_then(|p| p.pixel.as_deref())
                    .unwrap_or_else(|| code_bytes(&code(1)));
                // "triangles": the stream names its topology (`mesh_pipeline`).
                let name = g.with_described_raster(raster, quad, depth_bias.is_some(), |base| {
                    let suffixed;
                    let state = if conservative_changed {
                        suffixed = format!("{base}{conservative_suffix}");
                        suffixed.as_str()
                    } else {
                        base
                    };
                    if pair.is_some() {
                        super::blobs::name_root_places(
                            "mesh triangles",
                            &root_blob,
                            &sampler_places,
                            &[mesh_bytes, pixel_bytes],
                            state,
                        )
                    } else {
                        name_stages("mesh triangles", &[0, 1], state)
                    }
                });
                if super::blobs::warming_pass_over(&name, "mesh") {
                    return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
                }
                let root = lazy_root.resolve(&host.device)?;
                if !warming || !super::blobs::has_blob_on_disk(&name) {
                    super::blobs::label(format!("{shaders:?}"));
                }
                let to_bc = |b: &[u8]| {
                    if b.is_empty() {
                        D3D12_SHADER_BYTECODE::default()
                    } else {
                        D3D12_SHADER_BYTECODE {
                            pShaderBytecode: b.as_ptr().cast(),
                            BytecodeLength: b.len(),
                        }
                    }
                };
                tracing::trace!(?shaders, "host pipeline: creating");
                shadow_pipeline(&name, depth_bias.is_some(), || {
                    mesh_pipeline(
                        &host.device,
                        &root,
                        to_bc(mesh_bytes),
                        to_bc(pixel_bytes),
                        g,
                        raster,
                        flags,
                        sample_mask,
                        depth_bounds,
                        &name,
                        cache,
                    )
                })
            };
            let made = match create(linked.as_deref()) {
                Err(e)
                    if linked.is_some()
                        && !super::blobs::passed_over()
                        && !super::blobs::compiler_fault_caught()
                        && !cached_only =>
                {
                    tracing::warn!(error = %e, ?shaders, "linked mesh pipeline refused, retrying original stages");
                    host.log_messages();
                    create(None)
                }
                result => result,
            };
            let (pso, shared) = match made {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return None,
                Err(e) if can_fallback && !super::blobs::compiler_fault_caught() && !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) => {
                    tracing::warn!(
                        error = %e,
                        ?shaders,
                        "host mesh pipeline: refused with a shader replacement, retrying with the translation"
                    );
                    host.log_messages();
                    return Self::build(shaders, Some(g), quad, dynamic, true, LeanStages::None, allow_fixed);
                }
                Err(e) => {
                    if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                        TRANSIENT_DRIVER_REFUSAL.set(true);
                    }
                    super::make::note_graphics_error(&e);
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    host.log_messages();
                    return None;
                }
            };
            let root = match lazy_root.resolve(&host.device) {
                Ok(root) => root,
                Err(e) => {
                    if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                        TRANSIENT_DRIVER_REFUSAL.set(true);
                    }
                    super::make::note_graphics_error(&e);
                    tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                    return None;
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let name: Arc<str> = Arc::from(format!("{shaders:?}"));
            let name_id = crate::host::intern_pipe_name(&name);
            let stages = build_stages(stage_bindings);
            let traces_structures = stages.iter().any(|s| {
                s.heap_structures
                    || s.plan.structures
                    || s.root_uavs
                        .iter()
                        .any(|&(slot, _)| crate::rt::is_positions_slot(slot) || slot == larp_shader::emit::sites::SLOT_RT_COUNTS)
            });
            let any_stores = stages.iter().any(|s| s.translated().stores);
            let any_uav_writes = any_stores || stages.iter().any(|s| s.translated().stores_images);
            let shared_table_reads = compute_shared_table_reads(&stages);
            let simple_draw_eligible = compute_simple_draw_eligible(false, any_uav_writes, traces_structures, &stages);
            let alpha_blend = is_alpha_blend_pipeline(g);
            let hb = host_blend(&g.blend, &g.targets);
            let ff_reads = compute_ff_reads(&hb, &g.depth, depth_bounds);
            let ps_bytes = linked
                .as_deref()
                .and_then(|p| p.pixel.as_deref())
                .unwrap_or_else(|| code_bytes(&code(1)));
            let (
                rt0_color_write_mask,
                rt0_blend_enabled,
                logic_op_enabled,
                no_depth_stencil_reject,
                no_shader_discard,
            ) = compute_overwrite_flags(
                &hb,
                &g.depth,
                depth_bounds,
                (!ps_bytes.is_empty()).then_some(ps_bytes),
            );
            return Some(HostPipeline {
                depth_bias,
                _shared_shadow: shared,
                first_bind: FirstBind::default(),
                compute: false,
                mesh: true,
                mesh_exec: crate::legacy::MeshExec::Native,
                alpha_blend,
                rt0_color_write_mask,
                rt0_blend_enabled,
                logic_op_enabled,
                no_depth_stencil_reject,
                no_shader_discard,
                corona: false,
                pso,
                ser: None,
                root,
                stages,
                shared_table_reads,
                traces_structures,
                any_stores,
                any_uav_writes,
                simple_draw_eligible,
                group_base: None,
                packed_groups: None,
                indirect_bound: crate::indirect::BoundClass::Unread,
                sr_shift: SrShift::None,
                ff_reads,
                post_temporal_barrier: false,
                window_visibility_barrier: false,
                rt_gather_primary_far: false,
                rt_gather_irradiance_far: false,
                rt_off_post_dispatch: false,
                hit_record_table: None,
                name,
                name_id,
                slots: 0,
                inputs: Vec::new(),
                rects: RectMode::None,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: quad_stage.is_some(),
                card_name: std::sync::OnceLock::new(),
                raw: None,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made — unless a zero-GS vertex replacement is active and
        // expands each rectangle directly into two CCW triangles (`3 -> 6`
        // vertices), eliminating GS VPC/serializer overhead.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES && !zero_gs_rect {
            let ps_dxil = stages
                .get(1)
                .and_then(|&(s, _, quad, unpacked)| translation(s, quad, fallback, lean.of(1), unpacked))
                .map(|t| t.dxil());
            let vs_dxil = translation(stages[0].0, stages[0].2, fallback, lean.of(0), stages[0].3)?.dxil();
            match larp_shader::emit::rect_list_gs(&vs_dxil, ps_dxil.as_deref()) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        } else if zero_gs_rect {
            tracing::debug!(?shaders, "host pipeline: zero-GS TOPO(19) rectangle expansion active");
        } else if crate::legacy::compat().bary_compat
            && matches!(crate::legacy::compat().bary_mode, crate::legacy::LegacyBaryMode::Exact)
        {
            if let Some(ps_dxil) = stages
                .get(1)
                .and_then(|&(s, _, quad, unpacked)| translation(s, quad, fallback, lean.of(1), unpacked))
                .map(|t| t.dxil())
                && larp_shader::emit::legacy::needs_barycentrics_gs(&ps_dxil)
            {
                let vs_dxil = translation(stages[0].0, stages[0].2, fallback, lean.of(0), stages[0].3)?.dxil();
                match larp_shader::emit::legacy::synthesize_triangle_inputs_gs(&vs_dxil, &ps_dxil) {
                    Ok(Some(gs)) => rect_gs = Some(gs),
                    Ok(None) => {}
                    Err(e) => tracing::warn!(error = %e, ?shaders, "legacy exact-bary passthrough GS failed"),
                }
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: raster,
            DepthStencilState: g.depth,
            InputLayout: if zero_gs_rect {
                D3D12_INPUT_LAYOUT_DESC::default()
            } else {
                D3D12_INPUT_LAYOUT_DESC {
                    pInputElementDescs: g.inputs.as_ptr(),
                    NumElements: g.inputs.len() as u32,
                }
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            Flags: flags,
            ..Default::default()
        };
        let corona = stages
            .get(1)
            .is_some_and(|&(ps, _, _, _)| crate::corona::enable(&ps.hash, &mut desc));
        // A pipeline with the geometry stage, zero-GS rectangle expansion, or
        // dynamic corona blend factor has a name of its own on disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| {
            g.with_described_raster(raster, quad, depth_bias.is_some(), |state| match gs {
                Some(gs) => super::blobs::name_root_places(
                    if corona { "graphics rectangles corona" } else { "graphics rectangles" },
                    &root_blob,
                    &sampler_places,
                    &[code_bytes(&code(0)), code_bytes(&code(1)), &gs[..]],
                    state,
                ),
                None if zero_gs_rect => name_stages(
                    if corona { "graphics rectangles zero-gs corona" } else { "graphics rectangles zero-gs" },
                    &[0, 1],
                    state,
                ),
                None => name_stages(if corona { "graphics corona" } else { "graphics" }, &[0, 1], state),
            })
        };
        let first_name = name(rect_gs.as_ref());
        if super::blobs::warming_pass_over(&first_name, "graphics") {
            return None;
        }
        let root = match lazy_root.resolve(&host.device) {
            Ok(root) => root,
            Err(e) if fixed_list.is_some() => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused with fixed-list root SRV, retrying tabled");
                return Self::build(shaders, Some(g), quad, dynamic, fallback, lean, false);
            }
            Err(e) if !super::make::out_of_memory(&e) && stages.iter().enumerate().any(|(i, &(s, _, q, u))| {
                !lean.of(i)
                    && translation(s, q, fallback, false, u).is_some_and(|t| !t.host.direct_constants.is_empty())
            }) => {
                tracing::debug!(
                    error = %e,
                    ?shaders,
                    quad,
                    "host root signature: promoted direct views exceeded 64-dword budget, retrying lean"
                );
                return Self::build(shaders, Some(g), quad, dynamic, fallback, LeanStages::All, allow_fixed);
            }
            Err(e) if can_fallback && !super::make::out_of_memory(&e) => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "host root signature: refused with a shader replacement, retrying with the translation"
                );
                return Self::build(shaders, Some(g), quad, dynamic, true, LeanStages::None, allow_fixed);
            }
            Err(e) => {
                if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                    TRANSIENT_DRIVER_REFUSAL.set(true);
                }
                super::make::note_graphics_error(&e);
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return None;
            }
        };
        // SAFETY: `root` stays alive for the whole `make` call and is stored in `HostPipeline`.
        desc.pRootSignature = unsafe { std::mem::transmute_copy(&root) };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            shadow_pipeline(name, depth_bias.is_some(), || {
                if depth_bounds {
                    return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name, cache);
                }
                super::blobs::pipeline_with_lib(
                    &host.device,
                    name,
                    "graphics",
                    cache,
                    |lib, wname| unsafe { lib.LoadGraphicsPipeline(wname, desc) },
                    // SAFETY: the description points at live data; the cached
                    // blob outlives the call.
                    |cached| unsafe {
                        let mode = if cached.is_some() { "load" } else { "make" };
                        super::blobs::create_graphics_pso(
                            &host.device,
                            &*with_cached(desc, cached, |d, c| d.CachedPSO = c),
                            mode,
                        )
                    },
                )
            })
        };
        if !warming || !super::blobs::has_blob_on_disk(&first_name) {
            super::blobs::label(format!("{shaders:?}"));
        }
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let mut made = make(&desc, &first_name);
        if made.is_err() && super::blobs::passed_over() {
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            return None;
        }
        if let Err(e) = &made
            && super::make::out_of_memory(e)
        {
            // Not the geometry stage's fault: made again later, with it.
            dump_bad_pso_from_desc(
                "graphics",
                e.code().0 as u32,
                stages.first().map_or("none", |(s, _, _, _)| s.hash.as_str()),
                stages.get(1).map_or("none", |(ps, _, _, _)| ps.hash.as_str()),
                code_bytes(&desc.VS),
                code_bytes(&desc.PS),
                depth_bounds,
                &desc,
            );
            super::make::note_graphics_error(e);
            tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
            return None;
        }
        if let Err(ref e) = made
            && rect_gs.is_some()
            && !super::blobs::compiler_fault_caught()
            && !super::blobs::device_lost(e.code())
        {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let (pso, shared) = match made {
            Ok(pso) => pso,
            Err(e) if can_fallback && !super::blobs::compiler_fault_caught() && !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) => {
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "host pipeline: refused with a shader replacement, retrying with the translation"
                );
                host.log_messages_try();
                return Self::build(shaders, Some(g), quad, dynamic, true, LeanStages::None, allow_fixed);
            }
            Err(e) => {
                if !super::make::out_of_memory(&e) && !super::blobs::device_lost(e.code()) {
                    TRANSIENT_DRIVER_REFUSAL.set(true);
                }
                dump_bad_pso_from_desc(
                    "graphics",
                    e.code().0 as u32,
                    stages.first().map_or("none", |(s, _, _, _)| s.hash.as_str()),
                    stages.get(1).map_or("none", |(ps, _, _, _)| ps.hash.as_str()),
                    code_bytes(&desc.VS),
                    code_bytes(&desc.PS),
                    depth_bounds,
                    &desc,
                );
                super::make::note_graphics_error(&e);
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                host.log_messages_try();
                return None;
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        let name: Arc<str> = Arc::from(format!("{shaders:?}"));
        let name_id = crate::host::intern_pipe_name(&name);
        let stages = build_stages(stage_bindings);
        let traces_structures = stages.iter().any(|s| {
            s.heap_structures
                || s.plan.structures
                || s.root_uavs
                    .iter()
                    .any(|&(slot, _)| crate::rt::is_positions_slot(slot) || slot == larp_shader::emit::sites::SLOT_RT_COUNTS)
        });
        let any_stores = stages.iter().any(|s| s.translated().stores);
        let any_uav_writes = any_stores || stages.iter().any(|s| s.translated().stores_images);
        let shared_table_reads = compute_shared_table_reads(&stages);
        let simple_draw_eligible = compute_simple_draw_eligible(false, any_uav_writes, traces_structures, &stages);
        let alpha_blend = is_alpha_blend_pipeline(g);
        let ff_reads = compute_ff_reads(&desc.BlendState, &g.depth, depth_bounds);
        let ps_bytes = code_bytes(&desc.PS);
        let (
            rt0_color_write_mask,
            rt0_blend_enabled,
            logic_op_enabled,
            no_depth_stencil_reject,
            no_shader_discard,
        ) = compute_overwrite_flags(
            &desc.BlendState,
            &g.depth,
            depth_bounds,
            (!ps_bytes.is_empty()).then_some(ps_bytes),
        );
        Some(HostPipeline {
            depth_bias,
            _shared_shadow: shared,
            first_bind: FirstBind::default(),
            compute: false,
            mesh: false,
            mesh_exec: crate::legacy::MeshExec::Native,
            alpha_blend,
            rt0_color_write_mask,
            rt0_blend_enabled,
            logic_op_enabled,
            no_depth_stencil_reject,
            no_shader_discard,
            corona,
            pso,
            ser: None,
            root,
            stages,
            shared_table_reads,
            traces_structures,
            any_stores,
            any_uav_writes,
            simple_draw_eligible,
            group_base: None,
            packed_groups: None,
            indirect_bound: crate::indirect::BoundClass::Unread,
            sr_shift: SrShift::None,
            ff_reads,
            post_temporal_barrier: false,
            window_visibility_barrier: false,
            rt_gather_primary_far: false,
            rt_gather_irradiance_far: false,
            rt_off_post_dispatch: false,
            hit_record_table: None,
            name,
            name_id,
            slots: if zero_gs_rect { 0 } else { g.slots() },
            inputs: if zero_gs_rect { Vec::new() } else { g.elements() },
            rects: if zero_gs_rect {
                RectMode::ExpandTriangles
            } else if rect_gs.is_some() {
                RectMode::GeometryShader
            } else {
                RectMode::None
            },
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: quad_stage.is_some(),
            card_name: std::sync::OnceLock::new(),
            raw: None,
            #[cfg(feature = "diagnostics")]
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
            #[cfg(not(feature = "diagnostics"))]
            state: String::new(),
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
    cache: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device2 = device.cast::<ID3D12Device2>()?;
    super::blobs::pipeline_with_lib(
        device,
        name,
        kind,
        cache,
        |lib, wname| unsafe { lib.LoadPipeline(wname, &desc) },
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { super::blobs::create_stream_pso(&device2, &desc, "make") },
            Some(_) => {
                let mut with = Cached {
                    // SAFETY: subobjects of plain data and borrowed
                    // pointers, copied bit for bit and never dropped.
                    stream: std::mem::ManuallyDrop::new(unsafe { std::ptr::read(&*stream) }),
                    cached: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached)),
                };
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: std::ptr::from_mut(&mut with).cast(),
                };
                // SAFETY: as above; the cached blob outlives the call.
                unsafe { super::blobs::create_stream_pso(&device2, &desc, "load") }
            }
        },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
    cache: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, d.Flags),
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name, "graphics", cache)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name, "graphics", cache)
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    raster: D3D12_RASTERIZER_DESC,
    flags: D3D12_PIPELINE_STATE_FLAGS,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
    cache: bool,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        flags: Sub<D3D12_PIPELINE_STATE_FLAGS>,
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, flags),
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh", cache)
    };
    if depth_bounds {
        let mut stream = Stream {
            flags: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS, flags),
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets)),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, raster),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1()),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name, "mesh", cache)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage), borrowed without copying.
fn code_bytes<'a>(code: &D3D12_SHADER_BYTECODE) -> &'a [u8] {
    if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
        return &[];
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RootParamKey {
    Constants {
        shader_register: u32,
        register_space: u32,
        num_values: u32,
        visibility: i32,
    },
    Table {
        range_type: i32,
        num_descriptors: u32,
        base_register: u32,
        register_space: u32,
        flags: i32,
        offset: u32,
        visibility: i32,
    },
    Descriptor {
        param_type: i32,
        shader_register: u32,
        register_space: u32,
        flags: i32,
        visibility: i32,
    },
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct StaticSamplerKey {
    filter: i32,
    address_u: i32,
    address_v: i32,
    address_w: i32,
    mip_lod_bias_bits: u32,
    max_anisotropy: u32,
    comparison: i32,
    border: i32,
    min_lod_bits: u32,
    max_lod_bits: u32,
    shader_register: u32,
    register_space: u32,
    visibility: i32,
}

/// Root signature flags tailored to the active stages of the pipeline.
/// Denying unused stages lets the driver omit per-stage root-argument state
/// updates and avoid IA setup on mesh or input-less vertex draws.
fn root_flags(
    compute: bool,
    mesh: bool,
    has_pixel: bool,
    has_inputs: bool,
    mesh_shaders: bool,
) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let mut flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    if compute {
        return flags;
    }
    flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
        | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
    if mesh {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
            | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
    } else {
        if has_inputs {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
        }
        if mesh_shaders {
            flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS
                | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS;
        }
    }
    if !has_pixel {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS;
    }
    flags
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct RootSigKey {
    flags: i32,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
}

struct CachedRootSignature(ID3D12RootSignature, Arc<[u8]>);
// SAFETY: D3D12 root signatures are immutable and free-threaded.
unsafe impl Send for CachedRootSignature {}
// SAFETY: as above.
unsafe impl Sync for CachedRootSignature {}

enum LazyRoot {
    Ready(ID3D12RootSignature),
    Deferred {
        desc_key: RootSigKey,
        bytes: Arc<[u8]>,
        slot: OnceLock<ID3D12RootSignature>,
    },
}

impl LazyRoot {
    fn resolve(&self, device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
        match self {
            Self::Ready(root) => Ok(root.clone()),
            Self::Deferred { desc_key, bytes, slot } => {
                if let Some(root) = slot.get() {
                    return Ok(root.clone());
                }
                let created = create_root_signature_cached(device, desc_key, bytes)?;
                Ok(slot.get_or_init(|| created).clone())
            }
        }
    }
}

fn root_desc_cache() -> &'static std::sync::RwLock<crate::host::FastMap<RootSigKey, CachedRootSignature>> {
    static DESC_CACHE: OnceLock<std::sync::RwLock<crate::host::FastMap<RootSigKey, CachedRootSignature>>> =
        OnceLock::new();
    DESC_CACHE.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()))
}

fn root_desc_bytes_cache() -> &'static std::sync::RwLock<crate::host::FastMap<RootSigKey, Arc<[u8]>>> {
    static DESC_BYTES_CACHE: OnceLock<std::sync::RwLock<crate::host::FastMap<RootSigKey, Arc<[u8]>>>> =
        OnceLock::new();
    DESC_BYTES_CACHE.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()))
}

fn serialize_root_signature_cached(
    desc_key: &RootSigKey,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<Arc<[u8]>> {
    if let Some(hit) = root_desc_cache().read().unwrap_or_else(|e| e.into_inner()).get(desc_key) {
        return Ok(hit.1.clone());
    }
    if let Some(hit) = root_desc_bytes_cache().read().unwrap_or_else(|e| e.into_inner()).get(desc_key) {
        return Ok(hit.clone());
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let shared: Arc<[u8]> = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        Arc::from(std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()))
    };
    root_desc_bytes_cache()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .entry(desc_key.clone())
        .or_insert_with(|| shared.clone());
    Ok(shared)
}

fn create_root_signature_cached(
    device: &ID3D12Device,
    desc_key: &RootSigKey,
    shared: &Arc<[u8]>,
) -> windows::core::Result<ID3D12RootSignature> {
    if let Some(hit) = root_desc_cache().read().unwrap_or_else(|e| e.into_inner()).get(desc_key) {
        return Ok(hit.0.clone());
    }
    static BYTES_CACHE: OnceLock<std::sync::Mutex<crate::host::FastMap<Vec<u8>, CachedRootSignature>>> =
        OnceLock::new();
    let bytes_cache = BYTES_CACHE.get_or_init(|| std::sync::Mutex::new(crate::host::FastMap::default()));
    let bytes = shared.to_vec();
    let (sig, cached_bytes) = if let Some(hit) = bytes_cache.lock().unwrap_or_else(|e| e.into_inner()).get(&bytes) {
        (hit.0.clone(), hit.1.clone())
    } else {
        // Replay/append root signatures in deterministic creation order across runs (`roots.rs`).
        let created: ID3D12RootSignature = super::roots::get(device, &bytes)?;
        let mut guard = bytes_cache.lock().unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(bytes).or_insert_with(|| CachedRootSignature(created, shared.clone()));
        (entry.0.clone(), entry.1.clone())
    };
    root_desc_cache()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .entry(desc_key.clone())
        .or_insert_with(|| CachedRootSignature(sig.clone(), cached_bytes));
    Ok(sig)
}

fn root_signature(
    device: &ID3D12Device,
    desc_key: &RootSigKey,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    let t0 = super::make::holding_input().then(std::time::Instant::now);
    let res = root_signature_inner(device, desc_key, params, samplers, flags);
    if let Some(t0) = t0 {
        HOLD_RS_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    res
}

fn root_signature_inner(
    device: &ID3D12Device,
    desc_key: &RootSigKey,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    if let Some(hit) = root_desc_cache().read().unwrap_or_else(|e| e.into_inner()).get(desc_key) {
        return Ok((hit.0.clone(), hit.1.clone()));
    }
    let shared = serialize_root_signature_cached(desc_key, params, samplers, flags)?;
    let sig = create_root_signature_cached(device, desc_key, &shared)?;
    Ok((sig, shared))
}

fn push_static_sampler(
    samplers: &mut Vec<D3D12_STATIC_SAMPLER_DESC>,
    sampler_keys: &mut Vec<StaticSamplerKey>,
    s: &larp_shader::emit::StaticSampler,
    shader_register: u32,
    register_space: u32,
    visibility: D3D12_SHADER_VISIBILITY,
) {
    let max_anisotropy = super::samplers::host_anisotropy(s.filter, s.max_anisotropy);
    sampler_keys.push(StaticSamplerKey {
        filter: s.filter as i32,
        address_u: s.address[0] as i32,
        address_v: s.address[1] as i32,
        address_w: s.address[2] as i32,
        mip_lod_bias_bits: s.mip_lod_bias.to_bits(),
        max_anisotropy,
        comparison: s.comparison as i32,
        border: s.border as i32,
        min_lod_bits: s.min_lod.to_bits(),
        max_lod_bits: s.max_lod.to_bits(),
        shader_register,
        register_space,
        visibility: visibility.0,
    });
    samplers.push(D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(s.filter as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
        MipLODBias: s.mip_lod_bias,
        MaxAnisotropy: max_anisotropy,
        ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
        MinLOD: s.min_lod,
        MaxLOD: s.max_lod,
        ShaderRegister: shader_register,
        RegisterSpace: register_space,
        ShaderVisibility: visibility,
    });
}

type StageBindingTuple = (
    Option<(u32, u32)>,
    Option<u32>,
    Option<u32>,
    Vec<(u8, u32)>,
    Vec<(u8, u32)>,
    Vec<(u8, u32)>,
    Option<u32>,
    Option<u32>,
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GlobalRootLayout {
    vs_max_ud: u32,
    ps_max_ud: u32,
    gfx_ps_direct_slots: u8,
    direct_cbv_global: bool,
    direct_srv_global: bool,
}

/// Computes `GlobalGfx`/`GlobalCompute` user-data caps and direct CBV/SRV mode.
/// Matches `larp_shader::emit::lower` (`as_cbv = (direct_cbv || direct_sm66_bindless) && !direct_buffers_srv`)
/// so AMD with `LARP_DIRECT_SM66_BINDLESS=1` selects root CBVs (`DATA_STATIC_WHILE_SET_AT_EXECUTE`)
/// instead of SRVs, and `LARP_USER_DATA_DENSE=1` shrinks `VS`/`PS` user data to `20 + 20` (`50 + 7*2 = 64` DW).
const fn global_root_layout(
    dense: bool,
    direct_views: bool,
    direct_cbv: bool,
    direct_sm66_bindless: bool,
    direct_buffers_srv: bool,
) -> GlobalRootLayout {
    let vs_max_ud = if dense { 20 } else { 24 };
    let ps_max_ud = if dense { 20 } else { 24 };
    let gfx_ps_direct_slots = if dense { 7 } else { 3 };
    let as_cbv = (direct_cbv || direct_sm66_bindless) && !direct_buffers_srv;
    GlobalRootLayout {
        vs_max_ud,
        ps_max_ud,
        gfx_ps_direct_slots,
        direct_cbv_global: direct_views && as_cbv,
        direct_srv_global: direct_views && !as_cbv,
    }
}

const GLOBAL_CS_FIXED_DW: u32 = 51;
const GLOBAL_CS_DIRECT_SRVS: u8 = 6;

const fn global_compute_heap_views_param(direct_on: bool) -> u32 {
    if direct_on {
        15 + GLOBAL_CS_DIRECT_SRVS as u32
    } else {
        15
    }
}

const fn global_compute_dwords(direct_on: bool) -> u32 {
    let direct_dw = if direct_on {
        (GLOBAL_CS_DIRECT_SRVS as u32) * 2
    } else {
        0
    };
    GLOBAL_CS_FIXED_DW + direct_dw + 1
}

#[cfg(test)]
mod global_root_layout_tests {
    use super::{global_compute_dwords, global_compute_heap_views_param, global_root_layout};

    const GLOBAL_GFX_FIXED_DESC_DW: u32 = 10;

    #[test]
    fn global_compute_dwords_fit_with_heap_views_table() {
        assert_eq!(global_compute_heap_views_param(true), 21);
        assert_eq!(global_compute_dwords(true), 64);
        assert!(global_compute_dwords(true) <= 64);
        assert_eq!(global_compute_heap_views_param(false), 15);
        assert_eq!(global_compute_dwords(false), 52);
        assert!(global_compute_dwords(false) <= 64);
        assert_eq!(larp_shader::emit::SLOT_HEAP_VIEWS, 246);
        assert_eq!(larp_shader::emit::HEAP_VIEWS_SPACE, 5);
    }

    #[test]
    fn global_gfx_dwords_match_dense_and_base_budgets() {
        let base = global_root_layout(false, true, true, false, false);
        assert_eq!((base.vs_max_ud, base.ps_max_ud, base.gfx_ps_direct_slots), (24, 24, 3));
        let base_fixed = GLOBAL_GFX_FIXED_DESC_DW + base.vs_max_ud + base.ps_max_ud;
        let base_direct = u32::from(base.gfx_ps_direct_slots) * 2;
        assert_eq!(base_fixed, 58);
        assert_eq!(base_direct, 6);
        assert_eq!(base_fixed + base_direct, 64);

        let dense = global_root_layout(true, true, true, false, false);
        assert_eq!((dense.vs_max_ud, dense.ps_max_ud, dense.gfx_ps_direct_slots), (20, 20, 7));
        let dense_fixed = GLOBAL_GFX_FIXED_DESC_DW + dense.vs_max_ud + dense.ps_max_ud;
        let dense_direct = u32::from(dense.gfx_ps_direct_slots) * 2;
        assert_eq!(dense_fixed, 50);
        assert_eq!(dense_direct, 14);
        assert_eq!(dense_fixed + dense_direct, 64);
    }

    #[test]
    fn amd_sm66_bindless_selects_cbv_static_matching_lower() {
        // AMD (`direct_cbv=false`) with `direct_sm66_bindless=1` must select CBV (`STAT`).
        let amd = global_root_layout(false, true, false, true, false);
        assert!(amd.direct_cbv_global);
        assert!(!amd.direct_srv_global);

        // `direct_buffers_srv=1` forces SRV (`VOL`) even when CBV/SM66 is enabled.
        let srv = global_root_layout(true, true, true, true, true);
        assert!(!srv.direct_cbv_global);
        assert!(srv.direct_srv_global);

        // Disabled `direct_views` emits neither direct CBV nor direct SRV slots.
        let off = global_root_layout(true, false, true, true, false);
        assert!(!off.direct_cbv_global);
        assert!(!off.direct_srv_global);
    }
}

/// Phase 12A (`LARP_GLOBAL_ROOT_SIG=1`): constructs or fetches one of the 3
/// unified global root signatures (`GlobalMesh`, `GlobalVs`, `GlobalCompute`),
/// embedding all 27 canonical static samplers at `s0..s26, space2` (0 dwords)
/// and fixed root parameters for shared system SRVs/UAVs (`t253`, `t255`,
/// `t254`, `u253`), `t252` descriptor tables, `t2`/`t3`, RTAS/RT slots, and
/// `user_data` constants (`b0, space0`). Returns `None` for rare pipelines
/// needing bespoke bindings so they fall back seamlessly.
fn try_global_root_signature<'a>(
    host: &crate::host::Host,
    compute: bool,
    mesh: bool,
    stages: &[(&'a Arc<Shader>, D3D12_SHADER_VISIBILITY, bool, bool)],
    fallback: bool,
    lean: LeanStages,
    translation: impl Fn(&'a Shader, bool, bool, bool, bool) -> Option<&'a Translated>,
) -> Option<(ID3D12RootSignature, Arc<[u8]>, Vec<StageBindingTuple>, Vec<u8>)> {
    if !larp_shader::emit::global_root_sig_enabled() {
        return None;
    }
    const MESH_MAX_UD: u32 = 20;
    const VS_MAX_UD: u32 = 24;
    const PS_MAX_UD: u32 = 24;
    const CS_MAX_UD: u32 = 24;
    let layout = global_root_layout(
        larp_shader::emit::user_data_layout().0,
        larp_shader::emit::direct_views(),
        larp_shader::emit::direct_cbv(),
        larp_shader::emit::direct_sm66_bindless(),
        larp_shader::emit::direct_buffers_srv(),
    );
    let direct_srv_global = layout.direct_srv_global;
    let direct_cbv_global = layout.direct_cbv_global;
    let cs_heap_views_param = global_compute_heap_views_param(direct_srv_global || direct_cbv_global);
    let gfx_ps_direct_slots = layout.gfx_ps_direct_slots;
    let use_global_gfx = !compute && larp_shader::emit::global_gfx_rs_enabled();

    let mut bindings = Vec::with_capacity(stages.len());
    for (stage_idx, &(shader, visibility, quad, unpacked)) in stages.iter().enumerate() {
        let stage_lean = lean.of(stage_idx);
        let stage_fallback = fallback && !quad && !stage_lean && !unpacked && shader.translated().is_some_and(|t| t.replaced);
        if (!stage_fallback && crate::shader_replace::layer_constants(&shader.hash))
            || hdr_join_needs_cbv(&shader.hash)
        {
            return None;
        }
        let tr = translation(shader, quad, fallback, stage_lean, unpacked)?;
        if dxil_uses_srv(&tr.dxil(), SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT))
            || (compute && dxil_uses_nvapi_op98(&tr.dxil()))
        {
            return None;
        }
        let t = &tr.host;
        if !t.static_samplers.is_empty() || (!direct_cbv_global && !t.root_cbvs.is_empty()) {
            return None;
        }
        let dwords = t.user_data_dwords();
        if compute {
            if dwords > CS_MAX_UD || (dwords > 0 && t.user_data_reg != 0) {
                return None;
            }
            let mut root_cbvs = Vec::with_capacity(t.root_cbvs.len());
            for &slot in &t.root_cbvs {
                let param = match slot {
                    s if direct_cbv_global
                        && s >= larp_shader::emit::SLOT_DIRECT_BASE
                        && s < larp_shader::emit::SLOT_DIRECT_BASE + GLOBAL_CS_DIRECT_SRVS =>
                    {
                        15 + u32::from(s - larp_shader::emit::SLOT_DIRECT_BASE)
                    }
                    _ => return None,
                };
                root_cbvs.push((slot, param));
            }
            let mut root_srvs = Vec::with_capacity(t.root_srvs.len());
            for &slot in &t.root_srvs {
                let param = match slot {
                    larp_shader::emit::SLOT_SHIFTS => 0,
                    larp_shader::emit::SLOT_STRIDES => 1,
                    larp_shader::emit::SLOT_MEMORY => 2,
                    larp_shader::emit::SLOT_TABLES => 4,
                    larp_shader::emit::SLOT_HEAP_VIEWS => cs_heap_views_param,
                    2 => 5,
                    3 => 6,
                    s if s == larp_shader::emit::sites::SLOT_RTAS => 7,
                    s if s == larp_shader::emit::sites::SLOT_RTAS + 1 => 8,
                    s if s == larp_shader::emit::sites::SLOT_RTAS + 2 => 9,
                    s if direct_srv_global
                        && s >= larp_shader::emit::SLOT_DIRECT_BASE
                        && s < larp_shader::emit::SLOT_DIRECT_BASE + GLOBAL_CS_DIRECT_SRVS =>
                    {
                        15 + u32::from(s - larp_shader::emit::SLOT_DIRECT_BASE)
                    }
                    _ => return None,
                };
                root_srvs.push((slot, param));
            }
            let mut root_uavs = Vec::with_capacity(t.root_uavs.len());
            for &slot in &t.root_uavs {
                let param = match slot {
                    larp_shader::emit::SLOT_FAULTS => 3,
                    s if s == crate::rt::SLOT_POOL => 10,
                    s if s == crate::rt::SLOT_INSTANCES => 11,
                    s if s == crate::rt::SLOT_INSTANCES + 1 => 12,
                    s if s == larp_shader::emit::sites::SLOT_RT_COUNTS => 13,
                    _ => return None,
                };
                root_uavs.push((slot, param));
            }
            let user_data = (dwords > 0).then_some((14, dwords));
            bindings.push((user_data, None, None, root_cbvs, root_srvs, root_uavs, None, None));
        } else if use_global_gfx {
            if !t.root_uavs.is_empty() {
                return None;
            }
            let is_primary = if mesh {
                visibility == D3D12_SHADER_VISIBILITY_MESH
            } else {
                visibility == D3D12_SHADER_VISIBILITY_VERTEX
            };
            let is_pixel = visibility == D3D12_SHADER_VISIBILITY_PIXEL;
            if !is_primary && !is_pixel {
                return None;
            }
            let expected_reg = if is_pixel { larp_shader::emit::PS_USER_DATA_REG } else { 0 };
            let max_ud = if is_pixel { layout.ps_max_ud } else { layout.vs_max_ud };
            if dwords > max_ud || (dwords > 0 && u32::from(t.user_data_reg) != expected_reg) {
                return None;
            }
            let mut root_cbvs = Vec::with_capacity(t.root_cbvs.len());
            for &slot in &t.root_cbvs {
                let param = match slot {
                    s if direct_cbv_global
                        && is_pixel
                        && s >= larp_shader::emit::SLOT_DIRECT_BASE
                        && s < larp_shader::emit::SLOT_DIRECT_BASE + gfx_ps_direct_slots =>
                    {
                        8 + u32::from(s - larp_shader::emit::SLOT_DIRECT_BASE)
                    }
                    _ => return None,
                };
                root_cbvs.push((slot, param));
            }
            let mut root_srvs = Vec::with_capacity(t.root_srvs.len());
            for &slot in &t.root_srvs {
                let param = match slot {
                    larp_shader::emit::SLOT_STRIDES => 0,
                    larp_shader::emit::SLOT_MEMORY => 1,
                    larp_shader::emit::SLOT_TABLES if is_primary => 2,
                    larp_shader::emit::SLOT_TABLES_PS if is_pixel => 3,
                    2 if is_primary => 4,
                    3 if is_primary => 5,
                    s if direct_srv_global
                        && is_pixel
                        && s >= larp_shader::emit::SLOT_DIRECT_BASE
                        && s < larp_shader::emit::SLOT_DIRECT_BASE + gfx_ps_direct_slots =>
                    {
                        8 + u32::from(s - larp_shader::emit::SLOT_DIRECT_BASE)
                    }
                    _ => return None,
                };
                root_srvs.push((slot, param));
            }
            let user_data = (dwords > 0).then_some((if is_primary { 6 } else { 7 }, dwords));
            bindings.push((user_data, None, None, root_cbvs, root_srvs, Vec::new(), None, None));
        } else {
            if !t.root_uavs.is_empty() || !t.root_cbvs.is_empty() {
                return None;
            }
            let is_primary = if mesh {
                visibility == D3D12_SHADER_VISIBILITY_MESH
            } else {
                visibility == D3D12_SHADER_VISIBILITY_VERTEX
            };
            let is_pixel = visibility == D3D12_SHADER_VISIBILITY_PIXEL;
            if !is_primary && !is_pixel {
                return None;
            }
            let max_ud = if is_pixel {
                PS_MAX_UD
            } else if mesh {
                MESH_MAX_UD
            } else {
                VS_MAX_UD
            };
            if dwords > max_ud || (dwords > 0 && t.user_data_reg != 0) {
                return None;
            }
            let mut root_srvs = Vec::with_capacity(t.root_srvs.len());
            for &slot in &t.root_srvs {
                let param = match slot {
                    larp_shader::emit::SLOT_SHIFTS => 0,
                    larp_shader::emit::SLOT_STRIDES => 1,
                    larp_shader::emit::SLOT_MEMORY => 2,
                    larp_shader::emit::SLOT_TABLES => if is_primary { 3 } else { 4 },
                    2 if is_primary => 5,
                    3 if is_primary => 6,
                    _ => return None,
                };
                root_srvs.push((slot, param));
            }
            let user_data = (dwords > 0).then_some((if is_primary { 7 } else { 8 }, dwords));
            bindings.push((user_data, None, None, Vec::new(), root_srvs, Vec::new(), None, None));
        }
    }

    let make_global = |kind: u8| -> Option<(ID3D12RootSignature, Arc<[u8]>)> {
        let mut params = Vec::new();
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut param_keys = Vec::new();
        let mut samplers = Vec::with_capacity(larp_shader::emit::CANONICAL_SAMPLERS.len());
        let mut sampler_keys = Vec::with_capacity(larp_shader::emit::CANONICAL_SAMPLERS.len());

        let push_desc = |params: &mut Vec<D3D12_ROOT_PARAMETER1>,
                         keys: &mut Vec<RootParamKey>,
                         pt: D3D12_ROOT_PARAMETER_TYPE,
                         reg: u8,
                         flags: D3D12_ROOT_DESCRIPTOR_FLAGS,
                         vis: D3D12_SHADER_VISIBILITY| {
            keys.push(RootParamKey::Descriptor {
                param_type: pt.0,
                shader_register: u32::from(reg),
                register_space: ROOT_CBV_SPACE,
                flags: flags.0,
                visibility: vis.0,
            });
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: pt,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: u32::from(reg),
                        RegisterSpace: ROOT_CBV_SPACE,
                        Flags: flags,
                    },
                },
                ShaderVisibility: vis,
            });
        };
        let push_table = |params: &mut Vec<D3D12_ROOT_PARAMETER1>,
                          ranges: &mut Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
                          keys: &mut Vec<RootParamKey>,
                          reg: u8,
                          vis: D3D12_SHADER_VISIBILITY| {
            ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: u32::from(reg),
                RegisterSpace: ROOT_CBV_SPACE,
                Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE,
                OffsetInDescriptorsFromTableStart: 0,
            }));
            let rptr: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().unwrap();
            keys.push(RootParamKey::Table {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV.0,
                num_descriptors: 1,
                base_register: u32::from(reg),
                register_space: ROOT_CBV_SPACE,
                flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE.0,
                offset: 0,
                visibility: vis.0,
            });
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: rptr,
                    },
                },
                ShaderVisibility: vis,
            });
        };

        let push_heap_views_table = |params: &mut Vec<D3D12_ROOT_PARAMETER1>,
                                     ranges: &mut Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
                                     keys: &mut Vec<RootParamKey>,
                                     vis: D3D12_SHADER_VISIBILITY| {
            let flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
            ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: u32::MAX,
                BaseShaderRegister: 0,
                RegisterSpace: larp_shader::emit::HEAP_VIEWS_SPACE,
                Flags: flags,
                OffsetInDescriptorsFromTableStart: 0,
            }));
            let rptr: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().unwrap();
            keys.push(RootParamKey::Table {
                range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV.0,
                num_descriptors: u32::MAX,
                base_register: 0,
                register_space: larp_shader::emit::HEAP_VIEWS_SPACE,
                flags: flags.0,
                offset: 0,
                visibility: vis.0,
            });
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: rptr,
                    },
                },
                ShaderVisibility: vis,
            });
        };

        let all = D3D12_SHADER_VISIBILITY_ALL;
        let vol = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
        let stat = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE;
        let cbv = D3D12_ROOT_PARAMETER_TYPE_CBV;
        let srv = D3D12_ROOT_PARAMETER_TYPE_SRV;
        let uav = D3D12_ROOT_PARAMETER_TYPE_UAV;

        let rs_flags = match kind {
            // 0 = GlobalCompute (51 dwords + up to 6×2 direct SRV/CBV + 1 heap_views table = 64 dwords <= 64)
            0 => {
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_SHIFTS, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_STRIDES, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_MEMORY, vol, all);
                push_desc(&mut params, &mut param_keys, uav, larp_shader::emit::SLOT_FAULTS, vol, all);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES, all);
                push_desc(&mut params, &mut param_keys, srv, 2, vol, all);
                push_desc(&mut params, &mut param_keys, srv, 3, vol, all);
                // Keep GlobalCompute RTAS root SRVs `DATA_STATIC_WHILE_SET_AT_EXECUTE` to preserve
                // pre-Wave-B warm PSO blob hashes (`Sent::sync_cbvs` rebinds `Arg::Srv` after
                // `ACCESS_RTAS_WRITE` barriers, keeping `D3D12_DEBUG id=1003` at 0).
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::sites::SLOT_RTAS, stat, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::sites::SLOT_RTAS + 1, stat, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::sites::SLOT_RTAS + 2, stat, all);
                push_desc(&mut params, &mut param_keys, uav, crate::rt::SLOT_POOL, vol, all);
                push_desc(&mut params, &mut param_keys, uav, crate::rt::SLOT_INSTANCES, vol, all);
                push_desc(&mut params, &mut param_keys, uav, crate::rt::SLOT_INSTANCES + 1, vol, all);
                push_desc(&mut params, &mut param_keys, uav, larp_shader::emit::sites::SLOT_RT_COUNTS, vol, all);
                push_user_data(&mut params, &mut param_keys, CS_MAX_UD, 0, all);
                if direct_srv_global || direct_cbv_global {
                    let direct_pt = if direct_cbv_global { cbv } else { srv };
                    // Root CBVs must match bespoke RS (`DATA_STATIC_WHILE_SET_AT_EXECUTE`);
                    // `DATA_VOLATILE` forces NVIDIA D3D12 `go_idle` WFIs (`472 -> 6,702`, `-50%` FPS).
                    let direct_flags = if direct_cbv_global { stat } else { vol };
                    for k in 0..GLOBAL_CS_DIRECT_SRVS {
                        push_desc(
                            &mut params,
                            &mut param_keys,
                            direct_pt,
                            larp_shader::emit::SLOT_DIRECT_BASE + k,
                            direct_flags,
                            all,
                        );
                    }
                }
                debug_assert_eq!(params.len() as u32, cs_heap_views_param);
                push_heap_views_table(&mut params, &mut ranges, &mut param_keys, all);
                D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
            }
            // 3 = GlobalGfx (Phase 20A unified VS+PS and MS+PS, 58 + 3×2 or dense 50 + 7×2 = 64 dwords)
            3 => {
                let pvis = D3D12_SHADER_VISIBILITY_PIXEL;
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_STRIDES, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_MEMORY, vol, all);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES, all);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES_PS, pvis);
                push_desc(&mut params, &mut param_keys, srv, 2, vol, all);
                push_desc(&mut params, &mut param_keys, srv, 3, vol, all);
                push_user_data(&mut params, &mut param_keys, layout.vs_max_ud, 0, all);
                push_user_data(
                    &mut params,
                    &mut param_keys,
                    layout.ps_max_ud,
                    u32::from(larp_shader::emit::PS_USER_DATA_REG),
                    pvis,
                );
                if direct_srv_global || direct_cbv_global {
                    let direct_pt = if direct_cbv_global { cbv } else { srv };
                    let direct_flags = if direct_cbv_global { stat } else { vol };
                    for k in 0..gfx_ps_direct_slots {
                        push_desc(
                            &mut params,
                            &mut param_keys,
                            direct_pt,
                            larp_shader::emit::SLOT_DIRECT_BASE + k,
                            direct_flags,
                            pvis,
                        );
                    }
                }
                let mut f = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
                if host.mesh_shaders() {
                    f |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS;
                }
                f
            }
            // 1 = GlobalMesh (legacy LARP_GLOBAL_GFX_RS=0 fallback, 56 dwords <= 64)
            1 => {
                let mvis = D3D12_SHADER_VISIBILITY_MESH;
                let pvis = D3D12_SHADER_VISIBILITY_PIXEL;
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_SHIFTS, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_STRIDES, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_MEMORY, vol, all);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES, mvis);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES, pvis);
                push_desc(&mut params, &mut param_keys, srv, 2, vol, mvis);
                push_desc(&mut params, &mut param_keys, srv, 3, vol, mvis);
                push_user_data(&mut params, &mut param_keys, MESH_MAX_UD, 0, mvis);
                push_user_data(&mut params, &mut param_keys, PS_MAX_UD, 0, pvis);
                D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS
            }
            // 2 = GlobalVs (legacy LARP_GLOBAL_GFX_RS=0 fallback, 60 dwords <= 64)
            _ => {
                let vvis = D3D12_SHADER_VISIBILITY_VERTEX;
                let pvis = D3D12_SHADER_VISIBILITY_PIXEL;
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_SHIFTS, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_STRIDES, vol, all);
                push_desc(&mut params, &mut param_keys, srv, larp_shader::emit::SLOT_MEMORY, vol, all);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES, vvis);
                push_table(&mut params, &mut ranges, &mut param_keys, larp_shader::emit::SLOT_TABLES, pvis);
                push_desc(&mut params, &mut param_keys, srv, 2, vol, vvis);
                push_desc(&mut params, &mut param_keys, srv, 3, vol, vvis);
                push_user_data(&mut params, &mut param_keys, VS_MAX_UD, 0, vvis);
                push_user_data(&mut params, &mut param_keys, PS_MAX_UD, 0, pvis);
                let mut f = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS
                    | D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS;
                if host.mesh_shaders() {
                    f |= D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS
                        | D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS;
                }
                f
            }
        };

        for (idx, &w) in larp_shader::emit::CANONICAL_SAMPLERS.iter().enumerate() {
            let s = larp_shader::emit::StaticSampler::from_canonical_words(w);
            push_static_sampler(&mut samplers, &mut sampler_keys, &s, idx as u32, GLOBAL_SAMPLER_SPACE, all);
        }
        if crate::legacy::is_active() {
            for idx in super::samplers::dedup_static_sampler_max_lod(&mut samplers) {
                if let Some(k) = sampler_keys.get_mut(idx) {
                    k.max_lod_bits = samplers[idx].MaxLOD.to_bits();
                }
            }
        }
        let (total_dw, stage_dw) = root_cost(&params);
        let desc_key = RootSigKey { flags: rs_flags.0, params: param_keys, samplers: sampler_keys };
        match root_signature(&host.device, &desc_key, &params, &samplers, rs_flags) {
            Ok(pair) => {
                let name = match kind {
                    0 => "GlobalCompute",
                    1 => "GlobalMesh",
                    3 => "GlobalGfx",
                    _ => "GlobalVs",
                };
                tracing::info!(
                    kind = name,
                    total_dwords = total_dw,
                    max_stage_dwords = stage_dw,
                    static_samplers = samplers.len(),
                    "pipeline: unified global root signature created (LARP_GLOBAL_ROOT_SIG=1)"
                );
                Some(pair)
            }
            Err(e) => {
                tracing::warn!(error = %e, kind, "pipeline: unified global root signature refused; falling back to bespoke");
                None
            }
        }
    };

    static GLOBAL_COMPUTE: OnceLock<Option<CachedRootSignature>> = OnceLock::new();
    static GLOBAL_MESH: OnceLock<Option<CachedRootSignature>> = OnceLock::new();
    static GLOBAL_VS: OnceLock<Option<CachedRootSignature>> = OnceLock::new();
    static GLOBAL_GFX: OnceLock<Option<CachedRootSignature>> = OnceLock::new();
    let (slot, kind) = if compute {
        (&GLOBAL_COMPUTE, 0u8)
    } else if use_global_gfx {
        (&GLOBAL_GFX, 3u8)
    } else if mesh {
        (&GLOBAL_MESH, 1u8)
    } else {
        (&GLOBAL_VS, 2u8)
    };
    let cached = slot
        .get_or_init(|| {
            let made = make_global(kind).map(|(r, b)| CachedRootSignature(r, b));
            if let Some(ref c) = made {
                use windows::core::Interface;
                GLOBAL_ROOT_RAWS[kind as usize].store(c.0.as_raw() as usize, std::sync::atomic::Ordering::Relaxed);
            }
            made
        })
        .as_ref()?;
    Some((cached.0.clone(), cached.1.clone(), bindings, super::samplers::canonical_places()))
}

/// Fast lock-free check whether `raw` is one of the `'static` global root
/// signatures (`GLOBAL_COMPUTE`, `GLOBAL_MESH`, `GLOBAL_VS`, `GLOBAL_GFX`). Those
/// live for the process lifetime so `HostList::keep(&p.root)` can be skipped safely.
static GLOBAL_ROOT_RAWS: [std::sync::atomic::AtomicUsize; 4] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn is_global_root_raw(raw: usize) -> bool {
    raw != 0
        && (GLOBAL_ROOT_RAWS[0].load(std::sync::atomic::Ordering::Relaxed) == raw
            || GLOBAL_ROOT_RAWS[1].load(std::sync::atomic::Ordering::Relaxed) == raw
            || GLOBAL_ROOT_RAWS[2].load(std::sync::atomic::Ordering::Relaxed) == raw
            || GLOBAL_ROOT_RAWS[3].load(std::sync::atomic::Ordering::Relaxed) == raw)
}

fn push_sampler_data_srv(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    param_keys: &mut Vec<RootParamKey>,
    visibility: D3D12_SHADER_VISIBILITY,
) -> u32 {
    let param = params.len() as u32;
    let flags = D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE;
    param_keys.push(RootParamKey::Descriptor {
        param_type: D3D12_ROOT_PARAMETER_TYPE_SRV.0,
        shader_register: u32::from(SAMPLER_DATA_SLOT),
        register_space: SAMPLER_DATA_SPACE,
        flags: flags.0,
        visibility: visibility.0,
    });
    params.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: u32::from(SAMPLER_DATA_SLOT),
                RegisterSpace: SAMPLER_DATA_SPACE,
                Flags: flags,
            },
        },
        ShaderVisibility: visibility,
    });
    param
}

fn root_params_have_nvapi_collision(param_keys: &[RootParamKey]) -> bool {
    let reg = crate::nvapi::NVAPI_EXTN_REGISTER;
    let space = crate::nvapi::NVAPI_EXTN_SPACE;
    param_keys.iter().any(|k| match *k {
        RootParamKey::Descriptor {
            param_type,
            shader_register,
            register_space,
            ..
        } => {
            param_type == D3D12_ROOT_PARAMETER_TYPE_UAV.0
                && register_space == space
                && shader_register == reg
        }
        RootParamKey::Table {
            range_type,
            num_descriptors,
            base_register,
            register_space,
            ..
        } => {
            if range_type != D3D12_DESCRIPTOR_RANGE_TYPE_UAV.0 || register_space != space {
                return false;
            }
            if num_descriptors == u32::MAX {
                return reg >= base_register;
            }
            reg >= base_register && (reg - base_register) < num_descriptors
        }
        RootParamKey::Constants { .. } => false,
    })
}

fn push_nvapi_extn_table(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    ranges: &mut Vec<Box<D3D12_DESCRIPTOR_RANGE1>>,
    param_keys: &mut Vec<RootParamKey>,
    visibility: D3D12_SHADER_VISIBILITY,
) -> u32 {
    let param = params.len() as u32;
    let range_flags = D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: crate::nvapi::NVAPI_EXTN_REGISTER,
        RegisterSpace: crate::nvapi::NVAPI_EXTN_SPACE,
        Flags: range_flags,
        OffsetInDescriptorsFromTableStart: 0,
    }));
    let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().expect("pushed NVAPI range");
    param_keys.push(RootParamKey::Table {
        range_type: D3D12_DESCRIPTOR_RANGE_TYPE_UAV.0,
        num_descriptors: 1,
        base_register: crate::nvapi::NVAPI_EXTN_REGISTER,
        register_space: crate::nvapi::NVAPI_EXTN_SPACE,
        flags: range_flags.0,
        offset: 0,
        visibility: visibility.0,
    });
    params.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 1,
                pDescriptorRanges: range,
            },
        },
        ShaderVisibility: visibility,
    });
    param
}

fn push_user_data(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    param_keys: &mut Vec<RootParamKey>,
    dwords: u32,
    shader_register: u32,
    visibility: D3D12_SHADER_VISIBILITY,
) {
    param_keys.push(RootParamKey::Constants {
        shader_register,
        register_space: USER_DATA_SPACE,
        num_values: dwords,
        visibility: visibility.0,
    });
    params.push(D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: USER_DATA_SPACE,
                Num32BitValues: dwords,
            },
        },
        ShaderVisibility: visibility,
    });
}

fn hoist_user_data(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    param_keys: &mut Vec<RootParamKey>,
    stages: &[(u32, u32, D3D12_SHADER_VISIBILITY)],
) -> Vec<Option<(u32, u32)>> {
    stages
        .iter()
        .map(|&(dwords, shader_register, visibility)| {
            (dwords > 0).then(|| {
                let at = params.len() as u32;
                push_user_data(params, param_keys, dwords, shader_register, visibility);
                (at, dwords)
            })
        })
        .collect()
}

fn constants_first_with(is_amd: bool, env_override: Option<&str>) -> bool {
    match env_override.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => is_amd,
    }
}

fn constants_first(is_amd: bool) -> bool {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    let ov = ENV.get_or_init(|| std::env::var("LARP_ROOT_CONSTANTS_FIRST").ok());
    constants_first_with(is_amd, ov.as_deref())
}

const ROOT_DWORD_BUDGET: u32 = 13;

fn root_cost(params: &[D3D12_ROOT_PARAMETER1]) -> (u32, u32) {
    let mut total = 0u32;
    let mut all = 0u32;
    let mut vs = 0u32;
    let mut ms = 0u32;
    let mut ps = 0u32;
    for p in params {
        // SAFETY: `ParameterType` selects the active union field.
        let cost = unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => p.Anonymous.Constants.Num32BitValues,
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
                _ => 2,
            }
        };
        total += cost;
        match p.ShaderVisibility {
            D3D12_SHADER_VISIBILITY_ALL => all += cost,
            D3D12_SHADER_VISIBILITY_VERTEX => vs += cost,
            D3D12_SHADER_VISIBILITY_MESH => ms += cost,
            D3D12_SHADER_VISIBILITY_PIXEL => ps += cost,
            _ => {}
        }
    }
    (total, all + vs.max(ms).max(ps))
}

fn note_root_cost(params: &[D3D12_ROOT_PARAMETER1]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
    let (total, most) = root_cost(params);
    if most > ROOT_DWORD_BUDGET {
        let over = OVER_BUDGET.fetch_add(1, Ordering::Relaxed) + 1;
        if over <= 8 || over.is_power_of_two() {
            tracing::debug!(
                over,
                total_dwords = total,
                max_stage_dwords = most,
                budget = ROOT_DWORD_BUDGET,
                "root signature exceeds AMD user-data SGPR budget"
            );
        }
    }
}

const PSO_E_OUTOFMEMORY: u32 = 0x8007_000E;
const MIN_COMMIT_HEADROOM: u64 = 512 << 20;

/// Whether a Tier-A `MeshCorner` graphics PSO creation failure may fall back to
/// Tier-B `ExpandedCs` (`GH #40`/`#41`: GTX 1080 driver `560.94` catches an internal
/// `nvgpucomp64.dll+0xde3095` AV and returns `0x8007000E` on 35 shader pairs with
/// ~9 GB commit free; `seh_guard.c` returns `E_FAIL`). Excludes device-removed codes
/// and genuine low-commit OOM.
fn corner_pso_error_allows_tier_b(
    hr: u32,
    passed_over: bool,
    cached_only: bool,
    device_ok: bool,
    commit_headroom_bytes: Option<u64>,
) -> bool {
    const E_FAIL: u32 = 0x8000_4005;
    const E_INVALIDARG: u32 = 0x8007_0057;
    !passed_over
        && !cached_only
        && device_ok
        && matches!(hr, PSO_E_OUTOFMEMORY | E_FAIL | E_INVALIDARG)
        && commit_headroom_bytes.is_none_or(|free| free >= MIN_COMMIT_HEADROOM)
}

/// Whether a Tier-B pull-VS `E_OUTOFMEMORY` failure should be quarantined in
/// `warm-bad.txt` (Pascal `560.94` catches an internal `nvgpucomp64.dll+0xde3095`
/// AV and returns `0x8007000E` even with healthy commit headroom). Fails safe
/// when commit headroom cannot be verified (`None`), when the device is removed,
/// or when `LARP_TIER_B_OOM_QUARANTINE=0`.
fn tier_b_oom_should_quarantine(
    hr: u32,
    passed_over: bool,
    cached_only: bool,
    device_ok: bool,
    commit_headroom_bytes: Option<u64>,
    quarantine_enabled: bool,
) -> bool {
    quarantine_enabled
        && !passed_over
        && !cached_only
        && device_ok
        && hr == PSO_E_OUTOFMEMORY
        && commit_headroom_bytes.is_some_and(|free| free >= MIN_COMMIT_HEADROOM)
}

static DUMP_BAD_PSO_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
const BAD_PSO_DUMP_CAP: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BadPsoKey {
    kind: String,
    first_hash: String,
    ps_hash: String,
    hr: u32,
}

struct BadPsoDump<'a> {
    kind: &'a str,
    hr: u32,
    first_hash: &'a str,
    ps_hash: &'a str,
    vs_dxil: &'a [u8],
    ps_dxil: &'a [u8],
    depth_bounds: bool,
    sample_mask: u32,
    samples: DXGI_SAMPLE_DESC,
    depth_format: DXGI_FORMAT,
    targets: D3D12_RT_FORMAT_ARRAY,
    blend: &'a D3D12_BLEND_DESC,
    depth: &'a D3D12_DEPTH_STENCIL_DESC,
    raster: &'a D3D12_RASTERIZER_DESC,
    flags: D3D12_PIPELINE_STATE_FLAGS,
}

fn parse_dump_bad_pso_dir(val: Option<&std::ffi::OsStr>) -> Option<std::path::PathBuf> {
    let val = val?;
    if val.is_empty() {
        return None;
    }
    if let Some(s) = val.to_str() {
        let t = s.trim();
        if t.is_empty() || t == "0" || t.eq_ignore_ascii_case("off") {
            return None;
        }
        return Some(std::path::PathBuf::from(t));
    }
    Some(std::path::PathBuf::from(val))
}

fn dump_bad_pso_dir() -> Option<&'static std::path::Path> {
    DUMP_BAD_PSO_DIR
        .get_or_init(|| parse_dump_bad_pso_dir(std::env::var_os("LARP_DUMP_BAD_PSO").as_deref()))
        .as_deref()
}

/// Extract the `SFI0` u64 shader feature flags from a DXBC/DXIL container.
fn parse_dxbc_sfi0(bytes: &[u8]) -> Option<u64> {
    if bytes.len() < 32 || &bytes[0..4] != b"DXBC" {
        return None;
    }
    let part_count = u32::from_le_bytes(bytes[28..32].try_into().ok()?) as usize;
    let table_end = 32usize.checked_add(part_count.checked_mul(4)?)?;
    if table_end > bytes.len() {
        return None;
    }
    for i in 0..part_count {
        let entry = 32 + i * 4;
        let off = u32::from_le_bytes(bytes[entry..entry + 4].try_into().ok()?) as usize;
        let header_end = off.checked_add(8)?;
        if header_end > bytes.len() {
            continue;
        }
        if &bytes[off..off + 4] == b"SFI0" {
            let size = u32::from_le_bytes(bytes[off + 4..header_end].try_into().ok()?) as usize;
            let payload_end = header_end.checked_add(size)?;
            if size < 8 || payload_end > bytes.len() {
                return None;
            }
            return Some(u64::from_le_bytes(
                bytes[header_end..header_end + 8].try_into().ok()?,
            ));
        }
    }
    None
}

fn sanitize_dump_token(s: &str) -> String {
    if s.is_empty() {
        return "none".to_owned();
    }
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn fmt_opt_sfi0(v: Option<u64>) -> String {
    v.map_or_else(|| "none".to_owned(), |bits| format!("{bits:#018x}"))
}

fn dump_bad_pso_to(
    dir: &std::path::Path,
    seen: &mut std::collections::HashSet<BadPsoKey>,
    dump: &BadPsoDump<'_>,
) -> std::io::Result<Option<std::path::PathBuf>> {
    if seen.len() >= BAD_PSO_DUMP_CAP {
        return Ok(None);
    }
    let key = BadPsoKey {
        kind: dump.kind.to_owned(),
        first_hash: dump.first_hash.to_owned(),
        ps_hash: dump.ps_hash.to_owned(),
        hr: dump.hr,
    };
    if !seen.insert(key) {
        return Ok(None);
    }
    std::fs::create_dir_all(dir)?;
    let stem = format!(
        "{}_{}_{}",
        sanitize_dump_token(dump.kind),
        sanitize_dump_token(dump.first_hash),
        sanitize_dump_token(dump.ps_hash),
    );
    let vs_path = dir.join(format!("{stem}.vs.dxil"));
    std::fs::write(&vs_path, dump.vs_dxil)?;
    if !dump.ps_dxil.is_empty() {
        let ps_path = dir.join(format!("{stem}.ps.dxil"));
        std::fs::write(&ps_path, dump.ps_dxil)?;
    }
    let vs_sfi0 = parse_dxbc_sfi0(dump.vs_dxil);
    let ps_sfi0 = parse_dxbc_sfi0(dump.ps_dxil);
    let rt_count = (dump.targets.NumRenderTargets as usize).min(dump.targets.RTFormats.len());
    let targets = &dump.targets.RTFormats[..rt_count];
    let meta = format!(
        "kind={}\n\
         hr={:#010x}\n\
         first_hash={}\n\
         ps_hash={}\n\
         vs_len={}\n\
         ps_len={}\n\
         vs_sfi0={}\n\
         ps_sfi0={}\n\
         depth_bounds={}\n\
         sample_mask={:#x}\n\
         samples={:?}\n\
         depth_format={:?}\n\
         targets={:?}\n\
         blend={:?}\n\
         depth={:?}\n\
         raster={:?}\n\
         flags={:?}\n",
        dump.kind,
        dump.hr,
        dump.first_hash,
        dump.ps_hash,
        dump.vs_dxil.len(),
        dump.ps_dxil.len(),
        fmt_opt_sfi0(vs_sfi0),
        fmt_opt_sfi0(ps_sfi0),
        dump.depth_bounds,
        dump.sample_mask,
        dump.samples,
        dump.depth_format,
        targets,
        dump.blend,
        dump.depth,
        dump.raster,
        dump.flags,
    );
    let meta_path = dir.join(format!("{stem}.meta.txt"));
    std::fs::write(&meta_path, meta)?;
    Ok(Some(meta_path))
}

fn dump_bad_pso(dump: &BadPsoDump<'_>) {
    let Some(dir) = dump_bad_pso_dir() else {
        return;
    };
    static SEEN: OnceLock<std::sync::Mutex<std::collections::HashSet<BadPsoKey>>> =
        OnceLock::new();
    let seen = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let Ok(mut guard) = seen.lock() else {
        return;
    };
    let res = dump_bad_pso_to(dir, &mut guard, dump);
    drop(guard);
    match res {
        Ok(Some(meta_path)) => {
            let ps_sfi0 = parse_dxbc_sfi0(dump.ps_dxil);
            tracing::info!(
                path = %meta_path.display(),
                kind = dump.kind,
                hr = format_args!("{:#010x}", dump.hr),
                first_hash = dump.first_hash,
                ps_hash = dump.ps_hash,
                ps_sfi0 = %fmt_opt_sfi0(ps_sfi0),
                "bad PSO dumped via LARP_DUMP_BAD_PSO"
            );
        }
        Ok(None) => {}
        Err(e) => {
            tracing::warn!(
                dir = %dir.display(),
                kind = dump.kind,
                hr = format_args!("{:#010x}", dump.hr),
                error = %e,
                "failed to dump bad PSO via LARP_DUMP_BAD_PSO"
            );
        }
    }
}

fn dump_bad_pso_from_desc(
    kind: &str,
    hr: u32,
    first_hash: &str,
    ps_hash: &str,
    vs_dxil: &[u8],
    ps_dxil: &[u8],
    depth_bounds: bool,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
) {
    if dump_bad_pso_dir().is_none() || super::blobs::passed_over() {
        return;
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: desc.RTVFormats,
        NumRenderTargets: desc.NumRenderTargets,
    };
    dump_bad_pso(&BadPsoDump {
        kind,
        hr,
        first_hash,
        ps_hash,
        vs_dxil,
        ps_dxil,
        depth_bounds,
        sample_mask: desc.SampleMask,
        samples: desc.SampleDesc,
        depth_format: desc.DSVFormat,
        targets,
        blend: &desc.BlendState,
        depth: &desc.DepthStencilState,
        raster: &desc.RasterizerState,
        flags: desc.Flags,
    });
}

#[cfg(test)]
mod graphics_state_tests {
    use super::*;
    use std::ffi::CString;

    fn legacy_describe(g: &GraphicsState, raster: D3D12_RASTERIZER_DESC, quad: bool, dynamic_bias: bool) -> String {
        let names: Vec<CString> = g
            .inputs
            .iter()
            .map(|e| unsafe { CStr::from_ptr(e.SemanticName.0.cast()) }.to_owned())
            .collect();
        let inputs: Vec<String> = g
            .inputs
            .iter()
            .zip(&names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex,
                    e.Format.0,
                    e.InputSlot,
                    e.AlignedByteOffset,
                    e.InputSlotClass.0,
                    e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if g.depth_bounds { " depth-bounds" } else { "" };
        let mut s = format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            g.blend,
            g.sample_mask,
            raster,
            g.depth,
            g.strip_cut.0,
            g.topology.0,
            g.targets,
            g.depth_format.0,
            g.samples
        );
        if quad {
            s.push_str(" quad mask");
        }
        if dynamic_bias {
            s.push_str(" dynamic depth bias");
        }
        s
    }

    #[test]
    fn with_described_raster_matches_legacy_format_bit_for_bit() {
        let mut g = GraphicsState::default();
        let pos = intern_semantic(c"POSITION");
        let uv = intern_semantic(c"TEXCOORD");
        let custom = intern_semantic(c"CUSTOM_ATTR_\"X\"");
        g.inputs = vec![
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(pos.as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 0,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(uv.as_ptr().cast()),
                SemanticIndex: 2,
                Format: DXGI_FORMAT_R16G16_FLOAT,
                InputSlot: 1,
                AlignedByteOffset: 12,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 1,
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(custom.as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                InputSlot: 0,
                AlignedByteOffset: 16,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
        ]
        .into_boxed_slice();
        g.depth_bounds = true;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.rasterizer.DepthBias = -50;
        g.rasterizer.SlopeScaledDepthBias = -1.5;

        for (quad, dynamic) in [(false, false), (true, false), (false, true), (true, true)] {
            let (raster, bias) = g.host_raster(dynamic);
            let expected = legacy_describe(&g, raster, quad, bias.is_some());
            let actual = g.with_described_raster(raster, quad, bias.is_some(), str::to_owned);
            assert_eq!(actual, expected, "mismatch for quad={quad} dynamic={dynamic}");
        }
        let empty = GraphicsState::default();
        assert_eq!(
            empty.with_described_raster(empty.rasterizer, false, false, str::to_owned),
            legacy_describe(&empty, empty.rasterizer, false, false)
        );
    }

    #[test]
    fn parse_mesh_conservative_handles_overrides_and_defaults() {
        assert_eq!(parse_mesh_conservative(None), None);
        assert_eq!(parse_mesh_conservative(Some("")), None);
        assert_eq!(parse_mesh_conservative(Some("  ")), None);
        assert_eq!(parse_mesh_conservative(Some("bogus")), None);
        for on in ["1", "on", "ON", "true", "yes", " true "] {
            assert_eq!(parse_mesh_conservative(Some(on)), Some(true), "{on}");
        }
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert_eq!(parse_mesh_conservative(Some(off)), Some(false), "{off}");
        }
    }

    #[test]
    fn the_cables_lose_conservative_raster_on_rdna3_alone() {
        const CABLE_UPPER: &str = "38AD582F523FD7CF";
        const LOCAL_SHADOW_UPPER: &str = "32C5E0E62380B489";
        const OTHER: &str = "8f690b0f5dbbce02";
        assert!(conservative_left_out(None, true, CABLE_MESH));
        assert!(conservative_left_out(None, true, CABLE_UPPER));
        assert!(conservative_left_out(None, true, CABLE_LOCAL_SHADOW_MESH));
        assert!(conservative_left_out(None, true, LOCAL_SHADOW_UPPER));
        assert!(!conservative_left_out(None, false, CABLE_MESH));
        assert!(!conservative_left_out(None, false, CABLE_LOCAL_SHADOW_MESH));
        assert!(!conservative_left_out(None, true, OTHER));
        for rdna3 in [false, true] {
            for mesh in [CABLE_MESH, CABLE_LOCAL_SHADOW_MESH, OTHER] {
                assert!(!conservative_left_out(Some(true), rdna3, mesh));
                assert!(conservative_left_out(Some(false), rdna3, mesh));
            }
        }
    }

    #[test]
    fn a_mesh_pipeline_without_conservative_raster_has_a_blob_of_its_own() {
        let mut g = GraphicsState::default();
        g.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
        g.rasterizer.DepthBias = 7;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        let asked = g.with_described_raster(g.rasterizer, false, false, str::to_owned);
        let blob_name = |state: &str| {
            super::super::blobs::name_root_places(
                "mesh triangles",
                b"root",
                b"",
                &[b"ms", b"ps"],
                state,
            )
        };

        let (kept, state, changed) = mesh_raster(g.rasterizer, asked.clone(), false);
        assert_eq!(kept.ConservativeRaster, D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON);
        assert_eq!((state, changed), (asked.clone(), false));

        let (off, state, changed) = mesh_raster(g.rasterizer, asked.clone(), true);
        assert!(changed);
        assert_eq!(off.ConservativeRaster, D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF);
        assert!(state.ends_with(" conservative off"), "{state}");
        assert_ne!(blob_name(&state), blob_name(&asked));
        let back = D3D12_RASTERIZER_DESC {
            ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON,
            ..off
        };
        assert_eq!(back, g.rasterizer);

        g.rasterizer.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF;
        let plain = g.with_described_raster(g.rasterizer, false, false, str::to_owned);
        let (same, state, changed) = mesh_raster(g.rasterizer, plain.clone(), true);
        assert_eq!((same, state, changed), (g.rasterizer, plain, false));
    }

    #[test]
    fn graphics_state_intern_deduplicates_identical_and_separates_distinct() {
        let mut a = GraphicsState::default();
        a.sample_mask = 0x1234_5678;
        a.rasterizer.SlopeScaledDepthBias = -2.25;
        let mut b = GraphicsState::default();
        b.sample_mask = 0x1234_5678;
        b.rasterizer.SlopeScaledDepthBias = -2.25;
        let mut c = GraphicsState::default();
        c.sample_mask = 0x1234_5678;
        c.rasterizer.SlopeScaledDepthBias = 2.25;

        let ia = a.intern();
        let ib = b.intern();
        let ic = c.intern();
        assert!(Arc::ptr_eq(&ia, &ib));
        assert!(!Arc::ptr_eq(&ia, &ic));
    }

    #[test]
    fn root_flags_deny_unused_stages() {
        let cs = root_flags(true, false, false, false, true);
        assert_eq!(
            cs,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
        );
        let ms_ps = root_flags(false, true, true, false, true);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_eq!(ms_ps & D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        let vs_ia = root_flags(false, false, true, true, true);
        assert_ne!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT, D3D12_ROOT_SIGNATURE_FLAG_NONE);
        assert_ne!(vs_ia & D3D12_ROOT_SIGNATURE_FLAG_DENY_GEOMETRY_SHADER_ROOT_ACCESS, D3D12_ROOT_SIGNATURE_FLAG_NONE);
    }

    #[test]
    fn zero_gs_rect_vs_table_is_sorted_and_checks_eligibility() {
        assert!(ZERO_GS_RECT_VS.windows(2).all(|w| w[0] < w[1]));
        let dxbc = |parts: &[([u8; 4], Vec<u8>)]| -> Vec<u8> {
            let header_len = 32 + 4 * parts.len();
            let mut offsets = Vec::with_capacity(parts.len());
            let mut body = Vec::new();
            for (fourcc, data) in parts {
                offsets.push((header_len + body.len()) as u32);
                body.extend_from_slice(fourcc);
                body.extend_from_slice(&(data.len() as u32).to_le_bytes());
                body.extend_from_slice(data);
            }
            let total = (header_len + body.len()) as u32;
            let mut out = Vec::with_capacity(total as usize);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&total.to_le_bytes());
            out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
            for off in offsets {
                out.extend_from_slice(&off.to_le_bytes());
            }
            out.extend_from_slice(&body);
            out
        };
        let sig = |elems: &[(&[u8], u32, u32, u8, u8)]| -> Vec<u8> {
            let base = 8u32;
            let strings_off = base + 32 * elems.len() as u32;
            let mut out = Vec::new();
            out.extend_from_slice(&(elems.len() as u32).to_le_bytes());
            out.extend_from_slice(&base.to_le_bytes());
            let mut sbuf = Vec::new();
            for (i, &(name, index, sys_val, mask, rw_mask)) in elems.iter().enumerate() {
                let name_at = strings_off + sbuf.len() as u32;
                sbuf.extend_from_slice(name);
                sbuf.push(0);
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&name_at.to_le_bytes());
                out.extend_from_slice(&index.to_le_bytes());
                out.extend_from_slice(&sys_val.to_le_bytes());
                out.extend_from_slice(&3u32.to_le_bytes());
                out.extend_from_slice(&(i as u32).to_le_bytes());
                out.push(mask);
                out.push(rw_mask);
                out.extend_from_slice(&[0u8; 2]);
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            out.extend_from_slice(&sbuf);
            out
        };
        let vs_tile = dxbc(&[
            (*b"ISG1", sig(&[(b"SV_VertexID", 0, 6, 1, 1), (b"SV_InstanceID", 0, 8, 1, 1)])),
            (*b"OSG1", sig(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)])),
        ]);
        let ps_uv = dxbc(&[(*b"ISG1", sig(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"TEXCOORD", 0, 0, 0x3, 0x3)]))]);
        let ps_prim = dxbc(&[(*b"ISG1", sig(&[(b"SV_Position", 0, 1, 0xf, 0xf), (b"SV_PrimitiveID", 0, 7, 1, 1)]))]);
        let vs_console = dxbc(&[
            (*b"ISG1", sig(&[(b"POSITION", 0, 0, 0xf, 0xf)])),
            (*b"OSG1", sig(&[(b"SV_Position", 0, 1, 0xf, 0xf)])),
        ]);
        assert!(zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_uv)));
        assert!(zero_gs_rect_eligible("e732a8b4bea4c0dd", false, &vs_tile, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", false, &vs_console, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("0000000000000000", false, &vs_tile, Some(&ps_uv)));
        assert!(!zero_gs_rect_eligible("e732a8b4bea4c0dd", true, &vs_tile, Some(&ps_prim)));
    }

    #[test]
    fn constants_first_defaults_to_amd_only() {
        assert!(constants_first_with(true, None));
        assert!(!constants_first_with(false, None));
        assert!(!constants_first_with(true, Some("0")));
        assert!(constants_first_with(false, Some("1")));
    }

    #[test]
    fn hoist_user_data_places_constants_at_slot_0_and_matches_param_keys() {
        let mut params = Vec::new();
        let mut keys = Vec::new();
        let slots = hoist_user_data(
            &mut params,
            &mut keys,
            &[
                (4, 0, D3D12_SHADER_VISIBILITY_MESH),
                (0, 0, D3D12_SHADER_VISIBILITY_VERTEX),
                (6, larp_shader::emit::PS_USER_DATA_REG, D3D12_SHADER_VISIBILITY_PIXEL),
            ],
        );
        assert_eq!(slots, vec![Some((0, 4)), None, Some((1, 6))]);
        assert_eq!(params.len(), 2);
        assert_eq!(keys.len(), 2);
        assert_eq!(params[0].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(params[1].ParameterType, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS);
        assert_eq!(
            keys[0],
            RootParamKey::Constants {
                shader_register: 0,
                register_space: USER_DATA_SPACE,
                num_values: 4,
                visibility: D3D12_SHADER_VISIBILITY_MESH.0,
            }
        );
        assert_eq!(
            keys[1],
            RootParamKey::Constants {
                shader_register: larp_shader::emit::PS_USER_DATA_REG,
                register_space: USER_DATA_SPACE,
                num_values: 6,
                visibility: D3D12_SHADER_VISIBILITY_PIXEL.0,
            }
        );
        assert_eq!(root_cost(&params), (10, 6));
    }

    #[test]
    fn table_plan_slot_and_named_inline_masks_and_hi_flag() {
        // every_slot = false: bitwise AND across min length
        let (bits, inline, hi) = compute_slot_and_named(false, &[0b1011, 0b1100], &[0b0111, 0b0101, 0b1111]);
        assert_eq!(bits, vec![0b0011, 0b0100]);
        assert_eq!(inline, [0b0011, 0b0100, 0, 0]);
        assert!(!hi);

        // every_slot = true: equals named_bits, sets hi when word >= 4 has bits
        let named = vec![0xAA, 0, 0, 0x55, 1u64 << 3];
        let (bits, inline, hi) = compute_slot_and_named(true, &[], &named);
        assert_eq!(bits, named);
        assert_eq!(inline, [0xAA, 0, 0, 0x55]);
        assert!(hi);

        // word >= 4 all zero -> hi = false
        let (bits, inline, hi) = compute_slot_and_named(false, &[1, 0, 0, 0, 0b10], &[1, 0, 0, 0, 0b01]);
        assert_eq!(bits, vec![1, 0, 0, 0, 0]);
        assert_eq!(inline, [1, 0, 0, 0]);
        assert!(!hi);
    }

    #[test]
    fn cached_blake3_right_subtrees_match_plain_hash_at_all_boundaries() {
        let hash = "0123456789abcdef";
        let long = "s".repeat(1100);
        let name_sets: [&[(&str, &str)]; 6] = [
            &[],
            &[("compute", hash)],
            &[("vertex", hash), ("pixel", hash)],
            &[("mesh", hash), ("amplification", hash), ("pixel", hash)],
            &[(&long[..1008], hash)],
            &[(&long, hash)],
        ];
        let lengths = [
            0, 1, 950, 981, 982, 1001, 1023, 1024, 1025, 2000, 2047, 2048, 2049, 3071, 3072, 4095, 4096, 4097,
            5000, 8192, 9001,
        ];
        for len in lengths {
            let text: String = (0..len).map(|i| char::from(b'!' + (i * 7 % 90) as u8)).collect();
            let gs = GraphicsState::default();
            let _ = gs.described.set(text.clone().into_boxed_str());
            for names in name_sets.iter().chain(&name_sets) {
                let mut plain = blake3::Hasher::new();
                for &(stage, h) in *names {
                    plain.update(stage.as_bytes());
                    plain.update(h.as_bytes());
                }
                plain.update(text.as_bytes());
                assert_eq!(
                    gs.key_hash_with_shaders(names.iter().copied()),
                    plain.finalize(),
                    "len={len}, names={names:?}"
                );
            }
        }
    }

    #[test]
    fn clancy_d16_depth_bias_scales_only_console_d16_formats() {
        let mut d16 = GraphicsState::default();
        d16.rasterizer.DepthBias = 3;
        d16.depth_d16 = true;
        assert_eq!(d16.host_depth_bias(), 3 * 256);
        assert_eq!(d16.host_changes(), " d16 bias x256");

        let mut d32 = GraphicsState::default();
        d32.rasterizer.DepthBias = 3;
        d32.depth_d16 = false;
        assert_eq!(d32.host_depth_bias(), 3);
        assert_eq!(d32.host_changes(), "");

        // Saturates cleanly on extreme bias values.
        let mut extreme = GraphicsState::default();
        extreme.rasterizer.DepthBias = i32::MAX;
        extreme.depth_d16 = true;
        assert_eq!(extreme.host_depth_bias(), i32::MAX);
    }

    #[test]
    fn alpha_blend_pipeline_distinguishes_non_additive_from_additive_and_opaque() {
        use windows::core::BOOL;

        let opaque = GraphicsState::default();
        assert!(!is_alpha_blend_pipeline(&opaque));

        let mut depth_writing = GraphicsState::default();
        depth_writing.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        depth_writing.blend.RenderTarget[0].BlendEnable = BOOL(1);
        depth_writing.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        depth_writing.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        depth_writing.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        assert!(!is_alpha_blend_pipeline(&depth_writing));

        let mut additive = GraphicsState::default();
        additive.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        additive.blend.RenderTarget[0].BlendEnable = BOOL(1);
        additive.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
        additive.blend.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
        additive.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        assert!(!is_alpha_blend_pipeline(&additive));

        let mut alpha = GraphicsState::default();
        alpha.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        alpha.blend.RenderTarget[0].BlendEnable = BOOL(1);
        alpha.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        alpha.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        alpha.blend.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        assert!(is_alpha_blend_pipeline(&alpha));
    }

    fn test_dxil_container(
        kind: u16,
        symtab_names: &[&[u8]],
        include_symtab: bool,
        inject_define_abbrev: bool,
        osg_sys_vals: Option<&[u32]>,
    ) -> Vec<u8> {
        struct Writer {
            bytes: Vec<u8>,
            cur: u64,
            bits: u32,
            stack: Vec<(u32, usize)>,
        }
        impl Writer {
            fn new() -> Self {
                Self { bytes: vec![0x42, 0x43, 0xC0, 0xDE], cur: 0, bits: 0, stack: Vec::new() }
            }
            fn width(&self) -> u32 { self.stack.last().map_or(2, |s| s.0) }
            fn emit(&mut self, v: u64, n: u32) {
                self.cur |= v << self.bits;
                self.bits += n;
                while self.bits >= 32 {
                    self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
                    self.cur >>= 32;
                    self.bits -= 32;
                }
            }
            fn vbr(&mut self, mut v: u64, w: u32) {
                let hi = 1u64 << (w - 1);
                while v >= hi {
                    self.emit((v & (hi - 1)) | hi, w);
                    v >>= w - 1;
                }
                self.emit(v, w);
            }
            fn align(&mut self) {
                if self.bits > 0 {
                    self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
                    self.cur = 0;
                    self.bits = 0;
                }
            }
            fn enter(&mut self, id: u64, w: u32) {
                self.emit(1, self.width());
                self.vbr(id, 8);
                self.vbr(u64::from(w), 4);
                self.align();
                self.bytes.extend_from_slice(&0u32.to_le_bytes());
                self.stack.push((w, self.bytes.len()));
            }
            fn exit(&mut self) {
                self.emit(0, self.width());
                self.align();
                let (_, start) = self.stack.pop().unwrap();
                let words = ((self.bytes.len() - start) / 4) as u32;
                self.bytes[start - 4..start].copy_from_slice(&words.to_le_bytes());
            }
            fn record_bytes(&mut self, code: u64, prefix: &[u64], raw: &[u8]) {
                self.emit(3, self.width());
                self.vbr(code, 6);
                self.vbr((prefix.len() + raw.len()) as u64, 6);
                for &o in prefix {
                    self.vbr(o, 6);
                }
                for &b in raw {
                    self.vbr(u64::from(b), 6);
                }
            }
        }

        let mut w = Writer::new();
        w.enter(8, 3);
        if inject_define_abbrev {
            // Emit DEFINE_ABBREV (abbrev id 2) to simulate dxc-abbreviated bitcode.
            w.emit(2, w.width());
            w.vbr(1, 5);
            w.emit(1, 1);
            w.vbr(1, 8);
        }
        // Dummy FUNCTION_BLOCK (id 12) skipped via len_words.
        w.enter(12, 4);
        w.emit(0, 4);
        w.exit();
        if include_symtab {
            w.enter(14, 4);
            for (i, name) in symtab_names.iter().enumerate() {
                w.record_bytes(1, &[i as u64], name);
            }
            w.exit();
        }
        w.exit();
        let bc = w.bytes;

        let mut dxil_part = Vec::with_capacity(24 + bc.len());
        let version = (u32::from(kind) << 16) | 0x0066;
        let total_size = 24 + bc.len();
        dxil_part.extend_from_slice(&version.to_le_bytes());
        dxil_part.extend_from_slice(&((total_size / 4) as u32).to_le_bytes());
        dxil_part.extend_from_slice(b"DXIL");
        dxil_part.extend_from_slice(&0x0001_0006u32.to_le_bytes());
        dxil_part.extend_from_slice(&16u32.to_le_bytes());
        dxil_part.extend_from_slice(&(bc.len() as u32).to_le_bytes());
        dxil_part.extend_from_slice(&bc);

        let mut parts: Vec<([u8; 4], Vec<u8>)> = vec![(*b"DXIL", dxil_part)];
        if let Some(sys_vals) = osg_sys_vals {
            let mut osg = Vec::new();
            let count = sys_vals.len() as u32;
            osg.extend_from_slice(&count.to_le_bytes());
            osg.extend_from_slice(&8u32.to_le_bytes());
            let name_off = (8 + sys_vals.len() * 32) as u32;
            for &sv in sys_vals {
                let mut entry = [0u8; 32];
                entry[4..8].copy_from_slice(&name_off.to_le_bytes());
                entry[12..16].copy_from_slice(&sv.to_le_bytes());
                osg.extend_from_slice(&entry);
            }
            osg.extend_from_slice(b"SV_Target\0");
            parts.push((*b"OSG1", osg));
        }

        let header_size = 32 + 4 * parts.len();
        let mut out = vec![0u8; header_size];
        out[0..4].copy_from_slice(b"DXBC");
        out[24..28].copy_from_slice(&1u32.to_le_bytes());
        out[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
        for (i, (fourcc, data)) in parts.iter().enumerate() {
            let off = out.len() as u32;
            let slot = 32 + i * 4;
            out[slot..slot + 4].copy_from_slice(&off.to_le_bytes());
            out.extend_from_slice(fourcc);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        let total_len = out.len() as u32;
        out[24..28].copy_from_slice(&total_len.to_le_bytes());
        out
    }

    #[test]
    fn overwrite_flags_accept_opaque_unmasked_always_depth_and_no_discard_ps() {
        let ps_clean = test_dxil_container(0, &[b"main", b"dx.op.storeOutput.f32"], true, false, Some(&[0]));
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let depth_off = D3D12_DEPTH_STENCIL_DESC::default();
        assert_eq!(
            compute_overwrite_flags(&blend, &depth_off, false, Some(&ps_clean)),
            (0xF, false, false, true, true)
        );
        let depth_always = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
            ..Default::default()
        };
        assert_eq!(
            compute_overwrite_flags(&blend, &depth_always, false, Some(&ps_clean)),
            (0xF, false, false, true, true)
        );
    }

    #[test]
    fn overwrite_flags_reject_blend_logic_op_a2c_mask_depth_stencil_bounds_and_discard() {
        let ps_clean = test_dxil_container(0, &[b"main", b"dx.op.storeOutput.f32"], true, false, None);
        let ps_discard = test_dxil_container(0, &[b"main", b"dx.op.discard", b"dx.op.storeOutput.f32"], true, false, None);
        let ps_abbrev = test_dxil_container(0, &[b"main"], true, true, None);
        let ps_no_symtab = test_dxil_container(0, &[], false, false, None);
        let ps_coverage = test_dxil_container(0, &[b"main"], true, false, Some(&[14]));
        let vs_clean = test_dxil_container(1, &[b"main"], true, false, None);

        let mut base = D3D12_BLEND_DESC::default();
        base.RenderTarget[0].RenderTargetWriteMask = 0xF;
        let depth_off = D3D12_DEPTH_STENCIL_DESC::default();

        // Masked write.
        let mut masked = base;
        masked.RenderTarget[0].RenderTargetWriteMask = 0x7;
        assert_eq!(compute_overwrite_flags(&masked, &depth_off, false, Some(&ps_clean)).0, 0x7);

        // Blended / logic-op / alpha-to-coverage.
        let mut blended = base;
        blended.RenderTarget[0].BlendEnable = true.into();
        assert!(compute_overwrite_flags(&blended, &depth_off, false, Some(&ps_clean)).1);

        let mut logic = base;
        logic.RenderTarget[0].LogicOpEnable = true.into();
        assert!(compute_overwrite_flags(&logic, &depth_off, false, Some(&ps_clean)).2);

        let mut a2c = base;
        a2c.AlphaToCoverageEnable = true.into();
        assert!(!compute_overwrite_flags(&a2c, &depth_off, false, Some(&ps_clean)).4);

        // Depth test / stencil / depth bounds.
        let depth_less = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
            ..Default::default()
        };
        assert!(!compute_overwrite_flags(&base, &depth_less, false, Some(&ps_clean)).3);

        let stencil_on = D3D12_DEPTH_STENCIL_DESC {
            StencilEnable: true.into(),
            ..Default::default()
        };
        assert!(!compute_overwrite_flags(&base, &stencil_on, false, Some(&ps_clean)).3);
        assert!(!compute_overwrite_flags(&base, &depth_off, true, Some(&ps_clean)).3);

        // Discard, missing PS, malformed DEFINE_ABBREV, missing symtab, SV_Coverage, non-PS, malformed.
        assert!(!compute_overwrite_flags(&base, &depth_off, false, None).4);
        assert!(!compute_overwrite_flags(&base, &depth_off, false, Some(&ps_discard)).4);
        assert!(compute_overwrite_flags(&base, &depth_off, false, Some(&ps_abbrev)).4);
        assert!(!compute_overwrite_flags(&base, &depth_off, false, Some(&ps_no_symtab)).4);
        assert!(!compute_overwrite_flags(&base, &depth_off, false, Some(&ps_coverage)).4);
        assert!(!compute_overwrite_flags(&base, &depth_off, false, Some(&vs_clean)).4);
        assert!(!compute_overwrite_flags(&base, &depth_off, false, Some(b"not dxil")).4);
    }

    #[test]
    fn dxil_ps_no_discard_handles_define_abbrev_blockinfo_fnentry_and_real_dxc() {
        const CHAR6: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
        fn char6_code(b: u8) -> u64 {
            CHAR6.iter().position(|&c| c == b).unwrap() as u64
        }
        struct BcWriter {
            bytes: Vec<u8>,
            cur: u64,
            bits: u32,
            stack: Vec<(u32, usize)>,
        }
        impl BcWriter {
            fn new() -> Self {
                Self { bytes: b"\x42\x43\xC0\xDE".to_vec(), cur: 0, bits: 0, stack: Vec::new() }
            }
            fn width(&self) -> u32 {
                self.stack.last().map_or(2, |b| b.0)
            }
            fn emit(&mut self, v: u64, w: u32) {
                self.cur |= v << self.bits;
                self.bits += w;
                while self.bits >= 32 {
                    self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
                    self.cur >>= 32;
                    self.bits -= 32;
                }
            }
            fn vbr(&mut self, mut v: u64, w: u32) {
                let hi = 1u64 << (w - 1);
                while v >= hi {
                    self.emit((v & (hi - 1)) | hi, w);
                    v >>= w - 1;
                }
                self.emit(v, w);
            }
            fn align(&mut self) {
                if self.bits > 0 {
                    self.bytes.extend_from_slice(&(self.cur as u32).to_le_bytes());
                    self.cur = 0;
                    self.bits = 0;
                }
            }
            fn enter(&mut self, id: u64, w: u32) {
                self.emit(1, self.width());
                self.vbr(id, 8);
                self.vbr(u64::from(w), 4);
                self.align();
                self.bytes.extend_from_slice(&0u32.to_le_bytes());
                self.stack.push((w, self.bytes.len()));
            }
            fn exit(&mut self) {
                self.emit(0, self.width());
                self.align();
                let (_, start) = self.stack.pop().unwrap();
                let words = ((self.bytes.len() - start) / 4) as u32;
                self.bytes[start - 4..start].copy_from_slice(&words.to_le_bytes());
            }
            fn unabbrev(&mut self, code: u64, ops: &[u64]) {
                self.emit(3, self.width());
                self.vbr(code, 6);
                self.vbr(ops.len() as u64, 6);
                for &o in ops {
                    self.vbr(o, 6);
                }
            }
            fn define_abbrev_char6_entry(&mut self, code_lit: u64) {
                // [Lit(code_lit), VBR(8), Array, Char6]
                self.emit(2, self.width());
                self.vbr(4, 5);
                self.emit(1, 1);
                self.vbr(code_lit, 8);
                self.emit(0, 1);
                self.emit(2, 3);
                self.vbr(8, 5);
                self.emit(0, 1);
                self.emit(3, 3);
                self.emit(0, 1);
                self.emit(4, 3);
            }
            fn define_abbrev_blob_entry(&mut self, code_lit: u64) {
                // [Lit(code_lit), VBR(8), Blob]
                self.emit(2, self.width());
                self.vbr(3, 5);
                self.emit(1, 1);
                self.vbr(code_lit, 8);
                self.emit(0, 1);
                self.emit(2, 3);
                self.vbr(8, 5);
                self.emit(0, 1);
                self.emit(5, 3);
            }
            fn emit_char6_entry(&mut self, abbrev_id: u64, val_id: u64, name: &[u8]) {
                self.emit(abbrev_id, self.width());
                self.vbr(val_id, 8);
                self.vbr(name.len() as u64, 6);
                for &b in name {
                    self.emit(char6_code(b), 6);
                }
            }
            fn emit_blob_entry(&mut self, abbrev_id: u64, val_id: u64, name: &[u8]) {
                self.emit(abbrev_id, self.width());
                self.vbr(val_id, 8);
                self.vbr(name.len() as u64, 6);
                self.align();
                self.bytes.extend_from_slice(name);
                while !self.bytes.len().is_multiple_of(4) {
                    self.bytes.push(0);
                }
            }
        }
        fn wrap_ps_dxil(bc: Vec<u8>) -> Vec<u8> {
            let total_size = 24 + bc.len();
            let mut dxil_part = Vec::with_capacity(total_size);
            dxil_part.extend_from_slice(&0x0000_0066u32.to_le_bytes()); // Pixel SM 6.6
            dxil_part.extend_from_slice(&((total_size / 4) as u32).to_le_bytes());
            dxil_part.extend_from_slice(b"DXIL");
            dxil_part.extend_from_slice(&0x0001_0006u32.to_le_bytes());
            dxil_part.extend_from_slice(&16u32.to_le_bytes());
            dxil_part.extend_from_slice(&(bc.len() as u32).to_le_bytes());
            dxil_part.extend_from_slice(&bc);
            let mut out = vec![0u8; 36];
            out[0..4].copy_from_slice(b"DXBC");
            out[28..32].copy_from_slice(&1u32.to_le_bytes());
            out[32..36].copy_from_slice(&36u32.to_le_bytes());
            out.extend_from_slice(b"DXIL");
            out.extend_from_slice(&(dxil_part.len() as u32).to_le_bytes());
            out.extend_from_slice(&dxil_part);
            let total = out.len() as u32;
            out[24..28].copy_from_slice(&total.to_le_bytes());
            out
        }

        // 1. Unabbreviated `dx.op.discard.` prefix is rejected.
        let discard_prefix = test_dxil_container(0, &[b"main", b"dx.op.discard.f32"], true, false, None);
        assert!(!dxil_ps_no_discard(&discard_prefix));

        // 2. Local DEFINE_ABBREV with Array(Char6) for VST_CODE_ENTRY (clean vs discard).
        for (name, want) in [(b"dx.op.storeOutput.f32".as_slice(), true), (b"dx.op.discard".as_slice(), false)] {
            let mut w = BcWriter::new();
            w.enter(8, 3);
            w.enter(14, 4);
            w.define_abbrev_char6_entry(1);
            w.emit_char6_entry(4, 0, b"main");
            w.emit_char6_entry(4, 1, name);
            w.exit();
            w.exit();
            assert_eq!(dxil_ps_no_discard(&wrap_ps_dxil(w.bytes)), want);
        }

        // 3. BLOCKINFO_BLOCK (SETBID=14 + Char6 abbrev 4 + Blob abbrev 5) inside MODULE_BLOCK.
        for (name, use_blob, want) in [
            (b"dx.op.storeOutput.f32".as_slice(), false, true),
            (b"dx.op.discard".as_slice(), false, false),
            (b"dx.op.storeOutput.f32".as_slice(), true, true),
            (b"dx.op.discard.i1".as_slice(), true, false),
        ] {
            let mut w = BcWriter::new();
            w.enter(8, 3);
            w.enter(0, 3);
            w.unabbrev(1, &[14]); // SETBID VALUE_SYMTAB_BLOCK
            w.define_abbrev_char6_entry(1);
            w.define_abbrev_blob_entry(1);
            w.exit();
            // MODULE_BLOCK local DEFINE_ABBREV [Lit(1), Fixed(8)] and abbreviated MODULE_CODE_VERSION.
            w.emit(2, w.width());
            w.vbr(2, 5);
            w.emit(1, 1);
            w.vbr(1, 8);
            w.emit(0, 1);
            w.emit(1, 3);
            w.vbr(8, 5);
            w.emit(4, w.width());
            w.emit(1, 8);
            w.enter(14, 4);
            if use_blob {
                w.emit_blob_entry(5, 0, name);
            } else {
                w.emit_char6_entry(4, 0, name);
            }
            w.exit();
            w.exit();
            assert_eq!(dxil_ps_no_discard(&wrap_ps_dxil(w.bytes)), want);
        }

        // 4. VST_CODE_FNENTRY (code 3: [value_id, offset, ...name]) clean vs discard.
        for (name, want) in [(b"main".as_slice(), true), (b"dx.op.discard".as_slice(), false)] {
            let mut w = BcWriter::new();
            w.enter(8, 3);
            w.enter(14, 4);
            let mut ops = vec![0, 12];
            ops.extend(name.iter().map(|&b| u64::from(b)));
            w.unabbrev(3, &ops);
            w.exit();
            w.exit();
            assert_eq!(dxil_ps_no_discard(&wrap_ps_dxil(w.bytes)), want);
        }

        // 4b. Top-level BLOCKINFO_BLOCK + Array(Fixed(8)) + malformed DEFINE_ABBREV / unknown encoding.
        {
            let mut w = BcWriter::new();
            w.enter(0, 3);
            w.unabbrev(1, &[14]);
            // [Lit(1), VBR(8), Array, Fixed(8)]
            w.emit(2, w.width());
            w.vbr(4, 5);
            w.emit(1, 1);
            w.vbr(1, 8);
            w.emit(0, 1);
            w.emit(2, 3);
            w.vbr(8, 5);
            w.emit(0, 1);
            w.emit(3, 3);
            w.emit(0, 1);
            w.emit(1, 3);
            w.vbr(8, 5);
            w.exit();
            w.enter(8, 3);
            w.enter(14, 4);
            w.emit(4, w.width());
            w.vbr(0, 8);
            w.vbr(4, 6);
            for &b in b"main" {
                w.emit(u64::from(b), 8);
            }
            w.exit();
            w.exit();
            assert!(dxil_ps_no_discard(&wrap_ps_dxil(w.bytes)));

            let mut bad_enc = BcWriter::new();
            bad_enc.enter(8, 3);
            bad_enc.enter(14, 4);
            bad_enc.emit(2, bad_enc.width());
            bad_enc.vbr(1, 5);
            bad_enc.emit(0, 1);
            bad_enc.emit(6, 3); // invalid LLVM 3.7 encoding tag
            bad_enc.exit();
            bad_enc.exit();
            assert!(!dxil_ps_no_discard(&wrap_ps_dxil(bad_enc.bytes)));

            let mut bad_code = BcWriter::new();
            bad_code.enter(8, 3);
            bad_code.enter(14, 4);
            bad_code.unabbrev(9, &[0]); // unknown symtab record code
            bad_code.exit();
            bad_code.exit();
            assert!(!dxil_ps_no_discard(&wrap_ps_dxil(bad_code.bytes)));
        }

        // 5. Real dxc-compiled pixel `.dxil` fixtures (if present in fn2-p12-int/target/shader-replace).
        let replace_dir = std::path::Path::new(
            r"C:\projects\GTAVI CL\runs\worktrees\fn2-p12-int\target\shader-replace",
        );
        if replace_dir.is_dir() {
            let mut checked = 0usize;
            let mut clean = 0usize;
            let mut discarded = 0usize;
            for entry in std::fs::read_dir(replace_dir).unwrap() {
                let path = entry.unwrap().path();
                let Some(fname) = path.file_name().and_then(|n| n.to_str()) else { continue };
                if !fname.ends_with(".pixel.dxil") {
                    continue;
                }
                let bytes = std::fs::read(&path).unwrap();
                let ok = dxil_ps_no_discard(&bytes);
                checked += 1;
                if ok {
                    clean += 1;
                } else {
                    discarded += 1;
                }
                if fname == "6318f669e4f17d65.pixel.dxil" {
                    assert!(ok, "{fname} has no discard or SV_Coverage");
                } else if fname == "2d0cace65bc05bb2.pixel.dxil" {
                    assert!(!ok, "{fname} contains dx.op.discard");
                }
            }
            assert!(checked >= 4, "expected >=4 remaining pixel DXIL fixtures, got {checked}");
            assert!(
                clean >= 1 && discarded >= 1,
                "expected both clean and discard pixel DXILs, got clean={clean} discarded={discarded}"
            );
        }
    }

    #[test]
    fn compute_barrier_flags_match_expected_hashes_and_rtas() {
        assert_eq!(classify_compute_barriers("a1f6cdf8874960a9", false), (true, false, false));
        assert_eq!(classify_compute_barriers("A1F6CDF8874960A9", true), (true, false, false));
        assert_eq!(classify_compute_barriers("3592426e3e9142d8", false), (false, false, false));
        assert_eq!(classify_compute_barriers("3592426e3e9142d8", true), (false, true, false));
        assert_eq!(classify_compute_barriers("b58eb3ca6ee46427", false), (false, false, false));
        assert_eq!(classify_compute_barriers("b58eb3ca6ee46427", true), (false, false, true));
        assert_eq!(classify_compute_barriers("0000000000000000", true), (false, false, false));
    }

    #[test]
    fn shadow_pso_sharing_policy_gates_dynamic_and_exact_state() {
        let key32 = "0123456789abcdef0123456789abcdef";
        assert!(should_share_shadow_pso(key32, true, true, true, false));
        assert!(should_share_shadow_pso(key32, false, false, false, false));
        assert!(!should_share_shadow_pso(key32, false, true, false, false));
        assert!(!should_share_shadow_pso(key32, false, false, true, false));
        assert!(!should_share_shadow_pso("short", false, false, false, false));
        assert!(!should_share_shadow_pso(key32, true, false, false, true));
        assert!(!should_share_shadow_pso(key32, false, false, false, true));
    }

    #[test]
    fn lean_stages_retry_schedule_and_fallback() {
        use LeanStages::{All, None as Normal, Pixel, Vertex};
        let max = larp_shader::emit::ROOT_DWORDS;
        for cost in [max - 1, max, max + 1, max + 2] {
            let over = cost > max;
            assert_eq!(Normal.retry(cost, true, &[true, true], |_| true), over.then_some(Vertex));
            assert_eq!(Normal.retry(cost, true, &[true, true], |i| i == 1), over.then_some(Pixel));
            assert_eq!(Normal.retry(cost, true, &[true, true], |_| false), None);
        }
        assert_eq!(Pixel.retry(max + 2, true, &[true, true], |i| i == 1), None);
        assert_eq!(Normal.retry(max + 2, false, &[true], |_| true), Some(All));
        assert_eq!(Normal.retry(max + 2, false, &[true, true], |_| true), Some(All));
        assert_eq!(Normal.retry(max + 2, true, &[false, true], |_| true), Some(Pixel));
        assert_eq!(Normal.retry(max + 2, true, &[false, false], |_| true), None);

        let chain = |cost: &dyn Fn(LeanStages) -> u32| {
            let mut lean = Normal;
            let mut out = vec![lean];
            while let Some(next) = lean.retry(cost(lean), true, &[true, true], |_| true) {
                lean = next;
                out.push(lean);
            }
            out
        };
        assert_eq!(chain(&|l| max + 2 - 2 * u32::from(l.of(0)) - 2 * u32::from(l.of(1))), [Normal, Vertex]);
        assert_eq!(chain(&|l| max + 3 - u32::from(l.of(0)) - 4 * u32::from(l.of(1))), [Normal, Vertex, Pixel]);
        assert_eq!(chain(&|l| max + 3 - 2 * u32::from(l.of(0)) - 2 * u32::from(l.of(1))), [Normal, Vertex, Pixel, All]);

        assert!(Vertex.can_fallback(false, 1, false, true));
        assert!(!Vertex.can_fallback(false, 0, false, true));
        assert!(!Vertex.can_fallback(false, 1, true, true));
        assert!(!Vertex.can_fallback(true, 1, false, true));
        assert!(!Pixel.can_fallback(false, 1, false, true));
        assert!(!All.can_fallback(false, 0, false, true));
    }

    #[test]
    fn mesh_link_gating_and_replaced_pixel_signature_wiring() {
        use larp_shader::HwStage;
        use larp_shader::emit::HostShader;

        assert!(should_link_mesh(true, false, false, false, false));
        assert!(!should_link_mesh(false, false, false, false, false));
        assert!(!should_link_mesh(true, true, false, false, false));
        assert!(!should_link_mesh(true, false, true, false, false));
        assert!(!should_link_mesh(true, false, false, true, false));
        assert!(!should_link_mesh(true, false, false, false, true));
        assert!(should_link_mesh_with_switch(true, false, false, false, false, false, true));
        assert!(!should_link_mesh_with_switch(true, false, false, false, false, true, true));
        assert!(!should_link_mesh_with_switch(true, false, false, false, false, false, false));

        // FirstBind unit checks (`W16A-10 #1`, `01-vodka 42d8d12`, driver 621.47 mitigation).
        assert_eq!(parse_first_bind_lock_mode(None), None);
        assert_eq!(parse_first_bind_lock_mode(Some("auto")), None);
        assert_eq!(parse_first_bind_lock_mode(Some("1")), Some(FirstBindMode::First));
        assert_eq!(parse_first_bind_lock_mode(Some("first")), Some(FirstBindMode::First));
        assert_eq!(parse_first_bind_lock_mode(Some("striped")), Some(FirstBindMode::Striped));
        assert_eq!(parse_first_bind_lock_mode(Some("always")), Some(FirstBindMode::Always));
        assert_eq!(parse_first_bind_lock_mode(Some("global")), Some(FirstBindMode::Always));
        assert_eq!(parse_first_bind_lock_mode(Some("0")), Some(FirstBindMode::Off));
        assert_eq!(parse_first_bind_lock_mode(Some(" off ")), Some(FirstBindMode::Off));
        assert_eq!(auto_first_bind_mode(true, true), FirstBindMode::Striped);
        assert_eq!(auto_first_bind_mode(true, false), FirstBindMode::First);
        assert_eq!(auto_first_bind_mode(false, true), FirstBindMode::First);
        assert_eq!(auto_first_bind_mode(false, false), FirstBindMode::First);
        let used: std::collections::HashSet<usize> =
            (0..256usize).map(|i| first_bind_stripe(0x1_2340_0000 + i * 0x100)).collect();
        assert!(used.len() > FIRST_BIND_STRIPES / 2);
        let assert_serialized = |mode: FirstBindMode, already_bound: bool, keys: [usize; 4]| {
            let fb = FirstBind(std::sync::atomic::AtomicBool::new(already_bound));
            let inside = std::sync::atomic::AtomicUsize::new(0);
            let most = std::sync::atomic::AtomicUsize::new(0);
            let bar = std::sync::Barrier::new(4);
            let (fb_ref, inside_ref, most_ref, bar_ref) = (&fb, &inside, &most, &bar);
            std::thread::scope(|s| {
                for key in keys {
                    s.spawn(move || {
                        bar_ref.wait();
                        run_with_mode(mode, Some(&fb_ref.0), key, || {
                            let cur = inside_ref.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                            most_ref.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(2));
                            inside_ref.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                        });
                    });
                }
            });
            assert_eq!(most.load(std::sync::atomic::Ordering::SeqCst), 1, "{mode:?} already={already_bound}");
        };
        assert_serialized(FirstBindMode::First, false, [0x7ff0_1234_5670; 4]);
        assert_serialized(FirstBindMode::Striped, true, [0x7ff0_1234_5670; 4]);
        assert_serialized(
            FirstBindMode::Always,
            true,
            [0x1_0000_0000, 0x2_0000_0100, 0x3_0000_0200, 0x4_0000_0300],
        );
        // After a First-mode bind completes, subsequent binds bypass the stripe lock.
        let fb = FirstBind(std::sync::atomic::AtomicBool::new(true));
        let _held = FIRST_BIND_LOCKS[first_bind_stripe(0x7ff0_1234_5670)].lock().unwrap();
        assert_eq!(run_with_mode(FirstBindMode::First, Some(&fb.0), 0x7ff0_1234_5670, || 7), 7);
        drop(_held);

        // LARP_HIT_RECORD_ENDS (`02-larpcity 579e4a76b #1150`).
        assert!(parse_hit_record_ends(None));
        assert!(!parse_hit_record_ends(Some("0")));
        assert!(!parse_hit_record_ends(Some("off")));
        assert_eq!(super::FIRST_BIND_STRIPES, 256);
        assert!(super::first_bind_stripe(0x1234_5670) < 256);
        let stripes = super::sorted_stage_stripes(0x1000, &[]);
        assert_eq!(stripes.len(), 1);
        assert!(stripes[0] < 256);
        assert!(!super::take_transient_driver_refusal());
        super::TRANSIENT_DRIVER_REFUSAL.set(true);
        assert!(super::take_transient_driver_refusal());
        assert!(!super::take_transient_driver_refusal());
        let mk = |kind, slot, entry: u32, stride| larp_shader::UsedResource {
            kind,
            root: larp_shader::RootType::Table,
            table_offset_dwords: entry * 8,
            lower_bound: entry,
            stride,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let lookup = [
            mk(larp_shader::ResourceType::Srv, 2, 7, 64),
            mk(larp_shader::ResourceType::Srv, 2, 28, 116),
            mk(larp_shader::ResourceType::Srv, 2, 29, 68),
            mk(larp_shader::ResourceType::Uav, 2, 31, 64),
            mk(larp_shader::ResourceType::Srv, 3, 5, 64),
        ];
        assert_eq!(ended_entries(&lookup), vec![(2, 7), (3, 5)]);
        assert_eq!(ended_entries(&lookup[..2]), Vec::<(u8, u32)>::new());

        let make_host = |stage: HwStage, dxil: Vec<u8>| HostShader {
            stage,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            global_samplers_mask: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            user_data_reg: 0,
            packed_t252: false,
            direct_constants: Vec::new(),
            direct_manifest: None,
        };
        let make_translated = |stage: HwStage, replaced: bool| Translated {
            host: make_host(stage, Vec::new()),
            dxil: crate::memman::Spillable::empty(),
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced,
            link_mesh: stage == HwStage::Ms,
            reload: None,
            dxil_proved: std::sync::atomic::AtomicU8::new(0),
            dxil_evicted: std::sync::atomic::AtomicBool::new(false),
            last_used_s: std::sync::atomic::AtomicU32::new(0),
            store_provenance: None,
            has_bvh_resource: false,
            plan: OnceLock::new(),
        };

        let ms_t = make_translated(HwStage::Ms, false);
        let ms_container = b"dummy-ms-container";
        let repl_dxil = b"DXBC-replacement-ps-dxil";

        // 1. Depth-only (`NoPixel`): does not invoke `link_pixel`, feeds `None` to `link_mesh`.
        let depth_only = mesh_code_with(
            MeshPixelLink::NoPixel,
            ms_container,
            &ms_t,
            |_, _| panic!("depth-only mesh link must not translate a pixel stage"),
            |src, consumer| {
                assert_eq!(src, ms_container);
                assert_eq!(consumer, None);
                Ok(make_host(HwStage::Ms, b"linked-ms-depth".to_vec()))
            },
        )
        .expect("depth-only mesh link succeeds");
        assert_eq!(depth_only, MeshCode { mesh: b"linked-ms-depth".to_vec(), pixel: None });

        // 2. Replaced pixel DXIL (`ReplacedDxil`): retains replacement pixel bytecode (`pixel: None`)
        //    and passes its DXIL directly into `link_mesh` so `mesh_link::mesh` reads its `ISG1`.
        let mut seen_consumer = Vec::new();
        let replaced = mesh_code_with(
            MeshPixelLink::ReplacedDxil { ps_hash: "0123456789abcdef", dxil: repl_dxil },
            ms_container,
            &ms_t,
            |_, _| panic!("replaced pixel shader must not call linked_pixel"),
            |src, consumer| {
                assert_eq!(src, ms_container);
                seen_consumer = consumer.expect("replacement DXIL forwarded").to_vec();
                Ok(make_host(HwStage::Ms, b"linked-ms-repl".to_vec()))
            },
        )
        .expect("replaced pixel mesh link succeeds");
        assert_eq!(seen_consumer, repl_dxil);
        assert_eq!(replaced, MeshCode { mesh: b"linked-ms-repl".to_vec(), pixel: None });

        // 3. Key separation: depth-only vs replaced pixel DXIL vs alternate replacement DXIL bytes.
        let k_none = mesh_link_key("aaaa000011112222", MeshPixelLink::NoPixel);
        let k_r1 = mesh_link_key(
            "aaaa000011112222",
            MeshPixelLink::ReplacedDxil { ps_hash: "0123456789abcdef", dxil: repl_dxil },
        );
        let k_r2 = mesh_link_key(
            "aaaa000011112222",
            MeshPixelLink::ReplacedDxil { ps_hash: "0123456789abcdef", dxil: b"DXBC-replacement-ps-quad" },
        );
        assert_ne!(k_none, k_r1);
        assert_ne!(k_r1, k_r2);

        // 4. Contract drift rejection: changing root signature fields fails cleanly.
        let mut bad_host = make_host(HwStage::Ms, b"linked-ms-bad".to_vec());
        bad_host.root_cbvs.push(0);
        let err = mesh_code_with(
            MeshPixelLink::NoPixel,
            ms_container,
            &ms_t,
            |_, _| unreachable!(),
            |_, _| Ok(bad_host),
        )
        .unwrap_err();
        assert!(err.contains("host contract"), "unexpected error: {err}");

        // 5. NS3-9.3 atomic MS+PS compaction wiring:
        //    - ReplacedDxil with changed PS returns BOTH compacted MS and compacted PS.
        let compacted_repl = mesh_code_with_compactor(
            MeshPixelLink::ReplacedDxil { ps_hash: "0123456789abcdef", dxil: repl_dxil },
            ms_container,
            &ms_t,
            |_, _| panic!("replaced pixel must not call linked_pixel"),
            |_, _| Ok(make_host(HwStage::Ms, b"linked-ms-orig".to_vec())),
            |ms_in, ps_in| {
                assert_eq!(ms_in, b"linked-ms-orig");
                assert_eq!(ps_in, Some(repl_dxil.as_slice()));
                Ok((b"compacted-ms".to_vec(), Some(b"compacted-repl-ps".to_vec())))
            },
        )
        .expect("compacted replaced pair succeeds");
        assert_eq!(
            compacted_repl,
            MeshCode {
                mesh: b"compacted-ms".to_vec(),
                pixel: Some(b"compacted-repl-ps".to_vec()),
            }
        );

        //    - ReplacedDxil with unchanged PS retains `pixel: None` (zero unnecessary clone).
        let unchanged_repl = mesh_code_with_compactor(
            MeshPixelLink::ReplacedDxil { ps_hash: "0123456789abcdef", dxil: repl_dxil },
            ms_container,
            &ms_t,
            |_, _| panic!("replaced pixel must not call linked_pixel"),
            |_, _| Ok(make_host(HwStage::Ms, b"linked-ms-orig".to_vec())),
            |ms_in, ps_in| Ok((ms_in.to_vec(), ps_in.map(|p| p.to_vec()))),
        )
        .expect("unchanged replaced pair succeeds");
        assert_eq!(
            unchanged_repl,
            MeshCode {
                mesh: b"linked-ms-orig".to_vec(),
                pixel: None,
            }
        );

        //    - Compactor refusal fails closed to the uncompacted `(ms, pixel)` pair.
        let refused = mesh_code_with_compactor(
            MeshPixelLink::NoPixel,
            ms_container,
            &ms_t,
            |_, _| unreachable!(),
            |_, _| Ok(make_host(HwStage::Ms, b"linked-ms-fallback".to_vec())),
            |_, _| Err("simulated refusal".into()),
        )
        .expect("refusal fails closed");
        assert_eq!(
            refused,
            MeshCode {
                mesh: b"linked-ms-fallback".to_vec(),
                pixel: None,
            }
        );
    }

    #[test]
    fn peg7_compute_ff_reads_checks_all_rts_stencil_and_depth_bounds() {
        let rt_default = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: false.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            ..Default::default()
        };
        let rt_factor = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_BLEND_FACTOR,
            DestBlend: D3D12_BLEND_ZERO,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            ..Default::default()
        };
        let rt_inv_alpha = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_BLEND_FACTOR,
            ..Default::default()
        };
        let rt_disabled_factor = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: false.into(),
            SrcBlend: D3D12_BLEND_BLEND_FACTOR,
            ..rt_default
        };
        let depth_off = D3D12_DEPTH_STENCIL_DESC::default();
        let depth_stencil = D3D12_DEPTH_STENCIL_DESC { StencilEnable: true.into(), ..Default::default() };

        let blend_none = D3D12_BLEND_DESC { RenderTarget: [rt_default; 8], ..Default::default() };
        assert_eq!(compute_ff_reads(&blend_none, &depth_off, false), 0);
        assert_eq!(compute_ff_reads(&blend_none, &depth_stencil, false), FF_READ_STENCIL);
        assert_eq!(compute_ff_reads(&blend_none, &depth_off, true), FF_READ_DEPTH_BOUNDS);
        assert_eq!(
            compute_ff_reads(&blend_none, &depth_stencil, true),
            FF_READ_STENCIL | FF_READ_DEPTH_BOUNDS
        );

        // Disabled RT mentioning BLEND_FACTOR does not read the blend-factor register.
        let disabled = D3D12_BLEND_DESC { RenderTarget: [rt_disabled_factor; 8], ..Default::default() };
        assert_eq!(compute_ff_reads(&disabled, &depth_off, false), 0);

        // With IndependentBlendEnable = false, only RT0 matters (RT7 ignored).
        let mut shared = blend_none;
        shared.RenderTarget[7] = rt_factor;
        assert_eq!(compute_ff_reads(&shared, &depth_off, false), 0);

        // With IndependentBlendEnable = true, RT7 blend factor IS detected.
        let mut indep = shared;
        indep.IndependentBlendEnable = true.into();
        assert_eq!(compute_ff_reads(&indep, &depth_off, false), FF_READ_BLEND);

        // Alpha-only INV_BLEND_FACTOR on RT3 is detected too.
        let mut alpha_rt3 = blend_none;
        alpha_rt3.IndependentBlendEnable = true.into();
        alpha_rt3.RenderTarget[3] = rt_inv_alpha;
        assert_eq!(
            compute_ff_reads(&alpha_rt3, &depth_stencil, true),
            FF_READ_BLEND | FF_READ_STENCIL | FF_READ_DEPTH_BOUNDS
        );
    }

    #[test]
    fn dual_source_blending_disables_unused_independent_targets() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.blend.IndependentBlendEnable = true.into();
        for target in &mut g.blend.RenderTarget {
            target.BlendEnable = true.into();
        }
        assert_eq!(host_blend_for(&g.blend, &g.targets, false), g.blend);
        for (field, factor) in [
            (0, D3D12_BLEND_SRC1_COLOR),
            (1, D3D12_BLEND_INV_SRC1_COLOR),
            (2, D3D12_BLEND_SRC1_ALPHA),
            (3, D3D12_BLEND_INV_SRC1_ALPHA),
        ] {
            let mut blend = g.blend;
            let t = &mut blend.RenderTarget[0];
            match field {
                0 => t.SrcBlend = factor,
                1 => t.DestBlend = factor,
                2 => t.SrcBlendAlpha = factor,
                _ => t.DestBlendAlpha = factor,
            }
            let mut expected = blend;
            for target in &mut expected.RenderTarget[1..] {
                target.BlendEnable = false.into();
            }
            assert_eq!(host_blend_for(&blend, &g.targets, false), expected);
        }
        g.blend.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC1_COLOR;
        g.blend.RenderTarget[0].BlendEnable = false.into();
        assert_eq!(host_blend_for(&g.blend, &g.targets, false), g.blend);
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.IndependentBlendEnable = false.into();
        let mut expected_ind = g.blend;
        expected_ind.IndependentBlendEnable = true.into();
        expected_ind.RenderTarget = [g.blend.RenderTarget[0]; 8];
        for target in &mut expected_ind.RenderTarget[1..] {
            target.BlendEnable = false.into();
        }
        assert_eq!(host_blend_for(&g.blend, &g.targets, false), expected_ind);
        g.blend.IndependentBlendEnable = true.into();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let mut expected_mrt = g.blend;
        for target in &mut expected_mrt.RenderTarget[1..] {
            target.BlendEnable = false.into();
        }
        assert_eq!(host_blend_for(&g.blend, &g.targets, false), expected_mrt);
        // Dual-source on RT0 with integer RT1 must disable both RT1 and unused slots 2..=7.
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        assert_eq!(host_blend_for(&g.blend, &g.targets, false), expected_mrt);
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8_UINT;
        let mut expected_int = g.blend;
        expected_int.RenderTarget[0].BlendEnable = false.into();
        assert_eq!(host_blend_for(&g.blend, &g.targets, false), expected_int);
    }

    #[test]
    fn integer_rt_forces_blend_and_invalid_logic_op_off_for_all_dxgi_integer_formats() {
        let all_int_formats = [
            DXGI_FORMAT_R32G32B32A32_UINT,
            DXGI_FORMAT_R32G32B32A32_SINT,
            DXGI_FORMAT_R32G32B32_UINT,
            DXGI_FORMAT_R32G32B32_SINT,
            DXGI_FORMAT_R16G16B16A16_UINT,
            DXGI_FORMAT_R16G16B16A16_SINT,
            DXGI_FORMAT_R32G32_UINT,
            DXGI_FORMAT_R32G32_SINT,
            DXGI_FORMAT_R10G10B10A2_UINT,
            DXGI_FORMAT_R8G8B8A8_UINT,
            DXGI_FORMAT_R8G8B8A8_SINT,
            DXGI_FORMAT_R16G16_UINT,
            DXGI_FORMAT_R16G16_SINT,
            DXGI_FORMAT_R32_UINT,
            DXGI_FORMAT_R32_SINT,
            DXGI_FORMAT_R8G8_UINT,
            DXGI_FORMAT_R8G8_SINT,
            DXGI_FORMAT_R16_UINT,
            DXGI_FORMAT_R16_SINT,
            DXGI_FORMAT_R8_UINT,
            DXGI_FORMAT_R8_SINT,
        ];
        for fmt in all_int_formats {
            assert!(integer_format(fmt), "missing integer format {fmt:?}");
            let mut targets = D3D12_RT_FORMAT_ARRAY {
                NumRenderTargets: 1,
                ..Default::default()
            };
            targets.RTFormats[0] = fmt;

            // BlendEnable + LogicOpEnable both TRUE -> both forced FALSE.
            let mut blend = D3D12_BLEND_DESC::default();
            blend.RenderTarget[0].BlendEnable = true.into();
            blend.RenderTarget[0].LogicOpEnable = true.into();
            let out = host_blend_for(&blend, &targets, false);
            assert!(!out.RenderTarget[0].BlendEnable.as_bool(), "{fmt:?}");
            assert!(!out.RenderTarget[0].LogicOpEnable.as_bool(), "{fmt:?}");

            // IndependentBlendEnable + LogicOpEnable -> invalid in D3D12, forced FALSE.
            let mut ind_logic = D3D12_BLEND_DESC {
                IndependentBlendEnable: true.into(),
                ..Default::default()
            };
            ind_logic.RenderTarget[0].LogicOpEnable = true.into();
            let out = host_blend_for(&ind_logic, &targets, false);
            assert!(!out.RenderTarget[0].BlendEnable.as_bool(), "{fmt:?}");
            assert!(!out.RenderTarget[0].LogicOpEnable.as_bool(), "{fmt:?}");

            // Valid non-independent LogicOp with BlendEnable=FALSE stays intact.
            let mut valid_logic = D3D12_BLEND_DESC::default();
            valid_logic.RenderTarget[0].LogicOpEnable = true.into();
            let out = host_blend_for(&valid_logic, &targets, false);
            assert!(!out.RenderTarget[0].BlendEnable.as_bool(), "{fmt:?}");
            assert!(out.RenderTarget[0].LogicOpEnable.as_bool(), "{fmt:?}");
        }

        // Mixed MRT promotion (!per_target -> IndependentBlendEnable=true) clears LogicOpEnable.
        let mut targets = D3D12_RT_FORMAT_ARRAY {
            NumRenderTargets: 2,
            ..Default::default()
        };
        targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        targets.RTFormats[1] = DXGI_FORMAT_R8_UINT;
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].BlendEnable = true.into();
        blend.RenderTarget[0].LogicOpEnable = true.into();
        let out = host_blend_for(&blend, &targets, false);
        assert!(out.IndependentBlendEnable.as_bool());
        assert!(out.RenderTarget[0].BlendEnable.as_bool());
        assert!(!out.RenderTarget[0].LogicOpEnable.as_bool());
        assert!(!out.RenderTarget[1].BlendEnable.as_bool());
        assert!(!out.RenderTarget[1].LogicOpEnable.as_bool());
    }

    #[test]
    fn hostcaps_check_inspects_active_dxil_and_falls_back_on_replacements() {
        fn dxbc_with_sfi0(bits: u64) -> Vec<u8> {
            let part_offset = 0x20u32 + 4;
            let total = part_offset + 8 + 8;
            let mut out = Vec::with_capacity(total as usize);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&total.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&part_offset.to_le_bytes());
            out.extend_from_slice(b"SFI0");
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&bits.to_le_bytes());
            out
        }

        const SFI0_NATIVE_16BIT: u64 = 0x4_0000;
        let pascal = crate::hostcaps::Caps {
            shader_model: D3D_SHADER_MODEL_6_8.0,
            mesh: false,
            rt_tier: D3D12_RAYTRACING_TIER_1_0.0,
            barycentrics: false,
            stencil_ref: false,
            upload_heaps: false,
            heap_tier: 1,
            waves: (32, 32),
            int64: true,
            binding_tier3: true,
            wave_ops: true,
            typed_uav_loads: true,
            native_16bit: false,
            render_passes_tier: 0,
            work_graphs_tier: 0,
            max_1d_dispatch_size: 65_535,
            max_1d_dispatch_mesh_size: 65_535,
            ser_actually_reorders: false,
        };
        let full = crate::hostcaps::Caps { native_16bit: true, ..pascal.clone() };
        let half_dxil = dxbc_with_sfi0(SFI0_NATIVE_16BIT);
        let plain_dxil = dxbc_with_sfi0(0);

        // Empty slice (like cleared `.host.dxil` after `seal_dxil()`) reports no features.
        assert_eq!(missing_cap_action(&pascal, &[], true), MissingCapAction::Proceed);
        // Active replacement DXIL requiring SM 6.2 native 16-bit falls back when replaceable,
        // refuses when not replaceable, and proceeds on capable adapters or clean DXIL.
        assert!(matches!(
            missing_cap_action(&pascal, &half_dxil, true),
            MissingCapAction::Fallback(_)
        ));
        assert!(matches!(
            missing_cap_action(&pascal, &half_dxil, false),
            MissingCapAction::Refuse(_)
        ));
        assert_eq!(missing_cap_action(&full, &half_dxil, true), MissingCapAction::Proceed);
        assert_eq!(missing_cap_action(&pascal, &plain_dxil, true), MissingCapAction::Proceed);
    }

    #[test]
    fn corner_pso_error_allows_tier_b_filters_device_loss_and_oom() {
        const GB: u64 = 1 << 30;
        const E_OUTOFMEMORY: u32 = 0x8007_000E;
        const E_FAIL: u32 = 0x8000_4005;
        const E_INVALIDARG: u32 = 0x8007_0057;
        const DXGI_DEVICE_HUNG: u32 = 0x887A_0006;

        assert!(super::corner_pso_error_allows_tier_b(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            Some(9 * GB),
        ));
        assert!(super::corner_pso_error_allows_tier_b(E_FAIL, false, false, true, None));
        assert!(super::corner_pso_error_allows_tier_b(
            E_INVALIDARG,
            false,
            false,
            true,
            Some(GB),
        ));
        assert!(!super::corner_pso_error_allows_tier_b(
            DXGI_DEVICE_HUNG,
            false,
            false,
            true,
            Some(9 * GB),
        ));
        assert!(!super::corner_pso_error_allows_tier_b(
            E_OUTOFMEMORY,
            true,
            false,
            true,
            Some(9 * GB),
        ));
        assert!(!super::corner_pso_error_allows_tier_b(
            E_OUTOFMEMORY,
            false,
            true,
            true,
            Some(9 * GB),
        ));
        assert!(!super::corner_pso_error_allows_tier_b(
            E_OUTOFMEMORY,
            false,
            false,
            false,
            Some(9 * GB),
        ));
        assert!(!super::corner_pso_error_allows_tier_b(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            Some(128 << 20),
        ));
    }

    #[test]
    fn tier_b_oom_quarantine_predicate_checks_commit_device_and_kill_switch() {
        const E_OUTOFMEMORY: u32 = 0x8007_000E;
        const E_FAIL: u32 = 0x8000_4005;
        const E_INVALIDARG: u32 = 0x8007_0057;
        const DXGI_DEVICE_HUNG: u32 = 0x887A_0006;
        const GB: u64 = 1 << 30;
        assert!(super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            Some(9 * GB),
            true,
        ));
        assert!(super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            Some(super::MIN_COMMIT_HEADROOM),
            true,
        ));
        assert!(!super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            Some(super::MIN_COMMIT_HEADROOM - 1),
            true,
        ));
        assert!(!super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            None,
            true,
        ));
        assert!(!super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            false,
            true,
            Some(9 * GB),
            false,
        ));
        assert!(!super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            false,
            false,
            Some(9 * GB),
            true,
        ));
        assert!(!super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            true,
            false,
            true,
            Some(9 * GB),
            true,
        ));
        assert!(!super::tier_b_oom_should_quarantine(
            E_OUTOFMEMORY,
            false,
            true,
            true,
            Some(9 * GB),
            true,
        ));
        for hr in [E_FAIL, E_INVALIDARG, DXGI_DEVICE_HUNG] {
            assert!(!super::tier_b_oom_should_quarantine(
                hr,
                false,
                false,
                true,
                Some(9 * GB),
                true,
            ));
        }
    }

    #[test]
    fn w15d4_dxil_uses_srv_and_root_param_cost() {
        let dxbc_with_psv0 = |bindings: &[(u32, u32, u32, u32)]| -> Vec<u8> {
            let mut psv = Vec::new();
            psv.extend_from_slice(&48u32.to_le_bytes()); // PSVRuntimeInfo v2 size
            psv.extend_from_slice(&[0u8; 48]);
            psv.extend_from_slice(&(bindings.len() as u32).to_le_bytes());
            if !bindings.is_empty() {
                psv.extend_from_slice(&24u32.to_le_bytes());
                for &(kind, space, lo, hi) in bindings {
                    for w in [kind, space, lo, hi, 11, 0] {
                        psv.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            let part_offset = 0x20u32 + 4;
            let total = part_offset + 8 + psv.len() as u32;
            let mut out = Vec::with_capacity(total as usize);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&total.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&part_offset.to_le_bytes());
            out.extend_from_slice(b"PSV0");
            out.extend_from_slice(&(psv.len() as u32).to_le_bytes());
            out.extend_from_slice(&psv);
            out
        };

        let space4 = dxbc_with_psv0(&[(4, SAMPLER_DATA_SPACE, 0, 0)]);
        let space2 = dxbc_with_psv0(&[(4, 2, 0, 0)]);
        let space1 = dxbc_with_psv0(&[(4, ROOT_CBV_SPACE, 0, 0)]);
        let cbv_s4 = dxbc_with_psv0(&[(2, SAMPLER_DATA_SPACE, 0, 0)]);
        let empty = dxbc_with_psv0(&[]);
        assert!(dxil_uses_srv(&space4, SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT)));
        assert!(!dxil_uses_srv(&space2, SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT)));
        assert!(!dxil_uses_srv(&space1, SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT)));
        assert!(!dxil_uses_srv(&cbv_s4, SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT)));
        assert!(!dxil_uses_srv(&empty, SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT)));
        assert!(!dxil_uses_srv(&[], SAMPLER_DATA_SPACE, u32::from(SAMPLER_DATA_SLOT)));

        let mut params = Vec::new();
        let mut keys = Vec::new();
        assert_eq!(root_cost(&params), (0, 0));
        let idx = push_sampler_data_srv(&mut params, &mut keys, D3D12_SHADER_VISIBILITY_PIXEL);
        assert_eq!(idx, 0);
        assert_eq!(root_cost(&params), (2, 2));
        assert!(matches!(
            keys[0],
            RootParamKey::Descriptor {
                shader_register: 0,
                register_space: SAMPLER_DATA_SPACE,
                ..
            }
        ));
    }

    fn make_test_dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let header_size = 32 + parts.len() * 4;
        let mut out = vec![0u8; header_size];
        out[0..4].copy_from_slice(b"DXBC");
        out[20..22].copy_from_slice(&1u16.to_le_bytes());
        out[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
        for (i, (tag, payload)) in parts.iter().enumerate() {
            let off = out.len() as u32;
            out[32 + i * 4..36 + i * 4].copy_from_slice(&off.to_le_bytes());
            out.extend_from_slice(*tag);
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(payload);
        }
        let total = out.len() as u32;
        out[24..28].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn parse_dxbc_sfi0_handles_valid_missing_and_corrupt_inputs() {
        let bits = 0x0000_0000_0006_0001u64;
        let valid = make_test_dxbc(&[(b"ISG1", &[0u8; 4]), (b"SFI0", &bits.to_le_bytes())]);
        assert_eq!(parse_dxbc_sfi0(&valid), Some(bits));

        let missing = make_test_dxbc(&[(b"ISG1", &[0u8; 4]), (b"OSG1", &[0u8; 8])]);
        assert_eq!(parse_dxbc_sfi0(&missing), None);

        // Empty / non-DXBC / short header.
        assert_eq!(parse_dxbc_sfi0(&[]), None);
        assert_eq!(parse_dxbc_sfi0(b"NOT_DXBC_HEADER_12345678901234567890"), None);
        assert_eq!(parse_dxbc_sfi0(&valid[..20]), None);

        // Part table truncated.
        let mut bad_table = valid.clone();
        bad_table[28..32].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(parse_dxbc_sfi0(&bad_table), None);

        // SFI0 payload declared shorter than 8 bytes.
        let short_sfi0 = make_test_dxbc(&[(b"SFI0", &0u32.to_le_bytes())]);
        assert_eq!(parse_dxbc_sfi0(&short_sfi0), None);

        // SFI0 payload truncated past EOF.
        let mut eof_trunc = make_test_dxbc(&[(b"SFI0", &bits.to_le_bytes())]);
        eof_trunc.truncate(eof_trunc.len() - 1);
        assert_eq!(parse_dxbc_sfi0(&eof_trunc), None);

        // Out-of-bounds earlier part offset is skipped cleanly.
        let mut bad_first_off = make_test_dxbc(&[(b"ISG1", &[0u8; 4]), (b"SFI0", &bits.to_le_bytes())]);
        bad_first_off[32..36].copy_from_slice(&0xFFFF_0000u32.to_le_bytes());
        assert_eq!(parse_dxbc_sfi0(&bad_first_off), Some(bits));
    }

    #[test]
    fn parse_dump_bad_pso_dir_disables_empty_zero_and_off() {
        use std::ffi::OsStr;
        assert_eq!(parse_dump_bad_pso_dir(None), None);
        assert_eq!(parse_dump_bad_pso_dir(Some(OsStr::new(""))), None);
        assert_eq!(parse_dump_bad_pso_dir(Some(OsStr::new("   "))), None);
        assert_eq!(parse_dump_bad_pso_dir(Some(OsStr::new("0"))), None);
        assert_eq!(parse_dump_bad_pso_dir(Some(OsStr::new("off"))), None);
        assert_eq!(parse_dump_bad_pso_dir(Some(OsStr::new("OFF"))), None);
        assert_eq!(
            parse_dump_bad_pso_dir(Some(OsStr::new(r"C:\tmp\bad_pso"))),
            Some(std::path::PathBuf::from(r"C:\tmp\bad_pso"))
        );
    }

    #[test]
    fn dump_bad_pso_to_writes_files_and_deduplicates() {
        let dir = std::env::temp_dir().join(format!(
            "larp_bad_pso_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let vs = make_test_dxbc(&[(b"SFI0", &0x01u64.to_le_bytes())]);
        let ps = make_test_dxbc(&[(b"SFI0", &0x02_0000u64.to_le_bytes())]);
        let blend = D3D12_BLEND_DESC::default();
        let depth = D3D12_DEPTH_STENCIL_DESC::default();
        let raster = D3D12_RASTERIZER_DESC::default();
        let mut targets = D3D12_RT_FORMAT_ARRAY::default();
        targets.NumRenderTargets = 1;
        targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let dump = BadPsoDump {
            kind: "tier_b_vs",
            hr: 0x8007_000E,
            first_hash: "aaaa1111bbbb2222",
            ps_hash: "cccc3333dddd4444",
            vs_dxil: &vs,
            ps_dxil: &ps,
            depth_bounds: true,
            sample_mask: 0xffff_ffff,
            samples: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            depth_format: DXGI_FORMAT_D32_FLOAT,
            targets,
            blend: &blend,
            depth: &depth,
            raster: &raster,
            flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let mut seen = std::collections::HashSet::new();

        let first = dump_bad_pso_to(&dir, &mut seen, &dump).unwrap();
        assert!(first.is_some());
        let vs_path = dir.join("tier_b_vs_aaaa1111bbbb2222_cccc3333dddd4444.vs.dxil");
        let ps_path = dir.join("tier_b_vs_aaaa1111bbbb2222_cccc3333dddd4444.ps.dxil");
        let meta_path = dir.join("tier_b_vs_aaaa1111bbbb2222_cccc3333dddd4444.meta.txt");
        assert_eq!(std::fs::read(&vs_path).unwrap(), vs);
        assert_eq!(std::fs::read(&ps_path).unwrap(), ps);
        let meta = std::fs::read_to_string(&meta_path).unwrap();
        assert!(meta.contains("kind=tier_b_vs"));
        assert!(meta.contains("hr=0x8007000e"));
        assert!(meta.contains("vs_sfi0=0x0000000000000001"));
        assert!(meta.contains("ps_sfi0=0x0000000000020000"));
        assert!(meta.contains("depth_bounds=true"));
        assert!(meta.contains("sample_mask=0xffffffff"));

        // Duplicate (kind, first_hash, ps_hash, hr) is skipped.
        let dup = dump_bad_pso_to(&dir, &mut seen, &dump).unwrap();
        assert!(dup.is_none());

        // Empty PS skips writing .ps.dxil.
        let no_ps_dump = BadPsoDump {
            ps_hash: "none",
            ps_dxil: &[],
            ..dump
        };
        assert!(dump_bad_pso_to(&dir, &mut seen, &no_ps_dump).unwrap().is_some());
        assert!(dir.join("tier_b_vs_aaaa1111bbbb2222_none.vs.dxil").exists());
        assert!(!dir.join("tier_b_vs_aaaa1111bbbb2222_none.ps.dxil").exists());

        // Cap at BAD_PSO_DUMP_CAP stops further dumps.
        while seen.len() < BAD_PSO_DUMP_CAP {
            let idx = seen.len();
            let key = BadPsoKey {
                kind: "cap".to_owned(),
                first_hash: format!("{idx:016x}"),
                ps_hash: "none".to_owned(),
                hr: 0x8007_000E,
            };
            seen.insert(key);
        }
        let capped_dump = BadPsoDump {
            first_hash: "ffffffffffffffff",
            ps_hash: "none",
            ps_dxil: &[],
            ..dump
        };
        assert!(dump_bad_pso_to(&dir, &mut seen, &capped_dump).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_groups_scaling_matches_pack_ir_contract() {
        // factor == 1 (unpacked / `by == 0`) is rejected by `from_code` and stays an identity no-op.
        assert_eq!(PackedGroupsBinding::from_code(0, 3, 0), None);
        assert_eq!(PackedGroupsBinding::from_code(0, 3, 3), None);
        assert_eq!(PackedGroupsBinding::from_code(0, 3, 3 << 4), None);
        assert_eq!(
            scale_packed_dispatch(None, [65, 2, 3], 65_535, 65_535),
            ([65, 2, 3], PACKED_ONE)
        );

        // factor == 2 (`by == 1`, `axis == 0`, `apart == 0`).
        let p2 = PackedGroupsBinding::from_code(1, 5, 1).expect("valid 2x shape");
        assert_eq!((p2.param, p2.dword, p2.factor(), p2.axis, p2.apart), (1, 5, 2, 0, 0));
        for (gx, want_host) in [(1, 1), (2, 1), (3, 2), (65, 33)] {
            assert_eq!(
                scale_packed_dispatch(Some(p2), [gx, 1, 1], 65_535, 65_535),
                ([want_host, 1, 1], (1 << PACKED_GROUPS_COUNT_BITS) | gx)
            );
        }

        // factor == 4 (`by == 2`, `axis == 0`, `apart == 0`).
        let p4 = PackedGroupsBinding::from_code(2, 7, 2).expect("valid 4x shape");
        assert_eq!((p4.param, p4.dword, p4.factor(), p4.axis, p4.apart), (2, 7, 4, 0, 0));
        for (gx, want_host) in [(1, 1), (4, 1), (5, 2), (100, 25)] {
            assert_eq!(
                scale_packed_dispatch(Some(p4), [gx, 1, 1], 65_535, 65_535),
                ([want_host, 1, 1], (2 << PACKED_GROUPS_COUNT_BITS) | gx)
            );
        }

        // Strided spacing (`apart == 1`, `block == 2`, `chunk == 4`) matches `pack.rs`.
        let p2_s1 = PackedGroupsBinding::from_code(0, 0, 1 | (1 << 6)).expect("valid strided shape");
        assert_eq!(
            [1, 2, 3, 4, 5].map(|g| p2_s1.host_groups(g)),
            [1, 2, 2, 2, 3]
        );

        // Non-X axis (`axis == 1`) scales only Y and enforces `max_yz`.
        let p2_y = PackedGroupsBinding::from_code(0, 0, 1 | (1 << 4)).expect("valid Y-axis shape");
        assert_eq!(
            scale_packed_dispatch(Some(p2_y), [4, 65, 2], 65_535, 65_535),
            ([4, 33, 2], (1 << PACKED_GROUPS_COUNT_BITS) | 65)
        );
        assert_eq!(
            scale_packed_dispatch(Some(p2_y), [4, 200_000, 1], 1_000_000, 65_535),
            ([4, 200_000, 1], PACKED_ONE)
        );

        // Fail-closed guards: zero dim, `> PACKED_ONE`, or still above `max_x`.
        assert_eq!(scale_packed_dispatch(Some(p2), [0, 1, 1], 65_535, 65_535), ([0, 1, 1], PACKED_ONE));
        assert_eq!(
            scale_packed_dispatch(Some(p2), [PACKED_ONE + 1, 1, 1], u32::MAX, 65_535),
            ([PACKED_ONE + 1, 1, 1], PACKED_ONE)
        );
        assert_eq!(
            scale_packed_dispatch(Some(p2), [200_000, 1, 1], 65_535, 65_535),
            ([200_000, 1, 1], PACKED_ONE)
        );
    }

    #[test]
    fn s19_dxil_uses_nvapi_op98_and_u127_space99_root_budget() {
        let dxbc_with_psv0 = |bindings: &[(u32, u32, u32, u32, u32)]| -> Vec<u8> {
            let mut psv = Vec::new();
            psv.extend_from_slice(&48u32.to_le_bytes());
            psv.extend_from_slice(&[0u8; 48]);
            psv.extend_from_slice(&(bindings.len() as u32).to_le_bytes());
            if !bindings.is_empty() {
                psv.extend_from_slice(&24u32.to_le_bytes());
                for &(kind, space, lo, hi, dxil_kind) in bindings {
                    for w in [kind, space, lo, hi, dxil_kind, 0] {
                        psv.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            let part_offset = 0x20u32 + 4;
            let total = part_offset + 8 + psv.len() as u32;
            let mut out = Vec::with_capacity(total as usize);
            out.extend_from_slice(b"DXBC");
            out.extend_from_slice(&[0u8; 16]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&total.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&part_offset.to_le_bytes());
            out.extend_from_slice(b"PSV0");
            out.extend_from_slice(&(psv.len() as u32).to_le_bytes());
            out.extend_from_slice(&psv);
            out
        };

        let nvapi_ok = dxbc_with_psv0(&[(
            9,
            crate::nvapi::NVAPI_EXTN_SPACE,
            crate::nvapi::NVAPI_EXTN_REGISTER,
            crate::nvapi::NVAPI_EXTN_REGISTER,
            12,
        )]);
        let wrong_space = dxbc_with_psv0(&[(9, ROOT_CBV_SPACE, 127, 127, 12)]);
        let wrong_kind = dxbc_with_psv0(&[(7, crate::nvapi::NVAPI_EXTN_SPACE, 127, 127, 11)]);
        let wrong_reg = dxbc_with_psv0(&[(9, crate::nvapi::NVAPI_EXTN_SPACE, 126, 126, 12)]);
        assert!(dxil_uses_nvapi_op98(&nvapi_ok));
        assert!(!dxil_uses_nvapi_op98(&wrong_space));
        assert!(!dxil_uses_nvapi_op98(&wrong_kind));
        assert!(!dxil_uses_nvapi_op98(&wrong_reg));
        assert!(!dxil_uses_nvapi_op98(&[]));

        let mut params = Vec::new();
        let mut ranges = Vec::new();
        let mut keys = Vec::new();
        let _ = push_sampler_data_srv(&mut params, &mut keys, D3D12_SHADER_VISIBILITY_ALL);
        assert!(!root_params_have_nvapi_collision(&keys));
        let idx = push_nvapi_extn_table(&mut params, &mut ranges, &mut keys, D3D12_SHADER_VISIBILITY_ALL);
        assert_eq!(idx, 1);
        assert_eq!(root_cost(&params), (3, 3)); // 2 DW root SRV + 1 DW descriptor table
        assert!(root_params_have_nvapi_collision(&keys));
        assert!(matches!(
            keys[1],
            RootParamKey::Table {
                num_descriptors: 1,
                base_register: 127,
                register_space: 99,
                ..
            }
        ));
    }

    #[test]
    fn bnt110_stage_walks_listed_respects_host_no_rt_substitution() {
        let listed_hash = "6d7fe7745ab9c6d8";
        let unlisted_hash = "0000000000000001";
        let rtas = larp_shader::emit::sites::SLOT_RTAS;
        let mem = larp_shader::emit::SLOT_MEMORY;

        // Unlisted or replaced shaders never trigger `walks_listed`.
        assert!(!stage_walks_listed(unlisted_hash, false, &[], false, false));
        assert!(!stage_walks_listed(unlisted_hash, false, &[mem], true, true));
        assert!(!stage_walks_listed(listed_hash, true, &[], false, false));
        assert!(!stage_walks_listed(listed_hash, true, &[mem], true, true));

        // Normal DXR 1.1 path (`host_no_rt = false`): unchanged behavior.
        assert!(stage_walks_listed(listed_hash, false, &[], false, false));
        assert!(!stage_walks_listed(listed_hash, false, &[rtas], false, false));

        // `host_no_rt = true`: clean synthetic miss (no RTAS, no SLOT_MEMORY, no BvhNodes::Resource) clears.
        assert!(!stage_walks_listed(listed_hash, false, &[], true, false));
        // Failed substitution retaining `SLOT_MEMORY` or a `BvhNodes::Resource` walk MUST stay true.
        assert!(stage_walks_listed(listed_hash, false, &[mem], true, false));
        assert!(stage_walks_listed(listed_hash, false, &[], true, true));
        assert!(stage_walks_listed(listed_hash, false, &[mem], true, true));
        // Explicit RTAS binding still clears.
        assert!(!stage_walks_listed(listed_hash, false, &[rtas, mem], true, true));
    }

    #[test]
    fn bnt080_expanded_cs_plan_keeps_direct_promoted_table_entries() {
        use larp_shader::emit::{
            DirectConstant, HostShader, SLOT_DIRECT_BASE, SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS,
            UserData,
        };
        use larp_shader::{HwStage, ResourceType, RootType, UsedResource};

        let ms_t = Translated {
            host: HostShader {
                stage: HwStage::Ms,
                dxil: Vec::new(),
                user_data: vec![
                    UserData { index: 0, slot: 2, root: RootType::Table, dword: 0 },
                    UserData { index: 1, slot: 5, root: RootType::Other(USER_VIEW_BIAS), dword: 0 },
                ],
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                global_samplers_mask: 0,
                root_cbvs: Vec::new(),
                root_srvs: vec![SLOT_DIRECT_BASE],
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0, 0],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
                user_data_reg: 0,
                packed_t252: false,
                direct_constants: vec![DirectConstant {
                    root_slot: SLOT_DIRECT_BASE,
                    table_param: 2,
                    entry: 0,
                    end: 64,
                }],
                direct_manifest: None,
            },
            dxil: crate::memman::Spillable::empty(),
            used: vec![
                UsedResource {
                    kind: ResourceType::Cbv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 2,
                },
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 24,
                    lower_bound: 3,
                    stride: 16,
                    dwords: 8,
                    user_data: 0,
                    slot: 2,
                },
            ],
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            link_mesh: true,
            reload: None,
            dxil_proved: std::sync::atomic::AtomicU8::new(0),
            dxil_evicted: std::sync::atomic::AtomicBool::new(false),
            last_used_s: std::sync::atomic::AtomicU32::new(0),
            store_provenance: None,
            has_bvh_resource: false,
            plan: OnceLock::new(),
        };

        // Native MS plan drops entry 0 (promoted to SLOT_DIRECT_BASE) and lacks SLOT_TABLES/MEMORY.
        let ms_plan = Plan::of(&ms_t);
        assert!(!ms_plan.lists);
        assert!(!ms_plan.memory);
        assert_eq!(ms_plan.direct.len(), 1);
        assert_eq!(ms_plan.table_used.len(), 1);
        assert_eq!(ms_plan.tables.len(), 1);
        assert_eq!(ms_plan.tables[0].named_bits, vec![1u64 << 3]);
        assert!(ms_plan.biased(5));

        // ExpandedCs lowers with Direct::of(&[]): keep entry 0 tabled and read CS bindings.
        let cs_user_data = vec![
            UserData { index: 0, slot: 2, root: RootType::Table, dword: 0 },
            UserData { index: 1, slot: 7, root: RootType::Other(USER_VIEW_BIAS), dword: 0 },
        ];
        let cs_root_srvs = vec![SLOT_TABLES, SLOT_MEMORY];
        let cs_plan = Plan::of_expanded_cs(&ms_t, &cs_user_data, &cs_root_srvs);
        assert!(cs_plan.lists);
        assert!(cs_plan.memory);
        assert!(cs_plan.direct.is_empty());
        assert_eq!(cs_plan.table_used.len(), 2);
        assert_eq!(cs_plan.tables.len(), 1);
        assert_eq!(cs_plan.tables[0].slot, 2);
        assert_eq!(cs_plan.tables[0].named_bits, vec![(1u64 << 0) | (1u64 << 3)]);
        assert!(!cs_plan.biased(5));
        assert!(cs_plan.biased(7));
    }
}
