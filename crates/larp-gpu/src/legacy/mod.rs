//! Automatic hardware-capability compatibility wall for SM 6.6+ GPUs that lack
//! native mesh shaders, `SV_Barycentrics`, DXR Tier 1.1, or native 16-bit ops
//! (Pascal GTX 10xx, GTX 16xx RT-miss only, Volta, AMD RDNA 1, Polaris/Vega).
//!
//! ## Zero-Compromise Guarantee
//! On RTX 20–50, RX 6000–9000, and Intel Arc (`mask == 0x00`), [`is_active`] is a
//! single relaxed false load, shader translation and pipeline cache directories are
//! byte-for-byte unchanged, and [`mesh_expand::MeshExpandRing`] allocates **0 bytes**.
//!
//! ## Clean-Room GPL-3.0-or-Later Credits
//! - `DanShag/deVIant` (`e55e973`, `f1c6092`, `6a133b8`): single-pass `MeshCorner`
//!   `vs_6_6` architecture, zero-GS `Fast` barycentrics, comparison sampler `MaxLOD` dedup.
//! - `cicicitroen/pascal-gtx10` & `CheatoOfficial/pascalvodka`: `HOST_NO_RT` miss-mode
//!   and `-D LARP_RT_MISS` shadow-ray miss forms, opt-in `LARP_NAN_SCRUB`.
//! - `gabztoo/LumeGX-RDNA1`: SoA coalesced `mesh_records` Tier-B fallback design.
//! - `BluTiger/larp-amd-rdna1` (`e51ce75`): 256B-aligned indirect cmd slots and
//!   stage-scoped Enhanced Global Barriers (`SYNC_COMPUTE_SHADING -> SYNC_VERTEX_SHADING`).
//! - `bymsec/victory-rx580`: `mesh_emu_meta` atomic counter layout.
//! - `balci3/Vice-Pascal` (`[CLEAN-ROOM ONLY]`): finite `(-2,-2,-2,1)` cull vertex,
//!   VRAM-scaled Tier-B ring sizing, `LARP_SKIP_SHADOW_MESH=far`, per-command-list epoch
//!   reset avoiding NVIDIA `560-59x` `nvwgf2umx.dll+0x6c0aea` AVs.

use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

pub mod mesh_corner;
pub mod mesh_expand;

pub use mesh_corner::{BindingParity, CornerMeshArtifact, check_binding_parity};
pub use mesh_expand::{ExpandedMeshPipe, MeshExpandRing, MeshListEpoch};

/// Barycentric interpolation strategy on GPUs lacking `SV_Barycentrics`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LegacyBaryMode {
    /// Zero-GS default (`Mode::NoGs`): returns constant `(1/3, 1/3)` for
    /// `SV_Barycentrics` and lowers `attributeAtVertex` to standard interpolated inputs.
    #[default]
    Fast,
    /// Opt-in exact mode (`LARP_LEGACY_BARY=exact`): synthesizes `LARPBARY` weights
    /// in Corner VS (0 GS) and passthrough GS for non-mesh VS+PS draws.
    Exact,
}

impl LegacyBaryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Exact => "exact",
        }
    }
}

/// Immutable capability-wall flags computed once in `hostcaps::of(device)`.
///
/// Always `mask() == 0` on RTX 20–50 / RDNA 2–4 / Intel Arc, and also `mask() == 0`
/// on unsupported `< SM 6.6` adapters (which are rejected cleanly by `hostcaps`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LegacyCompat {
    /// `!caps.mesh && caps.missing().is_empty()` (SM >= 6.6 + Tier 3 + Int64 + WaveOps).
    pub mesh_emul: bool,
    /// `!caps.barycentrics && caps.missing().is_empty()` (Pascal / Volta / RDNA 1 / Polaris).
    pub bary_compat: bool,
    /// `caps.rt_tier < D3D12_RAYTRACING_TIER_1_1.0 && caps.missing().is_empty()`
    /// (GTX 10 / GTX 16 / Volta / RDNA 1 / Polaris).
    pub no_rt_miss: bool,
    /// `!caps.native_16bit && caps.missing().is_empty()` (Pascal / Polaris).
    pub no_native_16bit: bool,
    /// Fastest zero-GS mode by default (`Fast`); opt-in `LARP_LEGACY_BARY=exact`.
    pub bary_mode: LegacyBaryMode,
    /// Opt-in Pascal NaN/Inf output scrub (`LARP_NAN_SCRUB=1`, default `false`).
    pub nan_scrub: bool,
}

impl LegacyCompat {
    pub const BIT_MESH_EMUL: u8 = 1 << 0;
    pub const BIT_BARY_COMPAT: u8 = 1 << 1;
    pub const BIT_NO_RT_MISS: u8 = 1 << 2;
    pub const BIT_NO_NATIVE_16BIT: u8 = 1 << 3;
    pub const BIT_BARY_EXACT: u8 = 1 << 4;
    pub const BIT_NAN_SCRUB: u8 = 1 << 5;

    /// Computes the compatibility bitmask used for cache isolation (`-compat{:02x}`).
    ///
    /// Note: `BIT_BARY_EXACT` is only set when `bary_compat` is true, and `BIT_NAN_SCRUB`
    /// only when at least one hardware-compat bit is active, so modern GPUs always stay `0x00`.
    #[inline]
    pub const fn mask(&self) -> u8 {
        let mut m = 0u8;
        if self.mesh_emul {
            m |= Self::BIT_MESH_EMUL;
        }
        if self.bary_compat {
            m |= Self::BIT_BARY_COMPAT;
            if matches!(self.bary_mode, LegacyBaryMode::Exact) {
                m |= Self::BIT_BARY_EXACT;
            }
        }
        if self.no_rt_miss {
            m |= Self::BIT_NO_RT_MISS;
        }
        if self.no_native_16bit {
            m |= Self::BIT_NO_NATIVE_16BIT;
        }
        if self.nan_scrub && m != 0 {
            m |= Self::BIT_NAN_SCRUB;
        }
        m
    }

    #[inline]
    pub const fn any(&self) -> bool {
        self.mask() != 0
    }
}

/// Execution strategy attached to each `HostPipeline`.
///
/// Modern GPUs (RTX 20–50 / RDNA 2–4 / Arc) always construct [`MeshExec::Native`],
/// keeping `draw.rs` hot paths a single predicted branch with zero locks or allocations.
pub enum MeshExec {
    /// Native hardware `DispatchMesh` / `ExecuteIndirect` mesh pipeline.
    Native,
    /// Tier-A single-pass Corner `vs_6_6` (`vertices_per_group = max_primitives * 3`).
    CornerVs { vertices_per_group: u32 },
    /// Tier-B lazy SoA compute expansion -> pull VS fallback (`<0.2%` LDS / `PSG1` shaders).
    ExpandedCs(Arc<ExpandedMeshPipe>),
}

impl MeshExec {
    #[inline]
    pub fn is_native(&self) -> bool {
        matches!(self, Self::Native)
    }
}

/// Self-contained lowering request passed to a registered `larp-shader` backend.
pub struct MeshLowerRequest<'a> {
    pub ms_hash: &'a str,
    pub ms_container: &'a [u8],
    pub ps_hash: Option<&'a str>,
    pub ps_dxil: Option<&'a [u8]>,
    pub bary_mode: LegacyBaryMode,
}

/// Lowered mesh shader artifact returned by `larp_shader::emit::legacy`.
pub enum LoweredMesh {
    Corner(CornerMeshArtifact),
    Expanded(mesh_expand::ExpandedMeshArtifact),
}

/// Adapter signature so `larp-gpu` compiles cleanly before `larp_shader::emit::legacy` merges.
pub type MeshLowerFn = fn(&MeshLowerRequest<'_>) -> Result<LoweredMesh, String>;
/// Adapter signature pushing [`LegacyCompat`] into `larp_shader::emit::legacy::configure`.
pub type ShaderConfigureFn = fn(LegacyCompat);

static ACTIVE: AtomicBool = AtomicBool::new(false);
static MASK: AtomicU8 = AtomicU8::new(0);
/// `0` = off (full shadows), `1` = far cascades (25, 26), `2` = mid+far cascades (24, 25, 26).
static SKIP_SHADOW_MODE: AtomicU8 = AtomicU8::new(0);
static SKIP_GRASS_MESH: AtomicBool = AtomicBool::new(false);
static SKIP_PHASE_MESH_ACTIVE: AtomicBool = AtomicBool::new(false);
static SHADOW_MESH_SKIPPED: AtomicU64 = AtomicU64::new(0);
static GRASS_MESH_SKIPPED: AtomicU64 = AtomicU64::new(0);
static COMPAT: OnceLock<LegacyCompat> = OnceLock::new();
static MESH_LOWER: OnceLock<MeshLowerFn> = OnceLock::new();
static SHADER_CONFIG: OnceLock<ShaderConfigureFn> = OnceLock::new();
static TIER_A_COUNT: AtomicU64 = AtomicU64::new(0);
static TIER_B_COUNT: AtomicU64 = AtomicU64::new(0);
static SHADOW_MESH_FAR_SKIPPED: AtomicU64 = AtomicU64::new(0);
static CORNER_REJECT_LOGS: AtomicU64 = AtomicU64::new(0);
static EXPANDED_MESH_CACHE: OnceLock<
    std::sync::Mutex<
        crate::host::FastMap<crate::shader_cache::ExpandedMeshCacheKey, Arc<mesh_expand::ExpandedMeshArtifact>>,
    >,
> = OnceLock::new();

/// Clears the in-RAM `ExpandedMeshArtifact` cache (invoked from `host::clear_mesh_link_cache`
/// so no lowered Tier-B bytecodes stay pinned in RAM after world load).
pub(crate) fn clear_expanded_mesh_cache() {
    if let Some(cache) = EXPANDED_MESH_CACHE.get() {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear();
        guard.shrink_to_fit();
    }
}

#[cfg(test)]
fn expanded_mesh_cache_len() -> usize {
    EXPANDED_MESH_CACHE
        .get()
        .map_or(0, |m| m.lock().unwrap_or_else(|e| e.into_inner()).len())
}

/// Records one far shadow-cascade mesh draw skipped by `LARP_SKIP_SHADOW_MESH=far`.
#[inline]
pub fn note_shadow_mesh_far_skipped() -> u64 {
    let n = SHADOW_MESH_FAR_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        log_first_shadow_mesh_far_skipped();
    }
    n
}

#[cold]
#[inline(never)]
fn log_first_shadow_mesh_far_skipped() {
    tracing::info!(
        "legacy: LARP_SKIP_SHADOW_MESH=far active — skipping far shadow-cascade mesh draws"
    );
}

/// Total far shadow-cascade mesh draws skipped by `LARP_SKIP_SHADOW_MESH=far`.
#[inline]
pub fn shadow_mesh_far_skipped() -> u64 {
    SHADOW_MESH_FAR_SKIPPED.load(Ordering::Relaxed)
}

thread_local! {
    /// Active opt-in phase draw-skip depth (`0` = normal, `> 0` = skip mesh draws in phase;
    /// `1` shadow phase, `2` grass phase). Keeps clears, barriers, and fences intact.
    static SKIP_PHASE_DRAW: std::cell::Cell<(u32, u8)> = const { std::cell::Cell::new((0, 0)) };
}

/// RAII guard suppressing mesh draws inside opted-in legacy shadow/grass phases.
pub struct SkipPhaseDrawsGuard {
    prev: (u32, u8),
}

impl Drop for SkipPhaseDrawsGuard {
    fn drop(&mut self) {
        SKIP_PHASE_DRAW.with(|c| c.set(self.prev));
    }
}

/// Returns whether `phase_id` (`24..=26` shadow cascades, `77` grass) should suppress
/// mesh draws under the user's opt-in legacy settings (always `0` by default).
#[inline]
pub fn phase_skip_kind(phase_id: u32) -> u8 {
    let sm = SKIP_SHADOW_MODE.load(Ordering::Relaxed);
    if (sm == 1 && matches!(phase_id, 25 | 26)) || (sm == 2 && matches!(phase_id, 24 | 25 | 26)) {
        return 1;
    }
    if phase_id == 77 && SKIP_GRASS_MESH.load(Ordering::Relaxed) {
        return 2;
    }
    0
}

/// Enters a scoped mesh-draw skip guard for `phase_id` when opted in (`0` = no-op).
#[inline]
pub fn enter_skip_phase_draws(phase_id: u32) -> Option<SkipPhaseDrawsGuard> {
    if !SKIP_PHASE_MESH_ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let kind = phase_skip_kind(phase_id);
    if kind == 0 {
        return None;
    }
    let prev = SKIP_PHASE_DRAW.with(|c| {
        let old = c.get();
        c.set((old.0.saturating_add(1), kind));
        old
    });
    Some(SkipPhaseDrawsGuard { prev })
}

/// Lock-free check on `draw.rs` mesh hot paths (single predicted-false load when inactive).
#[inline]
pub fn skip_phase_mesh_active() -> bool {
    SKIP_PHASE_MESH_ACTIVE.load(Ordering::Relaxed)
}

/// Returns `true` (and increments Stage 0 counter) if the calling thread is currently
/// inside an opted-in legacy shadow-cascade or grass draw-skip phase.
#[inline]
pub fn should_skip_current_mesh_draw() -> bool {
    let (depth, kind) = SKIP_PHASE_DRAW.with(|c| c.get());
    if depth == 0 {
        return false;
    }
    if kind == 2 {
        let n = GRASS_MESH_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            tracing::info!("legacy: LARP_LEGACY_SKIP_GRASS=1 active — skipping phase 77 grass mesh draws");
        }
    } else {
        let n = SHADOW_MESH_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 {
            tracing::info!(
                mode = SKIP_SHADOW_MODE.load(Ordering::Relaxed),
                "legacy: LARP_SKIP_SHADOW_MESH active — skipping far shadow-cascade mesh draws"
            );
        }
    }
    true
}

/// Total skipped `(shadow_cascade_mesh_draws, grass_mesh_draws)`.
#[inline]
pub fn skipped_phase_mesh_counts() -> (u64, u64) {
    (
        SHADOW_MESH_SKIPPED.load(Ordering::Relaxed),
        GRASS_MESH_SKIPPED.load(Ordering::Relaxed),
    )
}

/// Records a compiled Tier-A (`CornerVs`) pipeline for live Pascal diagnostics.
#[inline]
pub(crate) fn note_tier_a_built() -> u64 {
    TIER_A_COUNT.fetch_add(1, Ordering::Relaxed) + 1
}

/// Records a compiled Tier-B (`ExpandedCs`) pipeline for live Pascal diagnostics.
#[inline]
pub(crate) fn note_tier_b_built() -> u64 {
    TIER_B_COUNT.fetch_add(1, Ordering::Relaxed) + 1
}

/// Current `(tier_a_corner, tier_b_expanded)` compiled pipeline counts.
#[inline]
pub fn tier_counts() -> (u64, u64) {
    (TIER_A_COUNT.load(Ordering::Relaxed), TIER_B_COUNT.load(Ordering::Relaxed))
}

/// Direct color `MS_SKIN` and heavy post-`8ee77b15` indirect-dominant shaders verified
/// spotless via batched Tier-B `ExpandedCs` (`afa8b72f`: 10.5 KB out_v=13, -72.7% / -3.47 ms/f;
/// `51143b3b`: 10.0 KB out_v=13, -31.0% / -1.40 ms/f; `89a62261`: 25.5 KB out_v=10, 97.5% indirect;
/// `45f08139`: 7.8 KB out_v=11, 100.0% indirect — 6/6 spotless in `c147b`).
/// `8c8f0165` (91.2% of direct batches, 25,210 solo `k=1` barriers in `c148`) and tiny 4 KB
/// `out_v=1` shadow shaders (`fa746ce8`/`4adfa13b`/`c98d45f9`) stay on Tier-A `CornerVs`;
/// `adb3ace5` stays held under `BNT-080` (`SV_ClipDistance0` + `cb1,space1` road cutout).
const DEFAULT_EXPANDED_HASHES: &[&str] = &[
    "afa8b72f",
    "51143b3b",
    "89a62261",
    "45f08139",
];

/// Returns `true` when `ms_hash` is routed by default to batched Tier-B `ExpandedCs`
/// on legacy GPUs (direct color `MS_SKIN` whales with 3.00x vertex reuse).
#[inline]
pub(crate) fn prefer_expanded(ms_hash: &str) -> bool {
    DEFAULT_EXPANDED_HASHES
        .iter()
        .any(|prefix| ms_hash.starts_with(prefix))
}

/// Registers the `larp_shader::emit::legacy` mesh lowering entry point (called once at init).
pub fn register_mesh_lowering(f: MeshLowerFn) {
    let _ = MESH_LOWER.set(f);
}

/// Registers the `larp_shader::emit::legacy::configure` callback; invokes it immediately
/// if [`install`] already ran.
pub fn register_shader_configure(f: ShaderConfigureFn) {
    let _ = SHADER_CONFIG.set(f);
    if let Some(&c) = COMPAT.get() {
        f(c);
    }
}

pub(crate) fn mesh_lowering() -> Option<MeshLowerFn> {
    MESH_LOWER.get().copied()
}

/// Parses `LARP_LEGACY_BARY` (`fast` default / `exact`).
pub fn parse_bary_mode(raw: Option<&str>) -> LegacyBaryMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("exact" | "accurate" | "gs" | "1" | "true") => LegacyBaryMode::Exact,
        _ => LegacyBaryMode::Fast,
    }
}

/// Reads `LARP_LEGACY_BARY` from the process environment (`Fast` by default).
pub fn env_bary_mode() -> LegacyBaryMode {
    parse_bary_mode(std::env::var("LARP_LEGACY_BARY").ok().as_deref())
}

/// Parses `LARP_SKIP_SHADOW_MESH` (`0`/`off`, `far` = cascades 2+3, `mid`/`far+mid` = cascades 1+2+3).
pub fn parse_skip_shadow_mesh_mode(raw: Option<&str>) -> u8 {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("mid" | "far+mid" | "all" | "2") => 2,
        Some("far" | "1" | "on" | "true" | "yes") => 1,
        _ => 0,
    }
}

/// Parses `LARP_SKIP_SHADOW_MESH` (`far` or `mid` enables skipping far shadow-cascade mesh draws).
pub fn parse_skip_shadow_mesh_far(raw: Option<&str>) -> bool {
    parse_skip_shadow_mesh_mode(raw) != 0
}

/// Whether env vars ask to skip any legacy shadow/grass phase draws (checked at hook
/// install time before D3D12 device init; actual skipping remains strictly gated by `install`).
pub fn env_wants_phase_skip() -> bool {
    parse_skip_shadow_mesh_mode(std::env::var("LARP_SKIP_SHADOW_MESH").ok().as_deref()) != 0
        || parse_skip_grass_mesh(std::env::var("LARP_LEGACY_SKIP_GRASS").ok().as_deref())
}

/// Whether `LARP_SKIP_SHADOW_MESH=far` (or `mid`) is active on a legacy GPU.
#[inline]
pub fn skip_shadow_mesh_far() -> bool {
    SKIP_SHADOW_MODE.load(Ordering::Relaxed) != 0
}

/// Parses `LARP_LEGACY_SKIP_GRASS` (`1` skips phase 77 grass mesh draws on legacy GPUs).
pub fn parse_skip_grass_mesh(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Whether opt-in `LARP_LEGACY_SKIP_GRASS=1` is active on a legacy GPU.
#[inline]
pub fn skip_grass_mesh() -> bool {
    SKIP_GRASS_MESH.load(Ordering::Relaxed)
}

/// Parses `LARP_NAN_SCRUB` (`1` enables opt-in Pascal NaN scrubbing).
pub fn parse_nan_scrub(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Reads `LARP_NAN_SCRUB` from the process environment (`false` by default).
pub fn env_nan_scrub() -> bool {
    parse_nan_scrub(std::env::var("LARP_NAN_SCRUB").ok().as_deref())
}

/// Whether `LARP_NAN_SCRUB=1` is active on a legacy GPU.
#[inline]
pub fn nan_scrub_enabled() -> bool {
    (MASK.load(Ordering::Relaxed) & LegacyCompat::BIT_NAN_SCRUB) != 0
}

/// Installs the immutable compatibility flags once during `hostcaps::of(device)`.
pub(crate) fn install(c: LegacyCompat) {
    let installed = *COMPAT.get_or_init(|| c);
    let m = installed.mask();
    let skip_shadow = if m != 0 {
        parse_skip_shadow_mesh_mode(std::env::var("LARP_SKIP_SHADOW_MESH").ok().as_deref())
    } else {
        0
    };
    let skip_grass = m != 0
        && parse_skip_grass_mesh(std::env::var("LARP_LEGACY_SKIP_GRASS").ok().as_deref());
    SKIP_SHADOW_MODE.store(skip_shadow, Ordering::Relaxed);
    SKIP_GRASS_MESH.store(skip_grass, Ordering::Relaxed);
    SKIP_PHASE_MESH_ACTIVE.store(skip_shadow != 0 || skip_grass, Ordering::Relaxed);
    MASK.store(m, Ordering::Relaxed);
    ACTIVE.store(m != 0, Ordering::Relaxed);
    larp_shader::emit::legacy::configure(larp_shader::emit::legacy::LegacyShaderConfig {
        mesh_emul: installed.mesh_emul,
        bary_compat: installed.bary_compat,
        no_rt_miss: installed.no_rt_miss,
        no_native_16bit: installed.no_native_16bit,
        bary_exact: matches!(installed.bary_mode, LegacyBaryMode::Exact),
        nan_scrub: installed.nan_scrub,
    });
    if let Some(configure) = SHADER_CONFIG.get() {
        configure(installed);
    }
    if m != 0 {
        tracing::info!(
            mask = format_args!("{m:#04x}"),
            mesh_emul = installed.mesh_emul,
            bary = installed.bary_mode.as_str(),
            bary_compat = installed.bary_compat,
            no_rt_miss = installed.no_rt_miss,
            no_f16 = installed.no_native_16bit,
            nan_scrub = installed.nan_scrub,
            skip_shadow_mode = skip_shadow,
            skip_grass,
            "legacy compat wall active: mask={m:#04x} mesh_emul={} bary={} no_rt_miss={} no_f16={} nan_scrub={} skip_shadow={skip_shadow} skip_grass={skip_grass}",
            installed.mesh_emul,
            installed.bary_mode.as_str(),
            installed.no_rt_miss,
            installed.no_native_16bit,
            installed.nan_scrub
        );
    }
}

/// Lock-free check: `true` iff any automatic legacy compatibility layer is active.
#[inline]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// Lock-free compatibility bitmask (`0x00` on modern GPUs; `-compat{:02x}` cache scope when non-zero).
#[inline]
pub fn mask() -> u8 {
    MASK.load(Ordering::Relaxed)
}

/// Returns the immutable [`LegacyCompat`] flags (all-false / `Fast` before device init).
#[inline]
pub fn compat() -> LegacyCompat {
    COMPAT.get().copied().unwrap_or_default()
}

/// Formats a concise read-only badge string for the F10 menu and startup logs.
pub fn status_summary_of(c: &LegacyCompat) -> String {
    if !c.any() {
        return "Native (Inactive)".to_owned();
    }
    let mut parts: Vec<&'static str> = Vec::with_capacity(4);
    if c.mesh_emul {
        parts.push("MeshCorner");
    }
    if c.bary_compat {
        parts.push(match c.bary_mode {
            LegacyBaryMode::Fast => "NoBary(Fast)",
            LegacyBaryMode::Exact => "NoBary(Exact)",
        });
    }
    if c.no_rt_miss {
        parts.push("NoRT-Miss");
    }
    if c.no_native_16bit {
        parts.push("NoF16");
    }
    format!("Auto: {}", parts.join(" + "))
}

/// Concise status summary for the active GPU's compatibility wall.
pub fn status_summary() -> String {
    status_summary_of(&compat())
}

fn expanded_with_ps(
    base: &mesh_expand::ExpandedMeshArtifact,
    ps_dxil: Option<&[u8]>,
) -> mesh_expand::ExpandedMeshArtifact {
    mesh_expand::ExpandedMeshArtifact {
        cs_dxil: base.cs_dxil.clone(),
        vs_dxil: base.vs_dxil.clone(),
        ps_dxil: ps_dxil.map(|b| b.to_vec()),
        cs_bindings: base.cs_bindings.clone(),
        max_vertices: base.max_vertices,
        max_primitives: base.max_primitives,
        threads_per_group: base.threads_per_group,
        record_bytes_per_group: base.record_bytes_per_group,
    }
}

fn lower_expanded_mesh_with_cache(
    req: &MeshLowerRequest<'_>,
    build: [u8; 32],
    nan_scrub: bool,
    disk_cache: Option<&larp_pipeline::Cache>,
    translate: impl FnOnce(&MeshLowerRequest<'_>) -> Result<mesh_expand::ExpandedMeshArtifact, String>,
) -> Result<mesh_expand::ExpandedMeshArtifact, String> {
    let key = crate::shader_cache::ExpandedMeshCacheKey::new(
        build,
        req.bary_mode,
        nan_scrub,
        req.ms_container,
        req.ps_dxil,
    );
    let ram = EXPANDED_MESH_CACHE.get_or_init(|| std::sync::Mutex::new(crate::host::FastMap::default()));
    if let Some(hit) = ram.lock().unwrap_or_else(|e| e.into_inner()).get(&key).cloned() {
        return Ok(expanded_with_ps(&hit, req.ps_dxil));
    }
    let make = move || {
        let mut art = translate(req)?;
        art.ps_dxil = None;
        Ok(art)
    };
    let base = match disk_cache {
        Some(cache) => crate::shader_cache::legacy_expanded_disk_cached_in(cache, &key, make)?,
        None => make()?,
    };
    let arc = Arc::new(base);
    ram.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, Arc::clone(&arc));
    Ok(expanded_with_ps(&arc, req.ps_dxil))
}

fn translate_expanded_mesh_raw(
    req: &MeshLowerRequest<'_>,
) -> Result<mesh_expand::ExpandedMeshArtifact, String> {
    let expanded = larp_shader::emit::legacy::translate_expanded_mesh(req.ms_container, req.ps_dxil)
        .map_err(|e| format!("translate_expanded_mesh failed: {e}"))?;
    let cs_bindings = mesh_expand::ExpandedCsBindings {
        user_data_dwords: expanded.compute.user_data_dwords(),
        user_data_reg: expanded.compute.user_data_reg,
        user_data: expanded.compute.user_data,
        root_cbvs: expanded.compute.root_cbvs,
        root_srvs: expanded.compute.root_srvs,
        root_uavs: expanded.compute.root_uavs,
        static_samplers: expanded.compute.static_samplers,
        global_samplers_mask: expanded.compute.global_samplers_mask,
    };
    Ok(mesh_expand::ExpandedMeshArtifact {
        cs_dxil: expanded.compute.dxil,
        vs_dxil: expanded.vertex.dxil,
        ps_dxil: None,
        cs_bindings,
        max_vertices: expanded.layout.max_vertices,
        max_primitives: expanded.layout.max_primitives,
        threads_per_group: 128,
        record_bytes_per_group: expanded.layout.record_bytes(),
    })
}

/// Lowers a mesh shader container to Tier-B (`ExpandedCs`) compute-expansion artifacts,
/// cached in an in-RAM `FastMap` (cleared by `clear_mesh_link_cache`) and `shader_cache`.
pub(crate) fn lower_expanded_mesh(
    req: &MeshLowerRequest<'_>,
) -> Result<mesh_expand::ExpandedMeshArtifact, String> {
    lower_expanded_mesh_with_cache(
        req,
        *crate::shader_cache::build_digest(),
        compat().nan_scrub,
        crate::shader_cache::disk_cache(),
        translate_expanded_mesh_raw,
    )
}

fn lower_mesh_with_fns(
    req: &MeshLowerRequest<'_>,
    skip_corner: bool,
    try_corner: impl FnOnce(&MeshLowerRequest<'_>) -> Option<CornerMeshArtifact>,
    lower_expanded: impl FnOnce(&MeshLowerRequest<'_>) -> Result<mesh_expand::ExpandedMeshArtifact, String>,
) -> Result<LoweredMesh, String> {
    if !skip_corner
        && let Some(corner) = try_corner(req)
    {
        return Ok(LoweredMesh::Corner(corner));
    }
    Ok(LoweredMesh::Expanded(lower_expanded(req)?))
}

/// Like [`lower_mesh_with_shader_crate`], optionally skipping the Tier-A `MeshCorner`
/// attempt when `Shader::legacy_corner()` already ran and returned `None`.
pub(crate) fn lower_mesh_with_shader_crate_opts(
    req: &MeshLowerRequest<'_>,
    skip_corner: bool,
) -> Result<LoweredMesh, String> {
    lower_mesh_with_fns(
        req,
        skip_corner,
        |req| {
            if !larp_shader::emit::legacy::is_corner_eligible_container(req.ms_container) {
                return None;
            }
            match larp_shader::emit::legacy::translate_corner_mesh(req.ms_container) {
                Ok(corner) => {
                    let bindings = BindingParity {
                        user_data_dwords: corner.vertex.user_data_dwords(),
                        static_sampler_count: corner.vertex.static_samplers.len(),
                        root_cbvs: corner.vertex.root_cbvs.clone(),
                        root_srvs: corner.vertex.root_srvs.clone(),
                        root_uavs: corner.vertex.root_uavs.clone(),
                    };
                    Some(CornerMeshArtifact {
                        vs_dxil: corner.vertex.dxil,
                        ps_dxil: req.ps_dxil.map(|b| b.to_vec()),
                        vertices_per_group: corner.vertices_per_group,
                        bindings,
                    })
                }
                Err(why) => {
                    let n = CORNER_REJECT_LOGS.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 25 {
                        let (tier_a, tier_b) = tier_counts();
                        tracing::info!(
                            n,
                            hash = req.ms_hash,
                            tier_a,
                            tier_b,
                            reason = %why,
                            "MeshCorner rejected shader; falling back to Tier-B MeshExpand"
                        );
                    }
                    None
                }
            }
        },
        lower_expanded_mesh,
    )
}

/// Default lowering adapter backed directly by `larp_shader::emit::legacy`.
#[allow(dead_code)]
pub(crate) fn lower_mesh_with_shader_crate(req: &MeshLowerRequest<'_>) -> Result<LoweredMesh, String> {
    lower_mesh_with_shader_crate_opts(req, false)
}

/// Like [`build_mesh_pipeline`], optionally skipping a redundant second
/// `translate_corner_mesh` call when the caller already tried corner lowering.
pub(crate) fn build_mesh_pipeline_opts<T>(
    req: &MeshLowerRequest<'_>,
    skip_corner: bool,
    build_corner: impl FnOnce(CornerMeshArtifact) -> Result<T, String>,
    build_expanded: impl FnOnce(mesh_expand::ExpandedMeshArtifact) -> Result<T, String>,
) -> Result<T, String> {
    let lowered = match mesh_lowering() {
        Some(lower) => lower(req)?,
        None => lower_mesh_with_shader_crate_opts(req, skip_corner)?,
    };
    match lowered {
        LoweredMesh::Corner(artifact) => build_corner(artifact),
        LoweredMesh::Expanded(artifact) => build_expanded(artifact),
    }
}

/// Builds a lowered Tier-A (`CornerVs`) or Tier-B (`ExpandedCs`) mesh pipeline through
/// the registered [`MeshLowerFn`] adapter (falling back directly to `larp_shader::emit::legacy`).
#[allow(dead_code)]
pub(crate) fn build_mesh_pipeline<T>(
    req: &MeshLowerRequest<'_>,
    build_corner: impl FnOnce(CornerMeshArtifact) -> Result<T, String>,
    build_expanded: impl FnOnce(mesh_expand::ExpandedMeshArtifact) -> Result<T, String>,
) -> Result<T, String> {
    build_mesh_pipeline_opts(req, false, build_corner, build_expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bary_and_env_parsers() {
        assert_eq!(parse_bary_mode(None), LegacyBaryMode::Fast);
        assert_eq!(parse_bary_mode(Some("fast")), LegacyBaryMode::Fast);
        assert_eq!(parse_bary_mode(Some("EXACT")), LegacyBaryMode::Exact);
        assert_eq!(parse_bary_mode(Some("accurate")), LegacyBaryMode::Exact);
        assert_eq!(parse_bary_mode(Some("1")), LegacyBaryMode::Exact);

        assert!(!parse_skip_shadow_mesh_far(None));
        assert!(!parse_skip_shadow_mesh_far(Some("off")));
        assert!(parse_skip_shadow_mesh_far(Some("far")));
        assert!(parse_skip_shadow_mesh_far(Some("1")));
        assert_eq!(parse_skip_shadow_mesh_mode(Some("mid")), 2);
        assert_eq!(parse_skip_shadow_mesh_mode(Some("far+mid")), 2);
        assert!(!parse_skip_grass_mesh(None));
        assert!(parse_skip_grass_mesh(Some("1")));

        assert!(!parse_nan_scrub(None));
        assert!(!parse_nan_scrub(Some("0")));
        assert!(parse_nan_scrub(Some("1")));
    }

    #[test]
    fn mask_never_sets_bary_exact_without_bary_compat() {
        let modern_with_exact = LegacyCompat {
            mesh_emul: false,
            bary_compat: false,
            no_rt_miss: false,
            no_native_16bit: false,
            bary_mode: LegacyBaryMode::Exact,
            nan_scrub: true,
        };
        assert_eq!(modern_with_exact.mask(), 0x00);
        assert!(!modern_with_exact.any());
        assert_eq!(status_summary_of(&modern_with_exact), "Native (Inactive)");

        let pascal_fast = LegacyCompat {
            mesh_emul: true,
            bary_compat: true,
            no_rt_miss: true,
            no_native_16bit: true,
            bary_mode: LegacyBaryMode::Fast,
            nan_scrub: false,
        };
        assert_eq!(pascal_fast.mask(), 0x0f);
        assert_eq!(
            status_summary_of(&pascal_fast),
            "Auto: MeshCorner + NoBary(Fast) + NoRT-Miss + NoF16"
        );

        let pascal_exact = LegacyCompat {
            bary_mode: LegacyBaryMode::Exact,
            ..pascal_fast
        };
        assert_eq!(pascal_exact.mask(), 0x1f);
        assert_eq!(
            status_summary_of(&pascal_exact),
            "Auto: MeshCorner + NoBary(Exact) + NoRT-Miss + NoF16"
        );
        let pascal_nan = LegacyCompat {
            nan_scrub: true,
            ..pascal_fast
        };
        assert_eq!(pascal_nan.mask(), 0x2f);
    }

    #[test]
    fn shadow_skip_defaults_off_and_counter_increments() {
        assert!(!is_active());
        assert!(!skip_shadow_mesh_far());
        assert!(!nan_scrub_enabled());
        let before = shadow_mesh_far_skipped();
        assert_eq!(note_shadow_mesh_far_skipped(), before + 1);
        assert_eq!(note_shadow_mesh_far_skipped(), before + 2);
        assert_eq!(shadow_mesh_far_skipped(), before + 2);
    }

    #[test]
    fn build_mesh_pipeline_returns_clean_error_on_empty_container() {
        let req = MeshLowerRequest {
            ms_hash: "0000000000000001",
            ms_container: &[],
            ps_hash: None,
            ps_dxil: None,
            bary_mode: LegacyBaryMode::Fast,
        };
        let err = build_mesh_pipeline(&req, |_| Ok(()), |_| Ok(())).unwrap_err();
        assert!(err.contains("not a DXBC container") || err.contains("not registered"), "unexpected error: {err}");
    }

    #[test]
    fn expanded_mesh_ram_and_disk_cache_and_clear() {
        let _guard = crate::shader_cache::lock_legacy_expanded_counts_for_test();
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "larp-expanded-ram-cache-{}-{unique}",
            std::process::id()
        ));
        let cache = larp_pipeline::Cache::open(&dir).unwrap();
        let build = [0xC3u8; 32];
        let container = format!("mesh-container-{unique}");
        let ps = b"pixel-shader-dxil";
        let req = MeshLowerRequest {
            ms_hash: "0000000000000002",
            ms_container: container.as_bytes(),
            ps_hash: Some("0000000000000003"),
            ps_dxil: Some(ps),
            bary_mode: LegacyBaryMode::Fast,
        };
        let sample = mesh_expand::ExpandedMeshArtifact {
            cs_dxil: vec![11, 22, 33],
            vs_dxil: vec![44, 55, 66, 77],
            ps_dxil: None,
            cs_bindings: mesh_expand::ExpandedCsBindings::default(),
            max_vertices: 64,
            max_primitives: 32,
            threads_per_group: 128,
            record_bytes_per_group: 2048,
        };

        // Cold miss -> translates once, populates RAM + disk.
        let mut translates = 0u32;
        let a1 = lower_expanded_mesh_with_cache(
            &req,
            build,
            false,
            Some(&cache),
            |_| {
                translates += 1;
                Ok(sample.clone())
            },
        )
        .unwrap();
        assert_eq!(translates, 1);
        assert_eq!(a1.cs_dxil, sample.cs_dxil);
        assert_eq!(a1.ps_dxil.as_deref(), Some(ps.as_slice()));
        assert!(expanded_mesh_cache_len() >= 1);

        // Warm RAM hit -> neither disk nor translator invoked.
        let a2 = lower_expanded_mesh_with_cache(
            &req,
            build,
            false,
            None,
            |_| panic!("RAM hit must skip translator"),
        )
        .unwrap();
        assert_eq!(a2.vs_dxil, sample.vs_dxil);
        assert_eq!(a2.ps_dxil.as_deref(), Some(ps.as_slice()));

        // Clearing RAM cache releases entries, then disk cache serves the next lookup.
        clear_expanded_mesh_cache();
        assert_eq!(expanded_mesh_cache_len(), 0);
        cache.wait_for_writes_for_test();
        let a3 = lower_expanded_mesh_with_cache(
            &req,
            build,
            false,
            Some(&cache),
            |_| panic!("warm disk cache must skip translator after RAM clear"),
        )
        .unwrap();
        assert_eq!(a3.cs_dxil, sample.cs_dxil);
        assert_eq!(a3.ps_dxil.as_deref(), Some(ps.as_slice()));
        assert!(expanded_mesh_cache_len() >= 1);

        clear_expanded_mesh_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lower_mesh_skip_corner_avoids_second_corner_attempt() {
        let req = MeshLowerRequest {
            ms_hash: "0000000000000004",
            ms_container: b"container",
            ps_hash: None,
            ps_dxil: None,
            bary_mode: LegacyBaryMode::Fast,
        };
        let dummy = mesh_expand::ExpandedMeshArtifact {
            cs_dxil: vec![1],
            vs_dxil: vec![2],
            ps_dxil: None,
            cs_bindings: mesh_expand::ExpandedCsBindings::default(),
            max_vertices: 3,
            max_primitives: 1,
            threads_per_group: 128,
            record_bytes_per_group: 64,
        };

        let mut corner_calls = 0u32;
        let out = lower_mesh_with_fns(
            &req,
            false,
            |_| {
                corner_calls += 1;
                None
            },
            |_| Ok(dummy.clone()),
        )
        .unwrap();
        assert_eq!(corner_calls, 1);
        assert!(matches!(out, LoweredMesh::Expanded(_)));

        let mut corner_calls_skipped = 0u32;
        let out_skipped = lower_mesh_with_fns(
            &req,
            true,
            |_| {
                corner_calls_skipped += 1;
                None
            },
            |_| Ok(dummy),
        )
        .unwrap();
        assert_eq!(corner_calls_skipped, 0, "skip_corner=true must not retry corner lowering");
        assert!(matches!(out_skipped, LoweredMesh::Expanded(_)));
    }

    #[test]
    fn default_expanded_hashes_route_verified_whales_only() {
        for h in [
            "afa8b72f7a6e0236",
            "51143b3b48a006c2",
            "89a622617919c92a",
            "45f081396c2c59ba",
        ] {
            assert!(prefer_expanded(h), "expected {h} in DEFAULT_EXPANDED_HASHES");
        }
        // 8c8f0165 caused 91.2% of direct batches (25,210 solo k=1 barriers) in c148.
        assert!(!prefer_expanded("8c8f0165ddd5199d"));
        // Tiny 4 KB out_v=1 shadow-only shaders regressed batching 34x in c145.
        assert!(!prefer_expanded("fa746ce8f67dac96"));
        assert!(!prefer_expanded("4adfa13bea1c556a"));
        assert!(!prefer_expanded("c98d45f9c0757861"));
        assert!(!prefer_expanded("ba8d52f4ea1a1bac"));
        assert!(!prefer_expanded("38ad582f523fd7cf"));
        // adb3ace5 stays held under BNT-080 (scene-01 road cutout + -4.4% PM).
        assert!(!prefer_expanded("adb3ace598f95ee2"));
    }
}
