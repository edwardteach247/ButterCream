//! Automatic reactive mask generation for AMD FSR upscaling (FSR 3.1 / FSR 4)
//! (`49-sousa-larp`).
//!
//! When the title dispatches FidelityFX upscaling without a reactive mask
//! (`ffxDispatchDescUpscale::reactive == null`), alpha-blended passes that write
//! over the scene color without motion vectors (rain, particles, smoke, glass,
//! emissive glows) can ghost temporally.
//!
//! This module captures a pre-alpha ("opaque-only") snapshot of the upscaler's
//! input colour texture, then invokes AMD's built-in
//! `ffxDispatchDescUpscaleGenerateReactiveMask` right before the main upscale
//! dispatch to produce an `R8_UNORM` reactive mask and bind it to slot 4.
//!
//! Pre-alpha capture triggers once per frame for each known upscaler input
//! colour texture, whichever happens first:
//! - If `LARP_FSR_REACTIVE_BEFORE=<hash>` is set: right before the first draw
//!   of that shader into the upscaler's colour target.
//! - Otherwise (automatic): either when the title itself copies the upscaler's
//!   colour texture (e.g. an opaque scene copy before water/refraction/alpha),
//!   or right before the first non-additive alpha-blended draw (blending on,
//!   not `ONE + ONE` additive, depth write off) into the upscaler's colour
//!   target.
//!
//! Default: auto — on for AMD FSR 4.x (`major >= 4`), off for non-FSR4
//! upscalers (e.g. FSR 3.1.6 / 2.3.4). Automatic `alpha-draw` capture fires
//! before deferred composites with `flags=0x9` (continuous `0..1` mask tuned
//! for FSR 4 ML), which measurably helps FSR 4.1.2 (`12P/0W/0F` on RDNA2)
//! while boiling interiors/foliage/glass on FSR 3.1.6 (up to `9.9x` worse
//! high-pass p99 on Native AA `1.0x`) and blocking `MDEI` indirect batching.
//! Set `LARP_FSR_REACTIVE=0` to force off everywhere or `=1` to force on.
//! Tuning: `LARP_FSR_REACTIVE_SCALE` (default `0.4`), `LARP_FSR_REACTIVE_CUTOFF`
//! (default `0.2`), `LARP_FSR_REACTIVE_BINARY` (default `0.9`),
//! `LARP_FSR_REACTIVE_THRESHOLD` (default `0`, continuous `0..1` mask for FSR 4
//! ML; set `1` for binary threshold), `LARP_FSR_REACTIVE_PROBE=1` (logs passes
//! touching the upscaler colour target).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::ffx::{self, Header};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// `FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK` (`ffx_upscale.h`).
const DISPATCH_UPSCALE_GENERATEREACTIVEMASK: u64 = 0x0001_0006;

/// `FfxApiDispatchUpscaleAutoreactiveFlags` (`ffx_upscale.h`).
const AUTOREACTIVE_APPLY_TONEMAP: u32 = 1 << 0;
const AUTOREACTIVE_APPLY_THRESHOLD: u32 = 1 << 2;
const AUTOREACTIVE_USE_COMPONENTS_MAX: u32 = 1 << 3;

/// `FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE` (`ffx_upscale.h`).
const CREATE_FLAG_HDR: u32 = 1 << 0;

/// `ffxDispatchDescUpscaleGenerateReactiveMask` (`ffx_upscale.h`).
#[repr(C)]
struct GenerateReactiveMask {
    header: Header,
    command_list: *mut c_void,
    color_opaque_only: ffx::Resource,
    color_pre_upscale: ffx::Resource,
    out_reactive: ffx::Resource,
    render: [u32; 2],
    scale: f32,
    cutoff_threshold: f32,
    binary_value: f32,
    flags: u32,
}

const _: () = {
    assert!(std::mem::offset_of!(GenerateReactiveMask, color_opaque_only) == 0x18);
    assert!(std::mem::offset_of!(GenerateReactiveMask, color_pre_upscale) == 0x48);
    assert!(std::mem::offset_of!(GenerateReactiveMask, out_reactive) == 0x78);
    assert!(std::mem::offset_of!(GenerateReactiveMask, render) == 0xA8);
    assert!(std::mem::offset_of!(GenerateReactiveMask, flags) == 0xBC);
    assert!(std::mem::size_of::<GenerateReactiveMask>() == 0xC0);
};

/// Policy for automatic reactive mask generation (`LARP_FSR_REACTIVE`,
/// `Cache: NONE`):
/// - `0|off|false|no`: force off everywhere.
/// - `1|on|true|yes`: force on everywhere (including FSR 3.x).
/// - unset / `auto`: enable automatically only on FSR 4.x (`major >= 4`),
///   staying off on non-FSR4 upscalers (e.g. FSR 3.1.6 / 2.3.4) where
///   continuous `flags=0x9` `alpha-draw` masks boil interiors/foliage/glass and
///   block `MDEI` indirect batching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    AutoFsr4Only,
    ForceOn,
}

impl Mode {
    const fn to_tag(self) -> u8 {
        match self {
            Mode::Off => 1,
            Mode::AutoFsr4Only => 2,
            Mode::ForceOn => 3,
        }
    }
}

fn parse_mode(value: Option<&str>) -> Mode {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(ref s) if matches!(s.as_str(), "0" | "off" | "false" | "no") => Mode::Off,
        Some(ref s) if matches!(s.as_str(), "1" | "on" | "true" | "yes") => Mode::ForceOn,
        _ => Mode::AutoFsr4Only,
    }
}

#[inline(always)]
const fn mode_allows_version(mode: Mode, amd_major: u8) -> bool {
    match mode {
        Mode::Off => false,
        Mode::AutoFsr4Only => amd_major >= 4,
        Mode::ForceOn => true,
    }
}

#[derive(Clone, Debug)]
struct Config {
    mode: Mode,
    scale: f32,
    cutoff: f32,
    binary: f32,
    threshold: bool,
    before_hash: Option<String>,
    probe: bool,
}

fn parse_bool(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_ascii_lowercase()) {
        Some(ref s) if matches!(s.as_str(), "0" | "off" | "false" | "no") => false,
        Some(ref s) if matches!(s.as_str(), "1" | "on" | "true" | "yes" | "auto") => true,
        _ => default,
    }
}

fn parse_f32(name: &str, default: f32, min: f32, max: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(min, max))
        .unwrap_or(default)
}

fn config() -> &'static Config {
    static CONFIG: OnceLock<Config> = OnceLock::new();
    CONFIG.get_or_init(|| {
        let mode = parse_mode(std::env::var("LARP_FSR_REACTIVE").ok().as_deref());
        let scale = parse_f32("LARP_FSR_REACTIVE_SCALE", 0.4, 0.0, 4.0);
        let cutoff = parse_f32("LARP_FSR_REACTIVE_CUTOFF", 0.2, 0.0, 1.0);
        let binary = parse_f32("LARP_FSR_REACTIVE_BINARY", 0.9, 0.0, 1.0);
        let threshold = parse_bool(std::env::var("LARP_FSR_REACTIVE_THRESHOLD").ok().as_deref(), false);
        let before_hash = std::env::var("LARP_FSR_REACTIVE_BEFORE")
            .ok()
            .map(|s| s.trim().trim_start_matches("0x").to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let probe = parse_bool(std::env::var("LARP_FSR_REACTIVE_PROBE").ok().as_deref(), false);
        if mode == Mode::Off {
            tracing::info!("FSR reactive mask: off (LARP_FSR_REACTIVE=0)");
        }
        Config {
            mode,
            scale,
            cutoff,
            binary,
            threshold,
            before_hash,
            probe,
        }
    })
}

static ENABLED: AtomicU8 = AtomicU8::new(0); // 0 = uninit, 1 = Off, 2 = AutoFsr4Only, 3 = ForceOn
static DLSS_WANTED: AtomicU8 = AtomicU8::new(0); // 0 = uninit, 1 = off, 2 = on

#[inline(always)]
fn mode_fast() -> Mode {
    match ENABLED.load(Ordering::Relaxed) {
        1 => Mode::Off,
        2 => Mode::AutoFsr4Only,
        3 => Mode::ForceOn,
        _ => mode_slow(),
    }
}

#[cold]
#[inline(never)]
fn mode_slow() -> Mode {
    let m = config().mode;
    ENABLED.store(m.to_tag(), Ordering::Relaxed);
    m
}

/// True when `LARP_FSR_REACTIVE` allows the currently running AMD FSR major
/// version (`ForceOn` always; `AutoFsr4Only` only for FSR 4.x+; `Off` never).
/// Lock-free and live-updates across F10 FSR 3 <-> FSR 4 toggles.
#[inline(always)]
pub(crate) fn version_allowed() -> bool {
    mode_allows_version(mode_fast(), crate::fsr::running_amd_major())
}

/// Whether automatic reactive mask capture/generation is not forced off (`AtomicU8` fast-cache).
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn enabled() -> bool {
    mode_fast() != Mode::Off
}

#[inline(always)]
fn dlss_wanted_fast() -> bool {
    match DLSS_WANTED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => dlss_wanted_slow(),
    }
}

#[cold]
#[inline(never)]
fn dlss_wanted_slow() -> bool {
    let on = crate::dlss::wanted();
    DLSS_WANTED.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Only AMD FidelityFX FSR (`ffx::Library::Amd`) consumes `fsr_reactive` snapshots;
/// when `OWN` is active without NGX, `dlss::create_context` can fall back to AMD FSR.
#[inline(always)]
const fn upscaler_needs_capture(upscaler: u32, has_ngx: bool, fsr_ready: bool) -> bool {
    fsr_ready && (upscaler == crate::dlss::FSR || (upscaler == crate::dlss::OWN && !has_ngx))
}

/// True only when AMD FSR can actually run for the current upscaler choice
/// (live-updates on F10 upscaler toggles; lock-free).
#[inline(always)]
pub(crate) fn amd_fsr_active() -> bool {
    if !dlss_wanted_fast() {
        return false;
    }
    let u = crate::dlss::upscaler();
    if u != crate::dlss::FSR && u != crate::dlss::OWN {
        return false;
    }
    upscaler_needs_capture(
        u,
        crate::dlss::ngx().is_some(),
        crate::fsr::ready(crate::ffx::Library::Amd),
    )
}

/// True only when `LARP_FSR_REACTIVE` allows the running AMD FSR version AND AMD FSR is active.
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn active() -> bool {
    version_allowed() && amd_fsr_active()
}

/// Host `ID3D12Resource*` addresses recently seen as `color` (slot 0) in an AMD
/// FSR upscale dispatch where the title supplied no reactive mask.
static UPSCALE_COLORS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static UPSCALE_COLORS_NEXT: AtomicU32 = AtomicU32::new(0);
static HAVE_UPSCALE_COLOR: AtomicBool = AtomicBool::new(false);

fn note_upscale_color(host_addr: usize) {
    if host_addr == 0 {
        return;
    }
    if !UPSCALE_COLORS.iter().any(|s| s.load(Ordering::Relaxed) == host_addr) {
        let idx = UPSCALE_COLORS_NEXT.fetch_add(1, Ordering::Relaxed) as usize % UPSCALE_COLORS.len();
        UPSCALE_COLORS[idx].store(host_addr, Ordering::Relaxed);
        HAVE_UPSCALE_COLOR.store(true, Ordering::Release);
    }
}

#[inline]
fn is_upscale_color(host_addr: usize) -> bool {
    host_addr != 0
        && HAVE_UPSCALE_COLOR.load(Ordering::Acquire)
        && UPSCALE_COLORS.iter().any(|s| s.load(Ordering::Relaxed) == host_addr)
}

#[derive(Clone, Copy, Debug)]
enum CaptureSource {
    TitleCopy,
    AlphaDraw,
    ExplicitHash,
}

impl CaptureSource {
    fn as_str(self) -> &'static str {
        match self {
            CaptureSource::TitleCopy => "title-copy",
            CaptureSource::AlphaDraw => "alpha-draw",
            CaptureSource::ExplicitHash => "explicit-hash",
        }
    }
}

struct CapturedOpaque {
    id: u64,
    /// Host `ID3D12Resource*` address of the title's upscaler colour texture.
    target: usize,
    texture: ID3D12Resource,
    source: CaptureSource,
}

static PENDING: Mutex<Vec<CapturedOpaque>> = Mutex::new(Vec::new());
static SUBMITTED: Mutex<Vec<CapturedOpaque>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// Per-list reactive copy id keyed by `list.list.as_raw() as usize`, keeping
/// `HostList` untouched outside this module.
static LIST_COPIES: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
/// Mirrors `!LIST_COPIES.is_empty()`; written strictly under `LIST_COPIES` with
/// `Ordering::Release` and read lock-free with `Ordering::Acquire` so hot calls
/// never touch the mutex while idle and never miss a newly inserted copy (`V4-A2`).
static HAS_COPIES: AtomicBool = AtomicBool::new(false);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn list_key(list: &HostList) -> usize {
    list.list.as_raw() as usize
}

#[inline]
fn list_reactive_copy(key: usize) -> u64 {
    if !HAS_COPIES.load(Ordering::Acquire) {
        return 0;
    }
    list_reactive_copy_slow(key)
}

#[cold]
#[inline(never)]
fn list_reactive_copy_slow(key: usize) -> u64 {
    let copies = lock(&LIST_COPIES);
    copies.iter().find(|&&(k, _)| k == key).map_or(0, |&(_, id)| id)
}

fn mark_list_reactive_copy(key: usize, id: u64) {
    let mut copies = lock(&LIST_COPIES);
    if let Some(entry) = copies.iter_mut().find(|(k, _)| *k == key) {
        entry.1 = id;
    } else {
        if copies.len() >= 64 {
            copies.remove(0);
        }
        copies.push((key, id));
    }
    HAS_COPIES.store(true, Ordering::Release);
}

#[inline]
fn take_list_reactive_copy(key: usize) -> u64 {
    if !HAS_COPIES.load(Ordering::Acquire) {
        return 0;
    }
    take_list_reactive_copy_slow(key)
}

#[cold]
#[inline(never)]
fn take_list_reactive_copy_slow(key: usize) -> u64 {
    let mut copies = lock(&LIST_COPIES);
    if let Some(i) = copies.iter().position(|&(k, _)| k == key) {
        let id = copies.swap_remove(i).1;
        if copies.is_empty() {
            HAS_COPIES.store(false, Ordering::Release);
        }
        id
    } else {
        if copies.is_empty() {
            HAS_COPIES.store(false, Ordering::Release);
        }
        0
    }
}

/// Drops any leftover tracked copies when AMD FSR is switched off live (e.g. F10
/// FSR -> DLSS) so `HAS_COPIES` returns to `false` without pinning stale captures.
#[cold]
#[inline(never)]
fn clear_inactive_copies() {
    {
        let mut copies = lock(&LIST_COPIES);
        copies.clear();
        HAS_COPIES.store(false, Ordering::Release);
    }
    lock(&PENDING).clear();
    lock(&SUBMITTED).clear();
}

const OPAQUE_RING: usize = 6;
const REACTIVE_RING: usize = 6;

struct TextureRing<const N: usize> {
    size: [u32; 2],
    format: i32,
    textures: [ID3D12Resource; N],
    leases: [Weak<()>; N],
    next: usize,
}

static OPAQUE_TEXTURES: Mutex<Option<TextureRing<OPAQUE_RING>>> = Mutex::new(None);
static REACTIVE_TEXTURES: Mutex<Option<TextureRing<REACTIVE_RING>>> = Mutex::new(None);

fn record_state_transitions(
    list: &HostList,
    transitions: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    crate::barriers::record_state_transitions7(&list.list7, transitions);
}

fn acquire_opaque_texture(target: &ID3D12Resource, id: u64) -> Option<ID3D12Resource> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    if !plain || ffx::surface_format(desc.Format) == 0 {
        return None;
    }
    let size = [desc.Width as u32, desc.Height];
    let mut slot = lock(&OPAQUE_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != size || t.format != desc.Format.0) {
        let mut ours = desc;
        ours.Flags = D3D12_RESOURCE_FLAG_NONE;
        ours.Alignment = 0;
        let textures = (0..OPAQUE_RING)
            .map(|_| crate::dlssfg::texture(&ours, D3D12_RESOURCE_STATE_COMMON))
            .collect::<Option<Vec<_>>>()?;
        let textures: [ID3D12Resource; OPAQUE_RING] = textures.try_into().ok()?;
        *slot = Some(TextureRing {
            size,
            format: desc.Format.0,
            textures,
            leases: std::array::from_fn(|_| Weak::new()),
            next: 0,
        });
    }
    let ring = slot.as_ref()?;
    let pending = lock(&PENDING);
    let submitted = lock(&SUBMITTED);
    let busy = |t: &ID3D12Resource| {
        let at = t.as_raw() as usize;
        pending
            .iter()
            .chain(submitted.iter())
            .any(|c| c.texture.as_raw() as usize == at)
    };
    for i in 0..OPAQUE_RING {
        let pick = (id as usize + i) % OPAQUE_RING;
        if !busy(&ring.textures[pick]) && ring.leases[pick].strong_count() == 0 {
            return Some(ring.textures[pick].clone());
        }
    }
    None
}

fn lease_opaque(texture: &ID3D12Resource) -> Option<Arc<()>> {
    let mut slot = lock(&OPAQUE_TEXTURES);
    let ring = slot.as_mut()?;
    let at = texture.as_raw() as usize;
    let i = ring.textures.iter().position(|t| t.as_raw() as usize == at)?;
    let lease = Arc::new(());
    ring.leases[i] = Arc::downgrade(&lease);
    Some(lease)
}

fn acquire_reactive_texture(render: [u32; 2]) -> Option<(ID3D12Resource, Arc<()>)> {
    if render[0] == 0 || render[1] == 0 {
        return None;
    }
    let mut slot = lock(&REACTIVE_TEXTURES);
    if slot.as_ref().is_none_or(|t| t.size != render) {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: u64::from(render[0]),
            Height: render[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let textures = (0..REACTIVE_RING)
            .map(|_| crate::dlssfg::texture(&desc, D3D12_RESOURCE_STATE_COMMON))
            .collect::<Option<Vec<_>>>()?;
        let textures: [ID3D12Resource; REACTIVE_RING] = textures.try_into().ok()?;
        *slot = Some(TextureRing {
            size: render,
            format: DXGI_FORMAT_R8_UNORM.0,
            textures,
            leases: std::array::from_fn(|_| Weak::new()),
            next: 0,
        });
    }
    let ring = slot.as_mut()?;
    for i in 0..REACTIVE_RING {
        let pick = (ring.next + i) % REACTIVE_RING;
        if ring.leases[pick].strong_count() == 0 {
            ring.next = (pick + 1) % REACTIVE_RING;
            let lease = Arc::new(());
            ring.leases[pick] = Arc::downgrade(&lease);
            return Some((ring.textures[pick].clone(), lease));
        }
    }
    None
}

fn already_captured(target_addr: usize) -> bool {
    let pending = lock(&PENDING);
    if pending.iter().any(|c| c.target == target_addr) {
        return true;
    }
    drop(pending);
    lock(&SUBMITTED).iter().any(|c| c.target == target_addr)
}

/// Called from `crate::draw` right before a graphics draw into `target`
/// (`self.targets[0]`). If `target` is a known AMD FSR upscaler colour texture
/// and this draw marks the start of alpha-blended transparency (`alpha_blend`)
/// or matches `LARP_FSR_REACTIVE_BEFORE`, copies the pre-alpha colour into our
/// ring using an explicit `LAYOUT_RENDER_TARGET` barrier.
#[allow(dead_code)]
pub(crate) fn before_target_draw(list: &HostList, target: This, pipeline: &HostPipeline, alpha_blend: bool) {
    if !HAVE_UPSCALE_COLOR.load(Ordering::Acquire) || !active() {
        return;
    }
    let cfg = config();
    let lkey = list_key(list);
    if list_reactive_copy(lkey) != 0 {
        return;
    }
    let Some(texture) = crate::resource::host_resource(target) else {
        return;
    };
    let target_addr = texture.as_raw() as usize;
    if !is_upscale_color(target_addr) {
        return;
    }

    if cfg.probe {
        static PROBED: AtomicU64 = AtomicU64::new(0);
        let n = PROBED.fetch_add(1, Ordering::Relaxed);
        if n < 40 {
            tracing::info!(
                n,
                alpha_blend,
                pipeline = %pipeline.name,
                state = %pipeline.state,
                "FSR reactive probe: draw into upscaler colour"
            );
        }
    }

    let source = if let Some(ref want) = cfg.before_hash {
        if !pipeline
            .stages
            .iter()
            .any(|s| s.shader.hash.starts_with(want.as_str()))
        {
            return;
        }
        CaptureSource::ExplicitHash
    } else if alpha_blend {
        CaptureSource::AlphaDraw
    } else {
        return;
    };

    if already_captured(target_addr) {
        return;
    }

    let Some(host_texture) = crate::resource::host_copy(target) else {
        return;
    };
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.MipLevels != 1
        || desc.SampleDesc.Count != 1
    {
        return;
    }

    // `target` is currently bound as RTV0 (`self.targets[0]`) right before a
    // graphics draw into it, so at GPU execution time it is always in
    // `LAYOUT_RENDER_TARGET`. Do NOT query `list.layout_now(&host_texture)`:
    // when the title records passes across parallel command lists, the list
    // that transitioned `target` into `RENDER_TARGET` has not been submitted
    // yet, so `layout_now` returns the stale previous-frame layout
    // (`GENERIC_READ`), which both trips D3D12 error 1334 and transitions the
    // bound RTV back into `GENERIC_READ` right before the alpha draw!
    let layout = crate::barriers::LAYOUT_RENDER_TARGET;
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let Some(copy) = acquire_opaque_texture(texture, id) else {
        return;
    };

    let [to, back] = crate::barriers::around(
        texture,
        crate::barriers::WHOLE,
        layout,
        crate::barriers::ACCESS_COPY_SOURCE,
    );
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&to));
    record_state_transitions(list, &[(&copy, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
    // SAFETY: an open list; source is in COPY_SOURCE layout, copy is in COPY_DEST,
    // same dimensions and format.
    unsafe { list.list.CopyResource(&copy, texture) };
    record_state_transitions(list, &[(&copy, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
    crate::barriers::record_textures(&list.list, std::slice::from_ref(&back));

    list.keep(&copy);
    list.hold(Box::new(host_texture));
    {
        let mut pending = lock(&PENDING);
        pending.retain(|c| id.saturating_sub(c.id) < 16);
        pending.push(CapturedOpaque {
            id,
            target: target_addr,
            texture: copy,
            source,
        });
    }
    mark_list_reactive_copy(lkey, id);

    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            source = source.as_str(),
            width = desc.Width,
            height = desc.Height,
            format = desc.Format.0,
            pipeline = %pipeline.name,
            state = %pipeline.state,
            "FSR reactive mask: captured pre-alpha colour before draw (first time)"
        );
    }
}

/// Called from `crate::list::copy_resource` right after the title copies
/// `from` -> `to`, while `from` is already in `COPY_SOURCE` layout.
#[allow(dead_code)]
pub(crate) fn after_title_copy(list: &HostList, src: This, from: &ID3D12Resource, to: &ID3D12Resource) {
    if !HAVE_UPSCALE_COLOR.load(Ordering::Acquire) || !active() {
        return;
    }
    let cfg = config();
    let from_addr = from.as_raw() as usize;
    if !is_upscale_color(from_addr) {
        return;
    }

    if cfg.probe {
        static PROBED: AtomicU64 = AtomicU64::new(0);
        let n = PROBED.fetch_add(1, Ordering::Relaxed);
        if n < 20 {
            // SAFETY: live textures.
            let (fd, td) = unsafe { (from.GetDesc(), to.GetDesc()) };
            tracing::info!(
                n,
                src_size = format_args!("{}x{}", fd.Width, fd.Height),
                src_format = fd.Format.0,
                dst_size = format_args!("{}x{}", td.Width, td.Height),
                dst_format = td.Format.0,
                "FSR reactive probe: CopyResource from upscaler colour"
            );
        }
    }

    let lkey = list_key(list);
    if cfg.before_hash.is_some() || list_reactive_copy(lkey) != 0 || already_captured(from_addr) {
        return;
    }
    // SAFETY: live textures.
    let (fd, td) = unsafe { (from.GetDesc(), to.GetDesc()) };
    if fd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || td.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || fd.Width != td.Width
        || fd.Height != td.Height
    {
        return;
    }
    let Some(host_texture) = crate::resource::host_copy(src) else {
        return;
    };
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let Some(copy) = acquire_opaque_texture(from, id) else {
        return;
    };

    record_state_transitions(list, &[(&copy, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
    // SAFETY: `from` was just used as CopyResource source so it is already in COPY_SOURCE layout.
    unsafe { list.list.CopyResource(&copy, from) };
    record_state_transitions(list, &[(&copy, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);

    list.keep(&copy);
    list.hold(Box::new(host_texture));
    {
        let mut pending = lock(&PENDING);
        pending.retain(|c| id.saturating_sub(c.id) < 16);
        pending.push(CapturedOpaque {
            id,
            target: from_addr,
            texture: copy,
            source: CaptureSource::TitleCopy,
        });
    }
    mark_list_reactive_copy(lkey, id);

    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(
            source = CaptureSource::TitleCopy.as_str(),
            width = fd.Width,
            height = fd.Height,
            format = fd.Format.0,
            "FSR reactive mask: captured pre-alpha colour at title CopyResource (first time)"
        );
    }
}

/// Promotes any pending pre-alpha copy recorded on `list` from `PENDING` to `SUBMITTED`.
/// Fast-paths on a single `Acquire` load of `HAS_COPIES` so idle lists (and all lists
/// when AMD FSR is inactive) never lock `LIST_COPIES` (`V4-A2`).
#[inline]
#[allow(dead_code)]
pub(crate) fn list_submitted(list: &HostList) {
    if !HAS_COPIES.load(Ordering::Acquire) {
        return;
    }
    list_submitted_slow(list);
}

#[cold]
#[inline(never)]
fn list_submitted_slow(list: &HostList) {
    if !active() {
        clear_inactive_copies();
        return;
    }
    let id = take_list_reactive_copy(list_key(list));
    if id != 0 {
        submitted(id);
    }
}

/// Called from `crate::host` when a command list is submitted: if it recorded
/// a pre-alpha copy that was not already consumed by an FSR dispatch in the
/// same list, promote it from `PENDING` to `SUBMITTED`.
#[allow(dead_code)]
pub(crate) fn submitted(id: u64) {
    if id == 0 {
        return;
    }
    let copied = {
        let mut pending = lock(&PENDING);
        let at = pending.iter().position(|c| c.id == id);
        at.map(|i| pending.swap_remove(i))
    };
    if let Some(copied) = copied {
        let mut submitted = lock(&SUBMITTED);
        submitted.retain(|c| c.target != copied.target);
        if submitted.len() >= 8 {
            submitted.remove(0);
        }
        submitted.push(copied);
    }
}

fn take_opaque_copy(list: &HostList, target_addr: usize) -> Option<CapturedOpaque> {
    let same_list_id = take_list_reactive_copy(list_key(list));
    if same_list_id != 0 {
        let mut pending = lock(&PENDING);
        if let Some(i) = pending
            .iter()
            .position(|c| c.id == same_list_id && c.target == target_addr)
        {
            let captured = pending.remove(i);
            pending.retain(|c| c.target != target_addr);
            drop(pending);
            // Clear any older submitted capture for this target.
            lock(&SUBMITTED).retain(|c| c.target != target_addr);
            return Some(captured);
        }
    }
    // Never steal an unsubmitted `PENDING` capture recorded on a *different* parallel
    // command list (its `CopyResource` has not executed on the GPU yet!); consume only
    // captures already promoted to `SUBMITTED` once their recording list was submitted.
    let mut submitted = lock(&SUBMITTED);
    let pos = submitted.iter().rposition(|c| c.target == target_addr);
    let found = pos.map(|i| submitted.remove(i));
    submitted.retain(|c| c.target != target_addr);
    found
}

/// A generated reactive mask ready to be bound as `d.resources[4]` for the
/// upscale dispatch. Must be passed to [`finish`] after the dispatch.
pub(crate) struct PreparedMask {
    pub(crate) texture: ID3D12Resource,
    _opaque_lease: Option<Arc<()>>,
    _reactive_lease: Arc<()>,
}

/// Generates an `R8_UNORM` reactive mask via AMD's
/// `ffxDispatchDescUpscaleGenerateReactiveMask` if a pre-alpha snapshot of
/// `host_color` was captured for this frame.
///
/// Leaves `out_reactive` in `D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE`
/// (`ffx::STATE_COMPUTE_READ`) on success.
pub(crate) fn generate(
    list: &HostList,
    api: &ffx::Api,
    context: &mut ffx::Context,
    ctx_flags: u32,
    host_color: &ID3D12Resource,
    color_pre_upscale: ffx::Resource,
    render: [u32; 2],
) -> Option<PreparedMask> {
    let cfg = config();
    if !version_allowed() {
        if cfg.mode == Mode::AutoFsr4Only {
            static SAID_AUTO_OFF: AtomicBool = AtomicBool::new(false);
            if !SAID_AUTO_OFF.swap(true, Ordering::Relaxed) {
                let runs = crate::fsr::version(ffx::Library::Amd);
                tracing::info!(
                    runs = runs.as_deref().unwrap_or("?"),
                    "FSR reactive mask: auto-off for non-FSR4 upscaler (default on for FSR 4.x, LARP_FSR_REACTIVE=1 forces on)"
                );
            }
        }
        return None;
    }
    let target_addr = host_color.as_raw() as usize;
    note_upscale_color(target_addr);

    let captured = take_opaque_copy(list, target_addr)?;
    let (reactive_tex, reactive_lease) = acquire_reactive_texture(render)?;
    let opaque_lease = lease_opaque(&captured.texture);

    record_state_transitions(
        list,
        &[
            (
                &captured.texture,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
            (
                &reactive_tex,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            ),
        ],
    );

    let mut flags = AUTOREACTIVE_USE_COMPONENTS_MAX;
    if ctx_flags & CREATE_FLAG_HDR != 0 {
        flags |= AUTOREACTIVE_APPLY_TONEMAP;
    }
    if cfg.threshold {
        flags |= AUTOREACTIVE_APPLY_THRESHOLD;
    }

    let desc = GenerateReactiveMask {
        header: Header::new(DISPATCH_UPSCALE_GENERATEREACTIVEMASK),
        command_list: list.list.as_raw(),
        color_opaque_only: ffx::resource(&captured.texture, ffx::STATE_COMPUTE_READ),
        color_pre_upscale,
        out_reactive: ffx::resource(&reactive_tex, ffx::STATE_UNORDERED_ACCESS),
        render,
        scale: cfg.scale,
        cutoff_threshold: cfg.cutoff,
        binary_value: cfg.binary,
        flags,
    };

    // SAFETY: live FFX context, open host list, valid live resources in declared states.
    let result = unsafe { (api.dispatch)(context, &desc.header) };

    if result != ffx::OK {
        record_state_transitions(
            list,
            &[
                (
                    &captured.texture,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
                (
                    &reactive_tex,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COMMON,
                ),
            ],
        );
        list.keep(&captured.texture);
        list.keep(&reactive_tex);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                result,
                "FSR reactive mask: GenerateReactiveMask dispatch failed; continuing without reactive mask (said once)"
            );
        }
        return None;
    }

    record_state_transitions(
        list,
        &[
            (
                &captured.texture,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            ),
            (
                &reactive_tex,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ),
        ],
    );
    list.keep(&captured.texture);
    list.keep(&reactive_tex);

    static FIRST_OK: AtomicBool = AtomicBool::new(false);
    if !FIRST_OK.swap(true, Ordering::Relaxed) {
        tracing::info!(
            source = captured.source.as_str(),
            render = format_args!("{}x{}", render[0], render[1]),
            scale = cfg.scale,
            cutoff = cfg.cutoff,
            binary = cfg.binary,
            flags = format_args!("{flags:#x}"),
            "FSR reactive mask: generated and bound to upscaler (first time)"
        );
    }

    Some(PreparedMask {
        texture: reactive_tex,
        _opaque_lease: opaque_lease,
        _reactive_lease: reactive_lease,
    })
}

/// Returns the generated reactive mask texture to `COMMON` after the upscale
/// dispatch and keeps its ring leases alive until the command list finishes.
pub(crate) fn finish(list: &HostList, mask: PreparedMask) {
    record_state_transitions(
        list,
        &[(
            &mask.texture,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        )],
    );
    list.hold(Box::new((mask._opaque_lease, mask._reactive_lease)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_respects_explicit_values_and_default() {
        assert!(parse_bool(None, true));
        assert!(!parse_bool(None, false));
        assert!(!parse_bool(Some("0"), true));
        assert!(!parse_bool(Some(" off "), true));
        assert!(!parse_bool(Some("FALSE"), true));
        assert!(parse_bool(Some("1"), false));
        assert!(parse_bool(Some("auto"), false));
        assert!(parse_bool(Some("yes"), false));
    }

    #[test]
    fn parse_mode_and_version_gate_enable_auto_only_for_fsr4() {
        assert_eq!(parse_mode(None), Mode::AutoFsr4Only);
        assert_eq!(parse_mode(Some("")), Mode::AutoFsr4Only);
        assert_eq!(parse_mode(Some("auto")), Mode::AutoFsr4Only);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some(" off ")), Mode::Off);
        assert_eq!(parse_mode(Some("FALSE")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::ForceOn);
        assert_eq!(parse_mode(Some("yes")), Mode::ForceOn);
        assert!(!mode_allows_version(Mode::Off, 4));
        assert!(!mode_allows_version(Mode::Off, 3));
        assert!(!mode_allows_version(Mode::AutoFsr4Only, 0));
        assert!(!mode_allows_version(Mode::AutoFsr4Only, 2));
        assert!(!mode_allows_version(Mode::AutoFsr4Only, 3));
        assert!(mode_allows_version(Mode::AutoFsr4Only, 4));
        assert!(mode_allows_version(Mode::AutoFsr4Only, 5));
        assert!(mode_allows_version(Mode::ForceOn, 3));
        assert!(mode_allows_version(Mode::ForceOn, 4));
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn per_list_reactive_copy_tracking_marks_reads_and_takes_once() {
        let _guard = lock(&TEST_LOCK);
        clear_inactive_copies();
        let key = 0xDEAD_BEEF_1234;
        let key2 = 0xDEAD_BEEF_5678;
        assert!(!HAS_COPIES.load(Ordering::Acquire));
        assert_eq!(list_reactive_copy(key), 0);
        mark_list_reactive_copy(key, 42);
        assert!(HAS_COPIES.load(Ordering::Acquire));
        assert_eq!(list_reactive_copy(key), 42);
        mark_list_reactive_copy(key, 43);
        mark_list_reactive_copy(key2, 99);
        assert_eq!(take_list_reactive_copy(key), 43);
        assert!(HAS_COPIES.load(Ordering::Acquire));
        assert_eq!(list_reactive_copy(key), 0);
        assert_eq!(take_list_reactive_copy(key), 0);
        assert_eq!(take_list_reactive_copy(key2), 99);
        assert!(!HAS_COPIES.load(Ordering::Acquire));
    }

    #[test]
    fn upscaler_needs_capture_only_for_amd_fsr_or_own_without_ngx() {
        assert!(upscaler_needs_capture(crate::dlss::FSR, false, true));
        assert!(upscaler_needs_capture(crate::dlss::FSR, true, true));
        assert!(!upscaler_needs_capture(crate::dlss::FSR, false, false));
        assert!(upscaler_needs_capture(crate::dlss::OWN, false, true));
        assert!(!upscaler_needs_capture(crate::dlss::OWN, true, true));
        assert!(!upscaler_needs_capture(crate::dlss::OWN, false, false));
        // DLSS (1) and other non-FSR upscalers never need reactive capture.
        assert!(!upscaler_needs_capture(1, true, true));
        assert!(!upscaler_needs_capture(3, false, true));
    }

    #[test]
    fn concurrent_mark_and_take_never_misses_a_copy() {
        let _guard = lock(&TEST_LOCK);
        clear_inactive_copies();
        const THREADS: usize = 4;
        const ITERS: usize = 512;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let base = 0x10_0000 + t * 0x1000;
                    for i in 1..=ITERS {
                        let key = base + (i & 7);
                        let id = ((t as u64 + 1) << 32) | i as u64;
                        mark_list_reactive_copy(key, id);
                        assert!(HAS_COPIES.load(Ordering::Acquire));
                        assert_eq!(take_list_reactive_copy(key), id);
                    }
                });
            }
        });
        assert!(!HAS_COPIES.load(Ordering::Acquire));
        assert!(lock(&LIST_COPIES).is_empty());
    }
}
