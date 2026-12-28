//! Cutscene letterbox bar removal (`larp_game::hooks::Letterbox`, issue #65)
//! and opt-in 21:9 ultrawide pause-map plane support (`LARP_UW_MAP=plane`,
//! adapted from `01-vodka` `#1794/#2510/#5076` commit `4906a19a`,
//! GPL-3.0-or-later).
//!
//! Letterbox effect toggle: in retail build
//! 1.0.2.1 (`b99f876b...`), replacing the 4-byte `vmulps xmm0, xmm2, xmm0` at
//! `title+0x1914942` with `vxorps xmm0, xmm2, xmm2` zeroes the cutscene
//! letterbox bar height before `vmovlps` stores it at `title+0x1914946`.
//!
//! Activation (`LARP_NO_LETTERBOX` or alias `LARP_ULTRAWIDE_LETTERBOX`):
//! - Unset / `auto` (default): automatically enabled when the configured display
//!   output is wider than 16:9 (e.g. 21:9 `2560x1080` / `3440x1440` /
//!   `3840x1600`, 32:9 `5120x1440`).
//! - `1` / `on` / `true` / `yes` / `always`: always enabled (even on 16:9).
//! - `0` / `off` / `false` / `no`: always disabled.
//!
//! Pause-map UI plane (`LARP_UW_MAP=plane`):
//! - Strictly opt-in for Series X hosted ultrawide at default HUD scale on the
//!   two measured 21:9 layouts (`2560x1080 -> 5120x2160`, `3440x1440 -> 5160x2160`).
//! - Always `None` on 16:9, Series S, or custom HUD scale (zero regression).
//! - Signature verification covers all 7 retail `1.0.2.1` pause-map hook sites
//!   before `approve_ui_plane` permits host back-buffer / UI-plane activation.

use larp_game::hooks::Letterbox;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Retail `1.0.2.1` cutscene letterbox blend float (`0.0` none .. `1.0` full,
/// `09-darner 3f015d91`, `.data` segment).
pub const LETTERBOX_BLEND_RVA: usize = 0x98c_16cc;
/// Retail `1.0.2.1` UI pool slack assert (`jbe +1` over `int3`, `<= 2 MiB`).
const UI_POOL_CHECK_RVA: usize = 0x0247_AF2B;
/// Upper sanity bound (256 MiB) for an approved dedicated 2-plane UI pool budget.
const MAX_UI_PLANE_BUDGET_BYTES: u32 = 256 << 20;

static LETTERBOX_BASE: AtomicUsize = AtomicUsize::new(0);
static APPROVED_UW_MAP_SIZE: AtomicU64 = AtomicU64::new(0);
static APPROVED_UW_MAP_BUDGET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static CUTSCENE_FRAME: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static CUTSCENE_SCENE_ASPECT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// How scripted cutscenes are framed on ultrawide (>16:9) outputs (`Q-0.8`, `L1-pengvin ultrawide.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CutsceneFrame {
    FullWidth = 0,
    Original = 1,
    Fill = 2,
}

impl CutsceneFrame {
    fn current() -> Self {
        match CUTSCENE_FRAME.load(Ordering::Acquire) {
            1 => Self::Original,
            2 => Self::Fill,
            _ => Self::FullWidth,
        }
    }
}

/// Computes the vertical FOV `tan` scale for scripted cutscenes on ultrawide outputs (`Q-0.8`).
pub fn cutscene_zoom(aspect: f32, ratio: f32, alpha: f32, frame: CutsceneFrame) -> Option<f32> {
    const STOCK_ASPECT: f32 = 16.0 / 9.0;
    if !aspect.is_finite() || f64::from(aspect) <= ULTRAWIDE_ASPECT_MIN || alpha.is_nan() || alpha <= 0.0 {
        return None;
    }
    let ratio = if ratio.is_finite() && ratio > 0.0 { ratio } else { STOCK_ASPECT };
    let picture = match frame {
        CutsceneFrame::Original => ratio.clamp(STOCK_ASPECT, aspect),
        CutsceneFrame::Fill => aspect,
        CutsceneFrame::FullWidth => return None,
    };
    Some(1.0 + (STOCK_ASPECT / picture - 1.0) * alpha.min(1.0))
}

unsafe extern "win64" fn cutscene_lens_hook(camera: usize) {
    use larp_loader::larp_titledb::w22_b2::{
        CUTSCENE_LENS_RVA, LETTERBOX_OVERRIDE_RATIO_RVA, LETTERBOX_OVERRIDE_RVA,
        LETTERBOX_RATIO_RVA,
    };
    const CAMERA_VFOV: usize = 0x70;
    let base = LETTERBOX_BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    // SAFETY: verified retail 1.0.2.1 lens routine redirected via `call_site`.
    unsafe {
        std::mem::transmute::<usize, unsafe extern "win64" fn(usize)>(base + CUTSCENE_LENS_RVA)(
            camera,
        );
    }
    // SAFETY: `.data` RVAs verified inside mapped image before hook installation.
    let read_f32 = |rva: usize| unsafe { ((base + rva) as *const f32).read_volatile() };
    let overridden = unsafe { ((base + LETTERBOX_OVERRIDE_RVA) as *const u8).read_volatile() } != 0;
    let ratio = read_f32(if overridden {
        LETTERBOX_OVERRIDE_RATIO_RVA
    } else {
        LETTERBOX_RATIO_RVA
    });
    let aspect = f32::from_bits(CUTSCENE_SCENE_ASPECT.load(Ordering::Acquire));
    if let Some(zoom) = cutscene_zoom(aspect, ratio, cutscene_bars(), CutsceneFrame::current()) {
        let vfov = (camera + CAMERA_VFOV) as *mut f32;
        // SAFETY: camera object whose VFOV was just written by `CUTSCENE_LENS_RVA`.
        unsafe { *vfov = ((*vfov * 0.5).to_radians().tan() * zoom).atan().to_degrees() * 2.0 };
    }
}

fn install_cutscene_zoom(base: usize, image_size: usize, res: Option<(u32, u32)>) {
    use larp_loader::larp_titledb::w22_b2::{
        CUTSCENE_LENS_CALL_BYTES, CUTSCENE_LENS_CALL_RVA, CUTSCENE_LENS_RVA,
        LETTERBOX_OVERRIDE_RATIO_RVA, LETTERBOX_OVERRIDE_RVA, LETTERBOX_RATIO_RVA,
    };
    let Some((w, h)) = res.filter(|&(w, h)| is_ultrawide_aspect(w, h)) else {
        return;
    };
    let aspect = w as f32 / h as f32;
    let mode = match std::env::var("LARP_UW_CUTSCENES").ok().as_deref() {
        Some("original") => CutsceneFrame::Original,
        Some("fill") => CutsceneFrame::Fill,
        _ => CutsceneFrame::FullWidth,
    };
    CUTSCENE_FRAME.store(mode as u8, Ordering::Release);
    CUTSCENE_SCENE_ASPECT.store(aspect.to_bits(), Ordering::Release);
    if mode == CutsceneFrame::FullWidth {
        return;
    }
    let in_img = |rva: usize, len: usize| rva.checked_add(len).is_some_and(|e| e <= image_size);
    if !in_img(CUTSCENE_LENS_CALL_RVA, CUTSCENE_LENS_CALL_BYTES.len())
        || !in_img(CUTSCENE_LENS_RVA, 4)
        || !in_img(LETTERBOX_OVERRIDE_RVA, 1)
        || !in_img(LETTERBOX_RATIO_RVA, 4)
        || !in_img(LETTERBOX_OVERRIDE_RATIO_RVA, 4)
    {
        return;
    }
    // SAFETY: verified retail 1.0.2.1 call site before title threads start.
    match unsafe {
        larp_loader::call_site(
            base + CUTSCENE_LENS_CALL_RVA,
            &CUTSCENE_LENS_CALL_BYTES,
            cutscene_lens_hook as *const () as usize,
        )
    } {
        Ok(()) => tracing::info!(
            mode = ?mode,
            aspect,
            "letterbox: Q-0.8 ultrawide cutscene zoom hook installed"
        ),
        Err(e) => tracing::warn!("letterbox: Q-0.8 cutscene zoom hook skipped: {e}"),
    }
}

/// Aspect ratio threshold above 16:9 (~1.7955) to distinguish true ultrawide
/// outputs from 16:9 (1.7778) and 16:10 (1.6000) modes.
const ULTRAWIDE_ASPECT_MIN: f64 = (16.0 / 9.0) * 1.01;

/// Opt-in pause-map UI-plane mode (`LARP_UW_MAP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UwMapMode {
    /// Keep the legacy map coordinate path (default; zero change on 16:9).
    Legacy,
    /// Dedicated budget-checked 21:9 pause-map UI plane (`LARP_UW_MAP=plane`).
    Plane,
}

/// Parses `LARP_UW_MAP` (`"1" | "on" | "true" | "plane"` enable the dedicated UI plane).
pub fn parse_uw_map_mode(raw: Option<&str>) -> UwMapMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "plane") => UwMapMode::Plane,
        _ => UwMapMode::Legacy,
    }
}

/// Retail `1.0.2.1` pause-map hook signatures from `01-vodka` `4906a19a`
/// (`#1794/#2510/#5076`), verified read-only before UI-plane activation.
pub const PAUSE_MAP_SIGNATURES: [(&str, usize, &[u8]); 7] = [
    ("settings_apply", 0x1D7_0C40, &[0x41, 0x57]),
    ("map_cam", 0x0AC_A563, &[0xC4, 0xE3, 0x69, 0x21, 0xC3, 0x10]),
    ("map_overlays", 0x2A6_0E7D, &[0xC4, 0xE3, 0x41, 0x21, 0xF6, 0x10]),
    ("map_window", 0x183_3EA0, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x50]),
    ("cursor_x", 0x232_4701, &[0xC5, 0xFA, 0x10, 0x0B, 0x48, 0x8D, 0xB7, 0x40, 0x01, 0x00, 0x00]),
    ("cursor_y", 0x232_4714, &[0xC5, 0xFA, 0x10, 0x4B, 0x04]),
    (
        "cursor_draw",
        0x232_474A,
        &[0xC5, 0xFB, 0x10, 0x06, 0x48, 0x8D, 0x54, 0x24, 0x40, 0xC5, 0xF8, 0x29, 0x02],
    ),
];

/// Returns the measured dedicated pause-map UI plane extent for `LARP_UW_MAP=plane`.
/// Strictly restricted to Series X, hosted ultrawide, default HUD scale, and the
/// two reported 21:9 resolutions (`#1794`, `#2510`, `#5076`). Always `None` on 16:9.
pub fn uw_map_plane_size(
    output: (u32, u32),
    series_x: bool,
    hosted: bool,
    custom_hud_scale: bool,
    mode: UwMapMode,
) -> Option<(u32, u32)> {
    if mode != UwMapMode::Plane || !series_x || !hosted || custom_hud_scale {
        return None;
    }
    match output {
        (2560, 1080) => Some((5120, 2160)),
        (3440, 1440) => Some((5160, 2160)),
        _ => None,
    }
}

/// Computes the 64 KiB-tiled back-buffer + UI-plane pool budget (rounded up to
/// `2 MiB`), matching `hooks::ui_pool_bytes_for_layout` (`LARP_UW_MAP=plane`).
pub fn ui_plane_pool_budget(output: (u32, u32), ui_plane: (u32, u32)) -> u32 {
    if output.0 == 0 || output.1 == 0 || ui_plane.0 == 0 || ui_plane.1 == 0 {
        return 0;
    }
    let surface_64k = |(w, h): (u32, u32)| -> u64 {
        u64::from(w.div_ceil(128)) * u64::from(h.div_ceil(128)) * 65_536
    };
    let total = surface_64k(ui_plane) * 2 + surface_64k(output) * 2;
    total.next_multiple_of(2 << 20) as u32
}

/// Returns the approved `(ui_plane_size, budget_bytes)` once
/// `check_uw_map_plane_preflight` finishes signature & budget handoff.
#[allow(dead_code)]
pub fn approved_uw_map_budget() -> Option<((u32, u32), u32)> {
    let packed = APPROVED_UW_MAP_SIZE.load(Ordering::Acquire);
    let budget = APPROVED_UW_MAP_BUDGET.load(Ordering::Acquire);
    (packed != 0 && budget != 0).then_some(((packed as u32, (packed >> 32) as u32), budget))
}

/// Registers the retail `LETTERBOX_BLEND` (`0x98c_16cc`) base address after
/// verifying the retail build hash and `.data` range (`09-darner 3f015d91`).
pub fn register_letterbox_base(blake3_hex: &str, base: usize, image_size: usize) -> bool {
    const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
    if blake3_hex != RETAIL_BUILD {
        return false;
    }
    let Some(end) = LETTERBOX_BLEND_RVA.checked_add(std::mem::size_of::<f32>()) else {
        return false;
    };
    if base == 0 || end > image_size {
        return false;
    }
    LETTERBOX_BASE.store(base, Ordering::Release);
    larp_hle::planes::set_letterbox_probe(cutscene_bars);
    true
}

fn sanitize_blend(v: f32) -> f32 {
    if v.is_finite() && (0.0..=1.0).contains(&v) { v } else { 0.0 }
}

/// Reads the retail `LETTERBOX_BLEND` (`0x98c_16cc`) cutscene bar progress
/// (`0.0` none .. `1.0` full) for `larp_gpu::planes::set_letterbox_probe`.
#[allow(dead_code)]
pub fn cutscene_bars() -> f32 {
    let base = LETTERBOX_BASE.load(Ordering::Acquire);
    if base == 0 {
        return 0.0;
    }
    // SAFETY: `LETTERBOX_BASE` is stored only for byte-verified retail 1.0.2.1
    // after checking `LETTERBOX_BLEND_RVA + 4 <= image_size`.
    let v = unsafe { ((base + LETTERBOX_BLEND_RVA) as *const f32).read_unaligned() };
    sanitize_blend(v)
}

/// Fail-closed gate from `01-vodka` `4906a19a`: a dedicated ultrawide UI plane
/// is approved only once host back-buffer budgets and pause-map hooks agree.
pub fn approve_ui_plane(
    ui_plane: Option<(u32, u32)>,
    budget_ready: bool,
    series_x: bool,
    map_hooks_ready: bool,
) -> Option<(u32, u32)> {
    let size = ui_plane?;
    (budget_ready && series_x && map_hooks_ready).then_some(size)
}

/// Verifies every retail pause-map signature window within `image_size`.
pub fn verify_pause_map_signatures<FRead>(
    image_size: usize,
    mut read_bytes: FRead,
) -> Result<(), String>
where
    FRead: FnMut(usize, usize) -> Option<Vec<u8>>,
{
    for (name, rva, want) in PAUSE_MAP_SIGNATURES {
        let Some(end) = rva.checked_add(want.len()) else {
            return Err(format!("uw_map: {name} offset {rva:#x} overflows"));
        };
        if end > image_size {
            return Err(format!("uw_map: {name} at title+{rva:#x}..{end:#x} exceeds image size {image_size:#x}"));
        }
        let Some(got) = read_bytes(rva, want.len()) else {
            return Err(format!("uw_map: could not read {name} at title+{rva:#x}"));
        };
        if got.as_slice() != want {
            return Err(format!("uw_map: {name} bytes at title+{rva:#x} do not match retail 1.0.2.1"));
        }
    }
    Ok(())
}

/// Verifies and grows the title's `backbuffer_budget` (`mov eax/ecx, imm32`)
/// slot so it holds at least `required_bytes` without ever shrinking an
/// existing budget or overwriting a `call_stub`. Returns `(effective_bytes, patched)`.
fn ensure_ui_pool_budget<FRead, FPatch>(
    slot: (usize, u8, u32),
    required_bytes: u32,
    image_size: usize,
    mut read_bytes: FRead,
    mut apply_patch: FPatch,
) -> Result<(u32, bool), String>
where
    FRead: FnMut(usize, usize) -> Option<Vec<u8>>,
    FPatch: FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
{
    let (rva, opcode, _stock) = slot;
    if required_bytes == 0 || required_bytes > MAX_UI_PLANE_BUDGET_BYTES {
        return Err(format!(
            "uw_map: UI plane budget {required_bytes:#x} out of range (1..={MAX_UI_PLANE_BUDGET_BYTES:#x})"
        ));
    }
    let Some(end) = rva.checked_add(5) else {
        return Err(format!("uw_map: backbuffer_budget offset {rva:#x} overflows"));
    };
    if end > image_size {
        return Err(format!(
            "uw_map: backbuffer_budget at title+{rva:#x}..{end:#x} exceeds image size {image_size:#x}"
        ));
    }
    let Some(old) = read_bytes(rva, 5) else {
        return Err(format!("uw_map: could not read backbuffer_budget at title+{rva:#x}"));
    };
    if old.len() != 5 || old[0] != opcode {
        return Err(format!(
            "uw_map: backbuffer_budget opcode at title+{rva:#x} is {:#x}, expected {opcode:#x}",
            old.first().copied().unwrap_or(0)
        ));
    }
    let current = u32::from_le_bytes([old[1], old[2], old[3], old[4]]);
    if current >= required_bytes {
        return Ok((current, false));
    }
    let mut new = [opcode, 0, 0, 0, 0];
    new[1..].copy_from_slice(&required_bytes.to_le_bytes());
    apply_patch(rva, &old, &new)?;
    Ok((required_bytes, true))
}

fn check_uw_map_plane_preflight(
    blake3_hex: &str,
    base: usize,
    image_size: usize,
    res: Option<(u32, u32)>,
) {
    let raw = std::env::var("LARP_UW_MAP").ok();
    let mode = parse_uw_map_mode(raw.as_deref());
    if mode != UwMapMode::Plane {
        return;
    }
    let Some(output) = res else {
        tracing::info!("letterbox: LARP_UW_MAP=plane ignored (output resolution unknown)");
        return;
    };
    let series_x = larp_hle::console::current() == larp_hle::console::Console::SeriesX;
    let Some(ui_plane) = uw_map_plane_size(output, series_x, true, false, mode) else {
        tracing::info!(
            width = output.0,
            height = output.1,
            series_x,
            "letterbox: LARP_UW_MAP=plane not applicable for this layout (keeping legacy map)"
        );
        return;
    };
    let Some(slot) = larp_game::hooks::hooks(blake3_hex)
        .and_then(|h| h.capacities)
        .map(|c| c.backbuffer_budget[1])
    else {
        tracing::warn!(
            "letterbox: LARP_UW_MAP=plane has no backbuffer_budget entry for this build; keeping legacy ultrawide map path"
        );
        return;
    };
    let sig_ok = verify_pause_map_signatures(image_size, |rva, len| {
        // SAFETY: `rva + len <= image_size` was checked above; image is mapped before title start.
        let slice = unsafe { core::slice::from_raw_parts((base + rva) as *const u8, len) };
        Some(slice.to_vec())
    });
    match sig_ok {
        Ok(()) => {
            let budget_bytes = ui_plane_pool_budget(output, ui_plane);
            let budget_res = ensure_ui_pool_budget(
                slot,
                budget_bytes,
                image_size,
                |rva, len| {
                    // SAFETY: `rva + len <= image_size` verified inside `ensure_ui_pool_budget`.
                    let slice = unsafe { core::slice::from_raw_parts((base + rva) as *const u8, len) };
                    Some(slice.to_vec())
                },
                |rva, old, new| {
                    // SAFETY: mapped image before title threads start; opcode & bounds verified above.
                    unsafe { larp_loader::patch(base + rva, old, new) }.map_err(|e| e.to_string())
                },
            );
            let (effective_bytes, patched, budget_ready) = match budget_res {
                Ok((eff, patched)) => {
                    if patched
                        && UI_POOL_CHECK_RVA.checked_add(2).is_some_and(|end| end <= image_size)
                    {
                        // SAFETY: bounds checked above; relax <=2 MiB slack assert to match `hooks::ui_pool_for_resolution`.
                        if let Err(e) = unsafe {
                            larp_loader::patch(base + UI_POOL_CHECK_RVA, &[0x76, 0x01], &[0xeb, 0x01])
                        } {
                            tracing::warn!(
                                "letterbox: UI pool slack check at title+{UI_POOL_CHECK_RVA:#x} not patched: {e}"
                            );
                        }
                    }
                    (eff, patched, eff >= budget_bytes && eff <= MAX_UI_PLANE_BUDGET_BYTES)
                }
                Err(why) => {
                    tracing::warn!("letterbox: {why}; keeping legacy ultrawide map path");
                    (0, false, false)
                }
            };
            if let Some(approved) = approve_ui_plane(Some(ui_plane), budget_ready, series_x, true) {
                APPROVED_UW_MAP_SIZE.store(
                    u64::from(approved.0) | (u64::from(approved.1) << 32),
                    Ordering::Release,
                );
                APPROVED_UW_MAP_BUDGET.store(effective_bytes, Ordering::Release);
                tracing::info!(
                    output = %format!("{}x{}", output.0, output.1),
                    ui_plane = %format!("{}x{}", approved.0, approved.1),
                    budget_mb = effective_bytes >> 20,
                    slot_rva = %format_args!("{:#x}", slot.0),
                    patched,
                    "letterbox: Stage 0 LARP_UW_MAP=plane approved with {} MiB UI plane back-buffer budget (patched={patched})",
                    effective_bytes >> 20
                );
            } else {
                tracing::warn!(
                    output = %format!("{}x{}", output.0, output.1),
                    budget_mb = budget_bytes >> 20,
                    "letterbox: LARP_UW_MAP=plane budget check failed; keeping legacy ultrawide map path"
                );
            }
        }
        Err(why) => {
            tracing::warn!("letterbox: {why}; keeping legacy ultrawide map path");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Auto,
    Always,
    Off,
}

fn parse_one(value: Option<&str>) -> Option<Result<Mode, String>> {
    let raw = value?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(match trimmed.to_ascii_lowercase().as_str() {
        "auto" => Ok(Mode::Auto),
        "1" | "on" | "true" | "yes" | "always" => Ok(Mode::Always),
        "0" | "off" | "false" | "no" => Ok(Mode::Off),
        _ => Err(format!("unrecognised letterbox setting {raw:?}")),
    })
}

fn resolve_mode(primary: Option<&str>, alias: Option<&str>) -> Result<Mode, String> {
    if let Some(res) = parse_one(primary) {
        return res;
    }
    if let Some(res) = parse_one(alias) {
        return res;
    }
    Ok(Mode::Auto)
}

fn is_ultrawide_aspect(width: u32, height: u32) -> bool {
    height > 0 && (f64::from(width) / f64::from(height)) > ULTRAWIDE_ASPECT_MIN
}

fn should_apply(mode: Mode, output_resolution: Option<(u32, u32)>) -> bool {
    match mode {
        Mode::Always => true,
        Mode::Off => false,
        Mode::Auto => output_resolution.is_some_and(|(w, h)| is_ultrawide_aspect(w, h)),
    }
}

/// Checks all three signature windows (`before`, `patch.old`, `after`) within
/// `image_size` and invokes `apply_patch` only if every byte matches verbatim.
fn verify_and_patch<FRead, FPatch>(
    lb: Letterbox,
    image_size: usize,
    mut read_bytes: FRead,
    mut apply_patch: FPatch,
) -> Result<(), String>
where
    FRead: FnMut(usize, usize) -> Option<Vec<u8>>,
    FPatch: FnMut(usize, &[u8], &[u8]) -> Result<(), String>,
{
    let checks: [(&str, usize, &[u8]); 3] = [
        ("before", lb.before.0, lb.before.1),
        ("patch", lb.patch.rva, lb.patch.old),
        ("after", lb.after.0, lb.after.1),
    ];
    for (name, rva, want) in checks {
        let Some(end) = rva.checked_add(want.len()) else {
            return Err(format!("{name} offset {rva:#x} overflows"));
        };
        if end > image_size {
            return Err(format!("{name} at title+{rva:#x}..{end:#x} exceeds image size {image_size:#x}"));
        }
        let Some(got) = read_bytes(rva, want.len()) else {
            return Err(format!("could not read {name} at title+{rva:#x}"));
        };
        if got.as_slice() != want {
            return Err(format!("{name} bytes at title+{rva:#x} do not match this build"));
        }
    }
    apply_patch(lb.patch.rva, lb.patch.old, lb.patch.new)
}

/// Applies the cutscene letterbox removal patch before title code runs when
/// enabled (or auto-enabled on an ultrawide output resolution).
pub fn install(blake3_hex: &str, base: usize, image_size: usize) {
    let primary = std::env::var("LARP_NO_LETTERBOX").ok();
    let alias = std::env::var("LARP_ULTRAWIDE_LETTERBOX").ok();
    let mode = match resolve_mode(primary.as_deref(), alias.as_deref()) {
        Ok(m) => m,
        Err(why) => {
            tracing::warn!("letterbox: {why}; falling back to auto");
            Mode::Auto
        }
    };
    let res = larp_core::NATIVE_OUTPUT
        .get()
        .copied()
        .or_else(larp_hle::settings::requested_resolution);
    if register_letterbox_base(blake3_hex, base, image_size) {
        tracing::info!(
            rva = format_args!("{LETTERBOX_BLEND_RVA:#x}"),
            "letterbox: registered retail LETTERBOX_BLEND probe for 21:9/32:9 cutscene bars"
        );
        install_cutscene_zoom(base, image_size, res);
    }
    check_uw_map_plane_preflight(blake3_hex, base, image_size, res);
    // NS3-0.9: When no explicit resolution was set (default Series X 4K) and FG/HDR/Warp
    // is active, `run.rs` skips `ui_pool_for_resolution`; activate the 128 MiB pool +
    // 2-plane UI switch (`+0x638 = 1`) here before title threads start.
    let _ = crate::hooks::ensure_two_plane_ui_for_default_4k(blake3_hex, base, image_size);
    if !should_apply(mode, res) {
        if mode == Mode::Off {
            tracing::info!("letterbox: removal disabled by env");
        }
        return;
    }

    let Some(lb) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.letterbox) else {
        tracing::debug!("letterbox: no patch entry for this build");
        return;
    };

    let result = verify_and_patch(
        lb,
        image_size,
        |rva, len| {
            // SAFETY: `rva + len <= image_size` was checked above; image is mapped
            // at `base` and no title thread is running yet.
            let slice = unsafe { core::slice::from_raw_parts((base + rva) as *const u8, len) };
            Some(slice.to_vec())
        },
        |rva, old, new| {
            // SAFETY: all 3 signature windows verified above before title threads start.
            unsafe { larp_loader::patch(base + rva, old, new) }.map_err(|e| e.to_string())
        },
    );

    match result {
        Ok(()) => {
            let reason = match (mode, res) {
                (Mode::Always, _) => "forced by env".to_owned(),
                (Mode::Auto, Some((w, h))) => format!("auto for {w}x{h} ultrawide"),
                _ => "enabled".to_owned(),
            };
            tracing::info!(
                "letterbox: cutscene letterbox bars removed at title+{:#x} ({reason})",
                lb.patch.rva
            );
        }
        Err(why) => {
            tracing::warn!("letterbox: {why}; leaving cutscene letterboxing untouched");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_resolution_and_precedence() {
        assert_eq!(resolve_mode(None, None), Ok(Mode::Auto));
        assert_eq!(resolve_mode(Some(""), Some("")), Ok(Mode::Auto));
        assert_eq!(resolve_mode(Some("auto"), None), Ok(Mode::Auto));
        assert_eq!(resolve_mode(Some("1"), None), Ok(Mode::Always));
        assert_eq!(resolve_mode(Some("on"), None), Ok(Mode::Always));
        assert_eq!(resolve_mode(Some("0"), None), Ok(Mode::Off));
        assert_eq!(resolve_mode(Some("off"), None), Ok(Mode::Off));
        // Alias works when primary is unset or empty.
        assert_eq!(resolve_mode(None, Some("1")), Ok(Mode::Always));
        assert_eq!(resolve_mode(Some(""), Some("off")), Ok(Mode::Off));
        // Primary takes precedence over alias.
        assert_eq!(resolve_mode(Some("0"), Some("1")), Ok(Mode::Off));
        assert_eq!(resolve_mode(Some("1"), Some("0")), Ok(Mode::Always));
        assert!(resolve_mode(Some("maybe"), None).is_err());
    }

    #[test]
    fn ultrawide_aspect_detection() {
        assert!(!is_ultrawide_aspect(1920, 1080));
        assert!(!is_ultrawide_aspect(2560, 1440));
        assert!(!is_ultrawide_aspect(3840, 2160));
        assert!(!is_ultrawide_aspect(2560, 1600));
        assert!(!is_ultrawide_aspect(3440, 0));
        assert!(is_ultrawide_aspect(2560, 1080));
        assert!(is_ultrawide_aspect(3440, 1440));
        assert!(is_ultrawide_aspect(3840, 1600));
        assert!(is_ultrawide_aspect(5120, 1440));
        assert!(is_ultrawide_aspect(5120, 2160));

        assert!(!should_apply(Mode::Auto, None));
        assert!(!should_apply(Mode::Auto, Some((3840, 2160))));
        assert!(should_apply(Mode::Auto, Some((3440, 1440))));
        assert!(should_apply(Mode::Auto, Some((5120, 1440))));
        assert!(should_apply(Mode::Auto, Some((5120, 2160))));
        assert!(should_apply(Mode::Always, Some((1920, 1080))));
        assert!(should_apply(Mode::Always, None));
        assert!(!should_apply(Mode::Off, Some((3440, 1440))));
    }

    #[test]
    fn verify_and_patch_checks_all_three_windows_before_writing() {
        let lb = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
            .and_then(|h| h.letterbox)
            .expect("1.0.2.1 letterbox entry");
        let base_rva = lb.before.0;
        let image_size = lb.after.0 + lb.after.1.len() + 16;

        let mut buf = vec![0u8; image_size - base_rva];
        buf[lb.before.0 - base_rva..lb.before.0 - base_rva + lb.before.1.len()]
            .copy_from_slice(lb.before.1);
        buf[lb.patch.rva - base_rva..lb.patch.rva - base_rva + lb.patch.old.len()]
            .copy_from_slice(lb.patch.old);
        buf[lb.after.0 - base_rva..lb.after.0 - base_rva + lb.after.1.len()]
            .copy_from_slice(lb.after.1);

        // Matching image writes `patch.new` cleanly.
        let mut applied = Vec::new();
        let res = verify_and_patch(
            lb,
            image_size,
            |rva, len| Some(buf[rva - base_rva..rva - base_rva + len].to_vec()),
            |rva, _old, new| {
                applied.push((rva, new.to_vec()));
                Ok(())
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(applied, vec![(lb.patch.rva, lb.patch.new.to_vec())]);

        // Corrupting `after` must prevent writing the patch.
        buf[lb.after.0 - base_rva] ^= 0xFF;
        applied.clear();
        let res = verify_and_patch(
            lb,
            image_size,
            |rva, len| Some(buf[rva - base_rva..rva - base_rva + len].to_vec()),
            |rva, _old, new| {
                applied.push((rva, new.to_vec()));
                Ok(())
            },
        );
        assert!(res.is_err());
        assert!(applied.is_empty());
    }

    #[test]
    fn uw_map_plane_only_enables_on_supported_21_9_series_x_layouts() {
        assert_eq!(parse_uw_map_mode(None), UwMapMode::Legacy);
        assert_eq!(parse_uw_map_mode(Some("")), UwMapMode::Legacy);
        assert_eq!(parse_uw_map_mode(Some("0")), UwMapMode::Legacy);
        assert_eq!(parse_uw_map_mode(Some("off")), UwMapMode::Legacy);
        assert_eq!(parse_uw_map_mode(Some("false")), UwMapMode::Legacy);
        assert_eq!(parse_uw_map_mode(Some("legacy")), UwMapMode::Legacy);
        assert_eq!(parse_uw_map_mode(Some("1")), UwMapMode::Plane);
        assert_eq!(parse_uw_map_mode(Some("on")), UwMapMode::Plane);
        assert_eq!(parse_uw_map_mode(Some("ON")), UwMapMode::Plane);
        assert_eq!(parse_uw_map_mode(Some("true")), UwMapMode::Plane);
        assert_eq!(parse_uw_map_mode(Some(" TRUE ")), UwMapMode::Plane);
        assert_eq!(parse_uw_map_mode(Some("plane")), UwMapMode::Plane);
        assert_eq!(parse_uw_map_mode(Some(" PLANE ")), UwMapMode::Plane);

        // Supported Series X 21:9 layouts with default HUD scale.
        assert_eq!(
            uw_map_plane_size((2560, 1080), true, true, false, UwMapMode::Plane),
            Some((5120, 2160))
        );
        assert_eq!(
            uw_map_plane_size((3440, 1440), true, true, false, UwMapMode::Plane),
            Some((5160, 2160))
        );
        // Zero regression on 16:9, Series S, custom HUD scale, unhosted, or Legacy mode.
        for output in [(1920, 1080), (2560, 1440), (3840, 2160), (2560, 1600), (5120, 1440)] {
            assert_eq!(uw_map_plane_size(output, true, true, false, UwMapMode::Plane), None, "{output:?}");
        }
        assert_eq!(uw_map_plane_size((3440, 1440), false, true, false, UwMapMode::Plane), None);
        assert_eq!(uw_map_plane_size((3440, 1440), true, false, false, UwMapMode::Plane), None);
        assert_eq!(uw_map_plane_size((3440, 1440), true, true, true, UwMapMode::Plane), None);
        assert_eq!(uw_map_plane_size((3440, 1440), true, true, false, UwMapMode::Legacy), None);
    }

    #[test]
    fn approve_ui_plane_requires_budget_series_x_and_map_hooks() {
        let ui = Some((5160, 2160));
        assert_eq!(approve_ui_plane(ui, true, true, true), ui);
        assert_eq!(approve_ui_plane(ui, false, true, true), None);
        assert_eq!(approve_ui_plane(ui, true, false, true), None);
        assert_eq!(approve_ui_plane(ui, true, true, false), None);
        assert_eq!(approve_ui_plane(None, true, true, true), None);
    }

    #[test]
    fn pause_map_signature_preflight_checks_every_site() {
        let max_end = PAUSE_MAP_SIGNATURES
            .iter()
            .map(|&(_, rva, bytes)| rva + bytes.len())
            .max()
            .unwrap();
        let res = verify_pause_map_signatures(max_end, |rva, len| {
            PAUSE_MAP_SIGNATURES
                .iter()
                .find(|&&(_, s_rva, bytes)| s_rva == rva && bytes.len() == len)
                .map(|&(_, _, bytes)| bytes.to_vec())
        });
        assert_eq!(res, Ok(()));

        // Corrupting any single site fails closed.
        let bad = verify_pause_map_signatures(max_end, |rva, len| {
            PAUSE_MAP_SIGNATURES
                .iter()
                .find(|&&(_, s_rva, bytes)| s_rva == rva && bytes.len() == len)
                .map(|&(name, _, bytes)| {
                    let mut v = bytes.to_vec();
                    if name == "map_window" {
                        v[0] ^= 0xFF;
                    }
                    v
                })
        });
        assert!(bad.is_err());
        assert!(verify_pause_map_signatures(max_end - 1, |_, _| Some(vec![])).is_err());
    }

    #[test]
    fn uw_map_plane_budget_and_letterbox_blend_registration() {
        // 2560x1080 -> 5120x2160 = ((40*17)*2 + (20*9)*2) * 64 KiB = 107.5 -> 108 MiB.
        assert_eq!(ui_plane_pool_budget((2560, 1080), (5120, 2160)), 108 << 20);
        // 3440x1440 -> 5160x2160 = ((41*17)*2 + (27*12)*2) * 64 KiB = 127.625 -> 128 MiB.
        assert_eq!(ui_plane_pool_budget((3440, 1440), (5160, 2160)), 128 << 20);
        assert_eq!(ui_plane_pool_budget((0, 1440), (5160, 2160)), 0);

        const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
        assert!(!register_letterbox_base("wrong", 0x1000, LETTERBOX_BLEND_RVA + 16));
        assert!(!register_letterbox_base(RETAIL, 0x1000, LETTERBOX_BLEND_RVA + 2));
        assert!(!register_letterbox_base(RETAIL, 0, LETTERBOX_BLEND_RVA + 16));
        assert_eq!(sanitize_blend(f32::NAN), 0.0);
        assert_eq!(sanitize_blend(-0.1), 0.0);
        assert_eq!(sanitize_blend(1.1), 0.0);
        assert_eq!(sanitize_blend(0.75), 0.75);
    }

    #[test]
    fn ensure_ui_pool_budget_grows_without_shrinking_and_fails_closed() {
        const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
        let slot = larp_game::hooks::hooks(RETAIL)
            .and_then(|h| h.capacities)
            .expect("retail capacities")
            .backbuffer_budget[1];
        assert_eq!(slot, (0x247_AD4A, 0xB9, 0x0400_0000));
        assert_eq!(larp_game::settings::ui_plane(2560, 1080), (5120, 2160));
        assert_eq!(larp_game::settings::ui_plane(3440, 1440), (5160, 2160));

        let img_size = slot.0 + 16;
        let encode = |op: u8, val: u32| {
            let mut b = vec![op];
            b.extend_from_slice(&val.to_le_bytes());
            b
        };

        // Pre-patched by `ultrawide_output` (106 MiB) -> grown to 128 MiB for 3440x1440 plane.
        let need_1440 = ui_plane_pool_budget((3440, 1440), larp_game::settings::ui_plane(3440, 1440));
        let mut applied = Vec::new();
        let res = ensure_ui_pool_budget(
            slot,
            need_1440,
            img_size,
            |rva, len| (rva == slot.0 && len == 5).then(|| encode(slot.1, 106 << 20)),
            |rva, _old, new| {
                applied.push((rva, new.to_vec()));
                Ok(())
            },
        );
        assert_eq!(res, Ok((128 << 20, true)));
        assert_eq!(applied, vec![(slot.0, encode(slot.1, 128 << 20))]);

        // Already larger budget (140 MiB) is preserved without shrinking.
        applied.clear();
        let res = ensure_ui_pool_budget(
            slot,
            108 << 20,
            img_size,
            |_, _| Some(encode(slot.1, 140 << 20)),
            |rva, _old, new| {
                applied.push((rva, new.to_vec()));
                Ok(())
            },
        );
        assert_eq!(res, Ok((140 << 20, false)));
        assert!(applied.is_empty());

        // Unexpected opcode (e.g. `call_stub` `0xE8`) fails closed.
        assert!(ensure_ui_pool_budget(
            slot,
            128 << 20,
            img_size,
            |_, _| Some(encode(0xE8, 0x1234)),
            |_, _, _| Ok(()),
        )
        .is_err());
        // Out-of-bounds image size and oversized budget fail closed.
        assert!(ensure_ui_pool_budget(
            slot,
            128 << 20,
            slot.0 + 4,
            |_, _| Some(encode(slot.1, 64 << 20)),
            |_, _, _| Ok(()),
        )
        .is_err());
        assert!(ensure_ui_pool_budget(
            slot,
            MAX_UI_PLANE_BUDGET_BYTES + 1,
            img_size,
            |_, _| Some(encode(slot.1, 64 << 20)),
            |_, _, _| Ok(()),
        )
        .is_err());
    }
}
