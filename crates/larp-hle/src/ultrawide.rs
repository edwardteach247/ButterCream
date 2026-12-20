//! Clean-room ultrawide and `16:10` viewport/HUD hooks (PEG-22, retail build
//! `1.0.2.1` only):
//!
//! 1. Director frustum aspect at `0x0073_7D0D` (`call 0x0073_C0D0`): returns
//!    `OUTPUT_ASPECT` (`0x0A94_3960`, falling back to the configured output
//!    aspect if uninitialized) when the output aspect is non-16:9, preventing
//!    21:9/32:9 side entity culling.
//! 2. `16:10` Hor+ / optical-zoom-safe `tan(vfov/2)` at `0x0073_7BA6`
//!    (`call 0x053A_F7F0`): after the frame copy writes `[rcx + 0x1D0]`
//!    (`+0x180 + 0x50`, vertical FOV in degrees read immediately at
//!    `0x0073_7D16`), widens vertical FOV on narrow (`< 16:9`) aspects via
//!    [`crate::fov::widened_by_factor`] so horizontal FOV matches 16:9 while
//!    sniper/optical zoom (`<= 20°`) is never distorted.
//! 3. 2-site `uiSafezone` verification/anchoring wrappers (`0x01F6_9E02` ->
//!    `0x005C_61A0` and `0x012A_5051` -> `0x007B_D520`, preserving the
//!    `0x01E0_FD30` refresh write untouched) paired with 6-edge HUD anchor math
//!    ([`HudAnchorMode`]: `Auto`, `Safe16x9`, `FullWidth`) and zero oversized UI
//!    RT VRAM bloat (keeps the `3840x2160` legacy stage, `emit/tiles.rs`
//!    `>4096 px` fix, and Bink 16:9 pillarbox in `letterbox.rs`).
//!
//! Strictly fail-closed: verifies the `1.0.2.1` build digest prefix and exact
//! instruction bytes at every site before patching, and performs zero byte
//! patches on standard 16:9 displays (`2560x1440`, `1920x1080`, `3840x2160`).
//!
//! On ultrawide (`> 16:9`) displays with `Auto`/`Safe16x9` anchoring and all
//! extra `uiSafezone` / `Viewbox` ABI byte signatures verified,
//! `safezone_1_wrapper` intercepts the caller's synchronous layout visitor to
//! anchor edge-aligned `Viewbox` HUD rectangles inside the centered 16:9 safe
//! span computed by [`compute_hud_anchors`], and `safezone_2_wrapper` applies
//! non-compounding design-pixel scaling when `output < 3840x2160`. At 16:9,
//! `HudAnchorMode::FullWidth`, or if any extra ABI check fails, both wrappers
//! forward arguments completely unmodified.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// First 16 hex digits of supported retail build `1.0.2.1`'s BLAKE3 digest.
const SUPPORTED_BUILD: &str = "b99f876b74d4a77f";

/// Reference 16:9 aspect ratio and tolerance band where hooks remain exact no-ops.
pub const STOCK_ASPECT: f32 = 16.0 / 9.0;
const ASPECT_EPS: f32 = 0.01;
const MIN_VALID_ASPECT: f32 = 0.5;
const MAX_VALID_ASPECT: f32 = 6.0;

/// Legacy 16:9 UI render-target size kept unchanged to avoid VRAM bloat.
pub const UI_RT_NO_BLOAT: (u32, u32) = (3840, 2160);

/// Site 1: `0x140737D0D: call 0x14073C0D0` (returns constant `16.0/9.0` in `xmm0`).
const FRUSTUM_ASPECT_SITE: usize = 0x0073_7D0D;
const FRUSTUM_ASPECT_TARGET: usize = 0x0073_C0D0;
const FRUSTUM_ASPECT_OLD: [u8; 5] = [0xE8, 0xBE, 0x43, 0x00, 0x00];
/// Title global storing the active output aspect (`f32`).
const OUTPUT_ASPECT_RVA: usize = 0x0A94_3960;

/// Site 2: `0x140737BA6: call 0x1453AF7F0` (syncs `[rcx+0x20]` -> `[rcx+0x180]`,
/// leaving vertical FOV degrees at `[rcx+0x1D0]` for `tanf(vfov/2)` at `+0x737D26`).
const VFOV_SYNC_SITE: usize = 0x0073_7BA6;
const VFOV_SYNC_TARGET: usize = 0x053A_F7F0;
const VFOV_SYNC_OLD: [u8; 5] = [0xE8, 0x45, 0x7C, 0xC7, 0x04];
const VIEWPORT_VFOV_OFF: usize = 0x1D0;

/// Site 3a: `0x141F69E02: call 0x1405C61A0` (UI safezone node-tree walk).
const SAFEZONE_SITE_1: usize = 0x01F6_9E02;
const SAFEZONE_TARGET_1: usize = 0x005C_61A0;
const SAFEZONE_OLD_1: [u8; 5] = [0xE8, 0x99, 0xC3, 0x65, 0xFE];

/// Site 3b: `0x1412A5051: call 0x1407BD520` (UI safezone scale pair computation).
const SAFEZONE_SITE_2: usize = 0x012A_5051;
const SAFEZONE_TARGET_2: usize = 0x007B_D520;
const SAFEZONE_OLD_2: [u8; 5] = [0xE8, 0xCA, 0x84, 0x51, 0xFF];

/// Preserved refresh write (`vmovups [rsi + 0x114], xmm0`) — verified read-only, never patched.
const SAFEZONE_REFRESH_SITE: usize = 0x01E0_FD30;
const SAFEZONE_REFRESH_EXPECTED: [u8; 8] = [0xC5, 0xF8, 0x11, 0x86, 0x14, 0x01, 0x00, 0x00];

/// Retail `1.0.2.1` runtime UI output dimension globals and vtables for
/// clean-room fail-closed `uiSafezone` visitor anchoring.
const UI_WIDTH_RVA: usize = 0x092D_7924;
const UI_HEIGHT_RVA: usize = 0x092D_7928;
const SAFEZONE_VTABLE_RVA: usize = 0x061A_16D0;
const VIEWBOX_VTABLE_RVA: usize = 0x0631_2440;
const VIEWBOX_PARAMS_VTABLE_RVA: usize = 0x0630_FF60;
const SAFEZONE_VISIT_THUNK_RVA: usize = 0x022C_2A90;
const SAFEZONE_VISITOR_BUILD_RVA: usize = 0x01F6_9DEC;
const SAFEZONE_VISITOR_BUILD_EXPECTED: [u8; 7] = [0x48, 0x89, 0x02, 0x4C, 0x89, 0x42, 0x08];
const SAFEZONE_VISITOR_CALL_RVA: usize = 0x005C_633A;
const SAFEZONE_VISITOR_CALL_EXPECTED: [u8; 10] = [0x48, 0x8B, 0x0E, 0x48, 0x8B, 0x46, 0x08, 0x48, 0x85, 0xC9];
const SAFEZONE_VISIT_THUNK_EXPECTED: [u8; 6] = [0x48, 0x89, 0xD1, 0x4C, 0x89, 0xC2];

/// Title `uiSafezone` struct field offsets (`1.0.2.1`, verified read-only).
const SAFEZONE_SAFE_RATIOS_OFF: usize = 0x1F0;
const VIEWBOX_ACTIVE_FLAG_OFF: usize = 0x155;
const VIEWBOX_DESIGN_SIZE_OFF: usize = 0x48;
const VIEWBOX_PARAMS_PTR_OFF: usize = 0xE8;
const VIEWBOX_AXES_MODE_OFF: usize = 0x58;
const VIEWBOX_PARAMS_DIRS_OFF: usize = 0x18;

/// Edge-alignment matching tolerance in output pixels.
const EDGE_ALIGN_EPS_PX: f32 = 2.0;

static BASE: AtomicUsize = AtomicUsize::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static SAFEZONE_ABI_VERIFIED: AtomicBool = AtomicBool::new(false);
static CONFIGURED_RES: AtomicU64 = AtomicU64::new(0);
static ANCHOR_MODE: AtomicU32 = AtomicU32::new(HudAnchorMode::Auto as u32);

/// HUD horizontal anchoring policy on non-16:9 displays (`LARP_HUD_ANCHOR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum HudAnchorMode {
    /// Exact no-op on 16:9 and 16:10; centered 16:9 safe box on ultrawide (>16:9).
    Auto = 0,
    /// Keeps HUD elements inside the centered 16:9 safe zone on ultrawide.
    Safe16x9 = 1,
    /// Anchors HUD elements across the full output width with zero UI RT bloat.
    FullWidth = 2,
}

impl HudAnchorMode {
    pub fn parse(raw: Option<&str>) -> Self {
        let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Auto;
        };
        match text.to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "16:9" | "safe" | "safe16x9" | "safe_16x9" | "centered" => Self::Safe16x9,
            "full" | "fullwidth" | "full_width" | "full-width" | "edges" => Self::FullWidth,
            _ => {
                tracing::warn!(value = text, "ultrawide: unrecognized LARP_HUD_ANCHOR; using auto");
                Self::Auto
            }
        }
    }

    fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Safe16x9,
            2 => Self::FullWidth,
            _ => Self::Auto,
        }
    }
}

/// Normalized 6-edge HUD anchor rectangle (`[0.0..=1.0]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafezoneAnchors {
    pub left: f32,
    pub right: f32,
    pub top: f32,
    pub bottom: f32,
    pub center_x: f32,
    pub center_y: f32,
    pub safe_width: f32,
    pub safe_height: f32,
    pub pad_x: f32,
}

/// Returns the active [`HudAnchorMode`] chosen via `LARP_HUD_ANCHOR` or [`set_hud_anchor_mode`].
pub fn hud_anchor_mode() -> HudAnchorMode {
    HudAnchorMode::from_u32(ANCHOR_MODE.load(Ordering::Acquire))
}

/// Updates the active [`HudAnchorMode`] live.
pub fn set_hud_anchor_mode(mode: HudAnchorMode) {
    ANCHOR_MODE.store(mode as u32, Ordering::Release);
}

/// Returns whether the output resolution has a valid aspect distinct from 16:9.
pub fn is_non_16x9(aspect: f32) -> bool {
    aspect.is_finite()
        && (MIN_VALID_ASPECT..=MAX_VALID_ASPECT).contains(&aspect)
        && (aspect - STOCK_ASPECT).abs() > ASPECT_EPS
}

fn res_aspect(res: Option<(u32, u32)>) -> Option<f32> {
    let (w, h) = res?;
    if w == 0 || h == 0 {
        return None;
    }
    let aspect = w as f32 / h as f32;
    (aspect.is_finite() && (MIN_VALID_ASPECT..=MAX_VALID_ASPECT).contains(&aspect))
        .then_some(aspect)
}

fn pack_res(res: (u32, u32)) -> u64 {
    u64::from(res.0) | (u64::from(res.1) << 32)
}

fn unpack_res(packed: u64) -> Option<(u32, u32)> {
    (packed != 0).then_some((packed as u32, (packed >> 32) as u32))
}

/// Pure frustum aspect calculation for `0x0073_7D0D`.
/// Returns `None` on standard 16:9 or when disabled (caller delegates to stock `0x0073_C0D0`).
pub fn frustum_aspect_override(
    configured_res: Option<(u32, u32)>,
    live_output_aspect: f32,
    enabled: bool,
) -> Option<f32> {
    if !enabled {
        return None;
    }
    let cfg_aspect = res_aspect(configured_res)?;
    if !is_non_16x9(cfg_aspect) {
        return None;
    }
    if live_output_aspect.is_finite()
        && (MIN_VALID_ASPECT..=MAX_VALID_ASPECT).contains(&live_output_aspect)
    {
        Some(live_output_aspect)
    } else {
        Some(cfg_aspect)
    }
}

/// Pure `16:10` Hor+ / optical-zoom-safe vertical FOV adjustment for `0x0073_7BA6`.
/// Leaves `16:9` and ultrawide (`> 16:9`) untouched; tapers via [`crate::fov::widened_by_factor`]
/// so sniper/optical zoom (`<= 20°`) is preserved verbatim.
pub fn hor_plus_vfov(vfov: f32, aspect: f32, enabled: bool) -> f32 {
    if !enabled || !vfov.is_finite() || !aspect.is_finite() || aspect < MIN_VALID_ASPECT {
        return vfov;
    }
    if aspect >= STOCK_ASPECT - ASPECT_EPS {
        return vfov;
    }
    let factor = STOCK_ASPECT / aspect;
    crate::fov::widened_by_factor(vfov, factor)
}

/// Pure 6-edge HUD anchor geometry with zero oversized UI RT VRAM bloat.
pub fn compute_hud_anchors(output: (u32, u32), mode: HudAnchorMode) -> SafezoneAnchors {
    let identity = SafezoneAnchors {
        left: 0.0,
        right: 1.0,
        top: 0.0,
        bottom: 1.0,
        center_x: 0.5,
        center_y: 0.5,
        safe_width: 1.0,
        safe_height: 1.0,
        pad_x: 0.0,
    };
    let Some(aspect) = res_aspect(Some(output)) else {
        return identity;
    };
    if aspect <= STOCK_ASPECT + ASPECT_EPS {
        return identity;
    }
    match mode {
        HudAnchorMode::FullWidth => identity,
        HudAnchorMode::Auto | HudAnchorMode::Safe16x9 => {
            let safe_width = (STOCK_ASPECT / aspect).clamp(0.25, 1.0);
            let pad_x = (1.0 - safe_width) * 0.5;
            SafezoneAnchors {
                left: pad_x,
                right: 1.0 - pad_x,
                top: 0.0,
                bottom: 1.0,
                center_x: 0.5,
                center_y: 0.5,
                safe_width,
                safe_height: 1.0,
                pad_x,
            }
        }
    }
}

/// Legacy UI RT dimensions kept capped at `3840x2160` (0 oversized RT VRAM bloat).
pub const fn ui_rt_dims_no_bloat(_output: (u32, u32)) -> (u32, u32) {
    UI_RT_NO_BLOAT
}

/// Rectangle passed to the `uiSafezone` layout visitor (`x, y, w, h` in output px).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SafezoneVisitor {
    context: usize,
    invoke: usize,
    reserved: [usize; 2],
}

/// Clean-room 16:9 safezone anchoring for an individual HUD `Viewbox` rectangle.
///
/// Returns `None` (exact unmodified pass-through) when:
/// - output aspect is `<= 16:9 + ASPECT_EPS` (16:9 / 16:10),
/// - `mode == HudAnchorMode::FullWidth`,
/// - `native_safe` ratios or `rect` dimensions are non-finite / out of range,
/// - the element is centered, spans the full screen, or does not sit on the
///   left/right native safe margin.
pub fn anchor_rect_in_safezone(
    rect: UiRect,
    output: (u32, u32),
    native_safe: [f32; 2],
    mode: HudAnchorMode,
) -> Option<UiRect> {
    if mode == HudAnchorMode::FullWidth {
        return None;
    }
    let aspect = res_aspect(Some(output))?;
    if aspect <= STOCK_ASPECT + ASPECT_EPS {
        return None;
    }
    if !native_safe.iter().all(|v| v.is_finite() && (0.5..=1.0).contains(v))
        || ![rect.x, rect.y, rect.w, rect.h].iter().all(|v| v.is_finite())
        || rect.w <= 0.0
        || rect.h <= 0.0
    {
        return None;
    }
    let out_w = output.0 as f32;
    let anchors = compute_hud_anchors(output, mode);
    let native_span_x = out_w * native_safe[0];
    let native_margin_x = (out_w - native_span_x) * 0.5;
    let target_span_x = out_w * anchors.safe_width * native_safe[0];
    let target_margin_x = (out_w - target_span_x) * 0.5;
    if rect.w >= target_span_x - EDGE_ALIGN_EPS_PX || (target_margin_x - native_margin_x).abs() <= 0.01 {
        return None;
    }
    let center_x = rect.x + rect.w * 0.5;
    if (center_x - out_w * 0.5).abs() <= EDGE_ALIGN_EPS_PX {
        return None;
    }
    let left_dist = (rect.x - native_margin_x).abs();
    let right_dist = ((rect.x + rect.w) - (out_w - native_margin_x)).abs();
    let new_x = if left_dist <= EDGE_ALIGN_EPS_PX && rect.x + rect.w < out_w * 0.75 {
        target_margin_x
    } else if right_dist <= EDGE_ALIGN_EPS_PX && rect.x > out_w * 0.25 {
        out_w - target_margin_x - rect.w
    } else {
        return None;
    };
    let clamped_x = new_x.clamp(0.0, (out_w - rect.w).max(0.0));
    if (clamped_x - rect.x).abs() <= 0.01 {
        return None;
    }
    Some(UiRect { x: clamped_x, ..rect })
}

/// Design-pixel density scale relative to the title's authored `3840x2160` UI stage.
fn ui_design_scale(output: (u32, u32)) -> f32 {
    (output.0 as f32 / UI_RT_NO_BLOAT.0 as f32).min(output.1 as f32 / UI_RT_NO_BLOAT.1 as f32)
}

fn close_px(a: f32, b: f32) -> bool {
    (a - b).abs() <= 0.05
}

/// Computes a non-compounding `(scale, scale)` correction when the title's
/// `0x007B_D520` resolver returned `[1.0, 1.0]` for an anchored `Viewbox` on
/// an ultrawide display smaller than `3840x2160`.
fn viewbox_density_correction(
    authored: [f32; 2],
    slot: [f32; 2],
    scale: f32,
    available: [f32; 2],
    desired: [f32; 2],
    native: [f32; 2],
) -> Option<[f32; 2]> {
    if !(scale > 0.0 && scale < 1.0 && scale.is_finite()) || native != [1.0, 1.0] {
        return None;
    }
    let same = |a: [f32; 2], b: [f32; 2]| close_px(a[0], b[0]) && close_px(a[1], b[1]);
    let scaled_authored = [authored[0] * scale, authored[1] * scale];
    if !same(scaled_authored, slot) || !same(desired, authored) {
        return None;
    }
    if same(available, authored) || same(available, scaled_authored) {
        Some([scale, scale])
    } else {
        None
    }
}

fn verify_safezone_extra_abi(
    visitor_build: &[u8],
    visitor_call: &[u8],
    visit_thunk: &[u8],
) -> bool {
    verify_bytes(visitor_build, &SAFEZONE_VISITOR_BUILD_EXPECTED)
        && verify_bytes(visitor_call, &SAFEZONE_VISITOR_CALL_EXPECTED)
        && verify_bytes(visit_thunk, &SAFEZONE_VISIT_THUNK_EXPECTED)
}

#[derive(Clone, Copy)]
struct PendingViewboxScale {
    params_ptr: usize,
    authored: [f32; 2],
    slot: [f32; 2],
    scale: f32,
}

struct SafezoneVisitContext {
    orig_context: usize,
    orig_invoke: usize,
    base: usize,
    output: (u32, u32),
    native_safe: [f32; 2],
    mode: HudAnchorMode,
}

thread_local! {
    static PENDING_VIEWBOX_SCALE: std::cell::Cell<Option<PendingViewboxScale>> =
        const { std::cell::Cell::new(None) };
}

struct PendingScaleGuard(Option<PendingViewboxScale>);

impl Drop for PendingScaleGuard {
    fn drop(&mut self) {
        PENDING_VIEWBOX_SCALE.set(self.0);
    }
}

unsafe extern "win64" fn safezone_visit_trampoline(context: usize, view: usize, rect_ptr: *const UiRect) {
    if context == 0 || rect_ptr.is_null() {
        return;
    }
    // SAFETY: stack-local `SafezoneVisitContext` and caller `UiRect` remain live
    // strictly for the duration of this synchronous `0x005C_61A0` layout walk.
    let ctx = unsafe { &*(context as *const SafezoneVisitContext) };
    let orig_visit: unsafe extern "win64" fn(usize, usize, *const UiRect) =
        unsafe { std::mem::transmute(ctx.orig_invoke) };
    let is_active_viewbox = view != 0
        && view % 8 == 0
        && is_canonical_user_ptr(view)
        && unsafe {
            (view as *const usize).read_unaligned() == ctx.base + VIEWBOX_VTABLE_RVA
                && *((view + VIEWBOX_ACTIVE_FLAG_OFF) as *const u8) == 1
        };
    if is_active_viewbox {
        let orig_rect = unsafe { rect_ptr.read_unaligned() };
        if let Some(anchored) = anchor_rect_in_safezone(orig_rect, ctx.output, ctx.native_safe, ctx.mode) {
            let scale = ui_design_scale(ctx.output);
            let pending = if scale < 1.0 && scale > 0.0 {
                let params = unsafe { ((view + VIEWBOX_PARAMS_PTR_OFF) as *const usize).read_unaligned() };
                let axes = unsafe { ((view + VIEWBOX_AXES_MODE_OFF) as *const [u32; 2]).read_unaligned() };
                let authored = unsafe { ((view + VIEWBOX_DESIGN_SIZE_OFF) as *const [f32; 2]).read_unaligned() };
                let valid_params = params != 0
                    && params % 8 == 0
                    && is_canonical_user_ptr(params)
                    && axes == [0, 0]
                    && unsafe {
                        (params as *const usize).read_unaligned() == ctx.base + VIEWBOX_PARAMS_VTABLE_RVA
                            && ((params + VIEWBOX_PARAMS_DIRS_OFF) as *const [u32; 2]).read_unaligned() == [0, 4]
                    };
                valid_params.then_some(PendingViewboxScale {
                    params_ptr: params,
                    authored,
                    slot: [anchored.w, anchored.h],
                    scale,
                })
            } else {
                None
            };
            let prev = PENDING_VIEWBOX_SCALE.replace(pending);
            let _restore = PendingScaleGuard(prev);
            unsafe { orig_visit(ctx.orig_context, view, &anchored) };
            return;
        }
    }
    let prev = PENDING_VIEWBOX_SCALE.replace(None);
    let _restore = PendingScaleGuard(prev);
    unsafe { orig_visit(ctx.orig_context, view, rect_ptr) };
}

fn env_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn is_canonical_user_ptr(addr: usize) -> bool {
    addr >= 0x1_0000 && (addr >> 47) == 0
}

fn is_expected_call(bytes: &[u8], site: usize, target: usize) -> bool {
    bytes.len() == 5
        && bytes[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]])))
            as usize
            == target
}

fn verify_bytes(actual: &[u8], expected: &[u8]) -> bool {
    actual.len() == expected.len() && actual == expected
}

/// Returns `true` only when the build digest prefix and all 5 instruction byte
/// windows (`frustum`, `vfov_sync`, `safezone_1`, `safezone_2`, and read-only
/// `safezone_refresh`) match retail build `1.0.2.1` verbatim.
fn verify_all_sites(
    blake3_hex: &str,
    frustum: &[u8],
    vfov: &[u8],
    sz1: &[u8],
    sz2: &[u8],
    refresh: &[u8],
) -> bool {
    blake3_hex.to_ascii_lowercase().starts_with(SUPPORTED_BUILD)
        && verify_bytes(frustum, &FRUSTUM_ASPECT_OLD)
        && is_expected_call(frustum, FRUSTUM_ASPECT_SITE, FRUSTUM_ASPECT_TARGET)
        && verify_bytes(vfov, &VFOV_SYNC_OLD)
        && is_expected_call(vfov, VFOV_SYNC_SITE, VFOV_SYNC_TARGET)
        && verify_bytes(sz1, &SAFEZONE_OLD_1)
        && is_expected_call(sz1, SAFEZONE_SITE_1, SAFEZONE_TARGET_1)
        && verify_bytes(sz2, &SAFEZONE_OLD_2)
        && is_expected_call(sz2, SAFEZONE_SITE_2, SAFEZONE_TARGET_2)
        && verify_bytes(refresh, &SAFEZONE_REFRESH_EXPECTED)
}

unsafe extern "win64" fn frustum_aspect_wrapper() -> f32 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `BASE` is published before `call_site` patches `FRUSTUM_ASPECT_SITE`.
    let orig: unsafe extern "win64" fn() -> f32 =
        unsafe { std::mem::transmute(base + FRUSTUM_ASPECT_TARGET) };
    if !ACTIVE.load(Ordering::Acquire) || base == 0 {
        return unsafe { orig() };
    }
    let res = unpack_res(CONFIGURED_RES.load(Ordering::Acquire));
    let aspect_ptr = base.saturating_add(OUTPUT_ASPECT_RVA);
    let live_aspect = if is_canonical_user_ptr(aspect_ptr) {
        // SAFETY: build-verified title `OUTPUT_ASPECT` global (`f32`).
        unsafe { (aspect_ptr as *const f32).read_unaligned() }
    } else {
        f32::NAN
    };
    if let Some(aspect) = frustum_aspect_override(res, live_aspect, true) {
        aspect
    } else {
        unsafe { orig() }
    }
}

unsafe extern "win64" fn vfov_sync_wrapper(rcx: u64, rdx: u64, r8: u64, r9: u64) -> u64 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `BASE` is published before `call_site` patches `VFOV_SYNC_SITE`.
    let orig: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(base + VFOV_SYNC_TARGET) };
    let ret = unsafe { orig(rcx, rdx, r8, r9) };
    if !ACTIVE.load(Ordering::Acquire) || base == 0 {
        return ret;
    }
    let Some(aspect) = res_aspect(unpack_res(CONFIGURED_RES.load(Ordering::Acquire))) else {
        return ret;
    };
    let cam = rcx as usize;
    let Some(fov_addr) = cam.checked_add(VIEWPORT_VFOV_OFF) else {
        return ret;
    };
    if !is_canonical_user_ptr(cam) || !is_canonical_user_ptr(fov_addr) {
        return ret;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `orig` just populated the camera frame copy at `[rcx + 0x180]`,
        // placing vertical FOV degrees at `[rcx + 0x1D0]`. Source `[rcx + 0x20]`
        // is untouched so nothing compounds across frames.
        let fov_ptr = fov_addr as *mut f32;
        let vfov = unsafe { fov_ptr.read_unaligned() };
        let next = hor_plus_vfov(vfov, aspect, true);
        if next != vfov {
            unsafe { fov_ptr.write_unaligned(next) };
        }
    });
    ret
}

unsafe extern "win64" fn safezone_1_wrapper(rcx: u64, rdx: u64, r8: u64, r9: u64) -> u64 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `BASE` is published before `call_site` patches `SAFEZONE_SITE_1`.
    let orig: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(base + SAFEZONE_TARGET_1) };
    let mode = hud_anchor_mode();
    if !ACTIVE.load(Ordering::Acquire)
        || !SAFEZONE_ABI_VERIFIED.load(Ordering::Acquire)
        || base == 0
        || mode == HudAnchorMode::FullWidth
    {
        return unsafe { orig(rcx, rdx, r8, r9) };
    }
    let Some(output) = unpack_res(CONFIGURED_RES.load(Ordering::Acquire)) else {
        return unsafe { orig(rcx, rdx, r8, r9) };
    };
    let Some(aspect) = res_aspect(Some(output)) else {
        return unsafe { orig(rcx, rdx, r8, r9) };
    };
    if aspect <= STOCK_ASPECT + ASPECT_EPS {
        return unsafe { orig(rcx, rdx, r8, r9) };
    }
    let zone = rcx as usize;
    let visitor_ptr = rdx as *const SafezoneVisitor;
    if zone == 0
        || zone % 8 != 0
        || !is_canonical_user_ptr(zone)
        || visitor_ptr.is_null()
        || !is_canonical_user_ptr(visitor_ptr as usize)
    {
        return unsafe { orig(rcx, rdx, r8, r9) };
    }
    // SAFETY: build-verified `1.0.2.1` `uiSafezone` layout, visitor struct,
    // and UI dimension globals; strictly read-only except our stack trampoline.
    let (visitor, native_safe, is_safezone, ui_matches) = unsafe {
        let ui_w = ((base + UI_WIDTH_RVA) as *const u32).read_volatile();
        let ui_h = ((base + UI_HEIGHT_RVA) as *const u32).read_volatile();
        (
            visitor_ptr.read_unaligned(),
            ((zone + SAFEZONE_SAFE_RATIOS_OFF) as *const [f32; 2]).read_unaligned(),
            (zone as *const usize).read_unaligned() == base + SAFEZONE_VTABLE_RVA,
            ui_w == output.0 && ui_h == output.1,
        )
    };
    if !is_safezone
        || !ui_matches
        || visitor.context == 0
        || visitor.invoke != base + SAFEZONE_VISIT_THUNK_RVA
        || !native_safe.iter().all(|v| v.is_finite() && (0.5..=1.0).contains(v))
    {
        return unsafe { orig(rcx, rdx, r8, r9) };
    }
    let ctx = SafezoneVisitContext {
        orig_context: visitor.context,
        orig_invoke: visitor.invoke,
        base,
        output,
        native_safe,
        mode,
    };
    let wrapped = SafezoneVisitor {
        context: std::ptr::from_ref(&ctx) as usize,
        invoke: safezone_visit_trampoline as *const () as usize,
        reserved: visitor.reserved,
    };
    unsafe { orig(rcx, std::ptr::from_ref(&wrapped) as u64, r8, r9) }
}

unsafe extern "win64" fn safezone_2_wrapper(rcx: u64, rdx: u64, r8: u64, r9: u64) -> u64 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `BASE` is published before `call_site` patches `SAFEZONE_SITE_2`.
    // Preserves `0x007B_D520` output pair and `0x01E0_FD30` refresh write intact;
    // applies non-compounding design-pixel scaling only inside an active anchored
    // `Viewbox` visit on ultrawide displays smaller than `3840x2160`.
    let orig: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(base + SAFEZONE_TARGET_2) };
    let ret = unsafe { orig(rcx, rdx, r8, r9) };
    if let Some(pending) = PENDING_VIEWBOX_SCALE.get()
        && pending.params_ptr == rcx as usize
        && rdx != 0
        && r8 != 0
        && r9 != 0
        && is_canonical_user_ptr(rdx as usize)
        && is_canonical_user_ptr(r8 as usize)
        && is_canonical_user_ptr(r9 as usize)
    {
        // SAFETY: `orig` just wrote `out` (`rdx`) and read `available` (`r8`) /
        // `desired` (`r9`) as live `[f32; 2]` pairs.
        unsafe {
            let out_ptr = rdx as *mut [f32; 2];
            let avail = (r8 as *const [f32; 2]).read_unaligned();
            let desired = (r9 as *const [f32; 2]).read_unaligned();
            let native = out_ptr.read_unaligned();
            if let Some(scaled) = viewbox_density_correction(
                pending.authored,
                pending.slot,
                pending.scale,
                avail,
                desired,
                native,
            ) {
                out_ptr.write_unaligned(scaled);
            }
        }
    }
    ret
}

/// Installs the fail-closed ultrawide / `16:10` hooks on supported build
/// `1.0.2.1` when the configured output resolution is non-16:9 and
/// `LARP_ULTRAWIDE` is not disabled. Exact 16:9 outputs are skipped with zero
/// patched bytes.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let mode = HudAnchorMode::parse(std::env::var("LARP_HUD_ANCHOR").ok().as_deref());
    set_hud_anchor_mode(mode);

    let enabled = env_enabled(std::env::var("LARP_ULTRAWIDE").ok().as_deref());
    if !enabled {
        tracing::info!("ultrawide: disabled via LARP_ULTRAWIDE");
        return;
    }
    let output_res = larp_core::NATIVE_OUTPUT
        .get()
        .copied()
        .or_else(crate::settings::requested_resolution);
    let Some(aspect) = res_aspect(output_res) else {
        tracing::debug!("ultrawide: no non-16:9 output resolution configured; hooks skipped");
        return;
    };
    if !is_non_16x9(aspect) {
        tracing::debug!(aspect, "ultrawide: 16:9 output detected; zero hooks installed");
        return;
    }
    if !blake3_hex.to_ascii_lowercase().starts_with(SUPPORTED_BUILD) {
        tracing::warn!("ultrawide: unsupported build digest; leaving title bytes untouched");
        return;
    }
    // SAFETY: mapped build-verified image before any title thread starts.
    let (frustum, vfov, sz1, sz2, refresh) = unsafe {
        (
            std::slice::from_raw_parts((base + FRUSTUM_ASPECT_SITE) as *const u8, FRUSTUM_ASPECT_OLD.len()),
            std::slice::from_raw_parts((base + VFOV_SYNC_SITE) as *const u8, VFOV_SYNC_OLD.len()),
            std::slice::from_raw_parts((base + SAFEZONE_SITE_1) as *const u8, SAFEZONE_OLD_1.len()),
            std::slice::from_raw_parts((base + SAFEZONE_SITE_2) as *const u8, SAFEZONE_OLD_2.len()),
            std::slice::from_raw_parts((base + SAFEZONE_REFRESH_SITE) as *const u8, SAFEZONE_REFRESH_EXPECTED.len()),
        )
    };
    if !verify_all_sites(blake3_hex, frustum, vfov, sz1, sz2, refresh) {
        tracing::warn!("ultrawide: site byte verification failed (fail-closed); leaving bytes untouched");
        return;
    }
    // SAFETY: mapped build-verified image before any title thread starts.
    let extra_abi_ok = unsafe {
        verify_safezone_extra_abi(
            std::slice::from_raw_parts(
                (base + SAFEZONE_VISITOR_BUILD_RVA) as *const u8,
                SAFEZONE_VISITOR_BUILD_EXPECTED.len(),
            ),
            std::slice::from_raw_parts(
                (base + SAFEZONE_VISITOR_CALL_RVA) as *const u8,
                SAFEZONE_VISITOR_CALL_EXPECTED.len(),
            ),
            std::slice::from_raw_parts(
                (base + SAFEZONE_VISIT_THUNK_RVA) as *const u8,
                SAFEZONE_VISIT_THUNK_EXPECTED.len(),
            ),
        )
    };
    if !extra_abi_ok {
        tracing::warn!("ultrawide: safezone visitor ABI check failed; keeping safezone wrappers pass-through");
    }
    let res = output_res.expect("checked above");
    let anchors = compute_hud_anchors(res, mode);
    BASE.store(base, Ordering::Release);
    CONFIGURED_RES.store(pack_res(res), Ordering::Release);
    SAFEZONE_ABI_VERIFIED.store(extra_abi_ok, Ordering::Release);
    ACTIVE.store(true, Ordering::Release);

    // SAFETY: every site verified above; `BASE`, `CONFIGURED_RES`, and `ACTIVE`
    // are published before patching. `0x01E0_FD30` is left completely untouched.
    let results = [
        ("frustum_aspect", unsafe {
            larp_loader::call_site(
                base + FRUSTUM_ASPECT_SITE,
                &FRUSTUM_ASPECT_OLD,
                frustum_aspect_wrapper as *const () as usize,
            )
        }),
        ("vfov_hor_plus", unsafe {
            larp_loader::call_site(
                base + VFOV_SYNC_SITE,
                &VFOV_SYNC_OLD,
                vfov_sync_wrapper as *const () as usize,
            )
        }),
        ("safezone_1", unsafe {
            larp_loader::call_site(
                base + SAFEZONE_SITE_1,
                &SAFEZONE_OLD_1,
                safezone_1_wrapper as *const () as usize,
            )
        }),
        ("safezone_2", unsafe {
            larp_loader::call_site(
                base + SAFEZONE_SITE_2,
                &SAFEZONE_OLD_2,
                safezone_2_wrapper as *const () as usize,
            )
        }),
    ];
    let mut installed = 0usize;
    for (name, res) in results {
        match res {
            Ok(()) => installed += 1,
            Err(e) => tracing::warn!(hook = name, error = %e, "ultrawide: hook not installed"),
        }
    }
    if installed == 0 {
        ACTIVE.store(false, Ordering::Release);
        return;
    }
    tracing::info!(
        installed,
        width = res.0,
        height = res.1,
        aspect,
        ?mode,
        safe_left = anchors.left,
        safe_right = anchors.right,
        ui_rt_w = ui_rt_dims_no_bloat(res).0,
        ui_rt_h = ui_rt_dims_no_bloat(res).1,
        "ultrawide: hooks installed (0 oversized UI RT VRAM bloat; 0x01E0_FD30 refresh preserved)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_by_nine_is_exact_no_op() {
        for res in [(1920, 1080), (2560, 1440), (3840, 2160)] {
            let aspect = res.0 as f32 / res.1 as f32;
            assert!(!is_non_16x9(aspect));
            assert_eq!(frustum_aspect_override(Some(res), 2.3889, true), None);
            assert_eq!(hor_plus_vfov(50.0, aspect, true), 50.0);
            for mode in [HudAnchorMode::Auto, HudAnchorMode::Safe16x9, HudAnchorMode::FullWidth] {
                let a = compute_hud_anchors(res, mode);
                assert_eq!((a.left, a.right, a.top, a.bottom, a.pad_x, a.safe_width), (0.0, 1.0, 0.0, 1.0, 0.0, 1.0));
                assert_eq!((a.center_x, a.center_y, a.safe_height), (0.5, 0.5, 1.0));
            }
            assert_eq!(ui_rt_dims_no_bloat(res), (3840, 2160));
        }
    }

    #[test]
    fn ultrawide_frustum_aspect_and_six_edge_hud_anchors() {
        // 21:9 (3440x1440)
        let uw21 = (3440, 1440);
        let a21 = 3440.0_f32 / 1440.0;
        assert!(is_non_16x9(a21));
        assert_eq!(frustum_aspect_override(Some(uw21), a21, true), Some(a21));
        assert_eq!(frustum_aspect_override(Some(uw21), 0.0, true), Some(a21));
        assert_eq!(frustum_aspect_override(Some(uw21), f32::NAN, true), Some(a21));
        assert_eq!(frustum_aspect_override(Some(uw21), a21, false), None);
        // Ultrawide never narrows vfov.
        assert_eq!(hor_plus_vfov(50.0, a21, true), 50.0);

        let safe21 = compute_hud_anchors(uw21, HudAnchorMode::Safe16x9);
        assert!((safe21.safe_width - STOCK_ASPECT / a21).abs() < 1e-5);
        assert!((safe21.left + safe21.right - 1.0).abs() < 1e-6);
        assert!((safe21.left - safe21.pad_x).abs() < 1e-6);
        assert_eq!((safe21.top, safe21.bottom, safe21.center_x, safe21.center_y), (0.0, 1.0, 0.5, 0.5));
        assert_eq!(compute_hud_anchors(uw21, HudAnchorMode::Auto), safe21);

        let full21 = compute_hud_anchors(uw21, HudAnchorMode::FullWidth);
        assert_eq!((full21.left, full21.right, full21.safe_width, full21.pad_x), (0.0, 1.0, 1.0, 0.0));
        assert_eq!(ui_rt_dims_no_bloat(uw21), (3840, 2160));

        // 32:9 (5120x1440)
        let uw32 = (5120, 1440);
        let a32 = 5120.0_f32 / 1440.0;
        assert_eq!(frustum_aspect_override(Some(uw32), a32, true), Some(a32));
        let safe32 = compute_hud_anchors(uw32, HudAnchorMode::Safe16x9);
        assert!((safe32.safe_width - 0.5).abs() < 1e-5);
        assert!((safe32.left - 0.25).abs() < 1e-5);
        assert!((safe32.right - 0.75).abs() < 1e-5);
        assert_eq!(ui_rt_dims_no_bloat(uw32), (3840, 2160));
    }

    #[test]
    fn sixteen_by_ten_hor_plus_preserves_hfov_and_optical_zoom() {
        let aspect_16x10 = 16.0_f32 / 10.0;
        assert!(is_non_16x9(aspect_16x10));
        let widened = hor_plus_vfov(50.0, aspect_16x10, true);
        let tan_hfov_16x9 = (50.0_f32.to_radians() / 2.0).tan() * STOCK_ASPECT;
        let tan_hfov_16x10 = (widened.to_radians() / 2.0).tan() * aspect_16x10;
        assert!((tan_hfov_16x10 - tan_hfov_16x9).abs() < 1e-4, "{tan_hfov_16x10} vs {tan_hfov_16x9}");
        // Optical / sniper scopes must stay completely unmodified.
        assert_eq!(hor_plus_vfov(20.0, aspect_16x10, true), 20.0);
        assert_eq!(hor_plus_vfov(8.0, aspect_16x10, true), 8.0);
        // Mid-zoom tapers smoothly.
        let aim = hor_plus_vfov(35.0, aspect_16x10, true);
        assert!(aim > 35.0 && aim < widened);
        // Disabled leaves vfov unmodified.
        assert_eq!(hor_plus_vfov(50.0, aspect_16x10, false), 50.0);
        // 16:10 keeps full HUD box.
        let a = compute_hud_anchors((2560, 1600), HudAnchorMode::Safe16x9);
        assert_eq!((a.left, a.right, a.safe_width), (0.0, 1.0, 1.0));
    }

    #[test]
    fn fail_closed_byte_and_build_verification() {
        assert!(verify_all_sites(
            SUPPORTED_BUILD,
            &FRUSTUM_ASPECT_OLD,
            &VFOV_SYNC_OLD,
            &SAFEZONE_OLD_1,
            &SAFEZONE_OLD_2,
            &SAFEZONE_REFRESH_EXPECTED,
        ));
        assert!(!verify_all_sites(
            "0000000000000000",
            &FRUSTUM_ASPECT_OLD,
            &VFOV_SYNC_OLD,
            &SAFEZONE_OLD_1,
            &SAFEZONE_OLD_2,
            &SAFEZONE_REFRESH_EXPECTED,
        ));
        let mut bad = FRUSTUM_ASPECT_OLD;
        bad[1] ^= 0xFF;
        assert!(!verify_all_sites(
            SUPPORTED_BUILD,
            &bad,
            &VFOV_SYNC_OLD,
            &SAFEZONE_OLD_1,
            &SAFEZONE_OLD_2,
            &SAFEZONE_REFRESH_EXPECTED,
        ));
        let mut bad_refresh = SAFEZONE_REFRESH_EXPECTED;
        bad_refresh[0] ^= 0x01;
        assert!(!verify_all_sites(
            SUPPORTED_BUILD,
            &FRUSTUM_ASPECT_OLD,
            &VFOV_SYNC_OLD,
            &SAFEZONE_OLD_1,
            &SAFEZONE_OLD_2,
            &bad_refresh,
        ));
        assert_eq!(HudAnchorMode::parse(None), HudAnchorMode::Auto);
        assert_eq!(HudAnchorMode::parse(Some("safe16x9")), HudAnchorMode::Safe16x9);
        assert_eq!(HudAnchorMode::parse(Some("full_width")), HudAnchorMode::FullWidth);
        assert_eq!(HudAnchorMode::parse(Some("bogus")), HudAnchorMode::Auto);
        assert!(env_enabled(None));
        assert!(env_enabled(Some("1")));
        assert!(!env_enabled(Some("0")));
        assert!(!env_enabled(Some("off")));
    }

    #[test]
    fn safezone_anchoring_centers_edges_and_preserves_16x9_center_and_fullwidth() {
        // 16:9: exact unmodified pass-through.
        let r16 = UiRect { x: 64.0, y: 800.0, w: 300.0, h: 200.0 };
        assert_eq!(anchor_rect_in_safezone(r16, (2560, 1440), [0.95, 0.95], HudAnchorMode::Auto), None);

        // 21:9 (3440x1440): left/right edge HUD elements shift inward to centered 16:9 safe span.
        let uw21 = (3440, 1440);
        let safe = [0.95, 0.95];
        let native_margin = (3440.0 - 3440.0 * 0.95) * 0.5;
        let target_span = 3440.0 * (STOCK_ASPECT / (3440.0 / 1440.0)) * 0.95;
        let target_margin = (3440.0 - target_span) * 0.5;

        let left = UiRect { x: native_margin, y: 900.0, w: 400.0, h: 300.0 };
        let moved_l = anchor_rect_in_safezone(left, uw21, safe, HudAnchorMode::Safe16x9).unwrap();
        assert!((moved_l.x - target_margin).abs() < 0.05);
        assert_eq!((moved_l.y, moved_l.w, moved_l.h), (900.0, 400.0, 300.0));

        let right = UiRect { x: 3440.0 - native_margin - 400.0, y: 100.0, w: 400.0, h: 250.0 };
        let moved_r = anchor_rect_in_safezone(right, uw21, safe, HudAnchorMode::Auto).unwrap();
        assert!((moved_r.x - (3440.0 - target_margin - 400.0)).abs() < 0.05);

        // FullWidth disables anchoring (exact pass-through).
        assert_eq!(anchor_rect_in_safezone(left, uw21, safe, HudAnchorMode::FullWidth), None);

        // Centered and full-width elements stay untouched.
        let centered = UiRect { x: (3440.0 - 600.0) * 0.5, y: 1100.0, w: 600.0, h: 120.0 };
        assert_eq!(anchor_rect_in_safezone(centered, uw21, safe, HudAnchorMode::Safe16x9), None);
        let full = UiRect { x: 0.0, y: 0.0, w: 3440.0, h: 1440.0 };
        assert_eq!(anchor_rect_in_safezone(full, uw21, safe, HudAnchorMode::Safe16x9), None);

        // 32:9 (5120x1440): symmetric edge anchoring inside centered 16:9 box.
        let uw32 = (5120, 1440);
        let m32 = (5120.0 - 5120.0 * 0.95) * 0.5;
        let l32 = UiRect { x: m32, y: 900.0, w: 400.0, h: 300.0 };
        let moved32 = anchor_rect_in_safezone(l32, uw32, safe, HudAnchorMode::Safe16x9).unwrap();
        let span32 = 5120.0 * (STOCK_ASPECT / (5120.0 / 1440.0)) * 0.95;
        assert!((moved32.x - (5120.0 - span32) * 0.5).abs() < 0.05);

        // Density correction never compounds and verifies exact ABI bytes.
        let scale = ui_design_scale(uw21);
        let authored = [928.0, 704.0];
        let slot = [928.0 * scale, 704.0 * scale];
        assert_eq!(
            viewbox_density_correction(authored, slot, scale, authored, authored, [1.0, 1.0]),
            Some([scale, scale])
        );
        assert_eq!(
            viewbox_density_correction(authored, slot, scale, authored, authored, [scale, scale]),
            None
        );
        assert!(verify_safezone_extra_abi(
            &SAFEZONE_VISITOR_BUILD_EXPECTED,
            &SAFEZONE_VISITOR_CALL_EXPECTED,
            &SAFEZONE_VISIT_THUNK_EXPECTED,
        ));
        assert!(!verify_safezone_extra_abi(&[0; 7], &SAFEZONE_VISITOR_CALL_EXPECTED, &SAFEZONE_VISIT_THUNK_EXPECTED));
    }
}
