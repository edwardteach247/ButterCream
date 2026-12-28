//! Two of ZiZc3's VI-Patch effects (github.com/ZiZc3/VI-Patch), as Darner/GIMZZY
//! port them (`darner-loader`'s `vi_patch`, GPL-3.0): no vignette when aiming or
//! moving fast (`LARP_NO_AIM_VIGNETTE=1`) and no lens flare (`LARP_NO_LENS_FLARE=1`),
//! plus zero-recompile live engine post-FX hooks adapted from `121-cointosser`
//! (`Hustler v2.1`, `crates/hustler-pc/src/engine/effects.rs`, GPL-3.0-or-later):
//! darker edges (`+0x25F_2A60`), vignette (`+0x67_E110`), heat haze (`+0xAA_1290`),
//! and Depth of Field (`+0x9E2_4E70`). Each compares the title's bytes first so
//! another build of the title is left alone. Zero shader-cache invalidation.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets): +0x496970 applies
//! the exposure spot meter's modifiers by the camera's state, `SPOTMETER_aiming` when aiming and
//! `SPOTMETER_fast` when moving fast. Both bring a black vignette and move the spot the exposure
//! is metered on. Both blocks are skipped: the `jne` ahead of each becomes `jmp`.
//!
//! Lens flare: +0x494db0 runs the frame's post-effect modifiers, and at +0x494dcb calls
//! +0x494eb0 (performance mode's). That call goes to [`flare_slot`], which makes it, then applies
//! `PhotoMode_LensFlaresMin` (`postfx_lens_flares_intensity` 0) at full strength, every frame.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// `cmp byte [rip+...], 1 ; jne +27h`: `SPOTMETER_aiming`'s block.
const AIM: (usize, &[u8]) = (0x49_6aaf, &[0x80, 0x3d, 0xf6, 0x0f, 0x70, 0x07, 0x01, 0x75, 0x27]);
/// `test al, 40h ; sete cl ; or cl, bl ; test cl, 1 ; jne +43h`: `SPOTMETER_fast`'s block.
const FAST: (usize, &[u8]) = (0x49_6b47, &[0xa8, 0x40, 0x0f, 0x94, 0xc1, 0x08, 0xd9, 0xf6, 0xc1, 0x01, 0x75, 0x43]);

/// `mov rcx, [rip+...] ; call +0x494eb0`: the lens-flare slot's call.
const FLARE_CALL_AT: usize = 0x49_4dc4;
const FLARE_CALL: [u8; 12] = [0x48, 0x8b, 0x0d, 0xc5, 0xab, 0x6e, 0x0a, 0xe8, 0xe0, 0x00, 0x00, 0x00];
/// The function it calls (performance mode's modifiers).
const FLARE_SLOT: usize = 0x49_4eb0;
/// Finds a modifier by hash in a set.
const FIND: usize = 0x49_4d20;
/// Applies a modifier to this frame.
const APPLY: usize = 0x52a_9890;
/// The modifier set.
const SET: usize = 0xab4_68c0;
/// joaat("photomode_lensflaresmin").
const LENS_FLARES_MIN: u32 = 0x17e9_ad94;

fn asked(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// The image's bytes at `at`, if they are `bytes`.
fn matches(base: usize, size: usize, at: usize, bytes: &[u8]) -> bool {
    if at.checked_add(bytes.len()).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: inside the mapped image (checked against its size).
    unsafe { std::slice::from_raw_parts((base + at) as *const u8, bytes.len()) == bytes }
}

/// Callback registered with `larp_hle::postfx::register_live_fx_hook` so F10 toggles
/// (`dark_edges`, `depth_of_field`, `vignette`, `heat_haze`) apply live with zero shader recompile (`Q-0.1`).
fn on_live_fx_toggle(key: &str, enabled: bool) {
    let effect = match key {
        "dark_edges" => LiveEffect::DarkEdges,
        "depth_of_field" => LiveEffect::DepthOfField,
        "vignette" => LiveEffect::Vignette,
        "heat_haze" => LiveEffect::HeatHaze,
        _ => return,
    };
    set_enabled(effect, enabled);
    tracing::info!(effect = key, enabled, "live effects: toggled from F10 settings");
    log_live_summary();
}

/// Applies what the switches ask to the title image of `size` bytes at `base`. Call before the
/// title runs.
pub fn install(base: usize, size: usize) {
    larp_hle::postfx::register_live_fx_hook(on_live_fx_toggle);
    if asked("LARP_NO_AIM_VIGNETTE") {
        let msg = aim_vignette(base, size);
        tracing::info!("title patch: {msg}");
        println!("title patch    {msg}");
    }
    if asked("LARP_NO_LENS_FLARE") {
        let msg = lens_flare(base, size);
        tracing::info!("title patch: {msg}");
        println!("title patch    {msg}");
    }
    if live_fx_enabled() {
        let msg = install_live(base, size);
        tracing::info!("live effects: {msg}");
        println!("live effects   {msg}");
    }
}

/// Live engine post-FX toggles (`FN2-INP.3`, zero shader recompile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveEffect {
    Vignette,
    DarkEdges,
    HeatHaze,
    DepthOfField,
}

impl LiveEffect {
    const fn index(self) -> usize {
        match self {
            LiveEffect::Vignette => CORNERS,
            LiveEffect::DarkEdges => EDGES,
            LiveEffect::HeatHaze => HAZE,
            LiveEffect::DepthOfField => FOCUS,
        }
    }
}

/// Stage-0 counter snapshot for zero-recompile live engine post-FX skips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EffectsLiveSnapshot {
    pub hooks_installed: u64,
    pub effects_live_skips: u64,
    pub vignette_skips: u64,
    pub dark_edges_skips: u64,
    pub heat_haze_skips: u64,
    pub dof_skips: u64,
}

const CORNERS: usize = 0;
const EDGES: usize = 1;
const HAZE: usize = 2;
const FOCUS: usize = 3;

static WITHOUT: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
static SKIP_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static LIVE_HOOKS_INSTALLED: AtomicU64 = AtomicU64::new(0);
static LIVE_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_EDGES: AtomicUsize = AtomicUsize::new(0);
static ORIG_CORNERS: AtomicUsize = AtomicUsize::new(0);
static ORIG_HAZE: AtomicUsize = AtomicUsize::new(0);

/// Returns whether the live post-FX hook family is enabled (`LARP_LIVE_FX=0` kill-switch).
fn live_fx_enabled() -> bool {
    !std::env::var("LARP_LIVE_FX").is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Enables or disables a screen effect live; takes effect from the next frame with zero recompile.
pub fn set_enabled(effect: LiveEffect, enabled: bool) {
    WITHOUT[effect.index()].store(!enabled, Ordering::Relaxed);
}

/// Whether `effect` is currently enabled.
pub fn is_enabled(effect: LiveEffect) -> bool {
    !WITHOUT[effect.index()].load(Ordering::Relaxed)
}

fn left_out(effect: usize) -> bool {
    WITHOUT[effect].load(Ordering::Relaxed)
}

fn note_skip(effect: usize) {
    SKIP_COUNTS[effect].fetch_add(1, Ordering::Relaxed);
}

/// Returns Stage-0 skip counters for live engine post-FX hooks.
pub fn live_snapshot() -> EffectsLiveSnapshot {
    let vignette_skips = SKIP_COUNTS[CORNERS].load(Ordering::Relaxed);
    let dark_edges_skips = SKIP_COUNTS[EDGES].load(Ordering::Relaxed);
    let heat_haze_skips = SKIP_COUNTS[HAZE].load(Ordering::Relaxed);
    let dof_skips = SKIP_COUNTS[FOCUS].load(Ordering::Relaxed);
    EffectsLiveSnapshot {
        hooks_installed: LIVE_HOOKS_INSTALLED.load(Ordering::Relaxed),
        effects_live_skips: vignette_skips + dark_edges_skips + heat_haze_skips + dof_skips,
        vignette_skips,
        dark_edges_skips,
        heat_haze_skips,
        dof_skips,
    }
}

/// Emits the Stage-0 `effects_live:` summary line.
pub fn log_live_summary() {
    let s = live_snapshot();
    tracing::info!(
        hooks_installed = s.hooks_installed,
        effects_live_skips = s.effects_live_skips,
        vignette_skips = s.vignette_skips,
        dark_edges_skips = s.dark_edges_skips,
        heat_haze_skips = s.heat_haze_skips,
        dof_skips = s.dof_skips,
        "effects_live: hooks_installed={} effects_live_skips={} vignette={} dark_edges={} heat_haze={} dof={}",
        s.hooks_installed,
        s.effects_live_skips,
        s.vignette_skips,
        s.dark_edges_skips,
        s.heat_haze_skips,
        s.dof_skips,
    );
}

/// Dark edges (`+0x25F_2A60`): 6 RGB multipliers + 6 additive terms.
const EDGES_RVA: usize = 0x25F_2A60;
const EDGES_ENTRY: [u8; 7] = [0x48, 0x81, 0xEC, 0xD8, 0, 0, 0];
type Edges = [f32; 40];
const EDGE_COLOURS: [usize; 6] = [0, 4, 8, 17, 21, 25];
const EDGE_MORE: [usize; 6] = [14, 15, 16, 31, 32, 33];

/// Vignette / darker corners (`+0x67_E110`): always-on corner entry at `+0x765_9A80`.
const CORNERS_RVA: usize = 0x67_E110;
const CORNERS_ENTRY: [u8; 10] = [0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0, 0, 0];
type Corners = [f32; 16];
const CORNERS_HOW_MUCH: usize = 7;
const CORNERS_ALWAYS_RVA: usize = 0x765_9A80;

/// Heat haze / shimmering air (`+0xAA_1290`): returns `0` to skip the entire pass live.
const HAZE_RVA: usize = 0xAA_1290;
const HAZE_ENTRY: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x20];

/// Depth of Field runtime object pointer (`+0x9E2_4E70`).
const FOCUS_OBJECT_RVA: usize = 0x9E2_4E70;
const FOCUS_WAY: usize = 0x1B8;
const FOCUS_MADE_FOR: usize = 0xA4;

extern "system" fn edges_hook(settings: usize, out: *mut Edges) {
    // SAFETY: trampoline to the original engine function with its own arguments.
    let out = unsafe {
        let engine: extern "system" fn(usize, *mut Edges) =
            std::mem::transmute(ORIG_EDGES.load(Ordering::Acquire));
        engine(settings, out);
        &mut *out
    };
    if left_out(EDGES) {
        EDGE_COLOURS.iter().for_each(|&c| out[c..c + 3].fill(1.0));
        EDGE_MORE.iter().for_each(|&m| out[m] = 0.0);
        note_skip(EDGES);
    }
}

extern "system" fn corners_hook(which: usize, out: *mut Corners, settings: usize) {
    // SAFETY: trampoline to the original engine function with its own arguments.
    unsafe {
        let engine: extern "system" fn(usize, *mut Corners, usize) =
            std::mem::transmute(ORIG_CORNERS.load(Ordering::Acquire));
        engine(which, out, settings);
        if left_out(CORNERS) && which == LIVE_BASE.load(Ordering::Relaxed) + CORNERS_ALWAYS_RVA {
            (*out)[CORNERS_HOW_MUCH] = 0.0;
            note_skip(CORNERS);
        }
    }
}

extern "system" fn haze_hook(settings: usize) -> u8 {
    let base = LIVE_BASE.load(Ordering::Acquire);
    if base != 0 {
        // SAFETY: engine's DoF object slot inside the mapped image, updated before RAGE reads it.
        unsafe { update_focus(base + FOCUS_OBJECT_RVA) };
    }
    if left_out(HAZE) || larp_hle::heat_haze_stripped() {
        note_skip(HAZE);
        return 0;
    }
    // SAFETY: trampoline to the original engine function with its own argument.
    unsafe {
        let engine: extern "system" fn(usize) -> u8 =
            std::mem::transmute(ORIG_HAZE.load(Ordering::Acquire));
        engine(settings)
    }
}

/// # Safety
/// `kept` points to the engine's DoF object pointer slot (0 when uninitialized).
unsafe fn update_focus(kept: usize) {
    // SAFETY: by contract.
    unsafe {
        let object = (kept as *const usize).read();
        if object == 0 {
            return;
        }
        let way = (object + FOCUS_WAY) as *mut u32;
        let disabled = left_out(FOCUS);
        let wanted = if disabled {
            0
        } else {
            ((object + FOCUS_MADE_FOR) as *const u32).read()
        };
        if way.read() != wanted {
            way.write(wanted);
        }
        if disabled {
            note_skip(FOCUS);
        }
    }
}

fn env_disabled(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn install_live(base: usize, size: usize) -> String {
    if asked("LARP_NO_VIGNETTE") {
        set_enabled(LiveEffect::Vignette, false);
    }
    if asked("LARP_NO_DARK_EDGES") || env_disabled("LARP_DARK_EDGES") {
        set_enabled(LiveEffect::DarkEdges, false);
    }
    if asked("LARP_NO_DOF") || env_disabled("LARP_DEPTH_OF_FIELD") {
        set_enabled(LiveEffect::DepthOfField, false);
    }
    if env_disabled("LARP_HEAT_HAZE") {
        set_enabled(LiveEffect::HeatHaze, false);
    }
    if FOCUS_OBJECT_RVA.checked_add(8).is_none_or(|end| end > size)
        || !matches(base, size, EDGES_RVA, &EDGES_ENTRY)
        || !matches(base, size, CORNERS_RVA, &CORNERS_ENTRY)
        || !matches(base, size, HAZE_RVA, &HAZE_ENTRY)
    {
        return "left out: the title's live-fx bytes are not the ones expected (another build?)".into();
    }
    LIVE_BASE.store(base, Ordering::Release);
    let mut installed = 0u64;
    let specs: [(usize, &[u8], usize, &AtomicUsize, &str); 3] = [
        (EDGES_RVA, &EDGES_ENTRY, edges_hook as *const () as usize, &ORIG_EDGES, "dark edges"),
        (CORNERS_RVA, &CORNERS_ENTRY, corners_hook as *const () as usize, &ORIG_CORNERS, "vignette"),
        (HAZE_RVA, &HAZE_ENTRY, haze_hook as *const () as usize, &ORIG_HAZE, "heat haze/dof"),
    ];
    for (rva, entry, hook, orig, name) in specs {
        // SAFETY: exact prologue verified above, whole instructions, zero RIP-relative ops.
        match unsafe { larp_loader::detour(base + rva, entry, &[], hook, orig) } {
            Ok(()) => installed += 1,
            Err(e) => {
                tracing::warn!(effect = name, rva = format_args!("{rva:#x}"), error = %e, "live effects: hook failed");
            }
        }
    }
    LIVE_HOOKS_INSTALLED.store(installed, Ordering::Relaxed);
    log_live_summary();
    format!(
        "installed {installed}/3 zero-recompile hooks (vignette={} dark_edges={} heat_haze={} dof={})",
        is_enabled(LiveEffect::Vignette),
        is_enabled(LiveEffect::DarkEdges),
        is_enabled(LiveEffect::HeatHaze),
        is_enabled(LiveEffect::DepthOfField),
    )
}

fn aim_vignette(base: usize, size: usize) -> String {
    if !matches(base, size, AIM.0, AIM.1) || !matches(base, size, FAST.0, FAST.1) {
        return "LARP_NO_AIM_VIGNETTE left out: the title's bytes are not the ones expected (another build?)".into();
    }
    for (at, bytes) in [AIM, FAST] {
        let jne = base + at + bytes.len() - 2;
        // SAFETY: a `jne rel8` of this image, compared above; `jmp rel8` may stand there; no
        // title code runs yet.
        if let Err(e) = unsafe { larp_loader::patch(jne, &[0x75], &[0xeb]) } {
            return format!("LARP_NO_AIM_VIGNETTE: title+{:#x} not patched: {e}", jne - base);
        }
    }
    "no vignette when aiming or moving fast (LARP_NO_AIM_VIGNETTE=1)".into()
}

/// The title's base, for [`flare_slot`].
static BASE: OnceLock<usize> = OnceLock::new();

/// Stands in for the title's call of performance mode's modifiers (+0x494eb0): makes it with the
/// same arguments, then applies `PhotoMode_LensFlaresMin` at full strength. (The register
/// arguments are passed on as they came; the title loads only `rcx` for it.)
extern "system" fn flare_slot(a: u64, b: u64, c: u64, d: u64) -> u64 {
    let base = *BASE.get().expect("set before the call is aimed here");
    type Slot = extern "system" fn(u64, u64, u64, u64) -> u64;
    type Find = extern "system" fn(usize, u32) -> usize;
    type Apply = extern "system" fn(usize, f32, i32);
    // SAFETY: functions of this exact image (its bytes compared at the call), with the
    // signatures its own calls give them, called on the title's thread as it calls them.
    unsafe {
        let slot: Slot = std::mem::transmute(base + FLARE_SLOT);
        let find: Find = std::mem::transmute(base + FIND);
        let apply: Apply = std::mem::transmute(base + APPLY);
        let out = slot(a, b, c, d);
        let modifier = find(base + SET, LENS_FLARES_MIN);
        if modifier != 0 {
            apply(modifier, 1.0, -1);
        }
        out
    }
}

fn lens_flare(base: usize, size: usize) -> String {
    if !matches(base, size, FLARE_CALL_AT, &FLARE_CALL) {
        return "LARP_NO_LENS_FLARE left out: the title's bytes are not the ones expected (another build?)".into();
    }
    let _ = BASE.set(base);
    let call = base + FLARE_CALL_AT + 7;
    let old: [u8; 5] = FLARE_CALL[7..].try_into().expect("five bytes");
    // SAFETY: a direct call of this image, compared above; the hook has the called function's
    // (register) arguments and return; no title code runs yet.
    match unsafe { larp_loader::call_site(call, &old, flare_slot as *const () as usize) } {
        Ok(()) => "no lens flare (LARP_NO_LENS_FLARE=1)".into(),
        Err(e) => format!("LARP_NO_LENS_FLARE: title+{:#x} not patched: {e}", call - base),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sites_are_the_ones_darner_names() {
        // The jne opcodes are the last two bytes but one of each site.
        assert_eq!(AIM.1[AIM.1.len() - 2], 0x75);
        assert_eq!(FAST.1[FAST.1.len() - 2], 0x75);
        // The title's own call goes to the slot: rel32 after the E8 at +7.
        let rel = i32::from_le_bytes(FLARE_CALL[8..12].try_into().unwrap());
        assert_eq!((FLARE_CALL_AT + 12) as i64 + i64::from(rel), FLARE_SLOT as i64);
    }

    #[test]
    fn other_bytes_are_left_alone() {
        let image = vec![0xccu8; FAST.0 + 0x100];
        let base = image.as_ptr() as usize;
        assert!(!matches(base, image.len(), AIM.0, AIM.1));
        assert!(!matches(base, 16, AIM.0, AIM.1));
        assert!(aim_vignette(base, image.len()).contains("left out"));
        assert!(lens_flare(base, image.len()).contains("left out"));
        assert!(install_live(base, image.len()).contains("left out"));
        assert_eq!(LIVE_HOOKS_INSTALLED.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn live_fx_edges_corners_haze_and_dof_skip_and_restore() {
        static GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = GUARD.lock().unwrap_or_else(|e| e.into_inner());
        for c in &SKIP_COUNTS {
            c.store(0, Ordering::Relaxed);
        }
        extern "system" fn orig_edges(settings: usize, out: *mut Edges) {
            unsafe { *out = std::array::from_fn(|i| (settings + i) as f32) };
        }
        extern "system" fn orig_corners(_: usize, out: *mut Corners, settings: usize) {
            unsafe { *out = [settings as f32; 16] };
        }
        extern "system" fn orig_haze(_settings: usize) -> u8 {
            1
        }
        ORIG_EDGES.store(orig_edges as *const () as usize, Ordering::Release);
        ORIG_CORNERS.store(orig_corners as *const () as usize, Ordering::Release);
        ORIG_HAZE.store(orig_haze as *const () as usize, Ordering::Release);
        LIVE_BASE.store(0, Ordering::Relaxed);

        let mut buf = [0.0f32; 40];
        set_enabled(LiveEffect::DarkEdges, false);
        edges_hook(10, &mut buf);
        for (c, m) in EDGE_COLOURS.into_iter().zip(EDGE_MORE) {
            assert_eq!((&buf[c..c + 3], buf[m]), (&[1.0; 3][..], 0.0));
        }
        set_enabled(LiveEffect::DarkEdges, true);
        edges_hook(10, &mut buf);
        assert_eq!(buf, std::array::from_fn(|i| (10 + i) as f32));

        let mut cbuf = [0.0f32; 16];
        set_enabled(LiveEffect::Vignette, false);
        corners_hook(CORNERS_ALWAYS_RVA, &mut cbuf, 5);
        assert_eq!(cbuf[CORNERS_HOW_MUCH], 0.0);
        corners_hook(CORNERS_ALWAYS_RVA + 0x110, &mut cbuf, 5);
        assert_eq!(cbuf[CORNERS_HOW_MUCH], 5.0);
        set_enabled(LiveEffect::Vignette, true);

        let mut obj = vec![0u32; 0x200 / 4];
        obj[FOCUS_WAY / 4] = 4;
        obj[FOCUS_MADE_FOR / 4] = 4;
        let ptr = obj.as_mut_ptr() as usize;
        set_enabled(LiveEffect::DepthOfField, false);
        unsafe { update_focus(&raw const ptr as usize) };
        assert_eq!(obj[FOCUS_WAY / 4], 0);
        set_enabled(LiveEffect::DepthOfField, true);
        unsafe { update_focus(&raw const ptr as usize) };
        assert_eq!(obj[FOCUS_WAY / 4], 4);
        let null_ptr = 0usize;
        unsafe { update_focus(&raw const null_ptr as usize) };

        set_enabled(LiveEffect::HeatHaze, false);
        assert_eq!(haze_hook(0), 0);
        set_enabled(LiveEffect::HeatHaze, true);
        assert_eq!(haze_hook(0), 1);

        let snap = live_snapshot();
        assert_eq!(snap.dark_edges_skips, 1);
        assert_eq!(snap.vignette_skips, 1);
        assert_eq!(snap.dof_skips, 1);
        assert_eq!(snap.heat_haze_skips, 1);
        assert_eq!(snap.effects_live_skips, 4);

        // Live F10 toggle callback updates dark_edges / depth_of_field with zero recompile (`Q-0.1`).
        on_live_fx_toggle("dark_edges", false);
        assert!(!is_enabled(LiveEffect::DarkEdges));
        on_live_fx_toggle("dark_edges", true);
        assert!(is_enabled(LiveEffect::DarkEdges));
        on_live_fx_toggle("depth_of_field", false);
        assert!(!is_enabled(LiveEffect::DepthOfField));
        on_live_fx_toggle("depth_of_field", true);
        assert!(is_enabled(LiveEffect::DepthOfField));
    }
}
