//! The title's G-buffer, watched while DLSS Ray Reconstruction is the
//! upscaler (`crate::dlss`): its guides (diffuse and specular albedo,
//! normals, roughness) come from the targets of the title's opaque deferred
//! pass. Ported from DropItLikeItsHot (`dilih-gpu` `streamline/rr.rs`).
//!
//! The set (`known-pipelines.bin`: 5,427 opaque deferred pipelines declare
//! it) is `[29, 28, 28, 28, 34, 28]` with depth: RGBA8 sRGB, RGBA8 x3,
//! RG16F, RGBA8. Read from its pixel shaders' translations:
//!
//! - 0 (sRGB): `base * (1 - metalness)`, the diffuse albedo.
//! - 1: red smoothness (`1 - roughness`); green, blue, alpha a 24-bit
//!   octahedral world normal, 12 bits a side, low byte in green.
//! - 2: `sqrt(1 - sqrt(1 - F0))` per channel: the specular albedo, encoded.
//! - 4 (RG16F): motion vectors; 3 and 5: no guide.
//!
//! Slots 0 to 2 go through [`crate::rrdecode`] before they are handed to
//! ray reconstruction.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::object::This;

// DXGI formats of the title's deferred pass.
const RGBA8_UNORM: u32 = 28;
const RGBA8_UNORM_SRGB: u32 = 29;
const RG16_FLOAT: u32 = 34;
/// The G-buffer's colour targets.
const COLOUR_TARGETS: usize = 6;
/// The slot of the motion vectors.
const MOTION_SLOT: usize = 4;
/// The slots the guides are read from: albedo, normals with smoothness,
/// specular.
const GUIDE_SLOTS: [usize; 3] = [0, 1, 2];

/// Frames a G-buffer seen stays good for the upscaling (its targets are the
/// same textures from frame to frame; this drops a set the title stopped
/// binding: a menu, a load).
pub(crate) const FRESH_FRAMES: u64 = 8;

/// Whether a render target set (eight colour formats, then depth's) is the
/// title's G-buffer: RGBA8 (sRGB or not) in slots 0 to 3 and 5, RG16F in
/// slot 4, nothing in 6 and 7, with depth. Its blended decal pipelines draw
/// into six RGBA8 targets instead.
pub(crate) fn is_gbuffer(formats: &[u32; 9]) -> bool {
    let rgba8 = |f: u32| f == RGBA8_UNORM || f == RGBA8_UNORM_SRGB;
    (0..COLOUR_TARGETS).all(|s| {
        if s == MOTION_SLOT {
            formats[s] == RG16_FLOAT
        } else {
            rgba8(formats[s])
        }
    }) && formats[COLOUR_TARGETS..8].iter().all(|&f| f == 0)
        && formats[8] != 0
}

/// Whether a G-buffer seen at frame `seen` of `size` can guide an upscaling
/// at frame `now` of a `render`-sized scene.
pub(crate) fn usable(
    seen: u64,
    now: u64,
    size: [u32; 2],
    render: [u32; 2],
) -> Result<(), &'static str> {
    if now.saturating_sub(seen) > FRESH_FRAMES {
        return Err("no G-buffer bound in the last frames");
    }
    if size[0] < render[0] || size[1] < render[1] {
        return Err("the G-buffer is smaller than the scene");
    }
    Ok(())
}

/// Binds are watched (ray reconstruction was asked for and can run).
static WATCHING: AtomicBool = AtomicBool::new(false);

pub(crate) fn watch(on: bool) {
    WATCHING.store(on, Relaxed);
}

/// Whether render target binds are to be shown to [`targets_bound`].
pub(crate) fn watching() -> bool {
    WATCHING.load(Relaxed)
}

/// Forgets the last seen G-buffer (frame reset or context destroy under `LARP_RR_FIXES=reset`).
pub(crate) fn clear() {
    let mut kept = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    for target in &GUIDE_TARGETS {
        target.store(0, Relaxed);
    }
    *kept = None;
}

/// The title resources of the guide slots of the G-buffer kept (0: none),
/// read without the lock by every texture barrier entry ([`guide_slot`])
/// (`WL-A2`, adapted from `26-mandy` `e238ef3a3`, GPL-3.0-or-later).
static GUIDE_TARGETS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

#[cfg(test)]
static WATCH_TEST_LOCK: Mutex<()> = Mutex::new(());

/// The guide slot (0 albedo, 1 normals, 2 specular) title resource
/// `resource` is in, in the G-buffer kept, while binds are watched.
#[inline]
pub(crate) fn guide_slot(resource: usize) -> Option<usize> {
    if resource == 0 || !watching() {
        return None;
    }
    GUIDE_TARGETS.iter().position(|target| target.load(Relaxed) == resource)
}

/// The undefined layout of a texture barrier entry, and its discard flag.
const UNDEFINED: u32 = u32::MAX;
const DISCARD: u32 = 1;

/// Whether a title texture barrier entry (`layout` before and after, its
/// `flags`) that takes a guide target out of use is given to the host as
/// leaving the texture where it is (its layout, with no access after).
/// Kept only when no discard flag is set, out of a defined layout, and on a
/// texture with memory of its own (neither pooled nor aliased over another).
pub(crate) fn keeps_guide_layout(layout: [u32; 2], flags: u32, pooled: bool, aliased: bool) -> bool {
    layout[0] != UNDEFINED
        && layout[1] == UNDEFINED
        && (flags & DISCARD) == 0
        && !pooled
        && !aliased
        && switch_on()
}

/// `LARP_RR_GUIDE_LAYOUT`: on by default (`0|off|false|no` disables).
fn switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RR_GUIDE_LAYOUT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "DLSS Ray Reconstruction: guide targets kept in their layout when let go (LARP_RR_GUIDE_LAYOUT)"
        );
        on
    })
}

static KEPT: AtomicU64 = AtomicU64::new(0);
static SAID_AT: AtomicU64 = AtomicU64::new(0);

/// A guide target's entry was kept ([`keeps_guide_layout`]): counted, and
/// logged at most once a minute with the count since the last line.
pub(crate) fn guide_layout_kept(slot: usize) {
    let kept = KEPT.fetch_add(1, Relaxed) + 1;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs() + 1;
    let last = SAID_AT.load(Relaxed);
    if said_now(last, now) && SAID_AT.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        KEPT.fetch_sub(kept, Relaxed);
        tracing::info!(
            slot,
            kept,
            "DLSS Ray Reconstruction: guide target let go before guides were read; kept in its layout (LARP_RR_GUIDE_LAYOUT=0 turns this off)"
        );
    }
}

#[inline]
fn said_now(last: u64, now: u64) -> bool {
    last == 0 || now.saturating_sub(last) >= 60
}

/// The last G-buffer bound: the title resources in the guide slots, whether
/// the albedo target was bound sRGB, its size and the frame.
struct Seen {
    slots: [usize; 3],
    albedo_srgb: bool,
    size: [u32; 2],
    frame: u64,
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

/// Render targets were bound (`crate::draw`): `formats` as [`is_gbuffer`]
/// takes them, `slots` the title's resources in the colour slots (0 where
/// none). Kept if they are the G-buffer.
pub(crate) fn targets_bound(formats: &[u32; 9], slots: &[usize; 8]) {
    if !watching() || !is_gbuffer(formats) {
        return;
    }
    let Some(first) = crate::resource::host_resource(slots[0] as This) else {
        return;
    };
    // SAFETY: a live texture.
    let desc = unsafe { first.GetDesc() };
    let seen = Seen {
        slots: GUIDE_SLOTS.map(|s| slots[s]),
        albedo_srgb: formats[0] == RGBA8_UNORM_SRGB,
        size: [desc.Width as u32, desc.Height],
        frame: crate::frame::current(),
    };
    let mut slot = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        tracing::info!(size = ?seen.size, ?formats, "DLSS Ray Reconstruction: the title's G-buffer found (its guides come from it)");
    }
    for (target, &resource) in GUIDE_TARGETS.iter().zip(&seen.slots) {
        target.store(resource, Relaxed);
    }
    *slot = Some(seen);
}

/// The G-buffer targets the guides come from.
pub(crate) struct Guides {
    /// Title resources: albedo, normals with smoothness, specular.
    pub targets: [This; 3],
    /// The albedo target was bound sRGB (read through an sRGB view).
    pub albedo_srgb: bool,
    /// Dimensions of the bound G-buffer (for `crate::rrspec` scaling).
    pub size: [u32; 2],
}

/// The guides for a `render`-sized scene; why not if there are none.
pub(crate) fn guides(render: [u32; 2]) -> Result<Guides, &'static str> {
    let seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.as_ref().ok_or("no G-buffer bound yet")?;
    usable(seen.frame, crate::frame::current(), seen.size, render)?;
    let targets = seen.slots.map(|s| s as This);
    // The title may have let a target go since (a slot is a resource noted
    // up to [`FRESH_FRAMES`] ago).
    if targets.iter().any(|&t| !crate::resource::is_resource(t)) {
        return Err("a G-buffer target of a guide is gone");
    }
    Ok(Guides {
        targets,
        albedo_srgb: seen.albedo_srgb,
        size: seen.size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gbuffer_is_recognised() {
        let mut f = [29, 28, 28, 28, 34, 28, 0, 0, 45];
        assert!(is_gbuffer(&f));
        f[0] = 28;
        assert!(is_gbuffer(&f));
        // Without depth, a seventh target, RG16F last, the decals' six
        // RGBA8, the lit scene's targets: not it.
        assert!(!is_gbuffer(&[29, 28, 28, 28, 34, 28, 0, 0, 0]));
        assert!(!is_gbuffer(&[29, 28, 28, 28, 34, 28, 28, 0, 45]));
        assert!(!is_gbuffer(&[28, 28, 28, 28, 28, 34, 0, 0, 45]));
        assert!(!is_gbuffer(&[29, 28, 28, 28, 28, 28, 0, 0, 45]));
        assert!(!is_gbuffer(&[10, 42, 0, 0, 0, 0, 0, 0, 45]));
    }

    #[test]
    fn a_gbuffer_guides_while_fresh_and_large_enough() {
        assert!(usable(100, 100, [1707, 960], [1707, 960]).is_ok());
        assert!(usable(100, 100 + FRESH_FRAMES, [2560, 1440], [1707, 960]).is_ok());
        assert!(usable(100, 101 + FRESH_FRAMES, [2560, 1440], [1707, 960]).is_err());
        assert!(usable(100, 100, [1280, 720], [1707, 960]).is_err());
    }

    #[test]
    fn only_a_guide_with_memory_of_its_own_keeps_its_layout_when_let_go() {
        let undefined = u32::MAX;
        assert!(keeps_guide_layout([6, undefined], 0, false, false));
        assert!(keeps_guide_layout([2, undefined], 0, false, false));
        assert!(!keeps_guide_layout([6, undefined], 1, false, false));
        assert!(!keeps_guide_layout([6, undefined], 0, true, false));
        assert!(!keeps_guide_layout([6, undefined], 0, false, true));
        assert!(!keeps_guide_layout([undefined, undefined], 0, false, false));
        assert!(!keeps_guide_layout([undefined, 2], 0, false, false));
        assert!(!keeps_guide_layout([2, 6], 0, false, false));
    }

    #[test]
    fn guide_slots_follow_the_gbuffer_kept_while_watched() {
        let _held = WATCH_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for (target, resource) in GUIDE_TARGETS.iter().zip([0x1000, 0x2000, 0x3000]) {
            target.store(resource, Relaxed);
        }
        watch(false);
        assert_eq!(guide_slot(0x2000), None);
        watch(true);
        assert_eq!(guide_slot(0x1000), Some(0));
        assert_eq!(guide_slot(0x3000), Some(2));
        assert_eq!(guide_slot(0x4000), None);
        assert_eq!(guide_slot(0), None);
        clear();
        assert_eq!(guide_slot(0x1000), None);
        watch(false);
    }

    #[test]
    fn the_kept_line_is_said_first_then_once_a_minute() {
        assert!(said_now(0, 1));
        assert!(!said_now(10, 69));
        assert!(said_now(10, 70));
        assert!(!said_now(70, 70));
    }
}
