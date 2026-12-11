//! The title's first-person view (`larp_game::hooks::FirstPerson`): the
//! settings' `first_person`, its row of the menu, or F7.
//!
//! First-person live field of view (`first_person_fov`, 70°–120° Hor+ 16:9,
//! ported from `05-larp-dilih` / larpcity/larp #1871 by reqlay, GPL-3.0-or-later):
//! hooks the first-person camera's finalize routine (`install_fov`) and writes
//! the scaled vertical FOV preserving ADS zoom down to 1/16 and sprint widening
//! up to +35%.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

const FIRST_PERSON: u32 = 2;

static ON: AtomicBool = AtomicBool::new(false);
static HELD: AtomicBool = AtomicBool::new(false);
static SAVED: AtomicU32 = AtomicU32::new(0);

pub fn set(on: bool) {
    ON.store(on, Ordering::Release);
}

pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

const MIN_HFOV_DEG: f32 = 70.0;
const MAX_HFOV_DEG: f32 = 120.0;

static TARGET_HFOV_BITS: AtomicU32 = AtomicU32::new(0);
static HIPFIRE_VFOV_BITS: AtomicU32 = AtomicU32::new(0);
static FP_AFTER: AtomicUsize = AtomicUsize::new(0);
static FP_VFOV_AT: AtomicUsize = AtomicUsize::new(0);
static FP_FOV_MULT_AT: AtomicUsize = AtomicUsize::new(0);
static FP_ZOOM_X_AT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static FP_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// Sets the horizontal 16:9 FOV in degrees (70..=120); `None` or out-of-range uses title default.
pub fn set_fov(hfov_deg: Option<f32>) {
    let v = hfov_deg
        .filter(|v| (MIN_HFOV_DEG..=MAX_HFOV_DEG).contains(v))
        .unwrap_or(0.0);
    TARGET_HFOV_BITS.store(v.to_bits(), Ordering::Release);
}

pub fn fov() -> Option<f32> {
    let v = f32::from_bits(TARGET_HFOV_BITS.load(Ordering::Acquire));
    (MIN_HFOV_DEG..=MAX_HFOV_DEG).contains(&v).then_some(v)
}

fn hfov_16_9_to_vfov(hfov_deg: f32) -> f32 {
    let tan_v = (hfov_deg * 0.5).to_radians().tan() * (9.0 / 16.0);
    (2.0 * tan_v.atan()).to_degrees()
}

fn scale_vfov(vfov_deg: f32, scale: f32) -> f32 {
    let scaled = ((vfov_deg * 0.5).to_radians().tan() * scale).atan() * 2.0;
    scaled.to_degrees().clamp(1.0, 145.0)
}

fn compute_fp_vfov(orig_vfov: f32, hipfire_vfov: f32, target_hfov: Option<f32>) -> f32 {
    let Some(hfov) = target_hfov else {
        return orig_vfov;
    };
    let hip = if hipfire_vfov > 10.0 {
        hipfire_vfov
    } else {
        orig_vfov
    };
    let orig_tan = (orig_vfov.clamp(1.0, 130.0) * 0.5).to_radians().tan();
    let hip_tan = (hip.clamp(20.0, 110.0) * 0.5).to_radians().tan();
    let tan_scale = (orig_tan / hip_tan.max(1e-4)).clamp(1.0 / 16.0, 1.35);
    scale_vfov(hfov_16_9_to_vfov(hfov), tan_scale)
}

fn ptr_ok(addr: u64) -> bool {
    (0x10000..0x0000_7FFF_FFFF_0000).contains(&addr)
}

unsafe extern "C" fn fp_finalize_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers and return slot.
    let regs = unsafe { &mut *regs };
    if fov().is_none() || !ptr_ok(regs.rcx) {
        return;
    }
    FP_CALLS.with(|c| c.borrow_mut().push((regs.ret, regs.rcx)));
    regs.ret = FP_AFTER.load(Ordering::Acquire) as u64;
}

unsafe extern "C" fn fp_finalize_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, cam)) = FP_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: stub return-address slot.
    unsafe { *slot = ret };
    let Some(target) = fov() else { return };
    let (vfov_at, mult_at, zoom_at) = (
        FP_VFOV_AT.load(Ordering::Acquire),
        FP_FOV_MULT_AT.load(Ordering::Acquire),
        FP_ZOOM_X_AT.load(Ordering::Acquire),
    );
    // SAFETY: live first-person camera object just finalized.
    unsafe {
        let p = cam as *mut u8;
        let field = p.add(vfov_at).cast::<f32>();
        let orig = field.read_unaligned();
        if !orig.is_finite() || !(1.0..=130.0).contains(&orig) {
            return;
        }
        let mult = p.add(mult_at).cast::<f32>().read_unaligned();
        let zoom_x = p.add(zoom_at).cast::<f32>().read_unaligned();
        if mult.is_finite()
            && (mult - 1.0).abs() < 0.03
            && (!zoom_x.is_finite() || zoom_x >= 0.96)
            && orig >= 35.0
        {
            HIPFIRE_VFOV_BITS.store(orig.clamp(35.0, 95.0).to_bits(), Ordering::Relaxed);
        }
        let hip = f32::from_bits(HIPFIRE_VFOV_BITS.load(Ordering::Relaxed));
        field.write_unaligned(compute_fp_vfov(orig, hip, Some(target)));
    }
}

/// Hooks the first-person camera finalize routine at `base + rva` for [`set_fov`].
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install_fov(
    base: usize,
    rva: usize,
    entry: &[u8],
    vfov_at: usize,
    fov_mult_at: usize,
    zoom_x_at: usize,
) {
    let Ok(stub) = callhook::after_stub(fp_finalize_returned) else {
        tracing::warn!("first-person field of view: no return stub; the option does nothing");
        return;
    };
    FP_VFOV_AT.store(vfov_at, Ordering::Release);
    FP_FOV_MULT_AT.store(fov_mult_at, Ordering::Release);
    FP_ZOOM_X_AT.store(zoom_x_at, Ordering::Release);
    FP_AFTER.store(stub, Ordering::Release);
    // SAFETY: caller's promise; `hook_entry` verifies `entry` bytes.
    match unsafe { callhook::hook_entry(base + rva, entry, fp_finalize_entered) } {
        Ok(()) => tracing::debug!(
            "hook: the first-person camera's finalize at title+{rva:#x} (first_person_fov)"
        ),
        Err(e) => tracing::warn!(
            "hook: the first-person camera's finalize at title+{rva:#x} not placed: {e}; first_person_fov does nothing"
        ),
    }
}

/// At the entry of the title's camera selector: forces view mode 2 while on,
/// restoring the title's saved mode when switched off.
///
/// # Safety
/// `mode` is the title's view mode on the camera selector thread.
pub unsafe fn selecting(mode: *mut u32) {
    // SAFETY: caller's view mode pointer.
    let now = unsafe { mode.read_unaligned() };
    if on() {
        if now != FIRST_PERSON {
            if !HELD.swap(true, Ordering::Relaxed) {
                SAVED.store(now, Ordering::Relaxed);
            }
            // SAFETY: as above.
            unsafe { mode.write_unaligned(FIRST_PERSON) };
        }
    } else if HELD.swap(false, Ordering::Relaxed) {
        // SAFETY: as above.
        unsafe { mode.write_unaligned(SAVED.load(Ordering::Relaxed)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_first_person_and_gives_the_titles_mode_back() {
        let mut mode = 1u32;
        // SAFETY: local u32.
        let mut select = || unsafe {
            selecting(&mut mode);
            mode
        };
        assert_eq!(select(), 1);
        set(true);
        assert_eq!(select(), FIRST_PERSON);
        assert_eq!(select(), FIRST_PERSON);
        set(false);
        assert_eq!(select(), 1);
        assert_eq!(select(), 1);
    }

    #[test]
    fn converts_16_9_horizontal_fov_and_keeps_aiming_and_sprint_zoom() {
        let v70 = hfov_16_9_to_vfov(70.0);
        assert!((v70 - 42.98).abs() < 0.05);
        assert!((hfov_16_9_to_vfov(90.0) - 58.7155).abs() < 0.05);
        assert!((hfov_16_9_to_vfov(120.0) - 88.497).abs() < 0.05);
        assert_eq!(compute_fp_vfov(v70, v70, None), v70);
        assert!((compute_fp_vfov(v70, 0.0, Some(95.0)) - hfov_16_9_to_vfov(95.0)).abs() < 0.05);
        assert!((compute_fp_vfov(v70, v70, Some(110.0)) - hfov_16_9_to_vfov(110.0)).abs() < 0.05);
        let ads = compute_fp_vfov(scale_vfov(v70, 0.5), v70, Some(110.0));
        assert!((ads - scale_vfov(hfov_16_9_to_vfov(110.0), 0.5)).abs() < 0.1);
        let sprint = compute_fp_vfov(scale_vfov(v70, 1.1), v70, Some(100.0));
        assert!((sprint - scale_vfov(hfov_16_9_to_vfov(100.0), 1.1)).abs() < 0.1);
    }

    #[test]
    fn the_option_takes_70_to_120_else_the_titles_own() {
        set_fov(Some(90.0));
        assert_eq!(fov(), Some(90.0));
        set_fov(Some(60.0));
        assert_eq!(fov(), None);
        set_fov(None);
        assert_eq!(fov(), None);
    }
}
