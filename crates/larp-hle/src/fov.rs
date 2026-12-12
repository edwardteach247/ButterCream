//! Global camera vertical field-of-view scale (`fov` in F10 / `LARP_FOV`).
//! Ported from `GimzzyLarp` (GPL-3.0-or-later; originally Leonida Larp City AIO).
//!
//! Skipped while `LARP_BENCH` is active (unless `LARP_FOV` was explicitly passed)
//! so saved `settings.ini` values never alter deterministic benchmark FOV, and
//! bypassed while first-person mode has an explicit `first_person_fov` active so
//! the two FOV overrides never compound.

use std::sync::atomic::{AtomicU32, Ordering};

static SCALE: AtomicU32 = AtomicU32::new(0x3F80_0000); // 1.0

fn bench_locked() -> bool {
    std::env::var_os("LARP_BENCH").is_some_and(|v| !v.is_empty())
        && std::env::var_os("LARP_FOV").is_none_or(|v| v.is_empty())
}

pub fn set(scale: f32) {
    let scale = if bench_locked() || !scale.is_finite() {
        1.0
    } else {
        scale.clamp(0.1, 3.0)
    };
    SCALE.store(scale.to_bits(), Ordering::Relaxed);
}

/// The vertical field of view to draw with instead of `degrees`; `None` to leave
/// it alone (100%, invalid degrees, or explicit `first_person_fov` active in FP).
pub fn scaled(degrees: f32) -> Option<f32> {
    if crate::firstperson::on() && crate::firstperson::fov().is_some() {
        return None;
    }
    let scale = f32::from_bits(SCALE.load(Ordering::Relaxed));
    if (scale - 1.0).abs() < 1e-6 || !(1.0..=170.0).contains(&degrees) {
        return None;
    }
    Some((degrees * scale).clamp(1.0, 170.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_a_field_of_view_and_leaves_the_rest() {
        crate::firstperson::set(false);
        crate::firstperson::set_fov(None);
        set(1.0);
        assert_eq!(scaled(50.0), None);
        set(1.2);
        assert!(scaled(50.0).is_some_and(|v| (v - 60.0).abs() < 0.001));
        assert_eq!(scaled(160.0), Some(170.0));
        set(9.0);
        assert_eq!(scaled(50.0), Some(150.0));
        set(1.2);
        assert_eq!(scaled(f32::NAN), None);
        assert_eq!(scaled(0.0), None);
        // Does not compound when first-person mode has an explicit FP FOV set.
        crate::firstperson::set(true);
        crate::firstperson::set_fov(Some(90.0));
        assert_eq!(scaled(50.0), None);
        crate::firstperson::set(false);
        crate::firstperson::set_fov(None);
        set(1.0);
    }
}
