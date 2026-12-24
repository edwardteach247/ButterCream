//! Cull-area far corners in double precision (`LARP_CULL_AREA_FIX=0` disables).
//!
//! Ported from PengVIn 0.3.1 `crates/pengvin-game/src/cull_area.rs`
//! (GPL-3.0-or-later) via `114-cooked-chicken` `769969c` (pure Rust only).
//!
//! Each frame the retail 1.0.2.1 title builds its cull view (`+0xa1c600`,
//! camera at `+0x40`, projection at `+0x80`, viewport at `+0x200`, row-vector
//! 4x4 `f32` matrices) and calls `+0x55ca220` eight times to project the
//! viewport's four corners at depth 0 (near, 4th arg) and depth 1 (far, 5th arg).
//! The title multiplies those matrices and inverts the product in `f32` with
//! reciprocal estimates. With near = 0.05 and far ~ 10,000, the matrix is
//! ill-conditioned (`w` ~ 1e-4 at depth 1), swinging each far corner by a
//! median of ~200 units (up to 850) frame-to-frame even with a still camera,
//! causing nearby objects at the cull-area edge to drop out for single frames.
//!
//! All eight call sites (`0xa1_c6c9..0xa1_c914` -> `0x55c_a220`) are routed
//! through [`corner`], which runs the title's function and then recomputes the
//! depth-1 far point in `f64` using Gauss-Jordan with partial pivoting.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Retail build 1.0.2.1 (`game_scarlett_master.exe`) blake3 the hook RVAs are keyed on.
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The function's prologue and its loads of camera and projection from the slot (`rcx`).
const CORNER_FN: (usize, &[u8]) = (
    0x55c_a220,
    &[
        0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x6c, 0x24, 0x70, 0xc5, 0x78,
        0x29, 0x64, 0x24, 0x60, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50, 0xc5, 0x78, 0x29, 0x54, 0x24,
        0x40, 0xc5, 0x78, 0x29, 0x4c, 0x24, 0x30, 0xc5, 0x78, 0x29, 0x44, 0x24, 0x20, 0xc5, 0xf8,
        0x29, 0x7c, 0x24, 0x10, 0xc5, 0xf8, 0x29, 0x34, 0x24, 0xc5, 0xf8, 0x28, 0xa9, 0x90, 0x00,
        0x00, 0x00, 0xc4, 0xe2, 0x79, 0x18, 0x41, 0x44, 0xc5, 0x78, 0x28, 0x81, 0xb0, 0x00, 0x00,
        0x00, 0xc4, 0x62, 0x79, 0x18, 0x49, 0x4c, 0xc5, 0xf8, 0x28, 0xb1, 0x80, 0x00, 0x00, 0x00,
        0xc4, 0xe2, 0x79, 0x18, 0x59, 0x40, 0xc5, 0xf8, 0x28, 0xb9, 0xa0, 0x00, 0x00, 0x00,
    ],
);

/// The cull-view build's eight direct calls to `CORNER_FN` (4 for the 5-point
/// area, 4 for the 8-point area).
const CALLS: [(usize, [u8; 5]); 8] = [
    (0xa1_c6c9, [0xe8, 0x52, 0xdb, 0xba, 0x04]),
    (0xa1_c6e6, [0xe8, 0x35, 0xdb, 0xba, 0x04]),
    (0xa1_c703, [0xe8, 0x18, 0xdb, 0xba, 0x04]),
    (0xa1_c720, [0xe8, 0xfb, 0xda, 0xba, 0x04]),
    (0xa1_c8ab, [0xe8, 0x70, 0xd9, 0xba, 0x04]),
    (0xa1_c8cd, [0xe8, 0x4e, 0xd9, 0xba, 0x04]),
    (0xa1_c8ef, [0xe8, 0x2c, 0xd9, 0xba, 0x04]),
    (0xa1_c914, [0xe8, 0x07, 0xd9, 0xba, 0x04]),
];

/// Slot field offsets for camera, projection, and viewport row-vector matrices.
const CAMERA: usize = 0x40;
const PROJECTION: usize = 0x80;
const VIEWPORT: usize = 0x200;

/// `(slot, viewport_x, viewport_y, out_near_depth0, out_far_depth1)`.
type Corner = unsafe extern "win64" fn(*const u8, f32, f32, *mut [f32; 4], *mut [f32; 4]);

/// Mapped title image base, initialized before any call site is patched.
static BASE: OnceLock<usize> = OnceLock::new();
/// Stage 0 runtime activation counters.
static HITS: AtomicU64 = AtomicU64::new(0);
static REPLACED: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

type Matrix = [[f64; 4]; 4];

fn widened(m: &[f32; 16]) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| f64::from(m[r * 4 + c])))
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

/// 4x4 Gauss-Jordan inverse with partial pivoting; returns `None` when singular.
fn inverse(m: &Matrix) -> Option<Matrix> {
    let mut a = *m;
    let mut inv: Matrix =
        std::array::from_fn(|r| std::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        a.swap(pivot, col);
        inv.swap(pivot, col);
        let d = a[col][col];
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        for c in 0..4 {
            a[col][c] /= d;
            inv[col][c] /= d;
        }
        for r in (0..4).filter(|&r| r != col) {
            let k = a[r][col];
            for c in 0..4 {
                a[r][c] -= k * a[col][c];
                inv[r][c] -= k * inv[col][c];
            }
        }
    }
    Some(inv)
}

/// Computes the world-space depth-1 far point corresponding to viewport `(x, y)`
/// in double precision (`w = 1`).
fn far_point(
    camera: &[f32; 16],
    projection: &[f32; 16],
    viewport: &[f32; 16],
    x: f32,
    y: f32,
) -> Option<[f32; 4]> {
    let to_viewport = product(
        &product(&widened(camera), &widened(projection)),
        &widened(viewport),
    );
    let from_viewport = inverse(&to_viewport)?;
    let at = [f64::from(x), f64::from(y), 1.0, 1.0];
    let h: [f64; 4] = std::array::from_fn(|c| (0..4).map(|k| at[k] * from_viewport[k][c]).sum());
    if h[3] == 0.0 || !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some([
        (h[0] / h[3]) as f32,
        (h[1] / h[3]) as f32,
        (h[2] / h[3]) as f32,
        1.0,
    ])
}

/// Call-site wrapper replacing the title's `f32` far corner with an `f64` solve.
unsafe extern "win64" fn corner(
    slot: *const u8,
    x: f32,
    y: f32,
    near: *mut [f32; 4],
    far: *mut [f32; 4],
) {
    let Some(&base) = BASE.get() else {
        return;
    };
    // SAFETY: original title function matching the exact Win64 caller ABI.
    let title = unsafe { std::mem::transmute::<usize, Corner>(base + CORNER_FN.0) };
    // SAFETY: forwarded from the title's caller.
    unsafe { title(slot, x, y, near, far) };
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if slot.is_null() || far.is_null() {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // SAFETY: `slot` was just read by the title's corner function for its three matrices.
    let matrix = |at: usize| unsafe { std::ptr::read_unaligned(slot.add(at).cast::<[f32; 16]>()) };
    if let Some(point) = far_point(&matrix(CAMERA), &matrix(PROJECTION), &matrix(VIEWPORT), x, y) {
        // SAFETY: `far` was just written by the title's corner function.
        unsafe { std::ptr::write_unaligned(far, point) };
        let replaced = REPLACED.fetch_add(1, Ordering::Relaxed) + 1;
        if hits == 1 || (hits & 0x3FFF) == 0 {
            let fallbacks = FALLBACKS.load(Ordering::Relaxed);
            tracing::info!(
                hits,
                replaced,
                fallbacks,
                "cull area: Stage 0 f64 far-corner solve active"
            );
        }
    } else {
        let fallbacks = FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
        if fallbacks == 1 || (fallbacks & 0xFF) == 0 {
            tracing::debug!(hits, fallbacks, "cull area: singular matrix, kept title far corner");
        }
    }
}

fn enabled_from(raw: Option<&str>) -> bool {
    let Some(value) = raw else {
        return true;
    };
    let lowered = value.trim().to_ascii_lowercase();
    !matches!(lowered.as_str(), "0" | "off" | "false" | "no")
}

/// `LARP_CULL_AREA_FIX=0` (or `off`/`false`/`no`) leaves the title's `f32` corners alone.
fn enabled() -> bool {
    let raw = std::env::var("LARP_CULL_AREA_FIX").ok();
    enabled_from(raw.as_deref())
}

unsafe fn matches(at: usize, expected: &[u8]) -> bool {
    // SAFETY: caller verified the byte range is within the mapped image.
    unsafe { std::slice::from_raw_parts(at as *const u8, expected.len()) == expected }
}

/// Redirects the cull-view build's eight corner calls to [`corner`], failing
/// closed if the image hash, prologue, or any call site differs.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped for the process and no
/// title thread is executing yet.
pub(super) unsafe fn install(hash: &str, base: usize, size: usize) {
    if !hash.eq_ignore_ascii_case(BUILD) {
        tracing::warn!("cull area: skipped, unsupported title build");
        return;
    }
    if !enabled() {
        tracing::info!("cull area: far corners left to the title (LARP_CULL_AREA_FIX=0)");
        return;
    }
    let (corner_at, corner_bytes) = CORNER_FN;
    let calls_differ = CALLS.iter().any(|&(at, call)| {
        at.checked_add(call.len()).is_none_or(|end| end > size)
            // SAFETY: range verified inside mapped image above.
            || !unsafe { matches(base + at, &call) }
    });
    let fn_differs = corner_at
        .checked_add(corner_bytes.len())
        .is_none_or(|end| end > size)
        // SAFETY: range verified inside mapped image above.
        || !unsafe { matches(base + corner_at, corner_bytes) };
    if calls_differ || fn_differs {
        tracing::warn!(
            "cull area: far corners left to the title, bytes differ from retail 1.0.2.1"
        );
        return;
    }
    BASE.get_or_init(|| base);
    let mut placed = 0usize;
    for (at, call) in CALLS {
        // SAFETY: direct call whose 5 bytes matched above; `corner` matches the
        // title function's Win64 ABI; no title thread runs yet.
        match unsafe { larp_loader::call_site(base + at, &call, corner as *const () as usize) } {
            Ok(()) => placed += 1,
            Err(error) => {
                tracing::warn!(
                    %error,
                    at = %format_args!("+{at:#x}"),
                    "cull area: call site left to the title"
                );
                break;
            }
        }
    }
    if placed == CALLS.len() {
        tracing::info!(
            placed,
            total = CALLS.len(),
            target = %format_args!("{corner_at:#x}"),
            "cull area: Stage 0 installed ({placed}/{} calls -> f64 far corners; LARP_CULL_AREA_FIX=0 disables)",
            CALLS.len()
        );
    } else {
        tracing::warn!(
            placed,
            total = CALLS.len(),
            "cull area: only {placed} of {} far corners switched to double precision",
            CALLS.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Camera at `c` rotated 90 degrees about Z, with a title-like 0.05..10,000
    /// projection and 416x240 cull viewport.
    fn title_like(c: [f32; 3]) -> ([f32; 16], [f32; 16], [f32; 16]) {
        let camera = [
            0.0, 1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            c[1], -c[0], -c[2], 1.0,
        ];
        let projection = [
            1.218_750_1, 0.0, 0.0, 0.0, //
            0.0, 2.166_667, 0.0, 0.0, //
            0.0, 0.0, -1.000_005, -1.0, //
            0.0, 0.0, -0.050_000_25, 0.0,
        ];
        let viewport = [
            208.0, 0.0, 0.0, 0.0, //
            0.0, -120.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            208.0, 120.0, 0.0, 1.0,
        ];
        (camera, projection, viewport)
    }

    fn product_f32(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
        std::array::from_fn(|i| {
            let (r, c) = (i / 4, i % 4);
            (0..4).map(|k| a[r * 4 + k] * b[k * 4 + c]).sum()
        })
    }

    fn inverse_f32(m: &[f32; 16]) -> [f32; 16] {
        let mut a = *m;
        let mut inv = [0.0f32; 16];
        for i in 0..4 {
            inv[i * 4 + i] = 1.0;
        }
        for col in 0..4 {
            let pivot = (col..4)
                .max_by(|&x, &y| a[x * 4 + col].abs().total_cmp(&a[y * 4 + col].abs()))
                .unwrap();
            for c in 0..4 {
                a.swap(pivot * 4 + c, col * 4 + c);
                inv.swap(pivot * 4 + c, col * 4 + c);
            }
            let d = a[col * 4 + col];
            for c in 0..4 {
                a[col * 4 + c] /= d;
                inv[col * 4 + c] /= d;
            }
            for r in (0..4).filter(|&r| r != col) {
                let k = a[r * 4 + col];
                for c in 0..4 {
                    a[r * 4 + c] -= k * a[col * 4 + c];
                    inv[r * 4 + c] -= k * inv[col * 4 + c];
                }
            }
        }
        inv
    }

    #[test]
    fn far_corners_lie_on_the_far_plane_through_the_viewport_corners() {
        let c = [-3805.496_f32, -6096.4756, 2592.5566];
        let (camera, projection, viewport) = title_like(c);
        let p = |i: usize| f64::from(projection[i]);
        // Depth 1: (z p10 + p14) / (z p11) = 1 -> z = p14 / (p11 - p10).
        let z = p(14) / (p(11) - p(10));
        let cases = [
            ("top left", 0.0, 0.0, -1.0, 1.0),
            ("top right", 416.0, 0.0, 1.0, 1.0),
            ("bottom right", 416.0, 240.0, 1.0, -1.0),
            ("bottom left", 0.0, 240.0, -1.0, -1.0),
        ];
        for (name, x, y, ndc_x, ndc_y) in cases {
            let seen = [ndc_x * -z / p(0), ndc_y * -z / p(5), z];
            let want = [
                f64::from(c[0]) + seen[1],
                f64::from(c[1]) - seen[0],
                f64::from(c[2]) + seen[2],
            ];
            let got = far_point(&camera, &projection, &viewport, x, y).expect("invertible view");
            for k in 0..3 {
                assert!(
                    (f64::from(got[k]) - want[k]).abs() < 0.01,
                    "case {name}: {got:?} against {want:?}"
                );
            }
            assert_eq!(got[3], 1.0, "case {name}");
        }
    }

    #[test]
    fn f64_inverse_beats_f32_on_ill_conditioned_frustum() {
        let c = [-3805.496_f32, -6096.4756, 2592.5566];
        let (camera, projection, viewport) = title_like(c);
        let p = |i: usize| f64::from(projection[i]);
        let z = p(14) / (p(11) - p(10));
        let seen = [-1.0 * -z / p(0), 1.0 * -z / p(5), z];
        let want = [
            f64::from(c[0]) + seen[1],
            f64::from(c[1]) - seen[0],
            f64::from(c[2]) + seen[2],
        ];
        let got_f64 = far_point(&camera, &projection, &viewport, 0.0, 0.0).expect("f64 corner");
        let err_f64 = (0..3)
            .map(|k| (f64::from(got_f64[k]) - want[k]).powi(2))
            .sum::<f64>()
            .sqrt();

        let vp_f32 = product_f32(&product_f32(&camera, &projection), &viewport);
        let inv_f32 = inverse_f32(&vp_f32);
        let at = [0.0f32, 0.0, 1.0, 1.0];
        let h: [f32; 4] =
            std::array::from_fn(|col| (0..4).map(|k| at[k] * inv_f32[k * 4 + col]).sum());
        let got_f32 = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
        let err_f32 = (0..3)
            .map(|k| (f64::from(got_f32[k]) - want[k]).powi(2))
            .sum::<f64>()
            .sqrt();

        assert!(err_f64 < 0.01, "f64 corner error too high: {err_f64}");
        assert!(
            err_f64 < err_f32,
            "expected f64 error ({err_f64}) < f32 error ({err_f32})"
        );
    }

    #[test]
    fn a_view_with_no_inverse_leaves_the_title_its_point() {
        let (camera, mut projection, viewport) = title_like([0.0, 0.0, 0.0]);
        projection[0] = 0.0;
        assert_eq!(far_point(&camera, &projection, &viewport, 0.0, 0.0), None);
    }

    #[test]
    fn kill_switch_parses_disable_values() {
        assert!(enabled_from(None));
        assert!(enabled_from(Some("")));
        assert!(enabled_from(Some("1")));
        assert!(enabled_from(Some("true")));
        for off in ["0", "off", "OFF", "false", " FALSE ", "no", "No"] {
            assert!(!enabled_from(Some(off)), "expected disabled for {off:?}");
        }
    }

    #[test]
    fn call_table_targets_corner_fn() {
        for (at, call) in CALLS {
            assert_eq!(call[0], 0xE8, "site +{at:#x} must be call rel32");
            let disp = i32::from_le_bytes([call[1], call[2], call[3], call[4]]) as isize;
            let dest = (at + 5).checked_add_signed(disp);
            assert_eq!(dest, Some(CORNER_FN.0), "site +{at:#x} target mismatch");
        }
    }
}
