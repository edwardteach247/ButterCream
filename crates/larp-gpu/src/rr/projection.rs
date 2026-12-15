//! W8A-7 (`Mangrove origin/vir` `LARP_RR_PROJECTION`): Extracts the title's unjittered
//! view-to-clip projection matrix from the camera constants (`block(16)` with jitter
//! row 2 `[w(24), w(25)]` zeroed), eliminating 21:9 / ultrawide aspect-ratio error (~0.23%)
//! when computing projection matrices from rounded render dimensions.

use std::sync::OnceLock;

use super::View;

const SWITCH: &str = "LARP_RR_PROJECTION";
const APART: f32 = 0.005;

pub(crate) type Matrix = [[f32; 4]; 4];

fn parse(value: Option<&str>) -> bool {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("1" | "on" | "title" | "true") => true,
        Some("0" | "off" | "ours" | "false") => false,
        _ => true,
    }
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var(SWITCH).ok().as_deref()))
}

/// Removes temporal AA jitter (`m[2][0]`, `m[2][1]`) and validates that `m` is a
/// row-vector perspective projection matrix (`m[0][0] > 0`, `m[1][1] > 0`, `m[2][3] == -1`).
pub(super) fn unjittered(mut m: Matrix) -> Option<Matrix> {
    (m[2][0], m[2][1]) = (0.0, 0.0);
    let zero = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (3, 0), (3, 1), (3, 3)];
    let fits = m.iter().flatten().all(|v| v.is_finite())
        && zero.iter().all(|&(r, c)| m[r][c] == 0.0)
        && m[0][0] > 0.0
        && m[1][1] > 0.0
        && m[2][3] == -1.0
        && m[3][2] != 0.0;
    fits.then_some(m)
}

fn choose(title: Option<Matrix>, ours: Option<Matrix>, depth_inverted: bool) -> Result<Matrix, &'static str> {
    let title = title.ok_or("no title projection")?;
    if (title[3][2] > 0.0) != depth_inverted {
        return Err("depth direction mismatch");
    }
    if let Some(ours) = ours {
        let near = |k: usize| (title[k][k] / ours[k][k] - 1.0).abs() <= APART;
        if !(near(0) && near(1)) {
            return Err("fov mismatch");
        }
    }
    Ok(title)
}

fn with_aspect_of(title: Option<Matrix>, ours: Option<Matrix>) -> Option<Matrix> {
    let (mut m, title) = (ours?, title?);
    let wide = m[1][1] * (title[0][0] / title[1][1]);
    if (wide / m[0][0] - 1.0).abs() <= APART {
        m[0][0] = wide;
    }
    Some(m)
}

/// Returns the preferred view-to-clip matrix (title's unjittered projection when
/// `LARP_RR_PROJECTION=title` and consistent with dispatch depth/FOV, else `ours`
/// corrected for title aspect).
pub(crate) fn handed(view: Option<View>, ours: Option<Matrix>, depth_inverted: bool) -> Option<Matrix> {
    if !on() {
        return ours;
    }
    let title = view.and_then(|v| v.projection);
    choose(title, ours, depth_inverted)
        .ok()
        .or_else(|| with_aspect_of(title, ours))
        .or(ours)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TITLE: Matrix = [
        [0.976741, 0.0, 0.0, 0.0],
        [0.0, 2.33333, 0.0, 0.0],
        [-0.000214, 0.000896, 5.00002e-6, -1.0],
        [0.0, 0.0, 0.05, 0.0],
    ];

    #[test]
    fn unjittered_strips_taa_jitter_and_rejects_bad_matrices() {
        let m = unjittered(TITLE).expect("valid title projection");
        assert_eq!(m[2][0], 0.0);
        assert_eq!(m[2][1], 0.0);
        assert_eq!(m[0][0], TITLE[0][0]);
        assert!(unjittered([[0.0; 4]; 4]).is_none());
    }
}
