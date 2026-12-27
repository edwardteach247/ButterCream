//! Pictures of a mouse for its buttons, its wheel and moving it, in place of a key cap with letters.
//!
//! The drawings are ch3bastian's (issue #2, given under the mod's GPL-3.0), as SVG paths in a cell of 128: a white
//! mouse, and what to press over it. Two things differ from the files: a cap's picture is two shapes of one colour each,
//! so the pressed button and the wheel's ring are one outline, and the files' dark grey is [`RED`], as nothing is behind
//! the wheel's arrow and the scene can be dark. The side buttons and the moved mouse are drawn after them.

use larp_formats::gfx::{Contour, Edge, Point};

/// Primary Whipped ButterCream Gold accent (`#F4C97A`) for what to press and the way the wheel turns.
/// Replaces the legacy off-brand red (`Q-1.4` / `buttercream-brand-ui`); the constant name stays `RED`
/// for source compatibility.
pub const RED: [u8; 4] = [0xF4, 0xC9, 0x7A, 0xFF];
/// Secondary Berry Frosting Rose accent (`#F06E9C`) for optional mouse prompt emphasis.
#[cfg(test)]
pub const BERRY_ACCENT: [u8; 4] = [0xF0, 0x6E, 0x9C, 0xFF];

/// The mouse: its two buttons and its body.
const MOUSE: &str = "M22.2 45.1 C22.2 20.6 37.1 3.3 61.6 3.3 C62.6 3.3 63.4 4.1 63.4 5.1 L63.4 52.2 C63.4 53.2 62.6 54.0 61.6 \
    54.0 L23.9 54.0 C22.9 54.0 22.2 53.2 22.2 52.2 Z M64.6 5.1 C64.6 4.1 65.4 3.3 66.4 3.3 C90.9 3.3 105.8 20.6 \
    105.8 45.1 L105.8 52.2 C105.8 53.2 105.1 54.0 104.1 54.0 L66.4 54.0 C65.4 54.0 64.6 53.2 64.6 52.2 Z M22.2 \
    56.9 C22.2 56.0 22.9 55.2 23.9 55.2 L104.1 55.2 C105.1 55.2 105.8 56.0 105.8 56.9 L105.8 82.9 C105.8 107.4 \
    88.6 124.7 64.0 124.7 C39.4 124.7 22.2 107.4 22.2 82.9 Z";

/// The left button, with a ring round the wheel.
const LEFT: &str = "M59.9 6.9 L59.9 12.8 C63.8 11.5 68.2 12.1 71.6 14.6 C75.0 17.0 77.0 20.9 77.0 25.1 L77.0 39.2 C77.0 43.9 \
    74.5 48.2 70.5 50.5 C66.4 52.8 61.5 52.8 57.5 50.4 L25.7 50.4 L25.7 45.1 C25.7 23.1 38.3 7.7 59.9 6.9 Z \
    M55.7 25.1 L55.7 39.2 C55.7 43.8 59.4 47.5 64.0 47.5 C68.6 47.5 72.3 43.8 72.3 39.2 L72.3 25.1 C72.3 20.5 \
    68.6 16.8 64.0 16.8 C59.4 16.8 55.7 20.5 55.7 25.1 Z";

/// [`LEFT`], mirrored.
const RIGHT: &str = "M68.1 6.9 C89.7 7.7 102.3 23.1 102.3 45.1 L102.3 50.4 L70.5 50.4 C66.5 52.8 61.6 52.8 57.5 50.5 C53.5 48.2 \
    51.0 43.9 51.0 39.2 L51.0 25.1 C51.0 20.9 53.0 17.0 56.4 14.6 C59.8 12.1 64.2 11.5 68.1 12.8 L68.1 6.9 Z \
    M72.3 25.1 C72.3 20.5 68.6 16.8 64.0 16.8 C59.4 16.8 55.7 20.5 55.7 25.1 L55.7 39.2 C55.7 43.8 59.4 47.5 \
    64.0 47.5 C68.6 47.5 72.3 43.8 72.3 39.2 L72.3 25.1 Z";

/// The wheel.
const WHEEL: &str = "M51.0 25.1 C51.0 17.9 56.8 12.1 64.0 12.1 C71.2 12.1 77.0 17.9 77.0 25.1 L77.0 39.2 C77.0 46.4 71.2 52.2 \
    64.0 52.2 C56.8 52.2 51.0 46.4 51.0 39.2 Z";

/// [`MOUSE`], to the left of an arrow.
const WHEEL_MOUSE: &str = "M4.1 45.5 C4.1 21.6 18.7 4.7 42.6 4.7 C43.6 4.7 44.4 5.5 44.4 6.4 L44.4 52.5 C44.4 53.4 43.6 54.2 42.6 54.2 \
    L5.8 54.2 C4.8 54.2 4.1 53.4 4.1 52.5 Z M45.6 6.4 C45.6 5.5 46.4 4.7 47.3 4.7 C71.3 4.7 85.8 21.6 85.8 45.5 \
    L85.8 52.5 C85.8 53.4 85.2 54.2 84.2 54.2 L47.3 54.2 C46.4 54.2 45.6 53.4 45.6 52.5 Z M4.1 57.1 C4.1 56.2 \
    4.8 55.4 5.8 55.4 L84.2 55.4 C85.2 55.4 85.8 56.2 85.8 57.1 L85.8 82.5 C85.8 106.4 69.0 123.3 45.0 123.3 \
    C21.0 123.3 4.1 106.4 4.1 82.5 Z";

/// The wheel of [`WHEEL_MOUSE`].
const WHEEL_MOUSE_WHEEL: &str = "M32.3 26.0 C32.3 18.9 38.0 13.3 45.0 13.3 C52.0 13.3 57.7 18.9 57.7 26.0 L57.7 39.8 C57.7 46.8 52.0 52.5 \
    45.0 52.5 C38.0 52.5 32.3 46.8 32.3 39.8 Z";

/// The arrow of the wheel turned up.
const UP: &str = "M112.4 56.9 C112.4 59.8 110.1 62.1 107.2 62.1 C104.3 62.1 102.0 59.8 102.0 56.9 L102.0 28.0 L99.3 30.6 C97.3 \
    32.7 94.0 32.7 92.0 30.6 C90.0 28.6 90.0 25.3 92.0 23.3 L107.2 8.1 L122.4 23.3 C124.4 25.3 124.4 28.6 122.4 \
    30.6 C120.4 32.7 117.1 32.7 115.1 30.6 L112.4 28.0 Z";

/// The arrow of the wheel turned down.
const DOWN: &str = "M102.0 13.3 C102.0 10.4 104.3 8.1 107.2 8.1 C110.1 8.1 112.4 10.4 112.4 13.3 L112.4 42.3 L115.1 39.6 C117.1 \
    37.6 120.4 37.6 122.4 39.6 C124.4 41.6 124.4 44.9 122.4 46.9 L107.2 62.1 L92.0 46.9 C90.0 44.9 90.0 41.6 \
    92.0 39.6 C94.0 37.6 97.3 37.6 99.3 39.6 L102.0 42.3 Z";

/// A mouse with its wheel cut out, right of its side buttons.
const SIDE_MOUSE: &str = "M30.2 45.1 C30.2 20.6 45.1 3.3 69.6 3.3 L74.4 3.3 C98.9 3.3 113.8 20.6 113.8 45.1 L113.8 82.9 C113.8 107.4 \
    96.6 124.7 72.0 124.7 C47.4 124.7 30.2 107.4 30.2 82.9 Z M62.0 25.1 L62.0 39.2 C62.0 44.7 66.5 49.2 72.0 \
    49.2 C77.5 49.2 82.0 44.7 82.0 39.2 L82.0 25.1 C82.0 19.6 77.5 15.1 72.0 15.1 C66.5 15.1 62.0 19.6 62.0 25.1 \
    Z M71.2 3.3 L71.2 13.5 L72.8 13.5 L72.8 3.3 Z M30.2 53.8 L30.2 55.4 L113.8 55.4 L113.8 53.8 Z";

/// The side button nearer the hand (button 4).
const BACK: &str = "M18.0 82.0 L22.0 82.0 C24.8 82.0 27.0 84.2 27.0 87.0 L27.0 97.0 C27.0 99.8 24.8 102.0 22.0 102.0 L18.0 102.0 \
    C15.2 102.0 13.0 99.8 13.0 97.0 L13.0 87.0 C13.0 84.2 15.2 82.0 18.0 82.0 Z";

/// The other one (button 5).
const FORWARD: &str = "M18.0 58.0 L22.0 58.0 C24.8 58.0 27.0 60.2 27.0 63.0 L27.0 73.0 C27.0 75.8 24.8 78.0 22.0 78.0 L18.0 78.0 \
    C15.2 78.0 13.0 75.8 13.0 73.0 L13.0 63.0 C13.0 60.2 15.2 58.0 18.0 58.0 Z";

/// A 4 on the body of [`SIDE_MOUSE`].
const FOUR: &str = "M55.0 68.0 L63.0 68.0 L63.0 90.0 L77.0 90.0 L77.0 68.0 L85.0 68.0 L85.0 112.0 L77.0 112.0 L77.0 98.0 L55.0 \
    98.0 Z";

/// A 5 there.
const FIVE: &str = "M56.0 68.0 L86.0 68.0 L86.0 76.0 L64.0 76.0 L64.0 85.0 L80.0 85.0 L86.0 91.0 L86.0 106.0 L80.0 112.0 L56.0 \
    112.0 L56.0 104.0 L78.0 104.0 L78.0 93.0 L56.0 93.0 Z";

/// A small mouse, in the middle of the arrows of the ways it is moved.
const MOVED_MOUSE: &str = "M38.9 52.7 C38.9 38.0 47.9 27.6 62.6 27.6 L65.4 27.6 C80.1 27.6 89.1 38.0 89.1 52.7 L89.1 75.3 C89.1 90.0 \
    78.8 100.4 64.0 100.4 C49.2 100.4 38.9 90.0 38.9 75.3 Z M58.0 40.7 L58.0 49.1 C58.0 52.4 60.7 55.1 64.0 55.1 \
    C67.3 55.1 70.0 52.4 70.0 49.1 L70.0 40.7 C70.0 37.4 67.3 34.7 64.0 34.7 C60.7 34.7 58.0 37.4 58.0 40.7 Z \
    M63.5 27.6 L63.5 33.7 L64.5 33.7 L64.5 27.6 Z M38.9 57.9 L38.9 58.8 L89.1 58.8 L89.1 57.9 Z";

/// Those arrows.
const MOVE_UP: &str = "M64.0 4.0 L81.0 22.0 L47.0 22.0 Z";

const MOVE_DOWN: &str = "M64.0 124.0 L47.0 106.0 L81.0 106.0 Z";

const MOVE_LEFT: &str = "M14.0 64.0 L32.0 47.0 L32.0 81.0 Z";

const MOVE_RIGHT: &str = "M114.0 64.0 L96.0 81.0 L96.0 47.0 Z";

/// The white and the red shape of the picture for a key cap's label; `None` for a label that is no picture.
pub fn picture(label: &str) -> Option<[Vec<Contour>; 2]> {
    let (white, red): (&[&str], &[&str]) = match label {
        "LMB" => (&[MOUSE], &[LEFT]),
        "RMB" => (&[MOUSE], &[RIGHT]),
        "MMB" => (&[MOUSE], &[WHEEL]),
        "Wh\u{2191}" => (&[WHEEL_MOUSE], &[WHEEL_MOUSE_WHEEL, UP]),
        "Wh\u{2193}" => (&[WHEEL_MOUSE], &[WHEEL_MOUSE_WHEEL, DOWN]),
        "M4" => (&[SIDE_MOUSE, FORWARD], &[BACK, FOUR]),
        "M5" => (&[SIDE_MOUSE, BACK], &[FORWARD, FIVE]),
        "Mouse" => (&[MOVED_MOUSE], &[MOVE_UP, MOVE_DOWN, MOVE_LEFT, MOVE_RIGHT]),
        "M\u{2191}" => (&[MOVED_MOUSE], &[MOVE_UP]),
        "M\u{2193}" => (&[MOVED_MOUSE], &[MOVE_DOWN]),
        "M\u{2190}" => (&[MOVED_MOUSE], &[MOVE_LEFT]),
        "M\u{2192}" => (&[MOVED_MOUSE], &[MOVE_RIGHT]),
        _ => return None,
    };
    let drawn = |paths: &[&str]| Some(paths.iter().map(|path| contours(path)).collect::<Option<Vec<_>>>()?.concat());
    Some([drawn(white)?, drawn(red)?])
}

/// The outlines of an SVG path of absolute `M`, `L`, `C` and `Z`, in the icon cell's twips.
fn contours(path: &str) -> Option<Vec<Contour>> {
    let mut found: Vec<Contour> = Vec::new();
    let mut at = [0.0; 2];
    for outline in path.split('Z').map(str::trim).filter(|outline| !outline.is_empty()) {
        for (n, _) in outline.match_indices(['M', 'L', 'C']) {
            let rest = &outline[n + 1..];
            let numbers = rest[..rest.find(['M', 'L', 'C']).unwrap_or(rest.len())]
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<f64>, _>>()
                .ok()?;
            match (&outline[n..=n], numbers.as_slice()) {
                ("M", &[x, y]) => {
                    at = [x, y];
                    found.push(Contour { start: twips(at), edges: Vec::new() });
                }
                ("L", &[x, y]) => {
                    at = [x, y];
                    found.last_mut()?.edges.push(Edge::Line(twips(at)));
                }
                ("C", &[a, b, c, d, x, y]) => {
                    found.last_mut()?.edges.extend(curves(at, [a, b], [c, d], [x, y]));
                    at = [x, y];
                }
                _ => return None,
            }
        }
        let outline = found.last_mut()?;
        outline.edges.push(Edge::Line(outline.start));
    }
    Some(found)
}

/// A cubic curve as two of the movie's quadratic ones.
fn curves(from: [f64; 2], a: [f64; 2], b: [f64; 2], to: [f64; 2]) -> [Edge; 2] {
    let mix = |p: [f64; 2], q: [f64; 2]| [f64::midpoint(p[0], q[0]), f64::midpoint(p[1], q[1])];
    let (first, middle, last) = (mix(from, a), mix(a, b), mix(b, to));
    let (before, after) = (mix(first, middle), mix(middle, last));
    let half = mix(before, after);
    let curve = |p: [f64; 2], q: [f64; 2], r: [f64; 2], s: [f64; 2]| Edge::Curve {
        control: twips([0, 1].map(|n| (3.0 * (q[n] + r[n]) - p[n] - s[n]) / 4.0)),
        to: twips(s),
    };
    [curve(from, first, before, half), curve(half, after, last, to)]
}

/// A place in the drawings' cell of 128 in the icon's: ten twips to one, a little smaller round the middle, so the
/// mouse is as tall as a cap.
#[expect(clippy::cast_possible_truncation, reason = "a position inside one icon cell")]
fn twips([x, y]: [f64; 2]) -> Point {
    let place = |v: f64| (f64::from(super::CELL_TWIPS) / 2.0 + (v - 64.0) * 9.7).round() as i32;
    Point { x: place(x), y: place(y) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mouse_buttons_picture_is_inside_a_caps_edges() {
        for label in ["LMB", "RMB", "MMB", "M4", "M5", "Wh\u{2191}", "Wh\u{2193}", "Mouse", "M\u{2191}", "M\u{2193}", "M\u{2190}", "M\u{2192}"] {
            let [white, red] = picture(label).expect(label);
            assert!(!white.is_empty() && !red.is_empty(), "{label}");
            for point in white.iter().chain(&red).flat_map(Contour::points) {
                for at in [point.x, point.y] {
                    assert!((super::super::CAP_MARGIN_TWIPS..=super::super::CELL_TWIPS - super::super::CAP_MARGIN_TWIPS).contains(&at), "{label}: {point:?}");
                }
            }
        }
        assert!(picture("M").is_none());
    }

    /// The movie fills by the way an outline turns: a hole turns against what it is in.
    #[test]
    fn the_wheels_ring_is_a_hole_in_the_button() {
        let area = |c: &Contour| {
            let points: Vec<_> = c.points().collect();
            points.iter().zip(points.iter().cycle().skip(1)).map(|(p, q)| i64::from(p.x) * i64::from(q.y) - i64::from(q.x) * i64::from(p.y)).sum::<i64>()
        };
        for label in ["LMB", "RMB"] {
            let [white, red] = picture(label).expect(label);
            assert!(white.iter().all(|c| area(c) > 0), "{label}");
            assert!(area(&red[0]) > 0 && area(&red[1]) < 0, "{label}");
        }
    }

    #[test]
    fn mouse_prompt_accent_uses_buttercream_gold_with_wcag_aaa_contrast() {
        let srgb_lum = |[r, g, b, _]: [u8; 4]| {
            let lin = |c: u8| {
                let x = f64::from(c) / 255.0;
                if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
            };
            0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
        };
        assert_eq!(RED, [0xF4, 0xC9, 0x7A, 0xFF], "must be ButterCream Gold #F4C97A");
        assert_eq!(BERRY_ACCENT, [0xF0, 0x6E, 0x9C, 0xFF], "must be Berry Rose #F06E9C");
        let l_accent = srgb_lum(RED);
        let l_espresso = srgb_lum([0x12, 0x0E, 0x0C, 0xFF]);
        let ratio = (l_accent.max(l_espresso) + 0.05) / (l_accent.min(l_espresso) + 0.05);
        assert!(ratio >= 10.0, "expected strong contrast vs #120E0C, got {ratio:.2}:1");
    }
}
