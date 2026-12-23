//! The prompts' pictures of a mouse (`larp_game::prompts::mouse_picture`) in the panel's own pixels.

use larp_formats::gfx::{Contour, Edge};
use larp_game::prompts::{CELL_TWIPS, mouse_picture};

/// Closed outlines, in pixels.
type Outlines = Vec<Vec<(f32, f32)>>;

/// A mouse and what to press on it, its left edge at x 0 and the middle of its cell at y 0.
pub(super) struct Drawn {
    pub mouse: Outlines,
    pub press: Outlines,
    pub wide: f32,
}

/// The picture for a prompt label (`LMB`), in a cell `size` pixels high.
pub(super) fn drawn(label: &str, size: f32) -> Option<Drawn> {
    let scale = size / CELL_TWIPS as f32;
    let [mut mouse, mut press] = mouse_picture(label)?.map(|shape| shape.iter().map(|c| flat(c, scale)).collect::<Outlines>());
    let xs = || mouse.iter().chain(&press).flatten().map(|p| p.0);
    let (left, right) = (xs().fold(f32::MAX, f32::min), xs().fold(f32::MIN, f32::max));
    for p in mouse.iter_mut().chain(&mut press).flatten() {
        *p = (p.0 - left, p.1 - size / 2.0);
    }
    Some(Drawn { mouse, press, wide: right - left })
}

/// An outline with its curves as short lines.
fn flat(c: &Contour, scale: f32) -> Vec<(f32, f32)> {
    const STEPS: u8 = 6;
    let at = |p: larp_formats::gfx::Point| (p.x as f32 * scale, p.y as f32 * scale);
    let mut points = vec![at(c.start)];
    for edge in &c.edges {
        match *edge {
            Edge::Line(to) => points.push(at(to)),
            Edge::Curve { control, to } => {
                let (a, b, c) = (points[points.len() - 1], at(control), at(to));
                points.extend((1..=STEPS).map(|n| {
                    let t = f32::from(n) / f32::from(STEPS);
                    let on = |a: f32, b: f32, c: f32| (1.0 - t).powi(2) * a + 2.0 * t * (1.0 - t) * b + t * t * c;
                    (on(a.0, b.0, c.0), on(a.1, b.1, c.1))
                }));
            }
        }
    }
    points
}

/// How much of each pixel `outlines`, moved by `(dx, dy)`, cover: `each` gets those they touch. An outline in another
/// that turns the other way is a hole, as in the title's movie.
pub(super) fn cover(outlines: &[Vec<(f32, f32)>], (dx, dy): (f32, f32), mut each: impl FnMut(i32, i32, f32)) {
    /// Lines looked at in a row of pixels.
    const LINES: i32 = 8;
    let points = || outlines.iter().flatten();
    let side = |of: fn(&(f32, f32)) -> f32, by: f32| {
        let (low, high) = points().map(of).fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)));
        ((low + by).floor() as i32, (high + by).ceil() as i32)
    };
    if points().next().is_none() {
        return;
    }
    let ((left, right), (top, bottom)) = (side(|p| p.0, dx), side(|p| p.1, dy));
    let mut row = vec![0.0f32; (right - left).max(0) as usize];
    let mut crossed: Vec<(f32, i32)> = Vec::new();
    for y in top..bottom {
        row.fill(0.0);
        for line in 0..LINES {
            let at = y as f32 + (line as f32 + 0.5) / LINES as f32 - dy;
            crossed.clear();
            for outline in outlines {
                for (a, b) in outline.iter().zip(outline.iter().cycle().skip(1)) {
                    if (a.1 <= at) != (b.1 <= at) {
                        crossed.push((a.0 + (at - a.1) / (b.1 - a.1) * (b.0 - a.0) + dx - left as f32, if a.1 < b.1 { 1 } else { -1 }));
                    }
                }
            }
            crossed.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut turns = 0;
            for pair in crossed.windows(2) {
                turns += pair[0].1;
                if turns == 0 {
                    continue;
                }
                let (from, to) = (pair[0].0, pair[1].0);
                for x in from.floor() as usize..(to.ceil() as usize).min(row.len()) {
                    row[x] += (to.min(x as f32 + 1.0) - from.max(x as f32)).max(0.0) / LINES as f32;
                }
            }
        }
        for (x, &much) in row.iter().enumerate().filter(|(_, much)| **much > 0.0) {
            each(left + x as i32, y, much.min(1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{cover, drawn};

    #[test]
    fn a_hole_stays_empty_and_an_edge_is_covered_in_part() {
        let square = |a: f32, b: f32| vec![(a, a), (b, a), (b, b), (a, b)];
        let mut hole = square(1.0, 3.0);
        hole.reverse();
        let mut found = std::collections::HashMap::new();
        cover(&[square(0.0, 4.5), hole], (10.0, 20.0), |x, y, much| {
            found.insert((x - 10, y - 20), (much * 100.0).round() as i32);
        });
        let much = |x, y| found.get(&(x, y)).copied().unwrap_or(0);
        assert_eq!((much(0, 0), much(1, 1), much(2, 2), much(3, 3), much(4, 1), much(4, 4), much(5, 0)), (100, 0, 0, 100, 50, 25, 0));
    }

    #[test]
    fn every_mouse_key_the_menu_can_bind_has_a_picture_inside_its_cell() {
        for key in ["Mouse1", "mouse2", "Mouse3", "Mouse4", "Mouse5", "WheelUp", "WheelDown"] {
            let label = super::super::binds::picture_label(key).expect(key);
            let picture = drawn(label, 27.0).expect(key);
            assert!(picture.wide > 13.0 && picture.wide <= 27.0, "{key}: {}", picture.wide);
            assert!(picture.mouse.iter().chain(&picture.press).flatten().all(|p| p.0 >= 0.0 && p.1.abs() <= 13.5), "{key}");
        }
        assert_eq!(super::super::binds::picture_label("Shift"), None);
    }
}
