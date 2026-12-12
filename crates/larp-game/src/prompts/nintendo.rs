//! Switch Pro and paired Joy-Con labels for the title's positional Xbox
//! controls (`larpcity/larp` #5444, GPL-3.0-or-later). Only the pictures
//! change: SDL keeps supplying the same south/east/west/north input.

use larp_core::pad::PadControl;
use larp_formats::gfx::{Movie, ShapeBody};

use super::playstation::{Redraw, bodies_as};
use super::{Glyph, Refusal};

fn redraw(controls: &'static [PadControl]) -> Option<Redraw> {
    use PadControl as C;
    Some(match controls {
        [C::A] => Redraw::FaceLabel("B"), // south
        [C::B] => Redraw::FaceLabel("A"), // east
        [C::X] => Redraw::FaceLabel("Y"), // west
        [C::Y] => Redraw::FaceLabel("X"), // north
        [C::LeftShoulder] => Redraw::Bumper("L"),
        [C::RightShoulder] => Redraw::Bumper("R"),
        [C::LeftTrigger] => Redraw::Trigger("ZL"),
        [C::RightTrigger] => Redraw::Trigger("ZR"),
        [C::Menu] => Redraw::Button("+"),
        [C::View] => Redraw::Button("-"),
        _ => return None,
    })
}

#[cfg_attr(
    not(any(windows, test)),
    expect(dead_code, reason = "only the Windows hook draws the symbols")
)]
pub(crate) fn bodies(
    movie: &Movie,
    icons: &[(u32, Vec<u16>)],
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<ShapeBody>, Refusal> {
    bodies_as(movie, icons, glyph, "BAYXLRZ+-", "Nintendo", redraw)
}

#[cfg(test)]
pub(crate) fn nintendo(
    movie: &[u8],
    glyph: &dyn Fn(char) -> Option<Glyph>,
) -> Result<Vec<u8>, Refusal> {
    let super::Icons { movie, icons } = super::read_icons(movie)?;
    let bodies = bodies(&movie, &icons, glyph)?;
    movie.replace_shapes(&bodies).ok_or(Refusal::Unreadable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompts::playstation::tests::title_like;
    use larp_formats::gfx::{Contour, Edge, Movie};

    fn width(c: char) -> f64 {
        0.3 + "ABXYLRZ+-".find(c).unwrap() as f64 * 0.1
    }

    fn glyph(c: char) -> Option<Glyph> {
        let w = width(c);
        Some(Glyph {
            contours: vec![Contour {
                start: [0.0, 0.0],
                edges: [[w, 0.0], [w, 1.0], [0.0, 1.0], [0.0, 0.0]]
                    .map(Edge::Line)
                    .to_vec(),
            }],
            advance_ems: w + 0.1,
        })
    }

    fn assert_letter(movie: &Movie, id: u16, letter: char) {
        let shape = movie.shape_look(id).unwrap();
        let ratio = f64::from(shape.high.x - shape.low.x) / f64::from(shape.high.y - shape.low.y);
        assert!(
            (ratio - width(letter)).abs() < 0.01,
            "shape {id}: expected {letter}, got ratio {ratio}"
        );
    }

    #[test]
    fn the_movie_draws_physical_switch_labels_in_the_titles_control_slots() {
        let own = title_like();
        let drawn = nintendo(&own, &glyph).unwrap();
        let movie = Movie::parse(&drawn).unwrap();
        for (icon, label) in [
            (30, 'B'),
            (31, 'A'),
            (32, 'Y'),
            (33, 'X'),
            (34, 'L'),
            (36, 'R'),
            (38, '+'),
            (39, '-'),
        ] {
            assert_letter(&movie, 100 * icon + 2, label);
        }
        for (icon, last) in [(35, 'L'), (37, 'R')] {
            assert_letter(&movie, 100 * icon + 1, 'Z');
            assert_letter(&movie, 100 * icon + 2, last);
        }
        let original = Movie::parse(&own).unwrap();
        for icon in [4, 8, 12, 16, 17, 25, 26, 58, 59] {
            for part in 0..3 {
                let id = 100 * icon + part;
                assert_eq!(movie.shape_look(id), original.shape_look(id), "shape {id}");
            }
        }
    }

    #[test]
    fn an_unavailable_letter_leaves_that_button_intact() {
        let own = title_like();
        let drawn = nintendo(&own, &|c| if c == 'B' { None } else { glyph(c) }).unwrap();
        let original = Movie::parse(&own).unwrap();
        let movie = Movie::parse(&drawn).unwrap();
        assert_eq!(movie.shape_look(3002), original.shape_look(3002));
        assert_ne!(movie.shape_look(3102), original.shape_look(3102));
    }
}
