//! Icons of their own in the icon movie for keys (Series 1.0.2.1's movie).
//!
//! Taken from upstream LARP's pull request 1469 (`prompts/native.rs`,
//! GPL-3.0-or-later, github.com/larpcity/larp).
//!
//! The title draws an icon by number: it formats the class name
//! `platform_xbsx.input_icons.Main_Button_%d` (`0x2a52d80`) and makes an
//! object of that class. The icon movie (`input_icons.gfx`, ActionScript 3)
//! has one exported sprite per pad icon: a `SymbolClass` and an
//! `ExportAssets` entry naming it, and a class of that name in the movie's
//! code (`DoABC`) that extends `mx.core.SpriteAsset` and does nothing else.
//!
//! [`add_icons`] adds one such icon per key: two shapes (the cap and its
//! label), a sprite placing them as the pad icon 30's sprite places its own,
//! the two table entries, and a class copied from icon 30's (its instance
//! and class records, its script, and the three method bodies, with the
//! names and the class index changed). Nothing of the movie changes
//! otherwise. The numbers are chosen by the caller (`0x100 + virtual key`), above every pad icon's.

use std::ops::Range;

use larp_formats::gfx::{self, Contour};

/// Tag codes of the SWF tag stream.
const END: u16 = 0;
const PLACE_OBJECT_2: u16 = 26;
const DEFINE_SHAPE_3: u16 = 32;
const DEFINE_SPRITE: u16 = 39;
const EXPORT_ASSETS: u16 = 56;
const SYMBOL_CLASS: u16 = 76;
const DO_ABC: u16 = 82;
/// Tags whose body starts with the id of the character they define.
const DEFINES: &[u16] = &[
    2, 6, 7, 10, 11, 14, 20, 21, 22, 32, 33, 34, 35, 36, 37, 39, 46, 48, 60, 75, 83, 84, 87, 90, 91,
];
/// A tag header's length field when the real length follows.
const LONG_TAG: u16 = 0x3F;
/// The pad icon whose sprite and class the new icons copy: A.
const TEMPLATE_ICON: u32 = 30;
/// `PlaceObject2` flags of the template's placements: a character and a
/// matrix, nothing else.
const PLACES_WITH_MATRIX: u8 = 0x06;

/// One icon to add: its number, the cap (drawn white) and the label (drawn
/// black), in twips of one icon cell.
pub(crate) struct NewIcon {
    pub(crate) number: u32,
    pub(crate) cap: Vec<Contour>,
    pub(crate) label: Vec<Contour>,
    /// The label's colour, RGBA.
    pub(crate) colour: [u8; 4],
}

struct Tag {
    code: u16,
    start: usize,
    body: Range<usize>,
}

fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(*bytes.get(at..)?.first_chunk()?))
}

/// The tags of `bytes[range]`, up to and including the first end tag.
fn tags(bytes: &[u8], range: Range<usize>) -> Option<Vec<Tag>> {
    let mut found = Vec::new();
    let mut at = range.start;
    while at < range.end {
        let head = u16_at(bytes, at)?;
        let code = head >> 6;
        let (body, len) = match head & LONG_TAG {
            LONG_TAG => (at + 6, usize::try_from(u32_at(bytes, at + 2)?).ok()?),
            short => (at + 2, usize::from(short)),
        };
        let end = body.checked_add(len).filter(|&end| end <= range.end)?;
        found.push(Tag {
            code,
            start: at,
            body: body..end,
        });
        if code == END {
            break;
        }
        at = end;
    }
    Some(found)
}

/// A tag: its header (short when the body is) and its body.
fn put_tag(out: &mut Vec<u8>, code: u16, body: &[u8]) -> Option<()> {
    if body.len() < usize::from(LONG_TAG) {
        let short = u16::try_from(body.len()).ok()?;
        out.extend(((code << 6) | short).to_le_bytes());
    } else {
        out.extend(((code << 6) | LONG_TAG).to_le_bytes());
        out.extend(u32::try_from(body.len()).ok()?.to_le_bytes());
    }
    out.extend(body);
    Some(())
}

/// The entries of a `SymbolClass` or `ExportAssets` body: a count, then a
/// character id and a NUL-terminated name each.
fn named(body: &[u8]) -> Option<Vec<(u16, &[u8])>> {
    let mut rest = body.get(2..)?;
    let mut found = Vec::new();
    for _ in 0..u16_at(body, 0)? {
        let id = u16_at(rest, 0)?;
        let name = rest.get(2..)?;
        let end = name.iter().position(|&b| b == 0)?;
        found.push((id, name.get(..end)?));
        rest = name.get(end + 1..)?;
    }
    Some(found)
}

/// `body` with `added` entries after its own.
fn with_named(body: &[u8], added: &[(u16, String)]) -> Option<Vec<u8>> {
    let count = u16_at(body, 0)?.checked_add(u16::try_from(added.len()).ok()?)?;
    let mut out = count.to_le_bytes().to_vec();
    out.extend(body.get(2..)?);
    for (id, name) in added {
        out.extend(id.to_le_bytes());
        out.extend(name.as_bytes());
        out.push(0);
    }
    Some(out)
}

/// The icon number a class name ends in, after its last `_`.
fn number_of(name: &[u8]) -> Option<u32> {
    let digits = name.get(name.iter().rposition(|&b| b == b'_')? + 1..)?;
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// `movie` with `icons` added (those whose class the movie has already are
/// left out), and the numbers added. `Err` says why nothing was added.
pub(crate) fn add_icons(movie: &[u8], icons: &[NewIcon]) -> Result<(Vec<u8>, Vec<u32>), &'static str> {
    let field_bits = usize::from(movie.get(8).ok_or("no movie header")? >> 3);
    let first = 8 + (5 + 4 * field_bits).div_ceil(8) + 4;
    if movie.len() < first || !gfx::names_movie(movie.first_chunk().ok_or("no movie header")?, movie.len()) {
        return Err("not an uncompressed movie");
    }
    let tags = tags(movie, first..movie.len()).ok_or("a tag runs past the movie")?;
    let only = |code: u16| -> Result<&Tag, &'static str> {
        let mut found = tags.iter().filter(|tag| tag.code == code);
        match (found.next(), found.next()) {
            (Some(tag), None) => Ok(tag),
            _ => Err("the movie has no single ExportAssets, DoABC or SymbolClass tag"),
        }
    };
    let (export, abc_tag, symbols) = (only(EXPORT_ASSETS)?, only(DO_ABC)?, only(SYMBOL_CLASS)?);
    let body = |tag: &Tag| &movie[tag.body.clone()];
    let classes = named(body(symbols)).ok_or("the class table is cut short")?;
    named(body(export)).ok_or("the export table is cut short")?;
    let (template_id, template_name) = classes
        .iter()
        .find(|(_, name)| number_of(name) == Some(TEMPLATE_ICON))
        .copied()
        .ok_or("the movie has no class for icon 30")?;
    let template_name = std::str::from_utf8(template_name).map_err(|_| "icon 30's class name is not text")?;
    let prefix = template_name
        .strip_suffix(&TEMPLATE_ICON.to_string())
        .ok_or("icon 30's class name does not end in 30")?;
    let (package, class_prefix) = prefix.rsplit_once('.').ok_or("icon 30's class has no package")?;
    let template_class = &template_name[package.len() + 1..];

    // Icon 30's sprite: its frame count and how it places its shapes.
    let sprite = tags
        .iter()
        .filter(|tag| tag.code == DEFINE_SPRITE)
        .map(body)
        .find(|sprite| u16_at(sprite, 0) == Some(template_id))
        .ok_or("icon 30's class names no sprite")?;
    let frames = u16_at(sprite, 2).ok_or("icon 30's sprite is cut short")?;
    let own = self::tags(sprite, 4..sprite.len()).ok_or("icon 30's sprite is cut short")?;
    let placed = own
        .iter()
        .find(|tag| tag.code == PLACE_OBJECT_2)
        .map(|tag| &sprite[tag.body.clone()])
        .ok_or("icon 30's sprite places nothing")?;
    if placed.first() != Some(&PLACES_WITH_MATRIX) || placed.len() < 5 {
        return Err("icon 30's sprite places its shapes some other way");
    }
    let matrix = &placed[5..];

    let mut next_id = tags
        .iter()
        .filter(|tag| DEFINES.contains(&tag.code))
        .filter_map(|tag| u16_at(movie, tag.body.start))
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or("no character ids left")?;
    let mut take_id = || -> Result<u16, &'static str> {
        let id = next_id;
        next_id = next_id.checked_add(1).ok_or("no character ids left")?;
        Ok(id)
    };

    let mut defined = Vec::new();
    let mut entries: Vec<(u16, String)> = Vec::new();
    let mut new_classes: Vec<String> = Vec::new();
    let mut added = Vec::new();
    for icon in icons {
        let class = format!("{class_prefix}{}", icon.number);
        let full = format!("{package}.{class}");
        if classes.iter().any(|(_, name)| *name == full.as_bytes()) || added.contains(&icon.number) {
            continue;
        }
        let (cap_id, label_id, sprite_id) = (take_id()?, take_id()?, take_id()?);
        let cap = gfx::shape(cap_id, super::WHITE, &icon.cap).ok_or("a cap does not fit a shape")?;
        let Some(label) = gfx::shape(label_id, icon.colour, &icon.label) else {
            return Err("a label does not fit a shape");
        };
        let mut placements = Vec::new();
        for (depth, id) in [(1u16, cap_id), (2, label_id)] {
            let mut place = vec![PLACES_WITH_MATRIX];
            place.extend(depth.to_le_bytes());
            place.extend(id.to_le_bytes());
            place.extend(matrix);
            put_tag(&mut placements, PLACE_OBJECT_2, &place).ok_or("a placement is too long")?;
        }
        put_tag(&mut placements, END, &[]).ok_or("a placement is too long")?;
        let mut sprite_body = sprite_id.to_le_bytes().to_vec();
        sprite_body.extend(frames.to_le_bytes());
        sprite_body.extend(placements);
        put_tag(&mut defined, DEFINE_SHAPE_3, cap.bytes()).ok_or("a shape is too long")?;
        put_tag(&mut defined, DEFINE_SHAPE_3, label.bytes()).ok_or("a shape is too long")?;
        put_tag(&mut defined, DEFINE_SPRITE, &sprite_body).ok_or("a sprite is too long")?;
        entries.push((sprite_id, full));
        new_classes.push(class);
        added.push(icon.number);
    }
    if added.is_empty() {
        return Err("no icon to add");
    }

    // The code: flags, a name, then the ABC block.
    let abc_body = body(abc_tag);
    let name_end = abc_body
        .get(4..)
        .and_then(|rest| rest.iter().position(|&b| b == 0))
        .ok_or("the code block has no name")?
        + 5;
    let abc = abc::add_classes(&abc_body[name_end..], package, template_class, &new_classes)?;
    let mut new_abc = abc_body[..name_end].to_vec();
    new_abc.extend(abc);
    let new_export = with_named(body(export), &entries).ok_or("too many exports")?;
    let new_symbols = with_named(body(symbols), &entries).ok_or("too many classes")?;

    let mut out = Vec::with_capacity(movie.len() + defined.len() + 4096);
    out.extend(&movie[..first]);
    for tag in &tags {
        let replaced = match tag.code {
            EXPORT_ASSETS => {
                out.extend(&defined);
                Some(&new_export)
            }
            DO_ABC => Some(&new_abc),
            SYMBOL_CLASS => Some(&new_symbols),
            _ => None,
        };
        match replaced {
            Some(body) => put_tag(&mut out, tag.code, body).ok_or("a table is too long")?,
            None => out.extend(&movie[tag.start..tag.body.end]),
        }
    }
    let len = u32::try_from(out.len()).map_err(|_| "the movie is too long")?;
    out[4..8].copy_from_slice(&len.to_le_bytes());
    Ok((out, added))
}

/// The movie's code (ABC, ActionScript 3): classes copied from one of its own.
pub(crate) mod abc {
    use std::ops::Range;

    /// Reads the block's fields: unsigned variable-length integers (`u30`),
    /// bytes and runs of bytes.
    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }

    impl<'a> Reader<'a> {
        fn u8(&mut self) -> Option<u8> {
            let byte = *self.bytes.get(self.at)?;
            self.at += 1;
            Some(byte)
        }

        fn u30(&mut self) -> Option<u32> {
            let mut value = 0u32;
            for shift in (0..35).step_by(7) {
                let byte = self.u8()?;
                value |= u32::from(byte & 0x7F) << shift;
                if byte & 0x80 == 0 {
                    return Some(value);
                }
            }
            None
        }

        fn skip(&mut self, count: usize) -> Option<()> {
            let end = self.at.checked_add(count).filter(|&end| end <= self.bytes.len())?;
            self.at = end;
            Some(())
        }

        /// Entries of a constant pool array: its count includes entry 0.
        fn pool_count(&mut self) -> Option<u32> {
            Some(self.u30()?.saturating_sub(1))
        }
    }

    fn put_u30(out: &mut Vec<u8>, mut value: u32) {
        loop {
            let byte = (value & 0x7F) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    /// A class trait of a script.
    #[derive(Clone, Copy)]
    struct ClassTrait {
        kind: u8,
        slot: u32,
        class: u32,
    }

    /// Reads a trait list; the class traits are returned.
    fn traits(r: &mut Reader) -> Option<(u32, Vec<ClassTrait>)> {
        let count = r.u30()?;
        let mut classes = Vec::new();
        for _ in 0..count {
            r.u30()?;
            let kind = r.u8()?;
            match kind & 0x0F {
                0 | 6 => {
                    r.u30()?;
                    r.u30()?;
                    if r.u30()? != 0 {
                        r.u8()?;
                    }
                }
                1..=3 | 5 => {
                    r.u30()?;
                    r.u30()?;
                }
                4 => {
                    let slot = r.u30()?;
                    let class = r.u30()?;
                    classes.push(ClassTrait { kind, slot, class });
                }
                _ => return None,
            }
            if kind & 0x40 != 0 {
                for _ in 0..r.u30()? {
                    r.u30()?;
                }
            }
        }
        Some((count, classes))
    }

    struct Instance {
        name: u32,
        super_name: u32,
        flags: u8,
        protected: Option<u32>,
        interfaces: Range<usize>,
        init: u32,
        traits: u32,
    }

    struct Body {
        method: u32,
        stack: u32,
        locals: u32,
        scope_low: u32,
        scope_high: u32,
        code: Range<usize>,
        exceptions: u32,
        traits: u32,
    }

    /// The parts of a block this module copies or grows.
    struct Block {
        /// Integers, unsigned integers and doubles, kept as they are.
        numbers: Range<usize>,
        strings: Vec<Range<usize>>,
        strings_raw: Range<usize>,
        namespaces: Vec<(u8, u32)>,
        namespaces_raw: Range<usize>,
        namespace_sets_raw: Range<usize>,
        /// Each multiname's kind, namespace (or 0) and name string (or 0).
        multinames: Vec<(u8, u32, u32)>,
        multinames_raw: Range<usize>,
        methods: Vec<Range<usize>>,
        methods_raw: Range<usize>,
        metadata_raw: Range<usize>,
        instances: Vec<Instance>,
        instances_raw: Range<usize>,
        class_inits: Vec<(u32, u32)>,
        classes_raw: Range<usize>,
        scripts: Vec<(u32, u32, Vec<ClassTrait>)>,
        scripts_raw: Range<usize>,
        bodies: Vec<Body>,
        bodies_raw: Range<usize>,
    }

    fn read(bytes: &[u8]) -> Option<Block> {
        let mut r = Reader { bytes, at: 4 };
        let numbers_start = r.at;
        for _ in 0..r.pool_count()? {
            r.u30()?;
        }
        for _ in 0..r.pool_count()? {
            r.u30()?;
        }
        let doubles = r.pool_count()?;
        r.skip(8 * doubles as usize)?;
        let numbers = numbers_start..r.at;

        let count = r.pool_count()?;
        let start = r.at;
        let mut strings = Vec::new();
        for _ in 0..count {
            let len = r.u30()? as usize;
            let from = r.at;
            r.skip(len)?;
            strings.push(from..r.at);
        }
        let strings_raw = start..r.at;

        let count = r.pool_count()?;
        let start = r.at;
        let mut namespaces = Vec::new();
        for _ in 0..count {
            namespaces.push((r.u8()?, r.u30()?));
        }
        let namespaces_raw = start..r.at;

        let start = r.at;
        for _ in 0..r.pool_count()? {
            for _ in 0..r.u30()? {
                r.u30()?;
            }
        }
        let namespace_sets_raw = start..r.at;

        let count = r.pool_count()?;
        let start = r.at;
        let mut multinames = Vec::new();
        for _ in 0..count {
            let kind = r.u8()?;
            let entry = match kind {
                0x07 | 0x0D => (kind, r.u30()?, r.u30()?),
                0x0F | 0x10 => (kind, 0, r.u30()?),
                0x11 | 0x12 => (kind, 0, 0),
                0x09 | 0x0E => {
                    let name = r.u30()?;
                    r.u30()?;
                    (kind, 0, name)
                }
                0x1B | 0x1C => {
                    r.u30()?;
                    (kind, 0, 0)
                }
                0x1D => {
                    r.u30()?;
                    for _ in 0..r.u30()? {
                        r.u30()?;
                    }
                    (kind, 0, 0)
                }
                _ => return None,
            };
            multinames.push(entry);
        }
        let multinames_raw = start..r.at;

        let count = r.u30()?;
        let start = r.at;
        let mut methods = Vec::new();
        for _ in 0..count {
            let from = r.at;
            let params = r.u30()?;
            r.u30()?;
            for _ in 0..params {
                r.u30()?;
            }
            r.u30()?;
            let flags = r.u8()?;
            if flags & 0x08 != 0 {
                for _ in 0..r.u30()? {
                    r.u30()?;
                    r.u8()?;
                }
            }
            if flags & 0x80 != 0 {
                for _ in 0..params {
                    r.u30()?;
                }
            }
            methods.push(from..r.at);
        }
        let methods_raw = start..r.at;

        let start = r.at;
        for _ in 0..r.u30()? {
            r.u30()?;
            for _ in 0..r.u30()? {
                r.u30()?;
                r.u30()?;
            }
        }
        let metadata_raw = start..r.at;

        let count = r.u30()?;
        let start = r.at;
        let mut instances = Vec::new();
        for _ in 0..count {
            let name = r.u30()?;
            let super_name = r.u30()?;
            let flags = r.u8()?;
            let protected = if flags & 0x08 != 0 { Some(r.u30()?) } else { None };
            let from = r.at;
            for _ in 0..r.u30()? {
                r.u30()?;
            }
            let interfaces = from..r.at;
            let init = r.u30()?;
            let (traits, _) = traits(&mut r)?;
            instances.push(Instance {
                name,
                super_name,
                flags,
                protected,
                interfaces,
                init,
                traits,
            });
        }
        let instances_raw = start..r.at;
        let start = r.at;
        let mut class_inits = Vec::new();
        for _ in 0..count {
            let init = r.u30()?;
            let (traits, _) = traits(&mut r)?;
            class_inits.push((init, traits));
        }
        let classes_raw = start..r.at;

        let count = r.u30()?;
        let start = r.at;
        let mut scripts = Vec::new();
        for _ in 0..count {
            let init = r.u30()?;
            let (traits, classes) = traits(&mut r)?;
            scripts.push((init, traits, classes));
        }
        let scripts_raw = start..r.at;

        let count = r.u30()?;
        let start = r.at;
        let mut bodies = Vec::new();
        for _ in 0..count {
            let method = r.u30()?;
            let stack = r.u30()?;
            let locals = r.u30()?;
            let scope_low = r.u30()?;
            let scope_high = r.u30()?;
            let len = r.u30()? as usize;
            let from = r.at;
            r.skip(len)?;
            let code = from..r.at;
            let exceptions = r.u30()?;
            for _ in 0..exceptions * 5 {
                r.u30()?;
            }
            let (traits, _) = traits(&mut r)?;
            bodies.push(Body {
                method,
                stack,
                locals,
                scope_low,
                scope_high,
                code,
                exceptions,
                traits,
            });
        }
        let bodies_raw = start..r.at;
        (r.at == bytes.len()).then_some(Block {
            numbers,
            strings,
            strings_raw,
            namespaces,
            namespaces_raw,
            namespace_sets_raw,
            multinames,
            multinames_raw,
            methods,
            methods_raw,
            metadata_raw,
            instances,
            instances_raw,
            class_inits,
            classes_raw,
            scripts,
            scripts_raw,
            bodies,
            bodies_raw,
        })
    }

    /// The code of a script's initialiser with the class it makes changed:
    /// the property it finds and sets is `name`, the class it makes `class`.
    /// `None` when an instruction is not one a class script uses, or the
    /// class is not made and set exactly once.
    fn script_code(code: &[u8], is_template: &dyn Fn(u32) -> bool, template_class: u32, name: u32, class: u32) -> Option<Vec<u8>> {
        let mut r = Reader { bytes: code, at: 0 };
        let mut out = Vec::with_capacity(code.len() + 4);
        let (mut made, mut set) = (0, 0);
        while r.at < code.len() {
            let op = r.u8()?;
            out.push(op);
            match op {
                // getlocal0..3, pushscope, popscope, returnvoid, getglobalscope, pop, dup
                0xD0..=0xD3 | 0x30 | 0x1D | 0x47 | 0x64 | 0x29 | 0x2A => {}
                // getscopeobject
                0x65 => out.push(r.u8()?),
                // findpropstrict, findproperty, initproperty, setproperty
                0x5D | 0x5E | 0x68 | 0x61 => {
                    let operand = r.u30()?;
                    if is_template(operand) {
                        put_u30(&mut out, name);
                        set += usize::from(op == 0x68 || op == 0x61);
                    } else {
                        put_u30(&mut out, operand);
                    }
                }
                // newclass
                0x58 => {
                    let operand = r.u30()?;
                    if operand != template_class {
                        return None;
                    }
                    put_u30(&mut out, class);
                    made += 1;
                }
                // getlex, getproperty, constructsuper
                0x60 | 0x66 | 0x49 => put_u30(&mut out, r.u30()?),
                _ => return None,
            }
        }
        (made == 1 && set == 1).then_some(out)
    }

    fn grown(count: usize, added: usize) -> Option<u32> {
        u32::try_from(count + added + 1).ok()
    }

    /// `bytes` (an ABC block) with a class named `names[i]` in `package` for
    /// each name, copied from the class `template` of `package`.
    pub(crate) fn add_classes(bytes: &[u8], package: &str, template: &str, names: &[String]) -> Result<Vec<u8>, &'static str> {
        let block = read(bytes).ok_or("the code block cannot be read")?;
        let text = |index: u32| -> Option<&[u8]> {
            let range = block.strings.get(usize::try_from(index).ok()?.checked_sub(1)?)?;
            bytes.get(range.clone())
        };
        let multiname = |index: u32| block.multinames.get(usize::try_from(index).ok()?.checked_sub(1)?).copied();
        let namespace = |index: u32| block.namespaces.get(usize::try_from(index).ok()?.checked_sub(1)?).copied();
        let names_template = |index: u32| {
            multiname(index).is_some_and(|(_, _, name)| text(name) == Some(template.as_bytes()))
        };
        let class = block
            .instances
            .iter()
            .position(|instance| {
                multiname(instance.name).is_some_and(|(kind, ns, name)| {
                    matches!(kind, 0x07 | 0x0D)
                        && text(name) == Some(template.as_bytes())
                        && namespace(ns).and_then(|(_, ns_name)| text(ns_name)) == Some(package.as_bytes())
                })
            })
            .ok_or("the code has no class for icon 30")?;
        let instance = &block.instances[class];
        let (class_init, class_traits) = block.class_inits[class];
        if instance.traits != 0 || class_traits != 0 {
            return Err("icon 30's class has members");
        }
        let class_u32 = u32::try_from(class).map_err(|_| "too many classes")?;
        let (script_init, script_trait) = block
            .scripts
            .iter()
            .find_map(|(init, count, classes)| match classes.as_slice() {
                [only] if *count == 1 && only.class == class_u32 => Some((*init, *only)),
                _ => None,
            })
            .ok_or("icon 30's class is not alone in a script")?;
        let body_of = |method: u32| {
            block
                .bodies
                .iter()
                .find(|body| body.method == method && body.exceptions == 0 && body.traits == 0)
                .ok_or("a method of icon 30's class has no plain body")
        };
        let (instance_body, class_body, script_body) = (body_of(instance.init)?, body_of(class_init)?, body_of(script_init)?);
        let method_bytes = |method: u32| {
            block
                .methods
                .get(method as usize)
                .and_then(|range| bytes.get(range.clone()))
                .ok_or("a method of icon 30's class is missing")
        };
        let (name_ns, _) = multiname(instance.name)
            .map(|(_, ns, _)| (ns, ()))
            .ok_or("icon 30's class has no name")?;
        // The protected namespace is `package:Class`: each class gets its own.
        let protected = match instance.protected {
            Some(ns) => {
                let (kind, name) = namespace(ns).ok_or("icon 30's protected namespace is missing")?;
                let own = format!("{package}:{template}");
                Some((kind, text(name) == Some(own.as_bytes()), ns))
            }
            None => None,
        };

        let (strings, namespaces, multinames) = (block.strings.len(), block.namespaces.len(), block.multinames.len());
        let (methods, classes, scripts, bodies) =
            (block.methods.len(), block.instances.len(), block.scripts.len(), block.bodies.len());
        let first_string = strings + 1;
        let first_namespace = namespaces + 1;
        let first_multiname = multinames + 1;
        let own_protected = protected.is_some_and(|(_, own, _)| own);
        let strings_each = if own_protected { 2 } else { 1 };
        let to_u32 = |value: usize| u32::try_from(value).map_err(|_| "the code is too large");

        let mut new_strings: Vec<String> = Vec::new();
        let mut new_namespaces: Vec<(u8, u32)> = Vec::new();
        let mut new_multinames: Vec<u32> = Vec::new();
        let mut new_methods: Vec<u8> = Vec::new();
        let mut new_instances = Vec::new();
        let mut new_classes = Vec::new();
        let mut new_scripts = Vec::new();
        let mut new_bodies = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let name_string = to_u32(first_string + i * strings_each)?;
            new_strings.push(name.clone());
            let protected_ns = match protected {
                Some((kind, true, _)) => {
                    new_strings.push(format!("{package}:{name}"));
                    new_namespaces.push((kind, name_string + 1));
                    Some(to_u32(first_namespace + new_namespaces.len() - 1)?)
                }
                Some((_, false, ns)) => Some(ns),
                None => None,
            };
            new_multinames.push(name_string);
            let multiname = to_u32(first_multiname + i)?;
            let method = to_u32(methods + 3 * i)?;
            let class_index = to_u32(classes + i)?;

            new_methods.extend(method_bytes(instance.init)?);
            new_methods.extend(method_bytes(class_init)?);
            new_methods.extend(method_bytes(script_init)?);

            put_u30(&mut new_instances, multiname);
            put_u30(&mut new_instances, instance.super_name);
            new_instances.push(instance.flags);
            if let Some(ns) = protected_ns {
                put_u30(&mut new_instances, ns);
            }
            new_instances.extend(&bytes[instance.interfaces.clone()]);
            put_u30(&mut new_instances, method);
            put_u30(&mut new_instances, 0);

            put_u30(&mut new_classes, method + 1);
            put_u30(&mut new_classes, 0);

            put_u30(&mut new_scripts, method + 2);
            put_u30(&mut new_scripts, 1);
            put_u30(&mut new_scripts, multiname);
            new_scripts.push(script_trait.kind & !0x40);
            put_u30(&mut new_scripts, script_trait.slot);
            put_u30(&mut new_scripts, class_index);

            let script = script_code(&bytes[script_body.code.clone()], &names_template, class_u32, multiname, class_index)
                .ok_or("icon 30's script does something else")?;
            for (offset, body, code) in [
                (0, instance_body, bytes[instance_body.code.clone()].to_vec()),
                (1, class_body, bytes[class_body.code.clone()].to_vec()),
                (2, script_body, script),
            ] {
                put_u30(&mut new_bodies, method + offset);
                for field in [body.stack, body.locals, body.scope_low, body.scope_high] {
                    put_u30(&mut new_bodies, field);
                }
                put_u30(&mut new_bodies, to_u32(code.len())?);
                new_bodies.extend(code);
                put_u30(&mut new_bodies, 0);
                put_u30(&mut new_bodies, 0);
            }
        }

        let mut out = Vec::with_capacity(bytes.len() + 64 * names.len());
        out.extend(&bytes[..4]);
        out.extend(&bytes[block.numbers.clone()]);
        put_u30(&mut out, grown(strings, new_strings.len()).ok_or("too many strings")?);
        out.extend(&bytes[block.strings_raw.clone()]);
        for string in &new_strings {
            put_u30(&mut out, to_u32(string.len())?);
            out.extend(string.as_bytes());
        }
        put_u30(&mut out, grown(namespaces, new_namespaces.len()).ok_or("too many namespaces")?);
        out.extend(&bytes[block.namespaces_raw.clone()]);
        for &(kind, name) in &new_namespaces {
            out.push(kind);
            put_u30(&mut out, name);
        }
        out.extend(&bytes[block.namespace_sets_raw.clone()]);
        put_u30(&mut out, grown(multinames, new_multinames.len()).ok_or("too many names")?);
        out.extend(&bytes[block.multinames_raw.clone()]);
        for &name in &new_multinames {
            out.push(0x07);
            put_u30(&mut out, name_ns);
            put_u30(&mut out, name);
        }
        put_u30(&mut out, to_u32(methods + 3 * names.len())?);
        out.extend(&bytes[block.methods_raw.clone()]);
        out.extend(new_methods);
        out.extend(&bytes[block.metadata_raw.clone()]);
        put_u30(&mut out, to_u32(classes + names.len())?);
        out.extend(&bytes[block.instances_raw.clone()]);
        out.extend(new_instances);
        out.extend(&bytes[block.classes_raw.clone()]);
        out.extend(new_classes);
        put_u30(&mut out, to_u32(scripts + names.len())?);
        out.extend(&bytes[block.scripts_raw.clone()]);
        out.extend(new_scripts);
        put_u30(&mut out, to_u32(bodies + 3 * names.len())?);
        out.extend(&bytes[block.bodies_raw.clone()]);
        out.extend(new_bodies);
        Ok(out)
    }

    /// The fully qualified class names of a block (`package.Class`), in
    /// class order, for the tests.
    #[cfg(test)]
    pub(crate) fn class_names(bytes: &[u8]) -> Option<Vec<String>> {
        let block = read(bytes)?;
        let text = |index: u32| {
            let range = block.strings.get(usize::try_from(index).ok()?.checked_sub(1)?)?;
            String::from_utf8(bytes.get(range.clone())?.to_vec()).ok()
        };
        block
            .instances
            .iter()
            .map(|instance| {
                let (_, ns, name) = *block.multinames.get(usize::try_from(instance.name).ok()?.checked_sub(1)?)?;
                let (_, ns_name) = *block.namespaces.get(usize::try_from(ns).ok()?.checked_sub(1)?)?;
                Some(format!("{}.{}", text(ns_name)?, text(name)?))
            })
            .collect()
    }

    /// A block like the icon movie's: a base class, then `Main_Button_30` in
    /// `platform_xbsx.input_icons` with its protected namespace, its script
    /// and three bodies (the script's code as Series 1.0.2.1's).
    #[cfg(test)]
    pub(crate) fn fixture() -> Vec<u8> {
        let mut b = vec![0x10, 0x00, 0x2E, 0x00];
        // No integers, unsigned integers or doubles.
        b.extend([0, 0, 0]);
        let strings = ["mx.core", "SpriteAsset", "platform_xbsx.input_icons", "Main_Button_30", "platform_xbsx.input_icons:Main_Button_30", ""];
        put_u30(&mut b, u32::try_from(strings.len() + 1).unwrap());
        for s in strings {
            put_u30(&mut b, u32::try_from(s.len()).unwrap());
            b.extend(s.as_bytes());
        }
        // Namespaces: 1 mx.core, 2 the package, 3 the protected one.
        b.extend([4, 0x16, 1, 0x16, 3, 0x18, 5]);
        // No namespace sets.
        b.push(0);
        // Multinames: 1 SpriteAsset, 2 Main_Button_30, 3 Main_Button_30 again.
        b.extend([4, 0x07, 1, 2, 0x07, 2, 4, 0x07, 2, 4]);
        // Methods 0..=4: the base's two, then the class's three, no names.
        b.push(5);
        for _ in 0..5 {
            b.extend([0, 0, 0, 0]);
        }
        // No metadata.
        b.push(0);
        // Classes: 0 SpriteAsset (sealed), 1 Main_Button_30.
        b.extend([2, 1, 0, 1, 0, 0, 0]);
        b.extend([2, 1, 0x09, 3, 0, 2, 0]);
        b.extend([1, 0, 3, 0]);
        // Scripts: 0 (init 1) makes the base, 1 (init 4) makes
        // Main_Button_30; one class trait each, in slot 1.
        b.extend([2, 1, 1, 1, 0x04, 1, 0, 4, 1, 2, 0x04, 1, 1]);
        // Bodies: the class's three; the script's code as the title's
        // (findpropstrict, getlex, newclass, initproperty).
        let script: &[u8] = &[0xD0, 0x30, 0x5D, 3, 0x60, 1, 0x30, 0x60, 1, 0x58, 1, 0x1D, 0x68, 2, 0x47];
        let bodies: [(u8, &[u8]); 3] = [(2, &[0xD0, 0x30, 0xD0, 0x49, 0, 0x47]), (3, &[0xD0, 0x30, 0x47]), (4, script)];
        b.push(3);
        for (method, code) in bodies {
            b.extend([method, 2, 1, 9, 10, u8::try_from(code.len()).unwrap()]);
            b.extend(code);
            b.extend([0, 0]);
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use larp_formats::gfx::{Contour, Edge, Movie, Point};

    use super::super::fixtures::{DEFINE_SHAPE_3, DEFINE_SPRITE, SYMBOL_CLASS, tag};
    use super::{DO_ABC, NewIcon, abc, add_icons, tags};

    fn square() -> Vec<Contour> {
        let p = |x, y| Point { x, y };
        vec![Contour {
            start: p(0, 0),
            edges: vec![Edge::Line(p(100, 0)), Edge::Line(p(100, 100)), Edge::Line(p(0, 100)), Edge::Line(p(0, 0))],
        }]
    }

    /// A movie of one icon (shapes 1 and 2, sprite 3) exported and classed
    /// as the title's are, named `class`, with the fixture's code.
    fn movie(class: &str) -> Vec<u8> {
        let mut bytes = b"GFX\x0b\x00\x00\x00\x00\x00\x00\x1e\x01\x00".to_vec();
        for id in [1u16, 2] {
            bytes.extend(tag(DEFINE_SHAPE_3, &[id.to_le_bytes(), [0xAB, 0xCD]].concat()));
        }
        let place = |depth: u8, id: u8| tag(26, &[0x06, depth, 0, id, 0, 0x00]);
        let mut sprite = vec![3, 0, 0, 0];
        sprite.extend(place(1, 1));
        sprite.extend(place(2, 2));
        sprite.extend(tag(0, &[]));
        bytes.extend(tag(DEFINE_SPRITE, &sprite));
        let table = [&[1u8, 0, 3, 0][..], class.as_bytes(), &[0]].concat();
        bytes.extend(tag(56, &table));
        let mut code = vec![1, 0, 0, 0];
        code.extend(b"frame1\x00");
        code.extend(abc::fixture());
        bytes.extend(tag(DO_ABC, &code));
        bytes.extend(tag(SYMBOL_CLASS, &table));
        bytes.extend(tag(1, &[]));
        bytes.extend(tag(0, &[]));
        let len = u32::try_from(bytes.len()).unwrap().to_le_bytes();
        bytes[4..8].copy_from_slice(&len);
        bytes
    }

    /// The ABC block of a fixture movie (13 bytes of header).
    fn code(movie: &[u8]) -> Vec<u8> {
        let tags = tags(movie, 13..movie.len()).unwrap();
        let body = &movie[tags.iter().find(|tag| tag.code == DO_ABC).unwrap().body.clone()];
        body[4 + b"frame1\x00".len()..].to_vec()
    }

    /// The byte literals above were once written with raw control bytes;
    /// they are escapes now and must still mean the same bytes.
    #[test]
    fn the_escaped_byte_literals_keep_their_values() {
        assert_eq!(
            b"GFX\x0b\x00\x00\x00\x00\x00\x00\x1e\x01\x00".as_slice(),
            [0x47, 0x46, 0x58, 0x0b, 0, 0, 0, 0, 0, 0, 0x1e, 0x01, 0].as_slice()
        );
        assert_eq!(b"frame1\x00".as_slice(), [b'f', b'r', b'a', b'm', b'e', b'1', 0].as_slice());
    }

    const BUTTON_30: &str = "platform_xbsx.input_icons.Main_Button_30";

    #[test]
    fn the_fixture_code_reads_and_names_its_classes() {
        assert_eq!(
            abc::class_names(&abc::fixture()),
            Some(vec!["mx.core.SpriteAsset".to_owned(), BUTTON_30.to_owned()])
        );
    }

    #[test]
    fn each_icon_gets_a_sprite_an_export_a_class_entry_and_a_class() {
        let icons = [0x11B, 0x200].map(|number| NewIcon { number, cap: square(), label: square(), colour: super::super::BLACK });

        let (out, added) = add_icons(&movie(BUTTON_30), &icons).unwrap();

        assert_eq!(added, [0x11B, 0x200]);
        let parsed = Movie::parse(&out).unwrap();
        let classes: Vec<(u16, String)> = parsed
            .classes()
            .unwrap()
            .into_iter()
            .map(|(id, name)| (id, String::from_utf8(name.to_vec()).unwrap()))
            .collect();
        let new = ["platform_xbsx.input_icons.Main_Button_283", "platform_xbsx.input_icons.Main_Button_512"];
        assert_eq!(classes, [(3, BUTTON_30.to_owned()), (6, new[0].to_owned()), (9, new[1].to_owned())]);
        // Two shapes and a sprite each, the sprite placing both.
        let sprites = parsed.sprites().unwrap();
        assert_eq!(sprites.len(), 3);
        assert_eq!(sprites[1].placements.len(), 2);
        assert_eq!(parsed.shape_counts().len(), 6);
        // The code has a class for each, after its own.
        let names = abc::class_names(&code(&out)).unwrap();
        assert_eq!(names, ["mx.core.SpriteAsset", BUTTON_30, new[0], new[1]]);
        // Adding them again adds nothing.
        assert_eq!(add_icons(&out, &icons).err(), Some("no icon to add"));
    }

    #[test]
    fn a_new_class_script_makes_and_sets_its_own_class() {
        let icons = [NewIcon { number: 0x141, cap: square(), label: square(), colour: super::super::BLACK }];
        let (out, _) = add_icons(&movie(BUTTON_30), &icons).unwrap();
        let code = code(&out);
        // The last body: newclass 2 (the new class), initproperty of the new name (4).
        let script = [0xD0, 0x30, 0x5D, 4, 0x60, 1, 0x30, 0x60, 1, 0x58, 2, 0x1D, 0x68, 4, 0x47];
        assert!(code.windows(script.len()).any(|w| w == script));
    }

    #[test]
    fn a_movie_without_icon_30_gets_nothing() {
        let icons = [NewIcon { number: 0x11B, cap: square(), label: square(), colour: super::super::BLACK }];
        let other = movie("platform_xbsx.input_icons.Main_Button_31");
        assert_eq!(add_icons(&other, &icons).err(), Some("the movie has no class for icon 30"));
        assert!(add_icons(b"GFX", &icons).is_err());
    }
}
