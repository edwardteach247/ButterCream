//! Classify writes from reachable instructions without constructing a full
//! instruction list (`40-delusion 214f32a`, `W8D-6`). Memory ownership must
//! remain conservative if any part of the program cannot be decoded.
use super::{Encoding, Flow, ShaderError, decode, flow_at, header, name};

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Writes {
    pub buffer: bool,
    pub address: bool,
    pub image: bool,
}

impl Writes {
    pub const UNKNOWN: Self = Self {
        buffer: true,
        address: true,
        image: true,
    };

    fn observe(&mut self, encoding: Encoding, opcode: u16) {
        use Encoding::*;
        let writes = |op: &str| op.contains("store") || op.contains("atomic");
        match encoding {
            Mubuf | Mtbuf | Smem | Flat | Global => {
                if name(encoding, opcode).is_none_or(|op| writes(op) && !op.contains("scratch")) {
                    self.buffer = true;
                    self.address |= matches!(encoding, Smem | Flat | Global);
                }
            }
            Mimg => self.image |= name(encoding, opcode).is_none_or(writes),
            Sop1 if name(encoding, opcode)
                .is_none_or(|op| matches!(op, "s_setpc_b64" | "s_swappc_b64")) =>
            {
                self.buffer = true;
                self.address = true;
            }
            _ => {}
        }
    }
}

/// Follow the same fallthroughs, conditional branches and calls as decode.
/// Far jumps require predecessor operands. For those and unusual streams,
/// use the full decoder once and keep all three answers from that walk.
pub fn writes(code: &[u8]) -> Result<Writes, ShaderError> {
    if let Some(summary) = walk(code) {
        return Ok(summary);
    }
    let mut summary = Writes::default();
    for op in decode(code)? {
        summary.observe(op.encoding, op.opcode);
    }
    Ok(summary)
}

fn walk(code: &[u8]) -> Option<Writes> {
    // Bound scratch even if a large constant table follows the program.
    if !code.len().is_multiple_of(4) || code.len() > 4 << 20 {
        return None;
    }
    let mut marks = vec![0u8; code.len() / 4];
    let mut pending = Vec::new();
    let mut offset = 0;
    let mut summary = Writes::default();
    loop {
        match marks.get(offset / 4)? {
            0 => {
                let (encoding, opcode, words, first) = header(code, offset).ok()?;
                let next = offset + 4 * words;
                let range = marks.get_mut(offset / 4..next / 4)?;
                // A target can precede an already visited interval or land
                // inside a literal. Neither may turn into a read-only result.
                if range.iter().any(|&mark| mark != 0) {
                    return None;
                }
                range.fill(2);
                range[0] = 1;
                summary.observe(encoding, opcode);
                if encoding == Encoding::Sop1 && name(encoding, opcode) == Some("s_setpc_b64") {
                    return None;
                }
                let flow = match encoding {
                    Encoding::Sopp | Encoding::Sopk => {
                        flow_at(encoding, opcode, first, offset, next, code.len()).ok()?
                    }
                    _ => Flow::Next,
                };
                match flow {
                    Flow::Next => {
                        offset = next;
                        continue;
                    }
                    Flow::Jump(to) => {
                        offset = to;
                        continue;
                    }
                    Flow::Branch(to) => {
                        pending.push(to);
                        offset = next;
                        continue;
                    }
                    Flow::Stop => {}
                }
            }
            1 => {}
            _ => return None,
        }
        let Some(to) = pending.pop() else {
            return Some(summary);
        };
        offset = to;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 0xbf810000;
    const STORE: u32 = 0xe0000000 | (0x1c << 18);
    const IMAGE: u32 = 0xf0000000 | (8 << 18);
    const GLOBAL: u32 = 0xdc000000 | (0x1c << 18) | (2 << 14);
    fn stream(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn writes_respect_reachability_padding_and_literal_words() {
        for (words, expected) in [
            (&[END, GLOBAL, 0, IMAGE, 0][..], [false, false, false]),
            (&[STORE, 0, END][..], [true, false, false]),
            (&[IMAGE, 0, END][..], [false, false, true]),
            (&[GLOBAL, 0, END][..], [true, true, false]),
            (
                &[0xbf820002, GLOBAL, 0, IMAGE, 0, END][..],
                [false, false, true],
            ),
            (
                &[0xbf840003, GLOBAL, 0, END, IMAGE, 0, END][..],
                [true, true, true],
            ),
            (&[0xbf84ffff, STORE, 0, END][..], [true, false, false]),
            (&[0xbe8003ff, GLOBAL, END][..], [false, false, false]),
            // Undefined SOP1 must not suppress possible raw writes.
            (&[0xbe8000ff, GLOBAL, END][..], [true, true, false]),
        ] {
            let bytes = stream(words);
            let effects = walk(&bytes).expect("ordinary instruction stream");
            assert_eq!([effects.buffer, effects.address, effects.image], expected);
            assert_eq!(writes(&bytes).unwrap(), effects);
        }
    }

    #[test]
    fn malformed_or_indirect_programs_keep_the_full_decoders_answer() {
        for words in [
            &[0xbf840001, STORE, 0, END][..],
            &[0xbf827fff][..],
            &[IMAGE][..],
            &[0xffff_ffff][..],
            &[][..],
        ] {
            let code = stream(words);
            assert!(walk(&code).is_none());
            assert!(decode(&code).is_err());
            assert!(writes(&code).is_err());
        }
        assert!(writes(&[1, 2, 3]).is_err());
        let code = stream(&[0xbe802000, END]);
        assert!(walk(&code).is_none());
        let result = writes(&code).unwrap();
        assert!(result.buffer && result.address && !result.image);
    }
}
