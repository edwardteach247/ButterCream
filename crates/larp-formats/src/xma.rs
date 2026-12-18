//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::sync::OnceLock;

use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

// Packets.

/// A packet's header fields.
#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// One frame's bits gathered out of its packets.
#[derive(Debug, Clone)]
pub struct Frame {
    /// The frame from its length field on, MSB first.
    pub data: Vec<u8>,
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    /// The packet where a second input buffer begins in `data`
    /// ([`read_frame_across`]; [`NO_SEAM`] for one buffer): the stream goes
    /// on there only if the first buffer's packets lead to it exactly.
    seam: usize,
}

/// [`Cursor::seam`] of one buffer.
const NO_SEAM: usize = usize::MAX;

/// The packet the stream goes on in after packet `previous - 1`, which
/// says `skip` packets of other streams follow it; `None` when that jumps
/// over the seam.
fn next_packet(previous: usize, skip: usize, seam: usize) -> Option<usize> {
    let next = previous + skip;
    (previous > seam || next <= seam).then_some(next)
}

impl Cursor<'_> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = next_packet(previous, skip, self.seam)? * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline]
    fn bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let in_packet = self.pos % PACKET_BITS;
        if in_packet != 0 && in_packet + (n as usize) <= PACKET_BITS && n <= 24 {
            let byte_off = self.pos >> 3;
            let bit_off = (self.pos & 7) as u32;
            if let Some(chunk) = self.data.get(byte_off..byte_off + 4) {
                let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                self.pos += n as usize;
                return Some((raw << bit_off) >> (32 - n));
            }
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }

    /// A payload byte, MSB first. At a packet edge the individual bits
    /// may be separated by a header and other streams' packets.
    #[cfg(test)]
    fn byte(&mut self) -> Option<u8> {
        let in_packet = self.pos % PACKET_BITS;
        if in_packet == 0 || in_packet > PACKET_BITS - 8 {
            return self.bits(8).map(|v| v as u8);
        }
        let at = self.pos / 8;
        let shift = self.pos % 8;
        let first = *self.data.get(at)?;
        let byte = if shift == 0 {
            first
        } else {
            (first << shift) | (self.data.get(at + 1)? >> (8 - shift))
        };
        self.pos += 8;
        Some(byte)
    }
}

/// Metadata of a frame read into a caller-owned byte buffer ([`read_frame_into`]
/// and [`read_frame_into_with_cursor`]).
#[derive(Debug, Clone, Copy)]
pub struct FrameMeta {
    pub bits: usize,
    pub start: usize,
    pub next: Option<usize>,
}

/// Cached within-packet frame index from sequential
/// [`read_frame_into_with_cursor`] calls so advancing within a packet is `O(1)`
/// instead of rescanning from `first_frame_bit` on every frame (LarpCity `#3828`).
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketCursor {
    data_ptr: usize,
    data_len: usize,
    expected_bit: Option<usize>,
    packet_index: usize,
    frame_index: Option<u32>,
}

/// Reads the frame starting at bit `start` (a frame start inside a packet's
/// payload) of `data`, a buffer of whole packets of one stream.
pub fn read_frame(data: &[u8], start: usize) -> Option<Frame> {
    let mut out = Vec::new();
    let (meta, _, _) = read_frame_into_in(data, start, NO_SEAM, &mut out, None)?;
    Some(Frame {
        data: out,
        bits: meta.bits,
        start: meta.start,
        next: meta.next,
    })
}

/// Like [`read_frame`], reusing caller-provided `out` storage to avoid
/// per-frame heap allocations on the audio decode thread.
pub fn read_frame_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<FrameMeta> {
    read_frame_into_in(data, start, NO_SEAM, out, None).map(|(meta, _, _)| meta)
}

/// Sequential variant of [`read_frame_into`] that carries the within-packet
/// frame index in `cursor` across consecutive frames, avoiding `O(frames^2)`
/// rescans per packet while matching [`read_frame_into`] identically on seeks
/// or buffer changes.
pub fn read_frame_into_with_cursor(
    data: &[u8],
    start: usize,
    out: &mut Vec<u8>,
    cursor: &mut PacketCursor,
) -> Option<FrameMeta> {
    let packet_index = start / PACKET_BITS;
    let known_index = if cursor.data_ptr == data.as_ptr() as usize
        && cursor.data_len == data.len()
        && cursor.expected_bit == Some(start)
        && cursor.packet_index == packet_index
    {
        cursor.frame_index
    } else {
        None
    };
    let Some((meta, _, next_frame_index)) = read_frame_into_in(data, start, NO_SEAM, out, known_index) else {
        *cursor = PacketCursor::default();
        return None;
    };
    *cursor = match meta.next {
        Some(next_bit) => {
            let next_packet = next_bit / PACKET_BITS;
            PacketCursor {
                data_ptr: data.as_ptr() as usize,
                data_len: data.len(),
                expected_bit: Some(next_bit),
                packet_index: next_packet,
                frame_index: if next_packet == packet_index {
                    next_frame_index
                } else {
                    None
                },
            }
        }
        None => PacketCursor::default(),
    };
    Some(meta)
}

/// [`read_frame`] in `data` with a second buffer from packet `seam` on;
/// also the bit after the frame's last.
fn read_frame_in(data: &[u8], start: usize, seam: usize) -> Option<(Frame, usize)> {
    let mut out = Vec::new();
    let (meta, end, _) = read_frame_into_in(data, start, seam, &mut out, None)?;
    Some((
        Frame {
            data: out,
            bits: meta.bits,
            start: meta.start,
            next: meta.next,
        },
        end,
    ))
}

fn read_frame_into_in(
    data: &[u8],
    start: usize,
    seam: usize,
    out: &mut Vec<u8>,
    known_index: Option<u32>,
) -> Option<(FrameMeta, usize, Option<u32>)> {
    out.clear();
    let mut cursor = Cursor { data, pos: start, seam };
    let bits = cursor.bits(LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    let need_bytes = bits.div_ceil(8);
    if out.capacity() < need_bytes {
        out.reserve(need_bytes - out.len());
    }
    let mut cursor = Cursor { data, pos: start, seam };
    let mut rem_bytes = bits / 8;
    while rem_bytes > 0 {
        let in_packet = cursor.pos % PACKET_BITS;
        if in_packet == 0 {
            let previous = cursor.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(data, previous - 1)?.skip as usize;
                cursor.pos = next_packet(previous, skip, seam)? * PACKET_BITS;
            }
            cursor.pos += HEADER_BITS;
        }
        let in_packet = cursor.pos % PACKET_BITS;
        let avail_bytes = (PACKET_BITS - in_packet) / 8;
        if avail_bytes == 0 {
            out.push(cursor.bits(8)? as u8);
            rem_bytes -= 1;
            continue;
        }
        let n = rem_bytes.min(avail_bytes);
        let at = cursor.pos / 8;
        let shift = cursor.pos & 7;
        if shift == 0 {
            out.extend_from_slice(data.get(at..at + n)?);
        } else {
            let src = data.get(at..at + n + 1)?;
            let rshift = 8 - shift;
            let base = out.len();
            out.reserve(n);
            // SAFETY: `n` bytes reserved, `src.len() == n + 1`; every byte in
            // `base..base + n` is initialized before `set_len`.
            unsafe {
                let dst = out.as_mut_ptr().add(base);
                let sp = src.as_ptr();
                let mut i = 0usize;
                while i + 8 <= n {
                    let w = u64::from_be_bytes(sp.add(i).cast::<[u8; 8]>().read_unaligned());
                    let next_byte = *sp.add(i + 8);
                    let shifted = (w << shift) | (u64::from(next_byte) >> rshift);
                    dst.add(i).cast::<[u8; 8]>().write_unaligned(shifted.to_be_bytes());
                    i += 8;
                }
                while i < n {
                    *dst.add(i) = (*sp.add(i) << shift) | (*sp.add(i + 1) >> rshift);
                    i += 1;
                }
                out.set_len(base + n);
            }
        }
        cursor.pos += n * 8;
        rem_bytes -= n;
    }
    let tail = (bits % 8) as u32;
    if tail != 0 {
        out.push((cursor.bits(tail)? << (8 - tail)) as u8);
    }
    let end = cursor.pos;
    let (next, next_frame_index) = next_frame_indexed(data, start, end, seam, known_index);
    Some((FrameMeta { bits, start, next }, end, next_frame_index))
}

/// Whether the frame at bit `start` of `data` runs past the end of `data`,
/// where [`read_frame`] gives `None` as it does past the last frame: its
/// length field is cut by the end, or the field is a frame's and its bits
/// are not all there. Such a frame goes on in the next input buffer
/// ([`read_frame_across`]). A cut field of ones only is padding.
pub fn crosses_end(data: &[u8], start: usize) -> bool {
    crosses_end_in(data, start, NO_SEAM)
}

/// [`crosses_end`] of `data` with a second buffer from packet `seam` on.
fn crosses_end_in(data: &[u8], start: usize, seam: usize) -> bool {
    if start >= data.len().saturating_mul(8) {
        return false;
    }
    let mut cursor = Cursor { data, pos: start, seam };
    let mut length = 0u32;
    for i in 0..LENGTH_BITS {
        match cursor.bit() {
            Some(bit) => length = (length << 1) | bit,
            None => return length != (1 << i) - 1,
        }
    }
    length as usize > LENGTH_BITS as usize && length != 0x7fff && read_frame_in(data, start, seam).is_none()
}

/// Why [`read_frame_across`] did not read a frame across two buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Across {
    /// A packet of the first buffer the frame runs through says other
    /// streams' packets follow it past the buffer's end.
    Skip,
    /// The frame runs past the end of the next buffer too.
    Short,
    /// The next buffer does not go on with the frame.
    Other,
}

/// The frame that begins at bit `start` of a buffer and runs past its end
/// ([`crosses_end`]), read on into the next buffer: `joined` is the first
/// buffer's packets from the frame's own on (`seam` of them, `start` a bit
/// in them), then the next buffer's. Positions, `next` too, are in `joined`.
pub fn read_frame_across(joined: &[u8], start: usize, seam: usize) -> Result<Frame, Across> {
    let seam_bits = seam.checked_mul(PACKET_BITS).ok_or(Across::Other)?;
    if start >= seam_bits {
        return Err(Across::Other);
    }
    let mut p = start / PACKET_BITS;
    while p < seam {
        let skip = packet(joined, p).ok_or(Across::Other)?.skip as usize;
        p = next_packet(p + 1, skip, seam).ok_or(Across::Skip)?;
    }
    let Some((frame, end)) = read_frame_in(joined, start, seam) else {
        return Err(if crosses_end_in(joined, start, seam) {
            Across::Short
        } else {
            Across::Other
        });
    };
    if end <= seam_bits + HEADER_BITS {
        return Err(Across::Other);
    }
    let mut p = seam;
    loop {
        let header = packet(joined, p).ok_or(Across::Other)?;
        let packet_end = (p + 1) * PACKET_BITS;
        if end <= packet_end {
            let continues = if header.frames == 0 {
                ones(joined, end, packet_end)
            } else {
                end == p * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize
            };
            return if continues { Ok(frame) } else { Err(Across::Other) };
        }
        if header.frames != 0 {
            return Err(Across::Other);
        }
        p = next_packet(p + 1, header.skip as usize, NO_SEAM).ok_or(Across::Other)?;
    }
}

/// Whether bits `from..to` of `data` are all ones (none: true).
fn ones(data: &[u8], from: usize, to: usize) -> bool {
    (from..to).all(|p| data.get(p / 8).is_some_and(|byte| (byte >> (7 - p % 8)) & 1 == 1))
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding.
fn next_frame_indexed(
    data: &[u8],
    start: usize,
    end: usize,
    seam: usize,
    known_index: Option<u32>,
) -> (Option<usize>, Option<u32>) {
    let index = start / PACKET_BITS;
    let Some(header) = packet(data, index) else {
        return (None, None);
    };
    let first_frame_at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    let number = if let Some(known) = known_index {
        known
    } else {
        let mut at = first_frame_at;
        let mut number = 0u32;
        let packet_end = (index + 1) * PACKET_BITS;
        while at < start {
            let bits = if at + LENGTH_BITS as usize <= packet_end
                && let Some(chunk) = data.get(at >> 3..(at >> 3) + 4)
            {
                let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                ((raw << (at & 7)) >> (32 - LENGTH_BITS)) as usize
            } else {
                let mut cursor = Cursor { data, pos: at, seam };
                let Some(bits) = cursor.bits(LENGTH_BITS) else {
                    return (None, None);
                };
                bits as usize
            };
            // The same rule as `read_frame`: a length that does not cover its own
            // field is not a frame. A zero length would never move `at`, so a
            // damaged packet would loop here for good.
            if bits <= LENGTH_BITS as usize || bits == 0x7fff {
                return (None, None);
            }
            at += bits;
            number += 1;
        }
        number
    };
    let last = number + 1 >= header.frames;
    let mut end = end;
    let end_packet = end / PACKET_BITS;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames = if end_packet != index && !end.is_multiple_of(PACKET_BITS) {
        let Some(p) = packet(data, end_packet) else {
            return (None, None);
        };
        p.frames == 0
    } else {
        false
    };
    let jumped = end.is_multiple_of(PACKET_BITS)
        || (last && end_packet == index)
        || ends_in_packet_without_frames;
    if jumped {
        // The next frame begins in the next packet of this stream that has one;
        // a packet with none (a frame spans all of it) holds no start.
        let last_packet = (end - 1) / PACKET_BITS;
        let skip = if last_packet == index {
            header.skip
        } else {
            let Some(p) = packet(data, last_packet) else {
                return (None, None);
            };
            p.skip
        } as usize;
        let Some(mut next) = next_packet(last_packet + 1, skip, seam) else {
            return (None, None);
        };
        let Some(mut header) = packet(data, next) else {
            return (None, None);
        };
        while header.frames == 0 {
            let Some(n) = next_packet(next + 1, header.skip as usize, seam) else {
                return (None, None);
            };
            next = n;
            let Some(next_header) = packet(data, next) else {
                return (None, None);
            };
            header = next_header;
        }
        end = next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    }
    let next = (end / 8 < data.len()).then_some(end);
    let next_cursor_index = (!jumped && end_packet == index && start >= first_frame_at)
        .then(|| number.checked_add(1))
        .flatten();
    (next, next_cursor_index)
}

// Bitstream reading inside a frame.

#[derive(Clone, Copy)]
struct Bits<'a> {
    data: &'a [u8],
    end: usize,
    /// Total bits consumed so far (exact match for [`consumed`] and [`overread`]).
    bit_pos: usize,
    /// Next byte offset in `data` to pull into `buf`. After initialization,
    /// `(data.as_ptr() as usize + next_byte) & 3 == 0` whenever `next_byte < data.len()`,
    /// so every fast-path 4-byte refill is naturally 4-byte aligned (0% 64B cache-line splits).
    next_byte: usize,
    /// MSB-aligned bit reservoir: top `avail` bits are valid; remaining low bits are 0.
    buf: u64,
    /// Valid bits currently buffered in `buf` (`0..=64`).
    avail: u32,
}

impl<'a> Bits<'a> {
    #[inline(always)]
    fn new(data: &'a [u8], end: usize) -> Self {
        Self::new_at_inner(data, 0, end)
    }

    #[cfg(test)]
    #[inline(always)]
    fn new_at(data: &'a [u8], pos: usize, end: usize) -> Self {
        Self::new_at_inner(data, pos, end)
    }

    #[inline(always)]
    fn new_at_inner(data: &'a [u8], pos: usize, end: usize) -> Self {
        let mut b = Self {
            data,
            end,
            bit_pos: pos,
            next_byte: data.len(),
            buf: 0,
            avail: 0,
        };
        let byte = pos >> 3;
        if byte >= data.len() {
            return b;
        }
        let bit_off = (pos & 7) as u32;
        let rem = data.len() - byte;
        let misalign = (data.as_ptr() as usize + byte) & 3;
        let lead = if misalign != 0 { (4 - misalign).min(rem) } else { 0 };
        b.next_byte = byte;
        for _ in 0..lead {
            // SAFETY: `b.next_byte < data.len()`.
            let v = unsafe { *data.as_ptr().add(b.next_byte) };
            b.buf |= u64::from(v) << (56 - b.avail);
            b.avail += 8;
            b.next_byte += 1;
        }
        b.refill();
        if bit_off != 0 {
            b.buf <<= bit_off;
            b.avail = b.avail.saturating_sub(bit_off);
        }
        b.refill();
        b
    }

    /// Pulls one 4-byte-aligned big-endian word when `avail <= 32`, guaranteeing
    /// `avail >= 32` whenever at least 32 bits remain in `data` with zero
    /// cache-line-splitting loads.
    #[inline(always)]
    fn refill(&mut self) {
        if self.avail <= 32 {
            let nb = self.next_byte;
            if nb + 4 <= self.data.len() {
                // SAFETY: `nb + 4 <= self.data.len()`, and `Bits` preserves 4-byte pointer
                // alignment at `self.data.as_ptr().add(nb)` on the fast path.
                let w = u32::from_be(unsafe { *self.data.as_ptr().add(nb).cast::<u32>() });
                self.buf |= u64::from(w) << (32 - self.avail);
                self.avail += 32;
                self.next_byte = nb + 4;
            } else if nb < self.data.len() {
                self.refill_tail();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_tail(&mut self) {
        while self.next_byte < self.data.len() && self.avail <= 56 {
            // SAFETY: `self.next_byte < self.data.len()`.
            let v = unsafe { *self.data.as_ptr().add(self.next_byte) };
            self.buf |= u64::from(v) << (56 - self.avail);
            self.avail += 8;
            self.next_byte += 1;
        }
    }

    /// Ensures at least 32 valid MSB-aligned bits (zero-padded past `data.len()`)
    /// are available in `buf` and returns `buf`.
    #[inline(always)]
    fn ensure32(&mut self) -> u64 {
        if self.avail < 32 {
            self.refill();
        }
        self.buf
    }

    /// Advances the bit reservoir by `n` bits (`n < 64`).
    #[inline(always)]
    fn consume(&mut self, n: u32) {
        debug_assert!(n < 64);
        self.buf <<= n;
        self.avail = self.avail.saturating_sub(n);
        self.bit_pos += n as usize;
    }

    #[inline(always)]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.avail < n {
            self.refill();
        }
        let v = (self.buf >> (64 - n)) as u32;
        self.consume(n);
        v
    }

    #[inline(always)]
    fn bit(&mut self) -> bool {
        if self.avail == 0 {
            self.refill();
        }
        let v = (self.buf as i64) < 0;
        self.buf <<= 1;
        self.avail = self.avail.saturating_sub(1);
        self.bit_pos += 1;
        v
    }

    #[inline(always)]
    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    #[inline(always)]
    fn skip(&mut self, n: usize) {
        if n <= self.avail as usize {
            self.buf = if n == 64 { 0 } else { self.buf << n };
            self.avail -= n as u32;
            self.bit_pos += n;
        } else {
            self.skip_slow(n);
        }
    }

    #[cold]
    #[inline(never)]
    fn skip_slow(&mut self, n: usize) {
        let pos = self.bit_pos.saturating_add(n);
        *self = Self::new_at_inner(self.data, pos, self.end);
    }

    #[inline(always)]
    fn consumed(&self) -> usize {
        self.bit_pos
    }

    #[inline(always)]
    fn overread(&self) -> bool {
        self.bit_pos > self.end
    }
}

/// Decodes a subframe's base quantisation step (16-bit baseline 90 dB):
/// a signed 6-bit delta, extended by 5-bit unsigned chunks while saturated at
/// `-32` or `31` until a chunk `< 31` terminates the run.
fn decode_quant_step(b: &mut Bits<'_>) -> Result<i32, Error> {
    // Quantisation step (16-bit samples: 90 * 16 >> 4).
    let step = b.signed(6);
    if b.overread() {
        return Err(Error("quant step"));
    }
    let mut quant_step = 90 + step;
    if step == -32 || step == 31 {
        let negative = step == -32;
        let mut quant = 0i32;
        let mut terminated = false;
        // `b.consumed() <= b.end` holds from the overread check above.
        while b.end - b.consumed() >= 5 {
            let ext = b.read(5) as i32;
            quant = quant.checked_add(ext).ok_or(Error("quant step"))?;
            if ext < 31 {
                terminated = true;
                break;
            }
        }
        if !terminated {
            return Err(Error("quant step"));
        }
        quant_step = if negative {
            quant_step.checked_sub(quant)
        } else {
            quant_step.checked_add(quant)
        }
        .ok_or(Error("quant step"))?;
    }
    Ok(quant_step)
}

/// Compact L1D-friendly two-level O(1) prefix code tables (total primary
/// working set ~27 KiB vs 72 KiB, fitting inside Zen 4's 32 KiB L1D cache).
const VLC_SUBTABLE_FLAG: u32 = 0x8000_0000;
const VLC_SYM_BIAS: i32 = 128;
const SMALL_VLC_SUBTABLE_FLAG: u16 = 0x8000;

/// Compact `u16`-entry two-level prefix table for small-symbol tables
/// (`SCALE`, `SCALE_RL`, `VEC2`, `VEC1`; `1..=2 KiB` primary):
/// - Leaf (`bit 15 == 0`): `(len << 9) | ((sym + BIAS) & 0x1ff)` (`len < 64`, `sym + BIAS < 512`)
/// - Subtable (`bit 15 == 1`): `0x8000 | sub_desc_idx` -> `sub_desc[idx] = (base, sub_bits)`.
struct SmallVlc<const P: usize, const N: usize, const BIAS: i32> {
    primary: [u16; N],
    sub_desc: Vec<(u32, u8)>,
    sub: Vec<u16>,
    #[cfg(test)]
    codes: Vec<(u32, u8, i32)>,
}

impl<const P: usize, const N: usize, const BIAS: i32> SmallVlc<P, N, BIAS> {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Self {
        assert_eq!(N, 1usize << P);
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        let mut primary = [0u16; N];
        let mut sub_desc = Vec::new();
        let mut sub = Vec::new();
        let pack_leaf = |sym: i32, len: u8| -> u16 {
            debug_assert!(len > 0 && len < 64);
            let biased = sym + BIAS;
            debug_assert!((0..512).contains(&biased));
            (u16::from(len) << 9) | (biased as u16)
        };
        let n = codes.len();
        let bucket_shift = 32 - P;
        let mut idx = 0usize;
        for (p, slot) in primary.iter_mut().enumerate() {
            let lo = (p as u64) << bucket_shift;
            let hi = ((p + 1) as u64) << bucket_shift;
            while idx + 1 < n && u64::from(codes[idx + 1].0) <= lo {
                idx += 1;
            }
            let next_start = if idx + 1 < n {
                u64::from(codes[idx + 1].0)
            } else {
                1u64 << 32
            };
            if next_start >= hi {
                *slot = pack_leaf(codes[idx].2, codes[idx].1);
                continue;
            }
            let mut j = idx;
            let mut max_len = 0u8;
            while j < n && u64::from(codes[j].0) < hi {
                max_len = max_len.max(codes[j].1);
                j += 1;
            }
            let sub_bits = usize::from(max_len) - P;
            let sub_len = 1usize << sub_bits;
            let base = sub.len();
            sub.resize(base + sub_len, 0);
            let sub_shift = 32 - usize::from(max_len);
            let mut k = idx;
            while k < j {
                let start = u64::from(codes[k].0).max(lo);
                let end = if k + 1 < n {
                    u64::from(codes[k + 1].0)
                } else {
                    1u64 << 32
                }
                .min(hi);
                let a = ((start - lo) >> sub_shift) as usize;
                let b = ((end - lo) >> sub_shift) as usize;
                let entry = pack_leaf(codes[k].2, codes[k].1);
                sub[base + a..base + b].fill(entry);
                k += 1;
            }
            let desc_idx = sub_desc.len();
            debug_assert!(desc_idx < 0x8000);
            sub_desc.push((base as u32, sub_bits as u8));
            *slot = SMALL_VLC_SUBTABLE_FLAG | (desc_idx as u16);
        }
        Self {
            primary,
            sub_desc,
            sub,
            #[cfg(test)]
            codes,
        }
    }

    #[cold]
    #[inline(never)]
    fn read_sub(&self, e: u16, v: u32) -> u16 {
        let (base, sub_bits) = self.sub_desc[(e & 0x7fff) as usize];
        let idx = ((v << P) >> (32 - u32::from(sub_bits))) as usize;
        self.sub[base as usize + idx]
    }

    #[inline(always)]
    fn read(&self, bits: &mut Bits) -> i32 {
        let v = (bits.ensure32() >> 32) as u32;
        let p = (v >> (32 - P)) as usize;
        let mut e = self.primary[p];
        if e & SMALL_VLC_SUBTABLE_FLAG != 0 {
            e = self.read_sub(e, v);
        }
        bits.consume(u32::from(e >> 9));
        i32::from(e & 0x1ff) - BIAS
    }
}

/// A two-level O(1) prefix code table built like FFmpeg's `ff_vlc_init_from_lengths`:
/// codes are handed out in table order, each the next free one of its length.
struct Vlc<const P: usize, const N: usize> {
    /// Packed primary entries: leaf `(len << 24) | ((sym + VLC_SYM_BIAS) & 0x00ff_ffff)`,
    /// or subtable `VLC_SUBTABLE_FLAG | (sub_bits << 24) | (base & 0x00ff_ffff)`.
    primary: [u32; N],
    sub: Vec<u32>,
    #[cfg(test)]
    codes: Vec<(u32, u8, i32)>,
}

impl<const P: usize, const N: usize> Vlc<P, N> {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Self {
        assert_eq!(N, 1usize << P);
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        let mut primary = [0u32; N];
        let mut sub = Vec::new();
        let pack_leaf = |sym: i32, len: u8| -> u32 {
            debug_assert!(len > 0 && len < 64);
            let biased = sym + VLC_SYM_BIAS;
            debug_assert!((0..0x0100_0000).contains(&biased));
            (u32::from(len) << 24) | (biased as u32)
        };
        let n = codes.len();
        let bucket_shift = 32 - P;
        let mut idx = 0usize;
        for (p, slot) in primary.iter_mut().enumerate() {
            let lo = (p as u64) << bucket_shift;
            let hi = ((p + 1) as u64) << bucket_shift;
            while idx + 1 < n && u64::from(codes[idx + 1].0) <= lo {
                idx += 1;
            }
            let next_start = if idx + 1 < n {
                u64::from(codes[idx + 1].0)
            } else {
                1u64 << 32
            };
            if next_start >= hi {
                *slot = pack_leaf(codes[idx].2, codes[idx].1);
                continue;
            }
            let mut j = idx;
            let mut max_len = 0u8;
            while j < n && u64::from(codes[j].0) < hi {
                max_len = max_len.max(codes[j].1);
                j += 1;
            }
            let sub_bits = usize::from(max_len) - P;
            let sub_len = 1usize << sub_bits;
            let base = sub.len();
            sub.resize(base + sub_len, 0);
            let sub_shift = 32 - usize::from(max_len);
            let mut k = idx;
            while k < j {
                let start = u64::from(codes[k].0).max(lo);
                let end = if k + 1 < n {
                    u64::from(codes[k + 1].0)
                } else {
                    1u64 << 32
                }
                .min(hi);
                let a = ((start - lo) >> sub_shift) as usize;
                let b = ((end - lo) >> sub_shift) as usize;
                let entry = pack_leaf(codes[k].2, codes[k].1);
                sub[base + a..base + b].fill(entry);
                k += 1;
            }
            *slot = VLC_SUBTABLE_FLAG | ((sub_bits as u32) << 24) | (base as u32);
        }
        Self {
            primary,
            sub,
            #[cfg(test)]
            codes,
        }
    }

    #[cold]
    #[inline(never)]
    fn read_sub(&self, e: u32, v: u32) -> u32 {
        let sub_bits = (e >> 24) & 0x7f;
        let base = (e & 0x00ff_ffff) as usize;
        let idx = ((v << P) >> (32 - sub_bits)) as usize;
        self.sub[base + idx]
    }

    #[inline(always)]
    fn read(&self, bits: &mut Bits) -> i32 {
        let v = (bits.ensure32() >> 32) as u32;
        let p = (v >> (32 - P)) as usize;
        let mut e = self.primary[p];
        if e & VLC_SUBTABLE_FLAG != 0 {
            e = self.read_sub(e, v);
        }
        bits.consume(e >> 24);
        (e & 0x00ff_ffff) as i32 - VLC_SYM_BIAS
    }
}

/// First-level width for the dedicated run-level coefficient table
/// (`2048 × 4B = 8 KiB` primary inline, keeping both `coef_rl` tables + all
/// other VLC primaries inside Zen 4's 32 KiB L1D cache with >98.1% primary hit rate).
const COEF_PRIMARY_BITS: usize = 11;

/// Dedicated 11-bit packed run-level coefficient VLC table:
/// - Leaf (normal coef, `sym > 1`): `((len + 1) << 24) | (run << 16) | ((level_f32.to_bits() >> 16) & 0xffff)`
///   (lossless since all integer levels `1..=52` have zero low 16 bits in IEEE-754 `f32`, and `hi16 >= 0x3f80 > 1`)
/// - Leaf (escape `0` / EOB `1`): `(len << 24) | sym` (`lo16 <= 1`)
/// - Subtable pointer: `VLC_SUBTABLE_FLAG | (sub_bits << 24) | (base & 0x00ff_ffff)`
struct CoefVlc {
    primary: [u32; 1 << COEF_PRIMARY_BITS],
    sub: Vec<u32>,
}

impl CoefVlc {
    fn new(entries: impl Iterator<Item = (u16, u8)>, run: &[u16], level: &[f32]) -> Self {
        let mut code = 0u64;
        let mut codes: Vec<(u32, u8, u32)> = Vec::new();
        for (sym, len) in entries {
            let leaf = if sym <= 1 {
                debug_assert!(len > 0 && len < 64);
                (u32::from(len) << 24) | u32::from(sym)
            } else {
                let r = run[sym as usize];
                let lv_bits = level[sym as usize].to_bits();
                debug_assert!(r <= 255);
                debug_assert_eq!(lv_bits & 0xffff, 0);
                debug_assert!((lv_bits >> 16) > 1);
                debug_assert!(len + 1 <= 32);
                (u32::from(len + 1) << 24) | (u32::from(r) << 16) | (lv_bits >> 16)
            };
            codes.push((code as u32, len, leaf));
            code += 1 << (32 - len);
        }
        let mut primary = [0u32; 1 << COEF_PRIMARY_BITS];
        let mut sub = Vec::new();
        let n = codes.len();
        let bucket_shift = 32 - COEF_PRIMARY_BITS;
        let mut idx = 0usize;
        for (p, slot) in primary.iter_mut().enumerate() {
            let lo = (p as u64) << bucket_shift;
            let hi = ((p + 1) as u64) << bucket_shift;
            while idx + 1 < n && u64::from(codes[idx + 1].0) <= lo {
                idx += 1;
            }
            let next_start = if idx + 1 < n {
                u64::from(codes[idx + 1].0)
            } else {
                1u64 << 32
            };
            if next_start >= hi {
                *slot = codes[idx].2;
                continue;
            }
            let mut j = idx;
            let mut max_len = 0u8;
            while j < n && u64::from(codes[j].0) < hi {
                max_len = max_len.max(codes[j].1);
                j += 1;
            }
            let sub_bits = usize::from(max_len) - COEF_PRIMARY_BITS;
            let sub_len = 1usize << sub_bits;
            let base = sub.len();
            sub.resize(base + sub_len, 0);
            let sub_shift = 32 - usize::from(max_len);
            let mut k = idx;
            while k < j {
                let start = u64::from(codes[k].0).max(lo);
                let end = if k + 1 < n {
                    u64::from(codes[k + 1].0)
                } else {
                    1u64 << 32
                }
                .min(hi);
                let a = ((start - lo) >> sub_shift) as usize;
                let b = ((end - lo) >> sub_shift) as usize;
                sub[base + a..base + b].fill(codes[k].2);
                k += 1;
            }
            *slot = VLC_SUBTABLE_FLAG | ((sub_bits as u32) << 24) | (base as u32);
        }
        Self { primary, sub }
    }

    #[cold]
    #[inline(never)]
    fn read_sub(&self, e: u32, v: u32) -> u32 {
        let sub_bits = (e >> 24) & 0x7f;
        let base = (e & 0x00ff_ffff) as usize;
        let idx = ((v << COEF_PRIMARY_BITS) >> (32 - sub_bits)) as usize;
        self.sub[base + idx]
    }

    /// Looks up one packed coefficient entry directly from `bits`'s aligned
    /// 64-bit reservoir, returning `(packed_entry, pre_consume_word)`.
    #[inline(always)]
    fn read_packed(&self, bits: &mut Bits) -> (u32, u64) {
        let w = bits.ensure32();
        let v = (w >> 32) as u32;
        let p = (v >> (32 - COEF_PRIMARY_BITS)) as usize;
        let mut e = self.primary[p];
        if e & VLC_SUBTABLE_FLAG != 0 {
            e = self.read_sub(e, v);
        }
        bits.consume(e >> 24);
        (e, w)
    }
}

struct Codes {
    scale: SmallVlc<9, 512, 64>,
    scale_rl: SmallVlc<10, 1024, 0>,
    coef_rl: [CoefVlc; 2],
    #[cfg(test)]
    coef: [Vlc<11, 2048>; 2],
    vec4: Vlc<10, 1024>,
    vec2: SmallVlc<10, 1024, 1>,
    vec1: SmallVlc<10, 1024, 0>,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Box<Codes>> = OnceLock::new();
    CODES.get_or_init(|| {
        #[cfg(test)]
        let pack_coef = |s: u16, run: &[u16], level: &[f32]| -> i32 {
            if s <= 1 {
                i32::from(s)
            } else {
                let r = i32::from(run[s as usize]);
                let lv = level[s as usize] as i32;
                debug_assert!((1..64).contains(&lv));
                (r << 8) | (lv << 1)
            }
        };
        Box::new(Codes {
            scale: SmallVlc::new(SCALE.iter().map(|&(s, l)| (s as i32 - 60, l))),
            scale_rl: SmallVlc::new(SCALE_RL.iter().map(|&(s, l)| (s as i32, l))),
            coef_rl: [
                CoefVlc::new(
                    COEF0_SYMS.iter().copied().zip(COEF0_LENS),
                    &COEF0_RUN,
                    &COEF0_LEVEL,
                ),
                CoefVlc::new(COEF1.iter().copied(), &COEF1_RUN, &COEF1_LEVEL),
            ],
            #[cfg(test)]
            coef: [
                Vlc::new(
                    COEF0_SYMS
                        .iter()
                        .zip(COEF0_LENS)
                        .map(|(&s, l)| (pack_coef(s, &COEF0_RUN, &COEF0_LEVEL), l)),
                ),
                Vlc::new(
                    COEF1
                        .iter()
                        .map(|&(s, l)| (pack_coef(s, &COEF1_RUN, &COEF1_LEVEL), l)),
                ),
            ],
            vec4: Vlc::new(VEC4_SYMS.iter().zip(VEC4_LENS).map(|(&s, l)| (s as i32 - 1, l))),
            vec2: SmallVlc::new(VEC2.iter().map(|&(s, l)| (s as i32 - 1, l))),
            vec1: SmallVlc::new(VEC1.iter().map(|&(s, l)| (s as i32, l))),
        })
    })
}

/// `ff_wma_get_large_val`.
fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation.
#[repr(align(32))]
struct AlignedScratch([f64; FRAME_SAMPLES]);

fn xma_force_f64() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| std::env::var("LARP_XMA_F64").is_ok_and(|v| v.trim() == "1"))
}

fn imdct_half(input: &[f32], out: &mut [f32], scale: f32) {
    let n = input.len();
    let m = n / 2;
    let built;
    let rotations = match rotations().get(log2(n).wrapping_sub(7) as usize) {
        Some(r) if r.pre_re.len() == m => r,
        _ => {
            built = Rotations::new(n);
            &built
        }
    };
    #[cfg(target_arch = "x86_64")]
    if m >= 16
        && m.is_multiple_of(16)
        && !xma_force_f64()
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // Ping-pong scratch `[re_a, im_a, re_b, im_b]` for zero-scatter Stockham FFT.
        #[repr(C, align(64))]
        struct AlignedUninitF32(std::mem::MaybeUninit<[f32; FRAME_SAMPLES * 2]>);
        let mut stack = AlignedUninitF32(std::mem::MaybeUninit::uninit());
        let mut heap: Vec<f32> = Vec::new();
        let base = if 4 * m <= FRAME_SAMPLES * 2 {
            stack.0.as_mut_ptr().cast::<f32>()
        } else {
            heap.resize(4 * m, 0f32);
            heap.as_mut_ptr()
        };
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F + FMA verified at runtime; `m >= 16` multiple of 16; `base` holds `4 * m` f32s.
            unsafe {
                imdct_half_avx512_f32(input, out, scale, rotations, base);
            }
        } else {
            // SAFETY: AVX2 + FMA verified at runtime; `m >= 16` multiple of 16; `base` holds `4 * m` f32s.
            unsafe {
                imdct_half_avx2_f32(input, out, scale, rotations, base);
            }
        }
        return;
    }
    imdct_half_f64_or_scalar(input, out, scale, rotations);
}

#[cold]
#[inline(never)]
fn imdct_half_f64_or_scalar(input: &[f32], out: &mut [f32], scale: f32, rotations: &Rotations) {
    let n = input.len();
    let m = n / 2;
    let mut stack = AlignedScratch([0f64; FRAME_SAMPLES]);
    let mut heap = Vec::new();
    let (re, im) = if m <= stack.0.len() / 2 {
        stack.0.split_at_mut(m)
    } else {
        heap.resize(2 * m, 0f64);
        heap.split_at_mut(m)
    };
    let im = &mut im[..m];
    #[cfg(target_arch = "x86_64")]
    if m >= 4 && std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: AVX verified at runtime; `re`, `im`, `rotations`, `input`, `out` all sized for `n = 2*m`.
        unsafe {
            imdct_half_avx(input, out, scale, rotations, re, im);
        }
        return;
    }
    // Pre-rotation, each point stored at its bit-reversed place, which is
    // where the FFT's input permutation would move it.
    let pre = rotations
        .pre_re
        .iter()
        .zip(&rotations.pre_im)
        .zip(&rotations.reversed);
    for (k, ((&c, &s), &to)) in pre.enumerate() {
        let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
        re[to as usize] = a * c - b * s;
        im[to as usize] = a * s + b * c;
    }
    rotations.butterflies(re, im);
    let post = rotations.post_re.iter().zip(&rotations.post_im);
    for (k, ((&re, &im), (&c, &s))) in re.iter().zip(im.iter()).zip(post).enumerate() {
        let (wr, wi) = (re * c - im * s, re * s + im * c);
        // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
        out[n - 1 - 2 * k] = (wr as f32) * scale;
        out[2 * k] = -(wi as f32) * scale;
    }
}

/// 16-wide AVX-512F+FMA zero-scatter Stockham `f32` IMDCT (eliminates bit-reversal
/// scalar scatter completely; 100% vector loads/stores from pre-rotation to post-rotation).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn imdct_half_avx512_f32(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    base: *mut f32,
) {
    use std::arch::x86_64::*;
    let n = input.len();
    let m = n / 2;
    let pre_re = rotations.pre_re_f32.as_ptr();
    let pre_im = rotations.pre_im_f32.as_ptr();
    let in_ptr = input.as_ptr();
    unsafe {
        let mut src_r = base;
        let mut src_i = base.add(m);
        let mut dst_r = base.add(2 * m);
        let mut dst_i = base.add(3 * m);

        // 1. Pre-rotation (16-wide AVX-512F+FMA) written sequentially (zero scatter!).
        let even_idx = _mm512_set_epi32(30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
        let odd_rev_idx = _mm512_set_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        let mut k = 0usize;
        while k < m {
            let lo0 = _mm512_loadu_ps(in_ptr.add(2 * k));
            let lo1 = _mm512_loadu_ps(in_ptr.add(2 * k + 16));
            let a = _mm512_permutex2var_ps(lo0, even_idx, lo1);

            let hi0 = _mm512_loadu_ps(in_ptr.add(n - 2 * k - 32));
            let hi1 = _mm512_loadu_ps(in_ptr.add(n - 2 * k - 16));
            let b = _mm512_permutex2var_ps(hi0, odd_rev_idx, hi1);

            let c = _mm512_loadu_ps(pre_re.add(k));
            let s = _mm512_loadu_ps(pre_im.add(k));
            _mm512_storeu_ps(src_r.add(k), _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
            _mm512_storeu_ps(src_i.add(k), _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
            k += 16;
        }

        // 2. Stockham auto-sort DIT FFT (`s = 1, 2, 4, 8, 16..m/2`): no bit reversal needed!
        let half_m = m / 2;
        // s = 1: twiddle is (1, 0), interleave 1-float chunks via `vpermt2ps`.
        {
            let ilo = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
            let ihi = _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
            let mut j = 0usize;
            while j < half_m {
                let ar = _mm512_loadu_ps(src_r.add(j));
                let ai = _mm512_loadu_ps(src_i.add(j));
                let br = _mm512_loadu_ps(src_r.add(half_m + j));
                let bi = _mm512_loadu_ps(src_i.add(half_m + j));
                let sr = _mm512_add_ps(ar, br);
                let dr = _mm512_sub_ps(ar, br);
                let si = _mm512_add_ps(ai, bi);
                let di = _mm512_sub_ps(ai, bi);
                _mm512_storeu_ps(dst_r.add(2 * j), _mm512_permutex2var_ps(sr, ilo, dr));
                _mm512_storeu_ps(dst_r.add(2 * j + 16), _mm512_permutex2var_ps(sr, ihi, dr));
                _mm512_storeu_ps(dst_i.add(2 * j), _mm512_permutex2var_ps(si, ilo, di));
                _mm512_storeu_ps(dst_i.add(2 * j + 16), _mm512_permutex2var_ps(si, ihi, di));
                j += 16;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s = 2: 2-element twiddles `[w0, w1]` repeated, interleave 2-float chunks.
        {
            let c0 = *rotations.twiddle_re_f32.as_ptr().add(2);
            let c1 = *rotations.twiddle_re_f32.as_ptr().add(3);
            let s0 = *rotations.twiddle_im_f32.as_ptr().add(2);
            let s1 = *rotations.twiddle_im_f32.as_ptr().add(3);
            let cr = _mm512_set_ps(c1, c0, c1, c0, c1, c0, c1, c0, c1, c0, c1, c0, c1, c0, c1, c0);
            let ci = _mm512_set_ps(s1, s0, s1, s0, s1, s0, s1, s0, s1, s0, s1, s0, s1, s0, s1, s0);
            let ilo = _mm512_set_epi32(23, 22, 7, 6, 21, 20, 5, 4, 19, 18, 3, 2, 17, 16, 1, 0);
            let ihi = _mm512_set_epi32(31, 30, 15, 14, 29, 28, 13, 12, 27, 26, 11, 10, 25, 24, 9, 8);
            let mut off = 0usize;
            while off < half_m {
                let ar = _mm512_loadu_ps(src_r.add(off));
                let ai = _mm512_loadu_ps(src_i.add(off));
                let br = _mm512_loadu_ps(src_r.add(half_m + off));
                let bi = _mm512_loadu_ps(src_i.add(half_m + off));
                let tr = _mm512_fmsub_ps(br, cr, _mm512_mul_ps(bi, ci));
                let ti = _mm512_fmadd_ps(br, ci, _mm512_mul_ps(bi, cr));
                let sr = _mm512_add_ps(ar, tr);
                let dr = _mm512_sub_ps(ar, tr);
                let si = _mm512_add_ps(ai, ti);
                let di = _mm512_sub_ps(ai, ti);
                _mm512_storeu_ps(dst_r.add(2 * off), _mm512_permutex2var_ps(sr, ilo, dr));
                _mm512_storeu_ps(dst_r.add(2 * off + 16), _mm512_permutex2var_ps(sr, ihi, dr));
                _mm512_storeu_ps(dst_i.add(2 * off), _mm512_permutex2var_ps(si, ilo, di));
                _mm512_storeu_ps(dst_i.add(2 * off + 16), _mm512_permutex2var_ps(si, ihi, di));
                off += 16;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s = 4: 4-element twiddles repeated 4x, interleave 4-float chunks.
        {
            let cr4 = _mm_loadu_ps(rotations.twiddle_re_f32.as_ptr().add(4));
            let ci4 = _mm_loadu_ps(rotations.twiddle_im_f32.as_ptr().add(4));
            let cr = _mm512_broadcast_f32x4(cr4);
            let ci = _mm512_broadcast_f32x4(ci4);
            let ilo = _mm512_set_epi32(23, 22, 21, 20, 7, 6, 5, 4, 19, 18, 17, 16, 3, 2, 1, 0);
            let ihi = _mm512_set_epi32(31, 30, 29, 28, 15, 14, 13, 12, 27, 26, 25, 24, 11, 10, 9, 8);
            let mut off = 0usize;
            while off < half_m {
                let ar = _mm512_loadu_ps(src_r.add(off));
                let ai = _mm512_loadu_ps(src_i.add(off));
                let br = _mm512_loadu_ps(src_r.add(half_m + off));
                let bi = _mm512_loadu_ps(src_i.add(half_m + off));
                let tr = _mm512_fmsub_ps(br, cr, _mm512_mul_ps(bi, ci));
                let ti = _mm512_fmadd_ps(br, ci, _mm512_mul_ps(bi, cr));
                let sr = _mm512_add_ps(ar, tr);
                let dr = _mm512_sub_ps(ar, tr);
                let si = _mm512_add_ps(ai, ti);
                let di = _mm512_sub_ps(ai, ti);
                _mm512_storeu_ps(dst_r.add(2 * off), _mm512_permutex2var_ps(sr, ilo, dr));
                _mm512_storeu_ps(dst_r.add(2 * off + 16), _mm512_permutex2var_ps(sr, ihi, dr));
                _mm512_storeu_ps(dst_i.add(2 * off), _mm512_permutex2var_ps(si, ilo, di));
                _mm512_storeu_ps(dst_i.add(2 * off + 16), _mm512_permutex2var_ps(si, ihi, di));
                off += 16;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s = 8: 8-element twiddles repeated 2x, interleave 8-float halves.
        {
            let cr8 = _mm256_loadu_ps(rotations.twiddle_re_f32.as_ptr().add(8));
            let ci8 = _mm256_loadu_ps(rotations.twiddle_im_f32.as_ptr().add(8));
            let cr = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(cr8), cr8);
            let ci = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(ci8), ci8);
            let ilo = _mm512_set_epi32(23, 22, 21, 20, 19, 18, 17, 16, 7, 6, 5, 4, 3, 2, 1, 0);
            let ihi = _mm512_set_epi32(31, 30, 29, 28, 27, 26, 25, 24, 15, 14, 13, 12, 11, 10, 9, 8);
            let mut off = 0usize;
            while off < half_m {
                let ar = _mm512_loadu_ps(src_r.add(off));
                let ai = _mm512_loadu_ps(src_i.add(off));
                let br = _mm512_loadu_ps(src_r.add(half_m + off));
                let bi = _mm512_loadu_ps(src_i.add(half_m + off));
                let tr = _mm512_fmsub_ps(br, cr, _mm512_mul_ps(bi, ci));
                let ti = _mm512_fmadd_ps(br, ci, _mm512_mul_ps(bi, cr));
                let sr = _mm512_add_ps(ar, tr);
                let dr = _mm512_sub_ps(ar, tr);
                let si = _mm512_add_ps(ai, ti);
                let di = _mm512_sub_ps(ai, ti);
                _mm512_storeu_ps(dst_r.add(2 * off), _mm512_permutex2var_ps(sr, ilo, dr));
                _mm512_storeu_ps(dst_r.add(2 * off + 16), _mm512_permutex2var_ps(sr, ihi, dr));
                _mm512_storeu_ps(dst_i.add(2 * off), _mm512_permutex2var_ps(si, ilo, di));
                _mm512_storeu_ps(dst_i.add(2 * off + 16), _mm512_permutex2var_ps(si, ihi, di));
                off += 16;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s >= 16: pure contiguous 16-wide butterflies with zero shuffles (64B-aligned twiddles).
        let mut s = 16usize;
        while s <= half_m {
            let q = half_m / s;
            let wr_base = rotations.twiddle_re_f32.as_ptr().add(s);
            let wi_base = rotations.twiddle_im_f32.as_ptr().add(s);
            for j in 0..q {
                let src_a = j * s;
                let src_b = half_m + src_a;
                let dst_a = 2 * j * s;
                let dst_b = dst_a + s;
                let mut k = 0usize;
                while k < s {
                    let ar = _mm512_loadu_ps(src_r.add(src_a + k));
                    let ai = _mm512_loadu_ps(src_i.add(src_a + k));
                    let br = _mm512_loadu_ps(src_r.add(src_b + k));
                    let bi = _mm512_loadu_ps(src_i.add(src_b + k));
                    let cr = _mm512_loadu_ps(wr_base.add(k));
                    let ci = _mm512_loadu_ps(wi_base.add(k));
                    let tr = _mm512_fmsub_ps(br, cr, _mm512_mul_ps(bi, ci));
                    let ti = _mm512_fmadd_ps(br, ci, _mm512_mul_ps(bi, cr));
                    _mm512_storeu_ps(dst_r.add(dst_a + k), _mm512_add_ps(ar, tr));
                    _mm512_storeu_ps(dst_i.add(dst_a + k), _mm512_add_ps(ai, ti));
                    _mm512_storeu_ps(dst_r.add(dst_b + k), _mm512_sub_ps(ar, tr));
                    _mm512_storeu_ps(dst_i.add(dst_b + k), _mm512_sub_ps(ai, ti));
                    k += 16;
                }
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
            s <<= 1;
        }

        // 3. Post-rotation (16-wide AVX-512F+FMA with contiguous symmetric 512-bit stores).
        let post_re = rotations.post_re_f32.as_ptr();
        let post_im = rotations.post_im_f32.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let vscale = _mm512_set1_ps(scale);
        let neg_scale = _mm512_set1_ps(-scale);
        let rev_idx = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let ilo = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
        let ihi = _mm512_set_epi32(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8);
        if m >= 32 {
            let mut k = 0usize;
            while k < half_m {
                let k2 = m - 16 - k;
                let vr0 = _mm512_loadu_ps(src_r.add(k));
                let vi0 = _mm512_loadu_ps(src_i.add(k));
                let c0 = _mm512_loadu_ps(post_re.add(k));
                let s0 = _mm512_loadu_ps(post_im.add(k));
                let wr0 = _mm512_mul_ps(_mm512_fmsub_ps(vr0, c0, _mm512_mul_ps(vi0, s0)), vscale);
                let wi0 = _mm512_mul_ps(_mm512_fmadd_ps(vr0, s0, _mm512_mul_ps(vi0, c0)), neg_scale);

                let vr1 = _mm512_loadu_ps(src_r.add(k2));
                let vi1 = _mm512_loadu_ps(src_i.add(k2));
                let c1 = _mm512_loadu_ps(post_re.add(k2));
                let s1 = _mm512_loadu_ps(post_im.add(k2));
                let wr1 = _mm512_mul_ps(_mm512_fmsub_ps(vr1, c1, _mm512_mul_ps(vi1, s1)), vscale);
                let wi1 = _mm512_mul_ps(_mm512_fmadd_ps(vr1, s1, _mm512_mul_ps(vi1, c1)), neg_scale);

                let wr1_rev = _mm512_permutexvar_ps(rev_idx, wr1);
                _mm512_storeu_ps(out_ptr.add(2 * k), _mm512_permutex2var_ps(wi0, ilo, wr1_rev));
                _mm512_storeu_ps(out_ptr.add(2 * k + 16), _mm512_permutex2var_ps(wi0, ihi, wr1_rev));

                let wr0_rev = _mm512_permutexvar_ps(rev_idx, wr0);
                _mm512_storeu_ps(out_ptr.add(2 * k2), _mm512_permutex2var_ps(wi1, ilo, wr0_rev));
                _mm512_storeu_ps(out_ptr.add(2 * k2 + 16), _mm512_permutex2var_ps(wi1, ihi, wr0_rev));

                k += 16;
            }
        } else {
            // m == 16 (n == 32): single symmetric 16-element pair.
            let vr = _mm512_loadu_ps(src_r);
            let vi = _mm512_loadu_ps(src_i);
            let c = _mm512_loadu_ps(post_re);
            let s = _mm512_loadu_ps(post_im);
            let wr = _mm512_mul_ps(_mm512_fmsub_ps(vr, c, _mm512_mul_ps(vi, s)), vscale);
            let wi = _mm512_mul_ps(_mm512_fmadd_ps(vr, s, _mm512_mul_ps(vi, c)), neg_scale);
            let wr_rev = _mm512_permutexvar_ps(rev_idx, wr);
            _mm512_storeu_ps(out_ptr, _mm512_permutex2var_ps(wi, ilo, wr_rev));
            _mm512_storeu_ps(out_ptr.add(16), _mm512_permutex2var_ps(wi, ihi, wr_rev));
        }
    }
}

/// 8-wide AVX2+FMA zero-scatter Stockham `f32` IMDCT (2x SIMD lane width and half
/// L1/register footprint vs 4-wide `f64`, zero bit-reversal scatter).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn imdct_half_avx2_f32(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    base: *mut f32,
) {
    use std::arch::x86_64::*;
    let n = input.len();
    let m = n / 2;
    let pre_re = rotations.pre_re_f32.as_ptr();
    let pre_im = rotations.pre_im_f32.as_ptr();
    let in_ptr = input.as_ptr();
    unsafe {
        let mut src_r = base;
        let mut src_i = base.add(m);
        let mut dst_r = base.add(2 * m);
        let mut dst_i = base.add(3 * m);

        // 1. Pre-rotation (8-wide AVX2+FMA) stored sequentially (zero scatter!).
        let mut k = 0usize;
        while k < m {
            let lo0 = _mm256_loadu_ps(in_ptr.add(2 * k));
            let lo1 = _mm256_loadu_ps(in_ptr.add(2 * k + 8));
            let evens = _mm256_shuffle_ps(lo0, lo1, 0x88);
            let a = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(evens), 0xD8));

            let hi0 = _mm256_loadu_ps(in_ptr.add(n - 2 * k - 16));
            let hi1 = _mm256_loadu_ps(in_ptr.add(n - 2 * k - 8));
            let odds_rev = _mm256_shuffle_ps(hi1, hi0, 0x77);
            let b = _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(odds_rev), 0x72));

            let c = _mm256_loadu_ps(pre_re.add(k));
            let s = _mm256_loadu_ps(pre_im.add(k));
            _mm256_storeu_ps(src_r.add(k), _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
            _mm256_storeu_ps(src_i.add(k), _mm256_fmadd_ps(a, s, _mm256_mul_ps(b, c)));
            k += 8;
        }

        // 2. Stockham auto-sort DIT FFT (`s = 1, 2, 4, 8..m/2`).
        let half_m = m / 2;
        // s = 1: interleave 1-float elements.
        {
            let mut j = 0usize;
            while j < half_m {
                let ar = _mm256_loadu_ps(src_r.add(j));
                let ai = _mm256_loadu_ps(src_i.add(j));
                let br = _mm256_loadu_ps(src_r.add(half_m + j));
                let bi = _mm256_loadu_ps(src_i.add(half_m + j));
                let sr = _mm256_add_ps(ar, br);
                let dr = _mm256_sub_ps(ar, br);
                let si = _mm256_add_ps(ai, bi);
                let di = _mm256_sub_ps(ai, bi);
                let rlo = _mm256_unpacklo_ps(sr, dr);
                let rhi = _mm256_unpackhi_ps(sr, dr);
                let ilo = _mm256_unpacklo_ps(si, di);
                let ihi = _mm256_unpackhi_ps(si, di);
                _mm256_storeu_ps(dst_r.add(2 * j), _mm256_permute2f128_ps(rlo, rhi, 0x20));
                _mm256_storeu_ps(dst_r.add(2 * j + 8), _mm256_permute2f128_ps(rlo, rhi, 0x31));
                _mm256_storeu_ps(dst_i.add(2 * j), _mm256_permute2f128_ps(ilo, ihi, 0x20));
                _mm256_storeu_ps(dst_i.add(2 * j + 8), _mm256_permute2f128_ps(ilo, ihi, 0x31));
                j += 8;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s = 2: interleave 2-float (64-bit) chunks.
        {
            let c0 = *rotations.twiddle_re_f32.as_ptr().add(2);
            let c1 = *rotations.twiddle_re_f32.as_ptr().add(3);
            let s0 = *rotations.twiddle_im_f32.as_ptr().add(2);
            let s1 = *rotations.twiddle_im_f32.as_ptr().add(3);
            let cr = _mm256_set_ps(c1, c0, c1, c0, c1, c0, c1, c0);
            let ci = _mm256_set_ps(s1, s0, s1, s0, s1, s0, s1, s0);
            let mut off = 0usize;
            while off < half_m {
                let ar = _mm256_loadu_ps(src_r.add(off));
                let ai = _mm256_loadu_ps(src_i.add(off));
                let br = _mm256_loadu_ps(src_r.add(half_m + off));
                let bi = _mm256_loadu_ps(src_i.add(half_m + off));
                let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                let sr = _mm256_castps_pd(_mm256_add_ps(ar, tr));
                let dr = _mm256_castps_pd(_mm256_sub_ps(ar, tr));
                let si = _mm256_castps_pd(_mm256_add_ps(ai, ti));
                let di = _mm256_castps_pd(_mm256_sub_ps(ai, ti));
                let rlo = _mm256_castpd_ps(_mm256_unpacklo_pd(sr, dr));
                let rhi = _mm256_castpd_ps(_mm256_unpackhi_pd(sr, dr));
                let ilo = _mm256_castpd_ps(_mm256_unpacklo_pd(si, di));
                let ihi = _mm256_castpd_ps(_mm256_unpackhi_pd(si, di));
                _mm256_storeu_ps(dst_r.add(2 * off), _mm256_permute2f128_ps(rlo, rhi, 0x20));
                _mm256_storeu_ps(dst_r.add(2 * off + 8), _mm256_permute2f128_ps(rlo, rhi, 0x31));
                _mm256_storeu_ps(dst_i.add(2 * off), _mm256_permute2f128_ps(ilo, ihi, 0x20));
                _mm256_storeu_ps(dst_i.add(2 * off + 8), _mm256_permute2f128_ps(ilo, ihi, 0x31));
                off += 8;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s = 4: interleave 4-float (128-bit) halves.
        {
            let cr4 = _mm_loadu_ps(rotations.twiddle_re_f32.as_ptr().add(4));
            let ci4 = _mm_loadu_ps(rotations.twiddle_im_f32.as_ptr().add(4));
            let cr = _mm256_set_m128(cr4, cr4);
            let ci = _mm256_set_m128(ci4, ci4);
            let mut off = 0usize;
            while off < half_m {
                let ar = _mm256_loadu_ps(src_r.add(off));
                let ai = _mm256_loadu_ps(src_i.add(off));
                let br = _mm256_loadu_ps(src_r.add(half_m + off));
                let bi = _mm256_loadu_ps(src_i.add(half_m + off));
                let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                let sr = _mm256_add_ps(ar, tr);
                let dr = _mm256_sub_ps(ar, tr);
                let si = _mm256_add_ps(ai, ti);
                let di = _mm256_sub_ps(ai, ti);
                _mm256_storeu_ps(dst_r.add(2 * off), _mm256_permute2f128_ps(sr, dr, 0x20));
                _mm256_storeu_ps(dst_r.add(2 * off + 8), _mm256_permute2f128_ps(sr, dr, 0x31));
                _mm256_storeu_ps(dst_i.add(2 * off), _mm256_permute2f128_ps(si, di, 0x20));
                _mm256_storeu_ps(dst_i.add(2 * off + 8), _mm256_permute2f128_ps(si, di, 0x31));
                off += 8;
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
        }

        // s >= 8: pure contiguous 8-wide butterflies with zero shuffles (32B/64B-aligned twiddles).
        let mut s = 8usize;
        while s <= half_m {
            let q = half_m / s;
            let wr_base = rotations.twiddle_re_f32.as_ptr().add(s);
            let wi_base = rotations.twiddle_im_f32.as_ptr().add(s);
            for j in 0..q {
                let src_a = j * s;
                let src_b = half_m + src_a;
                let dst_a = 2 * j * s;
                let dst_b = dst_a + s;
                let mut k = 0usize;
                while k < s {
                    let ar = _mm256_loadu_ps(src_r.add(src_a + k));
                    let ai = _mm256_loadu_ps(src_i.add(src_a + k));
                    let br = _mm256_loadu_ps(src_r.add(src_b + k));
                    let bi = _mm256_loadu_ps(src_i.add(src_b + k));
                    let cr = _mm256_loadu_ps(wr_base.add(k));
                    let ci = _mm256_loadu_ps(wi_base.add(k));
                    let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                    let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                    _mm256_storeu_ps(dst_r.add(dst_a + k), _mm256_add_ps(ar, tr));
                    _mm256_storeu_ps(dst_i.add(dst_a + k), _mm256_add_ps(ai, ti));
                    _mm256_storeu_ps(dst_r.add(dst_b + k), _mm256_sub_ps(ar, tr));
                    _mm256_storeu_ps(dst_i.add(dst_b + k), _mm256_sub_ps(ai, ti));
                    k += 8;
                }
            }
            std::mem::swap(&mut src_r, &mut dst_r);
            std::mem::swap(&mut src_i, &mut dst_i);
            s <<= 1;
        }

        // 3. Post-rotation (8-wide AVX2+FMA with contiguous symmetric vector stores).
        let post_re = rotations.post_re_f32.as_ptr();
        let post_im = rotations.post_im_f32.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let vscale = _mm256_set1_ps(scale);
        let neg_zero = _mm256_set1_ps(-0.0);
        let rev_idx = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut k = 0usize;
        while k < half_m {
            let k2 = m - 8 - k;

            let vr0 = _mm256_loadu_ps(src_r.add(k));
            let vi0 = _mm256_loadu_ps(src_i.add(k));
            let c0 = _mm256_loadu_ps(post_re.add(k));
            let s0 = _mm256_loadu_ps(post_im.add(k));
            let wr0 = _mm256_mul_ps(_mm256_fmsub_ps(vr0, c0, _mm256_mul_ps(vi0, s0)), vscale);
            let wi0 = _mm256_xor_ps(
                _mm256_mul_ps(_mm256_fmadd_ps(vr0, s0, _mm256_mul_ps(vi0, c0)), vscale),
                neg_zero,
            );

            let vr1 = _mm256_loadu_ps(src_r.add(k2));
            let vi1 = _mm256_loadu_ps(src_i.add(k2));
            let c1 = _mm256_loadu_ps(post_re.add(k2));
            let s1 = _mm256_loadu_ps(post_im.add(k2));
            let wr1 = _mm256_mul_ps(_mm256_fmsub_ps(vr1, c1, _mm256_mul_ps(vi1, s1)), vscale);
            let wi1 = _mm256_xor_ps(
                _mm256_mul_ps(_mm256_fmadd_ps(vr1, s1, _mm256_mul_ps(vi1, c1)), vscale),
                neg_zero,
            );

            let wr1_rev = _mm256_permutevar8x32_ps(wr1, rev_idx);
            let lo_a = _mm256_unpacklo_ps(wi0, wr1_rev);
            let hi_a = _mm256_unpackhi_ps(wi0, wr1_rev);
            _mm256_storeu_ps(out_ptr.add(2 * k), _mm256_permute2f128_ps(lo_a, hi_a, 0x20));
            _mm256_storeu_ps(out_ptr.add(2 * k + 8), _mm256_permute2f128_ps(lo_a, hi_a, 0x31));

            let wr0_rev = _mm256_permutevar8x32_ps(wr0, rev_idx);
            let lo_b = _mm256_unpacklo_ps(wi1, wr0_rev);
            let hi_b = _mm256_unpackhi_ps(wi1, wr0_rev);
            _mm256_storeu_ps(out_ptr.add(2 * k2), _mm256_permute2f128_ps(lo_b, hi_b, 0x20));
            _mm256_storeu_ps(out_ptr.add(2 * k2 + 8), _mm256_permute2f128_ps(lo_b, hi_b, 0x31));

            k += 8;
        }
    }
}

/// 4-wide AVX `f64` IMDCT (strictly IEEE-754 mul+add/sub, no FMA, so bit-identical
/// to the scalar `f64` reference across every subframe size and input).
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx")]
unsafe fn imdct_half_avx(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    re: &mut [f64],
    im: &mut [f64],
) {
    use std::arch::x86_64::*;
    let n = input.len();
    let m = n / 2;
    let re_ptr = re.as_mut_ptr();
    let im_ptr = im.as_mut_ptr();
    let pre_re = rotations.pre_re.as_ptr();
    let pre_im = rotations.pre_im.as_ptr();
    let rev = rotations.reversed.as_ptr();
    let in_ptr = input.as_ptr();
    unsafe {
        let mut k = 0usize;
        while k + 4 <= m {
            let a = _mm256_set_pd(
                *in_ptr.add(2 * (k + 3)) as f64,
                *in_ptr.add(2 * (k + 2)) as f64,
                *in_ptr.add(2 * (k + 1)) as f64,
                *in_ptr.add(2 * k) as f64,
            );
            let b = _mm256_set_pd(
                *in_ptr.add(n - 1 - 2 * (k + 3)) as f64,
                *in_ptr.add(n - 1 - 2 * (k + 2)) as f64,
                *in_ptr.add(n - 1 - 2 * (k + 1)) as f64,
                *in_ptr.add(n - 1 - 2 * k) as f64,
            );
            let c = _mm256_loadu_pd(pre_re.add(k));
            let s = _mm256_loadu_pd(pre_im.add(k));
            let vr = _mm256_sub_pd(_mm256_mul_pd(a, c), _mm256_mul_pd(b, s));
            let vi = _mm256_add_pd(_mm256_mul_pd(a, s), _mm256_mul_pd(b, c));
            let mut rbuf = [0f64; 4];
            let mut ibuf = [0f64; 4];
            _mm256_storeu_pd(rbuf.as_mut_ptr(), vr);
            _mm256_storeu_pd(ibuf.as_mut_ptr(), vi);
            let t0 = *rev.add(k) as usize;
            let t1 = *rev.add(k + 1) as usize;
            let t2 = *rev.add(k + 2) as usize;
            let t3 = *rev.add(k + 3) as usize;
            *re_ptr.add(t0) = rbuf[0];
            *im_ptr.add(t0) = ibuf[0];
            *re_ptr.add(t1) = rbuf[1];
            *im_ptr.add(t1) = ibuf[1];
            *re_ptr.add(t2) = rbuf[2];
            *im_ptr.add(t2) = ibuf[2];
            *re_ptr.add(t3) = rbuf[3];
            *im_ptr.add(t3) = ibuf[3];
            k += 4;
        }

        // Radix-2 butterflies in bit-reversed order:
        // Stage len=2 (half=1): exact twiddle (1.0, 0.0) in 2-element SSE2/AVX pairs.
        {
            let c0 = *rotations.twiddle_re.as_ptr();
            let s0 = *rotations.twiddle_im.as_ptr();
            let vc = _mm256_set1_pd(c0);
            let vs = _mm256_set1_pd(s0);
            let mut i = 0usize;
            while i + 4 <= m {
                let r = _mm256_loadu_pd(re_ptr.add(i));
                let ii = _mm256_loadu_pd(im_ptr.add(i));
                let ar = _mm256_unpacklo_pd(r, r);
                let br = _mm256_unpackhi_pd(r, r);
                let ai = _mm256_unpacklo_pd(ii, ii);
                let bi = _mm256_unpackhi_pd(ii, ii);
                let tr = _mm256_sub_pd(_mm256_mul_pd(br, vc), _mm256_mul_pd(bi, vs));
                let ti = _mm256_add_pd(_mm256_mul_pd(br, vs), _mm256_mul_pd(bi, vc));
                let sum_r = _mm256_add_pd(ar, tr);
                let dif_r = _mm256_sub_pd(ar, tr);
                let sum_i = _mm256_add_pd(ai, ti);
                let dif_i = _mm256_sub_pd(ai, ti);
                _mm256_storeu_pd(re_ptr.add(i), _mm256_unpacklo_pd(sum_r, dif_r));
                _mm256_storeu_pd(im_ptr.add(i), _mm256_unpacklo_pd(sum_i, dif_i));
                i += 4;
            }
        }
        // Stage len=4 (half=2): 2-wide SSE2 per 4-element block (exact twiddles).
        if m >= 4 {
            let wr = _mm_loadu_pd(rotations.twiddle_re.as_ptr().add(1));
            let wi = _mm_loadu_pd(rotations.twiddle_im.as_ptr().add(1));
            let mut i = 0usize;
            while i + 4 <= m {
                let ar = _mm_loadu_pd(re_ptr.add(i));
                let br = _mm_loadu_pd(re_ptr.add(i + 2));
                let ai = _mm_loadu_pd(im_ptr.add(i));
                let bi = _mm_loadu_pd(im_ptr.add(i + 2));
                let tr = _mm_sub_pd(_mm_mul_pd(br, wr), _mm_mul_pd(bi, wi));
                let ti = _mm_add_pd(_mm_mul_pd(br, wi), _mm_mul_pd(bi, wr));
                _mm_storeu_pd(re_ptr.add(i), _mm_add_pd(ar, tr));
                _mm_storeu_pd(im_ptr.add(i), _mm_add_pd(ai, ti));
                _mm_storeu_pd(re_ptr.add(i + 2), _mm_sub_pd(ar, tr));
                _mm_storeu_pd(im_ptr.add(i + 2), _mm_sub_pd(ai, ti));
                i += 4;
            }
        }
        // Stages len >= 8 (half >= 4): 4-wide AVX f64 butterflies.
        let mut len = 8usize;
        while len <= m {
            let half = len / 2;
            let wr_base = rotations.twiddle_re.as_ptr().add(half - 1);
            let wi_base = rotations.twiddle_im.as_ptr().add(half - 1);
            let mut start = 0usize;
            while start < m {
                let mut j = 0usize;
                while j < half {
                    let ar = _mm256_loadu_pd(re_ptr.add(start + j));
                    let ai = _mm256_loadu_pd(im_ptr.add(start + j));
                    let br = _mm256_loadu_pd(re_ptr.add(start + half + j));
                    let bi = _mm256_loadu_pd(im_ptr.add(start + half + j));
                    let cr = _mm256_loadu_pd(wr_base.add(j));
                    let ci = _mm256_loadu_pd(wi_base.add(j));
                    let tr = _mm256_sub_pd(_mm256_mul_pd(br, cr), _mm256_mul_pd(bi, ci));
                    let ti = _mm256_add_pd(_mm256_mul_pd(br, ci), _mm256_mul_pd(bi, cr));
                    _mm256_storeu_pd(re_ptr.add(start + j), _mm256_add_pd(ar, tr));
                    _mm256_storeu_pd(im_ptr.add(start + j), _mm256_add_pd(ai, ti));
                    _mm256_storeu_pd(re_ptr.add(start + half + j), _mm256_sub_pd(ar, tr));
                    _mm256_storeu_pd(im_ptr.add(start + half + j), _mm256_sub_pd(ai, ti));
                    j += 4;
                }
                start += len;
            }
            len <<= 1;
        }

        // Post-rotation (4-wide AVX f64 -> f32x4 * scale).
        let post_re = rotations.post_re.as_ptr();
        let post_im = rotations.post_im.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let vscale = _mm_set1_ps(scale);
        let neg_zero = _mm_set1_ps(-0.0);
        let mut k = 0usize;
        while k + 4 <= m {
            let vr = _mm256_loadu_pd(re_ptr.add(k));
            let vi = _mm256_loadu_pd(im_ptr.add(k));
            let c = _mm256_loadu_pd(post_re.add(k));
            let s = _mm256_loadu_pd(post_im.add(k));
            let wr = _mm256_sub_pd(_mm256_mul_pd(vr, c), _mm256_mul_pd(vi, s));
            let wi = _mm256_add_pd(_mm256_mul_pd(vr, s), _mm256_mul_pd(vi, c));
            let wr_f = _mm_mul_ps(_mm256_cvtpd_ps(wr), vscale);
            let wi_f = _mm_xor_ps(_mm_mul_ps(_mm256_cvtpd_ps(wi), vscale), neg_zero);
            let mut wr_arr = [0f32; 4];
            let mut wi_arr = [0f32; 4];
            _mm_storeu_ps(wr_arr.as_mut_ptr(), wr_f);
            _mm_storeu_ps(wi_arr.as_mut_ptr(), wi_f);
            *out_ptr.add(n - 1 - 2 * k) = wr_arr[0];
            *out_ptr.add(2 * k) = wi_arr[0];
            *out_ptr.add(n - 1 - 2 * (k + 1)) = wr_arr[1];
            *out_ptr.add(2 * (k + 1)) = wi_arr[1];
            *out_ptr.add(n - 1 - 2 * (k + 2)) = wr_arr[2];
            *out_ptr.add(2 * (k + 2)) = wi_arr[2];
            *out_ptr.add(n - 1 - 2 * (k + 3)) = wr_arr[3];
            *out_ptr.add(2 * (k + 3)) = wi_arr[3];
            k += 4;
        }
    }
}

/// 64-byte-aligned `f32` table storage so AVX2/AVX-512 loads of rotation,
/// twiddle, and window tables never split a 64-byte cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned64F32([f32; 16]);

struct AlignedF32 {
    chunks: Vec<Aligned64F32>,
    len: usize,
}

impl AlignedF32 {
    fn from_iter(iter: impl IntoIterator<Item = f32>) -> Self {
        let mut chunks = Vec::new();
        let mut cur = [0f32; 16];
        let mut len = 0usize;
        for v in iter {
            cur[len & 15] = v;
            len += 1;
            if (len & 15) == 0 {
                chunks.push(Aligned64F32(cur));
                cur = [0f32; 16];
            }
        }
        if (len & 15) != 0 {
            chunks.push(Aligned64F32(cur));
        }
        Self { chunks, len }
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const f32 {
        self.chunks.as_ptr().cast::<f32>()
    }

    #[inline(always)]
    fn as_slice(&self) -> &[f32] {
        // SAFETY: `chunks` holds `ceil(len / 16) * 16 >= len` initialized `f32` values.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }
}

impl std::ops::Deref for AlignedF32 {
    type Target = [f32];

    #[inline(always)]
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

/// Everything [`imdct_half`] needs for one size `n` that does not depend on
/// the coefficients: the pre-rotation `exp(-iπk/n)` and post-rotation
/// `exp(-iπ(4k+1)/4n)` of each of the n/2 FFT points, the FFT's bit-reversed
/// order and its butterfly rotations. Each value is computed with the same
/// expression (for the butterflies the same running product) the transform
/// used to work out on every call, so it gives the same bits.
struct Rotations {
    pre_re: Vec<f64>,
    pre_im: Vec<f64>,
    post_re: Vec<f64>,
    post_im: Vec<f64>,
    /// Where the bit-reversal permutation puts each point.
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
    pre_re_f32: AlignedF32,
    pre_im_f32: AlignedF32,
    post_re_f32: AlignedF32,
    post_im_f32: AlignedF32,
    /// Leading `0.0f32` pad at index `0` shifts stage `s` (`s = 2, 4, 8, 16, ...`)
    /// from `s - 1` to `s`, placing stages `s >= 16` on exact 64B cache-line boundaries.
    twiddle_re_f32: AlignedF32,
    twiddle_im_f32: AlignedF32,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im): (Vec<f64>, Vec<f64>) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c, s)
            })
            .unzip();
        let (post_re, post_im): (Vec<f64>, Vec<f64>) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c, s)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0, 0.0);
            for _ in 0..len / 2 {
                twiddle_re.push(cr);
                twiddle_im.push(ci);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        let pre_re_f32 = AlignedF32::from_iter(pre_re.iter().map(|&v| v as f32));
        let pre_im_f32 = AlignedF32::from_iter(pre_im.iter().map(|&v| v as f32));
        let post_re_f32 = AlignedF32::from_iter(post_re.iter().map(|&v| v as f32));
        let post_im_f32 = AlignedF32::from_iter(post_im.iter().map(|&v| v as f32));
        let twiddle_re_f32 = AlignedF32::from_iter(std::iter::once(0.0f32).chain(twiddle_re.iter().map(|&v| v as f32)));
        let twiddle_im_f32 = AlignedF32::from_iter(std::iter::once(0.0f32).chain(twiddle_im.iter().map(|&v| v as f32)));
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
            pre_re_f32,
            pre_im_f32,
            post_re_f32,
            post_im_f32,
            twiddle_re_f32,
            twiddle_im_f32,
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT
    /// (`exp(-2πi nk/N)`) on points already in bit-reversed order.
    fn butterflies(&self, re: &mut [f64], im: &mut [f64]) {
        let m = re.len().min(im.len());
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            let blocks = re[..m]
                .chunks_exact_mut(len)
                .zip(im[..m].chunks_exact_mut(len));
            for (re, im) in blocks {
                let (are, bre) = re.split_at_mut(half);
                let (aim, bim) = im.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }
}

/// One block of butterflies: `a + w·b` into `a`, `a − w·b` into `b`.
#[inline(always)]
fn butterfly_block(
    are: &mut [f64],
    aim: &mut [f64],
    bre: &mut [f64],
    bim: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let lanes = are
        .iter_mut()
        .zip(aim)
        .zip(bre.iter_mut().zip(bim))
        .zip(wr.iter().zip(wi));
    for (((ar, ai), (br, bi)), (&cr, &ci)) in lanes {
        let (tr, ti) = (*br * cr - *bi * ci, *br * ci + *bi * cr);
        (*br, *bi) = (*ar - tr, *ai - ti);
        (*ar, *ai) = (*ar + tr, *ai + ti);
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}

const QUANT_MIN: i32 = -64;
const QUANT_LEN: usize = 320;

fn quant_table() -> &'static [f32; QUANT_LEN] {
    static QUANT: OnceLock<[f32; QUANT_LEN]> = OnceLock::new();
    QUANT.get_or_init(|| {
        std::array::from_fn(|i| 10f32.powf((i as i32 + QUANT_MIN) as f32 / 20.0))
    })
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

/// Per-channel decode state, 64-byte aligned with SIMD-touched `coeffs` (2 KiB)
/// and `out` (3 KiB) placed first so every AVX2/AVX-512 load/store on both
/// `ch[0]` and `ch[1]` is 64-byte aligned (zero cache-line splits).
#[repr(C, align(64))]
#[derive(Clone)]
struct Channel {
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
}

#[inline(always)]
fn zero_f32(dst: &mut [f32]) {
    // SAFETY: IEEE-754 +0.0f32 has all-zero bit representation.
    unsafe { std::ptr::write_bytes(dst.as_mut_ptr(), 0, dst.len()) };
}

struct SfbLayout {
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
}

impl SfbLayout {
    fn build(rate: usize) -> Self {
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            for &freq in CRITICAL_FREQ.iter().take(MAX_BANDS - 1) {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * freq as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        for i in 0..BLOCK_SIZES {
            for b in 0..num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                for x in 0..BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                }
            }
        }
        Self { num_sfb, sfb_offsets, sf_offsets }
    }
}

fn sfb_layout(sample_rate: u32) -> &'static SfbLayout {
    static LAYOUTS: OnceLock<[SfbLayout; 4]> = OnceLock::new();
    let layouts = LAYOUTS.get_or_init(|| {
        [
            SfbLayout::build(24_000),
            SfbLayout::build(32_000),
            SfbLayout::build(44_100),
            SfbLayout::build(48_000),
        ]
    });
    let idx = match sample_rate {
        r if r > 44_100 => 3,
        r if r > 32_000 => 2,
        r if r > 24_000 => 1,
        _ => 0,
    };
    &layouts[idx]
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }

    fn reset(&mut self) {
        self.prev_block_len = FRAME_SAMPLES;
        self.transmit_coefs = false;
        self.num_subframes = 0;
        self.subframe_len = [0; MAX_SUBFRAMES];
        self.cur_subframe = 0;
        self.decoded_samples = 0;
        self.quant_step = 0;
        self.reuse_sf = false;
        self.scale_factor_step = 1;
        self.max_scale_factor = 0;
        self.saved_scale_factors = [[0; MAX_BANDS]; 2];
        self.scale_factor_idx = 0;
        self.scale_factors = 0;
        self.table_idx = 0;
        self.num_vec_coeffs = 0;
        zero_f32(&mut self.coeffs);
        zero_f32(&mut self.out);
    }
}

/// What a [`Decoder`] carries from one frame into the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Carry {
    /// Each channel's last block length (unused channels as new).
    pub block_len: [u16; 2],
    /// Half a frame per channel, interleaved.
    pub samples: Vec<i16>,
}

/// Decodes the frames of one mono or stereo stream.
#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    sfb: &'static SfbLayout,
    ch: [Channel; 2],
    // Per subframe.
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
}

/// What the decoder needs from the stream format: the channel count and
/// the sample rate, which sets the scale factor band layout.
impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        Decoder {
            channels: channels.clamp(1, 2),
            sfb: sfb_layout(sample_rate),
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
        }
    }

    /// Reuses an existing decoder allocation for a new stream format.
    pub fn reconfigure(&mut self, channels: usize, sample_rate: u32) {
        self.channels = channels.clamp(1, 2);
        self.sfb = sfb_layout(sample_rate);
        self.reset();
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch[0].reset();
        self.ch[1].reset();
        self.subframe_len = FRAME_SAMPLES;
        self.channels_for_cur_subframe = 0;
        self.channel_indexes = [0, 1];
        self.num_bands = 0;
        self.table_idx = 0;
        self.esc_len = 0;
        self.transmit_num_vec_coeffs = false;
        self.transform = false;
        self.transform_band = [false; MAX_BANDS];
        self.parsed_all_subframes = false;
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) and appends
    /// `FRAME_SAMPLES` interleaved samples per channel to `out`.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        // Past the data there are only zeros to read. A count beyond it
        // would never let a stereo tile header overread, and its loop
        // takes no subframe on zero bits, so it would spin for good.
        let mut b = Bits::new(data, bits.min(data.len().saturating_mul(8)));
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            // Whatever the frame held is lost; keep the stream's timing.
            for c in 0..self.channels {
                zero_f32(&mut self.ch[c].out);
            }
        }
        let n_out = FRAME_SAMPLES * self.channels;
        out.reserve(n_out);
        let base = out.len();
        // SAFETY: we reserved `n_out` elements and initialize every element below before `set_len`.
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().add(base), n_out) };
        if self.channels == 2 {
            write_stereo_i16(
                &self.ch[0].out[..FRAME_SAMPLES],
                &self.ch[1].out[..FRAME_SAMPLES],
                dst,
            );
        } else {
            write_mono_i16(&self.ch[0].out[..FRAME_SAMPLES], dst);
        }
        unsafe { out.set_len(base + n_out) };
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result
    }

    /// What this decoder carries into its next frame, for a stream that
    /// goes on in another decoder (the console's XMA contexts of one voice
    /// chain through an overlap buffer): each channel's last block length
    /// and the half frame of overlap still to be added to.
    pub fn carry(&self) -> Carry {
        let mut samples = Vec::with_capacity(FRAME_SAMPLES / 2 * self.channels);
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                samples.push(to_i16(self.ch[c].out[i]));
            }
        }
        Carry {
            block_len: [0, 1].map(|c| self.ch[c].prev_block_len as u16),
            samples,
        }
    }

    /// Goes on from what another decoder of the same channels carried
    /// ([`Decoder::carry`]); one of other channels is not taken.
    pub fn resume(&mut self, carry: &Carry) -> bool {
        if carry.samples.len() != FRAME_SAMPLES / 2 * self.channels {
            return false;
        }
        self.reset();
        for c in 0..self.channels {
            let len = usize::from(carry.block_len[c]);
            if !(MIN_SUBFRAME..=FRAME_SAMPLES).contains(&len) || !len.is_power_of_two() {
                return false;
            }
            self.ch[c].prev_block_len = len;
            for i in 0..FRAME_SAMPLES / 2 {
                self.ch[c].out[i] = f32::from(carry.samples[i * self.channels + c]) / 32768.0;
            }
        }
        true
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                out.push(to_i16(self.ch[c].out[i]));
            }
        }
        self.reset();
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        // Post-processing transform.
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        // Dynamic range compression gain, unused.
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn coefficients(&mut self, bits: &mut Bits, c: usize) -> Result<usize, Error> {
        let mut b = *bits;
        let codes = codes();
        let table = b.bit() as usize;
        let subframe_len = self.subframe_len;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        let mut max_nz = 0usize;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let mut vals = [0u32; 4];
            let idx = codes.vec4.read(&mut b);
            if idx < 0 {
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(&mut b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(&mut b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(&mut b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
            } else {
                vals = [
                    (idx >> 12) as u32,
                    ((idx >> 8) & 0xf) as u32,
                    ((idx >> 4) & 0xf) as u32,
                    (idx & 0xf) as u32,
                ];
            }
            let any_nz = (vals[0] | vals[1] | vals[2] | vals[3]) != 0;
            if any_nz {
                let mut signs = b.ensure32();
                let mut sign_bits = 0u32;
                for v in vals {
                    if v != 0 {
                        let sign_mask = ((!signs >> 32) as u32) & 0x8000_0000;
                        signs <<= 1;
                        sign_bits += 1;
                        ch.coeffs[cur] = f32::from_bits((v as f32).to_bits() | sign_mask);
                        num_zeros = 0;
                        max_nz = cur + 1;
                    } else {
                        ch.coeffs[cur] = 0.0;
                        num_zeros += 1;
                        rl_mode |= num_zeros > subframe_len >> 8;
                    }
                    cur += 1;
                }
                b.consume(sign_bits);
            } else {
                ch.coeffs[cur] = 0.0;
                ch.coeffs[cur + 1] = 0.0;
                ch.coeffs[cur + 2] = 0.0;
                ch.coeffs[cur + 3] = 0.0;
                num_zeros += 4;
                rl_mode |= num_zeros > subframe_len >> 8;
                cur += 4;
            }
        }
        if b.overread() {
            *bits = b;
            return Err(Error("vector coefficients"));
        }
        if cur < subframe_len {
            zero_f32(&mut ch.coeffs[cur..subframe_len]);
            // `ff_wma_run_level_decode`, version 1: 11-bit packed `CoefVlc`
            // delivers `(consume_len << 24) | (run << 16) | level_f32_hi16` and
            // extracts the sign bit directly from `b`'s aligned 64-bit reservoir.
            // Masking by `FRAME_SAMPLES - 1` proves `idx < 512` to LLVM (0 bounds check).
            let mask = (subframe_len - 1) & (FRAME_SAMPLES - 1);
            let mut offset = cur;
            let coef_vlc = &codes.coef_rl[table];
            while offset < subframe_len {
                let (e, w) = coef_vlc.read_packed(&mut b);
                let lo16 = e & 0xffff;
                if lo16 > 1 {
                    let consume = e >> 24;
                    let sign_mask = ((!(w << (consume - 1)) >> 32) as u32) & 0x8000_0000;
                    offset += ((e >> 16) & 0xff) as usize;
                    let idx = offset & mask;
                    ch.coeffs[idx] = f32::from_bits((lo16 << 16) | sign_mask);
                    max_nz = max_nz.max(idx + 1);
                } else if lo16 == 1 {
                    break;
                } else {
                    let value = large_value(&mut b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    let idx = offset & mask;
                    ch.coeffs[idx] = if negative { -value } else { value } as f32;
                    if value != 0 {
                        max_nz = max_nz.max(idx + 1);
                    }
                }
                offset += 1;
            }
            if b.overread() {
                *bits = b;
                return Err(Error("run level coefficients"));
            }
        }
        *bits = b;
        Ok(max_nz)
    }

    #[inline(never)]
    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        let num_bands = self.num_bands;
        let table_idx = self.table_idx;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let ch = &mut self.ch[c];
            let src_idx = ch.scale_factor_idx;
            let target = 1 - src_idx;
            let same_table = ch.table_idx == table_idx;
            let update = ch.cur_subframe == 0 || b.bit();
            if !update && ch.reuse_sf && same_table {
                // Fast path: reuse existing scale factors & max_scale_factor in place!
                ch.scale_factors = src_idx;
                continue;
            }
            ch.scale_factors = target;
            if ch.reuse_sf {
                let (s0, s1) = ch.saved_scale_factors.split_at_mut(1);
                let (src, dst) = if src_idx == 0 {
                    (&s0[0], &mut s1[0])
                } else {
                    (&s1[0], &mut s0[0])
                };
                if same_table {
                    dst[..num_bands].copy_from_slice(&src[..num_bands]);
                } else {
                    let sf_offsets = &self.sfb.sf_offsets[table_idx][ch.table_idx];
                    let mut max_sf = i32::MIN;
                    for band in 0..num_bands {
                        let v = src[sf_offsets[band]];
                        dst[band] = v;
                        if v > max_sf {
                            max_sf = v;
                        }
                    }
                    if !update {
                        ch.max_scale_factor = if num_bands > 0 { max_sf } else { 0 };
                        continue;
                    }
                }
            }
            if update {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    let mut max_sf = i32::MIN;
                    let dst = &mut ch.saved_scale_factors[target];
                    for band in 0..num_bands {
                        val += codes.scale.read(b);
                        dst[band] = val;
                        if val > max_sf {
                            max_sf = val;
                        }
                    }
                    ch.scale_factor_idx = target;
                    ch.table_idx = table_idx;
                    ch.reuse_sf = true;
                    ch.max_scale_factor = if num_bands > 0 { max_sf } else { 0 };
                    continue;
                } else {
                    let dst = &mut ch.saved_scale_factors[target];
                    let mut band = 0;
                    while band < num_bands {
                        let idx = codes.scale_rl.read(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => (
                                SCALE_RL_RUN[idx as usize] as u32,
                                SCALE_RL_LEVEL[idx as usize] as i32,
                                !b.bit(),
                            ),
                        };
                        band += skip as usize;
                        if band >= num_bands {
                            return Err(Error("scale factor run"));
                        }
                        dst[band] += if negative { -val } else { val };
                        band += 1;
                    }
                    ch.scale_factor_idx = target;
                    ch.table_idx = table_idx;
                    ch.reuse_sf = true;
                }
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for c in 0..self.channels {
            let ch = &self.ch[c];
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        self.num_bands = self.sfb.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = log2(subframe_len - 1) + 1;

        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.skip(fill);
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = log2(subframe_len.div_ceil(4)) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            let quant_step = decode_quant_step(b)?;
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        let delta = if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                        self.ch[c].quant_step = self.ch[c]
                            .quant_step
                            .checked_add(delta)
                            .ok_or(Error("quant step"))?;
                    }
                }
            }
            self.scale_factors(b)?;
        }

        let mut max_nz = [0usize; 2];
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.consumed() < b.end {
                max_nz[i] = self.coefficients(b, c)?;
            } else {
                zero_f32(&mut self.ch[c].coeffs[..subframe_len]);
            }
        }

        // Where this subframe's samples go in the channel output.
        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            if self.transform && self.channels_for_cur_subframe == 2 {
                let both_nz = max_nz[0].max(max_nz[1]);
                if both_nz > 0 {
                    self.inverse_channel_transform(both_nz);
                }
                max_nz = [both_nz, both_nz];
            }
            // Output in [-1, 1] for 16-bit streams.
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = &self.sfb.sfb_offsets[self.table_idx];
            let quants = quant_table();
            for i in 0..self.channels_for_cur_subframe {
                let nz = max_nz[i];
                let ch = &mut self.ch[self.channel_indexes[i]];
                if nz == 0 {
                    zero_f32(&mut ch.out[at..at + subframe_len]);
                    continue;
                }
                let sf = &ch.saved_scale_factors[ch.scale_factors];
                let sf_step = ch.scale_factor_step;
                for band in 0..self.num_bands {
                    let start = sfb[band];
                    if start >= nz {
                        break;
                    }
                    // Every `sfb` boundary is 4-aligned and `coeffs[nz..subframe_len]` is +0.0,
                    // so scaling the full 4-aligned band keeps trailing zeros exact with zero tail.
                    let end = sfb[band + 1];
                    let exp = ch.quant_step.saturating_sub(
                        ch.max_scale_factor
                            .saturating_sub(sf[band])
                            .saturating_mul(sf_step),
                    );
                    let quant = exp
                        .checked_sub(QUANT_MIN)
                        .and_then(|i| usize::try_from(i).ok())
                        .and_then(|i| quants.get(i))
                        .copied()
                        .unwrap_or_else(|| 10f32.powf(exp as f32 / 20.0));
                    scale_coeffs_aligned4(&mut ch.coeffs[start..end], quant);
                }
                imdct_half(&ch.coeffs[..subframe_len], &mut ch.out[at..at + subframe_len], scale);
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                zero_f32(&mut self.ch[self.channel_indexes[i]].out[at..at + subframe_len]);
            }
        }

        // Window and overlap-add with the previous block.
        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            window_overlap(&mut ch.out[start..start + winlen], &windows()[log2(winlen) as usize - 7]);
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self, max_nz: usize) {
        let sfb = &self.sfb.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let start = sfb[band];
            if start >= max_nz {
                break;
            }
            let end = sfb[band + 1];
            if self.transform_band[band] {
                stereo_butterfly_aligned4(&mut a.coeffs[start..end], &mut b.coeffs[start..end]);
            } else {
                const GAIN: f32 = 181.0 / 128.0;
                scale_coeffs_aligned4(&mut a.coeffs[start..end], GAIN);
                scale_coeffs_aligned4(&mut b.coeffs[start..end], GAIN);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_coeffs_avx2(ptr: *mut f32, n: usize, gain: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let vg8 = _mm256_set1_ps(gain);
        let mut i = 0usize;
        while i + 8 <= n {
            let p = ptr.add(i);
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), vg8));
            i += 8;
        }
        if i + 4 <= n {
            let p = ptr.add(i);
            let vg4 = _mm256_castps256_ps128(vg8);
            _mm_storeu_ps(p, _mm_mul_ps(_mm_loadu_ps(p), vg4));
        }
    }
}

/// Scales a 4-aligned coefficient band by `gain` with dedicated `n == 4` SSE
/// and runtime-dispatched `n >= 8` AVX2 fast paths (most low-frequency XMA2
/// SFB bands are 4, 8, 16, or 32 bins).
#[inline(always)]
fn scale_coeffs_aligned4(coeffs: &mut [f32], gain: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let n = coeffs.len();
        let ptr = coeffs.as_mut_ptr();
        if n == 4 {
            // SAFETY: `n == 4` guarantees 4 `f32` elements at `ptr`.
            unsafe {
                let vg4 = _mm_set1_ps(gain);
                _mm_storeu_ps(ptr, _mm_mul_ps(_mm_loadu_ps(ptr), vg4));
            }
            return;
        }
        if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; `n` is 4-aligned and `ptr` is valid for `n` floats.
            unsafe { scale_coeffs_avx2(ptr, n, gain) };
            return;
        }
        let mut i = 0usize;
        unsafe {
            let vg4 = _mm_set1_ps(gain);
            while i + 4 <= n {
                let p = ptr.add(i);
                _mm_storeu_ps(p, _mm_mul_ps(_mm_loadu_ps(p), vg4));
                i += 4;
            }
        }
        debug_assert_eq!(i, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    for c in coeffs {
        *c *= gain;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stereo_butterfly_avx2(pa: *mut f32, pb: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    unsafe {
        while i + 8 <= n {
            let l = _mm256_loadu_ps(pa.add(i));
            let r = _mm256_loadu_ps(pb.add(i));
            _mm256_storeu_ps(pa.add(i), _mm256_sub_ps(l, r));
            _mm256_storeu_ps(pb.add(i), _mm256_add_ps(l, r));
            i += 8;
        }
        if i + 4 <= n {
            let l = _mm_loadu_ps(pa.add(i));
            let r = _mm_loadu_ps(pb.add(i));
            _mm_storeu_ps(pa.add(i), _mm_sub_ps(l, r));
            _mm_storeu_ps(pb.add(i), _mm_add_ps(l, r));
            i += 4;
        }
        while i < n {
            let l = *pa.add(i);
            let r = *pb.add(i);
            *pa.add(i) = l - r;
            *pb.add(i) = l + r;
            i += 1;
        }
    }
}

/// Stereo `(l, r) -> (l - r, l + r)` on a 4-aligned band using runtime AVX2 / SSE.
#[inline(always)]
fn stereo_butterfly_aligned4(a: &mut [f32], b: &mut [f32]) {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let pa = a.as_mut_ptr();
        let pb = b.as_mut_ptr();
        if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; `pa` and `pb` are valid for `n` floats.
            unsafe { stereo_butterfly_avx2(pa, pb, n) };
            return;
        }
        let mut i = 0usize;
        unsafe {
            while i + 4 <= n {
                let l = _mm_loadu_ps(pa.add(i));
                let r = _mm_loadu_ps(pb.add(i));
                _mm_storeu_ps(pa.add(i), _mm_sub_ps(l, r));
                _mm_storeu_ps(pb.add(i), _mm_add_ps(l, r));
                i += 4;
            }
        }
        for y in i..n {
            let (l, r) = (a[y], b[y]);
            (a[y], b[y]) = (l - r, l + r);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for y in 0..n {
        let (l, r) = (a[y], b[y]);
        (a[y], b[y]) = (l - r, l + r);
    }
}

struct Window {
    w_left: AlignedF32,
    w_right: AlignedF32,
    /// Reversed `w_right` (`w_right_rev[k] == w_right[len - 1 - k]`) for sequential AVX2/AVX-512 loads.
    w_right_rev: AlignedF32,
}

impl Window {
    fn new(n: usize) -> Self {
        let full = sine_window(n);
        let len = n / 2;
        let w_left = AlignedF32::from_iter(full[..len].iter().copied());
        let w_right = AlignedF32::from_iter(full[len..].iter().copied());
        let w_right_rev = AlignedF32::from_iter(full[len..].iter().rev().copied());
        Self { w_left, w_right, w_right_rev }
    }
}

/// Sine windows for blocks of 128, 256 and 512 samples.
fn windows() -> &'static [Window; 3] {
    static WINDOWS: OnceLock<[Window; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [Window::new(128), Window::new(256), Window::new(512)])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::incompatible_msrv)]
unsafe fn window_overlap_avx512(left: *mut f32, right: *mut f32, w_left: *const f32, w_right_rev: *const f32, len: usize) {
    use std::arch::x86_64::*;
    let rev_idx = _mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut k = 0usize;
    while k < len {
        let r_off = len - 16 - k;
        // SAFETY: `len` is a multiple of 16 (`64`, `128`, or `256`), all pointers valid for `len`.
        unsafe {
            let s0 = _mm512_loadu_ps(left.add(k));
            let s1 = _mm512_permutexvar_ps(rev_idx, _mm512_loadu_ps(right.add(r_off)));
            let wi = _mm512_loadu_ps(w_left.add(k));
            let wj = _mm512_loadu_ps(w_right_rev.add(k));
            let new_l = _mm512_fmsub_ps(s0, wj, _mm512_mul_ps(s1, wi));
            let new_r_rev = _mm512_fmadd_ps(s0, wi, _mm512_mul_ps(s1, wj));
            _mm512_storeu_ps(left.add(k), new_l);
            _mm512_storeu_ps(right.add(r_off), _mm512_permutexvar_ps(rev_idx, new_r_rev));
        }
        k += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn window_overlap_avx2(left: *mut f32, right: *mut f32, w_left: *const f32, w_right_rev: *const f32, len: usize) {
    use std::arch::x86_64::*;
    let rev_idx = _mm256_set_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let mut k = 0usize;
    while k < len {
        let r_off = len - 8 - k;
        // SAFETY: `len` is a multiple of 8 (`64`, `128`, or `256`), all pointers valid for `len`.
        unsafe {
            let s0 = _mm256_loadu_ps(left.add(k));
            let s1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(right.add(r_off)), rev_idx);
            let wi = _mm256_loadu_ps(w_left.add(k));
            let wj = _mm256_loadu_ps(w_right_rev.add(k));
            let new_l = _mm256_fmsub_ps(s0, wj, _mm256_mul_ps(s1, wi));
            let new_r_rev = _mm256_fmadd_ps(s0, wi, _mm256_mul_ps(s1, wj));
            _mm256_storeu_ps(left.add(k), new_l);
            _mm256_storeu_ps(right.add(r_off), _mm256_permutevar8x32_ps(new_r_rev, rev_idx));
        }
        k += 8;
    }
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
fn window_overlap(block: &mut [f32], window: &Window) {
    let len = block.len() / 2;
    let (left, right) = block.split_at_mut(len);
    #[cfg(target_arch = "x86_64")]
    if len >= 16
        && len.is_multiple_of(16)
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX-512F+FMA verified; all slices have length `len` (multiple of 16).
        unsafe {
            window_overlap_avx512(
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                window.w_left.as_ptr(),
                window.w_right_rev.as_ptr(),
                len,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if len >= 8
        && len.is_multiple_of(8)
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2+FMA verified; all slices have length `len` (multiple of 8).
        unsafe {
            window_overlap_avx2(
                left.as_mut_ptr(),
                right.as_mut_ptr(),
                window.w_left.as_ptr(),
                window.w_right_rev.as_ptr(),
                len,
            );
        }
        return;
    }
    let (w_left, w_right) = (&window.w_left, &window.w_right);
    for k in 0..len {
        let r = len - 1 - k;
        let (s0, s1) = (left[k], right[r]);
        let (wi, wj) = (w_left[k], w_right[r]);
        left[k] = s0 * wj - s1 * wi;
        right[r] = s0 * wi + s1 * wj;
    }
}

#[inline(always)]
fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round_ties_even().clamp(-32768.0, 32767.0) as i16
}

#[inline]
fn write_mono_i16(src: &[f32], dst: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 32
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: AVX-512F+BW verified; `src.len() == dst.len()` (`FRAME_SAMPLES == 512`).
        unsafe {
            write_mono_i16_avx512(src, dst);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified; `src.len() == dst.len()` and divisible by 8 (`FRAME_SAMPLES == 512`).
        unsafe {
            write_mono_i16_avx2(src, dst);
        }
        return;
    }
    for (o, &s) in dst.iter_mut().zip(src) {
        *o = to_i16(s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::incompatible_msrv)]
unsafe fn write_mono_i16_avx512(src: &[f32], dst: &mut [i16]) {
    use std::arch::x86_64::*;
    unsafe {
        let scale = _mm512_set1_ps(32768.0);
        let lo = _mm512_set1_ps(-32768.0);
        let hi = _mm512_set1_ps(32767.0);
        // `_mm512_packs_epi32(i0, i1)` interleaves 64-bit chunks across lanes:
        // `[i0[0..4], i1[0..4], i0[4..8], i1[4..8], i0[8..12], i1[8..12], i0[12..16], i1[12..16]]`.
        // One `vpermq` gathers `[0, 2, 4, 6, 1, 3, 5, 7]` into linear `[i0[0..16], i1[0..16]]`.
        let perm_q = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
        let n = src.len().min(dst.len());
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            let i0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(sp.add(i)), scale), lo), hi));
            let i1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(sp.add(i + 16)), scale), lo), hi));
            let packed = _mm512_permutexvar_epi64(perm_q, _mm512_packs_epi32(i0, i1));
            _mm512_storeu_si512(dp.add(i).cast(), packed);
            i += 32;
        }
        while i < n {
            *dp.add(i) = to_i16(*sp.add(i));
            i += 1;
        }
    }
}

#[inline]
fn write_stereo_i16(left: &[f32], right: &[f32], dst: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if left.len() >= 16
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: AVX-512F+BW verified; `left.len() == right.len()`, `dst.len() == 2 * left.len()`.
        unsafe {
            write_stereo_i16_avx512(left, right, dst);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if left.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 verified; `left.len() == right.len()`, `dst.len() == 2 * left.len()`.
        unsafe {
            write_stereo_i16_avx2(left, right, dst);
        }
        return;
    }
    for (pair, (&l, &r)) in dst.chunks_exact_mut(2).zip(left.iter().zip(right)) {
        pair[0] = to_i16(l);
        pair[1] = to_i16(r);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::incompatible_msrv)]
unsafe fn write_stereo_i16_avx512(left: &[f32], right: &[f32], dst: &mut [i16]) {
    use std::arch::x86_64::*;
    unsafe {
        let scale = _mm512_set1_ps(32768.0);
        let lo = _mm512_set1_ps(-32768.0);
        let hi = _mm512_set1_ps(32767.0);
        // Interleave 16-bit `(L[i], R[i])` across 512 bits: `packs` gives
        // `[L0..L3, R0..R3, L4..L7, R4..R7, L8..L11, R8..R11, L12..L15, R12..R15]`,
        // then `vpermw` gathers `(L0,R0, L1,R1, ..., L15,R15)` in 1 instruction.
        let perm = _mm512_set_epi16(
            31, 27, 30, 26, 29, 25, 28, 24,
            23, 19, 22, 18, 21, 17, 20, 16,
            15, 11, 14, 10, 13, 9, 12, 8,
            7, 3, 6, 2, 5, 1, 4, 0,
        );
        let n = left.len().min(right.len()).min(dst.len() / 2);
        let lp = left.as_ptr();
        let rp = right.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let vl = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(lp.add(i)), scale), lo), hi));
            let vr = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(rp.add(i)), scale), lo), hi));
            let packed = _mm512_packs_epi32(vl, vr);
            let interleaved = _mm512_permutexvar_epi16(perm, packed);
            _mm512_storeu_si512(dp.add(2 * i).cast(), interleaved);
            i += 16;
        }
        while i < n {
            *dp.add(2 * i) = to_i16(*lp.add(i));
            *dp.add(2 * i + 1) = to_i16(*rp.add(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn write_mono_i16_avx2(src: &[f32], dst: &mut [i16]) {
    use std::arch::x86_64::*;
    unsafe {
        let scale = _mm256_set1_ps(32768.0);
        let lo = _mm256_set1_ps(-32768.0);
        let hi = _mm256_set1_ps(32767.0);
        let n = src.len().min(dst.len());
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), scale), lo), hi);
            let v1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i + 8)), scale), lo), hi);
            let i0 = _mm256_cvtps_epi32(v0);
            let i1 = _mm256_cvtps_epi32(v1);
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i0, i1));
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), packed);
            i += 16;
        }
        while i + 8 <= n {
            let v = _mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(i)), scale);
            let c = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
            let i32v = _mm256_cvtps_epi32(c);
            let lo128 = _mm256_castsi256_si128(i32v);
            let hi128 = _mm256_extracti128_si256::<1>(i32v);
            let packed = _mm_packs_epi32(lo128, hi128);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = to_i16(*src.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn write_stereo_i16_avx2(left: &[f32], right: &[f32], dst: &mut [i16]) {
    use std::arch::x86_64::*;
    unsafe {
        let scale = _mm256_set1_ps(32768.0);
        let lo = _mm256_set1_ps(-32768.0);
        let hi = _mm256_set1_ps(32767.0);
        let n = left.len().min(right.len()).min(dst.len() / 2);
        let mut i = 0usize;
        while i + 16 <= n {
            let l0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(left.as_ptr().add(i)), scale), lo), hi));
            let l1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(left.as_ptr().add(i + 8)), scale), lo), hi));
            let r0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(right.as_ptr().add(i)), scale), lo), hi));
            let r1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(right.as_ptr().add(i + 8)), scale), lo), hi));
            let pl = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(l0, l1));
            let pr = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(r0, r1));
            let ilo = _mm256_unpacklo_epi16(pl, pr);
            let ihi = _mm256_unpackhi_epi16(pl, pr);
            let out0 = _mm256_permute2x128_si256::<0x20>(ilo, ihi);
            let out1 = _mm256_permute2x128_si256::<0x31>(ilo, ihi);
            _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i).cast(), out0);
            _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i + 16).cast(), out1);
            i += 16;
        }
        while i + 8 <= n {
            let vl = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(left.as_ptr().add(i)), scale), lo), hi);
            let vr = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(right.as_ptr().add(i)), scale), lo), hi);
            let il = _mm256_cvtps_epi32(vl);
            let ir = _mm256_cvtps_epi32(vr);
            let pl = _mm_packs_epi32(_mm256_castsi256_si128(il), _mm256_extracti128_si256::<1>(il));
            let pr = _mm_packs_epi32(_mm256_castsi256_si128(ir), _mm256_extracti128_si256::<1>(ir));
            let out0 = _mm_unpacklo_epi16(pl, pr);
            let out1 = _mm_unpackhi_epi16(pl, pr);
            _mm_storeu_si128(dst.as_mut_ptr().add(2 * i).cast(), out0);
            _mm_storeu_si128(dst.as_mut_ptr().add(2 * i + 8).cast(), out1);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(2 * i) = to_i16(*left.get_unchecked(i));
            *dst.get_unchecked_mut(2 * i + 1) = to_i16(*right.get_unchecked(i));
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decoder resumed from another's carry goes on as that one would:
    /// the same overlap (to one 16-bit step) and block lengths, so the same
    /// tail; other channel counts and bad block lengths are refused.
    #[test]
    fn a_carried_stream_goes_on_in_another_decoder() {
        let mut first = Decoder::new(2, 48_000);
        for c in 0..2 {
            first.ch[c].prev_block_len = 256 >> c;
            for i in 0..FRAME_SAMPLES / 2 {
                first.ch[c].out[i] = ((i as f32 / 40.0).sin() * 0.5) * if c == 0 { 1.0 } else { -0.25 };
            }
        }
        let carry = first.carry();
        assert_eq!((carry.block_len, carry.samples.len()), ([256, 128], FRAME_SAMPLES));
        let mut next = Decoder::new(2, 48_000);
        assert!(next.resume(&carry));
        assert_eq!((next.ch[0].prev_block_len, next.ch[1].prev_block_len), (256, 128));
        let (mut a, mut b) = (Vec::new(), Vec::new());
        first.flush(&mut a);
        next.flush(&mut b);
        assert!(a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 1), "the same tail");
        assert!(a.iter().any(|&s| s != 0));

        assert!(!Decoder::new(1, 48_000).resume(&carry), "another channel count");
        let bad = Carry { block_len: [100, 256], ..carry };
        assert!(!Decoder::new(2, 48_000).resume(&bad), "not a block length");
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`.
    fn put_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            if value >> (n as usize - 1 - i) & 1 == 1 {
                data[(pos + i) / 8] |= 1 << (7 - (pos + i) % 8);
            }
        }
    }

    /// A damaged packet whose first frame says it is 0 bits long: finding
    /// the frame after a later one must give up, not walk in place forever
    /// (found by random-input testing).
    #[test]
    fn a_zero_length_frame_before_the_start_ends_the_search() {
        let mut data = vec![0u8; PACKET_BYTES];
        // Two frames, the first at payload bit 0; its 15-bit length stays 0.
        put_bits(&mut data, 0, 32, 2 << 26);
        let start = HEADER_BITS + 100;
        put_bits(&mut data, start, LENGTH_BITS, 200);
        let frame = read_frame(&data, start).expect("the frame at `start` is well formed");
        assert_eq!(frame.bits, 200);
        assert_eq!(frame.next, None);
    }

    /// A frame that crosses a packet where no frame begins (a full
    /// continuation) and ends in another such packet, followed by padding: the
    /// next frame is the first one of the next packet that has frames, not the
    /// padding the frame ended in.
    #[test]
    fn the_frame_after_continuation_packets_starts_in_the_next_packet_with_frames() {
        let mut data = vec![0u8; 4 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        put_bits(&mut data, 0, 32, header(2, 0));
        // Packet 1 is all of one frame; packet 2 holds only its last 64 bits.
        put_bits(&mut data, PACKET_BITS, 32, header(0, 0x7fff));
        put_bits(&mut data, 2 * PACKET_BITS, 32, header(0, 64));
        put_bits(&mut data, 3 * PACKET_BITS, 32, header(1, 0));
        // A first frame of 16000 bits, then one from the end of its payload
        // through packets 1 and 2.
        let second = HEADER_BITS + 16000;
        put_bits(&mut data, HEADER_BITS, LENGTH_BITS, 16000);
        let tail = PACKET_BITS - second;
        let bits = tail + (PACKET_BITS - HEADER_BITS) + 64;
        put_bits(&mut data, second, LENGTH_BITS, bits as u32);
        put_bits(&mut data, 3 * PACKET_BITS + HEADER_BITS, LENGTH_BITS, 100);
        let first = read_frame(&data, HEADER_BITS).unwrap();
        assert_eq!(first.next, Some(second));
        let frame = read_frame(&data, second).unwrap();
        assert_eq!(frame.bits, bits);
        assert_eq!(frame.next, Some(3 * PACKET_BITS + HEADER_BITS));
        assert_eq!(read_frame(&data, 3 * PACKET_BITS + HEADER_BITS).unwrap().next, None);
    }

    /// The direct sum `imdct_half` stands for (FFmpeg's naive inverse MDCT:
    /// the standard formula, negated).
    fn imdct_reference(input: &[f32]) -> Vec<f32> {
        let n = input.len();
        (0..n)
            .map(|j| {
                let t = (j + n / 2) as f64 + 0.5 + n as f64 / 2.0;
                -(input
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| x as f64 * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos())
                    .sum::<f64>() as f32)
            })
            .collect()
    }

    #[test]
    fn fast_imdct_matches_the_direct_sum() {
        for n in [128usize, 256, 512] {
            let input: Vec<f32> = (0..n).map(|i| ((i * 7919) % 97) as f32 - 48.0).collect();
            let mut fast = vec![0f32; n];
            imdct_half(&input, &mut fast, 1.0);
            let reference = imdct_reference(&input);
            for (a, b) in fast.iter().zip(&reference) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "n {n}: {a} vs {b}");
            }
        }
    }

    /// The transform as it was before [`Rotations`]: every rotation worked
    /// out again on each call, the FFT on two fresh buffers.
    fn imdct_half_untabled(input: &[f32], out: &mut [f32], scale: f32) {
        let n = input.len();
        let m = n / 2;
        let mut re = vec![0f64; m];
        let mut im = vec![0f64; m];
        for k in 0..m {
            let (a, b) = (input[2 * k] as f64, input[n - 1 - 2 * k] as f64);
            let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
            (re[k], im[k]) = (a * c - b * s, a * s + b * c);
        }
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            for start in (0..m).step_by(len) {
                let (mut cr, mut ci) = (1.0, 0.0);
                for k in 0..len / 2 {
                    let (a, b) = (start + k, start + k + len / 2);
                    let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                    (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                    (re[a], im[a]) = (re[a] + tr, im[a] + ti);
                    (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
                }
            }
            len <<= 1;
        }
        for k in 0..m {
            let (s, c) = (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
            let (wr, wi) = (re[k] * c - im[k] * s, re[k] * s + im[k] * c);
            out[n - 1 - 2 * k] = (wr as f32) * scale;
            out[2 * k] = -(wi as f32) * scale;
        }
    }

    /// Pseudo-random coefficients spread over many magnitudes, as dequantised
    /// subframes are.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let mantissa = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                mantissa * 2f32.powi((state % 24) as i32 - 4)
            })
            .collect()
    }

    /// The tables change nothing: every subframe size (and sizes the decoder
    /// never uses, which build their tables on the spot) gives the bits the
    /// untabled transform gives.
    #[test]
    fn tabled_imdct_gives_the_same_bits() {
        for n in [2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            for seed in 0..16 {
                let input = noise(n, seed * 7919 + n as u64);
                let scale = 2.0 / n as f32 / 32768.0;
                let mut tabled = vec![0f32; n];
                let mut untabled = vec![0f32; n];
                imdct_half(&input, &mut tabled, scale);
                imdct_half_untabled(&input, &mut untabled, scale);
                let max_err = tabled
                    .iter()
                    .zip(&untabled)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(max_err < 1e-5, "n {n}, seed {seed}: max_err={max_err}");
            }
        }
        let mut out = [0f32; 0];
        imdct_half(&[], &mut out, 1.0);
    }

    /// The cached tables are the ones the sizes ask for.
    #[test]
    fn cached_rotations_match_their_sizes() {
        for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
            let fresh = Rotations::new(n);
            assert_eq!((&r.pre_re, &r.pre_im), (&fresh.pre_re, &fresh.pre_im));
            assert_eq!((&r.post_re, &r.post_im), (&fresh.post_re, &fresh.post_im));
            assert_eq!(r.reversed, fresh.reversed);
            assert_eq!(
                (&r.twiddle_re, &r.twiddle_im),
                (&fresh.twiddle_re, &fresh.twiddle_im)
            );
            assert_eq!(r.pre_re.len(), n / 2);
            assert_eq!(r.twiddle_re.len(), n / 2 - 1);
            // The order is a permutation that undoes itself.
            for (i, &to) in r.reversed.iter().enumerate() {
                assert_eq!(r.reversed[to as usize] as usize, i);
            }
        }
    }

    /// Release benchmark of one inverse transform per subframe size, tabled
    /// against untabled:
    /// `cargo test --release -p larp-formats imdct_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn imdct_throughput() {
        for n in [128usize, 256, 512] {
            let inputs: Vec<Vec<f32>> = (0..64).map(|seed| noise(n, seed)).collect();
            let mut out = vec![0f32; n];
            let rounds = 20_000;
            let mut time = |f: fn(&[f32], &mut [f32], f32)| {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    for i in 0..rounds {
                        f(
                            std::hint::black_box(&inputs[i % inputs.len()]),
                            &mut out,
                            1.0,
                        );
                        std::hint::black_box(&out);
                    }
                    best = best.min(started.elapsed().as_secs_f64() * 1e9 / rounds as f64);
                }
                best
            };
            let before = time(imdct_half_untabled);
            let after = time(imdct_half);
            println!(
                "n {n}: untabled {before:.0} ns, tabled {after:.0} ns, {:.1}x",
                before / after
            );
        }
    }

    /// Every 2-level O(1) VLC table gives the exact same symbol and bit length
    /// as prefix binary search on every code boundary and across random inputs.
    #[test]
    fn vlc_tables_match_prefix_binary_search() {
        let c = codes();
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let mut verify = |codes: &[(u32, u8, i32)], read_fn: &dyn Fn(&mut Bits) -> i32| {
            let mut probes = Vec::with_capacity(codes.len() * 3 + 4096);
            for &(code, _, _) in codes {
                probes.push(code.wrapping_sub(1));
                probes.push(code);
                probes.push(code.wrapping_add(1));
            }
            for _ in 0..4096 {
                probes.push(noise.next() as u32);
            }
            for v in probes {
                let i = codes.partition_point(|entry| entry.0 <= v) - 1;
                let (_, exp_len, exp_sym) = codes[i];
                let data = v.to_be_bytes();
                let mut bits = Bits::new(&data, 32);
                let got_sym = read_fn(&mut bits);
                assert_eq!((got_sym, bits.consumed()), (exp_sym, exp_len as usize), "v={v:#010x}");
            }
        };
        verify(&c.scale.codes, &|b| c.scale.read(b));
        verify(&c.scale_rl.codes, &|b| c.scale_rl.read(b));
        verify(&c.coef[0].codes, &|b| c.coef[0].read(b));
        verify(&c.coef[1].codes, &|b| c.coef[1].read(b));
        verify(&c.vec4.codes, &|b| c.vec4.read(b));
        verify(&c.vec2.codes, &|b| c.vec2.read(b));
        verify(&c.vec1.codes, &|b| c.vec1.read(b));
        // Verify 11-bit packed `CoefVlc` matches `Vlc` across every boundary + random probes.
        for tab in 0..2 {
            let ref_vlc = &c.coef[tab];
            let fast_vlc = &c.coef_rl[tab];
            for &(code, _, _) in &ref_vlc.codes {
                for v in [code.wrapping_sub(1), code, code.wrapping_add(1)] {
                    for sign_bit in [0u8, 1u8] {
                        let mut data = [0u8; 8];
                        data[..4].copy_from_slice(&v.to_be_bytes());
                        let mut b_ref = Bits::new(&data, 64);
                        let sym = ref_vlc.read(&mut b_ref) as u32;
                        let ref_len = b_ref.consumed();
                        if sym > 1 {
                            set_bits(&mut data, ref_len, 1, u32::from(sign_bit));
                        }
                        let mut b_fast = Bits::new(&data, 64);
                        let (e, w) = fast_vlc.read_packed(&mut b_fast);
                        let lo16 = e & 0xffff;
                        if sym <= 1 {
                            assert_eq!((lo16, b_fast.consumed()), (sym, ref_len));
                        } else {
                            let consume = e >> 24;
                            let sign_mask = ((!(w << (consume - 1)) >> 32) as u32) & 0x8000_0000;
                            let exp_run = sym >> 8;
                            let exp_lv = ((sym & 0xff) >> 1) as f32;
                            let exp_sign = if sign_bit == 0 { 0x8000_0000 } else { 0 };
                            assert_eq!(b_fast.consumed(), ref_len + 1);
                            assert_eq!((e >> 16) & 0xff, exp_run);
                            assert_eq!((lo16 << 16) | sign_mask, exp_lv.to_bits() | exp_sign);
                        }
                    }
                }
            }
        }
        // Verify `write_mono_i16` matches scalar `to_i16` bit-for-bit across clamping & ties-even.
        let mono_in: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| ((i as f32 - 256.0) / 200.0) + if i % 7 == 0 { 0.5 / 32768.0 } else { 0.0 })
            .collect();
        let mut mono_out = vec![0i16; FRAME_SAMPLES];
        write_mono_i16(&mono_in, &mut mono_out);
        for (i, (&s, &got)) in mono_in.iter().zip(&mono_out).enumerate() {
            assert_eq!(got, to_i16(s), "mono sample {i} ({s})");
        }
    }

    /// A valid 512-sample stereo frame exercising the tile header, scale
    /// factors, vec4 and coefficient codes, the stereo transform and the
    /// IMDCT: the decoder for it, the frame and its bits.
    fn stereo_frame() -> (Decoder, Vec<u8>, usize) {
        let c = codes();
        let mut frame = vec![0u8; 512];
        let mut bw = 0usize;
        let put_at = |buf: &mut [u8], pos: &mut usize, bits: u32, n: u32| {
            set_bits(buf, *pos, n, bits);
            *pos += n as usize;
        };
        put_at(&mut frame, &mut bw, 0, LENGTH_BITS);
        put_at(&mut frame, &mut bw, 1, 1); // fixed
        put_at(&mut frame, &mut bw, 0, 1); // 512
        put_at(&mut frame, &mut bw, 0, 1); // post_proc_transform=false
        put_at(&mut frame, &mut bw, 0, 8); // drc
        put_at(&mut frame, &mut bw, 0, 1); // trim
        put_at(&mut frame, &mut bw, 0, 1); // ext fill
        put_at(&mut frame, &mut bw, 0, 1); // reserved
        put_at(&mut frame, &mut bw, 0, 1); // chan_xform outer
        put_at(&mut frame, &mut bw, 0, 1); // transform=true
        put_at(&mut frame, &mut bw, 1, 1); // transform_band all true
        put_at(&mut frame, &mut bw, 1, 1); // ch0 transmit_coefs
        put_at(&mut frame, &mut bw, 1, 1); // ch1 transmit_coefs
        put_at(&mut frame, &mut bw, 1, 1); // transmit_num_vec_coeffs=true
        put_at(&mut frame, &mut bw, 16, 8); // ch0 num_vec_coeffs = 64
        put_at(&mut frame, &mut bw, 16, 8); // ch1 num_vec_coeffs = 64
        put_at(&mut frame, &mut bw, 0, 6); // quant_step delta=0
        put_at(&mut frame, &mut bw, 0, 3); // modifier_len=0
        put_at(&mut frame, &mut bw, 0, 1); // ch0 mod=false
        put_at(&mut frame, &mut bw, 0, 1); // ch1 mod=false
        let decoder = Decoder::new(2, 48_000);
        let bands = decoder.sfb.num_sfb[0];
        // Scale factors: 2 channels x `bands` bands, code 1 is delta=0.
        put_at(&mut frame, &mut bw, 0, 2); // ch0 sf step=1
        put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
        put_at(&mut frame, &mut bw, 0, 2); // ch1 sf step=1
        put_at(&mut frame, &mut bw, 0xffff_ffff, bands as u32);
        let &(c0_end, c0_end_len, _) = c.coef[0].codes.iter().find(|c| c.2 == 1).unwrap();
        let &(c0_nz, c0_nz_len, _) = c.coef[0].codes.iter().find(|c| c.2 > 1).unwrap();
        let &(v4_nz, v4_nz_len, v4_sym) = c.vec4.codes.iter().find(|c| c.2 > 0).unwrap();
        let nz_v4: u32 = [0, 4, 8, 12].into_iter().filter(|sh| (v4_sym >> sh) & 0xf != 0).count() as u32;
        for _ in 0..2 {
            put_at(&mut frame, &mut bw, 0, 1); // table=0
            for _ in 0..16 {
                put_at(&mut frame, &mut bw, v4_nz >> (32 - v4_nz_len), v4_nz_len as u32);
                put_at(&mut frame, &mut bw, 0xA & ((1 << nz_v4) - 1), nz_v4);
            }
            for _ in 0..16 {
                put_at(&mut frame, &mut bw, c0_nz >> (32 - c0_nz_len), c0_nz_len as u32);
                put_at(&mut frame, &mut bw, 1, 1);
            }
            put_at(&mut frame, &mut bw, c0_end >> (32 - c0_end_len), c0_end_len as u32);
        }
        let total_bits = bw + 8;
        set_bits(&mut frame, 0, LENGTH_BITS, total_bits as u32);
        (decoder, frame, total_bits)
    }

    /// What a hand-built stereo frame decodes to, pinned in source: the
    /// other decode tests check sizes and that noise does not panic, so a
    /// wrong scale, quantiser step or stereo transform still passed them.
    /// The second decode of the frame is a whole one (the first overlaps
    /// silence). Its channels are compared by their energy and a few
    /// samples, with room for float rounding.
    #[test]
    fn a_stereo_frame_decodes_to_its_pinned_samples() {
        let (mut decoder, frame, bits) = stereo_frame();
        let mut pcm = Vec::new();
        decoder.decode(&frame, bits, &mut pcm).unwrap();
        pcm.clear();
        decoder.decode(&frame, bits, &mut pcm).unwrap();
        assert_eq!(pcm.len(), FRAME_SAMPLES * 2);
        let energy = |ch: usize| pcm.iter().skip(ch).step_by(2).map(|&s| i64::from(s).pow(2)).sum::<i64>();
        // The two channels carry the same coefficients: the stereo transform
        // (`(l - r, l + r)`) leaves the first silent and doubles the second.
        assert_eq!(energy(0), 0);
        let (got, want) = (energy(1), 1_250_019_378i64);
        assert!((got - want).abs() <= want / 1000, "energy {got}, pinned {want}");
        for (i, want) in [(0, -5), (1, 9), (64, -10), (255, 1645), (256, 3816), (511, 12)] {
            let got = pcm[2 * i + 1];
            assert!((i32::from(got) - want).abs() <= 2, "sample {i}: {got}, pinned {want}");
        }
    }

    /// Baseline/comparison benchmark for XMA frame extraction, VLC lookups,
    /// and valid stereo frame decoding:
    /// `cargo test --release -p larp-formats xma_throughput -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn xma_throughput() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let (stream, written) = noise_stream(&mut noise, 64, 0);
        let first_at = HEADER_BITS + packet(&stream, 0).unwrap().first_frame_bit as usize;
        let rounds = 400;
        let mut best_walk = f64::MAX;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                let mut at = Some(first_at);
                let mut n = 0;
                while let Some(frame) = at.and_then(|bit| read_frame(&stream, bit)) {
                    std::hint::black_box(frame.data.len());
                    n += 1;
                    at = frame.next;
                }
                assert_eq!(n, written);
            }
            best_walk = best_walk.min(started.elapsed().as_secs_f64() * 1e9 / (rounds * written) as f64);
        }

        // VLC hot loop benchmark over pseudo-random 32-bit prefixes across all 7 tables.
        let c = codes();
        let vlc_buf = noise.bytes(4096, 0);
        let vlc_iters = 50_000;
        let mut best_vlc = f64::MAX;
        for _ in 0..5 {
            let mut sum = 0i64;
            let started = std::time::Instant::now();
            for step in 0..vlc_iters {
                let mut b = Bits::new_at(
                    &vlc_buf,
                    (step * 17) % ((vlc_buf.len() - 8) * 8),
                    vlc_buf.len() * 8,
                );
                sum = sum.wrapping_add(i64::from(c.scale.read(&mut b)));
                sum = sum.wrapping_add(i64::from(c.scale_rl.read(&mut b)));
                sum = sum.wrapping_add(i64::from(c.coef[0].read(&mut b)));
                sum = sum.wrapping_add(i64::from(c.coef[1].read(&mut b)));
                sum = sum.wrapping_add(i64::from(c.vec4.read(&mut b)));
                sum = sum.wrapping_add(i64::from(c.vec2.read(&mut b)));
                sum = sum.wrapping_add(i64::from(c.vec1.read(&mut b)));
            }
            std::hint::black_box(sum);
            best_vlc = best_vlc.min(started.elapsed().as_secs_f64() * 1e9 / (vlc_iters * 7) as f64);
        }

        let (mut decoder, frame, total_bits) = stereo_frame();
        let mut pcm = Vec::with_capacity(FRAME_SAMPLES * 2);
        decoder.decode(&frame, total_bits, &mut pcm).unwrap();

        let decode_rounds = 10_000;
        let mut best_dec = f64::MAX;
        for _ in 0..5 {
            let started = std::time::Instant::now();
            for _ in 0..decode_rounds {
                pcm.clear();
                let _ = decoder.decode(std::hint::black_box(&frame), total_bits, &mut pcm);
                std::hint::black_box(&pcm);
            }
            best_dec = best_dec.min(started.elapsed().as_secs_f64() * 1e9 / decode_rounds as f64);
        }
        println!("xma: read_frame {best_walk:.1} ns/frame | vlc {best_vlc:.2} ns/sym | decode {best_dec:.0} ns/frame");
    }

    /// Windowed MDCT blocks of a signal, put back together the way the
    /// decoder does (half IMDCT, then window and overlap), give the signal.
    #[test]
    fn imdct_and_window_reconstruct_a_signal() {
        let n = 256;
        let signal: Vec<f32> = (0..n * 6).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        // The 2n-sample sine window; its rising half is `sine_window(n)`.
        let window = |i: usize| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin();
        let mut out = vec![0f32; n * 7];
        for block in 0..5 {
            let base = block * n;
            let coeffs: Vec<f32> = (0..n)
                .map(|k| {
                    (0..2 * n)
                        .map(|i| {
                            let t = i as f64 + 0.5 + n as f64 / 2.0;
                            // FFmpeg's forward MDCT pairs with its inverse
                            // by sign.
                            -signal[base + i] as f64
                                * window(i)
                                * (std::f64::consts::PI / n as f64 * t * (k as f64 + 0.5)).cos()
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            // The half output is the middle of the 2n window.
            let at = base + n / 2;
            imdct_half(&coeffs, &mut out[at..at + n], 2.0 / n as f32);
            if block > 0 {
                window_overlap(&mut out[at - n / 2..at + n / 2], &Window::new(n));
            }
        }
        for i in n..5 * n {
            assert!((out[i] - signal[i]).abs() < 1e-3, "{i}: {} vs {}", out[i], signal[i]);
        }
    }

    #[test]
    fn packet_rejects_out_of_range_indices_and_partial_headers() {
        assert!(packet(&[0; 4], usize::MAX / PACKET_BYTES + 1).is_none());
        assert!(packet(&[0; 3], 0).is_none());
    }

    #[test]
    fn payload_bytes_match_bit_reads_at_packet_edges() {
        let mut data: Vec<u8> = (0..3 * PACKET_BYTES).map(|i| (i * 37 + 11) as u8).collect();
        data[..4].copy_from_slice(&1u32.to_be_bytes()); // packet 1 belongs to another stream
        data[PACKET_BYTES..2 * PACKET_BYTES].fill(0xee);
        for edge in [HEADER_BITS + 8, PACKET_BITS, 3 * PACKET_BITS] {
            for pos in edge - 8..=edge {
                let mut bytes = Cursor { data: &data, pos, seam: NO_SEAM };
                let mut bits = Cursor { data: &data, pos, seam: NO_SEAM };
                let expected = bits.bits(8).map(|v| v as u8);
                assert_eq!(bytes.byte(), expected, "bit {pos}");
                if expected.is_some() {
                    assert_eq!(bytes.pos, bits.pos);
                }
            }
        }
    }

    #[test]
    fn packet_headers_and_frame_walk() {
        // Two packets: frame A (100 bits) and B (16300 bits, crossing into
        // packet 1 by 48 bits), then C (60 bits) in packet 1; the rest is
        // padding.
        let mut data = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let bits = [(0, header(2, 0), 32), (PACKET_BITS, header(1, 48), 32)];
        let put = |data: &mut Vec<u8>, at: usize, value: u32, width: u32| {
            for i in 0..width as usize {
                let bit = (value >> (width as usize - 1 - i)) & 1;
                let p = at + i;
                data[p / 8] = (data[p / 8] & !(1 << (7 - p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for &(at, v, w) in &bits {
            put(&mut data, at, v, w);
        }
        put(&mut data, 32, 100, 15);
        put(&mut data, 132, 16300, 15);
        let c_start = PACKET_BITS + 32 + 48;
        put(&mut data, c_start, 60, 15);
        let a = read_frame(&data, 32).unwrap();
        assert_eq!((a.bits, a.next), (100, Some(132)));
        let b = read_frame(&data, 132).unwrap();
        assert_eq!((b.bits, b.next), (16300, Some(c_start)));
        // Its last bits come from after packet 1's header.
        assert_eq!(b.data.len(), 16300usize.div_ceil(8));
        assert_eq!(b.data.last(), Some(&0xf0)); // unused bits stay zero
        let c = read_frame(&data, c_start).unwrap();
        assert_eq!(c.bits, 60);
        // C was packet 1's only frame: the next would be in packet 2.
        assert_eq!(c.next, None);
    }

    /// Deterministic noise: xorshift64, as in BCPack's noise test.
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// A number below `n`.
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        /// `len` bytes of even noise, or of mostly zeros (`density` 1) or
        /// mostly ones (2), which take other paths through a frame.
        fn bytes(&mut self, len: usize, density: usize) -> Vec<u8> {
            (0..len)
                .map(|_| {
                    let r = self.next();
                    let (a, b, c) = (r as u8, (r >> 8) as u8, (r >> 16) as u8);
                    match density {
                        0 => a,
                        1 => a & b & c,
                        _ => a | b | c,
                    }
                })
                .collect()
        }
    }

    /// Writes `value` as `n` bits, MSB first, at bit `pos`, over what is there.
    fn set_bits(data: &mut [u8], pos: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            let (p, bit) = (pos + i, (value >> (n as usize - 1 - i)) & 1);
            data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
        }
    }

    /// `packets` packets of one stream: back-to-back frames of noise after
    /// their length fields, 300 to 4299 bits long (so every packet but the
    /// last has a frame start, and at most 55 do), then padding of ones.
    /// The headers count the frames that begin in each packet. Also gives
    /// the number of frames.
    fn noise_stream(noise: &mut Noise, packets: usize, density: usize) -> (Vec<u8>, usize) {
        const PAYLOAD: usize = PACKET_BITS - HEADER_BITS;
        let mut data = noise.bytes(packets * PACKET_BYTES, density);
        // Where payload bit `q` of the stream is in the buffer.
        let at = |q: usize| q / PAYLOAD * PACKET_BITS + HEADER_BITS + q % PAYLOAD;
        let mut headers = vec![(0u32, 0u32); packets];
        let (mut q, mut frames) = (0, 0);
        loop {
            let len = 300 + noise.below(4000);
            if q + len > packets * PAYLOAD {
                break;
            }
            let header = &mut headers[q / PAYLOAD];
            if header.0 == 0 {
                header.1 = (q % PAYLOAD) as u32;
            }
            header.0 += 1;
            for i in 0..LENGTH_BITS {
                let bit = (len >> (LENGTH_BITS - 1 - i)) as u32 & 1;
                set_bits(&mut data, at(q + i as usize), 1, bit);
            }
            q += len;
            frames += 1;
        }
        for padding in q..packets * PAYLOAD {
            set_bits(&mut data, at(padding), 1, 1);
        }
        for (p, &(count, first)) in headers.iter().enumerate() {
            set_bits(&mut data, p * PACKET_BITS, 32, count << 26 | first << 11);
        }
        (data, frames)
    }

    /// Packets of noise, streams of frames of noise, and such streams with
    /// headers and bits damaged: walking the frames from the first packet
    /// and decoding each, mono and stereo, gives a frame of samples per
    /// frame and ends within the frames the buffer can hold (each is over
    /// 15 bits and the walk only moves on).
    #[test]
    fn noise_packets_walk_and_decode() {
        let mut noise = Noise(0x2545_f491_4f6c_dd1d);
        for round in 0..60 {
            let packets = 1 + round % 4;
            let density = [0, 0, 1, 2][round / 3 % 4];
            let (mut data, written) = match round % 3 {
                0 => (noise.bytes(packets * PACKET_BYTES, density), 0),
                _ => noise_stream(&mut noise, packets, density),
            };
            if round % 3 == 2 {
                for _ in 0..1 + noise.below(3) {
                    let p = noise.below(packets);
                    set_bits(&mut data, p * PACKET_BITS, 32, noise.next() as u32);
                }
                for _ in 0..noise.below(16) {
                    let bit = noise.below(data.len() * 8);
                    data[bit / 8] ^= 0x80 >> (bit % 8);
                }
            }
            let budget = data.len() * 8 / 16;
            for channels in [1, 2] {
                let mut decoder = Decoder::new(channels, 48_000);
                let per_frame = FRAME_SAMPLES * channels;
                let (mut pcm, mut frames) = (Vec::new(), 0);
                let mut at = packet(&data, 0).map(|p| HEADER_BITS + p.first_frame_bit as usize);
                while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                    frames += 1;
                    let moves_on = frame.next.is_none_or(|next| next > frame.start);
                    assert!(frames <= budget && moves_on, "round {round}");
                    let _ = decoder.decode(&frame.data, frame.bits, &mut pcm);
                    assert_eq!(pcm.len(), frames * per_frame, "round {round}");
                    at = frame.next;
                }
                if round % 3 == 1 {
                    // A clean stream: every frame is walked.
                    assert_eq!(frames, written, "round {round}");
                }
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), frames * per_frame + per_frame / 2);
            }
        }
    }

    /// Frames of noise, mono and stereo at each sample rate, with bit
    /// counts up to the end of the data: every decode gives one frame of
    /// samples, whether the frame decodes or not.
    #[test]
    fn noise_frames_decode_to_a_frame_of_samples() {
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        for channels in [1, 2] {
            for rate in [24_000, 32_000, 44_100, 48_000] {
                let mut decoder = Decoder::new(channels, rate);
                let mut pcm = Vec::new();
                for round in 0..48 {
                    let data = noise.bytes(round * 89 % 4096, [0, 0, 1, 2][round % 4]);
                    let bits = match round % 2 {
                        0 => data.len() * 8,
                        _ => noise.below(data.len() * 8 + 1),
                    };
                    pcm.clear();
                    let _ = decoder.decode(&data, bits, &mut pcm);
                    assert_eq!(
                        pcm.len(),
                        FRAME_SAMPLES * channels,
                        "{channels} channels, {rate} Hz, round {round}"
                    );
                    if round % 16 == 15 {
                        decoder.reset();
                    }
                }
                pcm.clear();
                decoder.flush(&mut pcm);
                assert_eq!(pcm.len(), FRAME_SAMPLES / 2 * channels);
            }
        }
    }

    /// Bit counts past the end of a frame's data, up to `usize::MAX`: the
    /// decoding ends, with a frame of samples. A stereo tile header that ran
    /// out of data used to loop on the zeros past it for good (found by
    /// this test).
    #[test]
    fn noise_frames_with_bit_counts_past_the_data() {
        let mut noise = Noise(0xd1b5_4a32_d192_ed03);
        for channels in [1, 2] {
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            for round in 0..48 {
                let len = [0, 1, 2, 3, 5, 8, 40, 300][round % 8];
                let data = noise.bytes(len, [0, 0, 1, 2][round / 8 % 4]);
                let bits = match round % 3 {
                    0 => data.len() * 8 + 1 + noise.below(1 << 16),
                    1 => usize::MAX / 2 + noise.below(1 << 20),
                    _ => usize::MAX,
                };
                pcm.clear();
                let _ = decoder.decode(&data, bits, &mut pcm);
                assert_eq!(
                    pcm.len(),
                    FRAME_SAMPLES * channels,
                    "{channels} channels, round {round}"
                );
            }
        }
    }

    /// `read_frame` from any bit of a buffer of noise and past it, and
    /// `packet` at any index: a frame read stays inside its limits.
    #[test]
    fn noise_offsets_read_a_frame_or_nothing() {
        let mut noise = Noise(0x6a09_e667_f3bc_c908);
        for round in 0..24 {
            let packets = 1 + round % 3;
            let data = noise.bytes(packets * PACKET_BYTES, [0, 0, 1, 2][round % 4]);
            let all = data.len() * 8;
            let edges = [
                0,
                1,
                HEADER_BITS - 1,
                HEADER_BITS,
                PACKET_BITS - LENGTH_BITS as usize,
                PACKET_BITS - 1,
                PACKET_BITS,
                all - 1,
                all,
                all + 1,
                usize::MAX / 2,
                usize::MAX - PACKET_BITS + 1,
                usize::MAX,
            ];
            let mut starts = edges.to_vec();
            starts.extend((0..32).map(|_| noise.below(all)));
            for start in starts {
                if let Some(frame) = read_frame(&data, start) {
                    let lengths = LENGTH_BITS as usize + 1..0x7fff;
                    assert!(lengths.contains(&frame.bits), "start {start}");
                    assert_eq!(frame.data.len(), frame.bits.div_ceil(8));
                    if let Some(next) = frame.next {
                        assert!(next > start && next / 8 < data.len(), "start {start}");
                    }
                }
            }
            let far = usize::MAX / PACKET_BYTES;
            for index in [0, packets - 1, packets, far, usize::MAX] {
                assert_eq!(packet(&data, index).is_some(), index < packets, "{index}");
            }
        }
    }

    /// Walks and decodes saved input buffers (`LARP_XMA_STREAMS=<dir>` of
    /// `*.xma` files with their `*.ctx` context words, made outside the
    /// repository): the frames walked from the first packet must be the
    /// frames the packet headers count, and every frame must decode.
    #[test]
    #[ignore = "needs streams outside the repository"]
    fn walks_saved_streams() {
        let dir = std::env::var("LARP_XMA_STREAMS").unwrap();
        let mut bad = 0;
        let mut streams = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "xma") {
                continue;
            }
            streams += 1;
            let data = std::fs::read(&path).unwrap();
            let counted: u32 = (0..data.len() / PACKET_BYTES)
                .map(|i| packet(&data, i).unwrap().frames)
                .sum();
            // Context word 1: sample rate in bits 27-28, stereo in bit 29.
            let ctx = std::fs::read(path.with_extension("ctx")).unwrap();
            let word = u32::from_le_bytes(ctx[4..8].try_into().unwrap());
            let rate = [24_000, 32_000, 44_100, 48_000][(word >> 27 & 3) as usize];
            let mut decoder = Decoder::new(1 + (word >> 29 & 1) as usize, rate);
            let (mut walked, mut errors, mut peak, mut pcm) = (0, 0, 0i16, Vec::new());
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                pcm.clear();
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as u32;
                peak = pcm.iter().fold(peak, |p, s| p.max(s.saturating_abs()));
                walked += 1;
                at = frame.next;
            }
            println!(
                "{}: {} packets, {counted} frames counted, {walked} walked, {errors} bad, peak {peak}",
                path.display(),
                data.len() / PACKET_BYTES
            );
            bad += u32::from(walked != counted || errors > 0);
        }
        assert!(streams > 0, "LARP_XMA_STREAMS contains no .xma files");
        assert_eq!(bad, 0);
    }

    /// Decodes a stream's packets and compares with a reference decode of
    /// the same file (16-bit PCM): `LARP_XMA_REFERENCE=<dir>` holding
    /// `mono.xmadata`/`mono.ref` and `stereo.xmadata`/`stereo.ref` (made
    /// outside the repository).
    #[test]
    #[ignore = "needs reference files outside the repository"]
    fn matches_a_reference_decoder() {
        let dir = std::path::PathBuf::from(std::env::var("LARP_XMA_REFERENCE").unwrap());
        for (name, channels) in [("mono", 1), ("stereo", 2)] {
            let data = std::fs::read(dir.join(format!("{name}.xmadata"))).unwrap();
            let reference: Vec<i16> = std::fs::read(dir.join(format!("{name}.ref")))
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i16::from_le_bytes(b))
                .collect();
            let mut decoder = Decoder::new(channels, 48_000);
            let mut pcm = Vec::new();
            let mut at = Some(HEADER_BITS + packet(&data, 0).unwrap().first_frame_bit as usize);
            let mut errors = 0;
            while let Some(frame) = at.and_then(|bit| read_frame(&data, bit)) {
                errors += decoder.decode(&frame.data, frame.bits, &mut pcm).is_err() as usize;
                at = frame.next;
            }
            // Find the decoder delay, then measure the error.
            let best = (0..2048 / channels)
                .map(|d| {
                    let n = reference.len().min(pcm.len() - d * channels);
                    let e: f64 = (0..n)
                        .map(|i| (pcm[d * channels + i] as f64 - reference[i] as f64).powi(2))
                        .sum();
                    (e, d, n)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap();
            let signal: f64 = reference.iter().map(|&s| (s as f64).powi(2)).sum();
            let snr = 10.0 * (signal / best.0.max(1.0)).log10();
            println!(
                "{name}: {} samples, {errors} bad frames, delay {} samples, SNR {snr:.1} dB",
                pcm.len() / channels,
                best.1
            );
            assert!(errors == 0 && snr > 40.0);
        }
    }

    #[test]
    fn split_frame_reassembles_across_buffer_seam_and_rejects_mismatched_next_buffer() {
        let mut joined = vec![0xffu8; 2 * PACKET_BYTES];
        let header = |frames: u32, first: u32| (frames << 26) | (first << 11);
        let put = |buf: &mut [u8], pos: usize, n: u32, value: u32| {
            for i in 0..n as usize {
                let bit = (value >> (n as usize - 1 - i)) & 1;
                let byte = &mut buf[(pos + i) / 8];
                let mask = 1u8 << (7 - (pos + i) % 8);
                if bit == 1 {
                    *byte |= mask;
                } else {
                    *byte &= !mask;
                }
            }
        };
        // Packet 0 has 1 frame starting near the end, spilling 48 bits into packet 1.
        let start = PACKET_BITS - 40;
        let frame_bits = 40 + 48;
        put(&mut joined, 0, 32, header(1, (start - HEADER_BITS) as u32));
        put(&mut joined, start, LENGTH_BITS, frame_bits as u32);
        put(&mut joined, PACKET_BITS, 32, header(1, 48));
        put(&mut joined, PACKET_BITS + HEADER_BITS + 48, LENGTH_BITS, 100);

        assert!(crosses_end(&joined[..PACKET_BYTES], start));
        let frame = read_frame_across(&joined, start, 1).expect("valid seam continuation");
        assert_eq!(frame.bits, frame_bits);
        assert_eq!(frame.next, Some(PACKET_BITS + HEADER_BITS + 48));

        // Wrong first_frame_bit in next buffer must be rejected.
        let mut bad = joined.clone();
        put(&mut bad, PACKET_BITS, 32, header(1, 32));
        assert_eq!(read_frame_across(&bad, start, 1).unwrap_err(), Across::Other);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn imdct_avx2_f32_matches_f64_reference() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        for n in [128usize, 256, 512] {
            let m = n / 2;
            let rot = Rotations::new(n);
            let input: Vec<f32> = (0..n)
                .map(|i| (((i * 73 + 19) % 199) as f32 - 99.0) / 100.0)
                .collect();
            let scale = 0.37f32;
            let mut out_f64 = vec![0f32; n];
            let mut out_f32 = vec![0f32; n];
            let mut re64 = vec![0f64; m];
            let mut im64 = vec![0f64; m];
            // SAFETY: AVX is guaranteed whenever AVX2 is present.
            unsafe { imdct_half_avx(&input, &mut out_f64, scale, &rot, &mut re64, &mut im64) };
            let mut scratch32 = vec![0f32; 4 * m];
            // SAFETY: AVX2+FMA checked above; `scratch32` holds `4 * m` f32s.
            unsafe { imdct_half_avx2_f32(&input, &mut out_f32, scale, &rot, scratch32.as_mut_ptr()) };
            let max_err = out_f64
                .iter()
                .zip(&out_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(max_err < 1e-4, "avx2 n={n}: max_err={max_err}");
            if std::arch::is_x86_feature_detected!("avx512f") {
                let mut out_512 = vec![0f32; n];
                // SAFETY: AVX-512F+FMA checked above; `scratch32` holds `4 * m` f32s.
                unsafe { imdct_half_avx512_f32(&input, &mut out_512, scale, &rot, scratch32.as_mut_ptr()) };
                let max_err_512 = out_f64
                    .iter()
                    .zip(&out_512)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(max_err_512 < 1e-4, "avx512 n={n}: max_err={max_err_512}");
            }
        }
    }

    fn quant_step_bits(offset: usize, step: i32, chunks: &[u32], trailing_bits: usize, decoy_ones: bool) -> (Vec<u8>, usize) {
        let total = offset + 6 + chunks.len() * 5 + trailing_bits;
        let byte_len = (total + 16).div_ceil(8);
        let mut data = vec![if decoy_ones { 0xffu8 } else { 0u8 }; byte_len];
        if decoy_ones {
            for p in 0..total {
                data[p / 8] &= !(0x80 >> (p % 8));
            }
        }
        let mut pos = offset;
        set_bits(&mut data, pos, 6, step as u32 & 0x3f);
        pos += 6;
        for &chunk in chunks {
            set_bits(&mut data, pos, 5, chunk & 0x1f);
            pos += 5;
        }
        (data, total)
    }

    #[test]
    fn quant_step_decodes_exact_five_bit_boundary_and_rejects_premature_eof() {
        for offset in [0usize, 3] {
            for (step, ext, want) in [
                (-32, 1u32, 57i32),
                (-32, 0, 58),
                (-32, 30, 28),
                (31, 5, 126),
                (31, 0, 121),
                (31, 30, 151),
            ] {
                let (data, end) = quant_step_bits(offset, step, &[ext], 0, true);
                let mut b = Bits::new_at(&data, offset, end);
                assert_eq!(decode_quant_step(&mut b), Ok(want), "offset={offset} step={step} ext={ext}");
                assert_eq!(b.consumed(), end);
                assert!(!b.overread());
            }
        }
        for step in [-32, 31] {
            for chunks in [&[][..], &[31][..], &[31, 31][..]] {
                for rem in 0..=4 {
                    let (data, end) = quant_step_bits(1, step, chunks, rem, true);
                    let mut b = Bits::new_at(&data, 1, end);
                    assert_eq!(decode_quant_step(&mut b), Err(Error("quant step")));
                }
            }
        }
        for (step, want) in [(-32, -11i32), (31, 190i32)] {
            let (data, end) = quant_step_bits(2, step, &[31, 31, 7], 0, true);
            let mut b = Bits::new_at(&data, 2, end);
            assert_eq!(decode_quant_step(&mut b), Ok(want));
        }
    }

    #[test]
    fn aligned_simd_buffers_and_bit_reservoir_edge_cases() {
        // Verify 64-byte alignment of `Channel` buffers, `Rotations` f32 tables, and `Window` tables.
        assert_eq!(std::mem::align_of::<Channel>(), 64);
        assert_eq!(std::mem::offset_of!(Channel, coeffs), 0);
        assert_eq!(std::mem::offset_of!(Channel, out), FRAME_SAMPLES * 4);
        let dec = Box::new(Decoder::new(2, 48_000));
        for ch in &dec.ch {
            assert_eq!((ch.coeffs.as_ptr() as usize) % 64, 0);
            assert_eq!((ch.out.as_ptr() as usize) % 64, 0);
        }
        for (r, n) in rotations().iter().zip([128usize, 256, 512]) {
            assert_eq!((r.pre_re_f32.as_ptr() as usize) % 64, 0);
            assert_eq!((r.pre_im_f32.as_ptr() as usize) % 64, 0);
            assert_eq!((r.post_re_f32.as_ptr() as usize) % 64, 0);
            assert_eq!((r.post_im_f32.as_ptr() as usize) % 64, 0);
            assert_eq!((r.twiddle_re_f32.as_ptr() as usize) % 64, 0);
            assert_eq!((r.twiddle_im_f32.as_ptr() as usize) % 64, 0);
            // Stage `s >= 16` starts at exact 64B boundary due to leading 0.0f32 pad.
            let mut s = 16usize;
            while s <= n / 4 {
                assert_eq!((unsafe { r.twiddle_re_f32.as_ptr().add(s) } as usize) % 64, 0);
                assert_eq!((unsafe { r.twiddle_im_f32.as_ptr().add(s) } as usize) % 64, 0);
                s <<= 1;
            }
        }
        for w in windows() {
            assert_eq!((w.w_left.as_ptr() as usize) % 64, 0);
            assert_eq!((w.w_right.as_ptr() as usize) % 64, 0);
            assert_eq!((w.w_right_rev.as_ptr() as usize) % 64, 0);
        }

        // Verify aligned 4B-load `Bits` bit-exact across all base alignments (0..4), bit offsets,
        // short tail buffers, `skip`, `bit`, `read(0..=31)`, and overread zero-padding.
        let mut backing = vec![0u8; 71];
        let mut rng = Noise(0x1234_5678_9abc_def0);
        for b in &mut backing {
            *b = (rng.next() & 0xff) as u8;
        }
        let ref_bits = |slice: &[u8], pos: usize, n: u32| -> u32 {
            let mut out = 0u32;
            for k in 0..n as usize {
                let p = pos + k;
                let bit = slice.get(p >> 3).map_or(0, |&b| (b >> (7 - (p & 7))) & 1);
                out = (out << 1) | u32::from(bit);
            }
            out
        };
        for base_off in 0..4usize {
            for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 13, 64] {
                let slice = &backing[base_off..base_off + len];
                let total = len * 8;
                for start in [0usize, 1, 3, 7, 8, 13, 31, total.saturating_sub(3), total] {
                    if start > total + 16 {
                        continue;
                    }
                    let mut b = Bits::new_at(slice, start, total);
                    let mut pos = start;
                    for &step in &[1u32, 0, 5, 13, 31, 7, 1, 16, 22, 8] {
                        let got = if step == 1 { u32::from(b.bit()) } else { b.read(step) };
                        let want = ref_bits(slice, pos, step);
                        assert_eq!(got, want, "base={base_off} len={len} start={start} pos={pos} step={step}");
                        pos += step as usize;
                        assert_eq!(b.consumed(), pos);
                        assert_eq!(b.overread(), pos > total);
                    }
                    // Exercise both in-reservoir and slow-path skips.
                    for &sk in &[0usize, 3, 19, 64, 127] {
                        b.skip(sk);
                        pos += sk;
                        assert_eq!(b.consumed(), pos);
                        assert_eq!(b.read(9), ref_bits(slice, pos, 9));
                        pos += 9;
                    }
                }
            }
        }
    }
}
