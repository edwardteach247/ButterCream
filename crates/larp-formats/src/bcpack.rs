//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them. Decode only; BC2 is left out (no
//! title data uses it).
//!
//! A packed stream has no header. It is 12 or 16 interleaved rANS *lanes*;
//! each lane is a run of fragments (header byte, length, payload) coded with
//! one of 128 static models, and a fixed schedule decides which lane takes
//! the next input byte. The lanes' symbols form one record per block: two
//! back references (to one of the last 256 blocks, or to a per-format
//! dictionary that stands in for blocks -1 to -255) and the residuals of the
//! endpoints and indices against them. The models, the index rank tables,
//! the BC7 control codes and the dictionaries are constants of the format,
//! kept in `bcpack-tables.bin` beside this file ([`Tables::builtin`]).

use std::fmt;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod bc7_fast;
mod fast;
pub mod old;
#[cfg(target_arch = "x86_64")]
mod simd_pack;
#[cfg(test)]
mod synth;
#[cfg(target_arch = "x86_64")]
mod wide;

pub use fast::{Pool, unpack, unpack_in};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BCPack: {}", self.0)
    }
}

impl std::error::Error for Error {}

const MODELS: usize = 128;
const BUCKETS: usize = 9;
const HISTORY: usize = 256;
const DICTIONARY: usize = 255;
/// rANS: decode while the state is above this, read while below.
const LOW: u32 = 1 << 24;
/// Input bytes per schedule round.
const ROUND_BYTES: usize = 8;
/// Rounds in a row with nothing read, delivered or begun, past which the
/// lanes are taken as stuck: the stream ends early or is corrupt.
const IDLE_ROUNDS: u32 = 64;

/// The tables larp ships with (see [`Tables::parse`]).
const BUILTIN: &[u8] = include_bytes!("bcpack-tables.bin");

/// What decides [`decode`]'s output: its source and its tables. The
/// storage module's store of decoded results is valid only for the decoder
/// that filled it, and is emptied when either changes.
pub const IDENTITY: [&[u8]; 2] = [include_bytes!("bcpack.rs"), BUILTIN];

/// What decides [`unpack`]'s output: [`IDENTITY`] and the fast path's own
/// sources. It writes what [`decode`] writes, but a store filled by one is
/// not taken as the other's, so that turning the fast path off also stops
/// serving what it decoded.
pub const FAST_IDENTITY: [&[u8]; 7] = [
    include_bytes!("bcpack.rs"),
    BUILTIN,
    include_bytes!("bcpack/fast.rs"),
    include_bytes!("bcpack/wide.rs"),
    include_bytes!("bcpack/avx2.rs"),
    include_bytes!("bcpack/simd_pack.rs"),
    include_bytes!("bcpack/bc7_fast.rs"),
];

/// Bytes of the table file (see [`Tables::parse`]).
pub const TABLES_SIZE: usize = MODELS * BUCKETS * 2
    + 256
    + 64
    + 256
    + 64
    + 64
    + 512 * 2
    + DICTIONARY * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

/// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values,
/// summed per element modulo the element's width.
#[derive(Clone, Copy, Default)]
struct Plain {
    ep: [u8; 8],
    ix: [u8; 32],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ep {
    /// Endpoint 0 R G B, then endpoints 1-3, left-aligned and biased.
    e: [[u16; 3]; 4],
}

#[derive(Clone, Copy, Default)]
struct Bc6Ix {
    mode: u8,
    ix: [i16; 16],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ep {
    ctrl: u16,
    /// Per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned.
    rows: [[u16; 8]; 3],
}

#[derive(Clone, Copy, Default)]
struct Bc7Ix {
    bits: [u8; 2],
    ix: [[i16; 16]; 2],
}

/// The format's constant tables.
pub struct Tables {
    freq: [[u32; BUCKETS]; MODELS],
    /// Each bucket's first slot; 65536 past the model's last, and one more
    /// 65536 at the end so a bucket always has a next start.
    start: [[u32; BUCKETS + 1]; MODELS],
    /// Per model, the bucket of the first slot of each 256-slot window: the
    /// search for a slot's bucket starts there and seldom moves on.
    bucket: Box<[[u8; 256]; MODELS]>,
    /// ceil(2^32 / freq): exact division for the offsets inside a bucket.
    recip: [[u64; BUCKETS]; MODELS],
    #[cfg(target_arch = "x86_64")]
    models: Box<[avx2::ModelTable; MODELS]>,
    rank1: [u8; 256],
    rank3a: [u8; 64],
    rank3c: [u8; 256],
    rank4: [u8; 64],
    rank5: [u8; 64],
    ctrl7: [u16; 512],
    bc1: Vec<Plain>,
    bc3: Vec<Plain>,
    bc4: Vec<Plain>,
    bc5: Vec<Plain>,
    bc6: Vec<(Bc6Ep, Bc6Ix)>,
    bc7: Vec<(Bc7Ep, Bc7Ix)>,
    #[cfg(target_arch = "x86_64")]
    packed_bc7: std::sync::OnceLock<(std::sync::Arc<Vec<bc7_fast::Control>>, Vec<bc7_fast::History>)>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let (head, rest) = self.0.split_at(N);
        self.0 = rest;
        head.try_into().unwrap_or([0; N])
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.bytes())
    }
}

impl Tables {
    /// The tables larp ships with.
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(BUILTIN)
    }

    /// Reads the table file: 128 x 9 u16 model frequencies (per bucket, the
    /// frequency of each of its symbols), the rank tables (BC1 256 B, BC3
    /// alpha 64 B and colour 256 B, BC4 64 B, BC5 64 B), 512 u16 BC7 control
    /// words, then 255 dictionary entries per format in format order: BC1
    /// 6 + 16 B, BC3 8 + 32 B, BC4 2 + 16 B, BC5 4 + 32 B, BC6H (u8 mode,
    /// 12 u16, u8 mode, 16 i16), BC7 (u16 control, 24 u16, 2 u8 index
    /// widths, 16 + 16 i16 indices). Little-endian, no padding. Every model
    /// must tile 65536.
    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        if bytes.len() != TABLES_SIZE {
            return Err(Error("table file has the wrong size"));
        }
        let mut r = Reader(bytes);
        let mut freq = [[0u32; BUCKETS]; MODELS];
        let mut start = [[0u32; BUCKETS + 1]; MODELS];
        let mut bucket = Box::new([[0u8; 256]; MODELS]);
        let mut recip = [[0u64; BUCKETS]; MODELS];
        for m in 0..MODELS {
            for f in &mut freq[m] {
                *f = u32::from(r.u16());
            }
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols.
            let used = m / 16 + 2;
            let mut at = 0u32;
            for b in 0..used {
                if freq[m][b] == 0 {
                    return Err(Error("a model has an empty bucket"));
                }
                start[m][b] = at;
                recip[m][b] = (1u64 << 32).div_ceil(u64::from(freq[m][b]));
                at += freq[m][b] << b.saturating_sub(1);
            }
            if at != 1 << 16 {
                return Err(Error("a model does not tile 65536"));
            }
            start[m][used..].fill(1 << 16);
            for (window, b) in bucket[m].iter_mut().enumerate() {
                let first = (window as u32) << 8;
                *b = start[m][1..].iter().filter(|&&s| s <= first).count() as u8;
            }
        }
        let rank1 = r.bytes();
        let rank3a = r.bytes();
        let rank3c = r.bytes();
        let rank4 = r.bytes();
        let rank5 = r.bytes();
        let mut ctrl7 = [0u16; 512];
        for c in &mut ctrl7 {
            *c = r.u16();
        }
        let mut plain = |ep: usize, ix: usize| {
            (0..DICTIONARY)
                .map(|_| {
                    let mut p = Plain::default();
                    for v in &mut p.ep[..ep] {
                        *v = r.u8();
                    }
                    for v in &mut p.ix[..ix] {
                        *v = r.u8();
                    }
                    p
                })
                .collect::<Vec<_>>()
        };
        let bc1 = plain(6, 16);
        let bc3 = plain(8, 32);
        let bc4 = plain(2, 16);
        let bc5 = plain(4, 32);
        let bc6 = (0..DICTIONARY)
            .map(|_| {
                // The endpoint entry's mode byte plays no part in decoding.
                r.u8();
                let mut ep = Bc6Ep::default();
                for v in ep.e.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc6Ix {
                    mode: r.u8(),
                    ..Default::default()
                };
                for v in &mut ix.ix {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        let bc7 = (0..DICTIONARY)
            .map(|_| {
                let mut ep = Bc7Ep {
                    ctrl: r.u16(),
                    ..Default::default()
                };
                for v in ep.rows.as_flattened_mut() {
                    *v = r.u16();
                }
                let mut ix = Bc7Ix {
                    bits: [r.u8(), r.u8()],
                    ..Default::default()
                };
                // 32 index words, as the format's reference decoder reads
                // them: the first (the widths again in every entry but the
                // first) is pixel 0 of set 0, so each stored index sits one
                // pixel late and the last lands in set 1, which has 0 bits in
                // every entry.
                for v in ix.ix.as_flattened_mut() {
                    *v = r.u16() as i16;
                }
                (ep, ix)
            })
            .collect();
        #[cfg(target_arch = "x86_64")]
        let models = avx2::models(&freq, &start);
        Ok(Tables {
            freq,
            start,
            bucket,
            recip,
            #[cfg(target_arch = "x86_64")]
            models,
            rank1,
            rank3a,
            rank3c,
            rank4,
            rank5,
            ctrl7,
            bc1,
            bc3,
            bc4,
            bc5,
            bc6,
            bc7,
            #[cfg(target_arch = "x86_64")]
            packed_bc7: std::sync::OnceLock::new(),
        })
    }
}

/// A BC number's block bytes, its lanes' symbol widths and its symbols per
/// lane; refused as [`decode`] refuses it (BC2 is left out).
fn layout(bc: u8) -> Result<(usize, &'static [u8], usize), Error> {
    let block = match bc {
        1 | 4 => 8,
        3 | 5 | 6 | 7 => 16,
        _ => return Err(Error("unsupported BC format")),
    };
    let (widths, per): (&'static [u8], usize) = match bc {
        1 => (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
        3 => (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
        4 => (&[7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 1),
        5 => (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
        6 => (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
        _ => (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
    };
    Ok((block, widths, per))
}

/// The bytes of the working buffer (one record per block) for a destination
/// of `dst_len` bytes; `None` when the call is refused before it is made.
/// For a caller that keeps that buffer ([`unpack_in`]).
pub fn records_len(bc: u8, dst_len: usize) -> Option<usize> {
    let (block, widths, per) = layout(bc).ok()?;
    (dst_len != 0 && dst_len.is_multiple_of(block)).then(|| dst_len / block * widths.len() * per)
}

/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst`, whose length gives
/// the block count. The stream carries no size: it ends where every lane has
/// decoded its symbols and ended its last fragment in a final state (2^24,
/// or 2^16 or 2^8 where that fragment left out its last zero bytes). A
/// stream that runs out and a lane that ends elsewhere are errors; bytes
/// after the end are ignored (ALFRED refuses a nonzero one; larp keeps the
/// first decoder's leniency there, which changes no output). Gives the bytes
/// written: all of `dst`.
/// Unpacks `src` (BC number `bc`, 1 and 3-7) into `dst` streaming 512-block
/// batches through a fixed `<= 16 KiB` L1-resident record buffer while keeping
/// a single `HISTORY` (256-block) ring across chunks (`W8C-4` `40-delusion 214f32a`).
/// Produces bit-identical output to [`decode`] with 500× smaller scratch memory.
pub fn decode_streaming(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<usize, Error> {
    const STREAM_BATCH: usize = 512;
    let (block, widths, per) = layout(bc)?;
    if dst.is_empty() || !dst.len().is_multiple_of(block) {
        return Err(Error("destination is not a whole number of blocks"));
    }
    let blocks = dst.len() / block;
    let stride = widths.len() * per;
    let batch_blocks = blocks.min(STREAM_BATCH);
    let mut records = vec![0u8; batch_blocks * stride];
    let mut next = src.iter().copied();
    let total = blocks * per;
    let mut lane_state = [Lane::default(); 16];
    let lane_slice = &mut lane_state[..widths.len()];
    for (lane, &width) in lane_slice.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
        lane.remaining = total;
    }
    let full = (1u32 << widths.len()) - 1;
    let mut pos = 0usize;
    let mut done_mask = 0u32;
    let mut idle = 0u32;
    let mut block_base = 0usize;

    let mut plain_hist = if matches!(bc, 1 | 3 | 4 | 5) {
        vec![Plain::default(); HISTORY]
    } else {
        Vec::new()
    };
    let mut bc6_hist = if bc == 6 {
        vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY]
    } else {
        Vec::new()
    };
    let mut bc7_hist = if bc == 7 {
        vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY]
    } else {
        Vec::new()
    };

    while block_base < blocks {
        let take = (blocks - block_base).min(batch_blocks);
        let want_pos = (block_base + take) * per;
        let mut at = 0usize;
        while pos < want_pos {
            let (mut taken, mut moved) = (0usize, false);
            for lane in lane_slice.iter_mut().filter(|lane| !lane.stalled) {
                let phase = lane.phase;
                lane.step(tables)?;
                moved |= lane.phase != phase;
            }
            for (j, lane) in lane_slice.iter_mut().enumerate() {
                let bit = 1u32 << j;
                let waiting = lane.out.is_some() && done_mask & bit != 0;
                let granted = if lane.need && taken < ROUND_BYTES && !waiting {
                    let Some(b) = next.next() else {
                        return Err(Error("unexpected end of stream"));
                    };
                    lane.latch = Some(b);
                    lane.need = false;
                    taken += 1;
                    true
                } else {
                    false
                };
                lane.stalled = waiting || (lane.need && !granted);
                if !lane.stalled
                    && let Some(sym) = lane.out.take()
                {
                    records[at + j * per] = sym;
                    done_mask |= bit;
                    moved = true;
                }
            }
            if done_mask == full {
                pos += 1;
                at += if pos.is_multiple_of(per) {
                    stride - per + 1
                } else {
                    1
                };
                done_mask = 0;
                moved = true;
            }
            idle = if taken > 0 || moved { 0 } else { idle + 1 };
            if idle > IDLE_ROUNDS {
                return Err(Error("the stream ends early or is corrupt"));
            }
        }
        let rec_iter = records[..take * stride].chunks_exact(stride);
        let out_iter = dst[block_base * block..(block_base + take) * block].chunks_exact_mut(block);
        let t = tables;
        match bc {
            1 => plain_into(block_base, &mut plain_hist, rec_iter, out_iter, &t.bc1, &BC1, |s| bc1_residual(t, s), bc1_pack),
            3 => plain_into(block_base, &mut plain_hist, rec_iter, out_iter, &t.bc3, &BC3, |s| bc3_residual(t, s), bc3_pack),
            4 => plain_into(block_base, &mut plain_hist, rec_iter, out_iter, &t.bc4, &BC4, |s| bc4_residual(t, s), bc4_pack),
            5 => plain_into(block_base, &mut plain_hist, rec_iter, out_iter, &t.bc5, &BC5, |s| bc5_residual(t, s), bc5_pack),
            6 => bc6_into(block_base, &mut bc6_hist, rec_iter, out_iter, &t.bc6),
            _ => bc7_into(block_base, &mut bc7_hist, rec_iter, out_iter, t),
        }?;
        block_base += take;
    }

    // Drain any final lane terminal state transitions after all symbols are emitted.
    while lane_slice.iter().any(|lane| lane.phase != 5) {
        let (mut taken, mut moved) = (0usize, false);
        for lane in lane_slice.iter_mut().filter(|lane| !lane.stalled) {
            let phase = lane.phase;
            lane.step(tables)?;
            moved |= lane.phase != phase;
        }
        for lane in lane_slice.iter_mut() {
            let granted = if lane.need && taken < ROUND_BYTES {
                let Some(b) = next.next() else {
                    return Err(Error("unexpected end of stream"));
                };
                lane.latch = Some(b);
                lane.need = false;
                taken += 1;
                true
            } else {
                false
            };
            lane.stalled = lane.need && !granted;
        }
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > IDLE_ROUNDS {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    if lane_slice.iter().any(|lane| !matches!(lane.x, LOW | 0x10000 | 0x100)) {
        return Err(Error("invalid lane terminal state"));
    }
    Ok(dst.len())
}

pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<usize, Error> {
    let (block, widths, per) = layout(bc)?;
    let Some(len) = records_len(bc, dst.len()) else {
        return Err(Error("destination is not a whole number of blocks"));
    };
    let blocks = dst.len() / block;
    let stride = widths.len() * per;
    let mut records = vec![0u8; len];
    let mut next = src.iter().copied();
    lanes(tables, widths, per, blocks, |_| next.next(), &mut records)?;
    let records = records.chunks_exact(stride);
    let out = dst.chunks_exact_mut(block);
    let t = tables;
    match bc {
        1 => plain(records, out, &t.bc1, &BC1, |s| bc1_residual(t, s), bc1_pack),
        3 => plain(records, out, &t.bc3, &BC3, |s| bc3_residual(t, s), bc3_pack),
        4 => plain(records, out, &t.bc4, &BC4, |s| bc4_residual(t, s), bc4_pack),
        5 => plain(records, out, &t.bc5, &BC5, |s| bc5_residual(t, s), bc5_pack),
        6 => bc6(records, out, &t.bc6),
        _ => bc7(records, out, t),
    }?;
    Ok(dst.len())
}

// Lanes.

#[derive(Clone, Copy, Default)]
struct Lane {
    /// Symbol bits - 1 at the full alphabet.
    width: u8,
    /// 0 header, 1 length (low byte), 2 length high byte, 3 payload, 4 the
    /// payload read and the state draining, 5 finished (its symbols decoded
    /// and its last fragment over: it takes no more input).
    phase: u8,
    long: bool,
    reset: bool,
    model: u8,
    need: bool,
    latch: Option<u8>,
    out: Option<u8>,
    stalled: bool,
    x: u32,
    left: u32,
    /// Zero bytes put back at the end of this (reset) fragment's payload.
    zeros: u8,
    /// Symbols still to decode.
    remaining: usize,
}

impl Lane {
    /// One step: take the latched byte (header, length or payload) and
    /// decode at most one symbol while the lane has symbols left to decode.
    /// Once its payload is read the lane drains: it decodes while its state
    /// is above 2^24, then takes the next fragment's header with the state
    /// it has, or is finished if it has decoded all its symbols (the stream
    /// holds nothing more for it). A reset fragment may leave out its
    /// payload's last zero bytes, up to two: they are put back once the
    /// payload is read, wherever the state is below 2^24, and the fragment
    /// must end at 2^24. A state above 2^24 on slot 0, which no symbol owns,
    /// is refused.
    fn step(&mut self, t: &Tables) -> Result<(), Error> {
        if self.phase == 5 {
            return Ok(());
        }
        if self.phase < 3 {
            let Some(b) = self.latch.take() else {
                return Ok(());
            };
            self.need = true;
            match self.phase {
                0 => {
                    // The top two bits shrink the alphabet; width >= 3.
                    let group = self.width - (b >> 6);
                    self.model = group * 16 + (b & 15);
                    self.reset = b & 0x10 != 0;
                    self.long = b & 0x20 != 0;
                    self.left = 0;
                    self.phase = 1;
                }
                1 if self.long => {
                    self.left = b.into();
                    self.phase = 2;
                }
                1 => {
                    self.left = u32::from(b) + 1;
                    self.phase = 3;
                }
                _ => {
                    self.left = (u32::from(b) << 8 | self.left) + 257;
                    self.phase = 3;
                }
            }
            return Ok(());
        }
        let mut x = self.x;
        if self.phase == 3
            && x < LOW
            && let Some(b) = self.latch.take()
        {
            self.left = self.left.wrapping_sub(1);
            x = x << 8 | u32::from(b);
        }
        if self.reset && self.left == 0 {
            while x != 0 && x < LOW && self.zeros < 2 {
                x <<= 8;
                self.zeros += 1;
            }
        }
        // At exactly 2^24 with payload left the lane neither reads nor
        // decodes again: a stream that leaves it there goes idle.
        self.need = self.phase == 3 && self.left != 0 && self.latch.is_none();
        let before = x;
        if before > LOW && self.remaining != 0 {
            let freq = &t.freq[usize::from(self.model)];
            let start = &t.start[usize::from(self.model)];
            let slot = x & 0xffff;
            if slot == 0 {
                return Err(Error("unused rANS slot"));
            }
            // The bucket: starts are ascending, and 65536 past the model's last.
            let b = bucket_of(t, self.model, slot);
            // Bucket 0 holds symbol 0, which owns slots 1 .. f[0] - 1. Bucket
            // b > 0 holds 2^(b-1) symbols of frequency f[b] from start[b] on;
            // offset and frequency are below 2^16, where the reciprocal
            // divides exactly.
            let (sym, f, rem) = if b == 0 {
                (0, freq[0] - 1, slot - 1)
            } else {
                let offset = slot - start[b];
                let q = ((u64::from(offset) * t.recip[usize::from(self.model)][b]) >> 32) as u32;
                ((1u32 << (b - 1)) + q, freq[b], offset - q * freq[b])
            };
            self.x = (x >> 16).wrapping_mul(f).wrapping_add(rem);
            self.out = Some(sym as u8);
            self.remaining -= 1;
        } else {
            self.x = x;
        }
        let read = self.phase == 3 && self.left == 0;
        let drained = self.phase == 4 && before <= LOW;
        if (read || drained) && self.remaining == 0 {
            self.phase = 5;
            self.need = false;
        } else if read && before != LOW {
            self.phase = 4;
        } else if read || drained {
            if self.reset && before != LOW {
                return Err(Error("invalid flushed fragment"));
            }
            self.phase = 0;
            self.zeros = 0;
            self.need = self.latch.is_none();
            if self.reset {
                self.x = 0;
            }
        }
        Ok(())
    }
}

/// The bucket holding `slot` (below 65536): the last whose start is at or
/// below it. The window table gives the bucket of the window's first slot;
/// later buckets that start inside the window are stepped over.
#[inline]
fn bucket_of(t: &Tables, model: u8, slot: u32) -> usize {
    let start = &t.start[usize::from(model)];
    let mut b = usize::from(t.bucket[usize::from(model)][(slot >> 8) as usize]);
    while start[b + 1] <= slot {
        b += 1;
    }
    b
}

/// Decodes `per` symbols per block on every lane into `records` (one record
/// of `widths.len() * per` symbols per block), taking input from `fetch`
/// (given the lane that takes the byte) in the order of the schedule: each
/// round every lane steps, then the lanes in order take at most 8 bytes
/// between them. Runs until every lane is finished, then checks that each
/// ended in a final state: 2^24, or 2^16 or 2^8 where its last fragment
/// left out its last zero bytes. Gives the bytes taken.
// One lane step at a time (BC1 roughly 30-60 MB/s, BC7 15-20 MB/s on one
// core); [`unpack`] runs a round's lanes at once where the processor has
// AVX-512 (`wide`).
fn lanes(
    t: &Tables,
    widths: &[u8],
    per: usize,
    blocks: usize,
    mut fetch: impl FnMut(usize) -> Option<u8>,
    records: &mut [u8],
) -> Result<usize, Error> {
    let total = blocks * per;
    let mut lanes = [Lane::default(); 16];
    let lanes = &mut lanes[..widths.len()];
    for (lane, &width) in lanes.iter_mut().zip(widths) {
        lane.width = width;
        lane.need = true;
        lane.remaining = total;
    }
    let stride = widths.len() * per;
    let full = (1u32 << widths.len()) - 1;
    let (mut pos, mut done, mut idle, mut used) = (0, 0u32, 0, 0);
    // Where symbol `pos` of lane 0 goes; lane j's is `per * j` further on.
    let mut at = 0;
    while pos < total || lanes.iter().any(|lane| lane.phase != 5) {
        let (mut taken, mut moved) = (0, false);
        // Every lane steps before any takes a byte (a step reads its own
        // lane only): a fault stops the round before anything moves.
        for lane in lanes.iter_mut().filter(|lane| !lane.stalled) {
            // A lane steps with no symbol held: it delivered the last one in
            // the round that decoded it, or waited without stepping.
            let phase = lane.phase;
            lane.step(t)?;
            moved |= lane.phase != phase;
        }
        for (j, lane) in lanes.iter_mut().enumerate() {
            let bit = 1 << j;
            let waiting = lane.out.is_some() && done & bit != 0;
            let mut granted = false;
            if lane.need
                && !waiting
                && taken < ROUND_BYTES
                && let Some(b) = fetch(j)
            {
                lane.latch = Some(b);
                taken += 1;
                granted = true;
            }
            // A lane that asks and gets no byte (the round's 8 are gone, or
            // the stream is) waits with its symbol held, as one that waits
            // for the others does: past the end it never goes on, and the
            // rounds go idle (an error).
            lane.stalled = waiting || (lane.need && !granted);
            if !lane.stalled
                && let Some(sym) = lane.out.take()
            {
                records[at + j * per] = sym;
                done |= bit;
                moved = true;
            }
        }
        used += taken;
        if done == full {
            pos += 1;
            at += if pos.is_multiple_of(per) {
                stride - per + 1
            } else {
                1
            };
            done = 0;
            moved = true;
        }
        // Nothing read, delivered or begun for more than `IDLE_ROUNDS` rounds: no lane can go on.
        idle = if taken > 0 || moved { 0 } else { idle + 1 };
        if idle > IDLE_ROUNDS {
            return Err(Error("the stream ends early or is corrupt"));
        }
    }
    if lanes.iter().any(|lane| !matches!(lane.x, LOW | 0x10000 | 0x100)) {
        return Err(Error("invalid lane terminal state"));
    }
    Ok(used)
}

// Blocks.

/// The record's endpoint and index references.
fn references(s: &[u8], paired: bool) -> (usize, usize) {
    let (d, ix) = if paired {
        (interleave(s[0], s[1]), interleave(s[2], s[3]))
    } else {
        (s[0], s[1])
    };
    let delta = (d >> 1) ^ (d & 1).wrapping_neg();
    (usize::from(ix.wrapping_add(delta)), usize::from(ix))
}

/// Two 4-bit symbols, the first on the even bits.
fn interleave(a: u8, b: u8) -> u8 {
    let spread = |v: u8| (0..4).fold(0, |acc, k| acc | (v >> k & 1) << (2 * k));
    spread(a) | spread(b) << 1
}

/// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first
/// block into the dictionary (`None` if `r` points past the dictionary, `#3235`).
fn pick<'a, T>(i: usize, r: usize, history: &'a [T], dictionary: &'a [T], zero: &'a T) -> Option<&'a T> {
    match r {
        0 => Some(zero),
        r if r <= i => Some(&history[(i - r) % HISTORY]),
        r => dictionary.get(r - i - 1),
    }
}

/// Zigzag residual (0, -1, 1, -2, ...) modulo 2^bits.
fn zz(v: u8, bits: u32) -> u8 {
    let mask = ((1u32 << bits) - 1) as u8;
    ((v >> 1) ^ if v & 1 != 0 { mask } else { 0 }) & mask
}

/// Element widths of the plain formats' endpoints and indices.
struct Widths {
    ep: [u8; 8],
    ix: [u8; 32],
    paired: bool,
}

const fn widths(ep: [u8; 8], ix3: usize, ix2: usize, paired: bool) -> Widths {
    let mut ix = [0; 32];
    let mut k = 0;
    while k < ix3 + ix2 {
        ix[k] = if k < ix3 { 3 } else { 2 };
        k += 1;
    }
    Widths { ep, ix, paired }
}

const BC1: Widths = widths([5, 6, 5, 5, 6, 5, 0, 0], 0, 16, false);
const BC3: Widths = widths([5, 6, 5, 5, 6, 5, 8, 8], 16, 16, true);
const BC4: Widths = widths([8, 8, 0, 0, 0, 0, 0, 0], 16, 0, false);
const BC5: Widths = widths([8, 8, 8, 8, 0, 0, 0, 0], 32, 0, true);

fn plain<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[Plain],
    w: &Widths,
    residual: impl Fn(&[u8]) -> Plain,
    pack: fn(&Plain, &mut [u8]),
) -> Result<(), Error> {
    let mut history = vec![Plain::default(); HISTORY];
    plain_into(0, &mut history, records, out, dictionary, w, residual, pack)
}

#[allow(clippy::too_many_arguments)]
fn plain_into<'a>(
    base: usize,
    history: &mut [Plain],
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[Plain],
    w: &Widths,
    residual: impl Fn(&[u8]) -> Plain,
    pack: fn(&Plain, &mut [u8]),
) -> Result<(), Error> {
    let zero = Plain::default();
    for (k, (s, block)) in records.zip(out).enumerate() {
        let i = base + k;
        let (ep_ref, ix_ref) = references(s, w.paired);
        let ep_ref = &pick(i, ep_ref, history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .ep;
        let ix_ref = &pick(i, ix_ref, history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .ix;
        let mut v = residual(s);
        for ((v, r), bits) in v.ep.iter_mut().zip(ep_ref).zip(w.ep) {
            *v = v.wrapping_add(*r) & ((1u16 << bits) - 1) as u8;
        }
        for ((v, r), bits) in v.ix.iter_mut().zip(ix_ref).zip(w.ix) {
            *v = v.wrapping_add(*r) & ((1u8 << bits) - 1);
        }
        history[i % HISTORY] = v;
        pack(&v, block);
    }
    Ok(())
}

/// 2-bit index residuals: one symbol per 2x2 quad.
fn quads(rank: &[u8; 256], s: &[u8], ix: &mut [u8]) {
    for (q, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym)];
        let base = (q >> 1) * 8 + (q & 1) * 2;
        for (k, p) in [0, 1, 4, 5].into_iter().enumerate() {
            ix[base + p] = v >> (2 * k) & 3;
        }
    }
}

/// 3-bit index residuals: one symbol per two pixels in raster order.
fn pairs(rank: &[u8; 64], s: &[u8], ix: &mut [u8]) {
    for (k, &sym) in s.iter().enumerate() {
        let v = rank[usize::from(sym & 63)];
        ix[2 * k] = v & 7;
        ix[2 * k + 1] = v >> 4 & 7;
    }
}

fn bc1_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for (k, bits) in [5, 6, 5, 5, 6, 5].into_iter().enumerate() {
        v.ep[k] = zz(s[2 + k], bits);
    }
    quads(&t.rank1, &s[8..12], &mut v.ix);
    v
}

fn bc3_residual(t: &Tables, s: &[u8]) -> Plain {
    // Colour lanes carry each channel's two endpoints together.
    let mut v = Plain {
        ep: [
            zz(s[14], 5),
            zz(s[16], 6),
            zz(s[18], 5),
            zz(s[15], 5),
            zz(s[17], 6),
            zz(s[19], 5),
            zz(s[4], 8),
            zz(s[5], 8),
        ],
        ..Default::default()
    };
    pairs(&t.rank3a, &s[6..14], &mut v.ix[..16]);
    quads(&t.rank3c, &s[20..24], &mut v.ix[16..]);
    v
}

fn bc4_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    v.ep[..2].copy_from_slice(&[zz(s[2], 8), zz(s[3], 8)]);
    pairs(&t.rank4, &s[4..12], &mut v.ix[..16]);
    v
}

fn bc5_residual(t: &Tables, s: &[u8]) -> Plain {
    let mut v = Plain::default();
    for k in 0..4 {
        v.ep[k] = zz(s[4 + k], 8);
    }
    pairs(&t.rank5, &s[8..24], &mut v.ix);
    v
}

/// Indices along the endpoint line -> BC1 and BC4 codes.
const BC1_CODE: [u32; 4] = [0, 2, 3, 1];
const BC4_CODE: [u64; 8] = [0, 2, 3, 4, 5, 6, 7, 1];

fn bc1_color(ep: &[u8], ix: &[u8], out: &mut [u8]) {
    let c0 = u16::from(ep[0]) << 11 | u16::from(ep[1]) << 5 | u16::from(ep[2]);
    let c1 = u16::from(ep[3]) << 11 | u16::from(ep[4]) << 5 | u16::from(ep[5]);
    let bits = (0..16).fold(0, |acc, p| {
        acc | BC1_CODE[usize::from(ix[p] & 3)] << (2 * p)
    });
    out[..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&bits.to_le_bytes());
}

/// BC4 half: endpoints are kept 128 below their stored value.
fn bc4_alpha(e0: u8, e1: u8, ix: &[u8], out: &mut [u8]) {
    let bits = (0..16).fold(0u64, |acc, p| {
        acc | BC4_CODE[usize::from(ix[p] & 7)] << (16 + 3 * p)
    });
    let v = u64::from(e0 ^ 0x80) | u64::from(e1 ^ 0x80) << 8 | bits;
    out[..8].copy_from_slice(&v.to_le_bytes());
}

fn bc1_pack(v: &Plain, out: &mut [u8]) {
    bc1_color(&v.ep, &v.ix, out);
}

fn bc3_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[6], v.ep[7], &v.ix[..16], &mut out[..8]);
    bc1_color(&v.ep, &v.ix[16..], &mut out[8..]);
}

fn bc4_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix, out);
}

fn bc5_pack(v: &Plain, out: &mut [u8]) {
    bc4_alpha(v.ep[0], v.ep[1], &v.ix[..16], &mut out[..8]);
    bc4_alpha(v.ep[2], v.ep[3], &v.ix[16..], &mut out[8..]);
}

/// A byte's even and odd bits as two zigzag-coded 4-bit residuals.
fn nibbles(b: u8, odd_first: bool) -> [i16; 2] {
    let half = |v: u8| (0..4).fold(0u8, |acc, k| acc | (v >> (2 * k) & 1) << k);
    let z = |u: u8| i16::from(u >> 1) ^ -i16::from(u & 1);
    let (even, odd) = (z(half(b)), z(half(b >> 1)));
    if odd_first { [odd, even] } else { [even, odd] }
}

/// Index residual plus reference, both left-aligned to 16 bits at their own
/// widths, back to `bits` bits (signed).
fn add_index(cur: i16, bits: u8, refv: i16, ref_bits: u8) -> i16 {
    let up = |v: i16, b: u8| {
        if b == 0 || b > 16 {
            0
        } else {
            (v as u16) << (16 - b)
        }
    };
    let sum = up(cur, bits).wrapping_add(up(refv, ref_bits)) as i16;
    if bits == 0 { 0 } else { sum >> (16 - bits) }
}

/// Little-endian bit writer for one 128-bit block.
#[derive(Default)]
struct Bits {
    v: u128,
    at: u32,
}

impl Bits {
    fn put(&mut self, value: u64, n: u32) {
        if n > 0 && self.at < 128 {
            self.v |= (u128::from(value) & ((1u128 << n) - 1)) << self.at;
        }
        self.at += n;
    }
}

// BC7.

/// Public BC7 anchor indices: second subset of two; second and third of three.
const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// Endpoint bits of R G B A per mode (public), before p-bits and rotation.
const BC7_BITS: [[u8; 4]; 8] = [
    [4, 4, 4, 0],
    [6, 6, 6, 0],
    [5, 5, 5, 0],
    [7, 7, 7, 0],
    [5, 5, 5, 6],
    [7, 7, 7, 8],
    [7, 7, 7, 7],
    [5, 5, 5, 5],
];
/// Index bits of the primary and secondary sets per mode.
const BC7_INDEX: [[u8; 2]; 8] = [
    [3, 0],
    [3, 0],
    [2, 0],
    [2, 0],
    [3, 2],
    [2, 2],
    [4, 0],
    [2, 0],
];

fn pbits(mode: u16) -> bool {
    matches!(mode, 0 | 1 | 3 | 6 | 7)
}

/// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha
/// with the rotated channel.
/// Channel rotation bits; only BC7 modes 4 and 5 have a rotation field.
fn rotation(ctrl: u16) -> usize {
    if matches!(ctrl & 7, 4 | 5) { usize::from(ctrl >> 3 & 3) } else { 0 }
}

fn bc7_precision(ctrl: u16) -> [u8; 4] {
    let (mode, rot) = (ctrl & 7, rotation(ctrl));
    let mut p = BC7_BITS[usize::from(mode)];
    if rot != 0 {
        p.swap(3, rot - 1);
    } else if pbits(mode) {
        p[0] += 1;
    }
    p
}

fn bc7<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    t: &Tables,
) -> Result<(), Error> {
    let mut history = vec![(Bc7Ep::default(), Bc7Ix::default()); HISTORY];
    bc7_into(0, &mut history, records, out, t)
}

fn bc7_into<'a>(
    base: usize,
    history: &mut [(Bc7Ep, Bc7Ix)],
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    t: &Tables,
) -> Result<(), Error> {
    let zero = (Bc7Ep::default(), Bc7Ix::default());
    for (k, (s, block)) in records.zip(out).enumerate() {
        let i = base + k;
        let (ep_ref, ix_ref) = references(s, true);
        let ctrl = t.ctrl7[usize::from(s[31] & 15) << 5 | usize::from(s[30] & 31)];
        if ctrl == 0 {
            return Err(Error("unused BC7 control code"));
        }
        let mode = usize::from(ctrl & 7);
        let subsets = usize::from((ctrl & 0xff) >> 6);
        let prec = bc7_precision(ctrl);
        let three = subsets == 3;
        let or0 = |v: u8| if three { 0 } else { v };
        let if3 = |v: u8| if three { v } else { 0 };
        let stored = [
            [s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])],
            [
                s[12],
                s[13],
                s[14],
                s[15],
                s[16],
                s[17],
                or0(s[18]),
                or0(s[19]),
            ],
            [
                s[20],
                s[21],
                if3(s[10]),
                if3(s[11]),
                if3(s[18]),
                if3(s[19]),
                0,
                0,
            ],
        ];
        let r = &pick(i, ep_ref, history, &t.bc7, &zero)
            .ok_or(Error("reference past dictionary"))?
            .0;
        let mut ep = Bc7Ep {
            ctrl,
            ..Default::default()
        };
        // Rows the reference lacks build on its first row.
        let common = subsets.min(usize::from((r.ctrl & 0xff) >> 6));
        let columns = if prec[3] > 0 { 8 } else { 6 };
        for c in 0..columns {
            let p = prec[c / 2];
            if p == 0 {
                continue;
            }
            let mask = 0xffffu16 << (16 - p);
            for (row, st) in stored.iter().enumerate().take(subsets) {
                let v = st[c];
                let residual =
                    (u16::from(v >> 1) ^ (v & 1).wrapping_neg() as i8 as u16) << (16 - p);
                let base = r.rows[if row < common { row } else { 0 }][c] & mask;
                ep.rows[row][c] = base.wrapping_add(residual);
            }
        }
        let bits = BC7_INDEX[mode];
        let rx = &pick(i, ix_ref, history, &t.bc7, &zero)
            .ok_or(Error("reference past dictionary"))?
            .1;
        let mut ix = Bc7Ix {
            bits,
            ..Default::default()
        };
        for (set, offsets) in [[22, 24, 26, 28], [12, 14, 16, 20]].into_iter().enumerate() {
            if bits[set] == 0 {
                continue;
            }
            for (k, o) in offsets.into_iter().enumerate() {
                for (b, &byte) in s[o..o + 2].iter().enumerate() {
                    let pair = nibbles(byte, k < 3);
                    for (h, &v) in pair.iter().enumerate() {
                        let p = 4 * k + 2 * b + h;
                        ix.ix[set][p] = add_index(v, bits[set], rx.ix[set][p], rx.bits[set]);
                    }
                }
            }
        }
        history[i % HISTORY] = (ep, ix);
        bc7_pack(&ep, &ix, prec, block);
    }
    Ok(())
}

fn bc7_pack(ep: &Bc7Ep, ix: &Bc7Ix, prec: [u8; 4], out: &mut [u8]) {
    let ctrl = ep.ctrl;
    let mode = ctrl & 7;
    let subsets = usize::from((ctrl & 0xff) >> 6);
    // Mode 0 has 16 partitions (a 4-bit field); the other partitioned modes
    // have 64. The header and the anchors below must read the same value.
    let part = usize::from(ctrl >> 8 & if mode == 0 { 15 } else { 63 });
    let rot = rotation(ctrl);
    let mut w = Bits::default();
    w.put(1 << mode, u32::from(mode) + 1);
    match mode {
        0 => w.put(part as u64, 4),
        1 | 2 | 3 | 7 => w.put(part as u64, 6),
        4 => {
            w.put(rot as u64, 2);
            w.put(u64::from(ctrl >> 5 & 1), 1);
        }
        5 => w.put(rot as u64, 2),
        _ => {}
    }
    let ends = 2 * subsets;
    let field = |row: usize, col: usize, p: u8| u64::from(ep.rows[row][col] >> (16 - p));
    let mut order = [0, 1, 2, 3];
    if rot != 0 {
        order.swap(3, rot - 1);
    }
    for ch in order {
        let p = prec[ch];
        if p == 0 {
            continue;
        }
        let drop = u32::from(ch == 0 && pbits(mode));
        for e in 0..ends {
            w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, u32::from(p) - drop);
        }
    }
    match mode {
        1 => (0..subsets).for_each(|row| w.put(field(row, 0, prec[0]) & 1, 1)),
        m if pbits(m) => (0..ends).for_each(|e| w.put(field(e / 2, e % 2, prec[0]) & 1, 1)),
        _ => {}
    }
    let anchors: &[u8] = match subsets {
        2 => &[0, ANCHOR2[part]],
        3 => &[0, ANCHOR3A[part], ANCHOR3B[part]],
        _ => &[0],
    };
    let mut indices = |set: usize| {
        let bits = ix.bits[set];
        for (p, &v) in ix.ix[set].iter().enumerate() {
            let n = u32::from(bits) - u32::from(anchors.contains(&(p as u8)));
            w.put(u64::from(v as u16), n);
        }
    };
    match mode {
        4 => {
            indices(1);
            indices(0);
        }
        5 => {
            indices(0);
            indices(1);
        }
        _ => indices(0),
    }
    out.copy_from_slice(&w.v.to_le_bytes());
}

// BC6H.

/// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14.
const BC6_BITS: [[u8; 4]; 15] = [
    [0; 4],
    [10, 5, 5, 5],
    [7, 6, 6, 6],
    [11, 5, 4, 4],
    [11, 4, 5, 4],
    [11, 4, 4, 5],
    [9, 5, 5, 5],
    [8, 6, 5, 5],
    [8, 5, 6, 5],
    [8, 5, 5, 6],
    [6, 6, 6, 6],
    [10, 10, 10, 10],
    [11, 9, 9, 9],
    [12, 8, 8, 8],
    [16, 4, 4, 4],
];
/// Mode code and its width, modes 1-14.
const BC6_CODE: [(u64, u32); 15] = [
    (0, 0),
    (0, 2),
    (1, 2),
    (2, 5),
    (6, 5),
    (10, 5),
    (14, 5),
    (18, 5),
    (22, 5),
    (26, 5),
    (30, 5),
    (3, 5),
    (7, 5),
    (11, 5),
    (15, 5),
];

/// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is
/// the partition) of endpoint `ep`, from bit `first` up.
#[derive(Clone, Copy)]
struct Run {
    ch: u8,
    ep: u8,
    first: u8,
    len: u8,
}

const fn r(ch: u8, ep: u8, first: u8, len: u8) -> Run {
    Run { ch, ep, first, len }
}

const R: u8 = 0;
const G: u8 = 1;
const B: u8 = 2;
const D: Run = r(3, 0, 0, 5);

/// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the
/// high base bits in ascending order (what the console's packer does).
#[rustfmt::skip]
const BC6_LAYOUT: [&[Run]; 15] = [
    &[],
    &[
        r(G, 2, 4, 1), r(B, 2, 4, 1), r(B, 3, 4, 1), r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(G, 2, 5, 1), r(G, 3, 4, 1), r(G, 3, 5, 1), r(R, 0, 0, 7), r(B, 3, 0, 1), r(B, 3, 1, 1),
        r(B, 2, 4, 1), r(G, 0, 0, 7), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 7),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 5), r(R, 0, 10, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(G, 3, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 5), r(G, 0, 10, 1), r(G, 3, 0, 4), r(B, 1, 0, 4), r(B, 0, 10, 1),
        r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 0, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(G, 2, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 1), r(B, 2, 4, 1),
        r(G, 2, 0, 4), r(G, 1, 0, 4), r(G, 0, 10, 1), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5),
        r(B, 0, 10, 1), r(B, 2, 0, 4), r(R, 2, 0, 4), r(B, 3, 1, 1), r(B, 3, 2, 1), r(R, 3, 0, 4),
        r(B, 3, 4, 1), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 9), r(B, 2, 4, 1), r(G, 0, 0, 9), r(G, 2, 4, 1), r(B, 0, 0, 9), r(B, 3, 4, 1),
        r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4), r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4),
        r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5), r(B, 3, 2, 1), r(R, 3, 0, 5),
        r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(G, 3, 4, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 3, 2, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 3, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 5),
        r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 6),
        r(R, 3, 0, 6), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 0, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(G, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(G, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 6), r(G, 3, 0, 4), r(B, 1, 0, 5), r(B, 3, 1, 1), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 8), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 8), r(B, 2, 5, 1), r(G, 2, 4, 1),
        r(B, 0, 0, 8), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 5), r(G, 3, 4, 1), r(G, 2, 0, 4),
        r(G, 1, 0, 5), r(B, 3, 0, 1), r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 5),
        r(B, 3, 2, 1), r(R, 3, 0, 5), r(B, 3, 3, 1), D,
    ],
    &[
        r(R, 0, 0, 6), r(G, 3, 4, 1), r(B, 3, 0, 1), r(B, 3, 1, 1), r(B, 2, 4, 1), r(G, 0, 0, 6),
        r(G, 2, 5, 1), r(B, 2, 5, 1), r(B, 3, 2, 1), r(G, 2, 4, 1), r(B, 0, 0, 6), r(G, 3, 5, 1),
        r(B, 3, 3, 1), r(B, 3, 5, 1), r(B, 3, 4, 1), r(R, 1, 0, 6), r(G, 2, 0, 4), r(G, 1, 0, 6),
        r(G, 3, 0, 4), r(B, 1, 0, 6), r(B, 2, 0, 4), r(R, 2, 0, 6), r(R, 3, 0, 6), D,
    ],
    &[r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 10), r(G, 1, 0, 10), r(B, 1, 0, 10)],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 9), r(R, 0, 10, 1), r(G, 1, 0, 9),
        r(G, 0, 10, 1), r(B, 1, 0, 9), r(B, 0, 10, 1),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 8), r(R, 0, 10, 2), r(G, 1, 0, 8),
        r(G, 0, 10, 2), r(B, 1, 0, 8), r(B, 0, 10, 2),
    ],
    &[
        r(R, 0, 0, 10), r(G, 0, 0, 10), r(B, 0, 0, 10), r(R, 1, 0, 4), r(R, 0, 10, 6), r(G, 1, 0, 4),
        r(G, 0, 10, 6), r(B, 1, 0, 4), r(B, 0, 10, 6),
    ],
];

fn bc6_index_bits(mode: u8) -> u8 {
    match mode {
        1..=10 => 3,
        11..=14 => 4,
        _ => 0,
    }
}

fn bc6<'a>(
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6Ep, Bc6Ix)],
) -> Result<(), Error> {
    let mut history = vec![(Bc6Ep::default(), Bc6Ix::default()); HISTORY];
    bc6_into(0, &mut history, records, out, dictionary)
}

fn bc6_into<'a>(
    base: usize,
    history: &mut [(Bc6Ep, Bc6Ix)],
    records: impl Iterator<Item = &'a [u8]>,
    out: impl Iterator<Item = &'a mut [u8]>,
    dictionary: &[(Bc6Ep, Bc6Ix)],
) -> Result<(), Error> {
    let zero = (
        Bc6Ep::default(),
        Bc6Ix {
            mode: 11,
            ..Default::default()
        },
    );
    let z = |v: u16| (v >> 1) ^ (v & 1).wrapping_neg();
    let wide = |a: u8, b: u8| {
        (0..8).fold(0u16, |acc, k| {
            acc | u16::from(a >> k & 1) << (2 * k) | u16::from(b >> k & 1) << (2 * k + 1)
        })
    };
    for (k, (s, block)) in records.zip(out).enumerate() {
        let i = base + k;
        let (ep_ref, ix_ref) = references(s, true);
        let mode = s[30].wrapping_add(1);
        if !(1..=14).contains(&mode) {
            return Err(Error("BC6H mode out of range"));
        }
        let two = mode < 11;
        let shift = BC6_BITS[usize::from(mode)].map(|b| 16 - u32::from(b));
        let e0 = [wide(s[4], s[5]), wide(s[6], s[7]), wide(s[8], s[9])].map(z);
        let e1 = [wide(s[10], s[11]), wide(s[12], s[13]), wide(s[14], s[15])].map(z);
        let (e2, e3) = if two {
            (
                [s[16], s[18], s[20]].map(|v| z(v.into())),
                [s[17], s[19], s[21]].map(|v| z(v.into())),
            )
        } else {
            (e0, e1)
        };
        let r = &pick(i, ep_ref, history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .0;
        let mut ep = Bc6Ep::default();
        // Endpoint 0 at the base precision, the others per channel; the
        // reference is cut by the mask after the sum.
        let mask = |sh: u32| 0xffffu16 << sh;
        for ((e, &r), res) in ep.e[0].iter_mut().zip(&r.e[0]).zip(e0) {
            *e = r.wrapping_add(res << shift[0]) & mask(shift[0]);
        }
        for (k, res) in [e1, e2, e3]
            .iter()
            .enumerate()
            .take(if two { 3 } else { 1 })
        {
            for c in 0..3 {
                ep.e[k + 1][c] =
                    r.e[k + 1][c].wrapping_add(res[c] << shift[1 + c]) & mask(shift[1 + c]);
            }
        }
        if !two {
            for c in 0..3 {
                ep.e[2][c] = (ep.e[0][c] >> shift[0]) << shift[1];
            }
            ep.e[3] = ep.e[1];
        }
        let rx = &pick(i, ix_ref, history, dictionary, &zero)
            .ok_or(Error("reference past dictionary"))?
            .1;
        let bits = bc6_index_bits(mode);
        let mut ix = Bc6Ix {
            mode,
            ..Default::default()
        };
        for k in 0..8 {
            for (h, v) in nibbles(s[22 + k], k < 6).into_iter().enumerate() {
                let p = 2 * k + h;
                ix.ix[p] = add_index(v, bits, rx.ix[p], bc6_index_bits(rx.mode));
            }
        }
        history[i % HISTORY] = (ep, ix);
        // Fields: the working value has its top bit flipped.
        let field = |k: usize, c: usize| {
            let sh = if k == 0 { shift[0] } else { shift[1 + c] };
            u64::from((ep.e[k][c] ^ 0x8000) >> sh)
        };
        let mut w = Bits::default();
        let (code, n) = BC6_CODE[usize::from(mode)];
        w.put(code, n);
        let part = s[31] & 31;
        for run in BC6_LAYOUT[usize::from(mode)] {
            if run.ch == 3 {
                w.put(part.into(), 5);
            } else {
                w.put(
                    field(run.ep.into(), run.ch.into()) >> run.first,
                    run.len.into(),
                );
            }
        }
        let anchor = if two { ANCHOR2[usize::from(part)] } else { 0 };
        for (p, &v) in ix.ix.iter().enumerate() {
            let short = p == 0 || p == usize::from(anchor);
            let v = (v as u16).wrapping_add(1 << (bits - 1));
            w.put(v.into(), u32::from(bits) - u32::from(short));
        }
        block.copy_from_slice(&w.v.to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! From ALFRED's `victory-formats` `bcpack.rs` tests (synthetic streams
    //! and tables only; no game data), adapted: BC2 is left out, and bytes
    //! after a stream are ignored.
    #[test]
    fn the_shipped_tables_parse() {
        assert!(super::Tables::builtin().is_ok());
    }

    use super::*;

    /// Tables we made: uniform models, identity ranks, a BC7 code per mode,
    /// empty dictionaries.
    fn tables() -> Vec<u8> {
        let mut t = Vec::new();
        for m in 0..MODELS {
            let g = m / 16;
            for b in 0..BUCKETS {
                let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                t.extend_from_slice(&f.to_le_bytes());
            }
        }
        t.extend((0..=255u8).map(|v| v & 0x77)); // rank1 (unused by the tests beyond 2-bit fields)
        t.extend(0..64u8); // rank3a
        t.extend(0..=255u8); // rank3c
        t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4)); // rank4: low 3 bits, next 3 bits
        t.extend(0..64u8); // rank5
        for code in 0..512u16 {
            // Code c: mode 6 (one subset), the only one the tests use.
            let ctrl: u16 = if code == 0 { 0x46 } else { 0 };
            t.extend_from_slice(&ctrl.to_le_bytes());
        }
        t.resize(TABLES_SIZE, 0);
        t
    }

    /// A lane's symbols as a rANS payload on the uniform model of its width,
    /// from 2^24 (so it ends there), in the order the decoder reads it.
    fn payload(width: u8, symbols: &[u8]) -> Vec<u8> {
        let f = 1u32 << (15 - width);
        let mut x = LOW;
        let mut bytes = Vec::new();
        for &s in symbols.iter().rev() {
            let (freq, start) = if s == 0 {
                (f - 1, 1)
            } else {
                (f, u32::from(s) * f)
            };
            while x >= (freq << 16) {
                bytes.push(x as u8);
                x >>= 8;
            }
            x = ((x / freq) << 16) + x % freq + start;
        }
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.reverse();
        bytes
    }

    /// One fragment of `bytes` on the lane's whole alphabet, model shape 0:
    /// header (with `flags`, 0x10 reset), length, payload.
    fn frame(flags: u8, bytes: &[u8]) -> Vec<u8> {
        let mut out = vec![flags];
        if bytes.len() > 256 {
            out[0] |= 0x20;
            let n = bytes.len() - 257;
            out.extend_from_slice(&[n as u8, (n >> 8) as u8]);
        } else {
            out.push((bytes.len() - 1) as u8);
        }
        out.extend(bytes);
        out
    }

    /// A lane's symbols as one fragment, no reset: the lane ends at 2^24.
    fn fragment(width: u8, symbols: &[u8]) -> Vec<u8> {
        frame(0, &payload(width, symbols))
    }

    /// Lane `j`'s symbols in `records`.
    fn column(records: &[Vec<u8>], per: usize, j: usize) -> Vec<u8> {
        records
            .iter()
            .flat_map(|r| r[j * per..j * per + per].to_vec())
            .collect()
    }

    /// Every lane's bytes: its symbols in `records` as one fragment, or the
    /// bytes `own` gives it.
    fn lane_bytes(
        widths: &[u8],
        per: usize,
        records: &[Vec<u8>],
        own: Vec<(usize, Vec<u8>)>,
    ) -> Vec<Vec<u8>> {
        let mut all: Vec<Vec<u8>> = (0..widths.len())
            .map(|j| fragment(widths[j], &column(records, per, j)))
            .collect();
        for (j, bytes) in own {
            all[j] = bytes;
        }
        all
    }

    /// What the lanes made of per-lane byte queues ([`interleave_any`]).
    struct Taken {
        /// The bytes in the order taken: a packed stream.
        bytes: Vec<u8>,
        /// The lane that took each.
        order: Vec<usize>,
        records: Vec<u8>,
        result: Result<(), Error>,
        /// Asks of a lane whose queue was empty.
        past: usize,
        /// The bytes taken when a lane first asked past its own bytes.
        ran_out: Option<usize>,
    }

    /// Runs the lanes on per-lane byte queues, giving each lane the next
    /// byte of its own queue as it asks (nothing once that is empty).
    fn interleave_any(
        t: &Tables,
        widths: &[u8],
        per: usize,
        blocks: usize,
        lanes_bytes: Vec<Vec<u8>>,
    ) -> Taken {
        let mut queues: Vec<std::collections::VecDeque<u8>> =
            lanes_bytes.into_iter().map(Into::into).collect();
        let (mut bytes, mut order, mut past, mut ran_out) = (Vec::new(), Vec::new(), 0, None);
        let mut records = vec![0; blocks * widths.len() * per];
        let fetch = |j: usize| {
            let b = queues[j].pop_front();
            match b {
                Some(b) => {
                    bytes.push(b);
                    order.push(j);
                }
                None => {
                    past += 1;
                    ran_out = ran_out.or(Some(bytes.len()));
                }
            }
            b
        };
        let result = lanes(t, widths, per, blocks, fetch, &mut records).map(|_| ());
        Taken {
            bytes,
            order,
            records,
            result,
            past,
            ran_out,
        }
    }

    /// [`interleave_any`] of bytes that must give `records`, no lane asking
    /// past its own bytes: the packed stream.
    fn interleave(
        t: &Tables,
        widths: &[u8],
        per: usize,
        lanes_bytes: Vec<Vec<u8>>,
        records: &[Vec<u8>],
    ) -> Vec<u8> {
        let taken = interleave_any(t, widths, per, records.len(), lanes_bytes);
        assert_eq!(taken.result, Ok(()));
        assert_eq!(taken.records, records.concat());
        assert_eq!(taken.past, 0, "a lane asked past its own bytes");
        taken.bytes
    }

    /// Interleaves per-lane fragments the way the decoder takes bytes.
    fn stream(t: &Tables, widths: &[u8], per: usize, records: &[Vec<u8>]) -> Vec<u8> {
        interleave(t, widths, per, lane_bytes(widths, per, records, vec![]), records)
    }

    /// `decode` and `unpack` (lanes one at a time and a round at once) of
    /// `src` into `blocks` blocks of format `bc`: the same result and bytes
    /// on every path, given back.
    fn every_path(
        t: &Tables,
        bc: u8,
        src: &[u8],
        blocks: usize,
    ) -> (Result<usize, Error>, Vec<u8>) {
        let block = layout(bc).unwrap().0;
        let mut want = vec![0x5a; blocks * block];
        let expected = decode(bc, src, &mut want, t);
        for wide in [false, true] {
            let mut got = vec![0x5a; blocks * block];
            let result = fast::unpack_with(bc, src, &mut got, t, None, wide);
            assert_eq!(result, expected, "unpack, wide {wide}: result");
            assert!(got == want, "unpack, wide {wide}: bytes");
        }
        (expected, want)
    }

    const BC4_LANES: [u8; 12] = [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5];

    fn zigzag(v: i32) -> u8 {
        if v >= 0 {
            (2 * v) as u8
        } else {
            (-2 * v - 1) as u8
        }
    }

    #[test]
    fn bc4_blocks_with_and_without_references() {
        let t = Tables::parse(&tables()).unwrap();
        // Block 0: endpoints 10, -3 (+128 stored), indices p -> p & 7.
        let mut b0 = vec![0, 0, zigzag(10), zigzag(-3)];
        b0.extend((0..8).map(|k| ((2 * k) & 7) | ((2 * k + 1) & 7) << 3));
        // Block 1 refers to block 0 for both: residual endpoints +1, +1; indices +1.
        let mut b1 = vec![0, 1, zigzag(1), zigzag(1)];
        b1.extend((0..8).map(|_| 1 | 1 << 3));
        let src = stream(&t, &BC4_LANES, 1, &[b0, b1]);
        let mut dst = [0u8; 16];
        decode(4, &src, &mut dst, &t).unwrap();
        let block = |e0: u8, e1: u8, ix: &dyn Fn(usize) -> usize| {
            let bits = (0..16).fold(0u64, |a, p| a | BC4_CODE[ix(p)] << (16 + 3 * p));
            (u64::from(e0) | u64::from(e1) << 8 | bits).to_le_bytes()
        };
        assert_eq!(dst[..8], block(138, 125, &|p| p & 7));
        assert_eq!(dst[8..], block(139, 126, &|p| (p + 1) & 7));
    }

    #[test]
    fn lanes_take_bytes_in_schedule_order_and_long_fragments() {
        let t = Tables::parse(&tables()).unwrap();
        // Many blocks: long fragments (over 256 payload bytes) on the wide lanes.
        let records: Vec<Vec<u8>> = (0..400u32)
            .map(|i| {
                let mut r = vec![0, 0, (i * 7) as u8, (i * 13) as u8];
                r.extend((0..8).map(|k| ((i + k) * 5 % 64) as u8));
                r
            })
            .collect();
        let src = stream(&t, &BC4_LANES, 1, &records);
        let mut got = vec![0u8; records.len() * 12];
        let mut next = src.iter().copied();
        lanes(&t, &BC4_LANES, 1, records.len(), |_| next.next(), &mut got).unwrap();
        assert_eq!(got, records.concat());
    }

    #[test]
    fn bc7_mode6_block() {
        let t = Tables::parse(&tables()).unwrap();
        // Control code 0 -> mode 6; endpoints R 8 bits (p-bit low), G B A 7 bits.
        let mut s = vec![0u8; 32];
        s[4] = zigzag(0x55); // R0 = 0x55: field 0x2a, p-bit 1
        s[5] = zigzag(-1); // R1 = 0xff (8 bits)
        s[6] = zigzag(3);
        s[10] = zigzag(0x7f >> 1);
        let src = stream(
            &t,
            &[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4],
            2,
            &[s],
        );
        let mut dst = [0u8; 16];
        decode(7, &src, &mut dst, &t).unwrap();
        let mut w = Bits::default();
        w.put(1 << 6, 7);
        for (v, n) in [
            (0x2a, 7),
            (0x7f, 7),
            (3, 7),
            (0, 7),
            (0, 7),
            (0, 7),
            (0x3f, 7),
            (0, 7),
        ] {
            w.put(v, n);
        }
        w.put(1, 1);
        w.put(1, 1);
        assert_eq!(dst, w.v.to_le_bytes());
    }

    /// BC7 mode 0 has 16 partitions: its partition field is 4 bits. The BCPack
    /// control carries 6, and the packer wrote the 4-bit header but took the
    /// anchors (which index loses its top bit) from the 6-bit value, so where
    /// the 6-bit entry's anchors differ from the 4-bit one's (not always:
    /// partitions 16 and 0 both anchor at 3 and 15) the header and the index
    /// stream named different anchors. The built-in control table's mode-0
    /// entries have partitions 0 to 15 only, so it is unchanged; custom tables
    /// are not. Partitions 20, 36 and 52 must pack as partition 4 (each & 15):
    /// partition 4 anchors its second and third subsets at 8 and 15, while the
    /// table entries of 20, 36 and 52 are {3, 15}, {6, 10} and {5, 15}. The
    /// three cover each upper bit alone and both together, so a fix that
    /// clears only one of them fails. The expected index stream is built here
    /// from the format's description, not from the packer: mode 0's 83 header
    /// bits (1 mode, 4 partition, 72 colour, 6 p-bits), then 16 indices of 3
    /// bits, 2 at the anchors 0, 8 and 15. Every index is 1. Synthetic values
    /// only.
    #[test]
    fn bc7_mode_0_partition_is_four_bits_in_the_header_and_the_anchors() {
        let packed = |part: u16| {
            let ctrl = (part << 8) | (3 << 6); // mode 0, three subsets
            let ep = Bc7Ep {
                ctrl,
                rows: [[0x8000; 8]; 3],
            };
            let ix = Bc7Ix {
                bits: [3, 0],
                ix: [[1; 16], [0; 16]],
            };
            let mut out = [0u8; 16];
            bc7_pack(&ep, &ix, bc7_precision(ctrl), &mut out);
            u128::from_le_bytes(out)
        };
        let (mut expected, mut at) = (0u128, 0);
        for i in 0..16 {
            expected |= 1 << at;
            at += if [0, 8, 15].contains(&i) { 2 } else { 3 };
        }
        assert_eq!(at, 45, "mode 0 has 45 index bits");
        for part in [4, 20, 36, 52] {
            let block = packed(part);
            assert_eq!(block & 1, 1, "partition {part}: mode 0");
            assert_eq!(
                block >> 1 & 15,
                4,
                "partition {part}: the header names partition 4"
            );
            assert_eq!(
                block >> 83,
                expected,
                "partition {part}: the index stream is laid out for partition 4's anchors"
            );
        }
    }

    #[test]
    fn bc7_rotation_applies_only_to_modes_4_and_5() {
        const BC7_WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        const CTRL7_OFFSET: usize = MODELS * BUCKETS * 2 + 256 + 64 + 256 + 64 + 64;
        let tables_for = |ctrl: u16| {
            let mut raw = tables();
            raw[CTRL7_OFFSET..CTRL7_OFFSET + 2].copy_from_slice(&ctrl.to_le_bytes());
            let t = Tables::parse(&raw).unwrap();
            assert_eq!(t.ctrl7[0], ctrl);
            t
        };

        let mut record = vec![0u8; 32];
        for (i, &val) in [11, 23, 5, 19, 13, 29, 7, 17, 3, 25, 9, 21, 15, 31, 1, 12]
            .iter()
            .enumerate()
        {
            record[4 + i] = zigzag(val);
        }
        record[20] = zigzag(6);
        record[21] = zigzag(14);

        // Modes without a BC7 rotation field must ignore ctrl bits 4:3 instead of
        // panicking on shift overflow (modes 0/1/3 with rot=1) or corrupting channels.
        for (mode, subsets) in [(0u16, 3u16), (1, 2), (2, 3), (3, 2), (6, 1), (7, 2)] {
            let base_ctrl = (subsets << 6) | mode;
            let base_tables = tables_for(base_ctrl);
            let base_src = stream(&base_tables, &BC7_WIDTHS, 2, std::slice::from_ref(&record));
            let mut want = [0u8; 16];
            decode(7, &base_src, &mut want, &base_tables).unwrap();

            for rot in 1..=3u16 {
                let ctrl = base_ctrl | (rot << 3);
                let t = tables_for(ctrl);
                let src = stream(&t, &BC7_WIDTHS, 2, std::slice::from_ref(&record));
                let mut got = [0u8; 16];
                decode(7, &src, &mut got, &t).unwrap();
                assert_eq!(got, want, "mode {mode} rot {rot}");
                assert_eq!(
                    bc7_precision(ctrl),
                    bc7_precision(base_ctrl),
                    "mode {mode} rot {rot}"
                );
            }
        }

        // Modes 4 and 5 do have a 2-bit rotation field: rotation swaps alpha with channel rot-1.
        for (mode, base_bits) in [(4u16, [5u8, 5, 5, 6]), (5u16, [7u8, 7, 7, 8])] {
            for rot in 1..=3usize {
                let ctrl = (1 << 6) | ((rot as u16) << 3) | mode;
                let mut expected_prec = base_bits;
                expected_prec.swap(3, rot - 1);
                assert_eq!(bc7_precision(ctrl), expected_prec, "mode {mode} rot {rot}");
            }

            // Decode mode 4/5 with rot=1 (swap R and A) and check the packed BC7 block.
            let ctrl = (1 << 6) | (1 << 3) | mode;
            let t = tables_for(ctrl);
            let mut s = vec![0u8; 32];
            s[4] = zigzag(0x21); // stored R0 (holds alpha precision after rot=1)
            s[5] = zigzag(0x12); // stored R1
            s[6] = zigzag(0x05); // stored G0
            s[7] = zigzag(0x06); // stored G1
            s[8] = zigzag(0x09); // stored B0
            s[9] = zigzag(0x0a); // stored B1
            s[10] = zigzag(0x0d); // stored A0 (holds color precision after rot=1)
            s[11] = zigzag(0x0e); // stored A1
            let src = stream(&t, &BC7_WIDTHS, 2, &[s]);
            let mut dst = [0u8; 16];
            decode(7, &src, &mut dst, &t).unwrap();

            let color_bits = u32::from(base_bits[0]);
            let alpha_bits = u32::from(base_bits[3]);
            let mut w = Bits::default();
            w.put(1 << mode, u32::from(mode) + 1);
            w.put(1, 2); // rotation = 1
            if mode == 4 {
                w.put(0, 1); // indexSelectionBit = 0
            }
            // Endpoint order after rot=1 swaps indices 3 and 0: [3 (R), 1 (G), 2 (B), 0 (A)].
            for (v, n) in [
                (0x0d, color_bits),
                (0x0e, color_bits),
                (0x05, color_bits),
                (0x06, color_bits),
                (0x09, color_bits),
                (0x0a, color_bits),
                (0x21, alpha_bits),
                (0x12, alpha_bits),
            ] {
                w.put(v, n);
            }
            assert_eq!(dst, w.v.to_le_bytes(), "mode {mode} rot 1");
        }
    }

    #[test]
    fn malformed_input_is_an_error() {
        let t = Tables::parse(&tables()).unwrap();
        let records: Vec<Vec<u8>> = (0..64u8)
            .map(|i| vec![0, 0, i, i, 1, 2, 3, 4, 5, 6, 7, 8])
            .collect();
        let src = stream(&t, &BC4_LANES, 1, &records);
        let mut dst = vec![0u8; 64 * 8];
        decode(4, &src, &mut dst, &t).unwrap();
        // Truncated.
        assert!(decode(4, &src[..src.len() / 2], &mut dst, &t).is_err());
        // Headers promising more payload than the stream holds. (Other corrupt
        // headers decode to garbage: the format has no redundancy.)
        let headers = [[0x30; 8], [0xff; 8]].concat();
        assert!(decode(4, &headers, &mut dst[..8], &t).is_err());
        assert!(decode(4, &[], &mut dst, &t).is_err());
        // Destination not a whole number of blocks, empty, more blocks than coded.
        assert!(decode(4, &src, &mut dst[..12], &t).is_err());
        assert!(decode(4, &src, &mut [], &t).is_err());
        assert!(decode(4, &src, &mut vec![0u8; 65 * 8], &t).is_err());
        // Unsupported formats, bad tables.
        assert!(decode(8, &src, &mut dst, &t).is_err());
        assert!(Tables::parse(&[0; 16]).is_err());
        let mut no_tiling = tables();
        no_tiling[0] = 1;
        assert!(Tables::parse(&no_tiling).is_err());
    }

    #[test]
    fn noise_never_panics() {
        let t = Tables::parse(&tables()).unwrap();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for round in 0..300 {
            let len = round * 7 % 900;
            let src: Vec<u8> = (0..len)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed as u8
                })
                .collect();
            for bc in [1, 2, 3, 4, 5, 6, 7] {
                let mut dst = vec![0u8; 16 * (1 + round % 40)];
                let _ = decode(bc, &src, &mut dst, &t);
            }
        }
    }

    /// The window table finds the bucket a scan of the starts finds, for
    /// every slot of every model, in the shipped tables and in ours (whose
    /// buckets are wide) and in tables whose buckets are one slot wide.
    #[test]
    fn bucket_lookup_matches_a_scan_of_the_starts() {
        let mut narrow = tables();
        for m in 0..MODELS {
            // Buckets 1.. of one slot each where they fit; bucket 0 takes the rest.
            let used = m / 16 + 2;
            let rest = (1u32 << 16) - (1..used).map(|b| 1u32 << (b - 1)).sum::<u32>();
            for b in 0..used {
                let f = if b == 0 { rest } else { 1 };
                narrow[(m * BUCKETS + b) * 2..][..2].copy_from_slice(&(f as u16).to_le_bytes());
            }
        }
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
            Tables::parse(&narrow).unwrap(),
        ] {
            for model in 0..MODELS as u8 {
                let start = &t.start[usize::from(model)];
                for slot in 0..1u32 << 16 {
                    let scan = start[1..].iter().filter(|&&s| s <= slot).count();
                    assert_eq!(
                        bucket_of(&t, model, slot),
                        scan,
                        "model {model} slot {slot}"
                    );
                }
            }
        }
    }

    /// One rANS decode as first written: scan for the bucket, divide for the
    /// symbol, rebuild its frequency and start from the symbol.
    fn reference_decode(t: &Tables, model: u8, x: u32) -> (u8, u32) {
        let (freq, start) = (&t.freq[usize::from(model)], &t.start[usize::from(model)]);
        let slot = x & 0xffff;
        let b = start[1..BUCKETS].iter().filter(|&&s| s <= slot).count();
        let sym = match b {
            0 => 0,
            1 => 1,
            _ => (1u32 << (b - 1)) + (slot - start[b]) / freq[b],
        } as u8;
        let (f, c) = if sym == 0 {
            (freq[0] - 1, 1)
        } else {
            let k = (8 - sym.leading_zeros()) as usize;
            let f = freq[k];
            (
                f,
                ((u32::from(sym) - (1 << (k - 1))) * f + start[k]) & 0xffff,
            )
        };
        (
            sym,
            (x >> 16).wrapping_mul(f).wrapping_sub(c).wrapping_add(slot),
        )
    }

    /// A payload step decodes the symbol and state the first version did, for
    /// every model and slot of the shipped tables and ours, at assorted states,
    /// and refuses a state on slot 0.
    #[test]
    fn payload_step_matches_the_reference_decode() {
        for t in [
            Tables::builtin().unwrap(),
            Tables::parse(&tables()).unwrap(),
        ] {
            for model in 0..MODELS as u8 {
                for high in [0x100u32, 0x1234, 0xffff] {
                    for slot in 0..1u32 << 16 {
                        let x = high << 16 | slot;
                        if x <= LOW {
                            continue;
                        }
                        let mut lane = Lane {
                            phase: 3,
                            model,
                            x,
                            left: 1,
                            remaining: 1,
                            ..Default::default()
                        };
                        let result = lane.step(&t);
                        if slot == 0 {
                            // No symbol owns slot 0.
                            assert_eq!(
                                result,
                                Err(Error("unused rANS slot")),
                                "model {model} x {x:#x}"
                            );
                            continue;
                        }
                        result.unwrap();
                        let (sym, next) = reference_decode(&t, model, x);
                        assert_eq!(
                            (lane.out, lane.x),
                            (Some(sym), next),
                            "model {model} x {x:#x}"
                        );
                    }
                }
            }
        }
    }

    /// Pseudo-random records that fit each lane's alphabet; BC7 keeps control
    /// code 0 (mode 6), the only one the synthetic tables define.
    fn random_records(widths: &[u8], per: usize, blocks: usize, bc7: bool) -> Vec<Vec<u8>> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        (0..blocks)
            .map(|_| {
                let mut r: Vec<u8> = (0..widths.len() * per)
                    .map(|k| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let alphabet = 1u32 << (widths[k / per] + 1);
                        (seed as u32 % alphabet) as u8
                    })
                    .collect();
                if bc7 {
                    r[30] = 0;
                    r[31] = 0;
                }
                r
            })
            .collect()
    }

    /// The fast paths decode exactly what one lane step at a time does, on
    /// every format's lane layout, with short and long fragments.
    #[test]
    fn every_layout_round_trips_through_the_lanes() {
        let t = Tables::parse(&tables()).unwrap();
        let layouts: [(&[u8], usize); 6] = [
            (&[7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7], 1),
            (&[3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], 2),
            (&BC4_LANES, 1),
            (&[3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], 2),
            (&[3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], 2),
            (&[3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], 2),
        ];
        for (widths, per) in layouts {
            for blocks in [1, 2, 17, 300, 1000] {
                let records = random_records(widths, per, blocks, false);
                let src = stream(&t, widths, per, &records);
                let mut got = vec![0u8; records.concat().len()];
                let mut next = src.iter().copied();
                lanes(&t, widths, per, blocks, |_| next.next(), &mut got).unwrap();
                assert_eq!(got, records.concat(), "{widths:?} x{per}, {blocks} blocks");
            }
        }
    }

    /// The synthetic streams decode: every format, uniform and shipped
    /// tables, many fragments a lane.
    #[test]
    fn synthetic_streams_decode() {
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for bc in [1, 3, 4, 5, 6, 7] {
                for (k, blocks) in [1, 2, 17, 300, 2000].into_iter().enumerate() {
                    let (src, _) = synth::stream(&t, bc, blocks, 77 + k as u64);
                    let (_, _, block) = synth::layout(bc);
                    let mut dst = vec![0u8; blocks * block];
                    decode(bc, &src, &mut dst, &t).unwrap();
                }
            }
        }
    }

    /// Every public BC7 block shape as a control word: the mode, its
    /// subsets, each partition it has, a rotation (modes 4, 5) and an index
    /// selection (mode 4) where it has them.
    fn bc7_shapes() -> Vec<u16> {
        let mut words = Vec::new();
        for mode in 0u16..8 {
            let m = usize::from(mode);
            let rotations = if matches!(mode, 4 | 5) { 4 } else { 1 };
            let selections = if mode == 4 { 2 } else { 1 };
            for part in 0..[16, 64, 64, 64, 1, 1, 1, 64][m] {
                for rot in 0..rotations {
                    for sel in 0..selections {
                        let subsets = [3, 2, 3, 2, 1, 1, 1, 2][m];
                        words.push(mode | rot << 3 | sel << 5 | subsets << 6 | part << 8);
                    }
                }
            }
        }
        words
    }

    /// Control words that are no public BC7 block shape: mode 1 rotated,
    /// mode 6 with three subsets, mode 4 with a partition, mode 7 with index
    /// selection, the top two bits set. The tables take them (custom tables
    /// may hold them); the fast path must pack them as `decode` does.
    const NOT_BC7_SHAPES: [u16; 5] = [0x0091, 0x00c6, 0x0544, 0x00a7, 0xc046];

    /// Mode 0 words the packer reads by the base's two BC7 fixes: mode 0 rotated (rotation is only in modes 4 and
    /// 5, so it is ignored) and mode 0 with partitions 16, 20, 36 and 52
    /// (its partition is four bits, header and anchors alike). Each decodes,
    /// through both paths alike.
    const MODE_0_WORDS: [u16; 6] = [0x00c8, 0x10c0, 0x14c0, 0x24c0, 0x34c0, 0x14d8];

    /// Uniform tables with `words` as the first BC7 control codes.
    fn bc7_tables(words: &[u16]) -> Result<Tables, Error> {
        let mut bytes = synth::uniform_bytes();
        for (k, w) in words.iter().enumerate() {
            bytes[synth::CTRL7_AT + 2 * k..][..2].copy_from_slice(&w.to_le_bytes());
        }
        Tables::parse(&bytes)
    }

    /// The tables take every public BC7 block shape, and the words that are
    /// none as well: the packer reads them (the base's BC7 fixes), so they
    /// are not refused.
    #[test]
    fn the_tables_take_every_bc7_control_word() {
        assert_eq!(bc7_shapes().len(), 285);
        assert!(bc7_tables(&bc7_shapes()).is_ok());
        for word in NOT_BC7_SHAPES.into_iter().chain(MODE_0_WORDS) {
            assert!(bc7_tables(&[0x46, word]).is_ok(), "{word:#06x}");
        }
    }

    /// A BC7 dictionary entry's 32 index words, in a copy of the shipped file
    /// with made-up words in one entry: the word right after the two width
    /// bytes is pixel 0 of set 0, each next word the next pixel, and the
    /// 32nd word set 1's last slot. The entries around it still read from
    /// their own starts.
    #[test]
    fn bc7_dictionary_takes_32_index_words_after_the_widths() {
        const ENTRY: usize = 116;
        let start = TABLES_SIZE - DICTIONARY * ENTRY;
        let k = 9;
        let words: Vec<i16> = (1..=32).map(|p| p * 0x0123 - 0x0800).collect();
        let mut bytes = include_bytes!("bcpack-tables.bin").to_vec();
        for (p, w) in words.iter().enumerate() {
            bytes[start + k * ENTRY + 52 + 2 * p..][..2].copy_from_slice(&w.to_le_bytes());
        }
        let t = Tables::parse(&bytes).unwrap();
        let ix = &t.bc7[k].1;
        assert_eq!(ix.ix[0][0], words[0], "the word after the widths is pixel 0 of set 0");
        assert_eq!(ix.ix[1][15], words[31], "the 32nd word is set 1's last slot");
        assert_eq!(ix.ix.as_flattened(), &words[..]);
        for e in [k - 1, k, k + 1] {
            let raw = &bytes[start + e * ENTRY..][..ENTRY];
            assert_eq!(t.bc7[e].0.ctrl, u16::from_le_bytes([raw[0], raw[1]]), "entry {e}");
            assert_eq!(t.bc7[e].1.bits, [raw[50], raw[51]], "entry {e}");
        }
    }

    /// The shipped BC7 dictionary as the reference decoder reads it: set 1
    /// has 0 index bits in every entry and holds only the last stored index,
    /// in its first slot (nonzero in some entries); pixel 0 of set 0 is the
    /// word after the widths, which is the widths again in every entry but
    /// the first (whose word is 2).
    #[test]
    fn bc7_dictionary_indices_line_up() {
        let t = Tables::builtin().unwrap();
        for (k, (_, ix)) in t.bc7.iter().enumerate() {
            assert_eq!(ix.bits[1], 0, "entry {k}: set 1's bits");
            assert_eq!(ix.ix[1][1..], [0; 15], "entry {k}: {:?}", ix.ix);
            let word = if k == 0 { 2 } else { i16::from_le_bytes(ix.bits) };
            assert_eq!(ix.ix[0][0], word, "entry {k}: pixel 0");
        }
        assert!(
            t.bc7.iter().any(|(_, ix)| ix.ix[1][0] != 0),
            "no entry's last stored index reaches set 1"
        );
    }

    /// Records of the BC4 lanes, one a block, lane 0's symbols given.
    fn bc4_records(lane0: &[u8]) -> Vec<Vec<u8>> {
        let mut records = random_records(&BC4_LANES, 1, lane0.len(), false);
        for (r, &s) in records.iter_mut().zip(lane0) {
            r[0] = s;
        }
        records
    }

    /// BC4 lane `j`'s symbols in `records` as fragments of one payload, cut
    /// at `at`, none a reset.
    fn cut(records: &[Vec<u8>], j: usize, at: &[usize]) -> Vec<u8> {
        let p = payload(BC4_LANES[j], &column(records, 1, j));
        let ends: Vec<usize> = at.iter().copied().chain([p.len()]).collect();
        let (mut out, mut from) = (Vec::new(), 0);
        for end in ends {
            out.extend(frame(0, &p[from..end]));
            from = end;
        }
        out
    }

    /// A fragment may end anywhere in its payload: the state goes on into
    /// the lane's next fragment with every byte read, a last byte that
    /// leaves it below 2^24 included. Lane 0 is cut after its payload's
    /// first, second and third bytes (the state still loading), lane 1
    /// after its fourth (above 2^24: a symbol comes before the next header).
    /// The output is the uncut stream's.
    #[test]
    fn a_fragment_cut_below_2_24_keeps_its_last_byte() {
        let t = Tables::parse(&tables()).unwrap();
        let records = bc4_records(&[0x35, 0x81, 0x07]);
        let own = vec![(0, cut(&records, 0, &[1, 2, 3])), (1, cut(&records, 1, &[4]))];
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, own);
        let src = interleave(&t, &BC4_LANES, 1, lanes_bytes, &records);
        let whole = stream(&t, &BC4_LANES, 1, &records);
        assert_eq!(every_path(&t, 4, &src, 3), every_path(&t, 4, &whole, 3));
    }

    /// A reset fragment may leave out its payload's last zero bytes, up to
    /// two: the lane puts them back once its payload runs out, and decodes
    /// any symbol they complete. Lane 0's first symbol is such a fragment
    /// with both its zero bytes left out: the first put back lifts the state
    /// above 2^24 for the symbol, the second brings it to 2^24. A reset
    /// fragment that two zero bytes cannot bring to 2^24 is refused.
    #[test]
    fn a_reset_fragment_puts_back_its_left_out_zero_bytes() {
        let t = Tables::parse(&tables()).unwrap();
        let records = bc4_records(&[0x35, 0x81]);
        let first = payload(7, &[0x35]);
        assert_eq!(first[first.len() - 2..], [0, 0]);
        let mut lane0 = frame(0x10, &first[..first.len() - 2]);
        lane0.extend(fragment(7, &[0x81]));
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, vec![(0, lane0)]);
        let src = interleave(&t, &BC4_LANES, 1, lanes_bytes, &records);
        let whole = stream(&t, &BC4_LANES, 1, &records);
        assert_eq!(every_path(&t, 4, &src, 2), every_path(&t, 4, &whole, 2));
        // A reset fragment of one byte, 1: two zero bytes make it 2^16.
        let mut lane0 = frame(0x10, &[1]);
        lane0.extend(fragment(7, &[0x35, 0x81]));
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, vec![(0, lane0)]);
        let bad = interleave_any(&t, &BC4_LANES, 1, 2, lanes_bytes);
        assert_eq!(
            every_path(&t, 4, &bad.bytes, 2).0,
            Err(Error("invalid flushed fragment"))
        );
    }

    /// Slot 0 is never used: a lane whose state is above 2^24 with its low
    /// 16 bits zero is refused, not decoded as symbol 0.
    #[test]
    fn a_state_on_slot_0_is_refused() {
        let t = Tables::parse(&tables()).unwrap();
        let records = bc4_records(&[0x35]);
        let own = vec![(0, frame(0, &[1, 1, 0, 0]))];
        let taken = interleave_any(&t, &BC4_LANES, 1, 1, lane_bytes(&BC4_LANES, 1, &records, own));
        assert_eq!(
            every_path(&t, 4, &taken.bytes, 1).0,
            Err(Error("unused rANS slot"))
        );
    }

    /// A lane that asks for a byte the stream does not hold stalls at once,
    /// as one does when the round's 8 bytes are gone: it delivers and decodes
    /// nothing more, and the stream is refused as cut short. Lane 11's
    /// fragment promises six payload bytes and the stream ends after four,
    /// 0x40400400: symbol 1, then the state 0x1010000, above 2^24 on slot 0,
    /// where a lane that stepped on would fault first.
    #[test]
    fn a_lane_past_the_end_of_the_stream_stalls() {
        let t = Tables::parse(&tables()).unwrap();
        let records = bc4_records(&[0x35, 0x81]);
        let own = vec![(11, vec![0, 5, 0x40, 0x40, 0x04, 0x00])];
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, own);
        let taken = interleave_any(&t, &BC4_LANES, 1, 2, lanes_bytes);
        assert_eq!(taken.ran_out, Some(taken.bytes.len()), "a byte taken after lane 11 ran out");
        assert_eq!(
            every_path(&t, 4, &taken.bytes, 2).0,
            Err(Error("the stream ends early or is corrupt"))
        );
    }

    /// A stream is taken whole: every lane ends its last fragment at a
    /// final state (2^24, or 2^16 or 2^8 where its last zero bytes are left
    /// out). A stream cut short and one whose lane ends elsewhere are
    /// refused; bytes after the end, zero or not, change nothing (larp keeps
    /// its first decoder's leniency there; ALFRED refuses a nonzero one).
    #[test]
    fn a_stream_is_taken_whole() {
        let t = Tables::parse(&tables()).unwrap();
        let records = bc4_records(&[0x35, 0x81]);
        let src = stream(&t, &BC4_LANES, 1, &records);
        let whole = every_path(&t, 4, &src, 2);
        assert_eq!(whole.0, Ok(16));
        let after = |tail: &[u8]| every_path(&t, 4, &[&src[..], tail].concat(), 2);
        assert_eq!(after(&[0; 9]), whole);
        assert_eq!(after(&[0, 0, 7]), whole);
        assert!(every_path(&t, 4, &src[..src.len() - 1], 2).0.is_err(), "cut short");
        // Lane 0's last byte, read after its last symbol, made 5: its state
        // ends above 2^24.
        let mut lane0 = payload(7, &column(&records, 1, 0));
        let last = lane0.len() - 1;
        assert_eq!(lane0[last], 0, "read after the last symbol");
        lane0[last] = 5;
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, vec![(0, frame(0, &lane0))]);
        let bad = interleave_any(&t, &BC4_LANES, 1, 2, lanes_bytes);
        assert_eq!(
            every_path(&t, 4, &bad.bytes, 2).0,
            Err(Error("invalid lane terminal state"))
        );
        // Left out instead: the lane ends at 2^16, a final state.
        lane0.pop();
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, vec![(0, frame(0, &lane0))]);
        let short = interleave(&t, &BC4_LANES, 1, lanes_bytes, &records);
        assert_eq!(every_path(&t, 4, &short, 2), whole);
    }

    /// A destination of fewer blocks than the stream holds is refused; the
    /// error depends on where the lanes stop. Two all-zero BC4 blocks, which
    /// both streams below decode as two blocks:
    /// - lanes 0 to 3 with their payload's last zero byte left out (they end
    ///   at 2^16): one block reads every payload to its end and leaves every
    ///   lane's state above 2^24, "invalid lane terminal state";
    /// - every payload whole: one block leaves lanes 0 to 3 above 2^24 with
    ///   their last zero byte taken but unread, where they neither read nor
    ///   decode again, "the stream ends early or is corrupt".
    #[test]
    fn a_destination_of_fewer_blocks_is_refused() {
        let t = Tables::parse(&tables()).unwrap();
        let records = vec![vec![0u8; 12]; 2];
        let own = (0..4)
            .map(|j| {
                let mut p = payload(7, &column(&records, 1, j));
                assert_eq!(p.pop(), Some(0), "lane {j}: its last byte is a zero");
                (j, frame(0, &p))
            })
            .collect();
        let lanes_bytes = lane_bytes(&BC4_LANES, 1, &records, own);
        let src = interleave(&t, &BC4_LANES, 1, lanes_bytes, &records);
        assert_eq!(every_path(&t, 4, &src, 2).0, Ok(16));
        assert_eq!(
            every_path(&t, 4, &src, 1).0,
            Err(Error("invalid lane terminal state"))
        );
        let whole = stream(&t, &BC4_LANES, 1, &records);
        assert_eq!(every_path(&t, 4, &whole, 2).0, Ok(16));
        assert_eq!(
            every_path(&t, 4, &whole, 1).0,
            Err(Error("the stream ends early or is corrupt"))
        );
    }

    /// Lane `j`'s symbols in `records` as one payload in one-byte
    /// fragments, none a reset.
    fn one_byte_fragments(widths: &[u8], per: usize, records: &[Vec<u8>], j: usize) -> Vec<u8> {
        payload(widths[j], &column(records, per, j))
            .iter()
            .flat_map(|&b| frame(0, &[b]))
            .collect()
    }

    /// Lane `fast` delivers its last symbol, then takes the zero byte left
    /// in its fragment, then asks for nothing while lane `slow`, its payload
    /// in one-byte fragments, still reads. The stream (`src`), the lane that
    /// takes each byte (`order`) and the output on every path (`out`) are
    /// written down, not made by the lanes under test.
    struct Quiet {
        bc: u8,
        records: &'static [&'static [u8]],
        /// `(fast, slow)`.
        lanes: (usize, usize),
        src: &'static [u8],
        order: &'static [usize],
        out: &'static [u8],
    }

    /// Among 12 lanes (BC4): lane 0 finishes early, lane 11 reads on.
    const AMONG_12: Quiet = Quiet {
        bc: 4,
        records: &[
            &[0x35, 0, 20, 5, 1, 2, 3, 4, 5, 6, 7, 8],
            &[0x81, 1, 2, 2, 9, 10, 11, 12, 13, 14, 15, 16],
        ],
        lanes: (0, 11),
        src: &[
            0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 16, 16, 16, 16, 0, 1, 0, 0,
            0, 0, 0, 0, 53, 0, 20, 5, 4, 8, 12, 16, 129, 3, 2, 2, 36, 40, 44, 48, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 4, 4, 4, 0, 16, 16, 16, 16, 0, 0, 0, 20, 24, 28, 0, 52, 56, 60, 0, 0,
            0, 0, 0, 0, 0, 32, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0,
        ],
        order: &[
            0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4,
            5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11,
            11, 11, 11, 11, 11, 11, 0, 1, 2, 3, 11, 11, 11,
        ],
        out: &[138, 125, 194, 64, 20, 198, 17, 64, 129, 129, 83, 117, 65, 83, 117, 129],
    };

    /// Among 16 lanes (BC7, control code 0): lane 2 finishes early, lane 10
    /// reads on.
    const AMONG_16: Quiet = Quiet {
        bc: 7,
        records: &[&[
            0, 0, 0, 0, 0x35, 0x81, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 7, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
        ]],
        lanes: (2, 10),
        src: &[
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 5, 5, 5, 5, 4, 1, 1, 1, 1, 1, 1, 1, 64, 0, 0, 0, 2, 2,
            2, 2, 64, 2, 2, 53, 0, 0, 0, 0, 0, 1, 1, 129, 3, 3, 3, 3, 65, 2, 2, 0, 2, 2, 2, 2, 65,
            0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 0, 5, 5, 5, 5, 4, 64, 4, 16, 1, 1, 1, 1, 4, 64, 1, 2, 2,
            2, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 65, 2, 0, 3, 3, 3, 3, 2, 65, 5, 0, 2, 2, 2, 2, 5, 0, 0,
            12, 0, 0, 28, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ],
        order: &[
            0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4,
            5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 8,
            9, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15, 8, 9,
            10, 11, 12, 13, 14, 15, 10, 10, 10, 10, 10, 10, 2, 3, 4, 5, 6, 10, 11, 12, 10, 13, 14,
            10,
        ],
        out: &[64, 249, 23, 0, 0, 0, 0, 128, 1, 0, 0, 0, 0, 0, 0, 0],
    };

    /// One lane at a time takes the written-down stream in the written-down
    /// order and gives the written-down output on every path; the fast
    /// lane's last byte (its payload's zero) comes after every lane's first
    /// symbol is out and before the slow lane's last byte.
    fn a_finished_lane_stays_quiet(q: &Quiet) {
        let t = Tables::parse(&tables()).unwrap();
        let (bc, (fast, slow), src, order) = (q.bc, q.lanes, q.src, q.order);
        let (_, widths, per) = layout(bc).unwrap();
        let records: Vec<Vec<u8>> = q.records.iter().map(|r| r.to_vec()).collect();
        let own = vec![(slow, one_byte_fragments(widths, per, &records, slow))];
        let lanes_bytes = lane_bytes(widths, per, &records, own);
        let taken = interleave_any(&t, widths, per, records.len(), lanes_bytes);
        assert_eq!(taken.result, Ok(()), "BC{bc}");
        assert_eq!(taken.records, records.concat(), "BC{bc}");
        assert_eq!(taken.past, 0, "BC{bc}: a lane asked past its own bytes");
        assert_eq!(
            (taken.bytes.as_slice(), taken.order.as_slice()),
            (src, order),
            "BC{bc}: the bytes, and the lane that takes each"
        );
        let at = |j: usize| -> Vec<usize> { (0..order.len()).filter(|&i| order[i] == j).collect() };
        let (fast_at, slow_at) = (at(fast), at(slow));
        let last = fast_at[fast_at.len() - 1];
        assert_eq!(src[last], 0, "BC{bc}: the fast lane's last byte is its payload's zero");
        // Lane `slow` has its first symbol's four payload bytes (header,
        // length and byte each) before lane `fast` can deliver its last.
        assert!(last > slow_at[11], "BC{bc}: taken before every first symbol was out");
        assert!(slow_at[slow_at.len() - 1] > last, "BC{bc}: lane {slow} reads on");
        assert_eq!(
            every_path(&t, bc, src, records.len()),
            (Ok(q.out.len()), q.out.to_vec()),
            "BC{bc}: the output"
        );
    }

    #[test]
    fn a_finished_lane_stays_quiet_among_12() {
        a_finished_lane_stays_quiet(&AMONG_12);
    }

    #[test]
    fn a_finished_lane_stays_quiet_among_16() {
        a_finished_lane_stays_quiet(&AMONG_16);
    }


    /// Decode throughput on synthetic streams (no game data), per format,
    /// against uniform tables and the shipped ones (whose models give the
    /// streams real symbol statistics), in MB of BC blocks a second:
    /// `cargo test --release -p larp-formats bcpack_throughput -- --ignored --nocapture --test-threads 1`.
    /// `LARP_BENCH_BLOCKS` sets the blocks a stream (default 65536).
    #[test]
    #[ignore = "benchmark"]
    fn bcpack_throughput() {
        let blocks: usize = std::env::var("LARP_BENCH_BLOCKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1 << 16);
        let pool = Pool::new(4, "bcpack bench", || {});
        let time = |runs: u32, f: &mut dyn FnMut()| {
            f();
            let started = std::time::Instant::now();
            for _ in 0..runs {
                f();
            }
            started.elapsed().as_secs_f64() / f64::from(runs)
        };
        for (name, t) in [
            ("uniform", synth::uniform_tables()),
            ("shipped", Tables::builtin().unwrap()),
        ] {
            for bc in [1, 3, 4, 5, 6, 7] {
                let (widths, per, block) = synth::layout(bc);
                let (src, _) = synth::stream(&t, bc, blocks, 0xbe7c4 + u64::from(bc));
                let mut dst = vec![0u8; blocks * block];
                let mut rec = vec![0u8; blocks * widths.len() * per];
                let runs = 8;
                let whole = time(runs, &mut || {
                    decode(bc, std::hint::black_box(&src), &mut dst, &t).unwrap();
                });
                let one = time(runs, &mut || {
                    let mut next = std::hint::black_box(&src).iter().copied();
                    lanes(&t, widths, per, blocks, |_| next.next(), &mut rec).unwrap();
                });
                #[cfg(target_arch = "x86_64")]
                let wide = time(runs, &mut || {
                    wide::lanes(
                        &t,
                        widths,
                        per,
                        blocks,
                        std::hint::black_box(&src),
                        &mut rec,
                    )
                    .map(Result::unwrap);
                });
                #[cfg(not(target_arch = "x86_64"))]
                let wide = f64::NAN;
                let alone = time(runs, &mut || {
                    unpack(bc, std::hint::black_box(&src), &mut dst, &t, None).unwrap();
                });
                let helped = time(runs, &mut || {
                    unpack(bc, std::hint::black_box(&src), &mut dst, &t, Some(&pool)).unwrap();
                });
                let mb = |secs: f64| (blocks * block) as f64 / secs / 1e6;
                println!(
                    "{name} BC{bc}: {blocks} blocks, {:.2} bytes in a block; decode {:.1} MB/s (lanes one at a time {:.1}, all at once {:.1}); unpack alone {:.1} MB/s, with {} helpers {:.1} MB/s",
                    src.len() as f64 / blocks as f64,
                    mb(whole),
                    mb(one),
                    mb(wide),
                    mb(alone),
                    pool.threads(),
                    mb(helped),
                );
            }
        }
    }

    /// All lanes of a round at once take the same bytes and give the same
    /// records and errors as one lane at a time: synthetic streams of every
    /// format, cut short, with a byte changed, and noise. Shown as ignored where the
    /// processor that built the tests has no AVX-512 (`build.rs`).
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[cfg_attr(not(larp_host_avx512), ignore = "needs AVX-512 (F, BW, VL, VBMI2), which this processor lacks")]
    fn wide_lanes_match_one_lane_at_a_time() {
        assert!(wide::available(), "the build found AVX-512 on this processor, but it has none here");
        let check = |t: &Tables, bc: u8, src: &[u8], blocks: usize, what: &str| {
            let (widths, per, _) = synth::layout(bc);
            let mut want = vec![0u8; blocks * widths.len() * per];
            let mut next = src.iter().copied();
            let expected = lanes(t, widths, per, blocks, |_| next.next(), &mut want);
            let mut got = vec![0u8; want.len()];
            let result = wide::lanes(t, widths, per, blocks, src, &mut got).unwrap();
            assert_eq!(result, expected, "BC{bc} {what}: result");
            assert!(got == want, "BC{bc} {what}: records");
        };
        let mut rng = synth::Rng(0x5eed);
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for bc in [1, 3, 4, 5, 6, 7] {
                for (k, blocks) in [1, 2, 3, 17, 300, 2000, 9000].into_iter().enumerate() {
                    let (src, _) = synth::stream(&t, bc, blocks, 1000 * u64::from(bc) + k as u64);
                    check(&t, bc, &src, blocks, "whole");
                    check(&t, bc, &src[..src.len() * 2 / 3], blocks, "cut short");
                    let mut bad = src.clone();
                    let at = rng.below(bad.len() as u64) as usize;
                    bad[at] ^= 1 << rng.below(8);
                    check(&t, bc, &bad, blocks, "a bit changed");
                }
                for round in 0..200 {
                    let len = rng.below(3000) as usize;
                    let noise: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                    check(&t, bc, &noise, 1 + round % 60, "noise");
                }
            }
        }
    }

    /// What a decode came to: its result, or a panic.
    #[derive(Debug, PartialEq)]
    enum Outcome {
        Done(Result<usize, Error>),
        Panicked,
    }

    fn outcome(decode: impl FnOnce() -> Result<usize, Error>) -> Outcome {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode))
            .map_or(Outcome::Panicked, Outcome::Done)
    }

    /// `unpack` alone and with `pool` (lanes a round at once if `wide`)
    /// against `decode` on `src`, each from the same destination bytes: the
    /// same outcome, panics included, and the same bytes left. `decode`'s.
    #[allow(clippy::too_many_arguments)]
    fn alike(
        t: &Tables,
        bc: u8,
        src: &[u8],
        blocks: usize,
        what: &str,
        rng: &mut synth::Rng,
        pool: &Pool,
        wide: bool,
    ) -> Outcome {
        let (_, _, block) = synth::layout(bc);
        let before: Vec<u8> = (0..blocks * block).map(|_| rng.next() as u8).collect();
        let mut want = before.clone();
        let expected = outcome(|| decode(bc, src, &mut want, t));
        for pool in [None, Some(pool)] {
            let mut got = before.clone();
            let result = outcome(|| fast::unpack_with(bc, src, &mut got, t, pool, wide));
            let how = if pool.is_some() { "helpers" } else { "alone" };
            assert_eq!(
                result, expected,
                "BC{bc} {what} ({how}, wide {wide}): outcome"
            );
            assert!(got == want, "BC{bc} {what} ({how}, wide {wide}): bytes");
        }
        expected
    }

    /// `alike` on everything: every format, uniform and shipped tables,
    /// streams of several chunks, a block the decoder refuses part way, cut
    /// short, a bit changed, fewer blocks than coded, noise; BC7 with every
    /// block shape among the codes, with the mode 0 words of the base's
    /// fixes (each decodes), and with each word that is no shape; refused
    /// formats and sizes. A helper packs some of the BC6H and BC7 blocks.
    fn differential(wide: bool) {
        let pool = Pool::new(3, "bcpack test", || {});
        let mut rng = synth::Rng(0xdec0de);
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for bc in [1, 3, 4, 5, 6, 7] {
                for (k, blocks) in [1, 2, 300, 2049, 4096, 4097, 10000].into_iter().enumerate() {
                    let seed = 7000 * u64::from(bc) + k as u64;
                    let (src, _) = synth::stream(&t, bc, blocks, seed);
                    let mut check = |src: &[u8], blocks: usize, what: &str| {
                        alike(&t, bc, src, blocks, what, &mut rng, &pool, wide)
                    };
                    // A whole stream: every block written, on both paths.
                    let (_, _, block) = synth::layout(bc);
                    assert_eq!(check(&src, blocks, "whole"), Outcome::Done(Ok(blocks * block)));
                    check(&src[..src.len() * 3 / 4], blocks, "cut short");
                    let mut bad = src.clone();
                    let at = (seed as usize * 7919) % bad.len();
                    bad[at] ^= 1 << (seed % 8);
                    check(&bad, blocks, "a bit changed");
                    check(&src, blocks.div_ceil(2), "fewer blocks");
                    if matches!(bc, 6 | 7) && blocks > 1 {
                        let (src, _) =
                            synth::stream_with(&t, bc, blocks, seed, Some(blocks * 2 / 3));
                        let refused = check(&src, blocks, "a refused block");
                        assert!(matches!(refused, Outcome::Done(Err(_))));
                    }
                }
                for round in 0..100 {
                    let len = rng.below(2000) as usize;
                    let noise: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                    alike(
                        &t,
                        bc,
                        &noise,
                        1 + round % 50,
                        "noise",
                        &mut rng,
                        &pool,
                        wide,
                    );
                }
            }
        }
        let shapes = bc7_shapes();
        let t = bc7_tables(&shapes).unwrap();
        let (src, _) = synth::stream(&t, 7, 10000, 0x5ba9e);
        let done = alike(
            &t,
            7,
            &src,
            10000,
            "every block shape",
            &mut rng,
            &pool,
            wide,
        );
        assert_eq!(done, Outcome::Done(Ok(10000 * 16)));
        for word in MODE_0_WORDS.into_iter().chain(NOT_BC7_SHAPES) {
            let words: Vec<u16> = shapes.iter().copied().chain([word]).collect();
            let t = bc7_tables(&words).unwrap();
            let (src, _) = synth::stream(&t, 7, 10000, u64::from(word));
            let what = format!("with {word:#06x}");
            let done = alike(&t, 7, &src, 10000, &what, &mut rng, &pool, wide);
            if MODE_0_WORDS.contains(&word) {
                assert_eq!(done, Outcome::Done(Ok(10000 * 16)), "{what}");
            }
        }
        assert!(pool.helped() > 0, "no helper packed a block");
        // Formats and sizes it refuses, as `decode` does.
        let t = synth::uniform_tables();
        for (bc, len) in [(0, 16), (8, 16), (1, 0), (1, 12), (7, 8)] {
            let (mut a, mut b) = (vec![1u8; len], vec![1u8; len]);
            assert_eq!(
                fast::unpack_with(bc, &[0; 64], &mut a, &t, Some(&pool), wide),
                decode(bc, &[0; 64], &mut b, &t)
            );
            assert!(a == b);
        }
    }

    /// `unpack` writes exactly what `decode` writes ([`differential`]), the
    /// lanes one at a time.
    #[test]
    fn unpack_matches_decode_bit_for_bit() {
        differential(false);
    }

    /// `unpack_in` with a kept records buffer full of other bytes writes what
    /// `unpack` writes, with the same result, for whole, cut and changed
    /// streams of every format: the buffer is zeroed to the length first.
    #[test]
    fn a_kept_records_buffer_changes_nothing() {
        let t = synth::uniform_tables();
        let helpers = Pool::new(2, "bcpack records test", || {});
        let mut kept: Vec<u8> = Vec::with_capacity(1 << 20);
        let at = kept.as_ptr();
        for bc in [1, 3, 4, 5, 6, 7] {
            let (_, _, block) = synth::layout(bc);
            for (k, blocks) in [4097, 1, 300].into_iter().enumerate() {
                let (src, _) = synth::stream(&t, bc, blocks, 900 + u64::from(bc) * 10 + k as u64);
                let mut bad = src.clone();
                bad[src.len() / 3] ^= 0x10;
                for (what, src) in [("whole", &src[..]), ("cut short", &src[..src.len() / 2]), ("a bit changed", &bad[..])] {
                    let (mut want, mut got) = (vec![0x11u8; blocks * block], vec![0x11u8; blocks * block]);
                    let pool = matches!(bc, 6 | 7).then_some(&helpers);
                    let expected = unpack(bc, src, &mut want, &t, pool);
                    kept.clear();
                    kept.resize(kept.capacity(), 0xaa);
                    let result = unpack_in(bc, src, &mut got, &t, pool, Some(&mut kept));
                    assert_eq!(kept.as_ptr(), at, "BC{bc}, {blocks} blocks, {what}: the kept buffer was not used");
                    assert_eq!(result, expected, "BC{bc}, {blocks} blocks, {what}: result");
                    assert!(got == want, "BC{bc}, {blocks} blocks, {what}: bytes");
                }
            }
        }
    }

    /// [`differential`] explicitly forcing the AVX2 rANS lanes + SSE4.1 block
    /// packers (runs on any x86-64 host with AVX2, including AVX-512 hosts).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn unpack_with_avx2_lanes_matches_decode_bit_for_bit() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let pool = Pool::new(4, "bcpack avx2 test", || {});
        let mut rng = synth::Rng(0x2026_a7c2_5555_1234);
        let alike_avx2 = |t: &Tables, bc: u8, src: &[u8], blocks: usize, what: &str, rng: &mut synth::Rng| {
            let (_, _, block) = synth::layout(bc);
            let mut a = vec![0u8; blocks * block];
            for b in &mut a {
                *b = rng.next() as u8;
            }
            let mut b = a.clone();
            let got = fast::unpack_avx2(bc, src, &mut a, t, Some(&pool));
            let want = decode(bc, src, &mut b, t);
            assert_eq!(got, want, "AVX2 BC{bc} {blocks} blocks ({what}): result");
            assert!(a == b, "AVX2 BC{bc} {blocks} blocks ({what}): bytes");
            got
        };
        for t in [synth::uniform_tables(), Tables::builtin().unwrap()] {
            for bc in [1, 3, 4, 5, 6, 7] {
                for (k, blocks) in [1, 2, 300, 2049, 4096, 4097, 10000].into_iter().enumerate() {
                    let seed = 7000 * u64::from(bc) + k as u64;
                    let (src, _) = synth::stream(&t, bc, blocks, seed);
                    let (_, _, block) = synth::layout(bc);
                    assert_eq!(alike_avx2(&t, bc, &src, blocks, "whole", &mut rng), Ok(blocks * block));
                    let _ = alike_avx2(&t, bc, &src[..src.len() * 3 / 4], blocks, "cut short", &mut rng);
                    let mut bad = src.clone();
                    let at = (seed as usize * 7919) % bad.len();
                    bad[at] ^= 1 << (seed % 8);
                    let _ = alike_avx2(&t, bc, &bad, blocks, "a bit changed", &mut rng);
                    let _ = alike_avx2(&t, bc, &src, blocks.div_ceil(2), "fewer blocks", &mut rng);
                    if matches!(bc, 6 | 7) && blocks > 1 {
                        let (src, _) = synth::stream_with(&t, bc, blocks, seed, Some(blocks * 2 / 3));
                        assert!(alike_avx2(&t, bc, &src, blocks, "a refused block", &mut rng).is_err());
                    }
                }
                for round in 0..100 {
                    let len = rng.below(2000) as usize;
                    let noise: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
                    let _ = alike_avx2(&t, bc, &noise, 1 + round % 50, "noise", &mut rng);
                }
            }
        }
        let shapes = bc7_shapes();
        let t = bc7_tables(&shapes).unwrap();
        let (src, _) = synth::stream(&t, 7, 10000, 0x5ba9e);
        assert_eq!(alike_avx2(&t, 7, &src, 10000, "every block shape", &mut rng), Ok(10000 * 16));
        for word in MODE_0_WORDS.into_iter().chain(NOT_BC7_SHAPES) {
            let words: Vec<u16> = shapes.iter().copied().chain([word]).collect();
            let t = bc7_tables(&words).unwrap();
            let (src, _) = synth::stream(&t, 7, 10000, u64::from(word));
            let what = format!("with {word:#06x}");
            let got = alike_avx2(&t, 7, &src, 10000, &what, &mut rng);
            if MODE_0_WORDS.contains(&word) {
                assert_eq!(got, Ok(10000 * 16), "{what}");
            }
        }
        // Written-down 12-lane and 16-lane test vectors: exact bytes taken and records.
        let t = Tables::parse(&tables()).unwrap();
        for q in [&AMONG_12, &AMONG_16] {
            let bc = q.bc;
            let (_, widths, per) = layout(bc).unwrap();
            let blocks = q.records.len();
            let mut records = vec![0u8; blocks * widths.len() * per];
            let result = avx2::lanes_unchecked(&t, widths, per, blocks, q.src, &mut records)
                .expect("AVX2 lanes must run");
            assert_eq!(result, Ok(q.src.len()), "AVX2 BC{bc}: bytes taken");
            assert!(records == q.records.concat(), "AVX2 BC{bc}: records");
        }
    }

    /// [`differential`] with the lanes a round at once. Shown as ignored where
    /// the processor that built the tests has no AVX-512 (`build.rs`).
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[cfg_attr(not(larp_host_avx512), ignore = "needs AVX-512 (F, BW, VL, VBMI2), which this processor lacks")]
    fn unpack_with_wide_lanes_matches_decode_bit_for_bit() {
        assert!(wide::available(), "the build found AVX-512 on this processor, but it has none here");
        differential(true);
    }

    /// The written-down streams on all lanes of a round at once: each
    /// round's grant, its lanes lowest first, gives the written-down lane
    /// for each byte (the zero bytes that several lanes take alike
    /// included), and the records are the same. The lane each byte goes to
    /// is the schedule's whole effect: a round that grants nothing leaves
    /// nothing in the stream. Where the processor running the test has
    /// AVX-512 the wide lanes must run, not fall back; elsewhere it is
    /// shown as ignored (`build.rs`).
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[cfg_attr(not(larp_host_avx512), ignore = "needs AVX-512 (F, BW, VL, VBMI2), which this processor lacks")]
    fn wide_lanes_take_the_written_down_order() {
        assert!(wide::available(), "the build found AVX-512 on this processor, but it has none here");
        let t = Tables::parse(&tables()).unwrap();
        for q in [&AMONG_12, &AMONG_16] {
            let bc = q.bc;
            let (_, widths, per) = layout(bc).unwrap();
            let blocks = q.records.len();
            let mut records = vec![0u8; blocks * widths.len() * per];
            let mut order: Vec<usize> = Vec::new();
            let grant = |got: u16| order.extend((0..16).filter(|j| got >> j & 1 != 0));
            let result = wide::lanes_granting(&t, widths, per, blocks, q.src, &mut records, grant)
                .expect("this processor has AVX-512: the wide lanes must run");
            assert_eq!(order, q.order, "BC{bc}: the lane that takes each byte");
            assert_eq!(result, Ok(q.src.len()), "BC{bc}: the bytes taken");
            assert!(records == q.records.concat(), "BC{bc}: the records");
        }
    }

    /// The decoder before the corrections (`old`) is kept whole for
    /// comparison: its tables parse and a store filled by it is told apart.
    /// On synthetic streams it decodes many as [`decode`] does (all of
    /// these BC5 ones) but not all: it refuses some lane endings the
    /// corrections accept, and BC7 differs (the title's own streams: only
    /// in BC7 index bits).
    #[test]
    fn the_old_decoder_is_kept_apart() {
        let t = old::Tables::builtin().unwrap();
        assert_ne!(old::IDENTITY[0], IDENTITY[0]);
        assert_eq!(old::IDENTITY[1], IDENTITY[1]);
        let n = Tables::builtin().unwrap();
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let block = if matches!(bc, 1 | 4) { 8 } else { 16 };
            let mut same = 0;
            for k in 0..8 {
                let (src, _) = synth::stream(&n, bc, 64, 0x01d + 100 * u64::from(bc) + k);
                let mut a = vec![0u8; 64 * block];
                let mut b = vec![0u8; 64 * block];
                let ra = old::decode(bc, &src, &mut a, &t);
                assert!(decode(bc, &src, &mut b, &n).is_ok(), "BC{bc} #{k}");
                same += usize::from(ra.is_ok() && a == b);
            }
            assert!(same >= 2, "BC{bc}: {same} of 8 the same");
            if bc == 5 {
                assert_eq!(same, 8);
            }
        }
    }

    /// `#1855`'s BC1 and BC4 streams (verified against GDK `BCPackDecompress` output).
    #[test]
    fn decode_streaming_matches_decode_across_all_formats() {
        let t = Tables::builtin().unwrap();
        for bc in [1u8, 3, 4, 5, 6, 7] {
            let (_, _, block) = synth::layout(bc);
            for blocks in [1usize, 300, 1200] {
                let (src, _) = synth::stream(&t, bc, blocks, 9000 + u64::from(bc) * 100 + blocks as u64);
                let mut want = vec![0u8; blocks * block];
                let mut got = vec![0u8; blocks * block];
                assert_eq!(decode(bc, &src, &mut want, &t), Ok(want.len()));
                assert_eq!(decode_streaming(bc, &src, &mut got, &t), Ok(got.len()));
                assert_eq!(got, want, "BC{bc} {blocks} blocks streaming mismatch");
            }
        }
    }

    #[test]
    fn decodes_the_bc1_and_bc4_streams_of_issue_1855() {
        fn unhex(s: &str) -> Vec<u8> {
            (0..s.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
                .collect()
        }
        const BC1: &str = "101010101010101003030303030303030101204020204020010104100404100400000000000000000202051105051105101010100303030301010101010101010000000002020202";
        const BC4: &str = "101010101010101003030303030303030101010140404040010101011010101000000000000000000202020211111111101010100303030340404040101010100000000011111111";
        let tables = Tables::builtin().unwrap();
        for (bc, packed, expected) in [(1u8, BC1, "00000000aaaaaaaa"), (4u8, BC4, "8080499224499224")] {
            let src = unhex(packed);
            let want = unhex(expected);
            let mut out = [0u8; 8];
            decode(bc, &src, &mut out, &tables).unwrap();
            assert_eq!(&out[..], &want[..], "decode BC{bc}");
            let mut fast_out = [0u8; 8];
            unpack(bc, &src, &mut fast_out, &tables, None).unwrap();
            assert_eq!(&fast_out[..], &want[..], "unpack BC{bc}");
        }
    }
}
