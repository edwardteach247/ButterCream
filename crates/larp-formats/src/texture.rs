//! Texture layouts of the console GPU (RDNA2, GFX10.3): a texture's size and
//! alignment, where each mip and array slice starts, the address of each
//! element, and copies between tiled memory and linear rows.
//!
//! Units: an element is a texel, or a 4x4 block of a block-compressed
//! format. Mips of one array slice (or one depth slab of a thick 3D texture)
//! are stored together, smallest first: the mip tail (the small mips sharing
//! one block) at offset 0, mip 0 last.
//!
//! The algorithm follows AMD's address library (addrlib), as shipped in Mesa
//! under `src/amd/addrlib`: block dimensions, mip placement and mip tails
//! from `gfx10addrlib.cpp` and `addrlib2.cpp`
//! (`ComputeSurfaceInfoMacroTiled`, `ComputeThinBlockDimension`,
//! `GetMipTailDim`, `GetMaxNumMipsInTail`, `HwlComputeSurfaceInfoLinear`,
//! `ComputeSurfaceAddrFromCoordMacroTiled`), and the 256-byte micro tile
//! patterns in `MICRO` from `gfx10SwizzlePattern.h` (the RB+ tables, as on
//! RDNA2). addrlib carries this notice:
//!
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

/// A swizzle mode, by its hardware number (addrlib's `ADDR_SW_*` order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Swizzle(pub u32);

impl Swizzle {
    pub const LINEAR: Swizzle = Swizzle(0);
    pub const SW_256B_S: Swizzle = Swizzle(1);
    pub const SW_256B_D: Swizzle = Swizzle(2);
    pub const SW_4KB_S: Swizzle = Swizzle(5);
    pub const SW_4KB_D: Swizzle = Swizzle(6);
    pub const SW_64KB_S: Swizzle = Swizzle(9);
    pub const SW_64KB_D: Swizzle = Swizzle(10);
    pub const SW_64KB_S_T: Swizzle = Swizzle(17);
    pub const SW_64KB_D_T: Swizzle = Swizzle(18);
    pub const SW_4KB_S_X: Swizzle = Swizzle(21);
    pub const SW_4KB_D_X: Swizzle = Swizzle(22);
    pub const SW_4KB_R_X: Swizzle = Swizzle(23);
    pub const SW_64KB_Z_X: Swizzle = Swizzle(24);
    pub const SW_64KB_S_X: Swizzle = Swizzle(25);
    pub const SW_64KB_D_X: Swizzle = Swizzle(26);
    pub const SW_64KB_R_X: Swizzle = Swizzle(27);

    /// log2 of the block size in bytes (0 for linear); `None` for modes
    /// GFX10 does not have.
    pub fn block_log2(self) -> Option<u32> {
        Some(match self.0 {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            9 | 10 | 17 | 18 | 24..=27 => 16,
            _ => return None,
        })
    }

    fn standard(self) -> bool {
        matches!(self.0, 1 | 5 | 9 | 17 | 21 | 25)
    }

    fn display(self) -> bool {
        matches!(self.0, 2 | 6 | 10 | 18 | 22 | 26)
    }

    fn z_order(self) -> bool {
        self.0 == 24
    }

    /// Pipe and bank XOR modes (`_T`, `_X`): their addresses depend on the
    /// GPU's pipe configuration.
    pub fn xor(self) -> bool {
        self.0 >= 16
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The description makes no texture (zero size, bad element size, a
    /// mode this dimension cannot use, too many mips).
    Invalid,
    /// A valid layout whose addressing is not implemented here.
    Unsupported,
    /// A buffer is smaller than the layout or the rows need.
    TooSmall,
}

/// One plane of a texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth: u32,
    pub mips: u32,
    /// 1, 2, 4, 8 or 16.
    pub element_bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

/// Elements along one side of mip `mip`, as data and copies see it: texels
/// halve rounding down (to at least 1), then round up to whole elements.
fn dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

/// Elements along one side of mip `mip` for placement (padding, tail,
/// offsets): addrlib halves mip 0's elements rounding up, which can be one
/// more than [`dim`] for odd sizes.
fn padded_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1 << mip)
}

/// Where one mip lives inside a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mip {
    /// Size in elements (depth 1 unless the texture is 3D).
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// Padded size in elements: whole blocks, or the tail's share of one.
    pub pitch: u32,
    pub rows: u32,
    pub depth_pitch: u32,
    /// Byte offset of its first block in the slice (0 in the tail).
    pub offset: u64,
    /// In the mip tail: byte offset inside the tail block and the element
    /// position the mip starts at.
    pub tail: Option<Tail>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub offset: u32,
    pub x: u32,
    pub y: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MipRuns {
    /// Body runs' byte offsets in the tiled row when every body run has uniform
    /// length `chunk_size` (`8`, `16`, or `32`); empty when `chunk_size == 0`.
    uniform_offsets: Box<[u32]>,
    /// General runs `(tiled_off, linear_off, len)` used when `chunk_size == 0`,
    /// plus any trailing irregular last run.
    general: Box<[(u32, u32, u32)]>,
    /// Uniform body run size (`8`, `16`, `32`), or `0` for general path.
    chunk_size: u8,
    /// Maximum `tiled_off + len` across all runs in this mip (for one-shot row bounds check).
    max_tiled_end: usize,
}

/// Precomputed static tile-walk plan for one `(kind, element_log2, block_log2)` entry,
/// built once inside [`cached_pattern`] so [`try_walk_tiles`] skips per-call column/row
/// setup loops (`-250M` PGO iterations).
#[derive(Debug)]
struct StaticTilePlan {
    full_cols: &'static [u16],
    y_local: &'static [u16],
    chunk: usize,
    col_or: u16,
    y_or: u32,
    /// True when `chunk == 16`, `(col_or & 0x30) == 0`, and every aligned 4-row
    /// group `(4q..4q+4)` sits contiguously in one 64-byte micro-tile cache line
    /// (`base, base+16, base+32, base+48`), enabling single-visit 4x4 AVX-512F transpose.
    contig_4rows_16b: bool,
}

#[derive(Debug, Clone)]
pub struct Layout {
    pub desc: Desc,
    /// Block dimensions in elements (linear: the pitch alignment, 1, 1).
    pub block: [u32; 3],
    /// 3D blocks span `block[2]` depth slices (GFX10 3D `S` and `D` modes).
    pub thick: bool,
    /// Array slices, depth slabs of `block[2]` slices (thick), or depth
    /// slices (thin and linear 3D).
    pub slices: u32,
    /// Bytes of one slice: its whole mip chain.
    pub slice_size: u64,
    pub size: u64,
    pub alignment: u64,
    /// The first mip in the tail; `mips.len()` without one.
    pub first_tail_mip: u32,
    pub mips: Vec<Mip>,
    /// Byte offsets inside a block of each element coordinate bit, per
    /// axis; empty slices for linear and unsupported modes. Shared static
    /// tables eliminate per-layout `spread()` computation and heap allocations.
    pattern: [&'static [u32]; 3],
    /// Precomputed full-tile plan for `try_walk_tiles` (non-tail mips), `None`
    /// for linear/unsupported/non-uniform layouts.
    tile_plan: Option<&'static StaticTilePlan>,
    /// Lazily computed per-mip horizontal contiguous copy runs (only populated
    /// if the scalar fallback in `walk` is actually reached).
    mip_runs: std::sync::OnceLock<std::sync::Arc<[MipRuns]>>,
}

impl PartialEq for Layout {
    fn eq(&self, other: &Self) -> bool {
        self.desc == other.desc
            && self.block == other.block
            && self.thick == other.thick
            && self.slices == other.slices
            && self.slice_size == other.slice_size
            && self.size == other.size
            && self.alignment == other.alignment
            && self.first_tail_mip == other.first_tail_mip
            && self.mips == other.mips
            && self.pattern == other.pattern
    }
}

impl Eq for Layout {}

/// Micro tile (256 bytes) patterns by log2 of the element size: for each
/// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
/// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
/// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
/// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
/// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
const MICRO: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

/// For each axis, the address bit each coordinate bit lands on.
fn pattern(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let (axis, index) = (micro[2 * bit as usize], micro[2 * bit as usize + 1]);
        let axis = match axis {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(index - b'0');
        let to = &mut axes[axis];
        if to.len() <= index {
            to.resize(index + 1, 0);
        }
        to[index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[*axis].push(bit);
    }
    axes
}

/// Byte offsets inside a block for coordinates 0..2^bits of one axis.
fn spread(bits: &[u32]) -> Vec<u32> {
    (0..1u32 << bits.len())
        .map(|c| {
            bits.iter()
                .enumerate()
                .map(|(i, &to)| ((c >> i) & 1) << to)
                .sum()
        })
        .collect()
}

fn build_static_tile_plan(
    px: &[u32],
    py: &[u32],
    element_bytes: usize,
    tile_bytes: usize,
) -> Option<&'static StaticTilePlan> {
    let bw = px.len();
    let bh = py.len();
    if bw == 0 || bh == 0 || bw * element_bytes > 1024 || bh > 256 || tile_bytes > 65536 {
        return None;
    }
    let mut full_cols = Vec::new();
    let mut chunk = 0usize;
    let mut col_or = 0u16;
    let mut first_lin = 0usize;
    let mut first_tiled = px[0] as usize;
    for x in 1..bw {
        let off = px[x] as usize;
        let at = x * element_bytes;
        if off != first_tiled + (at - first_lin) {
            let run_len = at - first_lin;
            if chunk == 0 {
                if !matches!(run_len, 8 | 16 | 32 | 64) {
                    return None;
                }
                chunk = run_len;
            } else if run_len != chunk {
                return None;
            }
            if first_tiled >= tile_bytes || (first_tiled & (chunk - 1)) != 0 || full_cols.len() >= 128 {
                return None;
            }
            full_cols.push(first_tiled as u16);
            col_or |= first_tiled as u16;
            first_tiled = off;
            first_lin = at;
        }
    }
    let last_len = bw * element_bytes - first_lin;
    if chunk == 0 {
        if !matches!(last_len, 8 | 16 | 32 | 64) {
            return None;
        }
        chunk = last_len;
    } else if last_len != chunk {
        return None;
    }
    if first_tiled >= tile_bytes || (first_tiled & (chunk - 1)) != 0 || full_cols.len() >= 128 {
        return None;
    }
    full_cols.push(first_tiled as u16);
    col_or |= first_tiled as u16;

    let mut y_local = Vec::with_capacity(bh);
    let mut y_or = 0u32;
    for &off in py {
        if off >= tile_bytes as u32 {
            return None;
        }
        y_local.push(off as u16);
        y_or |= off;
    }
    if (y_or & (chunk as u32 - 1)) != 0 || (y_or & u32::from(col_or)) != 0 {
        return None;
    }
    let contig_4rows_16b = chunk == 16
        && (col_or & 0x30) == 0
        && y_local.len().is_multiple_of(4)
        && y_local.chunks_exact(4).all(|g| {
            let b = g[0];
            (b & 0x30) == 0 && g[1] == b + 16 && g[2] == b + 32 && g[3] == b + 48
        });
    Some(Box::leak(Box::new(StaticTilePlan {
        full_cols: Box::leak(full_cols.into_boxed_slice()),
        y_local: Box::leak(y_local.into_boxed_slice()),
        chunk,
        col_or,
        y_or,
        contig_4rows_16b,
    })))
}

/// Cached static spread tables and precomputed tile-walk plans for all 45 valid
/// `(kind, element_log2, block_log2)` combinations (`kind` in `0..3`,
/// `element_log2` in `0..5`, `block_log2` in `{8, 12, 16}`).
fn cached_pattern(
    kind: usize,
    element_log2: u32,
    block_log2: u32,
) -> ([&'static [u32]; 3], Option<&'static StaticTilePlan>) {
    type Entry = ([&'static [u32]; 3], Option<&'static StaticTilePlan>);
    static TABLE: std::sync::OnceLock<[[[Entry; 3]; 5]; 3]> = std::sync::OnceLock::new();
    let block_idx = match block_log2 {
        8 => 0,
        12 => 1,
        16 => 2,
        _ => return ([&[], &[], &[]], None),
    };
    let table = TABLE.get_or_init(|| {
        const BLOCKS: [u32; 3] = [8, 12, 16];
        std::array::from_fn(|k| {
            std::array::from_fn(|el| {
                std::array::from_fn(|bi| {
                    let axes = pattern(k, el as u32, BLOCKS[bi]);
                    let pat = axes.map(|bits| -> &'static [u32] {
                        Box::leak(spread(&bits).into_boxed_slice())
                    });
                    let plan = build_static_tile_plan(pat[0], pat[1], 1usize << el, 1usize << BLOCKS[bi]);
                    (pat, plan)
                })
            })
        })
    });
    table[kind][element_log2 as usize][block_idx]
}

const MAX_MIPS: u32 = 16;

/// D3D12_REQ_TEXTURE1D_U_DIMENSION / D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION.
/// Array and 3D limits are smaller. These bounds also keep layout arithmetic
/// within `u64` (and its `u32` steps), which unchecked title values could overflow.
const MAX_EXTENT: u32 = 1 << 14;
// D3D12_REQ_TEXTURE1D_ARRAY_AXIS_DIMENSION / D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION.
// D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION has the same 2048 limit.
const MAX_ARRAY_SIZE: u32 = 1 << 11;
const MAX_3D_EXTENT: u32 = 1 << 11;

/// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

impl Layout {
    #[inline]
    fn validate_desc(d: Desc) -> Result<u32, Error> {
        let block_log2 = d.swizzle.block_log2().ok_or(Error::Invalid)?;
        let dimensions_valid = match d.dimension {
            Dimension::Tex1d => {
                (1..=MAX_EXTENT).contains(&d.width)
                    && d.height == 1
                    && (1..=MAX_ARRAY_SIZE).contains(&d.depth)
            }
            Dimension::Tex2d => {
                (1..=MAX_EXTENT).contains(&d.width)
                    && (1..=MAX_EXTENT).contains(&d.height)
                    && (1..=MAX_ARRAY_SIZE).contains(&d.depth)
            }
            Dimension::Tex3d => {
                (1..=MAX_3D_EXTENT).contains(&d.width)
                    && (1..=MAX_3D_EXTENT).contains(&d.height)
                    && (1..=MAX_3D_EXTENT).contains(&d.depth)
            }
        };
        let max_dimension = match d.dimension {
            Dimension::Tex1d => d.width,
            Dimension::Tex2d => d.width.max(d.height),
            Dimension::Tex3d => d.width.max(d.height).max(d.depth),
        };
        let max_mips = 32 - max_dimension.max(1).leading_zeros();
        let valid = dimensions_valid
            && (1..=MAX_MIPS).contains(&d.mips)
            && d.mips <= max_mips
            && d.element_bytes.is_power_of_two()
            && d.element_bytes <= 16
            && matches!(d.block, 1 | 4)
            && d.samples.is_power_of_two()
            && d.samples <= 8
            && (d.samples == 1 || (d.dimension == Dimension::Tex2d && d.mips == 1))
            && (d.dimension != Dimension::Tex3d
                || matches!(d.swizzle.0, 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(Error::Invalid);
        }
        Ok(block_log2)
    }

    /// Computes `(size, alignment)` with zero heap allocations and without
    /// building per-mip metadata, swizzle tables, or detile runs.
    pub fn footprint(desc: &Desc) -> Result<(u64, u64), Error> {
        let d = *desc;
        let block_log2 = Self::validate_desc(d)?;
        if block_log2 == 0 {
            let bpe = u64::from(d.element_bytes);
            let align = 256 / d.element_bytes;
            let mut offset = 0u64;
            for i in 0..d.mips {
                let h = padded_dim(d.height, i, d.block);
                let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
                offset += u64::from(pitch) * u64::from(h) * bpe;
            }
            return Ok((offset * u64::from(d.depth), 256));
        }
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]) / block[2];
        let mut slice_size = 0u64;
        if d.mips == 1 {
            let pitch = dim(d.width, 0, d.block).next_multiple_of(block[0]);
            let rows = dim(d.height, 0, d.block).next_multiple_of(block[1]);
            slice_size = u64::from(pitch) * u64::from(rows) * bpe * u64::from(d.samples);
        } else {
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            for i in 0..d.mips {
                let w = padded_dim(d.width, i, d.block);
                let h = padded_dim(d.height, i, d.block);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                slice_size += u64::from(pitch) * u64::from(rows) * bpe;
            }
        }
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        Ok((slice_size * u64::from(slices), block_bytes))
    }

    pub fn new(desc: &Desc) -> Result<Layout, Error> {
        let d = *desc;
        let block_log2 = Self::validate_desc(d)?;
        if block_log2 == 0 {
            Ok(Layout::linear(d))
        } else {
            Ok(Layout::tiled(d, block_log2))
        }
    }

    /// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
    /// smallest first, a 3D texture's depth slices each hold the chain.
    fn linear(d: Desc) -> Layout {
        let bpe = u64::from(d.element_bytes);
        let align = 256 / d.element_bytes;
        let three_d = d.dimension == Dimension::Tex3d;
        let mut mips = vec![];
        let mut offset = 0;
        for i in (0..d.mips).rev() {
            let h = padded_dim(d.height, i, d.block);
            let pitch = padded_dim(d.width, i, d.block).next_multiple_of(align);
            mips.push(Mip {
                width: dim(d.width, i, d.block),
                height: dim(d.height, i, d.block),
                depth: if three_d { dim(d.depth, i, 1) } else { 1 },
                pitch,
                rows: h,
                depth_pitch: if three_d { d.depth } else { 1 },
                offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(h) * bpe;
        }
        mips.reverse();
        Layout {
            desc: d,
            block: [align, 1, 1],
            thick: false,
            slices: d.depth,
            slice_size: offset,
            size: offset * u64::from(d.depth),
            alignment: 256,
            first_tail_mip: d.mips,
            mips,
            pattern: [&[], &[], &[]],
            tile_plan: None,
            mip_runs: std::sync::OnceLock::new(),
        }
    }

    fn tiled(d: Desc, block_log2: u32) -> Layout {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let thick = d.dimension == Dimension::Tex3d && (d.swizzle.standard() || d.swizzle.display());
        let block = if thick {
            // ComputeThickBlockDimension
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + u32::from(rest != 0))]
        } else {
            // ComputeThinBlockDimension
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = samples_log2 & 1 == 0 || block_log2 & 1 != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };
        let slices = d.depth.next_multiple_of(block[2]);
        let three_d = d.dimension == Dimension::Tex3d;
        let addressable = !d.swizzle.xor() && d.samples == 1;
        let (pattern, tile_plan) = if addressable {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.display())
            };
            let (pat, plan) = cached_pattern(kind, element_log2, block_log2);
            let plan = plan.filter(|p| p.y_local.len() == block[1] as usize && pat[0].len() == block[0] as usize);
            (pat, plan)
        } else {
            ([&[] as &[u32], &[], &[]], None)
        };
        let depth_of = |i: u32| if three_d { dim(d.depth, i, 1) } else { 1 };
        // A thick mip occupies whole depth groups, also in the shared tail.
        // Its groups are separated by the stride of the entire chain.
        let depth_pitch = |i| if thick { depth_of(i).next_multiple_of(block[2]) } else { 1 };
        let (width, height) = (|i| dim(d.width, i, d.block), |i| dim(d.height, i, d.block));
        let padded = |i| (padded_dim(d.width, i, d.block), padded_dim(d.height, i, d.block));
        let mut mips = Vec::with_capacity(d.mips as usize);
        let mut first_tail_mip = d.mips;
        let mut slice_size = 0u64;
        if d.mips == 1 {
            mips.push(Mip {
                width: width(0),
                height: height(0),
                depth: depth_of(0),
                pitch: width(0).next_multiple_of(block[0]),
                rows: height(0).next_multiple_of(block[1]),
                depth_pitch: if three_d { slices } else { 1 },
                offset: 0,
                tail: None,
            });
            slice_size = u64::from(mips[0].pitch)
                * u64::from(mips[0].rows)
                * bpe
                * u64::from(d.samples);
        } else {
            // GetMipTailDim: the largest mip the tail takes.
            let mut tail_max = block;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            // GetMaxNumMipsInTail; 256-byte blocks have no tail
            // (`ComputeSurfaceInfoMicroTiled`).
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
            let mut fixed = tail_max;
            if d.swizzle.z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }
            let mut sizes = vec![];
            for i in 0..d.mips {
                let (w, h) = padded(i);
                if w <= fixed[0] && h <= fixed[1] && d.mips - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_size += block_bytes / u64::from(block[2]);
                    break;
                }
                let pitch = w.next_multiple_of(block[0]);
                let rows = h.next_multiple_of(block[1]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_size += one;
                sizes.push(one * u64::from(block[2]));
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: depth_pitch(i),
                    offset: 0,
                    tail: None,
                });
            }
            // Standard mips from the smallest up, after the tail block.
            let mut offset = if first_tail_mip < d.mips {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].offset = offset;
                offset += sizes[i];
            }
            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mips {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let offset = if m > 6 { 16 << m } else { m << 8 };
                // Address bits 8.. of the offset, odd ones x, even ones y.
                let bits = |from: u32| (0..6).map(|b| ((offset >> (from + 2 * b)) & 1) << b).sum();
                let (mut x, mut y): (u32, u32) = (bits(9), bits(8));
                if block_log2 & 1 != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if element_log2 & 1 != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                let tx = x * micro[0];
                let ty = y * micro[1];
                let tail_offset = if thick {
                    if !pattern[0].is_empty() {
                        pattern[0][tx as usize] | pattern[1][ty as usize] | pattern[2][0]
                    } else {
                        (0..6)
                            .map(|b| (((y >> b) & 1) << (8 + 3 * b)) | (((x >> b) & 1) << (9 + 3 * b)))
                            .sum()
                    }
                } else {
                    offset
                };
                mips.push(Mip {
                    width: width(i),
                    height: height(i),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: depth_pitch(i),
                    offset: 0,
                    tail: Some(Tail {
                        offset: tail_offset,
                        x: tx,
                        y: ty,
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }
        // Thick layouts store each depth slab's chain together.
        let slab = if thick { u64::from(block[2]) } else { 1 };
        let slice_size = slice_size * slab;
        let slices = slices / block[2];
        Layout {
            desc: d,
            block,
            thick,
            slices,
            slice_size,
            size: slice_size * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
            tile_plan,
            mip_runs: std::sync::OnceLock::new(),
        }
    }

    fn mip_runs(&self) -> &[MipRuns] {
        self.mip_runs
            .get_or_init(|| std::sync::Arc::from(self.build_mip_runs().into_boxed_slice()))
            .as_ref()
    }

    fn build_mip_runs(&self) -> Vec<MipRuns> {
        let n = self.desc.element_bytes as usize;
        let mut out = Vec::with_capacity(self.mips.len());
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        for m in &self.mips {
            runs.clear();
            let bytes = m.width as usize * n;
            let mut first_linear = 0usize;
            let mut first_tiled = self.column(m, 0) as usize;
            for x in 1..m.width {
                let offset = self.column(m, x) as usize;
                let at = x as usize * n;
                if offset != first_tiled + (at - first_linear) {
                    runs.push((first_tiled as u32, first_linear as u32, (at - first_linear) as u32));
                    first_tiled = offset;
                    first_linear = at;
                }
            }
            runs.push((first_tiled as u32, first_linear as u32, (bytes - first_linear) as u32));
            let max_tiled_end = runs.iter().map(|&(t, _, l)| t as usize + l as usize).max().unwrap_or(0);
            let (body, last) = runs.split_at(runs.len().saturating_sub(1));
            let uniform = body.first().map(|r| r.2).filter(|&sz| {
                matches!(sz, 8 | 16 | 32) && body.iter().all(|&(_, _, len)| len == sz)
            });
            if let Some(sz) = uniform {
                let fold_last = last.first().is_some_and(|r| r.2 == sz);
                let uniform_slice = if fold_last { &runs[..] } else { body };
                let general_slice = if fold_last { &[][..] } else { last };
                out.push(MipRuns {
                    uniform_offsets: uniform_slice.iter().map(|&(t, ..)| t).collect(),
                    general: general_slice.to_vec().into_boxed_slice(),
                    chunk_size: sz as u8,
                    max_tiled_end,
                });
            } else {
                out.push(MipRuns {
                    uniform_offsets: Box::new([]),
                    general: runs.clone().into_boxed_slice(),
                    chunk_size: 0,
                    max_tiled_end,
                });
            }
        }
        out
    }

    /// Whether [`Layout::offset`] and the copies work for this layout:
    /// linear and the modes without pipe or bank XOR, single-sampled.
    ///
    /// shortcut: no addressing for the XOR modes (`_X`, `_T`) and MSAA;
    /// they need the GPU's pipe and bank configuration (Series X and S
    /// differ). Titles use them for render targets and depth, which the
    /// host renders; add them when a title copies into or out of one.
    pub fn addressable(&self) -> bool {
        self.desc.swizzle == Swizzle::LINEAR || !self.pattern[0].is_empty()
    }

    /// Precomputed per-axis intra-block byte-offset patterns (`[x, y, z]`),
    /// empty for linear or unsupported layouts.
    pub fn patterns(&self) -> [&[u32]; 3] {
        [self.pattern[0], self.pattern[1], self.pattern[2]]
    }

    /// The slice and the depth inside it for `z` (an array slice or a 3D
    /// depth slice).
    fn split(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block[2], z % self.block[2])
        } else {
            (z, 0)
        }
    }

    /// Byte offset of element (`x`, `y`) of mip `mip` in array slice or
    /// depth slice `z`. Coordinates must lie inside the mip.
    pub fn offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = if self.desc.dimension == Dimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        let inside = x < m.width && y < m.height && z < depth;
        if !inside || !self.addressable() {
            return Err(if inside {
                Error::Unsupported
            } else {
                Error::Invalid
            });
        }
        let (slice, z) = self.split(z);
        let base = u64::from(slice) * self.slice_size + m.offset;
        if self.desc.swizzle == Swizzle::LINEAR {
            let row = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + row * u64::from(self.desc.element_bytes));
        }
        Ok(base + self.row(m, y, z) + self.column(m, x))
    }

    /// The part of an address that depends on the row (and depth in a
    /// thick block).
    fn row(&self, m: &Mip, y: u32, z: u32) -> u64 {
        let [bw, bh, _] = self.block;
        let log2 = self.alignment.trailing_zeros();
        // In the tail the pattern of the shifted position gives the mip's
        // offset inside the tail block.
        let y = y + m.tail.map_or(0, |t| t.y);
        let blocks = u64::from(y / bh) * u64::from(m.pitch / bw);
        (blocks << log2) + u64::from(self.pattern[1][(y % bh) as usize] | self.pattern[2][z as usize])
    }

    /// The part of an address that depends on the column.
    fn column(&self, m: &Mip, x: u32) -> u64 {
        let bw = self.block[0];
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x / bw) << self.alignment.trailing_zeros())
            + u64::from(self.pattern[0][(x % bw) as usize])
    }

    /// Depth slices a subresource of mip `mip` covers: the mip's depth for
    /// 3D textures, else 1 (one array slice).
    pub fn subresource_depth(&self, mip: u32) -> u32 {
        self.mips.get(mip as usize).map_or(0, |m| m.depth)
    }

    /// The bytes from the texture's start that mip `first` and the smaller
    /// ones take: the smaller a mip, the nearer the start it lies, so a
    /// title that streams textures has memory for the smaller mips only and
    /// another texture right behind them. All of the layout where slices
    /// follow each other (each holds its whole chain).
    pub fn bytes_from(&self, first: u32) -> u64 {
        let whole = first == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == Dimension::Tex3d
            || self.desc.samples != 1
            || first >= self.desc.mips;
        if whole {
            return self.size;
        }
        self.mips[first as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(self.desc.element_bytes),
            })
            .max()
            .unwrap_or(self.size)
            .min(self.size)
    }

    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }
        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        if tiled_len < self.bytes_from(mip) as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        if self.desc.swizzle == Swizzle::LINEAR {
            let tiled_row_pitch = m.pitch as usize * n;
            let mh = m.height as usize;
            let same_pitch = row_pitch == tiled_row_pitch && mh > 1;
            let whole_slice_bytes = (mh - 1) * row_pitch + bytes;
            for z in 0..depth {
                let (s, _) = self.split(first + z);
                let tiled_base = (u64::from(s) * self.slice_size + m.offset) as usize;
                let lin_base = z as usize * depth_pitch;
                if same_pitch && tiled_base + whole_slice_bytes <= tiled_len && lin_base + whole_slice_bytes <= linear_len {
                    copy_run_unchecked::<DETILE>(src, dst, tiled_base, lin_base, whole_slice_bytes);
                } else {
                    for y in 0..mh {
                        copy_run::<DETILE>(
                            src,
                            dst,
                            tiled_base + y * tiled_row_pitch,
                            lin_base + y * row_pitch,
                            bytes,
                        );
                    }
                }
            }
            return Ok(());
        }
        if detile_avx2_enabled()
            && try_walk_tiles::<DETILE>(self, src, dst, m, first, depth, row_pitch, depth_pitch)
        {
            return Ok(());
        }
        let linear = self.desc.swizzle == Swizzle::LINEAR;
        let mr = if linear { None } else { Some(&self.mip_runs()[mip as usize]) };
        let copy_one_row = |src: &[u8], dst: &mut [u8], dst_base: usize, z: u32, y: u32| {
            let (s, inner) = self.split(first + z);
            let base = u64::from(s) * self.slice_size + m.offset;
            let linear_row = z as usize * depth_pitch + y as usize * row_pitch - dst_base;
            if linear {
                let tiled_row = base + u64::from(y) * u64::from(m.pitch) * n as u64;
                copy_run::<DETILE>(src, dst, tiled_row as usize, linear_row, bytes);
            } else {
                let mr = mr.unwrap();
                let tiled_row = (base + self.row(m, y, inner)) as usize;
                let (tiled_slice_len, linear_slice_len) = if DETILE {
                    (src.len(), dst.len())
                } else {
                    (dst.len(), src.len())
                };
                if tiled_row + mr.max_tiled_end <= tiled_slice_len
                    && linear_row + bytes <= linear_slice_len
                {
                    match mr.chunk_size {
                        8 => copy_uniform_unchecked::<8, DETILE>(
                            src,
                            dst,
                            &mr.uniform_offsets,
                            tiled_row,
                            linear_row,
                        ),
                        16 => copy_uniform_unchecked::<16, DETILE>(
                            src,
                            dst,
                            &mr.uniform_offsets,
                            tiled_row,
                            linear_row,
                        ),
                        32 => copy_uniform_unchecked::<32, DETILE>(
                            src,
                            dst,
                            &mr.uniform_offsets,
                            tiled_row,
                            linear_row,
                        ),
                        64 => copy_uniform_unchecked::<64, DETILE>(
                            src,
                            dst,
                            &mr.uniform_offsets,
                            tiled_row,
                            linear_row,
                        ),
                        128 => copy_uniform_unchecked::<128, DETILE>(
                            src,
                            dst,
                            &mr.uniform_offsets,
                            tiled_row,
                            linear_row,
                        ),
                        _ => {}
                    }
                    for &(t, l, len) in &mr.general {
                        copy_run_unchecked::<DETILE>(
                            src,
                            dst,
                            tiled_row + t as usize,
                            linear_row + l as usize,
                            len as usize,
                        );
                    }
                } else {
                    let step = usize::from(mr.chunk_size);
                    for (idx, &t) in mr.uniform_offsets.iter().enumerate() {
                        copy_run::<DETILE>(src, dst, tiled_row + t as usize, linear_row + idx * step, step);
                    }
                    for &(t, l, len) in &mr.general {
                        copy_run::<DETILE>(
                            src,
                            dst,
                            tiled_row + t as usize,
                            linear_row + l as usize,
                            len as usize,
                        );
                    }
                }
            }
        };

        // Run single-threaded within the calling detile worker: `dstorage` already
        // parallelizes across textures on dedicated worker threads, so spawning
        // brand-new OS threads via `std::thread::scope` per large texture caused
        // kernel thread-creation stalls and CPU oversubscription.
        let _ = (need, depth_pitch, row_pitch, bytes);
        for z in 0..depth {
            for y in 0..m.height {
                copy_one_row(src, dst, 0, z, y);
            }
        }
        Ok(())
    }
}

/// 2-row AVX2 detile/tile fast path for 4 KiB & 64 KiB non-XOR tiled textures
/// (including mip-tail levels; default ON; disable via `LARP_DETILE_AVX2=0`).
#[inline]
pub fn detile_avx2_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let v = STATE.load(Relaxed);
    if v != 0 {
        return v == 1;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = !matches!(
            std::env::var("LARP_DETILE_AVX2")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false")
        );
        STATE.store(if on { 1 } else { 2 }, Relaxed);
        on
    }
    init()
}

/// Zero-allocation stack plan for 4 KiB & 64 KiB non-XOR tiled textures
/// (`SW_4KB_S`, `SW_4KB_D`, `SW_64KB_S`, `SW_64KB_D`), including mip-tail levels
/// (`m.tail.is_some()`), across 1B/2B/4B/8B/16B elements (Bink Y/UV, BC1..BC7, RGBA8).
///
/// Processes consecutive row pairs `(y, y+1)` across tile columns so both halves
/// of every 64-byte micro-tile cache line are consumed in one visit while keeping
/// destination writes 100% sequential across 2 write-combining streams.
/// Hoists AVX2 feature detection outside the inner tile loops and uses
/// `layout.split(first + z)` for thick-3D correctness.
#[allow(clippy::too_many_arguments)]
fn try_walk_tiles<const DETILE: bool>(
    layout: &Layout,
    src: &[u8],
    dst: &mut [u8],
    m: &Mip,
    first: u32,
    depth: u32,
    row_pitch: usize,
    depth_pitch: usize,
) -> bool {
    const MAX_RUNS: usize = 128;
    const MAX_BH: usize = 256;

    let tile_bytes = layout.alignment as usize;
    if !matches!(tile_bytes, 256 | 4096 | 65536)
        || layout.desc.swizzle == Swizzle::LINEAR
        || layout.pattern[0].is_empty()
    {
        return false;
    }
    let tile_shift = tile_bytes.trailing_zeros() as usize;
    let n = layout.desc.element_bytes as usize;
    let [bw, bh, _] = layout.block;
    if !matches!(n, 1 | 2 | 4 | 8 | 16)
        || (bw as usize) > layout.pattern[0].len()
        || (bh as usize) > MAX_BH
        || (bh as usize) > layout.pattern[1].len()
        || (bw as usize) * n > 1024
    {
        return false;
    }

    let px = layout.pattern[0];
    let py = layout.pattern[1];
    let tiled_len = if DETILE { src.len() } else { dst.len() };
    let mut stack_cols = [0u16; MAX_RUNS];
    let mut stack_y = [0u16; MAX_BH];

    let (
        full_cols_slice,
        y_local_slice,
        chunk,
        col_or,
        y_or,
        pitch_blocks,
        full_tiles_x,
        rem_x,
        num_tiles_y,
        partial_full_chunks,
        partial_tail_len,
        partial_tail_lin,
        partial_tail_off,
        tiles_span_bytes,
        plan_contig_4rows_16b,
    ): (
        &[u16],
        &[u16],
        usize,
        u16,
        u32,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
    ) = if let Some(tail) = m.tail {
        let tx = tail.x as usize;
        let ty = tail.y as usize;
        let mw = m.width as usize;
        let mh = m.height as usize;
        if mw == 0 || mh == 0 || tx + mw > bw as usize || ty + mh > bh as usize {
            return false;
        }
        // Scan contiguous runs for `px[tx .. tx + mw]` inside the single tail block.
        let mut runs_len = 0usize;
        let mut chunk = 0usize;
        let mut col_or = 0u16;
        let mut partial_tail_len = 0usize;
        let mut partial_tail_lin = 0usize;
        let mut partial_tail_off = 0usize;
        {
            let mut first_lin = 0usize;
            let mut first_tiled = px[tx] as usize;
            for x in 1..mw {
                let off = px[tx + x] as usize;
                let at = x * n;
                if off != first_tiled + (at - first_lin) {
                    let run_len = at - first_lin;
                    if chunk == 0 {
                        if !matches!(run_len, 8 | 16 | 32 | 64) {
                            return false;
                        }
                        chunk = run_len;
                    } else if run_len != chunk {
                        return false;
                    }
                    if first_tiled >= tile_bytes || (first_tiled & (chunk - 1)) != 0 || runs_len >= MAX_RUNS {
                        return false;
                    }
                    stack_cols[runs_len] = first_tiled as u16;
                    col_or |= first_tiled as u16;
                    runs_len += 1;
                    first_tiled = off;
                    first_lin = at;
                }
            }
            let last_len = mw * n - first_lin;
            if chunk == 0 {
                if matches!(last_len, 8 | 16 | 32 | 64) && first_tiled < tile_bytes && (first_tiled & (last_len - 1)) == 0 {
                    chunk = last_len;
                    stack_cols[0] = first_tiled as u16;
                    col_or |= first_tiled as u16;
                    runs_len = 1;
                } else {
                    if first_tiled >= tile_bytes {
                        return false;
                    }
                    chunk = 1;
                    partial_tail_len = last_len;
                    partial_tail_lin = 0;
                    partial_tail_off = first_tiled;
                    col_or |= first_tiled as u16;
                }
            } else if last_len == chunk {
                if first_tiled >= tile_bytes || (first_tiled & (chunk - 1)) != 0 || runs_len >= MAX_RUNS {
                    return false;
                }
                stack_cols[runs_len] = first_tiled as u16;
                col_or |= first_tiled as u16;
                runs_len += 1;
            } else if last_len < chunk && first_tiled < tile_bytes {
                partial_tail_len = last_len;
                partial_tail_lin = first_lin;
                partial_tail_off = first_tiled;
                col_or |= first_tiled as u16;
            } else {
                return false;
            }
        }
        let mut y_or = 0u32;
        for y in 0..mh {
            let off = py[ty + y];
            if off >= tile_bytes as u32 {
                return false;
            }
            stack_y[y] = off as u16;
            y_or |= off;
        }
        if (chunk > 1 && (y_or & (chunk as u32 - 1)) != 0) || (y_or & u32::from(col_or)) != 0 {
            return false;
        }
        if partial_tail_len > 0 {
            let la = partial_tail_len.next_power_of_two();
            if la > tile_bytes
                || (y_or & (la as u32 - 1)) != 0
                || (partial_tail_off & (la - 1)) + partial_tail_len > la
            {
                return false;
            }
        }
        (
            &stack_cols[..runs_len],
            &stack_y[..mh],
            chunk,
            col_or,
            y_or,
            1usize,
            0usize,
            mw,
            1usize,
            runs_len,
            partial_tail_len,
            partial_tail_lin,
            partial_tail_off,
            tile_bytes,
            false,
        )
    } else {
        // O(1) precomputed static full-tile plan from `cached_pattern` (zero setup loops).
        let Some(plan) = layout.tile_plan else {
            return false;
        };
        let full_cols = plan.full_cols;
        let y_local = plan.y_local;
        let chunk = plan.chunk;
        let col_or = plan.col_or;
        let y_or = plan.y_or;

        let bw_shift = bw.trailing_zeros();
        let pitch_blocks = (m.pitch >> bw_shift) as usize;
        let full_tiles_x = (m.width >> bw_shift) as usize;
        let rem_x = (m.width & (bw - 1)) as usize;
        let num_tiles_x = full_tiles_x + usize::from(rem_x != 0);
        let num_tiles_y = (m.height as usize).div_ceil(bh as usize);
        if num_tiles_x == 0 || num_tiles_y == 0 || num_tiles_x > pitch_blocks {
            return false;
        }

        let rem_bytes = rem_x * n;
        let partial_full_chunks = rem_bytes / chunk;
        let partial_tail_len = rem_bytes % chunk;
        let partial_tail_lin = partial_full_chunks * chunk;
        let partial_tail_off = if partial_tail_len > 0 {
            if partial_full_chunks >= full_cols.len() {
                return false;
            }
            full_cols[partial_full_chunks] as usize
        } else {
            0
        };
        if partial_tail_len > 0 {
            let la = partial_tail_len.next_power_of_two();
            if la > tile_bytes
                || (y_or & (la as u32 - 1)) != 0
                || (partial_tail_off & (la - 1)) + partial_tail_len > la
            {
                return false;
            }
        }

        let tiles_span_bytes = match (num_tiles_y - 1)
            .checked_mul(pitch_blocks)
            .and_then(|v| v.checked_add(num_tiles_x))
            .and_then(|v| v.checked_shl(tile_shift as u32))
        {
            Some(v) => v,
            None => return false,
        };
        (
            full_cols,
            y_local,
            chunk,
            col_or,
            y_or,
            pitch_blocks,
            full_tiles_x,
            rem_x,
            num_tiles_y,
            partial_full_chunks,
            partial_tail_len,
            partial_tail_lin,
            partial_tail_off,
            tiles_span_bytes,
            plan.contig_4rows_16b,
        )
    };

    for z in 0..depth {
        let (s, inner) = layout.split(first + z);
        let base = (u64::from(s) * layout.slice_size + m.offset) as usize;
        if base.checked_add(tiles_span_bytes).is_none_or(|end| end > tiled_len) {
            return false;
        }
        let z_off = *layout.pattern[2].get(inner as usize).unwrap_or(&0);
        if z_off >= tile_bytes as u32
            || (chunk > 1 && (z_off & (chunk as u32 - 1)) != 0)
            || (z_off & u32::from(col_or)) != 0
            || (z_off & y_or) != 0
        {
            return false;
        }
        if partial_tail_len > 0 {
            let la = partial_tail_len.next_power_of_two();
            if (z_off & (la as u32 - 1)) != 0 {
                return false;
            }
        }
    }

    let partial_cols_slice = &full_cols_slice[..partial_full_chunks];
    let y_local = y_local_slice;
    let tile_row_bytes = bw as usize * n;
    #[cfg(target_arch = "x86_64")]
    let has_avx512 = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx512 = false;
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;

    for z in 0..depth {
        let (s, inner) = layout.split(first + z);
        let base = (u64::from(s) * layout.slice_size + m.offset) as usize;
        let z_off = layout.pattern[2][inner as usize] as usize;
        let z_lin = z as usize * depth_pitch;
        let can_4rows_16b = has_avx512 && plan_contig_4rows_16b && (z_off & 0x30) == 0;

        for by in 0..num_tiles_y {
            let y_start = by * bh as usize;
            let y_count = (m.height as usize - y_start).min(bh as usize);
            let row_tile_base = base + ((by * pitch_blocks) << tile_shift);

            let mut yl = 0usize;
            // 4-row AVX-512F 4x4 128-bit transpose fast path: visits each 64-byte
            // micro-tile cache line once (4 rows x 16B) and emits 64-byte full-line stores.
            #[cfg(target_arch = "x86_64")]
            if can_4rows_16b {
                while yl + 4 <= y_count {
                    let x0 = (y_local[yl] as usize) | z_off;
                    let lr0 = z_lin + (y_start + yl) * row_pitch;
                    let lr1 = lr0 + row_pitch;
                    let lr2 = lr1 + row_pitch;
                    let lr3 = lr2 + row_pitch;
                    // SAFETY: `has_avx512` + `contig_4rows_16b` + `(z_off & 0x30) == 0` verified,
                    // and upfront bounds proof guarantees all tile and linear accesses are in-bounds.
                    unsafe {
                        if DETILE {
                            detile_4rows_16b_tile_row_avx512(
                                src.as_ptr().add(row_tile_base),
                                dst.as_mut_ptr().add(lr0),
                                dst.as_mut_ptr().add(lr1),
                                dst.as_mut_ptr().add(lr2),
                                dst.as_mut_ptr().add(lr3),
                                full_cols_slice,
                                x0,
                                full_tiles_x,
                                tile_shift,
                                tile_row_bytes,
                            );
                        } else {
                            tile_4rows_16b_tile_row_avx512(
                                src.as_ptr().add(lr0),
                                src.as_ptr().add(lr1),
                                src.as_ptr().add(lr2),
                                src.as_ptr().add(lr3),
                                dst.as_mut_ptr().add(row_tile_base),
                                full_cols_slice,
                                x0,
                                full_tiles_x,
                                tile_shift,
                                tile_row_bytes,
                            );
                        }
                    }
                    if rem_x != 0 {
                        let bx = full_tiles_x;
                        let tile_base = row_tile_base + (bx << tile_shift);
                        let lx = bx * tile_row_bytes;
                        unsafe {
                            if DETILE {
                                if !partial_cols_slice.is_empty() {
                                    detile_4rows_16b_in_tile_avx512(
                                        src.as_ptr().add(tile_base),
                                        dst.as_mut_ptr().add(lr0 + lx),
                                        dst.as_mut_ptr().add(lr1 + lx),
                                        dst.as_mut_ptr().add(lr2 + lx),
                                        dst.as_mut_ptr().add(lr3 + lx),
                                        partial_cols_slice,
                                        x0,
                                    );
                                }
                                if partial_tail_len > 0 {
                                    let tp = src.as_ptr().add(tile_base + (partial_tail_off | x0));
                                    std::ptr::copy_nonoverlapping(tp, dst.as_mut_ptr().add(lr0 + lx + partial_tail_lin), partial_tail_len);
                                    std::ptr::copy_nonoverlapping(tp.add(16), dst.as_mut_ptr().add(lr1 + lx + partial_tail_lin), partial_tail_len);
                                    std::ptr::copy_nonoverlapping(tp.add(32), dst.as_mut_ptr().add(lr2 + lx + partial_tail_lin), partial_tail_len);
                                    std::ptr::copy_nonoverlapping(tp.add(48), dst.as_mut_ptr().add(lr3 + lx + partial_tail_lin), partial_tail_len);
                                }
                            } else {
                                if !partial_cols_slice.is_empty() {
                                    tile_4rows_16b_in_tile_avx512(
                                        src.as_ptr().add(lr0 + lx),
                                        src.as_ptr().add(lr1 + lx),
                                        src.as_ptr().add(lr2 + lx),
                                        src.as_ptr().add(lr3 + lx),
                                        dst.as_mut_ptr().add(tile_base),
                                        partial_cols_slice,
                                        x0,
                                    );
                                }
                                if partial_tail_len > 0 {
                                    let tp = dst.as_mut_ptr().add(tile_base + (partial_tail_off | x0));
                                    std::ptr::copy_nonoverlapping(src.as_ptr().add(lr0 + lx + partial_tail_lin), tp, partial_tail_len);
                                    std::ptr::copy_nonoverlapping(src.as_ptr().add(lr1 + lx + partial_tail_lin), tp.add(16), partial_tail_len);
                                    std::ptr::copy_nonoverlapping(src.as_ptr().add(lr2 + lx + partial_tail_lin), tp.add(32), partial_tail_len);
                                    std::ptr::copy_nonoverlapping(src.as_ptr().add(lr3 + lx + partial_tail_lin), tp.add(48), partial_tail_len);
                                }
                            }
                        }
                    }
                    yl += 4;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = can_4rows_16b;

            while yl + 2 <= y_count {
                let x0 = (y_local[yl] as usize) | z_off;
                let x1 = (y_local[yl + 1] as usize) | z_off;
                let lr0 = z_lin + (y_start + yl) * row_pitch;
                let lr1 = lr0 + row_pitch;

                // Hoist ISA + chunk dispatch across all `bx in 0..full_tiles_x`.
                if full_tiles_x > 0 {
                    // SAFETY: upfront bounds, alignment & disjoint-bit proof guarantees all accesses are in-bounds.
                    unsafe {
                        if DETILE {
                            detile_2rows_tile_row(
                                src.as_ptr().add(row_tile_base),
                                dst.as_mut_ptr().add(lr0),
                                dst.as_mut_ptr().add(lr1),
                                full_cols_slice,
                                col_or,
                                x0,
                                x1,
                                chunk,
                                full_tiles_x,
                                tile_shift,
                                tile_row_bytes,
                                has_avx512,
                                has_avx2,
                            );
                        } else {
                            tile_2rows_tile_row(
                                src.as_ptr().add(lr0),
                                src.as_ptr().add(lr1),
                                dst.as_mut_ptr().add(row_tile_base),
                                full_cols_slice,
                                col_or,
                                x0,
                                x1,
                                chunk,
                                full_tiles_x,
                                tile_shift,
                                tile_row_bytes,
                                has_avx512,
                                has_avx2,
                            );
                        }
                    }
                }

                if rem_x != 0 {
                    let bx = full_tiles_x;
                    let tile_base = row_tile_base + (bx << tile_shift);
                    let lx = bx * tile_row_bytes;
                    // SAFETY: upfront proof guarantees partial tile chunks and tail are in-bounds.
                    unsafe {
                        if DETILE {
                            if !partial_cols_slice.is_empty() {
                                detile_2rows_in_tile_64kb(
                                    src.as_ptr().add(tile_base),
                                    dst.as_mut_ptr().add(lr0 + lx),
                                    dst.as_mut_ptr().add(lr1 + lx),
                                    partial_cols_slice,
                                    col_or,
                                    x0,
                                    x1,
                                    chunk,
                                    has_avx512,
                                    has_avx2,
                                );
                            }
                            if partial_tail_len > 0 {
                                let tp = src.as_ptr().add(tile_base);
                                std::ptr::copy_nonoverlapping(
                                    tp.add(partial_tail_off | x0),
                                    dst.as_mut_ptr().add(lr0 + lx + partial_tail_lin),
                                    partial_tail_len,
                                );
                                std::ptr::copy_nonoverlapping(
                                    tp.add(partial_tail_off | x1),
                                    dst.as_mut_ptr().add(lr1 + lx + partial_tail_lin),
                                    partial_tail_len,
                                );
                            }
                        } else {
                            if !partial_cols_slice.is_empty() {
                                tile_2rows_in_tile_64kb(
                                    src.as_ptr().add(lr0 + lx),
                                    src.as_ptr().add(lr1 + lx),
                                    dst.as_mut_ptr().add(tile_base),
                                    partial_cols_slice,
                                    col_or,
                                    x0,
                                    x1,
                                    chunk,
                                    has_avx512,
                                    has_avx2,
                                );
                            }
                            if partial_tail_len > 0 {
                                let tp = dst.as_mut_ptr().add(tile_base);
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr().add(lr0 + lx + partial_tail_lin),
                                    tp.add(partial_tail_off | x0),
                                    partial_tail_len,
                                );
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr().add(lr1 + lx + partial_tail_lin),
                                    tp.add(partial_tail_off | x1),
                                    partial_tail_len,
                                );
                            }
                        }
                    }
                }
                yl += 2;
            }

            while yl < y_count {
                let x0 = (y_local[yl] as usize) | z_off;
                let lr0 = z_lin + (y_start + yl) * row_pitch;
                for bx in 0..full_tiles_x {
                    let tile_base = row_tile_base + (bx << tile_shift);
                    let lx = bx * tile_row_bytes;
                    // SAFETY: upfront bounds proof guarantees all accesses are in-bounds.
                    unsafe {
                        if DETILE {
                            detile_1row_in_tile_64kb(
                                src.as_ptr().add(tile_base),
                                dst.as_mut_ptr().add(lr0 + lx),
                                full_cols_slice,
                                x0,
                                chunk,
                            );
                        } else {
                            tile_1row_in_tile_64kb(
                                src.as_ptr().add(lr0 + lx),
                                dst.as_mut_ptr().add(tile_base),
                                full_cols_slice,
                                x0,
                                chunk,
                            );
                        }
                    }
                }
                if rem_x != 0 {
                    let bx = full_tiles_x;
                    let tile_base = row_tile_base + (bx << tile_shift);
                    let lx = bx * tile_row_bytes;
                    // SAFETY: upfront bounds proof guarantees partial tile accesses are in-bounds.
                    unsafe {
                        if DETILE {
                            if !partial_cols_slice.is_empty() {
                                detile_1row_in_tile_64kb(
                                    src.as_ptr().add(tile_base),
                                    dst.as_mut_ptr().add(lr0 + lx),
                                    partial_cols_slice,
                                    x0,
                                    chunk,
                                );
                            }
                            if partial_tail_len > 0 {
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr().add(tile_base + (partial_tail_off | x0)),
                                    dst.as_mut_ptr().add(lr0 + lx + partial_tail_lin),
                                    partial_tail_len,
                                );
                            }
                        } else {
                            if !partial_cols_slice.is_empty() {
                                tile_1row_in_tile_64kb(
                                    src.as_ptr().add(lr0 + lx),
                                    dst.as_mut_ptr().add(tile_base),
                                    partial_cols_slice,
                                    x0,
                                    chunk,
                                );
                            }
                            if partial_tail_len > 0 {
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr().add(lr0 + lx + partial_tail_lin),
                                    dst.as_mut_ptr().add(tile_base + (partial_tail_off | x0)),
                                    partial_tail_len,
                                );
                            }
                        }
                    }
                }
                yl += 1;
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn detile_4rows_16b_in_tile_avx512(
    tile_ptr: *const u8,
    mut d0: *mut u8,
    mut d1: *mut u8,
    mut d2: *mut u8,
    mut d3: *mut u8,
    col_offsets: &[u16],
    x0: usize,
) {
    use std::arch::x86_64::*;
    let len = col_offsets.len();
    let mut i = 0usize;
    unsafe {
        // 4x4 transpose of 128-bit lanes across 4 full 64B micro-tile cache lines.
        while i + 4 <= len {
            let o0 = *col_offsets.get_unchecked(i) as usize;
            let o1 = *col_offsets.get_unchecked(i + 1) as usize;
            let o2 = *col_offsets.get_unchecked(i + 2) as usize;
            let o3 = *col_offsets.get_unchecked(i + 3) as usize;
            let c0 = _mm512_loadu_si512(tile_ptr.add(o0 | x0).cast());
            let c1 = _mm512_loadu_si512(tile_ptr.add(o1 | x0).cast());
            let c2 = _mm512_loadu_si512(tile_ptr.add(o2 | x0).cast());
            let c3 = _mm512_loadu_si512(tile_ptr.add(o3 | x0).cast());
            let t0 = _mm512_shuffle_i64x2::<0x44>(c0, c1);
            let t1 = _mm512_shuffle_i64x2::<0xEE>(c0, c1);
            let t2 = _mm512_shuffle_i64x2::<0x44>(c2, c3);
            let t3 = _mm512_shuffle_i64x2::<0xEE>(c2, c3);
            _mm512_storeu_si512(d0.cast(), _mm512_shuffle_i64x2::<0x88>(t0, t2));
            _mm512_storeu_si512(d1.cast(), _mm512_shuffle_i64x2::<0xDD>(t0, t2));
            _mm512_storeu_si512(d2.cast(), _mm512_shuffle_i64x2::<0x88>(t1, t3));
            _mm512_storeu_si512(d3.cast(), _mm512_shuffle_i64x2::<0xDD>(t1, t3));
            d0 = d0.add(64);
            d1 = d1.add(64);
            d2 = d2.add(64);
            d3 = d3.add(64);
            i += 4;
        }
        while i < len {
            let s = tile_ptr.add((*col_offsets.get_unchecked(i) as usize) | x0);
            _mm_storeu_si128(d0.cast(), _mm_loadu_si128(s.cast()));
            _mm_storeu_si128(d1.cast(), _mm_loadu_si128(s.add(16).cast()));
            _mm_storeu_si128(d2.cast(), _mm_loadu_si128(s.add(32).cast()));
            _mm_storeu_si128(d3.cast(), _mm_loadu_si128(s.add(48).cast()));
            d0 = d0.add(16);
            d1 = d1.add(16);
            d2 = d2.add(16);
            d3 = d3.add(16);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn detile_4rows_16b_tile_row_avx512(
    row_tile_ptr: *const u8,
    d0: *mut u8,
    d1: *mut u8,
    d2: *mut u8,
    d3: *mut u8,
    col_offsets: &[u16],
    x0: usize,
    full_tiles_x: usize,
    tile_shift: usize,
    tile_row_bytes: usize,
) {
    for bx in 0..full_tiles_x {
        let lx = bx * tile_row_bytes;
        unsafe {
            detile_4rows_16b_in_tile_avx512(
                row_tile_ptr.add(bx << tile_shift),
                d0.add(lx),
                d1.add(lx),
                d2.add(lx),
                d3.add(lx),
                col_offsets,
                x0,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn tile_4rows_16b_in_tile_avx512(
    mut s0: *const u8,
    mut s1: *const u8,
    mut s2: *const u8,
    mut s3: *const u8,
    tile_ptr: *mut u8,
    col_offsets: &[u16],
    x0: usize,
) {
    use std::arch::x86_64::*;
    let len = col_offsets.len();
    let mut i = 0usize;
    unsafe {
        while i + 4 <= len {
            let o0 = *col_offsets.get_unchecked(i) as usize;
            let o1 = *col_offsets.get_unchecked(i + 1) as usize;
            let o2 = *col_offsets.get_unchecked(i + 2) as usize;
            let o3 = *col_offsets.get_unchecked(i + 3) as usize;
            let r0 = _mm512_loadu_si512(s0.cast());
            let r1 = _mm512_loadu_si512(s1.cast());
            let r2 = _mm512_loadu_si512(s2.cast());
            let r3 = _mm512_loadu_si512(s3.cast());
            let t0 = _mm512_shuffle_i64x2::<0x44>(r0, r1);
            let t1 = _mm512_shuffle_i64x2::<0xEE>(r0, r1);
            let t2 = _mm512_shuffle_i64x2::<0x44>(r2, r3);
            let t3 = _mm512_shuffle_i64x2::<0xEE>(r2, r3);
            _mm512_storeu_si512(tile_ptr.add(o0 | x0).cast(), _mm512_shuffle_i64x2::<0x88>(t0, t2));
            _mm512_storeu_si512(tile_ptr.add(o1 | x0).cast(), _mm512_shuffle_i64x2::<0xDD>(t0, t2));
            _mm512_storeu_si512(tile_ptr.add(o2 | x0).cast(), _mm512_shuffle_i64x2::<0x88>(t1, t3));
            _mm512_storeu_si512(tile_ptr.add(o3 | x0).cast(), _mm512_shuffle_i64x2::<0xDD>(t1, t3));
            s0 = s0.add(64);
            s1 = s1.add(64);
            s2 = s2.add(64);
            s3 = s3.add(64);
            i += 4;
        }
        while i < len {
            let d = tile_ptr.add((*col_offsets.get_unchecked(i) as usize) | x0);
            _mm_storeu_si128(d.cast(), _mm_loadu_si128(s0.cast()));
            _mm_storeu_si128(d.add(16).cast(), _mm_loadu_si128(s1.cast()));
            _mm_storeu_si128(d.add(32).cast(), _mm_loadu_si128(s2.cast()));
            _mm_storeu_si128(d.add(48).cast(), _mm_loadu_si128(s3.cast()));
            s0 = s0.add(16);
            s1 = s1.add(16);
            s2 = s2.add(16);
            s3 = s3.add(16);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn tile_4rows_16b_tile_row_avx512(
    s0: *const u8,
    s1: *const u8,
    s2: *const u8,
    s3: *const u8,
    row_tile_ptr: *mut u8,
    col_offsets: &[u16],
    x0: usize,
    full_tiles_x: usize,
    tile_shift: usize,
    tile_row_bytes: usize,
) {
    for bx in 0..full_tiles_x {
        let lx = bx * tile_row_bytes;
        unsafe {
            tile_4rows_16b_in_tile_avx512(
                s0.add(lx),
                s1.add(lx),
                s2.add(lx),
                s3.add(lx),
                row_tile_ptr.add(bx << tile_shift),
                col_offsets,
                x0,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn detile_2rows_chunk32_contig_avx512(
    tile_ptr: *const u8,
    mut d0: *mut u8,
    mut d1: *mut u8,
    col_offsets: &[u16],
    x0: usize,
) {
    use std::arch::x86_64::*;
    let len = col_offsets.len();
    let mut i = 0usize;
    unsafe {
        while i + 2 <= len {
            let o0 = *col_offsets.get_unchecked(i) as usize;
            let o1 = *col_offsets.get_unchecked(i + 1) as usize;
            let v0 = _mm512_loadu_si512(tile_ptr.add(o0 | x0).cast());
            let v1 = _mm512_loadu_si512(tile_ptr.add(o1 | x0).cast());
            _mm512_storeu_si512(d0.cast(), _mm512_shuffle_i64x2::<0x44>(v0, v1));
            _mm512_storeu_si512(d1.cast(), _mm512_shuffle_i64x2::<0xEE>(v0, v1));
            d0 = d0.add(64);
            d1 = d1.add(64);
            i += 2;
        }
        if i < len {
            let s = tile_ptr.add((*col_offsets.get_unchecked(i) as usize) | x0);
            _mm256_storeu_si256(d0.cast(), _mm256_loadu_si256(s.cast()));
            _mm256_storeu_si256(d1.cast(), _mm256_loadu_si256(s.add(32).cast()));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments, clippy::incompatible_msrv)]
unsafe fn tile_2rows_chunk32_contig_avx512(
    mut s0: *const u8,
    mut s1: *const u8,
    tile_ptr: *mut u8,
    col_offsets: &[u16],
    x0: usize,
) {
    use std::arch::x86_64::*;
    let len = col_offsets.len();
    let mut i = 0usize;
    unsafe {
        while i + 2 <= len {
            let o0 = *col_offsets.get_unchecked(i) as usize;
            let o1 = *col_offsets.get_unchecked(i + 1) as usize;
            let r0 = _mm512_loadu_si512(s0.cast());
            let r1 = _mm512_loadu_si512(s1.cast());
            _mm512_storeu_si512(tile_ptr.add(o0 | x0).cast(), _mm512_shuffle_i64x2::<0x44>(r0, r1));
            _mm512_storeu_si512(tile_ptr.add(o1 | x0).cast(), _mm512_shuffle_i64x2::<0xEE>(r0, r1));
            s0 = s0.add(64);
            s1 = s1.add(64);
            i += 2;
        }
        if i < len {
            let d = tile_ptr.add((*col_offsets.get_unchecked(i) as usize) | x0);
            _mm256_storeu_si256(d.cast(), _mm256_loadu_si256(s0.cast()));
            _mm256_storeu_si256(d.add(32).cast(), _mm256_loadu_si256(s1.cast()));
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn detile_2rows_tile_row(
    row_tile_ptr: *const u8,
    d0: *mut u8,
    d1: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
    full_tiles_x: usize,
    tile_shift: usize,
    tile_row_bytes: usize,
    has_avx512: bool,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512 && chunk == 32 && (col_or & 0x20) == 0 && (x0 & 0x20) == 0 && x1 == (x0 | 0x20) {
        for bx in 0..full_tiles_x {
            let lx = bx * tile_row_bytes;
            unsafe {
                detile_2rows_chunk32_contig_avx512(
                    row_tile_ptr.add(bx << tile_shift),
                    d0.add(lx),
                    d1.add(lx),
                    col_offsets,
                    x0,
                );
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        unsafe {
            detile_2rows_tile_row_avx2(
                row_tile_ptr,
                d0,
                d1,
                col_offsets,
                col_or,
                x0,
                x1,
                chunk,
                full_tiles_x,
                tile_shift,
                tile_row_bytes,
            );
        }
        return;
    }
    let _ = (col_or, has_avx512, has_avx2);
    for bx in 0..full_tiles_x {
        let tile_ptr = unsafe { row_tile_ptr.add(bx << tile_shift) };
        let lx = bx * tile_row_bytes;
        let (mut p0, mut p1) = unsafe { (d0.add(lx), d1.add(lx)) };
        unsafe {
            for &off in col_offsets {
                let o = off as usize;
                std::ptr::copy_nonoverlapping(tile_ptr.add(o | x0), p0, chunk);
                std::ptr::copy_nonoverlapping(tile_ptr.add(o | x1), p1, chunk);
                p0 = p0.add(chunk);
                p1 = p1.add(chunk);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn detile_2rows_tile_row_avx2(
    row_tile_ptr: *const u8,
    d0: *mut u8,
    d1: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
    full_tiles_x: usize,
    tile_shift: usize,
    tile_row_bytes: usize,
) {
    for bx in 0..full_tiles_x {
        let lx = bx * tile_row_bytes;
        unsafe {
            detile_2rows_in_tile_64kb_avx2(
                row_tile_ptr.add(bx << tile_shift),
                d0.add(lx),
                d1.add(lx),
                col_offsets,
                col_or,
                x0,
                x1,
                chunk,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn tile_2rows_tile_row(
    s0: *const u8,
    s1: *const u8,
    row_tile_ptr: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
    full_tiles_x: usize,
    tile_shift: usize,
    tile_row_bytes: usize,
    has_avx512: bool,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512 && chunk == 32 && (col_or & 0x20) == 0 && (x0 & 0x20) == 0 && x1 == (x0 | 0x20) {
        for bx in 0..full_tiles_x {
            let lx = bx * tile_row_bytes;
            unsafe {
                tile_2rows_chunk32_contig_avx512(
                    s0.add(lx),
                    s1.add(lx),
                    row_tile_ptr.add(bx << tile_shift),
                    col_offsets,
                    x0,
                );
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        unsafe {
            tile_2rows_tile_row_avx2(
                s0,
                s1,
                row_tile_ptr,
                col_offsets,
                col_or,
                x0,
                x1,
                chunk,
                full_tiles_x,
                tile_shift,
                tile_row_bytes,
            );
        }
        return;
    }
    let _ = (col_or, has_avx512, has_avx2);
    for bx in 0..full_tiles_x {
        let tile_ptr = unsafe { row_tile_ptr.add(bx << tile_shift) };
        let lx = bx * tile_row_bytes;
        let (mut p0, mut p1) = unsafe { (s0.add(lx), s1.add(lx)) };
        unsafe {
            for &off in col_offsets {
                let o = off as usize;
                std::ptr::copy_nonoverlapping(p0, tile_ptr.add(o | x0), chunk);
                std::ptr::copy_nonoverlapping(p1, tile_ptr.add(o | x1), chunk);
                p0 = p0.add(chunk);
                p1 = p1.add(chunk);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_2rows_tile_row_avx2(
    s0: *const u8,
    s1: *const u8,
    row_tile_ptr: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
    full_tiles_x: usize,
    tile_shift: usize,
    tile_row_bytes: usize,
) {
    for bx in 0..full_tiles_x {
        let lx = bx * tile_row_bytes;
        unsafe {
            tile_2rows_in_tile_64kb_avx2(
                s0.add(lx),
                s1.add(lx),
                row_tile_ptr.add(bx << tile_shift),
                col_offsets,
                col_or,
                x0,
                x1,
                chunk,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn detile_2rows_in_tile_64kb(
    tile_ptr: *const u8,
    d0: *mut u8,
    d1: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
    has_avx512: bool,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512 && chunk == 32 && (col_or & 0x20) == 0 && (x0 & 0x20) == 0 && x1 == (x0 | 0x20) {
        unsafe {
            detile_2rows_chunk32_contig_avx512(tile_ptr, d0, d1, col_offsets, x0);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2 and upfront bounds proof.
        unsafe {
            detile_2rows_in_tile_64kb_avx2(tile_ptr, d0, d1, col_offsets, col_or, x0, x1, chunk);
        }
        return;
    }
    let _ = (col_or, has_avx512, has_avx2);
    let (mut d0, mut d1) = (d0, d1);
    // SAFETY: upfront bounds proof guarantees all accesses are in-bounds.
    unsafe {
        for &off in col_offsets {
            let o = off as usize;
            std::ptr::copy_nonoverlapping(tile_ptr.add(o | x0), d0, chunk);
            std::ptr::copy_nonoverlapping(tile_ptr.add(o | x1), d1, chunk);
            d0 = d0.add(chunk);
            d1 = d1.add(chunk);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn detile_2rows_in_tile_64kb_avx2(
    tile_ptr: *const u8,
    mut d0: *mut u8,
    mut d1: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller verified AVX2 and upfront bounds proof.
    unsafe {
        let len = col_offsets.len();
        match chunk {
            32 => {
                if (col_or & 0x20) == 0 && (x0 & 0x20) == 0 && x1 == (x0 | 0x20) {
                    for &off in col_offsets {
                        let s = tile_ptr.add((off as usize) | x0);
                        let v0 = _mm256_loadu_si256(s.cast());
                        let v1 = _mm256_loadu_si256(s.add(32).cast());
                        _mm256_storeu_si256(d0.cast(), v0);
                        _mm256_storeu_si256(d1.cast(), v1);
                        d0 = d0.add(32);
                        d1 = d1.add(32);
                    }
                } else {
                    for &off in col_offsets {
                        let o = off as usize;
                        let v0 = _mm256_loadu_si256(tile_ptr.add(o | x0).cast());
                        let v1 = _mm256_loadu_si256(tile_ptr.add(o | x1).cast());
                        _mm256_storeu_si256(d0.cast(), v0);
                        _mm256_storeu_si256(d1.cast(), v1);
                        d0 = d0.add(32);
                        d1 = d1.add(32);
                    }
                }
            }
            16 => {
                let mut i = 0usize;
                if (col_or & 0x10) == 0 && (x0 & 0x10) == 0 && x1 == (x0 | 0x10) {
                    while i + 2 <= len {
                        let o0 = *col_offsets.get_unchecked(i) as usize;
                        let o1 = *col_offsets.get_unchecked(i + 1) as usize;
                        let v0 = _mm256_loadu_si256(tile_ptr.add(o0 | x0).cast());
                        let v1 = _mm256_loadu_si256(tile_ptr.add(o1 | x0).cast());
                        let r0 = _mm256_permute2x128_si256::<0x20>(v0, v1);
                        let r1 = _mm256_permute2x128_si256::<0x31>(v0, v1);
                        _mm256_storeu_si256(d0.cast(), r0);
                        _mm256_storeu_si256(d1.cast(), r1);
                        d0 = d0.add(32);
                        d1 = d1.add(32);
                        i += 2;
                    }
                    if i < len {
                        let o = *col_offsets.get_unchecked(i) as usize;
                        let v = _mm256_loadu_si256(tile_ptr.add(o | x0).cast());
                        _mm_storeu_si128(d0.cast(), _mm256_castsi256_si128(v));
                        _mm_storeu_si128(d1.cast(), _mm256_extracti128_si256::<1>(v));
                    }
                } else {
                    while i + 2 <= len {
                        let o0 = *col_offsets.get_unchecked(i) as usize;
                        let o1 = *col_offsets.get_unchecked(i + 1) as usize;
                        let a0 = _mm_loadu_si128(tile_ptr.add(o0 | x0).cast());
                        let a1 = _mm_loadu_si128(tile_ptr.add(o1 | x0).cast());
                        let b0 = _mm_loadu_si128(tile_ptr.add(o0 | x1).cast());
                        let b1 = _mm_loadu_si128(tile_ptr.add(o1 | x1).cast());
                        _mm256_storeu_si256(d0.cast(), _mm256_set_m128i(a1, a0));
                        _mm256_storeu_si256(d1.cast(), _mm256_set_m128i(b1, b0));
                        d0 = d0.add(32);
                        d1 = d1.add(32);
                        i += 2;
                    }
                    if i < len {
                        let o = *col_offsets.get_unchecked(i) as usize;
                        _mm_storeu_si128(d0.cast(), _mm_loadu_si128(tile_ptr.add(o | x0).cast()));
                        _mm_storeu_si128(d1.cast(), _mm_loadu_si128(tile_ptr.add(o | x1).cast()));
                    }
                }
            }
            64 => {
                for &off in col_offsets {
                    let o = off as usize;
                    let s0 = tile_ptr.add(o | x0);
                    let s1 = tile_ptr.add(o | x1);
                    let a0 = _mm256_loadu_si256(s0.cast());
                    let a1 = _mm256_loadu_si256(s0.add(32).cast());
                    let b0 = _mm256_loadu_si256(s1.cast());
                    let b1 = _mm256_loadu_si256(s1.add(32).cast());
                    _mm256_storeu_si256(d0.cast(), a0);
                    _mm256_storeu_si256(d0.add(32).cast(), a1);
                    _mm256_storeu_si256(d1.cast(), b0);
                    _mm256_storeu_si256(d1.add(32).cast(), b1);
                    d0 = d0.add(64);
                    d1 = d1.add(64);
                }
            }
            8 => {
                let mut i = 0usize;
                if (col_or & 0x08) == 0 && (x0 & 0x08) == 0 && x1 == (x0 | 0x08) {
                    while i + 4 <= len {
                        let o0 = *col_offsets.get_unchecked(i) as usize;
                        let o1 = *col_offsets.get_unchecked(i + 1) as usize;
                        let o2 = *col_offsets.get_unchecked(i + 2) as usize;
                        let o3 = *col_offsets.get_unchecked(i + 3) as usize;
                        let p0 = _mm_loadu_si128(tile_ptr.add(o0 | x0).cast());
                        let p1 = _mm_loadu_si128(tile_ptr.add(o1 | x0).cast());
                        let p2 = _mm_loadu_si128(tile_ptr.add(o2 | x0).cast());
                        let p3 = _mm_loadu_si128(tile_ptr.add(o3 | x0).cast());
                        let r0_lo = _mm_unpacklo_epi64(p0, p1);
                        let r1_lo = _mm_unpackhi_epi64(p0, p1);
                        let r0_hi = _mm_unpacklo_epi64(p2, p3);
                        let r1_hi = _mm_unpackhi_epi64(p2, p3);
                        _mm256_storeu_si256(d0.cast(), _mm256_set_m128i(r0_hi, r0_lo));
                        _mm256_storeu_si256(d1.cast(), _mm256_set_m128i(r1_hi, r1_lo));
                        d0 = d0.add(32);
                        d1 = d1.add(32);
                        i += 4;
                    }
                } else {
                    while i + 4 <= len {
                        let o0 = *col_offsets.get_unchecked(i) as usize;
                        let o1 = *col_offsets.get_unchecked(i + 1) as usize;
                        let o2 = *col_offsets.get_unchecked(i + 2) as usize;
                        let o3 = *col_offsets.get_unchecked(i + 3) as usize;
                        let a0 = tile_ptr.add(o0 | x0).cast::<i64>().read_unaligned();
                        let a1 = tile_ptr.add(o1 | x0).cast::<i64>().read_unaligned();
                        let a2 = tile_ptr.add(o2 | x0).cast::<i64>().read_unaligned();
                        let a3 = tile_ptr.add(o3 | x0).cast::<i64>().read_unaligned();
                        let b0 = tile_ptr.add(o0 | x1).cast::<i64>().read_unaligned();
                        let b1 = tile_ptr.add(o1 | x1).cast::<i64>().read_unaligned();
                        let b2 = tile_ptr.add(o2 | x1).cast::<i64>().read_unaligned();
                        let b3 = tile_ptr.add(o3 | x1).cast::<i64>().read_unaligned();
                        _mm256_storeu_si256(d0.cast(), _mm256_set_epi64x(a3, a2, a1, a0));
                        _mm256_storeu_si256(d1.cast(), _mm256_set_epi64x(b3, b2, b1, b0));
                        d0 = d0.add(32);
                        d1 = d1.add(32);
                        i += 4;
                    }
                }
                while i < len {
                    let o = *col_offsets.get_unchecked(i) as usize;
                    d0.cast::<u64>()
                        .write_unaligned(tile_ptr.add(o | x0).cast::<u64>().read_unaligned());
                    d1.cast::<u64>()
                        .write_unaligned(tile_ptr.add(o | x1).cast::<u64>().read_unaligned());
                    d0 = d0.add(8);
                    d1 = d1.add(8);
                    i += 1;
                }
            }
            _ => {
                for &off in col_offsets {
                    let o = off as usize;
                    std::ptr::copy_nonoverlapping(tile_ptr.add(o | x0), d0, chunk);
                    std::ptr::copy_nonoverlapping(tile_ptr.add(o | x1), d1, chunk);
                    d0 = d0.add(chunk);
                    d1 = d1.add(chunk);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn detile_1row_in_tile_64kb(
    tile_ptr: *const u8,
    mut d0: *mut u8,
    col_offsets: &[u16],
    x0: usize,
    chunk: usize,
) {
    // SAFETY: upfront bounds proof guarantees all accesses are in-bounds.
    unsafe {
        for &off in col_offsets {
            std::ptr::copy_nonoverlapping(tile_ptr.add((off as usize) | x0), d0, chunk);
            d0 = d0.add(chunk);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn tile_2rows_in_tile_64kb(
    s0: *const u8,
    s1: *const u8,
    tile_ptr: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
    has_avx512: bool,
    has_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512 && chunk == 32 && (col_or & 0x20) == 0 && (x0 & 0x20) == 0 && x1 == (x0 | 0x20) {
        unsafe {
            tile_2rows_chunk32_contig_avx512(s0, s1, tile_ptr, col_offsets, x0);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2 and upfront bounds proof.
        unsafe {
            tile_2rows_in_tile_64kb_avx2(s0, s1, tile_ptr, col_offsets, col_or, x0, x1, chunk);
        }
        return;
    }
    let _ = (col_or, has_avx512, has_avx2);
    let (mut s0, mut s1) = (s0, s1);
    // SAFETY: upfront bounds proof guarantees all accesses are in-bounds.
    unsafe {
        for &off in col_offsets {
            let o = off as usize;
            std::ptr::copy_nonoverlapping(s0, tile_ptr.add(o | x0), chunk);
            std::ptr::copy_nonoverlapping(s1, tile_ptr.add(o | x1), chunk);
            s0 = s0.add(chunk);
            s1 = s1.add(chunk);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_2rows_in_tile_64kb_avx2(
    mut s0: *const u8,
    mut s1: *const u8,
    tile_ptr: *mut u8,
    col_offsets: &[u16],
    col_or: u16,
    x0: usize,
    x1: usize,
    chunk: usize,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller verified AVX2 and upfront bounds proof.
    unsafe {
        let len = col_offsets.len();
        match chunk {
            32 => {
                if (col_or & 0x20) == 0 && (x0 & 0x20) == 0 && x1 == (x0 | 0x20) {
                    for &off in col_offsets {
                        let d = tile_ptr.add((off as usize) | x0);
                        let v0 = _mm256_loadu_si256(s0.cast());
                        let v1 = _mm256_loadu_si256(s1.cast());
                        _mm256_storeu_si256(d.cast(), v0);
                        _mm256_storeu_si256(d.add(32).cast(), v1);
                        s0 = s0.add(32);
                        s1 = s1.add(32);
                    }
                } else {
                    for &off in col_offsets {
                        let o = off as usize;
                        let v0 = _mm256_loadu_si256(s0.cast());
                        let v1 = _mm256_loadu_si256(s1.cast());
                        _mm256_storeu_si256(tile_ptr.add(o | x0).cast(), v0);
                        _mm256_storeu_si256(tile_ptr.add(o | x1).cast(), v1);
                        s0 = s0.add(32);
                        s1 = s1.add(32);
                    }
                }
            }
            16 => {
                let mut i = 0usize;
                if (col_or & 0x10) == 0 && (x0 & 0x10) == 0 && x1 == (x0 | 0x10) {
                    while i + 2 <= len {
                        let o0 = *col_offsets.get_unchecked(i) as usize;
                        let o1 = *col_offsets.get_unchecked(i + 1) as usize;
                        let r0 = _mm256_loadu_si256(s0.cast());
                        let r1 = _mm256_loadu_si256(s1.cast());
                        let v0 = _mm256_permute2x128_si256::<0x20>(r0, r1);
                        let v1 = _mm256_permute2x128_si256::<0x31>(r0, r1);
                        _mm256_storeu_si256(tile_ptr.add(o0 | x0).cast(), v0);
                        _mm256_storeu_si256(tile_ptr.add(o1 | x0).cast(), v1);
                        s0 = s0.add(32);
                        s1 = s1.add(32);
                        i += 2;
                    }
                    if i < len {
                        let o = *col_offsets.get_unchecked(i) as usize;
                        let a = _mm_loadu_si128(s0.cast());
                        let b = _mm_loadu_si128(s1.cast());
                        _mm256_storeu_si256(tile_ptr.add(o | x0).cast(), _mm256_set_m128i(b, a));
                    }
                } else {
                    for &off in col_offsets {
                        let o = off as usize;
                        let a = _mm_loadu_si128(s0.cast());
                        let b = _mm_loadu_si128(s1.cast());
                        _mm_storeu_si128(tile_ptr.add(o | x0).cast(), a);
                        _mm_storeu_si128(tile_ptr.add(o | x1).cast(), b);
                        s0 = s0.add(16);
                        s1 = s1.add(16);
                    }
                }
            }
            _ => {
                for &off in col_offsets {
                    let o = off as usize;
                    std::ptr::copy_nonoverlapping(s0, tile_ptr.add(o | x0), chunk);
                    std::ptr::copy_nonoverlapping(s1, tile_ptr.add(o | x1), chunk);
                    s0 = s0.add(chunk);
                    s1 = s1.add(chunk);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn tile_1row_in_tile_64kb(
    mut s0: *const u8,
    tile_ptr: *mut u8,
    col_offsets: &[u16],
    x0: usize,
    chunk: usize,
) {
    // SAFETY: upfront bounds proof guarantees all accesses are in-bounds.
    unsafe {
        for &off in col_offsets {
            std::ptr::copy_nonoverlapping(s0, tile_ptr.add((off as usize) | x0), chunk);
            s0 = s0.add(chunk);
        }
    }
}

#[allow(dead_code)]
const DETILE_HELPERS: usize = 3;
#[allow(dead_code)]
static DETILE_HELPERS_BUSY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[allow(dead_code)]
struct DetileHelpers(usize);

#[allow(dead_code)]
impl DetileHelpers {
    fn take(want: usize) -> Self {
        use std::sync::atomic::Ordering;
        if want == 0 {
            return Self(0);
        }
        let mut now = DETILE_HELPERS_BUSY.load(Ordering::Relaxed);
        loop {
            let n = want.min(DETILE_HELPERS.saturating_sub(now));
            if n == 0 {
                return Self(0);
            }
            match DETILE_HELPERS_BUSY.compare_exchange_weak(now, now + n, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Self(n),
                Err(seen) => now = seen,
            }
        }
    }
}

impl Drop for DetileHelpers {
    fn drop(&mut self) {
        if self.0 > 0 {
            DETILE_HELPERS_BUSY.fetch_sub(self.0, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

#[inline(always)]
fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

#[inline(always)]
fn copy_run_unchecked<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    // SAFETY: Caller verified `tiled_row + max_tiled_end <= tiled.len()` and `linear_row + bytes <= linear.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr().add(from), dst.as_mut_ptr().add(to), len);
    }
}

/// Fast bounds-check-free scatter/gather for uniform horizontal runs (`N = 8, 16, 32`).
/// Caller verified `tiled_row + max_tiled_end <= tiled.len()` and `linear_row + runs.len() * N <= linear.len()`.
#[inline(always)]
fn copy_uniform_unchecked<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    offsets: &[u32],
    tiled_row: usize,
    linear_row: usize,
) {
    if DETILE {
        // SAFETY: Bounds verified once per row by caller; `src` and `dst` do not overlap.
        // Unroll 4x so sequential writes to write-combined D3D12 upload memory coalesce
        // cleanly into full 64B/128B write-combining bursts with minimal loop overhead.
        unsafe {
            let tiled_base = src.as_ptr().add(tiled_row);
            let mut lin = dst.as_mut_ptr().add(linear_row);
            let mut chunks = offsets.chunks_exact(4);
            for c in &mut chunks {
                std::ptr::copy_nonoverlapping(tiled_base.add(c[0] as usize), lin, N);
                std::ptr::copy_nonoverlapping(tiled_base.add(c[1] as usize), lin.add(N), N);
                std::ptr::copy_nonoverlapping(tiled_base.add(c[2] as usize), lin.add(2 * N), N);
                std::ptr::copy_nonoverlapping(tiled_base.add(c[3] as usize), lin.add(3 * N), N);
                lin = lin.add(4 * N);
            }
            for &off in chunks.remainder() {
                std::ptr::copy_nonoverlapping(tiled_base.add(off as usize), lin, N);
                lin = lin.add(N);
            }
        }
    } else {
        // SAFETY: Bounds verified once per row by caller; `src` and `dst` do not overlap.
        unsafe {
            let tiled_base = dst.as_mut_ptr().add(tiled_row);
            let mut lin = src.as_ptr().add(linear_row);
            for &off in offsets {
                std::ptr::copy_nonoverlapping(lin, tiled_base.add(off as usize), N);
                lin = lin.add(N);
            }
        }
    }
}

/// What a DXGI format stores per element: bytes, texels per element side
/// (4 for block compression), and whether its stencil is a second plane
/// (the GPU keeps depth and stencil apart).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub bytes: u32,
    pub block: u32,
    pub stencil: bool,
}

/// By DXGI format number. `None` for 96-bit, 1-bit, packed 4:2:2 and video
/// formats.
///
/// shortcut: those formats have no layout here; add them when a title uses
/// one.
pub fn format(dxgi: u32) -> Option<Format> {
    let (bytes, block, stencil) = match dxgi {
        1..=4 => (16, 1, false),
        9..=18 => (8, 1, false),
        19..=22 | 44..=47 => (4, 1, true),
        23..=43 | 67 | 87..=93 | 116 | 117 => (4, 1, false),
        48..=59 | 85 | 86 | 115 => (2, 1, false),
        118..=120 => (2, 1, true),
        60..=65 => (1, 1, false),
        70..=72 | 79..=81 => (8, 4, false),
        73..=78 | 82..=84 | 94..=99 => (16, 4, false),
        _ => return None,
    };
    Some(Format {
        bytes,
        block,
        stencil,
    })
}

/// A texture as the console allocates it: a D3D12-style description with
/// a swizzle mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: Dimension,
    /// In texels.
    pub width: u32,
    pub height: u32,
    /// Depth of a 3D texture, else the array size.
    pub depth_or_array: u32,
    /// 0: the full chain.
    pub mips: u32,
    /// DXGI format number.
    pub format: u32,
    pub samples: u32,
    pub swizzle: Swizzle,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plane {
    /// From the start of the texture.
    pub offset: u64,
    pub stencil: bool,
    pub layout: Layout,
}

/// Every data plane of a texture (depth, then stencil), placed one after
/// the other.
///
/// shortcut: no compression metadata planes (HTILE, CMASK, FMASK, DCC);
/// the console adds them to render targets and depth buffers unless the
/// description denies them, so those are smaller here than on the console.
/// The host GPU renders them, so nothing reads that memory; add the planes
/// if a title sizes a pool from console sizes and runs out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Texture {
    pub planes: Vec<Plane>,
    pub size: u64,
    pub alignment: u64,
}

impl Texture {
    /// Computes `(size, alignment)` with zero heap allocations.
    pub fn footprint(desc: &TextureDesc) -> Result<(u64, u64), Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let (size0, align0) = Layout::footprint(&plane(f.bytes))?;
        if f.stencil {
            let (size1, align1) = Layout::footprint(&plane(1))?;
            let offset1 = size0.next_multiple_of(align1);
            Ok((offset1 + size1, align0.max(align1)))
        } else {
            Ok((size0, align0))
        }
    }

    pub fn new(desc: &TextureDesc) -> Result<Texture, Error> {
        let f = format(desc.format).ok_or(Error::Invalid)?;
        let depth3d = if desc.dimension == Dimension::Tex3d {
            desc.depth_or_array
        } else {
            1
        };
        let mips = match desc.mips {
            0 => 32 - desc.width.max(desc.height).max(depth3d).max(1).leading_zeros(),
            n => n,
        };
        let plane = |bytes| Desc {
            dimension: desc.dimension,
            width: desc.width,
            height: desc.height,
            depth: desc.depth_or_array,
            mips,
            element_bytes: bytes,
            block: f.block,
            samples: desc.samples.max(1),
            swizzle: desc.swizzle,
        };
        let mut planes = vec![Plane {
            offset: 0,
            stencil: false,
            layout: Layout::new(&plane(f.bytes))?,
        }];
        if f.stencil {
            let layout = Layout::new(&plane(1))?;
            let offset = planes[0].layout.size.next_multiple_of(layout.alignment);
            planes.push(Plane {
                offset,
                stencil: true,
                layout,
            });
        }
        let last = &planes[planes.len() - 1];
        let size = last.offset + last.layout.size;
        let alignment = planes.iter().map(|p| p.layout.alignment).max().unwrap_or(1);
        Ok(Texture {
            planes,
            size,
            alignment,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_layout_roundtrip(desc: Desc) {
        let layout = Layout::new(&desc).expect("valid layout");
        assert!(layout.addressable());
        let mut tiled = vec![0u8; layout.size as usize];
        let bpe = desc.element_bytes as usize;
        for mip in 0..desc.mips {
            let m = &layout.mips[mip as usize];
            let slices = if desc.dimension == Dimension::Tex3d { 1 } else { desc.depth };
            for slice in 0..slices {
                let row_pitch = (m.width as usize * bpe).next_multiple_of(256);
                let depth_pitch = row_pitch * m.height as usize;
                let mut expected = vec![0u8; depth_pitch * m.depth as usize];
                for z in 0..m.depth {
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let val = (mip.wrapping_mul(31)
                                ^ slice.wrapping_mul(17)
                                ^ z.wrapping_mul(13)
                                ^ y.wrapping_mul(7)
                                ^ x)
                                .wrapping_mul(0x9e37_79b9);
                            let dst_off = z as usize * depth_pitch + y as usize * row_pitch + x as usize * bpe;
                            let bytes = val.to_le_bytes();
                            for k in 0..bpe {
                                expected[dst_off + k] = bytes[k % 4].wrapping_add(k as u8);
                            }
                        }
                    }
                }
                layout.tile(&mut tiled, mip, slice, &expected, row_pitch, depth_pitch).unwrap();
                // Cross-check every single element against `Layout::offset`.
                for z in 0..m.depth {
                    let z_coord = if desc.dimension == Dimension::Tex3d { z } else { slice };
                    for y in 0..m.height {
                        for x in 0..m.width {
                            let off = layout.offset(mip, x, y, z_coord).unwrap() as usize;
                            let exp_off = z as usize * depth_pitch + y as usize * row_pitch + x as usize * bpe;
                            assert_eq!(
                                &tiled[off..off + bpe],
                                &expected[exp_off..exp_off + bpe],
                                "tile mismatch at mip={mip} x={x} y={y} z={z_coord} desc={desc:?}"
                            );
                        }
                    }
                }
                let mut got = vec![0xAAu8; expected.len()];
                layout.detile(&tiled, mip, slice, &mut got, row_pitch, depth_pitch).unwrap();
                for z in 0..m.depth {
                    for y in 0..m.height {
                        let off = z as usize * depth_pitch + y as usize * row_pitch;
                        let row_bytes = m.width as usize * bpe;
                        assert_eq!(
                            &got[off..off + row_bytes],
                            &expected[off..off + row_bytes],
                            "detile mismatch at mip={mip} slice={slice} y={y} z={z} desc={desc:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn precomputed_mip_runs_match_offset_across_swizzles_and_shapes() {
        let cases = [
            // Bink-like 1-byte Y/UV planes (4KB & 64KB standard/display, non-pow2 width)
            Desc { dimension: Dimension::Tex2d, width: 1920, height: 1080, depth: 1, mips: 1, element_bytes: 1, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S },
            Desc { dimension: Dimension::Tex2d, width: 960, height: 540, depth: 1, mips: 1, element_bytes: 1, block: 1, samples: 1, swizzle: Swizzle::SW_4KB_S },
            Desc { dimension: Dimension::Tex2d, width: 193, height: 71, depth: 1, mips: 5, element_bytes: 1, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_D },
            // BC1/BC7 (8B / 16B elements, 4x4 blocks, full mip chain with mip tail)
            Desc { dimension: Dimension::Tex2d, width: 256, height: 128, depth: 2, mips: 9, element_bytes: 8, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S },
            Desc { dimension: Dimension::Tex2d, width: 516, height: 260, depth: 1, mips: 4, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S },
            Desc { dimension: Dimension::Tex2d, width: 520, height: 268, depth: 2, mips: 4, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_D },
            Desc { dimension: Dimension::Tex2d, width: 260, height: 132, depth: 1, mips: 3, element_bytes: 8, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_D },
            Desc { dimension: Dimension::Tex2d, width: 320, height: 181, depth: 1, mips: 2, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S },
            Desc { dimension: Dimension::Tex2d, width: 132, height: 68, depth: 1, mips: 6, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_4KB_S },
            // 2B / 4B / 16B display & 256B micro-tiled
            Desc { dimension: Dimension::Tex2d, width: 67, height: 39, depth: 1, mips: 4, element_bytes: 2, block: 1, samples: 1, swizzle: Swizzle::SW_256B_S },
            Desc { dimension: Dimension::Tex2d, width: 73, height: 45, depth: 1, mips: 4, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_256B_D },
            // 3D thick texture with mip chain (both 4B and 16B)
            Desc { dimension: Dimension::Tex3d, width: 32, height: 24, depth: 16, mips: 4, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S },
            Desc { dimension: Dimension::Tex3d, width: 128, height: 128, depth: 8, mips: 2, element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S },
            // Linear
            Desc { dimension: Dimension::Tex2d, width: 113, height: 29, depth: 2, mips: 3, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR },
        ];
        for desc in cases {
            verify_layout_roundtrip(desc);
            let layout = Layout::new(&desc).unwrap();
            assert_eq!(Layout::footprint(&desc).unwrap(), (layout.size, layout.alignment));
        }
    }

    #[test]
    fn texture_footprint_matches_full_texture_new() {
        let formats = [28u32, 45, 71, 77, 98, 61, 10, 2, 118];
        let swizzles = [
            Swizzle::LINEAR,
            Swizzle::SW_256B_S,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_64KB_R_X,
            Swizzle::SW_64KB_Z_X,
        ];
        for &fmt in &formats {
            for &sw in &swizzles {
                for &(w, h, d, mips) in &[
                    (256, 256, 1, 0),
                    (1920, 1080, 1, 1),
                    (132, 68, 4, 6),
                    (64, 64, 6, 7),
                ] {
                    let td = TextureDesc {
                        dimension: Dimension::Tex2d,
                        width: w,
                        height: h,
                        depth_or_array: d,
                        mips,
                        format: fmt,
                        samples: 1,
                        swizzle: sw,
                    };
                    let full = Texture::new(&td);
                    let fast = Texture::footprint(&td);
                    assert_eq!(
                        fast,
                        full.map(|t| (t.size, t.alignment)),
                        "footprint mismatch for {td:?}"
                    );
                }
            }
        }
    }

    // Independent GFX10 AddrLib vectors (AMD PAL c5e80007, Navi 21,
    // Addr2ComputeSurfaceAddrFromCoord). Coordinates are in elements,
    // including the 4x4 BC5 blocks. Seed guest bytes at the oracle offsets
    // so mutually inverse bugs in tile and detile cannot hide the error.
    #[test]
    fn thick_4kb_volume_pal_addresses_and_copies() {
        let r8 = [
            (0, 0, 0, 0, 8192),
            (0, 0, 0, 16, 32768),
            (0, 31, 31, 31, 49151),
            (1, 0, 0, 0, 4096),
            (2, 0, 0, 0, 2048),
        ];
        let bc5 = [
            (0, 0, 0, 0, 45056),
            (0, 0, 0, 8, 221184),
            (0, 31, 31, 127, 2818032),
            (1, 0, 0, 8, 188416),
            (1, 15, 15, 63, 1277936),
            (2, 0, 0, 8, 180224),
            (2, 7, 7, 31, 540656),
            (3, 0, 0, 0, 2048),
            (3, 0, 0, 8, 178176),
            (3, 3, 3, 15, 180208),
        ];
        for (n, format, levels, groups, stride, tail, vectors) in [
            (32, 61, 6, 2, 24576, 2, r8.as_slice()),
            (128, 83, 8, 16, 176128, 3, bc5.as_slice()),
        ] {
            let tex = Texture::new(&TextureDesc {
                dimension: Dimension::Tex3d,
                width: n,
                height: n,
                depth_or_array: n,
                mips: levels,
                format,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            })
            .unwrap();
            let l = &tex.planes[0].layout;
            assert_eq!((l.slices, l.slice_size, l.first_tail_mip), (groups, stride, tail));
            assert_eq!(tex.size, u64::from(groups) * stride);
            let bpe = l.desc.element_bytes as usize;
            let mut tiled = vec![0; tex.size as usize];
            for (i, &(mip, x, y, z, addr)) in vectors.iter().enumerate() {
                assert_eq!(l.offset(mip, x, y, z), Ok(addr));
                tiled[addr as usize..][..bpe].fill((i + 1) as u8);
            }
            let mut back = vec![0; tiled.len()];
            for mip in 0..levels {
                let m = &l.mips[mip as usize];
                let row = m.width as usize * bpe;
                let plane = m.height as usize * row;
                let mut expected = vec![0; plane * m.depth as usize];
                for (i, &(level, x, y, z, _)) in vectors.iter().enumerate() {
                    if mip == level {
                        let at = z as usize * plane + y as usize * row + x as usize * bpe;
                        expected[at..][..bpe].fill((i + 1) as u8);
                    }
                }
                let mut linear = vec![0; expected.len()];
                l.detile(&tiled, mip, 0, &mut linear, row, plane).unwrap();
                assert!(linear == expected, "detile format {format} mip {mip}");
                l.tile(&mut back, mip, 0, &expected, row, plane).unwrap();
            }
            assert!(back == tiled, "tile format {format}");
        }
    }

    #[test]
    fn thick_3d_mip_chain_repeats_per_group_and_round_trips() {
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex3d,
            width: 128,
            height: 128,
            depth_or_array: 64,
            mips: 8,
            format: 28,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let l = &tex.planes[0].layout;
        assert!(l.thick);
        assert_eq!(l.block, [32, 32, 16]);
        assert_eq!(l.first_tail_mip, 3);
        assert_eq!(l.mips[2].offset, 64 * 1024);
        assert_eq!(l.mips[1].offset, 128 * 1024);
        assert_eq!(l.mips[0].offset, 384 * 1024);
        assert_eq!(l.slice_size, 1408 * 1024);
        assert_eq!(l.size, 5632 * 1024);
        assert_eq!(l.offset(0, 0, 0, 16), Ok(1792 * 1024));
        for mip in 0..l.mips.len() as u32 {
            let m = &l.mips[mip as usize];
            if let Some(t) = m.tail {
                assert_eq!(u64::from(t.offset), l.offset(mip, 0, 0, 0).unwrap());
            } else {
                let end = m.offset
                    + u64::from(m.pitch) * u64::from(m.rows) * u64::from(l.block[2]) * 4;
                assert!(end <= l.slice_size);
            }
        }
    }

    #[test]
    fn thick_3d_tall_tail_spans_four_groups() {
        let tex = Texture::new(&TextureDesc {
            dimension: Dimension::Tex3d,
            width: 16,
            height: 16,
            depth_or_array: 64,
            mips: 7,
            format: 28,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        let l = &tex.planes[0].layout;
        assert_eq!(l.first_tail_mip, 0);
        assert_eq!((l.slice_size, l.size), (65536, 262144));
        assert_eq!(l.offset(0, 0, 0, 16), Ok(98304));
        assert_eq!(l.offset(1, 0, 0, 16), Ok(81920));
    }
}
