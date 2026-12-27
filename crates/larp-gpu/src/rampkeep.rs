// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! Colour ramp CPU-sampler cache surface (runtime switch retired in `NS3-4.4`;
//! [`mode`] is permanently [`OFF`] while retaining the public API used by
//! `apps/larp::mips` and its unit tests).

use crate::mips::CpuImage;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const OFF: u8 = 0;
pub const FIRST: u8 = 1;
pub const VERIFY: u8 = 2;

/// The format byte the sampler reads (RVA 0x0077_A770 / `rvadb::gpu::TEX_COLOUR_RAMP_FORMAT_CHECK_RVA`).
pub const FORMAT: u8 = 0x1C;
/// Bytes of one texture's level 0 (512 x 512 texels), and of all kept at one
/// time.
pub const ONE: u64 = 1 << 20;
pub const MOST: u64 = 64 << 20;

static NOW: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

/// What a loaded handle has for the sampler.
pub(crate) enum Ramp {
    /// The sampler refuses its format.
    OtherFormat,
    Image(Kept),
}

/// A kept image, its bytes counted while it lives in its handle's record.
pub(crate) struct Kept(CpuImage);

impl Kept {
    /// `image` kept, if [`MOST`] has room for it.
    pub(crate) fn new(image: CpuImage) -> Option<Kept> {
        let len = image.bytes.len() as u64;
        let now = NOW.fetch_add(len, Relaxed) + len;
        if now > MOST {
            NOW.fetch_sub(len, Relaxed);
            return None;
        }
        PEAK.fetch_max(now, Relaxed);
        Some(Kept(image))
    }

    pub(crate) fn image(&self) -> CpuImage {
        self.0.clone()
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        NOW.fetch_sub(self.0.bytes.len() as u64, Relaxed);
    }
}

/// The answer to the sampler's first ask for a handle.
pub enum Answer {
    /// Nothing kept: read back as today.
    Nothing,
    OtherFormat,
    Image(CpuImage),
}

/// Why a texture of the format is not kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Not {
    Shape,
    Large,
}

/// Level 0 of `placed`, laid out as `layout`, as plain rows (the shape of a
/// `level_image` of it).
pub(crate) fn level0(layout: &larp_formats::texture::Layout, placed: &[u8]) -> Result<CpuImage, Not> {
    let d = &layout.desc;
    let Some(m) = layout.mips.first() else {
        return Err(Not::Shape);
    };
    if d.dimension != larp_formats::texture::Dimension::Tex2d
        || (d.depth, d.samples, d.element_bytes, d.block) != (1, 1, 4, 1)
    {
        return Err(Not::Shape);
    }
    let (row, rows) = (m.width as usize * 4, m.height as usize);
    if (row * rows) as u64 > ONE {
        return Err(Not::Large);
    }
    let mut bytes = vec![0u8; row * rows];
    layout
        .detile(placed, 0, 0, &mut bytes, row, row * rows)
        .map_err(|_| Not::Shape)?;
    Ok(CpuImage {
        bytes: bytes.into(),
        width: m.width,
        height: m.height,
        depth: 1,
        row_bytes: row as u32,
        rows: m.height,
    })
}

/// Whether two images are the same in shape and every byte.
pub fn same(a: &CpuImage, b: &CpuImage) -> bool {
    (a.width, a.height, a.depth, a.row_bytes, a.rows) == (b.width, b.height, b.depth, b.row_bytes, b.rows)
        && a.bytes == b.bytes
}

/// Permanently disabled (`NS3-4.4`).
#[inline(always)]
pub const fn mode() -> u8 {
    OFF
}

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Ev {
    /// Images kept: up to 64 KB, 256 KB, [`ONE`]; their bytes, and the time
    /// their detiling took at the place, in microseconds.
    Kept64,
    Kept256,
    KeptOne,
    KeptBytes,
    DetileUs,
    /// Of the format and not kept: over [`ONE`] / over [`MOST`] / an array,
    /// volume, multisampled or unknown layout.
    Large,
    OverMost,
    Shape,
    /// Dropped because a resource object was made at the handle.
    DroppedObject,
    /// First asks; of them given the kept image, answered 0 for another
    /// format, read back with nothing kept.
    Asked,
    Served,
    OtherFormat,
    Nothing,
    /// `verify`: read-backs compared equal / not.
    Same,
    Different,
}
const N: usize = 15;
static C: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub fn count(e: Ev, n: u64) {
    C[e as usize].fetch_add(n, Relaxed);
}

/// The size class of a kept image.
pub(crate) fn class(bytes: usize) -> Ev {
    match bytes {
        0..=0x1_0000 => Ev::Kept64,
        0x1_0001..=0x4_0000 => Ev::Kept256,
        _ => Ev::KeptOne,
    }
}

/// No-op summary hook (`LARP_RAMP_KEEP` retired in `NS3-4.4`).
pub fn log_summary(_when: &str) {}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};

    fn desc(width: u32, height: u32, swizzle: u32) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth: 1,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle(swizzle),
        }
    }

    #[test]
    fn a_tiled_level_comes_back_as_its_plain_rows() {
        for swizzle in [0, 5, 9, 10] {
            for (w, h) in [(16, 64), (13, 7), (256, 128), (512, 512)] {
                let layout = Layout::new(&desc(w, h, swizzle)).unwrap();
                let plain: Vec<u8> = (0..w * h)
                    .flat_map(|i| i.wrapping_mul(0x9E37_79B1).to_le_bytes())
                    .collect();
                let mut placed = vec![0xEE; layout.size as usize];
                layout
                    .tile(&mut placed, 0, 0, &plain, w as usize * 4, plain.len())
                    .unwrap();
                let image = level0(&layout, &placed).unwrap();
                assert_eq!(
                    (image.width, image.height, image.depth, image.row_bytes, image.rows),
                    (w, h, 1, w * 4, h)
                );
                assert!(*image.bytes == *plain, "swizzle {swizzle}, {w}x{h}");
                let mut other = image.clone();
                assert!(same(&image, &other));
                let mut bytes = plain.clone();
                *bytes.last_mut().unwrap() ^= 1;
                other.bytes = bytes.into();
                assert!(!same(&image, &other), "the last byte counts");
            }
        }
    }

    #[test]
    fn large_short_and_other_shapes_are_not_kept() {
        let large = Layout::new(&desc(512, 513, 9)).unwrap();
        assert_eq!(level0(&large, &vec![0; large.size as usize]).unwrap_err(), Not::Large);
        let layout = Layout::new(&desc(64, 64, 9)).unwrap();
        assert_eq!(
            level0(&layout, &[0; 64]).unwrap_err(),
            Not::Shape,
            "a placement that does not hold the level"
        );
        let array = Layout::new(&Desc { depth: 2, ..desc(64, 64, 9) }).unwrap();
        assert_eq!(level0(&array, &vec![0; array.size as usize]).unwrap_err(), Not::Shape);
        let wide = Layout::new(&Desc { element_bytes: 8, ..desc(64, 64, 9) }).unwrap();
        assert_eq!(level0(&wide, &vec![0; wide.size as usize]).unwrap_err(), Not::Shape);
    }
}
