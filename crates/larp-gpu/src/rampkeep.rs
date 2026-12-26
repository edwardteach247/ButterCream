// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! `LARP_RAMP_KEEP=first|verify` (off by default; read once): the title's
//! colour ramp sampler (`tex_colour_ramp_sample_cpu_q`, title+0x779DA0)
//! reads a texture on the processor: the texture named by a hash in the
//! light's data (+0x274), format byte 0x1C (four bytes a texel), level 0,
//! x the element and y the time. For a loaded texture the layer gives it a
//! plain image (`apps/larp` `mips.rs` `ramp_address`), made at the first ask
//! by a read-back from the card that a light job waits for: 13 to 21 ms with
//! the scene graph's join behind it.
//!
//! - `first`: level 0 of every loaded texture that the sampler could read is
//!   detiled into plain memory at its place, from the bytes the title placed,
//!   and given at the first ask: no thread waits for the card.
//! - `verify`: the same is kept, every first ask still reads back, and both
//!   are compared whole; a difference is an error line. The read-back is used.
//!
//! Which texture a light names is data, not known at the place, so the class
//! is all the sampler accepts: format 0x1C, 2D, one slice, one sample. It is
//! bounded by [`ONE`] a texture and [`MOST`] in all; one over a bound is
//! counted and read back as today. A texture of another format is refused by
//! the sampler after it has its address (RVA 0x0077_A770 / `rvadb::gpu::TEX_COLOUR_RAMP_FORMAT_CHECK_RVA`, to the same place as an
//! address of 0, RVA 0x0077_A76A / `rvadb::gpu::TEX_COLOUR_RAMP_NULL_CHECK_RVA`): `first` answers 0 with no read.
//!
//! Validity: the host texture was filled from this very placement and only a
//! list that names a resource object can write it, so the image is dropped for
//! good when an object is made at the handle, and goes with the handle.

use crate::mips::CpuImage;
use std::sync::OnceLock;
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

static MODE: OnceLock<u8> = OnceLock::new();

fn parse_mode(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("off") => OFF,
        Some("first") => FIRST,
        Some("verify") => VERIFY,
        Some(other) => {
            tracing::warn!("ramp keep (LARP_RAMP_KEEP={other}): not first or verify; off");
            OFF
        }
    }
}

/// The switch, read on first use.
pub fn mode() -> u8 {
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("LARP_RAMP_KEEP").ok().as_deref());
        if mode != OFF {
            tracing::info!(
                "ramp keep (LARP_RAMP_KEEP={}): level 0 of each loaded texture the colour ramp could read kept plain \
                 (format 0x1C, 2D, at most {} KB each, {} MB in all), {}",
                name(mode),
                ONE >> 10,
                MOST >> 20,
                if mode == FIRST {
                    "given at the first ask: no wait for the card"
                } else {
                    "compared whole with every read-back (which is used)"
                }
            );
        }
        mode
    })
}

fn name(mode: u8) -> &'static str {
    match mode {
        FIRST => "first",
        VERIFY => "verify",
        _ => "off",
    }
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

/// Formats the summary line of kept colour ramps (for exit or diagnostic reports).
pub fn report_line(when: &str) -> String {
    let m = *MODE.get().unwrap_or(&OFF);
    let g = |e: Ev| C[e as usize].load(Relaxed);
    format!(
        "ramp keep (LARP_RAMP_KEEP={}) {when}: images kept {} (up to 64 KB {}, 256 KB {}, 1 MB {}; {} KB, detiled in \
         {:.1} ms), at most {} KB at one time; of the format and not kept: too large {}, over {} MB in all {}, other \
         shape {}; dropped at a resource object {}; first asks {}: given the kept image {}, another format (no read) \
         {}, nothing kept {}; compared equal {}, differing {} (must be zero)",
        name(m),
        g(Ev::Kept64) + g(Ev::Kept256) + g(Ev::KeptOne),
        g(Ev::Kept64),
        g(Ev::Kept256),
        g(Ev::KeptOne),
        g(Ev::KeptBytes) / 1024,
        g(Ev::DetileUs) as f64 / 1e3,
        PEAK.load(Relaxed) / 1024,
        g(Ev::Large),
        MOST >> 20,
        g(Ev::OverMost),
        g(Ev::Shape),
        g(Ev::DroppedObject),
        g(Ev::Asked),
        g(Ev::Served),
        g(Ev::OtherFormat),
        g(Ev::Nothing),
        g(Ev::Same),
        g(Ev::Different),
    )
}

/// Logs the summary line when `LARP_RAMP_KEEP` is enabled.
pub fn log_summary(when: &str) {
    if *MODE.get().unwrap_or(&OFF) != OFF {
        tracing::info!("{}", report_line(when));
    }
}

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

    #[test]
    fn parse_mode_handles_off_first_verify_and_unknown() {
        assert_eq!(parse_mode(None), OFF);
        assert_eq!(parse_mode(Some("")), OFF);
        assert_eq!(parse_mode(Some("0")), OFF);
        assert_eq!(parse_mode(Some("off")), OFF);
        assert_eq!(parse_mode(Some("first")), FIRST);
        assert_eq!(parse_mode(Some("verify")), VERIFY);
        assert_eq!(parse_mode(Some("invalid")), OFF);
    }
}
