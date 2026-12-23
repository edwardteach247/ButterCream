//! Immediate samplers: the console's four sampler words (the GPU's public
//! `SQ_IMG_SAMP_WORD0-3` layout) as a D3D12 static sampler.
//!
//! Word 0: address modes x, y, z (bits 0-8, 3 each), log2 of the maximum
//! anisotropy (9-11), comparison function (12-14), reduction (29-30: 0
//! filtering, 1 minimum, 2 maximum). Word 1: minimum and maximum LOD
//! (0-11, 12-23, unsigned 4.8). Word 2: LOD bias (0-13, signed 5.8),
//! secondary LOD bias (14-19, signed 1.4; the host takes their sum,
//! [`lod_bias`]), magnification and minification filters (20-21, 22-23:
//! point, linear, anisotropic point, anisotropic linear), mip filter
//! (26-27: none, point, linear). Word 3: border colour (30-31: transparent
//! black, opaque black, opaque white, custom).
//!
//! Comparison is the sampling instruction's, not the sampler's: the console
//! encodes a comparison function in every sampler (D3D's default, less or
//! equal, when unused).

/// A static sampler in D3D12 terms; the integers are the `D3D12_FILTER`,
/// `D3D12_TEXTURE_ADDRESS_MODE`, `D3D12_COMPARISON_FUNC` and
/// `D3D12_STATIC_BORDER_COLOR` values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    /// U, V, W.
    pub address: [u32; 3],
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison: u32,
    pub border: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

// The floats come from fixed-point fields: never NaN.
impl Eq for StaticSampler {}

/// D3D12's least mip LOD bias (`D3D12_MIP_LOD_BIAS_MIN`).
pub const MIP_LOD_BIAS_MIN: f32 = -16.0;
/// D3D12's greatest mip LOD bias (`D3D12_MIP_LOD_BIAS_MAX`).
pub const MIP_LOD_BIAS_MAX: f32 = 15.99;

/// The one host LOD bias for a console sampler's two: their sum, within
/// D3D12's range ([`MIP_LOD_BIAS_MIN`], [`MIP_LOD_BIAS_MAX`]). Both bias
/// the computed LOD, and a sampler may set either alone. Immediate samplers
/// and the heap's (`larp-gpu`) both share this function and clamp limits.
///
/// Deliberate deviation: on the hardware the image descriptor's `PERF_MOD`
/// field scales the secondary bias per view. Nothing here reads that scale,
/// so the sum is exact only at full scale, the strength an upscaler bias
/// needs. The clamp is the host's too: the primary field alone reaches
/// `[-32, 32)`.
///
/// A `NaN` bias counts as none, so it cannot wipe out the other; a sum with
/// no value (opposite infinities) is no bias.
pub fn lod_bias(primary: f32, secondary: f32) -> f32 {
    let bias = |b: f32| if b.is_nan() { 0.0 } else { b };
    let sum = bias(primary) + bias(secondary);
    if sum.is_nan() {
        0.0
    } else {
        sum.clamp(MIP_LOD_BIAS_MIN, MIP_LOD_BIAS_MAX)
    }
}

/// The title's 27 canonical static samplers (append-only; index is the fixed
/// register `s<index>, space2` in the unified global root signature and matches
/// `larp-gpu::pipeline::samplers::TITLE` 1:1).
pub const CANONICAL_SAMPLERS: [[u32; 10]; 27] = [
    [0x15, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x3, 0x3, 0x3, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x4, 0x4, 0x3, 0x0, 0x1, 0x4, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x3, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x95, 0x3, 0x3, 0x3, 0x0, 0x1, 0x4, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x1, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x1, 0x1, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x4, 0x4, 0x4, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x14, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x4, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x3, 0x3, 0x3, 0x0, 0x8, 0x1, 0x0, 0x0, 0x41400000],
    [0x55, 0x1, 0x1, 0x1, 0xbfc00000, 0x2, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x4, 0x0, 0x1, 0x1, 0x2, 0x0, 0x41400000],
    [0x15, 0x1, 0x1, 0x1, 0xbf000000, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x4, 0x4, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x15, 0x2, 0x2, 0x2, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
    [0x0, 0x3, 0x3, 0x1, 0x0, 0x1, 0x1, 0x0, 0x0, 0x41400000],
];

impl StaticSampler {
    /// Packs the sampler description into the 10-word canonical representation.
    pub fn to_words(&self) -> [u32; 10] {
        [
            self.filter,
            self.address[0],
            self.address[1],
            self.address[2],
            self.mip_lod_bias.to_bits(),
            self.max_anisotropy,
            self.comparison,
            self.border,
            self.min_lod.to_bits(),
            self.max_lod.to_bits(),
        ]
    }

    /// Reconstructs a [`StaticSampler`] from a 10-word [`CANONICAL_SAMPLERS`] entry.
    pub fn from_canonical_words(w: [u32; 10]) -> Self {
        Self {
            filter: w[0],
            address: [w[1], w[2], w[3]],
            mip_lod_bias: f32::from_bits(w[4]),
            max_anisotropy: w[5],
            comparison: w[6],
            border: w[7],
            min_lod: f32::from_bits(w[8]),
            max_lod: f32::from_bits(w[9]),
        }
    }

    /// Returns the canonical `s<idx>, space2` index if this sampler is one of
    /// [`CANONICAL_SAMPLERS`].
    pub fn canonical_index(&self) -> Option<u32> {
        let w = self.to_words();
        CANONICAL_SAMPLERS.iter().position(|&c| c == w).map(|i| i as u32)
    }

    /// Decodes the four sampler words.
    pub fn from_words(w: [u32; 4]) -> Self {
        let bits = |word: u32, at: u32, n: u32| word >> at & ((1 << n) - 1);
        // wrap, mirror, clamp, mirror once; the half-border modes have no
        // D3D form and become their nearest.
        let address = |m: u32| [1, 2, 3, 5, 3, 5, 4, 5][m as usize];
        let (mag, min, mip) = (bits(w[2], 20, 2), bits(w[2], 22, 2), bits(w[2], 26, 2));
        let reduction = match bits(w[0], 29, 2) {
            1 => 2,
            2 => 3,
            _ => 0,
        };
        let filter = if mag >= 2 || min >= 2 {
            0x55 | reduction << 7
        } else {
            (min & 1) << 4 | (mag & 1) << 2 | u32::from(mip == 2) | reduction << 7
        };
        let lod = |v: u32| v as f32 / 256.0;
        // A signed field of `n` bits with `fraction` fraction bits.
        let signed = |v: u32, n: u32, fraction: u32| {
            ((v << (32 - n)) as i32 >> (32 - n)) as f32 / (1 << fraction) as f32
        };
        let mip_lod_bias = lod_bias(
            signed(bits(w[2], 0, 14), 14, 8),
            signed(bits(w[2], 14, 6), 6, 4),
        );
        // Without a mip filter the base level is sampled.
        let (min_lod, max_lod) = if mip == 0 {
            (0.0, 0.0)
        } else {
            (lod(bits(w[1], 0, 12)), lod(bits(w[1], 12, 12)))
        };
        StaticSampler {
            filter,
            address: [0, 3, 6].map(|at| address(bits(w[0], at, 3))),
            mip_lod_bias,
            max_anisotropy: 1 << bits(w[0], 9, 3).min(4),
            comparison: bits(w[0], 12, 3) + 1,
            // shortcut: a custom border colour (type 3, a table entry) becomes
            // transparent black; upgrade when a title uses one.
            border: bits(w[3], 30, 2) % 3,
            min_lod,
            max_lod,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MIP_LOD_BIAS_MAX, MIP_LOD_BIAS_MIN, StaticSampler, lod_bias};

    fn word2(primary: u32, secondary: u32) -> u32 {
        (primary & 0x3fff) | (secondary & 0x3f) << 14
    }

    fn bias(primary: u32, secondary: u32) -> f32 {
        StaticSampler::from_words([0, 0, word2(primary, secondary), 0]).mip_lod_bias
    }

    fn fixed(value: f32, fraction: u32, width: u32) -> u32 {
        ((value * (1 << fraction) as f32) as i32 as u32) & ((1 << width) - 1)
    }

    #[test]
    fn immediate_sampler_secondary_bias_adds_and_clamps() {
        // s1.4: -32/16, 31/16, -16/16, 8/16, -1/16.
        assert_eq!(bias(0, 0x20), -2.0);
        assert_eq!(bias(0, 0x1f), 1.9375);
        assert_eq!(bias(0, 0x30), -1.0);
        assert_eq!(bias(0, 0x08), 0.5);
        assert_eq!(bias(0, fixed(-0.0625, 4, 6)), -0.0625);

        assert_eq!(bias(fixed(0.75, 8, 14), fixed(-1.0, 4, 6)), -0.25);
        assert_eq!(bias(fixed(-1.5, 8, 14), fixed(0.5, 4, 6)), -1.0);
        assert_eq!(bias(fixed(-1.5, 8, 14), 0), -1.5);
        assert_eq!(bias(0, 0).to_bits(), 0);

        assert_eq!(bias(fixed(-16.0, 8, 14), 0x20), MIP_LOD_BIAS_MIN);
        assert_eq!(bias(fixed(15.5, 8, 14), 0x1f), MIP_LOD_BIAS_MAX);
        assert_eq!(bias(0x1fff, 0), MIP_LOD_BIAS_MAX);
        assert_eq!(bias(0x2000, 0), MIP_LOD_BIAS_MIN);
        assert_eq!(bias(fixed(15.5, 8, 14), 0x07), 15.9375);

        assert_eq!(lod_bias(f32::NAN, -1.25), -1.25);
        assert_eq!(lod_bias(1.5, f32::NAN), 1.5);
        assert_eq!(lod_bias(f32::NEG_INFINITY, f32::INFINITY), 0.0);
    }

    #[test]
    fn immediate_sampler_secondary_bits_leave_other_fields() {
        let w0 = 2 | 6 << 6 | 3 << 9 | 3 << 12;
        let w1 = 256 | 2048 << 12;
        let w2 = 1 << 20 | 1 << 22 | 2 << 26;
        let w3 = 2 << 30;
        let plain = StaticSampler::from_words([w0, w1, w2, w3]);
        for secondary in [0x01, 0x1f, 0x20, 0x3f] {
            let biased = StaticSampler::from_words([w0, w1, w2 | secondary << 14, w3]);
            assert_ne!(biased.mip_lod_bias, 0.0);
            assert_eq!(StaticSampler { mip_lod_bias: 0.0, ..biased }, plain);
        }
        assert_eq!(StaticSampler::from_words([w0, w1, w2 | 0x3f << 14, w3]).mip_lod_bias, -0.0625);
    }
}
