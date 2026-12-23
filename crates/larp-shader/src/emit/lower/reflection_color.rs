//! Probe reflection history preservation on `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`
//! (`0x34fb_51b8_a031_2e82`, `09-darner` `1ceb03e0`, `#1088`, `W15D-2`).
//!
//! The title writes signed depth at `0x143c`: stencil bit 2 selects `-depth` (probe) or
//! `+depth` (ray, even if later culled). Its previous depth at `t1+1` is normally consumed
//! as an absolute value. Keep the sign for reflection history only: `t1+5` shares the
//! previous lighting input including RR's rate scaling, so reject ray-routed taps,
//! renormalize surviving probe taps, and fall back to the current probe when none survive.

use super::*;

/// BLAKE3-64 hash of `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics` (`34fb51b8a0312e82`).
pub(super) const PROBE_RESOLVE_HASH: u64 = 0x34fb_51b8_a031_2e82;

/// In Gather order, the original tests of the four normal/depth-validated weights.
const TAP_TESTS: [(usize, u8); 4] = [(0x1530, 29), (0x1528, 33), (0x1520, 23), (0x1500, 11)];

pub(super) struct ProbeTaps {
    weights: [V; 4],
    any: V,
}

/// Only the reflection RGB dot products. Other temporal paths keep their original weights
/// even when they share a register with this one.
fn probe_tap(offset: usize) -> Option<usize> {
    match offset {
        0x15c4 | 0x15c8 | 0x15e0 => Some(0),
        0x15a0 | 0x15a8 | 0x15d0 => Some(1),
        0x1564 | 0x1568 | 0x15a4 => Some(2),
        0x1584 | 0x1588 | 0x15c0 => Some(3),
        _ => None,
    }
}

/// Whether `probe_history` should activate for a shader stage and hash.
pub(super) fn probe_history_for(stage: HwStage, hash: u64) -> bool {
    stage == HwStage::Cs && hash == PROBE_RESOLVE_HASH
}

impl Lower<'_> {
    /// At the red history gather (`0x1508`), reuse the identical reprojected coordinates,
    /// offsets, and sampler to gather signed previous depth from `t1+1`.
    pub(super) fn probe_taps(&mut self, block: usize, args: &[V]) -> Result<ProbeTaps, Why> {
        let param = self
            .x
            .native
            .layout
            .iter()
            .position(|r| r.root == RootType::Table && r.slot == 1 && r.table_offset_dwords == 8)
            .ok_or("probe depth table")?;
        let Val::I32(base) = self.user(param, 0) else {
            return Err("probe depth base");
        };
        let c = self.cur;
        let offset = self.s.m.i32(32);
        let address = self.s.m.bin(c, Bin::Add, base, offset);
        let raw_index = self.heap_slot(RootType::Table, address, false);
        let index = if packed_t252_enabled() {
            let mask = self.s.m.i32(crate::emit::shader::TABLE_SLOT_MASK);
            self.s.m.bin(c, Bin::And, raw_index, mask)
        } else {
            raw_index
        };
        self.slot_entries.insert((1, 1));
        let mut depth_args = args.to_vec();
        depth_args[0] = self.s.heap_handle(c, index, false, false, (2, 0x409));
        let depths = self.s.op(
            c,
            "textureGather.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            73,
            &depth_args,
        );

        let zero = self.s.m.f32(0);
        let one = self.s.m.f32(1.0f32.to_bits());
        let mut weights = [zero; 4];
        let mut sum = zero;
        let mut all = self.s.m.bool(true);
        for (k, (at, reg)) in TAP_TESTS.into_iter().enumerate() {
            let src = self.x.p.blocks[block]
                .insts
                .iter()
                .find(|i| i.machine.offset == at && i.name() == "v_cmp_lt_f32")
                .and_then(|i| i.read(Reg::V(reg)))
                .ok_or("probe tap weight")?;
            let w = self.float_of(src)?;
            let d = self.s.m.extract(c, depths, k as u32);
            let valid = self.s.m.cmp(c, pred::OLT, d, zero);
            all = self.s.m.bin(c, Bin::And, all, valid);
            weights[k] = self.s.m.select(c, valid, w, zero);
            sum = self.s.m.bin(c, Bin::Add, sum, weights[k]);
        }
        // Leave an all-probe footprint unchanged. No surviving weight means
        // current probe only. Keep the divisor safe even on inactive lanes.
        let any = self.s.m.cmp(c, pred::OGT, sum, zero);
        let divisor = self.s.m.select(c, any, sum, one);
        for w in &mut weights {
            let normal = self.s.m.bin(c, Bin::SDiv, *w, divisor);
            *w = self.s.m.select(c, all, *w, normal);
        }
        Ok(ProbeTaps { weights, any })
    }

    pub(super) fn probe_multiplier(&mut self, offset: usize, original: V) -> V {
        let Some(taps) = &self.probe_taps else {
            return original;
        };
        if offset == 0x15cc {
            // Final history coefficient before the three lerps at 0x1624..0x162c.
            let any = taps.any;
            let zero = self.s.m.f32(0);
            return self.s.m.select(self.cur, any, original, zero);
        }
        probe_tap(offset).map_or(original, |k| taps.weights[k])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflection_color_probe_gather_uses_one_weight_per_rgb_triplet() {
        for (colour, offsets) in [
            ("red", [0x15c8, 0x15a0, 0x1564, 0x1584]),
            ("green", [0x15c4, 0x15a8, 0x1568, 0x1588]),
            ("blue", [0x15e0, 0x15d0, 0x15a4, 0x15c0]),
        ] {
            assert_eq!(
                offsets.map(probe_tap),
                [Some(0), Some(1), Some(2), Some(3)],
                "{colour}"
            );
        }
        assert_eq!(probe_tap(0x15bc), None);
        assert_eq!(probe_tap(0x1848), None);
    }

    #[test]
    fn reflection_color_probe_history_matches_cs_probe_resolve_only() {
        assert_eq!(
            PROBE_RESOLVE_HASH,
            crate::emit::diffuse_guard::DIFFUSE_GUARD.hash
        );
        assert!(probe_history_for(HwStage::Cs, PROBE_RESOLVE_HASH));
        assert!(!probe_history_for(HwStage::Ps, PROBE_RESOLVE_HASH));
        assert!(!probe_history_for(HwStage::Cs, PROBE_RESOLVE_HASH ^ 1));
    }
}
