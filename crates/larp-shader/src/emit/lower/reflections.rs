//! `LARP_REFLECTION_QUALITY` (`Mangrove origin/vir ced2818` + `09-darner d7950894` bit-31 guard):
//! opt-in reflection sampling & resolve transforms for Ray Reconstruction, with non-RT pixels
//! (SSR hits `0b00` and distance/cubemap fallbacks `0b01`, bit 31 clear) kept at 1.0x radiance.

use super::*;
use crate::emit::by_hash::Reflections;
use crate::emit::shader::{
    REFLECTION_FRAME as FRAME, REFLECTION_LAYER_SIZE as LAYER_SIZE,
    REFLECTION_OPAQUE_SIZE as OPAQUE_SIZE, REFLECTION_RATES as RATES, USER_REFLECTIONS,
};

/// The ray word's bit for a ray that is not traced.
const CULLED: u32 = 1 << 29;
/// Hardware-RT pixel tag bit (`09-darner d7950894`): SSR hits (`0b00`) and fallbacks (`0b01`)
/// leave bit 31 clear and keep 1.0x radiance without sub-sampling scaling or cull zeroing.
const RT_BIT: u32 = 1 << 31;

impl Lower<'_> {
    fn rq(&mut self, op: Bin, a: V, b: V) -> V {
        self.s.m.bin(self.cur, op, a, b)
    }

    fn rq_k(&mut self, op: Bin, a: V, b: u32) -> V {
        let b = self.s.m.i32(b);
        self.rq(op, a, b)
    }

    fn rq_is(&mut self, p: u8, a: V, b: u32) -> V {
        let b = self.s.m.i32(b);
        self.s.m.cmp(self.cur, p, a, b)
    }

    fn rq_pick(&mut self, on: V, a: V, b: V) -> V {
        self.s.m.select(self.cur, on, a, b)
    }

    fn rq_host(&mut self, dword: u32) -> V {
        self.host_word(RootType::Other(USER_REFLECTIONS), 0, dword)
    }

    /// The value register `reg` holds where the instruction at byte `at` reads it.
    fn rq_read(&mut self, at: usize, reg: Reg) -> Result<V, Why> {
        let v = self
            .x
            .p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.machine.offset == at)
            .and_then(|i| i.read(reg))
            .ok_or("a register the reflections' change reads")?;
        self.i32_of(v)
    }

    /// The rate of layer `layer` (0 opaque, 1 glass, 2 water) in the host's word.
    fn rq_rate(&mut self, layer: V) -> V {
        let rates = self.rq_host(RATES);
        let by = self.rq_k(Bin::Shl, layer, 2);
        let by = self.rq_k(Bin::And, by, 31);
        let rate = self.rq(Bin::LShr, rates, by);
        let rate = self.rq_k(Bin::And, rate, 7);
        let none = self.s.m.i32(0);
        let known = self.rq_is(pred::IULT, layer, 3);
        self.rq_pick(known, rate, none)
    }

    /// The share an adaptive pixel gets, 0 to 3, by its rate (5, 6, 7) and the title's own level (0 to 3):
    /// 5: {1/16, 1/8, 1/4, 1/4}, 6: {1/8, 1/4, 1/2, 1/2}, both as 2^(share - 4); 7: (share + 1) / 4.
    fn rq_share(&mut self, rate: V, level: V) -> V {
        let next = self.rq_k(Bin::Add, level, 1);
        let (two, three) = (self.s.m.i32(2), self.s.m.i32(3));
        let over = self.rq_is(pred::IUGT, level, 2);
        let low = self.rq_pick(over, two, level);
        let over = self.rq_is(pred::IUGT, next, 3);
        let medium = self.rq_pick(over, three, next);
        let is_medium = self.rq_is(pred::EQ, rate, 6);
        let share = self.rq_pick(is_medium, medium, low);
        let is_high = self.rq_is(pred::EQ, rate, 7);
        self.rq_pick(is_high, level, share)
    }

    /// Where pixel `(lx, ly)` of block `(bx, by)` stands, 0 to 3, in a random order of the block's four that
    /// turns with `cycle`: one of the 24 permutations, each as likely.
    fn rq_place(&mut self, block: [V; 2], cycle: V, tag: u32, [lx, ly]: [V; 2]) -> V {
        let x = self.rq_k(Bin::Shl, block[0], 16);
        let mut h = self.rq(Bin::Or, x, block[1]);
        h = self.rq_k(Bin::Xor, h, 0x9e37_79b9);
        let tag = self.s.m.i32(tag);
        for mix in [cycle, tag] {
            let up = self.rq_k(Bin::Shl, h, 6);
            let down = self.rq_k(Bin::LShr, h, 2);
            let sum = self.rq(Bin::Add, mix, up);
            let sum = self.rq(Bin::Add, sum, down);
            h = self.rq(Bin::Xor, h, sum);
        }
        for (shift, by) in [(16, 0x21f0_aaad), (15, 0xf35a_2d97)] {
            let s = self.rq_k(Bin::LShr, h, shift);
            h = self.rq(Bin::Xor, h, s);
            h = self.rq_k(Bin::Mul, h, by);
        }
        let s = self.rq_k(Bin::LShr, h, 15);
        h = self.rq(Bin::Xor, h, s);
        let pair = self.rq_k(Bin::And, h, 0xffff);
        let pair = self.rq_k(Bin::Mul, pair, 3);
        let pair = self.rq_k(Bin::LShr, pair, 16);
        let is_0 = self.rq_is(pred::EQ, pair, 0);
        let is_1 = self.rq_is(pred::EQ, pair, 1);
        let across = self.rq(Bin::Xor, lx, ly);
        let high = self.rq_pick(is_1, lx, across);
        let high = self.rq_pick(is_0, ly, high);
        let low = self.rq_pick(is_0, lx, ly);
        let bit = |l: &mut Self, n: u32| {
            let b = l.rq_k(Bin::LShr, h, n);
            l.rq_k(Bin::And, b, 1)
        };
        let (b16, b17, b18) = (bit(self, 16), bit(self, 17), bit(self, 18));
        let high = self.rq(Bin::Xor, high, b16);
        let first = self.rq_is(pred::EQ, high, 0);
        let turn = self.rq_pick(first, b17, b18);
        let low = self.rq(Bin::Xor, low, turn);
        let high = self.rq_k(Bin::Shl, high, 1);
        self.rq(Bin::Or, high, low)
    }

    fn rq_turn(&mut self, place: V, step: V) -> V {
        let v = self.rq(Bin::Sub, place, step);
        self.rq_k(Bin::And, v, 3)
    }

    /// The cull's level (v12, 0 to 3) carried to where its answer is used: 0x0a08 `v_mov_b32 v21, 1` gives
    /// level + 1, which the code only compares with 0.
    pub(super) fn reflection_level(&mut self, inst: &Inst) -> Result<Option<V>, Why> {
        if self.reflections != Some(Reflections::Cull) || inst.machine.offset != 0x0a08 {
            return Ok(None);
        }
        let level = self.rq_read(0x0990, Reg::V(12))?;
        let level = self.rq_k(Bin::And, level, 3);
        Ok(Some(self.rq_k(Bin::Add, level, 1)))
    }

    /// The cull's `v_cmpx_ne_u32 0, v20` at 0x0a4c, "this ray is kept" (`r`).
    pub(super) fn reflection_kept(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        if self.reflections != Some(Reflections::Cull) || inst.machine.offset != 0x0a4c {
            return Ok(r);
        }
        let layer = self.rq_read(0x0038, Reg::S(6))?;
        let x = self.rq_read(0x019c, Reg::V(2))?;
        let y = self.rq_read(0x01a0, Reg::V(3))?;
        let level = self.rq_read(0x0a3c, Reg::V(21))?;
        let level = self.rq_k(Bin::Sub, level, 1);
        let level = self.rq_k(Bin::And, level, 3);
        let frame = self.rq_host(FRAME);
        let rate = self.rq_rate(layer);
        let high = self.rq_is(pred::EQ, rate, 7);
        let sparse = self.rq_k(Bin::Sub, rate, 5);
        let sparse = self.rq_is(pred::IULT, sparse, 2);

        let half = |l: &mut Self, v: V| l.rq_k(Bin::LShr, v, 1);
        let odd = |l: &mut Self, v: V| l.rq_k(Bin::And, v, 1);
        let block = [half(self, x), half(self, y)];
        let of_four = [half(self, block[0]), half(self, block[1])];
        let in_block = [odd(self, x), odd(self, y)];
        let in_four = [odd(self, block[0]), odd(self, block[1])];
        let by_4 = self.rq_k(Bin::LShr, frame, 2);
        let by_16 = self.rq_k(Bin::LShr, frame, 4);
        let cycle = self.rq_pick(sparse, by_16, by_4);
        let pixel = self.rq_place(block, cycle, 0x424c_4b53, in_block);
        let quad = self.rq_place(of_four, cycle, 0x5355_5052, in_four);

        let own = self.rq_k(Bin::Add, level, 1);
        let count = self.rq_pick(high, own, rate);
        let step = self.rq(Bin::Mul, frame, count);
        let turn = self.rq_turn(pixel, step);
        let dense_kept = self.s.m.cmp(self.cur, pred::IULT, turn, count);

        let turn = self.rq_turn(quad, frame);
        let quad_16 = self.rq_is(pred::EQ, turn, 0);
        let turn = self.rq_turn(pixel, by_4);
        let pixel_16 = self.rq_is(pred::EQ, turn, 0);
        let one_16 = self.rq(Bin::And, quad_16, pixel_16);
        let step = odd(self, frame);
        let step = self.rq_k(Bin::Shl, step, 1);
        let turn = self.rq_turn(quad, step);
        let quad_8 = self.rq_is(pred::IULT, turn, 2);
        let step = half(self, frame);
        let turn = self.rq_turn(pixel, step);
        let pixel_8 = self.rq_is(pred::EQ, turn, 0);
        let one_8 = self.rq(Bin::And, quad_8, pixel_8);
        let turn = self.rq_turn(pixel, frame);
        let one_4 = self.rq_is(pred::EQ, turn, 0);
        let step = self.rq_k(Bin::Shl, frame, 1);
        let turn = self.rq_turn(pixel, step);
        let one_2 = self.rq_is(pred::IULT, turn, 2);
        let share = self.rq_share(rate, level);
        let mut kept = one_16;
        for (n, at) in [(1, one_8), (2, one_4), (3, one_2)] {
            let is = self.rq_is(pred::EQ, share, n);
            kept = self.rq_pick(is, at, kept);
        }
        let kept = self.rq_pick(sparse, kept, dense_kept);
        let ours = self.rq_is(pred::NE, rate, 0);
        Ok(self.rq_pick(ours, kept, r))
    }

    /// The word the cull stores (`r`, of the `v_cndmask_b32` at 0x0b94).
    pub(super) fn reflection_word_of(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        if self.reflections != Some(Reflections::Cull) || inst.machine.offset != 0x0b94 {
            return Ok(r);
        }
        let layer = self.rq_read(0x0038, Reg::S(6))?;
        let level = self.rq_read(0x0a3c, Reg::V(21))?;
        let level = self.rq_k(Bin::Sub, level, 1);
        let level = self.rq_k(Bin::And, level, 3);
        let rate = self.rq_rate(layer);
        let share = self.rq_share(rate, level);
        let share = self.rq_k(Bin::Shl, share, 24);
        let word = self.rq_k(Bin::And, r, !(3 << 24));
        let word = self.rq(Bin::Or, word, share);
        let adaptive = self.rq_is(pred::IUGE, rate, 5);
        Ok(self.rq_pick(adaptive, word, r))
    }

    /// The opaque ray set-up's place in its 128x128 table of samples.
    pub(super) fn reflection_texel(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        let Some(Reflections::OpaqueRays { table, frame: (at, sgpr), .. }) = self.reflections else {
            return Ok(r);
        };
        if inst.machine.offset != table {
            return Ok(r);
        }
        let frame = self.rq_read(at, Reg::S(sgpr))?;
        let turn = self.rq_k(Bin::LShr, frame, 3);
        let turn = self.rq_k(Bin::And, turn, 7);
        let x = self.rq_k(Bin::Mul, turn, 37);
        let x = self.rq(Bin::Add, r, x);
        let x = self.rq_k(Bin::And, x, 127);
        let y = self.rq_k(Bin::Mul, turn, 89);
        let row = self.rq_k(Bin::LShr, r, 7);
        let y = self.rq(Bin::Add, row, y);
        let y = self.rq_k(Bin::And, y, 127);
        let y = self.rq_k(Bin::Shl, y, 7);
        let moved = self.rq(Bin::Or, y, x);
        let rates = self.rq_host(RATES);
        let on = self.rq_is(pred::NE, rates, 0);
        Ok(self.rq_pick(on, moved, r))
    }

    /// One of the two random bytes a ray set-up reads of its table (`r`, as a float).
    pub(super) fn reflection_number(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        let offset = inst.machine.offset;
        let (x, y, second) = match self.reflections {
            Some(Reflections::OpaqueRays { numbers: true, .. }) if matches!(offset, 0x1ab8 | 0x1abc) => {
                let x = self.rq_read(0x0328, Reg::V(10))?;
                let y = self.rq_read(0x0328, Reg::V(11))?;
                let attempt = self.rq_read(0x1a90, Reg::S(15))?;
                let attempt = self.rq_k(Bin::Shl, attempt, 16);
                (self.rq(Bin::Xor, x, attempt), y, offset == 0x1ab8)
            }
            Some(Reflections::WaterRays { numbers }) if numbers.contains(&offset) => {
                let word = inst.reads.iter().find(|r| matches!(r.0, Reg::V(_))).ok_or("the table's word")?.1;
                let load = self
                    .x
                    .p
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .find(|i| i.name() == "buffer_load_format_x" && i.writes.iter().any(|w| w.1 == word))
                    .ok_or("the table's read")?;
                let index = load.reads.iter().find(|r| matches!(r.0, Reg::V(_))).ok_or("the table's index")?.1;
                let (word, index) = (self.i32_of(word)?, self.i32_of(index)?);
                let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
                    return Err("the rays' group");
                };
                let (e, i32t) = (self.s.entry, self.s.t.i32);
                let thread = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
                let x = self.rq_k(Bin::Mul, word, 0x9e37_79b9);
                let x = self.rq(Bin::Add, x, index);
                let y = self.rq_k(Bin::Shl, group, 8);
                (x, self.rq(Bin::Add, y, thread), offset == numbers[1])
            }
            _ => return Ok(r),
        };
        let z = self.rq_host(FRAME);
        // PCG3D (Jarzynski and Olano, "Hash Functions for GPU Rendering", 2020)
        let mut v = [x, y, z];
        for a in &mut v {
            *a = self.rq_k(Bin::Mul, *a, 1_664_525);
            *a = self.rq_k(Bin::Add, *a, 1_013_904_223);
        }
        for round in 0..2 {
            for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
                let p = self.rq(Bin::Mul, v[j], v[k]);
                v[i] = self.rq(Bin::Add, v[i], p);
            }
            if round == 0 {
                for a in &mut v {
                    let s = self.rq_k(Bin::LShr, *a, 16);
                    *a = self.rq(Bin::Xor, *a, s);
                }
            }
        }
        let bits = self.rq_k(Bin::LShr, v[usize::from(second)], 8);
        let u = self.s.m.cast(self.cur, Cast::UiToFp, bits, self.s.t.f32);
        let scale = self.s.m.f32((256.0f32 / 16_777_216.0).to_bits());
        let u = self.rq(Bin::Mul, u, scale);
        let half = self.s.m.f32((-0.5f32).to_bits());
        let u = self.rq(Bin::Add, u, half);
        let rates = self.rq_host(RATES);
        let on = self.rq_is(pred::NE, rates, 0);
        Ok(self.rq_pick(on, u, r))
    }

    /// The materials' mask dither bypass (`r`).
    pub(super) fn reflection_mask(&mut self, inst: &Inst, r: V) -> Result<V, Why> {
        let Some(Reflections::Masks { tests }) = self.reflections else {
            return Ok(r);
        };
        if !tests.contains(&inst.machine.offset) {
            return Ok(r);
        }
        let term = self.fsrc(inst, 0)?;
        let one = self.s.m.f32(1.0f32.to_bits());
        let whole = self.s.m.cmp(self.cur, pred::OGE, term, one);
        let rates = self.rq_host(RATES);
        let on = self.rq_is(pred::NE, rates, 0);
        Ok(self.rq_pick(on, whole, r))
    }

    /// The place in table 1 (in dwords) of the descriptor `leaf`, and the table's parameter.
    fn rq_entry(&self, leaf: &Source) -> Option<(usize, u32)> {
        let Source::Loaded { load, first } = leaf else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let root = self.x.native.layout.get(a.param)?;
        (root.root == RootType::Table && root.slot == 1 && a.dynamic.is_none())
            .then_some((a.param, a.offset / 4 + u32::from(*first)))
    }

    /// The word of a texel of the 2-D texture at dword `entry` of the table (its parameter `param`).
    fn rq_load(&mut self, param: usize, entry: u32, at: &[V], word: bool) -> Result<[V; 3], Why> {
        let Val::I32(base) = self.user(param, 0) else {
            return Err("the reflections' table");
        };
        let address = self.rq_k(Bin::Add, base, 4 * entry);
        let index = self.heap_slot(RootType::Table, address, false);
        self.slot_entries.insert((1, entry / 8));
        let h = self.s.heap_handle(self.cur, index, false, false, (2, if word { 0x405 } else { 0x409 }));
        let (zero, iu) = (self.s.m.i32(0), self.s.m.undef(self.s.t.i32));
        let args = [h, zero, at[0], at[1], iu, iu, iu, iu];
        let r = if word {
            let i32t = self.s.t.i32;
            let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            self.s.op(self.cur, "textureLoad.i32", Attr::ReadOnly, ret, 66, &args)
        } else {
            self.s.op(self.cur, "textureLoad.f32", Attr::ReadOnly, self.s.t.res_ret, 66, &args)
        };
        let c = self.cur;
        Ok([0, 1, 2].map(|i| self.s.m.extract(c, r, i)))
    }

    /// A resolve's store of its result, guarded for Ray Reconstruction.
    pub(super) fn reflection_store(
        &mut self,
        site: Site,
        src: &Source,
        props: (u32, u32),
        at: &[V],
        guard: Option<V>,
    ) -> Result<Option<V>, Why> {
        let Some(Reflections::Resolve(resolve)) = self.reflections else {
            return Ok(guard);
        };
        let leaves: Vec<_> = src.leaves().into_iter().map(|l| self.rq_entry(l)).collect();
        let (Some(&Some((param, _))), true) = (
            leaves.first(),
            leaves.iter().all(|l| l.is_some_and(|l| resolve.outputs.contains(&l.1))),
        ) else {
            return Ok(guard);
        };
        let size = self.rq_host(if resolve.shift.is_some() { LAYER_SIZE } else { OPAQUE_SIZE });
        let width = self.rq_k(Bin::And, size, 0xffff);
        let height = self.rq_k(Bin::LShr, size, 16);
        let c = self.cur;
        let in_x = self.s.m.cmp(c, pred::IULT, at[0], width);
        let in_y = self.s.m.cmp(c, pred::IULT, at[1], height);
        let inside = self.rq(Bin::And, in_x, in_y);
        let ours = guard.map_or(inside, |g| self.rq(Bin::And, g, inside));
        let h = self.handle(site, src, false, props)?;
        let outer = self.begin_guarded(Some(ours));
        let (taken, scale) = match resolve.shift {
            None => (None, None),
            Some(shift) => {
                let word = self.rq_load(param, resolve.rays, at, true)?[0];
                let rates = self.rq_host(RATES);
                let rate = self.rq_k(Bin::LShr, rates, shift);
                let rate = self.rq_k(Bin::And, rate, 7);
                let a_ray = self.rq_is(pred::NE, word, u32::MAX);
                let culled = self.rq_k(Bin::And, word, CULLED);
                let culled = self.rq_is(pred::NE, culled, 0);
                let ours = self.rq_is(pred::NE, rate, 0);
                let taken = if resolve.fills {
                    let no = self.s.m.bool(true);
                    let traced = self.rq(Bin::Xor, culled, no);
                    let own = self.rq(Bin::Or, traced, ours);
                    self.rq(Bin::And, a_ray, own)
                } else {
                    a_ray
                };
                (Some(taken), Some(self.rq_scale(word, rate, culled)))
            }
        };
        let inner = taken.map(|t| self.begin_guarded(Some(t)));
        let mut color = self.rq_load(param, resolve.samples, at, false)?;
        if resolve.shift.is_some() {
            // Scrub non-finite (`NaN`/`±Inf`) and extreme pre-scale spikes (`>= 48.0` or
            // `<= -65000.0`) in water/alpha resolve before sparse inverse-rate scaling
            // (`09-darner 66d7c0c5`, `W12D-6a`). Ordered comparisons return false for `NaN`
            // and `±Inf`, preventing `rq_rgb9e5` from clamping `+Inf` to `65408.0` (which
            // DLSS Ray Reconstruction smeared into glowing white/magenta bars on water).
            let c = self.cur;
            let zero_f = self.s.m.f32(0);
            let pre_max = self.s.m.f32(48.0f32.to_bits());
            let neg_limit = self.s.m.f32((-65000.0f32).to_bits());
            let ch_ok = color.map(|ch| {
                let below = self.s.m.cmp(c, pred::OLT, ch, pre_max);
                let above = self.s.m.cmp(c, pred::OGT, ch, neg_limit);
                self.s.m.bin(c, Bin::And, below, above)
            });
            let rg_ok = self.s.m.bin(c, Bin::And, ch_ok[0], ch_ok[1]);
            let all_ok = self.s.m.bin(c, Bin::And, rg_ok, ch_ok[2]);
            color = color.map(|ch| self.s.m.select(c, all_ok, ch, zero_f));
        }
        if let Some(scale) = scale {
            color = color.map(|c| self.rq(Bin::Mul, c, scale));
            // Hue-preserving cap on sparse post-scale spikes (`max_ch > 24.0` when
            // `scale > 1.0`, `09-darner 66d7c0c5`, `W12D-6a`): prevents single 16x-boosted
            // glints from exploding into glowing white/magenta bars while leaving normal
            // sky/water reflections untouched.
            let c = self.cur;
            let one_f = self.s.m.f32(1.0f32.to_bits());
            let post_cap = self.s.m.f32(24.0f32.to_bits());
            let scaled_up = self.s.m.cmp(c, pred::OGT, scale, one_f);
            let rg_gt = self.s.m.cmp(c, pred::OGT, color[0], color[1]);
            let max_rg = self.s.m.select(c, rg_gt, color[0], color[1]);
            let b_gt = self.s.m.cmp(c, pred::OGT, color[2], max_rg);
            let max_ch = self.s.m.select(c, b_gt, color[2], max_rg);
            let over_cap = self.s.m.cmp(c, pred::OGT, max_ch, post_cap);
            let do_cap = self.s.m.bin(c, Bin::And, scaled_up, over_cap);
            let safe_max = self.s.m.select(c, do_cap, max_ch, post_cap);
            let cap_mul = self.s.m.bin(c, Bin::SDiv, post_cap, safe_max);
            let final_mul = self.s.m.select(c, do_cap, cap_mul, one_f);
            color = color.map(|ch| self.s.m.bin(c, Bin::Mul, ch, final_mul));
        }
        let word = self.rq_rgb9e5(color);
        let word = self.as_float(word);
        let mut args = vec![h];
        args.extend(at);
        args.extend([word; 4]);
        args.push(self.s.m.i8(0xF));
        let void = self.s.t.void;
        self.s.op(self.cur, "textureStore.f32", Attr::NoUnwind, void, 67, &args);
        let (yes, no) = (self.s.m.bool(true), self.s.m.bool(false));
        let mut stored = yes;
        if let Some(inner) = inner {
            stored = self.end_guarded(inner, &[(yes, no)])[0];
        }
        let stored = self.end_guarded(outer, &[(stored, no)])[0];
        let left = self.rq(Bin::Xor, stored, yes);
        Ok(Some(guard.map_or(left, |g| self.rq(Bin::And, g, left))))
    }

    /// What a sample counts for: 1 over the rate the pixel's ray was traced at, 0 where it was
    /// culled, and 1.0x for non-RT pixels (bit 31 clear: SSR hits & fallbacks, `09-darner d7950894`).
    fn rq_scale(&mut self, word: V, rate: V, culled: V) -> V {
        let f = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let share = self.rq_k(Bin::LShr, word, 24);
        let share = self.rq_k(Bin::And, share, 3);
        let is = [1, 2, 3].map(|n| self.rq_is(pred::EQ, share, n));
        let by = |l: &mut Self, v: [f32; 4]| {
            let mut x = f(l, v[0]);
            for n in 0..3 {
                let k = f(l, v[n + 1]);
                x = l.rq_pick(is[n], k, x);
            }
            x
        };
        let sparse = by(self, [16.0, 8.0, 4.0, 2.0]);
        let dense = by(self, [4.0, 2.0, 4.0 / 3.0, 1.0]);
        let mut x = f(self, 1.0);
        for (n, k) in [(1, 4.0), (2, 2.0), (3, 4.0 / 3.0)] {
            let (is, k) = (self.rq_is(pred::EQ, rate, n), f(self, k));
            x = self.rq_pick(is, k, x);
        }
        for (n, k) in [(5, sparse), (6, sparse), (7, dense)] {
            let is = self.rq_is(pred::EQ, rate, n);
            x = self.rq_pick(is, k, x);
        }
        // `09-darner d7950894`: only hardware-RT pixels (ray word bit 31 = 1) pass through the
        // ray budget cull pass (`03e3e26783a5799b`). SSR hits (`bits 31..30 = 0b00`) and
        // distance/cubemap fallbacks (`0b01`) are never culled or tagged and keep 1.0x radiance.
        let rt_bit = self.rq_k(Bin::And, word, RT_BIT);
        let is_rt = self.rq_is(pred::NE, rt_bit, 0);
        let one = f(self, 1.0);
        let x = self.rq_pick(is_rt, x, one);
        // (with 4 of 4, and without a rate, the cull's bit is not ours to read)
        let some = self.rq_k(Bin::And, rate, 3);
        let some = self.rq_is(pred::NE, some, 0);
        let none = self.rq(Bin::And, some, culled);
        let none = self.rq(Bin::And, none, is_rt);
        let zero = f(self, 0.0);
        self.rq_pick(none, zero, x)
    }

    /// `rgb` as the resolves store it, R9G9B9E5 in one word.
    fn rq_rgb9e5(&mut self, rgb: [V; 3]) -> V {
        let c = self.cur;
        let (zero, limit) = (self.s.m.f32(0), self.s.m.f32(65408.0f32.to_bits()));
        let rgb = rgb.map(|v| {
            let m = &mut self.s.m;
            let positive = m.cmp(c, pred::OGT, v, zero);
            let v = m.select(c, positive, v, zero);
            let over = m.cmp(c, pred::OGT, v, limit);
            m.select(c, over, limit, v)
        });
        let mut top = rgb[0];
        for v in &rgb[1..] {
            let more = self.s.m.cmp(c, pred::OGT, *v, top);
            top = self.rq_pick(more, *v, top);
        }
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let bits = self.s.m.cast(c, Cast::Bitcast, top, i32t);
        let exponent = self.rq_k(Bin::LShr, bits, 23);
        let small = self.rq_is(pred::IULT, exponent, 111);
        let exponent = self.rq_k(Bin::Sub, exponent, 111);
        let none = self.s.m.i32(0);
        let exponent = self.rq_pick(small, none, exponent);
        let unit = |l: &mut Self, exponent: V| {
            let k = l.s.m.i32(151);
            let bits = l.rq(Bin::Sub, k, exponent);
            let bits = l.rq_k(Bin::Shl, bits, 23);
            l.s.m.cast(c, Cast::Bitcast, bits, f32t)
        };
        let by = unit(self, exponent);
        let mantissa = self.rq(Bin::Mul, top, by);
        let full = self.s.m.f32(511.5f32.to_bits());
        let up = self.s.m.cmp(c, pred::OGE, mantissa, full);
        let up = self.s.m.cast(c, Cast::ZExt, up, i32t);
        let exponent = self.rq(Bin::Add, exponent, up);
        let by = unit(self, exponent);
        let half = self.s.m.f32(0.5f32.to_bits());
        let mut word = self.rq_k(Bin::Shl, exponent, 27);
        for (v, shift) in rgb.into_iter().zip([0, 9, 18]) {
            let v = self.rq(Bin::Mul, v, by);
            let v = self.rq(Bin::Add, v, half);
            let v = self.s.m.cast(c, Cast::FpToUi, v, i32t);
            let v = self.rq_k(Bin::Shl, v, shift);
            word = self.rq(Bin::Or, word, v);
        }
        word
    }
}

#[cfg(test)]
mod tests {
    /// Reference model of `rq_scale` with `09-darner d7950894` bit-31 guard.
    fn sparse_scale(word: u32, count: u32) -> f32 {
        let count = count & 7;
        let is_sparse = count != 0 && count != 4;
        let mut traced_scale = match count {
            1 => 4.0,
            2 => 2.0,
            3 => 4.0 / 3.0,
            _ => 1.0,
        };
        let tag = (word >> 24) & 3;
        if count == 5 || count == 6 {
            traced_scale = match tag {
                1 => 8.0,
                2 => 4.0,
                3 => 2.0,
                _ => 16.0,
            };
        } else if count == 7 {
            traced_scale = match tag {
                1 => 2.0,
                2 => 4.0 / 3.0,
                3 => 1.0,
                _ => 4.0,
            };
        }
        let is_rt = (word & 0x8000_0000) != 0;
        let traced_scale = if is_rt { traced_scale } else { 1.0 };
        let is_culled = (word & 0x2000_0000) != 0;
        if is_sparse && is_culled && is_rt { 0.0 } else { traced_scale }
    }

    #[test]
    fn non_rt_pixels_keep_unit_scale_across_all_tiers() {
        for count in 0..=7 {
            for top in [0x0000_0000u32, 0x4000_0000u32] {
                for tag in 0..=3u32 {
                    let word = top | (tag << 24);
                    assert_eq!(sparse_scale(word, count), 1.0, "count={count} word={word:#x}");
                }
            }
        }
    }

    #[test]
    fn rt_pixels_apply_unbiased_subsampling_scales_and_cull() {
        for count in [5u32, 6u32] {
            for (tag, expected) in [(0, 16.0), (1, 8.0), (2, 4.0), (3, 2.0)] {
                let traced = 0x8000_0000u32 | (tag << 24);
                let culled = traced | 0x2000_0000u32;
                assert_eq!(sparse_scale(traced, count), expected);
                assert_eq!(sparse_scale(culled, count), 0.0);
            }
        }
        for (tag, expected) in [(0, 4.0), (1, 2.0), (2, 4.0 / 3.0), (3, 1.0)] {
            let traced = 0x8000_0000u32 | (tag << 24);
            let culled = traced | 0x2000_0000u32;
            assert!((sparse_scale(traced, 7) - expected).abs() < 1e-6);
            assert_eq!(sparse_scale(culled, 7), 0.0);
        }
        assert_eq!(sparse_scale(0x8000_0000, 1), 4.0);
        assert_eq!(sparse_scale(0xa000_0000, 1), 0.0);
        assert_eq!(sparse_scale(0x8000_0000, 4), 1.0);
    }

    /// Reference model of the `W12D-6a` (`09-darner 66d7c0c5`) water/alpha DLSS-RR scrub
    /// and hue-preserving sparse post-scale cap.
    fn scrub_and_cap(rgb: [f32; 3], scale: f32) -> [f32; 3] {
        let all_ok = rgb.iter().all(|&ch| ch > -65000.0 && ch < 48.0);
        let mut color = if all_ok { rgb } else { [0.0; 3] };
        color = color.map(|ch| ch * scale);
        let max_ch = color[0].max(color[1]).max(color[2]);
        let do_cap = scale > 1.0 && max_ch > 24.0;
        let final_mul = if do_cap { 24.0 / max_ch } else { 1.0 };
        color.map(|ch| ch * final_mul)
    }

    #[test]
    fn water_resolve_scrubs_nonfinite_spikes_and_preserves_hue_when_capping() {
        // NaN, ±Inf, >= 48.0, and <= -65000.0 zero the entire pixel.
        assert_eq!(scrub_and_cap([f32::NAN, 1.0, 2.0], 16.0), [0.0; 3]);
        assert_eq!(scrub_and_cap([1.0, f32::INFINITY, 2.0], 16.0), [0.0; 3]);
        assert_eq!(scrub_and_cap([1.0, 2.0, f32::NEG_INFINITY], 4.0), [0.0; 3]);
        assert_eq!(scrub_and_cap([48.0, 1.0, 1.0], 1.0), [0.0; 3]);
        assert_eq!(scrub_and_cap([-65000.0, 1.0, 1.0], 1.0), [0.0; 3]);

        // Normal sky/water reflections (<= 24.0 after scaling) stay untouched.
        assert_eq!(scrub_and_cap([0.5, 1.0, 1.5], 16.0), [8.0, 16.0, 24.0]);

        // Unscaled (`scale == 1.0`) values in (24.0, 48.0) stay uncapped.
        assert_eq!(scrub_and_cap([30.0, 15.0, 6.0], 1.0), [30.0, 15.0, 6.0]);

        // Sparse-boosted glint (`scale > 1.0`, `max_ch > 24.0`) caps max to 24.0 while
        // preserving exact RGB channel ratios (hue).
        let capped = scrub_and_cap([3.0, 1.5, 0.75], 16.0); // [48, 24, 12] -> [24, 12, 6]
        assert!((capped[0] - 24.0).abs() < 1e-6);
        assert!((capped[1] - 12.0).abs() < 1e-6);
        assert!((capped[2] - 6.0).abs() < 1e-6);
    }
}
