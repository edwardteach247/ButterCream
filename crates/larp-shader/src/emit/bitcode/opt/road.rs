//! The road materials read the normals of four independently skipped layers
//! at two pairs of parallax coordinates. Adjacent pixels may skip different
//! layers, and the gradient the card then takes for a read uses a pixel that
//! never made the coordinates: a dark or bright speck under headlights. Take
//! fine differences of both pairs at their common join, before any layer can
//! lose a neighbour.
//!
//! The title has many such materials, so the program's shape decides and not
//! its hash. [`Module::road_layers`] accepts nothing but the four reads with
//! all of these, and a program that lacks one of them stays as it is:
//!
//! - an implicit read of two coordinates, of which just the first two
//!   channels are used, as a normal is, and of a texture of two dimensions;
//! - both coordinates chosen by one condition, in one block, from the same two
//!   pairs in every layer, and by another condition in each layer;
//! - the four coordinates are different values that meet in one block from
//!   two arms or more, and that block is on every path to the first layer;
//! - each layer is one branch around the read, the read is on every path
//!   through it, and the layers follow one another directly.
//!
//! Another such read in a block that several ways lead to has no branch of its
//! own: it is no layer, and it keeps its form.
//!
//! What such a program reads does not change: the same views at the same
//! coordinates, in the same branches, with the same offsets and level clamp.

use super::*;

struct Layer {
    block: usize,
    at: usize,
    condition: V,
    coords: [V; 4],
    guard: usize,
    next: usize,
}

impl Module {
    fn road_op(&self, v: V) -> Option<&Op> {
        let V::Inst(i) = v else { return None };
        Some(&self.insts[i as usize].op)
    }

    fn road_layers(&self) -> Option<(usize, [Layer; 4])> {
        let sample = *self.func_ids.get("dx.op.sample.f32")?;
        let tree = self.dominator_tree();
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut channels = vec![0u32; self.insts.len()];
        for &b in &tree.order {
            let block = &self.blocks[b];
            for &i in block.phis.iter().chain(&block.body) {
                home[i as usize] = b;
                if let Op::Extract(V::Inst(read), channel) = self.insts[i as usize].op {
                    channels[read as usize] |= 1u32.checked_shl(channel)?;
                }
            }
        }
        let owner = |v| match v {
            V::Inst(i) if home[i as usize] != usize::MAX => Some(home[i as usize]),
            _ => None,
        };
        let term = |b: usize| self.blocks.get(b).and_then(|blk| blk.term);
        let int_value = |v: V| self.int_value(v);
        let is_undef = |v: V| self.is_undef_val(v);
        let type_of = |v: V| match v {
            V::Inst(i) => self.insts[i as usize].ty,
            V::Const(i) => self.consts[i as usize].0,
            _ => Ty(0),
        };
        // The console registers are still integer bits at both the phis
        // and the selects (and under `live_quads`, an outer lane-active Select
        // may wrap the inner coordinate Select).
        let coordinate = |v: V| {
            let bits = match self.road_op(v)? {
                Op::Cast(Cast::Bitcast, inner) => *inner,
                _ => v,
            };
            let mut cur = bits;
            for _ in 0..2 {
                let &Op::Select(cond, a, b) = self.road_op(cur)? else {
                    return None;
                };
                if let Some(arm) = owner(cur) {
                    return Some((arm, cond, [a, b]));
                }
                cur = a;
            }
            None
        };
        let mut layers = Vec::new();
        for &block in &tree.order {
            for (at, &i) in self.blocks[block].body.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if *f != sample || channels[i as usize] != 3 {
                    continue;
                }
                let [op, _, _, x, y, z, w, _, oy, oz, _] = args[..] else {
                    return None;
                };
                let (Some((arm, cond, [u, s])), Some((other, c, [v, t]))) =
                    (coordinate(x), coordinate(y))
                else {
                    continue;
                };
                if int_value(op) != Some(60)
                    || ![z, w, oz].into_iter().all(&is_undef)
                    // (without an offset along y, y is the slice of a 1D array)
                    || is_undef(oy)
                    || arm != other
                    || cond != c
                    || !dominates(&tree.idom, arm, block)
                {
                    return None;
                }
                // The other edge skips the entire layer. Even with nested
                // branches, the read must run on every path out of this arm.
                let &[guard] = tree.preds[arm].as_slice() else {
                    continue;
                };
                let Term::CondBr(_, a, b) = term(guard)? else {
                    return None;
                };
                let next = if a == arm {
                    b
                } else if b == arm {
                    a
                } else {
                    return None;
                };
                let &[p, q] = tree.preds[next].as_slice() else {
                    return None;
                };
                let exit = if p == guard {
                    q
                } else if q == guard {
                    p
                } else {
                    return None;
                };
                if !dominates(&tree.idom, block, exit) {
                    return None;
                }
                layers.push(Layer {
                    block,
                    at,
                    condition: cond,
                    coords: [u, v, s, t],
                    guard,
                    next,
                });
            }
        }
        let layers: [Layer; 4] = layers.try_into().ok()?;
        let uv = layers[0].coords;
        let join = owner(uv[0])?;
        for (i, &v) in uv.iter().enumerate() {
            if uv[..i].contains(&v)
                || owner(v)? != join
                || !matches!(
                    self.types[type_of(v).0 as usize],
                    TypeDef::Int(32) | TypeDef::Float
                )
                || !matches!(self.road_op(v), Some(Op::Phi(inputs)) if inputs.len() >= 2)
            {
                return None;
            }
        }
        if !dominates(&tree.idom, join, layers[0].guard)
            || layers.iter().enumerate().any(|(i, l)| {
                l.coords != uv
                    || (i > 0 && layers[i - 1].next != l.guard)
                    || layers[..i].iter().any(|p| p.condition == l.condition)
            })
        {
            return None;
        }
        Some((join, layers))
    }
}

impl Module {
    /// Structural road-normal gradient hoist (`02-larpcity 29ac8439d` `#1433`, GPL-3.0-or-later,
    /// `W23D-4(c)`): replaces the single-hash `ROAD_MATERIAL` gate so all matching multi-layer
    /// parallax road pixel shaders on Wave32 hosts avoid divergent derivative specks.
    pub(super) fn road_normal_gradients_shape(&mut self) -> bool {
        if self.pixel && crate::emit::lower::host_max_wave() <= 32 {
            self.rewrite_road_normals()
        } else {
            false
        }
    }

    fn rewrite_road_normals(&mut self) -> bool {
        let Some((join, layers)) = self.road_layers() else {
            return false;
        };
        let float = self.float();
        let uv = layers[0].coords.map(|v| {
            let ty = match v {
                V::Inst(i) => self.insts[i as usize].ty,
                V::Const(i) => self.consts[i as usize].0,
                _ => Ty(0),
            };
            if matches!(self.types[ty.0 as usize], TypeDef::Float) {
                v
            } else {
                self.cast(join, Cast::Bitcast, v, float)
            }
        });
        let gradients = [85, 86]
            .map(|op| uv.map(|x| self.emit_dx_op(join, "unary.f32", Attr::ReadNone, float, op, &[x])));
        let undef = self.undef(float);
        for Layer {
            block,
            at,
            condition,
            ..
        } in layers
        {
            let tail = self.blocks[block].body.split_off(at);
            let id = tail[0] as usize;
            let axes = gradients.map(|[u, v, s, t]| {
                [
                    self.select(block, condition, u, s),
                    self.select(block, condition, v, t),
                    undef,
                ]
            });
            let Op::Call(_, args) = &self.insts[id].op else {
                unreachable!("matched sample")
            };
            let mut args = args[1..].to_vec();
            args.splice(9..9, axes.into_iter().flatten());
            let ret = self.insts[id].ty;
            let V::Inst(read) = self.emit_dx_op(
                block,
                "sampleGrad.f32",
                Attr::ReadOnly,
                ret,
                63,
                &args,
            ) else {
                unreachable!()
            };
            // Keep the original result id and all its extracts.
            self.blocks[block].body.pop();
            self.insts[id].op = std::mem::replace(
                &mut self.insts[read as usize].op,
                Op::Extract(undef, 0),
            );
            self.blocks[block].body.extend(tail);
        }
        self.drop_unused_functions();
        true
    }
}
#[cfg(test)]
mod road_tests {
    use super::*;
    use crate::emit::{self, by_hash, container::SigElement, shader::Shader, validator::Validator};

    const SAMPLE: &str = "dx.op.sample.f32";
    const GRAD: &str = "dx.op.sampleGrad.f32";

    /// How a program differs from the road material.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Shape {
        Road,
        /// One layer reads three channels, so it is no normal.
        ThreeChannels,
        /// One layer selects its two coordinates by different conditions.
        MixedSelect,
        /// One layer swaps the two coordinates.
        SwappedPair,
        /// One layer reads at a pair that does not join with the others.
        OtherJoin,
        /// One layer is read in the join itself, not below it.
        InJoin,
        /// One layer reads a slice of an array: a third coordinate.
        ThreeCoordinates,
        /// One layer, or each, reads a 1D array: its second coordinate is a slice.
        OneSliceOfALine,
        SlicesOfLines,
        /// Two layers choose their pair by the same condition.
        SameCondition,
        /// The coordinates meet from three arms.
        ThreeArms,
        /// One value is a coordinate of both pairs.
        RepeatedCoordinate,
        /// One layer chooses its second coordinate above its branch.
        SplitSelects,
        /// One layer has a branch of its own around the read.
        ReadInABranch,
        /// Another branch stands between two layers.
        Apart,
        /// The road, with a read of another kind in front of the layers.
        OtherRead,
        /// The road, with a read like a layer's behind the last one, in the block
        /// both ways of that layer lead to.
        LaterRead,
        Layers(usize),
    }

    impl Shape {
        /// The road, and what may differ in it.
        const ROADS: [Shape; 4] =
            [Shape::Road, Shape::ThreeArms, Shape::OtherRead, Shape::LaterRead];

        /// Everything but the road itself, each one step away from it.
        const NEAR_MISSES: [Shape; 15] = [
            Shape::ThreeChannels,
            Shape::MixedSelect,
            Shape::SwappedPair,
            Shape::OtherJoin,
            Shape::InJoin,
            Shape::ThreeCoordinates,
            Shape::OneSliceOfALine,
            Shape::SlicesOfLines,
            Shape::SameCondition,
            Shape::RepeatedCoordinate,
            Shape::SplitSelects,
            Shape::ReadInABranch,
            Shape::Apart,
            Shape::Layers(3),
            Shape::Layers(5),
        ];
    }

    struct Road {
        s: Shader,
        join: usize,
        uv: [V; 4],
        /// Block, read and the condition of its coordinates.
        sites: Vec<(usize, V, V)>,
    }

    fn element(name: &str, kind: u8, interp: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        }
    }

    /// Two coordinate pairs that join below a branch, then layers that are
    /// each read in a branch of their own, as the road material does.
    fn road(shape: Shape) -> Road {
        let mut s = Shader::new(true);
        s.m.set_pixel(true);
        let f32t = s.t.f32;
        s.inputs.push(element("TEXCOORD", 0, 2));
        s.outputs.push(element("SV_Target", 16, 0));
        s.samplers = 1;
        let entry = s.entry;
        let (zero, undef_i, undef) = (s.m.i32(0), s.m.undef(s.t.i32), s.m.undef(f32t));
        let input = [0, 1, 2, 3].map(|c| {
            let col = s.m.i8(c);
            let id = s.m.i32(0);
            s.op(
                entry,
                "loadInput.f32",
                Attr::ReadNone,
                f32t,
                4,
                &[id, zero, col, undef_i],
            )
        });
        let image = s.heap_handle(entry, zero, false, false, (2, 0x409));
        let sampler = s.sampler_handle(entry, 0);
        let level = s.m.f32(0);
        let k = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());

        // The parallax: a read in each arm keeps it a branch.
        let (left, right, join) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        let half = k(&mut s, 0.5);
        let steep = s.m.cmp(entry, pred::OGT, input[2], half);
        let mut arms = vec![left, right];
        if shape == Shape::ThreeArms {
            let (rest, third) = (s.m.new_block(), s.m.new_block());
            s.m.terminate(entry, Term::CondBr(steep, left, rest));
            let flat = s.m.cmp(rest, pred::OGT, input[3], half);
            s.m.terminate(rest, Term::CondBr(flat, right, third));
            arms.push(third);
        } else {
            s.m.terminate(entry, Term::CondBr(steep, left, right));
        }
        let made = arms.iter().map(|&b| {
            let r = s.op(
                b,
                "sampleLevel.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                62,
                &[
                    image, sampler, input[0], input[1], undef, undef, zero, zero, undef_i, level,
                ],
            );
            let height = s.m.extract(b, r, arms.iter().position(|&x| x == b).unwrap() as u32);
            let uv = [0, 1, 2, 3].map(|n| {
                let by = k(&mut s, 0.25 * (n + 1) as f32);
                let by = s.m.bin(b, Bin::Mul, height, by);
                let value = s.m.bin(b, Bin::Add, input[n % 2], by);
                s.m.cast(b, Cast::Bitcast, value, s.t.i32)
            });
            s.m.terminate(b, Term::Br(join));
            (uv, b)
        });
        let made: Vec<([V; 4], usize)> = made.collect();
        let mut uv = [0, 1, 2, 3].map(|n| {
            let phi = s.m.phi(join, s.t.i32);
            s.m.set_phi(phi, made.iter().map(|&(uv, b)| (uv[n], b)).collect());
            phi
        });
        if shape == Shape::RepeatedCoordinate {
            uv[1] = uv[0];
        }
        // A value after the phis, so that the gradients are seen to follow.
        let mut sum = [s.m.bin(join, Bin::Mul, input[0], input[3]); 2];

        let layers = if let Shape::Layers(n) = shape { n } else { 4 };
        let (mut at, mut pair, mut sites) = (join, uv, Vec::new());
        if shape != Shape::InJoin {
            at = s.m.new_block();
            s.m.terminate(join, Term::Br(at));
        }
        let shared = {
            let edge = k(&mut s, 0.75);
            s.m.cmp(at, pred::OLT, input[2], edge)
        };
        if shape == Shape::OtherRead {
            // As the layers read, but at coordinates of its own.
            let none = s.m.i32(0);
            let r = s.op(
                at,
                "sample.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                60,
                &[
                    image, sampler, input[0], input[1], undef, undef, none, none, undef_i, level,
                ],
            );
            sum = [0, 1].map(|c| {
                let x = s.m.extract(at, r, c);
                s.m.bin(at, Bin::Add, sum[c as usize], x)
            });
        }
        for n in 0..layers {
            let odd = n + 1 == layers;
            if odd && matches!(shape, Shape::OtherJoin | Shape::Apart) {
                let (arm, next) = (s.m.new_block(), s.m.new_block());
                let one = k(&mut s, 0.125);
                let c = s.m.cmp(at, pred::OGT, sum[0], one);
                s.m.terminate(at, Term::CondBr(c, arm, next));
                let r = s.op(
                    arm,
                    "sampleLevel.f32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    62,
                    &[
                        image, sampler, input[0], input[1], undef, undef, zero, zero, undef_i,
                        level,
                    ],
                );
                let moved = s.m.extract(arm, r, 2);
                if shape == Shape::OtherJoin {
                    let moved = s.m.cast(arm, Cast::Bitcast, moved, s.t.i32);
                    pair = uv.map(|x| {
                        let phi = s.m.phi(next, s.t.i32);
                        s.m.set_phi(phi, vec![(x, at), (moved, arm)]);
                        phi
                    });
                } else {
                    sum = sum.map(|x| {
                        let more = s.m.bin(arm, Bin::Add, x, moved);
                        let phi = s.m.phi(next, f32t);
                        s.m.set_phi(phi, vec![(x, at), (more, arm)]);
                        phi
                    });
                }
                s.m.terminate(arm, Term::Br(next));
                at = next;
            }
            let in_join = n == 0 && shape == Shape::InJoin;
            let (layer, next) = if in_join {
                (at, at)
            } else {
                (s.m.new_block(), s.m.new_block())
            };
            let edge = k(&mut s, 0.1 * (n + 1) as f32);
            // Above the branch, where the layer's own condition is not yet.
            let above = (odd && shape == Shape::SplitSelects).then(|| {
                let cond = s.m.cmp(at, pred::OLT, input[2], edge);
                (cond, s.m.select(at, cond, pair[1], pair[3]))
            });
            if !in_join {
                let weight = s.m.cmp(at, pred::OGT, input[3], edge);
                s.m.terminate(at, Term::CondBr(weight, layer, next));
            }
            let cond = match above {
                Some((cond, _)) => cond,
                None if shape == Shape::SameCondition && n >= 2 => shared,
                None => s.m.cmp(layer, pred::OLT, input[2], edge),
            };
            let other = if odd && shape == Shape::MixedSelect {
                s.m.cmp(layer, pred::OLT, input[3], edge)
            } else {
                cond
            };
            let [u, v, s1, t] = pair;
            let mut xy = [
                s.m.select(layer, cond, u, s1),
                match above {
                    Some((_, second)) => second,
                    None => s.m.select(layer, other, v, t),
                },
            ]
            .map(|x| s.m.cast(layer, Cast::Bitcast, x, f32t));
            if odd && shape == Shape::SwappedPair {
                xy.swap(0, 1);
            }
            let clamp = k(&mut s, n as f32);
            let shift = s.m.i32(n as u32);
            let array = odd && shape == Shape::ThreeCoordinates;
            let line =
                shape == Shape::SlicesOfLines || odd && shape == Shape::OneSliceOfALine;
            // Texture2D, Texture2DArray or Texture1DArray.
            let kind = if array {
                7
            } else if line {
                6
            } else {
                2
            };
            let image = s.heap_handle(layer, shift, false, false, (kind, 0x409));
            let slice = if array { input[2] } else { undef };
            let along_y = if line { undef_i } else { zero };
            // The layer's block, the read's and the one behind it.
            let mut inner = None;
            let head = layer;
            if odd && shape == Shape::ReadInABranch {
                let (read, behind) = (s.m.new_block(), s.m.new_block());
                let near = s.m.cmp(head, pred::OGT, input[0], edge);
                s.m.terminate(head, Term::CondBr(near, read, behind));
                inner = Some((read, behind));
            }
            let layer = inner.map_or(head, |(read, _)| read);
            let read = s.op(
                layer,
                "sample.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                60,
                &[
                    image, sampler, xy[0], xy[1], slice, undef, shift, along_y, undef_i, clamp,
                ],
            );
            let mut xy = [0, 1].map(|c| s.m.extract(layer, read, c));
            if odd && shape == Shape::ThreeChannels {
                let z = s.m.extract(layer, read, 2);
                xy[1] = s.m.bin(layer, Bin::Mul, xy[1], z);
            }
            sites.push((layer, read, cond));
            let added = [0, 1].map(|c| s.m.bin(layer, Bin::Add, sum[c], xy[c]));
            if in_join {
                sum = added;
                continue;
            }
            let mut join_sum = |to: usize, new: [V; 2], from: [usize; 2]| {
                s.m.terminate(from[1], Term::Br(to));
                [0, 1].map(|c| {
                    let phi = s.m.phi(to, f32t);
                    s.m.set_phi(phi, vec![(sum[c], from[0]), (new[c], from[1])]);
                    phi
                })
            };
            let (added, exit) = match inner {
                Some((read, behind)) => (join_sum(behind, added, [head, read]), behind),
                None => (added, layer),
            };
            sum = join_sum(next, added, [at, exit]);
            at = next;
        }
        if shape == Shape::LaterRead {
            let edge = k(&mut s, 0.6);
            let cond = s.m.cmp(at, pred::OLT, input[3], edge);
            let [x, y] = [0, 1].map(|n| {
                let bits = s.m.select(at, cond, uv[n], uv[n + 2]);
                s.m.cast(at, Cast::Bitcast, bits, f32t)
            });
            let args = [
                image, sampler, x, y, undef, undef, zero, zero, undef_i, level,
            ];
            let r = s.op(at, "sample.f32", Attr::ReadOnly, s.t.res_ret, 60, &args);
            sum = [0, 1].map(|c| {
                let x = s.m.extract(at, r, c);
                s.m.bin(at, Bin::Add, sum[c as usize], x)
            });
        }
        for c in 0..4u8 {
            let (id, col) = (s.m.i32(0), s.m.i8(c));
            let x = sum[usize::from(c % 2)];
            s.op(
                at,
                "storeOutput.f32",
                Attr::NoUnwind,
                s.t.void,
                5,
                &[id, zero, col, x],
            );
        }
        s.m.terminate(at, Term::Ret);
        Road { s, join, uv, sites }
    }

    impl Module {
        fn road_call_args(&self, v: V, name: &str) -> Option<&[V]> {
            match self.road_op(v)? {
                Op::Call(f, args) if self.funcs[*f as usize].name == name => Some(args),
                _ => None,
            }
        }
    }

    fn count(m: &Module, name: &str) -> usize {
        let calls = |b: &crate::emit::bitcode::Block| {
            b.body
                .iter()
                .filter(|&&i| m.road_call_args(V::Inst(i), name).is_some())
                .count()
        };
        m.blocks.iter().map(calls).sum()
    }

    fn validate(mut dxil: Vec<u8>, what: &str) {
        if let Some(path) = Validator::default_path() {
            let mut v = Validator::load(Some(&path)).unwrap();
            v.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
        }
    }

    /// The gradient values of `x`: x and y, made at the end of `join`.
    fn gradients_of(m: &Module, join: usize, x: V) -> [V; 2] {
        [85, 86].map(|fine| {
            let of_x = |&v: &V| {
                m.road_call_args(v, "dx.op.unary.f32").is_some_and(|a| {
                    a.len() == 2
                        && m.int_value(a[0]) == Some(fine)
                        && matches!(m.road_op(a[1]), Some(Op::Cast(Cast::Bitcast, y)) if *y == x)
                })
            };
            let made: Vec<V> = m.blocks[join]
                .body
                .iter()
                .map(|&i| V::Inst(i))
                .filter(of_x)
                .collect();
            assert_eq!(made.len(), 1, "opcode {fine}");
            made[0]
        })
    }

    #[test]
    fn road_reads_take_the_gradients_of_the_pair_they_select() {
        let Road {
            mut s,
            join,
            uv,
            sites,
        } = road(Shape::Road);
        let before: Vec<Vec<V>> = sites
            .iter()
            .map(|&(_, read, _)| s.m.road_call_args(read, SAMPLE).unwrap().to_vec())
            .collect();
        let phis = s.m.blocks[join].phis.clone();
        let body = s.m.blocks[join].body.clone();
        let reads_below = count(&s.m, "dx.op.sampleLevel.f32");
        assert!(s.m.rewrite_road_normals());

        let m = &s.m;
        // Eight derivatives at the end of the join, and nothing else moved.
        assert_eq!(m.blocks[join].phis, phis);
        assert_eq!(m.blocks[join].body[..body.len()], body);
        assert_eq!(m.blocks[join].body.len(), body.len() + 12);
        assert!(matches!(m.blocks[join].term, Some(Term::Br(_))));
        assert_eq!(count(m, "dx.op.unary.f32"), 8);
        let [du, dv, ds, dt] = uv.map(|x| gradients_of(m, join, x));

        assert_eq!((count(m, SAMPLE), count(m, GRAD)), (0, 4));
        assert_eq!(count(m, "dx.op.sampleLevel.f32"), reads_below);
        for (&(block, read, cond), old) in sites.iter().zip(&before) {
            let V::Inst(id) = read else { unreachable!() };
            let at = m.blocks[block]
                .body
                .iter()
                .position(|&i| i == id)
                .expect("read in its branch");
            let args = m.road_call_args(read, GRAD).unwrap();
            assert_eq!((old.len(), args.len()), (11, 17));
            assert_eq!(m.int_value(args[0]), Some(63));
            // Views, coordinates, offsets and the level clamp are as they were.
            assert_eq!(args[1..10], old[1..10]);
            assert_eq!(args[16], old[10]);
            for axis in 0..2 {
                let g = &args[10 + 3 * axis..13 + 3 * axis];
                for (x, yes, no) in [(g[0], du, ds), (g[1], dv, dt)] {
                    let V::Inst(i) = x else { panic!("a select") };
                    assert!(m.blocks[block].body[..at].contains(&i));
                    let Op::Select(c, a, b) = m.insts[i as usize].op else {
                        panic!("a select")
                    };
                    assert_eq!((c, a, b), (cond, yes[axis], no[axis]));
                }
                assert!(m.is_undef_val(g[2]));
            }
        }
        for (name, attr, params) in [
            ("dx.op.unary.f32", Attr::ReadNone, 2),
            (GRAD, Attr::ReadOnly, 17),
        ] {
            let f = &m.funcs[m.func_ids[name] as usize];
            assert_eq!(f.attr, Some(attr));
            let TypeDef::Func(_, p) = &m.types[f.ty.0 as usize] else {
                panic!()
            };
            assert_eq!(p.len(), params);
        }
        // Nothing calls it any more, and the validator refuses that.
        assert!(!m.func_ids.contains_key(SAMPLE));
        // A second look finds nothing left to do.
        assert!(!s.m.rewrite_road_normals());
        validate(s.finish(), "rewritten");
    }

    #[test]
    fn other_shapes_keep_every_read_and_byte() {
        let rewritten: Vec<Shape> =
            Shape::NEAR_MISSES.into_iter().filter(|&shape| road(shape).s.m.rewrite_road_normals()).collect();
        assert!(rewritten.is_empty(), "rewritten: {rewritten:?}");
        for shape in Shape::NEAR_MISSES {
            let Road { mut s, sites, .. } = road(shape);
            let before = s.m.write();
            assert!(!s.m.rewrite_road_normals());
            assert_eq!(s.m.write(), before, "{shape:?}");
            assert_eq!((count(&s.m, SAMPLE), count(&s.m, GRAD)), (sites.len(), 0));
            // The fixture itself is a valid program.
            validate(s.finish(), &format!("{shape:?}"));
        }
    }

    #[test]
    fn a_read_the_join_does_not_dominate_is_refused() {
        let Road {
            mut s, join, sites, ..
        } = road(Shape::Road);
        let Some(Term::Br(guard)) = s.m.blocks[join].term else {
            panic!("expected a separate first layer guard")
        };
        assert!(s.m.road_layers().is_some());
        // Bypass the coordinate join, keeping the guard and all four
        // diamonds intact. The phi values now fail to dominate their uses.
        let entry = s.entry;
        let Some(Term::CondBr(steep, left, right)) = s.m.blocks[entry].term else {
            panic!("expected the parallax branch")
        };
        let bypass = s.m.new_block();
        s.m.terminate(entry, Term::CondBr(steep, left, bypass));
        s.m.terminate(bypass, Term::CondBr(steep, right, guard));
        let tree = s.m.dominator_tree();
        assert_eq!(tree.preds[sites[0].0], [guard]);
        assert!(!dominates(&tree.idom, join, guard));
        let before = s.m.write();
        assert!(!s.m.rewrite_road_normals());
        assert_eq!(s.m.write(), before);
        assert_eq!((count(&s.m, SAMPLE), count(&s.m, GRAD)), (4, 0));
    }

    /// A finished program, and how many of its reads take a gradient of ours.
    fn finish(mut s: Shader, hash: u64, wave32: bool) -> (Vec<u8>, usize) {
        let _hash = by_hash::enter_hash(hash);
        let wave = &emit::lower::TEST_HOST_WAVE32;
        let old = wave.replace(Some(wave32));
        s.m.road_normal_gradients_shape();
        let grads = count(&s.m, GRAD);
        let bytes = s.finish();
        wave.set(old);
        (bytes, grads)
    }

    #[test]
    fn the_shape_decides_and_not_the_hash() {
        // The first road material found, another program and none.
        let hashes = [0xd4f7_cbbb_f181_e452, 0x0123_4567_89ab_cdef, 0];
        let [(bytes, 4), others @ ..] = hashes.map(|hash| finish(road(Shape::Road).s, hash, true)) else {
            panic!("the four reads of the road")
        };
        for other in others {
            assert_eq!(other, (bytes.clone(), 4));
        }
        validate(bytes, "road");
        // Behind the passes, where a translation asks for it.
        let wave = &emit::lower::TEST_HOST_WAVE32;
        let old = wave.replace(Some(true));
        let roads = Shape::ROADS.map(|s| (s, 4));
        for (shape, reads) in roads.into_iter().chain(Shape::NEAR_MISSES.map(|s| (s, 0))) {
            let mut s = road(shape).s;
            s.m.optimise(ALL);
            assert_eq!(count(&s.m, GRAD), reads, "{shape:?}");
        }
        wave.set(old);
    }

    #[test]
    fn a_read_beside_the_four_layers_stays() {
        for shape in [Shape::OtherRead, Shape::LaterRead] {
            another_read_stays(shape);
        }
    }

    fn another_read_stays(shape: Shape) {
        let Road { mut s, sites, .. } = road(shape);
        assert_eq!((sites.len(), count(&s.m, SAMPLE)), (4, 5), "{shape:?}");
        let mut others: Vec<V> = Vec::new();
        for i in s.m.blocks.iter().flat_map(|b| &b.body) {
            if s.m.road_call_args(V::Inst(*i), SAMPLE).is_some() {
                others.push(V::Inst(*i));
            }
        }
        others.retain(|v| sites.iter().all(|&(_, read, _)| read != *v));
        let before = s.m.road_call_args(others[0], SAMPLE).unwrap().to_vec();
        assert!(s.m.rewrite_road_normals(), "{shape:?}");
        assert_eq!((count(&s.m, SAMPLE), count(&s.m, GRAD)), (1, 4), "{shape:?}");
        assert_eq!(s.m.road_call_args(others[0], SAMPLE).unwrap(), before);
        validate(s.finish(), "with another read");
    }

    /// The differences are taken where the coordinates have met, however many
    /// arms they come from.
    #[test]
    fn coordinates_from_three_arms_are_rewritten_too() {
        let Road {
            mut s,
            join,
            uv,
            sites,
        } = road(Shape::ThreeArms);
        assert!(matches!(s.m.road_op(uv[0]), Some(Op::Phi(from)) if from.len() == 3));
        assert!(s.m.rewrite_road_normals());
        assert_eq!((sites.len(), count(&s.m, SAMPLE), count(&s.m, GRAD)), (4, 0, 4));
        for x in uv {
            gradients_of(&s.m, join, x);
        }
        validate(s.finish(), "three arms");
    }

    #[test]
    fn a_wave64_card_and_another_stage_keep_the_reads() {
        assert_eq!(finish(road(Shape::Road).s, 0, true).1, 4);
        assert_eq!(finish(road(Shape::Road).s, 0, false).1, 0);
        let Road { mut s, .. } = road(Shape::Road);
        s.m.pixel = false;
        let wave = &emit::lower::TEST_HOST_WAVE32;
        let old = wave.replace(Some(true));
        s.m.road_normal_gradients_shape();
        wave.set(old);
        assert_eq!((count(&s.m, SAMPLE), count(&s.m, GRAD)), (4, 0));
    }

    /// The title's own program: set `LARP_ROAD_CONTAINER` to the container of a
    /// road material.
    #[test]
    #[ignore = "requires LARP_ROAD_CONTAINER and a DXIL validator"]
    fn road_container_translates_and_validates() {
        let path =
            std::env::var_os("LARP_ROAD_CONTAINER").expect("path to a road pixel container");
        let bytes = std::fs::read(path).unwrap();
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        for wave32 in [true, false] {
            let wave = &emit::lower::TEST_HOST_WAVE32;
            let old = wave.replace(Some(wave32));
            for translate in [emit::translate, emit::translate_quad_masked] {
                let mut dxil = translate(&bytes).unwrap().dxil;
                validator.validate(&mut dxil).unwrap();
                let _ = wave32;
            }
            wave.set(old);
        }
    }
}
