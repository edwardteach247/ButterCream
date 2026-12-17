// Contains work from Delusion (https://github.com/DelusionalWizard/Delusion, origin/experimental @ 214f32a), GPL-3.0-or-later.
//! Exact primitive-index validation for the two foliage mesh programs (`LARP_SCENE_OPT`).
//! See `Lower::emit_indices` for the general unpacking and culling rules.

use super::{Bin, Module, V, pred};
use crate::emit::shader::Mesh;

/// Returns whether `hash` is one of the two 128-vertex foliage mesh shaders
/// (`MSNC_VS_PropFoliageSkinDeferred` / `MS_VS_PropFoliageDeferred`).
pub(crate) fn applies(hash: u64) -> bool {
    matches!(hash, 0x89a6_2261_7919_c92a | 0xadc5_c689_b055_2cc2)
}

/// For these 128-vertex meshlets each valid index fits in seven bits.
/// Bit 31 culls the primitive. Bit 30 is unrelated. The optional edge
/// flags in bits 9/19/29 count towards the index only in ten-bit mode.
fn reject_mask(field: u32) -> u32 {
    let high = field & !127;
    (1 << 31) | high | (high << 10) | (high << 20)
}

fn corners(m: &mut Module, block: usize, word: V, field: u32) -> [V; 3] {
    // Test the three high fields and the kill bit together. Selecting
    // the whole word before extraction sends all three corners to zero
    // for an invalid triangle, including its otherwise valid corners.
    let mask = m.i32(reject_mask(field));
    let zero = m.i32(0);
    let outside = m.bin(block, Bin::And, word, mask);
    let valid = m.cmp(block, pred::EQ, outside, zero);
    let packed = m.select(block, valid, word, zero);
    let low = m.i32(127);
    [0, 10, 20].map(|shift| {
        let part = if shift == 0 {
            packed
        } else {
            let amount = m.i32(shift);
            m.bin(block, Bin::LShr, packed, amount)
        };
        m.bin(block, Bin::And, part, low)
    })
}

/// Unpacks and culls a 10-bit-per-corner packed primitive index word in a single
/// masked compare-and-select when `LARP_SCENE_OPT` is active and the current mesh
/// shader matches the exact 128-vertex / 128-primitive triangle shape.
pub(crate) fn unpack(
    m: &mut Module,
    block: usize,
    word: V,
    mesh: Option<Mesh>,
    threads: Option<[u32; 3]>,
    field: u32,
) -> Option<[V; 3]> {
    if !super::scene_opt_enabled() || !applies(crate::emit::by_hash::current_hash()) {
        return None;
    }
    let mesh = mesh?;
    if threads != Some([128, 1, 1])
        || mesh.topology != 2
        || mesh.max_vertices != 128
        || mesh.max_primitives != 128
        || !matches!(field, 0x1ff | 0x3ff)
    {
        return None;
    }
    Some(corners(m, block, word, field))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::bitcode::{Attr, Op, Term, opt};

    fn reference(word: u32, field: u32) -> [u32; 3] {
        let indices = [word & field, (word >> 10) & field, (word >> 20) & field];
        if (word as i32) < 0 || indices.iter().any(|&i| i >= 128) {
            [0; 3]
        } else {
            indices
        }
    }

    // Fold the emitter's actual instruction sequence on a known word.
    // A successful branch to pass proves the three emitted values equal
    // the older unpack-then-test rule, without running a graphics driver.
    fn check(word: u32, field: u32) {
        let mut m = Module::default();
        let voidt = m.void();
        let fn_ty = m.func_ty(voidt, vec![]);
        m.ptr(fn_ty);
        let ok_fn = m.function("test.pass", fn_ty, Some(Attr::NoUnwind), false);
        let bad_fn = m.function("test.fail", fn_ty, Some(Attr::NoUnwind), false);
        let start = m.new_block();
        let pass = m.new_block();
        let fail = m.new_block();
        let input = m.i32(word);
        let actual = corners(&mut m, start, input, field);
        let mut good = m.bool(true);
        for (v, goal) in actual.into_iter().zip(reference(word, field)) {
            let expected = m.i32(goal);
            let same = m.cmp(start, pred::EQ, v, expected);
            good = m.bin(start, Bin::And, good, same);
        }
        m.terminate(start, Term::CondBr(good, pass, fail));
        m.call(pass, ok_fn, vec![]);
        m.terminate(pass, Term::Ret);
        m.call(fail, bad_fn, vec![]);
        m.terminate(fail, Term::Ret);
        m.optimise(opt::FOLD | opt::DEAD);
        let reached = |name: &str| {
            m.blocks[start].body.iter().any(|&id| {
                matches!(m.insts[id as usize].op, Op::Call(cf, _) if m.funcs[cf as usize].name == name)
            })
        };
        assert!(
            matches!(m.blocks[start].term, Some(Term::Ret))
                && reached("test.pass")
                && !reached("test.fail"),
            "{word:#x} {field:#x} term={:?}",
            m.blocks[start].term
        );
    }

    #[test]
    fn foliage_mesh_keeps_each_corner_and_every_control_bit() {
        let visible = 1 | (83 << 10) | (127 << 20);
        for field in [0x1ff, 0x3ff] {
            for bit in 0..32 {
                check(visible ^ (1 << bit), field);
            }
            // Every combination of the nine possible high bits and
            // both separate flags, with nonzero low fields.
            for control in 0..2048 {
                let word = visible
                    | ((control & 7) << 7)
                    | ((control & 56) << 14)
                    | ((control & 448) << 21)
                    | ((control & 1536) << 21);
                check(word, field);
            }
        }
        assert!(!applies(0x6539_386a_badf_88c7));
        assert!(!applies(0x64ea_0f34_28db_6a24));
    }

    #[test]
    fn foliage_mesh_unpack_respects_flag_hash_and_shape() {
        let mut m = Module::default();
        let b = m.new_block();
        let w = m.i32(1 | (2 << 10) | (3 << 20));
        let mesh = Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        };
        let _guard = crate::emit::by_hash::enter_hash(0xadc5_c689_b055_2cc2);
        // Default OFF.
        assert!(unpack(&mut m, b, w, Some(mesh), Some([128, 1, 1]), 0x3ff).is_none());
        super::super::scene::with_scene_opt(true, || {
            assert!(unpack(&mut m, b, w, Some(mesh), Some([128, 1, 1]), 0x3ff).is_some());
            assert!(unpack(&mut m, b, w, Some(mesh), Some([128, 1, 1]), 0x1ff).is_some());
            assert!(unpack(&mut m, b, w, Some(mesh), Some([64, 1, 1]), 0x3ff).is_none());
            assert!(unpack(&mut m, b, w, Some(mesh), Some([128, 1, 1]), 0x7ff).is_none());
            let bad_mesh = Mesh { max_vertices: 64, ..mesh };
            assert!(unpack(&mut m, b, w, Some(bad_mesh), Some([128, 1, 1]), 0x3ff).is_none());
        });
        drop(_guard);
        let _other = crate::emit::by_hash::enter_hash(0x6539_386a_badf_88c7);
        super::super::scene::with_scene_opt(true, || {
            assert!(unpack(&mut m, b, w, Some(mesh), Some([128, 1, 1]), 0x3ff).is_none());
        });
    }
}
