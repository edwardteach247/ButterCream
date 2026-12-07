//! A mesh program's own counts in place of the declared maxima
//! (`LARP_MESH_EXACT`, `super::super::meshexact`): the lowering's side.
//!
//! - [`Lower::mesh_counts_at`] runs at the exit of the plan's block D, which
//!   every lane runs once before any export: clamps `(v, p)` to `(max_vertices,
//!   max_primitives)`, forces `p = select(v == 0, 0, p)` to guarantee that zero
//!   vertices never leave live primitives indexing vertex 0 out of bounds, calls
//!   `setMeshOutputCounts(v, p)`, and skips pre-culling when `p == 0`.
//! - The exports and index writes check the exact counts via `mesh_counts` and
//!   [`Lower::mesh_check_primitive`].

use super::super::bitcode::{Attr, Bin, V, pred};
use super::super::meshexact::MeshExact;
use super::{Lower, Why};

impl Lower<'_> {
    /// Whether the count call and pre-culls wait for the plan's block
    /// (`LARP_MESH_EXACT=1` and a plan that holds). Drops a plan whose block
    /// lies behind a branch a stripped form left out, or not every lane runs.
    pub(super) fn mesh_exact_live(&mut self) -> bool {
        if let Some(plan) = self.mesh_plan {
            let not_whole = self
                .whole_blocks
                .as_ref()
                .is_some_and(|w| !w.get(plan.block).copied().unwrap_or(false));
            if self.inner.get(plan.block).copied().flatten().is_some()
                || !self.all_lanes(plan.block)
                || not_whole
            {
                self.mesh_plan = None;
            }
        }
        self.mesh_mode == MeshExact::Live && self.mesh_plan.is_some()
    }

    /// At the exit of the plan's block (the current block): the program's
    /// own counts, clamped to the declared maxima, with `v == 0` clamping `p`
    /// to `0` so degenerate/pre-culled `(0, 0, 0)` indices never read vertex 0
    /// out of bounds.
    pub(super) fn mesh_counts_at(&mut self) -> Result<(), Why> {
        let Some(plan) = self.mesh_plan else { return Ok(()) };
        if self.mesh_mode != MeshExact::Live {
            return Ok(());
        }
        let mesh = self.s.mesh.ok_or("mesh counts outside a mesh program")?;
        let counts = match (self.i32_of(plan.vertices), self.i32_of(plan.primitives)) {
            (Ok(v), Ok(p)) => Some((v, p)),
            _ => None,
        };
        let Some((vr, pr)) = counts else {
            // Count value unavailable: fall back to declared maxima.
            self.mesh_plan = None;
            let void = self.s.t.void;
            let (v, p) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
            let c = self.cur;
            self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
            self.mesh_pre_cull(mesh, p, false);
            return Ok(());
        };
        let c = self.cur;
        let (mv, mp) = (self.s.m.i32(mesh.max_vertices), self.s.m.i32(mesh.max_primitives));
        let v_in = self.s.m.cmp(c, pred::IULT, vr, mv);
        let v = self.s.m.select(c, v_in, vr, mv);
        let p_in = self.s.m.cmp(c, pred::IULT, pr, mp);
        let p = self.s.m.select(c, p_in, pr, mp);
        // Safety clamp: if a group emits 0 vertices, force 0 primitives so neither
        // pre-cull nor culled emitIndices(0, 0, 0) can reference out-of-bounds vertex 0.
        let zero = self.s.m.i32(0);
        let v_zero = self.s.m.cmp(c, pred::EQ, v, zero);
        let p = self.s.m.select(c, v_zero, zero, p);
        self.mesh_counts = Some((v, p));
        let void = self.s.t.void;
        self.s.op(c, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        // Skip pre-cull entirely when p == 0 (avoids extra passes and guarantees
        // zero emitIndices when the group emits no primitives).
        let has_prims = self.s.m.cmp(self.cur, pred::NE, p, zero);
        let at = self.begin_guarded(Some(has_prims));
        self.mesh_pre_cull(mesh, p, true);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// At a lane's primitive export (inside its guard): culls any primitive
    /// naming a vertex at or past the program's own vertex count.
    pub(super) fn mesh_check_primitive(&mut self, culled: V, indices: [V; 3]) -> V {
        let Some((v, _)) = self.mesh_counts else { return culled };
        if self.mesh_mode != MeshExact::Live {
            return culled;
        }
        let c = self.cur;
        let mut past = self.s.m.cmp(c, pred::IUGE, indices[0], v);
        for &i in &indices[1..] {
            let k = self.s.m.cmp(c, pred::IUGE, i, v);
            past = self.s.m.bin(c, Bin::Or, past, k);
        }
        self.s.m.bin(c, Bin::Or, culled, past)
    }
}
